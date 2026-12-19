"""Buffered Stage 3 O2 distillation from matched terminal continuations."""
from __future__ import annotations

import copy
import os
import sys
from collections import deque
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.operative import train_operative_v2 as v2
from net.tactic import cfg as tactic_cfg
from net.unit import scripts as SC
from net.strategist import train_generic_strat as shared

FORKS = (15, 30, 60, 90, 150)


@torch.no_grad()
def proposals(roll, inputs, ctx, order, k, iteration=0):
    """KEEP, two sampled MOVEs, synchronized MOVE, then rotating transaction pairs.
    The same masked autoregressive decoder produces geometry and strict replay labels.
    """
    on = roll.groups.on
    b, g = on.shape
    branch = torch.arange(b, device=on.device) % k
    first = torch.rand(b, g, device=on.device).masked_fill(~on, -1.).argmax(1)
    other = on & (torch.arange(g, device=on.device) != first[:, None])
    partner = torch.rand(b, g, device=on.device).masked_fill(~other, -1.).argmax(1)
    coordinated = (branch == 3) & other.any(1)
    keep = torch.zeros_like(on, dtype=torch.long)
    idx = torch.arange(b, device=on.device)
    keep[idx, first] = (branch != 0).long()
    keep[idx[coordinated], partner[coordinated]] = v2.GR.MOVE
    # Infeasible transactions use an ordinary sampled move. They never reassign
    # a free unit or remove the last member of a source.
    # (SPLIT, SWAP), (TRANSFER, SPLIT), (TRANSFER, SWAP).
    phase = (idx // k + iteration) % 3
    kind = torch.where(branch == 4, 1 + (phase != 0).long(), 0)
    kind = torch.where(branch == 5, 3 - 2 * (phase == 1).long(), kind)
    kind = torch.where(branch >= 6, (branch-2) % 4, kind)
    n = roll.groups.members().sum(2)
    src = n > 1
    space = on & (n < int(tactic_cfg()["max_group"]))
    transferable = (src & (space.sum(1, keepdim=True) > space.long())).any(1)
    legal = torch.stack((on.any(1), src.any(1) & (~on).any(1), transferable, other.any(1)), 1)
    kind = torch.where(legal[idx, kind], kind, 0)
    sync = torch.zeros_like(keep)
    sync[idx[coordinated], first[coordinated]] = partner[coordinated]+2
    speed = torch.randint(1, 3, keep.shape, device=on.device)
    action = dict(atomic=kind, sync=sync, speed=speed)
    act = dict.fromkeys(v2.ONN.HEADS)
    act["keep"] = keep
    out, _ = roll.op_net(inputs, ctx, act=act, greedy=False, stage3_intent=True, stage3_action=action,
                         verbs_open=v2.HR.HYBRID_VERBS_OPEN, max_changes=v2.HR.HYBRID_MAX_CHANGES,
                         g_order=order)
    if bool(out["task"][::k].any()) or not torch.equal(out["stage3"]["atomic"], kind):
        raise RuntimeError("Branch bank violated KEEP or atomic legality")
    return out


class Trends:
    """Track realized remaining utility at +60/+180 and trade relative to the fork."""
    def __init__(self, roll):
        self.start = roll.sec
        self.trade = v2.BR.trade_score(roll.st, roll.st_root)
        self.samples = {}

    def __call__(self, roll, tracker):
        dt = roll.sec-self.start
        if dt in (60, 180):
            self.samples[dt] = (tracker.potential(roll.st), tracker.frozen.clone(),
                                roll.finalize_outcome(timeout_on_horizon=False)["trade"])

    def targets(self, roll, tracker):
        end = roll.finalize_outcome(timeout_on_horizon=True)
        q, trade = [], []
        for dt in (60, 180):
            phi, done, value = self.samples.get(dt, (tracker.u_term, tracker.frozen, end["trade"]))
            q.append(v2.RV.remaining_target(tracker.u_term, phi, done))
            trade.append(value-self.trade)
        return torch.stack((*q, *trade, end["stall"].float(), end["timeout"].float()), 1)


def capture_adapter_tick(rt, roll, tracker, end):
    """Record one real T4 tick, using the existing V4 replay format."""
    live = ~tracker.frozen
    meta, records = [], []
    original = rt.tac.act

    def capture(view, *args, **kwargs):
        rows = view.row
        slots = view.fx.my.clamp_min(0)
        old = roll.engine.tac.tgt[rows].gather(1, slots)
        pending = getattr(view.fx, "ctx_prev_tgt", None)
        if pending is not None:
            old = torch.where(pending >= 0, pending, old)
        meta.append((view.rel_bi.clone(), rows.clone(), old))
        return original(view, *args, **kwargs)

    record_forward = v2.TV4_TR._ppo_forward_hook(rt.tac.forward, meta, records)

    def hook(*args, **kwargs):
        before = len(records)
        kwargs["return_aux"] = True
        out = record_forward(*args, **kwargs)
        if len(records) > before:
            # Side logits depend on the sampled pointer even when execution hides it.
            records[-1]["actor_valid"] = out["actor_valid_mask"].detach().clone()
            records[-1]["act"]["target"] = out["tgt_pick"].detach().clone()
        return out

    with patch.object(rt.tac, "act", capture), patch.object(rt.tac, "forward", hook):
        roll.step_second(rt.step)
    tracker.update(roll, timeout_on_horizon=roll.sec == end)
    for rec in records:
        bi, rows, old = rec.pop("meta")
        rec["bi"] = bi
        slots = rec["inp"]["g_slot"].clamp_min(0)
        tac = roll.engine.tac
        actual = tac.tgt[rows].gather(1, slots)
        moved = tac.did_reposition[rows].gather(1, slots)
        attacking = tac.skill[rows].gather(1, slots) == SC.ATTACK
        act = rec["act"]
        choice = act["action"]
        ok = ~moved & (actual == old)
        ok = torch.where(choice == v2.TV4.ACT_REPOSITION, moved, ok)
        ok = torch.where(choice == v2.TV4.ACT_HOLD, ~moved & ~attacking & (actual < 0), ok)
        candidates = rec["inp"]["cand_slot"]
        if candidates.size(1):
            target = candidates.gather(1, act["target"].clamp_min(0))
            side_ok = tac.approach[rows].gather(1, slots) == act["side"]
            ok = torch.where(choice == v2.TV4.ACT_ATTACK, ~moved & attacking & (actual == target) & side_ok, ok)
        rec["exec_override_mask"] = ~(ok & live[bi, None] & rec.pop("actor_valid"))
    return records


@torch.no_grad()
def counterfactual_delta(model, record):
    """Change only the encoded effect time and synchronization partner."""
    vec = record["inp"]["intent_vec"].clone()
    vec[..., 8] = torch.where(vec[..., 8] < .5, 1., 0.)
    vec[..., 9] = torch.where(vec[..., 9] >= 0, -1., (vec[..., 7] == 0).float()/8)
    other = dict(record, inp=dict(record["inp"], intent_vec=vec))
    a, b = (v2.TV4_TR._reference_logits(model, r) for r in (record, other))
    return max(float((a[k]-b[k]).abs().max()) for k in a if a[k].numel())


def winning_records(records, utility, mask):
    """Retain only executing rows of unique winners. Each T4 input has a leading group axis."""
    top = utility == utility.amax(1, keepdim=True)
    winners = top & (mask & (top.sum(1) == 1))[:, None]
    for record in records:
        keep = winners.flatten()[record["bi"]] & ~record["exec_override_mask"].all(-1)
        if not bool(keep.any()):
            continue

        def subset(x):
            if isinstance(x, dict):
                return {k: subset(v) for k, v in x.items()}
            return x[keep] if torch.is_tensor(x) else x

        yield subset(record)


def adapter_objective(model, records, utility, informative=None, min_u_spread=.05):
    top = utility == utility.amax(1, keepdim=True)
    spread = utility.amax(1)-utility.amin(1)
    eligible = utility.isfinite().all(1) & (spread >= min_u_spread) & (top.sum(1) == 1)
    if informative is not None:
        eligible &= informative
    if not bool(eligible.any()):
        return 0., 0.
    winners = top & eligible[:, None]
    losses, kls = [], []
    for record in records:
        out = v2.TV4_TR._replay_tactic4(model, record)
        bi = record["bi"]
        best = winners.flatten()[bi]
        valid = out["actor_valid_mask"] & best[:, None]
        if bool(valid.any()):
            losses.append(-out["lp_group"][valid].mean())
            kls.append(v2.TV4_TR._compute_tactic4_kl(out, record["old_logits"], valid))
    if not losses:
        return 0., 0.
    return torch.stack(losses).mean(), torch.stack(kls).mean()


@torch.no_grad()
def collect(rt, sec, iteration=0):
    args = rt.args
    # Declare the matched mission clock before deployment, including for the
    # strategist. Only a genuine terminal or this deadline can produce a label.
    end = args.max_sec
    if args.smoke and args.branch_max_sec is not None:
        end = min(end, sec+args.branch_max_sec)
    root = rt.start(next(rt.train))[0]
    tracker = shared.campaign_tracker(root)
    rt.advance(root, tracker, sec, terminal=False)
    live = (~tracker.frozen).nonzero(as_tuple=True)[0].tolist()
    tasks = root.destroy[live]
    if not live or not (tasks.any() and (~tasks).any()):
        if sec <= 60 and args.fail_on_dead_early_forks:
            raise RuntimeError(f"No balanced live forks at {sec}")
        return None
    indices = [i for i in live for _ in range(args.K)]
    roll, trk = root.gather(indices), tracker.gather(indices)
    raw = roll.seer.peek(roll.st)
    roll.push_history_once(raw)
    if roll.op_step_idx == 0:
        roll.groups.age[roll.groups.on] = roll.op_every
    roll.groups.drop_dead(raw)
    inputs = roll._build_op_input(raw, sec)
    ctx = v2.ONN.ctx_of(inputs, raw, roll.axes, roll.groups)
    order = v2.HR.cyclic_g_order(roll.op_step_idx, roll.G, roll.groups.on)
    out = proposals(roll, inputs, ctx, order, args.K, iteration)
    roll.apply_op(out["new"], out["task"], out["moved"], raw, stage3_action=out["stage3"])
    # Compare committed orders, ignoring sampled fields masked by KEEP.
    states = roll.engine.intents
    distinct = torch.tensor([any(s != states[i] for s in states[i+1:i+args.K])
                             for i in range(0, len(states), args.K)], device=roll.destroy.device)
    roll.skip_op_once = True
    trends = Trends(roll)
    records = []
    if args.train_t4_adapter:
        for tick in range(6):
            if roll.sec >= end or bool(trk.frozen.all()):
                break
            records.extend(capture_adapter_tick(rt, roll, trk, end))
            trends(roll, trk)
            if tick < 5 and roll.sec < end:
                rt.advance(roll, trk, min(end, roll.sec+roll.tac_every-1),
                           terminal=roll.sec+roll.tac_every-1 >= end, observe=trends)
    u = rt.advance(roll, trk, end, observe=trends).view(-1, args.K)
    print(f"fork={sec} parents={len(live)} spread={float((u.amax(1)-u.amin(1)).mean()):.4f}", flush=True)
    mask = shared.informative(u, distinct, args, sec)
    if not bool(mask.any()):
        return None
    return dict(mask=mask, inputs=inputs, ctx=ctx, order=order, act=out["act"], stage3=out["stage3"],
                utility=u, destroy=roll.destroy[::args.K], trend=trends.targets(roll, trk)[::args.K],
                behavior_lp=out["lp"].detach(), records=list(winning_records(records, u, mask)))


def replay(model, bank):
    out, _ = model(bank["inputs"], bank["ctx"], act=bank["act"], stage3_action=bank["stage3"],
                   greedy=True, stage3_intent=True, strict_given=True, collect_kl=True,
                   verbs_open=v2.HR.HYBRID_VERBS_OPEN, max_changes=v2.HR.HYBRID_MAX_CHANGES,
                   g_order=bank["order"])
    if bool(out["masked_given"].any()) or not bool(torch.isfinite(out["lp"]).all()):
        raise RuntimeError("Illegal or nonfinite Stage 3 replay")
    return out


class OperativeRuntime(shared.Runtime):
    val_counts = None

    def advance(self, roll, tracker, end, **kwargs):
        if self.val_counts is None:
            return super().advance(roll, tracker, end, **kwargs)

        def on_compact(part):
            nonlocal tracker
            tracker = part

        def count_tick(module, inputs, output):
            live = ~tracker.frozen & inputs[1].own.any(1)
            atomic = output[0]["stage3"]["atomic"]
            self.val_counts.add_((F.one_hot(atomic, 4) * live[:, None]).sum(0))

        with roll.op_net.register_forward_hook(count_tick):
            return super().advance(roll, tracker, end, on_compact=on_compact, **kwargs)

    def validate(self):
        self.val_counts = torch.zeros(4, dtype=torch.long, device=self.args.device)
        try:
            macro = super().validate()
            counts = self.val_counts.tolist()
            reforms = dict(zip(("SPLIT", "TRANSFER", "SWAP"), counts[1:]))
            rate = sum(reforms.values()) / max(1, sum(counts))
            print(f"val_reform_rate={rate:.2%} val_reforms={reforms}", flush=True)
            return macro
        finally:
            self.val_counts = None


def optimizer(op, tac, args):
    extra = list(op.stage3_parameters())
    if args.train_t4_adapter:
        extra.extend(tac.intent_adapter.requires_grad_(True).parameters())
    return torch.optim.AdamW([dict(params=list(op.legacy_parameters()), lr=args.lr),
                              dict(params=extra, lr=args.lr*args.s3_lr_mult)])


def bank_policy(out, bank):
    """Listwise terminal preferences with a clipped, length-normalized drift surrogate.

    Proposals force some branches, so this ratio measures policy drift on the
    replayed actions, not the density of the proposal generator.
    """
    u, mask = bank["utility"], bank["mask"]
    delta = ((out["lp"]-bank["behavior_lp"])/out["n_choices"].clamp_min(1)).view_as(u)[mask]
    u = u[mask]
    advantage = u-u.mean(1, keepdim=True)
    ratio = delta.clamp(-10, 10).exp()
    clipped = torch.minimum(ratio*advantage, ratio.clamp(.80, 1.28)*advantage)
    loss = shared.preference(delta, u, bank["destroy"][mask]) - clipped.mean()
    # Do not let a single transaction vote disappear among dozens of coordinate choices.
    # Give a direct kind label only to a unique terminal winner.
    atomic = next(x for name, x, _ in out["kl_steps"] if name == "atomic")
    kinds = bank["stage3"]["atomic"].view_as(bank["utility"])[mask]
    winner = kinds.gather(1, u.argmax(1, keepdim=True)).squeeze(1)
    unique = (u == u.amax(1, keepdim=True)).sum(1) == 1
    ce = F.cross_entropy(atomic[::u.shape[1]][mask], winner, reduction="none")
    return loss + (ce*unique).sum()/unique.sum().clamp_min(1)


def head_kl(current, legacy, start, mask):
    """Max per-head KL for each budget, evaluated on the same teacher-forced prefixes."""
    totals = {}
    for (name, x, used), old, initial in zip(current, legacy, start, strict=True):
        tag, y, valid = old if name in v2.ONN.HEADS else initial
        if tag != name:
            raise RuntimeError("Misaligned KL prefixes")
        keep = used & valid & mask.repeat_interleave(used.numel()//len(mask)).view_as(used)
        lp = x.float().log_softmax(-1)
        div = (lp.exp()*(lp-y.float().log_softmax(-1))).sum(-1)
        pair = torch.stack(((div*keep).sum(), keep.sum()))
        totals[name] = totals.get(name, 0.) + pair
    zero = current[0][1].new_zeros(())
    budgets = [[zero], [zero]]
    for name, (total, count) in totals.items():
        budgets[int(name not in v2.ONN.HEADS)].append(total/count.clamp_min(1))
    return torch.stack([torch.stack(xs).amax() for xs in budgets])


def replay_epochs(rt, opt, ref, banks):
    args = rt.args
    with torch.no_grad():
        for i in reversed(range(len(banks))):
            bank = banks[i]
            if "legacy" not in bank:
                bank["legacy"] = replay(ref, bank)["kl_steps"]
            bank["start"] = replay(rt.op, bank)["kl_steps"]
            if "collect_o2" in bank:
                drift = head_kl(bank["start"], bank["collect_o2"], bank["collect_o2"], bank["mask"])
                if bank["records"]:
                    for record, logits in zip(bank["records"], bank["collect_t4"], strict=True):
                        record["old_logits"] = logits
                    _, div = adapter_objective(rt.tac, bank["records"], bank["utility"],
                                               bank["mask"], args.min_u_spread)
                    drift[1] += div
                if drift[0] > 2 * args.kl_cap or drift[1] > 2 * args.s3_kl_cap:
                    del banks[i]
                    continue
            for record in bank["records"]:
                record["old_logits"] = v2.TV4_TR._reference_logits(rt.tac, record)
            if "collect_o2" not in bank:
                bank["collect_o2"] = bank["start"]
                bank["collect_t4"] = tuple(r["old_logits"] for r in bank["records"])
    if not banks:
        return 0

    def objective():
        policies, auxiliary, budgets = [], [], []
        for bank in banks:
            out = replay(rt.op, bank)
            mask = bank["mask"]
            policies.append(bank_policy(out, bank))
            kl = head_kl(out["kl_steps"], bank["legacy"], bank["start"], mask)
            y, pred = bank["trend"][mask], out["trend"][::args.K][mask]
            aux = F.mse_loss(pred[:, :4], y[:, :4])+F.binary_cross_entropy_with_logits(pred[:, 4:], y[:, 4:])
            if bank["records"]:
                loss, div = adapter_objective(rt.tac, bank["records"], bank["utility"], mask, args.min_u_spread)
                aux = aux + loss
                kl = torch.stack((kl[0], kl[1]+div))
            auxiliary.append(aux)
            budgets.append(kl)
        return torch.stack(policies).mean(), .1*torch.stack(auxiliary).mean(), torch.stack(budgets).amax(0)

    caps = (args.kl_cap, args.s3_kl_cap)
    return sum(shared.gated_step(opt, objective, caps, kl_weight=.1) for _ in range(args.replay_epochs))


def main(argv=None):
    p = shared.parser()
    p.add_argument("--strat-ckpt", required=True)
    p.add_argument("--branch-max-sec", type=int)
    p.add_argument("--s3-lr-mult", type=float, default=10.)
    p.add_argument("--s3-kl-cap", type=float, default=.15)
    p.add_argument("--buffer-banks", type=int, default=3)
    p.add_argument("--freeze-legacy-iters", type=int, default=0)
    adapter = p.add_mutually_exclusive_group()
    adapter.add_argument("--train-t4-adapter", action="store_true")
    adapter.add_argument("--freeze-t4-adapter", action="store_true")
    args = p.parse_args(argv)
    if min(args.s3_lr_mult, args.s3_kl_cap, args.buffer_banks) <= 0 or args.freeze_legacy_iters < 0:
        p.error("Invalid stage 3 replay or optimizer configuration")
    forks = [s for s in FORKS if s < args.max_sec]
    if args.branch_max_sec is not None and args.branch_max_sec < args.max_sec and not args.smoke:
        p.error("--branch-max-sec below --max-sec requires --smoke")
    if not forks or args.K < 6 or (args.branch_max_sec is not None and args.branch_max_sec < 1):
        p.error("Need --max-sec > 15, --K >= 6 and a positive branch budget")
    rt = OperativeRuntime(args)
    rt.strat = shared.GN.load_generic_strategist(args.strat_ckpt, args.device)
    ref = copy.deepcopy(rt.op).requires_grad_(False)

    def w2_max():
        return float(rt.tac.intent_adapter.W2.weight.detach().abs().max())

    args.train_t4_adapter |= not args.freeze_t4_adapter and w2_max() == 0.
    print(f"train_t4_adapter={args.train_t4_adapter} adapter_w2_max={w2_max()}", flush=True)
    opt = optimizer(rt.op, rt.tac, args)
    banks = deque(maxlen=args.buffer_banks)

    def update(iteration):
        for param in rt.op.legacy_parameters():
            param.requires_grad_(iteration > args.freeze_legacy_iters)
        bank = collect(rt, forks[(iteration-1) % len(forks)], iteration-1)
        if bank is None:
            return 0
        banks.append(bank)
        accepted = replay_epochs(rt, opt, ref, banks)
        delta = max((counterfactual_delta(rt.tac, r) for r in bank["records"]), default=None)
        print(f"banks={len(banks)} adapter_records={len(bank['records'])} "
              f"adapter_w2_max={w2_max()} counterfactual_logit_delta={delta}", flush=True)
        return accepted

    def save(name, meta):
        meta = dict(meta, s3_pair_id=f"{args.seed}_it{meta['iteration']}")
        op = args.out_dir / f"{name}.pt"
        tac = args.out_dir / f"tactic_v4_s3_{name}.pt"
        op_tmp, tac_tmp = (path.with_suffix(".pt.tmp") for path in (op, tac))
        v2.OC.save_v2_bundle(op_tmp, rt.op, rel_backbone=rt.bb,
                             stage="stage3", **rt.flags, **meta)
        v2.TK.save_v4(tac_tmp, rt.tac, rel_backbone=rt.bb, **rt.flags, **meta)
        for tmp, final in ((op_tmp, op), (tac_tmp, tac)):
            sidecar = Path(str(tmp)+".sha256")
            digest = sidecar.read_text(encoding="utf-8").split()[0]
            sidecar.write_text(f"{digest}  {final.name}\n", encoding="utf-8")
            os.replace(tmp, final)
            os.replace(sidecar, Path(str(final)+".sha256"))

    shared.train(rt, update, save)


if __name__ == "__main__":
    main()
