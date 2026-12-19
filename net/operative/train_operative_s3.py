"""One-pass Stage 3 O2 distillation from matched terminal continuations."""
from __future__ import annotations

import copy
import os
import sys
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
        end = roll.finalize_outcome()
        q, trade = [], []
        for dt in (60, 180):
            phi, done, value = self.samples.get(dt, (tracker.u_term, tracker.frozen, end["trade"]))
            q.append(v2.RV.remaining_target(tracker.u_term, phi, done))
            trade.append(value-self.trade)
        return torch.stack((*q, *trade, end["stall"].float(), end["timeout"].float()), 1)


def capture_adapter_tick(rt, roll, tracker, end):
    """Keep only one real T4 tick per branch, using the existing V4 replay format."""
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
        out = record_forward(*args, **kwargs)
        if len(records) > before:
            # Side logits depend on the sampled pointer even when execution hides it.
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
        rec["exec_override_mask"] = ~ok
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
    tracker = v2.RV.CampaignTracker(root)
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
    records = capture_adapter_tick(rt, roll, trk, end)
    u = rt.advance(roll, trk, end, observe=trends).view(-1, args.K)
    print(f"fork={sec} parents={len(live)} spread={float((u.amax(1)-u.amin(1)).mean()):.4f}", flush=True)
    mask = shared.informative(u, distinct, args, sec)
    if not bool(mask.any()):
        return None
    return dict(mask=mask, inputs=inputs, ctx=ctx, order=order, act=out["act"], stage3=out["stage3"],
                utility=u, destroy=roll.destroy[::args.K], trend=trends.targets(roll, trk)[::args.K], records=records)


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

        def count_tick(module, inputs, output):
            live = ~tracker.frozen & inputs[1].own.any(1)
            atomic = output[0]["stage3"]["atomic"]
            self.val_counts.add_((F.one_hot(atomic, 4) * live[:, None]).sum(0))

        with roll.op_net.register_forward_hook(count_tick):
            return super().advance(roll, tracker, end, **kwargs)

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
            if torch.device(self.args.device).type == "cuda":
                torch.cuda.empty_cache()


def main(argv=None):
    p = shared.parser()
    p.add_argument("--strat-ckpt", required=True)
    p.add_argument("--branch-max-sec", type=int)
    adapter = p.add_mutually_exclusive_group()
    adapter.add_argument("--train-t4-adapter", action="store_true")
    adapter.add_argument("--freeze-t4-adapter", action="store_true")
    args = p.parse_args(argv)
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
    params = list(rt.op.parameters())
    if args.train_t4_adapter:
        params.extend(rt.tac.intent_adapter.requires_grad_(True).parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)

    def update(iteration):
        bank = collect(rt, forks[(iteration-1) % len(forks)], iteration-1)
        if bank is None:
            return False
        with torch.no_grad():
            baseline = replay(ref, bank)

        def objective():
            out = replay(rt.op, bank)
            u = bank["utility"]
            delta = ((out["lp"]-baseline["lp"])/out["n_choices"].clamp_min(1)).view_as(u)
            mask = bank["mask"]
            policy = shared.preference(delta[mask], u[mask], bank["destroy"][mask])
            # A large change on a rare transaction must not hide behind many KEEP steps.
            current, frozen = out["kl_steps"], baseline["kl_steps"]
            by_head = []
            for name in sorted({s[0] for s in current}):
                cur = [(head, logits, use & mask.repeat_interleave(use.numel()//len(mask)).view_as(use))
                       for head, logits, use in current if head == name]
                old = [s for s in frozen if s[0] == name]
                by_head.append(v2.ONN.exact_kl_to_ref(cur, old).to(u.device))
            kl = torch.stack(by_head).amax()
            y, pred = bank["trend"][mask], out["trend"][::args.K][mask]
            aux = F.mse_loss(pred[:, :4], y[:, :4])+F.binary_cross_entropy_with_logits(pred[:, 4:], y[:, 4:])
            adapter, tac_kl = 0., 0.
            if args.train_t4_adapter:
                adapter, tac_kl = adapter_objective(rt.tac, bank["records"], u, mask, args.min_u_spread)
            return policy, .1*(aux+adapter), kl+tac_kl

        policy_updated = shared.gated_step(opt, objective, args.kl_cap)
        delta = max((counterfactual_delta(rt.tac, r) for r in bank["records"]), default=None)
        print(f"adapter_w2_max={w2_max()} counterfactual_logit_delta={delta}", flush=True)
        return policy_updated

    def save(name, meta):
        meta = dict(meta, s3_pair_id=f"{args.seed}_it{meta['iteration']}")
        op = args.out_dir / f"{name}.pt"
        tac = args.out_dir / f"tactic_v4_s3_{name}.pt"
        op_tmp, tac_tmp = (path.with_suffix(".pt.tmp") for path in (op, tac))
        v2.OC.save_v2_bundle(op_tmp, rt.op, rel_backbone=rt.bb,
                             stage="stage3", **rt.flags, **meta)
        v2.TK.save_v4(tac_tmp, rt.tac, rel_backbone=rt.bb, **rt.flags, **meta)
        os.replace(op_tmp, op)
        os.replace(tac_tmp, tac)

    def run_iteration(iteration):
        updated = update(iteration)
        if not updated and torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
        return updated

    shared.train(rt, run_iteration, save)


if __name__ == "__main__":
    main()
