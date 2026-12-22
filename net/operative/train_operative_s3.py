"""Buffered Stage 3 O2 distillation from matched terminal continuations."""
from __future__ import annotations

import copy
import inspect
import math
import os
import sys
import weakref
from collections import deque
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.operative import cfg as op_cfg, train_operative_v2 as v2
from net.tactic import cfg as tactic_cfg, decide as DC
from net.unit import scripts as SC
from net.strategist import train_generic_strat as shared

FORKS = (15, 30, 60, 90, 150)


def parse_forks(forks_arg: str | None, max_sec: int, *, op_every: int | None = None) -> list[int]:
    """Parse comma-separated positive integer fork times aligned to op_every and strictly < max_sec."""
    step = int(op_cfg()["decide_s"]) if op_every is None else int(op_every)
    if step <= 0:
        raise ValueError(f"Invalid op_every={step}: must be > 0")
    if forks_arg is None:
        raw_vals = list(FORKS)
    else:
        parts = [tok.strip() for tok in str(forks_arg).split(",")]
        if not parts or any(not tok for tok in parts):
            raise ValueError(f"Invalid --forks {forks_arg!r}: expected comma-separated positive integers")
        raw_vals = []
        for tok in parts:
            if not (tok.isascii() and tok.isdigit()):
                raise ValueError(f"Invalid --forks value {tok!r}: must be pure ASCII digits")
            val = int(tok)
            if val <= 0:
                raise ValueError(f"Invalid --forks value {val}: must be > 0")
            raw_vals.append(val)
    bad_align = [s for s in raw_vals if s % step != 0]
    if bad_align:
        raise ValueError(f"Invalid --forks {bad_align}: each fork must be a multiple of op_every={step}")
    forks = [s for s in raw_vals if s < int(max_sec)]
    if not forks:
        raise ValueError(f"No --forks strictly < --max-sec ({max_sec})")
    return forks


@torch.no_grad()
def proposals(roll, inputs, ctx, order, k, iteration=0, *, sample_inherit_speed=False, coord_has_adapter=None):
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
    idx = torch.arange(b, device=on.device)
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
    keep = torch.zeros_like(on, dtype=torch.long)
    keep[idx, first] = ((branch != 0) & (kind == 0)).long()
    keep[idx[coordinated], partner[coordinated]] = v2.GR.MOVE
    if coord_has_adapter is None:
        coord_has_adapter = bool(getattr(roll.op_net, "_coord_has_adapter", True))
    sync = torch.zeros_like(keep)
    if coord_has_adapter:
        sync[idx[coordinated], first[coordinated]] = partner[coordinated]+2
    # Lower/T4 execute pace="any" only; keep speed=0 (inherit) instead of dead WALK/RUN.
    speed = torch.zeros_like(keep)
    action = dict(atomic=kind, sync=sync, speed=speed)
    act = dict.fromkeys(v2.ONN.HEADS)
    act["keep"] = keep
    with v2.HS.bf16_modules(bool(getattr(roll, "bf16_nets", False)), roll.device, roll.op_net):
        out, _ = roll.op_net(inputs, ctx, act=act, greedy=False, stage3_intent=True, stage3_action=action,
                             collect_kl=True, coord_has_adapter=coord_has_adapter,
                             verbs_open=v2.HR.HYBRID_VERBS_OPEN, max_changes=v2.HR.HYBRID_MAX_CHANGES,
                             g_order=order)
    if bool(out["task"][::k].any()) or not torch.equal(out["stage3"]["atomic"], kind):
        raise RuntimeError("Branch bank violated KEEP or atomic legality")
    if iteration == 0:
        # Count legal classes per parent and sampled classes after fallback to MOVE.
        print(f"first_fork atomic=[NONE,SPLIT,TRANSFER,SWAP] parents={b//k} "
              f"legal_parents={legal[::k].sum(0).tolist()} "
              f"proposed={[(kind == i).sum().item() for i in range(4)]}", flush=True)
    return out


class Trends:
    """Track realized remaining utility at +60/+180 and trade relative to the fork."""
    def __init__(self, roll, n_rows=None):
        self.start = roll.sec
        self.n_rows = n_rows
        trade = roll.trade_score() if hasattr(roll, "trade_score") else v2.BR.trade_score(roll.st, roll.st_root)
        self.trade = trade[:n_rows].clone() if n_rows is not None else trade
        self.samples = {}

    def __call__(self, roll, tracker):
        dt = roll.sec-self.start
        if dt in (60, 180):
            pot = tracker.potential(roll.st)
            done = tracker.frozen.clone()
            trade = roll.finalize_outcome(timeout_on_horizon=False)["trade"]
            if self.n_rows is not None:
                pot, done, trade = pot[:self.n_rows].clone(), done[:self.n_rows].clone(), trade[:self.n_rows].clone()
            self.samples[dt] = (pot, done, trade)

    def targets(self, roll, tracker):
        n = self.n_rows
        sl = slice(None) if n is None else slice(None, n)
        u_term = tracker.u_term[sl]
        frozen = tracker.frozen[sl]
        if (hasattr(tracker, "trade") and hasattr(tracker, "stall")
                and hasattr(tracker, "timeout") and bool(tracker.frozen.all())):
            end_trade, end_stall, end_timeout = tracker.trade[sl], tracker.stall[sl], tracker.timeout[sl]
        else:
            end = roll.finalize_outcome(timeout_on_horizon=True)
            end_trade, end_stall, end_timeout = end["trade"][sl], end["stall"][sl], end["timeout"][sl]
        q, trade = [], []
        for dt in (60, 180):
            phi, done, value = self.samples.get(dt, (u_term, frozen, end_trade))
            q.append(v2.RV.remaining_target(u_term, phi, done))
            trade.append(value-self.trade)
        return torch.stack((*q, *trade, end_stall.float(), end_timeout.float()), 1)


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
def counterfactual_delta(model, record, *, bf16_nets=False):
    """Change only the encoded effect time and synchronization partner."""
    vec = record["inp"]["intent_vec"].clone()
    vec[..., 8] = torch.where(vec[..., 8] < .5, 1., 0.)
    vec[..., 9] = torch.where(vec[..., 9] >= 0, -1., (vec[..., 7] == 0).float()/8)
    other = dict(record, inp=dict(record["inp"], intent_vec=vec))
    with v2.HS.bf16_modules(bf16_nets, vec.device, model):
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


def adapter_objective(model, records, utility, informative=None, min_u_spread=.05, *, bf16_nets=False):
    top = utility == utility.amax(1, keepdim=True)
    spread = utility.amax(1)-utility.amin(1)
    eligible = utility.isfinite().all(1) & (spread >= min_u_spread) & (top.sum(1) == 1)
    if informative is not None:
        eligible &= informative
    if not bool(eligible.any()):
        return 0., 0.
    winners = top & eligible[:, None]
    losses, kls = [], []
    with v2.HS.bf16_modules(bf16_nets, utility.device, model):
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


def _slice_groups_view(g, sl, *, clone=False):
    def _sel(t):
        out = t[sl]
        return out.clone() if clone else out
    return v2.GR.Groups(*(_sel(getattr(g, f.name)) for f in fields(v2.GR.Groups)))


def _slice_axes_view(axes, sl, *, clone=False):
    def _sel(t):
        out = t[sl]
        return out.clone() if clone else out
    return v2.FR.Axes(_sel(axes.cx), _sel(axes.cz), _sel(axes.heading), {k: _sel(v) for k, v in axes.field.items()})


def _slice_ctx(ctx, sl, *, clone=False):
    def _sel(t):
        out = t[sl]
        return out.clone() if clone else out
    return v2.ONN.Ctx(
        _sel(ctx.raw),
        _slice_axes_view(ctx.axes, sl, clone=clone),
        _slice_groups_view(ctx.groups, sl, clone=clone),
        _sel(ctx.slot),
        _sel(ctx.own),
        _sel(ctx.enemy),
        _sel(ctx.J),
    )


def _slice_dict_tensors(d, sl, batch_size, *, clone=False):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == batch_size:
            t = v[sl]
            out[k] = t.clone() if clone else t
        else:
            out[k] = v
    return out


def _slice_order(order, sl, *, clone=False):
    if torch.is_tensor(order):
        t = order[sl]
        return t.clone() if clone else t
    return order


def _concat_groups(g_a, g_b):
    return v2.GR.Groups(*(torch.cat((getattr(g_a, f.name), getattr(g_b, f.name)), dim=0) for f in fields(v2.GR.Groups)))


def _make_campaign_tracker(roll, args):
    if shared.stall_kwargs(args)["disable_stall_termination"]:
        return shared.campaign_tracker(roll)
    return shared.campaign_tracker(roll, disable_stall_termination=False)


def _build_rollout(rt, spec, *, check_parcels):
    args = rt.args
    return v2.HS.HybridRollout(
        spec, rt.op, rt.tac, rt.P, args.device, stage3_intent=True,
        rel_backbone=rt.bb, rel_mix=1., check_parcels=check_parcels,
        wave1_retreat_safe=rt.flags["wave1_retreat_safe"],
        disable_assault_fill=rt.flags["disable_assault_fill"],
        bf16_nets=bool(getattr(args, "bf16_nets", False)), poll_every=5,
        **shared.stall_kwargs(args),
    )


def can_joint_val_train(rt, next_iteration, forks=FORKS):
    args = rt.args
    if not bool(getattr(args, "joint_val_train", True)):
        return False
    if next_iteration > args.iters:
        return False
    if len(rt.val) != 1:
        return False
    if bool(getattr(args, "train_t4_adapter", False)):
        return False
    if (rt.P.sim.get("noise") or {}).get("blows"):
        return False
    if not bool(getattr(args, "val_mixed_maps", True)):
        return False
    sec = forks[(next_iteration - 1) % len(forks)]
    if args.smoke and args.branch_max_sec is not None and (sec + args.branch_max_sec) < args.max_sec:
        return False
    return True


def _finalize_bank(
    out_tr, inputs_tr, ctx_tr, order_tr, u, distinct, destroy_tr, trend_tr, args, sec, iteration,
    *, clone=False, clone_inputs=None, coord_has_adapter=None,
):
    print(f"fork={sec} parents={len(u)} spread={float((u.amax(1)-u.amin(1)).mean()):.4f}", flush=True)
    mask = shared.informative(u, distinct, args, sec)
    if iteration == 0:
        winners, unique = atomic_winners(out_tr["stage3"]["atomic"].view_as(u)[mask], u[mask])
        print(f"first_fork={sec} informative={int(mask.sum())} "
              f"tied={int((~unique).sum())} "
              f"unique_winners={[(winners[unique] == i).sum().item() for i in range(4)]}", flush=True)
    if not bool(mask.any()):
        return None
    behavior_atomic_lp = _atomic_lp_table(out_tr)
    n_tr_k = u.numel()
    do_clone_inputs = clone if clone_inputs is None else clone_inputs
    act = {k: (v.clone() if clone and torch.is_tensor(v) else v) for k, v in out_tr["act"].items()}
    stage3 = {k: (v.clone() if clone and torch.is_tensor(v) else v) for k, v in out_tr["stage3"].items()}
    return dict(
        mask=mask,
        inputs=_slice_dict_tensors(inputs_tr, slice(None), n_tr_k, clone=True) if do_clone_inputs else inputs_tr,
        ctx=_slice_ctx(ctx_tr, slice(None), clone=True) if do_clone_inputs else ctx_tr,
        order=_slice_order(order_tr, slice(None), clone=True) if do_clone_inputs else order_tr,
        act=act,
        stage3=stage3,
        utility=u.clone() if clone else u,
        destroy=destroy_tr.clone() if clone else destroy_tr,
        trend=trend_tr.clone() if clone else trend_tr,
        behavior_lp=out_tr["lp"].detach().clone() if clone else out_tr["lp"].detach(),
        behavior_atomic_lp=(behavior_atomic_lp.detach().clone() if clone else behavior_atomic_lp.detach())
        if behavior_atomic_lp is not None else None,
        coord_has_adapter=coord_has_adapter,
        records=[],
    )


def _attach_val_parcel_audit(roll, val_mask):
    """Audit parcels and engine contracts strictly on `val_mask` rows without retaining reference cycles."""
    roll._val_audit_mask = val_mask
    roll_ref = weakref.ref(roll)
    is_apply_method = inspect.ismethod(roll.apply_op) and roll.apply_op.__self__ is roll
    orig_apply_op = roll.apply_op.__func__ if is_apply_method else roll.apply_op
    is_ens_method = inspect.ismethod(roll.ensure_initial_deployment) and roll.ensure_initial_deployment.__self__ is roll
    orig_ensure = roll.ensure_initial_deployment.__func__ if is_ens_method else roll.ensure_initial_deployment

    def _filter_parcel(parcel, mask):
        if parcel is None or not parcel.bi.numel():
            return None
        keep = mask[parcel.bi]
        if not bool(keep.any()):
            return None
        return v2.HS.PC.Parcel(*(getattr(parcel, f.name)[keep] for f in fields(v2.HS.PC.Parcel)))

    def _audit_apply_op(new, task, moved, raw, *, done_eff=None, stage3_action=None):
        r = roll_ref()
        if r is None:
            return None
        if is_apply_method:
            parcels, idx = orig_apply_op(r, new, task, moved, raw, done_eff=done_eff, stage3_action=stage3_action)
        else:
            parcels, idx = orig_apply_op(new, task, moved, raw, done_eff=done_eff, stage3_action=stage3_action)
        m = r._val_audit_mask
        if m is not None:
            if idx.numel():
                val_parcels = _filter_parcel(parcels, m)
                if val_parcels is not None:
                    errs = v2.HS.PC.check(raw, val_parcels, v2.HS.OEN.field_dict(r.axes, None))
                    r.parcels += len(errs)
                    bad = sum(bool(e) for e in errs)
                    if bad and r.engine.stage3_intent:
                        for row, errors in enumerate(errs):
                            if errors:
                                bi, gid = int(val_parcels.bi[row]), int(val_parcels.group[row])
                                atomic = int(stage3_action["atomic"][bi]) if stage3_action is not None else None
                                print(f"Stage 3 parcel sec={r.sec} battle={bi} group={gid} atomic={atomic} "
                                      f"members={val_parcels.mine[row].nonzero().flatten().tolist()} errors={errors}",
                                      flush=True)
                    r.parcel_errors += bad
            d_eff = r.last_done_eff if done_eff is None else done_eff
            has_pre_attr = hasattr(r.engine, "_last_pre_widen_parcels")
            pre_saved = getattr(r.engine, "_last_pre_widen_parcels", None)
            if has_pre_attr and pre_saved is not None:
                r.engine._last_pre_widen_parcels = _filter_parcel(pre_saved, m)
            try:
                r.engine.record_audit(raw, v2.HS.OEN.field_dict(r.axes, None), is_t0=False, live_mask=(~d_eff) & m)
            finally:
                if has_pre_attr:
                    r.engine._last_pre_widen_parcels = pre_saved
            r.audit_errors = int(r.engine.audit_errors)
            r.contract_errors = int(getattr(r.engine, "contract_errors", 0))
            r.keep_drift_episodes = int(getattr(r.engine, "keep_drift_episodes", 0))
            r.audit_issues = list(r.engine.audit_issues)
        return parcels, idx

    def _audit_ensure(raw, done_eff):
        r = roll_ref()
        if r is None:
            return None
        had_axes = r.axes is not None
        out = orig_ensure(r, raw, done_eff) if is_ens_method else orig_ensure(raw, done_eff)
        m = r._val_audit_mask
        if not had_axes and m is not None and r.axes is not None:
            r.engine.record_audit(raw, v2.HS.OEN.field_dict(r.axes, None), is_t0=True, live_mask=(~done_eff) & m)
            r.audit_errors = int(r.engine.audit_errors)
            r.contract_errors = int(getattr(r.engine, "contract_errors", 0))
            r.keep_drift_episodes = int(getattr(r.engine, "keep_drift_episodes", 0))
            r.audit_issues = list(r.engine.audit_issues)
        return out

    roll.apply_op = _audit_apply_op
    roll.ensure_initial_deployment = _audit_ensure
    return roll


@torch.no_grad()
def joint_validate_and_collect(rt, next_iteration, forks=FORKS):
    """Execute validation for `next_iteration - 1` and collect for `next_iteration` in one joint rollout."""
    if not can_joint_val_train(rt, next_iteration, forks=forks):
        return None
    args = rt.args
    iteration = next_iteration - 1
    sec = forks[iteration % len(forks)]
    end = args.max_sec
    if args.smoke and args.branch_max_sec is not None:
        end = min(end, sec + args.branch_max_sec)
    tr_entries = next(rt.train)
    val_entries, val_bid, _ = rt.val[0]
    spec_tr = rt._batch_spec(tr_entries, val_bid=None)
    spec_val = rt._batch_spec(val_entries, val_bid=val_bid)
    rt._plan_spec(tr_entries, spec_tr, k=1)
    rt._plan_spec(val_entries, spec_val, k=1)
    b_tr, b_val = int(spec_tr["st"].B), int(spec_val["st"].B)
    rt.val_counts = torch.zeros(4, dtype=torch.long, device=args.device)
    rt.val_coord = torch.zeros((2, 10), dtype=torch.long, device=args.device)
    try:
        # Defensive fallback if N or bounds differ (keeps already-built specs without re-advancing rt.bid).
        if (spec_tr["st"].N != spec_val["st"].N
                or spec_tr["st"].bounds != spec_val["st"].bounds
                or spec_tr["st"].device != spec_val["st"].device):
            roll_val = _build_rollout(rt, spec_val, check_parcels=True)
            trk_val = _make_campaign_tracker(roll_val, args)
            u_val = rt.advance(roll_val, trk_val, args.max_sec)
            rt._pending_val_end = shared._val_end_stats(trk_val)
            val_macro = rt._finish_val_metrics(u_val, getattr(roll_val, "mission_destroy", roll_val.destroy))
            rt.val_counts = rt.val_coord = None
            root = _build_rollout(rt, spec_tr, check_parcels=bool(getattr(args, "check_parcels_train", False)))
            try:
                bank = _collect_from_root(rt, root, sec, iteration, end)
            except RuntimeError as exc:
                bank = shared._DeferredCollectError(exc)
            return val_macro, bank

        check_parcels_train = bool(getattr(args, "check_parcels_train", False))
        spec_joint = shared.concat_specs(spec_tr, spec_val)
        roll_joint = _build_rollout(rt, spec_joint, check_parcels=check_parcels_train)
        trk_joint = _make_campaign_tracker(roll_joint, args)
        dev = roll_joint.device
        # Phase A: sec = 0 .. fork on B_tr + B_val (masked validation hook records val rows only).
        val_mask_a = torch.cat((
            torch.zeros(b_tr, dtype=torch.bool, device=dev),
            torch.ones(b_val, dtype=torch.bool, device=dev),
        ))
        if not check_parcels_train:
            _attach_val_parcel_audit(roll_joint, val_mask_a)
        rt.advance(roll_joint, trk_joint, sec, terminal=False, val_mask=val_mask_a)

        # Phase B: fork split, proposals on train rows only, greedy op_net on val rows only.
        live_tr = (~trk_joint.frozen[:b_tr]).nonzero(as_tuple=True)[0].tolist()
        tasks = getattr(roll_joint, "mission_destroy", roll_joint.destroy)[live_tr]
        need_both = sec <= 150
        if not live_tr or (need_both and not (tasks.any() and (~tasks).any())):
            deferred_err = None
            if sec <= 60 and args.fail_on_dead_early_forks:
                deferred_err = shared._DeferredCollectError(RuntimeError(f"No balanced live forks at {sec}"))
            val_indices = list(range(b_tr, b_tr + b_val))
            roll_val = roll_joint.gather(val_indices)
            trk_val = trk_joint.gather(val_indices)
            del roll_joint, trk_joint
            roll_val.check_parcels = True
            roll_val._val_audit_mask = None
            u_val = rt.advance(roll_val, trk_val, args.max_sec, terminal=True)
            rt._pending_val_end = shared._val_end_stats(trk_val)
            val_macro = rt._finish_val_metrics(u_val, getattr(roll_val, "mission_destroy", roll_val.destroy))
            del roll_val, trk_val
            return val_macro, deferred_err

        indices = [i for i in live_tr for _ in range(args.K)] + list(range(b_tr, b_tr + b_val))
        n_tr_k = len(live_tr) * args.K
        n_tot = n_tr_k + b_val
        roll, trk = roll_joint.gather(indices), trk_joint.gather(indices)
        del roll_joint, trk_joint
        val_mask_c = torch.cat((
            torch.zeros(n_tr_k, dtype=torch.bool, device=dev),
            torch.ones(b_val, dtype=torch.bool, device=dev),
        ))
        if not check_parcels_train:
            _attach_val_parcel_audit(roll, val_mask_c)

        raw = roll.seer.peek(roll.st)
        roll.push_history_once(raw)
        if roll.op_step_idx == 0:
            roll.groups.age[roll.groups.on] = roll.op_every
        fin_pre, _, _ = v2.OP_T._battle_done_and_winner(roll.st)
        done_pre = roll.term_paid | fin_pre | roll.stalled | roll.st.done
        roll.escalate_attacker(raw, sec, live_mask=~done_pre)
        roll.groups.drop_dead(raw)
        inputs = roll._build_op_input(raw, sec)
        ctx = v2.ONN.ctx_of(inputs, raw, roll.axes, roll.groups)
        order = v2.HR.cyclic_g_order(roll.op_step_idx, roll.G, roll.groups.on)

        tr_sl = slice(None, n_tr_k)
        val_sl = slice(n_tr_k, None)
        inputs_tr = _slice_dict_tensors(inputs, tr_sl, n_tot)
        ctx_tr = _slice_ctx(ctx, tr_sl)
        order_tr = _slice_order(order, tr_sl)
        tr_view = SimpleNamespace(
            groups=_slice_groups_view(roll.groups, tr_sl),
            op_net=roll.op_net,
            bf16_nets=bool(getattr(roll, "bf16_nets", False)),
            device=roll.device,
        )
        tr_coord_has_adapter = getattr(args, "coord_has_adapter", None)
        try:
            out_tr = proposals(tr_view, inputs_tr, ctx_tr, order_tr, args.K, iteration,
                               sample_inherit_speed=getattr(args, "sample_inherit_speed", False),
                               coord_has_adapter=tr_coord_has_adapter)
        except RuntimeError as exc:
            val_indices = list(range(n_tr_k, n_tot))
            roll_val = roll.gather(val_indices)
            trk_val = trk.gather(val_indices)
            del roll, trk, inputs, inputs_tr, ctx, ctx_tr, order, order_tr, tr_view
            roll_val.check_parcels = True
            roll_val._val_audit_mask = None
            u_val = rt.advance(roll_val, trk_val, args.max_sec, terminal=True)
            rt._pending_val_end = shared._val_end_stats(trk_val)
            val_macro = rt._finish_val_metrics(u_val, getattr(roll_val, "mission_destroy", roll_val.destroy))
            del roll_val, trk_val
            return val_macro, shared._DeferredCollectError(exc)

        inputs_val = _slice_dict_tensors(inputs, val_sl, n_tot)
        ctx_val = _slice_ctx(ctx, val_sl)
        order_val = _slice_order(order, val_sl)
        val_coord_has_adapter = v2.HS.INT.effective_coord_has_adapter(roll.op_net, roll.tac_net)
        with v2.HS.bf16_modules(bool(getattr(roll, "bf16_nets", False)), roll.device, roll.op_net):
            out_val, _ = roll.op_net(
                inputs_val, ctx_val, greedy=True,
                verbs_open=v2.HR.HYBRID_VERBS_OPEN, max_changes=v2.HR.HYBRID_MAX_CHANGES,
                g_order=order_val, stage3_intent=True, return_aux=False,
                coord_has_adapter=val_coord_has_adapter,
            )
        out_val = v2.HS._to_fp32(out_val)

        fin_now, _, _ = v2.OP_T._battle_done_and_winner(roll.st)
        done_eff_val = (roll.term_paid[val_sl] | fin_now[val_sl] | roll.stalled[val_sl] | roll.st.done[val_sl])
        own_live_val = ctx_val.own.any(1)
        val_view = SimpleNamespace(
            last_done_eff=done_eff_val,
            destroy=roll.destroy[val_sl],
            mission_destroy=getattr(roll, "mission_destroy", roll.destroy)[val_sl],
            engine=SimpleNamespace(intents=roll.engine.intents[val_sl]),
        )
        rt._record_val_op(val_view, out_val, own_live_val, done_eff_val)
        task_val = out_val["task"] & (~done_eff_val & own_live_val)[:, None]

        new_joint = _concat_groups(out_tr["new"], out_val["new"])
        task_joint = torch.cat((out_tr["task"], task_val), dim=0)
        moved_joint = torch.cat((out_tr["moved"], out_val["moved"]), dim=0)
        stage3_joint = {k: torch.cat((out_tr["stage3"][k], out_val["stage3"][k]), dim=0) for k in out_tr["stage3"]}
        done_eff_joint = torch.cat((torch.zeros(n_tr_k, dtype=torch.bool, device=dev), done_eff_val), dim=0)
        roll.apply_op(new_joint, task_joint, moved_joint, raw, done_eff=done_eff_joint, stage3_action=stage3_joint)

        states = roll.engine.intents[:n_tr_k]
        distinct = torch.tensor([any(s != states[i] for s in states[i+1:i+args.K])
                                 for i in range(0, len(states), args.K)], device=dev)
        roll.skip_op_once = True

        # Clone train slices before Phase C drops the rollout so replay never pins full val storage.
        bank_inputs = _slice_dict_tensors(inputs_tr, slice(None), n_tr_k, clone=True)
        bank_ctx = _slice_ctx(ctx_tr, slice(None), clone=True)
        bank_order = _slice_order(order_tr, slice(None), clone=True)
        del inputs, inputs_tr, inputs_val, ctx, ctx_tr, ctx_val, order, order_tr, order_val

        # Phase C: sec = fork .. trend_end (no compaction, Trends tracks [:n_tr_k]), then trend_end .. end (compactable).
        trends = Trends(roll, n_rows=n_tr_k)
        trend_end = min(end, sec + 180)
        if roll.sec < trend_end:
            rt.advance(roll, trk, trend_end, terminal=trend_end >= end, observe=trends, val_mask=val_mask_c)
        full_u = (rt.advance(roll, trk, end, terminal=True, observe=None, val_mask=val_mask_c)
                  if roll.sec < end else trk.u_term)
        rt._pending_val_end = shared._val_end_stats(trk, sl=val_sl)
        val_macro = rt._finish_val_metrics(full_u[val_sl], getattr(roll, "mission_destroy", roll.destroy)[val_sl])
        u_tr = full_u[:n_tr_k].view(-1, args.K)
        try:
            bank = _finalize_bank(
                out_tr, bank_inputs, bank_ctx, bank_order, u_tr, distinct,
                getattr(roll, "mission_destroy", roll.destroy)[:n_tr_k:args.K], trends.targets(roll, trk)[::args.K],
                args, sec, iteration, clone=True, clone_inputs=False,
                coord_has_adapter=tr_coord_has_adapter,
            )
        except Exception as exc:
            bank = shared._DeferredCollectError(exc)
        del roll, trk, trends
        return val_macro, bank
    finally:
        rt.val_counts = rt.val_coord = None


@torch.no_grad()
def _collect_from_root(rt, root, sec, iteration, end):
    args = rt.args
    tracker = _make_campaign_tracker(root, args)
    rt.advance(root, tracker, sec, terminal=False)
    live = (~tracker.frozen).nonzero(as_tuple=True)[0].tolist()
    tasks = getattr(root, "mission_destroy", root.destroy)[live]
    need_both = sec <= 150
    if not live or (need_both and not (tasks.any() and (~tasks).any())):
        if sec <= 60 and args.fail_on_dead_early_forks:
            raise RuntimeError(f"No balanced live forks at {sec}")
        return None
    indices = [i for i in live for _ in range(args.K)]
    roll, trk = root.gather(indices), tracker.gather(indices)
    raw = roll.seer.peek(roll.st)
    roll.push_history_once(raw)
    if roll.op_step_idx == 0:
        roll.groups.age[roll.groups.on] = roll.op_every
    fin_pre, _, _ = v2.OP_T._battle_done_and_winner(roll.st)
    done_pre = roll.term_paid | fin_pre | roll.stalled | roll.st.done
    roll.escalate_attacker(raw, sec, live_mask=~done_pre)
    roll.groups.drop_dead(raw)
    inputs = roll._build_op_input(raw, sec)
    ctx = v2.ONN.ctx_of(inputs, raw, roll.axes, roll.groups)
    order = v2.HR.cyclic_g_order(roll.op_step_idx, roll.G, roll.groups.on)
    tr_coord_has_adapter = getattr(args, "coord_has_adapter", None)
    out = proposals(roll, inputs, ctx, order, args.K, iteration,
                    sample_inherit_speed=getattr(args, "sample_inherit_speed", False),
                    coord_has_adapter=tr_coord_has_adapter)
    roll.apply_op(out["new"], out["task"], out["moved"], raw, stage3_action=out["stage3"])
    # Compare committed orders, ignoring sampled fields masked by KEEP.
    states = roll.engine.intents
    distinct = torch.tensor([any(s != states[i] for s in states[i+1:i+args.K])
                             for i in range(0, len(states), args.K)], device=roll.destroy.device)
    roll.skip_op_once = True
    trends = Trends(roll)
    trend_end = min(end, sec + 180)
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
    if roll.sec < trend_end:
        rt.advance(roll, trk, trend_end, terminal=trend_end >= end, observe=trends)
    u = (rt.advance(roll, trk, end, terminal=True, observe=None)
         if roll.sec < end else trk.u_term).view(-1, args.K)
    print(f"fork={sec} parents={len(live)} spread={float((u.amax(1)-u.amin(1)).mean()):.4f}", flush=True)
    mask = shared.informative(u, distinct, args, sec)
    if iteration == 0:
        # The atomic auxiliary loss uses only informative parents with a unique best branch.
        winners, unique = atomic_winners(out["stage3"]["atomic"].view_as(u)[mask], u[mask])
        print(f"first_fork={sec} informative={int(mask.sum())} "
              f"tied={int((~unique).sum())} "
              f"unique_winners={[(winners[unique] == i).sum().item() for i in range(4)]}", flush=True)
    if not bool(mask.any()):
        return None
    behavior_atomic_lp = _atomic_lp_table(out)
    return dict(mask=mask, inputs=inputs, ctx=ctx, order=order, act=out["act"], stage3=out["stage3"],
                utility=u, destroy=getattr(roll, "mission_destroy", roll.destroy)[::args.K], trend=trends.targets(roll, trk)[::args.K],
                behavior_lp=out["lp"].detach(),
                behavior_atomic_lp=behavior_atomic_lp.detach() if behavior_atomic_lp is not None else None,
                coord_has_adapter=tr_coord_has_adapter,
                records=list(winning_records(records, u, mask)))


@torch.no_grad()
def collect(rt, sec, iteration=0):
    args = rt.args
    # Declare the matched mission clock before deployment, including for the
    # strategist. Only a genuine terminal or this deadline can produce a label.
    end = args.max_sec
    if args.smoke and args.branch_max_sec is not None:
        end = min(end, sec+args.branch_max_sec)
    root = rt.start(next(rt.train))[0]
    return _collect_from_root(rt, root, sec, iteration, end)


def replay(model, bank, *, bf16_nets=False, coord_has_adapter=None):
    dev = next(model.parameters()).device
    with v2.HS.bf16_modules(bf16_nets, dev, model):
        out, _ = model(bank["inputs"], bank["ctx"], act=bank["act"], stage3_action=bank["stage3"],
                       greedy=True, stage3_intent=True, strict_given=True, collect_kl=True,
                       coord_has_adapter=coord_has_adapter,
                       verbs_open=v2.HR.HYBRID_VERBS_OPEN, max_changes=v2.HR.HYBRID_MAX_CHANGES,
                       g_order=bank["order"])
    if bool(out["masked_given"].any()) or not bool(torch.isfinite(out["lp"]).all()):
        raise RuntimeError("Illegal or nonfinite Stage 3 replay")
    return out


COORD_FIELDS = ("effect", "sync", "lead", "speed")


def resolve_coord_init_inherit(value, legacy_op_source: bool) -> float:
    if value is None:
        return 2.5 if legacy_op_source else 0.0
    return float(value)


@torch.no_grad()
def init_coord_inherit(rt, prior):
    if not prior:
        return
    if not rt.legacy_op_source:
        raise ValueError("--coord-init-inherit requires a legacy Stage 2 O2 checkpoint")
    coord = rt.op.stage3.coord
    if coord.weight.count_nonzero() or coord.bias.count_nonzero():
        raise ValueError("Refusing to overwrite an initialized coordination head")
    for bias in coord.bias.split((5, v2.GR.GMAX+2, 14, 3)):
        bias[0].fill_(prior)


def coord_counts_tensor(roll, out, own_live):
    """Count live group orders, zeros, and deviations from executing all residuals as zero on-device."""
    use = out["task"] & (~roll.last_done_eff & own_live)[:, None]
    act, new, action = out["act"], out["new"], out["stage3"]
    effect, sync, lead, speed = (action[key] for key in COORD_FIELDS)
    B, G = use.shape
    dev = use.device
    parent_partner = [[-1] * G for _ in range(B)]
    parent_time = [[0.0] * G for _ in range(B)]
    pace_ids = {"WALK": 0, "RUN": 1}
    parent_pace = [[0] * G for _ in range(B)]
    for b, old in enumerate(roll.engine.intents):
        for gid, parent in old.items():
            if 0 <= gid < G:
                parent_partner[b][gid] = int(parent.sync_to)
                parent_time[b][gid] = float(parent.t_effect)
                pid = pace_ids.get(parent.pace)
                if pid is None:
                    pid = len(pace_ids)
                    pace_ids[parent.pace] = pid
                parent_pace[b][gid] = pid
    partner_t = torch.tensor(parent_partner, dtype=torch.long, device=dev)
    time_t = torch.tensor(parent_time, dtype=torch.float64, device=dev)
    pace_t = torch.tensor(parent_pace, dtype=torch.long, device=dev)
    partner_ok = (partner_t >= 0) & (partner_t < G) & new.on.gather(1, partner_t.clamp(0, max(0, G - 1)))
    partner = torch.where(partner_ok, partner_t, torch.full_like(partner_t, -1))
    # DC.PACES = ("any", "slow", "fast") -> (parent.pace, "WALK"=0, "RUN"=1)
    pc, pace = act["pace"], new.pace
    pc_res = torch.where(pc == 0, pace_t, (pc == 2).long())
    pace_res = torch.where(pace == 0, pace_t, (pace == 2).long())
    changed_verb = act["verb"] != new.verb
    changed_sync = (sync != 0) & ((sync - 2) != partner)
    changed_lead = (lead != 0) & (((lead - 1) * 15).to(torch.float64) != time_t)
    changed_pace = pc_res != pace_res
    per_bg = torch.stack((
        use,
        use & (effect == 0),
        use & (sync == 0),
        use & (lead == 0),
        use & (speed == 0),
        use & changed_verb,
        use & changed_sync,
        use & changed_lead,
        use & changed_pace,
        use & (pc != pace),
    ), dim=-1).long().sum(dim=1)
    d_mask = getattr(roll, "mission_destroy", roll.destroy).bool()[:, None].long()
    hold_c = (per_bg * (1 - d_mask)).sum(dim=0)
    dest_c = (per_bg * d_mask).sum(dim=0)
    return torch.stack((hold_c, dest_c), dim=0)


def coord_counts(roll, out, own_live):
    """Count live group orders, zeros, and deviations from executing all residuals as zero."""
    return coord_counts_tensor(roll, out, own_live).tolist()


class OperativeRuntime(shared.Runtime):
    val_counts = None
    val_coord = None

    def _record_val_op(self, roll, out, own_live, frozen, mask=None):
        use_rows = (~frozen & own_live) if mask is None else (mask & ~frozen & own_live)
        atomic = out["stage3"]["atomic"]
        self.val_counts.add_((F.one_hot(atomic, 4) * use_rows[:, None]).sum(0))
        coord_live = own_live if mask is None else (own_live & mask)
        self.val_coord.add_(coord_counts_tensor(roll, out, coord_live))

    _pending_val_end = None

    def _finish_val_metrics(self, u, destroy):
        macro = v2._val_macro(float(u.mean()), float(u[~destroy].mean()), float(u[destroy].mean()))
        val_end = self._pending_val_end
        self._pending_val_end = None
        if val_end is not None:
            shared._log_val_end(val_end)
        packed = torch.cat((self.val_counts, self.val_coord.reshape(-1))).tolist()
        counts = packed[:4]
        val_coord = (packed[4:14], packed[14:24])
        reforms = dict(zip(("SPLIT", "TRANSFER", "SWAP"), counts[1:]))
        rate = sum(reforms.values()) / max(1, sum(counts))
        print(f"val_reform_rate={rate:.2%} val_reforms={reforms}", flush=True)
        for task, row in zip(("hold", "destroy"), val_coord, strict=True):
            n = row[0]
            rates = [round(x/n, 6) if n else None for x in row[1:]]
            print(f"val_coord task={task} orders={n} fields={COORD_FIELDS} "
                  f"zero_frac={rates[:4]} changed_frac={dict(zip(COORD_FIELDS[:3], rates[4:7]))} "
                  f"raw_t4_pace_changed_frac={rates[8]} resolved_intent_speed_changed_frac={rates[7]}",
                  flush=True)
        return macro

    def advance(self, roll, tracker, end, *, val_mask=None, **kwargs):
        if self.val_counts is None:
            return super().advance(roll, tracker, end, **kwargs)
        mask = val_mask

        def on_compact(part, compacted, rows):
            nonlocal tracker, roll, mask
            had_val_audit = getattr(roll, "_val_audit_mask", None) is not None
            tracker, roll = part, compacted
            if mask is not None:
                mask = mask[rows]
            if had_val_audit and mask is not None:
                _attach_val_parcel_audit(compacted, mask)

        def count_tick(module, inputs, output):
            done_eff = getattr(roll, "last_done_eff", None)
            frozen = tracker.frozen if done_eff is None else (tracker.frozen | done_eff)
            self._record_val_op(roll, output[0], inputs[1].own.any(1), frozen, mask=mask)

        with roll.op_net.register_forward_hook(count_tick):
            return super().advance(roll, tracker, end, on_compact=on_compact, **kwargs)

    def validate(self):
        self.val_counts = torch.zeros(4, dtype=torch.long, device=self.args.device)
        self.val_coord = torch.zeros((2, 10), dtype=torch.long, device=self.args.device)
        try:
            scores, tasks, end_stats = [], [], []
            for entries, bid, _ in self.val:
                roll = self.start(entries, val_bid=bid)[0]
                trk = _make_campaign_tracker(roll, self.args)
                scores.append(self.advance(roll, trk, self.args.max_sec))
                tasks.append(getattr(roll, "mission_destroy", roll.destroy))
                end_stats.append(shared._val_end_stats(trk))
            self._pending_val_end = end_stats
            return self._finish_val_metrics(torch.cat(scores), torch.cat(tasks))
        finally:
            self._pending_val_end = None
            self.val_counts = self.val_coord = None


def optimizer(op, tac, args):
    head_extra = list(op.stage3_head_parameters())
    coupled = list(op.stage3_coupled_parameters())
    if args.train_t4_adapter:
        head_extra.extend(tac.intent_adapter.requires_grad_(True).parameters())
    return torch.optim.AdamW([
        dict(params=list(op.legacy_parameters()), lr=args.lr, budget_idx=0),
        dict(params=head_extra, lr=args.lr * args.s3_lr_mult, budget_idx=1),
        dict(params=coupled, lr=args.lr * min(args.s3_lr_mult, 3.0), budget_idx="both"),
    ])


def atomic_winners(kinds, u):
    winner = kinds.gather(1, u.argmax(1, keepdim=True)).squeeze(1)
    unique = (u == u.amax(1, keepdim=True)).sum(1) == 1
    return winner, unique


def _atomic_lp_table(kl_steps_or_out):
    steps = kl_steps_or_out["kl_steps"] if isinstance(kl_steps_or_out, dict) else kl_steps_or_out
    for name, scores, _ in steps:
        if name == "atomic":
            return scores.float().log_softmax(-1)
    return None


def bank_policy(out, bank, atomic_ce_weight: float = 0.0):
    """Two-level CRN preference with unified per-parent scale and Simpson's-paradox-free atomic odds."""
    u, mask = bank["utility"], bank["mask"]
    n_parents, k = u.shape
    cur_table = _atomic_lp_table(out["kl_steps"])
    if cur_table is None:
        raise RuntimeError("bank_policy requires collect_kl=True ('atomic' step in out['kl_steps'])")
    beh_table = bank.get("behavior_atomic_lp")
    if beh_table is None and "collect_o2" in bank:
        beh_table = _atomic_lp_table(bank["collect_o2"])
    if beh_table is None and "start" in bank:
        beh_table = _atomic_lp_table(bank["start"])
    if beh_table is None:
        beh_table = cur_table.detach()
    else:
        beh_table = beh_table.detach().float()
    kinds_all = bank["stage3"]["atomic"]
    cur_atomic_lp = cur_table.gather(-1, kinds_all.unsqueeze(-1)).squeeze(-1)
    beh_atomic_lp = beh_table.gather(-1, kinds_all.unsqueeze(-1)).squeeze(-1)
    # Single denominator per parent avoids the 4x KEEP vs REFORM step-size bias.
    scale = out["n_choices"].view(n_parents, k).float().mean(dim=1, keepdim=True).clamp_min(1.0)
    delta_other = (((out["lp"].float() - cur_atomic_lp)
                    - (bank["behavior_lp"].float() - beh_atomic_lp)).view(n_parents, k) / scale)[mask]
    u_m = u[mask]
    destroy_m = bank["destroy"][mask]
    loss_other = shared.preference(delta_other, u_m, destroy_m)
    # Compare each proposed REFORM kind directly against the best NONE outcome (max of KEEP/MOVE),
    # eliminating spurious REFORM gradient when KEEP loses to MOVE and REFORM ties MOVE.
    kinds_m = kinds_all.view(n_parents, k)[mask]
    scale_m = scale[mask]
    none_mask = kinds_m == 0
    ref_mask = kinds_m > 0
    has_none = none_mask.any(dim=1, keepdim=True)
    pair_valid = ref_mask & has_none
    if bool(pair_valid.any()):
        u_none = torch.where(has_none, u_m.masked_fill(~none_mask, float("-inf")).amax(dim=1, keepdim=True),
                             torch.zeros_like(u_m[:, :1]))
        cur_m = cur_table.view(n_parents, k, -1)[mask]
        beh_m = beh_table.view(n_parents, k, -1)[mask]
        cur_ref = cur_m.gather(-1, kinds_m.unsqueeze(-1)).squeeze(-1)
        beh_ref = beh_m.gather(-1, kinds_m.unsqueeze(-1)).squeeze(-1)
        d_pair = ((cur_ref - beh_ref) - (cur_m[:, :, 0] - beh_m[:, :, 0])) / scale_m
        p_pair = torch.sigmoid((u_m - u_none) / 0.25)
        pair_loss = -(p_pair * F.logsigmoid(5.0 * d_pair) + (1.0 - p_pair) * F.logsigmoid(-5.0 * d_pair))
        per_scene_atom = (pair_loss * pair_valid).sum(dim=1) / pair_valid.sum(dim=1).clamp_min(1)
        has_ref = pair_valid.any(dim=1)
        loss_atomic = torch.stack([per_scene_atom[m & has_ref].mean()
                                   for m in (destroy_m, ~destroy_m) if (m & has_ref).any()]).mean()
    else:
        loss_atomic = loss_other.new_zeros(())
    loss = loss_other + loss_atomic
    if not atomic_ce_weight:
        return loss
    # Optional direct kind label for unique terminal winners.
    atomic = next(x for name, x, _ in out["kl_steps"] if name == "atomic")
    winner, unique = atomic_winners(kinds_m, u_m)
    ce = F.cross_entropy(atomic[::k][mask], winner, reduction="none")
    return loss + atomic_ce_weight * (ce*unique).sum()/unique.sum().clamp_min(1)


def head_kl(current, legacy, start, mask, kl_mode: str = "max"):
    """Per-head KL aggregated for each budget, evaluated on the same teacher-forced prefixes."""
    if kl_mode not in ("max", "mean"):
        raise ValueError(f"Unsupported kl_mode={kl_mode!r}")
    thresh = v2.ONN.NEG * 0.5
    totals = {}
    for (name, x, used), old, initial in zip(current, legacy, start, strict=True):
        tag, y, valid = old if name in v2.ONN.HEADS else initial
        if tag != name:
            raise RuntimeError("Misaligned KL prefixes")
        n_valid = ((x > thresh) & (y > thresh)).sum(-1)
        keep = used & valid & (n_valid > 1) & mask.repeat_interleave(used.numel()//len(mask)).view_as(used)
        lp = x.float().log_softmax(-1)
        div = (lp.exp()*(lp-y.float().log_softmax(-1))).sum(-1)
        pair = torch.stack(((div*keep).sum(), keep.sum()))
        totals[name] = totals.get(name, 0.) + pair
    zero = current[0][1].new_zeros(())
    budgets = [[], []]
    for name, (total, count) in totals.items():
        if kl_mode == "mean" and not bool(count > 0):
            continue
        budgets[int(name not in v2.ONN.HEADS)].append(total/count.clamp_min(1))
    agg = (lambda xs: torch.stack(xs).mean()) if kl_mode == "mean" else (lambda xs: torch.stack(xs).amax())
    return torch.stack([agg(xs) if xs else zero for xs in budgets])


def replay_epochs(rt, opt, ref, banks):
    args = rt.args
    kl_mode = getattr(args, "kl_mode", "max")
    atomic_ce_weight = float(getattr(args, "atomic_ce_weight", 0.0))
    bf16 = bool(getattr(args, "bf16_nets", False))
    default_coord = getattr(args, "coord_has_adapter", None)
    with torch.no_grad():
        for i in reversed(range(len(banks))):
            bank = banks[i]
            bank_coord = bank.get("coord_has_adapter", default_coord)
            if "legacy" not in bank:
                bank["legacy"] = replay(ref, bank, bf16_nets=bf16, coord_has_adapter=bank_coord)["kl_steps"]
            bank["start"] = replay(rt.op, bank, bf16_nets=bf16, coord_has_adapter=bank_coord)["kl_steps"]
            if "collect_o2" in bank:
                drift = head_kl(bank["start"], bank["collect_o2"], bank["collect_o2"], bank["mask"], kl_mode=kl_mode)
                if bank["records"]:
                    for record, logits in zip(bank["records"], bank["collect_t4"], strict=True):
                        record["old_logits"] = logits
                    _, div = adapter_objective(rt.tac, bank["records"], bank["utility"],
                                               bank["mask"], args.min_u_spread, bf16_nets=bf16)
                    drift[1] += div
                if drift[0] > 2 * args.kl_cap or drift[1] > 2 * args.s3_kl_cap:
                    del banks[i]
                    continue
            with v2.HS.bf16_modules(bf16, getattr(args, "device", None) or next(rt.op.parameters()).device, rt.tac):
                for record in bank["records"]:
                    record["old_logits"] = v2.TV4_TR._reference_logits(rt.tac, record)
            if "collect_o2" not in bank:
                bank["collect_o2"] = bank["start"]
                bank["collect_t4"] = tuple(r["old_logits"] for r in bank["records"])
    if not banks:
        return 0

    def objective():
        anchor_kl_coef = float(getattr(args, "anchor_kl_coef", 0.05))
        s3_anchor_kl_coef = float(getattr(args, "s3_anchor_kl_coef", 0.02))
        policies, auxiliary, anchors, s3_anchors, budgets = [], [], [], [], []
        for bank in banks:
            bank_coord = bank.get("coord_has_adapter", default_coord)
            out = replay(rt.op, bank, bf16_nets=bf16, coord_has_adapter=bank_coord)
            mask = bank["mask"]
            policies.append(bank_policy(out, bank, atomic_ce_weight=atomic_ce_weight))
            # Hard trust-region KL gate is strictly per-iteration (vs bank["start"]), never deadlocking on iter-0.
            kl = head_kl(out["kl_steps"], bank["start"], bank["start"], mask, kl_mode=kl_mode)
            if anchor_kl_coef > 0. or s3_anchor_kl_coef > 0.:
                iter0_kl = head_kl(out["kl_steps"], bank["legacy"], bank["legacy"], mask, kl_mode=kl_mode)
                if anchor_kl_coef > 0.:
                    anchors.append(iter0_kl[0])
                if s3_anchor_kl_coef > 0.:
                    s3_anchors.append(iter0_kl[1])
            y, pred = bank["trend"][mask], out["trend"][::args.K][mask]
            aux = F.mse_loss(pred[:, :4], y[:, :4])+F.binary_cross_entropy_with_logits(pred[:, 4:], y[:, 4:])
            if bank["records"]:
                loss, div = adapter_objective(rt.tac, bank["records"], bank["utility"], mask, args.min_u_spread, bf16_nets=bf16)
                aux = aux + loss
                kl = torch.stack((kl[0], kl[1]+div))
            auxiliary.append(aux)
            budgets.append(kl)
        total_aux = .1*torch.stack(auxiliary).mean()
        if anchors:
            total_aux = total_aux + anchor_kl_coef * torch.stack(anchors).mean()
        if s3_anchors:
            total_aux = total_aux + s3_anchor_kl_coef * torch.stack(s3_anchors).mean()
        return torch.stack(policies).mean(), total_aux, torch.stack(budgets).amax(0)

    caps = (args.kl_cap, args.s3_kl_cap)
    accepted = sum(shared.gated_step(opt, objective, caps, kl_weight=.1) for _ in range(args.replay_epochs))
    for bank in banks:
        bank.pop("start", None)
    return accepted


def main(argv=None):
    p = shared.parser()
    p.add_argument("--strat-ckpt", required=True)
    p.add_argument("--forks", default=None,
                   help="Comma-separated positive fork seconds < --max-sec (default: 15,30,60,90,150)")
    p.add_argument("--branch-max-sec", type=int)
    p.add_argument("--coord-init-inherit", type=float, default=None,
                   help="Trainable initial inherit bias for a legacy O2 checkpoint only (default: 2.5 on legacy, 0.0 on stage3)")
    p.add_argument("--sample-inherit-speed", action="store_true")
    p.add_argument("--atomic-ce-weight", type=float, default=0.0,
                   help="Optional auxiliary CE weight on atomic kind for unique terminal winners (default 0.0)")
    p.add_argument("--s3-lr-mult", type=float, default=10.)
    p.add_argument("--s3-kl-cap", type=float, default=.15)
    p.add_argument("--s3-anchor-kl-coef", type=float, default=0.02,
                   help="Soft KL regularization for Stage 3 heads toward frozen iter-0 policy (default 0.02)")
    p.set_defaults(buffer_banks=3)
    p.add_argument("--freeze-legacy-iters", type=int, default=2)
    adapter = p.add_mutually_exclusive_group()
    adapter.add_argument("--train-t4-adapter", action="store_true")
    adapter.add_argument("--freeze-t4-adapter", action="store_true")
    args = p.parse_args(argv)
    if args.coord_init_inherit is not None and (not math.isfinite(args.coord_init_inherit) or args.coord_init_inherit < 0):
        p.error("--coord-init-inherit must be finite and nonnegative")
    if not math.isfinite(args.atomic_ce_weight) or args.atomic_ce_weight < 0:
        p.error("--atomic-ce-weight must be finite and nonnegative")
    if not math.isfinite(args.s3_anchor_kl_coef) or args.s3_anchor_kl_coef < 0:
        p.error("--s3-anchor-kl-coef must be finite and nonnegative")
    if min(args.s3_lr_mult, args.s3_kl_cap, args.buffer_banks) <= 0 or args.freeze_legacy_iters < 0:
        p.error("Invalid stage 3 replay or optimizer configuration")
    try:
        forks = parse_forks(args.forks, args.max_sec)
    except ValueError as exc:
        p.error(str(exc))
    if args.branch_max_sec is not None and args.branch_max_sec < args.max_sec and not args.smoke:
        p.error("--branch-max-sec below --max-sec requires --smoke")
    if args.K < 6 or (args.branch_max_sec is not None and args.branch_max_sec < 1):
        p.error("Need --K >= 6 and a positive branch budget")
    rt = OperativeRuntime(args)
    args.coord_init_inherit = resolve_coord_init_inherit(args.coord_init_inherit, rt.legacy_op_source)
    init_coord_inherit(rt, args.coord_init_inherit)
    print(f"forks={forks} coord_init_inherit={args.coord_init_inherit} sample_inherit_speed={args.sample_inherit_speed} "
          f"atomic_ce_weight={args.atomic_ce_weight} s3_anchor_kl_coef={args.s3_anchor_kl_coef} "
          f"freeze_legacy_iters={args.freeze_legacy_iters} kl_mode={args.kl_mode}",
          flush=True)
    rt.strat = shared.GN.load_generic_strategist(args.strat_ckpt, args.device)
    ref = copy.deepcopy(rt.op).requires_grad_(False)

    def w2_max():
        return float(rt.tac.intent_adapter.W2.weight.detach().abs().max())

    explicit_coord_flag = getattr(rt.op, "_coord_has_adapter", None)
    has_op_flag = True if explicit_coord_flag is None else bool(explicit_coord_flag)
    if not args.train_t4_adapter and not args.freeze_t4_adapter and w2_max() == 0. and explicit_coord_flag is not False:
        args.train_t4_adapter = True
    if args.train_t4_adapter:
        args.coord_has_adapter = True
    else:
        args.coord_has_adapter = bool(has_op_flag and w2_max() > 0.)
    rt.op._coord_has_adapter = args.coord_has_adapter
    ref._coord_has_adapter = args.coord_has_adapter
    print(f"train_t4_adapter={args.train_t4_adapter} coord_has_adapter={args.coord_has_adapter} "
          f"adapter_w2_max={w2_max()}", flush=True)
    opt = optimizer(rt.op, rt.tac, args)
    banks = deque(maxlen=args.buffer_banks)

    def update(iteration, prefetched_bank=shared._UNSET):
        for param in rt.op.legacy_parameters():
            param.requires_grad_(iteration > args.freeze_legacy_iters)
        if prefetched_bank is shared._UNSET:
            bank = collect(rt, forks[(iteration-1) % len(forks)], iteration-1)
        else:
            bank = prefetched_bank
        if bank is None:
            fork_sec = forks[(iteration-1) % len(forks)]
            if fork_sec > 150:
                print(f"fork={fork_sec} skipped_empty_late_fork=True", flush=True)
                return None
            return 0
        banks.append(bank)
        accepted = replay_epochs(rt, opt, ref, banks)
        delta = max((counterfactual_delta(rt.tac, r, bf16_nets=bool(args.bf16_nets)) for r in bank["records"]), default=None)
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

    shared.train(
        rt, update, save,
        joint_val_and_next=(lambda next_it: joint_validate_and_collect(rt, next_it, forks=forks)),
    )


if __name__ == "__main__":
    main()
