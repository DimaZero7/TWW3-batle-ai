"""Stage 2 Step-3C Trainer for `OperativeNet2` (`--stage kd`, `--stage critic`, `--stage crn`).

Implements the clean three-phase Stage 2 training schedule for `OperativeNet2` (`kind="operative_v2"`):
  - **3C.1 (`--stage kd`)**: Conditional autoregressive KD under frozen `RelEntityBackboneV2` (3A) +
    frozen `TacticNet4` (3B) + teacher `rel_dpo_v1.pt`, with `rel_mix=1.0`, `17ch` physical map
    (`card_layers=False`, zero `card8`), `GroupUnitPooling` (`members`, `targets`, `verb_oh`, `pace_oh`),
    `cyclic_g_order` over all active groups `0..G-1`, and optional `--zone-fit` Q10 check.
  - **3C.2 (`--stage critic`)**: HL-Gauss on frozen O2 (128) or pooled BB2 (512) plus 12 economy
    features, with target `U_term - Phi(s_t)` on completed battles and zero on terminal states.
  - **3C.3 (`--stage crn`)**: Gumbel-CRN + Listwise DPO (or AWR) with common random numbers via
    `HybridRollout.gather` (including cloned `HistoryRing1s`), branch deduplication on executed actions,
    `strict_given=True` (`masked_given == 0`), and per-head KL limits against a fixed reference.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from contextlib import ExitStack
from functools import partial
from itertools import count, cycle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if sys.path and Path(sys.path[0]).resolve() != Path(_REPO_ROOT).resolve():
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import branch_rollout as BR
from net.common import campaign_reward as CR
from net.common import hybrid_snapshot as HS
from net.common import parallel_rollout as PR
from net.common import rel_backbone_v2 as RB2
from net.common import remaining_value as RV
from net.common import train_spr_v2 as TSPR
from net.common import vision_v2 as V2
from net.matchup import duel as DU
from net.operative import cfg as ocfg
from net.operative import ckpt as OC
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.operative import net_v2 as ONN2
from net.operative import step as SP
from net.operative import train_gumbel_crn as GCRN
from net.operative import train_hybrid_ppo as OP_T
from net.operative.vrem_v2 import BB2RemainingValueHead, load_vrem_v2, pool_bb2_512, save_vrem_v2
from net.tactic import ckpt as TK
from net.tactic import net_v4 as TV4
from net.tactic import orders as OR
from net.tactic import train_tactic_v4 as TV4_TR
from sim.params import load as load_params


def load_frozen_tactic4(path: Optional[str | Path], device: str | torch.device) -> Any:
    if path is None:
        tac = TV4.TacticNet4().to(device).eval()
    else:
        p = Path(path)
        TV4_TR._verify_sha256_sidecar(p)
        tac, _, _ = TK.restore(str(p), device)
        tac.eval()
    for prm in tac.parameters():
        prm.requires_grad_(False)
    return tac


def _tactic4_flags(tac4: Any) -> Tuple[bool, bool]:
    """Extract persisted `(disable_assault_fill, wave1_retreat_safe)` metadata from `TacticNet4`."""
    tac_daf = getattr(tac4, "disable_assault_fill", None)
    tac_w1 = getattr(tac4, "wave1_retreat_safe", None)
    eff_daf = True if tac_daf is None else bool(tac_daf)
    eff_w1 = getattr(tac4, "kind", "") == "tactic_v4" if tac_w1 is None else bool(tac_w1)
    return eff_daf, eff_w1


def _configure_tactic4(args: argparse.Namespace, tac4: Any) -> Dict[str, bool]:
    """Resolve once on the stage-local model serialized to KD and Critic workers."""
    daf, w1 = _tactic4_flags(tac4)
    if getattr(args, "disable_assault_fill", None) is not None:
        daf = args.disable_assault_fill
    if getattr(args, "wave1_retreat_safe", None) is not None:
        w1 = args.wave1_retreat_safe
    tac4.disable_assault_fill = daf
    tac4.wave1_retreat_safe = w1
    print(f"[Op2-{args.stage}] wave1_retreat_safe={w1} disable_assault_fill={daf}", flush=True)
    return {"wave1_retreat_safe": w1, "disable_assault_fill": daf}


def _verify_bb2_allclose(
    bb2: RB2.RelEntityBackboneV2,
    other_sd: Optional[Dict[str, torch.Tensor]],
    pair_label: str,
) -> None:
    if not isinstance(other_sd, dict) or len(other_sd) == 0:
        return
    bb_sd = bb2.state_dict()
    for k_bb, v_bb in bb_sd.items():
        if k_bb not in other_sd or tuple(v_bb.shape) != tuple(other_sd[k_bb].shape) or not torch.allclose(
            v_bb.float(), other_sd[k_bb].to(device=v_bb.device).float(), atol=1e-4, rtol=1e-4
        ):
            raise RuntimeError(f"Mismatched RelEntityBackboneV2 weights ({pair_label}) on key={k_bb!r}")


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


_checkpoint_stamp = TV4_TR._checkpoint_stamp
_require_best = TV4_TR._require_best


def _collect_op_split(args, root, name, pool, models, device, max_sec, seed, fn, bid_bases, cap=None):
    """Assign ID ranges in the parent, including single-entry tails and parallel jobs."""
    rng = random.Random(seed)
    workers = getattr(args, "workers", 1)
    chunks = TV4_TR._chunk_by_map(pool, args.batch_size, rng)
    jobs = [(TV4_TR._assign_scripts(ch, rng), name == "val", next(bid_bases)) for ch in chunks]
    return PR.run_jobs(
        root, name, jobs, fn, (models, device, max_sec, args.batch_size, args.no_compile,
                               getattr(args, "include_timeout", False)),
        workers=workers, cap=cap, device=device,
        compile_b=None if args.no_compile else args.batch_size, maps=TSPR.SPR_TRAIN_MAPS,
    )


# ---------------------------------------------------------------------------
# 3C.1: Clean Knowledge Distillation (`--stage kd`)
# ---------------------------------------------------------------------------

def _kd_job(job, shared, sink):
    chunk, check_parcels, bid_base = job
    models, device, max_sec, batch_size, no_compile, _ = shared
    P, sim_step = TV4_TR.rollout_runtime(device, no_compile, batch_size)
    _collect_op_kd_ticks(
        chunk, *models, P, sim_step, device, max_sec=max_sec, cap_ticks=sink.limit,
        check_parcels=check_parcels, sink=sink, bid_base=bid_base,
    )


def _collect_op_kd_ticks(
    entries: Sequence[Dict[str, Any]],
    bb2: RB2.RelEntityBackboneV2,
    tac4: Any,
    teacher_op: Any,
    teacher_rel_v1: Optional[Any],
    teacher_mix: float,
    P: Any,
    sim_step: Any,
    device: str | torch.device,
    *,
    batch_size: int = 8,
    max_sec: int = 180,
    seed: int = 42,
    cap_ticks: int = 300,
    bid_base: int = 910_000,
    check_parcels: bool = False,
    err_out: Optional[Dict[str, int]] = None,
    sink: Optional[PR.ChunkWriter] = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(int(seed))
    chunks = TV4_TR._chunk_by_map(entries, batch_size, rng, shuffle=True) if sink is None else [entries]
    ticks = [] if sink is None else sink
    eff_daf, eff_w1 = _tactic4_flags(tac4)
    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    p_errs = 0
    c_errs = 0

    try:
        OR.DISABLE_ASSAULT_FILL = eff_daf
        for ch in chunks:
            if len(ticks) >= cap_ticks:
                break
            spec = TV4_TR._build_batch_spec_from_entries(ch, P, device, rng=rng, bid_base=bid_base)
            bid_base += 3 * len(ch)
            roll = HS.HybridRollout(
                spec, teacher_op, tac4, P, device,
                greedy_op=True, greedy_tac=True, check_parcels=check_parcels,
                widen_shooter_lord_targets=False,
                rel_backbone=(None if teacher_rel_v1 is not None else bb2),
                rel_mix=(0.0 if teacher_rel_v1 is not None else 1.0),
                wave1_retreat_safe=eff_w1,
            )

            def _op_teacher_capture(r_obj: HS.HybridRollout, raw_t: torch.Tensor, done_eff: torch.Tensor) -> bool:
                r_obj.ensure_initial_deployment(raw_t, done_eff)
                ox, oz = r_obj._current_ox_oz()
                h5 = r_obj.history.features(r_obj.reload_s, r_obj.has_miss)
                with torch.no_grad():
                    bb2_out = bb2(
                        raw_t, r_obj.card75, r_obj.side_t,
                        axes=r_obj.axes, bounds=r_obj.st.bounds, ox=ox, oz=oz, hist5=h5,
                        unit_h=r_obj.st.u.get("height", r_obj.unit_h), veg_m=r_obj.veg_m, nav_list=r_obj.nav_list,
                    )
                # Run teacher operative (`O1` with Rel v1 or `O2`)
                is_v1_t = isinstance(teacher_op, ONN.OperativeNet)
                inp_t = OIN.build(
                    raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t,
                    bounds=r_obj.st.bounds, K=r_obj.K, card_layers=is_v1_t,
                )
                if is_v1_t:
                    if teacher_rel_v1 is not None:
                        inp_t["rel_h"] = teacher_rel_v1(raw_t, r_obj.card, r_obj.side_t, axes=r_obj.axes, bounds=r_obj.st.bounds)["h"]
                        inp_t["rel_mix"] = float(teacher_mix)
                else:
                    inp_t["rel_h"] = bb2_out["h"]
                ctx_t = ONN.ctx_of(inp_t, raw_t, r_obj.axes, r_obj.groups)
                g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G, active_mask=(None if is_v1_t else r_obj.groups.on))
                with torch.no_grad():
                    out_t, _ = teacher_op(
                        inp_t, ctx_t, greedy=True,
                        verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                    )

                live = ~done_eff
                if bool(live.any()) and len(ticks) < cap_ticks:
                    # Build student OperativeNet2 inputs (`17ch` map, rel_h=bb2_out["h"])
                    inp_s = OIN.build(
                        raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t,
                        bounds=r_obj.st.bounds, K=r_obj.K, card_layers=False,
                    )
                    inp_s["rel_h"] = bb2_out["h"]
                    act_cpu = {k: v[live].detach().cpu() for k, v in out_t["act"].items()}
                    g_ord_live = (
                        g_ord[live].detach().cpu()
                        if (torch.is_tensor(g_ord) and g_ord.ndim == 2)
                        else list(g_ord)
                    )
                    ticks.append({
                        "raw": raw_t[live].detach().cpu(),
                        "axes": FR.Axes(
                            r_obj.axes.cx[live].cpu(), r_obj.axes.cz[live].cpu(), r_obj.axes.heading[live].cpu(),
                            {k: (v[live].cpu() if torch.is_tensor(v) else v) for k, v in r_obj.axes.field.items()},
                        ),
                        "groups": BR._slice_groups(r_obj.groups, live.nonzero(as_tuple=False).view(-1)),
                        "inp": {k: (v[live].detach().cpu() if torch.is_tensor(v) else v) for k, v in inp_s.items()},
                        "act": act_cpu,
                        "g_order": g_ord_live,
                        "is_first": (r_obj.op_step_idx == 0),
                    })

                live_b = (~done_eff) & ctx_t.own.any(1)
                r_obj.apply_op(out_t["new"], out_t["task"] & live_b[:, None], out_t["moved"], raw_t, done_eff=done_eff)
                return True

            with torch.no_grad():
                for _sec in PR.seconds(spec["map_name"], max_sec, "operative-kd"):
                    before = len(ticks)
                    done = roll.step_second(sim_step, op_override=_op_teacher_capture)
                    if sink is not None:
                        sink.record_errors(roll, before)
                    if bool(done.all()) or len(ticks) >= cap_ticks:
                        break
            p_errs += int(roll.parcel_errors)
            c_errs += int(getattr(roll, "contract_errors", 0))
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
    if err_out is not None:
        err_out["parcel_errors"] = p_errs
        err_out["contract_errors"] = c_errs
    return ticks if sink is None else []


def _eval_op_kd_batch(
    op2: ONN2.OperativeNet2,
    tick: Dict[str, Any],
    device: str | torch.device,
    *,
    zone_fit: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in tick["inp"].items()}
    raw = tick["raw"].to(device)
    ax = tick["axes"]
    ax_d = FR.Axes(
        ax.cx.to(device), ax.cz.to(device), ax.heading.to(device),
        {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in ax.field.items()},
    )
    grp_src = tick["groups"]
    grp_d = GR.Groups(**{k: (getattr(grp_src, k).to(device) if torch.is_tensor(getattr(grp_src, k)) else getattr(grp_src, k)) for k in grp_src.__dataclass_fields__})
    ctx = ONN.ctx_of(inp, raw, ax_d, grp_d)
    act = {k: v.to(device) for k, v in tick["act"].items()}
    g_ord_d = tick["g_order"].to(device) if torch.is_tensor(tick["g_order"]) else tick["g_order"]

    out, enc = op2(
        inp, ctx, act=act, greedy=True,
        verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
        g_order=g_ord_d, strict_given=True,
    )
    if bool(out["masked_given"].any()):
        raise RuntimeError("strict_given violation in OperativeNet2 KD replay!")
    n_ch = out["n_choices"].float().clamp(min=1.0)
    kd_loss = -(out["lp"] / n_ch).mean()

    zf_errs = 0
    if zone_fit:
        # Q10 zone_fit diagnostic: check decoded parcels from OperativeNet2 against field boundaries
        from net.operative import env as _OEN
        from net.tactic import parcel as _PC
        p_check = _PC.Parcel.make(0, torch.zeros(raw.shape[1], dtype=torch.bool, device=device),
                                  torch.zeros(raw.shape[1], dtype=torch.bool, device=device), 0.0, 0.0, 0.0, n=raw.shape[1], device=device)
        if bool(out["new"].on.any()):
            grp_c = out["new"]
            fld = _OEN.field_dict(ax_d, None)
            rows_p = []
            for bi_p in range(raw.shape[0]):
                for gi_p in grp_c.on[bi_p].nonzero(as_tuple=False).view(-1).tolist():
                    mine_m = grp_c.member[bi_p] == gi_p
                    if bool(mine_m.any()):
                        rows_p.append(_PC.Parcel.make(bi_p, mine_m, grp_c.target[bi_p, gi_p],
                                                      float(grp_c.cx[bi_p, gi_p].item()), float(grp_c.cz[bi_p, gi_p].item()),
                                                      float(grp_c.heading[bi_p, gi_p].item()), bool(grp_c.line[bi_p, gi_p].item()),
                                                      gi_p, n=raw.shape[1], device=device))
            if rows_p:
                errs = _PC.check(raw, _PC.Parcel.cat(rows_p), field=fld, groups_of_battle=True, near_rule=False)
                zf_errs = sum(bool(e) for e in errs)

    tot = kd_loss
    return tot, {"loss": float(tot.detach().item()), "kd": float(kd_loss.detach().item()), "n_ch": float(n_ch.mean().item()), "zf_errs": float(zf_errs)}


@PR.with_scratch
def run_op_kd_stage(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    torch.manual_seed(int(args.seed))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    if args.smoke:
        n_tr, n_va, max_sec, epochs, cap_tr, cap_va = 4, 2, 20, 2, 6, 3
    else:
        n_tr, n_va, max_sec, epochs = int(args.n_train), int(args.n_val), int(args.max_sec), int(args.epochs)
        cap_tr, cap_va = int(args.cap_train_ticks), int(args.cap_val_ticks)

    tr_pool, va_pool, pool_info = TSPR.build_spr_family_pools(
        n_train=n_tr, n_val=n_va, seed=int(args.seed), load_terrain=True,
    )
    if getattr(args, "workers", 1) == 1:
        for m in TSPR.SPR_TRAIN_MAPS:
            DU.map_id(m)
            OP_T._get_nav_map(m)

    bb2 = TV4_TR.load_frozen_backbone_v2(args.bb_ckpt, device)
    tac4 = load_frozen_tactic4(args.tac_ckpt, device)
    flags = _configure_tactic4(args, tac4)
    if args.bb_ckpt is not None:
        _verify_bb2_allclose(bb2, getattr(tac4, "_bundled_rel_backbone", None), "bb-ckpt vs T4")
    teacher_op, teacher_rel, teacher_mix, _ = TV4_TR.load_frozen_operative_for_tactic(args.teacher_op_ckpt, device)
    models = (bb2, tac4, teacher_op, teacher_rel, teacher_mix)
    bid_bases = count(910_000, 3 * args.batch_size)
    tr_ticks = _collect_op_split(args, root, "train", tr_pool, models, device, max_sec,
                                 args.seed + 7, _kd_job, bid_bases, cap_tr)
    va_ticks = _collect_op_split(args, root, "val", va_pool, models, device, max_sec,
                                 args.seed + 77, _kd_job, bid_bases, cap_va)
    va_errs = {"parcel_errors": va_ticks.parcel_errors, "contract_errors": va_ticks.contract_errors}
    if not tr_ticks or not va_ticks:
        raise RuntimeError("Empty KD train or validation dataset")

    op2 = ONN2.OperativeNet2().to(device)
    critic2 = ONN2.OperativeCriticV2().to(device)
    opt = torch.optim.AdamW(op2.parameters(), lr=float(args.lr), weight_decay=1e-4)
    patience = getattr(args, "early_stop_patience", None)
    patience = 4 if patience is None else patience
    best_epoch = 0
    best_val = float("inf")
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    history = []

    for ep in range(1, epochs + 1):
        op2.train()
        tr_ticks.shuffle(int(args.seed) + ep)
        tr_l, va_l = [], []
        for tk_i in tr_ticks:
            opt.zero_grad(set_to_none=True)
            loss, st = _eval_op_kd_batch(op2, tk_i, device, zone_fit=bool(args.zone_fit))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(op2.parameters(), 1.0)
            opt.step()
            tr_l.append(st["loss"])
        if not tr_l:
            raise RuntimeError("Empty KD train: no training ticks")

        op2.eval()
        with torch.no_grad():
            for tk_i in va_ticks:
                _, st = _eval_op_kd_batch(op2, tk_i, device, zone_fit=bool(args.zone_fit))
                va_l.append(st["loss"])
        m_tr, m_va = float(np.mean(tr_l)), float(np.mean(va_l))
        history.append({"epoch": ep, "train_loss": m_tr, "val_loss": m_va, "val_parcel_errs": va_errs["parcel_errors"], "val_contract_errs": va_errs["contract_errors"]})
        if va_errs["contract_errors"] == 0 and va_errs["parcel_errors"] == 0 and math.isfinite(m_va) and m_va < best_val:
            best_epoch = ep
            best_val = m_va
            OC.save_v2_bundle(
                best_ckpt, op2, critic=critic2, opt=opt, updates=ep,
                rel_backbone=bb2, widen_shooter_lord_targets=False,
                stage="kd_3c1", zone_fit=bool(args.zone_fit), val_loss=best_val, **flags,
            )
        print(
            f"[Op2-KD ep {ep}/{epochs}] tr={m_tr:.4f} val={m_va:.4f} "
            f"ticks=(tr:{len(tr_ticks)},va:{len(va_ticks)}) p_err={va_errs['parcel_errors']} c_err={va_errs['contract_errors']} (zone_fit={bool(args.zone_fit)})",
            flush=True,
        )
        if patience > 0 and best_epoch and ep - best_epoch >= patience:
            print(f"[Op2-KD] early stop after {patience} epochs without improvement", flush=True)
            break

    _require_best(best_ckpt, previous, best_epoch > 0)
    summary = {
        "stage": "kd",
        **flags,
        "best_ckpt": str(best_ckpt),
        "best_val_loss": float(best_val),
        "n_train_ticks": len(tr_ticks),
        "n_val_ticks": len(va_ticks),
        "val_parcel_errs": va_errs["parcel_errors"],
        "val_contract_errs": va_errs["contract_errors"],
        "pool_info": pool_info,
        "history": history,
    }
    TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 3C.2: TwinRemainingValueHead HL-Gauss Calibration (`--stage critic`)
# ---------------------------------------------------------------------------

def _critic_horizon(args, default: int, ck=None) -> int:
    value = getattr(args, "critic_max_sec", None)
    if value is None:
        value = (ck or {}).get("critic_max_sec", default)
    if int(value) <= 0:
        raise ValueError("critic_max_sec must be positive")
    return int(value)


def _critic_job(job, shared, sink, *, critic_arch="o2_128"):
    chunk, _, bid_base = job
    models, device, max_sec, batch_size, no_compile, include_timeout = shared
    P, sim_step = TV4_TR.rollout_runtime(device, no_compile, batch_size)
    _collect_vrem_dataset(chunk, *models, P, sim_step, device, max_sec=max_sec, sink=sink,
                          bid_base=bid_base, include_timeout=include_timeout, critic_arch=critic_arch)


def _snapshot_op(roll: HS.HybridRollout, op2: ONN2.OperativeNet2, *, for_action: bool = False, done_eff=None):
    raw = roll.seer.peek(roll.st)
    roll.push_history_once(raw)
    if done_eff is None:
        done_eff = roll.last_done_eff
    roll.ensure_initial_deployment(raw, done_eff)
    if for_action:
        # gather() copies both fields. The fork's skip_op_once bypasses this part of step_second.
        roll.destroy, escalated = HR.maybe_escalate_attacker(
            roll.st.attacker, raw, roll.destroy, int(roll.sec), own_side=1,
        )
        if escalated:
            roll.cmd_t = HR.command_vec(roll.destroy, roll.device)
    # A value-only snapshot must not alter groups between scheduled operative ticks.
    groups = roll.groups if for_action else roll.groups.clone()
    groups.drop_dead(raw)
    if for_action:
        _check_crn_errors("snapshot", roll.parcel_errors, roll.contract_errors)
        if bool((~done_eff & ~groups.on.any(dim=1)).any()):
            raise RuntimeError(f"CRN snapshot at t={roll.sec}: live scenario without active groups")
    inp = roll._build_op_input(raw, roll.sec, groups=groups)
    ctx = ONN.ctx_of(inp, raw, roll.axes, groups)
    return inp, ctx, op2.enc(op2._with_group_oh(inp, ctx))


def _critic_inputs(roll, op2, max_sec, *, bb512, raw=None):
    """Same BB2 history, orders and terrain at collection and branch bootstrap."""
    if bb512:
        if raw is None:
            raw = roll.seer.peek(roll.st)
            roll.push_history_once(raw)
        ox, oz = roll._current_ox_oz()
        bb_out = roll.engine.compute_backbone(
            raw, roll.card, roll.axes, roll.st.bounds, now=float(roll.sec), ox=ox, oz=oz,
            hist5=roll.history.features(roll.reload_s, roll.has_miss), sim=roll.st,
        )
        summary = pool_bb2_512(bb_out["h"], raw)
    else:
        _, _, enc = _snapshot_op(roll, op2)
        summary = enc["summary"]
    econ = RV.extract_economy_features(
        roll.st, roll.st_root, float(roll.sec), card=roll.card, max_sec=float(max_sec), own_side=1,
    )
    return summary, econ


def _collect_vrem_dataset(
    entries: Sequence[Dict[str, Any]],
    bb2: RB2.RelEntityBackboneV2,
    tac4: Any,
    op2: ONN2.OperativeNet2,
    P: Any,
    sim_step: Any,
    device: str | torch.device,
    *,
    batch_size: int = 8,
    max_sec: int = 240,
    seed: int = 42,
    bid_base: int = 930_000,
    include_timeout: bool = False,
    critic_arch: str = "o2_128",
    sink: Optional[PR.ChunkWriter] = None,
) -> List[Dict[str, torch.Tensor]]:
    rng = random.Random(int(seed))
    chunks = TV4_TR._chunk_by_map(entries, batch_size, rng, shuffle=True) if sink is None else [entries]
    items = [] if sink is None else sink
    bb512 = critic_arch == "bb512"
    op2.eval()
    eff_daf, eff_w1 = _tactic4_flags(tac4)
    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    try:
        OR.DISABLE_ASSAULT_FILL = eff_daf
        for ch in chunks:
            spec = TV4_TR._build_batch_spec_from_entries(ch, P, device, rng=rng, bid_base=bid_base)
            bid_base += 3 * len(ch)
            roll = HS.HybridRollout(
                spec, op2, tac4, P, device,
                greedy_op=True, greedy_tac=True, check_parcels=False,
                widen_shooter_lord_targets=False, rel_backbone=bb2, rel_mix=1.0,
                wave1_retreat_safe=eff_w1,
            )
            trk = RV.CampaignTracker(roll, own_side=1)
            snaps: List[Dict[str, torch.Tensor]] = []

            def capture(r, raw, done):
                summary, econ = _critic_inputs(r, op2, max_sec, bb512=bb512, raw=raw)
                snaps.append({
                    "summary": summary.detach().cpu(),
                    "econ": econ.detach().cpu(),
                    "phi": trk.potential(r.st).detach().cpu(),
                    "done": done.detach().cpu().clone(),
                    "n_groups_on": int(r.groups.on.sum().item()),
                })
                return False  # Continue the normal operative decision with the cached BB2 output.

            with torch.no_grad():
                for sec in PR.seconds(spec["map_name"], max_sec, "critic"):
                    # The callback sees t=0,15,... after history initialization, before advancing t.
                    if bb512 and roll.sec % roll.op_every == 0:
                        roll.step_second(sim_step, op_override=capture)
                    else:
                        roll.step_second(sim_step)
                    trk.update(roll)
                    if bool(trk.frozen.all()):
                        break
                    if not bb512 and sec % roll.op_every == 0:
                        assert roll.axes is not None and bool(roll.groups.on.any()), "Critic snapshot missing initialized groups from strategist_to_groups!"
                        capture(roll, None, trk.frozen)
                if include_timeout and not bool(trk.frozen.all()):
                    trk.update(roll, timeout_on_horizon=True)
            fin_b = trk.frozen.detach().cpu()
            timeout_b = ((trk.outcome == int(CR.OutcomeKind.TIMEOUT_ATT)) |
                         (trk.outcome == int(CR.OutcomeKind.TIMEOUT_DEF))).cpu()
            u_term = trk.u_term.detach().cpu()
            for sn in snaps:
                v_tgt = RV.remaining_target(u_term, sn["phi"], sn["done"])
                items.append({
                    "summary": sn["summary"],
                    "econ": sn["econ"],
                    "target": v_tgt,
                    "done": sn["done"],
                    "fin_end": fin_b,
                    ("is_timeout" if bb512 else "timeout"): timeout_b,
                    "n_groups_on": sn["n_groups_on"],
                })
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
    return items if sink is None else []


def _critic_batches(rows, batch_size):
    """Pack live, completed BB2 examples across disk records, including the final tail."""
    if batch_size is None:
        yield from rows  # Legacy O2 optimizes once per snapshot with masked loss.
        return
    fields = ("summary", "econ", "target", "done", "fin_end", "is_timeout")
    pending = []
    size = 0

    def pack():
        return {k: torch.cat([part[k] for part in pending]) for k in fields}

    for row in rows:
        indices = (row["fin_end"] & ~row["done"]).nonzero(as_tuple=True)[0]
        while len(indices):
            take = min(batch_size - size, len(indices))
            pending.append({k: row[k][indices[:take]] for k in fields})
            indices = indices[take:]
            size += take
            if size == batch_size:
                yield pack()
                pending.clear()
                size = 0
    if pending:
        yield pack()


def _explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute EV over all live validation examples, independent of minibatch boundaries."""
    variance = float(np.var(target))
    return 1.0 - float(np.var(target - pred)) / variance if variance > 0 else 0.0


@PR.with_scratch
def run_op_critic_stage(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    torch.manual_seed(int(args.seed))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    if args.smoke:
        n_tr, n_va, max_sec, epochs = 4, 2, 20, 3
    else:
        n_tr, n_va = int(args.n_train), int(args.n_val)
        max_sec = 600 if int(args.max_sec) == 240 else int(args.max_sec)
        epochs = int(args.epochs)
    max_sec = _critic_horizon(args, max_sec)
    arch = getattr(args, "critic_arch", "o2_128")
    bb512 = arch == "bb512"
    critic_bs = int(getattr(args, "critic_bs", 256)) if bb512 else None
    if bb512 and critic_bs <= 0:
        raise ValueError("--critic-bs must be positive")
    wd = getattr(args, "weight_decay", 0.1 if bb512 else 1e-4)

    tr_pool, va_pool, pool_info = TSPR.build_spr_family_pools(
        n_train=n_tr, n_val=n_va, seed=int(args.seed) + 101, load_terrain=True,
    )
    if getattr(args, "workers", 1) == 1:
        for m in TSPR.SPR_TRAIN_MAPS:
            DU.map_id(m)
            OP_T._get_nav_map(m)

    bb2 = TV4_TR.load_frozen_backbone_v2(args.bb_ckpt, device)
    tac4 = load_frozen_tactic4(args.tac_ckpt, device)
    flags = _configure_tactic4(args, tac4)
    flags["include_timeout"] = getattr(args, "include_timeout", False)
    if args.bb_ckpt is not None:
        _verify_bb2_allclose(bb2, getattr(tac4, "_bundled_rel_backbone", None), "bb-ckpt vs T4")
    if args.op_init is not None:
        TV4_TR._verify_sha256_sidecar(Path(args.op_init))
        bundle = OC.restore_bundle(args.op_init, device)
        op2 = bundle["net"].to(device)
        critic2 = bundle["critic"]
        if args.bb_ckpt is not None and isinstance(bundle.get("rel_backbone"), RB2.RelEntityBackboneV2):
            _verify_bb2_allclose(bb2, bundle["rel_backbone"].state_dict(), "bb-ckpt vs op-init")
        elif args.bb_ckpt is None and isinstance(bundle.get("rel_backbone"), RB2.RelEntityBackboneV2):
            bb2 = bundle["rel_backbone"]
            _verify_bb2_allclose(bb2, getattr(tac4, "_bundled_rel_backbone", None), "op-init vs T4")
    else:
        if not args.smoke:
            raise ValueError("--op-init is required for non-smoke --stage critic")
        op2 = ONN2.OperativeNet2().to(device)
        critic2 = ONN2.OperativeCriticV2().to(device)

    op2.eval().requires_grad_(False)
    head = BB2RemainingValueHead().to(device) if bb512 else op2.v_rem
    if head is None:
        raise ValueError("o2_128 requires an OperativeNet2 checkpoint with v_rem")
    head.requires_grad_(True)
    models = (bb2, tac4, op2)
    collect = partial(_critic_job, critic_arch=arch)
    bid_bases = count(930_000, 3 * args.batch_size)
    tr_ds = _collect_op_split(args, root, "train", tr_pool, models, device, max_sec,
                              args.seed + 3, collect, bid_bases)
    va_ds = _collect_op_split(args, root, "val", va_pool, models, device, max_sec,
                              args.seed + 9, collect, bid_bases)
    if not tr_ds or not va_ds:
        raise RuntimeError("Empty critic train or validation dataset")

    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=wd)
    critic_info = {
        **flags, "critic_arch": arch, "critic_max_sec": max_sec, "critic_bs": critic_bs,
        "lr": args.lr, "weight_decay": wd,
    }
    best_val = float("inf")
    best_ev = float("-inf")
    best_epoch = None
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    history = []

    for ep in range(1, epochs + 1):
        head.train()
        tr_ds.shuffle(int(args.seed) + ep)
        tr_l = []
        for it_d in _critic_batches(tr_ds, critic_bs):
            fin_m = it_d["fin_end"].to(device)
            dn = it_d["done"].to(device)
            live = (~dn) & fin_m
            if not bool(live.any()):
                continue
            opt.zero_grad(set_to_none=True)
            res = head.compute_loss(
                it_d["summary"].to(device), it_d["target"].to(device),
                econ_feats=it_d["econ"].to(device), done=dn, weights=live.float(),
            )
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tr_l.append(float(res["loss"].detach().item()))
        if not tr_l:
            raise RuntimeError("Empty critic train: no live snapshots from completed battles")

        head.eval()
        va_l, preds, tgts = [], [], []
        va_weights = []
        n_val_fin = n_val_to = 0
        with torch.no_grad():
            for it_d in _critic_batches(va_ds, critic_bs):
                dn = it_d["done"].to(device)
                fin_m = it_d["fin_end"].to(device)
                tg = it_d["target"].to(device)
                live = (~dn) & fin_m
                n_live = int(live.sum().item())
                if n_live == 0:
                    continue
                n_val_fin += n_live
                timeout = it_d["is_timeout" if bb512 else "timeout"]
                n_val_to += int((live & timeout.to(device)).sum().item())
                res = head.compute_loss(
                    it_d["summary"].to(device), tg, econ_feats=it_d["econ"].to(device), done=dn, weights=live.float(),
                )
                va_l.append(float(res["loss"].item()))
                va_weights.append(n_live if bb512 else 1)
                preds.extend(res["pred"][live].cpu().tolist())
                tgts.extend(tg[live].cpu().tolist())
        if n_val_fin == 0:
            raise RuntimeError("Critic n_val_fin == 0: no live validation snapshots from completed battles")
        m_tr = float(np.mean(tr_l))
        m_va = float(np.average(va_l, weights=va_weights))
        pred, target = np.asarray(preds), np.asarray(tgts)
        corr = _pearson_corr(pred, target)
        mae = float(np.mean(np.abs(pred - target)))
        val_ev = _explained_variance(pred, target)
        history.append({"epoch": ep, "train_loss": m_tr, "val_loss": m_va, "val_mae": mae,
                        "val_ev": val_ev, "val_corr": corr, "n_val_fin": n_val_fin, "n_val_to": n_val_to})
        improved = (math.isfinite(val_ev) and val_ev > best_ev) if bb512 else m_va < best_val
        if math.isfinite(m_va) and improved:
            best_val, best_ev, best_epoch = m_va, val_ev, ep
            if bb512:
                save_vrem_v2(best_ckpt, head, {**critic_info, **history[-1]})
            else:
                OC.save_v2_bundle(
                    best_ckpt, op2, critic=critic2, opt=opt, updates=ep,
                    rel_backbone=bb2, widen_shooter_lord_targets=False,
                    stage="critic_3c2", val_loss=best_val, val_corr=corr, critic_max_sec=max_sec, **flags,
                )
        val_log = f"val_loss={m_va:.4f} val_ev={val_ev:.4f}" if bb512 else f"val={m_va:.4f}"
        print(f"[Op2-Critic ep {ep}/{epochs}] tr={m_tr:.4f} {val_log} mae={mae:.4f} "
              f"corr={corr:.3f} n_val_fin={n_val_fin} n_val_to={n_val_to}", flush=True)

    _require_best(best_ckpt, previous, math.isfinite(best_val))
    summary = {"stage": "critic", **critic_info, "best_ckpt": str(best_ckpt), "best_val_loss": float(best_val),
               "best_epoch": best_epoch, "best_val_ev": best_ev,
               "pool_info": pool_info, "history": history}
    TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 3C.3: Gumbel-CRN + Listwise DPO / AWR (`--stage crn`)
# ---------------------------------------------------------------------------

def _cat_groups(gs: Sequence[GR.Groups]) -> GR.Groups:
    """Batch a sequence of `Groups` instances cleanly along dim 0 via dataclass fields."""
    from dataclasses import fields as _dc_fields
    kw: Dict[str, Any] = {}
    for f in _dc_fields(GR.Groups):
        vals = [getattr(g, f.name) for g in gs]
        kw[f.name] = torch.cat(vals, dim=0) if torch.is_tensor(vals[0]) else vals[0]
    return GR.Groups(**kw)


def _dedup_executed_indices(groups_exec: GR.Groups, k_count: int) -> List[int]:
    """Keep first index of each unique post-execution group state to avoid duplicate CRN rollouts."""
    keep_idx: List[int] = [0]
    for m in range(1, k_count):
        dup = False
        for prev in keep_idx:
            same = (
                torch.equal(groups_exec.on[m], groups_exec.on[prev])
                and torch.equal(groups_exec.member[m], groups_exec.member[prev])
                and torch.equal(groups_exec.verb[m], groups_exec.verb[prev])
                and torch.equal(groups_exec.pace[m], groups_exec.pace[prev])
                and torch.equal(groups_exec.line[m], groups_exec.line[prev])
                and torch.equal(groups_exec.target[m], groups_exec.target[prev])
                and float((groups_exec.cx[m] - groups_exec.cx[prev]).abs().max()) < 1.0
                and float((groups_exec.cz[m] - groups_exec.cz[prev]).abs().max()) < 1.0
            )
            if same:
                dup = True
                break
        if not dup:
            keep_idx.append(m)
    return keep_idx


def _replay_crn(net: ONN2.OperativeNet2, rc: Dict[str, Any]) -> Dict[str, Any]:
    """Encode the parent once and score every executed branch on its own strict prefix."""
    inp, ctx = rc["inp1"], rc["ctx1"]
    enc = net.enc(net._with_group_oh(inp, ctx))
    idx = rc["idx"]
    enc_k = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in enc.items()}
    out = ONN.choose(
        enc_k, rc["inpK"], rc["ctxK"], net.heads, act=rc["act_k"], greedy=True,
        verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
        g_order=rc["g_order"], collect_kl=True, strict_given=True,
    )
    if bool(out["masked_given"].any()) or not bool(torch.isfinite(out["lp"]).all()):
        raise RuntimeError("Illegal or non-finite strict CRN replay")
    return out


def _listwise_dpo_v2_step(
    op2: ONN2.OperativeNet2, op_ref: ONN2.OperativeNet2, opt: torch.optim.Optimizer,
    branch_groups: Sequence[Dict[str, Any]], *, tau_dpo=0.25, beta_dpo=5.0, beta_kl=1.5,
    min_q_spread=0.05, kl_barrier=150.0, kl_mean_cap=0.015, kl_snap_cap=0.045, epochs=3,
) -> Dict[str, Any]:
    """Cross-entropy over per-choice log ratios for the K branches of each parent."""
    def objective(rc, lp_cur):
        delta = lp_cur - rc["lp_ref"]
        return -(rc["p_tgt"] * F.log_softmax(beta_dpo * delta, dim=0)).sum()

    return _listwise_v2_step(
        op2, op_ref, opt, branch_groups, objective, loss_key="dpo_loss", epochs=epochs,
        tau=tau_dpo, adv_clip=2.0, min_q_spread=min_q_spread, beta_kl=beta_kl,
        kl_barrier=kl_barrier, kl_mean_cap=kl_mean_cap, kl_snap_cap=kl_snap_cap,
    )


def _listwise_awr_v2_step(
    op2: ONN2.OperativeNet2, op_ref: ONN2.OperativeNet2, opt: torch.optim.Optimizer,
    branch_groups: Sequence[Dict[str, Any]], *, tau_awr=0.25, adv_clip=2.0, beta_kl=1.5,
    kl_cap=0.01, epochs=3,
) -> Dict[str, Any]:
    def objective(rc, lp_cur):
        return -(rc["p_tgt"] * lp_cur).sum()

    return _listwise_v2_step(
        op2, op_ref, opt, branch_groups, objective, loss_key="awr_loss", epochs=epochs,
        tau=tau_awr, adv_clip=adv_clip, min_q_spread=0.0, beta_kl=beta_kl,
        kl_barrier=0.0, kl_mean_cap=kl_cap, kl_snap_cap=kl_cap,
    )


def _within_or_recover(pre_v: float, post_v: float, cap_v: float) -> bool:
    return post_v <= cap_v or (pre_v > cap_v and post_v < pre_v)


def _dpo_policy_loss(losses, ref_cache):
    by_task = {"destroy": [], "hold": []}
    for loss, rc in zip(losses, ref_cache, strict=True):
        by_task[rc["task"]].append(loss)
    return torch.stack([torch.stack(group).mean() for group in by_task.values() if group]).mean()


def _listwise_v2_step(
    op2, op_ref, opt, branch_groups, objective, *, loss_key, epochs, tau, adv_clip,
    min_q_spread, beta_kl, kl_barrier, kl_mean_cap, kl_snap_cap,
):
    # eval() keeps both replays deterministic without disabling policy gradients.
    op2.eval()
    op_ref.eval()
    ref_cache = []
    spreads = []
    with torch.no_grad():
        for bg in branch_groups:
            ctx = bg["ctx1"]
            q = bg["returns"].float().to(ctx.raw.device)
            spread = float((q.max() - q.min()).item())
            if not math.isfinite(spread):
                raise ValueError("Non-finite CRN returns")
            spreads.append(spread)
            fork_stats = bg.get("fork_stats")
            if fork_stats is not None:
                fork_stats["q_spread"].append(spread)
            diag = bg.get("task_stats")
            if diag is not None:
                diag["q_spread"].append(spread)
                keep = bg["act_k"]["keep"][q.argmax(), ctx.groups.on[0]]
                if keep.numel():
                    frac = float((keep == GR.KEEP).float().mean())
                    diag["best_keep_frac"].append(frac)
                    if bg["fork_sec"] == 0:
                        diag["best_keep_frac_t0"].append(frac)
            if spread < min_q_spread:
                continue
            if fork_stats is not None:
                fork_stats["active_snapshots"] += 1
            if diag is not None:
                diag["n_active"] += 1
            adv = q - q.mean()
            p_tgt = F.softmax(adv.clamp(-adv_clip, adv_clip) / max(float(tau), 1e-4), dim=0)
            k = bg["act_k"]["keep"].shape[0]
            inp_k, ctx_k = GCRN._expand_inp_ctx(bg["inp1"], ctx, k)
            rc = dict(bg, task=bg.get("task", "destroy"), inpK=inp_k, ctxK=ctx_k, idx=torch.zeros(k, dtype=torch.long, device=q.device),
                      p_tgt=p_tgt, best=q.argmax(), worst=q.argmin())
            o_ref = _replay_crn(op_ref, rc)
            rc["lp_ref"] = (o_ref["lp"] / o_ref["n_choices"].float().clamp_min(1.0)).detach()
            rc["kl_ref"] = o_ref["kl_steps"]
            ref_cache.append(rc)

    stats = {
        loss_key: 0.0, "active_snapshots": len(ref_cache), "q_spread": float(np.mean(spreads)) if spreads else 0.0,
        "kl_pre": 0.0, "kl_post": 0.0, "kl_snap_pre": 0.0, "kl_snap_post": 0.0,
        "kl_total": 0.0, "max_head_kl": 0.0, "d_best_lp": 0.0, "d_worst_lp": 0.0,
        "lr_effective": opt.param_groups[0]["lr"], "rollbacks": 0, "n_train_updates": 0, "steps": [],
    }
    if not ref_cache or epochs < 1:
        return stats

    def evaluate():
        losses, totals, maxima, best, worst = [], [], [], [], []
        by_head = {h: [] for h in ONN.HEADS}
        for rc in ref_cache:
            o_c = _replay_crn(op2, rc)
            lp_cur = o_c["lp"] / o_c["n_choices"].float().clamp_min(1.0)
            if torch.is_grad_enabled():
                losses.append(objective(rc, lp_cur))
            best.append(lp_cur[rc["best"]].detach())
            worst.append(lp_cur[rc["worst"]].detach())
            kl = GCRN.per_head_exact_kl(o_c["kl_steps"], rc["kl_ref"])
            totals.append(kl["total"])
            maxima.append(kl["max_head_kl"])
            for h in ONN.HEADS:
                if kl["counts"][h] > 0:
                    by_head[h].append(kl["by_head"][h].detach())

        # Penalize mean exact KL. Gate on the worst head's mean and worst individual snapshot.
        kl_mean = torch.stack(totals).mean()
        kl_max = torch.stack(maxima).amax()
        head_means = [torch.stack(v).mean() for v in by_head.values() if v]
        metrics = {
            "mean": float(torch.stack(head_means).amax()) if head_means else 0.0,
            "snap": float(kl_max.detach()), "total": float(kl_mean.detach()),
            "best": float(torch.stack(best).mean()), "worst": float(torch.stack(worst).mean()),
        }
        loss = None
        if losses:
            policy_loss = (_dpo_policy_loss(losses, ref_cache) if loss_key == "dpo_loss"
                           else torch.stack(losses).mean())
            stats[loss_key] = float(policy_loss.detach())
            loss = policy_loss + beta_kl * kl_mean + kl_barrier * F.relu(kl_max - kl_snap_cap).pow(2)
        return metrics, loss

    for pg in opt.param_groups:
        pg.setdefault("lr0", pg["lr"])
    for epoch in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        pre, loss = evaluate()
        if epoch == 0:
            initial = pre
        saved = {k: v.detach().clone() for k, v in op2.state_dict().items()}
        saved_opt = copy.deepcopy(opt.state_dict())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(op2.parameters(), 1.0)
        try:
            opt.step()
            with torch.no_grad():
                post, _ = evaluate()
        except Exception:
            # A failed strict replay must never leave a partially committed policy.
            op2.load_state_dict(saved, strict=True)
            opt.load_state_dict(saved_opt)
            raise
        rollback = not (
            _within_or_recover(pre["mean"], post["mean"], kl_mean_cap)
            and _within_or_recover(pre["snap"], post["snap"], kl_snap_cap)
        )
        stats["steps"].append({
            "kl_pre": pre["mean"], "kl_post": post["mean"], "kl_snap_pre": pre["snap"],
            "kl_snap_post": post["snap"], "lr_effective": opt.param_groups[0]["lr"], "rollback": rollback,
        })
        if rollback:
            op2.load_state_dict(saved, strict=True)
            opt.load_state_dict(saved_opt)
            stats["rollbacks"] += 1
            for pg in opt.param_groups:
                pg["lr"] = max(pg["lr"] * 0.5, pg["lr0"] * 0.1)
            final = pre
        else:
            stats["n_train_updates"] += 1
            final = post

    if stats["n_train_updates"] and not stats["rollbacks"]:
        for pg in opt.param_groups:
            pg["lr"] = min(pg["lr"] * 1.15, pg["lr0"])
    # Each step records the attempted update. Iteration metrics describe the retained weights.
    stats.update(
        kl_pre=initial["mean"], kl_post=final["mean"], kl_snap_pre=initial["snap"], kl_snap_post=final["snap"],
        max_head_kl=final["snap"], kl_total=final["total"], lr_effective=opt.param_groups[0]["lr"],
        d_best_lp=final["best"] - initial["best"], d_worst_lp=final["worst"] - initial["worst"],
    )
    return stats


_CRN_TRAIN_BID = 950_000


class _ForkPreflight:
    def __init__(self):
        self.early = {sec: [] for sec in (0, 15)}
        self.empty = 0

    def check(self, it, by_sec, stats, fail_dead):
        warnings = []
        for sec, samples in self.early.items():
            if sec not in by_sec or len(samples) >= 2:
                continue
            data = by_sec[sec]
            samples.append((data["active_snapshots"], max(data["K_unique"], default=0)))
            if len(samples) < 2:
                continue
            active = sum(n for n, _ in samples)
            max_k = max(k for _, k in samples)
            if active == 0 or max_k < 2:
                msg = (f"EARLY_WARN it={it} dead early forks (fork_sec={sec}, two iterations) "
                       f"active_snapshots={active} max_K_unique={max_k}")
                print(msg, flush=True)
                warnings.append(msg)
        if warnings and fail_dead:
            raise RuntimeError("\n".join(warnings))
        self.empty = self.empty + 1 if stats["n_train_updates"] == 0 else 0
        if self.empty >= 3:
            raise RuntimeError(f"EARLY_STOP it={it}: n_train_updates == 0 for 3 consecutive iterations. "
                               f"Check KL rollbacks ({stats.get('rollbacks', 0)} this iteration) and active forks.")


def _parse_fork_secs(value: str) -> Tuple[int, ...]:
    try:
        secs = tuple(int(s) for s in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer seconds") from exc
    if any(s < 0 for s in secs):
        raise argparse.ArgumentTypeError("fork seconds must be non-negative")
    return secs


def _crn_train_chunks(pool, batch_size, rng):
    """Keep single-entry tails unpadded so each family occurs exactly once per epoch."""
    if not pool:
        raise RuntimeError("Empty CRN train pool")
    while True:
        yield from PR.chunk_by_map(pool, batch_size, rng, shuffle=True)


def _crn_val_jobs(args, pool, *, mixed_maps: bool = False):
    """Preassign opponents and reserve a fixed ID range below all training battles."""
    val_rng = random.Random(int(args.seed) + 77777)
    bid_base = _CRN_TRAIN_BID - 3 * len(pool)
    jobs = []
    if mixed_maps:
        base0 = bid_base
        merged = []
        for chunk in PR.chunk_by_map(pool, args.batch_size, val_rng, shuffle=False):
            merged.extend(TV4_TR._assign_scripts(chunk, val_rng))
        for start in range(0, len(merged), args.batch_size):
            batch = merged[start:start + args.batch_size]
            jobs.append((batch, base0 + 3 * start, False))
    else:
        for chunk in PR.chunk_by_map(pool, args.batch_size, val_rng, shuffle=False):
            # False selects the builder's sequential base + 3*i IDs, without CRC offsets.
            jobs.append((TV4_TR._assign_scripts(chunk, val_rng), bid_base, False))
            bid_base += 3 * len(chunk)
    if not jobs:
        raise RuntimeError("Empty CRN validation dataset")
    return jobs


def _crn_validation_pool(stack, args, jobs, tac4, op2, bb2, device, max_sec, wave1):
    workers = getattr(args, "workers", 1)
    if workers == 1:
        return None
    from net.tactic import heads

    tac4.eval()
    op2.eval()
    models = (tac4, op2, None, 1.0, bb2)
    shared = (models, device, max_sec, args.batch_size, args.no_compile, wave1,
              bool(OR.DISABLE_ASSAULT_FILL), getattr(heads, "OPEN_FLANK_POS", True))
    root = stack.enter_context(PR.scratch(getattr(args, "tmp_dir", None)))
    return stack.enter_context(PR.PersistentChunkPool(
        root, jobs, TV4_TR._validation_job, shared, workers=workers, device=device,
        compile_b=None if args.no_compile else args.batch_size, maps=TSPR.SPR_TRAIN_MAPS,
        weights_target=op2,
    ))


def _val_macro(score, hold, destroy):
    return 0.5 * (hold + destroy) if hold is not None and destroy is not None else score


def _evaluate_crn_val(pool, iteration, jobs, tac4, op2, bb2, P, sim_step, device, max_sec, wave1):
    if pool is None:
        tac4.eval()
        models = (tac4, op2, None, 1.0, bb2)
        results = [TV4_TR._validate_chunk(*job, models, device, P, sim_step, max_sec, wave1) for job in jobs]
    else:
        # run() is a barrier. Reuse the same files after consuming this iteration.
        path = pool.root / "policy.pt"
        torch.save(op2.state_dict(), path)
        results = list(pool.run("val", weights_path=path, weights_token=iteration))
    by_task = {"hold": [], "destroy": []}
    for (chunk, _, _), (batch, _, _) in zip(jobs, results, strict=True):
        for entry, score in zip(chunk, batch, strict=True):
            by_task[entry["plan"].get("task", "destroy")].append(score)
    hold, destroy = by_task["hold"], by_task["destroy"]
    score = float(np.mean(hold + destroy))
    val_hold = float(np.mean(hold)) if hold else None
    val_destroy = float(np.mean(destroy)) if destroy else None
    return (
        score, val_hold, val_destroy, _val_macro(score, val_hold, val_destroy),
        sum(p for _, p, _ in results), sum(c for _, _, c in results),
    )


def _check_crn_errors(source, parcel_errors, contract_errors=0, *, budget_errors=0):
    if parcel_errors or contract_errors or budget_errors:
        raise RuntimeError(
            f"CRN {source}: parcel_err={parcel_errors} contract_err={contract_errors} "
            f"max_changes_violations={budget_errors}"
        )


def _observe_events(roll, first, frozen):
    """Absolute first own melee contact and ammo use, including the shared prefix."""
    u = roll.st.u
    events = torch.stack((u["m"], u["a"] < roll.st_root.u["a"]), dim=-1)
    seen = (events & roll.own_mask[..., None]).any(dim=1)
    first.masked_fill_(seen & (first < 0) & ~frozen[:, None], roll.sec)


def _fork_metrics(by_sec, updates):
    result = {}
    for sec, data in by_sec.items():
        # One joint optimizer step counts once for each contributing fork time.
        row = {"active_snapshots": data["active_snapshots"],
               "n_train_updates": updates if data["active_snapshots"] else 0}
        for key in ("K_unique", "q_spread", "ammo_spent"):
            row[key] = round(float(np.mean(data[key])), 6) if data[key] else 0.0
        for key in ("first_contact_s", "first_ammo_s"):
            row[key] = min((v for v in data[key] if v >= 0), default=None)
        result[str(sec)] = row
    return result


def _crn_critic(args, ck, op_ref, device):
    explicit = getattr(args, "vrem_ckpt", None)
    path = explicit if explicit is not None else ck.get("vrem_ckpt")
    expected = ck.get("vrem_sha256")
    if path is not None:
        path = Path(path)
        digest = TV4_TR._verify_sha256_sidecar(path)
        if expected is not None:
            if digest != str(expected).lower():
                raise RuntimeError(f"{path}: SHA-256 mismatch with --op-init vrem_sha256")
        elif explicit is None and not Path(str(path) + ".sha256").is_file():
            raise ValueError(f"{path}: missing V_rem digest and sidecar, specify a trusted --vrem-ckpt")
        head, meta = load_vrem_v2(path, device)
        if (head.summary_dim, head.econ_dim) != (512, RV.ECON_FEAT_DIM):
            raise ValueError("--vrem-ckpt requires BB2 summary_dim=512 and econ_dim=12")
        if ck.get("vrem_ckpt") is not None or expected is not None:
            meta = {**meta, **ck}
        flags = dict(vrem_ckpt=str(path), vrem_sha256=digest, critic_arch="bb512")
    else:
        if expected is not None or ck.get("critic_arch") == "bb512":
            raise ValueError("Missing external V_rem path, specify --vrem-ckpt")
        trained = ck.get("stage") == "critic_3c2" or ck.get("vrem_trained") is True
        if op_ref.v_rem is None or not (trained or (args.smoke and args.op_init is None)):
            raise ValueError("CRN requires --vrem-ckpt or a verified trained embedded V_rem")
        head, meta = op_ref.v_rem, ck
        flags = dict(critic_arch="o2_128", vrem_trained=trained)
    flags["critic_max_sec"] = _critic_horizon(args, args.max_sec, meta)
    return head, flags


def _validate_forks(args):
    op_every = int(ocfg()["decide_s"])
    for sec in (args.fork_sec, *(getattr(args, "fork_secs", None) or ())):
        if sec < 0 or sec % op_every:
            raise ValueError(f"fork seconds must be non-negative multiples of {op_every}")
    early = getattr(args, "early_branch_h", None)
    if early is not None and (early <= 0 or early % 15):
        raise ValueError("--early-branch-h must be a positive multiple of 15")
    if not args.smoke and args.branch_h <= 0:
        raise ValueError("--branch-h must be positive")


def run_op_crn_stage(args: argparse.Namespace) -> Dict[str, Any]:
    torch.manual_seed(int(args.seed))
    chunks_per_iter = int(getattr(args, "chunks_per_iter", 2))
    if chunks_per_iter < 1:
        raise ValueError("--chunks-per-iter must be positive")
    val_every = int(getattr(args, "val_every", 1))
    if val_every < 1:
        raise ValueError("--val-every must be positive")
    _validate_forks(args)
    loss_mode = getattr(args, "loss_mode", None) or "awr"
    freeze_encoder = getattr(args, "freeze_encoder", False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    P = load_params()

    if args.smoke:
        n_tr, n_va, max_sec, iters, k_branches, branch_h = 4, 2, 32, 2, 4, 12
    else:
        n_tr, n_va, max_sec, iters = int(args.n_train), int(args.n_val), int(args.max_sec), int(args.epochs)
        k_branches, branch_h = int(args.k_branches), int(args.branch_h)

    fork_schedule = cycle(getattr(args, "fork_secs", None) or (args.fork_sec,))
    early_h = getattr(args, "early_branch_h", None)
    tr_pool, va_pool, pool_info = TSPR.build_spr_family_pools(
        n_train=n_tr, n_val=n_va, seed=int(args.seed) + 303, load_terrain=True,
    )
    rng = random.Random(int(args.seed))
    train_chunks = _crn_train_chunks(tr_pool, args.batch_size, rng)
    val_jobs = _crn_val_jobs(args, va_pool)
    for m in TSPR.SPR_TRAIN_MAPS:
        DU.map_id(m)
        OP_T._get_nav_map(m)

    bb2 = TV4_TR.load_frozen_backbone_v2(args.bb_ckpt, device)
    tac4 = load_frozen_tactic4(args.tac_ckpt, device)
    flags = _configure_tactic4(args, tac4)
    if args.bb_ckpt is not None:
        _verify_bb2_allclose(bb2, getattr(tac4, "_bundled_rel_backbone", None), "bb-ckpt vs T4")
    if args.op_init is not None:
        TV4_TR._verify_sha256_sidecar(Path(args.op_init))
        bundle = OC.restore_bundle(args.op_init, device)
        op2 = bundle["net"].to(device)
        critic2 = bundle["critic"]
        if args.bb_ckpt is not None and isinstance(bundle.get("rel_backbone"), RB2.RelEntityBackboneV2):
            _verify_bb2_allclose(bb2, bundle["rel_backbone"].state_dict(), "bb-ckpt vs op-init")
        elif args.bb_ckpt is None and isinstance(bundle.get("rel_backbone"), RB2.RelEntityBackboneV2):
            bb2 = bundle["rel_backbone"]
            _verify_bb2_allclose(bb2, getattr(tac4, "_bundled_rel_backbone", None), "op-init vs T4")
    else:
        if not args.smoke:
            raise ValueError("--op-init is required for non-smoke --stage crn")
        op2 = ONN2.OperativeNet2().to(device)
        critic2 = ONN2.OperativeCriticV2().to(device)

    op_ref = copy.deepcopy(op2).eval().requires_grad_(False)
    ck = bundle["ck"] if args.op_init is not None else {}
    vrem, critic_flags = _crn_critic(args, ck, op_ref, device)
    flags = {**flags, **critic_flags}
    critic_max_sec = flags["critic_max_sec"]
    eff_daf, eff_w1 = _tactic4_flags(tac4)
    op2.eval().requires_grad_(False)
    op2.heads.requires_grad_(True)
    if not freeze_encoder:
        op2.enc.requires_grad_(True)

    opt = torch.optim.AdamW([p for p in op2.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=1e-4)
    sim_step = PR.stepper(device, args.no_compile, max(args.batch_size, k_branches))
    g_cfg = GCRN.GumbelTopKConfig(
        k_branches=k_branches, seed=int(args.seed),
        allow_swap_proposals=not getattr(args, "no_swap_proposals", False),
    )
    bid_bases = count(_CRN_TRAIN_BID, 3 * args.batch_size)
    n_train_updates = 0
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    summary = {
        "stage": "crn", **flags,
        "chunks_per_iter": chunks_per_iter, "loss_mode": loss_mode,
        "freeze_encoder": freeze_encoder, "swap_proposals": g_cfg.allow_swap_proposals, "val_every": val_every,
        "best_ckpt": None, "best_val_score": None, "best_val_macro": None, "best_iter": None, "n_train_updates": 0,
        "pool_info": pool_info, "history": [],
    }

    def save_checkpoint(path, row):
        OC.save_v2_bundle(
            path, op2, critic=critic2, opt=opt, updates=n_train_updates, rel_backbone=bb2,
            widen_shooter_lord_targets=False, stage="crn_3c3", iteration=row["iter"], loss_mode=loss_mode,
            val_score=row["val_score"], val_macro=row["val_macro"], max_head_kl=row[loss_mode]["max_head_kl"],
            **flags,
        )

    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    validation = ExitStack()
    try:
        OR.DISABLE_ASSAULT_FILL = eff_daf
        val_pool = _crn_validation_pool(validation, args, val_jobs, tac4, op2, bb2, device, max_sec, eff_w1)

        def validate(iteration):
            op2.eval()
            return _evaluate_crn_val(
                val_pool, iteration, val_jobs, tac4, op2, bb2, P, sim_step, device, max_sec, eff_w1,
            )

        # The baseline uses exactly the same jobs and battle IDs, but cannot win best.pt.
        score0, hold0, destroy0, macro0, pe0, ce0 = validate(0)
        summary.update(val_macro_it0=macro0, val_score_it0=score0, val_hold_it0=hold0, val_destroy_it0=destroy0,
                       val_parcel_errs_it0=pe0, val_contract_errs_it0=ce0)
        TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
        print(f"[Op2-CRN it 0/{iters}] val_macro_it0={macro0:+.6f} val_score_it0={score0:+.6f} val_hold_it0={hold0} "
              f"val_destroy_it0={destroy0} p_err={pe0} c_err={ce0}", flush=True)
        preflight = _ForkPreflight()
        for it in range(1, iters + 1):
            op2.eval()
            branch_groups: List[Dict[str, Any]] = []
            fork_secs = []
            by_sec = {}
            by_task = {task: dict(n_active=0, q_spread=[], best_keep_frac=[], best_keep_frac_t0=[], mean_vrem=[])
                       for task in ("destroy", "hold")}
            for chunk_idx in range(chunks_per_iter):
                chunk = next(train_chunks)
                fork_sec = next(fork_schedule)
                fork_secs.append(fork_sec)
                metrics = by_sec.setdefault(fork_sec, dict(K_unique=[], q_spread=[], active_snapshots=0,
                                                           first_contact_s=[], first_ammo_s=[], ammo_spent=[]))
                horizon = early_h if early_h is not None and fork_sec <= 15 else branch_h
                branch_seed = int(args.seed) + ((it - 1) * chunks_per_iter + chunk_idx + 1) * 97
                spec = TV4_TR._build_batch_spec_from_entries(chunk, P, device, rng=rng, bid_base=next(bid_bases))
                roll = HS.HybridRollout(
                    spec, op2, tac4, P, device,
                    greedy_op=True, greedy_tac=True, check_parcels=True,
                    widen_shooter_lord_targets=False, rel_backbone=bb2, rel_mix=1.0,
                    wave1_retreat_safe=eff_w1,
                )
                trk = RV.CampaignTracker(roll, own_side=1)

                with torch.no_grad():
                    first = torch.full((roll.B, 2), -1, device=device, dtype=torch.long)
                    for _s in PR.seconds(spec["map_name"], fork_sec, "crn-root"):
                        roll.step_second(sim_step)
                        _observe_events(roll, first, trk.frozen)
                        trk.update(roll)
                        if bool(trk.frozen.all()):
                            break
                    _check_crn_errors("root", roll.parcel_errors, roll.contract_errors)

                    live = (~trk.frozen).nonzero(as_tuple=True)[0].tolist()
                    if not live:
                        continue
                    inp_all, ctx_all, enc_all = _snapshot_op(roll, op2, for_action=True, done_eff=trk.frozen)
                    g_ord = HR.cyclic_g_order(roll.op_step_idx, roll.G, active_mask=roll.groups.on)
                    phi_fork = trk.potential(roll.st)

                    for b in live:
                        g_ord_b = g_ord[b].tolist() if (torch.is_tensor(g_ord) and g_ord.ndim == 2) else g_ord
                        inp1, ctx1, enc1 = GCRN._slice_single_inp_ctx(inp_all, ctx_all, enc_all, b)
                        gres = GCRN.generate_gumbel_branches_b1(
                            op2, enc1, inp1, ctx1, cfg=g_cfg, g_order=g_ord_b, check_parcels=True, rng_seed=branch_seed + b,
                        )
                        _check_crn_errors(
                            "proposals", gres["parcel_errors"], budget_errors=gres["max_changes_violations"],
                        )
                        acts_b = gres["acts"]
                        outs_b = gres["outs"]
                        K_b = len(acts_b)
                        if K_b < 2:
                            metrics["K_unique"].append(K_b)
                            continue
                        # Deduplicate identical executed group results BEFORE launching CRN forks
                        exec_grp = _cat_groups([o["new"] for o in outs_b])
                        uniq_idx = _dedup_executed_indices(exec_grp, K_b)
                        metrics["K_unique"].append(len(uniq_idx))
                        if len(uniq_idx) < 2:
                            continue
                        acts_u = [acts_b[i] for i in uniq_idx]
                        outs_u = [outs_b[i] for i in uniq_idx]
                        K_u = len(acts_u)

                        # Fork packed CRN rollout via HybridRollout.gather (automatically clones HistoryRing1s!)
                        fork = roll.gather([b] * K_u)
                        f_trk = RV.CampaignTracker(fork, own_side=1)
                        events = first[b].expand(K_u, -1).clone()
                        f_groups = _cat_groups([o["new"] for o in outs_u])
                        f_task = torch.cat([o["task"] for o in outs_u], dim=0)
                        f_moved = torch.cat([o["moved"] for o in outs_u], dim=0)
                        fork.apply_op(f_groups, f_task, f_moved, fork.seer.peek(fork.st))
                        # Do NOT re-run operative on fork.sec when fork.sec % fork.op_every == 0 (preserve chosen branch!)
                        if fork.sec % fork.op_every == 0:
                            fork.skip_op_once = True
                        for _k in PR.seconds(spec["map_name"], horizon, f"crn-fork b={b}"):
                            fork.step_second(sim_step)
                            _observe_events(fork, events, f_trk.frozen)
                            f_trk.update(fork)
                            if bool(f_trk.frozen.all()):
                                break
                        _check_crn_errors("fork", fork.parcel_errors, fork.contract_errors)
                        contact, ammo = events.T.tolist()
                        metrics["first_contact_s"].extend(contact)
                        metrics["first_ammo_s"].extend(ammo)
                        spent = (fork.st_root.u["a"] - fork.st.u["a"]).clamp_min(0)
                        metrics["ammo_spent"].extend((spent * fork.own_mask).sum(1).tolist())
                        # Bootstrap terminal or V_rem value for each branch
                        u_end = torch.where(f_trk.frozen, f_trk.u_term, torch.zeros_like(f_trk.u_term))
                        task = chunk[b]["plan"].get("task", "destroy")
                        diag = by_task[task]
                        unfin = ~f_trk.frozen
                        if bool(unfin.any()):
                            summary_e, econ_e = _critic_inputs(
                                fork, op_ref, critic_max_sec, bb512=flags["critic_arch"] == "bb512",
                            )
                            vr_e = vrem(summary_e, econ_feats=econ_e, done=f_trk.frozen)
                            diag["mean_vrem"].extend(vr_e["v_mean"][unfin].tolist())
                            u_est = f_trk.potential(fork.st) + vr_e["v_mean"]
                            u_end = torch.where(unfin, u_est, u_end)
                        rets = (u_end - phi_fork[b]).detach()
                        branch_groups.append({
                            "task": task, "task_stats": diag, "fork_sec": fork_sec,
                            "fork_stats": metrics,
                            "inp1": inp1,
                            "ctx1": ctx1,
                            "act_k": GCRN.stack_branch_acts(acts_u),
                            "g_order": g_ord_b,
                            "returns": rets,
                        })

            if loss_mode == "dpo":
                stats = _listwise_dpo_v2_step(
                    op2, op_ref, opt, branch_groups, tau_dpo=args.tau_dpo, beta_dpo=args.beta_dpo,
                    beta_kl=args.beta_kl, min_q_spread=args.min_q_spread, kl_barrier=args.kl_barrier,
                    kl_mean_cap=args.kl_mean_cap, kl_snap_cap=args.kl_snap_cap,
                )
            else:
                stats = _listwise_awr_v2_step(
                    op2, op_ref, opt, branch_groups, tau_awr=args.tau_awr, beta_kl=args.beta_kl, kl_cap=args.kl_cap,
                )
            n_train_updates += stats["n_train_updates"]
            summary["n_train_updates"] = n_train_updates
            val_macro = val_score = val_hold = val_destroy = val_p_errs = val_c_errs = None
            row = {
                "by_task": {
                    task: {key: values if key == "n_active" else (float(np.mean(values)) if values else None)
                           for key, values in diag.items()}
                    for task, diag in by_task.items()
                },
                "by_fork_sec": _fork_metrics(by_sec, stats["n_train_updates"]),
                "iter": it, "n_forks": len(branch_groups), "fork_secs": fork_secs, loss_mode: stats,
                "n_train_updates": n_train_updates, "val_score": val_score,
                "val_macro": val_macro, "val_hold": val_hold, "val_destroy": val_destroy,
                "val_parcel_errs": val_p_errs, "val_contract_errs": val_c_errs,
            }
            summary["history"].append(row)
            try:
                preflight.check(it, by_sec, stats, getattr(args, "fail_on_dead_early_forks", False))
            except RuntimeError as exc:
                row["early_stop"] = str(exc)
                TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
                raise
            if it % val_every == 0 or it == iters:
                val_score, val_hold, val_destroy, val_macro, val_p_errs, val_c_errs = validate(it)
                row.update(val_macro=val_macro, val_score=val_score, val_hold=val_hold, val_destroy=val_destroy,
                           val_parcel_errs=val_p_errs, val_contract_errs=val_c_errs)
            if (n_train_updates > 0 and val_macro is not None and math.isfinite(val_macro)
                    and val_p_errs == val_c_errs == 0
                    and (summary["best_val_macro"] is None or val_macro > summary["best_val_macro"])):
                save_checkpoint(best_ckpt, row)
                summary.update(best_ckpt=str(best_ckpt), best_val_score=val_score, best_val_macro=val_macro, best_iter=it)
            if it % 6 == 0:
                save_checkpoint(out_dir / f"ckpt_it{it:02d}.pt", row)
            if it == iters:
                save_checkpoint(out_dir / "final.pt", row)
            TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
            val_log = "val=skipped" if val_score is None else (
                f"val_macro={val_macro:+.6f} val_score={val_score:+.6f} val_hold={val_hold} val_destroy={val_destroy} "
                f"p_err={val_p_errs} c_err={val_c_errs}"
            )
            print(
                f"[Op2-CRN it {it}/{iters}] forks={len(branch_groups)} {loss_mode}={stats[loss_mode + '_loss']:.5f} "
                f"active_snapshots={stats['active_snapshots']} q_spread={stats['q_spread']:.5f} "
                f"kl_pre={stats['kl_pre']:.6f} kl_post={stats['kl_post']:.6f} "
                f"kl_snap_pre={stats['kl_snap_pre']:.6f} kl_snap_post={stats['kl_snap_post']:.6f} "
                f"lr_effective={stats['lr_effective']:.6g} rb={stats['rollbacks']} "
                f"d_best_lp={stats['d_best_lp']:+.6f} d_worst_lp={stats['d_worst_lp']:+.6f} {val_log} "
                f"by_fork_sec={json.dumps(row['by_fork_sec'], separators=(',', ':'))}",
                flush=True,
            )
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
        validation.close()

    if n_train_updates == 0:
        raise RuntimeError(f"Empty CRN train: no accepted {loss_mode.upper()} updates")
    _require_best(best_ckpt, previous, summary["best_iter"] is not None)
    return summary


class _TrainerParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        opts = super().parse_args(args, namespace)
        opts.loss_mode = opts.loss_mode or "awr"
        dpo_defaults = dict(tau_dpo=0.25, beta_dpo=5.0, min_q_spread=0.05, kl_barrier=150.0,
                            kl_mean_cap=0.015, kl_snap_cap=0.045)
        if opts.loss_mode == "dpo":
            if opts.kl_cap is not None:
                self.error("--kl-cap is only valid for AWR")
            for key, default in dpo_defaults.items():
                if getattr(opts, key) is None:
                    setattr(opts, key, default)
        else:
            for key in dpo_defaults:
                if getattr(opts, key) is not None:
                    self.error(f"--{key.replace('_', '-')} requires --loss-mode dpo")
            if opts.kl_cap is None:
                opts.kl_cap = 0.01
        try:
            _validate_forks(opts)
        except ValueError as exc:
            self.error(str(exc))
        bb512 = opts.stage == "critic" and opts.critic_arch == "bb512"
        if opts.lr is None:
            opts.lr = 3e-4 if bb512 else 2e-4
        if opts.weight_decay is None:
            opts.weight_decay = 0.1 if bb512 else 1e-4
        return opts


def build_argparser() -> argparse.ArgumentParser:
    p = _TrainerParser(description="Stage 2 Step-3C Trainer for OperativeNet2 (kd / critic / crn)")
    PR.add_arguments(p)
    p.add_argument("--stage", choices=("kd", "critic", "crn"), required=True)
    p.add_argument("--out-dir", default="tmp/s2p3_runs/operative_v2")
    p.add_argument("--bb-ckpt", default=None, help="Step 3A RelEntityBackboneV2 best.pt")
    p.add_argument("--tac-ckpt", default=None, help="Step 3B TacticNet4 best.pt")
    wave1 = p.add_mutually_exclusive_group()
    wave1.add_argument("--wave1-retreat", dest="wave1_retreat_safe", action="store_true")
    wave1.add_argument("--no-wave1-retreat", dest="wave1_retreat_safe", action="store_false")
    fill = p.add_mutually_exclusive_group()
    fill.add_argument("--disable-assault-fill", action="store_true")
    fill.add_argument("--allow-assault-fill", dest="disable_assault_fill", action="store_false")
    p.set_defaults(wave1_retreat_safe=None, disable_assault_fill=None)
    p.add_argument("--teacher-op-ckpt", default=None, help="Teacher O1 ckpt for --stage kd")
    p.add_argument("--op-init", default=None, help="Initial OperativeNet2 ckpt for --stage critic / crn")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--early-stop-patience", type=int, default=4, help="KD epochs without improvement, 0 disables")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-train", type=int, default=64)
    p.add_argument("--n-val", type=int, default=16)
    p.add_argument("--cap-train-ticks", type=int, default=300)
    p.add_argument("--cap-val-ticks", type=int, default=80)
    p.add_argument("--max-sec", type=int, default=240)
    p.add_argument("--include-timeout", action="store_true", help="Critic: score open battles at the horizon")
    p.add_argument("--critic-arch", choices=("o2_128", "bb512"), default="o2_128",
                   help="Critic: embedded O2 head (min loss) or standalone frozen-BB2 head (max EV)")
    p.add_argument("--critic-bs", type=int, default=256, help="BB512 examples per optimizer step")
    p.add_argument("--weight-decay", type=float, help="Critic AdamW decay (bb512: 0.1, o2_128: 1e-4)")
    p.add_argument("--vrem-ckpt", help="CRN: standalone bb512 best.pt (must match saved --op-init digest)")
    p.add_argument("--critic-max-sec", type=int, default=None,
                   help="Override Critic horizon or CRN clock (default: selected critic metadata, then --max-sec)")
    p.add_argument("--k-branches", type=int, default=4)
    p.add_argument("--chunks-per-iter", type=int, default=2, help="CRN map batches per iteration")
    p.add_argument("--loss-mode", choices=("dpo", "awr"), default=None)
    p.add_argument("--freeze-encoder", action="store_true", help="CRN: train only OperativeNet2.heads")
    p.add_argument("--no-swap-proposals", action="store_true", help="Disable MOVE/KEEP exchanges only")
    p.add_argument("--val-every", type=int, default=1, help="CRN validation interval (also at start and end)")
    p.add_argument("--branch-h", type=int, default=90)
    p.add_argument("--early-branch-h", type=int, help="Override --branch-h at t=0/15 (multiple of 15 s)")
    p.add_argument("--fork-sec", type=int, default=15)
    p.add_argument("--fail-on-dead-early-forks", action="store_true")
    p.add_argument("--fork-secs", type=_parse_fork_secs, default=None,
                   help="CRN fork seconds cycled across chunks, e.g. 0,15,60,120,240 (overrides --fork-sec)")
    p.add_argument("--lr", type=float, help="Learning rate (bb512 critic: 3e-4, otherwise 2e-4)")
    p.add_argument("--tau-awr", type=float, default=0.25)
    p.add_argument("--tau-dpo", type=float, default=None)
    p.add_argument("--beta-dpo", type=float, default=None)
    p.add_argument("--min-q-spread", type=float, default=None)
    p.add_argument("--kl-barrier", type=float, default=None)
    p.add_argument("--kl-mean-cap", type=float, default=None)
    p.add_argument("--kl-snap-cap", type=float, default=None)
    p.add_argument("--beta-kl", type=float, default=1.5)
    p.add_argument("--kl-cap", type=float, default=None, help="Legacy AWR per-head KL cap")
    p.add_argument("--zone-fit", action="store_true", help="Enable Q10 zone_fit check in KD")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=20261216)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    if args.stage == "kd":
        run_op_kd_stage(args)
    elif args.stage == "critic":
        run_op_critic_stage(args)
    else:
        run_op_crn_stage(args)


if __name__ == "__main__":
    main()
