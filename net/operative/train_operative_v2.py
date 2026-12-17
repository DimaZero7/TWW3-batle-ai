"""Stage 2 Step-3C Trainer for `OperativeNet2` (`--stage kd`, `--stage critic`, `--stage crn`).

Implements the clean three-phase Stage 2 training schedule for `OperativeNet2` (`kind="operative_v2"`):
  - **3C.1 (`--stage kd`)**: Conditional autoregressive KD under frozen `RelEntityBackboneV2` (3A) +
    frozen `TacticNet4` (3B) + teacher `rel_dpo_v1.pt`, with `rel_mix=1.0`, `17ch` physical map
    (`card_layers=False`, zero `card8`), `GroupUnitPooling` (`members`, `targets`, `verb_oh`, `pace_oh`),
    `cyclic_g_order` over all active groups `0..G-1`, and optional `--zone-fit` Q10 check.
  - **3C.2 (`--stage critic`)**: Calibration of `TwinRemainingValueHead (128, econ=12, bins=51, HL-Gauss)`
    on completed `O2_kd + T4 + BB2` battles (`target = U_term - Phi(s_t)`, terminal `0`, val MAE & corr).
  - **3C.3 (`--stage crn`)**: `Gumbel-CRN (K=4) + Listwise AWR` with common random numbers via
    `HybridRollout.gather` (including cloned `HistoryRing1s`), branch deduplication on executed actions,
    `strict_given=True` (`masked_given == 0`), and per-head `KL <= 0.01` to `O2_kd` ref with rollback.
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
from itertools import count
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


def _checkpoint_stamp(path: Path) -> Optional[Tuple[int, int, int]]:
    if path.is_file():
        stat = path.stat()
        if stat.st_size:
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
    return None


def _require_best(path: Path, previous: Optional[Tuple[int, int, int]], saved: bool) -> None:
    # save_v2_bundle atomically replaces the file. An old best.pt cannot certify this run.
    current = _checkpoint_stamp(path)
    if not saved or current is None or current == previous:
        raise RuntimeError(f"No new or updated checkpoint for this run: {path}")


def _collect_op_split(args, root, name, pool, models, device, max_sec, seed, fn, bid_bases, cap=None):
    """Assign ID ranges in the parent, including padded tails and parallel jobs."""
    rng = random.Random(seed)
    workers = getattr(args, "workers", 1)
    chunks = PR.chunk_by_map(pool, args.batch_size, rng, legacy_tail=workers == 1)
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
                if r_obj.axes is None:
                    r_obj.axes = FR.Axes.of(raw_t, r_obj.side_t, r_obj.st.bounds)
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


def _critic_job(job, shared, sink):
    chunk, _, bid_base = job
    models, device, max_sec, batch_size, no_compile, include_timeout = shared
    P, sim_step = TV4_TR.rollout_runtime(device, no_compile, batch_size)
    _collect_vrem_dataset(chunk, *models, P, sim_step, device, max_sec=max_sec, sink=sink,
                          bid_base=bid_base, include_timeout=include_timeout)


def _snapshot_op(roll: HS.HybridRollout, op2: ONN2.OperativeNet2, *, for_action: bool = False):
    raw = roll.seer.peek(roll.st)
    roll.push_history_once(raw)
    if roll.axes is None:
        roll.axes = FR.Axes.of(raw, roll.side_t, roll.st.bounds)
    # A value-only snapshot must not alter groups between scheduled operative ticks.
    groups = roll.groups if for_action else roll.groups.clone()
    groups.drop_dead(raw)
    inp = roll._build_op_input(raw, roll.sec, groups=groups)
    ctx = ONN.ctx_of(inp, raw, roll.axes, groups)
    return inp, ctx, op2.enc(op2._with_group_oh(inp, ctx))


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
    sink: Optional[PR.ChunkWriter] = None,
) -> List[Dict[str, torch.Tensor]]:
    rng = random.Random(int(seed))
    chunks = TV4_TR._chunk_by_map(entries, batch_size, rng, shuffle=True) if sink is None else [entries]
    items = [] if sink is None else sink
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
            with torch.no_grad():
                for sec in PR.seconds(spec["map_name"], max_sec, "critic"):
                    roll.step_second(sim_step)
                    trk.update(roll)
                    if bool(trk.frozen.all()):
                        break
                    if sec % roll.op_every == 0:
                        assert roll.axes is not None and bool(roll.groups.on.any()), "Critic snapshot missing initialized groups from strategist_to_groups!"
                        _, _, enc_o = _snapshot_op(roll, op2)
                        econ = RV.extract_economy_features(roll.st, roll.st_root, float(roll.sec), card=roll.card, max_sec=float(max_sec), own_side=1)
                        phi = trk.potential(roll.st)
                        snaps.append({
                            "summary": enc_o["summary"].detach().cpu(),
                            "econ": econ.detach().cpu(),
                            "phi": phi.detach().cpu(),
                            "done": trk.frozen.detach().cpu().clone(),
                            "n_groups_on": int(roll.groups.on.sum().item()),
                        })
                if include_timeout and not bool(trk.frozen.all()):
                    trk.update(roll, timeout_on_horizon=True)
            fin_b = trk.frozen.detach().cpu()
            timeout_b = ((trk.outcome == int(CR.OutcomeKind.TIMEOUT_ATT)) |
                         (trk.outcome == int(CR.OutcomeKind.TIMEOUT_DEF))).cpu()
            u_term = trk.u_term.detach().cpu()
            for sn in snaps:
                v_tgt = torch.where(sn["done"], torch.zeros_like(u_term), u_term - sn["phi"])
                items.append({
                    "summary": sn["summary"],
                    "econ": sn["econ"],
                    "target": v_tgt,
                    "done": sn["done"],
                    "fin_end": fin_b,
                    "timeout": timeout_b,
                    "n_groups_on": sn["n_groups_on"],
                })
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
    return items if sink is None else []


@PR.with_scratch
def run_op_critic_stage(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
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

    for nm, prm in op2.named_parameters():
        prm.requires_grad_(nm.startswith("v_rem."))
    op2.eval()
    models = (bb2, tac4, op2)
    bid_bases = count(930_000, 3 * args.batch_size)
    tr_ds = _collect_op_split(args, root, "train", tr_pool, models, device, max_sec,
                              args.seed + 3, _critic_job, bid_bases)
    va_ds = _collect_op_split(args, root, "val", va_pool, models, device, max_sec,
                              args.seed + 9, _critic_job, bid_bases)
    if not tr_ds or not va_ds:
        raise RuntimeError("Empty critic train or validation dataset")

    opt = torch.optim.AdamW(op2.v_rem.parameters(), lr=float(args.lr), weight_decay=1e-4)
    best_val = float("inf")
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    history = []

    for ep in range(1, epochs + 1):
        op2.v_rem.train()
        tr_ds.shuffle(int(args.seed) + ep)
        tr_l = []
        for it_d in tr_ds:
            fin_m = it_d["fin_end"].to(device)
            dn = it_d["done"].to(device)
            live = (~dn) & fin_m
            if not bool(live.any()):
                continue
            opt.zero_grad(set_to_none=True)
            res = op2.v_rem.compute_loss(
                it_d["summary"].to(device), it_d["target"].to(device),
                econ_feats=it_d["econ"].to(device), done=dn, weights=live.float(),
            )
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(op2.v_rem.parameters(), 1.0)
            opt.step()
            tr_l.append(float(res["loss"].detach().item()))
        if not tr_l:
            raise RuntimeError("Empty critic train: no live snapshots from completed battles")

        op2.v_rem.eval()
        va_l, preds, tgts = [], [], []
        n_val_fin = n_val_to = 0
        with torch.no_grad():
            for it_d in va_ds:
                dn = it_d["done"].to(device)
                fin_m = it_d["fin_end"].to(device)
                tg = it_d["target"].to(device)
                live = (~dn) & fin_m
                n_live = int(live.sum().item())
                if n_live == 0:
                    continue
                n_val_fin += n_live
                n_val_to += int((live & it_d["timeout"].to(device)).sum().item())
                res = op2.v_rem.compute_loss(
                    it_d["summary"].to(device), tg, econ_feats=it_d["econ"].to(device), done=dn, weights=live.float(),
                )
                va_l.append(float(res["loss"].item()))
                preds.extend(res["pred"][live].cpu().tolist())
                tgts.extend(tg[live].cpu().tolist())
        if n_val_fin == 0:
            raise RuntimeError("Critic n_val_fin == 0: no live validation snapshots from completed battles")
        m_tr = float(np.mean(tr_l))
        m_va = float(np.mean(va_l))
        corr = _pearson_corr(np.asarray(preds), np.asarray(tgts))
        mae = float(np.mean(np.abs(np.asarray(preds) - np.asarray(tgts))))
        history.append({"epoch": ep, "train_loss": m_tr, "val_loss": m_va, "val_mae": mae,
                        "val_corr": corr, "n_val_fin": n_val_fin, "n_val_to": n_val_to})
        if math.isfinite(m_va) and m_va < best_val:
            best_val = m_va
            OC.save_v2_bundle(
                best_ckpt, op2, critic=critic2, opt=opt, updates=ep,
                rel_backbone=bb2, widen_shooter_lord_targets=False,
                stage="critic_3c2", val_loss=best_val, val_corr=corr, critic_max_sec=max_sec, **flags,
            )
        print(f"[Op2-Critic ep {ep}/{epochs}] tr={m_tr:.4f} val={m_va:.4f} mae={mae:.4f} "
              f"corr={corr:.3f} n_val_fin={n_val_fin} n_val_to={n_val_to}", flush=True)

    _require_best(best_ckpt, previous, math.isfinite(best_val))
    summary = {"stage": "critic", **flags, "best_ckpt": str(best_ckpt), "best_val_loss": float(best_val),
               "pool_info": pool_info, "history": history}
    TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 3C.3: Gumbel-CRN + Listwise AWR (`--stage crn`)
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


def _listwise_awr_v2_step(
    op2: ONN2.OperativeNet2,
    op_ref: ONN2.OperativeNet2,
    opt: torch.optim.Optimizer,
    branch_groups: Sequence[Dict[str, Any]],
    *,
    tau_awr: float = 0.25,
    adv_clip: float = 2.0,
    beta_kl: float = 1.5,
    kl_cap: float = 0.01,
    epochs: int = 3,
) -> Dict[str, Any]:
    op_ref.eval()
    ref_cache = []
    with torch.no_grad():
        for bg in branch_groups:
            inp1, ctx1 = bg["inp1"], bg["ctx1"]
            act_k = bg["act_k"]
            K = act_k["keep"].shape[0]
            inpK, ctxK = GCRN._expand_inp_ctx(inp1, ctx1, K)
            enc_ref1 = op_ref.enc(op_ref._with_group_oh(inp1, ctx1))
            idx0 = torch.zeros((K,), dtype=torch.long, device=ctx1.raw.device)
            enc_refK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc_ref1.items()}
            o_ref = ONN.choose(
                enc_refK, inpK, ctxK, op_ref.heads, act=act_k, greedy=True,
                verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
                g_order=bg["g_order"], collect_kl=True, strict_given=True,
            )
            if bool(o_ref["masked_given"].any()):
                raise RuntimeError("strict_given failure in ref cache!")
            rets = bg["returns"].float().to(ctx1.raw.device)
            adv = rets - rets.mean()
            w = F.softmax(adv.clamp(-adv_clip, adv_clip) / max(float(tau_awr), 1e-4), dim=0)
            ref_cache.append({
                "inp1": inp1, "ctx1": ctx1, "inpK": inpK, "ctxK": ctxK,
                "act_k": act_k, "g_order": bg["g_order"], "kl_ref": o_ref["kl_steps"], "weights": w.detach(),
            })

    rollbacks = 0
    accepted_updates = 0
    last_stats = {"awr_loss": 0.0, "max_head_kl": 0.0, "kl_total": 0.0, "rollbacks": 0}
    for _ep in range(int(epochs)):
        saved = {k: v.detach().clone() for k, v in op2.state_dict().items()}
        saved_opt = copy.deepcopy(opt.state_dict())
        op2.train()
        opt.zero_grad(set_to_none=True)
        awr_ls, kl_ls = [], []
        max_hkl_batch = 0.0
        for rc in ref_cache:
            K = rc["act_k"]["keep"].shape[0]
            enc1 = op2.enc(op2._with_group_oh(rc["inp1"], rc["ctx1"]))
            idx0 = torch.zeros((K,), dtype=torch.long, device=rc["ctx1"].raw.device)
            encK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc1.items()}
            o_c = ONN.choose(
                encK, rc["inpK"], rc["ctxK"], op2.heads, act=rc["act_k"], greedy=True,
                verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
                g_order=rc["g_order"], collect_kl=True, strict_given=True,
            )
            if bool(o_c["masked_given"].any()):
                raise RuntimeError("strict_given violation during OperativeNet2 Listwise AWR update!")
            lp_n = o_c["lp"] / o_c["n_choices"].float().clamp(min=1.0)
            awr_l = -(rc["weights"] * lp_n).sum()
            kl_d = GCRN.per_head_exact_kl(o_c["kl_steps"], rc["kl_ref"])
            awr_ls.append(awr_l)
            kl_ls.append(kl_d["total"])
            max_hkl_batch = max(max_hkl_batch, float(kl_d["max_head_kl"].detach().item()))

        if awr_ls:
            loss = torch.stack(awr_ls).mean() + float(beta_kl) * torch.stack(kl_ls).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(op2.parameters(), 1.0)
            opt.step()

        # Verify per-head exact KL <= kl_cap with strict rollback!
        op2.eval()
        max_hkl_post = 0.0
        kl_mean_post = 0.0
        with torch.no_grad():
            for rc in ref_cache:
                K = rc["act_k"]["keep"].shape[0]
                enc1 = op2.enc(op2._with_group_oh(rc["inp1"], rc["ctx1"]))
                idx0 = torch.zeros((K,), dtype=torch.long, device=rc["ctx1"].raw.device)
                encK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc1.items()}
                o_p = ONN.choose(
                    encK, rc["inpK"], rc["ctxK"], op2.heads, act=rc["act_k"], greedy=True,
                    verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
                    g_order=rc["g_order"], collect_kl=True, strict_given=True,
                )
                kl_p = GCRN.per_head_exact_kl(o_p["kl_steps"], rc["kl_ref"])
                max_hkl_post = max(max_hkl_post, float(kl_p["max_head_kl"].item()))
                kl_mean_post += float(kl_p["total"].item()) / max(len(ref_cache), 1)
        if max_hkl_post > float(kl_cap):
            op2.load_state_dict(saved, strict=True)
            opt.load_state_dict(saved_opt)
            rollbacks += 1
            for pg in opt.param_groups:
                pg["lr"] *= 0.25
            last_stats["max_head_kl"] = max_hkl_post
            continue
        if awr_ls:
            accepted_updates += 1
        last_stats = {
            "awr_loss": float(torch.stack(awr_ls).mean().detach().item()) if awr_ls else 0.0,
            "max_head_kl": max_hkl_post,
            "kl_total": kl_mean_post,
            "rollbacks": rollbacks,
        }
    last_stats["rollbacks"] = rollbacks
    last_stats["n_train_updates"] = accepted_updates
    return last_stats


_CRN_TRAIN_BID = 950_000


def _crn_train_chunks(pool, batch_size, rng):
    """Keep single-entry tails unpadded so each family occurs exactly once per epoch."""
    if not pool:
        raise RuntimeError("Empty CRN train pool")
    while True:
        yield from PR.chunk_by_map(pool, batch_size, rng, shuffle=True)


def _crn_val_jobs(args, pool):
    """Preassign opponents and reserve a fixed ID range below all training battles."""
    val_rng = random.Random(int(args.seed) + 77777)
    bid_base = _CRN_TRAIN_BID - 3 * len(pool)
    jobs = []
    for chunk in PR.chunk_by_map(pool, args.batch_size, val_rng, shuffle=False):
        # False selects the builder's sequential base + 3*i IDs, without CRC offsets.
        jobs.append((TV4_TR._assign_scripts(chunk, val_rng), bid_base, False))
        bid_base += 3 * len(chunk)
    if not jobs:
        raise RuntimeError("Empty CRN validation dataset")
    return jobs


def _evaluate_crn_val(args, jobs, tac4, op2, bb2, P, sim_step, device, max_sec, wave1):
    from net.tactic import heads

    tac4.eval()
    models = (tac4, op2, None, 1.0, bb2)
    workers = getattr(args, "workers", 1)
    if workers == 1:
        results = [TV4_TR._validate_chunk(*job, models, device, P, sim_step, max_sec, wave1) for job in jobs]
    else:
        shared = (models, device, max_sec, args.batch_size, args.no_compile, wave1,
                  bool(OR.DISABLE_ASSAULT_FILL), getattr(heads, "OPEN_FLANK_POS", True))
        with PR.scratch(getattr(args, "tmp_dir", None)) as root:
            results = list(PR.run_jobs(
                root, "val", jobs, TV4_TR._validation_job, shared, workers=workers, device=device,
                compile_b=None if args.no_compile else args.batch_size, maps=TSPR.SPR_TRAIN_MAPS,
            ))
    # PR.run_jobs merges in submission order, even when workers finish out of order.
    by_task = {"hold": [], "destroy": []}
    for (chunk, _, _), (batch, _, _) in zip(jobs, results, strict=True):
        for entry, score in zip(chunk, batch, strict=True):
            by_task[entry["plan"].get("task", "destroy")].append(score)
    hold, destroy = by_task["hold"], by_task["destroy"]
    return (
        float(np.mean(hold + destroy)),
        float(np.mean(hold)) if hold else None,
        float(np.mean(destroy)) if destroy else None,
        sum(p for _, p, _ in results), sum(c for _, _, c in results),
    )


def run_op_crn_stage(args: argparse.Namespace) -> Dict[str, Any]:
    chunks_per_iter = int(getattr(args, "chunks_per_iter", 2))
    if chunks_per_iter < 1:
        raise ValueError("--chunks-per-iter must be positive")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    P = load_params()

    if args.smoke:
        n_tr, n_va, max_sec, iters, k_branches, branch_h, fork_sec = 4, 2, 32, 2, 4, 12, 15
    else:
        n_tr, n_va, max_sec, iters = int(args.n_train), int(args.n_val), int(args.max_sec), int(args.epochs)
        k_branches, branch_h, fork_sec = int(args.k_branches), int(args.branch_h), int(args.fork_sec)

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

    critic_max_sec = _critic_horizon(args, args.max_sec, bundle["ck"] if args.op_init is not None else None)
    eff_daf, eff_w1 = _tactic4_flags(tac4)
    op_ref = copy.deepcopy(op2).eval()
    for prm in op_ref.parameters():
        prm.requires_grad_(False)
    for prm in op2.parameters():
        prm.requires_grad_(True)
    # Keep v_rem calibrated weights fixed while policy AWR updates operative actor
    for prm in op2.v_rem.parameters():
        prm.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in op2.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=1e-4)
    sim_step = PR.stepper(device, args.no_compile, max(args.batch_size, k_branches))
    g_cfg = GCRN.GumbelTopKConfig(k_branches=k_branches, seed=int(args.seed))
    bid_bases = count(_CRN_TRAIN_BID, 3 * args.batch_size)
    n_train_updates = 0
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    best_val_score = -float("inf")
    history = []

    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    try:
        OR.DISABLE_ASSAULT_FILL = eff_daf
        for it in range(1, iters + 1):
            op2.eval()
            branch_groups: List[Dict[str, Any]] = []
            for chunk_idx in range(chunks_per_iter):
                chunk = next(train_chunks)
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
                    for _s in PR.seconds(spec["map_name"], fork_sec, "crn-root"):
                        roll.step_second(sim_step)
                        trk.update(roll)
                        if bool(trk.frozen.all()):
                            break

                    inp_all, ctx_all, enc_all = _snapshot_op(roll, op2, for_action=True)
                    g_ord = HR.cyclic_g_order(roll.op_step_idx, roll.G, active_mask=roll.groups.on)
                    phi_fork = trk.potential(roll.st)

                    for b in range(roll.B):
                        if bool(trk.frozen[b].item()):
                            continue
                        g_ord_b = g_ord[b].tolist() if (torch.is_tensor(g_ord) and g_ord.ndim == 2) else g_ord
                        inp1, ctx1, enc1 = GCRN._slice_single_inp_ctx(inp_all, ctx_all, enc_all, b)
                        gres = GCRN.generate_gumbel_branches_b1(
                            op2, enc1, inp1, ctx1, cfg=g_cfg, g_order=g_ord_b, check_parcels=True, rng_seed=branch_seed + b,
                        )
                        acts_b = gres["acts"]
                        outs_b = gres["outs"]
                        K_b = len(acts_b)
                        if K_b < 2:
                            continue
                        # Deduplicate identical executed group results BEFORE launching CRN forks
                        exec_grp = _cat_groups([o["new"] for o in outs_b])
                        uniq_idx = _dedup_executed_indices(exec_grp, K_b)
                        if len(uniq_idx) < 2:
                            continue
                        acts_u = [acts_b[i] for i in uniq_idx]
                        outs_u = [outs_b[i] for i in uniq_idx]
                        K_u = len(acts_u)

                        # Fork packed CRN rollout via HybridRollout.gather (automatically clones HistoryRing1s!)
                        fork = roll.gather([b] * K_u)
                        f_trk = RV.CampaignTracker(fork, own_side=1)
                        f_groups = _cat_groups([o["new"] for o in outs_u])
                        f_task = torch.cat([o["task"] for o in outs_u], dim=0)
                        f_moved = torch.cat([o["moved"] for o in outs_u], dim=0)
                        fork.apply_op(f_groups, f_task, f_moved, fork.seer.peek(fork.st))
                        # Do NOT re-run operative on fork.sec when fork.sec % fork.op_every == 0 (preserve chosen branch!)
                        if fork.sec % fork.op_every == 0:
                            fork.skip_op_once = True
                        for _k in PR.seconds(spec["map_name"], branch_h, f"crn-fork b={b}"):
                            fork.step_second(sim_step)
                            f_trk.update(fork)
                            if bool(f_trk.frozen.all()):
                                break
                        # Bootstrap terminal or V_rem value for each branch
                        u_end = torch.where(f_trk.frozen, f_trk.u_term, torch.zeros_like(f_trk.u_term))
                        unfin = ~f_trk.frozen
                        if bool(unfin.any()):
                            _, _, enc_e = _snapshot_op(fork, op2)
                            econ_e = RV.extract_economy_features(
                                fork.st, fork.st_root, float(fork.sec), card=fork.card, max_sec=float(critic_max_sec), own_side=1,
                            )
                            vr_e = op2.v_rem(enc_e["summary"], econ_feats=econ_e, done=f_trk.frozen)
                            u_est = f_trk.potential(fork.st) + vr_e["v_mean"]
                            u_end = torch.where(unfin, u_est, u_end)
                        rets = (u_end - phi_fork[b]).detach()
                        branch_groups.append({
                            "inp1": inp1,
                            "ctx1": ctx1,
                            "act_k": GCRN.stack_branch_acts(acts_u),
                            "g_order": g_ord_b,
                            "returns": rets,
                        })

            awr_st = _listwise_awr_v2_step(
                op2, op_ref, opt, branch_groups,
                tau_awr=float(args.tau_awr), beta_kl=float(args.beta_kl), kl_cap=float(args.kl_cap),
            ) if branch_groups else {"awr_loss": 0.0, "max_head_kl": 0.0, "kl_total": 0.0, "rollbacks": 0, "n_train_updates": 0}
            n_train_updates += awr_st["n_train_updates"]

            # Held-out validation evaluation (strictly one map per batch!)
            op2.eval()
            val_score, val_hold, val_destroy, val_p_errs, val_c_errs = _evaluate_crn_val(
                args, val_jobs, tac4, op2, bb2, P, sim_step, device, max_sec, eff_w1,
            )

            row = {"iter": it, "n_forks": len(branch_groups), "awr": awr_st, "val_score": val_score,
                   "val_hold": val_hold, "val_destroy": val_destroy,
                   "val_parcel_errs": val_p_errs, "val_contract_errs": val_c_errs}
            history.append(row)
            if n_train_updates > 0 and val_c_errs == 0 and val_p_errs == 0 and math.isfinite(val_score) and val_score >= best_val_score:
                best_val_score = val_score
                OC.save_v2_bundle(
                    best_ckpt, op2, critic=critic2, opt=opt, updates=n_train_updates,
                    rel_backbone=bb2, widen_shooter_lord_targets=False,
                    stage="crn_3c3", val_score=val_score, max_head_kl=awr_st["max_head_kl"],
                    critic_max_sec=critic_max_sec, **flags,
                )
            summary = {
                "stage": "crn", **flags, "chunks_per_iter": chunks_per_iter, "n_train_updates": n_train_updates,
                "best_ckpt": str(best_ckpt) if math.isfinite(best_val_score) else None,
                "best_val_score": best_val_score if math.isfinite(best_val_score) else None,
                "pool_info": pool_info, "history": history,
            }
            TV4_TR.atomic_write_json(out_dir / "metrics.json", summary)
            print(
                f"[Op2-CRN it {it}/{iters}] forks={len(branch_groups)} awr={awr_st['awr_loss']:.4f} "
                f"kl_max={awr_st['max_head_kl']:.5f} rb={awr_st['rollbacks']} val_score={val_score:+.4f} "
                f"val_hold={val_hold} val_destroy={val_destroy} p_err={val_p_errs} c_err={val_c_errs}",
                flush=True,
            )
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf

    if n_train_updates == 0:
        raise RuntimeError("Empty CRN train: no accepted AWR updates (no valid branch groups or all updates rolled back)")
    _require_best(best_ckpt, previous, math.isfinite(best_val_score))
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 Step-3C Trainer for OperativeNet2 (kd / critic / crn)")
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
    p.add_argument("--critic-max-sec", type=int, default=None,
                   help="Override Critic horizon or CRN V_rem time scale (default: --op-init metadata, then --max-sec)")
    p.add_argument("--k-branches", type=int, default=4)
    p.add_argument("--chunks-per-iter", type=int, default=2, help="CRN map batches per AWR iteration")
    p.add_argument("--branch-h", type=int, default=90)
    p.add_argument("--fork-sec", type=int, default=15)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--tau-awr", type=float, default=0.25)
    p.add_argument("--beta-kl", type=float, default=1.5)
    p.add_argument("--kl-cap", type=float, default=0.01)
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
