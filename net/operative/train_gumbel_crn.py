"""Gumbel-CRN + Residual HL-Gauss `V_rem` + Centered Pairwise CRN Loss + Listwise AWR (`net/operative/train_gumbel_crn.py`).

Implements the Group B (Hydrogen-1 / Neon-3 / Astra-1) SCOR-CF core:
  1. `extract_operative_head_logits` + `generate_gumbel_branches`:
       Autoregressive Gumbel-Top-K temperature-mixture branch generator on real `OperativeNet` logits
       with exact dependent-head recomputation (`TG.grow`, `TG.turn_ok`, `turn`, `cell`, `SP.clamp`,
       `zone_stick_m`), `HYBRID_MAX_CHANGES=4` compliance, `parcel_errors == 0` check, and physical
       distinctness filter (`shift >= 64m` or `1 - IoU(target) >= 0.5`).
  2. `centered_crn_loss` & `pairwise_crn_mse_o_k2`:
       O(K) Centered Pairwise CRN Difference Loss mathematically identical to O(K^2) pairwise MSE
       (`max_diff < 1e-6`), plus Huber variant, over ALL K branches (winners AND losers).
  3. `CoordinationHead`:
       Compact ~55k-param evaluator `f(s, k_act) + sum_i u_i + sum_{i<j} J_spec_ij` (< 2 ms CPU @ B=1).
  4. `per_head_exact_kl` & `listwise_awr_step`:
       Listwise AWR across ALL K branches with per-head `exact_kl_to_ref <= 0.01` (NO `_soft_cell_3x3_nll`).
  5. `CompactFP16ReplayBuffer`:
       Deduplicated fp16/int8/int16 RAM buffer for 900s trajectories & K-branch CRN forks.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import branch_rollout as BR
from net.common import campaign_reward as CR
from net.common import hybrid_snapshot as HS
from net.common import remaining_value as RV
from net.matchup import duel as DU
from net.operative import cfg as ocfg
from net.operative import ckpt as OC
from net.operative import env as OEN
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.operative import step as SP
from net.operative import target as TG
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import ckpt as TK
from net.tactic import decide as DC
from net.tactic import parcel as PC
from net.tactic import raw as TR
from sim import battle as sim_battle


# ===========================================================================
# 0. Map Preloading (Zero torch.compile Recompiles), Atomic IO & Fixed-B Packing
# ===========================================================================

def preload_all_pool_maps(
    *pools: Optional[Sequence[Dict[str, Any]]],
    extra_maps: Sequence[str] = (),
) -> List[str]:
    """Pre-register ALL maps across `train ∪ val ∪ ood` via `DU.map_id` & `OP_T._get_nav_map`
    BEFORE `sim_battle.stepper(dev, compile=True)` so `terrain._DEV` never resizes mid-run."""
    names = {str(m) for m in extra_maps if m and str(m) != "flat"}
    for pool in pools:
        if not pool:
            continue
        for ent in pool:
            m = ent.get("map")
            if m and str(m) != "flat":
                names.add(str(m))
    ordered = sorted(names)
    for m in ordered:
        DU.map_id(m)
        OP_T._get_nav_map(m)
    return ordered


def atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


@torch.no_grad()
def run_packed_crn_pack(
    roll: HS.HybridRollout,
    trk: RV.CampaignTracker,
    op_net: ONN.OperativeNet,
    v_rem: RV.TwinRemainingValueHead,
    sim_step: Any,
    snap_indices: Sequence[int],
    *,
    sim_batch_size: int = 64,
    k_branches: int = 8,
    branch_h: int = 90,
    g_cfg: "GumbelTopKConfig",
    use_v_rem_bootstrap: bool = True,
    check_parcels: bool = True,
    seed_base: int = 0,
) -> Dict[str, Any]:
    """Pack `len(snap_indices) x k_branches` branches into ONE fixed-size `B = sim_batch_size` rollout
    so `torch.compile` executes a single constant batch size (`B=64`) with zero recompilations."""
    B_sim = int(sim_batch_size)
    K = int(k_branches)
    assert B_sim % K == 0, f"sim_batch_size ({B_sim}) must be a multiple of k_branches ({K})"
    max_snaps = B_sim // K
    sel_snaps = list(snap_indices)[:max_snaps]
    if not sel_snaps:
        return {"branch_groups": [], "unique_rates": [], "parcel_errors": 0, "max_changes_violations": 0}

    raw_t = roll.seer.peek(roll.st)
    destroy_t, esc_t = HR.maybe_escalate_attacker(roll.st.attacker, raw_t, roll.destroy, int(roll.sec), own_side=1)
    cmd_t = HR.command_vec(destroy_t, roll.device) if esc_t else roll.cmd_t
    groups_t = roll.groups.clone()
    groups_t.drop_dead(raw_t)
    is_op_v2 = getattr(op_net, "kind", "") == "operative_v2"
    inp = OIN.build(raw_t, roll.card, roll.side_t, roll.axes, groups_t, cmd_t,
                    bounds=roll.st.bounds, K=roll.K, card_layers=not is_op_v2)
    if roll.rel_backbone is not None:
        from net.common import rel_backbone_v2 as _RB2
        if isinstance(roll.rel_backbone, _RB2.RelEntityBackboneV2):
            ox_c, oz_c = roll._current_ox_oz()
            h5_c = roll.history.features(roll.reload_s, roll.has_miss)
            inp["rel_h"] = roll.engine.compute_backbone(
                raw_t, roll.card, roll.axes, roll.st.bounds, now=float(roll.sec),
                ox=ox_c, oz=oz_c, hist5=h5_c, sim=roll.st,
            )["h"]
        else:
            inp["rel_h"] = roll.rel_backbone(raw_t, roll.card, roll.side_t, axes=roll.axes, bounds=roll.st.bounds)["h"]
        inp["rel_mix"] = float(1.0 if is_op_v2 else roll.rel_mix)
    ctx = ONN.ctx_of(inp, raw_t, roll.axes, groups_t)
    g_ord = HR.cyclic_g_order(roll.op_step_idx, roll.G, active_mask=groups_t.on if is_op_v2 else None)
    enc_all = op_net.enc(op_net._with_group_oh(inp, ctx) if is_op_v2 else inp)
    phi_fork = trk.potential(roll.st)
    econ_fork = RV.extract_economy_features(roll.st, roll.st_root, roll.sec, card=roll.card)

    snap_meta: List[Dict[str, Any]] = []
    gather_idx: List[int] = []
    packed_acts_list: List[Dict[str, torch.Tensor]] = []
    uniq_rates: List[float] = []
    tot_parcel_errs = 0
    tot_mc_viols = 0

    for s_i, b in enumerate(sel_snaps):
        g_ord_b = g_ord[b].tolist() if (torch.is_tensor(g_ord) and g_ord.ndim == 2) else g_ord
        inp1, ctx1, enc1 = _slice_single_inp_ctx(inp, ctx, enc_all, b)
        gres = generate_gumbel_branches_b1(
            op_net, enc1, inp1, ctx1, cfg=g_cfg, g_order=g_ord_b,
            check_parcels=check_parcels, rng_seed=int(seed_base) + s_i * 131 + b,
        )
        uniq_rates.append(gres["unique_rate"])
        tot_parcel_errs += gres["parcel_errors"]
        tot_mc_viols += gres["max_changes_violations"]
        K_b = gres["n_unique"]
        # Pad branch slots to exactly K so packed batch is always fixed size B_sim
        acts_pad = list(gres["acts"])
        while len(acts_pad) < K:
            acts_pad.append({h: acts_pad[0][h].clone() for h in ONN.HEADS})
        slot_start = len(gather_idx)
        gather_idx.extend([b] * K)
        packed_acts_list.extend(acts_pad)
        snap_meta.append({
            "b": b,
            "slot_start": slot_start,
            "k_valid": K_b,
            "inp1": inp1,
            "ctx1": ctx1,
            "enc1": enc1,
            "gres": gres,
            "g_order": g_ord_b,
            "raw_b": raw_t[b],
            "card_b": roll.card[b],
            "side_b": roll.side_t[b],
            "bounds": roll.st.bounds,
            "econ_b": econ_fork[b],
            "phi_b": phi_fork[b],
            "done_b": trk.frozen[b],
        })

    # If fewer than `max_snaps` live snapshots existed, pad trailing slots with snapshot 0 (ignored on unpack)
    pad_b = sel_snaps[0]
    pad_act0 = packed_acts_list[0]
    while len(gather_idx) < B_sim:
        gather_idx.append(pad_b)
        packed_acts_list.append({h: pad_act0[h].clone() for h in ONN.HEADS})

    act_packed = stack_branch_acts(packed_acts_list)
    r_br = roll.gather(gather_idx)
    t_br = trk.gather(gather_idx)
    did_fork = [False]
    fork_masked = [torch.zeros(B_sim, dtype=torch.bool, device=roll.device)]

    def _fork_override(r_obj: HS.HybridRollout, rw: torch.Tensor, de: torch.Tensor) -> bool:
        if did_fork[0]:
            return False
        did_fork[0] = True
        is_op_v2_f = getattr(r_obj.op_net, "kind", "") == "operative_v2"
        inp_f = OIN.build(rw, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t,
                          bounds=r_obj.st.bounds, K=r_obj.K, card_layers=not is_op_v2_f)
        if r_obj.rel_backbone is not None:
            from net.common import rel_backbone_v2 as _RB2
            if isinstance(r_obj.rel_backbone, _RB2.RelEntityBackboneV2):
                ox_f, oz_f = r_obj._current_ox_oz()
                h5_f = r_obj.history.features(r_obj.reload_s, r_obj.has_miss)
                inp_f["rel_h"] = r_obj.engine.compute_backbone(
                    rw, r_obj.card, r_obj.axes, r_obj.st.bounds, now=float(r_obj.sec),
                    ox=ox_f, oz=oz_f, hist5=h5_f, sim=r_obj.st,
                )["h"]
            else:
                inp_f["rel_h"] = r_obj.rel_backbone(rw, r_obj.card, r_obj.side_t, axes=r_obj.axes, bounds=r_obj.st.bounds)["h"]
            inp_f["rel_mix"] = float(1.0 if is_op_v2_f else r_obj.rel_mix)
        ctx_f = ONN.ctx_of(inp_f, rw, r_obj.axes, r_obj.groups)
        go = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G, active_mask=r_obj.groups.on if is_op_v2_f else None)
        r_obj.op_step_idx += 1
        o_f, _ = r_obj.op_net(
            inp_f, ctx_f, act=act_packed, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
            max_changes=HR.HYBRID_MAX_CHANGES, g_order=go, strict_given=True,
        )
        new_f = o_f["new"]
        live_f = ~de & ctx_f.own.any(1)
        mg_f = o_f.get("masked_given")
        if mg_f is not None:
            fork_masked[0] = fork_masked[0] | mg_f.detach()
            bad_mg = mg_f & live_f
            if bool(bad_mg.any()):
                raise RuntimeError(
                    f"Incompatible masked_given action during CRN fork override: "
                    f"n_masked_live={int(bad_mg.sum().item())}"
                )
        new_f.age = torch.where(new_f.on, new_f.age + r_obj.op_every, new_f.age)
        r_obj.engine.apply_operative(
            new_f, o_f["task"] & live_f[:, None], o_f["moved"], rw,
            card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
        )
        r_obj.groups = new_f
        return True

    for _ in range(int(branch_h)):
        r_br.step_second(sim_step, op_override=_fork_override)
        t_br.update(r_br, timeout_on_horizon=False)

    phi_end = t_br.potential(r_br.st)
    raw_end = r_br.seer.peek(r_br.st)
    inp_end = OIN.build(raw_end, r_br.card, r_br.side_t, r_br.axes, r_br.groups, r_br.cmd_t,
                        bounds=r_br.st.bounds, K=r_br.K, card_layers=not is_op_v2)
    if r_br.rel_backbone is not None:
        from net.common import rel_backbone_v2 as _RB2
        if isinstance(r_br.rel_backbone, _RB2.RelEntityBackboneV2):
            ox_e, oz_e = r_br._current_ox_oz()
            h5_e = r_br.history.features(r_br.reload_s, r_br.has_miss)
            inp_end["rel_h"] = r_br.engine.compute_backbone(
                raw_end, r_br.card, r_br.axes, r_br.st.bounds, now=float(r_br.sec),
                ox=ox_e, oz=oz_e, hist5=h5_e, sim=r_br.st,
            )["h"]
        else:
            inp_end["rel_h"] = r_br.rel_backbone(raw_end, r_br.card, r_br.side_t, axes=r_br.axes, bounds=r_br.st.bounds)["h"]
        inp_end["rel_mix"] = float(1.0 if is_op_v2 else r_br.rel_mix)
    econ_end = RV.extract_economy_features(r_br.st, r_br.st_root, r_br.sec, card=r_br.card)
    ctx_end = ONN.ctx_of(inp_end, raw_end, r_br.axes, r_br.groups)
    enc_end = op_net.enc(op_net._with_group_oh(inp_end, ctx_end) if is_op_v2 else inp_end)
    v_out = v_rem(enc_end["summary"], econ_end, done=t_br.frozen)
    v_next_all = v_out["v_mean"] if use_v_rem_bootstrap else torch.zeros_like(phi_end)

    phi_fork_packed = torch.stack([phi_fork[bi] for bi in gather_idx], dim=0)
    q_hat_all = RV.truncated_branch_return(
        phi_fork_packed, phi_end, t_br.u_term, t_br.frozen, v_next_all,
    )

    branch_groups: List[Dict[str, Any]] = []
    for meta in snap_meta:
        K_b = meta["k_valid"]
        if K_b < 2:
            continue
        s0 = meta["slot_start"]
        q_b = q_hat_all[s0 : s0 + K_b].detach()
        gres = meta["gres"]
        branch_groups.append({
            "inp1": meta["inp1"],
            "ctx1": meta["ctx1"],
            "enc1": meta["enc1"],
            "act_k": stack_branch_acts(gres["acts"]),
            "outs": gres["outs"],
            "returns": q_b,
            "g_order": meta["g_order"],
            "raw_b": meta["raw_b"],
            "card_b": meta["card_b"],
            "side_b": meta["side_b"],
            "bounds": meta["bounds"],
            "econ_b": meta["econ_b"],
            "phi_b": meta["phi_b"],
            "done_b": meta["done_b"],
            "sec": int(roll.sec),
            "gen_stats": {k: v for k, v in gres.items() if k not in ("acts", "outs")},
        })

    return {
        "branch_groups": branch_groups,
        "unique_rates": uniq_rates,
        "parcel_errors": tot_parcel_errs,
        "max_changes_violations": tot_mc_viols,
        "masked_given_count": int(fork_masked[0].sum().item()),
    }


@torch.no_grad()
def eval_val_fixed_batch(
    op_net: ONN.OperativeNet,
    tac_net: Any,
    P: Any,
    val_pool: Sequence[Dict[str, Any]],
    dev: str,
    sim_step: Any,
    *,
    sim_batch_size: int = 64,
    horizon_s: int = 900,
    opponents: Sequence[str] = ("ai_train", "human_train", "nearest", "flank_hunter"),
    seed: int = 88000,
    rel_backbone: Optional[Any] = None,
    rel_mix: float = 0.0,
    widen_shooter_lord_targets: bool = True,
) -> Dict[str, Any]:
    """Run a fixed-batch (`B = sim_batch_size`) val check across ALL maps reusing `sim_step` (0 recompiles!)."""
    by_map: Dict[str, List[Dict[str, Any]]] = {}
    for e in val_pool:
        by_map.setdefault(str(e["map"]), []).append(e)
    B_sim = int(sim_batch_size)
    all_trade: List[float] = []
    all_win: List[float] = []
    all_loss: List[float] = []
    all_stall: List[float] = []
    parcel_errors = 0
    by_map_stats: Dict[str, Dict[str, Any]] = {}

    for mname in sorted(by_map.keys()):
        raw_ents = by_map[mname]
        m_trade: List[float] = []
        m_win: List[float] = []
        m_loss: List[float] = []
        m_stall: List[float] = []
        m_pe = 0
        for off in range(0, len(raw_ents), B_sim):
            chunk = raw_ents[off : off + B_sim]
            n_real = len(chunk)
            ents = chunk if n_real == B_sim else [chunk[i % n_real] for i in range(B_sim)]
            spec = OP_T.build_stage4_batch(
                B_sim, 20, mname, P, dev, seed=seed + off,
                destroy_prob=-1.0, enemy_scripts_pool=opponents,
                strat_pool=ents, pad_per_side=20, explicit_order=True, fixed_destroy=None,
            )
            roll = HS.HybridRollout(
                spec, op_net.eval(), tac_net, P, dev, greedy_op=True, greedy_tac=True,
                widen_shooter_lord_targets=widen_shooter_lord_targets,
                rel_backbone=rel_backbone, rel_mix=rel_mix,
            )

            def _chk_op(r_obj: HS.HybridRollout, rw: torch.Tensor, de: torch.Tensor) -> bool:
                nonlocal m_pe
                is_v2_ev = getattr(r_obj.op_net, "kind", "") == "operative_v2"
                inp = OIN.build(rw, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t,
                                bounds=r_obj.st.bounds, K=r_obj.K, card_layers=not is_v2_ev)
                if r_obj.rel_backbone is not None:
                    from net.common import rel_backbone_v2 as _RB2
                    if isinstance(r_obj.rel_backbone, _RB2.RelEntityBackboneV2):
                        ox_c, oz_c = r_obj._current_ox_oz()
                        h5_c = r_obj.history.features(r_obj.reload_s, r_obj.has_miss)
                        inp["rel_h"] = r_obj.engine.compute_backbone(
                            rw, r_obj.card, r_obj.axes, r_obj.st.bounds, now=float(r_obj.sec),
                            ox=ox_c, oz=oz_c, hist5=h5_c, sim=r_obj.st,
                        )["h"]
                    else:
                        inp["rel_h"] = r_obj.rel_backbone(rw, r_obj.card, r_obj.side_t, axes=r_obj.axes, bounds=r_obj.st.bounds)["h"]
                    inp["rel_mix"] = float(1.0 if is_v2_ev else r_obj.rel_mix)
                ctx = ONN.ctx_of(inp, rw, r_obj.axes, r_obj.groups)
                go = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G, active_mask=r_obj.groups.on if is_v2_ev else None)
                r_obj.op_step_idx += 1
                o, _ = r_obj.op_net(
                    inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=go,
                )
                new = o["new"]
                live = ~de & ctx.own.any(1)
                new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
                parcels, idx_p = r_obj.engine.apply_operative(
                    new, o["task"] & live[:, None], o["moved"], rw,
                    card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
                )
                if idx_p.numel():
                    errs = PC.check(rw, parcels, OEN.field_dict(r_obj.axes, None))
                    bi_rows = parcels.bi.tolist() if hasattr(parcels, "bi") else []
                    if len(errs) == len(bi_rows):
                        m_pe += sum(1 for bi_e, e in zip(bi_rows, errs) if e and int(bi_e) < n_real)
                    else:
                        m_pe += sum(1 for e in errs if e)
                r_obj.groups = new
                return True

            for _ in range(int(horizon_s)):
                roll.step_second(sim_step, op_override=_chk_op)
            fin = roll.finalize_outcome(timeout_on_horizon=True, fair_timeout=True)
            m_trade.extend(fin["trade"][:n_real].detach().cpu().tolist())
            m_win.extend(fin["win"][:n_real].float().detach().cpu().tolist())
            m_loss.extend(fin["loss"][:n_real].float().detach().cpu().tolist())
            m_stall.extend(fin["stall"][:n_real].float().detach().cpu().tolist())

        mt = float(np.mean(m_trade)) if m_trade else 0.0
        mw = float(np.mean(m_win)) if m_win else 0.0
        ml = float(np.mean(m_loss)) if m_loss else 0.0
        ms = float(np.mean(m_stall)) if m_stall else 0.0
        by_map_stats[mname] = {
            "n_battles": len(m_trade),
            "score": round(mt + 0.5 * (mw - ml), 4),
            "trade": round(mt, 4),
            "win_rate": round(mw, 4),
            "loss_rate": round(ml, 4),
            "stall_rate": round(ms, 4),
            "parcel_errors": int(m_pe),
        }
        all_trade.extend(m_trade)
        all_win.extend(m_win)
        all_loss.extend(m_loss)
        all_stall.extend(m_stall)
        parcel_errors += m_pe

    if len(all_trade) == 0:
        return {
            "ok": False,
            "map": "none",
            "maps": [],
            "by_map": {},
            "n_battles": 0,
            "score": float("-inf"),
            "trade": 0.0,
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "stall_rate": 0.0,
            "parcel_errors": 0,
        }
    tr = float(np.mean(all_trade))
    wr = float(np.mean(all_win))
    lr = float(np.mean(all_loss))
    sr = float(np.mean(all_stall))
    maps_eval = sorted(by_map.keys())
    return {
        "ok": True,
        "map": maps_eval[0] if len(maps_eval) == 1 else "all",
        "maps": maps_eval,
        "by_map": by_map_stats,
        "n_battles": len(all_trade),
        "score": round(tr + 0.5 * (wr - lr), 4),
        "trade": round(tr, 4),
        "win_rate": round(wr, 4),
        "loss_rate": round(lr, 4),
        "stall_rate": round(sr, 4),
        "parcel_errors": int(parcel_errors),
    }


# ===========================================================================
# 1. Per-Head Exact KL (`exact_kl_to_ref` decomposed across all 8 heads)
# ===========================================================================

def per_head_exact_kl(
    kl_cur: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
    kl_ref: Sequence[Tuple[str, torch.Tensor, torch.Tensor]],
) -> Dict[str, Any]:
    """Compute exact per-head categorical `KL(pi_cur || pi_ref)` over shared open support (FP32).

    Returns:
      - `total`: weighted average KL across all visited steps
      - `by_head`: `{head_name: scalar_tensor}` for every head in `ONN.HEADS`
      - `counts`: `{head_name: float}` active choice count per head
      - `max_head_kl`: `max_h KL_h` across heads with `count > 0`
    """
    dev = kl_cur[0][1].device if kl_cur else torch.device("cpu")
    zero = torch.zeros((), dtype=torch.float32, device=dev)
    if not kl_cur or not kl_ref:
        return {
            "total": zero,
            "by_head": {h: zero for h in ONN.HEADS},
            "counts": {h: 0.0 for h in ONN.HEADS},
            "max_head_kl": zero,
        }
    assert len(kl_cur) == len(kl_ref), f"KL prefix mismatch: {len(kl_cur)} vs {len(kl_ref)}"
    head_sum: Dict[str, Optional[torch.Tensor]] = {h: None for h in ONN.HEADS}
    head_n: Dict[str, float] = {h: 0.0 for h in ONN.HEADS}
    tot_sum: Optional[torch.Tensor] = None
    tot_n = 0.0

    for (nm1, lg1, u1), (nm2, lg2, u2) in zip(kl_cur, kl_ref):
        assert nm1 == nm2, f"KL head mismatch: {nm1} vs {nm2}"
        u = (u1 & u2).bool()
        n_u = float(u.sum().item())
        if n_u <= 0.0:
            continue
        l1 = lg1[u].float()
        l2 = lg2[u].float()
        ok = (l1 > ONN.NEG * 0.5) & (l2 > ONN.NEG * 0.5)
        l1 = l1.masked_fill(~ok, ONN.NEG)
        l2 = l2.masked_fill(~ok, ONN.NEG)
        log_p = F.log_softmax(l1, dim=-1)
        log_q = F.log_softmax(l2, dim=-1)
        p = log_p.exp()
        step_kl = torch.where(ok, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1).clamp(min=0.0)
        s = step_kl.sum()
        head_sum[nm1] = s if head_sum[nm1] is None else (head_sum[nm1] + s)
        head_n[nm1] += n_u
        tot_sum = s if tot_sum is None else (tot_sum + s)
        tot_n += n_u

    by_head: Dict[str, torch.Tensor] = {}
    active_kls: List[torch.Tensor] = []
    for h in ONN.HEADS:
        if head_sum[h] is not None and head_n[h] > 0.0:
            val = head_sum[h] / head_n[h]
            by_head[h] = val
            active_kls.append(val)
        else:
            by_head[h] = zero
    total = (tot_sum / tot_n) if (tot_sum is not None and tot_n > 0.0) else zero
    max_head_kl = torch.stack(active_kls).amax() if active_kls else zero
    return {
        "total": total,
        "by_head": by_head,
        "counts": head_n,
        "max_head_kl": max_head_kl,
    }


# ===========================================================================
# 2. Centered Pairwise CRN Difference Loss (exact O(K) == O(K^2) MSE + Huber)
# ===========================================================================

def pairwise_crn_mse_o_k2(
    q_pred: torch.Tensor,
    r_target: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference O(K^2) pairwise CRN MSE: mean over snapshots of
    `1 / C(K, 2) * sum_{a < b} ((q_a - q_b) - (r_a - r_b))^2`."""
    e = (q_pred - r_target).float()  # [M, K]
    M, K = e.shape
    diff = e.unsqueeze(2) - e.unsqueeze(1)  # [M, K, K]
    tri = torch.triu(torch.ones((K, K), dtype=torch.bool, device=e.device), diagonal=1)
    if valid is not None:
        v = valid.bool()
        pair_ok = v.unsqueeze(2) & v.unsqueeze(1) & tri.unsqueeze(0)
        sq = diff.square() * pair_ok.float()
        denom = pair_ok.float().sum(dim=(1, 2)).clamp(min=1.0)
        has_pairs = pair_ok.any(dim=(1, 2)).float()
        per_snap = sq.sum(dim=(1, 2)) / denom
        return (per_snap * has_pairs).sum() / has_pairs.sum().clamp(min=1.0)
    sq = diff.square()[:, tri]
    return sq.mean()


def centered_crn_loss(
    q_pred: torch.Tensor,
    r_target: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    *,
    loss_type: str = "mse",
    huber_delta: float = 0.10,
) -> torch.Tensor:
    """O(K) Centered CRN Difference Loss over all branches of each cloned snapshot.

    Mathematical identity (for `loss_type == "mse"`):
        1/C(K, 2) * sum_{a<b} (e_a - e_b)^2 == (2 / (K - 1)) * sum_a (e_a - mean(e))^2
    Matches `pairwise_crn_mse_o_k2` to machine precision (`max_diff < 1e-6`).
    """
    e = (q_pred - r_target).float()  # [M, K]
    M, K = e.shape
    if valid is None:
        if K < 2:
            return torch.zeros((), dtype=torch.float32, device=e.device)
        e_bar = e.mean(dim=1, keepdim=True)
        ec = e - e_bar
        if loss_type == "mse":
            per_snap = (2.0 / float(K - 1)) * ec.square().sum(dim=1)
        elif loss_type == "huber":
            per_snap = (2.0 / float(K - 1)) * F.huber_loss(
                ec, torch.zeros_like(ec), reduction="none", delta=float(huber_delta)
            ).sum(dim=1)
        else:
            raise ValueError(f"Unknown loss_type={loss_type!r}")
        return per_snap.mean()

    v = valid.bool()
    vf = v.float()
    k_eff = vf.sum(dim=1)  # [M]
    ok_snap = k_eff >= 2.0
    if not bool(ok_snap.any()):
        return torch.zeros((), dtype=torch.float32, device=e.device)
    e_bar = (e * vf).sum(dim=1, keepdim=True) / k_eff.clamp(min=1.0).unsqueeze(1)
    ec = (e - e_bar) * vf
    scale = 2.0 / (k_eff - 1.0).clamp(min=1.0)
    if loss_type == "mse":
        per_snap = scale * ec.square().sum(dim=1)
    elif loss_type == "huber":
        per_snap = scale * (
            F.huber_loss(ec, torch.zeros_like(ec), reduction="none", delta=float(huber_delta)) * vf
        ).sum(dim=1)
    else:
        raise ValueError(f"Unknown loss_type={loss_type!r}")
    m_f = ok_snap.float()
    return (per_snap * m_f).sum() / m_f.sum().clamp(min=1.0)


# ===========================================================================
# 3. Compact Relational Coordination Head (`f(s, k) + sum u_i + sum J_spec`)
# ===========================================================================

ACTION_DESC_DIM = 14
PAIR_GEOM_DIM = 8


def build_branch_action_features(
    old_groups: GR.Groups,
    new_groups: GR.Groups,
    task_mask: torch.Tensor,
    axes: Any,
    *,
    max_groups: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Build per-group action descriptors `[B, M_g, 14]`, active mask `[B, M_g]`,
    aggressiveness count `k_act [B]`, and pairwise geometry `[B, M_g, M_g, 8]`."""
    B = old_groups.on.shape[0]
    G = int(old_groups.G) if max_groups is None else min(int(max_groups), int(old_groups.G))
    dev = old_groups.on.device

    on = new_groups.on[:, :G]
    dx = (new_groups.cx[:, :G] - old_groups.cx[:, :G]) / 256.0
    dz = (new_groups.cz[:, :G] - old_groups.cz[:, :G]) / 256.0
    dist = torch.sqrt(dx * dx + dz * dz + 1e-8)

    s_new, f_new = axes.local(new_groups.cx[:, :G], new_groups.cz[:, :G])
    s_norm = (s_new / 1024.0).clamp(-1.5, 1.5)
    f_norm = (f_new / 1024.0).clamp(-1.5, 1.5)

    hd_rad = new_groups.heading[:, :G] * (math.pi / 180.0)
    dh_rad = (torch.remainder(new_groups.heading[:, :G] - old_groups.heading[:, :G] + 180.0, 360.0) - 180.0) * (math.pi / 180.0)

    v_des = DC.VERBS.index("destroy")
    is_des = (new_groups.verb[:, :G] == v_des).float()
    was_des = (old_groups.verb[:, :G] == v_des).float()
    is_line = new_groups.line[:, :G].float()
    did_task = task_mask[:, :G].float()

    t_old = old_groups.target[:, :G]
    t_new = new_groups.target[:, :G]
    inter = (t_old & t_new).float().sum(dim=-1)
    union = (t_old | t_new).float().sum(dim=-1)
    tgt_iou = torch.where(union > 0.5, inter / union.clamp(min=1.0), torch.ones_like(inter))
    has_tgt = t_new.any(dim=-1).float()
    age_norm = (new_groups.age[:, :G] / 120.0).clamp(0.0, 2.0)

    act_feat = torch.stack(
        [
            dx, dz, dist, s_norm, f_norm,
            torch.sin(hd_rad), torch.cos(hd_rad),
            torch.sin(dh_rad),
            is_des, is_des - was_des, is_line, did_task,
            1.0 - tgt_iou, has_tgt * (0.5 + 0.5 * age_norm),
        ],
        dim=-1,
    ) * on.float().unsqueeze(-1)

    # Pairwise geometry [B, G, G, 8]
    gx = new_groups.cx[:, :G]
    gz = new_groups.cz[:, :G]
    pdx = (gx.unsqueeze(2) - gx.unsqueeze(1)) / 512.0
    pdz = (gz.unsqueeze(2) - gz.unsqueeze(1)) / 512.0
    pdist = torch.sqrt(pdx * pdx + pdz * pdz + 1e-8)
    both_des = is_des.unsqueeze(2) * is_des.unsqueeze(1)
    diff_des = (is_des.unsqueeze(2) - is_des.unsqueeze(1)).abs()
    p_inter = (t_new.unsqueeze(2) & t_new.unsqueeze(1)).float().sum(dim=-1)
    p_union = (t_new.unsqueeze(2) | t_new.unsqueeze(1)).float().sum(dim=-1)
    p_iou = torch.where(p_union > 0.5, p_inter / p_union.clamp(min=1.0), torch.zeros_like(p_inter))
    d_hd = torch.cos((new_groups.heading[:, :G].unsqueeze(2) - new_groups.heading[:, :G].unsqueeze(1)) * (math.pi / 180.0))
    both_moved = did_task.unsqueeze(2) * did_task.unsqueeze(1)

    pair_feat = torch.stack(
        [pdist, pdx.abs(), pdz.abs(), p_iou, both_des, diff_des, d_hd, both_moved],
        dim=-1,
    )

    k_act = (on & ((new_groups.verb[:, :G] == v_des) | task_mask[:, :G])).long().sum(dim=1).clamp(0, G)
    return {
        "act_feat": act_feat,
        "pair_feat": pair_feat,
        "on_mask": on,
        "k_act": k_act,
    }


class CoordinationHead(nn.Module):
    """Compact relational advantage head (~55k params) separating:
      - `f(s, k_act)`: global aggressiveness / active-group count effect
      - `sum_i u_i(z_i, a_i)`: individual group credit
      - `sum_{i<j} J_spec(z_i, z_j, e_ij, a_i, a_j)`: mean-centered symmetric pair compatibility
    """

    def __init__(
        self,
        token_dim: int = 128,
        summary_dim: int = 128,
        act_dim: int = ACTION_DESC_DIM,
        pair_dim: int = PAIR_GEOM_DIM,
        hidden: int = 64,
        max_groups: int = 40,
    ):
        super().__init__()
        self.max_groups = int(max_groups)
        self.tok_proj = nn.Linear(token_dim, hidden)
        self.act_proj = nn.Linear(act_dim, hidden)
        self.sum_proj = nn.Linear(summary_dim, hidden)

        # Global aggressiveness curve f(s, k) for k in 0..max_groups
        self.k_net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.max_groups + 1),
        )
        # Individual group value u(z_i, a_i)
        self.u_net = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Symmetric specific pairwise compatibility J_spec(h_i, h_j, e_ij)
        self.pair_net = nn.Sequential(
            nn.Linear(hidden * 2 + pair_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Zero-init final residual layers for clean start
        nn.init.zeros_(self.k_net[-1].weight)
        nn.init.zeros_(self.k_net[-1].bias)
        nn.init.zeros_(self.u_net[-1].weight)
        nn.init.zeros_(self.u_net[-1].bias)
        nn.init.zeros_(self.pair_net[-1].weight)
        nn.init.zeros_(self.pair_net[-1].bias)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        kw_k = prefix + "k_net.2.weight"
        kb_k = prefix + "k_net.2.bias"
        if kw_k in state_dict:
            w_old = state_dict[kw_k]
            w_tgt = self.k_net[2].weight
            if w_old.shape[0] != w_tgt.shape[0] and w_old.shape[1:] == w_tgt.shape[1:]:
                w_new = w_tgt.detach().clone()
                nc = min(w_old.shape[0], w_tgt.shape[0])
                w_new[:nc].copy_(w_old[:nc])
                if w_tgt.shape[0] > nc and nc > 0:
                    w_new[nc:].copy_(w_old[nc - 1 : nc].expand(w_tgt.shape[0] - nc, -1))
                state_dict[kw_k] = w_new
        if kb_k in state_dict:
            b_old = state_dict[kb_k]
            b_tgt = self.k_net[2].bias
            if b_old.shape[0] != b_tgt.shape[0]:
                b_new = b_tgt.detach().clone()
                nc = min(b_old.shape[0], b_tgt.shape[0])
                b_new[:nc].copy_(b_old[:nc])
                if b_tgt.shape[0] > nc and nc > 0:
                    b_new[nc:].copy_(b_old[nc - 1 : nc].expand(b_tgt.shape[0] - nc))
                state_dict[kb_k] = b_new
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        summary: torch.Tensor,      # [B, W]
        tokens: torch.Tensor,       # [B, G_tot, W]
        act_feat: torch.Tensor,     # [B, M, act_dim]
        pair_feat: torch.Tensor,    # [B, M, M, pair_dim]
        on_mask: torch.Tensor,      # [B, M] bool
        k_act: torch.Tensor,        # [B] long in 0..M
    ) -> Dict[str, torch.Tensor]:
        B, M, _ = act_feat.shape
        tok_m = tokens[:, :M].float()
        h_s = F.silu(self.sum_proj(summary.float()))
        h_t = F.silu(self.tok_proj(tok_m))
        h_a = F.silu(self.act_proj(act_feat.float()))
        h_ga = torch.cat([h_t, h_a], dim=-1)  # [B, M, 2H]

        # 1. Global aggressiveness f(s, k)
        f_table = self.k_net(h_s)  # [B, max_groups + 1]
        k_idx = k_act.long().clamp(0, self.max_groups)
        f_k = f_table.gather(1, k_idx[:, None])[:, 0]

        # 2. Individual group contributions u_i
        u_i = self.u_net(h_ga).squeeze(-1) * on_mask.float()  # [B, M]
        u_sum = u_i.sum(dim=1)

        # 3. Symmetric mean-centered pair compatibility J_spec_{ij}
        hi_a = h_t + h_a  # [B, M, H]
        # Symmetric representation: [hi + hj, |hi - hj|, pair_feat]
        p_sum = hi_a.unsqueeze(2) + hi_a.unsqueeze(1)
        p_abs = (hi_a.unsqueeze(2) - hi_a.unsqueeze(1)).abs()
        p_in = torch.cat([p_sum, p_abs, pair_feat.float()], dim=-1)
        j_raw = self.pair_net(p_in).squeeze(-1)  # [B, M, M]
        tri = torch.triu(torch.ones((M, M), dtype=torch.bool, device=summary.device), diagonal=1)
        p_mask = on_mask.unsqueeze(2) & on_mask.unsqueeze(1) & tri.unsqueeze(0)
        p_mf = p_mask.float()
        n_pairs = p_mf.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
        j_mean = (j_raw * p_mf).sum(dim=(1, 2), keepdim=True) / n_pairs
        j_spec = (j_raw - j_mean) * p_mf
        j_sum = j_spec.sum(dim=(1, 2))

        q_total = f_k + u_sum + j_sum
        return {
            "q": q_total,
            "f_k": f_k,
            "u_i": u_i,
            "u_sum": u_sum,
            "j_spec": j_spec,
            "j_sum": j_sum,
        }


# ===========================================================================
# 4. Autoregressive Logit Diagnostics & Gumbel-Top-K Branch Generator
# ===========================================================================

@dataclass
class GumbelTopKConfig:
    k_branches: int = 8               # Total branches including branch 0 (greedy)
    temp_low: float = 2.5             # Cool mixture component temperature (Block 2 calibrated)
    temp_high: float = 12.0           # Hot mixture component temperature (breaks verb p50=8.81 saturation)
    hot_weight: float = 0.50          # Weight of hot component in q_h
    top_k_cell: int = 64              # Top-K legal cells considered
    top_k_target: int = 8             # Top-K legal targets considered
    min_shift_m: float = 64.0         # Physical zone shift threshold (post SP.clamp & zone_stick_m)
    min_target_dist: float = 0.50     # 1 - IoU(T_a, T_b) threshold
    allow_verb_flip: bool = True      # Allow verb flip when >1 verb open
    allow_promote_keep: bool = True   # Allow promoting KEEP->MOVE within HYBRID_MAX_CHANGES=4
    max_attempts: int = 40            # Max proposals to try per snapshot
    seed: int = 20261214
    allow_swap_proposals: bool = True  # Independent of spare-budget KEEP -> MOVE promotions


def temperature_mixture_probs(
    logits: torch.Tensor,
    *,
    temp_low: float = 2.0,
    temp_high: float = 6.0,
    hot_weight: float = 0.35,
    top_k: int = 0,
) -> torch.Tensor:
    """Legal-masked temperature mixture `q_h(a) = (1-w)*softmax(l/T_low) + w*softmax(l/T_high)`."""
    lg = logits.float()
    legal = lg > (ONN.NEG * 0.5)
    if not bool(legal.any()):
        return torch.zeros_like(lg)
    work = lg.masked_fill(~legal, -1e9)
    if top_k > 0:
        n_leg = int(legal.sum().item())
        k_use = min(int(top_k), n_leg)
        if k_use < work.shape[-1]:
            vals, idxs = torch.topk(work, k_use, dim=-1)
            new_legal = torch.zeros_like(legal)
            new_legal.scatter_(-1, idxs, True)
            legal = legal & new_legal
            work = lg.masked_fill(~legal, -1e9)
    # Shift by max legal logit for numerical stability
    m_val = work.max(dim=-1, keepdim=True).values
    shifted = (work - m_val).masked_fill(~legal, -1e9)
    p_lo = F.softmax(shifted / max(float(temp_low), 1e-3), dim=-1)
    p_hi = F.softmax(shifted / max(float(temp_high), 1e-3), dim=-1)
    w = min(max(float(hot_weight), 0.0), 1.0)
    q = (1.0 - w) * p_lo + w * p_hi
    q = torch.where(legal, q, torch.zeros_like(q))
    return q / q.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def gumbel_sample_index(probs: torch.Tensor, gen: Optional[torch.Generator] = None) -> int:
    """Sample 1 index from categorical distribution `probs [A]` using exact Gumbel-Max."""
    ok = probs > 1e-12
    if not bool(ok.any()):
        return 0
    u = torch.rand(probs.shape, generator=gen, device=probs.device, dtype=torch.float32).clamp(1e-7, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    score = torch.where(ok, torch.log(probs.clamp(min=1e-12)) + g, torch.full_like(probs, -1e9))
    return int(score.argmax().item())


def logit_margin_1d(logits: torch.Tensor) -> Optional[float]:
    """Return `max - second_max` over legal actions (`l > NEG/2`), or `None` if `< 2` legal actions."""
    lg = logits.float()
    legal = lg > (ONN.NEG * 0.5)
    if int(legal.sum().item()) < 2:
        return None
    top2 = torch.topk(lg[legal], 2).values
    return float((top2[0] - top2[1]).item())


def target_mask_distance(t_a: torch.Tensor, t_b: torch.Tensor) -> float:
    """`1 - IoU(T_a, T_b)`; `0.0` if both target masks are empty."""
    a = t_a.bool()
    b = t_b.bool()
    union = float((a | b).sum().item())
    if union <= 0.0:
        return 0.0
    inter = float((a & b).sum().item())
    return 1.0 - (inter / union)


def branches_physically_distinct(
    g_a: GR.Groups,
    g_b: GR.Groups,
    *,
    b_idx: int = 0,
    min_shift_m: float = 64.0,
    min_target_dist: float = 0.50,
    allow_verb_flip: bool = True,
) -> Tuple[bool, Dict[str, float]]:
    """Check if two decoded group states (`b_idx`) differ physically post-`SP.clamp` & post-`zone_stick_m`."""
    on_a = g_a.on[b_idx]
    on_b = g_b.on[b_idx]
    on_any = (on_a | on_b).nonzero(as_tuple=False).flatten().tolist()
    max_shift = 0.0
    max_tdist = 0.0
    verb_diff = 0.0
    for g in on_any:
        if bool(on_a[g]) != bool(on_b[g]):
            return True, {"max_shift_m": 999.0, "max_target_dist": 1.0, "verb_diff": 1.0}
        sh = math.hypot(float(g_a.cx[b_idx, g] - g_b.cx[b_idx, g]), float(g_a.cz[b_idx, g] - g_b.cz[b_idx, g]))
        td = target_mask_distance(g_a.target[b_idx, g], g_b.target[b_idx, g])
        vd = 1.0 if int(g_a.verb[b_idx, g]) != int(g_b.verb[b_idx, g]) else 0.0
        if sh > max_shift:
            max_shift = sh
        if td > max_tdist:
            max_tdist = td
        if vd > verb_diff:
            verb_diff = vd
    distinct = (max_shift >= min_shift_m) or (max_tdist >= min_target_dist) or (allow_verb_flip and verb_diff > 0.5)
    return distinct, {"max_shift_m": max_shift, "max_target_dist": max_tdist, "verb_diff": verb_diff}


@torch.no_grad()
def inspect_logits_on_state(
    op_net: ONN.OperativeNet,
    inp: Dict[str, torch.Tensor],
    ctx: ONN.Ctx,
    *,
    verbs_open: Sequence[str] = HR.HYBRID_VERBS_OPEN,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    g_order: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run `op_net` greedily on a single/batched state and measure exact `max - second_max` per head."""
    enc = op_net.enc(inp)
    o = ONN.choose(
        enc, inp, ctx, op_net.heads, greedy=True,
        verbs_open=verbs_open, max_changes=max_changes, g_order=g_order,
        collect_kl=True, collect_group_steps=True,
    )
    margins: Dict[str, List[float]] = {h: [] for h in ONN.HEADS}
    open_counts: Dict[str, List[int]] = {h: [] for h in ONN.HEADS}
    for h_name, lg, use in o["kl_steps"]:
        rows = use.nonzero(as_tuple=False).flatten().tolist()
        for r in rows:
            n_leg = int((lg[r] > ONN.NEG * 0.5).sum().item())
            open_counts[h_name].append(n_leg)
            mg = logit_margin_1d(lg[r])
            if mg is not None:
                margins[h_name].append(mg)
    return {"enc": enc, "out": o, "margins": margins, "open_counts": open_counts}


def _slice_single_inp_ctx(
    inp: Dict[str, torch.Tensor],
    ctx: ONN.Ctx,
    enc: Dict[str, torch.Tensor],
    b: int,
) -> Tuple[Dict[str, torch.Tensor], ONN.Ctx, Dict[str, torch.Tensor]]:
    """Extract a `B=1` view of `(inp, ctx, enc)` for battle `b`."""
    idx = torch.tensor([b], dtype=torch.long, device=ctx.raw.device)
    inp1 = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in inp.items()}
    enc1 = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in enc.items()}
    axes1 = HS._slice_axes(ctx.axes, idx)
    grp1 = BR._slice_groups(ctx.groups, idx)
    ctx1 = ONN.Ctx(
        ctx.raw[idx], axes1, grp1,
        ctx.slot[idx], ctx.own[idx], ctx.enemy[idx], ctx.J[idx],
    )
    return inp1, ctx1, enc1


@torch.no_grad()
def _compute_group_conditional_logits_b1(
    enc1: Dict[str, torch.Tensor],
    inp1: Dict[str, torch.Tensor],
    ctx1: ONN.Ctx,
    heads: ONN.Heads,
    base_out1: Dict[str, Any],
    g: int,
    *,
    verbs_open: Sequence[str] = HR.HYBRID_VERBS_OPEN,
    target_override: Optional[int] = None,
    turn_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact conditional head logits (`target`, `turn`, `cell`, `verb`) for group `g` on a `B=1` state,
    recomputing `TG.grow`, `TG.base_heading`, `TG.turn_ok`, `turn`, `cell`, `sep_ok`, `SP.clamp` cleanly!"""
    c = ocfg()
    raw, axes, old = ctx1.raw, ctx1.axes, ctx1.groups
    dev = raw.device
    B, K = ctx1.slot.shape
    assert B == 1
    G = old.G
    idx = torch.zeros((1,), dtype=torch.long, device=dev)
    I = TR.I
    S = int(c["sectors"])
    C_sz = int(c["cells"])
    sep = float(c["zone_sep_m"])

    # Use current group's members (no REFORM)
    rg = ctx1.row_group
    sel = (rg == g) & ctx1.own  # [1, K]
    n_al = sel.sum(1).clamp(min=1)
    units, tok = enc1["units"], enc1["tokens"]
    cmd = heads.cmd(inp1["command"])
    h = tok[:, g] + heads.mix(ONN._mean(units, sel[:, None])[:, 0]) + cmd

    # Keep form from greedy (or head argmax if group was KEEP)
    lf = heads.form(h)
    if bool(base_out1["task"][0, g]):
        fo = base_out1["act"]["form"][:, g].clone()
    else:
        fo = lf.argmax(-1)
    line = fo == ONN.LINE
    h = h + heads.form_emb(fo)
    near_m = SP.near(n_al, line)

    w = sel.float()
    nw = w.sum(1).clamp(min=1)
    gx = (ctx1.J[..., I["x"]] * w).sum(1) / nw
    gz = (ctx1.J[..., I["z"]] * w).sum(1) / nw

    # Target logits
    keys = heads.tk(units)
    lt = torch.einsum("bq,bkq->bk", heads.tq(h), keys) / ONN.Q ** 0.5
    td = torch.sqrt((ctx1.J[..., I["x"]] - gx[:, None]) ** 2 + (ctx1.J[..., I["z"]] - gz[:, None]) ** 2)
    held = old.target[:, g].gather(1, ctx1.slot.clamp(min=0)) & old.on[:, g, None]
    lt = lt - heads.tnear_w * td / 100.0 + heads.tkeep_b * held.float()
    lt = torch.cat([lt.masked_fill(~ctx1.enemy, ONN.NEG), heads.tnone(h)], 1)  # [1, K+1]

    if target_override is not None:
        tt = torch.tensor([int(target_override)], dtype=torch.long, device=dev)
    elif bool(base_out1["task"][0, g]):
        tt = base_out1["act"]["target"][:, g].clone()
    else:
        tt = lt.argmax(-1)

    seed = torch.where(tt < K, ctx1.slot.gather(1, tt.clamp(max=K - 1)[:, None])[:, 0], torch.full_like(tt, -1))
    tgt = TG.grow(raw, idx, seed, ctx1.cand, gx, gz, near_m)
    base_hd = TG.base_heading(raw, idx, tgt, gx, gz, axes.heading)
    ok = TG.turn_ok(raw, idx, tgt, base_hd, near_m, gx, gz)
    if not bool(ok[0, 0]):
        only = torch.zeros_like(tgt)
        if int(seed[0]) >= 0:
            only[0, int(seed[0])] = True
        tgt = only
        base_hd = TG.base_heading(raw, idx, tgt, gx, gz, axes.heading)
        ok = TG.turn_ok(raw, idx, tgt, base_hd, near_m, gx, gz)

    trows = tgt.gather(1, ctx1.slot.clamp(min=0)) & ctx1.enemy
    h_t = h + heads.tmix(ONN._mean(units, trows[:, None])[:, 0])
    lr = heads.turn(h_t).masked_fill(~ok, ONN.NEG)  # [1, S]
    if turn_override is not None and bool(ok[0, int(turn_override)]):
        tr = torch.tensor([int(turn_override)], dtype=torch.long, device=dev)
    else:
        tr = lr.argmax(-1)
    heading = torch.remainder(base_hd + tr.float() * (360.0 / S), 360.0)
    h_tr = h_t + heads.turn_emb(tr)

    # Cell logits with live `sep_ok` against ALL OTHER placed groups in base_out1["new"]
    cx_, cz_ = ctx1.cells()
    other = base_out1["new"].on.clone()
    other[:, g] = False
    fok = ONN.sep_ok(cx_, cz_, base_out1["new"], tgt, other, sep)
    cov = inp1["cover"]
    occ_flat = torch.zeros((1, C_sz * C_sz), dtype=cov.dtype, device=dev)
    if bool(other.any()):
        oc_idx = SP.cell_of(axes, base_out1["new"].cx, base_out1["new"].cz).clamp(0, C_sz * C_sz - 1)
        occ_flat.scatter_add_(1, oc_idx, other.to(cov.dtype))
    occ_map = occ_flat.clamp(max=1.0).view(1, C_sz, C_sz)

    en_st_k = (
        ctx1.enemy
        & (ctx1.J[..., I["alive"]] > 0)
        & ~(ctx1.J[..., I["r"]] > 0)
        & ~(ctx1.J[..., I["s"]] > 0)
        & (ctx1.J[..., I["vis"]] > 0)
    )
    _dx_ce = cx_[:, :, None] - ctx1.J[..., I["x"]][:, None, :]
    _dz_ce = cz_[:, :, None] - ctx1.J[..., I["z"]][:, None, :]
    cell_en_d = torch.sqrt(_dx_ce * _dx_ce + _dz_ce * _dz_ce + 1e-12)
    j_rng = ctx1.J[..., I["range"]].float()
    j_rmin = ctx1.J[..., I["min_range"]].float()
    j_sh_ok = (j_rng > 0.5) & (ctx1.J[..., I["ammo"]] > 0) & ~(ctx1.J[..., I["r"]] > 0) & ~(ctx1.J[..., I["s"]] > 0)
    sh_sel = sel & j_sh_ok
    has_sh_g = sh_sel.any(1)
    r_hi = j_rng.masked_fill(~sh_sel, 1e9).amin(1)
    r_lo = j_rmin.masked_fill(~sh_sel, 0.0).amax(1)
    valid_rng = has_sh_g & (r_hi > r_lo) & (r_hi < 1e8)
    reach_cells = (
        (cell_en_d <= r_hi[:, None, None])
        & (cell_en_d >= r_lo[:, None, None])
        & en_st_k[:, None, :]
    ).any(2) & valid_rng[:, None]
    fire_reach_map = reach_cells.to(cov.dtype).view(1, C_sz, C_sz)

    extra = torch.stack(
        [
            torch.einsum("bk,bkhw->bhw", sel.float(), cov),
            torch.einsum("bk,bkhw->bhw", trows.float(), cov),
            occ_map,
            fire_reach_map,
        ],
        1,
    ).clamp(max=1.0)
    lw = heads.where(h_tr, enc1["map"], extra).masked_fill(~fok, ONN.NEG)  # [1, C*C]

    vopen = ONN.open_mask(list(verbs_open), DC.VERBS, 1, dev)
    popen = ONN.open_mask(c["paces_open"], DC.PACES, 1, dev)
    lv = heads.verb(h_tr).masked_fill(~vopen, ONN.NEG)
    lpc = heads.pace(h_tr).masked_fill(~popen, ONN.NEG)

    # Also precompute effective post-SP.clamp & post-zone_stick_m coordinates for EVERY cell (fast vector!)
    keep_tiles = old.on[:, g] & (line == old.line[:, g])
    n0 = torch.where(keep_tiles, old.n0[:, g], n_al)
    front, depth = SP.size(n0, line)
    return {
        "form": int(fo[0].item()),
        "target_logits": lt[0],
        "target_idx": int(tt[0].item()),
        "turn_logits": lr[0],
        "turn_idx": int(tr[0].item()),
        "cell_logits": lw[0],
        "verb_logits": lv[0],
        "pace_logits": lpc[0],
        "pace_idx": int(lpc[0].argmax().item()),
        "tgt_mask": tgt[0],
        "gx": gx, "gz": gz, "near_m": near_m,
        "front": front, "depth": depth, "heading": heading,
        "cx_all": cx_[0], "cz_all": cz_[0],
        "fok": fok[0],
    }


@torch.no_grad()
def generate_gumbel_branches_b1(
    op_net: ONN.OperativeNet,
    enc1: Dict[str, torch.Tensor],
    inp1: Dict[str, torch.Tensor],
    ctx1: ONN.Ctx,
    *,
    cfg: GumbelTopKConfig = GumbelTopKConfig(),
    verbs_open: Sequence[str] = HR.HYBRID_VERBS_OPEN,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    g_order: Optional[Sequence[int]] = None,
    check_parcels: bool = True,
    rng_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate `cfg.k_branches` 100%-legal, physically distinct branches for a single (`B=1`) state.

    Guarantees:
      - Branch 0 is ALWAYS exact greedy `op_net` output.
      - Every accepted branch passes full autoregressive `ONN.choose(..., act=..., collect_group_steps=True)`
        with 100% `chosen_ok`, `used_changes <= max_changes`, zero silent `keep` overrides,
        and `PC.check(...) == 0` (`parcel_errors == 0`).
      - Tracks exact `SP.clamp` + `zone_stick_m=20m` collapse statistics before/after filtering.
    """
    dev = ctx1.raw.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(cfg.seed if rng_seed is None else rng_seed))

    o0 = ONN.choose(
        enc1, inp1, ctx1, op_net.heads, greedy=True,
        verbs_open=verbs_open, max_changes=max_changes, g_order=g_order,
        collect_group_steps=True,
    )
    act0 = {k: v.clone() for k, v in o0["act"].items()}
    on_groups = ctx1.groups.on[0].nonzero(as_tuple=False).flatten().tolist()
    if not on_groups:
        return {
            "acts": [act0],
            "outs": [o0],
            "n_unique": 1,
            "n_target": int(cfg.k_branches),
            "unique_rate": 1.0 / max(int(cfg.k_branches), 1),
            "parcel_errors": 0,
            "max_changes_violations": 0,
            "proposals_tried": 0,
            "raw_cell_proposals": 0,
            "collapsed_clamp_stick": 0,
            "rejected_illegal": 0,
            "rejected_dup": 0,
        }

    # Count current budget used on t > 0
    first_b = (not bool(ctx1.groups.on.any())) or (not bool((ctx1.groups.on & (ctx1.groups.age > 0.5)).any()))
    keep0 = act0["keep"][0]
    move_groups = [g for g in on_groups if int(keep0[g]) == GR.MOVE]
    keep_groups = [g for g in on_groups if int(keep0[g]) == GR.KEEP]
    used_ch0 = sum(1 if int(keep0[g]) == GR.MOVE else (2 if int(keep0[g]) == GR.REFORM else 0) for g in on_groups)

    # Single promotions need spare budget. A MOVE/KEEP exchange costs zero net changes.
    can_swap = cfg.allow_swap_proposals and cfg.allow_promote_keep and not first_b
    swap_pairs = [(m, k) for m in move_groups for k in keep_groups] if can_swap else []
    if swap_pairs:
        swap_order = torch.randperm(len(swap_pairs), generator=gen, device=dev).tolist()
    elig_groups = list(move_groups)
    if cfg.allow_promote_keep and (first_b or used_ch0 < int(max_changes)):
        elig_groups.extend(keep_groups)
    if not elig_groups:
        elig_groups = list(on_groups)

    # Precompute conditional logits per eligible group for fast sampling
    cond_cache: Dict[int, Dict[str, Any]] = {}
    for g in elig_groups:
        cond_cache[g] = _compute_group_conditional_logits_b1(
            enc1, inp1, ctx1, op_net.heads, o0, g, verbs_open=verbs_open,
        )

    # Also precompute a reusable dummy `Tacticians` for parcel checking
    accepted_acts = [act0]
    accepted_outs = [o0]
    parcel_errors = 0
    max_changes_violations = 0
    proposals_tried = 0
    raw_cell_proposals = 0
    collapsed_clamp_stick = 0
    rejected_illegal = 0
    rejected_dup = 0

    def _validate_and_decode(cand_act: Dict[str, torch.Tensor]) -> Optional[Dict[str, Any]]:
        nonlocal parcel_errors, max_changes_violations, rejected_illegal
        # Check change budget BEFORE choose
        if not first_b:
            kc = cand_act["keep"][0]
            cost_c = sum(
                1 if int(kc[g]) == GR.MOVE else (2 if int(kc[g]) == GR.REFORM else 0)
                for g in on_groups
            )
            if cost_c > int(max_changes):
                max_changes_violations += 1
                rejected_illegal += 1
                return None

        o_c = ONN.choose(
            enc1, inp1, ctx1, op_net.heads, act=cand_act, greedy=True,
            verbs_open=verbs_open, max_changes=max_changes, g_order=g_order,
            collect_group_steps=True, strict_given=True,
        )
        if bool(o_c["masked_given"].any()) or not bool(torch.isfinite(o_c["lp"]).all()):
            rejected_illegal += 1
            return None
        # Ensure no silent keep override (budget overflow)
        if not bool((o_c["act"]["keep"][0, on_groups] == cand_act["keep"][0, on_groups]).all()):
            rejected_illegal += 1
            return None
        # Ensure EVERY visited step was strictly legal (`chosen_ok == True`)
        for _, _, _, u_m, c_ok in o_c["group_steps"]:
            if bool((u_m & (~c_ok)).any()):
                rejected_illegal += 1
                return None
        # Exact parcel legality check via `PC.check`
        if check_parcels and bool(o_c["task"].any()):
            B1, N1 = ctx1.raw.shape[:2]
            G1 = ctx1.groups.G
            tac_tmp = HR.LW.Tacticians(B1, N1, G1, dev, player=None, hygiene=False)
            parcels, idx_p = tac_tmp.apply(o_c["new"], o_c["task"], o_c["moved"], ctx1.raw)
            if idx_p.numel():
                errs = PC.check(ctx1.raw, parcels, OEN.field_dict(ctx1.axes, None))
                n_err = sum(1 for e in errs if e)
                if n_err > 0:
                    parcel_errors += n_err
                    rejected_illegal += 1
                    return None
        return o_c

    # Check branch 0 parcel validity too
    if check_parcels and bool(o0["task"].any()):
        B1, N1 = ctx1.raw.shape[:2]
        tac_tmp0 = HR.LW.Tacticians(B1, N1, ctx1.groups.G, dev, player=None, hygiene=False)
        parcels0, idx_p0 = tac_tmp0.apply(o0["new"], o0["task"], o0["moved"], ctx1.raw)
        if idx_p0.numel():
            errs0 = PC.check(ctx1.raw, parcels0, OEN.field_dict(ctx1.axes, None))
            parcel_errors += sum(1 for e in errs0 if e)

    # Interleave single MOVE -> KEEP proposals with spatial alternatives at deployment.
    demotions = []
    if first_b and move_groups:
        demotions = torch.randperm(len(move_groups), generator=gen, device=dev).tolist()
    n_elig = len(elig_groups)
    for att in range(int(cfg.max_attempts)):
        if len(accepted_acts) >= int(cfg.k_branches):
            break
        proposals_tried += 1
        cand = {k: v.clone() for k, v in act0.items()}

        cur_cost = used_ch0
        # Interleave from attempt zero so small K also explores swaps. Sample pairs without replacement.
        swap = bool(swap_pairs) and att % 2 == 0
        base = o0
        if demotions and att % 2 == 0:
            cand["keep"][0, move_groups[demotions.pop()]] = GR.KEEP
            chosen_gs = []
        elif swap:
            donor, receiver = swap_pairs[swap_order[(att // 2) % len(swap_pairs)]]
            cand["keep"][0, donor] = GR.KEEP
            cur_cost -= 1
            chosen_gs = [receiver]
            # Occupancy and separation now see the donor's previous zone and target.
            placed = o0["new"].clone()
            for field in ("cx", "cz", "target"):
                getattr(placed, field)[:, donor] = getattr(ctx1.groups, field)[:, donor]
            base = {**o0, "new": placed}
        else:
            n_mod = 1 if (att < int(cfg.max_attempts * 0.6) or n_elig < 2) else 2
            perm = torch.randperm(n_elig, generator=gen, device=dev).tolist()
            chosen_gs = [elig_groups[i] for i in perm[:n_mod]]

        any_cell_sampled = False
        pre_cell_changed = False
        for g in chosen_gs:
            was_keep = int(keep0[g]) == GR.KEEP
            if was_keep:
                if (not first_b) and (cur_cost + 1 > int(max_changes)):
                    continue
                cand["keep"][0, g] = GR.MOVE
                cur_cost += 1

            info = _compute_group_conditional_logits_b1(
                enc1, inp1, ctx1, op_net.heads, base, g, verbs_open=verbs_open,
            ) if swap else cond_cache[g]
            cand["form"][0, g] = info["form"]
            cand["pace"][0, g] = info["pace_idx"]

            # Decide perturbation mode: (0) cell shift, (1) target + dependent turn/cell, (2) verb + cell/target
            mode = att % 3
            if mode == 1:
                q_tgt = temperature_mixture_probs(
                    info["target_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                    top_k=cfg.top_k_target,
                )
                tt_s = gumbel_sample_index(q_tgt, gen=gen)
                # Recompute exact dependent heads (`TG.grow`, `TG.turn_ok`, `turn`, `cell`)!
                info_t = _compute_group_conditional_logits_b1(
                    enc1, inp1, ctx1, op_net.heads, base, g,
                    verbs_open=verbs_open, target_override=tt_s,
                )
                q_tr = temperature_mixture_probs(
                    info_t["turn_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                )
                tr_s = gumbel_sample_index(q_tr, gen=gen)
                # Q01.6: recompute dependent heads (`cell`, `verb`, `pace`) with actual `turn_emb(tr_s)` when turn changed.
                info_tr = (
                    info_t
                    if tr_s == int(info_t["turn_idx"])
                    else _compute_group_conditional_logits_b1(
                        enc1, inp1, ctx1, op_net.heads, base, g,
                        verbs_open=verbs_open, target_override=tt_s, turn_override=tr_s,
                    )
                )
                q_cl = temperature_mixture_probs(
                    info_tr["cell_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                    top_k=cfg.top_k_cell,
                )
                cl_s = gumbel_sample_index(q_cl, gen=gen)
                vb_s = int(info_tr["verb_logits"].argmax().item())
                if cfg.allow_verb_flip and int((info_tr["verb_logits"] > ONN.NEG * 0.5).sum().item()) > 1:
                    q_vb = temperature_mixture_probs(
                        info_tr["verb_logits"],
                        temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                    )
                    vb_s = gumbel_sample_index(q_vb, gen=gen)
                cand["target"][0, g] = tt_s
                cand["turn"][0, g] = tr_s
                cand["cell"][0, g] = cl_s
                cand["verb"][0, g] = vb_s
                cand["pace"][0, g] = info_tr["pace_idx"]
                any_cell_sampled = True
                if cl_s != int(act0["cell"][0, g]):
                    pre_cell_changed = True
            elif mode == 2 and cfg.allow_verb_flip and int((info["verb_logits"] > ONN.NEG * 0.5).sum().item()) > 1:
                # Pure Gumbel-Top-K temperature-mixture sampling on verb + cell (no deterministic flip!)
                q_vb = temperature_mixture_probs(
                    info["verb_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                )
                vb_s = gumbel_sample_index(q_vb, gen=gen)
                q_cl = temperature_mixture_probs(
                    info["cell_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                    top_k=cfg.top_k_cell,
                )
                cl_s = gumbel_sample_index(q_cl, gen=gen)
                cand["target"][0, g] = info["target_idx"]
                cand["turn"][0, g] = info["turn_idx"]
                cand["cell"][0, g] = cl_s
                cand["verb"][0, g] = vb_s
                any_cell_sampled = True
                if cl_s != int(act0["cell"][0, g]):
                    pre_cell_changed = True
            else:
                # Pure spatial cell (with optional turn) from temperature mixture `q_h`
                q_cl = temperature_mixture_probs(
                    info["cell_logits"],
                    temp_low=cfg.temp_low, temp_high=cfg.temp_high, hot_weight=cfg.hot_weight,
                    top_k=cfg.top_k_cell,
                )
                cl_s = gumbel_sample_index(q_cl, gen=gen)
                cand["target"][0, g] = info["target_idx"]
                cand["turn"][0, g] = info["turn_idx"]
                cand["cell"][0, g] = cl_s
                cand["verb"][0, g] = int(info["verb_logits"].argmax() if swap else o0["new"].verb[0, g])
                any_cell_sampled = True
                if cl_s != int(act0["cell"][0, g]):
                    pre_cell_changed = True

        o_c = _validate_and_decode(cand)
        if o_c is None:
            continue

        if any_cell_sampled and pre_cell_changed:
            raw_cell_proposals += 1
            dist_base, info_d = branches_physically_distinct(
                o0["new"], o_c["new"], b_idx=0,
                min_shift_m=cfg.min_shift_m, min_target_dist=cfg.min_target_dist,
                allow_verb_flip=cfg.allow_verb_flip,
            )
            if info_d["max_shift_m"] < 20.0 + 1e-3 and info_d["max_target_dist"] < 1e-3 and info_d["verb_diff"] < 0.5:
                collapsed_clamp_stick += 1

        # Distinct against ALL already-accepted branches
        is_distinct = True
        for prev_o in accepted_outs:
            ok_d, _ = branches_physically_distinct(
                prev_o["new"], o_c["new"], b_idx=0,
                min_shift_m=cfg.min_shift_m, min_target_dist=cfg.min_target_dist,
                allow_verb_flip=cfg.allow_verb_flip,
            )
            if not ok_d:
                is_distinct = False
                break
        if not is_distinct:
            rejected_dup += 1
            continue

        accepted_acts.append({k: v.clone() for k, v in o_c["act"].items()})
        accepted_outs.append(o_c)

    n_u = len(accepted_acts)
    return {
        "acts": accepted_acts,
        "outs": accepted_outs,
        "n_unique": n_u,
        "n_target": int(cfg.k_branches),
        "unique_rate": float(n_u) / float(max(int(cfg.k_branches), 1)),
        "parcel_errors": parcel_errors,
        "max_changes_violations": max_changes_violations,
        "proposals_tried": proposals_tried,
        "raw_cell_proposals": raw_cell_proposals,
        "collapsed_clamp_stick": collapsed_clamp_stick,
        "rejected_illegal": rejected_illegal,
        "rejected_dup": rejected_dup,
    }


# ===========================================================================
# 5. Listwise AWR + Per-Head Exact KL (NO `_soft_cell_3x3_nll`!)
# ===========================================================================

def _expand_inp_ctx(
    inp1: Dict[str, torch.Tensor],
    ctx1: ONN.Ctx,
    K: int,
) -> Tuple[Dict[str, torch.Tensor], ONN.Ctx]:
    """Repeat a `B=1` `(inp1, ctx1)` to batch size `K`."""
    idx = torch.zeros((K,), dtype=torch.long, device=ctx1.raw.device)
    inpK = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in inp1.items()}
    axesK = HS._slice_axes(ctx1.axes, idx)
    grpK = BR._slice_groups(ctx1.groups, idx)
    ctxK = ONN.Ctx(
        ctx1.raw[idx], axesK, grpK,
        ctx1.slot[idx], ctx1.own[idx], ctx1.enemy[idx], ctx1.J[idx],
    )
    return inpK, ctxK


def stack_branch_acts(acts_list: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {h: torch.cat([a[h] for a in acts_list], dim=0) for h in ONN.HEADS}


def listwise_awr_update(
    op_net: ONN.OperativeNet,
    ref_net: ONN.OperativeNet,
    optimizer: torch.optim.Optimizer,
    branch_groups: Sequence[Dict[str, Any]],
    *,
    tau_awr: float = 0.25,
    adv_clip: float = 2.0,
    beta_kl: float = 1.5,
    kl_cap_per_head: float = 0.01,
    kl_barrier_weight: float = 200.0,
    epochs: int = 3,
    grad_clip: float = 1.0,
    verbs_open: Sequence[str] = HR.HYBRID_VERBS_OPEN,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    ref_rel_backbone: Optional[Any] = None,
    ref_rel_mix: float = 0.0,
) -> Dict[str, Any]:
    """Listwise AWR across ALL K branches per snapshot with exact per-head `KL <= kl_cap_per_head`.

    Strictly NO `_soft_cell_3x3_nll` and NO top-1 winner-only filtering:
      - Every branch `m in 0..K-1` receives listwise weight `w_m = softmax(clip(R_m - R_bar, -c, c) / tau)`.
      - Per-head `exact_kl_to_ref` is penalized + hard-capped (`<= 0.01`) with snapshot rollback if exceeded.
    """
    ref_net.eval()
    op_net.train()

    # Precompute reference KL steps once under no_grad
    ref_cache = []
    with torch.no_grad():
        for bg in branch_groups:
            inp1, ctx1 = bg["inp1"], bg["ctx1"]
            act_k = bg["act_k"]
            K = act_k["keep"].shape[0]
            inpK, ctxK = _expand_inp_ctx(inp1, ctx1, K)
            inp_ref1 = {k: v for k, v in inp1.items() if k not in ("rel_h", "rel_mix")}
            if ref_rel_backbone is not None:
                if "raw_b" in bg and "card_b" in bg and "side_b" in bg:
                    inp_ref1["rel_h"] = ref_rel_backbone(
                        bg["raw_b"].unsqueeze(0),
                        bg["card_b"].unsqueeze(0),
                        bg["side_b"].unsqueeze(0),
                        axes=ctx1.axes,
                        bounds=bg.get("bounds"),
                    )["h"]
                    inp_ref1["rel_mix"] = float(ref_rel_mix)
                elif "rel_h" in inp1:
                    inp_ref1["rel_h"] = inp1["rel_h"]
                    inp_ref1["rel_mix"] = float(ref_rel_mix)
            enc_ref1 = ref_net.enc(inp_ref1)
            idx0 = torch.zeros((K,), dtype=torch.long, device=ctx1.raw.device)
            enc_refK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc_ref1.items()}
            inp_refK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in inp_ref1.items()}
            o_ref = ONN.choose(
                enc_refK, inp_refK, ctxK, ref_net.heads, act=act_k, greedy=True,
                verbs_open=verbs_open, max_changes=max_changes, g_order=bg.get("g_order"),
                collect_kl=True, strict_given=True,
            )
            rets = bg["returns"].float().to(ctx1.raw.device)
            adv = rets - rets.mean()
            w = F.softmax(adv.clamp(-adv_clip, adv_clip) / max(float(tau_awr), 1e-4), dim=0)
            best_idx = int(rets.argmax().item())
            worst_idx = int(rets.argmin().item())
            ref_cache.append({
                "inp1": inp1,
                "inpK": inpK,
                "ctxK": ctxK,
                "act_k": act_k,
                "g_order": bg.get("g_order"),
                "kl_ref": o_ref["kl_steps"],
                "lp_ref": o_ref["lp"].detach(),
                "weights": w.detach(),
                "best_idx": best_idx,
                "worst_idx": worst_idx,
                "returns": rets,
            })

    def _eval_prob_metrics() -> Tuple[float, float, Dict[str, float], float]:
        op_net.eval()
        best_lps, worst_lps = [], []
        head_kls: Dict[str, List[float]] = {h: [] for h in ONN.HEADS}
        max_hkl = 0.0
        with torch.no_grad():
            for rc in ref_cache:
                K = rc["act_k"]["keep"].shape[0]
                enc1 = op_net.enc(rc["inp1"])
                idx0 = torch.zeros((K,), dtype=torch.long, device=rc["inp1"]["mask"].device)
                encK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc1.items()}
                o_c = ONN.choose(
                    encK, rc["inpK"], rc["ctxK"], op_net.heads, act=rc["act_k"], greedy=True,
                    verbs_open=verbs_open, max_changes=max_changes, g_order=rc["g_order"],
                    collect_kl=True, strict_given=True,
                )
                lp_n = o_c["lp"] / o_c["n_choices"].clamp(min=1.0)
                best_lps.append(float(lp_n[rc["best_idx"]].item()))
                worst_lps.append(float(lp_n[rc["worst_idx"]].item()))
                kl_d = per_head_exact_kl(o_c["kl_steps"], rc["kl_ref"])
                for h in ONN.HEADS:
                    if kl_d["counts"][h] > 0:
                        v = float(kl_d["by_head"][h].item())
                        head_kls[h].append(v)
                max_hkl = max(max_hkl, float(kl_d["max_head_kl"].item()))
        by_h = {h: (float(np.mean(vs)) if vs else 0.0) for h, vs in head_kls.items()}
        return float(np.mean(best_lps)), float(np.mean(worst_lps)), by_h, max_hkl

    best_before, worst_before, _, _ = _eval_prob_metrics()
    op_net.train()

    last_stats: Dict[str, Any] = {}
    steps_done = 0
    rollbacks = 0

    for ep in range(int(epochs)):
        saved_state = {k: v.detach().clone() for k, v in op_net.state_dict().items()}
        optimizer.zero_grad(set_to_none=True)

        awr_losses = []
        kl_losses = []
        max_h_ep = 0.0
        head_kls_ep: Dict[str, List[float]] = {h: [] for h in ONN.HEADS}

        for rc in ref_cache:
            K = rc["act_k"]["keep"].shape[0]
            enc1 = op_net.enc(rc["inp1"])
            idx0 = torch.zeros((K,), dtype=torch.long, device=rc["inp1"]["mask"].device)
            encK = {k: (v[idx0] if torch.is_tensor(v) else v) for k, v in enc1.items()}
            o_c = ONN.choose(
                encK, rc["inpK"], rc["ctxK"], op_net.heads, act=rc["act_k"], greedy=True,
                verbs_open=verbs_open, max_changes=max_changes, g_order=rc["g_order"],
                collect_kl=True, strict_given=True,
            )
            if bool(o_c["masked_given"].any()):
                raise RuntimeError("Incompatible masked_given action during AWR strict replay")
            # Exact chosen-action log-prob normalized per choice (NO _soft_cell_3x3_nll!)
            lp_norm = o_c["lp"] / o_c["n_choices"].clamp(min=1.0)
            awr_l = -(rc["weights"] * lp_norm).sum()
            kl_d = per_head_exact_kl(o_c["kl_steps"], rc["kl_ref"])

            # Per-head KL anchor + quadratic barrier above `0.8 * kl_cap_per_head`
            kl_pen = beta_kl * kl_d["total"]
            for h in ONN.HEADS:
                if kl_d["counts"][h] > 0:
                    kh = kl_d["by_head"][h]
                    head_kls_ep[h].append(float(kh.item()))
                    excess = F.relu(kh - 0.8 * float(kl_cap_per_head))
                    kl_pen = kl_pen + kl_barrier_weight * excess.square()
            max_h_ep = max(max_h_ep, float(kl_d["max_head_kl"].item()))
            awr_losses.append(awr_l)
            kl_losses.append(kl_pen)

        loss_awr = torch.stack(awr_losses).mean()
        loss_kl = torch.stack(kl_losses).mean()
        total_loss = loss_awr + loss_kl
        total_loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(
            [p for p in op_net.parameters() if p.requires_grad], float(grad_clip)
        ).item())
        optimizer.step()

        # Post-step strict per-head KL gate: if any head exceeded kl_cap_per_head, rollback & halve lr
        _, _, by_h_after, max_h_after = _eval_prob_metrics()
        if max_h_after > float(kl_cap_per_head):
            op_net.load_state_dict(saved_state)
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.5
            rollbacks += 1
            op_net.train()
            continue

        steps_done += 1
        last_stats = {
            "awr_loss": float(loss_awr.item()),
            "kl_loss": float(loss_kl.item()),
            "grad_norm": gn,
            "max_head_kl": max_h_after,
            "kl_by_head": by_h_after,
        }
        op_net.train()

    best_after, worst_after, final_by_head, final_max_kl = _eval_prob_metrics()
    return {
        "steps_done": steps_done,
        "rollbacks": rollbacks,
        "best_lp_before": best_before,
        "best_lp_after": best_after,
        "best_lp_delta": best_after - best_before,
        "worst_lp_before": worst_before,
        "worst_lp_after": worst_after,
        "worst_lp_delta": worst_after - worst_before,
        "adv_gap_delta": (best_after - worst_after) - (best_before - worst_before),
        "final_max_head_kl": final_max_kl,
        "final_kl_by_head": final_by_head,
        "last_step": last_stats,
    }


# ===========================================================================
# 6. Compact `fp16` RAM Replay Buffer (parent-deduplicated for CRN branches)
# ===========================================================================

class CompactFP16ReplayBuffer:
    """Memory-efficient CPU RAM replay buffer storing transitions in `fp16`/`int8`/`int16`.

    Supports BOTH:
      - `V_rem` transitions (`summary [W]` fp16 + `econ [12]` fp16 + `target_rem`, `phi`, `done`, `policy_ver`)
      - Full raw-state transitions (`raw [N, RAW]` fp16 + `card [N, 69]` fp16 + compact `act` int8/int16)
        with optional parent deduplication across `K` CRN branches (`8x` smaller for branch data!).
    """

    def __init__(
        self,
        capacity: int = 10_000,
        *,
        summary_dim: int = 128,
        econ_dim: int = RV.ECON_FEAT_DIM,
        n_units: int = 40,
        raw_dim: int = len(TR.RAW),
        card_dim: int = 69,
        n_groups: int = 40,
        store_raw: bool = True,
        parent_capacity: Optional[int] = None,
    ):
        self.capacity = int(capacity)
        self.store_raw = bool(store_raw)
        self.parent_capacity = int(parent_capacity if parent_capacity is not None else max(capacity // 4, 1))
        self.size = 0
        self.ptr = 0
        self.parent_size = 0
        self.parent_ptr = 0

        # Per-transition compact tensors (on CPU)
        self.summary = torch.empty((self.capacity, int(summary_dim)), dtype=torch.float16)
        self.econ = torch.empty((self.capacity, int(econ_dim)), dtype=torch.float16)
        self.target_rem = torch.empty((self.capacity,), dtype=torch.float32)
        self.phi = torch.empty((self.capacity,), dtype=torch.float32)
        self.done = torch.empty((self.capacity,), dtype=torch.bool)
        self.sec = torch.empty((self.capacity,), dtype=torch.int16)
        self.policy_ver = torch.empty((self.capacity,), dtype=torch.int16)
        self.parent_id = torch.full((self.capacity,), -1, dtype=torch.int32)

        # Compact action record per transition (int8/int16)
        self.act_keep = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)
        self.act_form = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)
        self.act_target = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)
        self.act_turn = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)
        self.act_cell = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int16)
        self.act_verb = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)
        self.act_pace = torch.zeros((self.capacity, int(n_groups)), dtype=torch.int8)

        # Deduplicated parent raw+card snapshots in fp16 (shared across K branches!)
        if self.store_raw:
            self.parent_raw = torch.empty((self.parent_capacity, int(n_units), int(raw_dim)), dtype=torch.float16)
            self.parent_card = torch.empty((self.parent_capacity, int(n_units), int(card_dim)), dtype=torch.float16)
        else:
            self.parent_raw = None
            self.parent_card = None

    def add_parent(self, raw_1: torch.Tensor, card_1: torch.Tensor) -> int:
        if not self.store_raw:
            return -1
        pid = self.parent_ptr
        self.parent_raw[pid].copy_(raw_1.detach().to("cpu", dtype=torch.float16))
        self.parent_card[pid].copy_(card_1.detach().to("cpu", dtype=torch.float16))
        self.parent_ptr = (self.parent_ptr + 1) % self.parent_capacity
        self.parent_size = min(self.parent_size + 1, self.parent_capacity)
        return pid

    def add_transition(
        self,
        summary: torch.Tensor,
        econ: torch.Tensor,
        target_rem: float,
        phi: float,
        done: bool,
        sec: int,
        *,
        policy_ver: int = 0,
        parent_id: int = -1,
        act: Optional[Dict[str, torch.Tensor]] = None,
    ) -> int:
        i = self.ptr
        self.summary[i].copy_(summary.detach().to("cpu", dtype=torch.float16))
        self.econ[i].copy_(econ.detach().to("cpu", dtype=torch.float16))
        self.target_rem[i] = float(target_rem)
        self.phi[i] = float(phi)
        self.done[i] = bool(done)
        self.sec[i] = int(sec)
        self.policy_ver[i] = int(policy_ver)
        self.parent_id[i] = int(parent_id)
        if act is not None:
            self.act_keep[i].copy_(act["keep"].detach().view(-1).to("cpu", dtype=torch.int8))
            self.act_form[i].copy_(act["form"].detach().view(-1).to("cpu", dtype=torch.int8))
            self.act_target[i].copy_(act["target"].detach().view(-1).to("cpu", dtype=torch.int8))
            self.act_turn[i].copy_(act["turn"].detach().view(-1).to("cpu", dtype=torch.int8))
            self.act_cell[i].copy_(act["cell"].detach().view(-1).to("cpu", dtype=torch.int16))
            self.act_verb[i].copy_(act["verb"].detach().view(-1).to("cpu", dtype=torch.int8))
            self.act_pace[i].copy_(act["pace"].detach().view(-1).to("cpu", dtype=torch.int8))
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def sample_v_rem_batch(self, batch_size: int, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        assert self.size > 0, "Buffer is empty"
        idx = torch.randint(0, self.size, (int(batch_size),))
        return {
            "summary": self.summary[idx].to(device=device, dtype=torch.float32),
            "econ": self.econ[idx].to(device=device, dtype=torch.float32),
            "target_rem": self.target_rem[idx].to(device=device, dtype=torch.float32),
            "phi": self.phi[idx].to(device=device, dtype=torch.float32),
            "done": self.done[idx].to(device=device),
        }

    def memory_bytes(self) -> Dict[str, int]:
        per_tr_tensors = (
            self.summary, self.econ, self.target_rem, self.phi, self.done, self.sec,
            self.policy_ver, self.parent_id,
            self.act_keep, self.act_form, self.act_target, self.act_turn,
            self.act_cell, self.act_verb, self.act_pace,
        )
        tr_bytes = sum(t.numel() * t.element_size() for t in per_tr_tensors)
        par_bytes = 0
        if self.store_raw and self.parent_raw is not None and self.parent_card is not None:
            par_bytes = (
                self.parent_raw.numel() * self.parent_raw.element_size()
                + self.parent_card.numel() * self.parent_card.element_size()
            )
        return {
            "transition_bytes": int(tr_bytes),
            "parent_bytes": int(par_bytes),
            "total_bytes": int(tr_bytes + par_bytes),
            "total_mb": round((tr_bytes + par_bytes) / (1024.0 * 1024.0), 3),
            "bytes_per_transition": round((tr_bytes + par_bytes) / max(self.capacity, 1), 1),
        }


# ===========================================================================
# 7. End-to-End Staged Training Driver (CPU proof & GPU staged execution)
# ===========================================================================

def _freeze_card_backbone(op_net: ONN.OperativeNet) -> None:
    for p in op_net.parameters():
        p.requires_grad_(True)
    for attr in ("analysis", "squeeze"):
        mod = getattr(op_net.enc, attr, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(False)


def run_staged_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Run staged Gumbel-CRN + V_rem HL-Gauss + Centered CRN + Listwise AWR loop
    with unified fixed `B = args.sim_batch` (default 64), full map preloading, `--budget-s`, and atomic saves."""
    t0 = time.time()
    dev = str(args.device)
    if dev == "cpu":
        torch.set_num_threads(1)

    P = OP_T.load_params()
    op_bun = OC.restore_bundle(args.init, dev)
    op_net = op_bun["net"]
    rel_bb, rel_mix, widen_sh = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    ref_bun = OC.restore_bundle(args.ref or args.init, dev)
    ref_net = ref_bun["net"].eval()
    ref_rel_bb, ref_rel_mix = ref_bun["rel_backbone"], ref_bun["rel_mix"]
    for p in ref_net.parameters():
        p.requires_grad_(False)
    _freeze_card_backbone(op_net)

    tac_net, _, _ = TK.restore(args.tactic, dev)
    tac_net.eval()

    ppo_pool = OP_T._load_strat_pool(args.strat_pool)
    ood_pool = OP_T._load_strat_pool(args.ood_pool) if getattr(args, "ood_pool", "") and Path(args.ood_pool).exists() else None
    train_pool = OP_T.filter_strat_pool(ppo_pool, stage_split="train")
    val_pool = OP_T.filter_strat_pool(ppo_pool, stage_split="val")
    OP_T.assert_disjoint_family_splits(train_pool, val_pool, OP_T.filter_strat_pool(ood_pool, stage_split="ood") if ood_pool else None)

    # Pre-register ALL maps across train ∪ val ∪ ood BEFORE `sim_battle.stepper(..., compile=True)`!
    preloaded_maps = preload_all_pool_maps(ppo_pool, ood_pool)

    v_rem = RV.TwinRemainingValueHead(summary_dim=128, econ_dim=RV.ECON_FEAT_DIM, hidden=128, num_bins=51).to(dev)
    coord = CoordinationHead(token_dim=128, summary_dim=128, hidden=64, max_groups=40).to(dev)
    if getattr(args, "init_critics", ""):
        ck_c = torch.load(args.init_critics, map_location=dev, weights_only=False)
        if "v_rem" in ck_c:
            v_rem.load_state_dict(ck_c["v_rem"])
        if "coord" in ck_c:
            coord.load_state_dict(ck_c["coord"])

    opt_v = torch.optim.AdamW(v_rem.parameters(), lr=args.lr_critic, weight_decay=1e-3)
    opt_c = torch.optim.AdamW(coord.parameters(), lr=args.lr_critic, weight_decay=1e-3)
    opt_pi = torch.optim.AdamW([p for p in op_net.parameters() if p.requires_grad], lr=args.lr_actor, weight_decay=1e-4)

    buf = CompactFP16ReplayBuffer(capacity=args.buffer_cap, store_raw=True)
    use_compile = (torch.device(dev).type == "cuda") and (not bool(getattr(args, "no_compile", False)))
    sim_step = sim_battle.stepper(dev, compile=use_compile)

    B_sim = int(args.sim_batch)
    K_br = int(args.k_branches)
    assert B_sim % K_br == 0, f"sim_batch ({B_sim}) must be divisible by k_branches ({K_br})"
    snaps_per_pack = B_sim // K_br

    g_cfg = GumbelTopKConfig(
        k_branches=K_br,
        temp_low=args.temp_low,
        temp_high=args.temp_high,
        hot_weight=args.hot_weight,
        min_shift_m=args.min_shift_m,
        min_target_dist=args.min_target_dist,
        allow_swap_proposals=not getattr(args, "no_swap_proposals", False),
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = sorted({str(e["map"]) for e in train_pool if e.get("map")})
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
    history = []
    best_val: Dict[str, Any] = {"score": -1e9, "parcel_errors": 0, "max_head_kl": 0.0, "round": -1}
    best_op_state = {k: v.detach().clone() for k, v in op_net.state_dict().items()}
    budget_s = float(getattr(args, "budget_s", 0.0))
    val_reserve_s = 240.0 if (budget_s > 0.0 and int(getattr(args, "val_every", 0)) > 0) else 0.0
    stopped_by_budget = False

    def _extra_payload() -> Dict[str, Any]:
        ex: Dict[str, Any] = {
            "rel_mix": float(rel_mix),
            "widen_shooter_lord_targets": bool(widen_sh),
        }
        if rel_bb is not None:
            ex["rel_backbone"] = {k: v.detach().cpu() for k, v in rel_bb.state_dict().items()}
        return ex

    def _save_atomic_snapshot() -> Dict[str, Any]:
        atomic_torch_save(
            {
                "op_net": op_net.state_dict(),
                "v_rem": v_rem.state_dict(),
                "coord": coord.state_dict(),
                "args": vars(args),
                "best_val": best_val,
                "history": history,
                **_extra_payload(),
            },
            out_dir / "gumbel_crn_ckpt.pt",
        )
        summ = {
            "total_elapsed_s": round(time.time() - t0, 2),
            "sim_batch": B_sim,
            "preloaded_maps": preloaded_maps,
            "rounds_completed": len(history),
            "stopped_by_budget": stopped_by_budget,
            "best_val": best_val,
            "buffer_mem": buf.memory_bytes(),
            "history": history,
        }
        atomic_write_json(out_dir / "summary.json", summ)
        return summ

    for rd in range(int(args.rounds)):
        if budget_s > 0.0 and rd > 0 and (time.time() - t0) >= max(budget_s - val_reserve_s, 30.0):
            stopped_by_budget = True
            print(f"[budget stop] elapsed={time.time() - t0:.1f}s >= budget={budget_s:.1f}s (reserve={val_reserve_s:.0f}s)", flush=True)
            break

        rd_t0 = time.time()
        mname = maps[rd % len(maps)]
        spec = OP_T.build_stage4_batch(
            B_sim, 20, mname, P, dev, seed=args.seed + rd * 97,
            destroy_prob=-1.0, enemy_scripts_pool=opp_pool,
            strat_pool=train_pool, stage_split="train", pad_per_side=20,
        )
        roll = HS.HybridRollout(
            spec, op_net.eval(), tac_net, P, dev, greedy_op=True, greedy_tac=True,
            widen_shooter_lord_targets=widen_sh, rel_backbone=rel_bb, rel_mix=rel_mix,
        )
        trk = RV.CampaignTracker(roll)

        for _ in range(int(args.snap_sec)):
            roll.step_second(sim_step)
            trk.update(roll)

        live_snaps = [b for b in range(B_sim) if not bool(trk.frozen[b]) and bool(roll.groups.on[b].any())]
        n_target_snaps = min(int(args.snaps_per_round), len(live_snaps))
        chosen_snaps = live_snaps[:n_target_snaps]

        branch_groups = []
        tot_pe_rd = 0
        rd_uniq_rates = []
        for off in range(0, len(chosen_snaps), snaps_per_pack):
            pack_snaps = chosen_snaps[off : off + snaps_per_pack]
            pack_res = run_packed_crn_pack(
                roll, trk, op_net, v_rem, sim_step, pack_snaps,
                sim_batch_size=B_sim, k_branches=K_br, branch_h=int(args.branch_h),
                g_cfg=g_cfg, use_v_rem_bootstrap=bool(args.use_v_rem_bootstrap),
                check_parcels=True, seed_base=args.seed + rd * 10000 + off * 100,
            )
            tot_pe_rd += pack_res["parcel_errors"]
            rd_uniq_rates.extend(pack_res["unique_rates"])
            for bg in pack_res["branch_groups"]:
                pid = buf.add_parent(bg["raw_b"], bg["card_b"])
                K_b = bg["returns"].shape[0]
                for k_i in range(K_b):
                    buf.add_transition(
                        bg["enc1"]["summary"][0], bg["econ_b"],
                        float(bg["returns"][k_i].item()), float(bg["phi_b"].item()),
                        bool(bg["done_b"].item()), int(bg["sec"]),
                        policy_ver=rd, parent_id=pid,
                        act={h: bg["act_k"][h][k_i] for h in ONN.HEADS},
                    )
                branch_groups.append(bg)

        # Update V_rem from buffer
        v_stats = {}
        if buf.size >= 8:
            v_rem.train()
            for _ in range(int(args.critic_steps)):
                mb = buf.sample_v_rem_batch(min(64, buf.size), device=dev)
                opt_v.zero_grad(set_to_none=True)
                vl = v_rem.compute_loss(mb["summary"], mb["target_rem"], mb["econ"], done=mb["done"])
                vl["loss"].backward()
                torch.nn.utils.clip_grad_norm_(v_rem.parameters(), 1.0)
                opt_v.step()
            v_stats = {
                "loss": round(float(vl["loss"].item()), 4),
                "mae": round(float(vl["mae"].item()), 4),
                "oob_frac": round(float(vl["oob_frac"].item()), 6),
                "epistemic_mean": round(float(vl["epistemic_mean"].item()), 4),
            }

        # Update CoordinationHead via Centered CRN Difference Loss
        c_stats = {}
        if branch_groups:
            coord.train()
            for _ in range(int(args.critic_steps)):
                opt_c.zero_grad(set_to_none=True)
                losses_c = []
                for bg in branch_groups:
                    K_b = len(bg["outs"])
                    feats = [
                        build_branch_action_features(bg["ctx1"].groups, o_m["new"], o_m["task"], bg["ctx1"].axes)
                        for o_m in bg["outs"]
                    ]
                    af = torch.cat([f["act_feat"] for f in feats], dim=0)
                    pf = torch.cat([f["pair_feat"] for f in feats], dim=0)
                    om = torch.cat([f["on_mask"] for f in feats], dim=0)
                    ka = torch.cat([f["k_act"] for f in feats], dim=0)
                    sm = bg["enc1"]["summary"].expand(K_b, -1)
                    tk = bg["enc1"]["tokens"].expand(K_b, -1, -1)
                    q_p = coord(sm, tk, af, pf, om, ka)["q"].unsqueeze(0)
                    losses_c.append(centered_crn_loss(q_p, bg["returns"].unsqueeze(0), loss_type="huber"))
                loss_c = torch.stack(losses_c).mean()
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(coord.parameters(), 1.0)
                opt_c.step()
            c_stats = {"crn_loss": round(float(loss_c.item()), 5)}

        # Update OperativeNet via Listwise AWR + per-head KL <= 0.01
        pi_stats = {}
        if branch_groups:
            pi_stats = listwise_awr_update(
                op_net, ref_net, opt_pi, branch_groups,
                tau_awr=args.tau_awr, beta_kl=args.beta_kl,
                kl_cap_per_head=args.kl_cap, epochs=args.awr_epochs,
                ref_rel_backbone=ref_rel_bb, ref_rel_mix=ref_rel_mix,
            )

        rd_info = {
            "round": rd,
            "map": mname,
            "sim_batch": B_sim,
            "n_groups": len(branch_groups),
            "unique_branch_rate": round(float(np.mean(rd_uniq_rates)), 4) if rd_uniq_rates else 0.0,
            "fork_parcel_errors": int(tot_pe_rd),
            "buf_size": buf.size,
            "buf_mb": buf.memory_bytes()["total_mb"],
            "v_rem": v_stats,
            "coord": c_stats,
            "policy": {k: v for k, v in pi_stats.items() if k != "last_step"},
            "elapsed_s": round(time.time() - rd_t0, 2),
        }

        # Periodic validation gate at EXACT same B=sim_batch (reuses compiled sim_step -> 0 recompiles!)
        val_every = int(getattr(args, "val_every", 0))
        if val_every > 0 and ((rd + 1) % val_every == 0 or (rd + 1) == int(args.rounds)):
            ev = eval_val_fixed_batch(
                op_net, tac_net, P, val_pool, dev, sim_step,
                sim_batch_size=B_sim, horizon_s=int(getattr(args, "val_horizon_s", 900)),
                opponents=opp_pool, seed=88000,
                rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
            )
            sc_v = float(ev["score"])
            pe_v = int(ev["parcel_errors"])
            mkl_v = float(pi_stats.get("final_max_head_kl", 0.0))
            ev["max_head_kl"] = round(mkl_v, 5)
            rd_info["val"] = ev
            val_ok = bool(ev.get("ok", True)) and int(ev.get("n_battles", 0)) > 0
            if val_ok and pe_v == 0 and mkl_v <= float(args.kl_cap) + 1e-6 and sc_v > best_val["score"]:
                best_val = {"score": round(sc_v, 4), "parcel_errors": pe_v, "max_head_kl": round(mkl_v, 5), "round": rd}
                best_op_state = {k: v.detach().clone() for k, v in op_net.state_dict().items()}
                atomic_torch_save(
                    {"op_net": best_op_state, "v_rem": v_rem.state_dict(), "coord": coord.state_dict(), "val": best_val, **_extra_payload()},
                    out_dir / "best_val_ckpt.pt",
                )
            elif val_ok and (pe_v > 0 or (best_val["round"] >= 0 and sc_v < best_val["score"] - 0.025)):
                op_net.load_state_dict(best_op_state)
                for pg in opt_pi.param_groups:
                    pg["lr"] *= 0.5
                rd_info["val"]["rolled_back"] = True

        history.append(rd_info)
        print(f"[round {rd}] {json.dumps(rd_info)}", flush=True)
        _save_atomic_snapshot()

    # If stopped by budget before a final val gate ran, run one final fixed-B val check if time allows
    if int(getattr(args, "val_every", 0)) > 0 and best_val["round"] < 0 and history:
        ev = eval_val_fixed_batch(
            op_net, tac_net, P, val_pool, dev, sim_step,
            sim_batch_size=B_sim, horizon_s=int(getattr(args, "val_horizon_s", 900)),
            opponents=opp_pool, seed=88000,
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
        )
        mkl_v = float((history[-1].get("policy") or {}).get("final_max_head_kl", 0.0))
        if bool(ev.get("ok", True)) and int(ev.get("n_battles", 0)) > 0 and ev["parcel_errors"] == 0 and mkl_v <= float(args.kl_cap) + 1e-6:
            best_val = {"score": ev["score"], "parcel_errors": ev["parcel_errors"], "max_head_kl": round(mkl_v, 5), "round": history[-1]["round"]}
            atomic_torch_save(
                {"op_net": op_net.state_dict(), "v_rem": v_rem.state_dict(), "coord": coord.state_dict(), "val": best_val, **_extra_payload()},
                out_dir / "best_val_ckpt.pt",
            )

    return _save_atomic_snapshot()


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("Group B Gumbel-CRN + V_rem HL-Gauss + Listwise AWR")
    ap.add_argument("--init", default="weights/operative/hybrid_v14_ppo/final.pt")
    ap.add_argument("--ref", default="")
    ap.add_argument("--tactic", default="weights/tactic/s4_rl_p13/final.pt")
    ap.add_argument("--init-critics", default="")
    ap.add_argument("--strat-pool", default="tmp/stage3_scenarios/strat_pool_s3a_1x_ppo.json")
    ap.add_argument("--ood-pool", default="tmp/stage3_scenarios/strat_pool_s3a_1x_ood.json")
    ap.add_argument("--out-dir", default="tmp/group_b/run_gumbel_crn")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--sim-batch", type=int, default=64, help="Unified fixed sim batch size (must be multiple of k-branches)")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--snaps-per-round", type=int, default=16)
    ap.add_argument("--snap-sec", type=int, default=60)
    ap.add_argument("--branch-h", type=int, default=90)
    ap.add_argument("--k-branches", type=int, default=8)
    ap.add_argument("--no-swap-proposals", action="store_true")
    ap.add_argument("--temp-low", type=float, default=2.5)
    ap.add_argument("--temp-high", type=float, default=12.0)
    ap.add_argument("--hot-weight", type=float, default=0.50)
    ap.add_argument("--min-shift-m", type=float, default=64.0)
    ap.add_argument("--min-target-dist", type=float, default=0.50)
    ap.add_argument("--use-v-rem-bootstrap", action="store_true")
    ap.add_argument("--critic-steps", type=int, default=20)
    ap.add_argument("--awr-epochs", type=int, default=4)
    ap.add_argument("--tau-awr", type=float, default=0.20)
    ap.add_argument("--beta-kl", type=float, default=1.5)
    ap.add_argument("--kl-cap", type=float, default=0.01)
    ap.add_argument("--lr-actor", type=float, default=4e-5)
    ap.add_argument("--lr-critic", type=float, default=3e-4)
    ap.add_argument("--buffer-cap", type=int, default=40_000)
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--val-horizon-s", type=int, default=900)
    ap.add_argument("--budget-s", type=float, default=0.0, help="Soft wall-clock budget in seconds (0 = unlimited)")
    ap.add_argument("--opponents", default="ai_train,human_train,nearest,flank_hunter")
    ap.add_argument("--seed", type=int, default=20261214)
    return ap


if __name__ == "__main__":
    run_staged_training(build_argparser().parse_args())
