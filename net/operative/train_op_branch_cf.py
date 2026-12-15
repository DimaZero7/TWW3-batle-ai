"""Counterfactual Branching Discovery Lab ("Лаборатория веток" / VinePPO-CRN) for OperativeNet.

Astra-audited, zero-crutches macro-maneuver discovery on top of `HybridRollout`:
  1. Collects diverse mid-battle turning-point snapshots (`B=64`, `snap_secs=(45, 90, 135, 180)`)
     STRICTLY inside the normal tick (never double-calling `seer.raw()`, preserving exact `prev`!).
  2. Picks 8 live battles per phase and 1 active group `g_sel` (balanced melee / shooter) whose
     full plan cost stays within `HR.HYBRID_MAX_CHANGES` without displacing any other group!
  3. Clones `8 snapshots x K=8 branches = B=64` (cached Triton `B=64`!) with IDENTICAL `BATTLE_ID`:
       - Branch 0: greedy control (`hybrid_v7`).
       - Branches 1..7: 100% legal counterfactual macro-maneuvers ONLY on group `g_sel`
         (using exact `cell_m=64`, live `sep_ok`, full multi-group isolation & open-support check
         via `collect_group_steps=True` — any branch touching another group or closed cell is rejected!).
       - Optional symmetric commitment window (`hold_ticks=1` -> 30s total): holds ONLY `g_sel`
         in `GR.KEEP` via `force_keep` inside `choose()` on BOTH control & branches (100% fair!)
         so all attribution `R_k - R_0` comes strictly from the fork decision at `sec_fork`!
  4. Deduplicates by full post-execution parcel `(on, task, moved, line, verb, seed, cx, cz, heading)`,
     rolls forward `+rollout_s` (270s or battle end), and scores frozen short-term (`+75s` trade)
     + long-term (trade + win/loss + stall parity + frozen lord survival - per-battle live shooter overlap).
  5. Reinforces ONLY unique executed discoveries beating Control #0 by `> margin` via
     strictly `(g_sel, changed_head)`-isolated Filtered AWR/MPO (using `group_steps`) +
     exact `ONN.exact_kl_to_ref` anchor to `hybrid_v7` + `OP_T.save_hybrid_ckpt` (preserving critic!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from net.common import branch_rollout as BR
from net.common import hybrid_snapshot as HS
from net.operative import cfg as ocfg
from net.operative import ckpt as OC
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.operative import step as SP
from net.operative import target as TG
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import ckpt as TK
from net.tactic import decide as DC
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from sim import battle as sim_battle
from sim import state as S


def _smooth_nll(neg_lp: torch.Tensor, knee: float = 6.0) -> torch.Tensor:
    return torch.where(neg_lp <= knee, neg_lp, knee + 2.0 * torch.log1p(((neg_lp - knee) / 2.0).clamp(min=0.0)))


def _soft_cell_3x3_nll(
    lg: torch.Tensor,
    chosen_cell: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma: float = 0.85,
    knee: float = 6.0,
) -> Optional[torch.Tensor]:
    """Legal-masked 3x3 Gaussian spatial cross-entropy on the Operative 32x32 `where` grid.
    Teaches a smooth spatial zone (~192m patch) instead of overfitting a single 1/1024 pixel."""
    if not bool(valid_mask.any()):
        return None
    dev = lg.device
    B, N_cells = lg.shape
    C = int(round(math.sqrt(N_cells)))
    assert C * C == N_cells, f"Expected square cell grid, got {N_cells}"
    ar = torch.arange(N_cells, device=dev)
    rr = torch.div(ar, C, rounding_mode="floor")[None, :]  # [1, C*C]
    cc = (ar % C)[None, :]
    r0 = torch.div(chosen_cell, C, rounding_mode="floor")[:, None]  # [B, 1]
    c0 = (chosen_cell % C)[:, None]
    dr = rr - r0
    dc = cc - c0
    in_3x3 = (dr.abs() <= 1) & (dc.abs() <= 1)
    open_m = (lg > (ONN.NEG * 0.5)) & in_3x3
    sg = max(float(sigma), 1e-3)
    d2 = (dr.float() ** 2 + dc.float() ** 2)
    q = torch.exp(-d2 / (2.0 * sg * sg)) * open_m.float()
    q_sum = q.sum(dim=-1, keepdim=True)
    ok_b = valid_mask & (q_sum[:, 0] > 0.0)
    if not bool(ok_b.any()):
        return None
    q = q / q_sum.clamp(min=1e-12)
    lsm = F.log_softmax(lg.float(), dim=-1)
    safe_lsm = torch.where(open_m, lsm, torch.zeros_like(lsm))
    ce = -(q * safe_lsm).sum(dim=-1)
    m = ok_b.float()
    return (_smooth_nll(ce, knee=knee) * m).sum() / m.sum().clamp(min=1.0)


def _freeze_op_card_backbone(op_net: ONN.OperativeNet) -> None:
    """Match `hybrid_v7` trainable parameter set: freeze card analysis/squeeze, train encoder+heads."""
    for p in op_net.parameters():
        p.requires_grad_(True)
    for attr in ("analysis", "squeeze"):
        mod = getattr(op_net.enc, attr, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(False)


def _group_role_bucket(groups: GR.Groups, card: torch.Tensor, b: int, g: int) -> str:
    mem = groups.member[b] == g
    if not bool(mem.any()):
        return "empty"
    is_sh = SG.is_missile_infantry(card[b])
    is_lord = card[b, :, OP_T.TS.LORD_CARD] > 0.5
    n_tot = int(mem.sum().item())
    n_sh = int((mem & is_sh).sum().item())
    n_l = int((mem & is_lord).sum().item())
    if n_l == n_tot:
        return "lord"
    if n_sh >= 0.5 * n_tot:
        return "shooter"
    return "melee"


def _plan_cost(act_keep_b: torch.Tensor, on_b: torch.Tensor) -> int:
    cost = 0
    for g in range(int(on_b.shape[0])):
        if not bool(on_b[g].item()):
            continue
        kv = int(act_keep_b[g].item())
        if kv == GR.MOVE:
            cost += 1
        elif kv == GR.REFORM:
            cost += 2
    return cost


def _is_first_tick_groups(on_b: torch.Tensor, age_b: torch.Tensor) -> bool:
    """Matches `net/operative/net.py:317` `first_b`: on t=0 (all active groups age <= 0.5), max_changes is lifted."""
    return (not bool(on_b.any().item())) or (not bool((on_b & (age_b > 0.5)).any().item()))


def _can_replace_with_move_without_displacement(
    act_keep_b: torch.Tensor,
    on_b: torch.Tensor,
    g_sel: int,
    max_changes: int,
    age_b: Optional[torch.Tensor] = None,
) -> bool:
    """True iff setting `g_sel` to MOVE keeps TOTAL plan cost <= max_changes (or t=0 `first_b` lifts the cap)."""
    if age_b is not None and _is_first_tick_groups(on_b, age_b):
        return True
    cur_k = int(act_keep_b[g_sel].item())
    cur_cost = _plan_cost(act_keep_b, on_b)
    if cur_k == GR.MOVE:
        return cur_cost <= int(max_changes)
    if cur_k == GR.REFORM:
        return (cur_cost - 1) <= int(max_changes)
    return (cur_cost + 1) <= int(max_changes)


def _find_budget_swap_victim(
    act_keep_b: torch.Tensor,
    on_b: torch.Tensor,
    groups: GR.Groups,
    card_b: Optional[torch.Tensor],
    b_idx: int,
    g_sel: int,
    g_ord: Sequence[int],
    max_changes: int,
    age_b: Optional[torch.Tensor] = None,
) -> int:
    """When `g_sel` is KEEP and total budget == max_changes, pick one MOVE group `g_vic` to demote to KEEP so
    `g_sel` can legally try MOVE with ZERO cascading displacement! Returns `-1` if no swap is needed or legal."""
    if _can_replace_with_move_without_displacement(act_keep_b, on_b, g_sel, max_changes, age_b=age_b):
        return -1
    if int(act_keep_b[g_sel].item()) != GR.KEEP:
        return -1
    cur_cost = _plan_cost(act_keep_b, on_b)
    if cur_cost > int(max_changes):
        return -1

    ord_l = [int(x) for x in g_ord]
    pos_sel = ord_l.index(int(g_sel)) if int(g_sel) in ord_l else len(ord_l)
    cost_before = 0
    for g in ord_l[:pos_sel]:
        if not bool(on_b[g].item()):
            continue
        kv = int(act_keep_b[g].item())
        cost_before += 1 if kv == GR.MOVE else (2 if kv == GR.REFORM else 0)

    # If budget is already exhausted BEFORE `g_sel`, we MUST free a slot BEFORE `g_sel`;
    # otherwise we free a slot AFTER `g_sel` so later groups keep exact budget legality.
    search_slice = list(reversed(ord_l[:pos_sel])) if cost_before >= int(max_changes) else list(reversed(ord_l[pos_sel + 1:]))
    move_cands = [g for g in search_slice if g != g_sel and bool(on_b[g].item()) and int(act_keep_b[g].item()) == GR.MOVE]
    if not move_cands:
        return -1
    if card_b is not None:
        sel_bkt = _group_role_bucket(groups, card_b, b_idx, g_sel)
        if sel_bkt in ("shooter", "lord"):
            melee_cands = [g for g in move_cands if _group_role_bucket(groups, card_b, b_idx, g) == "melee"]
            if melee_cands:
                return int(melee_cands[0])
    return int(move_cands[0])


def _pick_legal_cell_near(
    axes_1,
    cx_grid: torch.Tensor,
    cz_grid: torch.Tensor,
    fok_1: torch.Tensor,
    cur_cx: float,
    cur_cz: float,
    ds_cells: float,
    df_cells: float,
    cell_m: float,
) -> int:
    """Find the nearest open legal cell (`fok_1 == True`) using exact network grid spacing `cell_m=64m`."""
    c_dev = cx_grid.device
    s0, f0 = axes_1.local(
        torch.tensor([cur_cx], device=c_dev),
        torch.tensor([cur_cz], device=c_dev),
    )
    ts = float(s0[0].item()) + float(ds_cells) * float(cell_m)
    tf = float(f0[0].item()) + float(df_cells) * float(cell_m)
    tx, tz = axes_1.world(torch.tensor([ts], device=c_dev), torch.tensor([tf], device=c_dev))
    d2 = (cx_grid[0] - tx[0]) ** 2 + (cz_grid[0] - tz[0]) ** 2
    d2 = torch.where(fok_1[0], d2, torch.full_like(d2, 1e18))
    return int(d2.argmin().item())


def _build_op_branch_action(
    branch_k: int,
    g_sel: int,
    bucket: str,
    inp_1: Dict[str, Any],
    ctx_1: ONN.Ctx,
    o0_1: Dict[str, Any],
    op_net: ONN.OperativeNet,
    g_ord: List[int],
    rng_seed: int,
    card_1: Optional[torch.Tensor] = None,
) -> Optional[Tuple[Dict[str, torch.Tensor], str, int]]:
    """Construct a 100% legal counterfactual `act` dict for 1-battle `(inp_1, ctx_1)` altering `g_sel`
    (plus an optional single `swap_g` demoted MOVE->KEEP when budget is full)."""
    act = {k: v.clone() for k, v in o0_1["act"].items()}
    if branch_k == 0:
        return act, "ctrl_greedy", -1

    dev = ctx_1.raw.device
    c = ocfg()
    cell_m = float(c["cell_m"])
    sep = float(c["zone_sep_m"])
    old = ctx_1.groups
    K = int(ctx_1.slot.shape[1])
    idx0 = torch.zeros(1, dtype=torch.long, device=dev)

    cur_keep = int(o0_1["act"]["keep"][0, g_sel].item())
    # Never replace REFORM on g_sel with KEEP/MOVE if other free units depended on comp; skip REFORMed g_sel cleanly
    if cur_keep == GR.REFORM:
        return None

    cur_verb = int(old.verb[0, g_sel].item())
    cur_cx = float(old.cx[0, g_sel].item())
    cur_cz = float(old.cz[0, g_sel].item())
    cx_grid, cz_grid = ctx_1.cells()

    # Branch 1: KEEP (if control moved) vs advance +2.0 cells forward (if control kept)
    if branch_k == 1 and cur_keep == GR.MOVE:
        act["keep"][0, g_sel] = GR.KEEP
        return act, "force_keep", -1

    # For any MOVE branch: check direct budget fit (incl. t=0 `first_b`), or use clean 1-for-1 budget-swap!
    swap_g = -1
    if not _can_replace_with_move_without_displacement(
        o0_1["act"]["keep"][0], old.on[0], g_sel, HR.HYBRID_MAX_CHANGES, age_b=old.age[0],
    ):
        swap_g = _find_budget_swap_victim(
            o0_1["act"]["keep"][0], old.on[0], old, card_1, 0, g_sel, g_ord, HR.HYBRID_MAX_CHANGES, age_b=old.age[0],
        )
        if swap_g < 0:
            return None
        act["keep"][0, swap_g] = GR.KEEP

    # Live `placed` mask matching `net.py:407` placement order `range(G)`: kept groups + placed `g < g_sel`!
    new0 = o0_1["new"]
    placed_other = (old.on & (act["keep"] == GR.KEEP)).clone()
    for g_prev in range(g_sel):
        if g_prev != swap_g and bool(o0_1["task"][0, g_prev].item()) and bool(new0.on[0, g_prev].item()):
            placed_other[0, g_prev] = True
    placed_other[0, g_sel] = False
    if swap_g >= 0:
        # `swap_g` is checked separately against its `old` coordinates below (avoiding double-counting moved `new0`!)
        placed_other[0, swap_g] = False
    # Also avoid stacking onto later groups if they are moving in o0
    later_other = new0.on.clone()
    later_other[0, g_sel] = False
    if swap_g >= 0:
        later_other[0, swap_g] = False

    mem_rows = (ctx_1.row_group[0] == g_sel) & ctx_1.own[0]
    w_m = mem_rows.float()
    nw = w_m.sum().clamp(min=1.0)
    gx = (ctx_1.J[0, :, TR.I["x"]] * w_m).sum().view(1) / nw
    gz = (ctx_1.J[0, :, TR.I["z"]] * w_m).sum().view(1) / nw
    n_al = mem_rows.sum().clamp(min=1).view(1)
    line_b = old.line[0, g_sel].view(1)
    near_m = SP.near(n_al, line_b)

    en_rows = ctx_1.enemy[0].nonzero(as_tuple=False)[:, 0].tolist()
    cur_seed_slot = int(old.seed[0, g_sel].item())
    cur_tt = K
    if cur_seed_slot >= 0:
        for ki in en_rows:
            if int(ctx_1.slot[0, ki].item()) == cur_seed_slot:
                cur_tt = ki
                break

    v_des = DC.VERBS.index("destroy")
    v_hold = DC.VERBS.index("hold")
    verb_pick = cur_verb
    tt_pick = cur_tt
    ds_c, df_c = 0.0, 0.0
    tag = f"b{branch_k}"
    rng = random.Random(rng_seed)

    if branch_k == 1:
        ds_c, df_c = 0.0, 2.0
        verb_pick = v_des if bucket == "melee" else cur_verb
        tag = "push_fwd"
        # Echelon-support exploration proposal for lagging shooters/lord (100% observable, pure CF proposal):
        # if own standing melee infantry median is >70m ahead, propose advancing to ~45m behind the infantry line!
        if bucket in ("shooter", "lord") and card_1 is not None:
            I = TR.I
            sh_cm = SG.is_missile_infantry(card_1[0])
            lord_cm = (card_1[0, :, OP_T.TS.LORD_CARD] > 0.5)
            own_rows_l = ctx_1.own[0].nonzero(as_tuple=False)[:, 0].tolist()
            inf_f_vals = []
            for oi in own_rows_l:
                oslot = int(ctx_1.slot[0, oi].item())
                if oslot < 0 or bool(sh_cm[oslot].item()) or bool(lord_cm[oslot].item()):
                    continue
                if float(ctx_1.J[0, oi, I["alive"]].item()) <= 0.0 or float(ctx_1.J[0, oi, I["r"]].item()) > 0.0 or float(ctx_1.J[0, oi, I["s"]].item()) > 0.0:
                    continue
                _, fi = ctx_1.axes.local(
                    torch.tensor([float(ctx_1.J[0, oi, I["x"]].item())], device=dev),
                    torch.tensor([float(ctx_1.J[0, oi, I["z"]].item())], device=dev),
                )
                inf_f_vals.append(float(fi[0].item()))
            if inf_f_vals:
                _, f_cur_t = ctx_1.axes.local(torch.tensor([cur_cx], device=dev), torch.tensor([cur_cz], device=dev))
                gap_f = float(np.median(inf_f_vals)) - float(f_cur_t[0].item())
                if gap_f > 70.0:
                    df_c = max(1.5, min(4.5, (gap_f - 45.0) / cell_m))
                    tag = "echelon_support"
    elif branch_k == 2:
        ds_c, df_c = -2.5, 1.5
        verb_pick = v_des if bucket == "melee" else v_hold
        tag = "flank_left"
    elif branch_k == 3:
        ds_c, df_c = 2.5, 1.5
        verb_pick = v_des if bucket == "melee" else v_hold
        tag = "flank_right"
    elif branch_k == 4:
        ds_c, df_c = 0.0, -2.0
        verb_pick = v_hold
        tag = "pull_back"
    elif branch_k == 5:
        # Pure decoupled verb flip (Astra P1): if greedy already does MOVE, flip ONLY its verb and return directly!
        if int(o0_1["act"]["keep"][0, g_sel].item()) == GR.MOVE:
            g_v = int(o0_1["act"]["verb"][0, g_sel].item())
            nv = v_hold if g_v == v_des else v_des
            act["verb"][0, g_sel] = int(nv)
            return act, ("verb_to_des_pure" if nv == v_des else "verb_to_hold_pure"), -1
        verb_pick = v_hold if cur_verb == v_des else v_des
        ds_c, df_c = 0.0, 0.0
        tag = "verb_to_des_inplace" if verb_pick == v_des else "verb_to_hold_inplace"
    elif branch_k == 6:
        # Battle-aware legal macro-branch 6 (100% observable, exploration proposal only):
        # - melee: screen_shooters (intercept closest enemy threatening a standing own shooter!)
        # - shooter: reposition_safe (pull zone 2.0 cells away from closest closing enemy melee!)
        handled_b6 = False
        if card_1 is not None and en_rows:
            I = TR.I
            own_rows_list = ctx_1.own[0].nonzero(as_tuple=False)[:, 0].tolist()
            sh_card_m = SG.is_missile_infantry(card_1[0])
            if bucket == "melee":
                best_pair = None
                best_d = 160.0
                for oi in own_rows_list:
                    oslot = int(ctx_1.slot[0, oi].item())
                    if oslot < 0 or not bool(sh_card_m[oslot].item()):
                        continue
                    if float(ctx_1.J[0, oi, I["alive"]].item()) <= 0.0 or float(ctx_1.J[0, oi, I["r"]].item()) > 0.0 or float(ctx_1.J[0, oi, I["s"]].item()) > 0.0:
                        continue
                    sx = float(ctx_1.J[0, oi, I["x"]].item())
                    sz = float(ctx_1.J[0, oi, I["z"]].item())
                    for ki in en_rows:
                        if float(ctx_1.J[0, ki, I["alive"]].item()) <= 0.0 or float(ctx_1.J[0, ki, I["r"]].item()) > 0.0 or float(ctx_1.J[0, ki, I["s"]].item()) > 0.0:
                            continue
                        ex = float(ctx_1.J[0, ki, I["x"]].item())
                        ez = float(ctx_1.J[0, ki, I["z"]].item())
                        d_se = math.hypot(ex - sx, ez - sz)
                        if d_se < best_d:
                            best_d = d_se
                            best_pair = (sx, sz, ex, ez, ki)
                if best_pair is not None:
                    sx, sz, ex, ez, ki_thr = best_pair
                    ix_w = 0.35 * sx + 0.65 * ex
                    iz_w = 0.35 * sz + 0.65 * ez
                    s_cur, f_cur = ctx_1.axes.local(torch.tensor([cur_cx], device=dev), torch.tensor([cur_cz], device=dev))
                    s_int, f_int = ctx_1.axes.local(torch.tensor([ix_w], device=dev), torch.tensor([iz_w], device=dev))
                    ds_c = max(-4.0, min(4.0, float((s_int[0] - s_cur[0]).item()) / cell_m))
                    df_c = max(-4.0, min(4.0, float((f_int[0] - f_cur[0]).item()) / cell_m))
                    tt_pick = ki_thr
                    verb_pick = v_des if best_d <= 95.0 else v_hold
                    tag = "screen_shooters"
                    handled_b6 = True
            else:
                # Shooter group: pull 2.0 cells away from closest standing enemy melee threat
                gx_f, gz_f = float(gx[0].item()), float(gz[0].item())
                near_e = None
                near_d = 1e9
                for ki in en_rows:
                    eslot = int(ctx_1.slot[0, ki].item())
                    if eslot < 0 or float(ctx_1.J[0, ki, I["alive"]].item()) <= 0.0 or float(ctx_1.J[0, ki, I["r"]].item()) > 0.0 or float(ctx_1.J[0, ki, I["s"]].item()) > 0.0:
                        continue
                    if bool(sh_card_m[eslot].item()):
                        continue
                    ex = float(ctx_1.J[0, ki, I["x"]].item())
                    ez = float(ctx_1.J[0, ki, I["z"]].item())
                    de = math.hypot(ex - gx_f, ez - gz_f)
                    if de < near_d:
                        near_d = de
                        near_e = (ex, ez)
                if near_e is not None:
                    ex, ez = near_e
                    s_g, f_g = ctx_1.axes.local(torch.tensor([gx_f], device=dev), torch.tensor([gz_f], device=dev))
                    s_e, f_e = ctx_1.axes.local(torch.tensor([ex], device=dev), torch.tensor([ez], device=dev))
                    ds_m = float((s_g[0] - s_e[0]).item())
                    df_m = float((f_g[0] - f_e[0]).item())
                    nrm = max(math.hypot(ds_m, df_m), 1e-3)
                    ds_c = 2.0 * (ds_m / nrm)
                    df_c = 2.0 * (df_m / nrm)
                    verb_pick = v_hold
                    tag = "reposition_safe"
                    handled_b6 = True
        if not handled_b6:
            alt_en = [ki for ki in en_rows if ki != cur_tt]
            if alt_en:
                tt_pick = rng.choice(alt_en)
                ex_t = float(ctx_1.J[0, tt_pick, TR.I["x"]].item())
                ez_t = float(ctx_1.J[0, tt_pick, TR.I["z"]].item())
                s_cur, f_cur = ctx_1.axes.local(torch.tensor([cur_cx], device=dev), torch.tensor([cur_cz], device=dev))
                s_tgt, f_tgt = ctx_1.axes.local(torch.tensor([ex_t], device=dev), torch.tensor([ez_t], device=dev))
                ds_m = float((s_tgt[0] - s_cur[0]).item())
                df_m = float((f_tgt[0] - f_cur[0]).item())
                nrm = max(math.hypot(ds_m, df_m), 1e-3)
                ds_c = 2.0 * (ds_m / nrm)
                df_c = 2.0 * (df_m / nrm)
                tag = "switch_cluster"
            else:
                ds_c, df_c = 0.0, 2.0
                tag = "shift_alt"
    else:
        # Battle-aware legal macro-branch 7:
        # - melee: switch_cluster (redirect toward distant/unengaged enemy cluster)
        # - shooter: flank_fire (shift laterally away from own army center crowd to open flank firing line!)
        if bucket == "shooter":
            own_rows_list = ctx_1.own[0].nonzero(as_tuple=False)[:, 0].tolist()
            oxs = [float(ctx_1.J[0, oi, TR.I["x"]].item()) for oi in own_rows_list if float(ctx_1.J[0, oi, TR.I["alive"]].item()) > 0.0]
            ozs = [float(ctx_1.J[0, oi, TR.I["z"]].item()) for oi in own_rows_list if float(ctx_1.J[0, oi, TR.I["alive"]].item()) > 0.0]
            if oxs:
                s_own, _ = ctx_1.axes.local(
                    torch.tensor([float(np.mean(oxs))], device=dev),
                    torch.tensor([float(np.mean(ozs))], device=dev),
                )
                s_cur, _ = ctx_1.axes.local(torch.tensor([cur_cx], device=dev), torch.tensor([cur_cz], device=dev))
                side_dir = 1.0 if float((s_cur[0] - s_own[0]).item()) >= 0.0 else -1.0
            else:
                side_dir = rng.choice([-1.0, 1.0])
            ds_c = side_dir * 2.5
            df_c = 0.5
            verb_pick = v_hold
            tag = "flank_fire"
        else:
            alt_en = [ki for ki in en_rows if ki != cur_tt]
            if alt_en:
                if cur_tt < K:
                    tx0 = float(ctx_1.J[0, cur_tt, TR.I["x"]].item())
                    tz0 = float(ctx_1.J[0, cur_tt, TR.I["z"]].item())
                    alt_en.sort(key=lambda ki: (float(ctx_1.J[0, ki, TR.I["x"]].item()) - tx0) ** 2 +
                                               (float(ctx_1.J[0, ki, TR.I["z"]].item()) - tz0) ** 2, reverse=True)
                    tt_pick = alt_en[rng.randrange(min(3, len(alt_en)))]
                else:
                    tt_pick = rng.choice(alt_en)
                ex_t = float(ctx_1.J[0, tt_pick, TR.I["x"]].item())
                ez_t = float(ctx_1.J[0, tt_pick, TR.I["z"]].item())
                s_cur, f_cur = ctx_1.axes.local(torch.tensor([cur_cx], device=dev), torch.tensor([cur_cz], device=dev))
                s_tgt, f_tgt = ctx_1.axes.local(torch.tensor([ex_t], device=dev), torch.tensor([ez_t], device=dev))
                ds_m = float((s_tgt[0] - s_cur[0]).item())
                df_m = float((f_tgt[0] - f_cur[0]).item())
                nrm = max(math.hypot(ds_m, df_m), 1e-3)
                ds_c = 2.0 * (ds_m / nrm)
                df_c = 2.0 * (df_m / nrm)
                verb_pick = v_des
                tag = "switch_cluster"
            else:
                ds_c = rng.choice([-2.5, 2.5])
                df_c = 1.0
                verb_pick = v_des
                tag = "diag_explore"

    act["keep"][0, g_sel] = GR.MOVE
    act["form"][0, g_sel] = int(ONN.LINE if bool(old.line[0, g_sel].item()) else ONN.SQUARE)
    act["target"][0, g_sel] = int(tt_pick)
    seed_t = (
        ctx_1.slot[0, tt_pick].view(1) if tt_pick < K
        else torch.tensor([-1], dtype=torch.long, device=dev)
    )
    tgt_m = TG.grow(ctx_1.raw, idx0, seed_t, ctx_1.cand, gx, gz, near_m)
    base_h = TG.base_heading(ctx_1.raw, idx0, tgt_m, gx, gz, ctx_1.axes.heading)
    ok_turn = TG.turn_ok(ctx_1.raw, idx0, tgt_m, base_h, near_m, gx, gz)
    if not bool(ok_turn[0, 0].item()):
        only = torch.zeros_like(tgt_m)
        if int(seed_t[0].item()) >= 0:
            only[0, int(seed_t[0].item())] = True
        tgt_m = only
        base_h = TG.base_heading(ctx_1.raw, idx0, tgt_m, gx, gz, ctx_1.axes.heading)
        ok_turn = TG.turn_ok(ctx_1.raw, idx0, tgt_m, base_h, near_m, gx, gz)
    if bool(ok_turn[0, 0].item()):
        tr_pick = 0
    else:
        open_tr = ok_turn[0].nonzero(as_tuple=False)[:, 0].tolist()
        tr_pick = open_tr[0] if open_tr else 0
    act["turn"][0, g_sel] = int(tr_pick)

    fok_live = ONN.sep_ok(cx_grid, cz_grid, new0, tgt_m, placed_other, sep)
    if swap_g >= 0:
        swap_m = torch.zeros_like(placed_other)
        swap_m[0, swap_g] = True
        fok_live = fok_live & ONN.sep_ok(cx_grid, cz_grid, old, tgt_m, swap_m, sep)
    fok_both = fok_live & ONN.sep_ok(cx_grid, cz_grid, new0, tgt_m, later_other, sep)
    fok_use = fok_both if bool(fok_both.any()) else fok_live
    cell_pick = _pick_legal_cell_near(ctx_1.axes, cx_grid, cz_grid, fok_use, cur_cx, cur_cz, ds_c, df_c, cell_m)
    act["cell"][0, g_sel] = int(cell_pick)
    act["verb"][0, g_sel] = int(verb_pick)
    act["pace"][0, g_sel] = int(old.pace[0, g_sel].item())
    if swap_g >= 0:
        tag = f"{tag}+swap"
    return act, tag, swap_g


def _group_full_exec_sig(o_exec: Dict[str, Any], b: int, g_sel: int) -> Tuple[Any, ...]:
    """Full post-execution parcel signature including `task/moved/line/verb/seed/cx/cz/heading`."""
    ng = o_exec["new"]
    tgt_slots = tuple(ng.target[b, g_sel].nonzero(as_tuple=False)[:, 0].tolist())
    return (
        int(bool(ng.on[b, g_sel].item())),
        int(bool(o_exec["task"][b, g_sel].item())),
        int(bool(o_exec["moved"][b, g_sel].item())),
        int(bool(ng.line[b, g_sel].item())),
        int(ng.verb[b, g_sel].item()),
        int(ng.seed[b, g_sel].item()),
        round(float(ng.cx[b, g_sel].item()), 1),
        round(float(ng.cz[b, g_sel].item()), 1),
        round(float(ng.heading[b, g_sel].item()), 1),
        tgt_slots,
    )


def _other_groups_identical(o_exec: Dict[str, Any], b_k: int, b_0: int, g_sel: int, swap_g: int = -1) -> bool:
    """Verify ZERO side-effects on any group `g not in (g_sel, swap_g)`; if `swap_g >= 0`, verify `swap_g` kept."""
    ng = o_exec["new"]
    G = int(ng.G)
    # Check unit-to-group membership identical
    if not torch.equal(ng.member[b_k], ng.member[b_0]):
        return False
    for g in range(G):
        if g == g_sel:
            continue
        if g == swap_g:
            if bool(o_exec["task"][b_k, g].item()):
                return False
            continue
        if bool(o_exec["task"][b_k, g].item()) != bool(o_exec["task"][b_0, g].item()):
            return False
        if bool(ng.on[b_k, g].item()) != bool(ng.on[b_0, g].item()):
            return False
        if int(ng.verb[b_k, g].item()) != int(ng.verb[b_0, g].item()):
            return False
        if bool(ng.line[b_k, g].item()) != bool(ng.line[b_0, g].item()):
            return False
        if abs(float(ng.cx[b_k, g].item()) - float(ng.cx[b_0, g].item())) > 1e-3:
            return False
        if abs(float(ng.cz[b_k, g].item()) - float(ng.cz[b_0, g].item())) > 1e-3:
            return False
        if abs(float(ng.heading[b_k, g].item()) - float(ng.heading[b_0, g].item())) > 1e-3:
            return False
        if not torch.equal(ng.target[b_k, g], ng.target[b_0, g]):
            return False
    return True


def _all_choices_open_for_battle(group_steps: List[Tuple[str, int, torch.Tensor, torch.Tensor, torch.Tensor]], b_i: int) -> bool:
    """Verify EVERY active head choice for battle `b_i` (all groups!) landed inside open legal support (`> NEG/2`)."""
    for _nm, _gid, _lp, use, chosen_ok in group_steps:
        if bool(use[b_i].item()) and not bool(chosen_ok[b_i].item()):
            return False
    return True


def _slice_inp_1(inp: Dict[str, Any], b: int, to_cpu: bool = True) -> Dict[str, Any]:
    out = {}
    for k, v in inp.items():
        if torch.is_tensor(v):
            t = v[b:b + 1].detach()
            out[k] = t.cpu() if to_cpu else t.clone()
        else:
            out[k] = copy.deepcopy(v)
    return out


def _move_dict(d: Dict[str, Any], device: str) -> Dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}


def _slice_ctx_1(ctx: ONN.Ctx, b: int, to_cpu: bool = True) -> Dict[str, Any]:
    def _mv(t):
        x = t[b:b + 1].detach()
        return x.cpu() if to_cpu else x.clone()
    idx1 = torch.tensor([b], dtype=torch.long, device=ctx.raw.device)
    g1 = BR._slice_groups(ctx.groups, idx1)
    if to_cpu:
        for k, v in g1.__dict__.items():
            if torch.is_tensor(v):
                setattr(g1, k, v.detach().cpu())
    ax1 = HS._slice_axes(ctx.axes, idx1)
    if to_cpu:
        ax1.cx, ax1.cz, ax1.heading = ax1.cx.cpu(), ax1.cz.cpu(), ax1.heading.cpu()
        ax1.field = {k: v.cpu() for k, v in ax1.field.items()}
    return {
        "raw": _mv(ctx.raw), "axes": ax1, "groups": g1,
        "slot": _mv(ctx.slot), "own": _mv(ctx.own), "enemy": _mv(ctx.enemy), "J": _mv(ctx.J),
    }


def _restore_ctx_1(d: Dict[str, Any], device: str) -> ONN.Ctx:
    g1 = GR.Groups.__new__(GR.Groups)
    for k, v in d["groups"].__dict__.items():
        setattr(g1, k, v.to(device) if torch.is_tensor(v) else copy.deepcopy(v))
    ax1 = d["axes"]
    ax_dev = HS.FR.Axes(
        ax1.cx.to(device), ax1.cz.to(device), ax1.heading.to(device),
        {k: v.to(device) for k, v in ax1.field.items()},
    )
    return ONN.Ctx(
        d["raw"].to(device), ax_dev, g1,
        d["slot"].to(device), d["own"].to(device), d["enemy"].to(device), d["J"].to(device),
    )


@torch.no_grad()
def collect_op_cf_round(
    op_net: ONN.OperativeNet,
    tac_net: Any,
    P,
    device: str,
    *,
    sim_step,
    strat_pool: Optional[List[Dict[str, Any]]],
    seed: int,
    map_name: str,
    snap_secs: Sequence[int] = (45, 105, 165),
    K_branches: int = 8,
    B_batch: int = 64,
    rollout_s: int = 270,
    short_s: int = 90,
    hold_ticks: int = 2,
    margin: float = 0.06,
    temp_awr: float = 0.14,
    w_short: float = 0.20,
    opp_pool: Sequence[str] = ("ai_train", "human_train", "nearest", "flank_hunter"),
    confirm_seeds: int = 4,
    crisis_frac: float = 0.50,
    pure_outcome: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run 1 full Operative counterfactual discovery round (v2: look-back crisis selection,
    battle-aware legal macro-branches, contrastive KEEP balance, and multi-seed CRN confirmation)."""
    assert B_batch % K_branches == 0
    if confirm_seeds > 0:
        assert B_batch % (2 * confirm_seeds) == 0, f"B_batch={B_batch} must be divisible by 2*confirm_seeds={2*confirm_seeds}"
    snap_set = sorted(int(s) for s in snap_secs)
    c = ocfg()
    op_every = int(c["decide_s"])
    G_groups = int(c["groups"])
    assert all(s % op_every == 0 for s in snap_set), f"All snap_secs must be multiples of {op_every}s: {snap_set}"
    snaps_per_phase = B_batch // K_branches
    rng = random.Random(seed)

    spec = OP_T.build_stage4_batch(
        B_batch, 20, map_name, P, device, seed=seed, destroy_prob=-1.0,
        enemy_scripts_pool=tuple(opp_pool), pad_per_side=20, strat_pool=strat_pool,
        shuffle_pool=True, strict_pool=bool(strat_pool),
    )
    base_rollout = HS.HybridRollout(spec, op_net, tac_net, P, device, greedy_op=True, greedy_tac=True)
    max_snap_sec = snap_set[-1]
    lookback_s = 60 if float(crisis_frac) > 0.0 else 0
    raw_phases: List[Tuple[int, HS.HybridRollout, Dict[str, List[Dict[str, Any]]]]] = []
    captured_pools: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    crisis_secs: Dict[int, List[int]] = {bi: [] for bi in range(B_batch)}

    # Inspect candidate pools STRICTLY INSIDE the normal operative tick (never double-calling `seer.raw()`!)
    def _base_inspect_op(r_obj: HS.HybridRollout, raw_t: torch.Tensor, done_eff: torch.Tensor) -> bool:
        if r_obj.sec not in snap_set:
            return False
        inp = OIN.build(raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t, bounds=r_obj.st.bounds, K=r_obj.K)
        ctx = ONN.ctx_of(inp, raw_t, r_obj.axes, r_obj.groups)
        g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G)
        r_obj.op_step_idx += 1
        o, _ = r_obj.op_net(
            inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
            max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
        )
        pools: Dict[str, List[Dict[str, Any]]] = {"melee": [], "shooter": [], "lord": []}
        for bi in range(r_obj.B):
            if bool(done_eff[bi].item()):
                continue
            for gi in range(G_groups):
                if not bool(r_obj.groups.on[bi, gi].item()):
                    continue
                if int(o["act"]["keep"][bi, gi].item()) == GR.REFORM:
                    continue
                bkt = _group_role_bucket(r_obj.groups, r_obj.card, bi, gi)
                if bkt not in pools:
                    continue
                can_direct = _can_replace_with_move_without_displacement(
                    o["act"]["keep"][bi], r_obj.groups.on[bi], gi, HR.HYBRID_MAX_CHANGES, age_b=r_obj.groups.age[bi],
                )
                can_swap = (not can_direct) and (
                    _find_budget_swap_victim(
                        o["act"]["keep"][bi], r_obj.groups.on[bi], r_obj.groups, r_obj.card, bi, gi, g_ord,
                        HR.HYBRID_MAX_CHANGES, age_b=r_obj.groups.age[bi],
                    ) >= 0
                )
                if can_direct or can_swap:
                    pools[bkt].append({"bi": bi, "gi": gi, "bucket": bkt})
        captured_pools[r_obj.sec] = pools
        new = o["new"]
        live = ~done_eff & ctx.own.any(1)
        new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
        r_obj.engine.apply_operative(
            new, o["task"] & live[:, None], o["moved"], raw_t,
            card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
        )
        r_obj.groups = new
        return True

    own_m_base = spec["st"].u["side"] == 1
    is_sh_base = own_m_base & SG.is_missile_infantry(spec["card"])
    I_tr = TR.I

    for sec in range(max_snap_sec + lookback_s + 1):
        snap_before = base_rollout.gather(list(range(B_batch))) if (sec in snap_set) else None
        done_eff = base_rollout.step_second(sim_step, op_override=_base_inspect_op if sec in snap_set else None)
        if snap_before is not None:
            pools_s = captured_pools.get(sec)
            if pools_s and (pools_s["melee"] or pools_s["shooter"] or pools_s["lord"]):
                raw_phases.append((sec, snap_before, pools_s))
        # Track shooter-crisis seconds (look-back only tags WHICH past snaps to branch on; zero causal leak!)
        if lookback_s > 0 and sec % 5 == 0 and getattr(base_rollout, "last_raw", None) is not None:
            r_cur = base_rollout.last_raw
            st_ok = (r_cur[..., I_tr["alive"]] > 0) & ~(r_cur[..., I_tr["r"]] > 0) & ~(r_cur[..., I_tr["s"]] > 0)
            sh_ok = is_sh_base & st_ok
            en_ok = (spec["st"].u["side"] == 2) & st_ok
            sh_m_any = (sh_ok & (r_cur[..., I_tr["m"]] > 0)).any(dim=1)
            ux, uz = r_cur[..., I_tr["x"]], r_cur[..., I_tr["z"]]
            d_mat = torch.cdist(torch.stack([ux, uz], dim=-1), torch.stack([ux, uz], dim=-1))
            pair_ok = sh_ok[:, :, None] & en_ok[:, None, :]
            d_masked = torch.where(pair_ok, d_mat, torch.full_like(d_mat, 1e9))
            near_sh = d_masked.amin(dim=(1, 2)) <= 45.0
            cr_b = (sh_m_any | near_sh) & (~done_eff)
            for bi in cr_b.nonzero(as_tuple=False)[:, 0].tolist():
                crisis_secs[int(bi)].append(int(sec))
        if bool(done_eff.all()):
            break

    # Select balanced snapshots per phase prioritizing hindsight look-back shooter-crisis battles (no battle reused!)
    queued_phases: List[Tuple[int, HS.HybridRollout, List[Dict[str, Any]]]] = []
    used_battles: set = set()
    n_crisis_picked = 0
    for sec, snap_before, pools_s in raw_phases:
        crisis_set = {
            bi for bi, secs in crisis_secs.items()
            if any(sec <= s_c <= sec + lookback_s for s_c in secs)
        }
        picked: List[Dict[str, Any]] = []
        picked_b: set = set()
        want_crisis = int(round(snaps_per_phase * float(crisis_frac))) if crisis_set else 0
        order = ["shooter", "melee", "shooter", "melee", "lord", "shooter", "melee", "shooter"]
        rng.shuffle(order)

        def _pick_from(only_crisis: Optional[bool], limit: int) -> None:
            nonlocal n_crisis_picked
            for bkt in order:
                if len(picked) >= limit:
                    break
                cands = [
                    it for it in pools_s[bkt]
                    if it["bi"] not in used_battles and it["bi"] not in picked_b
                    and (only_crisis is None or ((it["bi"] in crisis_set) == only_crisis))
                ]
                if not cands:
                    continue
                it = rng.choice(cands)
                picked.append(it)
                picked_b.add(it["bi"])
                if it["bi"] in crisis_set:
                    n_crisis_picked += 1

        if want_crisis > 0:
            _pick_from(True, want_crisis)
        _pick_from(False, snaps_per_phase)
        if len(picked) < snaps_per_phase:
            _pick_from(None, snaps_per_phase)
        if len(picked) < snaps_per_phase:
            rest = [
                it for it in (pools_s["melee"] + pools_s["shooter"] + pools_s["lord"])
                if it["bi"] not in used_battles and it["bi"] not in picked_b
            ]
            rng.shuffle(rest)
            for it in rest:
                if len(picked) >= snaps_per_phase:
                    break
                if it["bi"] not in picked_b:
                    picked.append(it)
                    picked_b.add(it["bi"])
                    if it["bi"] in crisis_set:
                        n_crisis_picked += 1
        if picked:
            for it in picked:
                used_battles.add(it["bi"])
            queued_phases.append((sec, snap_before, picked))

    discoveries: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    stats_by_bucket: Dict[str, Dict[str, Any]] = {}
    stats_by_tag: Dict[str, Dict[str, Any]] = {}
    all_best_adv: List[float] = []
    all_uniq_adv: List[float] = []
    n_snaps_total = n_snaps_beat = n_snaps_beat_010 = n_unique_exec = n_total_alt = n_rejected = 0
    n_raw_cands = n_conf_pass = n_keep_contrast_pass = 0

    for phase_i, (sec_fork, snap_before, picked) in enumerate(queued_phases):
        n_real = len(picked)
        padded = list(picked)
        while len(padded) < snaps_per_phase:
            padded.append(picked[len(padded) % n_real])

        idx_list = []
        branch_meta: Dict[int, Dict[str, Any]] = {}
        for s_idx, it in enumerate(padded):
            for bk in range(K_branches):
                b_new = s_idx * K_branches + bk
                idx_list.append(int(it["bi"]))
                branch_meta[b_new] = {"snap_id": s_idx, "bk": bk, "gi": int(it["gi"]), "bucket": str(it["bucket"])}

        cf_rollout = snap_before.gather(idx_list, op_net=op_net, tac_net=tac_net, greedy_op=True, greedy_tac=True)
        trade_fork = BR.trade_score(cf_rollout.st, cf_rollout.st_root).clone()
        trade_short = None

        snap_inputs: Dict[int, Dict[str, Any]] = {}
        branch_acts: Dict[Tuple[int, int], Dict[str, Any]] = {}
        hold_until_sec = sec_fork + int(hold_ticks) * op_every

        def _op_override(r_obj: HS.HybridRollout, raw_t: torch.Tensor, done_eff: torch.Tensor) -> bool:
            cur_sec = r_obj.sec
            if cur_sec == sec_fork:
                inp = OIN.build(raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t, bounds=r_obj.st.bounds, K=r_obj.K)
                ctx = ONN.ctx_of(inp, raw_t, r_obj.axes, r_obj.groups)
                g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G)
                r_obj.op_step_idx += 1
                o0, _ = r_obj.op_net(
                    inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                )
                act_all = {k: v.clone() for k, v in o0["act"].items()}
                for b_i in range(r_obj.B):
                    meta = branch_meta[b_i]
                    s_id, bk, gi, bkt = meta["snap_id"], meta["bk"], meta["gi"], meta["bucket"]
                    inp_1 = _slice_inp_1(inp, b_i, to_cpu=False)
                    ctx_1 = _restore_ctx_1(_slice_ctx_1(ctx, b_i, to_cpu=False), device)
                    o0_1 = {
                        "act": {k: v[b_i:b_i + 1] for k, v in o0["act"].items()},
                        "new": BR._slice_groups(o0["new"], torch.tensor([b_i], dtype=torch.long, device=device)),
                        "task": o0["task"][b_i:b_i + 1],
                    }
                    if bk == 0 and s_id < n_real:
                        snap_inputs[s_id] = {
                            "inp": _slice_inp_1(inp, b_i, to_cpu=True),
                            "ctx": _slice_ctx_1(ctx, b_i, to_cpu=True),
                            "g_ord": list(g_ord),
                            "gi": gi,
                            "bucket": bkt,
                        }
                    built = _build_op_branch_action(
                        bk, gi, bkt, inp_1, ctx_1, o0_1, r_obj.op_net, g_ord,
                        rng_seed=seed * 997 + phase_i * 71 + s_id * 19 + bk,
                        card_1=r_obj.card[b_i:b_i + 1],
                    )
                    if built is None:
                        tag = "rejected_budget"
                        act_1 = {k: v[b_i:b_i + 1].clone() for k, v in o0["act"].items()}
                        valid_prop = False
                        swap_g = -1
                    else:
                        act_1, tag, swap_g = built
                        valid_prop = True
                    for hk in act_all:
                        act_all[hk][b_i] = act_1[hk][0]
                    if s_id < n_real:
                        branch_acts[(s_id, bk)] = {
                            "b_i": b_i, "gi": gi, "tag": tag, "valid_prop": valid_prop, "swap_g": int(swap_g),
                        }

                # Full batched OperativeNet execution WITH `collect_group_steps=True` to verify legality of ALL groups!
                o_exec, _ = r_obj.op_net(
                    inp, ctx, act=act_all, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_group_steps=True,
                )
                new = o_exec["new"]
                live = ~done_eff & ctx.own.any(1)
                new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
                r_obj.engine.apply_operative(
                    new, o_exec["task"] & live[:, None], o_exec["moved"], raw_t,
                    card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
                )
                r_obj.groups = new

                gsteps = o_exec["group_steps"]
                for s_id in range(n_real):
                    b0 = s_id * K_branches
                    for bk in range(K_branches):
                        ba = branch_acts.get((s_id, bk))
                        if ba is None:
                            continue
                        bi_k = ba["b_i"]
                        open_ok = _all_choices_open_for_battle(gsteps, bi_k)
                        iso_ok = True if bk == 0 else _other_groups_identical(
                            o_exec, bi_k, b0, ba["gi"], swap_g=int(ba.get("swap_g", -1)),
                        )
                        ba["exec_ok"] = bool(ba["valid_prop"] and open_ok and iso_ok)
                        ba["exec_sig"] = _group_full_exec_sig(o_exec, bi_k, ba["gi"]) + (int(ba.get("swap_g", -1)),)
                        ba["exec_task"] = bool(o_exec["task"][bi_k, ba["gi"]].item())
                        ba["exec_act"] = {k: o_exec["act"][k][bi_k:bi_k + 1].detach().cpu() for k in ONN.HEADS}
                return True

            if hold_ticks > 0 and sec_fork < cur_sec <= hold_until_sec:
                # SYMMETRIC commitment window (`force_keep` on `g_sel` for BOTH control 0 AND branches 1..7)
                # so 100% of `R_k - R_0` attribution comes cleanly from the decision at `sec_fork`, while
                # ALL OTHER groups `g != g_sel` remain 100% free under live OperativeNet masks!
                inp = OIN.build(raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t, bounds=r_obj.st.bounds, K=r_obj.K)
                ctx = ONN.ctx_of(inp, raw_t, r_obj.axes, r_obj.groups)
                g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G)
                r_obj.op_step_idx += 1
                fk = torch.zeros((r_obj.B, r_obj.G), dtype=torch.bool, device=device)
                for b_i in range(r_obj.B):
                    gi = branch_meta[b_i]["gi"]
                    if bool(r_obj.groups.on[b_i, gi].item()):
                        fk[b_i, gi] = True
                o_use, _ = r_obj.op_net(
                    inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, force_keep=fk,
                )
                new = o_use["new"]
                live = ~done_eff & ctx.own.any(1)
                new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
                r_obj.engine.apply_operative(
                    new, o_use["task"] & live[:, None], o_use["moved"], raw_t,
                    card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
                )
                r_obj.groups = new
                return True
            return False

        sh_ov_acc = torch.zeros(cf_rollout.B, device=device)
        sh_ov_cnt = torch.zeros(cf_rollout.B, device=device)
        rollout_eff = max(15, min(int(rollout_s), max(15, 900 - int(cf_rollout.sec))))
        for step_k in range(rollout_eff):
            done_cf = cf_rollout.step_second(sim_step, op_override=_op_override)
            # Reuse `cf_rollout.last_raw` (ZERO double `seer.raw()` calls!) and per-battle live denominator!
            if (step_k + 1) % 15 == 0 and getattr(cf_rollout, "last_raw", None) is not None:
                live_ov = (~cf_rollout.term_paid).float()
                sh_ov_acc = sh_ov_acc + OP_T._shooter_overlap(cf_rollout.last_raw, cf_rollout.card, dist_m=20.0) * live_ov
                sh_ov_cnt = sh_ov_cnt + live_ov
            if step_k + 1 == short_s:
                cur_tr = BR.trade_score(cf_rollout.st, cf_rollout.st_root)
                tr_at_s = torch.where(cf_rollout.term_paid, cf_rollout.term_trade, cur_tr)
                trade_short = tr_at_s - trade_fork
            if bool(done_cf.all()):
                break
        if trade_short is None:
            cur_tr = BR.trade_score(cf_rollout.st, cf_rollout.st_root)
            tr_at_s = torch.where(cf_rollout.term_paid, cf_rollout.term_trade, cur_tr)
            trade_short = tr_at_s - trade_fork

        sh_ov_mean = sh_ov_acc / sh_ov_cnt.clamp(min=1.0)
        out = cf_rollout.finalize_outcome(win_bonus=1.5, stall_pen=0.85, timeout_on_horizon=False)
        if pure_outcome:
            r_long = out["trade"] + 0.85 * out["bonus"]
        else:
            r_long = out["trade"] + 0.85 * out["bonus"] + 0.08 * out["lord_up"].float() - 0.04 * sh_ov_mean
        r_tot = float(w_short) * trade_short + r_long

        # Collect raw phase candidates (MOVE/alt winners AND contrastive KEEP wins) for multi-seed CRN confirmation
        phase_cands: List[Dict[str, Any]] = []
        for s_idx in range(n_real):
            s_in = snap_inputs.get(s_idx)
            a0 = branch_acts.get((s_idx, 0))
            if s_in is None or a0 is None or not a0.get("exec_ok", False):
                continue
            n_snaps_total += 1
            bkt = s_in["bucket"]
            gi = int(s_in["gi"])
            b_st = stats_by_bucket.setdefault(bkt, {"snaps": 0, "beat": 0, "beat_010": 0, "best_advs": [], "uniq_advs": []})
            b_st["snaps"] += 1

            base_b = s_idx * K_branches
            r0 = float(r_tot[base_b].item())
            sig0 = a0["exec_sig"]
            act0 = a0["exec_act"]
            task0 = bool(a0["exec_task"])

            # Deduplicate by execution signature keeping highest-reward representative!
            best_by_sig: Dict[Any, Tuple[float, int, Dict[str, Any]]] = {}
            for bk in range(1, K_branches):
                ak = branch_acts.get((s_idx, bk))
                if ak is None:
                    continue
                n_total_alt += 1
                if not ak.get("exec_ok", False):
                    n_rejected += 1
                    continue
                if ak["exec_sig"] == sig0:
                    continue
                rk = float(r_tot[base_b + bk].item())
                adv_k = rk - r0
                prev = best_by_sig.get(ak["exec_sig"])
                if prev is None or adv_k > prev[0]:
                    best_by_sig[ak["exec_sig"]] = (adv_k, bk, ak)

            winners: List[Dict[str, Any]] = []
            best_adv = -1e9
            best_bk_all = -1
            best_ak_all = None
            best_tag = "ctrl_greedy"

            for _sig, (adv_k, bk, ak) in best_by_sig.items():
                n_unique_exec += 1
                all_uniq_adv.append(adv_k)
                b_st["uniq_advs"].append(adv_k)
                tag = ak["tag"]
                t_st = stats_by_tag.setdefault(tag, {"n": 0, "beat": 0, "adv_sum": 0.0, "max_adv": -9.0})
                t_st["n"] += 1
                t_st["adv_sum"] += adv_k
                if adv_k > t_st["max_adv"]:
                    t_st["max_adv"] = adv_k

                act_k = ak["exec_act"]
                task_k = bool(ak["exec_task"])
                if not task_k:
                    target_heads = ["keep"]
                elif not task0:
                    target_heads = ["keep", "form", "target", "turn", "cell", "verb"]
                else:
                    # Both MOVE: supervise ONLY heads on `gi` that genuinely changed (and `"cell"` only if executed cx/cz moved!)
                    cx0_e, cz0_e = float(sig0[6]), float(sig0[7])
                    cxk_e, czk_e = float(ak["exec_sig"][6]), float(ak["exec_sig"][7])
                    center_moved = math.hypot(cxk_e - cx0_e, czk_e - cz0_e) > 1.0
                    target_heads = [
                        h for h in ("form", "target", "turn", "cell", "verb")
                        if int(act_k[h][0, gi].item()) != int(act0[h][0, gi].item())
                        and (h != "cell" or center_moved)
                    ]
                    if not target_heads:
                        target_heads = ["cell"] if center_moved else ["verb"]

                if adv_k > margin and target_heads:
                    t_st["beat"] += 1
                    winners.append({
                        "bk": bk, "act": act_k, "target_heads": target_heads,
                        "adv": adv_k,
                        "d_short": float((trade_short[base_b + bk] - trade_short[base_b]).item()),
                        "d_long": float((r_long[base_b + bk] - r_long[base_b]).item()),
                        "tag": tag,
                        "opens_move": (not task0) and task_k,
                        "contrast_keep": False,
                        "swap_g": int(ak.get("swap_g", -1)),
                    })
                if adv_k > best_adv:
                    best_adv = adv_k
                    best_bk_all = bk
                    best_ak_all = ak
                    best_tag = tag

            best_adv_pos = max(0.0, best_adv) if best_bk_all >= 0 else 0.0
            all_best_adv.append(best_adv_pos)
            b_st["best_advs"].append(best_adv_pos)

            if winners:
                # Take top-2 distinct winners when confirm batch has room (`n_slots >= 16`, e.g. confirm_seeds=2), else top-1
                max_k_per_snap = 2 if (confirm_seeds > 0 and (B_batch // (2 * confirm_seeds)) >= 2 * snaps_per_phase) else 1
                top_ws = sorted(winners, key=lambda w: w["adv"], reverse=True)[:max_k_per_snap]
                for top_w in top_ws:
                    phase_cands.append({
                        "kind": "alt_win", "s_idx": s_idx, "bi_orig": int(picked[s_idx]["bi"]),
                        "s_in": s_in, "bkt": bkt, "gi": gi, "act0": act0,
                        "challenger_act": top_w["act"], "winner": top_w, "adv1": float(top_w["adv"]),
                        "tag": top_w["tag"],
                    })
            elif (
                (not task0) and len(best_by_sig) >= 3 and best_adv <= 0.035
                and all(int(ak.get("swap_g", -1)) < 0 for _, _, ak in best_by_sig.values())
            ):
                # Unbiased Contrastive KEEP win: staying KEEP beats typical MOVE branches (median < -0.010)
                # and no MOVE branch clearly won (best <= +0.035). Challenge against median MOVE on fresh seeds!
                ranked_alts = sorted(best_by_sig.values(), key=lambda x: x[0])
                med_adv_k, med_bk, med_ak = ranked_alts[len(ranked_alts) // 2]
                if med_adv_k < -0.010:
                    keep_w = {
                        "bk": 0, "act": act0, "target_heads": ["keep"],
                        "adv": float(-med_adv_k),
                        "d_short": float((trade_short[base_b] - trade_short[base_b + med_bk]).item()),
                        "d_long": float((r_long[base_b] - r_long[base_b + med_bk]).item()),
                        "tag": "ctrl_keep_wins",
                        "opens_move": False,
                        "contrast_keep": True,
                    }
                    phase_cands.append({
                        "kind": "ctrl_keep_win", "s_idx": s_idx, "bi_orig": int(picked[s_idx]["bi"]),
                        "s_in": s_in, "bkt": bkt, "gi": gi, "act0": act0,
                        "challenger_act": med_ak["exec_act"], "winner": keep_w, "adv1": float(-med_adv_k),
                        "tag": "ctrl_keep_wins",
                    })
                else:
                    anchors.append({
                        "sec": sec_fork, "bucket": bkt, "gi": gi,
                        "inp": s_in["inp"], "ctx": s_in["ctx"], "g_ord": s_in["g_ord"],
                        "act0": act0,
                    })
            else:
                anchors.append({
                    "sec": sec_fork, "bucket": bkt, "gi": gi,
                    "inp": s_in["inp"], "ctx": s_in["ctx"], "g_ord": s_in["g_ord"],
                    "act0": act0,
                })

        # Multi-seed CRN Confirmation (`B=64` = up to `n_slots` candidates x 2 arms x `confirm_seeds` fresh BATTLE_IDs!)
        n_raw_cands += len(phase_cands)
        if phase_cands and confirm_seeds > 0:
            n_slots = B_batch // (2 * confirm_seeds)
            cands_eval = phase_cands[:n_slots]
            # Any overflow candidates beyond n_slots go straight to anchors (never unconfirmed!)
            for ov in phase_cands[n_slots:]:
                anchors.append({
                    "sec": sec_fork, "bucket": ov["bkt"], "gi": ov["gi"],
                    "inp": ov["s_in"]["inp"], "ctx": ov["s_in"]["ctx"], "g_ord": ov["s_in"]["g_ord"],
                    "act0": ov["act0"],
                })
            padded_c = list(cands_eval)
            while len(padded_c) < n_slots:
                padded_c.append(cands_eval[len(padded_c) % len(cands_eval)])

            conf_idx_list: List[int] = []
            conf_meta: Dict[int, Dict[str, Any]] = {}
            for sc_i, cand in enumerate(padded_c):
                for rep_i in range(confirm_seeds):
                    for arm in (0, 1):
                        b_c = (sc_i * confirm_seeds + rep_i) * 2 + arm
                        conf_idx_list.append(cand["bi_orig"])
                        conf_meta[b_c] = {"sc_i": sc_i, "rep_i": rep_i, "arm": arm, "cand": cand}

            cf_conf = snap_before.gather(conf_idx_list, op_net=op_net, tac_net=tac_net, greedy_op=True, greedy_tac=True)
            # Assign independent fresh BATTLE_ID per `rep_i` (divisible by 3 so `flank_hunter` keeps its flank mode!),
            # IDENTICAL for `(arm=0 ctrl, arm=1 challenger)`!
            for b_c, cm in conf_meta.items():
                shift = int((cm["rep_i"] + 1) * 1_000_002 + phase_i * 7920)
                cf_conf.st.u[S.BATTLE_ID][b_c] = cf_conf.st.u[S.BATTLE_ID][b_c] + shift

            trade_fork_c = BR.trade_score(cf_conf.st, cf_conf.st_root).clone()
            trade_short_c = None

            def _conf_op_override(r_obj: HS.HybridRollout, raw_t: torch.Tensor, done_eff: torch.Tensor) -> bool:
                cur_sec = r_obj.sec
                if cur_sec == sec_fork:
                    inp = OIN.build(raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t, bounds=r_obj.st.bounds, K=r_obj.K)
                    ctx = ONN.ctx_of(inp, raw_t, r_obj.axes, r_obj.groups)
                    g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G)
                    r_obj.op_step_idx += 1
                    act_all = {
                        hk: torch.cat([
                            (cm["cand"]["act0"][hk] if cm["arm"] == 0 else cm["cand"]["challenger_act"][hk]).to(device)
                            for b_c, cm in sorted(conf_meta.items())
                        ], dim=0)
                        for hk in ONN.HEADS
                    }
                    o_exec, _ = r_obj.op_net(
                        inp, ctx, act=act_all, verbs_open=HR.HYBRID_VERBS_OPEN,
                        max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                    )
                    new = o_exec["new"]
                    live = ~done_eff & ctx.own.any(1)
                    new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
                    r_obj.engine.apply_operative(
                        new, o_exec["task"] & live[:, None], o_exec["moved"], raw_t,
                        card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
                    )
                    r_obj.groups = new
                    return True
                if hold_ticks > 0 and sec_fork < cur_sec <= hold_until_sec:
                    inp = OIN.build(raw_t, r_obj.card, r_obj.side_t, r_obj.axes, r_obj.groups, r_obj.cmd_t, bounds=r_obj.st.bounds, K=r_obj.K)
                    ctx = ONN.ctx_of(inp, raw_t, r_obj.axes, r_obj.groups)
                    g_ord = HR.cyclic_g_order(r_obj.op_step_idx, r_obj.G)
                    r_obj.op_step_idx += 1
                    fk = torch.zeros((r_obj.B, r_obj.G), dtype=torch.bool, device=device)
                    for b_c, cm in conf_meta.items():
                        gi_c = cm["cand"]["gi"]
                        if bool(r_obj.groups.on[b_c, gi_c].item()):
                            fk[b_c, gi_c] = True
                    o_use, _ = r_obj.op_net(
                        inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                        max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, force_keep=fk,
                    )
                    new = o_use["new"]
                    live = ~done_eff & ctx.own.any(1)
                    new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
                    r_obj.engine.apply_operative(
                        new, o_use["task"] & live[:, None], o_use["moved"], raw_t,
                        card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
                    )
                    r_obj.groups = new
                    return True
                return False

            sh_ov_acc_c = torch.zeros(cf_conf.B, device=device)
            sh_ov_cnt_c = torch.zeros(cf_conf.B, device=device)
            rollout_eff_c = max(15, min(int(rollout_s), max(15, 900 - int(cf_conf.sec))))
            for step_k in range(rollout_eff_c):
                done_c = cf_conf.step_second(sim_step, op_override=_conf_op_override)
                if (step_k + 1) % 15 == 0 and getattr(cf_conf, "last_raw", None) is not None:
                    live_ov = (~cf_conf.term_paid).float()
                    sh_ov_acc_c = sh_ov_acc_c + OP_T._shooter_overlap(cf_conf.last_raw, cf_conf.card, dist_m=20.0) * live_ov
                    sh_ov_cnt_c = sh_ov_cnt_c + live_ov
                if step_k + 1 == short_s:
                    cur_tr = BR.trade_score(cf_conf.st, cf_conf.st_root)
                    tr_at_s = torch.where(cf_conf.term_paid, cf_conf.term_trade, cur_tr)
                    trade_short_c = tr_at_s - trade_fork_c
                if bool(done_c.all()):
                    break
            if trade_short_c is None:
                cur_tr = BR.trade_score(cf_conf.st, cf_conf.st_root)
                tr_at_s = torch.where(cf_conf.term_paid, cf_conf.term_trade, cur_tr)
                trade_short_c = tr_at_s - trade_fork_c

            sh_ov_mean_c = sh_ov_acc_c / sh_ov_cnt_c.clamp(min=1.0)
            out_c = cf_conf.finalize_outcome(win_bonus=1.5, stall_pen=0.85, timeout_on_horizon=False)
            if pure_outcome:
                r_long_c = out_c["trade"] + 0.85 * out_c["bonus"]
            else:
                r_long_c = out_c["trade"] + 0.85 * out_c["bonus"] + 0.08 * out_c["lord_up"].float() - 0.04 * sh_ov_mean_c
            r_tot_c = float(w_short) * trade_short_c + r_long_c

            # Require ALL 2/2 fresh seeds positive when confirm_seeds==2, or >= (confirm_seeds - 1) for >=3!
            need_pos = confirm_seeds if confirm_seeds <= 2 else (confirm_seeds - 1)
            conf_min_adv = 0.40 * float(margin)
            for sc_i, cand in enumerate(cands_eval):
                diffs = []
                for rep_i in range(confirm_seeds):
                    b0_c = (sc_i * confirm_seeds + rep_i) * 2
                    b1_c = b0_c + 1
                    r_ctrl = float(r_tot_c[b0_c].item())
                    r_alt = float(r_tot_c[b1_c].item())
                    diffs.append((r_alt - r_ctrl) if cand["kind"] == "alt_win" else (r_ctrl - r_alt))
                n_pos = sum(1 for d in diffs if d > 0.0)
                mean_conf = float(np.mean(diffs))
                min_req = 0.015 if cand["kind"] == "ctrl_keep_win" else conf_min_adv
                if n_pos >= need_pos and mean_conf >= min_req:
                    n_conf_pass += 1
                    # Use unbiased 4-seed `mean_conf` for weighting (eliminates winner's-curse bias from `adv1`!)
                    adv_eff = mean_conf
                    w_it = dict(cand["winner"])
                    w_it["adv"] = adv_eff
                    w_it["adv1"] = round(float(cand["adv1"]), 4)
                    w_it["conf_pos"] = n_pos
                    w_it["conf_mean"] = round(mean_conf, 4)
                    w_it["weight"] = float(min(max(adv_eff / 0.22, 0.25), 2.0))
                    if cand["kind"] == "ctrl_keep_win":
                        n_keep_contrast_pass += 1
                    else:
                        n_snaps_beat += 1
                        stats_by_bucket[cand["bkt"]]["beat"] += 1
                        if adv_eff >= 0.10:
                            n_snaps_beat_010 += 1
                            stats_by_bucket[cand["bkt"]]["beat_010"] += 1
                    discoveries.append({
                        "sec": sec_fork, "map": map_name, "bucket": cand["bkt"], "gi": cand["gi"],
                        "inp": cand["s_in"]["inp"], "ctx": cand["s_in"]["ctx"], "g_ord": cand["s_in"]["g_ord"],
                        "act0": cand["act0"], "best_adv": adv_eff, "best_tag": cand["tag"], "winners": [w_it],
                    })
                else:
                    anchors.append({
                        "sec": sec_fork, "bucket": cand["bkt"], "gi": cand["gi"],
                        "inp": cand["s_in"]["inp"], "ctx": cand["s_in"]["ctx"], "g_ord": cand["s_in"]["g_ord"],
                        "act0": cand["act0"],
                    })
        elif phase_cands:
            # confirm_seeds == 0 (unconfirmed fast mode)
            for cand in phase_cands:
                w_it = dict(cand["winner"])
                w_it["weight"] = float(min(max(cand["adv1"] / 0.22, 0.25), 2.0))
                if cand["kind"] == "ctrl_keep_win":
                    n_keep_contrast_pass += 1
                else:
                    n_snaps_beat += 1
                    stats_by_bucket[cand["bkt"]]["beat"] += 1
                    if cand["adv1"] >= 0.10:
                        n_snaps_beat_010 += 1
                        stats_by_bucket[cand["bkt"]]["beat_010"] += 1
                discoveries.append({
                    "sec": sec_fork, "map": map_name, "bucket": cand["bkt"], "gi": cand["gi"],
                    "inp": cand["s_in"]["inp"], "ctx": cand["s_in"]["ctx"], "g_ord": cand["s_in"]["g_ord"],
                    "act0": cand["act0"], "best_adv": cand["adv1"], "best_tag": cand["tag"], "winners": [w_it],
                })

    bkt_out = {
        bkt: {
            "snaps": s["snaps"], "beat": s["beat"],
            "beat_rate": round(s["beat"] / max(s["snaps"], 1), 3),
            "beat_010": s["beat_010"],
            "mean_best_adv": round(float(np.mean(s["best_advs"])) if s["best_advs"] else 0.0, 4),
            "med_uniq_adv": round(float(np.median(s["uniq_advs"])) if s["uniq_advs"] else 0.0, 4),
        }
        for bkt, s in stats_by_bucket.items()
    }
    tag_out = {
        tag: {
            "n": s["n"], "beat": s["beat"],
            "beat_rate": round(s["beat"] / max(s["n"], 1), 3),
            "mean_adv": round(s["adv_sum"] / max(s["n"], 1), 4),
            "max_adv": round(s["max_adv"], 4),
        }
        for tag, s in sorted(stats_by_tag.items(), key=lambda kv: kv[1]["beat"], reverse=True)
    }
    summary = {
        "map": map_name, "snaps_total": n_snaps_total, "snaps_beat": n_snaps_beat,
        "beat_rate": round(n_snaps_beat / max(n_snaps_total, 1), 3),
        "snaps_beat_010": n_snaps_beat_010,
        "crisis_snaps": n_crisis_picked,
        "raw_cands": n_raw_cands, "conf_pass": n_conf_pass, "keep_contrast_pass": n_keep_contrast_pass,
        "unique_exec_branches": n_unique_exec, "rejected_branches": n_rejected,
        "total_alt_branches": n_total_alt,
        "mean_best_adv": round(float(np.mean(all_best_adv)) if all_best_adv else 0.0, 4),
        "median_unique_adv": round(float(np.median(all_uniq_adv)) if all_uniq_adv else 0.0, 4),
        "by_bucket": bkt_out, "by_tag": tag_out,
    }
    return discoveries, anchors, summary


def _measure_op_kl(
    op_net: ONN.OperativeNet,
    ref_net: ONN.OperativeNet,
    discoveries: List[Dict[str, Any]],
    anchors: List[Dict[str, Any]],
    device: str,
) -> float:
    """Measure exact post-step KL on BOTH control prefixes AND winning prefixes."""
    kls = []
    with torch.no_grad():
        for it in (discoveries + anchors):
            inp = _move_dict(it["inp"], device)
            ctx = _restore_ctx_1(it["ctx"], device)
            act0 = _move_dict(it["act0"], device)
            o_c, _ = op_net(inp, ctx, act=act0, verbs_open=HR.HYBRID_VERBS_OPEN,
                            max_changes=HR.HYBRID_MAX_CHANGES, g_order=it["g_ord"], collect_kl=True)
            o_r, _ = ref_net(inp, ctx, act=act0, verbs_open=HR.HYBRID_VERBS_OPEN,
                             max_changes=HR.HYBRID_MAX_CHANGES, g_order=it["g_ord"], collect_kl=True)
            kls.append(float(ONN.exact_kl_to_ref(o_c["kl_steps"], o_r["kl_steps"]).item()))
        for it in discoveries:
            inp = _move_dict(it["inp"], device)
            ctx = _restore_ctx_1(it["ctx"], device)
            for w in it["winners"][:1]:
                act_w = _move_dict(w["act"], device)
                o_c, _ = op_net(inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                                max_changes=HR.HYBRID_MAX_CHANGES, g_order=it["g_ord"], collect_kl=True)
                o_r, _ = ref_net(inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                                 max_changes=HR.HYBRID_MAX_CHANGES, g_order=it["g_ord"], collect_kl=True)
                kls.append(float(ONN.exact_kl_to_ref(o_c["kl_steps"], o_r["kl_steps"]).item()))
    return float(np.mean(kls)) if kls else 0.0


def update_op_cf(
    op_net: ONN.OperativeNet,
    ref_net: ONN.OperativeNet,
    opt: torch.optim.Optimizer,
    discoveries: List[Dict[str, Any]],
    anchors: List[Dict[str, Any]],
    device: str,
    *,
    epochs: int = 3,
    beta_kl: float = 0.06,
    anchor_kl_w: float = 0.50,
    target_kl: float = 0.03,
    grad_clip: float = 1.0,
    cell_sigma: float = 0.85,
    seed: int = 0,
) -> Dict[str, Any]:
    """Strictly `(g_sel, changed_head)`-isolated Filtered AWR/MPO update with:
      - soft 3x3 Gaussian spatial cross-entropy on the 32x32 `where` (`cell`) head,
      - balanced contrastive `KEEP` weight capping (<= 1.0x `KEEP->MOVE` weight, preventing ping-pong ratchet),
      - post-step exact KL guard & hard-limit rollback (restoring BOTH weights and AdamW state)."""
    if not discoveries:
        return {"pi_loss": 0.0, "kl_after": 0.0, "disc": 0, "anch": len(anchors), "epochs_done": 0}

    # Compute ACTUAL effective `keep`-head weights (accounting for `/ n_heads_eff` averaging and swap_g KEEP!)
    # so KEEP reinforcement never has a bias over multi-head KEEP->MOVE discoveries!
    def _n_h_eff(w: Dict[str, Any]) -> int:
        return max(len(w["target_heads"]) + (1 if int(w.get("swap_g", -1)) >= 0 else 0), 1)

    move_open_keep_eff = sum(
        float(w["weight"]) / _n_h_eff(w)
        for it in discoveries for w in it["winners"] if bool(w.get("opens_move", False))
    )
    force_keep_eff = sum(
        float(w["weight"]) / _n_h_eff(w)
        for it in discoveries for w in it["winners"]
        if (not bool(w.get("contrast_keep", False))) and ((w.get("tag") == "force_keep") or int(w.get("swap_g", -1)) >= 0)
    )
    ctrl_keep_eff = sum(
        float(w["weight"]) / _n_h_eff(w)
        for it in discoveries for w in it["winners"] if bool(w.get("contrast_keep", False))
    )
    # Budget for synthetic `ctrl_keep_wins`: remaining gap after real `force_keep` wins, capped <= `move_open_keep_eff`
    keep_budget_rem = max(0.0, move_open_keep_eff - force_keep_eff)
    keep_contrast_scale = (
        min(1.0, keep_budget_rem / max(ctrl_keep_eff, 1e-6)) if (keep_budget_rem > 0.0 and ctrl_keep_eff > 0.0) else 0.0
    )
    # If total effective supervised label weight is zero, skip AdamW completely (never run empty KL-only steps!)
    tot_sup_w = sum(
        float(w["weight"]) * (keep_contrast_scale if bool(w.get("contrast_keep", False)) else 1.0)
        for it in discoveries for w in it["winners"]
    )
    if tot_sup_w <= 1e-9:
        return {
            "pi_loss": 0.0, "kl_after": 0.0, "disc": len(discoveries),
            "anch": len(anchors), "keep_c_scale": round(keep_contrast_scale, 3), "epochs_done": 0,
        }

    op_net.train()
    ref_net.eval()
    rng_a = random.Random(int(seed) + 409)
    max_anch = min(len(anchors), max(len(discoveries), 16))
    sel_anchors = rng_a.sample(anchors, max_anch) if len(anchors) > max_anch else list(anchors)

    pi_losses = []
    kl_after = 0.0
    epochs_done = 0

    for _ep in range(epochs):
        prev_sd = copy.deepcopy(op_net.state_dict())
        prev_opt_sd = copy.deepcopy(opt.state_dict())
        opt.zero_grad(set_to_none=True)
        n_items = len(discoveries) + len(sel_anchors)
        inv_n = 1.0 / max(n_items, 1)

        for item in discoveries:
            inp = _move_dict(item["inp"], device)
            ctx = _restore_ctx_1(item["ctx"], device)
            g_ord = item["g_ord"]
            gi = int(item["gi"])
            n_w = len(item["winners"])
            item_loss = torch.zeros((), device=device)

            for win_b in item["winners"]:
                is_ck = bool(win_b.get("contrast_keep", False))
                w_val = float(win_b["weight"]) * (keep_contrast_scale if is_ck else 1.0)
                if w_val <= 0.0 and float(beta_kl) <= 0.0:
                    continue
                act_w = _move_dict(win_b["act"], device)
                want_h = set(win_b["target_heads"])
                o_cur, _ = op_net(
                    inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                    collect_kl=(float(beta_kl) > 0.0), collect_group_steps=True,
                )
                # Supervise STRICTLY `(group_id == gi, name in want_h)` (+ `(swap_g, "keep")` on budget-swap) where `use & chosen_ok`!
                head_losses = []
                cell_steps = o_cur.get("cell_steps") or {}
                swap_g = int(win_b.get("swap_g", -1))
                if w_val > 0.0:
                    for nm, gid, lp_g, use_g, ok_g in o_cur["group_steps"]:
                        is_sel = (gid == gi and nm in want_h)
                        is_swap = (swap_g >= 0 and gid == swap_g and nm == "keep")
                        if (is_sel or is_swap) and bool((use_g & ok_g).any()):
                            if is_sel and nm == "cell" and float(cell_sigma) > 0.0 and gi in cell_steps:
                                c_lg, c_x, c_use, c_ok = cell_steps[gi]
                                sc_l = _soft_cell_3x3_nll(c_lg, c_x, c_use & c_ok, sigma=float(cell_sigma), knee=6.0)
                                if sc_l is not None:
                                    head_losses.append(sc_l)
                            else:
                                m = (use_g & ok_g).float()
                                head_losses.append((_smooth_nll(-lp_g, knee=6.0) * m).sum() / m.sum().clamp(min=1.0))
                if head_losses and w_val > 0.0:
                    item_loss = item_loss + float(w_val) * (sum(head_losses) / float(len(head_losses)))
                if float(beta_kl) > 0.0:
                    with torch.no_grad():
                        o_ref, _ = ref_net(
                            inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                            max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True,
                        )
                    kl_l = ONN.exact_kl_to_ref(o_cur["kl_steps"], o_ref["kl_steps"])
                    item_loss = item_loss + (float(beta_kl) / max(n_w, 1)) * kl_l

            if item_loss.requires_grad:
                (item_loss * inv_n).backward()
            pi_losses.append(float(item_loss.item()))

        if float(beta_kl) > 0.0:
            for item in sel_anchors:
                inp = _move_dict(item["inp"], device)
                ctx = _restore_ctx_1(item["ctx"], device)
                g_ord = item["g_ord"]
                act0 = _move_dict(item["act0"], device)
                o_cur, _ = op_net(
                    inp, ctx, act=act0, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True,
                )
                with torch.no_grad():
                    o_ref, _ = ref_net(
                        inp, ctx, act=act0, verbs_open=HR.HYBRID_VERBS_OPEN,
                        max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True,
                    )
                kl_l = ONN.exact_kl_to_ref(o_cur["kl_steps"], o_ref["kl_steps"])
                (float(beta_kl) * float(anchor_kl_w) * kl_l * inv_n).backward()

        torch.nn.utils.clip_grad_norm_([p for p in op_net.parameters() if p.requires_grad], float(grad_clip))
        opt.step()

        op_net.eval()
        kl_after = _measure_op_kl(op_net, ref_net, discoveries, sel_anchors, device)
        if (not math.isfinite(kl_after)) or kl_after > float(target_kl) * 1.75:
            # Hard KL/NaN guard: revert overshoot step immediately and re-measure true restored KL!
            op_net.load_state_dict(prev_sd)
            opt.load_state_dict(prev_opt_sd)
            kl_after = _measure_op_kl(op_net, ref_net, discoveries, sel_anchors, device)
            break
        epochs_done += 1
        op_net.train()
        if kl_after > float(target_kl):
            break

    op_net.eval()
    return {
        "pi_loss": round(float(np.mean(pi_losses)) if pi_losses else 0.0, 4),
        "kl_after": round(kl_after, 5),
        "disc": len(discoveries),
        "anch": len(sel_anchors),
        "keep_c_scale": round(keep_contrast_scale, 3),
        "epochs_done": epochs_done,
    }


def _eval_with_parcel_check(
    op_net, tac_net, P, dev, *, n_battles: int, horizon_s: int, sim_step, compiled_b: int, strat_pool,
    seed: int = 88000, opponents: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    ev = OP_T.eval_suite(
        op_net, tac_net, P, dev, n_battles=n_battles, per_side=20,
        horizon_s=horizon_s, seed=seed, sim_step=sim_step, compiled_b=compiled_b,
        strat_pool=strat_pool, opponents=opponents,
    )
    # Explicit fast 16-battle parcel legality audit (even offset +504 preserves val/confirm parity!)
    p_chk = OP_T.eval_suite(
        op_net, tac_net, P, dev, n_battles=16, per_side=20,
        horizon_s=180, seed=seed + 504, sim_step=None, compiled_b=0,
        strat_pool=strat_pool, opponents=opponents,
    )
    ev["parcel_errors"] = int(ev.get("parcel_errors", 0)) + int(p_chk.get("parcel_errors", 0))
    return ev


def run_probe(args) -> None:
    t0 = time.time()
    dev = args.device
    P = OP_T.load_params()
    op_net = OC.restore(args.init, dev)[0].eval()
    tac_net, _, _ = TK.restore(args.tactic, dev)
    tac_net.eval()
    strat_pool = OP_T._load_strat_pool(args.strat_pool) if args.strat_pool else None
    train_pool, _ = OP_T._split_strat_pool(strat_pool) if strat_pool else (None, None)

    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    snap_secs = tuple(int(x) for x in args.snap_secs.split(",") if x.strip())
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())

    all_summ = []
    examples = []
    for r_idx in range(args.rounds):
        mname = ("ksl_plains_01", "brt_hills_01")[r_idx % 2]
        tr = time.time()
        disc, _anch, summ = collect_op_cf_round(
            op_net, tac_net, P, dev, sim_step=sim_step, strat_pool=train_pool,
            seed=args.seed + r_idx * 101, map_name=mname, snap_secs=snap_secs,
            K_branches=args.branches, B_batch=args.battles, rollout_s=args.rollout_s,
            short_s=args.short_s, hold_ticks=args.hold_ticks, margin=args.margin,
            temp_awr=args.temp_awr, w_short=args.w_short, opp_pool=opp_pool,
            confirm_seeds=args.confirm_seeds, crisis_frac=args.crisis_frac, pure_outcome=args.pure_outcome,
        )
        summ["round"] = r_idx + 1
        summ["elapsed_s"] = round(time.time() - tr, 1)
        all_summ.append(summ)
        for d in sorted(disc, key=lambda x: x["best_adv"], reverse=True)[:4]:
            tw = max(d["winners"], key=lambda w: w["adv"])
            examples.append({
                "round": r_idx + 1, "map": d["map"], "sec": d["sec"], "bucket": d["bucket"],
                "best_tag": tw["tag"], "adv": round(tw["adv"], 4),
                "d_short": round(tw["d_short"], 4), "d_long": round(tw["d_long"], 4),
                "target_heads": tw["target_heads"],
            })
        print(f"  [OP PROBE R{r_idx+1}] {json.dumps(summ)}", flush=True)

    out_p = Path(args.work) / "op_cf_probe.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "total_elapsed_s": round(time.time() - t0, 1),
        "rounds": all_summ,
        "top_discoveries": sorted(examples, key=lambda x: x["adv"], reverse=True)[:24],
    }, indent=2), encoding="utf-8")
    print(f"OP_PROBE_SAVED: {out_p} ({time.time()-t0:.1f}s)", flush=True)


def run_train(args) -> None:
    t0 = time.time()
    dev = args.device
    P = OP_T.load_params()
    op_net, critic, _ = OC.restore(args.init, dev)
    _freeze_op_card_backbone(op_net)
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    ref_net = OC.restore(args.ref or args.init, dev)[0].eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)
    tac_net, _, _ = TK.restore(args.tactic, dev)
    tac_net.eval()
    for p in tac_net.parameters():
        p.requires_grad_(False)

    out_dir = Path(args.out)
    protected = ("hybrid_v8_cf", "hybrid_v7", "hybrid_v6", "hybrid_v5", "hybrid_v4", "hybrid_v2", "hybrid_v1", "o2_positional_v4")
    assert out_dir.name not in protected, f"Refusing to overwrite protected checkpoint: {out_dir}"

    strat_pool = OP_T._load_strat_pool(args.strat_pool) if args.strat_pool else None
    train_pool, eval_pool = OP_T._split_strat_pool(strat_pool) if strat_pool else (None, None)

    # Differential LR: gentle 0.25x on shared encoder (`enc.*`), full 1.0x on decision heads (`heads.*`)
    enc_params = [p for n, p in op_net.named_parameters() if p.requires_grad and n.startswith("enc.")]
    head_params = [p for n, p in op_net.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.25},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-4)
    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))

    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "op_cf_train.jsonl"

    print(
        f"=== OPERATIVE COUNTERFACTUAL DISCOVERY LAB v2 (B={args.battles}, K={args.branches}, "
        f"sym_hold={args.hold_ticks*15+15}s, rollout={args.rollout_s}s, margin={args.margin}, "
        f"confirm_seeds={args.confirm_seeds}, cell_sigma={args.cell_sigma}, crisis={args.crisis_frac}, "
        f"lr={args.lr}, beta_kl={args.beta_kl}, rounds={args.rounds}, min={args.minutes:.0f}m) ===",
        flush=True,
    )

    snap_secs = tuple(int(x) for x in args.snap_secs.split(",") if x.strip())
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())

    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [OP CF SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        ev0 = _eval_with_parcel_check(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
            sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, seed=88000, opponents=opp_pool,
        )
        best_score = (
            ev0["trade_mean"] + 0.50 * (ev0["win_rate"] - ev0["loss_rate"])
            - 0.03 * ev0.get("sh_overlap", 0.0) - 0.002 * ev0.get("pingpongs_per_battle", 0.0)
            - 0.1 * ev0["parcel_errors"]
        )
        ev0_s = {k: v for k, v in ev0.items() if k != "by_map"}
        print(f"  [OP CF START BASELINE {args.eval_horizon_s}s] score={best_score:+.4f} {json.dumps(ev0_s)}", flush=True)
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": 0, "eval": ev0_s, "score": round(best_score, 4)}) + "\n")

    t0 = time.time()
    best_sd = copy.deepcopy(op_net.state_dict())
    best_opt_sd = copy.deepcopy(opt.state_dict())
    best_upd = 0
    disc_buf: List[Dict[str, Any]] = []
    anch_buf: List[Dict[str, Any]] = []
    updated_since_eval = False
    n_upds = 0

    def _save_op(p: Path, opt_sd: Dict[str, Any], upd_i: int, meta: Dict[str, Any]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        OP_T.save_hybrid_ckpt(p, op_net, critic, {"a": opt_sd, "c": {}}, upd_i, meta)

    for r_idx in range(1, args.rounds + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        mname = ("ksl_plains_01", "brt_hills_01")[(r_idx - 1) % 2]
        tr = time.time()
        disc, anch, summ = collect_op_cf_round(
            op_net, tac_net, P, dev, sim_step=sim_step, strat_pool=train_pool,
            seed=args.seed + r_idx * 131, map_name=mname, snap_secs=snap_secs,
            K_branches=args.branches, B_batch=args.battles, rollout_s=args.rollout_s,
            short_s=args.short_s, hold_ticks=args.hold_ticks, margin=args.margin,
            temp_awr=args.temp_awr, w_short=args.w_short, opp_pool=opp_pool,
            confirm_seeds=args.confirm_seeds, crisis_frac=args.crisis_frac, pure_outcome=args.pure_outcome,
        )
        disc_buf.extend(disc)
        anch_buf.extend(anch)
        rec = {"round": r_idx, "collect_s": round(time.time() - tr, 1), "collect": summ}

        if r_idx % args.update_every == 0 and disc_buf:
            up = update_op_cf(
                op_net, ref_net, opt, disc_buf, anch_buf, dev,
                epochs=args.epochs, beta_kl=args.beta_kl,
                anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
                cell_sigma=args.cell_sigma, seed=args.seed + r_idx,
            )
            rec["update"] = up
            disc_buf.clear()
            anch_buf.clear()
            updated_since_eval = True
            n_upds += 1
            print(
                f"  [OP R{r_idx:02d}] {mname} snaps={summ['snaps_total']} raw={summ['raw_cands']} conf={summ['conf_pass']} "
                f"(mv={summ['snaps_beat']} kp={summ['keep_contrast_pass']} cr={summ['crisis_snaps']}) "
                f"adv={summ['mean_best_adv']:+.4f} | upd pi={up['pi_loss']:+.4f} kl={up['kl_after']:.4f} kc={up['keep_c_scale']:.2f} ({rec['collect_s']}s)",
                flush=True,
            )
        else:
            print(
                f"  [OP R{r_idx:02d}] {mname} snaps={summ['snaps_total']} raw={summ['raw_cands']} conf={summ['conf_pass']} "
                f"(mv={summ['snaps_beat']} kp={summ['keep_contrast_pass']} cr={summ['crisis_snaps']}) buf={len(disc_buf)} ({rec['collect_s']}s)",
                flush=True,
            )

        if r_idx % args.eval_every == 0:
            ev = _eval_with_parcel_check(
                op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
                sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, seed=88000, opponents=opp_pool,
            )
            sc = (
                ev["trade_mean"] + 0.50 * (ev["win_rate"] - ev["loss_rate"])
                - 0.03 * ev.get("sh_overlap", 0.0) - 0.002 * ev.get("pingpongs_per_battle", 0.0)
                - 0.1 * ev["parcel_errors"]
            )
            ev_s = {k: v for k, v in ev.items() if k != "by_map"}
            rec["eval"] = ev_s
            rec["score"] = round(sc, 4)
            updated_since_eval = False
            _save_op(work_dir / "latest.pt", copy.deepcopy(opt.state_dict()), n_upds, {"round": r_idx, "eval": ev_s, "score": sc})
            mark = ""
            if sc > best_score and ev["parcel_errors"] == 0 and ev["contact_rate"] >= 0.50:
                best_score = sc
                best_sd = copy.deepcopy(op_net.state_dict())
                best_opt_sd = copy.deepcopy(opt.state_dict())
                best_upd = n_upds
                _save_op(out_dir / "best.pt", best_opt_sd, best_upd, {"round": r_idx, "eval": ev_s, "score": sc})
                mark = " **NEW BEST**"
            elif args.rollback_drop > 0 and sc < best_score - float(args.rollback_drop):
                op_net.load_state_dict(best_sd)
                opt.load_state_dict(best_opt_sd)
                mark = " [ROLLBACK+OPT]"
            print(f"  [OP EVAL R{r_idx:02d} {args.eval_horizon_s}s] score={sc:+.4f}{mark} {json.dumps(ev_s)}", flush=True)

        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    if len(disc_buf) >= 4:
        up = update_op_cf(
            op_net, ref_net, opt, disc_buf, anch_buf, dev,
            epochs=args.epochs, beta_kl=args.beta_kl,
            anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
            cell_sigma=args.cell_sigma, seed=args.seed + 999,
        )
        n_upds += 1
        updated_since_eval = True
        print(f"  [OP FLUSH FINAL] upd={up}", flush=True)
    if updated_since_eval:
        ev = _eval_with_parcel_check(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
            sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, seed=88000, opponents=opp_pool,
        )
        sc = (
            ev["trade_mean"] + 0.50 * (ev["win_rate"] - ev["loss_rate"])
            - 0.03 * ev.get("sh_overlap", 0.0) - 0.002 * ev.get("pingpongs_per_battle", 0.0)
            - 0.1 * ev["parcel_errors"]
        )
        ev_s = {k: v for k, v in ev.items() if k != "by_map"}
        _save_op(work_dir / "latest.pt", copy.deepcopy(opt.state_dict()), n_upds, {"round": "final_flush", "eval": ev_s, "score": sc})
        if sc > best_score and ev["parcel_errors"] == 0 and ev["contact_rate"] >= 0.50:
            best_score = sc
            best_sd = copy.deepcopy(op_net.state_dict())
            best_opt_sd = copy.deepcopy(opt.state_dict())
            best_upd = n_upds
            _save_op(out_dir / "best.pt", best_opt_sd, best_upd, {"round": "final_flush", "eval": ev_s, "score": sc})
        print(f"  [OP EVAL FINAL {args.eval_horizon_s}s] score={sc:+.4f} {json.dumps(ev_s)}", flush=True)

    op_net.load_state_dict(best_sd)
    conf_ev = _eval_with_parcel_check(
        op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
        seed=99107, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, opponents=opp_pool,
    )
    conf_s = {k: v for k, v in conf_ev.items() if k != "by_map"}
    print(f"  [OP CONFIRM FRESH-SEED 99107] {json.dumps(conf_s)}", flush=True)
    _save_op(
        out_dir / "final.pt", best_opt_sd, best_upd,
        {"best_score": best_score, "confirm_eval": conf_s, "elapsed_s": round(time.time() - t0, 1)},
    )
    print(f"=== OPERATIVE CF LAB DONE (best_score={best_score:+.4f}, saved {out_dir / 'final.pt'}) ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("probe", "train"), default="probe")
    ap.add_argument("--init", default="weights/operative/hybrid_v7/final.pt")
    ap.add_argument("--ref", default="")
    ap.add_argument("--tactic", default="weights/tactic/s4_rl_p5/final.pt")
    ap.add_argument("--strat-pool", default="tmp/night_0712/strat_pool_v6_mix.json")
    ap.add_argument("--out", default="weights/operative/hybrid_v8_cf")
    ap.add_argument("--work", default="tmp/branch_0812/op_cf")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--battles", type=int, default=64)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--snap-secs", default="45,105,165")
    ap.add_argument("--rollout-s", type=int, default=270)
    ap.add_argument("--short-s", type=int, default=90)
    ap.add_argument("--hold-ticks", type=int, default=2)
    ap.add_argument("--w-short", type=float, default=0.20)
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--temp-awr", type=float, default=0.14)
    ap.add_argument("--opponents", default="ai_train,human_train,nearest,flank_hunter")
    ap.add_argument("--confirm-seeds", type=int, default=4)
    ap.add_argument("--crisis-frac", type=float, default=0.50)
    ap.add_argument("--cell-sigma", type=float, default=0.85)
    ap.add_argument("--pure-outcome", action="store_true")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--update-every", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-battles", type=int, default=128)
    ap.add_argument("--eval-horizon-s", type=int, default=900)
    ap.add_argument("--skip-start-eval", action="store_true")
    ap.add_argument("--base-score", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.06)
    ap.add_argument("--anchor-kl-w", type=float, default=0.50)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--rollback-drop", type=float, default=0.04)
    ap.add_argument("--minutes", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=70101)
    args = ap.parse_args()

    if args.mode == "probe":
        run_probe(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
