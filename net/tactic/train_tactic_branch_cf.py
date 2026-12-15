"""Counterfactual Branching Discovery Lab ("Лаборатория веток" / VinePPO-CRN) for TacticNet3.

Astra-audited, zero-crutches counterfactual credit assignment on top of the Hybrid v7 stack:
  1. Collects diverse mid-battle turning-point snapshots (`B=64` real 20v20 battles across maps,
     sides, opponents, Strategist v7 plans, and all three operative-cycle phases mod 15s: 0/5/10).
  2. Picks snapshots where one active group `g_sel` (shooters, melee, or lord) faces a genuine
     per-unit multi-option choice (`max_open_unit >= 2` or melee attack with open LEFT/RIGHT flank).
  3. Clones `8 snapshots x K=8 branches = B=64` (reusing cached Triton `B=64` kernel!) with
     IDENTICAL `BATTLE_ID` (Common Random Numbers / CRN):
       - Branch 0: greedy control (exact current policy).
       - Branches 1..7: 100% legal live-walk counterfactual perturbations ONLY on group `g_sel`
         (recomputing exact slot logits on the LIVE `OR.Walk(fx)` state after every earlier slot!).
  4. Captures ACTUAL POST-EXECUTION orders `(skill, tgt, approach)` from `engine.tac` AFTER
     `tick_tactic` (`OR.fill_default`, `OR.masks`, `MOVE_FRAME`, `saved_prev`), deduplicates
     branches by actual executed behavior, and ONLY trains units whose executed action matches
     the counterfactual request!
  5. Rolls all 64 branches forward `+rollout_s` (240..300s or battle end), scoring frozen short-term
     (`+60s` trade delta) + long-term (final trade + win/loss + stall parity + frozen lord survival)
     relative to Control Branch 0: `adv_k = R_k - R_0`.
  6. Reinforces ONLY unique executed discoveries beating Control Branch 0 by `> margin` via
     head-separated Filtered AWR/MPO (separate `OrderPointer` and `SideHead` policy masks &
     denominators + smooth large-margin NLL damping + strict post-step KL anchor to `s4_rl_p5`).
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
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import chase as CH
from net.tactic import ckpt as TK
from net.tactic import heads as TH
from net.tactic import orders as OR
from net.tactic import pin as PN
from net.tactic import rows as RW
from net.tactic import train_hybrid_tactic_ppo as TAC_T
from net.unit import scripts as SC
from sim import battle as sim_battle


def _unit_bucket(rows_r: torch.Tensor, g_row_r: torch.Tensor, head_r: torch.Tensor) -> Optional[str]:
    RI = RW.RI
    h_idx = head_r.nonzero(as_tuple=False)[:, 0].tolist()
    if not h_idx:
        return None
    n_sh = n_lord = n_mel = 0
    for g in h_idx:
        gr = int(g_row_r[g].item())
        if float(rows_r[gr, RI["p36"]].item()) > 0.5:
            n_lord += 1
        elif float(rows_r[gr, RI["p39"]].item()) > 0.5 or float(rows_r[gr, RI["p29"]].item()) > 1e-4:
            n_sh += 1
        else:
            n_mel += 1
    if n_lord > 0 and n_sh == 0 and n_mel == 0:
        return "lord"
    if n_sh > 0 and n_mel == 0:
        return "shooter"
    if n_mel > 0:
        return "melee"
    return "shooter" if n_sh > 0 else "lord"


def _enemy_role_tag(rows_rk: torch.Tensor) -> str:
    RI = RW.RI
    if float(rows_rk[RI["p36"]].item()) > 0.5:
        return "lord"
    if float(rows_rk[RI["p39"]].item()) > 0.5 or float(rows_rk[RI["p29"]].item()) > 1e-4:
        if float(rows_rk[RI["p55"]].item()) < 0.5 and float(rows_rk[RI["p29"]].item()) >= 0.39:
            return "sniper"
        return "shooter"
    if float(rows_rk[RI["m"]].item()) > 0.5:
        return "melee_eng"
    return "melee_free"


class InspectHeadPlayer(PN.NetPlayer):
    """Greedy NetPlayer recording `(b, g)` groups with genuine per-unit choices on the last tick."""

    def __init__(self, net: TH.TacticNet3, G_groups: int):
        super().__init__(net, greedy=True)
        self.G_groups = int(G_groups)
        self.last_candidates: Dict[int, List[Dict[str, Any]]] = {}

    def __call__(self, v):
        res = super().__call__(v)
        o = self.last
        fx = v.fx
        rows = fx.rr["rows"]
        lg = o["logits"]  # [R, G_u, 1+K]
        k_ch = o["k"]     # [R, G_u]
        head = o["head"]  # [R, G_u]
        v_row = getattr(v, "row", v.idx)

        cands: Dict[int, List[Dict[str, Any]]] = {}
        R = int(fx.R)
        for i in range(R):
            h_i = head[i]
            if not bool(h_i.any()):
                continue
            bucket = _unit_bucket(rows[i], fx.g_row[i], h_i)
            if bucket is None:
                continue
            open_en_mask = (lg[i, :, 1:] > (TH.NEG * 0.5)) & h_i[:, None]
            n_open_per_u = open_en_mask.sum(dim=-1)
            max_open_unit = int(n_open_per_u.max().item())
            n_head = int(h_i.sum().item())
            n_att = int((h_i & (k_ch[i] >= 0)).sum().item())
            max_crisis = 0.0
            if getattr(fx, "shooter_screen_open", False) and getattr(fx, "screen_crisis_base", None) is not None:
                cb_i = fx.screen_crisis_base[i]
                if bool(open_en_mask.any()):
                    max_crisis = float(torch.where(open_en_mask, cb_i, torch.zeros_like(cb_i)).max().item())
            is_scr_crisis = max_crisis >= 0.20
            # Genuine per-unit choice: >=2 open enemies on >=1 unit, OR melee attack with SideHead,
            # OR single-threat crisis with open NULL option!
            null_open = bool(((lg[i, :, 0] > (TH.NEG * 0.5)) & h_i).any().item())
            ok_choice = (
                (max_open_unit >= 2)
                or (bucket == "melee" and n_att >= 1 and max_open_unit >= 1)
                or (is_scr_crisis and max_open_unit >= 1 and null_open)
            )
            if not ok_choice:
                continue
            row_id = int(v_row[i].item())
            bi = row_id // self.G_groups
            gi = row_id % self.G_groups
            cands.setdefault(bi, []).append({
                "bi": bi,
                "gi": gi,
                "bucket": bucket,
                "n_head": n_head,
                "n_att": n_att,
                "max_open_unit": max_open_unit,
                "max_crisis": round(max_crisis, 3),
                "is_screen_crisis": is_scr_crisis,
                "lookback_hit": False,
            })
        self.last_candidates = cands
        return res


def _diverse_enemy_pool(
    rows_i: torch.Tensor,
    open_union: torch.Tensor,
    fx_i: OR.Facts,
    g_head_idx: List[int],
    rng: random.Random,
) -> List[int]:
    """Build a diverse, role-spanning ordered list of legal enemy rows (unbiased random role permutation)."""
    open_ks = open_union.nonzero(as_tuple=False)[:, 0].tolist()
    if not open_ks:
        return []
    g_t = torch.tensor(g_head_idx, dtype=torch.long, device=rows_i.device)
    mean_d = fx_i.g_dist[0, g_t][:, open_ks].mean(dim=0)
    RI = RW.RI
    by_role: Dict[str, List[Tuple[float, int]]] = {}
    for idx_pos, ki in enumerate(open_ks):
        tag = _enemy_role_tag(rows_i[ki])
        d_val = float(mean_d[idx_pos].item())
        by_role.setdefault(tag, []).append((d_val, ki))
    for tag in by_role:
        by_role[tag].sort(key=lambda t: t[0])

    # Randomize role order per snapshot (zero fixed-role selection bias!)
    role_order = ["sniper", "shooter", "lord", "melee_eng", "melee_free"]
    rng.shuffle(role_order)
    diverse: List[int] = []
    seen = set()
    for depth in range(4):
        for tag in role_order:
            lst = by_role.get(tag)
            if lst and depth < len(lst):
                ki = lst[depth][1]
                if ki not in seen:
                    diverse.append(ki)
                    seen.add(ki)
    # Include lowest-HP open enemy if not already present
    hp_vals = [(float(rows_i[ki, RI["hp"]].item()), ki) for ki in open_ks]
    hp_vals.sort(key=lambda t: t[0])
    for _, ki in hp_vals:
        if ki not in seen:
            diverse.append(ki)
            seen.add(ki)
            break
    for ki in open_ks:
        if ki not in seen:
            diverse.append(ki)
            seen.add(ki)
    return diverse


def _live_slot_logits(
    g: int,
    enc_1: Dict[str, Any],
    fx_1: OR.Facts,
    pointer: Any,
    op: torch.Tensor,
    pr: torch.Tensor,
    head_g: torch.Tensor,
    extra_pair: Optional[torch.Tensor],
    use_chase: bool,
    sv_cached: Optional[torch.Tensor],
    ir_cached: Optional[torch.Tensor],
    ctx_dhp: Optional[torch.Tensor],
    ctx_dmp: Optional[torch.Tensor],
    ctx_prev_row: Optional[torch.Tensor],
    ctx_prev_age: Optional[torch.Tensor],
    ctx_open_mode: bool,
    own_lord_obs: Optional[torch.Tensor],
    own_lord_gap_k: Optional[torch.Tensor],
    own_lord_dist_k: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute exact live `[1+K]` pointer logits for slot `g` via unified `TH.slot_logits_for_g` (1:1 with live & PPO!)."""
    head_full = torch.zeros((1, fx_1.G), dtype=torch.bool, device=head_g.device)
    head_full[:, g] = head_g
    lg = TH.slot_logits_for_g(
        pointer, enc_1, fx_1, g, op, pr,
        head=head_full, extra_pair=extra_pair, use_chase=use_chase,
        sv_cached=sv_cached, ir_cached=ir_cached,
        ctx_dhp=ctx_dhp, ctx_dmp=ctx_dmp,
        ctx_prev_row=ctx_prev_row, ctx_prev_age=ctx_prev_age,
        ctx_open_mode=ctx_open_mode,
        own_lord_obs=own_lord_obs, own_lord_gap_k=own_lord_gap_k, own_lord_dist_k=own_lord_dist_k,
    )
    lg = torch.where(head_g[:, None], lg, torch.full_like(lg, TH.NEG))
    lg[:, 0] = torch.where(head_g, lg[:, 0], torch.zeros_like(lg[:, 0]))
    return lg[0]  # [1 + K]


def _pick_valid_argmax(lg_g: torch.Tensor, op: torch.Tensor) -> int:
    """Safely pick argmax over strictly legal entries (respecting live `op` and masked `null`)."""
    valid = torch.cat([lg_g[:1] > (TH.NEG * 0.5), op & (lg_g[1:] > (TH.NEG * 0.5))], dim=0)
    if not bool(valid.any()):
        return -1
    masked = torch.where(valid, lg_g, torch.full_like(lg_g, TH.NEG))
    c_g = int(masked.argmax().item())
    if c_g > 0 and bool(op[c_g - 1].item()):
        return c_g - 1
    return -1


def _pick_adaptive_sample(lg_g: torch.Tensor, op: torch.Tensor, gen: torch.Generator, boost_temp: float = 1.0) -> int:
    """Adaptive-temperature sampling over strictly legal options (breaks margin=15..28 overconfidence cleanly!)."""
    valid = torch.cat([lg_g[:1] > (TH.NEG * 0.5), op & (lg_g[1:] > (TH.NEG * 0.5))], dim=0)
    v_idx = valid.nonzero(as_tuple=False)[:, 0]
    if v_idx.numel() == 0:
        return -1
    if v_idx.numel() == 1:
        c_g = int(v_idx[0].item())
        return (c_g - 1) if (c_g > 0 and bool(op[c_g - 1].item())) else -1
    vals = lg_g[v_idx]
    spread = float((vals.max() - vals.min()).item())
    # Adaptive temperature scales with logit spread so top2/top3 actually get explored even when margin=15!
    temp = max(2.0, 0.45 * spread) * float(boost_temp)
    probs = F.softmax((vals - vals.max()) / temp, dim=0)
    sel = int(torch.multinomial(probs, 1, generator=gen).item())
    c_g = int(v_idx[sel].item())
    if c_g > 0 and bool(op[c_g - 1].item()):
        return c_g - 1
    return -1


def _sample_row_perturbation(
    branch_k: int,
    bucket: str,
    enc_1: Dict[str, Any],
    fx_1: OR.Facts,
    net: TH.TacticNet3,
    k_greedy_1: torch.Tensor,
    ap_greedy_1: torch.Tensor,
    head_1: torch.Tensor,
    rng_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Generate a 100% legal counterfactual `(k_alt [1, G], ap_alt [1, G], tag)` recomputing LIVE logits per slot."""
    dev = k_greedy_1.device
    G_u = int(k_greedy_1.shape[1])
    head_idx = head_1[0].nonzero(as_tuple=False)[:, 0].tolist()
    if branch_k == 0 or not head_idx:
        return k_greedy_1.clone(), ap_greedy_1.clone(), "ctrl_greedy"

    # Mirror TH.choose_orders auxiliary context setup on 1-row `fx_1`
    has_side = hasattr(net, "side")
    extra_pair = getattr(fx_1, "extra_pair", None)
    use_chase = getattr(fx_1, "chase_on", False) and ("rows" in enc_1)
    sv_cached = enc_1.get("sv") if use_chase else None
    if use_chase and sv_cached is None:
        sv_cached = CH.strategic_value_from_rows(enc_1["rows"], mask=enc_1.get("mask"))
    ir_cached = (
        CH.router_mask(enc_1["rows"], mask=enc_1.get("mask"))[:, None, :]
        if use_chase else None
    )
    ctx_dhp = getattr(fx_1, "ctx_dhp", None)
    ctx_dmp = getattr(fx_1, "ctx_dmp", None)
    ctx_prev_row = None
    ctx_prev_tgt = getattr(fx_1, "ctx_prev_tgt", None)
    if ctx_prev_tgt is not None:
        ctx_prev_row = fx_1.row_of_slot(ctx_prev_tgt)
    ctx_prev_age = getattr(fx_1, "ctx_prev_age", None)
    ctx_open_mode = bool(getattr(fx_1, "ctx_open", False))
    lr_on = bool(getattr(fx_1, "lord_rescue_open", False))
    own_lord_obs = getattr(fx_1, "own_lord_obs", None) if lr_on else None
    own_lord_gap_k = getattr(fx_1, "own_lord_gap_k", None) if lr_on else None
    own_lord_dist_k = getattr(fx_1, "own_lord_dist_k", None) if lr_on else None

    rows_i = enc_1["rows"][0]
    w0 = OR.Walk(fx_1)
    open_union = torch.zeros(fx_1.K, dtype=torch.bool, device=dev)
    for g in head_idx:
        open_union = open_union | w0.open(g)[0]
    py_rng = random.Random(int(rng_seed) * 37 + 11)
    diverse_e = _diverse_enemy_pool(rows_i, open_union, fx_1, head_idx, py_rng)
    greedy_set = set(int(k_greedy_1[0, g].item()) for g in head_idx if int(k_greedy_1[0, g].item()) >= 0)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(rng_seed) & 0x7FFFFFFF)

    k_out = torch.full_like(k_greedy_1, -1)
    ap_out = torch.zeros_like(ap_greedy_1)
    w = OR.Walk(fx_1)
    tag = f"b{branch_k}"

    def _slot_lg(g_i: int, op_1: torch.Tensor, pr_1: torch.Tensor) -> torch.Tensor:
        return _live_slot_logits(
            g_i, enc_1, fx_1, net.ptr, op_1, pr_1, head_1[:, g_i],
            extra_pair, use_chase, sv_cached, ir_cached,
            ctx_dhp, ctx_dmp, ctx_prev_row, ctx_prev_age, ctx_open_mode,
            own_lord_obs, own_lord_gap_k, own_lord_dist_k,
        )

    # Shooter-screening crisis counterfactual branches (Branches 1/2/3 when an active open shooter threat exists!):
    #   Branch 1 (`screen_intercept_1`): 1 nearest free unit intercepts/shoots the top shooter threat
    #   Branch 2 (`screen_intercept_2`): up to 2 units (or all shooters in group) focus the top shooter threat
    #   Branch 3 (`screen_ignore_alt`):  explicit "do NOT rescue — hit highest-value non-threat / hold" control!
    top_threat_k = -1
    if getattr(fx_1, "shooter_screen_open", False) and getattr(fx_1, "screen_crisis_base", None) is not None:
        cb_0 = fx_1.screen_crisis_base[0]                                         # [G_u, K]
        g_t = torch.tensor(head_idx, dtype=torch.long, device=dev)
        max_cb_k = cb_0[g_t].max(dim=0).values                                    # [K]
        max_cb_open = torch.where(open_union, max_cb_k, torch.zeros_like(max_cb_k))
        best_val = float(max_cb_open.max().item())
        if best_val >= 0.15:
            top_threat_k = int(max_cb_open.argmax().item())

    if top_threat_k >= 0 and branch_k in (1, 2, 3):
        if branch_k in (1, 2):
            # Rank head units by distance to top_threat_k so Branch 1 picks the single closest interceptor
            d_to_th = [(float(fx_1.g_dist[0, g, top_threat_k].item()), g) for g in head_idx]
            d_to_th.sort(key=lambda t: t[0])
            n_assign = 1 if branch_k == 1 else (len(head_idx) if bucket == "shooter" else min(2, len(head_idx)))
            assigned_g = set(g for _, g in d_to_th[:n_assign])
            tag = "screen_intercept_1" if branch_k == 1 else "screen_intercept_2"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                if g in assigned_g and bool(op[top_threat_k].item()) and float(lg_g[top_threat_k + 1].item()) > (TH.NEG * 0.5):
                    pick_k = top_threat_k
                else:
                    pick_k = _pick_valid_argmax(lg_g, op)
                k_out[0, g] = pick_k
                ap_out[0, g] = 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item())
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([0], device=dev, dtype=torch.long))
            return k_out, ap_out, tag
        else:
            # Branch 3: explicit "do NOT rescue top_threat_k — pick best alternative legal target or HOLD"
            tag = "screen_ignore_alt"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                op_no_th = op.clone()
                op_no_th[top_threat_k] = False
                if bool(op_no_th.any()) or float(lg_g[0].item()) > (TH.NEG * 0.5):
                    pick_k = _pick_valid_argmax(lg_g, op_no_th)
                else:
                    pick_k = _pick_valid_argmax(lg_g, op)
                k_out[0, g] = pick_k
                ap_out[0, g] = 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item())
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([0], device=dev, dtype=torch.long))
            return k_out, ap_out, tag

    if bucket in ("shooter", "lord"):
        alt_targets = [e for e in diverse_e if e not in greedy_set] + [e for e in diverse_e if e in greedy_set]
        if 1 <= branch_k <= 5 and (branch_k - 1) < len(alt_targets):
            focus_e = alt_targets[branch_k - 1]
            e_tag = _enemy_role_tag(rows_i[focus_e])
            tag = f"focus_{e_tag}"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                if bool(op[focus_e].item()) and float(lg_g[focus_e + 1].item()) > (TH.NEG * 0.5):
                    pick_k = focus_e
                else:
                    pick_k = _pick_valid_argmax(lg_g, op)
                k_out[0, g] = pick_k
                ap_out[0, g] = 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item()), f"Illegal pick_k={pick_k}"
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([0], device=dev, dtype=torch.long))
        else:
            boost = 1.0 if branch_k == 6 else 1.8
            tag = f"adapt_sample_{boost:.1f}"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                pick_k = _pick_adaptive_sample(lg_g, op, gen, boost_temp=boost)
                k_out[0, g] = pick_k
                ap_out[0, g] = 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item()), f"Illegal pick_k={pick_k}"
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([0], device=dev, dtype=torch.long))
    else:
        # MELEE group: live-walk counterfactual testing of SideHead flanks + alternative legal targets!
        if branch_k in (1, 2):
            forced_ap = OR.LEFT if branch_k == 1 else OR.RIGHT
            tag = "flank_L_same" if branch_k == 1 else "flank_R_same"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                gk = int(k_greedy_1[0, g].item())
                if gk >= 0 and bool(op[gk].item()) and float(lg_g[gk + 1].item()) > (TH.NEG * 0.5):
                    pick_k = gk
                elif bool(op.any()):
                    op_v = op & (lg_g[1:] > (TH.NEG * 0.5))
                    if bool(op_v.any()):
                        pick_k = int(torch.where(op_v, lg_g[1:], torch.full_like(lg_g[1:], TH.NEG)).argmax().item())
                    else:
                        pick_k = -1
                else:
                    pick_k = -1
                k_out[0, g] = pick_k
                ap_out[0, g] = forced_ap if (pick_k >= 0 and has_side) else 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item())
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([int(ap_out[0, g].item())], device=dev, dtype=torch.long))
        elif branch_k in (3, 4, 5):
            forced_ap = OR.FRONT if branch_k == 3 else (OR.LEFT if branch_k == 4 else OR.RIGHT)
            tag = {3: "alt_tgt_F", 4: "alt_tgt_L", 5: "alt_tgt_R"}[branch_k]
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                gk = int(k_greedy_1[0, g].item())
                op_v = op & (lg_g[1:] > (TH.NEG * 0.5))
                op_alt = op_v.clone()
                if gk >= 0:
                    op_alt[gk] = False
                if bool(op_alt.any()):
                    pick_k = int(torch.where(op_alt, lg_g[1:], torch.full_like(lg_g[1:], TH.NEG)).argmax().item())
                elif gk >= 0 and bool(op_v[gk].item()):
                    pick_k = gk
                elif bool(op_v.any()):
                    pick_k = int(torch.where(op_v, lg_g[1:], torch.full_like(lg_g[1:], TH.NEG)).argmax().item())
                else:
                    pick_k = -1
                k_out[0, g] = pick_k
                ap_out[0, g] = forced_ap if (pick_k >= 0 and has_side) else 0
                if pick_k >= 0:
                    assert bool(op[pick_k].item())
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([int(ap_out[0, g].item())], device=dev, dtype=torch.long))
        elif branch_k == 6:
            # Test holding (`null` when legal under hold) OR engaging best open enemy when greedy held!
            n_greed_att = sum(1 for g in head_idx if int(k_greedy_1[0, g].item()) >= 0)
            if n_greed_att > 0:
                tag = "hold_null"
            else:
                tag = "engage_best"
                for g in range(G_u):
                    op_1 = w.open(g)
                    op = op_1[0]
                    if not bool(head_1[0, g].item()):
                        continue
                    pr_1 = fx_1.pair(g, w.count)
                    lg_g = _slot_lg(g, op_1, pr_1)
                    op_v = op & (lg_g[1:] > (TH.NEG * 0.5))
                    if bool(op_v.any()):
                        pick_k = int(torch.where(op_v, lg_g[1:], torch.full_like(lg_g[1:], TH.NEG)).argmax().item())
                        k_out[0, g] = pick_k
                        ap_out[0, g] = 0
                        w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                               torch.tensor([True], device=dev, dtype=torch.bool),
                               approach=torch.tensor([0], device=dev, dtype=torch.long))
        else:
            tag = "joint_adapt"
            for g in range(G_u):
                op_1 = w.open(g)
                op = op_1[0]
                if not bool(head_1[0, g].item()):
                    continue
                pr_1 = fx_1.pair(g, w.count)
                lg_g = _slot_lg(g, op_1, pr_1)
                pick_k = _pick_adaptive_sample(lg_g, op, gen, boost_temp=1.2)
                k_out[0, g] = pick_k
                if pick_k >= 0 and has_side:
                    ap_pick = int(torch.randint(0, 3, (1,), generator=gen, device=dev).item())
                    ap_out[0, g] = ap_pick
                if pick_k >= 0:
                    assert bool(op[pick_k].item())
                    w.give(g, torch.tensor([pick_k], device=dev, dtype=torch.long),
                           torch.tensor([True], device=dev, dtype=torch.bool),
                           approach=torch.tensor([int(ap_out[0, g].item())], device=dev, dtype=torch.long))

    return k_out, ap_out, tag


class CounterfactualTacticPlayer(PN.NetPlayer):
    """Applies live-walk counterfactual interventions on `(b, g_sel)` strictly at `sec_fork`."""

    def __init__(
        self,
        net: TH.TacticNet3,
        G_groups: int,
        sec_fork: int,
        branch_plan: Dict[int, Dict[str, Any]],
        seed: int = 0,
    ):
        super().__init__(net, greedy=True)
        self.G_groups = int(G_groups)
        self.sec_fork = int(sec_fork)
        self.branch_plan = branch_plan
        self.seed = int(seed)
        self.snap_inputs: Dict[int, Dict[str, Any]] = {}
        self.branch_actions: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.fork_fired: bool = False

    def __call__(self, v):
        if int(round(float(v.now))) != self.sec_fork:
            return super().__call__(v)

        self.fork_fired = True
        fx = v.fx
        fr = v.frames()
        v_row = getattr(v, "row", v.idx)

        with torch.no_grad():
            is_v3 = hasattr(self.net, "side")
            x_in = TH.net_inputs3(v) if is_v3 else TH.net_inputs(v)
            o_inp = self.net.enc.inp(v.inp)
            cached_full = {
                "o_cards": o_inp["cards"],
                "o_mask": o_inp["mask"],
                "o_slot": o_inp["slot"],
                "o_map_vec": o_inp["map_vec"],
                "o_numbers": o_inp["numbers"],
                "rows": v.inp["rows"],
                "edge_k": v.inp.get("edge_k"),
                "order": v.command,
                "cols": x_in["cols"],
                "own": x_in["own"],
                "g_row": x_in["g_row"],
                "g_on": x_in["g_on"],
                "s2": x_in.get("s2"),
            }
            enc = TAC_T.encode_cached(self.net.enc, cached_full)
            o = TH.choose_orders(enc, fx, self.net.ptr, greedy=True, side=getattr(self.net, "side", None))

            k_out = o["k"].clone()
            ap_out = o["approach"].clone() if "approach" in o else torch.zeros_like(k_out)
            head = o["head"]
            R = int(fx.R)
            dev = k_out.device

            for i in range(R):
                row_id = int(v_row[i].item())
                bi = row_id // self.G_groups
                gi = row_id % self.G_groups
                plan = self.branch_plan.get(bi)
                if plan is None or gi != int(plan["gi"]):
                    continue
                snap_id = int(plan["snap_id"])
                bk = int(plan["branch_k"])
                bucket = str(plan["bucket"])

                idx1 = torch.tensor([i], dtype=torch.long, device=dev)
                fx_1 = TAC_T._slice_fx(fx, idx1, to_cpu=False)
                enc_1 = {
                    "cards": enc["cards"][i:i + 1],
                    "summary": enc["summary"][i:i + 1],
                    "mask": enc["mask"][i:i + 1],
                    "slot": enc["slot"][i:i + 1],
                    "own": enc["own"][i:i + 1],
                    "rows": enc["rows"][i:i + 1],
                }
                if "sv" in enc:
                    enc_1["sv"] = enc["sv"][i:i + 1]
                if "edge_k" in enc:
                    enc_1["edge_k"] = enc["edge_k"][i:i + 1]

                k_g1 = k_out[i:i + 1]
                ap_g1 = ap_out[i:i + 1]
                h_1 = head[i:i + 1]

                if bk == 0:
                    cached_1 = {
                        ck: TAC_T._slice_tensor_or_obj(cv, idx1, R, to_cpu=True)
                        for ck, cv in cached_full.items()
                    }
                    self.snap_inputs[snap_id] = {
                        "cached": cached_1,
                        "fx": TAC_T._slice_fx(fx, idx1, to_cpu=True),
                        "head": h_1.detach().cpu(),
                        "my_slots": fx.my[i].detach().cpu(),
                        "bucket": bucket,
                        "gi": gi,
                    }

                k_alt, ap_alt, tag = _sample_row_perturbation(
                    bk, bucket, enc_1, fx_1, self.net, k_g1, ap_g1, h_1,
                    rng_seed=self.seed * 997 + snap_id * 31 + bk,
                )
                k_out[i] = k_alt[0]
                ap_out[i] = ap_alt[0]
                req_tgt_slots = torch.where(k_alt >= 0, fx_1.slot_of_row(k_alt), torch.full_like(k_alt, -1))
                self.branch_actions[(snap_id, bk)] = {
                    "bi": bi,
                    "gi": gi,
                    "k": k_alt.detach().cpu(),
                    "ap": ap_alt.detach().cpu(),
                    "req_tgt_slots": req_tgt_slots.detach().cpu(),
                    "tag": tag,
                }

        att = k_out >= 0
        kc = k_out.clamp(min=0)
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(k_out), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kc[..., None])[..., 0], v.order["side"])
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        cause = PN.pinned(fx, touch=self.touch) & (fx.mt >= 2)
        cause = torch.where(att, torch.where(cause.gather(1, kc), 1, 3), 0)
        self.last_tags = {"cause": cause, "u": torch.full_like(tgt, -1), "cell": PN.cell(fx, tgt)}
        self.last = o
        res = PN._out(v, fr, skill, tgt, side)
        if "pos_action" in o:
            res["pos_action"] = o["pos_action"]
            res["pos_logits"] = o["pos_logits"]
        if "approach" not in o:
            return res
        ap = torch.where(att, ap_out, torch.zeros_like(ap_out))
        side = torch.where(ap > OR.FRONT, ap, side)
        self.last_tags["approach"] = ap
        res["side"] = side
        res["approach"] = ap
        return res


def _capture_post_exec(
    rollout: HS.HybridRollout,
    cf_player: CounterfactualTacticPlayer,
    n_real: int,
    K_branches: int,
) -> None:
    """Capture ACTUAL post-execution `(skill, tgt, approach)` from `engine.tac` after `OR.masks`, `_assault_fill`, `MOVE_FRAME`."""
    tac = rollout.engine.tac
    G_groups = int(tac.G)
    for s_idx in range(n_real):
        s_in = cf_player.snap_inputs.get(s_idx)
        if s_in is None:
            continue
        my_slots = s_in["my_slots"]  # [G_u]
        G_u = int(my_slots.shape[0])
        for bk in range(K_branches):
            ak = cf_player.branch_actions.get((s_idx, bk))
            if ak is None:
                continue
            r_idx = int(ak["bi"]) * G_groups + int(ak["gi"])
            ex_sk = torch.full((1, G_u), -1, dtype=torch.long)
            ex_tg = torch.full((1, G_u), -1, dtype=torch.long)
            ex_ap = torch.zeros((1, G_u), dtype=torch.long)
            for g in range(G_u):
                sl = int(my_slots[g].item())
                if sl >= 0:
                    ex_sk[0, g] = int(tac.skill[r_idx, sl].item())
                    ex_tg[0, g] = int(tac.tgt[r_idx, sl].item())
                    ex_ap[0, g] = int(tac.approach[r_idx, sl].item())
            ak["exec_skill"] = ex_sk
            ak["exec_tgt"] = ex_tg
            ak["exec_ap"] = ex_ap


def _exec_signature(ak: Dict[str, Any], head_1: torch.Tensor) -> Tuple[Tuple[int, int, int], ...]:
    """Canonical hashable execution signature over active `head` units for exact branch deduplication."""
    h_idx = head_1[0].nonzero(as_tuple=False)[:, 0].tolist()
    return tuple(
        (int(ak["exec_skill"][0, g].item()), int(ak["exec_tgt"][0, g].item()), int(ak["exec_ap"][0, g].item()))
        for g in h_idx
    )


def _select_balanced_snapshots(
    cands_by_b: Dict[int, List[Dict[str, Any]]],
    done_eff: torch.Tensor,
    n_pick: int,
    rng: random.Random,
    used_battles: set,
    screen_focus_frac: float = 0.0,
) -> List[Dict[str, Any]]:
    crisis_pools: Dict[str, List[Dict[str, Any]]] = {"melee": [], "shooter": [], "lord": []}
    pools: Dict[str, List[Dict[str, Any]]] = {"shooter": [], "melee": [], "lord": []}
    for bi, lst in cands_by_b.items():
        if bool(done_eff[bi].item()) or bi in used_battles:
            continue
        for item in lst:
            pools[item["bucket"]].append(item)
            if item.get("lookback_hit") or item.get("is_screen_crisis"):
                crisis_pools[item["bucket"]].append(item)

    # Pure random shuffle within each role bucket (prioritize lookback_hit within crisis pools)
    for bkt in pools:
        rng.shuffle(pools[bkt])
    for bkt in crisis_pools:
        rng.shuffle(crisis_pools[bkt])
        crisis_pools[bkt].sort(key=lambda x: (0 if x.get("lookback_hit") else 1, -float(x.get("max_crisis", 0.0))))

    picked: List[Dict[str, Any]] = []
    picked_b = set()

    # Phase A: reserve `screen_focus_frac` of unique snaps for real look-back / shooter-crisis moments!
    n_crisis_target = int(round(float(n_pick) * max(0.0, min(1.0, float(screen_focus_frac)))))
    if n_crisis_target > 0:
        c_order = ["melee", "shooter", "melee", "lord", "melee", "shooter"]
        rng.shuffle(c_order)
        for bkt in c_order:
            if len(picked) >= n_crisis_target:
                break
            for item in crisis_pools[bkt]:
                if item["bi"] not in picked_b:
                    picked.append(item)
                    picked_b.add(item["bi"])
                    break
        if len(picked) < n_crisis_target:
            c_rest = [x for bkt in ("melee", "shooter", "lord") for x in crisis_pools[bkt]]
            for item in c_rest:
                if len(picked) >= n_crisis_target:
                    break
                if item["bi"] not in picked_b:
                    picked.append(item)
                    picked_b.add(item["bi"])

    # Phase B: balanced random round-robin across shooter / melee / lord for remaining slots
    order = ["shooter", "melee", "shooter", "melee", "shooter", "melee", "lord", "melee"]
    rng.shuffle(order)
    for bkt in order:
        if len(picked) >= n_pick:
            break
        for item in pools[bkt]:
            if item["bi"] not in picked_b:
                picked.append(item)
                picked_b.add(item["bi"])
                break
    if len(picked) < n_pick:
        all_rest = [x for bkt in ("shooter", "melee", "lord") for x in pools[bkt]]
        rng.shuffle(all_rest)
        for item in all_rest:
            if len(picked) >= n_pick:
                break
            if item["bi"] not in picked_b:
                picked.append(item)
                picked_b.add(item["bi"])
    return picked


@torch.no_grad()
def collect_counterfactual_round(
    op_net,
    tac_net: TH.TacticNet3,
    P,
    device: str,
    *,
    sim_step,
    strat_pool: Optional[List[Dict[str, Any]]],
    seed: int,
    map_name: str,
    snap_secs: Sequence[int] = (60, 100, 140, 185),
    K_branches: int = 8,
    B_batch: int = 64,
    rollout_s: int = 240,
    short_s: int = 60,
    margin: float = 0.05,
    temp_awr: float = 0.12,
    w_short: float = 0.30,
    opp_pool: Sequence[str] = ("ai_train", "human_train", "nearest"),
    screen_focus_frac: float = 0.0,
    pure_outcome: bool = False,
    shuffle_pool: bool = False,
    strict_pool: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run 1 full counterfactual discovery round on `B_batch=64` battles across `snap_secs`
    (with optional hindsight look-back shooter-breakthrough tagging & pure-outcome scoring)."""
    assert B_batch % K_branches == 0
    snap_set = sorted(int(s) for s in snap_secs)
    assert all(s % 5 == 0 for s in snap_set), f"All snap_secs must be multiples of 5s tactic tick: {snap_set}"
    snaps_per_phase = B_batch // K_branches
    rng = random.Random(seed)
    c = ocfg()
    G_groups = int(c["groups"])

    spec = OP_T.build_stage4_batch(
        B_batch, 20, map_name, P, device, seed=seed, destroy_prob=-1.0,
        enemy_scripts_pool=tuple(opp_pool), pad_per_side=20, strat_pool=strat_pool,
        shuffle_pool=shuffle_pool, strict_pool=strict_pool,
    )
    insp = InspectHeadPlayer(tac_net, G_groups)
    base_rollout = HS.HybridRollout(
        spec, op_net, tac_net, P, device, greedy_op=True, greedy_tac=True,
        player_factory=lambda _net: insp,
    )

    # Hindsight look-back: when `screen_focus_frac > 0`, roll 45s past `max_snap_sec` to record exact seconds
    # `hit_secs[bi]` when an enemy actually reaches melee with our shooters, then look back [sec, sec+50s]!
    max_snap_sec = snap_set[-1]
    use_lookback = float(screen_focus_frac) > 0.0
    roll_until = (max_snap_sec + 45) if use_lookback else max_snap_sec
    raw_phases: List[Tuple[int, HS.HybridRollout, Dict[int, List[Dict[str, Any]]], torch.Tensor]] = []
    hit_secs_by_b: Dict[int, List[int]] = {}
    I_tr = OP_T.TR.I
    card_b = spec["card"]
    is_sh_card = OP_T.SG.is_missile_infantry(card_b)

    for sec in range(roll_until + 1):
        snap_before = None
        if sec in snap_set:
            snap_before = base_rollout.gather(list(range(B_batch)))
        done_eff = base_rollout.step_second(sim_step)
        if snap_before is not None:
            raw_phases.append((sec, snap_before, copy.deepcopy(insp.last_candidates), done_eff.clone()))
        if use_lookback and sec % 5 == 0:
            r_cur = base_rollout.seer.raw(base_rollout.st)
            own_sh_m = (
                (r_cur[..., I_tr["side"]].round().long() == 1)
                & (r_cur[..., I_tr["alive"]] > 0)
                & ~(r_cur[..., I_tr["r"]] > 0)
                & ~(r_cur[..., I_tr["s"]] > 0)
                & (r_cur[..., I_tr["m"]] > 0)
                & is_sh_card
            ).any(dim=1)
            for bi_h in own_sh_m.nonzero(as_tuple=False)[:, 0].tolist():
                hit_secs_by_b.setdefault(int(bi_h), []).append(sec)
        if bool(done_eff.all()):
            break

    # Tag look-back shooter breakthrough windows [sec, sec+50s] BEFORE selecting unique snapshots!
    queued_phases: List[Tuple[int, HS.HybridRollout, List[Dict[str, Any]], int]] = []
    used_battles: set = set()
    n_crisis_picked = 0
    n_lookback_picked = 0
    for sec, snap_before, cands_sec, done_sec in raw_phases:
        if use_lookback and hit_secs_by_b:
            for bi_c, lst_c in cands_sec.items():
                h_list = hit_secs_by_b.get(bi_c)
                if h_list and any(sec <= hs <= sec + 50 for hs in h_list):
                    for it_c in lst_c:
                        it_c["lookback_hit"] = True
        n_cand_b = sum(1 for bi in cands_sec if not bool(done_sec[bi].item()))
        picked = _select_balanced_snapshots(
            cands_sec, done_sec, snaps_per_phase, rng, used_battles,
            screen_focus_frac=float(screen_focus_frac),
        )
        if picked:
            for p_it in picked:
                used_battles.add(p_it["bi"])
                if p_it.get("lookback_hit") or p_it.get("is_screen_crisis"):
                    n_crisis_picked += 1
                if p_it.get("lookback_hit"):
                    n_lookback_picked += 1
            queued_phases.append((sec, snap_before, picked, n_cand_b))

    discoveries: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    stats_by_bucket: Dict[str, Dict[str, Any]] = {}
    stats_by_tag: Dict[str, Dict[str, Any]] = {}
    phase_diag: List[Dict[str, Any]] = []
    all_best_adv: List[float] = []
    all_unique_advs: List[float] = []
    n_snaps_total = 0
    n_snaps_beat = 0
    n_snaps_beat_010 = 0
    n_unique_exec = 0
    n_total_alt = 0

    for phase_i, (sec_fork, snap_before, picked, n_cand_b) in enumerate(queued_phases):
        n_real = len(picked)
        padded = list(picked)
        while len(padded) < snaps_per_phase:
            padded.append(picked[len(padded) % n_real])

        idx_list: List[int] = []
        branch_plan: Dict[int, Dict[str, Any]] = {}
        for s_idx, p_it in enumerate(padded):
            for bk in range(K_branches):
                b_new = s_idx * K_branches + bk
                idx_list.append(int(p_it["bi"]))
                branch_plan[b_new] = {
                    "snap_id": s_idx,
                    "branch_k": bk,
                    "gi": int(p_it["gi"]),
                    "bucket": str(p_it["bucket"]),
                }

        cf_player = CounterfactualTacticPlayer(
            tac_net, G_groups, sec_fork=sec_fork, branch_plan=branch_plan,
            seed=seed * 13 + phase_i * 7,
        )
        cf_rollout = snap_before.gather(
            idx_list,
            tac_net=tac_net,
            player_factory=lambda _net: cf_player,
            greedy_tac=True,
            greedy_op=True,
        )
        trade_fork = BR.trade_score(cf_rollout.st, cf_rollout.st_root).clone()
        trade_short = None
        captured_exec = [False]

        def _post_tac(r_obj: HS.HybridRollout, _raw: torch.Tensor) -> None:
            if not captured_exec[0] and r_obj.sec == sec_fork:
                _capture_post_exec(r_obj, cf_player, n_real, K_branches)
                captured_exec[0] = True

        for step_k in range(rollout_s):
            done_cf = cf_rollout.step_second(sim_step, post_tactic_hook=_post_tac if step_k == 0 else None)
            if step_k + 1 == short_s:
                cur_tr = BR.trade_score(cf_rollout.st, cf_rollout.st_root)
                tr_at_short = torch.where(cf_rollout.term_paid, cf_rollout.term_trade, cur_tr)
                trade_short = tr_at_short - trade_fork
            if bool(done_cf.all()):
                break
        if trade_short is None:
            cur_tr = BR.trade_score(cf_rollout.st, cf_rollout.st_root)
            tr_at_short = torch.where(cf_rollout.term_paid, cf_rollout.term_trade, cur_tr)
            trade_short = tr_at_short - trade_fork

        out = cf_rollout.finalize_outcome(win_bonus=1.5, stall_pen=0.85, timeout_on_horizon=False)
        # Pure battle outcome (`pure_outcome=True`: strictly trade + win/loss bonus, zero auxiliary shaping!)
        r_long = out["trade"] + 0.30 * out["bonus"] + (0.0 if pure_outcome else 0.08 * out["lord_up"].float())
        r_tot = float(w_short) * trade_short + r_long

        p_unique = 0
        p_beat = 0
        for s_idx in range(n_real):
            s_in = cf_player.snap_inputs.get(s_idx)
            a0 = cf_player.branch_actions.get((s_idx, 0))
            if s_in is None or a0 is None or "exec_tgt" not in a0:
                continue
            n_snaps_total += 1
            bkt = s_in["bucket"]
            head_1 = s_in["head"]
            b_st = stats_by_bucket.setdefault(bkt, {"snaps": 0, "beat": 0, "beat_010": 0, "best_advs": [], "uniq_advs": []})
            b_st["snaps"] += 1

            base_b = s_idx * K_branches
            r0 = float(r_tot[base_b].item())
            k0, ap0 = a0["k"], a0["ap"]
            sig0 = _exec_signature(a0, head_1)
            seen_sigs = {sig0}

            winners: List[Dict[str, Any]] = []
            best_adv = 0.0
            best_tag = "ctrl_greedy"
            flank_lost_max = 0.0
            flank_lost_mask = torch.zeros_like(head_1)

            for bk in range(1, K_branches):
                ak = cf_player.branch_actions.get((s_idx, bk))
                if ak is None or "exec_tgt" not in ak:
                    continue
                n_total_alt += 1
                sig_k = _exec_signature(ak, head_1)
                if sig_k in seen_sigs:
                    # Either matched control after `_assault_fill`/`OR.masks` OR duplicated another branch -> skip!
                    continue
                seen_sigs.add(sig_k)
                n_unique_exec += 1
                p_unique += 1

                kk, apk, tag = ak["k"], ak["ap"], ak["tag"]
                req_tg = ak["req_tgt_slots"]
                ex_sk, ex_tg, ex_ap = ak["exec_skill"], ak["exec_tgt"], ak["exec_ap"]
                ex_sk0, ex_tg0, ex_ap0 = a0["exec_skill"], a0["exec_tgt"], a0["exec_ap"]

                # Per-unit representable execution match: ONLY supervise units where actual executed order == requested!
                req_is_att = kk >= 0
                ptr_exec_ok = torch.where(
                    req_is_att,
                    (ex_sk == SC.ATTACK) & (ex_tg == req_tg),
                    (ex_sk != SC.ATTACK) & (ex_tg < 0),
                )
                ptr_diff_g = head_1 & (kk != k0) & ((ex_tg != ex_tg0) | (ex_sk != ex_sk0)) & ptr_exec_ok
                side_exec_ok = req_is_att & (ex_sk == SC.ATTACK) & (ex_tg == req_tg) & (ex_ap == apk)
                side_diff_g = head_1 & (bkt == "melee") & (apk != ap0) & (ex_ap != ex_ap0) & side_exec_ok

                rk = float(r_tot[base_b + bk].item())
                adv_k = rk - r0
                all_unique_advs.append(adv_k)
                b_st["uniq_advs"].append(adv_k)

                t_st = stats_by_tag.setdefault(tag, {"n": 0, "beat": 0, "adv_sum": 0.0, "max_adv": -9.0})
                t_st["n"] += 1
                t_st["adv_sum"] += adv_k
                if adv_k > t_st["max_adv"]:
                    t_st["max_adv"] = adv_k

                # Contrastive SideHead evidence: when a same-target flank (LEFT/RIGHT) LOST to control FRONT,
                # record that FRONT genuinely outperformed flanking in this geometry!
                if bkt == "melee" and adv_k < -0.02 and bool(side_diff_g.any()) and not bool(ptr_diff_g.any()):
                    flank_lost_mask = flank_lost_mask | (head_1 & (k0 >= 0) & side_diff_g)
                    flank_lost_max = max(flank_lost_max, -adv_k)

                if adv_k > margin and (bool(ptr_diff_g.any()) or bool(side_diff_g.any())):
                    t_st["beat"] += 1
                    winners.append({
                        "bk": bk,
                        "k": kk,
                        "ap": apk,
                        "ptr_mask": ptr_diff_g,
                        "side_mask": side_diff_g,
                        "adv": adv_k,
                        "d_short": float((trade_short[base_b + bk] - trade_short[base_b]).item()),
                        "d_long": float((r_long[base_b + bk] - r_long[base_b]).item()),
                        "tag": tag,
                        "diff_ptr": bool(ptr_diff_g.any().item()),
                        "diff_side": bool(side_diff_g.any().item()),
                    })
                if adv_k > best_adv:
                    best_adv = adv_k
                    best_tag = tag

            all_best_adv.append(best_adv)
            b_st["best_advs"].append(best_adv)
            if winners:
                n_snaps_beat += 1
                p_beat += 1
                b_st["beat"] += 1
                if best_adv >= 0.10:
                    n_snaps_beat_010 += 1
                    b_st["beat_010"] += 1
                adv_t = torch.tensor([w["adv"] for w in winners], dtype=torch.float32)
                w_soft = F.softmax((adv_t - margin) / max(float(temp_awr), 1e-3), dim=0)
                scale = float(min(max(best_adv / 0.20, 0.25), 2.0))
                for wi, w_it in enumerate(winners):
                    w_it["weight"] = float(w_soft[wi].item()) * scale
                discoveries.append({
                    "sec": sec_fork,
                    "map": map_name,
                    "bucket": bkt,
                    "cached": s_in["cached"],
                    "fx": s_in["fx"],
                    "head": head_1,
                    "k0": k0,
                    "ap0": ap0,
                    "best_adv": best_adv,
                    "best_tag": best_tag,
                    "winners": winners,
                })
            else:
                anchors.append({
                    "sec": sec_fork,
                    "bucket": bkt,
                    "cached": s_in["cached"],
                    "fx": s_in["fx"],
                    "head": head_1,
                    "k0": k0,
                    "ap0": ap0,
                    "front_won_mask": flank_lost_mask if bool(flank_lost_mask.any()) else None,
                    "front_won_w": float(min(max(flank_lost_max / 0.20, 0.25), 1.5)) if bool(flank_lost_mask.any()) else 0.0,
                })
        phase_diag.append({"sec": sec_fork, "mod15": sec_fork % 15, "cand_b": n_cand_b, "picked": n_real, "uniq_exec": p_unique, "beat": p_beat})

    bkt_out = {}
    for bkt, s in stats_by_bucket.items():
        bkt_out[bkt] = {
            "snaps": s["snaps"],
            "beat": s["beat"],
            "beat_rate": round(s["beat"] / max(s["snaps"], 1), 3),
            "beat_010": s["beat_010"],
            "mean_best_adv": round(float(np.mean(s["best_advs"])) if s["best_advs"] else 0.0, 4),
            "med_uniq_adv": round(float(np.median(s["uniq_advs"])) if s["uniq_advs"] else 0.0, 4),
        }
    tag_out = {}
    for tag, s in sorted(stats_by_tag.items(), key=lambda kv: kv[1]["beat"], reverse=True):
        tag_out[tag] = {
            "n": s["n"],
            "beat": s["beat"],
            "beat_rate": round(s["beat"] / max(s["n"], 1), 3),
            "mean_adv": round(s["adv_sum"] / max(s["n"], 1), 4),
            "max_adv": round(s["max_adv"], 4),
        }
    summary = {
        "map": map_name,
        "snaps_total": n_snaps_total,
        "crisis_snaps": n_crisis_picked,
        "lookback_snaps": n_lookback_picked,
        "snaps_beat": n_snaps_beat,
        "beat_rate": round(n_snaps_beat / max(n_snaps_total, 1), 3),
        "snaps_beat_010": n_snaps_beat_010,
        "unique_exec_branches": n_unique_exec,
        "total_alt_branches": n_total_alt,
        "mean_best_adv": round(float(np.mean(all_best_adv)) if all_best_adv else 0.0, 4),
        "median_unique_adv": round(float(np.median(all_unique_advs)) if all_unique_advs else 0.0, 4),
        "phases": phase_diag,
        "by_bucket": bkt_out,
        "by_tag": tag_out,
    }
    return discoveries, anchors, summary


def _smooth_nll(neg_lp: torch.Tensor, knee: float = 6.0) -> torch.Tensor:
    """Smooth monotone NLL damping above `knee` so overconfident `margin=15..28` units never explode gradients."""
    return torch.where(neg_lp <= knee, neg_lp, knee + 2.0 * torch.log1p(((neg_lp - knee) / 2.0).clamp(min=0.0)))


def _head_separated_cf_loss(
    o_cur: Dict[str, Any],
    o_ref: Dict[str, Any],
    k_t: torch.Tensor,
    ap_t: torch.Tensor,
    ptr_mask: Optional[torch.Tensor],
    side_mask: Optional[torch.Tensor],
    is_melee_bkt: bool,
    w_val: float,
    side_boost: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute head-separated `(pi_loss, kl_loss, info)` so SideHead wins never distort unchanged OrderPointer (and vice versa)."""
    dev = k_t.device
    head = o_cur["head"]
    pi_loss = torch.zeros((), device=dev)
    kl_parts = []
    n_ptr = 0
    n_side = 0

    # 1. OrderPointer: exact per-unit policy loss ONLY on `ptr_mask`, KL on all open pointer choices
    lg = o_cur["logits"]  # [1, G, 1+K]
    act_c = torch.where(k_t >= 0, k_t + 1, torch.zeros_like(k_t))
    valid_lg = lg > (TH.NEG * 0.5)
    has_choice = head & (valid_lg.sum(-1) >= 2)
    chosen_ok = valid_lg.gather(2, act_c[..., None])[..., 0]
    if bool(has_choice.any()):
        lsm = F.log_softmax(lg, dim=-1)
        p = lsm.exp()
        lsm_r = F.log_softmax(o_ref["logits"], dim=-1)
        kl_u = (p * (lsm - lsm_r).clamp(-20.0, 20.0)).sum(-1).clamp(min=0.0)
        kl_parts.append((kl_u * has_choice.float()).sum() / has_choice.float().sum().clamp(min=1.0))

        if ptr_mask is not None and w_val > 0.0:
            pm = ptr_mask & has_choice & chosen_ok
            n_ptr = int(pm.sum().item())
            if n_ptr > 0:
                lp_u = lsm.gather(2, act_c[..., None])[..., 0]
                nll_u = _smooth_nll(-lp_u, knee=6.0)
                pi_loss = pi_loss + float(w_val) * (nll_u * pm.float()).sum() / float(n_ptr)

    # 2. SideHead: ONLY on melee attacks (never touches shooters/lords!)
    if is_melee_bkt and "side_logits" in o_cur and "side_logits" in o_ref:
        att_m = head & (k_t >= 0)
        if bool(att_m.any()):
            sl = o_cur["side_logits"]
            lsm_s = F.log_softmax(sl, dim=-1)
            p_s = lsm_s.exp()
            lsm_sr = F.log_softmax(o_ref["side_logits"], dim=-1)
            kl_s = (p_s * (lsm_s - lsm_sr).clamp(-20.0, 20.0)).sum(-1).clamp(min=0.0)
            kl_parts.append((kl_s * att_m.float()).sum() / att_m.float().sum().clamp(min=1.0))

            if side_mask is not None and w_val > 0.0:
                sm = side_mask & att_m
                n_side = int(sm.sum().item())
                if n_side > 0:
                    lp_s = lsm_s.gather(2, ap_t.clamp(0, sl.shape[-1] - 1)[..., None])[..., 0]
                    pi_loss = pi_loss + float(w_val * side_boost) * ((-lp_s) * sm.float()).sum() / float(n_side)

    kl_loss = sum(kl_parts) / float(len(kl_parts)) if kl_parts else torch.zeros((), device=dev)
    return pi_loss, kl_loss, {"n_ptr": n_ptr, "n_side": n_side}


def _measure_batch_kl(
    tac_net: TH.TacticNet3,
    ref_net: TH.TacticNet3,
    items: List[Dict[str, Any]],
    device: str,
) -> float:
    """Measure exact post-step `KL(cur || ref)` on control decisions."""
    if not items:
        return 0.0
    kls = []
    with torch.no_grad():
        for item in items:
            cached = TAC_T._move_obj(item["cached"], device)
            fx = TAC_T._fx_to_device(item["fx"], device)
            k0 = item["k0"].to(device)
            ap0 = item["ap0"].to(device)
            enc = TAC_T.encode_cached(tac_net.enc, cached)
            enc_r = TAC_T.encode_cached(ref_net.enc, cached)
            o_cur = TH.choose_orders(enc, fx, tac_net.ptr, given=k0, greedy=True,
                                     side=getattr(tac_net, "side", None), given_ap=ap0)
            o_ref = TH.choose_orders(enc_r, fx, ref_net.ptr, given=k0, greedy=True,
                                     side=getattr(ref_net, "side", None), given_ap=ap0)
            _, kl_v, _ = _head_separated_cf_loss(
                o_cur, o_ref, k0, ap0, None, None, item["bucket"] == "melee", 0.0,
            )
            kls.append(float(kl_v.item()))
    return float(np.mean(kls)) if kls else 0.0


def update_tactic_cf(
    tac_net: TH.TacticNet3,
    ref_net: TH.TacticNet3,
    opt: torch.optim.Optimizer,
    discoveries: List[Dict[str, Any]],
    anchors: List[Dict[str, Any]],
    device: str,
    *,
    epochs: int = 3,
    beta_kl: float = 0.08,
    anchor_kl_w: float = 0.50,
    target_kl: float = 0.035,
    side_boost: float = 1.5,
    grad_clip: float = 1.0,
) -> Dict[str, Any]:
    """Head-separated Filtered Counterfactual AWR/MPO update with strict post-step KL check."""
    if not discoveries:
        return {"pi_loss": 0.0, "kl_after": 0.0, "disc": 0, "anch": len(anchors), "ptr_u": 0, "side_u": 0, "epochs_done": 0}

    tac_net.train()
    ref_net.eval()

    max_anch = min(len(anchors), max(len(discoveries), 16))
    sel_anchors = random.sample(anchors, max_anch) if len(anchors) > max_anch else list(anchors)

    pi_losses = []
    kl_after = 0.0
    ptr_u_tot = 0
    side_u_tot = 0
    epochs_done = 0

    for _ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        n_items = len(discoveries) + len(sel_anchors)
        inv_n = 1.0 / max(n_items, 1)

        for item in discoveries:
            cached = TAC_T._move_obj(item["cached"], device)
            fx = TAC_T._fx_to_device(item["fx"], device)
            is_mel = item["bucket"] == "melee"
            enc = TAC_T.encode_cached(tac_net.enc, cached)
            with torch.no_grad():
                enc_r = TAC_T.encode_cached(ref_net.enc, cached)

            item_loss = torch.zeros((), device=device)
            n_w = len(item["winners"])
            for win_b in item["winners"]:
                k_t = win_b["k"].to(device)
                ap_t = win_b["ap"].to(device)
                pm = win_b["ptr_mask"].to(device) if win_b.get("ptr_mask") is not None else None
                sm = win_b["side_mask"].to(device) if win_b.get("side_mask") is not None else None
                o_cur = TH.choose_orders(
                    enc, fx, tac_net.ptr, given=k_t, greedy=True,
                    side=getattr(tac_net, "side", None), given_ap=ap_t,
                )
                with torch.no_grad():
                    o_ref = TH.choose_orders(
                        enc_r, fx, ref_net.ptr, given=k_t, greedy=True,
                        side=getattr(ref_net, "side", None), given_ap=ap_t,
                    )
                pi_l, kl_l, inf = _head_separated_cf_loss(
                    o_cur, o_ref, k_t, ap_t, pm, sm, is_mel, float(win_b["weight"]), side_boost=side_boost,
                )
                item_loss = item_loss + pi_l
                if float(beta_kl) > 0.0:
                    item_loss = item_loss + (float(beta_kl) / max(n_w, 1)) * kl_l
                ptr_u_tot += inf["n_ptr"]
                side_u_tot += inf["n_side"]

            (item_loss * inv_n).backward()
            pi_losses.append(float(item_loss.item()))

        for item in sel_anchors:
            cached = TAC_T._move_obj(item["cached"], device)
            fx = TAC_T._fx_to_device(item["fx"], device)
            k0 = item["k0"].to(device)
            ap0 = item["ap0"].to(device)
            enc = TAC_T.encode_cached(tac_net.enc, cached)
            o_cur = TH.choose_orders(
                enc, fx, tac_net.ptr, given=k0, greedy=True,
                side=getattr(tac_net, "side", None), given_ap=ap0,
            )
            with torch.no_grad():
                enc_r = TAC_T.encode_cached(ref_net.enc, cached)
                o_ref = TH.choose_orders(
                    enc_r, fx, ref_net.ptr, given=k0, greedy=True,
                    side=getattr(ref_net, "side", None), given_ap=ap0,
                )
            fw_m = item.get("front_won_mask")
            fw_w = float(item.get("front_won_w", 0.0))
            if fw_m is not None and fw_w > 0.0:
                pi_fw, kl_l, _ = _head_separated_cf_loss(
                    o_cur, o_ref, k0, ap0, None, fw_m.to(device), item["bucket"] == "melee",
                    fw_w, side_boost=side_boost,
                )
                ((pi_fw + float(beta_kl) * float(anchor_kl_w) * kl_l) * inv_n).backward()
            else:
                _, kl_l, _ = _head_separated_cf_loss(
                    o_cur, o_ref, k0, ap0, None, None, item["bucket"] == "melee", 0.0,
                )
                (float(beta_kl) * float(anchor_kl_w) * kl_l * inv_n).backward()

        torch.nn.utils.clip_grad_norm_([p for p in tac_net.parameters() if p.requires_grad], float(grad_clip))
        # Strict post-step KL guard (Astra P0 #5): snapshot weights + AdamW state BEFORE step; rollback if violated!
        pre_sd = {k: v.detach().clone() for k, v in tac_net.state_dict().items()}
        pre_opt = copy.deepcopy(opt.state_dict())
        opt.step()

        # Measure ACTUAL post-step KL(cur || ref) on discoveries + anchors!
        tac_net.eval()
        kl_after = _measure_batch_kl(tac_net, ref_net, discoveries + sel_anchors, device)
        tac_net.train()
        if kl_after > float(target_kl):
            tac_net.load_state_dict(pre_sd)
            opt.load_state_dict(pre_opt)
            kl_after = _measure_batch_kl(tac_net, ref_net, discoveries + sel_anchors, device)
            break
        epochs_done += 1

    tac_net.eval()
    return {
        "pi_loss": round(float(np.mean(pi_losses)) if pi_losses else 0.0, 4),
        "kl_after": round(kl_after, 5),
        "disc": len(discoveries),
        "anch": len(sel_anchors),
        "ptr_u": ptr_u_tot,
        "side_u": side_u_tot,
        "epochs_done": epochs_done,
    }


def run_preflight(args) -> None:
    t0 = time.time()
    dev = args.device
    print(f"=== TACTIC COUNTERFACTUAL PREFLIGHT (dev={dev}) ===", flush=True)
    P = OP_T.load_params()
    op_net = OC.restore(args.operative, dev)[0].eval()
    tac_net, _, _ = TK.restore(args.init, dev)
    TAC_T.freeze_tactic_backbone(tac_net)
    ref_net = copy.deepcopy(tac_net).eval()
    strat_pool = OP_T._load_strat_pool(args.strat_pool) if args.strat_pool else None

    # 1. Bit-exact snapshot clone parity check
    diff = HS.verify_clone_parity(op_net, tac_net, P, dev, strat_pool=strat_pool, snap_sec=30, after_sec=20)
    assert diff == 0.0, f"Clone parity failed: {diff}"
    print(f"  1. Bit-exact HybridRollout clone parity: max_diff={diff:.9f} OK", flush=True)

    # 2. Mini CF round (B=16 = 2 snaps x 8 branches)
    sim_step = sim_battle.stepper(dev, compile=False)
    disc, anch, summ = collect_counterfactual_round(
        op_net, tac_net, P, dev, sim_step=sim_step, strat_pool=strat_pool,
        seed=5001, map_name="ksl_plains_01", snap_secs=(60, 100),
        K_branches=8, B_batch=16, rollout_s=40, short_s=20, margin=0.001,
    )
    print(f"  2. Mini CF round: {json.dumps(summ)}", flush=True)
    assert summ["snaps_total"] >= 1, "No snapshots captured!"

    # 3. Deterministic head-isolation tests (pointer-only AND side-only) + frozen enc.inp check!
    pool_all = disc + anch
    assert pool_all, "No captured items for gradient test!"
    inp_before = {k: v.detach().clone() for k, v in tac_net.enc.inp.state_dict().items()}

    # 3a. Pointer-only test: construct synthetic legal alternative on first item with >=2 open options
    ptr_tested = False
    for it in pool_all:
        cached = TAC_T._move_obj(it["cached"], dev)
        fx = TAC_T._fx_to_device(it["fx"], dev)
        k0, ap0, h1 = it["k0"].to(dev), it["ap0"].to(dev), it["head"].to(dev)
        with torch.no_grad():
            enc = TAC_T.encode_cached(tac_net.enc, cached)
            o0 = TH.choose_orders(enc, fx, tac_net.ptr, given=k0, greedy=True, side=tac_net.side, given_ap=ap0)
        lg = o0["logits"]
        open_m = lg > (TH.NEG * 0.5)
        for g in h1[0].nonzero(as_tuple=False)[:, 0].tolist():
            opts = open_m[0, g].nonzero(as_tuple=False)[:, 0].tolist()
            cur_c = int(k0[0, g].item()) + 1
            alt_cs = [c for c in opts if c != cur_c]
            if alt_cs:
                k_alt = k0.clone()
                k_alt[0, g] = alt_cs[0] - 1
                pm = torch.zeros_like(h1)
                pm[0, g] = True
                synth = [{
                    **it,
                    "winners": [{"k": k_alt.cpu(), "ap": ap0.cpu(), "ptr_mask": pm.cpu(), "side_mask": torch.zeros_like(h1).cpu(), "weight": 1.0}],
                }]
                side_b = {k: v.detach().clone() for k, v in tac_net.side.state_dict().items()}
                ptr_b = {k: v.detach().clone() for k, v in tac_net.ptr.state_dict().items()}
                opt_p = torch.optim.AdamW([p for p in tac_net.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
                up_p = update_tactic_cf(tac_net, ref_net, opt_p, synth, [], dev, epochs=1, beta_kl=0.0)
                ptr_changed = any(not torch.equal(v, ptr_b[k]) for k, v in tac_net.ptr.state_dict().items())
                side_changed = any(not torch.equal(v, side_b[k]) for k, v in tac_net.side.state_dict().items())
                assert up_p["ptr_u"] >= 1 and up_p["side_u"] == 0, f"Unexpected counts: {up_p}"
                assert ptr_changed and not side_changed, f"Pointer-only isolation failed: ptr={ptr_changed}, side={side_changed}"
                tac_net.load_state_dict(ref_net.state_dict())
                print(f"  3a. Pointer-only isolation test PASSED: {up_p}", flush=True)
                ptr_tested = True
                break
        if ptr_tested:
            break
    assert ptr_tested, "Could not find item for pointer-only isolation test!"

    # 3b. Side-only test on any item with an attack (treating as melee bucket)
    side_tested = False
    for it in pool_all:
        k0, ap0, h1 = it["k0"].clone(), it["ap0"].clone(), it["head"]
        att_gs = (h1[0] & (k0[0] >= 0)).nonzero(as_tuple=False)[:, 0].tolist()
        if not att_gs:
            continue
        g = att_gs[0]
        ap_alt = ap0.clone()
        ap_alt[0, g] = OR.LEFT if int(ap0[0, g].item()) != OR.LEFT else OR.RIGHT
        sm = torch.zeros_like(h1)
        sm[0, g] = True
        synth = [{
            **it, "bucket": "melee",
            "winners": [{"k": k0, "ap": ap_alt, "ptr_mask": torch.zeros_like(h1), "side_mask": sm, "weight": 1.0}],
        }]
        side_b = {k: v.detach().clone() for k, v in tac_net.side.state_dict().items()}
        ptr_b = {k: v.detach().clone() for k, v in tac_net.ptr.state_dict().items()}
        opt_s = torch.optim.AdamW([p for p in tac_net.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
        up_s = update_tactic_cf(tac_net, ref_net, opt_s, synth, [], dev, epochs=1, beta_kl=0.0)
        ptr_changed = any(not torch.equal(v, ptr_b[k]) for k, v in tac_net.ptr.state_dict().items())
        side_changed = any(not torch.equal(v, side_b[k]) for k, v in tac_net.side.state_dict().items())
        assert up_s["side_u"] >= 1 and up_s["ptr_u"] == 0, f"Unexpected side counts: {up_s}"
        assert side_changed and not ptr_changed, f"Side-only isolation failed: ptr={ptr_changed}, side={side_changed}"
        assert up_s["kl_after"] > 0.0, f"Post-step KL should be > 0 after side step: {up_s}"
        tac_net.load_state_dict(ref_net.state_dict())
        print(f"  3b. Side-only isolation test PASSED: {up_s}", flush=True)
        side_tested = True
        break
    assert side_tested, "Could not find attack item for side-only isolation test!"

    for k, v in tac_net.enc.inp.state_dict().items():
        assert torch.equal(v, inp_before[k]), f"Frozen enc.inp changed: {k}"
    print(f"=== TACTIC COUNTERFACTUAL PREFLIGHT PASSED ({time.time()-t0:.1f}s) ===", flush=True)


def run_probe(args) -> None:
    t0 = time.time()
    dev = args.device
    P = OP_T.load_params()
    op_net = OC.restore(args.operative, dev)[0].eval()
    tac_net, _, _ = TK.restore(args.init, dev)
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
    sample_examples = []
    for r_idx in range(args.rounds):
        mname = ("ksl_plains_01", "brt_hills_01")[r_idx % 2]
        tr = time.time()
        disc, _anch, summ = collect_counterfactual_round(
            op_net, tac_net, P, dev, sim_step=sim_step, strat_pool=train_pool,
            seed=args.seed + r_idx * 101, map_name=mname, snap_secs=snap_secs,
            K_branches=args.branches, B_batch=args.battles, rollout_s=args.rollout_s,
            short_s=args.short_s, margin=args.margin, temp_awr=args.temp_awr,
            w_short=args.w_short, opp_pool=opp_pool,
        )
        summ["round"] = r_idx + 1
        summ["elapsed_s"] = round(time.time() - tr, 1)
        all_summ.append(summ)
        for d in sorted(disc, key=lambda x: x["best_adv"], reverse=True)[:4]:
            top_w = max(d["winners"], key=lambda w: w["adv"])
            sample_examples.append({
                "round": r_idx + 1, "map": d["map"], "sec": d["sec"], "bucket": d["bucket"],
                "best_tag": top_w["tag"], "adv": round(top_w["adv"], 4),
                "d_short": round(top_w["d_short"], 4), "d_long": round(top_w["d_long"], 4),
                "diff_ptr": top_w["diff_ptr"], "diff_side": top_w["diff_side"],
            })
        print(f"  [PROBE R{r_idx+1}] {json.dumps(summ)}", flush=True)

    out_p = Path(args.work) / "tactic_cf_probe.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "total_elapsed_s": round(time.time() - t0, 1),
        "rounds": all_summ,
        "top_discoveries": sorted(sample_examples, key=lambda x: x["adv"], reverse=True)[:24],
    }, indent=2), encoding="utf-8")
    print(f"PROBE_SAVED: {out_p} ({time.time()-t0:.1f}s)", flush=True)


def run_train(args) -> None:
    t0 = time.time()
    dev = args.device
    P = OP_T.load_params()
    op_net = OC.restore(args.operative, dev)[0].eval()
    for p in op_net.parameters():
        p.requires_grad_(False)

    tac_net, _, parent_ck = TK.restore(args.init, dev)
    if args.open_screen:
        tac_net.shooter_screen_open = True
    TAC_T.freeze_tactic_backbone(tac_net)
    ref_net, _, _ = TK.restore(args.ref or args.init, dev)
    if args.open_screen:
        ref_net.shooter_screen_open = True
    ref_net.eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    out_dir = Path(args.out)
    protected = ("s4_rl_p6", "s4_rl_p5", "s4_rl_p4", "s4_rl_p3", "s4_rl_p2", "s4_cb2", "s4_cb1", "s4_tp1", "s4_c1_v2", "s4_cf_v1", "s4_cf_v3")
    assert out_dir.name not in protected, f"Refusing to write into protected folder: {out_dir}"

    strat_pool = OP_T._load_strat_pool(args.strat_pool) if args.strat_pool else None
    train_pool, eval_pool = OP_T._split_strat_pool(strat_pool) if strat_pool else (None, None)

    enc_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and n.startswith("enc.")]
    side_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and n.startswith("side.")]
    screen_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and n.startswith("ptr.screen_mlp")]
    head_params = [
        p for n, p in tac_net.named_parameters()
        if p.requires_grad and not n.startswith("enc.") and not n.startswith("side.") and not n.startswith("ptr.screen_mlp")
    ]
    lr_side = float(args.lr_side) if float(args.lr_side) > 0.0 else float(args.lr)
    lr_screen = float(args.lr_screen) if float(args.lr_screen) > 0.0 else float(args.lr)
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.4},
        {"params": head_params, "lr": args.lr},
        {"params": side_params, "lr": lr_side},
        {"params": screen_params, "lr": lr_screen},
    ], weight_decay=1e-4)

    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))

    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "tactic_cf_train.jsonl"

    print(
        f"=== TACTIC COUNTERFACTUAL DISCOVERY LAB (B={args.battles}, K={args.branches}, "
        f"rollout={args.rollout_s}s, margin={args.margin}, lr={args.lr}, beta_kl={args.beta_kl}, "
        f"rounds={args.rounds}, min={args.minutes:.0f}m) ===",
        flush=True,
    )

    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [CF SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        base_ev = TAC_T.eval_tactic_full(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
            horizon_s=args.eval_horizon_s, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
        )
        best_score = base_ev["trade_mean"] + 0.50 * (base_ev["win_rate"] - base_ev["loss_rate"]) - 0.03 * base_ev["sh_overlap"]
        print(f"  [CF START BASELINE {args.eval_horizon_s}s] score={best_score:+.4f} {json.dumps(base_ev)}", flush=True)
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": 0, "eval": base_ev, "score": round(best_score, 4)}) + "\n")

    t0 = time.time()
    snap_secs = tuple(int(x) for x in args.snap_secs.split(",") if x.strip())
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
    best_sd = copy.deepcopy(tac_net.state_dict())
    best_opt_sd = copy.deepcopy(opt.state_dict())
    disc_buf: List[Dict[str, Any]] = []
    anch_buf: List[Dict[str, Any]] = []
    updated_since_eval = False

    for r_idx in range(1, args.rounds + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        mname = ("ksl_plains_01", "brt_hills_01")[(r_idx - 1) % 2]
        tr = time.time()
        disc, anch, summ = collect_counterfactual_round(
            op_net, tac_net, P, dev, sim_step=sim_step, strat_pool=train_pool,
            seed=args.seed + r_idx * 131, map_name=mname, snap_secs=snap_secs,
            K_branches=args.branches, B_batch=args.battles, rollout_s=args.rollout_s,
            short_s=args.short_s, margin=args.margin, temp_awr=args.temp_awr,
            w_short=args.w_short, opp_pool=opp_pool,
            screen_focus_frac=float(args.screen_focus_frac),
            pure_outcome=bool(args.pure_outcome),
            shuffle_pool=bool(args.pool_always),
            strict_pool=bool(args.pool_always),
        )
        disc_buf.extend(disc)
        anch_buf.extend(anch)
        rec = {"round": r_idx, "collect_s": round(time.time() - tr, 1), "collect": summ}

        if r_idx % args.update_every == 0 and disc_buf:
            up = update_tactic_cf(
                tac_net, ref_net, opt, disc_buf, anch_buf, dev,
                epochs=args.epochs, beta_kl=args.beta_kl,
                anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
                side_boost=args.side_boost,
            )
            rec["update"] = up
            disc_buf.clear()
            anch_buf.clear()
            updated_since_eval = True
            print(
                f"  [R{r_idx:02d}] {mname} snaps={summ['snaps_total']} beat={summ['snaps_beat']} "
                f"({summ['beat_rate']:.0%}) uniq={summ['unique_exec_branches']} adv={summ['mean_best_adv']:+.4f} | "
                f"upd pi={up['pi_loss']:+.4f} kl={up['kl_after']:.4f} ptr_u={up['ptr_u']} side_u={up['side_u']} ({rec['collect_s']}s)",
                flush=True,
            )
        else:
            print(
                f"  [R{r_idx:02d}] {mname} snaps={summ['snaps_total']} beat={summ['snaps_beat']} "
                f"({summ['beat_rate']:.0%}) uniq={summ['unique_exec_branches']} buf={len(disc_buf)} ({rec['collect_s']}s)",
                flush=True,
            )

        if r_idx % args.eval_every == 0:
            ev = TAC_T.eval_tactic_full(
                op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
                horizon_s=args.eval_horizon_s, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
            )
            sc = ev["trade_mean"] + 0.50 * (ev["win_rate"] - ev["loss_rate"]) - 0.03 * ev["sh_overlap"]
            rec["eval"] = ev
            rec["score"] = round(sc, 4)
            updated_since_eval = False
            mark = ""
            if sc > best_score:
                best_score = sc
                best_sd = copy.deepcopy(tac_net.state_dict())
                best_opt_sd = copy.deepcopy(opt.state_dict())
                TAC_T.save_tactic_ckpt(out_dir / "best.pt", tac_net, parent_ck, {"round": r_idx, "eval": ev, "score": sc})
                mark = " **NEW BEST**"
            elif args.rollback_drop > 0 and sc < best_score - float(args.rollback_drop):
                tac_net.load_state_dict(best_sd)
                opt.load_state_dict(best_opt_sd)
                mark = " [ROLLBACK+OPT]"
            print(f"  [EVAL R{r_idx:02d} {args.eval_horizon_s}s] score={sc:+.4f}{mark} {json.dumps(ev)}", flush=True)

        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # Flush remaining discoveries & evaluate final candidate before saving so no updates are ever discarded silently!
    if disc_buf:
        up = update_tactic_cf(
            tac_net, ref_net, opt, disc_buf, anch_buf, dev,
            epochs=args.epochs, beta_kl=args.beta_kl,
            anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
            side_boost=args.side_boost,
        )
        updated_since_eval = True
        print(f"  [FLUSH FINAL] upd={up}", flush=True)
    if updated_since_eval:
        ev = TAC_T.eval_tactic_full(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
            horizon_s=args.eval_horizon_s, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
        )
        sc = ev["trade_mean"] + 0.50 * (ev["win_rate"] - ev["loss_rate"]) - 0.03 * ev["sh_overlap"]
        mark = ""
        if sc > best_score:
            best_score = sc
            best_sd = copy.deepcopy(tac_net.state_dict())
            TAC_T.save_tactic_ckpt(out_dir / "best.pt", tac_net, parent_ck, {"round": "final_flush", "eval": ev, "score": sc})
            mark = " **NEW BEST**"
        print(f"  [EVAL FINAL {args.eval_horizon_s}s] score={sc:+.4f}{mark} {json.dumps(ev)}", flush=True)
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"round": "final_flush", "eval": ev, "score": round(sc, 4)}) + "\n")

    tac_net.load_state_dict(best_sd)
    # Independent fresh-seed held-out confirmation check (seed=99107 != validation seed=88001!)
    conf_ev = TAC_T.eval_tactic_full(
        op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
        horizon_s=args.eval_horizon_s, seed=99107, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
    )
    print(f"  [CONFIRM FRESH-SEED 99107] {json.dumps(conf_ev)}", flush=True)
    TAC_T.save_tactic_ckpt(
        out_dir / "final.pt", tac_net, parent_ck,
        {"best_score": best_score, "confirm_eval": conf_ev, "elapsed_s": round(time.time() - t0, 1)},
    )
    print(f"=== TACTIC CF LAB DONE (best_score={best_score:+.4f}, saved {out_dir / 'final.pt'}) ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("preflight", "probe", "train"), default="probe")
    ap.add_argument("--operative", default="weights/operative/hybrid_v7/final.pt")
    ap.add_argument("--init", default="weights/tactic/s4_rl_p5/final.pt")
    ap.add_argument("--ref", default="")
    ap.add_argument("--strat-pool", default="tmp/night_0712/strat_pool_v6_mix.json")
    ap.add_argument("--out", default="weights/tactic/s4_cf_v1")
    ap.add_argument("--work", default="tmp/branch_0812/tactic_cf")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--battles", type=int, default=64)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--snap-secs", default="60,100,140,185")
    ap.add_argument("--rollout-s", type=int, default=240)
    ap.add_argument("--short-s", type=int, default=60)
    ap.add_argument("--w-short", type=float, default=0.30)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--temp-awr", type=float, default=0.12)
    ap.add_argument("--opponents", default="ai_train,human_train,nearest")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--update-every", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-battles", type=int, default=128)
    ap.add_argument("--eval-horizon-s", type=int, default=900)
    ap.add_argument("--skip-start-eval", action="store_true")
    ap.add_argument("--base-score", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--lr-side", type=float, default=0.0)
    ap.add_argument("--lr-screen", type=float, default=0.0)
    ap.add_argument("--open-screen", action="store_true")
    ap.add_argument("--screen-focus-frac", type=float, default=0.0)
    ap.add_argument("--pure-outcome", action="store_true")
    ap.add_argument("--pool-always", action="store_true")
    ap.add_argument("--beta-kl", type=float, default=0.08)
    ap.add_argument("--anchor-kl-w", type=float, default=0.50)
    ap.add_argument("--target-kl", type=float, default=0.035)
    ap.add_argument("--side-boost", type=float, default=1.5)
    ap.add_argument("--rollback-drop", type=float, default=0.04)
    ap.add_argument("--minutes", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=60101)
    args = ap.parse_args()

    if args.mode == "preflight":
        run_preflight(args)
    elif args.mode == "probe":
        run_probe(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
