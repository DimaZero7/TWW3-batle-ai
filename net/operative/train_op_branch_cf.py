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


def _smooth_nll(neg_lp: torch.Tensor, knee: float = 6.0) -> torch.Tensor:
    return torch.where(neg_lp <= knee, neg_lp, knee + 2.0 * torch.log1p(((neg_lp - knee) / 2.0).clamp(min=0.0)))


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


def _can_replace_with_move_without_displacement(act_keep_b: torch.Tensor, on_b: torch.Tensor, g_sel: int, max_changes: int) -> bool:
    """True iff setting `g_sel` to MOVE keeps TOTAL plan cost <= max_changes (never displaces other groups!)."""
    cur_k = int(act_keep_b[g_sel].item())
    cur_cost = _plan_cost(act_keep_b, on_b)
    if cur_k == GR.MOVE:
        return cur_cost <= int(max_changes)
    if cur_k == GR.REFORM:
        return (cur_cost - 1) <= int(max_changes)
    return (cur_cost + 1) <= int(max_changes)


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
) -> Optional[Tuple[Dict[str, torch.Tensor], str]]:
    """Construct a 100% legal counterfactual `act` dict for 1-battle `(inp_1, ctx_1)` altering ONLY `g_sel`."""
    act = {k: v.clone() for k, v in o0_1["act"].items()}
    if branch_k == 0:
        return act, "ctrl_greedy"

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

    # Branch 1: KEEP (if control moved) vs advance +2.5 cells forward (if control kept)
    if branch_k == 1 and cur_keep == GR.MOVE:
        act["keep"][0, g_sel] = GR.KEEP
        return act, "force_keep"

    # For any MOVE branch, verify TOTAL budget <= max_changes so zero other groups get displaced!
    if not _can_replace_with_move_without_displacement(o0_1["act"]["keep"][0], old.on[0], g_sel, HR.HYBRID_MAX_CHANGES):
        return None

    # Live `placed` mask matching `choose()` at group `g_sel`: kept groups + already-placed groups g < g_sel!
    new0 = o0_1["new"]
    placed_other = (old.on & (o0_1["act"]["keep"] == GR.KEEP)).clone()
    for g_prev in range(g_sel):
        if bool(o0_1["task"][0, g_prev].item()) and bool(new0.on[0, g_prev].item()):
            placed_other[0, g_prev] = True
    placed_other[0, g_sel] = False
    # Also avoid stacking onto later groups g > g_sel if they are moving in o0 (stricter = safer!)
    later_other = new0.on.clone()
    later_other[0, g_sel] = False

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
        verb_pick = v_hold if cur_verb == v_des else v_des
        ds_c, df_c = 0.0, (1.5 if verb_pick == v_des else -1.0)
        tag = "verb_to_des" if verb_pick == v_des else "verb_to_hold"
    elif branch_k == 6:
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
            tag = "switch_cluster"
        else:
            ds_c, df_c = 0.0, 2.0
            tag = "shift_alt"
    else:
        # Branch 7: seeded diagonal/lateral macro shift (reproducible per seed & zero cross-prefix leak!)
        ds_c = rng.choice([-2.0, 2.0, -3.5, 3.5])
        df_c = rng.choice([0.0, 1.5, -1.5])
        verb_pick = rng.choice([v_des, v_hold]) if bucket == "melee" else v_hold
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
    fok_both = fok_live & ONN.sep_ok(cx_grid, cz_grid, new0, tgt_m, later_other, sep)
    fok_use = fok_both if bool(fok_both.any()) else fok_live
    cell_pick = _pick_legal_cell_near(ctx_1.axes, cx_grid, cz_grid, fok_use, cur_cx, cur_cz, ds_c, df_c, cell_m)
    act["cell"][0, g_sel] = int(cell_pick)
    act["verb"][0, g_sel] = int(verb_pick)
    act["pace"][0, g_sel] = int(old.pace[0, g_sel].item())
    return act, tag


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


def _other_groups_identical(o_exec: Dict[str, Any], b_k: int, b_0: int, g_sel: int) -> bool:
    """Verify ZERO side-effects on any group `g != g_sel` (task, member, cx, cz, heading, verb, line, target)."""
    ng = o_exec["new"]
    G = int(ng.G)
    # Check unit-to-group membership identical
    if not torch.equal(ng.member[b_k], ng.member[b_0]):
        return False
    for g in range(G):
        if g == g_sel:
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
    snap_secs: Sequence[int] = (45, 90, 135, 180),
    K_branches: int = 8,
    B_batch: int = 64,
    rollout_s: int = 270,
    short_s: int = 75,
    hold_ticks: int = 1,
    margin: float = 0.06,
    temp_awr: float = 0.14,
    w_short: float = 0.25,
    opp_pool: Sequence[str] = ("ai_train", "human_train", "nearest"),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run 1 full Operative counterfactual discovery round (zero double-seer calls, full isolation check)."""
    assert B_batch % K_branches == 0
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
    )
    base_rollout = HS.HybridRollout(spec, op_net, tac_net, P, device, greedy_op=True, greedy_tac=True)
    max_snap_sec = snap_set[-1]
    queued_phases: List[Tuple[int, HS.HybridRollout, List[Dict[str, Any]]]] = []
    used_battles: set = set()
    captured_cands: Dict[int, List[Dict[str, Any]]] = {}

    # Inspect candidates STRICTLY INSIDE the normal operative tick (never double-calling `seer.raw()`!)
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
        pools: Dict[str, List[Dict[str, Any]]] = {"melee": [], "shooter": []}
        for bi in range(r_obj.B):
            if bool(done_eff[bi].item()) or bi in used_battles:
                continue
            for gi in range(G_groups):
                if not bool(r_obj.groups.on[bi, gi].item()):
                    continue
                if int(o["act"]["keep"][bi, gi].item()) == GR.REFORM:
                    continue
                bkt = _group_role_bucket(r_obj.groups, r_obj.card, bi, gi)
                if bkt not in pools:
                    continue
                if _can_replace_with_move_without_displacement(o["act"]["keep"][bi], r_obj.groups.on[bi], gi, HR.HYBRID_MAX_CHANGES):
                    pools[bkt].append({"bi": bi, "gi": gi, "bucket": bkt})
        for bkt in pools:
            rng.shuffle(pools[bkt])
        picked: List[Dict[str, Any]] = []
        picked_b = set()
        order = ["melee", "shooter", "melee", "shooter", "melee", "shooter", "melee", "melee"]
        rng.shuffle(order)
        for bkt in order:
            if len(picked) >= snaps_per_phase:
                break
            for it in pools[bkt]:
                if it["bi"] not in picked_b:
                    picked.append(it)
                    picked_b.add(it["bi"])
                    break
        if len(picked) < snaps_per_phase:
            rest = pools["melee"] + pools["shooter"]
            rng.shuffle(rest)
            for it in rest:
                if len(picked) >= snaps_per_phase:
                    break
                if it["bi"] not in picked_b:
                    picked.append(it)
                    picked_b.add(it["bi"])
        captured_cands[r_obj.sec] = picked
        new = o["new"]
        live = ~done_eff & ctx.own.any(1)
        new.age = torch.where(new.on, new.age + r_obj.op_every, new.age)
        r_obj.engine.apply_operative(
            new, o["task"] & live[:, None], o["moved"], raw_t,
            card=r_obj.card, prev_groups=r_obj.groups, bounds=r_obj.st.bounds,
        )
        r_obj.groups = new
        return True

    for sec in range(max_snap_sec + 1):
        snap_before = base_rollout.gather(list(range(B_batch))) if (sec in snap_set) else None
        done_eff = base_rollout.step_second(sim_step, op_override=_base_inspect_op if sec in snap_set else None)
        if snap_before is not None:
            picked = captured_cands.get(sec, [])
            if picked:
                for it in picked:
                    used_battles.add(it["bi"])
                queued_phases.append((sec, snap_before, picked))
        if bool(done_eff.all()):
            break

    discoveries: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    stats_by_bucket: Dict[str, Dict[str, Any]] = {}
    stats_by_tag: Dict[str, Dict[str, Any]] = {}
    all_best_adv: List[float] = []
    all_uniq_adv: List[float] = []
    n_snaps_total = n_snaps_beat = n_snaps_beat_010 = n_unique_exec = n_total_alt = n_rejected = 0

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
                    )
                    if built is None:
                        tag = "rejected_budget"
                        act_1 = {k: v[b_i:b_i + 1].clone() for k, v in o0["act"].items()}
                        valid_prop = False
                    else:
                        act_1, tag = built
                        valid_prop = True
                    for hk in act_all:
                        act_all[hk][b_i] = act_1[hk][0]
                    if s_id < n_real:
                        branch_acts[(s_id, bk)] = {
                            "b_i": b_i, "gi": gi, "tag": tag, "valid_prop": valid_prop,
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
                        iso_ok = True if bk == 0 else _other_groups_identical(o_exec, bi_k, b0, ba["gi"])
                        ba["exec_ok"] = bool(ba["valid_prop"] and open_ok and iso_ok)
                        ba["exec_sig"] = _group_full_exec_sig(o_exec, bi_k, ba["gi"])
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
        for step_k in range(rollout_s):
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
        r_long = out["trade"] + 0.30 * out["bonus"] + 0.08 * out["lord_up"].float() - 0.04 * sh_ov_mean
        r_tot = float(w_short) * trade_short + r_long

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
            best_adv = 0.0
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
                # Exact changed-head determination (handles KEEP->MOVE where act0 had 0-placeholders!)
                if not task_k:
                    # Closed task (MOVE -> KEEP): supervise ONLY `keep` on `gi`!
                    target_heads = ["keep"]
                elif not task0:
                    # Opened task (KEEP -> MOVE): supervise `keep` + ALL newly active task heads on `gi`!
                    target_heads = ["keep", "form", "target", "turn", "cell", "verb"]
                else:
                    # Both MOVE: supervise ONLY heads on `gi` that genuinely changed!
                    target_heads = [
                        h for h in ("form", "target", "turn", "cell", "verb")
                        if int(act_k[h][0, gi].item()) != int(act0[h][0, gi].item())
                    ]
                    if not target_heads:
                        target_heads = ["cell"]

                if adv_k > margin and target_heads:
                    t_st["beat"] += 1
                    winners.append({
                        "bk": bk, "act": act_k, "target_heads": target_heads,
                        "adv": adv_k,
                        "d_short": float((trade_short[base_b + bk] - trade_short[base_b]).item()),
                        "d_long": float((r_long[base_b + bk] - r_long[base_b]).item()),
                        "tag": tag,
                    })
                if adv_k > best_adv:
                    best_adv = adv_k
                    best_tag = tag

            all_best_adv.append(best_adv)
            b_st["best_advs"].append(best_adv)
            if winners:
                n_snaps_beat += 1
                b_st["beat"] += 1
                if best_adv >= 0.10:
                    n_snaps_beat_010 += 1
                    b_st["beat_010"] += 1
                adv_t = torch.tensor([w["adv"] for w in winners], dtype=torch.float32)
                w_soft = F.softmax((adv_t - margin) / max(float(temp_awr), 1e-3), dim=0)
                scale = float(min(max(best_adv / 0.22, 0.25), 2.0))
                for wi, w_it in enumerate(winners):
                    w_it["weight"] = float(w_soft[wi].item()) * scale
                discoveries.append({
                    "sec": sec_fork, "map": map_name, "bucket": bkt, "gi": gi,
                    "inp": s_in["inp"], "ctx": s_in["ctx"], "g_ord": s_in["g_ord"],
                    "act0": act0, "best_adv": best_adv, "best_tag": best_tag, "winners": winners,
                })
            else:
                anchors.append({
                    "sec": sec_fork, "bucket": bkt, "gi": gi,
                    "inp": s_in["inp"], "ctx": s_in["ctx"], "g_ord": s_in["g_ord"],
                    "act0": act0,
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
    seed: int = 0,
) -> Dict[str, Any]:
    """Strictly `(g_sel, changed_head)`-isolated Filtered AWR/MPO update with post-step KL guard & hard-limit rollback."""
    if not discoveries:
        return {"pi_loss": 0.0, "kl_after": 0.0, "disc": 0, "anch": len(anchors), "epochs_done": 0}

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
                act_w = _move_dict(win_b["act"], device)
                w_val = float(win_b["weight"])
                want_h = set(win_b["target_heads"])
                o_cur, _ = op_net(
                    inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                    collect_kl=(float(beta_kl) > 0.0), collect_group_steps=True,
                )
                # Supervise STRICTLY `(group_id == gi, name in want_h)` where `use & chosen_ok`!
                head_losses = []
                for nm, gid, lp_g, use_g, ok_g in o_cur["group_steps"]:
                    if gid == gi and nm in want_h and bool((use_g & ok_g).any()):
                        m = (use_g & ok_g).float()
                        head_losses.append((_smooth_nll(-lp_g, knee=6.0) * m).sum() / m.sum().clamp(min=1.0))
                if head_losses:
                    item_loss = item_loss + float(w_val) * (sum(head_losses) / float(len(head_losses)))
                if float(beta_kl) > 0.0:
                    with torch.no_grad():
                        o_ref, _ = ref_net(
                            inp, ctx, act=act_w, verbs_open=HR.HYBRID_VERBS_OPEN,
                            max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True,
                        )
                    kl_l = ONN.exact_kl_to_ref(o_cur["kl_steps"], o_ref["kl_steps"])
                    item_loss = item_loss + (float(beta_kl) / max(n_w, 1)) * kl_l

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
        if kl_after > float(target_kl) * 1.75:
            # Hard KL guard: revert overshoot step immediately!
            op_net.load_state_dict(prev_sd)
            opt.load_state_dict(prev_opt_sd)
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
        "epochs_done": epochs_done,
    }


def _eval_with_parcel_check(
    op_net, tac_net, P, dev, *, n_battles: int, horizon_s: int, sim_step, compiled_b: int, strat_pool, seed: int = 88001,
) -> Dict[str, Any]:
    ev = OP_T.eval_suite(
        op_net, tac_net, P, dev, n_battles=n_battles, per_side=20,
        horizon_s=horizon_s, seed=seed, sim_step=sim_step, compiled_b=compiled_b, strat_pool=strat_pool,
    )
    # Explicit fast 16-battle parcel legality audit (since eval_suite skips check_parcels when per_map > 16!)
    p_chk = OP_T.eval_suite(
        op_net, tac_net, P, dev, n_battles=16, per_side=20,
        horizon_s=180, seed=seed + 503, sim_step=None, compiled_b=0, strat_pool=strat_pool,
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
    protected = ("hybrid_v7", "hybrid_v6", "hybrid_v5", "hybrid_v4", "hybrid_v2", "hybrid_v1", "o2_positional_v4")
    assert out_dir.name not in protected, f"Refusing to overwrite protected checkpoint: {out_dir}"

    strat_pool = OP_T._load_strat_pool(args.strat_pool) if args.strat_pool else None
    train_pool, eval_pool = OP_T._split_strat_pool(strat_pool) if strat_pool else (None, None)

    opt = torch.optim.AdamW([p for p in op_net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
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
        f"=== OPERATIVE COUNTERFACTUAL DISCOVERY LAB (B={args.battles}, K={args.branches}, "
        f"sym_hold={args.hold_ticks*15+15}s, rollout={args.rollout_s}s, margin={args.margin}, lr={args.lr}, "
        f"beta_kl={args.beta_kl}, rounds={args.rounds}, min={args.minutes:.0f}m) ===",
        flush=True,
    )

    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [OP CF SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        ev0 = _eval_with_parcel_check(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
            sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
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
    snap_secs = tuple(int(x) for x in args.snap_secs.split(",") if x.strip())
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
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
        )
        disc_buf.extend(disc)
        anch_buf.extend(anch)
        rec = {"round": r_idx, "collect_s": round(time.time() - tr, 1), "collect": summ}

        if r_idx % args.update_every == 0 and disc_buf:
            up = update_op_cf(
                op_net, ref_net, opt, disc_buf, anch_buf, dev,
                epochs=args.epochs, beta_kl=args.beta_kl,
                anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
                seed=args.seed + r_idx,
            )
            rec["update"] = up
            disc_buf.clear()
            anch_buf.clear()
            updated_since_eval = True
            n_upds += 1
            print(
                f"  [OP R{r_idx:02d}] {mname} snaps={summ['snaps_total']} beat={summ['snaps_beat']} "
                f"({summ['beat_rate']:.0%}) uniq={summ['unique_exec_branches']} rej={summ['rejected_branches']} "
                f"adv={summ['mean_best_adv']:+.4f} | upd pi={up['pi_loss']:+.4f} kl={up['kl_after']:.4f} ({rec['collect_s']}s)",
                flush=True,
            )
        else:
            print(
                f"  [OP R{r_idx:02d}] {mname} snaps={summ['snaps_total']} beat={summ['snaps_beat']} "
                f"({summ['beat_rate']:.0%}) uniq={summ['unique_exec_branches']} rej={summ['rejected_branches']} buf={len(disc_buf)} ({rec['collect_s']}s)",
                flush=True,
            )

        if r_idx % args.eval_every == 0:
            ev = _eval_with_parcel_check(
                op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
                sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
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

    if disc_buf:
        up = update_op_cf(
            op_net, ref_net, opt, disc_buf, anch_buf, dev,
            epochs=args.epochs, beta_kl=args.beta_kl,
            anchor_kl_w=args.anchor_kl_w, target_kl=args.target_kl,
            seed=args.seed + 999,
        )
        n_upds += 1
        updated_since_eval = True
        print(f"  [OP FLUSH FINAL] upd={up}", flush=True)
    if updated_since_eval:
        ev = _eval_with_parcel_check(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, horizon_s=args.eval_horizon_s,
            sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
        )
        sc = (
            ev["trade_mean"] + 0.50 * (ev["win_rate"] - ev["loss_rate"])
            - 0.03 * ev.get("sh_overlap", 0.0) - 0.002 * ev.get("pingpongs_per_battle", 0.0)
            - 0.1 * ev["parcel_errors"]
        )
        ev_s = {k: v for k, v in ev.items() if k != "by_map"}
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
        seed=99107, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool,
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
    ap.add_argument("--snap-secs", default="45,90,135,180")
    ap.add_argument("--rollout-s", type=int, default=270)
    ap.add_argument("--short-s", type=int, default=75)
    ap.add_argument("--hold-ticks", type=int, default=1)
    ap.add_argument("--w-short", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--temp-awr", type=float, default=0.14)
    ap.add_argument("--opponents", default="ai_train,human_train,nearest")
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
