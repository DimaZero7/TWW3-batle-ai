"""Stage 2 Step-3B Trainer for `TacticNet4` (`--stage kd` and `--stage ppo`).

Implements the clean two-phase Stage 2 training schedule for `TacticNet4` (`kind="tactic_v4"`):
  - **3B.1 (`--stage kd`)**: Behavioral / bounded knowledge distillation under frozen `RelEntityBackboneV2`,
    frozen Operative (`O1` `rel_dpo_v1.pt` or `O2`), and teacher `TacticNet3` (`s4_rl_p13`).
    Learns clean explicit `ACT_ATTACK + PointerV4` (including useful `_assault_fill` targets from teacher
    rollouts), balanced `HOLD` vs `ATTACK`, `SideHeadV2` (with `0`-init bias & `NavMap` `P_passable`),
    and `PosHeadV2` (5 anchors via `observable_fire_geometry` + paired-threat `RETREAT_SAFE` oracle)
    WITHOUT copying raw `+107` `cb_mlp` logits!
  - **3B.2 (`--stage ppo`)**: Full-battle PPO under frozen Operative + frozen `RelEntityBackboneV2` with
    `OR.DISABLE_ASSAULT_FILL = True`, `TV4.OPEN_FLANK_POS = True`, `wave1_retreat_safe = True` (or
    `--no-wave1-retreat` ablation), strict conditional `log_prob` (`ActionHead -> PointerV4 + SideHead` | `PosHead`),
    strict `exec_override_mask` actor exclusion, KL tether to `3B.1` KD ref, `campaign_reward` returns,
    and soft idle-fire penalty.

All train/val pools strictly use `SPR_TRAIN_MAPS` with zero `family_id` leak and zero overlap with
`OOD_MAPS` or `P4_MAPS`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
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
from net.common import rel_backbone as RB1
from net.common import rel_backbone_v2 as RB2
from net.common import remaining_value as RV
from net.common import train_spr_v2 as TSPR
from net.common import vision_v2 as V2
from net.matchup import duel as DU
from net.operative import ckpt as OC
from net.operative import frame as FR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import ckpt as TK
from net.tactic import decide as DC
from net.tactic import net_v4 as TV4
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.unit import ckpt as UT
from net.unit import scripts as SC
from sim import scenario
from sim import terrain
from sim.params import load as load_params


# ---------------------------------------------------------------------------
# Helpers: IO, Checkpoint Loading, and Rollout Adapters
# ---------------------------------------------------------------------------

def atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _verify_sha256_sidecar(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    sc = Path(str(path) + ".sha256")
    if sc.is_file():
        expected = sc.read_text(encoding="utf-8", errors="ignore").strip().split()[0].lower()
        if actual != expected:
            raise RuntimeError(f"{path}: sha256 sidecar mismatch (expected={expected}, actual={actual})")
    return actual


def load_frozen_backbone_v2(path: Optional[str | Path], device: str | torch.device) -> RB2.RelEntityBackboneV2:
    if path is None:
        bb = RB2.RelEntityBackboneV2().to(device).eval()
    else:
        p = Path(path)
        _verify_sha256_sidecar(p)
        ck = torch.load(p, map_location=device, weights_only=False)
        sd = ck.get("rel_backbone") or ck
        d_node = int(ck.get("d_node", sd["node_in.0.weight"].shape[1] if "node_in.0.weight" in sd else V2.NODE_V2_DIM))
        d_edge = int(ck.get("d_edge", V2.EDGE_V2_DIM))
        d_model = int(ck.get("d_model", 128))
        inc_thr = bool(ck.get("include_threat", d_node == V2.NODE_V2_DIM))
        bb = RB2.RelEntityBackboneV2(
            d_node=d_node, d_edge=d_edge, d_model=d_model, include_threat=inc_thr,
        ).to(device)
        bb.load_state_dict(sd, strict=True)
        bb.eval()
    for prm in bb.parameters():
        prm.requires_grad_(False)
    return bb


def load_frozen_operative_for_tactic(
    path: Optional[str | Path],
    device: str | torch.device,
) -> Tuple[Any, Optional[Any], float, bool]:
    """Load frozen `OperativeNet` (`O1`) or `OperativeNet2` (`O2`), plus any bundled `Rel v1` adapter."""
    if path is None:
        from net.operative import net_v2 as ONN2
        op = ONN2.OperativeNet2().to(device).eval()
        for p in op.parameters():
            p.requires_grad_(False)
        return op, None, 1.0, True
    p = Path(path)
    _verify_sha256_sidecar(p)
    bundle = OC.restore_bundle(str(p), device)
    op = bundle["net"].eval()
    for prm in op.parameters():
        prm.requires_grad_(False)
    is_v2 = (bundle["ck"].get("kind") == OC.KIND_V2)
    op_rel = None if is_v2 else bundle["rel_backbone"]
    op_mix = float(bundle["rel_mix"])
    return op, op_rel, op_mix, is_v2


def make_op1_override(
    op_net: Any,
    op_rel_v1: Optional[RB1.RelEntityBackbone],
    op_rel_mix: float,
) -> Optional[Any]:
    """Return `op_override` so `O1` keeps using its `Rel v1` while `HybridRollout` holds `BB2` for `TacticNet4`."""
    if isinstance(op_net, ONN.OperativeNet) and op_rel_v1 is not None:
        def _op1_step(roll: HS.HybridRollout, raw_t: torch.Tensor, done_eff: torch.Tensor) -> bool:
            if roll.axes is None:
                roll.axes = FR.Axes.of(raw_t, roll.side_t, roll.st.bounds)
            inp = OIN.build(
                raw_t, roll.card, roll.side_t, roll.axes, roll.groups, roll.cmd_t,
                bounds=roll.st.bounds, K=roll.K, card_layers=True,
            )
            inp["rel_h"] = op_rel_v1(raw_t, roll.card, roll.side_t, axes=roll.axes, bounds=roll.st.bounds)["h"]
            inp["rel_mix"] = float(op_rel_mix)
            ctx = ONN.ctx_of(inp, raw_t, roll.axes, roll.groups)
            g_ord = HR.cyclic_g_order(roll.op_step_idx, roll.G)
            out_op, _ = op_net(
                inp, ctx, greedy=True,
                verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
            )
            live_b = (~done_eff) & ctx.own.any(1)
            roll.apply_op(out_op["new"], out_op["task"] & live_b[:, None], out_op["moved"], raw_t, done_eff=done_eff)
            return True
        return _op1_step
    return None


TRAIN_OPPONENTS = ("ai_train", "human_train", "ai_defend_hold", "flank_hunter")


def _build_batch_spec_from_entries(
    entries: Sequence[Dict[str, Any]],
    P: Any,
    device: str | torch.device,
    *,
    rng: random.Random,
    bid_base: int = 810_000,
    deterministic: bool = False,
    per_side: int = 20,
) -> Dict[str, Any]:
    """Build a batch spec from `entries`, supporting both single-map and mixed-map batches."""
    import zlib
    ent_maps = [str(ent.get("map") or "ksl_plains_01") for ent in entries]
    map_name = ent_maps[0]
    armies, plans, destroy_l, en_l, bids = [], [], [], [], []
    nav_cache: Dict[str, Any] = {}
    nav_list: List[Any] = []
    opps = TRAIN_OPPONENTS
    for i, (ent, ent_map) in enumerate(zip(entries, ent_maps)):
        if ent_map not in nav_cache:
            nav_cache[ent_map] = OP_T._get_nav_map(ent_map)
        nav_list.append(nav_cache[ent_map])
        army_b = copy.deepcopy(ent["army"])
        army_b["sides"] = {int(k): v for k, v in army_b["sides"].items()}
        plan_b = copy.deepcopy(ent["plan"])
        task_s = str(plan_b.get("task", "destroy"))
        armies.append(army_b)
        plans.append(plan_b)
        destroy_l.append(task_s == "destroy")
        if deterministic:
            key_s = str(ent.get("id") or f"{ent_map}_{i}").encode("utf-8")
            h_u = zlib.crc32(key_s)
            en_l.append(str(ent.get("enemy_script") or opps[h_u % len(opps)]))
            bids.append(int(bid_base) + int(h_u % 50_000) * 3 + i)
        else:
            en_l.append(str(ent.get("enemy_script") or rng.choice(opps)))
            bids.append(bid_base + i * 3)
    st = scenario.build(armies, P, device=device, per_side=int(per_side))
    B = int(st.B)
    from sim import state as _SS
    st.u[_SS.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()
    by_map: Dict[str, List[int]] = {}
    for i, ent_map in enumerate(ent_maps):
        by_map.setdefault(ent_map, []).append(i)
    if len(by_map) == 1:
        mid = DU.map_id(map_name)
        if mid is not None and int(mid) >= 0:
            terrain.set_map(st, mid)
    else:
        for ent_map, rows in by_map.items():
            mid = DU.map_id(ent_map)
            if mid is not None and int(mid) >= 0:
                terrain.set_map(st, mid, battles=rows)
    return {
        "st": st,
        "card": UT.cards(st, device).float(),
        "destroy": torch.tensor(destroy_l, dtype=torch.bool, device=device),
        "enemy_scripts": en_l,
        "map_name": map_name if len(by_map) == 1 else "mixed",
        "nav_list": nav_list,
        "plans": plans,
    }


def _chunk_by_map(
    entries: Sequence[Dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    *,
    shuffle: bool = True,
) -> List[List[Dict[str, Any]]]:
    return PR.chunk_by_map(entries, batch_size, rng, shuffle=shuffle)


def _assign_scripts(chunk, rng):
    # Consume exactly the same random choices in the parent, including CRN's next iteration.
    return [dict(e, enemy_script=e.get("enemy_script") or rng.choice(TRAIN_OPPONENTS)) for e in chunk]


def rollout_runtime(device, no_compile, compile_b):
    # Keep terrain table shapes stable for Inductor. Load navigation only for this chunk.
    for name in TSPR.SPR_TRAIN_MAPS:
        DU.map_id(name)
    return load_params(), PR.stepper(device, no_compile, compile_b)


def collect_split(args, root, name, pool, models, device, max_sec, seed, fn, cap=None):
    rng = random.Random(seed)
    workers = getattr(args, "workers", 1)
    chunks = _chunk_by_map(pool, args.batch_size, rng)
    jobs = [(_assign_scripts(chunk, rng), name == "val") for chunk in chunks]
    shared = (models, device, max_sec, args.batch_size, args.no_compile)
    return PR.run_jobs(
        root, name, jobs, fn, shared, workers=workers, cap=cap, device=device,
        compile_b=None if args.no_compile else args.batch_size, maps=TSPR.SPR_TRAIN_MAPS,
    )


# ---------------------------------------------------------------------------
# Shared Snapshot Construction for TacticNet4 (Exact Parity with Runtime)
# ---------------------------------------------------------------------------

def _capture_tactic4_inputs_from_view(
    view: OR.View,
    raw_full: torch.Tensor,
    bb2: RB2.RelEntityBackboneV2,
    card75_all: torch.Tensor,
    uh_all: Optional[torch.Tensor],
    vg_all: Optional[torch.Tensor],
    ox_all: Optional[torch.Tensor],
    oz_all: Optional[torch.Tensor],
    hist5_all: Optional[torch.Tensor],
    *,
    axes: Optional[FR.Axes] = None,
    nav_list: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Build exact detached `TacticNet4` forward arguments from a live `OR.View` (used during KD capture)."""
    fx = view.fx
    p = view.parcel
    bi = p.bi
    dev = raw_full.device
    B_all = raw_full.shape[0]
    side_all = torch.ones(B_all, dtype=torch.long, device=dev)
    with torch.no_grad():
        bb_out = bb2(
            raw_full, card75_all, side_all,
            axes=axes, bounds=view.bounds, ox=ox_all, oz=oz_all, hist5=hist5_all,
            unit_h=uh_all, veg_m=vg_all, nav_list=nav_list,
        )
    S = raw_full[bi]
    h_full = bb_out["h"][bi]
    c75 = card75_all[bi]
    uh = None if uh_all is None else uh_all[bi]
    vg = None if vg_all is None else vg_all[bi]
    R, G = fx.R, fx.G
    K = fx.K
    I = TR.I

    g_slot = torch.where(fx.my >= 0, fx.my, torch.full_like(fx.my, -1))
    sl_g = g_slot.clamp(min=0)
    cand_slot = fx.slot
    e_pairs = TV4.select_pair_edges(bb_out["edge"], bi, g_slot, cand_slot)
    own_side_r = torch.where(fx.my >= 0, S[..., I["side"]].round().long().gather(1, sl_g), torch.zeros_like(sl_g))
    own_side_r = own_side_r.amax(dim=1).clamp(min=1)

    w0 = OR.Walk(fx)
    legal = torch.stack([w0.open(g) for g in range(G)], dim=1) & fx.able[:, :, None]

    if view.command is not None:
        vp = view.command[:, None, :len(DC.VERBS) + len(DC.PACES)].expand(R, G, len(DC.VERBS) + len(DC.PACES))
    else:
        vp = torch.zeros((R, G, len(DC.VERBS) + len(DC.PACES)), dtype=torch.float32, device=dev)
        vp[:, :, DC.VERBS.index("hold")] = 1.0
        vp[:, :, len(DC.VERBS) + DC.PACES.index("any")] = 1.0

    nav_list = getattr(view, "nav_list", None)
    heading_r = p.heading()
    in_transit = getattr(view, "in_transit", None)
    cd_active = getattr(view, "cd_active", None)
    already_adv = getattr(view, "already_adv", None)
    can_move = fx.able & ~fx.g_m
    if in_transit is not None:
        can_move = can_move & ~in_transit
    if cd_active is not None:
        can_move = can_move & ~cd_active
    pos_data = TV4.compute_pos_candidates_and_features(
        S, c75, own_side_r, g_slot, heading_r,
        bounds=view.bounds, nav_list=nav_list, unit_height=uh, veg_m=vg,
        can_move=can_move, already_adv_b=already_adv, g_striking=fx.striking,
    )
    order_state = TV4.build_order_state(fx, float(getattr(view, "now", 0.0)), in_transit=in_transit)
    side_geom = TV4.compute_side_geom(S, g_slot, cand_slot)
    own_dh = S[..., TR.I["depth"]].float().gather(1, sl_g).clamp(min=1.0) * 0.5
    p_passable_base = TV4.compute_side_passable(S, cand_slot, nav_list=nav_list, bounds=view.bounds, own_depth_half=own_dh)
    p_passable = p_passable_base if p_passable_base.ndim == 4 else p_passable_base[:, None, :, :].expand(R, G, K, 2)
    is_ranged_g = (c75[..., SG.CAST_MISSILE_COL].float().gather(1, sl_g) > 0.5) & (g_slot >= 0)
    ctx_pt = getattr(fx, "ctx_prev_tgt", None)

    return {
        "row_idx": view.row.detach().clone(),
        "g_slot": g_slot.detach(),
        "cand_slot": cand_slot.detach(),
        "legal": legal.detach(),
        "vp": vp.detach(),
        "h_full": h_full.detach(),
        "e_pairs": e_pairs.detach(),
        "pos_data": {k: v.detach() for k, v in pos_data.items()},
        "order_state": order_state.detach(),
        "side_geom": side_geom.detach(),
        "p_passable": p_passable.detach(),
        "in_melee": fx.g_m.detach(),
        "is_ranged_g": is_ranged_g.detach(),
        "able": fx.able.detach(),
        "striking": fx.striking.detach(),
        "pre_sk": view.order["skill"].detach(),
        "pre_tg": view.order["tgt"].detach(),
        "pre_side": view.order["side"].detach(),
        "ctx_prev_tgt": (torch.full_like(fx.my, -1) if ctx_pt is None else ctx_pt.detach()),
        "fx": fx,
        "S": S.detach(),
    }


def _oracle_pos_anchor(
    cap: Dict[str, Any],
    *,
    legal_override: Optional[torch.Tensor] = None,
    post_skill: Optional[torch.Tensor] = None,
    post_did_rep: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute clean physics-based PosHead anchor targets `[R, G]` and should-reposition mask `[R, G]`."""
    feats = cap["pos_data"]["cand_feats"]  # [R, G, 5, 10]
    p_legal = cap["pos_data"]["pos_legal"]  # [R, G, 5]
    is_rng = cap["is_ranged_g"]             # [R, G]
    leg = cap["legal"] if legal_override is None else legal_override
    able = cap.get("able", cap["g_slot"] >= 0)
    has_open = able & leg.any(dim=-1)
    active = able & ~cap["in_melee"]

    # Named PosHead physical candidate feature indices from net_v4.py
    keep_gap = feats[..., TV4.POS_KEEP, TV4.PF_NEAREST_GAP]
    ret_gap = feats[..., TV4.POS_RETREAT_SAFE, TV4.PF_NEAREST_GAP]
    # RETREAT_SAFE ONLY when a real visible enemy is dangerously close (0.001 < keep_gap <= 0.35 -> <= 35m)
    # AND retreating actually increases nearest-enemy gap by > 12m (never spam on t=0..60s pre-contact!)
    thr_near = (keep_gap > 0.001) & (keep_gap <= 0.35) & (ret_gap > keep_gap + 0.12)
    want_retreat = active & is_rng & thr_near & p_legal[..., TV4.POS_RETREAT_SAFE]

    # Shooter with visible enemy in range scale (0.001 < keep_gap <= 1.6), 0 open targets,
    # FLANK_LEFT/RIGHT genuinely opens fire targets, and teacher did not choose ATTACK
    f_l = feats[..., TV4.POS_FLANK_LEFT, TV4.PF_DELTA_OPEN]
    f_r = feats[..., TV4.POS_FLANK_RIGHT, TV4.PF_DELTA_OPEN]
    f_l = f_l.masked_fill(~p_legal[..., TV4.POS_FLANK_LEFT], -torch.inf)
    f_r = f_r.masked_fill(~p_legal[..., TV4.POS_FLANK_RIGHT], -torch.inf)
    best_flank_v = torch.maximum(f_l, f_r)
    flank_pos = torch.where(f_l >= f_r, torch.full_like(cap["g_slot"], TV4.POS_FLANK_LEFT), torch.full_like(cap["g_slot"], TV4.POS_FLANK_RIGHT))
    not_teacher_atk = torch.ones_like(active) if post_skill is None else (post_skill != SC.ATTACK)
    want_flank = (
        active & is_rng & (~want_retreat) & (~has_open)
        & (keep_gap > 0.001) & (keep_gap <= 1.6)
        & (best_flank_v > 0.0) & not_teacher_atk
    )

    # ADVANCE_SHIELD ONLY when the real T3 teacher itself triggered reposition on a non-ranged unit
    did_adv = torch.zeros_like(active) if post_did_rep is None else post_did_rep.bool()
    want_adv = active & (~is_rng) & did_adv & (~want_retreat) & (~want_flank) & p_legal[..., TV4.POS_ADVANCE_SHIELD]

    pos_tgt = torch.full_like(cap["g_slot"], TV4.POS_KEEP)
    pos_tgt = torch.where(want_adv, torch.full_like(pos_tgt, TV4.POS_ADVANCE_SHIELD), pos_tgt)
    pos_tgt = torch.where(want_flank, flank_pos, pos_tgt)
    pos_tgt = torch.where(want_retreat, torch.full_like(pos_tgt, TV4.POS_RETREAT_SAFE), pos_tgt)
    want_rep = (want_retreat | want_flank | want_adv)
    return pos_tgt, want_rep


def build_kd_labels_and_walk_seq(
    cap: Dict[str, Any],
    t_out: Dict[str, Any],
    post_skill: torch.Tensor,
    post_tgt_slot: torch.Tensor,
    post_approach: torch.Tensor,
    post_did_rep: torch.Tensor,
    *,
    teacher_has_null: bool = True,
) -> Dict[str, torch.Tensor]:
    """Reconstruct sequential `Walk` inputs + clean KD labels (`ACT_KEEP/HOLD/ATTACK/REPOSITION`, shifted soft ptr, `approach`)."""
    g_slot = cap["g_slot"]
    cand_slot = cap["cand_slot"]
    active = cap["able"]
    in_melee = cap["in_melee"]
    is_ranged_g = cap["is_ranged_g"]
    striking = cap["striking"]
    fx = cap["fx"]
    R, G = g_slot.shape
    K = cand_slot.shape[1]
    dev = g_slot.device

    match_k = (cand_slot[:, None, :] == post_tgt_slot[:, :, None]) & (post_tgt_slot[:, :, None] >= 0)
    has_k = match_k.any(dim=-1)
    tgt_k = match_k.float().argmax(dim=-1) if K else torch.zeros_like(g_slot)

    eff_prev_row = fx.row_of_slot(cap["ctx_prev_tgt"])
    legal0 = cap.get("legal")
    if legal0 is None:
        w_pre = OR.Walk(fx)
        legal0 = (torch.stack([w_pre.open(g) for g in range(G)], dim=1) & active[:, :, None]) if K > 0 else torch.zeros((R, G, 0), dtype=torch.bool, device=dev)

    # P1.5: Finalize action labels (including PosHead ACT_REPOSITION replacement) BEFORE sequential Walk!
    legal_exec0 = (has_k & legal0.gather(2, tgt_k[..., None]).squeeze(-1)) if K > 0 else torch.zeros_like(active)
    eff_pre_tg = torch.where(cap["ctx_prev_tgt"] >= 0, cap["ctx_prev_tgt"], cap["pre_tg"])
    eff_pre_sk = torch.where(cap["ctx_prev_tgt"] >= 0, torch.full_like(cap["pre_sk"], SC.ATTACK), cap["pre_sk"])
    same_order = (post_skill == eff_pre_sk) & (post_tgt_slot == eff_pre_tg) & (~post_did_rep)

    pos_tgt, want_rep_raw = _oracle_pos_anchor(
        cap, legal_override=legal0, post_skill=post_skill, post_did_rep=post_did_rep,
    )
    striking_protect = (~in_melee) & (~is_ranged_g) & striking
    want_rep = active & want_rep_raw & (~in_melee) & (~striking_protect) & cap["pos_data"]["pos_legal"][..., 1:].any(dim=-1)

    is_att0 = active & (~in_melee) & (~want_rep) & (post_skill == SC.ATTACK) & legal_exec0 & (~same_order) & (~post_did_rep)
    is_keep = active & (~want_rep) & (in_melee | same_order)
    act_tgt = torch.full((R, G), TV4.ACT_HOLD, dtype=torch.long, device=dev)
    act_tgt = torch.where(is_keep, torch.full_like(act_tgt, TV4.ACT_KEEP), act_tgt)
    act_tgt = torch.where(is_att0, torch.full_like(act_tgt, TV4.ACT_ATTACK), act_tgt)
    act_tgt = torch.where(want_rep, torch.full_like(act_tgt, TV4.ACT_REPOSITION), act_tgt)
    act_tgt = torch.where(striking_protect & (act_tgt == TV4.ACT_HOLD), torch.full_like(act_tgt, TV4.ACT_KEEP), act_tgt)

    # Sequential Walk driven strictly by finalized `act_tgt` labels; any ATTACK->HOLD downgrade releases immediately inside loop
    w_seq = OR.Walk(fx)
    leg_l, walk_l, held_l = [], [], []
    for g in range(G):
        leg_g = (w_seq.open(g) & active[:, g:g + 1]) if K > 0 else torch.zeros((R, 0), dtype=torch.bool, device=dev)
        walk_g = TV4._walk_pair_with_prev(fx, g, w_seq.count, eff_prev_row) if K > 0 else torch.zeros((R, 0, 7), dtype=torch.float32, device=dev)
        held_g = TV4._held_flanks(w_seq)
        leg_l.append(leg_g)
        walk_l.append(walk_g)
        held_l.append(held_g)
        if K > 0:
            is_att_cand_g = active[:, g] & (act_tgt[:, g] == TV4.ACT_ATTACK)
            open_g = has_k[:, g] & leg_g.gather(1, tgt_k[:, g:g + 1])[:, 0]
            downgrade_g = is_att_cand_g & (~open_g)
            if bool(downgrade_g.any()):
                act_tgt[:, g] = torch.where(downgrade_g, torch.full_like(act_tgt[:, g], TV4.ACT_HOLD), act_tgt[:, g])
            rel_g = active[:, g] & ((act_tgt[:, g] == TV4.ACT_HOLD) | (act_tgt[:, g] == TV4.ACT_REPOSITION))
            if bool(rel_g.any()):
                w_seq.release(g, rel_g)
            att_g = is_att_cand_g & open_g
            if bool(att_g.any()):
                same_atk_g = (fx.order["skill"][:, g] == SC.ATTACK) & (w_seq.t_row[:, g] == tgt_k[:, g])
                give_g = att_g & (~same_atk_g)
                if bool(give_g.any()):
                    w_seq.give(g, tgt_k[:, g], give_g, approach=post_approach[:, g])
        else:
            downgrade_g = active[:, g] & (act_tgt[:, g] == TV4.ACT_ATTACK)
            if bool(downgrade_g.any()):
                act_tgt[:, g] = torch.where(downgrade_g, torch.full_like(act_tgt[:, g], TV4.ACT_HOLD), act_tgt[:, g])
            rel_g = active[:, g] & ((act_tgt[:, g] == TV4.ACT_HOLD) | (act_tgt[:, g] == TV4.ACT_REPOSITION))
            if bool(rel_g.any()):
                w_seq.release(g, rel_g)
    legal_seq = torch.stack(leg_l, dim=1)
    walk_seq = torch.stack(walk_l, dim=1)
    held_seq = torch.stack(held_l, dim=1)

    legal_exec_seq = (has_k & legal_seq.gather(2, tgt_k[..., None]).squeeze(-1)) if K > 0 else torch.zeros_like(active)
    is_att = (act_tgt == TV4.ACT_ATTACK) & legal_exec_seq
    keep_ptr = (active & (act_tgt == TV4.ACT_KEEP) & same_order
                & (post_skill == SC.ATTACK) & legal_exec_seq)

    side_tgt = torch.where(is_att, post_approach.clamp(0, 2), torch.zeros_like(post_approach))

    # P0.2: TacticNet3 logits are [NULL, k=0..K-1] -> slice [..., 1:K+1]! Skip soft KL on _assault_fill / non-pointer rows
    t_lg = t_out.get("logits")
    t_raw_k = t_out.get("k")
    if t_lg is not None and K > 0:
        if teacher_has_null:
            assert t_lg.shape[-1] == K + 1, f"Expected T3 logits [..., K+1={K+1}], got {tuple(t_lg.shape)}"
            tl_k = t_lg[..., 1:K + 1]
        else:
            tl_k = t_lg[..., :K]
        tl_k = tl_k.clamp(-6.0, 6.0).masked_fill(~legal_seq, -1e9)
        soft_ptr = F.softmax(tl_k / 1.5, dim=-1)
        soft_ptr = torch.where(legal_seq.any(dim=-1, keepdim=True), soft_ptr, torch.zeros_like(soft_ptr))
        teacher_picked = (t_raw_k >= 0) & (t_raw_k == tgt_k) if t_raw_k is not None else torch.ones_like(is_att)
        has_soft_ptr = is_att & teacher_picked & legal_seq.any(dim=-1)
    else:
        soft_ptr = torch.zeros((R, G, K), dtype=torch.float32, device=dev)
        has_soft_ptr = torch.zeros_like(is_att)

    # Pre-tick non-attacking unit with an open target (tracks opening fire / charge recall & precision)
    pre_idle = active & (~in_melee) & (eff_pre_sk != SC.ATTACK)
    open_idle_mask = pre_idle & (legal_seq.any(dim=-1) if K > 0 else torch.zeros_like(active))

    return {
        "legal": legal_seq,
        "walk_state": walk_seq,
        "held_state": held_seq,
        "act_tgt": act_tgt,
        "keep_ptr": keep_ptr,
        "ptr_tgt": torch.where(is_att | keep_ptr, tgt_k, torch.zeros_like(tgt_k)),
        "ptr_soft": soft_ptr,
        "has_soft_ptr": has_soft_ptr,
        "side_tgt": side_tgt,
        "pos_tgt": pos_tgt,
        "is_att": is_att,
        "want_rep": want_rep,
        "open_idle_mask": open_idle_mask,
    }


# ---------------------------------------------------------------------------
# 3B.1: Clean Knowledge Distillation (`--stage kd`)
# ---------------------------------------------------------------------------

def _kd_job(job, shared, sink):
    chunk, check_parcels = job
    models, device, max_sec, batch_size, no_compile = shared
    P, sim_step = rollout_runtime(device, no_compile, batch_size)
    _collect_kd_samples(
        chunk, *models, P, sim_step, device, max_sec=max_sec, cap_per_split=sink.limit,
        check_parcels=check_parcels, sink=sink,
    )


def _collect_kd_samples(
    entries: Sequence[Dict[str, Any]],
    bb2: RB2.RelEntityBackboneV2,
    op_net: Any,
    op_rel_v1: Optional[RB1.RelEntityBackbone],
    op_mix: float,
    teacher_tac: Any,
    P: Any,
    sim_step: Any,
    device: str | torch.device,
    *,
    batch_size: int = 8,
    max_sec: int = 180,
    seed: int = 42,
    cap_per_split: int = 800,
    check_parcels: bool = False,
    err_out: Optional[Dict[str, int]] = None,
    sink: Optional[PR.ChunkWriter] = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(int(seed))
    chunks = _chunk_by_map(entries, batch_size, rng, shuffle=True) if sink is None else [entries]
    samples = [] if sink is None else sink
    op_ovr = make_op1_override(op_net, op_rel_v1, op_mix)
    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    p_errs = 0
    c_errs = 0

    try:
        # Teacher runs with assault fill ON so helpful assault fills teach explicit PointerV4 choices
        OR.DISABLE_ASSAULT_FILL = False
        for ch in chunks:
            if len(samples) >= cap_per_split:
                break
            spec = _build_batch_spec_from_entries(ch, P, device, rng=rng, bid_base=820_000)
            roll = HS.HybridRollout(
                spec, op_net, teacher_tac, P, device,
                greedy_op=True, greedy_tac=True, check_parcels=check_parcels,
                widen_shooter_lord_targets=False,
                rel_backbone=(None if op_rel_v1 is not None else bb2),
                rel_mix=(0.0 if op_rel_v1 is not None else 1.0),
            )
            pext = V2.passport_75_from_state(roll.st, device=device)
            card75, uh, vg = pext["card75"], pext["unit_h"], pext["veg_m"]

            captured_tick: List[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]] = []
            orig_player = roll.engine.player
            roll.engine.tac.player = None  # ensure wrapper below is used cleanly

            class _TeacherWrap(nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner
                    self.net = getattr(inner, "net", None)
                    self.allow = getattr(inner, "allow", (0, 2))
                    self.needs_input = getattr(inner, "needs_input", False)

                def forward(self, view: OR.View):
                    # Capture exact view inputs BEFORE teacher acts (using runtime axes + already_adv if unset)
                    ox, oz = roll._current_ox_oz()
                    h5 = roll.history.features(roll.reload_s, roll.has_miss)
                    if getattr(view, "already_adv", None) is None:
                        tac_e = roll.engine.tac
                        bi_e = tac_e.bi[view.row]
                        stand_p = (roll.last_raw[bi_e, :, TR.I["alive"]] > 0) & ~(roll.last_raw[bi_e, :, TR.I["r"]] > 0) & ~(roll.last_raw[bi_e, :, TR.I["s"]] > 0)
                        sh_m_e = SG.is_missile_infantry(roll.card)[bi_e]
                        rep_all_e = (tac_e.reposition_on & tac_e.mine & (~tac_e.ranged_row)[:, None]).view(tac_e.B, tac_e.G, tac_e.N)
                        view.already_adv = ((rep_all_e[bi_e].any(dim=1) & (~sh_m_e)) & stand_p).any(dim=1)
                    nav_all_kd = roll.engine.tac._pos_nav
                    cap = _capture_tactic4_inputs_from_view(
                        view, roll.last_raw, bb2, card75, uh, vg, ox, oz, h5,
                        axes=roll.axes, nav_list=nav_all_kd,
                    )
                    if isinstance(self.net, TV4.TacticNet4) and getattr(view, "rel_h", None) is None:
                        with torch.no_grad():
                            bb_t = bb2(
                                roll.last_raw, card75, roll.side_t,
                                axes=roll.axes, bounds=view.bounds, ox=ox, oz=oz, hist5=h5,
                                unit_h=uh, veg_m=vg, nav_list=nav_all_kd,
                            )
                        view.rel_h = bb_t["h"]
                        view.rel_edge = bb_t["edge"]
                        view.card75 = card75
                        view.rel_raw = roll.last_raw
                        view.rel_bi = view.parcel.bi
                        view.unit_h = uh
                        view.veg_m = vg
                    t_out = self.inner(view)
                    raw_o = getattr(self.inner, "last", None) or t_out
                    captured_tick.append((cap, {
                        "k": raw_o["k"].detach() if torch.is_tensor(raw_o.get("k")) else None,
                        "approach": raw_o["approach"].detach() if torch.is_tensor(raw_o.get("approach")) else None,
                        "logits": raw_o["logits"].detach() if torch.is_tensor(raw_o.get("logits")) else None,
                    }))
                    return t_out

            wrapped = _TeacherWrap(orig_player)
            roll.engine.player = wrapped
            roll.engine.tac.player = wrapped

            def _post_tac(r_obj: HS.HybridRollout, _raw: torch.Tensor) -> None:
                if not captured_tick:
                    return
                cap, t_out = captured_tick.pop(0)
                row_idx = cap["row_idx"]
                g_slot = cap["g_slot"]
                cand_slot = cap["cand_slot"]
                R, G = g_slot.shape
                active = cap["able"]
                sl_g = g_slot.clamp(min=0)

                post_skill = r_obj.engine.tac.skill[row_idx].gather(1, sl_g)
                post_tgt_slot = r_obj.engine.tac.tgt[row_idx].gather(1, sl_g)
                post_approach = r_obj.engine.tac.approach[row_idx].gather(1, sl_g)
                post_did_rep = r_obj.engine.tac.did_reposition[row_idx].gather(1, sl_g)

                lbl = build_kd_labels_and_walk_seq(
                    cap, t_out, post_skill, post_tgt_slot, post_approach, post_did_rep,
                    teacher_has_null=not isinstance(teacher_tac, TV4.TacticNet4),
                )

                # Store compactly on CPU
                if bool(active.any()) and len(samples) < cap_per_split:
                    samples.append({
                        "h_full": cap["h_full"].cpu(),
                        "e_pairs": cap["e_pairs"].cpu(),
                        "g_slot": g_slot.cpu(),
                        "cand_slot": cand_slot.cpu(),
                        "legal": lbl["legal"].cpu(),
                        "vp": cap["vp"].cpu(),
                        "pos_data": {k: cap["pos_data"][k].cpu() for k in ("cand_feats", "pos_legal")},
                        "walk_state": lbl["walk_state"].cpu(),
                        "held_state": lbl["held_state"].cpu(),
                        "order_state": cap["order_state"].cpu(),
                        "able": active.cpu(),
                        "striking": cap["striking"].cpu(),
                        "side_geom": cap["side_geom"].cpu(),
                        "p_passable": cap["p_passable"].cpu(),
                        "in_melee": cap["in_melee"].cpu(),
                        "is_ranged_g": cap["is_ranged_g"].cpu(),
                        "act_tgt": lbl["act_tgt"].cpu(),
                        "keep_ptr": lbl["keep_ptr"].cpu(),
                        "ptr_tgt": lbl["ptr_tgt"].cpu(),
                        "ptr_soft": lbl["ptr_soft"].cpu(),
                        "has_soft_ptr": lbl["has_soft_ptr"].cpu(),
                        "side_tgt": lbl["side_tgt"].cpu(),
                        "pos_tgt": lbl["pos_tgt"].cpu(),
                        "is_att": lbl["is_att"].cpu(),
                        "want_rep": lbl["want_rep"].cpu(),
                        "open_idle_mask": lbl["open_idle_mask"].cpu(),
                    })

            for sec in PR.seconds(spec["map_name"], max_sec, "tactic-kd"):
                before = len(samples)
                done_eff = roll.step_second(sim_step, op_override=op_ovr, post_tactic_hook=_post_tac)
                if sink is not None:
                    sink.record_errors(roll, before)
                if bool(done_eff.all()) or len(samples) >= cap_per_split:
                    break
            p_errs += int(roll.parcel_errors)
            c_errs += int(getattr(roll, "contract_errors", 0))
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
    if err_out is not None:
        err_out["parcel_errors"] = p_errs
        err_out["contract_errors"] = c_errs
    return samples if sink is None else []


_ACTION_WEIGHTS = (0.25, 1.5, 2.5, 1.5)
_POS_WEIGHTS = (0.25, 2.0, 2.0, 2.0, 1.5)


def _teacher_balance(head, counts, weights):
    total = sum(counts.values())
    print(f"[Tac4-KD {head}] class             count      freq    weight  freq*weight")
    masses = []
    for (name, count), weight in zip(counts.items(), weights):
        freq = count / max(total, 1)
        masses.append(freq * weight)
        print(f"{name:16} {count:9d} {freq:9.3%} {weight:9g} {masses[-1]:12.6g}")
    if not total:
        print(f"WARN {head}: no teacher labels")
    elif max(masses) > 3 * min(masses):
        ratio = max(masses) / min(masses) if min(masses) else math.inf
        print(f"WARN {head}: effective class imbalance {ratio:.4g}x > 3x")


def _parse_action_weights(value):
    weights = tuple(float(v) for v in value.split(","))
    if len(weights) != 4 or not all(math.isfinite(v) and v > 0 for v in weights):
        raise argparse.ArgumentTypeError("expected four positive weights for KEEP,HOLD,ATTACK,REPOSITION")
    return weights


def _parse_keep_weight(value):
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise argparse.ArgumentTypeError("expected a non-negative KEEP pointer weight")
    return weight


def _kd_loss_on_sample(
    tac4: TV4.TacticNet4,
    samp: Dict[str, Any],
    device: str | torch.device,
    *, action_weights=_ACTION_WEIGHTS, keep_pointer_weight=0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    h_full = samp["h_full"].to(device)
    e_pairs = samp["e_pairs"].to(device)
    g_slot = samp["g_slot"].to(device)
    cand_slot = samp["cand_slot"].to(device)
    legal = samp["legal"].to(device)
    vp = samp["vp"].to(device)
    pos_data = {k: v.to(device) for k, v in samp["pos_data"].items()}
    walk_state = samp["walk_state"].to(device)
    held_state = samp["held_state"].to(device) if "held_state" in samp else None
    order_state = samp["order_state"].to(device) if "order_state" in samp else None
    able = samp["able"].to(device) if "able" in samp else (g_slot >= 0)
    striking = samp["striking"].to(device) if "striking" in samp else None
    side_geom = samp["side_geom"].to(device)
    p_passable = samp["p_passable"].to(device)
    in_melee = samp["in_melee"].to(device)
    is_ranged_g = samp["is_ranged_g"].to(device)
    pt_t = samp["ptr_tgt"].to(device)

    # P1.2: Teacher-force `target=ptr_tgt` so `SideHeadV2` evaluates on teacher's chosen target!
    # (`action_logits`, `ptr_logits`, and `pos_logits` are independent of `given["target"]`.)
    out = tac4(
        h_full, e_pairs, g_slot, cand_slot, legal, vp, pos_data, edges_selected=True,
        walk_state=walk_state, held_state=held_state, order_state=order_state,
        striking=striking, side_geom=side_geom, p_passable=p_passable,
        in_melee=in_melee, is_ranged_g=is_ranged_g, g_able=able,
        given={"target": pt_t}, greedy=True,
    )
    active = able
    act_tgt = samp["act_tgt"].to(device)
    act_lg = out["action_logits"]
    # Filter to legally available action labels
    act_ok = active & (act_lg.gather(-1, act_tgt[..., None]).squeeze(-1) > TV4.NEG * 0.5)

    w_act = torch.tensor(action_weights, dtype=torch.float32, device=device)
    if bool(act_ok.any()):
        loss_act = F.cross_entropy(act_lg[act_ok].float(), act_tgt[act_ok], weight=w_act)
    else:
        loss_act = torch.zeros((), device=device)

    open_idle = samp.get("open_idle_mask")
    if open_idle is not None:
        m_open = act_ok & open_idle.to(device)
        act_pred = act_lg.argmax(dim=-1)
        tp_o = float((m_open & (act_tgt == TV4.ACT_ATTACK) & (act_pred == TV4.ACT_ATTACK)).sum().item())
        fn_o = float((m_open & (act_tgt == TV4.ACT_ATTACK) & (act_pred != TV4.ACT_ATTACK)).sum().item())
        fp_o = float((m_open & (act_tgt != TV4.ACT_ATTACK) & (act_pred == TV4.ACT_ATTACK)).sum().item())
    else:
        tp_o = fn_o = fp_o = 0.0

    # PointerV4 loss (0.7 hard CE + 0.3 bounded KL ONLY on rows where teacher chose Pointer, skipping _assault_fill)
    is_att = samp["is_att"].to(device) & legal.any(dim=-1)
    ptr_lg = out["ptr_logits"]
    if bool(is_att.any()) and ptr_lg.shape[-1] > 0:
        ok_p = is_att & (ptr_lg.gather(-1, pt_t[..., None]).squeeze(-1) > TV4.NEG * 0.5)
        if bool(ok_p.any()):
            loss_ptr_h = F.cross_entropy(ptr_lg[ok_p].float(), pt_t[ok_p])
            has_soft = samp.get("has_soft_ptr")
            ok_soft = ok_p & has_soft.to(device) if has_soft is not None else ok_p
            if bool(ok_soft.any()):
                ps = samp["ptr_soft"].to(device)[ok_soft].float()
                lp_cur = F.log_softmax(ptr_lg[ok_soft].float(), dim=-1)
                m_leg = legal[ok_soft]
                loss_ptr_s = -(ps * torch.where(m_leg, lp_cur, torch.zeros_like(lp_cur))).sum(dim=-1).mean()
                loss_ptr = 0.7 * loss_ptr_h + 0.3 * loss_ptr_s
            else:
                loss_ptr = loss_ptr_h
        else:
            loss_ptr = torch.zeros((), device=device)
    else:
        loss_ptr = torch.zeros((), device=device)

    # KEEP teaches the existing legal target without changing Walk, side or soft ATTACK labels.
    loss_keep = torch.zeros((), device=device)
    if keep_pointer_weight and "keep_ptr" in samp and ptr_lg.shape[-1]:
        keep = act_ok & (act_tgt == TV4.ACT_KEEP) & samp["keep_ptr"].to(device)
        keep &= legal.gather(-1, pt_t[..., None]).squeeze(-1)
        keep &= ptr_lg.gather(-1, pt_t[..., None]).squeeze(-1) > TV4.NEG * 0.5
        if bool(keep.any()):
            loss_keep = F.cross_entropy(ptr_lg[keep].float(), pt_t[keep])

    # SideHeadV2 loss
    side_lg = out["side_logits"]
    side_tgt = samp["side_tgt"].to(device)
    if bool(is_att.any()):
        ok_s = is_att & (side_lg.gather(-1, side_tgt[..., None]).squeeze(-1) > TV4.NEG * 0.5)
        loss_side = F.cross_entropy(side_lg[ok_s].float(), side_tgt[ok_s]) if bool(ok_s.any()) else torch.zeros((), device=device)
    else:
        loss_side = torch.zeros((), device=device)

    # PosHeadV2 loss (balanced class weights for [KEEP, RETREAT_SAFE, FLANK_LEFT, FLANK_RIGHT, ADVANCE_SHIELD])
    want_rep = samp["want_rep"].to(device)
    pos_lg = out["pos_logits"]
    pos_tgt = samp["pos_tgt"].to(device)
    w_pos = torch.tensor(_POS_WEIGHTS, dtype=torch.float32, device=device)
    if bool(want_rep.any()):
        ok_pos = want_rep & (pos_lg.gather(-1, pos_tgt[..., None]).squeeze(-1) > TV4.NEG * 0.5)
        loss_pos = F.cross_entropy(pos_lg[ok_pos].float(), pos_tgt[ok_pos], weight=w_pos) if bool(ok_pos.any()) else torch.zeros((), device=device)
    else:
        loss_pos = torch.zeros((), device=device)

    total = loss_act + loss_ptr + keep_pointer_weight * loss_keep + 0.5 * loss_side + 0.75 * loss_pos
    stats = {
        "loss": float(total.detach().item()),
        "act": float(loss_act.detach().item()),
        "ptr": float(loss_ptr.detach().item()),
        "keep_ptr": float(loss_keep.detach().item()),
        "side": float(loss_side.detach().item()),
        "pos": float(loss_pos.detach().item()),
        "open_tp": tp_o,
        "open_fn": fn_o,
        "open_fp": fp_o,
    }
    return total, stats


def _checkpoint_stamp(path: Path) -> Optional[Tuple[int, int, int]]:
    if path.is_file():
        stat = path.stat()
        if stat.st_size:
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
    return None


def _require_best(path: Path, previous: Optional[Tuple[int, int, int]], saved: bool) -> None:
    current = _checkpoint_stamp(path)
    if not saved or current is None or current == previous:
        raise RuntimeError(f"No new or updated checkpoint for this run: {path}")


@PR.with_scratch
def run_kd_stage(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    if args.smoke:
        n_tr, n_va, max_sec, epochs = 4, 2, 16, 2
        cap_tr, cap_va = 12, 6
    else:
        n_tr, n_va, max_sec, epochs = int(args.n_train), int(args.n_val), int(args.max_sec), int(args.epochs)
        cap_tr, cap_va = int(args.cap_train_samples), int(args.cap_val_samples)

    tr_pool, va_pool, pool_info = TSPR.build_spr_family_pools(
        n_train=n_tr, n_val=n_va, seed=int(args.seed), load_terrain=True,
    )
    if getattr(args, "workers", 1) == 1:
        for m in TSPR.SPR_TRAIN_MAPS:
            DU.map_id(m)
            OP_T._get_nav_map(m)

    bb2 = load_frozen_backbone_v2(args.bb_ckpt, device)
    op_net, op_rel_v1, op_mix, _ = load_frozen_operative_for_tactic(args.op_ckpt, device)
    if args.teacher_tac_ckpt is not None:
        _verify_sha256_sidecar(Path(args.teacher_tac_ckpt))
        teacher_tac, _, _ = TK.restore(args.teacher_tac_ckpt, device)
        teacher_tac.eval()
        for prm in teacher_tac.parameters():
            prm.requires_grad_(False)
    else:
        if not args.smoke:
            raise ValueError("--teacher-tac-ckpt is required for non-smoke --stage kd")
        teacher_tac = TV4.TacticNet4().to(device).eval()

    t_collect = time.perf_counter()
    models = (bb2, op_net, op_rel_v1, op_mix, teacher_tac)
    tr_samples = collect_split(args, root, "train", tr_pool, models, device, max_sec,
                               args.seed + 11, _kd_job, cap_tr)
    va_samples = collect_split(args, root, "val", va_pool, models, device, max_sec,
                               args.seed + 99, _kd_job, cap_va)
    va_errs = {"parcel_errors": va_samples.parcel_errors, "contract_errors": va_samples.contract_errors}
    assert tr_samples and va_samples, "Failed to collect non-empty KD samples"
    act_counts = {nm: 0 for nm in TV4.ACT_NAMES}
    pos_counts = {nm: 0 for nm in TV4.POS_NAMES}
    supervised_pos = {nm: 0 for nm in TV4.POS_NAMES[1:]}
    for sp in tr_samples:
        act_m = sp.get("able", sp["g_slot"] >= 0)
        at = sp["act_tgt"]
        pt = sp["pos_tgt"]
        for aid, anm in enumerate(TV4.ACT_NAMES):
            act_counts[anm] += int((act_m & (at == aid)).sum().item())
        for pid, pnm in enumerate(TV4.POS_NAMES):
            pos_counts[pnm] += int((act_m & (pt == pid)).sum().item())
            if pid:
                supervised_pos[pnm] += int((sp["want_rep"] & (pt == pid)).sum().item())
    print(f"[Tac4-KD act_labels] {act_counts}", flush=True)
    print(f"[Tac4-KD pos_labels] {pos_counts}", flush=True)

    kd_lr = float(2e-4 if args.lr is None else args.lr)
    torch.manual_seed(int(args.seed))
    tac4 = TV4.TacticNet4().to(device)
    kd_options = dict(action_weights=getattr(args, "action_weights", _ACTION_WEIGHTS),
                      keep_pointer_weight=getattr(args, "keep_pointer_weight", 0.5))
    _teacher_balance("action", act_counts, kd_options["action_weights"])
    # KEEP is not supervised on want_rep rows.
    _teacher_balance("position", supervised_pos, _POS_WEIGHTS[1:])
    opt = torch.optim.AdamW(tac4.parameters(), lr=kd_lr, weight_decay=1e-4)
    amp_ok = (device != "cpu" and not args.no_amp)
    patience = getattr(args, "early_stop_patience", None)
    patience = 4 if patience is None else patience
    best_epoch = 0
    best_val = float("inf")
    best_ckpt = out_dir / "best.pt"
    previous = _checkpoint_stamp(best_ckpt)
    history = []

    for ep in range(1, epochs + 1):
        tac4.train()
        tr_samples.shuffle(int(args.seed) + ep)
        tr_acc: Dict[str, List[float]] = {"loss": [], "act": [], "ptr": [], "keep_ptr": [], "side": [], "pos": [], "open_tp": [], "open_fn": [], "open_fp": []}
        for s in tr_samples:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                loss, st = _kd_loss_on_sample(tac4, s, device, **kd_options)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tac4.parameters(), 1.0)
            opt.step()
            for k, v in st.items():
                tr_acc[k].append(v)

        tac4.eval()
        va_acc: Dict[str, List[float]] = {"loss": [], "act": [], "ptr": [], "keep_ptr": [], "side": [], "pos": [], "open_tp": [], "open_fn": [], "open_fp": []}
        with torch.no_grad():
            for s in va_samples:
                _, st = _kd_loss_on_sample(tac4, s, device, **kd_options)
                for k, v in st.items():
                    va_acc[k].append(v)

        def _agg_kd(acc: Dict[str, List[float]]) -> Dict[str, float]:
            tp = float(sum(acc["open_tp"]))
            fn = float(sum(acc["open_fn"]))
            fp = float(sum(acc["open_fp"]))
            return {
                "loss": float(np.mean(acc["loss"])),
                "act": float(np.mean(acc["act"])),
                "ptr": float(np.mean(acc["ptr"])),
                "keep_ptr": float(np.mean(acc["keep_ptr"])),
                "side": float(np.mean(acc["side"])),
                "pos": float(np.mean(acc["pos"])),
                "open_atk_prec": tp / max(tp + fp, 1.0) if (tp + fp) > 0 else 0.0,
                "open_atk_rec": tp / max(tp + fn, 1.0) if (tp + fn) > 0 else 0.0,
                "open_atk_n": tp + fn,
            }

        tr_m = _agg_kd(tr_acc)
        va_m = _agg_kd(va_acc)
        row = {"epoch": ep, "train": tr_m, "val": va_m, "val_parcel_errs": va_errs["parcel_errors"], "val_contract_errs": va_errs["contract_errors"]}
        history.append(row)
        if va_errs["contract_errors"] == 0 and va_errs["parcel_errors"] == 0 and math.isfinite(va_m["loss"]) and va_m["loss"] < best_val:
            best_epoch = ep
            best_val = va_m["loss"]
            TK.save_v4(best_ckpt, tac4, opt, rel_backbone=bb2, drills=("kd_stage3b1",), val_loss=best_val, epoch=ep)
        print(
            f"[Tac4-KD ep {ep}/{epochs}] tr={tr_m['loss']:.4f} val={va_m['loss']:.4f} "
            f"(act={va_m['act']:.4f} ptr={va_m['ptr']:.4f} side={va_m['side']:.4f} pos={va_m['pos']:.4f}) "
            f"open_atk(tr P={tr_m['open_atk_prec']:.3f} R={tr_m['open_atk_rec']:.3f} n={int(tr_m['open_atk_n'])}, "
            f"val P={va_m['open_atk_prec']:.3f} R={va_m['open_atk_rec']:.3f} n={int(va_m['open_atk_n'])})",
            flush=True,
        )
        if patience > 0 and best_epoch and ep - best_epoch >= patience:
            print(f"[Tac4-KD] early stop after {patience} epochs without improvement", flush=True)
            break

    _require_best(best_ckpt, previous, best_epoch > 0)
    summary = {
        "stage": "kd",
        "best_ckpt": str(best_ckpt),
        "best_val_loss": float(best_val),
        "collect_s": round(time.perf_counter() - t_collect, 2),
        "n_train_samples": len(tr_samples),
        "n_val_samples": len(va_samples),
        "act_counts": act_counts,
        "pos_counts": pos_counts,
        "lr": kd_lr, **kd_options,
        "pool_info": pool_info,
        "history": history,
    }
    atomic_write_json(out_dir / "metrics.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 3B.2: Clean End-to-End PPO (`--stage ppo`)
# ---------------------------------------------------------------------------

class _TacticValueHead(nn.Module):
    """Lightweight value head for PPO GAE baseline over `(h_i, g_ctx)` group representations."""

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h_full: torch.Tensor, g_slot: torch.Tensor) -> torch.Tensor:
        active = g_slot >= 0
        h_g = h_full.gather(1, g_slot.clamp(min=0)[..., None].expand(-1, -1, h_full.shape[-1]))
        h_g = torch.where(active[..., None], h_g, torch.zeros_like(h_g))
        pool = h_g.sum(dim=1) / active.float().sum(dim=1).clamp(min=1.0)[:, None]
        return self.net(pool).squeeze(-1)  # [R]


def _ppo_forward_hook(orig_tac_fwd, pre_meta, tick_records):
    def _hook_fwd(
        h_full, e_full, g_slot, cand_slot, legal, verb_pace, pos_data, *,
        intent_vec=None, return_aux=True, edges_selected=False,
        walk_state=None, held_state=None, order_state=None, striking=None,
        side_geom=None, p_passable=None, in_melee=None, is_ranged_g=None,
        g_able=None, given=None, exec_override_mask=None,
        fx=None, now=0.0, in_transit=None, greedy=False, strict_given=False,
    ):
        out = orig_tac_fwd(
            h_full, e_full, g_slot, cand_slot, legal, verb_pace, pos_data,
            intent_vec=intent_vec, return_aux=return_aux, edges_selected=edges_selected,
        walk_state=walk_state, held_state=held_state, order_state=order_state,
            striking=striking, side_geom=side_geom, p_passable=p_passable,
            in_melee=in_melee, is_ranged_g=is_ranged_g, g_able=g_able,
            given=given, exec_override_mask=exec_override_mask,
            fx=fx, now=now, in_transit=in_transit, greedy=greedy, strict_given=strict_given,
        )
        if given is None:
            pm = pre_meta.pop(0) if pre_meta else None
            tick_records.append({
                "meta": pm,
                "inp": {
                    **({"intent_vec": intent_vec.detach().clone()} if intent_vec is not None else {}),
                    "h_full": h_full.detach(), "e_full": e_full.detach(), "edges_selected": edges_selected,
                    "g_slot": g_slot.detach(), "cand_slot": cand_slot.detach(),
                    "legal": out["legal"].detach(), "verb_pace": verb_pace.detach(),
                    "pos_data": {k: pos_data[k].detach() for k in ("cand_feats", "pos_legal")},
                    "walk_state": out["walk_state"].detach(),
                    "held_state": out["held_state"].detach(),
                    "order_state": out["order_state"].detach(),
                    "striking": out["striking"].detach(),
                    "side_geom": None if side_geom is None else side_geom.detach(),
                    "p_passable": None if p_passable is None else p_passable.detach(),
                    "in_melee": None if in_melee is None else in_melee.detach(),
                    "is_ranged_g": None if is_ranged_g is None else is_ranged_g.detach(),
                    "g_able": None if g_able is None else g_able.detach(),
                },
                "act": {k: v.detach().clone() for k, v in out["act"].items()},
                "lp_group_old": out["lp_group"].detach().clone(),
                "old_logits": {
                    "action_logits": out["action_logits"].detach().clone(),
                    "ptr_logits": out["ptr_logits"].detach().clone(),
                    "side_logits": out["side_logits"].detach().clone(),
                    "pos_logits": out["pos_logits"].detach().clone(),
                    "legal": out["legal"].detach().clone(),
                    "pos_legal": out["pos_legal"].detach().clone(),
                },
            })
        return out

    return _hook_fwd


def _replay_tactic4(model, step):
    return model(
        **step["inp"], given=step["act"], exec_override_mask=step["exec_override_mask"], strict_given=True,
    )


@torch.no_grad()
def _reference_logits(kd_ref, step):
    out = _replay_tactic4(kd_ref, step)
    return {k: out[k] for k in ("action_logits", "ptr_logits", "side_logits", "pos_logits")}


def _compute_tactic4_kl(cur_out: Dict[str, Any], ref_out: Dict[str, Any], active: torch.Tensor) -> torch.Tensor:
    """Hierarchical chain-rule KL across `ActionHead -> PointerV4 + SideHead | PosHead`."""
    def _cat_kl_el(l_c: torch.Tensor, l_r: torch.Tensor) -> torch.Tensor:
        lc = l_c.float()
        lr = l_r.float()
        ok = (lc > TV4.NEG * 0.5) & (lr > TV4.NEG * 0.5)
        lc = lc.masked_fill(~ok, TV4.NEG)
        lr = lr.masked_fill(~ok, TV4.NEG)
        lp_c = F.log_softmax(lc, dim=-1)
        lp_r = F.log_softmax(lr, dim=-1)
        p_c = lp_c.exp()
        return torch.where(ok, p_c * (lp_c - lp_r), torch.zeros_like(p_c)).sum(dim=-1).clamp(min=0.0)

    if not bool(active.any()):
        return torch.zeros((), dtype=torch.float32, device=active.device)
    act_p = F.softmax(cur_out["action_logits"].float(), dim=-1)
    kl_a_el = _cat_kl_el(cur_out["action_logits"], ref_out["action_logits"])
    kl_tot = kl_a_el

    has_ptr = cur_out["ptr_logits"].shape[-1] > 0
    if has_ptr:
        p_att = act_p[..., TV4.ACT_ATTACK] * cur_out["legal"].any(dim=-1).float()
        kl_p_el = _cat_kl_el(cur_out["ptr_logits"], ref_out["ptr_logits"])
        kl_s_el = _cat_kl_el(cur_out["side_logits"], ref_out["side_logits"])
        kl_tot = kl_tot + p_att * (kl_p_el + kl_s_el)

    has_pos = cur_out["pos_legal"][..., 1:].any(dim=-1)
    p_rep = act_p[..., TV4.ACT_REPOSITION] * has_pos.float()
    kl_pos_el = _cat_kl_el(cur_out["pos_logits"], ref_out["pos_logits"])
    kl_tot = kl_tot + p_rep * kl_pos_el
    return kl_tot[active].mean()


def compute_ppo_rewards_and_gae(
    phi_steps: torch.Tensor,          # [T, B]
    done_before_steps: torch.Tensor,  # [T, B] bool
    final_phi: torch.Tensor,          # [B]
    final_done: torch.Tensor,         # [B] bool
    u_term: torch.Tensor,             # [B]
    idle_pen_steps: torch.Tensor,     # [T, B]
    val_b_steps: torch.Tensor,        # [T, B]
    *,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PBRS `campaign_reward` + GAE with strict post-transition terminal masking.

    Guarantees `sum_t reward[t, b] == u_term[b] - phi[0, b]` (`== u_term[b]` when `phi[0]==0`)
    for any completed battle when `gamma == 1.0` and `idle_pen == 0.0`.
    """
    T_s, B = phi_steps.shape
    dev = phi_steps.device
    r_steps = torch.zeros((T_s, B), dtype=torch.float32, device=dev)
    done_after_steps = torch.zeros((T_s, B), dtype=torch.bool, device=dev)
    for t_i in range(T_s):
        d_before = done_before_steps[t_i]
        d_after = done_before_steps[t_i + 1] if (t_i + 1 < T_s) else final_done
        phi1 = phi_steps[t_i + 1] if (t_i + 1 < T_s) else final_phi
        done_after_steps[t_i] = d_after
        fin_here = (~d_before) & d_after
        rew_nonterm = float(gamma) * phi1 - phi_steps[t_i]
        rew_term = u_term - phi_steps[t_i]
        rew_i = torch.where(fin_here, rew_term, rew_nonterm) - idle_pen_steps[t_i]
        r_steps[t_i] = torch.where(d_before, torch.zeros_like(rew_i), rew_i)

    adv_steps = torch.zeros((T_s, B), dtype=torch.float32, device=dev)
    ret_steps = torch.zeros((T_s, B), dtype=torch.float32, device=dev)
    gae_b = torch.zeros(B, dtype=torch.float32, device=dev)
    next_v_b = torch.zeros(B, dtype=torch.float32, device=dev)
    for t_i in reversed(range(T_s)):
        alive_t = ~done_before_steps[t_i]
        cont_t = (~done_after_steps[t_i]).float()
        v_b = val_b_steps[t_i]
        delta = r_steps[t_i] + float(gamma) * next_v_b * cont_t - v_b
        gae_b = torch.where(alive_t, delta + float(gamma) * float(lam) * cont_t * gae_b, torch.zeros_like(gae_b))
        ret_b = gae_b + v_b
        adv_steps[t_i] = torch.where(alive_t, gae_b, torch.zeros_like(gae_b))
        ret_steps[t_i] = torch.where(alive_t, ret_b, torch.zeros_like(ret_b))
        next_v_b = torch.where(alive_t, v_b, torch.zeros_like(next_v_b))
    return r_steps, done_after_steps, adv_steps, ret_steps


def _open_fire_idle_penalty(raw_now: torch.Tensor, card: torch.Tensor, coef: float) -> torch.Tensor:
    """Compute per-battle `[B]` idle-fire penalty ONLY for shooters with visible enemy in range and ready weapon."""
    B = int(raw_now.shape[0])
    dev = raw_now.device
    if float(coef) <= 0.0:
        return torch.zeros(B, dtype=torch.float32, device=dev)
    I = TR.I
    alive_n = (raw_now[..., I["alive"]] > 0) & ~(raw_now[..., I["r"]] > 0) & ~(raw_now[..., I["s"]] > 0)
    side_n = raw_now[..., I["side"]].round().long()
    own_sh = alive_n & (side_n == 1) & SG.is_missile_infantry(card) & (raw_now[..., I["ammo"]] > 0) & ~(raw_now[..., I["m"]] > 0)
    if "reload_t" in I:
        own_sh = own_sh & (raw_now[..., I["reload_t"]].float() <= 0.25)
    en_vis = alive_n & (side_n == 2) & (raw_now[..., I["vis"]] > 0)
    if not bool(own_sh.any()) or not bool(en_vis.any()):
        return torch.zeros(B, dtype=torch.float32, device=dev)
    x_n, z_n = raw_now[..., I["x"]].float(), raw_now[..., I["z"]].float()
    d_mat = torch.sqrt((x_n[:, :, None] - x_n[:, None, :]) ** 2 + (z_n[:, :, None] - z_n[:, None, :]) ** 2)
    d_en = torch.where(en_vis[:, None, :], d_mat, torch.full_like(d_mat, 1e6)).amin(dim=2)
    rng_m = (card[..., SG.RANGE_COL].float() * 500.0).clamp(min=0.0)
    in_r = own_sh & (d_en <= rng_m)
    nofire = in_r & ~(raw_now[..., I["fire"]] > 0.5)
    return float(coef) * (nofire.float().sum(dim=1) / in_r.float().sum(dim=1).clamp(min=1.0)) * in_r.any(dim=1).float()


def _validation_job(job, shared, sink):
    chunk, bid_base, deterministic = job
    models, device, max_sec, batch_size, no_compile, wave1, disable_fill, open_flank = shared
    from net.tactic import heads

    if hasattr(heads, "OPEN_FLANK_POS"):
        heads.OPEN_FLANK_POS = open_flank
    OR.DISABLE_ASSAULT_FILL = disable_fill
    P, sim_step = rollout_runtime(device, no_compile, batch_size)
    scores, p_errs, c_errs = _validate_chunk(
        chunk, bid_base, deterministic, models, device, P, sim_step, max_sec, wave1,
    )
    sink.append((scores, p_errs, c_errs))


@torch.no_grad()
def _validate_chunk(chunk, bid_base, deterministic, models, device, P, sim_step, max_sec, wave1):
    tac4, op_net, op_rel_v1, op_mix, bb2 = models
    op_ovr = make_op1_override(op_net, op_rel_v1, op_mix)
    spec = _build_batch_spec_from_entries(
        chunk, P, device, rng=random.Random(0), bid_base=bid_base, deterministic=deterministic,
    )
    roll = HS.HybridRollout(
        spec, op_net, tac4, P, device,
        greedy_op=True, greedy_tac=True, check_parcels=True,
        widen_shooter_lord_targets=False,
        rel_backbone=(None if op_rel_v1 is not None else bb2),
        rel_mix=(0.0 if op_rel_v1 is not None else 1.0),
        wave1_retreat_safe=wave1,
    )
    for _ in PR.seconds(spec["map_name"], max_sec, "val"):
        if bool(roll.step_second(sim_step, op_override=op_ovr).all()):
            break
    fin, win, loss = OP_T._battle_done_and_winner(roll.st)
    trade = BR.trade_score(roll.st, roll.st_root)
    end_tr = torch.where(roll.term_paid, roll.term_trade, trade)
    end_w = torch.where(roll.term_paid, roll.term_win, torch.where(fin, win, ~(roll.st.attacker == 1)))
    end_l = torch.where(roll.term_paid, roll.term_loss, torch.where(fin, loss, roll.st.attacker == 1))
    scores = (end_tr + 0.5 * (end_w.float() - end_l.float())).tolist()
    return scores, int(roll.parcel_errors), int(roll.contract_errors)


def evaluate_tactic4_val(
    va_pool: Sequence[Dict[str, Any]],
    tac4: TV4.TacticNet4,
    op_net: Any,
    op_rel_v1: Optional[RB1.RelEntityBackbone],
    op_mix: float,
    bb2: RB2.RelEntityBackboneV2,
    P: Any,
    sim_step: Any,
    device: str | torch.device,
    *,
    batch_size: int = 8,
    max_sec: int = 240,
    wave1_retreat: bool = True,
    workers: int = 1,
    tmp_dir=None,
    no_compile: bool = False,
    crn_rng: Optional[random.Random] = None,
    crn_bid_base: int = 990_000,
) -> Tuple[float, int, int]:
    """PPO uses per-entry CRCs. CRN consumes the parent's RNG in original map order."""
    from net.tactic import heads

    tac4.eval()
    models = (tac4, op_net, op_rel_v1, op_mix, bb2)
    chunks = _chunk_by_map(va_pool, batch_size, random.Random(0), shuffle=False)
    jobs = []
    for i, chunk in enumerate(chunks):
        if crn_rng is None:
            jobs.append((chunk, 900_000 + i * 100, True))
        else:
            jobs.append((_assign_scripts(chunk, crn_rng), crn_bid_base + i, False))

    if workers == 1:
        results = [_validate_chunk(*job, models, device, P, sim_step, max_sec, wave1_retreat) for job in jobs]
    else:
        shared = (models, device, max_sec, batch_size, no_compile, wave1_retreat,
                  bool(OR.DISABLE_ASSAULT_FILL), getattr(heads, "OPEN_FLANK_POS", True))
        with PR.scratch(tmp_dir) as root:
            results = list(PR.run_jobs(
                root, "val", jobs, _validation_job, shared, workers=workers, device=device,
                compile_b=None if no_compile else batch_size, maps=TSPR.SPR_TRAIN_MAPS,
            ))
    scores = [value for batch, _, _ in results for value in batch]
    return (float(np.mean(scores)) if scores else -1.0,
            sum(p for _, p, _ in results), sum(c for _, _, c in results))


def ppo_rollback_if_high_kl(
    tac4: nn.Module,
    val_head: nn.Module,
    opt: torch.optim.Optimizer,
    snap_tac: Dict[str, torch.Tensor],
    snap_val: Dict[str, torch.Tensor],
    snap_opt: Dict[str, Any],
    post_kl_roll: float,
    target_kl: float,
) -> bool:
    """Restore actor, critic, and optimizer state when post-step KL exceeds 1.5x target."""
    if target_kl > 0.0 and float(post_kl_roll) > 1.5 * float(target_kl):
        tac4.load_state_dict(snap_tac)
        val_head.load_state_dict(snap_val)
        opt.load_state_dict(snap_opt)
        return True
    return False


def run_ppo_stage(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    P = load_params()

    if args.smoke:
        n_tr, n_va, max_sec, iters, ppo_epochs = 4, 2, 18, 2, 1
    else:
        n_tr, n_va, max_sec, iters, ppo_epochs = int(args.n_train), int(args.n_val), int(args.max_sec), int(args.epochs), int(args.ppo_epochs)

    ppo_lr = float(3e-5 if args.lr is None else args.lr)
    gamma = float(args.gamma)
    lam = float(args.gae_lambda)
    target_kl = float(args.target_kl)
    idle_fire_coef = float(args.idle_fire_coef)

    tr_pool, va_pool, pool_info = TSPR.build_spr_family_pools(
        n_train=n_tr, n_val=n_va, seed=int(args.seed) + 500, load_terrain=True,
    )
    for m in TSPR.SPR_TRAIN_MAPS:
        DU.map_id(m)
        OP_T._get_nav_map(m)

    bb2 = load_frozen_backbone_v2(args.bb_ckpt, device)
    op_net, op_rel_v1, op_mix, _ = load_frozen_operative_for_tactic(args.op_ckpt, device)
    if args.tac_init is not None:
        _verify_sha256_sidecar(Path(args.tac_init))
        tac4, _, _ = TK.restore(args.tac_init, device)
    else:
        if not args.smoke:
            raise ValueError("--tac-init is required for non-smoke --stage ppo")
        tac4 = TV4.TacticNet4()
    tac4 = tac4.to(device)
    kd_ref = copy.deepcopy(tac4).eval()
    for prm in kd_ref.parameters():
        prm.requires_grad_(False)

    val_head = _TacticValueHead(d_model=tac4.d_model).to(device)
    opt = torch.optim.AdamW(
        list(tac4.parameters()) + list(val_head.parameters()),
        lr=ppo_lr, weight_decay=1e-4,
    )
    sim_step = PR.stepper(device, args.no_compile, args.batch_size)
    op_ovr = make_op1_override(op_net, op_rel_v1, op_mix)
    wave1_retreat = not bool(args.no_wave1_retreat)

    from net.tactic import heads as _TH
    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    old_ofp = bool(getattr(_TH, "OPEN_FLANK_POS", True))
    patience = getattr(args, "early_stop_patience", None)
    patience = 2 if patience is None else patience
    prev_score = None
    declines = 0
    best_val_score = -1e9
    best_ckpt = out_dir / "best.pt"
    history = []
    rng = random.Random(int(args.seed))

    try:
        OR.DISABLE_ASSAULT_FILL = True
        if hasattr(_TH, "OPEN_FLANK_POS"):
            _TH.OPEN_FLANK_POS = True
        tac4.pos_reposition_open = True

        for it in range(1, iters + 1):
            chunks = _chunk_by_map(tr_pool, int(args.batch_size), rng, shuffle=True)
            iter_stats: List[Dict[str, float]] = []
            for ch_idx, chunk in enumerate(chunks):
                spec = _build_batch_spec_from_entries(
                    chunk, P, device, rng=rng, bid_base=850_000 + it * 1000 + ch_idx * 50,
                )
                roll = HS.HybridRollout(
                    spec, op_net, tac4, P, device,
                    greedy_op=True, greedy_tac=False, check_parcels=False,
                    widen_shooter_lord_targets=False,
                    rel_backbone=(None if op_rel_v1 is not None else bb2),
                    rel_mix=(0.0 if op_rel_v1 is not None else 1.0),
                    wave1_retreat_safe=wave1_retreat,
                )
                B = int(roll.B)
                trk = RV.CampaignTracker(roll, own_side=1)

                orig_tac_fwd = tac4.forward
                orig_ppo_player = roll.engine.player
                tick_records: List[Dict[str, Any]] = []
                pre_meta: List[Dict[str, Any]] = []
                step_trajs: List[Dict[str, Any]] = []

                class _PPOPlayerWrap(nn.Module):
                    def __init__(self, inner):
                        super().__init__()
                        self.inner = inner
                        self.net = getattr(inner, "net", None)
                        self.allow = getattr(inner, "allow", (0, 2))
                        self.needs_input = getattr(inner, "needs_input", False)

                    def forward(self, view: OR.View):
                        row_idx = view.row.detach().clone()
                        sl_p = torch.where(view.fx.my >= 0, view.fx.my, torch.full_like(view.fx.my, -1)).clamp(min=0)
                        ctx_pt = getattr(view.fx, "ctx_prev_tgt", None)
                        pre_meta.append({
                            "row_idx": row_idx,
                            "pre_sk": roll.engine.tac.skill[row_idx].gather(1, sl_p).detach(),
                            "pre_tg": roll.engine.tac.tgt[row_idx].gather(1, sl_p).detach(),
                            "pre_side": roll.engine.tac.side[row_idx].gather(1, sl_p).detach(),
                            "ctx_prev_tgt": (torch.full_like(sl_p, -1) if ctx_pt is None else ctx_pt.detach()),
                        })
                        return self.inner(view)

                def _post_tac_ppo(r_obj: HS.HybridRollout, _raw: torch.Tensor) -> None:
                    while tick_records:
                        rec = tick_records.pop(0)
                        pm = rec.pop("meta", None)
                        g_slot = rec["inp"]["g_slot"]
                        R, G = g_slot.shape
                        sl_g = g_slot.clamp(min=0)
                        g_able = rec["inp"]["g_able"]
                        active = (g_slot >= 0) if g_able is None else ((g_slot >= 0) & g_able.bool())
                        row_idx = pm["row_idx"] if pm is not None else r_obj.engine.tac.active.nonzero(as_tuple=False).view(-1)
                        if row_idx.shape[0] != R:
                            continue
                        # P1.3: Compare executed order + true `did_reposition` (NOT stale `reposition_on` anchor!)
                        sk_post = r_obj.engine.tac.skill[row_idx].gather(1, sl_g)
                        tg_post = r_obj.engine.tac.tgt[row_idx].gather(1, sl_g)
                        app_post = r_obj.engine.tac.approach[row_idx].gather(1, sl_g)
                        did_rep_post = r_obj.engine.tac.did_reposition[row_idx].gather(1, sl_g)
                        act_c = rec["act"]["action"]
                        tgt_k = rec["act"]["target"]
                        exp_side = rec["act"]["side"]
                        cand_slot = rec["inp"]["cand_slot"]
                        exp_tgt = torch.where(
                            tgt_k >= 0,
                            cand_slot.gather(1, tgt_k.clamp(min=0)),
                            torch.full_like(tgt_k, -1),
                        )
                        ok_exec = torch.ones_like(active)
                        ok_exec = torch.where(act_c == TV4.ACT_REPOSITION, did_rep_post, ok_exec)
                        ok_exec = torch.where(
                            act_c == TV4.ACT_ATTACK,
                            (~did_rep_post) & (sk_post == SC.ATTACK) & (tg_post == exp_tgt) & (app_post == exp_side),
                            ok_exec,
                        )
                        ok_exec = torch.where(act_c == TV4.ACT_HOLD, (~did_rep_post) & (sk_post != SC.ATTACK) & (tg_post < 0), ok_exec)
                        if pm is not None:
                            eff_pre_sk = torch.where(pm["ctx_prev_tgt"] >= 0, torch.full_like(pm["pre_sk"], SC.ATTACK), pm["pre_sk"])
                            eff_pre_tg = torch.where(pm["ctx_prev_tgt"] >= 0, pm["ctx_prev_tgt"], pm["pre_tg"])
                            was_att = (eff_pre_sk == SC.ATTACK) & (eff_pre_tg >= 0)
                            keep_ok = torch.where(
                                was_att,
                                (~did_rep_post) & (sk_post == SC.ATTACK) & (tg_post == eff_pre_tg),
                                (~did_rep_post) & (tg_post < 0),
                            )
                            ok_exec = torch.where(act_c == TV4.ACT_KEEP, keep_ok, ok_exec)
                        exec_override_mask = active & (~ok_exec)
                        rec["exec_override_mask"] = exec_override_mask
                        rec["bi_rows"] = r_obj.engine.tac.bi[row_idx].detach()

                        phi_b = trk.potential(r_obj.st)
                        idle_pen_b = _open_fire_idle_penalty(_raw, r_obj.card, idle_fire_coef)
                        rec["phi_b"] = phi_b.detach()
                        rec["idle_pen_b"] = idle_pen_b.detach()
                        rec["done_b"] = (r_obj.term_paid | trk.frozen).clone()
                        with torch.no_grad():
                            rec["val_old"] = val_head(rec["inp"]["h_full"], g_slot).detach()
                        step_trajs.append(rec)

                tac4.eval()
                wrap_pl = _PPOPlayerWrap(orig_ppo_player)
                roll.engine.player = wrap_pl
                roll.engine.tac.player = wrap_pl
                try:
                    tac4.forward = _ppo_forward_hook(orig_tac_fwd, pre_meta, tick_records)  # type: ignore[assignment]
                    with torch.no_grad():
                        for sec in PR.seconds(spec["map_name"], max_sec, "tactic-ppo"):
                            done_eff = roll.step_second(sim_step, op_override=op_ovr, post_tactic_hook=_post_tac_ppo)
                            trk.update(roll)
                            if bool(done_eff.all()):
                                break
                        trk.update(roll, timeout_on_horizon=True)
                finally:
                    tac4.forward = orig_tac_fwd  # type: ignore[assignment]
                    roll.engine.player = orig_ppo_player
                    roll.engine.tac.player = orig_ppo_player

                if len(step_trajs) < 2:
                    continue

                T_s = len(step_trajs)
                phi_steps = torch.stack([st_t["phi_b"] for st_t in step_trajs], dim=0)
                done_before_steps = torch.stack([st_t["done_b"] for st_t in step_trajs], dim=0)
                idle_pen_steps = torch.stack([st_t["idle_pen_b"] for st_t in step_trajs], dim=0)
                val_b_steps = torch.zeros((T_s, B), dtype=torch.float32, device=device)
                for t_i, st_t in enumerate(step_trajs):
                    bi_t = st_t["bi_rows"]
                    v_row = st_t["val_old"]
                    v_b = torch.zeros(B, dtype=torch.float32, device=device)
                    cnt_b = torch.zeros(B, dtype=torch.float32, device=device)
                    v_b.index_add_(0, bi_t, v_row)
                    cnt_b.index_add_(0, bi_t, torch.ones_like(v_row))
                    val_b_steps[t_i] = v_b / cnt_b.clamp(min=1.0)

                _r_steps, _d_after, adv_b_steps, ret_b_steps = compute_ppo_rewards_and_gae(
                    phi_steps, done_before_steps, trk.potential(roll.st), (roll.term_paid | trk.frozen),
                    trk.u_term, idle_pen_steps, val_b_steps, gamma=gamma, lam=lam,
                )

                adv_row_list: List[torch.Tensor] = []
                ret_row_list: List[torch.Tensor] = []
                alive_row_masks: List[torch.Tensor] = []
                for t_i, st_t in enumerate(step_trajs):
                    bi_t = st_t["bi_rows"]
                    adv_r = adv_b_steps[t_i][bi_t]
                    ret_r = ret_b_steps[t_i][bi_t]
                    alive_r = (~done_before_steps[t_i][bi_t]) & (
                        (st_t["inp"]["g_slot"] >= 0) if st_t["inp"]["g_able"] is None
                        else ((st_t["inp"]["g_slot"] >= 0) & st_t["inp"]["g_able"].bool())
                    ).any(dim=1)
                    adv_row_list.append(adv_r)
                    ret_row_list.append(ret_r)
                    alive_row_masks.append(alive_r)

                alive_adv = torch.cat([adv_row_list[t][alive_row_masks[t]] for t in range(T_s)])
                if alive_adv.numel() == 0:
                    continue
                adv_std = alive_adv.std().clamp(min=1e-4)
                adv_mean = alive_adv.mean()
                for t_i in range(T_s):
                    adv_row_list[t_i] = ((adv_row_list[t_i] - adv_mean) / adv_std).clamp(-4.0, 4.0)

                # PPO update epochs with strict_given + exec_override_mask + dead exclusion + post-step KL rollback
                tac4.train()
                for _ep in range(ppo_epochs):
                    snap_tac = {k: v.detach().clone() for k, v in tac4.state_dict().items()}
                    snap_val = {k: v.detach().clone() for k, v in val_head.state_dict().items()}
                    snap_opt = copy.deepcopy(opt.state_dict())
                    opt.zero_grad(set_to_none=True)
                    loss_acc = torch.zeros((), device=device)
                    kl_acc = []
                    ov_fracs = []
                    n_live_steps = 0
                    for t_i, st_t in enumerate(step_trajs):
                        inp_t = st_t["inp"]
                        ov_m = st_t["exec_override_mask"]
                        alive_r = ~done_before_steps[t_i][st_t["bi_rows"]]
                        if not bool(alive_r.any()):
                            continue
                        # The frozen reference and executed actions stay fixed for this chunk.
                        if "ref_logits" not in st_t:
                            st_t["ref_logits"] = _reference_logits(kd_ref, st_t)
                        ref_o = st_t["ref_logits"]
                        cur_o = _replay_tactic4(tac4, st_t)
                        if bool(cur_o["masked_given"].any()):
                            raise RuntimeError("strict_given violation in train_tactic_v4 PPO replay!")

                        valid_actor = alive_r & cur_o["actor_valid_mask"].any(dim=1)
                        valid_critic = alive_r & (inp_t["g_slot"] >= 0).any(dim=1)
                        step_loss = torch.zeros((), device=device)
                        if bool(valid_actor.any()):
                            old_lp_r = (st_t["lp_group_old"] * cur_o["actor_valid_mask"].float()).sum(dim=1)
                            new_lp_r = cur_o["lp"]
                            ratio = torch.exp((new_lp_r - old_lp_r).clamp(-8.0, 8.0))
                            adv_r = adv_row_list[t_i]
                            s1 = ratio * adv_r
                            s2 = ratio.clamp(1.0 - 0.2, 1.0 + 0.2) * adv_r
                            p_loss = -torch.minimum(s1, s2)[valid_actor].mean()
                            kl_r = _compute_tactic4_kl(cur_o, ref_o, cur_o["actor_valid_mask"] & alive_r[:, None])
                            step_loss = step_loss + p_loss + float(args.beta_kl) * kl_r
                            kl_acc.append(float(kl_r.detach().item()))
                        if bool(valid_critic.any()):
                            v_pred = val_head(inp_t["h_full"], inp_t["g_slot"])
                            v_loss = F.smooth_l1_loss(v_pred[valid_critic], ret_row_list[t_i][valid_critic])
                            step_loss = step_loss + 0.5 * v_loss
                        if step_loss.requires_grad:
                            loss_acc = loss_acc + step_loss
                            n_live_steps += 1
                        ov_fracs.append(float(ov_m[alive_r].float().mean().item()))

                    if n_live_steps > 0 and loss_acc.requires_grad:
                        (loss_acc / float(n_live_steps)).backward()
                        torch.nn.utils.clip_grad_norm_(list(tac4.parameters()) + list(val_head.parameters()), 1.0)
                        opt.step()

                    # P0-3: Measure POST-STEP KL against rollout-policy AND KD-ref AFTER opt.step()!
                    post_kl_roll_acc, post_kl_ref_acc = [], []
                    with torch.no_grad():
                        for t_i, st_t in enumerate(step_trajs):
                            alive_r = ~done_before_steps[t_i][st_t["bi_rows"]]
                            if not bool(alive_r.any()):
                                continue
                            post_o = _replay_tactic4(tac4, st_t)
                            ref_o_post = st_t["ref_logits"]
                            m_kl = post_o["actor_valid_mask"] & alive_r[:, None]
                            if bool(m_kl.any()):
                                post_kl_roll_acc.append(float(_compute_tactic4_kl(post_o, st_t["old_logits"], m_kl).item()))
                                post_kl_ref_acc.append(float(_compute_tactic4_kl(post_o, ref_o_post, m_kl).item()))

                    post_kl_roll = float(np.mean(post_kl_roll_acc)) if post_kl_roll_acc else 0.0
                    post_kl_ref = float(np.mean(post_kl_ref_acc)) if post_kl_ref_acc else 0.0
                    if ppo_rollback_if_high_kl(
                        tac4, val_head, opt, snap_tac, snap_val, snap_opt,
                        post_kl_roll, target_kl,
                    ):
                        iter_stats.append({
                            "loss": 0.0, "kl": post_kl_roll, "kl_ref": post_kl_ref,
                            "override_frac": float(np.mean(ov_fracs)) if ov_fracs else 0.0,
                            "kl_skipped": 1.0,
                        })
                        break
                    iter_stats.append({
                        "loss": float((loss_acc / max(n_live_steps, 1)).detach().item()),
                        "kl": post_kl_roll, "kl_ref": post_kl_ref,
                        "override_frac": float(np.mean(ov_fracs)) if ov_fracs else 0.0,
                        "kl_skipped": 0.0,
                    })
                    if target_kl > 0.0 and post_kl_roll > target_kl:
                        break

            # Release the last replay before validation starts additional CUDA contexts.
            if chunks:
                step_trajs.clear()
                tick_records.clear()
                pre_meta.clear()
            # Deterministic validation on held-out family_id batches (strictly one map per batch)
            val_score, val_p_errs, val_c_errs = evaluate_tactic4_val(
                va_pool, tac4, op_net, op_rel_v1, op_mix, bb2, P, sim_step, device,
                batch_size=int(args.batch_size), max_sec=int(max_sec), wave1_retreat=wave1_retreat,
                workers=getattr(args, "workers", 1), tmp_dir=getattr(args, "tmp_dir", None), no_compile=args.no_compile,
            )
            mean_ppo = {
                k: (float(np.mean([d[k] for d in iter_stats])) if iter_stats else 0.0)
                for k in ("loss", "kl", "override_frac", "kl_skipped")
            }
            history.append({"iter": it, "ppo": mean_ppo, "val_score": val_score, "val_parcel_errs": val_p_errs, "val_contract_errs": val_c_errs})
            clean = val_c_errs == 0 and val_p_errs == 0 and math.isfinite(val_score)
            declines = declines + 1 if clean and prev_score is not None and val_score < prev_score else 0
            prev_score = val_score if clean else None
            if val_c_errs == 0 and val_p_errs == 0 and val_score >= best_val_score:
                best_val_score = val_score
                TK.save_v4(
                    best_ckpt, tac4, opt, rel_backbone=bb2, drills=("ppo_stage3b2",),
                    disable_assault_fill=True, wave1_retreat_safe=wave1_retreat,
                    val_score=val_score, iter=it,
                )
            print(
                f"[Tac4-PPO it {it}/{iters}] chunks={len(chunks)} loss={mean_ppo['loss']:.4f} kl={mean_ppo['kl']:.4f} "
                f"ovr={mean_ppo['override_frac']:.3f} val_score={val_score:+.4f} p_err={val_p_errs} c_err={val_c_errs}",
                flush=True,
            )
            if patience > 0 and declines >= patience:
                print(f"[Tac4-PPO] early stop after {declines} consecutive validation declines", flush=True)
                break
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf
        if hasattr(_TH, "OPEN_FLANK_POS"):
            _TH.OPEN_FLANK_POS = old_ofp

    summary = {
        "stage": "ppo",
        "best_ckpt": str(best_ckpt),
        "best_val_score": float(best_val_score),
        "wave1_retreat_safe": wave1_retreat,
        "hyperparams": {
            "lr": ppo_lr,
            "gamma": gamma,
            "gae_lambda": lam,
            "beta_kl": float(args.beta_kl),
            "target_kl": target_kl,
            "ppo_epochs": ppo_epochs,
            "idle_fire_coef": idle_fire_coef,
        },
        "pool_info": pool_info,
        "history": history,
    }
    atomic_write_json(out_dir / "metrics.json", summary)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 Step-3B Trainer for TacticNet4 (kd / ppo)")
    PR.add_arguments(p)
    p.add_argument("--stage", choices=("kd", "ppo"), required=True)
    p.add_argument("--out-dir", default="tmp/s2p3_runs/tactic_v4")
    p.add_argument("--bb-ckpt", default=None, help="Step 3A RelEntityBackboneV2 best.pt")
    p.add_argument("--op-ckpt", default=None, help="Frozen OperativeNet (O1 rel_dpo_v1 or O2)")
    p.add_argument("--teacher-tac-ckpt", default=None, help="Teacher Tactic3 ckpt for --stage kd")
    p.add_argument("--action-weights", type=_parse_action_weights, default=_ACTION_WEIGHTS,
                   help="KD CE weights for KEEP,HOLD,ATTACK,REPOSITION (e.g. 1,1,1,1)")
    p.add_argument("--keep-pointer-weight", type=_parse_keep_weight, default=0.5)
    p.add_argument("--tac-init", default=None, help="3B.1 KD checkpoint for --stage ppo")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--early-stop-patience", type=int, default=None, help="PPO declines (2) or KD epochs without improvement (4), 0 disables")
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-train", type=int, default=64)
    p.add_argument("--n-val", type=int, default=16)
    p.add_argument("--cap-train-samples", type=int, default=800)
    p.add_argument("--cap-val-samples", type=int, default=200)
    p.add_argument("--max-sec", type=int, default=240)
    p.add_argument("--lr", type=float, default=None, help="Default 2e-4 for KD, 3e-5 for PPO")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--beta-kl", type=float, default=0.05)
    p.add_argument("--target-kl", type=float, default=0.01)
    p.add_argument("--idle-fire-coef", type=float, default=0.0)
    p.add_argument("--no-wave1-retreat", action="store_true", help="Ablation: disable wave1_retreat_safe in PPO")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=20261216)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    if args.stage == "kd":
        run_kd_stage(args)
    else:
        run_ppo_stage(args)


if __name__ == "__main__":
    main()
