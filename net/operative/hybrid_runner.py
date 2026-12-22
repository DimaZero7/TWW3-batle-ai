"""Unified 3-level Hybrid Runner shared 1:1 by Simulator (`train_hybrid_ppo.py`) and WH3 Bridge (`HybridChain`).

Architecture (05.12.2026 Hybrid School + Free PPO course):
  - Level 2 (every 15 s): True multi-group `OperativeNet` (`operative_v1`, up to G=40 groups, dynamically builds &
    re-forms groups, assigns form, seed target, turn, 32x32 cell, and verb in {destroy, hold}) with per-battle
    Human Attention Cap (`max_changes=3` on t > 0, cyclic `g_order` to eliminate early-slot bias).
  - Level 3 (every 5 s): Modern `s4_rl_p3` TacticNet (`PN.NetPlayer`) running simultaneously across ALL active groups
    via `LW.Tacticians` (10s HP/MP history, `lord_rescue_open=True`, `pos_reposition_open=True`, per-group shooter
    `legal_ranged` + LOS hysteresis + calm re-evaluation + `apply_blast_stop`, safe for both pure & mixed groups!).
  - Level 4 (every 1 s): `SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)` + `reissue.Gate`.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from net.common.intent import (
    D_INTENT, IntentState, canonicalize, encode_intent_features, encode_op_intent_features,
    group_live_centroids, pack_op_intent_static,
)
from net.operative import army as AM
from net.operative import cfg as ocfg
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import net as ONN
from net.operative import target as TG
from net.tactic import cfg as tcfg
from net.tactic import decide as DC
from net.tactic import orders as OR
from net.tactic import parcel as PC
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.tactic import side as TS
from net.tactic import zone as ZN
from net.unit import scripts as SC

HYBRID_VERBS_OPEN = ("destroy", "hold")
HYBRID_MAX_CHANGES = 4


def cyclic_g_order(step_idx: int, G: int, active_mask: Optional[torch.Tensor] = None) -> Any:
    """Deterministic cyclic rotation over group slots `0..G-1`.

    - O1 rotates only slots 0..11 with stride 3 and keeps the remaining slots in order.
    - Stage 2 (`active_mask` 1D `[G]` or 2D `[B, G]`): per-battle rotation of active groups with stride `+1`
      followed by inactive slots (zero cross-battle mixing via `.any(dim=0)`).
    """
    if active_mask is None:
        span = min(int(G), 12)
        off = (int(step_idx) * 3) % max(span, 1)
        return [(off + i) % span for i in range(span)] + list(range(span, int(G)))
    if not G:
        return [] if active_mask.ndim == 1 or active_mask.shape[0] == 1 else active_mask.long()
    active = active_mask.bool().reshape(-1, G)
    active = active | ~active.any(1, keepdim=True)
    count = active.sum(1, keepdim=True).clamp_min(1)
    rank = active.long().cumsum(1) - 1
    slots = torch.arange(G, device=active.device)
    order = torch.where(active, (rank - int(step_idx)) % count, slots + G).argsort(1)
    # The single-row CPU bridge has a specialized list decoder.
    if active_mask.ndim == 1 or (active.device.type == "cpu" and active.shape[0] == 1):
        return order[0].tolist()
    return order


def _restore_melee(tac, want, target, side, approach, B, N, cap):
    """Stable row-major admission per (battle, target), then first claim per flank."""
    current = tac.active[:, None] & (tac.skill == SC.ATTACK) & (tac.tgt >= 0) & (tac.tgt < N)
    offset = tac.bi[:, None] * N
    old = offset + tac.tgt.clamp(0, N - 1)
    key = offset + target.clamp(0, N - 1)
    counts = key.new_zeros(B * N).scatter_add_(0, old.flatten(), current.long().flatten())
    valid = want & (target >= 0) & (target < N)
    # The sentinel sorts after all valid targets. Stable sorting preserves the
    # original nonzero() order within each run of equal targets.
    keys = torch.where(valid, key, B * N).flatten()
    ordered, perm = keys.sort(stable=True)
    pos = torch.arange(keys.numel(), device=keys.device)
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    ranks = pos - torch.where(first, pos, 0).cummax(0).values
    rank = torch.empty_like(pos).scatter_(0, perm, ranks).view_as(key)
    accept = valid & (rank + counts[key] < cap)

    prev_fl = torch.where(tac.approach > 0, tac.approach, tac.side)
    flank = torch.where(approach > 0, approach, side)
    held = current & (prev_fl >= 1) & (prev_fl <= 2)
    claim = accept & (flank >= 1) & (flank <= 2)
    # Existing claims have priority -1. Only accepted requests consume flanks.
    prev_key = old * 3 + prev_fl.clamp(0, 2)
    fl_key = key * 3 + flank.clamp(0, 2)
    size = keys.numel()
    winner = pos.new_full((B * N * 3,), size)
    winner.scatter_reduce_(0, prev_key.flatten(), torch.where(held.flatten(), -1, size).long(), "amin")
    winner.scatter_reduce_(0, fl_key.flatten(), torch.where(claim.flatten(), pos, size), "amin")
    conflict = claim & (winner[fl_key] != pos.view_as(key))
    return (accept, side.masked_fill(conflict & (side >= 1) & (side <= 2), 0),
            approach.masked_fill(conflict & (approach >= 1) & (approach <= 2), 0))


def movement_destinations(intended, own_mask):
    """Order3 observes only our previous post-gate MOVE/WITHDRAW destinations."""
    from sim import orders as O

    moving = own_mask & ((intended.kind == O.MOVE) | (intended.kind == O.WITHDRAW))
    missing = torch.full_like(intended.x, float("nan"))
    return torch.where(moving, intended.x, missing), torch.where(moving, intended.z, missing)


def _compact_grow_target(
    raw: torch.Tensor,
    bi: torch.Tensor,
    seed: torch.Tensor,
    cand: torch.Tensor,
    gx: torch.Tensor,
    gz: torch.Tensor,
    near: torch.Tensor,
    heading: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grow a connected compact target around `seed` via `TG.grow`; never dumps unconnected enemies (empty if none fits)."""
    if int(bi.numel()) == 0:
        return torch.zeros((0, raw.shape[1]), dtype=torch.bool, device=raw.device)
    cand_clean = cand & (raw[bi][..., TR.I["alive"]] > 0) & (raw[bi][..., TR.I["vis"]] > 0)
    seed_ok = (seed >= 0) & cand_clean.gather(1, seed.clamp(min=0)[:, None])[:, 0]
    seed_eff = torch.where(seed_ok, seed, torch.full_like(seed, -1))
    tgt = TG.grow(raw, bi, seed_eff, cand_clean, gx, gz, near)
    if heading is not None and bool(tgt.any()):
        h_r = heading * (torch.pi / 180.0)
        z_f = torch.zeros_like(seed_ok)
        p_chk = PC.Parcel(
            bi, torch.zeros_like(tgt), tgt, gx, gz, torch.sin(h_r), torch.cos(h_r),
            z_f, torch.zeros_like(bi),
        )
        s, f, hs, hf, on = PC.target_boxes(raw, p_chk)
        ok_c = PC.connected(s, f, hs, hf, on)
        w, d = PC.frame_size(s, f, hs, hf, on)
        fits = ok_c & (w <= near + 1e-3) & (d <= near + 1e-3)
        if not bool(fits.all()):
            # Fallback to single-unit seed if it fits under group's heading, else strictly empty
            tgt_seed = torch.zeros_like(tgt)
            ar_r = torch.arange(tgt.shape[0], device=raw.device)
            tgt_seed[ar_r[seed_ok], seed_eff[seed_ok]] = True
            p_s = PC.Parcel(
                bi, torch.zeros_like(tgt_seed), tgt_seed, gx, gz, torch.sin(h_r), torch.cos(h_r),
                z_f, torch.zeros_like(bi),
            )
            ss, sf, shs, shf, son = PC.target_boxes(raw, p_s)
            ws, ds = PC.frame_size(ss, sf, shs, shf, son)
            s_fits = seed_ok & (ws <= near + 1e-3) & (ds <= near + 1e-3)
            tgt = torch.where(fits[:, None], tgt, torch.where(s_fits[:, None], tgt_seed, torch.zeros_like(tgt)))
    return tgt & cand_clean


def command_vec(destroy: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """[B, 7] operative command vector (verb one-hot + pace 'any')."""
    B = int(destroy.shape[0])
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)), device=device)
    i_des = DC.VERBS.index("destroy")
    i_hld = DC.VERBS.index("hold")
    i_any = len(DC.VERBS) + DC.PACES.index("any")
    d_b = destroy.bool().to(device)
    cmd[:, i_des] = d_b.float()
    cmd[:, i_hld] = (~d_b).float()
    cmd[:, i_any] = 1.0
    return cmd


def maybe_escalate_attacker(
    attacker: torch.Tensor,
    raw: torch.Tensor,
    destroy: torch.Tensor,
    sec: int,
    *,
    own_side: int = 1,
    live_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool]:
    """1:1 batched parity with WH3 `HybridChain.decide`: if WE are the battle attacker (`attacker == own_side`)
    and started in `hold` (e.g. ranged poke), escalate to `destroy` if enemy refuses to advance and stays undamaged
    past 45s (`min_gap > 170m` and `en_hp > 0.96`). NEVER escalates a battle DEFENDER (`attacker != own_side`)
    or finished battles (`live_mask == False`). NaN-safe via `torch.where` before reductions."""
    if int(sec) < 45:
        return destroy, False
    cand = (attacker == int(own_side)) & (~destroy)
    if live_mask is not None:
        cand = cand & live_mask.to(cand.device).bool()
    if not bool(cand.any()):
        return destroy, False
    I = TR.I
    s_n = raw[..., I["side"]].round().long()
    st_n = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0)
    own_st = st_n & (s_n == int(own_side))
    en_st = st_n & (s_n != int(own_side)) & (s_n > 0) & (raw[..., I["vis"]] > 0)
    in_melee = (own_st & (raw[..., I["m"]] > 0)).any(dim=1)
    can_b = cand & (~in_melee) & own_st.any(dim=1) & en_st.any(dim=1)
    if not bool(can_b.any()):
        return destroy, False
    hp_en = raw[..., I["hp"]].float().clamp(0.0, 1.0)
    hp_safe = torch.where(en_st & torch.isfinite(hp_en), hp_en, torch.zeros_like(hp_en))
    en_cnt = (en_st & torch.isfinite(hp_en)).float().sum(dim=1)
    en_hp_mean = torch.where(en_cnt > 0.0, hp_safe.sum(dim=1) / en_cnt.clamp_min(1.0), torch.zeros_like(en_cnt))
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    fin = torch.isfinite(x) & torch.isfinite(z)
    x_s = torch.where(fin, x, torch.zeros_like(x))
    z_s = torch.where(fin, z, torch.zeros_like(z))
    d = torch.sqrt((x_s[:, :, None] - x_s[:, None, :]) ** 2 + (z_s[:, :, None] - z_s[:, None, :]) ** 2)
    pair = (own_st & fin)[:, :, None] & (en_st & fin)[:, None, :]
    min_gap = torch.where(pair, d, torch.full_like(d, 1e6)).amin(dim=(1, 2))
    esc = can_b & (en_cnt > 0.0) & (min_gap > 170.0) & (en_hp_mean > 0.96)
    if not bool(esc.any()):
        return destroy, False
    return destroy | esc, True


def strategist_to_groups(
    raw: torch.Tensor,
    card: torch.Tensor,
    G: int,
    own_side: int,
    destroy: torch.Tensor,
    plan_dicts: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    *,
    force_initial_destroy: bool = True,
    is_v2: bool = False,
) -> GR.Groups:
    """True Strategist -> Operative handoff (shared 1:1 by sim & WH3 HybridChain, zero crutches!).

    Translates Strategist's deployed unit positions & BattlePlan into live initial `Groups`
    (left-to-right 2-3 unit infantry wings, reserve/anti pairs, separated shooter batteries, snipers, lord)
    at their exact deployed `(cx, cz, heading)` with plan-consistent verbs (`OBLIQUE` strike wing vs refused wing,
    `HOLD_CREST`/`REVERSE_SLOPE` hold, `ASSAULT` advance), so `OperativeNet` immediately sees Strategist's full
    deployment in `inp['groups']` and continues it natively via `KEEP / MOVE / REFORM`."""
    B, N, _ = raw.shape
    dev = raw.device
    I = TR.I
    groups = GR.Groups.empty(B, N, G, dev)
    v_des = DC.VERBS.index("destroy")
    v_hld = DC.VERBS.index("hold")
    p_any = DC.PACES.index("any")

    alive = (raw[..., I["alive"]] > 0).cpu().numpy()
    side_np = raw[..., I["side"]].round().long().cpu().numpy()
    rout = (raw[..., I["r"]] > 0).cpu().numpy()
    vis = (raw[..., I["vis"]] > 0).cpu().numpy()
    xs = raw[..., I["x"]].float().cpu().numpy()
    zs = raw[..., I["z"]].float().cpu().numpy()
    bs = raw[..., I["b"]].float().cpu().numpy()
    cards_np = card.float().cpu().numpy()
    des_np = destroy.bool().cpu().numpy()

    pref_sz = {"line": 3, "anti": 3, "shooter": 3, "sniper": 2, "art": 3, "fast": 2, "lord": 1}
    max_sz = {"line": 4, "anti": 4, "shooter": 4, "sniper": 3, "art": 4, "fast": 2, "lord": 1}

    for b in range(B):
        own_sl = [i for i in range(N) if alive[b, i] and side_np[b, i] == own_side]
        if not own_sl:
            continue
        en_sl = [i for i in range(N) if alive[b, i] and side_np[b, i] > 0 and side_np[b, i] != own_side and (not rout[b, i]) and vis[b, i]]
        roles = AM.roles(cards_np[b])

        ox = sum(float(xs[b, i]) for i in own_sl) / len(own_sl)
        oz = sum(float(zs[b, i]) for i in own_sl) / len(own_sl)
        if en_sl:
            ex = sum(float(xs[b, i]) for i in en_sl) / len(en_sl)
            ez = sum(float(zs[b, i]) for i in en_sl) / len(en_sl)
            fx, fz = ex - ox, ez - oz
            fn = max(math.hypot(fx, fz), 1e-6)
            fx, fz = fx / fn, fz / fn
        else:
            # No visible enemies (vis == 0): derive forward axis from own deployed bearings (sin(b), cos(b)),
            # falling back to direction toward map center before default E-W so N-S deployments keep intact wings.
            bx = sum(math.sin(math.radians(float(bs[b, i]))) for i in own_sl)
            bz = sum(math.cos(math.radians(float(bs[b, i]))) for i in own_sl)
            bn = math.hypot(bx, bz)
            if bn > 1e-3:
                fx, fz = bx / bn, bz / bn
            elif math.hypot(ox, oz) > 10.0:
                on = math.hypot(ox, oz)
                fx, fz = -ox / on, -oz / on
            else:
                fx, fz = (1.0, 0.0) if own_side == 1 else (-1.0, 0.0)
        rx, rz = fz, -fx  # right lateral axis

        def _lat(i: int) -> float:
            return (float(xs[b, i]) - ox) * rx + (float(zs[b, i]) - oz) * rz

        by_role: Dict[str, List[int]] = {}
        for i in own_sl:
            by_role.setdefault(roles[i], []).append(i)

        plan_b = plan_dicts[b] if (plan_dicts is not None and b < len(plan_dicts)) else None
        oblique_side = int(plan_b.get("oblique_side", 0)) if isinstance(plan_b, dict) else 0
        doctrine = str(plan_b.get("doctrine", "")) if isinstance(plan_b, dict) else ""
        archetype = str(plan_b.get("archetype", "")) if isinstance(plan_b, dict) else ""

        def _fwd(i: int) -> float:
            return (float(xs[b, i]) - ox) * fx + (float(zs[b, i]) - oz) * fz

        # Build clean, spatially contiguous left-to-right groups preserving Strategist's exact layout:
        # - Merge shoulder-to-shoulder `line` + `anti` melee infantry into cohesive spatial wings so flank anti-large
        #   units on opposite ends of the battlefield are NEVER grouped 200m+ apart into a split-brain group!
        # - Split front/rear depth echelons for DEEP_RESERVE and direct-vs-arching shooters so t=0 never scrambles.
        # - Enforce strict spatial contiguity (gap <= 85m, span <= 105m < spread_m=120m) on EVERY role cluster.
        built: List[Tuple[str, List[int]]] = []
        melee_u = sorted(by_role.get("line", []) + by_role.get("anti", []), key=_lat)
        role_stream: List[Tuple[str, List[int]]] = [("melee", melee_u)]
        for r_nm in ("shooter", "sniper", "art", "fast", "lord"):
            role_stream.append((r_nm, sorted(by_role.get(r_nm, []), key=_lat)))

        def _split_spatial(units_lat: List[int], max_gap_m: float = 85.0, max_diam_m: float = 105.0) -> List[List[int]]:
            """Split sorted units into true 2D spatially cohesive clusters (adjacent gap <= max_gap_m AND full 2D
            cluster diameter <= max_diam_m < spread_m=120m across both width and depth!)."""
            if len(units_lat) <= 1:
                return [units_lat] if units_lat else []
            clusters: List[List[int]] = [[units_lat[0]]]
            for u in units_lat[1:]:
                cur = clusters[-1]
                prev_u = cur[-1]
                ux, uz = float(xs[b, u]), float(zs[b, u])
                d_prev = math.hypot(ux - float(xs[b, prev_u]), uz - float(zs[b, prev_u]))
                d_max = max(math.hypot(ux - float(xs[b, m]), uz - float(zs[b, m])) for m in cur)
                if d_prev > max_gap_m or d_max > max_diam_m:
                    clusters.append([u])
                else:
                    cur.append(u)
            return clusters

        for r_nm, us in role_stream:
            if not us:
                continue
            k = pref_sz.get(r_nm, 3)
            mx_sz = max_sz.get(r_nm, 4)
            if archetype == "DEEP_RESERVE" and r_nm == "melee" and len(us) >= 4:
                f_vals = [_fwd(u) for u in us]
                f_mid = 0.5 * (min(f_vals) + max(f_vals))
                if (max(f_vals) - min(f_vals)) >= 35.0:
                    echelons = [
                        sorted([u for u in us if _fwd(u) >= f_mid], key=_lat),
                        sorted([u for u in us if _fwd(u) < f_mid], key=_lat),
                    ]
                else:
                    echelons = [us]
            elif r_nm == "shooter" and len(us) >= 2:
                # Separate direct-fire (corridor front) from arching shooters (rear) so neither group's centroid
                # pulls units 50m off their deployed firing lanes on t=0!
                dir_u = sorted([u for u in us if float(cards_np[b, u, SG.DIRECT_COL]) > 0.5], key=_lat)
                arc_u = sorted([u for u in us if float(cards_np[b, u, SG.DIRECT_COL]) <= 0.5], key=_lat)
                echelons = [s_l for s_l in (dir_u, arc_u) if s_l]
            else:
                echelons = [us]

            sub_lists: List[List[int]] = []
            for ech in echelons:
                sub_lists.extend(_split_spatial(ech, max_gap_m=85.0, max_diam_m=105.0))

            for sub_u in sub_lists:
                i = 0
                while i < len(sub_u):
                    rem = len(sub_u) - i
                    if rem <= mx_sz:
                        built.append((r_nm, sub_u[i:]))
                        break
                    if rem == k + 1 and mx_sz >= k + 1:
                        built.append((r_nm, sub_u[i:i + k + 1]))
                        break
                    built.append((r_nm, sub_u[i:i + k]))
                    i += k

        # Identify outer melee wings for OBLIQUE doctrine continuity
        line_gids = [gi for gi, (rn, _) in enumerate(built) if rn == "melee"]
        en_lords = [e for e in en_sl if roles[e] == "lord"]
        en_no_lord = [e for e in en_sl if roles[e] != "lord"] or en_sl

        for gi, (r_nm, sls) in enumerate(built[:G]):
            mx = sum(float(xs[b, s]) for s in sls) / len(sls)
            mz = sum(float(zs[b, s]) for s in sls) / len(sls)
            s_sin = sum(math.sin(math.radians(float(bs[b, s]))) for s in sls) / len(sls)
            s_cos = sum(math.cos(math.radians(float(bs[b, s]))) for s in sls) / len(sls)
            mb = (math.degrees(math.atan2(s_sin, s_cos)) + 360.0) % 360.0

            # Initial verb directly follows Strategist's battle task & OBLIQUE doctrine
            if (not force_initial_destroy) or (not bool(des_np[b])):
                vb = v_hld
            elif r_nm in ("shooter", "sniper", "art", "lord"):
                vb = v_hld
            elif oblique_side != 0 and len(line_gids) >= 2 and r_nm == "melee":
                # Match `formation.py:546,919` exact sign convention (+lat = right):
                #   OBLIQUE_LEFT (-1): refused on -lat (left), STRIKE on +lat (right -> higher pos_idx)
                #   OBLIQUE_RIGHT (+1): mirrored -> refused on +lat (right), STRIKE on -lat (left -> lower pos_idx)!
                pos_idx = line_gids.index(gi)
                is_strike = (pos_idx < (len(line_gids) + 1) // 2) if oblique_side > 0 else (pos_idx >= len(line_gids) // 2)
                vb = v_des if is_strike else v_hld
            else:
                vb = v_des

            # Nearest visible enemy seed (or enemy lord for our lord)
            seed_e = -1
            if r_nm == "lord" and en_lords:
                seed_e = en_lords[0]
            elif en_no_lord:
                seed_e = min(en_no_lord, key=lambda e: math.hypot(float(xs[b, e]) - mx, float(zs[b, e]) - mz))

            groups.on[b, gi] = True
            for s in sls:
                groups.member[b, s] = gi
            groups.cx[b, gi] = mx
            groups.cz[b, gi] = mz
            groups.heading[b, gi] = mb
            # Preserve pure `anti` square-reserve formation (`line=False`); mixed/line melee & shooters use `line=True`.
            pure_anti = (r_nm == "melee") and all(roles[s] == "anti" for s in sls)
            groups.line[b, gi] = (r_nm in ("shooter", "sniper")) or (r_nm == "melee" and not pure_anti)
            groups.verb[b, gi] = vb
            groups.pace[b, gi] = p_any
            groups.n0[b, gi] = len(sls)
            groups.age[b, gi] = 0.0
            groups.seed[b, gi] = seed_e
            if en_sl and not is_v2:
                groups.target[b, gi, en_sl] = True
            elif en_sl and seed_e >= 0:
                gr_rows, gr_cols = ZN.grid(len(sls), bool(groups.line[b, gi]))
                tile_m = float(tcfg()["tile_m"])
                margin_m = float(tcfg()["margin_m"])
                near_val = max(gr_rows, gr_cols) * tile_m + 2.0 * margin_m
                cand_t = torch.zeros((1, N), dtype=torch.bool, device=dev)
                cand_t[0, en_sl] = True
                groups.target[b, gi] = _compact_grow_target(
                    raw,
                    torch.tensor([b], dtype=torch.long, device=dev),
                    torch.tensor([seed_e], dtype=torch.long, device=dev),
                    cand_t,
                    torch.tensor([mx], dtype=torch.float32, device=dev),
                    torch.tensor([mz], dtype=torch.float32, device=dev),
                    torch.tensor([near_val], dtype=torch.float32, device=dev),
                    heading=torch.tensor([mb], dtype=torch.float32, device=dev),
                )[0]

    return groups


_EFFECT_VERB = {"CONTROL": "hold", "PRESSURE": "destroy", "SUPPORT": "tie", "DISENGAGE": "avoid"}
_VERB_EFFECT = {v: k for k, v in _EFFECT_VERB.items()}


def _grounded_effect_verb(effect: str, is_destroy: bool) -> str:
    """Map semantic IntentState effect to Stage 2 O2/T4's trained verb space (destroy/hold)."""
    if effect == "PRESSURE":
        return "destroy"
    if effect == "SUPPORT":
        return "destroy" if is_destroy else "hold"
    return "hold"


def apply_atomic_reform(groups, intents, action, *, uid_to_slot, previous, task):
    """Commit an O2 transaction after its zone walk. Validate in physical slot space,
    then rejoin live UIDs and update all seven intent fields without mutating the parent.
    """
    before = previous.member
    expected = before.clone()
    kind = action["atomic"]
    src, dst = action["src"], action["dst"]
    first, second = action["first_slot"], action["second_slot"]
    idx = torch.arange(len(before), device=before.device)
    active = kind != 0
    swap = kind == 3
    if bool((active & ((kind < 1) | (kind > 3) | (src == dst)
                       | (before[idx, first] != src)
                       | (previous.on[idx, dst] != (kind != 1))
                       | (swap & (before[idx, second] != dst)))).any()):
        raise ValueError("Invalid atomic pointers")
    expected[idx[active], first[active]] = dst[active]
    expected[idx[swap], second[swap]] = src[swap]
    counts = groups.members().sum(2)
    if (not torch.equal(groups.member, expected) or not torch.equal(groups.on, counts > 0)
            or bool((previous.on & ~groups.on).any()) or bool((counts > int(tcfg()["max_group"])).any())
            or bool((groups.member >= groups.G).any())):
        raise ValueError("Invalid atomic partition")
    # Transfer only the compact state once, including for large GPU branch banks.
    fields = torch.stack([groups.cx, groups.cz, groups.heading, groups.n0, groups.line,
                          groups.verb, groups.pace, task, action["sync"], action["lead"]], -1).tolist()
    result = []
    for old, slots, member, rows in zip(intents, uid_to_slot, expected.tolist(), fields, strict=True):
        teams = {}
        for uid, slot in slots.items():
            gid = member[slot]
            if gid >= 0:
                teams.setdefault(gid, []).append(uid)
        live_uids = {i for ids in teams.values() for i in ids}
        previous_uids = {i for state in old.values() for i in state.members}
        if (len(set(slots.values())) != len(slots) or len(live_uids) != sum(g >= 0 for g in member)
                or not live_uids.issubset(previous_uids)):
            raise ValueError("Orphan or duplicate UID")
        states = {}
        for gid, ids in sorted(teams.items()):
            parent = old.get(gid)
            x, z, angle, n, line, verb, pace, changed, sync, lead = rows[gid]
            partner = parent.sync_to if parent and parent.sync_to in teams else -1
            if not changed and parent:
                states[gid] = replace(parent, members=tuple(ids), sync_to=partner)
                continue
            nr, nc = ZN.grid(int(n), bool(line))
            tile = float(tcfg()["tile_m"])
            effect = _VERB_EFFECT[DC.VERBS[int(verb)]]
            inherited = parent.pace if parent else "WALK"
            speed = {"any": inherited, "fast": "RUN", "slow": "WALK"}[DC.PACES[int(pace)]]
            partner = int(sync)-2 if sync else partner
            if partner != -1 and (partner == gid or partner not in teams):
                raise ValueError("Invalid synchronization target")
            time = (lead-1)*180/12 if lead else (parent.t_effect if parent else 0.)
            states[gid] = IntentState(gid, tuple(ids), (x, z, angle, nc*tile, nr*tile),
                                      effect, partner, time, speed)
        canonicalize(states.values())
        result.append(states)
    return groups, result


class HybridTacticEngine:
    """Drives `LW.Tacticians` with `s4_rl_p3` (`tactic_v2/v3`) OR Stage-2 `TacticNet4` (`tactic_v4`, shared Rel v2)."""

    def __init__(
        self,
        B: int,
        N: int,
        G: int,
        device: str | torch.device,
        tac_net,
        *,
        greedy: bool = True,
        nav_list: Optional[Sequence[Any]] = None,
        own_side: int = 1,
        unit_height: Optional[torch.Tensor] = None,
        widen_shooter_lord_targets: bool = True,
        rel_backbone: Optional[Any] = None,
        card75: Optional[torch.Tensor] = None,
        veg_m: Optional[torch.Tensor] = None,
        reload_s: Optional[torch.Tensor] = None,
        keys_batch: Optional[Sequence[Sequence[str]]] = None,
        tactic_rel_backbone: Optional[Any] = None,
        is_op_v2: bool = False,
        stage3_intent: bool = False,
    ):
        self.B, self.N, self.G = int(B), int(N), int(G)
        self.device = device
        self.own_side_val = int(own_side)
        self.stage3_intent = stage3_intent
        self.unit_height = unit_height
        self.widen_shooter_lord_targets = bool(widen_shooter_lord_targets)
        self.tac_net = tac_net
        self._is_tactic_v4 = getattr(tac_net, "kind", "") == "tactic_v4"
        self.is_v2 = is_op_v2 or self._is_tactic_v4
        self.rel_backbone = rel_backbone
        self.tactic_rel_backbone = tactic_rel_backbone
        if self._is_tactic_v4 and self.tactic_rel_backbone is None:
            from net.common import rel_backbone_v2 as RB2
            if isinstance(self.rel_backbone, RB2.RelEntityBackboneV2):
                self.tactic_rel_backbone = self.rel_backbone
            elif isinstance(getattr(tac_net, "_bundled_rel_backbone", None), dict):
                sd = tac_net._bundled_rel_backbone
                d_n = int(sd["node_in.0.weight"].shape[1]) if "node_in.0.weight" in sd else None
                t_bb = (RB2.RelEntityBackboneV2(d_node=d_n) if d_n is not None else RB2.RelEntityBackboneV2()).to(device).eval()
                t_bb.load_state_dict(sd, strict=True)
                for p_bb in t_bb.parameters():
                    p_bb.requires_grad_(False)
                self.tactic_rel_backbone = t_bb
        self.card75 = card75
        self.veg_m = veg_m
        self.reload_s = reload_s
        if keys_batch is not None and self.card75 is None:
            from net.common import vision_v2 as V2
            pext = V2.build_passport_ext_batch(keys_batch, device=device)
            self.card75 = pext["card75"]
            if self.unit_height is None:
                self.unit_height = pext["unit_h"]
            if self.veg_m is None:
                self.veg_m = pext["veg_m"]
            if self.reload_s is None:
                self.reload_s = pext["reload_s"]
        self.invalidate_backbone()
        self.player = PN.NetPlayer(tac_net, greedy=greedy)
        self.tac = LW.Tacticians(self.B, self.N, self.G, device, player=self.player, hygiene=True)
        self.tac._pos_nav = list(nav_list) if nav_list is not None else None
        self.lr_open = True if self._is_tactic_v4 else bool(getattr(tac_net, "lord_rescue_open", True))
        self.pos_open = True if self._is_tactic_v4 else bool(getattr(tac_net, "pos_reposition_open", True))
        self.ctx_open = True if self._is_tactic_v4 else bool(getattr(tac_net, "contextual_open", False))
        self.screen_open = True if self._is_tactic_v4 else bool(getattr(tac_net, "shooter_screen_open", False))
        self._sh_los_blk: Any = SG.LosBlkState(self.B, self.N, device)
        self._card_ref: Optional[torch.Tensor] = None
        self._card_ver: int = -1
        self._has_sh_card: bool = False
        self._has_blast_card: bool = False
        self._has_direct_sh_card: bool = False
        self._has_single_card: bool = False
        self._has_min_range_cached: Optional[bool] = None
        self._min_rng_ref = None
        self._min_rng_ver: int = -1
        self._blast_r_card: Optional[torch.Tensor] = None
        self._op_intent_static: Optional[torch.Tensor] = None
        self.audit_errors: int = 0
        self.contract_errors: int = 0
        self.keep_drift_episodes: int = 0
        self.audit_issues: List[Dict[str, Any]] = []

    def seed_intents(self, raw, plans, *, uid_to_slot=None, names=None, field=None,
                     card=None, destroy=None):
        """Install one Deployment or tuple of IntentState per battle. UIDs default to sim slots."""
        if not self.stage3_intent or plans is None or len(plans) != self.B:
            raise ValueError("Stage 3 requires a deployment for each battle")
        if isinstance(uid_to_slot, dict) and self.B == 1:
            uid_to_slot = [uid_to_slot]
        if uid_to_slot is not None and len(uid_to_slot) != self.B:
            raise ValueError("Expected one uid_to_slot mapping per battle")
        # UID plans live on the host. Populate there and upload complete fields.
        groups = GR.Groups.empty(self.B, self.N, self.G, "cpu")
        raw_cpu = raw.detach().cpu()
        card_cpu = None if card is None else card.detach().cpu()
        destroy_cpu = None if destroy is None else destroy.detach().cpu()
        own_rows = ((raw_cpu[..., TR.I["side"]].round() == self.own_side_val)
                    & (raw_cpu[..., TR.I["alive"]] > 0)).tolist()
        self.invalidate_backbone()
        self.intents, self.uid_slots = [], []
        for b, plan in enumerate(plans):
            slots = uid_to_slot[b] if uid_to_slot is not None else None
            if isinstance(plan, dict):
                embedded = plan.get("uid_to_slot", plan.get("slots"))
                if names is not None and "uid_by_name" in plan:
                    embedded = {plan["uid_by_name"][name]: i for i, name in enumerate(names)
                                if name in plan["uid_by_name"]}
                if embedded is not None:
                    if slots is not None and slots != embedded:
                        raise ValueError("Conflicting UID mappings")
                    slots = embedded
                plan = plan["groups"]
            elif hasattr(plan, "places") and slots is None:
                raise ValueError("Deployment requires uid_to_slot")
            if plan is None:
                raise ValueError("Missing initial intent")
            states = canonicalize(IntentState(**g) if isinstance(g, dict) else g
                                  for g in getattr(plan, "groups", plan))
            own = [i for i, live in enumerate(own_rows[b]) if live]
            if slots is None:
                slots = {i: i for i in own}
            members = {uid for g in states for uid in g.members}
            if set(slots) != members or sorted(slots.values()) != own:
                raise ValueError("Initial intents must partition live own units")
            is_des = bool(destroy_cpu[b]) if destroy_cpu is not None else any(s.effect == "PRESSURE" for s in states)
            for g in states:
                if g.gid >= self.G or len(g.members) > int(tcfg()["max_group"]):
                    raise ValueError("Intent exceeds group capacity")
                x, z, heading, width, depth = g.goal
                row = b, g.gid
                groups.member[b, [slots[i] for i in g.members]] = g.gid
                groups.on[row] = True
                groups.cx[row], groups.cz[row], groups.heading[row] = x, z, heading
                groups.line[row] = width > depth
                groups.n0[row] = len(g.members)
                groups.verb[row] = DC.VERBS.index(_grounded_effect_verb(g.effect, is_des))
                groups.pace[row] = DC.PACES.index("any")
            self.intents.append({g.gid: g for g in states})
            self.uid_slots.append(dict(slots))
        groups = GR.Groups(**{k: v.to(raw.device) for k, v in vars(groups).items()})
        # A legal formation near an edge can have a larger abstract T4 tile
        # footprint. Project that footprint only, leaving the deployment intact.
        from net.operative import step
        width, depth = step.size(groups.n0, groups.line)
        if field is not None:
            frame = {key: value[:, None] for key, value in field.items()}
            x, z = step.inside(groups.cx, groups.cz, width, depth, groups.heading, frame)
            groups.cx = torch.where(groups.on, x, groups.cx)
            groups.cz = torch.where(groups.on, z, groups.cz)
        # Seed initial t=0 targets identically to Stage 2 so KEEP groups are never blind.
        cx_cpu, cz_cpu = groups.cx.detach().cpu(), groups.cz.detach().cpu()
        hd_cpu, ln_cpu = groups.heading.detach().cpu(), groups.line.detach().cpu()
        tile_m = float(tcfg()["tile_m"])
        margin_m = float(tcfg()["margin_m"])
        for b, states in enumerate(self.intents):
            raw_b = raw_cpu[b]
            side_b = raw_b[:, TR.I["side"]].round().long()
            en_mask = (
                (side_b != self.own_side_val) & (side_b > 0)
                & (raw_b[:, TR.I["alive"]] > 0)
                & ~(raw_b[:, TR.I["r"]] > 0)
                & (raw_b[:, TR.I["vis"]] > 0)
            )
            en_sl = en_mask.nonzero(as_tuple=False).view(-1).tolist()
            if not en_sl:
                continue
            xs_b = raw_b[:, TR.I["x"]]
            zs_b = raw_b[:, TR.I["z"]]
            en_lords = [e for e in en_sl if card_cpu is not None and float(card_cpu[b, e, TS.LORD_CARD]) > 0.5]
            en_no_lord = [e for e in en_sl if e not in en_lords] or en_sl
            slots = self.uid_slots[b]
            cand_t = torch.zeros((1, self.N), dtype=torch.bool, device=raw.device)
            cand_t[0, en_sl] = True
            for gid, g in states.items():
                mx = float(cx_cpu[b, gid])
                mz = float(cz_cpu[b, gid])
                mb = float(hd_cpu[b, gid])
                is_lord_grp = card_cpu is not None and any(
                    float(card_cpu[b, slots[u], TS.LORD_CARD]) > 0.5 for u in g.members
                )
                seed_e = en_lords[0] if (is_lord_grp and en_lords) else min(
                    en_no_lord, key=lambda e: math.hypot(float(xs_b[e]) - mx, float(zs_b[e]) - mz)
                )
                groups.seed[b, gid] = seed_e
                gr_rows, gr_cols = ZN.grid(len(g.members), bool(ln_cpu[b, gid]))
                near_val = max(gr_rows, gr_cols) * tile_m + 2.0 * margin_m
                groups.target[b, gid] = _compact_grow_target(
                    raw,
                    torch.tensor([b], dtype=torch.long, device=raw.device),
                    torch.tensor([seed_e], dtype=torch.long, device=raw.device),
                    cand_t,
                    torch.tensor([mx], dtype=torch.float32, device=raw.device),
                    torch.tensor([mz], dtype=torch.float32, device=raw.device),
                    torch.tensor([near_val], dtype=torch.float32, device=raw.device),
                    heading=torch.tensor([mb], dtype=torch.float32, device=raw.device),
                )[0]
        self._encode_intents()
        return groups

    def _encode_intents(self):
        vec = torch.zeros(self.B, self.G, D_INTENT, device="cpu")
        for b, states in enumerate(self.intents):
            if states:
                vec[b, sorted(states)] = encode_intent_features(states.values(), device="cpu")
        self.tac._intent_vec = vec.flatten(0, 1).to(self.device)
        self._op_intent_static = pack_op_intent_static(self.intents, self.G, device=self.device)

    def op_intent_features(
        self,
        groups: GR.Groups,
        axes: FR.Axes,
        sec: float,
        *,
        raw: Optional[torch.Tensor] = None,
        device=None,
    ) -> Optional[torch.Tensor]:
        if not self.stage3_intent or not getattr(self, "intents", None):
            return None
        unit_cx = unit_cz = None
        if raw is not None:
            unit_cx, unit_cz = group_live_centroids(raw, groups.members(), groups.cx, groups.cz)
        return encode_op_intent_features(
            self.intents, groups, axes, sec, unit_cx=unit_cx, unit_cz=unit_cz, device=device,
            cached_static=getattr(self, "_op_intent_static", None),
        )

    def _update_intents(self, groups, task):
        # Transfer once per field set. KEEP reuses the immutable original.
        rows = torch.stack([groups.on, task, groups.cx, groups.cz, groups.heading, groups.n0,
                            groups.line, groups.verb, groups.pace], -1).tolist()
        members_by_slot = groups.member.tolist()
        tile = float(tcfg()["tile_m"])
        for b, states in enumerate(self.intents):
            for gid, (on, changed, x, z, angle, n, line, verb, pace) in enumerate(rows[b]):
                if not on:
                    states.pop(gid, None)
                    continue
                if not changed:
                    continue
                old = states.get(gid)
                members = tuple(uid for uid, slot in self.uid_slots[b].items() if members_by_slot[b][slot] == gid)
                nr, nc = ZN.grid(int(n), bool(line))
                goal = (x, z, angle, nc*tile, nr*tile)
                effect = _VERB_EFFECT[DC.VERBS[int(verb)]]
                inherited = old.pace if old is not None else "WALK"
                states[gid] = IntentState(gid, members, goal, effect, old.sync_to if old else -1,
                                          old.t_effect if old else 0.,
                                          {"any": inherited, "fast": "RUN", "slow": "WALK"}[DC.PACES[int(pace)]])
        self._encode_intents()

    def invalidate_backbone(self):
        self._rel_cache_key = self._rel_cache_out = None
        self._rel_refs = self._rel_snapshots = ()

    def compute_backbone(
        self,
        raw: torch.Tensor,
        card: Optional[torch.Tensor],
        axes: Optional[FR.Axes],
        bounds: Any,
        *,
        now: Optional[float] = None,
        ox: Optional[torch.Tensor] = None,
        oz: Optional[torch.Tensor] = None,
        hist5: Optional[torch.Tensor] = None,
        sim: Optional[Any] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Share identical observations between O2 and T4 only during gradient-free evaluation."""
        from net.common import rel_backbone_v2 as RB2
        bb_v2 = self.tactic_rel_backbone if isinstance(self.tactic_rel_backbone, RB2.RelEntityBackboneV2) else (
            self.rel_backbone if isinstance(self.rel_backbone, RB2.RelEntityBackboneV2) else None
        )
        if bb_v2 is None:
            if self.rel_backbone is None:
                return None
            return self.rel_backbone(raw, card, torch.full((self.B,), self.own_side_val, dtype=torch.long, device=raw.device), axes=axes, bounds=bounds)
        cacheable = now is not None and not bb_v2.training and not torch.is_grad_enabled()
        uh = self.unit_height
        if uh is None and sim is not None and hasattr(sim, "u"):
            uh = sim.u.get("height")
        if cacheable:
            refs, unversioned = [], []

            def stamp(value):
                if isinstance(value, dict):
                    return tuple((k, stamp(v)) for k, v in value.items())
                if isinstance(value, (tuple, list)):
                    return tuple(map(stamp, value))
                if not torch.is_tensor(value):
                    return value
                refs.append(value)  # prevent id reuse
                if not torch.is_inference(value):
                    return id(value), value._version
                # Inference tensors have no version. Compare bytes (destinations can be NaN).
                unversioned.append(value.unsqueeze(-1).view(torch.uint8))
                return id(value), value.shape, value.dtype

            key = (float(now), bb_v2, torch.is_inference_mode_enabled(),
                   stamp((raw, card, self.card75, vars(axes) if axes is not None else None,
                          bounds, ox, oz, hist5, uh, self.veg_m, self.tac._pos_nav)))
            if key == self._rel_cache_key and all(
                torch.equal(cur, prev) for cur, prev in zip(unversioned, self._rel_snapshots)
            ):
                return self._rel_cache_out
        else:
            self.invalidate_backbone()
        side_t = torch.full((self.B,), self.own_side_val, dtype=torch.long, device=raw.device)
        c75 = self.card75
        if c75 is None and card is not None:
            from net.common import vision_v2 as V2
            c75 = V2.resolve_card75(card)

        out = bb_v2(
            raw, c75, side_t,
            axes=axes, bounds=bounds, ox=ox, oz=oz, hist5=hist5,
            unit_h=uh, veg_m=self.veg_m, nav_list=self.tac._pos_nav,
        )
        if cacheable:
            self._rel_cache_key = key
            self._rel_refs = refs
            self._rel_snapshots = tuple(v.clone() for v in unversioned)
            self._rel_cache_out = out
        return out

    def _ensure_card_cache(self, card: torch.Tensor):
        """Cache static passport flags from `card` via strong identity ref + version (inference-mode safe)."""
        is_inf = bool(torch.is_inference(card))
        ver = -2 if is_inf else int(card._version)
        if (not is_inf) and (getattr(self, "_card_ref", None) is card) and (getattr(self, "_card_ver", -1) == ver):
            return
        with torch.inference_mode(False), torch.no_grad():
            sh_card = SG.is_missile_infantry(card)
            blast_r = SG.blast_allies_radius(card)
            single_card = card[..., 0].float() < 0.16
        flags = torch.stack((
            sh_card.any(),
            (blast_r > 0).any(),
            (sh_card & SG.is_direct_fire(card)).any(),
            single_card.any(),
        ))
        self._has_sh_card, self._has_blast_card, self._has_direct_sh_card, self._has_single_card = flags.tolist()
        self._has_min_range_cached = None
        self._min_rng_ref = None
        self._min_rng_ver = -1
        self._blast_r_card = blast_r
        self._card_ref = None if is_inf else card
        self._card_ver = ver

    def apply_operative(
        self,
        groups: GR.Groups,
        task: torch.Tensor,
        moved: torch.Tensor,
        raw: torch.Tensor,
        *,
        card: Optional[torch.Tensor] = None,
        prev_groups: Optional[GR.Groups] = None,
        bounds=None,
        is_first: bool = False,
        stage3_action=None,
    ):
        """Hand operative's group parcels to `Tacticians` (1:1 shared by sim & WH3, zero runtime crutches!).
        Maintains the clean inter-level contract: Operative assigns group zones & maneuvers, while `s4_rl_p3`
        on pure-shooter & lord rows always sees all standing visible enemies to apply its trained target priority
        (enemy weapon teams / snipers and enemy lord)."""
        if self.stage3_intent and prev_groups is not None:
            if stage3_action is None:
                self._update_intents(groups, task)
            else:
                groups, self.intents = apply_atomic_reform(
                    groups, self.intents, stage3_action, uid_to_slot=self.uid_slots,
                    previous=prev_groups, task=task)
                self._encode_intents()
        parcels, idx = self.tac.apply(groups, task, moved, raw)
        self._last_pre_widen_parcels = parcels
        if card is not None:
            I = TR.I
            alive = raw[..., I["alive"]] > 0
            side_n = raw[..., I["side"]].round().long()
            own_all = (side_n == self.own_side_val) & alive
            en_vis = (side_n != self.own_side_val) & (side_n > 0) & alive & ~(raw[..., I["r"]] > 0) & (raw[..., I["vis"]] > 0)
            is_sh = own_all & SG.is_missile_infantry(card)
            is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)
            mine_r = self.tac.mine & self.tac.active[:, None]
            has_sh = (mine_r & is_sh[self.tac.bi]).any(dim=1)
            has_non_sh = (mine_r & ~is_sh[self.tac.bi]).any(dim=1)
            pure_sh_r = has_sh & ~has_non_sh
            lord_r = (mine_r & is_lord[self.tac.bi]).any(dim=1)
            widen = pure_sh_r | lord_r
            en_vis_r = en_vis[self.tac.bi]
            if self.widen_shooter_lord_targets and not self.stage3_intent:
                self.tac.target[:] = torch.where(widen[:, None], en_vis_r, self.tac.target)
            else:
                empty_or_dead = ~(self.tac.target & en_vis_r).any(dim=1)
                had_target = (
                    self.tac.target.any(dim=1)
                    | (groups.seed[self.tac.bi, self.tac.gi.clamp(min=0)] >= 0)
                )
                fallback_r = widen & empty_or_dead & en_vis_r.any(dim=1) & (
                    had_target if self.stage3_intent else True
                )
                if not self.is_v2:
                    self.tac.target[:] = torch.where(fallback_r[:, None], en_vis_r, self.tac.target)
                    return parcels, idx
                if bool(fallback_r.any()):
                    fb_idx = fallback_r.nonzero(as_tuple=False).view(-1)
                    x_r = raw[self.tac.bi[fb_idx], :, I["x"]].float()
                    z_r = raw[self.tac.bi[fb_idx], :, I["z"]].float()
                    d_fb = torch.sqrt((x_r - self.tac.cx[fb_idx, None]) ** 2 + (z_r - self.tac.cz[fb_idx, None]) ** 2)
                    cand_fb = en_vis_r[fb_idx]
                    seed_fb = torch.where(cand_fb, d_fb, torch.full_like(d_fb, 1e9)).argmin(dim=1)
                    near_fb = ZN.Tiles.of(self.tac.parcel(fb_idx)).near_size()
                    grown_fb = _compact_grow_target(
                        raw, self.tac.bi[fb_idx], seed_fb, cand_fb,
                        self.tac.cx[fb_idx], self.tac.cz[fb_idx], near_fb,
                        heading=self.tac.heading[fb_idx],
                    )
                    self.tac.target[fb_idx] = grown_fb

                # Trim/re-compact any active row (e.g. KEEP) whose assigned enemies walked apart/disconnected
                chk_rows = self.tac.active & self.tac.target.any(dim=1)
                if bool(chk_rows.any()):
                    c_idx = chk_rows.nonzero(as_tuple=False).view(-1)
                    p_chk = self.tac.parcel(c_idx)
                    sc, fc, shs, shf, son = PC.target_boxes(raw, p_chk)
                    ok_cc = PC.connected(sc, fc, shs, shf, son)
                    wc, dc = PC.frame_size(sc, fc, shs, shf, son)
                    near_c = ZN.Tiles.of(p_chk).near_size()
                    bad_c = (~ok_cc) | (wc > near_c + 1e-3) | (dc > near_c + 1e-3)
                    if bool(bad_c.any()):
                        dr_idx = c_idx[bad_c]
                        cand_sub = self.tac.target[dr_idx] & en_vis_r[dr_idx]
                        cand_use = torch.where(cand_sub.any(dim=1, keepdim=True), cand_sub, en_vis_r[dr_idx])
                        xr_d = raw[self.tac.bi[dr_idx], :, I["x"]].float()
                        zr_d = raw[self.tac.bi[dr_idx], :, I["z"]].float()
                        d_dr = torch.sqrt((xr_d - self.tac.cx[dr_idx, None]) ** 2 + (zr_d - self.tac.cz[dr_idx, None]) ** 2)
                        seed_dr = torch.where(cand_use, d_dr, torch.full_like(d_dr, 1e9)).argmin(dim=1)
                        self.tac.target[dr_idx] = _compact_grow_target(
                            raw, self.tac.bi[dr_idx], seed_dr, cand_use,
                            self.tac.cx[dr_idx], self.tac.cz[dr_idx], near_c[bad_c],
                            heading=self.tac.heading[dr_idx],
                        )
        return parcels, idx

    def audit_parcels(
        self,
        raw: torch.Tensor,
        field=None,
        *,
        is_t0: bool = False,
        pre_widen_parcels=None,
        near_rule: bool = True,
        live_mask: Optional[torch.Tensor] = None,
    ):
        """Read-only strict diagnostic audit of active tactician parcels (filtered by `live_mask` / `~done_eff` if given)."""
        pre = getattr(self, "_last_pre_widen_parcels", None) if pre_widen_parcels is None else pre_widen_parcels
        return self.tac.audit_active(
            raw,
            field=field,
            own_side=self.own_side_val,
            pre_widen_parcel=pre,
            is_t0=is_t0,
            near_rule=near_rule,
            battle_mask=live_mask,
        )

    def record_audit(
        self,
        raw: torch.Tensor,
        field=None,
        *,
        is_t0: bool = False,
        pre_widen_parcels=None,
        near_rule: bool = True,
        live_mask: Optional[torch.Tensor] = None,
    ):
        """Run read-only `audit_parcels()` and separately log `contract_errors`, `keep_drift_episodes`, and `audit_errors`."""
        for attr in ("audit_errors", "contract_errors", "keep_drift_episodes"):
            if not hasattr(self, attr):
                setattr(self, attr, 0)
        if not hasattr(self, "audit_issues"):
            self.audit_issues = []
        aud = self.audit_parcels(
            raw, field=field, is_t0=is_t0, pre_widen_parcels=pre_widen_parcels,
            near_rule=near_rule, live_mask=live_mask,
        )
        n_all_defects = int(aud["total_defects"]) + int(aud["n_widen_errors"])
        n_dead_mine = int(aud["n_dead_in_mine"])
        n_contract = int(aud.get("n_structural_errors", n_all_defects + n_dead_mine))
        n_drift = int(aud.get("n_keep_drift_rows", 0))
        if n_contract > 0:
            self.contract_errors += n_contract
        if n_drift > 0:
            self.keep_drift_episodes += n_drift
        if not aud["ok"]:
            n_iss = n_all_defects + n_dead_mine
            self.audit_errors += max(1, n_iss)
            if len(self.audit_issues) < 16:
                self.audit_issues.append({
                    k: aud[k]
                    for k in ("is_t0", "n_structural_errors", "n_keep_drift_rows", "n_parcel_error_rows", "n_orphans", "n_dead_in_mine", "n_widen_errors")
                    if aud.get(k)
                })
        assert self.audit_errors == self.contract_errors + self.keep_drift_episodes, (
            f"audit invariant violated: audit={self.audit_errors}, contract={self.contract_errors}, drift={self.keep_drift_episodes}"
        )
        return aud

    def tick_tactic(
        self,
        raw: torch.Tensor,
        card: torch.Tensor,
        bounds,
        now: float,
        sim=None,
        *,
        axes: Optional[FR.Axes] = None,
        ox: Optional[torch.Tensor] = None,
        oz: Optional[torch.Tensor] = None,
        hist5: Optional[torch.Tensor] = None,
        done_eff: Optional[torch.Tensor] = None,
    ):
        """Run one 5-second tactic tick across ALL active dynamic groups with full `s4_rl_p3` role semantics."""
        B, G, N = self.B, self.G, self.N
        dev = self.device
        I = TR.I

        # Lazily upgrade dict LOS state (e.g. from hybrid_snapshot._slice_engine) to GPU LosBlkState
        if isinstance(self._sh_los_blk, dict):
            self._sh_los_blk = SG.LosBlkState.from_dict(self._sh_los_blk, B, N, dev)
        elif self._sh_los_blk is None:
            self._sh_los_blk = SG.LosBlkState(B, N, dev)
        self._ensure_card_cache(card)

        # 1. Update 10s observable (hp, mp) history ONCE per 5s tick
        self.tac.step_hist(raw, now)

        # 2. Identify own army & own missile infantry across all active groups
        alive = raw[..., I["alive"]] > 0
        side_l = raw[..., I["side"]].round().long()
        own_side = side_l == self.own_side_val
        own_all = own_side & alive
        is_sh = own_all & SG.is_missile_infantry(card)
        is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)

        # 3. Assign per-row role semantics (`ranged_row` ONLY for pure shooter rows; `lord_ok` for lord rows)
        self.tac.dead_pending |= (self.tac.mine & self.tac.active[:, None] & (~alive[self.tac.bi]) & (~self.tac.out))
        self.tac.mine[:] = self.tac.mine & self.tac.active[:, None] & alive[self.tac.bi]
        mine_r = self.tac.mine                                                         # [B*G, N]
        sh_r = is_sh[self.tac.bi]                                                      # [B*G, N]
        lord_r = is_lord[self.tac.bi]                                                  # [B*G, N]
        has_sh = (mine_r & sh_r).any(dim=1)
        has_non_sh = (mine_r & ~sh_r).any(dim=1)
        pure_ranged = has_sh & ~has_non_sh
        mixed_ranged = has_sh & has_non_sh
        self.tac.ranged_row[:] = pure_ranged
        self.tac.lord_ok[:] = (mine_r & lord_r).any(dim=1)

        # 3b. If an active non-shooter group with explicit verb='destroy' HAD an assigned target set (`target.any()`),
        #     and ALL assigned targets have since died/routed/vanished, refresh ONLY to the nearest visible enemy cluster
        #     (within 140m of nearest visible enemy to preserve parcel cohesion; never overrides explicit `target=none`
        #     nor touches `verb='hold'` groups!).
        en_vis = (
            (side_l != self.own_side_val)
            & (side_l > 0)
            & alive
            & ~(raw[..., I["r"]] > 0)
            & (raw[..., I["vis"]] > 0)
        )
        v_des = DC.VERBS.index("destroy")
        en_vis_r = en_vis[self.tac.bi]                                                 # [R, N]
        des_rows = self.tac.active & (~pure_ranged) & (self.tac.order[:, v_des] > 0.5) & self.tac.target.any(dim=1)
        no_live_tgt = des_rows & ~(self.tac.target & en_vis_r).any(dim=1) & en_vis_r.any(dim=1)
        x_all = raw[..., I["x"]].float()                                               # [B, N]
        z_all = raw[..., I["z"]].float()                                               # [B, N]
        xr = x_all[self.tac.bi]                                                        # [R, N]
        zr = z_all[self.tac.bi]                                                        # [R, N]
        if N > 0 and not self.is_v2:
            d_to_c = torch.sqrt((xr - self.tac.cx[:, None]) ** 2 + (zr - self.tac.cz[:, None]) ** 2)
            d_masked = torch.where(en_vis_r, d_to_c, torch.full_like(d_to_c, float("inf")))
            seed_e = d_masked.argmin(dim=1)
            sx_e = xr.gather(1, seed_e[:, None])
            sz_e = zr.gather(1, seed_e[:, None])
            d_from_s = torch.sqrt((xr - sx_e) ** 2 + (zr - sz_e) ** 2)
            refreshed = en_vis_r & (d_from_s <= 140.0)
            self.tac.target[:] = torch.where(no_live_tgt[:, None], refreshed, self.tac.target)
        elif N > 0 and bool(no_live_tgt.any()):
            nl_idx = no_live_tgt.nonzero(as_tuple=False).view(-1)
            d_to_c = torch.sqrt((xr[nl_idx] - self.tac.cx[nl_idx, None]) ** 2 + (zr[nl_idx] - self.tac.cz[nl_idx, None]) ** 2)
            d_masked = torch.where(en_vis_r[nl_idx], d_to_c, torch.full_like(d_to_c, float("inf")))
            seed_e = d_masked.argmin(dim=1)
            near_nl = ZN.Tiles.of(self.tac.parcel(nl_idx)).near_size()
            refreshed_nl = _compact_grow_target(
                raw, self.tac.bi[nl_idx], seed_e, en_vis_r[nl_idx],
                self.tac.cx[nl_idx], self.tac.cz[nl_idx], near_nl,
                heading=self.tac.heading[nl_idx],
            )
            n_empty_ref = int((~refreshed_nl.any(dim=1)).sum().item())
            if n_empty_ref > 0:
                self.empty_refresh_count = int(getattr(self, "empty_refresh_count", 0)) + n_empty_ref
            self.tac.target[nl_idx] = refreshed_nl

        # 4. Compute full-army physical shooter legality (`legal_ranged` + cached calm LOS hysteresis + calm unlock)
        u_leg = None
        saved_sh: Optional[Dict[str, torch.Tensor]] = None
        if self._has_sh_card:
            uh = self.unit_height
            if uh is None and sim is not None and hasattr(sim, "u") and "height" in sim.u:
                uh = sim.u["height"]
            min_rng_flag = None
            mr_t = sim.u.get("min_range") if (sim is not None and hasattr(sim, "u") and isinstance(sim.u, dict)) else None
            if mr_t is not None and torch.is_tensor(mr_t) and not mr_t.is_inference() and getattr(self, "_card_ref", None) is not None:
                try:
                    mr_ver = int(mr_t._version)
                except RuntimeError:
                    mr_ver = None
                mr_ref = getattr(self, "_min_rng_ref", None)
                if (
                    mr_ver is not None
                    and mr_ref is not None
                    and mr_ref() is mr_t
                    and getattr(self, "_min_rng_ver", -1) == mr_ver
                    and getattr(self, "_has_min_range_cached", None) is not None
                ):
                    min_rng_flag = bool(self._has_min_range_cached)
                elif mr_ver is not None:
                    import weakref
                    min_rng_flag = bool((raw[..., I["min_range"]].float() > 0).any())
                    self._has_min_range_cached = min_rng_flag
                    self._min_rng_ref = weakref.ref(mr_t)
                    self._min_rng_ver = mr_ver
            u_leg, _, leg_cache = SG.legal_ranged(
                raw, card, is_sh, own_all,
                cap_expendable=True, contextual_open=self.ctx_open, screen_open=self.screen_open,
                return_cache=True,
                has_blast=self._has_blast_card,
                blast_r=self._blast_r_card,
                has_direct=self._has_direct_sh_card,
                nav_list=self.tac._pos_nav,
                unit_height=uh,
                has_min_range=min_rng_flag,
                has_single=bool(getattr(self, "_has_single_card", False)),
            )
            u_leg = SG.apply_los_hysteresis(
                u_leg, raw, card, self.tac, is_sh, own_all, now, self._sh_los_blk,
                cap_expendable=True, contextual_open=self.ctx_open, screen_open=self.screen_open,
                cache=leg_cache,
            )
            saved_sh = {}
            SG.unlock_shooter_reeval(
                self.tac, raw, card, is_sh, u_leg, now,
                calm=True, saved_out=saved_sh,
                contextual_open=self.ctx_open,
                ctx_reeval_s=20.0,
                cache=leg_cache,
                return_count=False,
            )

        # 4b. Calm long-march free-melee/lord re-evaluation (ONLY when `screen_open=True`):
        #     A free non-melee infantry/lord unit still on a LONG march (>55m from its target, >=20s old —
        #     never disrupting active <55m charges!) gets a neutral KEEP/SWITCH turn so reserves do not zombie-walk past flanks.
        cand_rm: Optional[torch.Tensor] = None
        mel_sk_saved: Optional[torch.Tensor] = None
        mel_tgt_saved: Optional[torch.Tensor] = None
        mel_side_saved: Optional[torch.Tensor] = None
        mel_ap_saved: Optional[torch.Tensor] = None
        mel_born_saved: Optional[torch.Tensor] = None
        if self.screen_open and N > 0:
            melee_u = raw[..., I["m"]] > 0
            free_mel_u = own_all & (~is_sh) & (~melee_u) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
            act_m = self.tac.active & (~pure_ranged)
            bi_m = self.tac.bi
            tg_c = self.tac.tgt.clamp(min=0)
            tg_vis = en_vis_r.gather(1, tg_c)
            dx_ut = xr.gather(1, tg_c) - xr
            dz_ut = zr.gather(1, tg_c) - zr
            d2_ut = dx_ut * dx_ut + dz_ut * dz_ut
            cand_rm = (
                act_m[:, None]
                & self.tac.mine
                & free_mel_u[bi_m]
                & (self.tac.skill == SC.ATTACK)
                & (self.tac.tgt >= 0)
                & tg_vis
                & ((float(now) - self.tac.born) >= 20.0)
                & (d2_ut > (55.0 * 55.0))
            )
            mel_sk_saved = self.tac.skill.clone()
            mel_tgt_saved = self.tac.tgt.clone()
            mel_side_saved = self.tac.side.clone()
            if self.is_v2:
                mel_ap_saved = self.tac.approach.clone()
            mel_born_saved = self.tac.born.clone()
            self.tac.tgt[:] = torch.where(cand_rm, torch.full_like(self.tac.tgt, -1), self.tac.tgt)
            self.tac.skill[:] = torch.where(cand_rm, torch.full_like(self.tac.skill, SC.HOLD), self.tac.skill)

        # O1 + T3 counts the entire mixed row. V2 exempts individual shooters.
        rep_mask = (~pure_ranged)[:, None]
        if self.is_v2:
            rep_mask = rep_mask & ~sh_r
        rep_before = (self.tac.reposition_on & self.tac.mine & rep_mask).clone()

        # 6. Tick ALL active groups via `Tacticians._tick_player` (pure melee, pure ranged, lord, and mixed!)
        uh_pos = self.unit_height
        if uh_pos is None and sim is not None and hasattr(sim, "u") and "height" in sim.u:
            uh_pos = sim.u["height"]
        if self._is_tactic_v4 and (self.tactic_rel_backbone is not None or self.rel_backbone is not None):
            rel_out = self.compute_backbone(
                raw, card, axes, bounds, now=float(now), ox=ox, oz=oz, hist5=hist5, sim=sim,
            )
            if rel_out is not None and "edge" in rel_out:
                self.tac._rel_h = rel_out["h"]
                self.tac._rel_edge = rel_out["edge"]
                self.tac._card75 = self.card75
                if self.card75 is None and card is not None:
                    from net.common import vision_v2 as V2
                    self.tac._card75 = V2.resolve_card75(card)
                self.tac._unit_h = uh_pos
                self.tac._veg_m = self.veg_m
                self.tac._rel_raw = raw
            else:
                self.tac._rel_h = None
                self.tac._rel_edge = None
                self.tac._card75 = None
                self.tac._unit_h = None
                self.tac._veg_m = None
                self.tac._rel_raw = None
        else:
            self.tac._rel_h = None
            self.tac._rel_edge = None
            self.tac._card75 = None
            self.tac._unit_h = None
            self.tac._veg_m = None
            self.tac._rel_raw = None

        if (self.ctx_open and saved_sh) or (cand_rm is not None):
            ptgt = torch.full_like(self.tac.tgt, -1)
            page = torch.zeros_like(self.tac.born)
            if self.ctx_open and saved_sh:
                u3 = saved_sh["unlock_3d"]                                             # [B, G, N]
                ptgt_v = ptgt.view(B, G, N)
                page_v = page.view(B, G, N)
                ptgt_v[:] = torch.where(u3, saved_sh["tgt"][:, None, :].to(ptgt.dtype), ptgt_v)
                sh_age = (float(now) - saved_sh["born"].float()).clamp(min=0.0)
                page_v[:] = torch.where(u3, sh_age[:, None, :].to(page.dtype), page_v)
            if cand_rm is not None:
                ptgt = torch.where(cand_rm, mel_tgt_saved, ptgt)
                mel_age = (float(now) - mel_born_saved.float()).clamp(min=0.0).to(page.dtype)
                page = torch.where(cand_rm, mel_age, page)
            self.tac._ctx_prev_tgt = ptgt
            self.tac._ctx_prev_age = page
        else:
            self.tac._ctx_prev_tgt = None
            self.tac._ctx_prev_age = None
        self.tac._lord_rescue_open = self.lr_open
        self.tac._own_lord_raw = raw if self.lr_open else None
        self.tac._pos_reposition_open = self.pos_open
        self.tac._pos_full_raw = raw if self.pos_open else None
        uh_pos = self.unit_height
        if uh_pos is None and sim is not None and hasattr(sim, "u") and "height" in sim.u:
            uh_pos = sim.u["height"]
        self.tac._pos_unit_height = uh_pos if self.pos_open else None
        self.tac._ctx_open = self.ctx_open
        self.tac._shooter_screen_open = self.screen_open
        self.tac._hybrid_destroy_leash_m = 160.0
        self.tac._hybrid_hold_leash_m = (130.0 if self.screen_open else None)
        try:
            self.tac.tick(raw, card, bounds, now=now, sim=sim, unit_legal=u_leg, done_eff=done_eff)
        finally:
            self.tac._lord_rescue_open = False
            self.tac._own_lord_raw = None
            self.tac._pos_reposition_open = False
            self.tac._pos_full_raw = None
            self.tac._pos_unit_height = None
            self.tac._ctx_open = False
            self.tac._shooter_screen_open = False
            self.tac._hybrid_destroy_leash_m = None
            self.tac._hybrid_hold_leash_m = None
            self.tac._ctx_prev_tgt = None
            self.tac._ctx_prev_age = None
            self.tac._rel_h = None
            self.tac._rel_edge = None
            self.tac._card75 = None
            self.tac._unit_h = None
            self.tac._veg_m = None
            self.tac._rel_raw = None
            self.invalidate_backbone()

        # 7. Cross-group arbitration: cap newly triggered shield-advance (`ADVANCE_SHIELD`, non-ranged) at <= 1 per battle,
        #    NEVER dropping shooter `FLANK_LEFT/RIGHT` or `RETREAT_SAFE`!
        if self.pos_open:
            rep_after = self.tac.reposition_on & self.tac.mine & rep_mask
            new_shd_flat = (rep_after & ~rep_before).view(B, G * N)
            drop_shd = (new_shd_flat & (new_shd_flat.long().cumsum(dim=1) > 1)).view(B * G, N)
            if bool(drop_shd.any()):
                self.tac.rollback_pos(drop_shd)
            self.tac._pos_rollback = None

        # 8. Mixed-group shooter physical safety guard (if OperativeNet ever mixes melee + shooters in one group!)
        if u_leg is not None and N > 0:
            mixed_sh = mixed_ranged[:, None] & self.tac.mine & sh_r                    # [R, N]
            tg_cur = self.tac.tgt                                                      # [R, N]
            tg_c_bng = tg_cur.clamp(0, N - 1).view(B, G, N).transpose(1, 2)            # [B, N, G]
            leg_mixed = u_leg.gather(2, tg_c_bng).transpose(1, 2).reshape(B * G, N)    # [R, N]
            bad_mixed = mixed_sh & (tg_cur >= 0) & (tg_cur < N) & ~leg_mixed
            self.tac.skill[:] = torch.where(bad_mixed, torch.full_like(self.tac.skill, SC.HOLD), self.tac.skill)
            self.tac.tgt[:] = torch.where(bad_mixed, torch.full_like(self.tac.tgt, -1), self.tac.tgt)

        # 9. Restore previous legal target if calm re-evaluation kept (`ACT_KEEP` in T4, or HOLD in legacy T3)
        if u_leg is not None and saved_sh and N > 0:
            u3 = saved_sh["unlock_3d"]                                                 # [B, G, N]
            sh_tgt = saved_sh["tgt"]                                                   # [B, N]
            sh_sk = saved_sh["sk"]                                                     # [B, N]
            sh_sd = saved_sh["side"]                                                   # [B, N]
            u_leg_sv = u_leg.gather(2, sh_tgt.clamp(0, N - 1)[..., None])[..., 0]      # [B, N]
            rest_sh_3d = (
                u3
                & (sh_tgt[:, None, :] >= 0)
                & (sh_tgt[:, None, :] < N)
                & (self.tac.reposition_until.view(B, G, N) <= float(now))
                & (self.tac.tgt.view(B, G, N) < 0)
                & u_leg_sv[:, None, :]
            )
            if self._is_tactic_v4:
                from net.tactic import net_v4 as _TV4
                t4_act_3d = getattr(self.tac, "last_t4_action", torch.full_like(self.tac.tgt, -1)).view(B, G, N)
                did_rep_3d = getattr(self.tac, "did_reposition", torch.zeros_like(self.tac.mine)).view(B, G, N)
                rest_sh_3d = rest_sh_3d & (~did_rep_3d) & ((t4_act_3d == _TV4.ACT_KEEP) | (t4_act_3d < 0))
            sk_v = self.tac.skill.view(B, G, N)
            tg_v = self.tac.tgt.view(B, G, N)
            sd_v = self.tac.side.view(B, G, N)
            bn_v = self.tac.born.view(B, G, N)
            sk_v[:] = torch.where(rest_sh_3d, sh_sk[:, None, :].to(sk_v.dtype), sk_v)
            tg_v[:] = torch.where(rest_sh_3d, sh_tgt[:, None, :].to(tg_v.dtype), tg_v)
            sd_v[:] = torch.where(rest_sh_3d, sh_sd[:, None, :].to(sd_v.dtype), sd_v)
            bn_v[:] = torch.where(rest_sh_3d, torch.full_like(bn_v, float(now)), bn_v)

        # 9b. Only V2 rechecks the strikers cap and flank lock on restoration.
        if cand_rm is not None:
            tg_still_vis = en_vis_r.gather(1, mel_tgt_saved.clamp(min=0))
            want_mel = cand_rm & (self.tac.tgt < 0) & tg_still_vis
            if self._is_tactic_v4:
                from net.tactic import net_v4 as _TV4
                t4_act_r = getattr(self.tac, "last_t4_action", torch.full_like(self.tac.tgt, -1))
                did_rep_r = getattr(self.tac, "did_reposition", torch.zeros_like(self.tac.mine))
                want_mel = want_mel & (~did_rep_r) & ((t4_act_r == _TV4.ACT_KEEP) | (t4_act_r < 0))
            rest_mel = want_mel
            mel_side_eff = mel_side_saved
            if self.is_v2 and N > 0:
                rest_mel, mel_side_eff, mel_ap_eff = _restore_melee(
                    self.tac, want_mel, mel_tgt_saved, mel_side_saved, mel_ap_saved, B, N,
                    int(OR.c_orders()["strikers"]),
                )
                self.tac.approach[:] = torch.where(rest_mel, mel_ap_eff, self.tac.approach)
            same_mel = cand_rm & (~rest_mel) & (self.tac.tgt == mel_tgt_saved)
            self.tac.skill[:] = torch.where(rest_mel, mel_sk_saved, self.tac.skill)
            self.tac.tgt[:] = torch.where(rest_mel, mel_tgt_saved, self.tac.tgt)
            self.tac.side[:] = torch.where(rest_mel, mel_side_eff, self.tac.side)
            self.tac.born[:] = torch.where(rest_mel | same_mel, torch.full_like(self.tac.born, float(now)), self.tac.born)

    def apply_blast_safety(self, out_orders, raw: torch.Tensor, card: torch.Tensor):
        """1s blast friendly-fire safety across ALL groups owning shooters (0 syncs when no blast units in batch)."""
        self._ensure_card_cache(card)
        if not self._has_blast_card:
            return out_orders
        own_all = (raw[..., TR.I["side"]].round().long() == self.own_side_val) & (raw[..., TR.I["alive"]] > 0)
        is_sh = own_all & SG.is_missile_infantry(card)
        return SG.apply_blast_stop(
            out_orders, raw, card, is_sh, own_all,
            tac=self.tac, has_blast=True, blast_r=self._blast_r_card,
        )


_SNAP_RING_CACHE: Dict[Tuple[str, float, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SNAP_RING_24 = tuple((math.sin(2.0 * math.pi * i / 24.0), math.cos(2.0 * math.pi * i / 24.0)) for i in range(24))


def _get_snap_ring(dev: torch.device, max_r: float, step_m: float):
    st = max(float(step_m), 2.0)
    n_rings = int(math.floor((float(max_r) + 1e-6) / st))
    if n_rings <= 0 or n_rings > 128 or float(max_r) > 500.0:
        return None
    key = (str(dev), float(n_rings), st)
    cached = _SNAP_RING_CACHE.get(key)
    if cached is not None:
        return cached
    dxs, dzs, r_ids, a_ids = [], [], [], []
    for ri in range(n_rings):
        rad = (ri + 1) * st
        for ai, (s, c) in enumerate(_SNAP_RING_24):
            dxs.append(rad * s)
            dzs.append(rad * c)
            r_ids.append(ri)
            a_ids.append(ai)
    cached = (
        torch.tensor(dxs, dtype=torch.float64, device=dev),
        torch.tensor(dzs, dtype=torch.float64, device=dev),
        torch.tensor(r_ids, dtype=torch.int64, device=dev),
        torch.tensor(a_ids, dtype=torch.int64, device=dev),
    )
    _SNAP_RING_CACHE[key] = cached
    return cached


def _round3_exact_int64(d: torch.Tensor) -> torch.Tensor:
    """Exact Python `round(float(d), 3) * 1000` for non-negative FP64 `d` via Veltkamp TwoProd by 2000."""
    q = torch.floor(d * 1000.0)
    odd = 2.0 * q + 1.0
    p_hi = d * 2000.0
    c = 134217729.0 * d
    d_hi = c - (c - d)
    d_lo = d - d_hi
    p_lo = (d_hi * 2000.0 - p_hi) + d_lo * 2000.0
    res = (p_hi - odd) + p_lo
    q_i = q.to(torch.int64)
    up = (res > 0.0) | ((res == 0.0) & ((q_i & 1) == 1))
    return q_i + up.to(torch.int64)


def _snap_passable_gpu(
    nv: Any,
    xs: torch.Tensor,
    zs: torch.Tensor,
    ux: torch.Tensor,
    uz: torch.Tensor,
    ar_x: torch.Tensor,
    ar_z: torch.Tensor,
    ar_b: torch.Tensor,
    ar_front: torch.Tensor,
    ar_depth: torch.Tensor,
    blk: torch.Tensor,
    *,
    r_m: float,
    margin: float,
    max_r: float,
    step_m: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Pure-GPU exact twin of `NavMap.nearest_passable` (zero GPU->CPU syncs!).
    Returns `(new_xs, new_zs)` matching `xs.shape`/`xs.dtype`, or `None` if fallback is required."""
    if not (hasattr(nv, "_b_arr") and hasattr(nv, "_b_dilated_torch")):
        return None
    x0, x1, z0, z1 = nv.bounds(margin)
    orig_shape = xs.shape
    xs_f = xs.reshape(-1)
    zs_f = zs.reshape(-1)
    blk_f = blk.reshape(-1)
    if nv._b_arr is None:
        cx = torch.round(xs_f.to(torch.float64).clamp(x0, x1) * 10.0) / 10.0
        cz = torch.round(zs_f.to(torch.float64).clamp(z0, z1) * 10.0) / 10.0
        return (
            torch.where(blk_f, cx.to(xs.dtype), xs_f).reshape(orig_shape),
            torch.where(blk_f, cz.to(zs.dtype), zs_f).reshape(orig_shape),
        )
    dev = xs.device
    ring = _get_snap_ring(dev, max_r, step_m)
    if ring is None:
        return None
    dx_off, dz_off, r_idx, _a_idx = ring
    dk = str(dev)
    r_cells = int(math.ceil(float(r_m) / nv._bst))
    dil = nv._b_dilated_torch.get((dk, r_cells))
    if dil is None:
        b_t = nv._b_arr_torch.get(dk)
        if b_t is None:
            b_t = torch.from_numpy(nv._b_arr).to(device=dev)
            nv._b_arr_torch[dk] = b_t
        if r_cells > 0:
            dil = (torch.nn.functional.max_pool2d((b_t > 0).float()[None, None], kernel_size=2 * r_cells + 1, stride=1, padding=r_cells)[0, 0] > 0.5)
        else:
            dil = b_t > 0
        nv._b_dilated_torch[(dk, r_cells)] = dil

    bx0_f32 = float(nv._bx0)
    bz0_f32 = float(nv._bz0)
    bst_f32 = float(nv._bst)
    bw, bh = int(nv._bw), int(nv._bh)
    bw_m1, bh_m1 = bw - 1, bh - 1
    deg2rad = math.pi / 180.0

    xs_d = xs_f.to(torch.float64)
    zs_d = zs_f.to(torch.float64)
    ux_d = ux.reshape(-1).to(torch.float64)
    uz_d = uz.reshape(-1).to(torch.float64)
    ax_d = ar_x.reshape(-1).to(torch.float64)
    az_d = ar_z.reshape(-1).to(torch.float64)
    ab_d = ar_b.reshape(-1).to(torch.float64) * deg2rad
    hf_d = 0.5 * ar_front.reshape(-1).to(torch.float64)
    hd_d = 0.5 * ar_depth.reshape(-1).to(torch.float64)

    total = xs_f.numel()
    chunk = 2048
    out_x = xs_f.clone()
    out_z = zs_f.clone()
    r_row = r_idx[None, :]
    dx_row = dx_off[None, :]
    dz_row = dz_off[None, :]
    cand_idx_row = torch.arange(dx_off.numel(), device=dev, dtype=torch.int64)[None, :]
    big_i64 = 1 << 62

    for s in range(0, total, chunk):
        e = min(s + chunk, total)
        m = e - s
        xf = xs_d[s:e, None]
        zf = zs_d[s:e, None]
        cx = torch.round((xf + dx_row) * 10.0) / 10.0
        cz = torch.round((zf + dz_row) * 10.0) / 10.0
        oob = (cx < x0) | (cx > x1) | (cz < z0) | (cz > z1)
        ix = torch.floor((cx.to(torch.float32) - bx0_f32) / bst_f32).to(torch.long)
        iz = torch.floor((cz.to(torch.float32) - bz0_f32) / bst_f32).to(torch.long)
        in_g = (ix >= 0) & (ix < bw) & (iz >= 0) & (iz < bh)
        passable = (~oob) & in_g & (~dil[iz.clamp(0, bh_m1), ix.clamp(0, bw_m1)])

        # Exact Python round(d, 3) * 1000 in int64: zero boundary drift, zero 21-bit overflow.
        dg = _round3_exact_int64(torch.hypot(cx - xf, cz - zf))
        dr = _round3_exact_int64(torch.hypot(cx - ux_d[s:e, None], cz - uz_d[s:e, None]))

        use_area = (torch.hypot(xs_d[s:e] - ax_d[s:e], zs_d[s:e] - az_d[s:e]) <= 2.0)[:, None]
        ca = torch.cos(ab_d[s:e])[:, None]
        sa = torch.sin(ab_d[s:e])[:, None]
        dx_a = cx - ax_d[s:e, None]
        dz_a = cz - az_d[s:e, None]
        s_l = dx_a * ca - dz_a * sa
        f_l = dx_a * sa + dz_a * ca
        in_ar = use_area & (s_l.abs() <= hf_d[s:e, None]) & (f_l.abs() <= hd_d[s:e, None])

        # Exact 2-pass lexicographic selection matching NavMap.nearest_passable (no bit-packing):
        # 1) prefer in_ar if any passable candidate satisfies it, else all passable;
        # 2) if (~use_area) or using in_ar, restrict to earliest ring containing a candidate;
        # 3) min exact round(d_orig, 3), then min exact round(d_ref, 3), then lowest unique (ring, angle) index.
        has_in_ar = (passable & in_ar).any(dim=1, keepdim=True)
        cand = torch.where(has_in_ar, passable & in_ar, passable)
        use_ring_pri = has_in_ar | (~use_area)
        min_ring = r_row.masked_fill(~cand, big_i64).amin(dim=1, keepdim=True)
        cand = torch.where(use_ring_pri, cand & (r_row == min_ring), cand)
        min_dg = dg.masked_fill(~cand, big_i64).amin(dim=1, keepdim=True)
        cand = cand & (dg == min_dg)
        min_dr = dr.masked_fill(~cand, big_i64).amin(dim=1, keepdim=True)
        cand = cand & (dr == min_dr)
        best_c = cand_idx_row.masked_fill(~cand, big_i64).argmin(dim=1)
        has_pt = passable.any(dim=1)
        row_ar = torch.arange(m, device=dev)
        fix = blk_f[s:e] & has_pt
        out_x[s:e] = torch.where(fix, cx[row_ar, best_c].to(xs.dtype), xs_f[s:e])
        out_z[s:e] = torch.where(fix, cz[row_ar, best_c].to(zs.dtype), zs_f[s:e])

    return out_x.reshape(orig_shape), out_z.reshape(orig_shape)


_SNAP_NAV_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _snap_nav_plan(nav_list: Sequence[Any], B: int, dev: torch.device):
    """Weakref-verified cache of `(same_nv, nv0, [(nv, rt), ...])` for `snap_passable_orders`."""
    import weakref
    n_lim = min(B, len(nav_list))
    key_ids = tuple(
        id(nav_list[b]) if (nav_list[b] is not None and getattr(nav_list[b], "has_terrain", False)) else 0
        for b in range(n_lim)
    )
    if not any(key_ids):
        return None
    ckey = (B, key_ids, str(dev))
    ent = _SNAP_NAV_CACHE.get(ckey)
    if ent is not None:
        same_nv, nv0_ref, groups_ref = ent
        ok = True
        if nv0_ref is not None and nv0_ref() is not None:
            nv0_obj = nv0_ref()
            for b in range(n_lim):
                if key_ids[b] != 0 and nav_list[b] is not nv0_obj:
                    ok = False
                    break
        elif nv0_ref is not None:
            ok = False
        if ok:
            groups = []
            for nvr, b0, rt in groups_ref:
                nv_obj = nvr()
                if nv_obj is None or nav_list[b0] is not nv_obj:
                    ok = False
                    break
                groups.append((nv_obj, rt))
            if ok:
                return same_nv, (nv0_ref() if nv0_ref is not None else None), groups

    by_nv: Dict[int, Tuple[Any, List[int]]] = {}
    for b in range(n_lim):
        nv = nav_list[b]
        if nv is None or not getattr(nv, "has_terrain", False):
            continue
        by_nv.setdefault(id(nv), (nv, []))[1].append(b)
    if not by_nv:
        return None
    same_nv = (len(by_nv) == 1) and (n_lim == B) and all(kid != 0 for kid in key_ids)
    nv0_obj = next(iter(by_nv.values()))[0] if same_nv else None
    groups = []
    groups_ref = []
    cache_ok = True
    try:
        nv0_ref = weakref.ref(nv0_obj) if nv0_obj is not None else None
        for nv_obj, rows in by_nv.values():
            rt = torch.tensor(rows, dtype=torch.long, device=dev)
            groups.append((nv_obj, rt))
            groups_ref.append((weakref.ref(nv_obj), rows[0], rt))
    except TypeError:
        cache_ok = False
        groups = [(nv_obj, torch.tensor(rows, dtype=torch.long, device=dev)) for nv_obj, rows in by_nv.values()]
    if cache_ok:
        if len(_SNAP_NAV_CACHE) >= 32:
            _SNAP_NAV_CACHE.pop(next(iter(_SNAP_NAV_CACHE)))
        _SNAP_NAV_CACHE[ckey] = (same_nv, nv0_ref, groups_ref)
    return same_nv, nv0_obj, groups


def snap_passable_orders(
    intended,
    raw_u: torch.Tensor,
    live_u: torch.Tensor,
    ar: Dict[str, torch.Tensor],
    nav_list: Optional[Sequence[Any]],
    *,
    r_m: float = 6.0,
    margin: float = 16.0,
    max_r: float = 64.0,
    step_m: float = 4.0,
    cache: Optional[Dict[str, Any]] = None,
):
    """Shared 1:1 sim == WH3 map-physics projection of blocked MOVE/WITHDRAW destinations onto the nearest
    quantized (0.1m) passable point BEFORE `note_sent` and `reissue.Gate`.

    Fast-path: single host `blk.any()` check skips projecting when all MOVE/WITHDRAW points are passable;
    otherwise runs vectorized ring projection only on blocked units (`blk.nonzero()`), with exact fallback to
    `nv.nearest_passable` if needed.
    """
    if nav_list is None:
        return intended
    from sim import orders as _O
    from net.unit import view as _V

    B, N = intended.kind.shape
    xs = intended.x
    zs = intended.z
    plan = _snap_nav_plan(nav_list, B, xs.device)
    if plan is None:
        return intended
    same_nv, nv0, nv_groups = plan

    mv_mask = live_u & ((intended.kind == _O.MOVE) | (intended.kind == _O.WITHDRAW))
    n_lim = min(B, len(nav_list))
    nav_sig = None
    if cache is not None:
        import weakref
        cur_active = [
            nav_list[b] if (nav_list[b] is not None and getattr(nav_list[b], "has_terrain", False)) else None
            for b in range(n_lim)
        ]
        try:
            cur_refs = tuple(weakref.ref(nv) if nv is not None else None for nv in cur_active)
            nav_sig = (cur_refs, float(r_m), float(margin))
        except TypeError:
            nav_sig = None
        if nav_sig is not None:
            prev_sig = cache.get("sig")
            if (
                prev_sig is not None
                and prev_sig[1:] == nav_sig[1:]
                and len(prev_sig[0]) == len(cur_active)
                and all((r() is obj) if r is not None else (obj is None) for r, obj in zip(prev_sig[0], cur_active))
            ):
                prev_ok = cache.get("ok_mask")
                prev_x = cache.get("x")
                prev_z = cache.get("z")
                if prev_ok is not None and prev_ok.shape == mv_mask.shape and prev_ok.device == mv_mask.device:
                    same_ok = prev_ok & mv_mask & (xs == prev_x) & (zs == prev_z)
                    if not bool((mv_mask & ~same_ok).any()):
                        return intended

    xs_q = torch.round(xs.to(torch.float64) * 10.0) / 10.0
    zs_q = torch.round(zs.to(torch.float64) * 10.0) / 10.0

    if same_nv:
        blk = mv_mask & (
            nv0.is_blocked_pt_torch(xs, zs, r_m=r_m, margin=margin)
            | nv0.is_blocked_pt_torch(xs_q, zs_q, r_m=r_m, margin=margin)
        )
    else:
        blk = torch.zeros_like(mv_mask)
        for nv, rt in nv_groups:
            blk[rt] = mv_mask[rt] & (
                nv.is_blocked_pt_torch(xs[rt], zs[rt], r_m=r_m, margin=margin)
                | nv.is_blocked_pt_torch(xs_q[rt], zs_q[rt], r_m=r_m, margin=margin)
            )

    if cache is not None:
        if nav_sig is not None:
            cache["sig"] = nav_sig
            cache["ok_mask"] = mv_mask & ~blk
            cache["x"] = xs.detach().clone()
            cache["z"] = zs.detach().clone()
        else:
            cache.clear()

    # One cheap sync skips projecting 1.47M FP64 candidates when no MOVE/WITHDRAW target is blocked.
    if not bool(blk.any()):
        return intended

    bi, ui = blk.nonzero(as_tuple=True)
    ones_blk = torch.ones(bi.shape, dtype=torch.bool, device=xs.device)
    if same_nv:
        proj = _snap_passable_gpu(
            nv0, xs[bi, ui], zs[bi, ui],
            raw_u[bi, ui, _V.I["x"]], raw_u[bi, ui, _V.I["z"]],
            ar["x"][bi, ui], ar["z"][bi, ui], ar["b"][bi, ui],
            ar["front"][bi, ui], ar["depth"][bi, ui], ones_blk,
            r_m=r_m, margin=margin, max_r=max_r, step_m=step_m,
        )
        if proj is not None:
            xs_out, zs_out = xs.clone(), zs.clone()
            xs_out[bi, ui] = proj[0]
            zs_out[bi, ui] = proj[1]
            return _O.Orders(
                intended.kind, xs_out, zs_out, intended.target, intended.run,
                intended.ability, intended.cast_target, intended.face, intended.width,
                hold_fire=intended.hold_fire,
            )
    elif xs.device.type == "cuda":
        xs_out, zs_out = xs.clone(), zs.clone()
        all_ok = True
        by_nv = {}
        for idx_k, b_v in enumerate(bi.tolist()):
            nv = nav_list[b_v]
            if nv is not None and getattr(nv, "has_terrain", False):
                by_nv.setdefault(id(nv), (nv, []))[1].append(idx_k)
        for nv, idxs in by_nv.values():
            idx_t = torch.tensor(idxs, dtype=torch.long, device=xs.device)
            gb, gu = bi[idx_t], ui[idx_t]
            proj = _snap_passable_gpu(
                nv, xs[gb, gu], zs[gb, gu],
                raw_u[gb, gu, _V.I["x"]], raw_u[gb, gu, _V.I["z"]],
                ar["x"][gb, gu], ar["z"][gb, gu], ar["b"][gb, gu],
                ar["front"][gb, gu], ar["depth"][gb, gu], ones_blk[:gb.shape[0]],
                r_m=r_m, margin=margin, max_r=max_r, step_m=step_m,
            )
            if proj is None:
                all_ok = False
                break
            xs_out[gb, gu] = proj[0]
            zs_out[gb, gu] = proj[1]
        if all_ok:
            return _O.Orders(
                intended.kind, xs_out, zs_out, intended.target, intended.run,
                intended.ability, intended.cast_target, intended.face, intended.width,
                hold_fire=intended.hold_fire,
            )

    # Exact fallback for non-standard NavMap or out-of-range search radius.
    data = torch.stack((bi, ui, xs[bi, ui], zs[bi, ui], raw_u[bi, ui, _V.I["x"]],
                        raw_u[bi, ui, _V.I["z"]], *(ar[k][bi, ui] for k in ("x", "z", "b", "front", "depth"))), 1)
    fixes = []
    for b, i, tx, tz, ux, uz, ax, az, angle, front, depth in data.tolist():
        b, i = int(b), int(i)
        nv = nav_list[b]
        area_fn = None
        if math.hypot(tx - ax, tz - az) <= 2.0:
            ab = math.radians(angle)
            hf = 0.5 * front
            hd = 0.5 * depth
            ca, sa = math.cos(ab), math.sin(ab)

            def _in_ar(px: float, pz: float, _ax=ax, _az=az, _ca=ca, _sa=sa, _hf=hf, _hd=hd) -> bool:
                dx, dz = px - _ax, pz - _az
                s_l = dx * _ca - dz * _sa
                f_l = dx * _sa + dz * _ca
                return (abs(s_l) <= _hf) and (abs(f_l) <= _hd)

            area_fn = _in_ar
        pt = nv.nearest_passable(
            tx, tz, r_m=r_m, max_r=max_r, step_m=step_m, margin=margin,
            toward_xy=(ux, uz), area_check=area_fn, quantize_decimals=1,
        )
        if pt is not None:
            fixes.append((b, i, float(pt[0]), float(pt[1])))

    if not fixes:
        return intended
    xs_out, zs_out = xs.clone(), zs.clone()
    row, slot, x, z = xs.new_tensor(fixes).unbind(1)
    idx = row.long(), slot.long()
    xs_out[idx], zs_out[idx] = x, z
    return _O.Orders(
        intended.kind, xs_out, zs_out, intended.target, intended.run,
        intended.ability, intended.cast_target, intended.face, intended.width,
        hold_fire=intended.hold_fire,
    )
