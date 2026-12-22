"""Stage 2 Tactical Policy (`TacticNet4`: ActionHead -> PointerV4 -> SideHeadV2 / PosHeadV2).

Pure RelEntityBackboneV2 consumer:
  - 0 `card8`, 0 `UnitAnalysis`, 0 `CardSqueeze`, 0 `near_phys` CNN, 0 6-MLP patch stack.
  - `PosHeadV2`: 5 anchor points (`KEEP`, `RETREAT_SAFE` fan, `FLANK_LEFT (-45,0)`, `FLANK_RIGHT (+45,0)`,
    `ADVANCE_SHIELD (0,+60)`), active even when `open_targets == 0`, strict `is_ranged_g` gating on flanks,
    six-channel candidate geometry over ALL visible enemies, `bias=False` on final scorer,
    and masks `RETREAT_SAFE` to False if ALL fan rays are blocked by `passable.npz` / bounds.
  - `ActionHead`: `{KEEP, HOLD, ATTACK, REPOSITION}` with `masked_max_open(pair_hidden)` + `has_open`.
  - `PointerV4`: `Linear(pair_hidden)` softmax over open legal targets, NO competing `null_score`,
    strict `given` clamping after invalid-index registration.
  - `SideHeadV2`: symmetric `{FRONT, LEFT, RIGHT}` with 0-init bias and `P_passable` mask from `NavMap`.
  - PPO `exec_override_mask` (`actor_valid_mask`) support to exclude executor-overridden choices from actor loss.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import vision_v2 as V2
from net.common.intent import D_INTENT
from net.operative import net as ONN
from net.tactic import decide as DC
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.unit import scripts as SC
from net.unit import zmap as Z
from sim import terrain

NEG = -1e9

ACT_NAMES: Tuple[str, ...] = ("KEEP", "HOLD", "ATTACK", "REPOSITION")
ACT_KEEP, ACT_HOLD, ACT_ATTACK, ACT_REPOSITION = range(len(ACT_NAMES))

POS_NAMES: Tuple[str, ...] = ("KEEP", "RETREAT_SAFE", "FLANK_LEFT", "FLANK_RIGHT", "ADVANCE_SHIELD")
POS_KEEP, POS_RETREAT_SAFE, POS_FLANK_LEFT, POS_FLANK_RIGHT, POS_ADVANCE_SHIELD = range(len(POS_NAMES))

PF_DELTA_OPEN = 0
PF_DELTA_TERR = 1
PF_DELTA_H = 2
PF_FOREST_SHARE = 3
PF_PASS_CLEAR = 4
PF_TAKEN_CONFLICT = 5
PF_NEAREST_GAP = 6
PF_SECOND_GAP = 7
PF_ALLY_BETWEEN = 8
PF_MOVE_TIME = 9

POS_STATIC_SHIFTS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),    # KEEP
    (0.0, -50.0),  # RETREAT_SAFE (overridden by 7-ray threat fan)
    (-45.0, 0.0),  # FLANK_LEFT (strictly lateral, no +10m forward collision with taken 65m)
    (45.0, 0.0),   # FLANK_RIGHT
    (0.0, 60.0),   # ADVANCE_SHIELD
)
RETREAT_FAN_ANGLES_DEG: Tuple[float, ...] = (180.0, 150.0, -150.0, 120.0, -120.0, 90.0, -90.0)
POS_CAND_FEAT_DIM = 10
SIDE_GEOM_DIM = 8


def _cand_flank_points(
    raw: torch.Tensor,
    cand_slot: torch.Tensor,
    side_sign: float,
    own_depth_half: float | torch.Tensor = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(px, pz, ok)` at candidate target flank matching `SC.flank_point` (`side_sign`: `-1.0` LEFT, `+1.0` RIGHT)."""
    I = TR.I
    sl_k = cand_slot.clamp(min=0)
    valid = (cand_slot >= 0) & (raw[..., I["alive"]].gather(1, sl_k) > 0)
    kx = raw[..., I["x"]].float().gather(1, sl_k)
    kz = raw[..., I["z"]].float().gather(1, sl_k)
    kb = raw[..., I["b"]].float().gather(1, sl_k)
    kfr = raw[..., I["front"]].float().clamp(min=1.0).gather(1, sl_k)
    off_m = float(SC.side_cfg()["off_m"])
    th = kb * (math.pi / 180.0)
    ct, st_sin = torch.cos(th), torch.sin(th)
    if torch.is_tensor(own_depth_half):
        # [B, G, 1] broadcast against [B, 1, K]
        half = kfr[:, None, :] * 0.5 + off_m + own_depth_half[:, :, None]
        px = kx[:, None, :] + side_sign * half * ct[:, None, :]
        pz = kz[:, None, :] - side_sign * half * st_sin[:, None, :]
        return px, pz, valid[:, None, :].expand_as(px)
    half = kfr * 0.5 + off_m + float(own_depth_half)
    px = kx + side_sign * half * ct
    pz = kz - side_sign * half * st_sin
    return px, pz, valid


def compute_side_passable(
    raw: torch.Tensor,
    cand_slot: torch.Tensor,
    nav_list: Optional[Sequence[Any]] = None,
    bounds: Optional[float] = None,
    *,
    r_m: float = 6.0,
    margin: float = 16.0,
    own_depth_half: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute `[B, K, 2]` (or `[B, G, K, 2]` when `own_depth_half` `[B, G]` is passed) flank point passability."""
    B, K = cand_slot.shape
    dev = raw.device
    has_g = torch.is_tensor(own_depth_half) and own_depth_half.ndim == 2
    G = int(own_depth_half.shape[1]) if has_g else 0
    out_shape = (B, G, K, 2) if has_g else (B, K, 2)
    p_pass = torch.ones(out_shape, dtype=torch.bool, device=dev)
    if K == 0 or (has_g and G == 0):
        return p_pass
    if not has_g:
        own_depth_half = raw.new_full((B, 1), 3., dtype=torch.float32)
    I = TR.I
    sl_k = cand_slot.clamp(min=0)
    valid = (cand_slot >= 0) & (raw[..., I["alive"]].gather(1, sl_k) > 0)
    kx = raw[..., I["x"]].float().gather(1, sl_k)
    kz = raw[..., I["z"]].float().gather(1, sl_k)
    kb = raw[..., I["b"]].float().gather(1, sl_k)
    kfr = raw[..., I["front"]].float().clamp(min=1.0).gather(1, sl_k)
    off_m = float(SC.side_cfg()["off_m"])
    th = kb * (math.pi / 180.0)
    ct, st_sin = torch.cos(th), torch.sin(th)
    half = kfr[:, None, :] * 0.5 + off_m + own_depth_half[:, :, None]
    signed = torch.stack((-half, half), dim=-1)
    px = kx[:, None, :, None] + signed * ct[:, None, :, None]
    pz = kz[:, None, :, None] - signed * st_sin[:, None, :, None]
    xs, zs = terrain.to_map(TR.ground_of(raw), px, pz)
    ok = valid[:, None, :, None].expand_as(xs).clone()
    if bounds is not None:
        if torch.is_tensor(bounds):
            lim = (bounds.to(dev).float() - 12.).clamp(min=40.)
            lim = lim.reshape(B, 1, 1, 1) if lim.numel() == B else lim.flatten()[0]
        else:
            lim = max(40., float(bounds) - 12.)
        ok &= (xs.abs() <= lim) & (zs.abs() <= lim)
    for nv, rows in V2.nav_row_groups(nav_list, B, dev):
        if getattr(nv, "has_terrain", False):
            ok[rows] &= ~nv.blocked_mask_torch(xs[rows], zs[rows], r_m=r_m, margin=margin)
    return ok if has_g else ok[:, 0]


def select_pair_edges(edges, bi, g_slot, cand_slot):
    """Gather [R,G,K,D] directly, without expanding the [B,N,N,D] source by parcel."""
    return edges[bi[:, None, None], g_slot.clamp(min=0)[:, :, None], cand_slot.clamp(min=0)[:, None, :]]


def compute_side_geom(
    raw: torch.Tensor,
    g_slot: torch.Tensor,
    cand_slot: torch.Tensor,
) -> torch.Tensor:
    """Compute SE(2)-invariant `[B, G, K, 8]` side-approach geometric features."""
    B, G = g_slot.shape
    K = cand_slot.shape[1]
    dev = raw.device
    if K == 0 or G == 0:
        return torch.zeros((B, G, K, SIDE_GEOM_DIM), dtype=torch.float32, device=dev)
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b = raw[..., I["b"]].float()
    fr = raw[..., I["front"]].float().clamp(min=1.0)
    dp = raw[..., I["depth"]].float().clamp(min=1.0)

    sl_g = g_slot.clamp(min=0)
    sl_k = cand_slot.clamp(min=0)
    gx, gz, gdp = x.gather(1, sl_g), z.gather(1, sl_g), dp.gather(1, sl_g)
    kx, kz, kb = x.gather(1, sl_k), z.gather(1, sl_k), b.gather(1, sl_k)
    kfr, kdp = fr.gather(1, sl_k), dp.gather(1, sl_k)

    br = kb * (math.pi / 180.0)
    fx, fz = torch.sin(br), torch.cos(br)
    rx, rz = fz, -fx
    dx = gx[:, :, None] - kx[:, None, :]
    dz = gz[:, :, None] - kz[:, None, :]
    lat_off = (dx * rx[:, None, :] + dz * rz[:, None, :]) / (kfr[:, None, :] * 0.5 + 1.0)
    fwd_off = (dx * fx[:, None, :] + dz * fz[:, None, :]) / (kdp[:, None, :] * 0.5 + 1.0)
    dist_n = torch.sqrt(dx * dx + dz * dz + 1e-6) / 100.0

    # Extra detour estimate to LEFT/RIGHT flank points P_L / P_R normalized by 100m
    px_l, pz_l, ok_l = _cand_flank_points(raw, cand_slot, -1.0, gdp * 0.5)
    px_r, pz_r, ok_r = _cand_flank_points(raw, cand_slot, 1.0, gdp * 0.5)
    d_l = torch.sqrt((gx[:, :, None] - px_l) ** 2 + (gz[:, :, None] - pz_l) ** 2 + 1e-6)
    d_r = torch.sqrt((gx[:, :, None] - px_r) ** 2 + (gz[:, :, None] - pz_r) ** 2 + 1e-6)
    d_direct = torch.sqrt(dx * dx + dz * dz + 1e-6)
    extra_l = ((d_l - d_direct) / 100.0).clamp(-1.0, 3.0) * ok_l.float()
    extra_r = ((d_r - d_direct) / 100.0).clamp(-1.0, 3.0) * ok_r.float()

    # Enemy melee engagement flag & enemy front width norm
    k_melee = (raw[..., I["m"]].float().gather(1, sl_k) > 0.5).float()[:, None, :].expand(B, G, K)
    return torch.stack(
        [
            lat_off.clamp(-4.0, 4.0),
            fwd_off.clamp(-4.0, 4.0),
            dist_n.clamp(0.0, 4.0),
            extra_l,
            extra_r,
            (extra_l - extra_r).clamp(-2.0, 2.0),
            k_melee,
            (kfr[:, None, :].expand(B, G, K) / 50.0).clamp(0.0, 2.0),
        ],
        dim=-1,
    )


def _blocked_path(nav, x, z, mid_x, mid_z):
    # Endpoints and midpoints use the same clearance and margin.
    return nav.blocked_mask_torch(
        torch.stack((x, mid_x), -1), torch.stack((z, mid_z), -1), r_m=6.0, margin=28.0,
    ).any(dim=-1)


_POS_CONSTS: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _pos_consts(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = _POS_CONSTS.get(dev)
    if t is None:
        with torch.inference_mode(False):
            shifts = torch.tensor(POS_STATIC_SHIFTS, dtype=torch.float32, device=dev)
            fan_angles = torch.tensor(RETREAT_FAN_ANGLES_DEG, dtype=torch.float32, device=dev)
            tie_pref = torch.linspace(0.5, 0.0, fan_angles.shape[0], device=dev)[None, None, :]
        t = (shifts, fan_angles, tie_pref)
        _POS_CONSTS[dev] = t
    return t


def compute_pos_candidates_and_features(
    raw: torch.Tensor,
    card75: torch.Tensor,
    side: torch.Tensor,
    g_slot: torch.Tensor,
    heading: torch.Tensor,
    *,
    bounds: Optional[float] = None,
    nav_list: Optional[Sequence[Any]] = None,
    unit_height: Optional[torch.Tensor] = None,
    veg_m: Optional[torch.Tensor] = None,
    can_move: Optional[torch.Tensor] = None,
    already_adv_b: Optional[torch.Tensor] = None,
    g_striking: Optional[torch.Tensor] = None,
    fast_gate: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute 5 candidate anchor coords `[B, G, 5, 2]`, `pos_legal [B, G, 5]`, and 10 physical features `[B, G, 5, 10]`.

    Recomputes unified `observable_fire_geometry` at ALL 5 anchor candidates across ALL visible enemies.
    If ALL rays of the `RETREAT_SAFE` fan are blocked by `passable.npz` / bounds, masks `POS_RETREAT_SAFE = False`.
    """
    I = TR.I
    B, N = raw.shape[:2]
    G = g_slot.shape[1]
    dev = raw.device
    sl_c = g_slot.clamp(min=0)
    on_g = g_slot >= 0

    ux = raw[..., I["x"]].float().gather(1, sl_c)
    uz = raw[..., I["z"]].float().gather(1, sl_c)
    ugh = raw[..., I["gh"]].float().gather(1, sl_c)
    uruns = raw[..., I["run"]].float().gather(1, sl_c).clamp(min=1.0)

    own, en, _ = V2.observable_masks(raw, side)
    stand_n = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    en_stand = en & stand_n
    own_mel = own & stand_n & ~(card75[..., SG.CAST_MISSILE_COL] > 0.5) & ~(card75[..., SG.LORD_COL] > 0.5)

    is_ranged_g = (card75[..., SG.CAST_MISSILE_COL].float().gather(1, sl_c) > 0.5) & on_g
    is_lord_g = (card75[..., SG.LORD_COL].float().gather(1, sl_c) > 0.5) & on_g
    is_art_g = (card75[..., SG.WARMACHINE_COL].float().gather(1, sl_c) > 0.5) & on_g
    is_shield_inf_g = (~is_ranged_g) & (~is_lord_g) & (~is_art_g) & (card75[..., SG.SHIELD_COL].float().gather(1, sl_c) >= 0.30)
    ammo_ok = raw[..., I["ammo"]].float().gather(1, sl_c) > 0.0

    shifts, fan_angles, tie_pref = _pos_consts(dev)  # [5, 2], [F], [1, 1, F]
    hd_bg = heading[:, None].expand(B, G) if heading.ndim == 1 else heading
    h_exp = hd_bg[:, :, None].expand(B, G, 5)
    tx, tz = Z.world(
        shifts[None, None, :, 0].expand(B, G, 5),
        shifts[None, None, :, 1].expand(B, G, 5),
        ux[:, :, None].expand(B, G, 5),
        uz[:, :, None].expand(B, G, 5),
        h_exp,
    )

    mv_ok = on_g if can_move is None else (on_g & can_move)
    if fast_gate:
        elig_rng = mv_ok & is_ranged_g & ammo_ok
        adv_base = mv_ok & is_shield_inf_g
        if g_striking is not None:
            adv_base = adv_base & ~g_striking
        if already_adv_b is not None:
            adv_base = adv_base & ~already_adv_b[:, None]
        elig_shd = adv_base

        cand_feats = torch.zeros((B, G, 5, POS_CAND_FEAT_DIM), dtype=torch.float32, device=dev)
        open_cnt_out = torch.zeros((B, G, 5), dtype=torch.float32, device=dev)
        retreat_fan_ok = torch.zeros((B, G), dtype=torch.bool, device=dev)
        in_bounds = torch.ones((B, G, 5), dtype=torch.bool, device=dev)

        x_n = raw[..., I["x"]].float()
        z_n = raw[..., I["z"]].float()
        g_map = TR.ground_of(raw)
        lim_t = None
        if bounds is not None:
            if torch.is_tensor(bounds):
                lim_t = (bounds.to(dev).float() - 28.0).clamp(min=50.0)
                lim_t = lim_t.view(B, 1, 1) if lim_t.numel() == B else lim_t.reshape(-1)[0].view(1, 1, 1)
            else:
                lim_t = max(50.0, float(bounds) - 28.0)

        def _lim_for(b_rows):
            if lim_t is None:
                return None
            if torch.is_tensor(lim_t) and lim_t.shape[0] == B and B != b_rows.shape[0]:
                return lim_t[b_rows]
            return lim_t

        def _eval_subset(mask_bg: torch.Tensor, cand_idx: Tuple[int, ...], run_fan: bool = False):
            b_rows = mask_bg.any(dim=1).nonzero(as_tuple=False).view(-1)
            if b_rows.numel() == 0:
                return
            mask_br = mask_bg[b_rows]
            g_cols = mask_br.any(dim=0).nonzero(as_tuple=False).view(-1)
            B_s = int(b_rows.shape[0])
            G_s = int(g_cols.shape[0])
            mask_s = mask_br[:, g_cols]
            raw_s = raw[b_rows]
            c75_s = card75[b_rows]
            side_s = side[b_rows]
            en_st_s = en_stand[b_rows]
            own_s = own[b_rows]
            own_mel_s = own_mel[b_rows]
            x_ns = x_n[b_rows]
            z_ns = z_n[b_rows]
            ux_s = ux[b_rows][:, g_cols]
            uz_s = uz[b_rows][:, g_cols]
            ugh_s = ugh[b_rows][:, g_cols]
            uruns_s = uruns[b_rows][:, g_cols]
            hd_s = hd_bg[b_rows][:, g_cols]
            g_slot_s = torch.where(mask_s, g_slot[b_rows][:, g_cols], torch.full((B_s, G_s), -1, dtype=g_slot.dtype, device=dev))
            uh_s = None if unit_height is None else unit_height[b_rows]
            vg_s = None if veg_m is None else veg_m[b_rows]
            nav_s = None if nav_list is None else [
                nav_list[int(bi_v)] if int(bi_v) < len(nav_list) else None
                for bi_v in b_rows.tolist()
            ]
            g_map_s = TR.ground_of(raw_s)
            lim_s = _lim_for(b_rows)
            nav_groups_s = list(V2.nav_row_groups(nav_s, B_s, dev))

            c_idx_t = torch.tensor(cand_idx, dtype=torch.long, device=dev)
            C_s = len(cand_idx)
            tx_s = tx[b_rows][:, g_cols][:, :, c_idx_t].clone()
            tz_s = tz[b_rows][:, g_cols][:, :, c_idx_t].clone()
            h_s = h_exp[b_rows][:, g_cols][:, :, c_idx_t]

            if run_fan:
                F_cnt = fan_angles.shape[0]
                hr = (hd_s[:, :, None] + fan_angles[None, None, :]) * (math.pi / 180.0)
                fx_pts = ux_s[:, :, None] + 50.0 * torch.sin(hr)
                fz_pts = uz_s[:, :, None] + 50.0 * torch.cos(hr)
                d_fan_en = torch.sqrt(
                    (fx_pts[..., None] - x_ns[:, None, None, :]) ** 2
                    + (fz_pts[..., None] - z_ns[:, None, None, :]) ** 2
                    + 1e-6
                )
                d_fan_en = torch.where(en_st_s[:, None, None, :], d_fan_en, torch.full_like(d_fan_en, 1e6))
                min_fan_gap = d_fan_en.amin(dim=-1)
                d_cur_en = torch.sqrt((ux_s[..., None] - x_ns[:, None, :]) ** 2 + (uz_s[..., None] - z_ns[:, None, :]) ** 2 + 1e-6)
                d_cur_en = torch.where(en_st_s[:, None, :], d_cur_en, torch.full_like(d_cur_en, 1e6))
                cur_min_en = d_cur_en.amin(dim=-1)
                sx_r = fx_pts - ux_s[:, :, None]
                sz_r = fz_pts - uz_s[:, :, None]
                L2_r = (sx_r * sx_r + sz_r * sz_r).clamp(min=1e-6)
                ex_u = x_ns[:, None, None, :] - ux_s[:, :, None, None]
                ez_u = z_ns[:, None, None, :] - uz_s[:, :, None, None]
                t_proj = ((ex_u * sx_r[..., None] + ez_u * sz_r[..., None]) / L2_r[..., None]).clamp(0.0, 1.0)
                seg_x = ux_s[:, :, None, None] + t_proj * sx_r[..., None]
                seg_z = uz_s[:, :, None, None] + t_proj * sz_r[..., None]
                d_seg_en = torch.sqrt((seg_x - x_ns[:, None, None, :]) ** 2 + (seg_z - z_ns[:, None, None, :]) ** 2 + 1e-6)
                d_seg_en = torch.where(en_st_s[:, None, None, :], d_seg_en, torch.full_like(d_seg_en, 1e6))
                min_seg_gap = d_seg_en.amin(dim=-1)
                fan_ok = torch.ones((B_s, G_s, F_cnt), dtype=torch.bool, device=dev)
                no_cross_en = min_seg_gap >= torch.minimum(cur_min_en[:, :, None] - 1.0, torch.full_like(min_seg_gap, 18.0))
                not_worse = (cur_min_en[:, :, None] >= 100.0) | (min_fan_gap >= cur_min_en[:, :, None] - 0.5)
                fan_ok = fan_ok & no_cross_en & not_worse
                fx_map, fz_map = terrain.to_map(g_map_s, fx_pts, fz_pts)
                if lim_s is not None:
                    fan_ok = fan_ok & (fx_map.abs() <= lim_s) & (fz_map.abs() <= lim_s)
                if nav_groups_s:
                    ux_map, uz_map = terrain.to_map(g_map_s, ux_s[:, :, None], uz_s[:, :, None])
                    fx_mid = 0.5 * (ux_map + fx_map)
                    fz_mid = 0.5 * (uz_map + fz_map)
                for nv, rows in nav_groups_s:
                    if getattr(nv, "has_terrain", False):
                        fan_ok[rows] &= ~_blocked_path(nv, fx_map[rows], fz_map[rows], fx_mid[rows], fz_mid[rows])
                rf_s = fan_ok.any(dim=-1)
                fan_score = torch.where(fan_ok, torch.minimum(min_fan_gap, min_seg_gap + 10.0) + tie_pref, min_fan_gap - 1e4)
                best_fan_idx = fan_score.argmax(dim=-1)
                tx_r_sel = fx_pts.gather(2, best_fan_idx[..., None])[..., 0]
                tz_r_sel = fz_pts.gather(2, best_fan_idx[..., None])[..., 0]
                ret_pos = cand_idx.index(POS_RETREAT_SAFE)
                tx_s[:, :, ret_pos] = tx_r_sel
                tz_s[:, :, ret_pos] = tz_r_sel
                br_g, gc_g = mask_s.nonzero(as_tuple=True)
                b_orig_rf, g_orig_rf = b_rows[br_g], g_cols[gc_g]
                retreat_fan_ok[b_orig_rf, g_orig_rf] = rf_s[br_g, gc_g]
                tx[b_orig_rf, g_orig_rf, POS_RETREAT_SAFE] = tx_r_sel[br_g, gc_g]
                tz[b_orig_rf, g_orig_rf, POS_RETREAT_SAFE] = tz_r_sel[br_g, gc_g]

            ib_s = torch.ones((B_s, G_s, C_s), dtype=torch.bool, device=dev)
            tx_map_s, tz_map_s = terrain.to_map(g_map_s, tx_s, tz_s)
            if lim_s is not None:
                ib_s[:, :, 1:] = (tx_map_s[:, :, 1:].abs() <= lim_s) & (tz_map_s[:, :, 1:].abs() <= lim_s)
            pass_clear_s = torch.ones((B_s, G_s, C_s), dtype=torch.float32, device=dev)
            cand_gh_s = ugh_s[:, :, None].expand(B_s, G_s, C_s).clone()
            forest_s = torch.zeros((B_s, G_s, C_s), dtype=torch.float32, device=dev)
            if nav_s is not None:
                for nv, rows in nav_groups_s:
                    xs, zs = tx_map_s[rows], tz_map_s[rows]
                    if getattr(nv, "has_terrain", False):
                        xm = 0.5 * (xs[..., :1] + xs[..., 1:])
                        zm = 0.5 * (zs[..., :1] + zs[..., 1:])
                        clear = ~_blocked_path(nv, xs[..., 1:], zs[..., 1:], xm, zm)
                        ib_s[rows, :, 1:] &= clear
                        pass_clear_s[rows, :, 1:] = clear.float()
                    if getattr(nv, "_h_arr", None) is not None:
                        cand_gh_s[rows] = nv.height_at_torch(xs, zs)
                    if hasattr(nv, "ground_class_torch"):
                        forest_s[rows] = (nv.ground_class_torch(xs, zs) == 1).float()
            else:
                if bool((g_map_s["terr"][:, 0] >= 0).any()):
                    import sim.ground as _GRD
                    if bool(terrain._MAPS):
                        cand_gh_s = terrain.height(g_map_s, tx_s.reshape(B_s, -1), tz_s.reshape(B_s, -1)).view(B_s, G_s, C_s)
                    if _GRD.on(g_map_s):
                        gc = _GRD.classes(g_map_s, tx_s.reshape(B_s, -1), tz_s.reshape(B_s, -1)).view(B_s, G_s, C_s)
                        forest_s = (gc == 1).float()

            e_cand, _ = V2.observable_fire_geometry(
                raw_s, c75_s, side_s, unit_h=uh_s, veg_m=vg_s, candidate_fast=True,
                candidates={"g_slot": g_slot_s, "x": tx_s, "z": tz_s, "b": h_s, "gh": cand_gh_s},
                nav_list=nav_s,
            )
            rng, min_rng, arc, terr_clr, fr_clr, blast = e_cand.unbind(-1)
            is_open_en = en_st_s[:, None, None, :] & (rng >= 0.0) & (min_rng >= 0.0) & (arc >= 0.0) & (terr_clr > 0.5) & (fr_clr > 0.5) & (blast < 0.5)
            oc_s = is_open_en.float().sum(dim=-1)
            n_en = en_st_s.float().sum(dim=-1).clamp(min=1.0)[:, None, None]
            delta_open = (oc_s - oc_s[:, :, 0:1]) / n_en
            terr_mean = (terr_clr * en_st_s[:, None, None, :].float()).sum(dim=-1) / n_en
            delta_terr = terr_mean - terr_mean[:, :, 0:1]
            delta_h = ((cand_gh_s - cand_gh_s[:, :, 0:1]) / 20.0).clamp(-2.0, 2.0)

            d2_cand = (tx_s[..., None] - x_ns[:, None, None, :]) ** 2 + (tz_s[..., None] - z_ns[:, None, None, :]) ** 2
            other_own = own_s[:, None, :] & (torch.arange(N, device=dev) != g_slot_s[..., None]) & mask_s[..., None]
            taken_conflict = ((d2_cand <= 18.0 ** 2) & other_own[:, :, None, :]).any(dim=-1).float()
            d_cand_en = torch.where(en_st_s[:, None, None, :], torch.sqrt(d2_cand + 1e-6), torch.full_like(d2_cand, 1e6))
            top2_gaps, _ = torch.topk(d_cand_en, k=min(2, N), dim=-1, largest=False)
            nearest_gap = (top2_gaps[..., 0] / 100.0).clamp(0.0, 2.0)
            second_gap = (top2_gaps[..., 1] / 100.0).clamp(0.0, 2.0) if N >= 2 else nearest_gap
            has_vis_en = en_st_s.any(dim=-1)
            near_en_idx = d_cand_en.argmin(dim=-1)
            ex_near = x_ns[:, None, None, :].expand(B_s, G_s, C_s, N).gather(-1, near_en_idx[..., None])[..., 0]
            ez_near = z_ns[:, None, None, :].expand(B_s, G_s, C_s, N).gather(-1, near_en_idx[..., None])[..., 0]
            vx_ce = ex_near - tx_s
            vz_ce = ez_near - tz_s
            L_ce = torch.sqrt(vx_ce * vx_ce + vz_ce * vz_ce + 1e-6)
            ux_ce, uz_ce = vx_ce / L_ce, vz_ce / L_ce
            dx_ca = x_ns[:, None, None, :] - tx_s[..., None]
            dz_ca = z_ns[:, None, None, :] - tz_s[..., None]
            along_ca = dx_ca * ux_ce[..., None] + dz_ca * uz_ce[..., None]
            lat_ca = (dx_ca * (-uz_ce[..., None]) + dz_ca * ux_ce[..., None]).abs()
            hw_mel = (raw_s[..., I["front"]].float().clamp(min=4.0) * 0.5)[:, None, None, :]
            ally_between = (
                own_mel_s[:, None, None, :]
                & (along_ca > 3.0)
                & (along_ca < (L_ce[..., None] - 3.0))
                & (lat_ca <= hw_mel)
            ).any(dim=-1).float().masked_fill(~has_vis_en[:, None, None], 0.0)
            move_dist = torch.sqrt((tx_s - ux_s[:, :, None]) ** 2 + (tz_s - uz_s[:, :, None]) ** 2)
            move_time = (move_dist / uruns_s[:, :, None] / 15.0).clamp(0.0, 2.0)
            cf_s = torch.stack(
                [delta_open, delta_terr, delta_h, forest_s, pass_clear_s, taken_conflict, nearest_gap, second_gap, ally_between, move_time],
                dim=-1,
            )
            br_i, gc_i = mask_s.nonzero(as_tuple=True)
            b_orig, g_orig = b_rows[br_i], g_cols[gc_i]
            for pos_k, ci in enumerate(cand_idx):
                cand_feats[b_orig, g_orig, ci] = cf_s[br_i, gc_i, pos_k]
                open_cnt_out[b_orig, g_orig, ci] = oc_s[br_i, gc_i, pos_k]
                in_bounds[b_orig, g_orig, ci] = ib_s[br_i, gc_i, pos_k]

        _eval_subset(elig_rng, (0, 1, 2, 3), run_fan=True)
        _eval_subset(elig_shd, (0, 4), run_fan=False)

        pos_legal = torch.zeros((B, G, 5), dtype=torch.bool, device=dev)
        pos_legal[:, :, POS_KEEP] = True
        pos_legal[:, :, POS_RETREAT_SAFE] = elig_rng & retreat_fan_ok & in_bounds[:, :, POS_RETREAT_SAFE]
        pos_legal[:, :, POS_FLANK_LEFT] = elig_rng & in_bounds[:, :, POS_FLANK_LEFT]
        pos_legal[:, :, POS_FLANK_RIGHT] = elig_rng & in_bounds[:, :, POS_FLANK_RIGHT]
        pos_legal[:, :, POS_ADVANCE_SHIELD] = elig_shd & in_bounds[:, :, POS_ADVANCE_SHIELD]
        return {
            "cand_xy": torch.stack([tx, tz], dim=-1),
            "cand_feats": cand_feats,
            "pos_legal": pos_legal,
            "open_cnt": open_cnt_out,
            "retreat_fan_ok": retreat_fan_ok,
        }

    # RETREAT_SAFE (anchor 1): 7-ray threat fan up to 50m across ALL visible enemies
    F_cnt = fan_angles.shape[0]
    hr = (hd_bg[:, :, None] + fan_angles[None, None, :]) * (math.pi / 180.0)
    fx_pts = ux[:, :, None] + 50.0 * torch.sin(hr)
    fz_pts = uz[:, :, None] + 50.0 * torch.cos(hr)

    x_n = raw[..., I["x"]].float()
    z_n = raw[..., I["z"]].float()
    d_fan_en = torch.sqrt(
        (fx_pts[..., None] - x_n[:, None, None, :]) ** 2
        + (fz_pts[..., None] - z_n[:, None, None, :]) ** 2
        + 1e-6
    )
    d_fan_en = torch.where(en_stand[:, None, None, :], d_fan_en, torch.full_like(d_fan_en, 1e6))
    min_fan_gap = d_fan_en.amin(dim=-1)  # [B, G, F]

    # Closest distance along segment (ux, uz) -> (fx_pts, fz_pts) to any standing enemy + current safety baseline
    d_cur_en = torch.sqrt((ux[..., None] - x_n[:, None, :]) ** 2 + (uz[..., None] - z_n[:, None, :]) ** 2 + 1e-6)
    d_cur_en = torch.where(en_stand[:, None, :], d_cur_en, torch.full_like(d_cur_en, 1e6))
    cur_min_en = d_cur_en.amin(dim=-1)  # [B, G]

    sx_r = fx_pts - ux[:, :, None]  # [B, G, F]
    sz_r = fz_pts - uz[:, :, None]
    L2_r = (sx_r * sx_r + sz_r * sz_r).clamp(min=1e-6)
    ex_u = x_n[:, None, None, :] - ux[:, :, None, None]
    ez_u = z_n[:, None, None, :] - uz[:, :, None, None]
    t_proj = ((ex_u * sx_r[..., None] + ez_u * sz_r[..., None]) / L2_r[..., None]).clamp(0.0, 1.0)
    seg_x = ux[:, :, None, None] + t_proj * sx_r[..., None]
    seg_z = uz[:, :, None, None] + t_proj * sz_r[..., None]
    d_seg_en = torch.sqrt((seg_x - x_n[:, None, None, :]) ** 2 + (seg_z - z_n[:, None, None, :]) ** 2 + 1e-6)
    d_seg_en = torch.where(en_stand[:, None, None, :], d_seg_en, torch.full_like(d_seg_en, 1e6))
    min_seg_gap = d_seg_en.amin(dim=-1)  # [B, G, F]

    fan_ok = torch.ones((B, G, F_cnt), dtype=torch.bool, device=dev)
    # Never retreat through an enemy OR into a less safe spot when currently threatened
    no_cross_en = min_seg_gap >= torch.minimum(cur_min_en[:, :, None] - 1.0, torch.full_like(min_seg_gap, 18.0))
    not_worse = (cur_min_en[:, :, None] >= 100.0) | (min_fan_gap >= cur_min_en[:, :, None] - 0.5)
    fan_ok = fan_ok & no_cross_en & not_worse
    # Keep actions and relative geometry in battle coordinates. Only map queries use place.
    g_map = TR.ground_of(raw)
    fx_map, fz_map = terrain.to_map(g_map, fx_pts, fz_pts)
    if bounds is not None:
        if torch.is_tensor(bounds):
            lim_t = (bounds.to(dev).float() - 28.0).clamp(min=50.0)
            lim_t = lim_t.view(B, 1, 1) if lim_t.numel() == B else lim_t.reshape(-1)[0].view(1, 1, 1)
        else:
            lim_t = max(50.0, float(bounds) - 28.0)
        fan_ok = fan_ok & (fx_map.abs() <= lim_t) & (fz_map.abs() <= lim_t)
    nav_groups = list(V2.nav_row_groups(nav_list, B, dev))
    if nav_groups:
        ux_map, uz_map = terrain.to_map(g_map, ux[:, :, None], uz[:, :, None])
        fx_mid = 0.5 * (ux_map + fx_map)
        fz_mid = 0.5 * (uz_map + fz_map)
    for nv, rows in nav_groups:
        if getattr(nv, "has_terrain", False):
            fan_ok[rows] &= ~_blocked_path(nv, fx_map[rows], fz_map[rows], fx_mid[rows], fz_mid[rows])

    retreat_fan_ok = fan_ok.any(dim=-1)  # False when ALL fan rays blocked or unsafe!
    fan_score = torch.where(fan_ok, torch.minimum(min_fan_gap, min_seg_gap + 10.0) + tie_pref, min_fan_gap - 1e4)
    best_fan_idx = fan_score.argmax(dim=-1)
    tx[:, :, POS_RETREAT_SAFE] = fx_pts.gather(2, best_fan_idx[..., None])[..., 0]
    tz[:, :, POS_RETREAT_SAFE] = fz_pts.gather(2, best_fan_idx[..., None])[..., 0]

    # Bounds & passability for anchors 1..4
    in_bounds = torch.ones((B, G, 5), dtype=torch.bool, device=dev)
    tx_map, tz_map = terrain.to_map(g_map, tx, tz)
    if bounds is not None:
        in_bounds[:, :, 1:] = (tx_map[:, :, 1:].abs() <= lim_t) & (tz_map[:, :, 1:].abs() <= lim_t)

    pass_clear = torch.ones((B, G, 5), dtype=torch.float32, device=dev)
    cand_gh = ugh[:, :, None].expand(B, G, 5).clone()
    forest_share = torch.zeros((B, G, 5), dtype=torch.float32, device=dev)
    if nav_list is not None:
        for nv, rows in nav_groups:
            xs, zs = tx_map[rows], tz_map[rows]
            if getattr(nv, "has_terrain", False):
                xm = 0.5 * (xs[..., :1] + xs[..., 1:])
                zm = 0.5 * (zs[..., :1] + zs[..., 1:])
                clear = ~_blocked_path(nv, xs[..., 1:], zs[..., 1:], xm, zm)
                in_bounds[rows, :, 1:] &= clear
                pass_clear[rows, :, 1:] = clear.float()
            if getattr(nv, "_h_arr", None) is not None:
                cand_gh[rows] = nv.height_at_torch(xs, zs)
            if hasattr(nv, "ground_class_torch"):
                forest_share[rows] = (nv.ground_class_torch(xs, zs) == 1).float()
    else:
        if bool((g_map["terr"][:, 0] >= 0).any()):
            import sim.ground as _GRD
            if bool(terrain._MAPS):
                cand_gh = terrain.height(g_map, tx.reshape(B, -1), tz.reshape(B, -1)).view(B, G, 5)
            if _GRD.on(g_map):
                gc = _GRD.classes(g_map, tx.reshape(B, -1), tz.reshape(B, -1)).view(B, G, 5)
                forest_share = (gc == 1).float()

    # Recompute unified observable_fire_geometry at ALL 5 candidate positions over ALL visible enemies
    e_cand, _ = V2.observable_fire_geometry(
        raw,
        card75,
        side,
        unit_h=unit_height,
        candidate_fast=True,
        candidates={"g_slot": g_slot, "x": tx, "z": tz, "b": h_exp, "gh": cand_gh},
        nav_list=nav_list,
    )  # [B, G, 5, N, 6]
    rng, min_rng, arc, terr_clr, fr_clr, blast = e_cand.unbind(-1)
    in_range = rng >= 0.0
    min_rng_ok = min_rng >= 0.0
    arc_ok = arc >= 0.0
    blast_ok = blast < 0.5
    is_open_en = en_stand[:, None, None, :] & in_range & min_rng_ok & arc_ok & (terr_clr > 0.5) & (fr_clr > 0.5) & blast_ok
    open_cnt = is_open_en.float().sum(dim=-1)
    n_en = en_stand.float().sum(dim=-1).clamp(min=1.0)[:, None, None]
    delta_open = (open_cnt - open_cnt[:, :, 0:1]) / n_en
    terr_mean = (terr_clr * en_stand[:, None, None, :].float()).sum(dim=-1) / n_en
    delta_terr = terr_mean - terr_mean[:, :, 0:1]
    delta_h = ((cand_gh - cand_gh[:, :, 0:1]) / 20.0).clamp(-2.0, 2.0)

    d2_cand = (
        (tx[..., None] - x_n[:, None, None, :]) ** 2
        + (tz[..., None] - z_n[:, None, None, :]) ** 2
    )
    # Occupancy uses all live allies in this battle, excluding the candidate's source slot.
    other_own = own[:, None, :] & (torch.arange(N, device=dev) != g_slot[..., None]) & on_g[..., None]
    taken_conflict = ((d2_cand <= 18.0 ** 2) & other_own[:, :, None, :]).any(dim=-1).float()

    d_cand_en = torch.sqrt(d2_cand + 1e-6)
    d_cand_en = torch.where(en_stand[:, None, None, :], d_cand_en, torch.full_like(d_cand_en, 1e6))
    top2_gaps, _ = torch.topk(d_cand_en, k=min(2, N), dim=-1, largest=False)
    nearest_gap = (top2_gaps[..., 0] / 100.0).clamp(0.0, 2.0)
    second_gap = (top2_gaps[..., 1] / 100.0).clamp(0.0, 2.0) if N >= 2 else nearest_gap

    # Own melee screen between candidate point and nearest visible enemy
    has_vis_en = en_stand.any(dim=-1)
    near_en_idx = d_cand_en.argmin(dim=-1)
    ex_near = x_n[:, None, None, :].expand(B, G, 5, N).gather(-1, near_en_idx[..., None])[..., 0]
    ez_near = z_n[:, None, None, :].expand(B, G, 5, N).gather(-1, near_en_idx[..., None])[..., 0]
    vx_ce = ex_near - tx
    vz_ce = ez_near - tz
    L_ce = torch.sqrt(vx_ce * vx_ce + vz_ce * vz_ce + 1e-6)
    ux_ce = vx_ce / L_ce
    uz_ce = vz_ce / L_ce
    dx_ca = x_n[:, None, None, :] - tx[..., None]
    dz_ca = z_n[:, None, None, :] - tz[..., None]
    along_ca = dx_ca * ux_ce[..., None] + dz_ca * uz_ce[..., None]
    lat_ca = (dx_ca * (-uz_ce[..., None]) + dz_ca * ux_ce[..., None]).abs()
    hw_mel = (raw[..., I["front"]].float().clamp(min=4.0) * 0.5)[:, None, None, :]
    ally_between = (
        own_mel[:, None, None, :]
        & (along_ca > 3.0)
        & (along_ca < (L_ce[..., None] - 3.0))
        & (lat_ca <= hw_mel)
    ).any(dim=-1).float()
    ally_between = ally_between.masked_fill(~has_vis_en[:, None, None], 0.0)

    move_dist = torch.sqrt((tx - ux[:, :, None]) ** 2 + (tz - uz[:, :, None]) ** 2)
    move_time = (move_dist / uruns[:, :, None] / 15.0).clamp(0.0, 2.0)

    cand_feats = torch.stack(
        [
            delta_open,
            delta_terr,
            delta_h,
            forest_share,
            pass_clear,
            taken_conflict,
            nearest_gap,
            second_gap,
            ally_between,
            move_time,
        ],
        dim=-1,
    )
    assert cand_feats.shape[-1] == POS_CAND_FEAT_DIM

    # Strict Wave 1 legality mask
    mv_ok = on_g if can_move is None else (on_g & can_move)
    pos_legal = torch.zeros((B, G, 5), dtype=torch.bool, device=dev)
    pos_legal[:, :, POS_KEEP] = True
    pos_legal[:, :, POS_RETREAT_SAFE] = mv_ok & is_ranged_g & ammo_ok & retreat_fan_ok & in_bounds[:, :, POS_RETREAT_SAFE]
    pos_legal[:, :, POS_FLANK_LEFT] = mv_ok & is_ranged_g & ammo_ok & in_bounds[:, :, POS_FLANK_LEFT]
    pos_legal[:, :, POS_FLANK_RIGHT] = mv_ok & is_ranged_g & ammo_ok & in_bounds[:, :, POS_FLANK_RIGHT]
    adv_ok = mv_ok & is_shield_inf_g & in_bounds[:, :, POS_ADVANCE_SHIELD]
    if g_striking is not None:
        adv_ok = adv_ok & ~g_striking
    if already_adv_b is not None:
        adv_ok = adv_ok & ~already_adv_b[:, None]
    pos_legal[:, :, POS_ADVANCE_SHIELD] = adv_ok

    return {
        "cand_xy": torch.stack([tx, tz], dim=-1),
        "cand_feats": cand_feats,
        "pos_legal": pos_legal,
        "open_cnt": open_cnt,
        "retreat_fan_ok": retreat_fan_ok,
    }


class PosHeadV2(nn.Module):
    """Single shared MLP scorer over 5 candidate anchors (`10` physical feats + unit/group ctx). Zero CNN."""

    def __init__(self, d_model: int = 128, d_cand: int = POS_CAND_FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(int(d_cand) + 2 * int(d_model), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), 1, bias=False),  # zero shift-invariant bias!
        )
        with torch.no_grad():
            nn.init.normal_(self.scorer[-1].weight, mean=0.0, std=0.01)

    def forward(
        self,
        cand_feats: torch.Tensor,
        h_u: torch.Tensor,
        g_ctx: torch.Tensor,
        pos_legal: torch.Tensor,
    ) -> torch.Tensor:
        C_pts = cand_feats.shape[2]
        x = torch.cat(
            [
                cand_feats.float(),
                h_u[:, :, None, :].expand(-1, -1, C_pts, -1),
                g_ctx[:, :, None, :].expand(-1, -1, C_pts, -1),
            ],
            dim=-1,
        )
        lg = self.scorer(x).squeeze(-1)
        return lg.masked_fill(~pos_legal, NEG)


class SideHeadV2(nn.Module):
    """Symmetric 3-way `{FRONT, LEFT, RIGHT}` scorer with 0-init output bias and `P_passable` / `held` mask."""

    def __init__(
        self,
        d_model: int = 128,
        d_edge: int = V2.EDGE_V2_DIM,
        d_side_geom: int = SIDE_GEOM_DIM,
        d_held: int = 2,
        hidden: int = 64,
    ):
        super().__init__()
        self.d_held = int(d_held)
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_model) + int(d_edge) + int(d_side_geom) + self.d_held, int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), len(OR.APPROACHES)),
        )
        with torch.no_grad():
            self.net[-1].bias.zero_()

    def forward(
        self,
        h_i: torch.Tensor,
        h_k: torch.Tensor,
        e_ik: torch.Tensor,
        side_geom: torch.Tensor,
        side_legal: torch.Tensor,
        held_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.d_held > 0:
            hk = (
                torch.zeros((*side_geom.shape[:-1], self.d_held), dtype=side_geom.dtype, device=side_geom.device)
                if held_k is None
                else held_k.to(dtype=side_geom.dtype)
            )
            x = torch.cat([h_i, h_k, e_ik, side_geom, hk], dim=-1)
        else:
            x = torch.cat([h_i, h_k, e_ik, side_geom], dim=-1)
        lg = self.net(x)
        return lg.masked_fill(~side_legal, NEG)


def build_order_state(fx: OR.Fixed, now: float, in_transit: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return `[R, G, 4]` observable group order state: `[is_striking, has_prev_tgt, order_age_norm, in_transit]`."""
    R, G = fx.R, fx.G
    dev = fx.my.device
    has_cur = ((fx.order["skill"] == SC.ATTACK) & (fx.order["tgt"] >= 0)).float()
    ctx_pt = getattr(fx, "ctx_prev_tgt", None)
    ctx_pa = getattr(fx, "ctx_prev_age", None)
    has_prev = (ctx_pt >= 0).float() if ctx_pt is not None else torch.zeros((R, G), dtype=torch.float32, device=dev)
    cur_age = torch.where(
        fx.order["tgt"] >= 0,
        (float(now) - fx.order["born"].float()).clamp(0.0, 60.0),
        torch.zeros_like(fx.order["born"], dtype=torch.float32),
    )
    if ctx_pt is not None and ctx_pa is not None:
        eff_age = torch.where(ctx_pt >= 0, ctx_pa.float().clamp(0.0, 60.0), cur_age)
    else:
        eff_age = cur_age
    in_tr = torch.zeros((R, G), dtype=torch.float32, device=dev) if in_transit is None else in_transit.float()
    return torch.stack([has_cur, has_prev, eff_age / 30.0, in_tr], dim=-1)


def _walk_pair_with_prev(fx: OR.Fixed, g: int, count: torch.Tensor, eff_prev_row: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute full 7-dim `fx.pair(g, count)` while preserving calm-unlocked `ctx_prev_tgt` in `is_cur_tgt`."""
    pair_g = fx.pair(g, count)
    if eff_prev_row is not None and fx.K > 0:
        pr = eff_prev_row[:, g]
        mark = (fx.order["tgt"][:, g] < 0) & (pr >= 0) & (pr < fx.K)
        if bool(mark.any()):
            r_idx = torch.arange(fx.R, device=pair_g.device)[mark]
            pair_g = pair_g.clone()
            pair_g[r_idx, pr[mark], 6] = 1.0
    return pair_g


def _held_flanks(w: OR.Walk) -> torch.Tensor:
    """Return `[R, K, 2]` float flags `[left_held, right_held]` from sequential `OR.Walk`."""
    if w.fx.K == 0:
        return torch.zeros((w.fx.R, 0, 2), dtype=torch.float32, device=w.fx.s.device)
    return w.held[..., OR.LEFT:OR.RIGHT + 1].float()


class IntentAdapter(nn.Module):
    """Zero residual until the first optimizer update to W2."""
    def __init__(self, d_model):
        super().__init__()
        self.W1 = nn.Linear(D_INTENT, 32)
        self.W2 = nn.Linear(32, d_model)
        nn.init.zeros_(self.W2.weight)
        nn.init.zeros_(self.W2.bias)

    def forward(self, intent_vec):
        return self.W2(F.silu(self.W1(intent_vec)))


class TacticNet4(nn.Module):
    """Stage-2 Hierarchical Tactical Policy (`ActionHead -> PointerV4 -> SideHeadV2 / PosHeadV2`).

    0 `card8`, 0 legacy 6-MLP stack, 0 `near_phys` CNN. Lord participates natively as a normal node.
    """

    kind = "tactic_v4"

    def __init__(
        self,
        d_model: int = 128,
        d_edge: int = V2.EDGE_V2_DIM,
        d_pair: int = 64,
        d_walk: int = 7,
        d_order: int = 4,
        d_held: int = 2,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_edge = int(d_edge)
        self.d_pair = int(d_pair)
        self.d_walk = int(d_walk)
        self.d_order = int(d_order)
        self.d_held = int(d_held)
        self.contextual_open = True
        self.lord_rescue_open = True
        self.pos_reposition_open = True
        self.shooter_screen_open = True

        self.group_ctx = nn.Sequential(
            nn.Linear(self.d_model + len(DC.VERBS) + len(DC.PACES) + self.d_order, self.d_model),
            nn.GELU(),
        )
        self.pair_i = nn.Linear(self.d_model, self.d_pair)
        self.pair_j = nn.Linear(self.d_model, self.d_pair, bias=False)
        self.pair_e = nn.Linear(self.d_edge, self.d_pair, bias=False)
        self.pair_g = nn.Linear(self.d_model, self.d_pair, bias=False)
        self.pair_w = nn.Linear(self.d_walk, self.d_pair, bias=False)
        self.pair_l2 = nn.Sequential(nn.Linear(self.d_pair, self.d_pair), nn.GELU())

        self.action_head = nn.Sequential(
            nn.Linear(2 * self.d_model + self.d_pair + 1, 64),
            nn.GELU(),
            nn.Linear(64, len(ACT_NAMES)),
        )
        self.ptr_out = nn.Linear(self.d_pair, 1)  # NO null_score!
        with torch.no_grad():
            self.ptr_out.bias.zero_()
        self.side_head = SideHeadV2(
            d_model=self.d_model, d_edge=self.d_edge, d_side_geom=SIDE_GEOM_DIM, d_held=self.d_held, hidden=64,
        )
        self.pos_head = PosHeadV2(d_model=self.d_model, d_cand=POS_CAND_FEAT_DIM, hidden=64)

        # Do not advance the Stage 2 initialization/sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.intent_adapter = IntentAdapter(self.d_model)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Only a wholly absent adapter denotes a legacy checkpoint. A partial
        # adapter, or a missing original parameter, must still fail strict load.
        key = prefix + "intent_adapter."
        if not any(k.startswith(key) for k in state_dict):
            for name, value in self.intent_adapter.state_dict().items():
                state_dict[key + name] = torch.zeros_like(value) if name.startswith("W2.") else value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _run_slot(
        self,
        h_i_g: torch.Tensor,
        g_ctx_g: torch.Tensor,
        h_j: torch.Tensor,
        e_ij_g: torch.Tensor,
        pair_pre_base_g: torch.Tensor,
        walk_g: torch.Tensor,
        legal_g: torch.Tensor,
        active_g: torch.Tensor,
        melee_g: torch.Tensor,
        ranged_g: torch.Tensor,
        striking_protect_g: torch.Tensor,
        cand_feats_g: torch.Tensor,
        pos_legal_g: torch.Tensor,
        side_geom_g: Optional[torch.Tensor],
        p_passable_g: Optional[torch.Tensor],
        held_g: Optional[torch.Tensor],
        *,
        given_act_g: Optional[torch.Tensor],
        given_tgt_g: Optional[torch.Tensor],
        given_side_g: Optional[torch.Tensor],
        given_pos_g: Optional[torch.Tensor],
        greedy: bool,
        strict_given: bool,
        lazy_side_ctx: Optional[Dict[str, Any]] = None,
        slot_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        B = h_i_g.shape[0]
        K = h_j.shape[1]
        dev = h_i_g.device
        if K > 0:
            w_in = walk_g[..., :self.d_walk].float()
            pair_h_g = self.pair_l2(F.gelu(pair_pre_base_g + self.pair_w(w_in)))
            has_open_g = active_g & legal_g.any(dim=-1)
            open_ctx_g = pair_h_g.masked_fill(~legal_g[..., None], NEG).amax(dim=1) * has_open_g[..., None].float()
        else:
            pair_h_g = torch.zeros((B, 0, self.d_pair), dtype=h_i_g.dtype, device=dev)
            has_open_g = torch.zeros(B, dtype=torch.bool, device=dev)
            open_ctx_g = torch.zeros((B, self.d_pair), dtype=h_i_g.dtype, device=dev)

        act_in_g = torch.cat([h_i_g, g_ctx_g, open_ctx_g, has_open_g[..., None].float()], dim=-1)
        act_logits_raw = self.action_head(act_in_g)

        has_repos_g = active_g & pos_legal_g[..., 1:].any(dim=-1)
        act_legal_g = torch.stack(
            [
                active_g,
                active_g & ~melee_g & ~striking_protect_g,
                has_open_g & ~melee_g,
                has_repos_g & ~melee_g & ~striking_protect_g,
            ],
            dim=-1,
        )
        act_logits_g = act_logits_raw.masked_fill(~act_legal_g, NEG)
        act_choice_g = ONN._pick(act_logits_g, given_act_g, greedy, strict=strict_given)

        is_att_g = active_g & (act_choice_g == ACT_ATTACK) & has_open_g
        if K > 0:
            ptr_logits_g = self.ptr_out(pair_h_g).squeeze(-1).masked_fill(~legal_g, NEG)
            tgt_pick_g = ONN._pick(ptr_logits_g, given_tgt_g, greedy, strict=strict_given)
            tgt_choice_g = torch.where(is_att_g, tgt_pick_g, torch.full_like(tgt_pick_g, -1))
            tc = tgt_pick_g.clamp(0, K - 1)
            h_k = h_j.gather(1, tc[:, None, None].expand(-1, 1, self.d_model))[:, 0]
            e_ik = e_ij_g.gather(1, tc[:, None, None].expand(-1, 1, self.d_edge))[:, 0]
            if side_geom_g is None and p_passable_g is None and lazy_side_ctx is not None:
                sg_k = torch.zeros((B, SIDE_GEOM_DIM), dtype=h_i_g.dtype, device=dev)
                p_pass_k = torch.ones((B, 2), dtype=torch.bool, device=dev)
                need_side = is_att_g & ~ranged_g
                ri = need_side.nonzero(as_tuple=False).view(-1)
                if ri.numel() > 0:
                    raw_ri = lazy_side_ctx["raw"][ri]
                    g_sl_ri = lazy_side_ctx["g_slot"][ri, slot_idx:slot_idx + 1]
                    c_sl_ri = lazy_side_ctx["cand_slot"][ri].gather(1, tc[ri, None])
                    gd_ri = lazy_side_ctx["g_depth_half"][ri, slot_idx:slot_idx + 1]
                    nav_all = lazy_side_ctx["nav_list"]
                    nav_ri = None if nav_all is None else [
                        nav_all[int(bi_v)] if int(bi_v) < len(nav_all) else None
                        for bi_v in ri.tolist()
                    ]
                    b_all = lazy_side_ctx["bounds"]
                    b_ri = b_all[ri.to(b_all.device)] if (torch.is_tensor(b_all) and b_all.ndim == 1 and b_all.numel() == B) else b_all
                    sg_k[ri] = compute_side_geom(raw_ri, g_sl_ri, c_sl_ri)[:, 0, 0].to(sg_k.dtype)
                    p_pass_k[ri] = compute_side_passable(raw_ri, c_sl_ri, nav_list=nav_ri, bounds=b_ri, own_depth_half=gd_ri)[:, 0, 0]
            else:
                sg_k = (
                    torch.zeros((B, SIDE_GEOM_DIM), dtype=h_i_g.dtype, device=dev)
                    if side_geom_g is None
                    else side_geom_g.gather(1, tc[:, None, None].expand(-1, 1, side_geom_g.shape[-1]))[:, 0]
                )
                p_pass_k = (
                    torch.ones((B, 2), dtype=torch.bool, device=dev)
                    if p_passable_g is None
                    else p_passable_g.gather(1, tc[:, None, None].expand(-1, 1, 2))[:, 0]
                )
            held_k = (
                torch.zeros((B, 2), dtype=torch.float32, device=dev)
                if held_g is None
                else held_g.gather(1, tc[:, None, None].expand(-1, 1, 2))[:, 0]
            )
        else:
            ptr_logits_g = torch.full((B, 0), NEG, dtype=torch.float32, device=dev)
            tgt_pick_g = torch.full((B,), -1, dtype=torch.long, device=dev)
            tgt_choice_g = torch.full((B,), -1, dtype=torch.long, device=dev)
            h_k = torch.zeros((B, self.d_model), dtype=h_i_g.dtype, device=dev)
            e_ik = torch.zeros((B, self.d_edge), dtype=e_ij_g.dtype, device=dev)
            sg_k = torch.zeros((B, SIDE_GEOM_DIM), dtype=h_i_g.dtype, device=dev)
            p_pass_k = torch.ones((B, 2), dtype=torch.bool, device=dev)
            held_k = torch.zeros((B, 2), dtype=torch.float32, device=dev)

        flank_ok_g = ~ranged_g
        side_legal_g = torch.stack(
            [
                torch.ones(B, dtype=torch.bool, device=dev),
                flank_ok_g & p_pass_k[..., 0] & ~(held_k[..., 0] > 0.5),
                flank_ok_g & p_pass_k[..., 1] & ~(held_k[..., 1] > 0.5),
            ],
            dim=-1,
        )
        side_logits_g = self.side_head(h_i_g, h_k, e_ik, sg_k, side_legal_g, held_k=held_k)
        side_pick_g = ONN._pick(side_logits_g, given_side_g, greedy, strict=strict_given)
        side_choice_g = torch.where(is_att_g, side_pick_g, torch.zeros_like(side_pick_g))

        is_rep_g = active_g & (act_choice_g == ACT_REPOSITION) & has_repos_g
        pos_legal_rep_g = pos_legal_g.clone()
        pos_legal_rep_g[:, POS_KEEP] = False
        pos_logits_g = self.pos_head(
            cand_feats_g[:, None, :, :], h_i_g[:, None, :], g_ctx_g[:, None, :], pos_legal_rep_g[:, None, :],
        )[:, 0]
        pos_pick_g = ONN._pick(pos_logits_g, given_pos_g, greedy, strict=strict_given)
        pos_choice_g = torch.where(is_rep_g, pos_pick_g, torch.zeros_like(pos_pick_g))

        return {
            "act_logits": act_logits_g,
            "act_choice": act_choice_g,
            "has_open": has_open_g,
            "is_att": is_att_g,
            "ptr_logits": ptr_logits_g,
            "tgt_pick": tgt_pick_g,
            "tgt_choice": tgt_choice_g,
            "side_legal": side_legal_g,
            "side_logits": side_logits_g,
            "side_pick": side_pick_g,
            "side_choice": side_choice_g,
            "is_rep": is_rep_g,
            "pos_logits": pos_logits_g,
            "pos_pick": pos_pick_g,
            "pos_choice": pos_choice_g,
        }

    def forward(
        self,
        h_full: torch.Tensor,
        e_full: torch.Tensor,
        g_slot: torch.Tensor,
        cand_slot: torch.Tensor,
        legal: Optional[torch.Tensor],
        verb_pace: torch.Tensor,
        pos_data: Dict[str, torch.Tensor],
        *,
        intent_vec: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        edges_selected: bool = False,
        walk_state: Optional[torch.Tensor] = None,
        held_state: Optional[torch.Tensor] = None,
        order_state: Optional[torch.Tensor] = None,
        striking: Optional[torch.Tensor] = None,
        side_geom: Optional[torch.Tensor] = None,
        p_passable: Optional[torch.Tensor] = None,
        in_melee: Optional[torch.Tensor] = None,
        is_ranged_g: Optional[torch.Tensor] = None,
        g_able: Optional[torch.Tensor] = None,
        given: Optional[Dict[str, torch.Tensor]] = None,
        exec_override_mask: Optional[torch.Tensor] = None,
        fx: Optional[OR.Fixed] = None,
        now: float = 0.0,
        in_transit: Optional[torch.Tensor] = None,
        greedy: bool = False,
        strict_given: bool = False,
    ) -> Dict[str, Any]:
        B, G = g_slot.shape
        K = cand_slot.shape[1]
        dev = h_full.device
        active = (g_slot >= 0) if g_able is None else ((g_slot >= 0) & g_able.to(dev).bool())
        actor_valid_mask = active if exec_override_mask is None else (active & ~exec_override_mask.to(dev).bool())

        sl_g = g_slot.clamp(min=0)
        sl_c = cand_slot.clamp(min=0)

        h_i = h_full.gather(1, sl_g[..., None].expand(-1, -1, self.d_model)) * active[..., None].float()
        if intent_vec is not None:
            delta = self.intent_adapter(intent_vec)
            h_i = h_i + (delta[:, None] if delta.ndim == 2 else delta) * active[..., None]
        if K > 0:
            h_j = h_full.gather(1, sl_c[..., None].expand(-1, -1, self.d_model)) * (cand_slot >= 0)[..., None].float()
            e_ij = e_full if edges_selected else select_pair_edges(e_full, torch.arange(B, device=dev), g_slot, cand_slot)
        else:
            h_j = torch.zeros((B, 0, self.d_model), dtype=h_full.dtype, device=dev)
            e_ij = torch.zeros((B, G, 0, self.d_edge), dtype=e_full.dtype, device=dev)

        if self.d_order > 0:
            if order_state is not None:
                o_st = order_state[..., :self.d_order].float()
            elif fx is not None:
                o_st = build_order_state(fx, now, in_transit=in_transit)[..., :self.d_order]
            else:
                o_st = torch.zeros((B, G, self.d_order), dtype=verb_pace.dtype, device=dev)
            ctx_in = torch.cat([h_i, verb_pace.float(), o_st], dim=-1)
        else:
            o_st = torch.zeros((B, G, 0), dtype=verb_pace.dtype, device=dev)
            ctx_in = torch.cat([h_i, verb_pace.float()], dim=-1)
        g_ctx = self.group_ctx(ctx_in)

        if K > 0:
            pair_pre_base = (
                self.pair_i(h_i)[:, :, None, :]
                + self.pair_j(h_j)[:, None, :, :]
                + self.pair_e(e_ij)
                + self.pair_g(g_ctx)[:, :, None, :]
            )
        else:
            pair_pre_base = torch.zeros((B, G, 0, self.d_pair), dtype=h_full.dtype, device=dev)

        melee_g = torch.zeros((B, G), dtype=torch.bool, device=dev) if in_melee is None else in_melee.bool()
        ranged_g = torch.zeros((B, G), dtype=torch.bool, device=dev) if is_ranged_g is None else is_ranged_g.bool()
        if striking is not None:
            strk_g = striking.bool()
        elif fx is not None:
            strk_g = fx.striking.bool()
        else:
            strk_g = torch.zeros((B, G), dtype=torch.bool, device=dev)
        striking_protect = (~melee_g) & (~ranged_g) & strk_g
        pos_legal = pos_data["pos_legal"]

        given_act = None if given is None else given.get("action")
        given_tgt = None if given is None else given.get("target")
        given_side = None if given is None else given.get("side")
        given_pos = None if given is None else given.get("pos_action")

        if fx is not None:
            lctx = getattr(self, "_lazy_side_ctx", None)
            if return_aux and side_geom is None and p_passable is None and lctx is not None:
                side_geom = compute_side_geom(lctx["raw"], lctx["g_slot"], lctx["cand_slot"])
                p_passable = compute_side_passable(
                    lctx["raw"], lctx["cand_slot"], nav_list=lctx["nav_list"],
                    bounds=lctx["bounds"], own_depth_half=lctx["g_depth_half"],
                )
                lazy_side_ctx = None
            else:
                lazy_side_ctx = None if return_aux else lctx
            w = OR.Walk(fx)
            ctx_pt = getattr(fx, "ctx_prev_tgt", None)
            eff_prev_row = fx.row_of_slot(ctx_pt) if ctx_pt is not None else None
            pairs = fx.pairs(eff_prev_row) if K and not self.training and not torch.is_grad_enabled() else None
            leg_seq, walk_seq, held_seq = [], [], []
            act_lg_l, act_ch_l, ptr_lg_l, tgt_pk_l, tgt_ch_l = [], [], [], [], []
            sd_leg_l, sd_lg_l, sd_pk_l, sd_ch_l = [], [], [], []
            pos_lg_l, pos_pk_l, pos_ch_l = [], [], []
            is_att_l, is_rep_l, has_open_l = [], [], []
            for g in range(G):
                legal_g = (w.open(g) & active[:, g:g + 1]) if K > 0 else torch.zeros((B, 0), dtype=torch.bool, device=dev)
                if pairs is not None:
                    walk_g = pairs[:, g]
                    walk_g[..., 5] = w.count / 2
                else:
                    walk_g = (_walk_pair_with_prev(fx, g, w.count, eff_prev_row) if K
                              else torch.zeros((B, 0, 7), dtype=torch.float32, device=dev))
                held_g = _held_flanks(w)
                leg_seq.append(legal_g)
                walk_seq.append(walk_g)
                held_seq.append(held_g)
                sg_g = None if side_geom is None else side_geom[:, g]
                pp_g = None if p_passable is None else p_passable[:, g]
                sl_res = self._run_slot(
                    h_i[:, g], g_ctx[:, g], h_j,
                    e_ij[:, g] if K > 0 else e_ij.reshape(B, 0, self.d_edge),
                    pair_pre_base[:, g], walk_g, legal_g,
                    active[:, g], melee_g[:, g], ranged_g[:, g], striking_protect[:, g],
                    pos_data["cand_feats"][:, g], pos_legal[:, g], sg_g, pp_g, held_g,
                    given_act_g=None if given_act is None else given_act[:, g],
                    given_tgt_g=None if given_tgt is None else given_tgt[:, g],
                    given_side_g=None if given_side is None else given_side[:, g],
                    given_pos_g=None if given_pos is None else given_pos[:, g],
                    greedy=greedy, strict_given=strict_given,
                    lazy_side_ctx=lazy_side_ctx, slot_idx=g,
                )
                act_lg_l.append(sl_res["act_logits"])
                act_ch_l.append(sl_res["act_choice"])
                ptr_lg_l.append(sl_res["ptr_logits"])
                tgt_pk_l.append(sl_res["tgt_pick"])
                tgt_ch_l.append(sl_res["tgt_choice"])
                sd_leg_l.append(sl_res["side_legal"])
                sd_lg_l.append(sl_res["side_logits"])
                sd_pk_l.append(sl_res["side_pick"])
                sd_ch_l.append(sl_res["side_choice"])
                pos_lg_l.append(sl_res["pos_logits"])
                pos_pk_l.append(sl_res["pos_pick"])
                pos_ch_l.append(sl_res["pos_choice"])
                is_att_l.append(sl_res["is_att"])
                is_rep_l.append(sl_res["is_rep"])
                has_open_l.append(sl_res["has_open"])

                if K > 0:
                    act_g = sl_res["act_choice"]
                    rel_g = active[:, g] & ((act_g == ACT_HOLD) | (act_g == ACT_REPOSITION))
                    w.release(g, rel_g)
                    att_g = sl_res["is_att"] & (sl_res["tgt_choice"] >= 0)
                    tgt_c_g = sl_res["tgt_choice"].clamp(min=0)
                    # Preserve existing approach when re-selecting the already active target (1:1 with orders.masks:577-585)
                    same_atk_g = (fx.order["skill"][:, g] == SC.ATTACK) & (w.t_row[:, g] == tgt_c_g)
                    new_att_g = att_g & (~same_atk_g)
                    w.give(g, tgt_c_g, new_att_g, approach=sl_res["side_choice"])

            legal = torch.stack(leg_seq, dim=1)
            walk_used = torch.stack(walk_seq, dim=1)
            held_used = torch.stack(held_seq, dim=1)
            act_logits = torch.stack(act_lg_l, dim=1)
            act_choice = torch.stack(act_ch_l, dim=1)
            ptr_logits = torch.stack(ptr_lg_l, dim=1)
            tgt_pick = torch.stack(tgt_pk_l, dim=1)
            tgt_choice = torch.stack(tgt_ch_l, dim=1)
            side_legal = torch.stack(sd_leg_l, dim=1)
            side_logits = torch.stack(sd_lg_l, dim=1)
            side_pick = torch.stack(sd_pk_l, dim=1)
            side_choice = torch.stack(sd_ch_l, dim=1)
            pos_logits = torch.stack(pos_lg_l, dim=1)
            pos_pick = torch.stack(pos_pk_l, dim=1)
            pos_choice = torch.stack(pos_ch_l, dim=1)
            is_att = torch.stack(is_att_l, dim=1)
            is_rep = torch.stack(is_rep_l, dim=1)
            has_open = torch.stack(has_open_l, dim=1)
        else:
            if legal is None:
                legal = torch.zeros((B, G, K), dtype=torch.bool, device=dev)
            if K > 0:
                walk_used = (
                    torch.zeros((B, G, K, 7), dtype=h_full.dtype, device=dev)
                    if walk_state is None
                    else walk_state.float()
                )
                walk_h = self.pair_w(walk_used[..., :self.d_walk])
                pair_hidden = self.pair_l2(F.gelu(pair_pre_base + walk_h))
                has_open = active & legal.any(dim=-1)
                ph_masked = pair_hidden.masked_fill(~legal[..., None], NEG)
                open_ctx = ph_masked.amax(dim=2) * has_open[..., None].float()
            else:
                walk_used = torch.zeros((B, G, 0, 7), dtype=h_full.dtype, device=dev)
                pair_hidden = torch.zeros((B, G, 0, self.d_pair), dtype=h_full.dtype, device=dev)
                has_open = torch.zeros((B, G), dtype=torch.bool, device=dev)
                open_ctx = torch.zeros((B, G, self.d_pair), dtype=h_full.dtype, device=dev)

            act_in = torch.cat([h_i, g_ctx, open_ctx, has_open[..., None].float()], dim=-1)
            act_logits_raw = self.action_head(act_in)
            has_repos = active & pos_legal[..., 1:].any(dim=-1)
            act_legal = torch.stack(
                [
                    active,
                    active & ~melee_g & ~striking_protect,
                    has_open & ~melee_g,
                    has_repos & ~melee_g & ~striking_protect,
                ],
                dim=-1,
            )
            act_logits = act_logits_raw.masked_fill(~act_legal, NEG)
            act_choice = ONN._pick(act_logits, given_act, greedy, strict=strict_given)

            is_att = active & (act_choice == ACT_ATTACK) & has_open
            if K > 0:
                ptr_logits = self.ptr_out(pair_hidden).squeeze(-1).masked_fill(~legal, NEG)
                tgt_pick = ONN._pick(ptr_logits, given_tgt, greedy, strict=strict_given)
                tgt_choice = torch.where(is_att, tgt_pick, torch.full_like(tgt_pick, -1))
                tc = tgt_pick.clamp(0, K - 1)
                h_k = h_j.gather(1, tc[..., None].expand(-1, -1, self.d_model))
                e_ik = e_ij.gather(2, tc[:, :, None, None].expand(-1, -1, 1, self.d_edge))[:, :, 0]
                sg_k = (
                    torch.zeros((B, G, SIDE_GEOM_DIM), dtype=h_full.dtype, device=dev)
                    if side_geom is None
                    else side_geom.gather(2, tc[:, :, None, None].expand(-1, -1, 1, side_geom.shape[-1]))[:, :, 0]
                )
                p_pass_k = (
                    torch.ones((B, G, 2), dtype=torch.bool, device=dev)
                    if p_passable is None
                    else p_passable.gather(2, tc[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
                )
                held_used = (
                    torch.zeros((B, G, K, 2), dtype=torch.float32, device=dev)
                    if held_state is None
                    else held_state.float()
                )
                held_k = held_used.gather(2, tc[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
            else:
                ptr_logits = torch.full((B, G, 0), NEG, dtype=torch.float32, device=dev)
                tgt_pick = torch.full((B, G), -1, dtype=torch.long, device=dev)
                tgt_choice = torch.full((B, G), -1, dtype=torch.long, device=dev)
                h_k = torch.zeros((B, G, self.d_model), dtype=h_full.dtype, device=dev)
                e_ik = torch.zeros((B, G, self.d_edge), dtype=e_full.dtype, device=dev)
                sg_k = torch.zeros((B, G, SIDE_GEOM_DIM), dtype=h_full.dtype, device=dev)
                p_pass_k = torch.ones((B, G, 2), dtype=torch.bool, device=dev)
                held_used = torch.zeros((B, G, 0, 2), dtype=torch.float32, device=dev)
                held_k = torch.zeros((B, G, 2), dtype=torch.float32, device=dev)

            flank_ok = ~ranged_g
            side_legal = torch.stack(
                [
                    torch.ones((B, G), dtype=torch.bool, device=dev),
                    flank_ok & p_pass_k[..., 0] & ~(held_k[..., 0] > 0.5),
                    flank_ok & p_pass_k[..., 1] & ~(held_k[..., 1] > 0.5),
                ],
                dim=-1,
            )
            side_logits = self.side_head(h_i, h_k, e_ik, sg_k, side_legal, held_k=held_k)
            side_pick = ONN._pick(side_logits, given_side, greedy, strict=strict_given)
            side_choice = torch.where(is_att, side_pick, torch.zeros_like(side_pick))

            is_rep = active & (act_choice == ACT_REPOSITION) & has_repos
            pos_legal_rep = pos_legal.clone()
            pos_legal_rep[:, :, POS_KEEP] = False
            pos_logits = self.pos_head(pos_data["cand_feats"], h_i, g_ctx, pos_legal_rep)
            pos_pick = ONN._pick(pos_logits, given_pos, greedy, strict=strict_given)
            pos_choice = torch.where(is_rep, pos_pick, torch.zeros_like(pos_pick))

        lp = torch.zeros(B, dtype=torch.float32, device=dev)
        lp_group = torch.zeros((B, G), dtype=torch.float32, device=dev)
        masked_given = torch.zeros(B, dtype=torch.bool, device=dev)

        def _acc_lp_vec(lg_3d: torch.Tensor, ch_2d: torch.Tensor, use_2d: torch.Tensor, count_for_lp: torch.Tensor) -> None:
            nonlocal lp, lp_group, masked_given
            if not bool(use_2d.any()):
                return
            C_dim = lg_3d.shape[-1]
            in_rng = (ch_2d >= 0) & (ch_2d < C_dim)
            c_safe = ch_2d.clamp(0, C_dim - 1)
            log_p_all = F.log_softmax(lg_3d.float(), dim=-1)
            l_val = log_p_all.gather(-1, c_safe[..., None])[..., 0]
            c_lg = lg_3d.gather(-1, c_safe[..., None])[..., 0]
            ok = in_rng & torch.isfinite(c_lg) & (c_lg > NEG * 0.5) & torch.isfinite(l_val)
            masked_given = masked_given | (use_2d & ~ok).any(dim=1)
            eff = use_2d & count_for_lp
            step_lp = torch.where(eff, l_val, torch.zeros_like(l_val))
            lp_group = lp_group + step_lp
            lp = lp + step_lp.sum(dim=1)

        if return_aux or not greedy or self.training or torch.is_grad_enabled() or given is not None:
            _acc_lp_vec(act_logits, act_choice, active, actor_valid_mask)
            if K > 0:
                _acc_lp_vec(ptr_logits, tgt_pick, is_att, actor_valid_mask)
            _acc_lp_vec(side_logits, side_pick, is_att, actor_valid_mask)
            _acc_lp_vec(pos_logits, pos_pick, is_rep, actor_valid_mask)

        return {
            "act": {
                "action": act_choice,
                "target": tgt_choice,
                "side": side_choice,
                "pos_action": pos_choice,
            },
            "lp": lp,
            "tgt_pick": tgt_pick,
            "lp_group": lp_group,
            "actor_valid_mask": actor_valid_mask,
            "masked_given": masked_given,
            "action_logits": act_logits,
            "ptr_logits": ptr_logits,
            "side_logits": side_logits,
            "pos_logits": pos_logits,
            "side_legal": side_legal,
            "pos_legal": pos_legal,
            "legal": legal,
            "walk_state": walk_used,
            "held_state": held_used,
            "order_state": o_st,
            "striking": strk_g,
        }

    def act(
        self,
        v: OR.View,
        greedy: bool = True,
        given: Optional[Dict[str, torch.Tensor]] = None,
        given_ap: Optional[torch.Tensor] = None,
        given_pos: Optional[torch.Tensor] = None,
        intent_vec: Optional[torch.Tensor] = None,
        return_aux: bool = True,
    ) -> Dict[str, Any]:
        """Execute `TacticNet4` cleanly from a `Tacticians` `OR.View` (with attached `rel_h`, `rel_edge`, `card75`)."""
        fx = v.fx
        raw_full = getattr(v, "rel_raw", None)
        if raw_full is None:
            raw_full = v.raw
        bi = getattr(v, "rel_bi", None)
        if bi is None:
            bi = v.parcel.bi
        rel_h_all = getattr(v, "rel_h", None)
        rel_edge_all = getattr(v, "rel_edge", None)
        card75_all = getattr(v, "card75", None)
        unit_h_all = getattr(v, "unit_h", None)
        veg_m_all = getattr(v, "veg_m", None)
        if rel_h_all is None or rel_edge_all is None or card75_all is None:
            raise RuntimeError("TacticNet4.act requires precomputed rel_h, rel_edge, and card75 on View")

        S = raw_full[bi]
        h_full = rel_h_all[bi]
        c75 = card75_all[bi]
        uh = None if unit_h_all is None else unit_h_all[bi]
        vg = None if veg_m_all is None else veg_m_all[bi]

        R, G = fx.R, fx.G
        K = fx.K
        dev = S.device
        I = TR.I

        g_slot = torch.where(fx.my >= 0, fx.my, torch.full_like(fx.my, -1))
        sl_g = g_slot.clamp(min=0)
        cand_slot = fx.slot
        e_pairs = select_pair_edges(rel_edge_all, bi, g_slot, cand_slot)

        own_side_r = torch.where(fx.my >= 0, S[..., I["side"]].round().long().gather(1, sl_g), torch.zeros_like(sl_g))
        own_side_r = own_side_r.amax(dim=1).clamp(min=1)

        if v.command is not None:
            vp = v.command[:, None, :len(DC.VERBS) + len(DC.PACES)].expand(R, G, len(DC.VERBS) + len(DC.PACES))
        else:
            vp = torch.zeros((R, G, len(DC.VERBS) + len(DC.PACES)), dtype=torch.float32, device=dev)
            vp[:, :, DC.VERBS.index("hold")] = 1.0
            vp[:, :, len(DC.VERBS) + DC.PACES.index("any")] = 1.0

        nav_list = getattr(v, "nav_list", None)
        heading_r = v.parcel.heading()
        in_transit = getattr(v, "in_transit", None)
        cd_active = getattr(v, "cd_active", None)
        already_adv = getattr(v, "already_adv", None)
        can_move = fx.able & ~fx.g_m
        if in_transit is not None:
            can_move = can_move & ~in_transit
        if cd_active is not None:
            can_move = can_move & ~cd_active

        eager_side = return_aux or (getattr(self.forward, "__func__", None) is not TacticNet4.forward)
        pos_data = compute_pos_candidates_and_features(
            S,
            c75,
            own_side_r,
            g_slot,
            heading_r,
            bounds=v.bounds,
            nav_list=nav_list,
            unit_height=uh,
            veg_m=vg,
            can_move=can_move,
            already_adv_b=already_adv,
            g_striking=fx.striking,
            fast_gate=not eager_side,
        )
        # Attach pos candidates directly onto fx so lower.py executes exact TacticNet4 anchors cleanly
        fx.pos_reposition_open = True
        fx.pos_legal = pos_data["pos_legal"]
        fx.pos_cand_xy = pos_data["cand_xy"]
        fx.pos_feats = pos_data["cand_feats"]

        order_state = build_order_state(fx, float(getattr(v, "now", 0.0)), in_transit=in_transit)
        g_depth_half = S[..., I["depth"]].float().gather(1, sl_g).clamp(min=1.0) * 0.5
        if eager_side:
            side_geom = compute_side_geom(S, g_slot, cand_slot)
            p_passable = compute_side_passable(
                S, cand_slot, nav_list=nav_list, bounds=v.bounds, own_depth_half=g_depth_half,
            )  # [R, G, K, 2]
            lazy_side_ctx = None
        else:
            side_geom = None
            p_passable = None
            lazy_side_ctx = {
                "raw": S,
                "g_slot": g_slot,
                "cand_slot": cand_slot,
                "nav_list": nav_list,
                "bounds": v.bounds,
                "g_depth_half": g_depth_half,
            }

        is_ranged_g = (c75[..., SG.CAST_MISSILE_COL].float().gather(1, sl_g) > 0.5) & (g_slot >= 0)
        given_dict = None
        if given is not None or given_ap is not None or given_pos is not None:
            given_dict = {}
            if isinstance(given, dict):
                given_dict.update(given)
            elif torch.is_tensor(given):
                act_g = torch.where(given >= 0, torch.full_like(given, ACT_ATTACK), torch.full_like(given, ACT_KEEP))
                if given_pos is not None:
                    act_g = torch.where(given_pos > 0, torch.full_like(act_g, ACT_REPOSITION), act_g)
                given_dict["action"] = act_g
                given_dict["target"] = given.clamp(min=0)
            if given_ap is not None:
                given_dict["side"] = given_ap
            if given_pos is not None:
                given_dict["pos_action"] = given_pos

        self._lazy_side_ctx = lazy_side_ctx
        try:
            out = self.forward(
                h_full,
                e_pairs,
                g_slot,
                cand_slot,
                None,
                vp,
                pos_data,
                intent_vec=getattr(v, "intent_vec", None) if intent_vec is None else intent_vec,
                return_aux=return_aux,
                edges_selected=True,
                order_state=order_state,
                striking=fx.striking,
                side_geom=side_geom,
                p_passable=p_passable,
                in_melee=fx.g_m,
                is_ranged_g=is_ranged_g,
                g_able=fx.able,
                given=given_dict,
                fx=fx,
                now=float(getattr(v, "now", 0.0)),
                in_transit=in_transit,
                greedy=greedy,
            )
        finally:
            self._lazy_side_ctx = None
        act_d = out["act"]
        k_pick = act_d["target"]
        pa = act_d["pos_action"]

        # Enforce single ADVANCE_SHIELD (action 4) per row tick in slot order
        is_adv = pa == POS_ADVANCE_SHIELD
        if bool(is_adv.any()):
            adv_seen = torch.zeros(R, dtype=torch.bool, device=dev)
            pa = pa.clone()
            for g in range(G):
                dup = is_adv[:, g] & adv_seen
                pa[:, g] = torch.where(dup, torch.zeros_like(pa[:, g]), pa[:, g])
                adv_seen = adv_seen | (pa[:, g] == POS_ADVANCE_SHIELD)

        explicit_hold = (act_d["action"] == ACT_HOLD) & fx.able & ~fx.g_m
        return {
            "k": k_pick,
            "fed": k_pick,
            "logits": out["ptr_logits"],
            "approach": act_d["side"],
            "side_logits": out["side_logits"],
            "pos_action": pa,
            "pos_logits": out["pos_logits"],
            "pos_legal": pos_data["pos_legal"],
            "pos_cand_xy": pos_data["cand_xy"],
            "explicit_hold": explicit_hold,
            "action": act_d["action"],
            "action_logits": out["action_logits"],
            "lp": out["lp"],
            "lp_group": out["lp_group"],
            "act": act_d,
            "legal": out["legal"],
            "walk_state": out["walk_state"],
            "held_state": out["held_state"],
            "order_state": out["order_state"],
            "striking": out["striking"],
            "pos_data": pos_data,
            "side_geom": side_geom,
            "p_passable": p_passable,
            "g_slot": g_slot,
            "cand_slot": cand_slot,
            "vp": vp,
            "in_melee": fx.g_m,
            "is_ranged_g": is_ranged_g,
            "g_able": fx.able,
            "h_full": h_full,
            "e_pairs": e_pairs,
        }
