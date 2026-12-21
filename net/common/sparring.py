"""Training-only sparring opponents living outside `sim/` (never touches sim/ physics!).

`flank_hunter(st)`: WH3 Very Hard-style flank-pressure & lord-diving sparring opponent built on top of `ai_train`:
  - Main infantry line & shooters fight using full `ai_train` tactics (terrain-aware).
  - 2-3 outer-flank melee infantry units + the Lord (deterministically per `BATTLE_ID`, invariant to batch
    order/cloning/duplication) execute a wide flank sweep around our infantry line onto our visible high-value
    shooters & snipers!
  - Respects visibility (`~hid`), terrain obstacles (`_around`), map bounds, and melee engagement (if our
    infantry intercepts them within <=22m or locks them in melee, they fight honestly instead of phasing through).
"""
from __future__ import annotations

from dataclasses import replace

import torch

from sim import orders as O
from sim import scripts as opponents
from sim import state as S

BIG = 1e9
TRAIN_FLANK_ID = "train_flank_id"


_MAP_BOUNDS_CACHE = {}
_COMPILED_FH = {}


def _map_bounds_tensor_cached(mx_lo, mx_hi, mz_lo, mz_hi, dev, dt):
    key = (dev, dt, mx_lo, mx_hi, mz_lo, mz_hi)
    t = _MAP_BOUNDS_CACHE.get(key)
    if t is None:
        if len(_MAP_BOUNDS_CACHE) >= 128:
            _MAP_BOUNDS_CACHE.clear()
        with torch.inference_mode(False):
            t = torch.tensor([mx_lo, mx_hi, mz_lo, mz_hi], device=dev, dtype=dt)
        _MAP_BOUNDS_CACHE[key] = t
    return t


def flank_mode(u):
    """Only Stage 3 training can supply a logical ID. Physics always uses BATTLE_ID."""
    bid = u.get(TRAIN_FLANK_ID, u[S.BATTLE_ID])[:, 0].long()
    return torch.remainder(bid * 2654435761 + 17, 3)  # 0: left, 1: right, 2: both


def _flank_hunter_overlay_core(
    sides,
    map_bounds,
    t, side, men, gone, r, hid, m_flag, x, z, u_range, u_lord, u_cost,
    bid, tfl_bid, mask_b, rk_pick,
    kind, tx, tz, target, run,
    blk_grid, g_R, g_C, g_X0, g_Z0, g_S,
    terr_id, tpx, tpz, tcos, tsin,
    around_shares, around_sides, around_k_idx,
):
    B, N = x.shape[0], x.shape[1]
    mx_lo, mx_hi, mz_lo, mz_hi = map_bounds[0], map_bounds[1], map_bounds[2], map_bounds[3]
    dev = x.device
    standing = (side > 0) & (men > 0) & ~gone & ~r
    seen = (~hid) if hid is not None else torch.ones_like(standing)
    fighting = m_flag
    is_rng = u_range > 0
    is_lord = u_lord
    is_mel = standing & ~is_rng & ~is_lord

    mode_src = tfl_bid if tfl_bid is not None else bid
    mode = torch.remainder(mode_src * 2654435761 + 17, 3)

    dx_u = x[:, None, :] - x[:, :, None]   # [B, i, j]
    dz_u = z[:, None, :] - z[:, :, None]
    d_ij = torch.sqrt(dx_u * dx_u + dz_u * dz_u)
    sh_val = (u_cost.float() / 1000.0) + 0.8 * (u_range >= 190.0).float()  # [B, j]
    k_l = (mode == 0).long() * 2 + (mode == 2).long()
    k_r = (mode == 1).long() * 2 + (mode == 2).long()
    K_pick = rk_pick.shape[1] if rk_pick is not None else 0
    rk = rk_pick
    swept_any = torch.zeros((B, N), dtype=torch.bool, device=dev)
    t_ge_25 = (t[:, None] >= 25.0)
    lord_left_mode = ((mode == 0) | ((mode == 2) & ((bid & 1) == 0)))[:, None]
    mask_2d = mask_b[:, None] if mask_b is not None else None

    for my_s in sides:
        en_s = 3 - my_s
        mine = standing & (side == my_s)
        foe = standing & (side == en_s) & seen
        foe_sh = foe & is_rng
        foe_mel = foe & ~is_rng & ~is_lord

        has_both = mine.any(dim=1) & foe_sh.any(dim=1)

        m_cnt = mine.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        f_cnt = foe.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        mx = (x * mine.float()).sum(dim=1, keepdim=True) / m_cnt
        mz = (z * mine.float()).sum(dim=1, keepdim=True) / m_cnt
        fx_c = (x * foe.float()).sum(dim=1, keepdim=True) / f_cnt
        fz_c = (z * foe.float()).sum(dim=1, keepdim=True) / f_cnt
        dx_a = fx_c - mx
        dz_a = fz_c - mz
        dn_a = torch.sqrt(dx_a * dx_a + dz_a * dz_a).clamp(min=1e-4)
        ux = dx_a / dn_a
        uz = dz_a / dn_a
        rx = -uz
        rz = ux

        lat = (x - fx_c) * rx + (z - fz_c) * rz
        fwd = (x - fx_c) * ux + (z - fz_c) * uz

        lat_en_min = torch.where(foe_mel, lat, BIG).amin(dim=1, keepdim=True)
        lat_en_max = torch.where(foe_mel, lat, -BIG).amax(dim=1, keepdim=True)
        has_fmel = foe_mel.any(dim=1, keepdim=True)
        lat_en_min = torch.where(has_fmel, lat_en_min, -60.0)
        lat_en_max = torch.where(has_fmel, lat_en_max, 60.0)
        fwd_en_line = torch.where(foe_mel, fwd, 0.0)
        fmel_cnt = foe_mel.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        fwd_line_mean = torch.where(has_fmel, fwd_en_line.sum(dim=1, keepdim=True) / fmel_cnt, 0.0)

        free_mel = mine & is_mel & ~fighting
        free_lord = mine & is_lord & ~fighting

        # Vectorized top-K flanker selection (exact parity with argsort + loop, 0 Python loops!)
        if K_pick > 0:
            lat_l_key = torch.where(free_mel, lat, BIG)
            lat_r_key = torch.where(free_mel, -lat, BIG)
            top_l = lat_l_key.argsort(dim=1)[:, :K_pick]
            ok_l = (rk < k_l[:, None]) & free_mel.gather(1, top_l)
            left_pick = torch.zeros((B, N), dtype=torch.bool, device=dev).scatter(1, top_l, ok_l)
            top_r = lat_r_key.argsort(dim=1)[:, :K_pick]
            ok_r = (rk < k_r[:, None]) & free_mel.gather(1, top_r) & ~left_pick.gather(1, top_r)
            right_pick = torch.zeros((B, N), dtype=torch.bool, device=dev).scatter(1, top_r, ok_r)
        else:
            left_pick = torch.zeros((B, N), dtype=torch.bool, device=dev)
            right_pick = torch.zeros((B, N), dtype=torch.bool, device=dev)

        lord_hunt = free_lord & t_ge_25
        lord_left = lord_hunt & lord_left_mode

        hunters = (left_pick | right_pick | lord_hunt) & has_both[:, None]
        if mask_2d is not None:
            hunters = hunters & mask_2d

        d_fmel = torch.where(foe_mel[:, None, :], d_ij, BIG)
        near_fmel_d, near_fmel_i = d_fmel.min(dim=2)
        intercepted = hunters & (near_fmel_d <= 24.0)

        score_ij = sh_val[:, None, :] - d_ij / 260.0
        score_ij = torch.where(foe_sh[:, None, :], score_ij, -BIG)
        best_sh_i = score_ij.argmax(dim=2)
        best_sh_d = d_ij.gather(2, best_sh_i[..., None])[..., 0]
        sh_fwd = fwd.gather(1, best_sh_i)

        is_left_h = left_pick | lord_left
        wp_lat = torch.where(is_left_h, lat_en_min - 55.0, lat_en_max + 55.0)
        wp_fwd = torch.maximum(sh_fwd, fwd_line_mean + 25.0)
        wp_x = (fx_c + wp_lat * rx + wp_fwd * ux).clamp(mx_lo, mx_hi)
        wp_z = (fz_c + wp_lat * rz + wp_fwd * uz).clamp(mz_lo, mz_hi)

        past_line = (fwd >= fwd_line_mean - 15.0) | (best_sh_d <= 90.0)
        do_attack_sh = hunters & ~intercepted & past_line
        do_sweep = hunters & ~intercepted & ~past_line
        swept_any = swept_any | do_sweep

        kind = torch.where(intercepted, O.ATTACK, kind)
        target = torch.where(intercepted, near_fmel_i, target)
        run = torch.where(intercepted, True, run)

        kind = torch.where(do_attack_sh, O.ATTACK, kind)
        target = torch.where(do_attack_sh, best_sh_i, target)
        run = torch.where(do_attack_sh, True, run)

        kind = torch.where(do_sweep, O.MOVE, kind)
        tx = torch.where(do_sweep, wp_x, tx)
        tz = torch.where(do_sweep, wp_z, tz)
        target = torch.where(do_sweep, -1, target)
        run = torch.where(do_sweep, True, run)

    if blk_grid is not None:
        Rm, Cm = blk_grid.shape[1], blk_grid.shape[2]
        blk_flat = blk_grid.reshape(-1)
        sweep_kind = torch.where(swept_any, O.MOVE, O.HOLD)
        ax_, az_ = opponents._around_core(
            blk_flat, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S,
            terr_id, tpx, tpz, tcos, tsin,
            sweep_kind, x, z, tx, tz,
            around_shares, around_sides, around_k_idx, len(opponents.AROUND),
        )
        tx = torch.where(swept_any, ax_, tx)
        tz = torch.where(swept_any, az_, tz)
    return kind, tx, tz, target, run


def flank_hunter_overlay(
    st: S.State,
    base: O.Orders,
    sides: tuple[int, ...] = (1, 2),
    *,
    mask: torch.Tensor | None = None,
) -> O.Orders:
    """Apply flank_hunter sweep/dive/intercept overrides onto `base` orders (optionally restricted to battle `mask` [B])."""
    u = st.u
    B, N = st.B, st.N
    x = u["x"]
    dev = x.device
    dt = x.dtype
    sides_t = tuple(sides)

    if isinstance(st.bounds, (int, float)):
        lim = max(float(st.bounds) - 25.0, 50.0)
        mx_lo, mx_hi, mz_lo, mz_hi = -lim, lim, -lim, lim
    else:
        mx_lo = float(st.bounds.min_x) + 25.0
        mx_hi = float(st.bounds.max_x) - 25.0
        mz_lo = float(st.bounds.min_z) + 25.0
        mz_hi = float(st.bounds.max_z) - 25.0

    hid = u["hid"] if "hid" in u else None
    bid = u[S.BATTLE_ID][:, 0].long()
    tfl_bid = u[TRAIN_FLANK_ID][:, 0].long() if TRAIN_FLANK_ID in u else bid.clone()
    gctx = opponents._ground_ctx(u, dev)
    if gctx is not None:
        blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, _frames_tab, terr_id, tpx, tpz, _tpr, tcos, tsin = gctx
        blk_grid_3d = blk_grid.view(-1, Rm, Cm)
        a_shares, a_sides, a_k_idx, _a_K = opponents._around_tensors(dev, dt)
    else:
        blk_grid_3d = g_R = g_C = g_X0 = g_Z0 = g_S = terr_id = tpx = tpz = tcos = tsin = None
        a_shares = a_sides = a_k_idx = None

    from sim import compiled as C
    use_compile = dev.type == "cuda" and not C.FORCE_EAGER and B >= 2 and N >= 2
    map_bounds = _map_bounds_tensor_cached(mx_lo, mx_hi, mz_lo, mz_hi, dev, dt)
    mask_b = mask if (mask is not None or not use_compile) else torch.ones((B,), dtype=torch.bool, device=dev)
    rk_pick = opponents._arange_cached(min(2, N), dev)[None, :] if min(2, N) > 0 else None
    args = (
        map_bounds,
        st.t, u["side"], u["men"], u["gone"], u["r"], hid, u["m"], x, u["z"], u["range"], u["lord"], u["cost"],
        bid, tfl_bid, mask_b, rk_pick,
        base.kind, base.x, base.z, base.target, base.run,
        blk_grid_3d, g_R, g_C, g_X0, g_Z0, g_S,
        terr_id, tpx, tpz, tcos, tsin,
        a_shares, a_sides, a_k_idx,
    )
    if use_compile:
        key = (
            sides_t, hid is not None,
            blk_grid_3d is not None, tpx is not None, tcos is not None,
        )
        fn = _COMPILED_FH.get(key)
        if fn is None:
            def _wrap(*targs):
                return _flank_hunter_overlay_core(sides_t, *targs)
            fn = C.compiled(_wrap, dynamic=True)
            _COMPILED_FH[key] = fn
        kind, tx, tz, target, run = fn(*args)
    else:
        kind, tx, tz, target, run = _flank_hunter_overlay_core(sides_t, *args)
    return O.Orders(kind=kind, x=tx, z=tz, target=target, run=run)


def flank_hunter(st: S.State, sides: tuple[int, ...] = (1, 2)) -> O.Orders:
    """Stateless, BATTLE_ID-deterministic flank & sniper-hunting sparring opponent (West/East & Side 1/2 symmetric)."""
    base = opponents.ai_train(st, sides=sides)
    return flank_hunter_overlay(st, base, sides=sides)


flank_hunter._supports_sides = True


AI_DEFEND_HOLD = opponents.Line(
    step_around=True,
    step_beyond=(1.5, 2.0, 3.0),
    start_wait_s=0.0,
    endgame_shooters=True,
    advance_after_contact=False,
    counter_m=65.0,
    join_m=95.0,
)


def ai_defend_hold(st: S.State, sides: tuple[int, ...] = (1, 2)) -> O.Orders:
    """WH3 VH Defender-like sparring opponent: holds its ridge/gunline and only counter-charges within 65m
    (`advance_after_contact=False`), forcing our attacker to cross the field with coordinated infantry + shooters."""
    dh = AI_DEFEND_HOLD
    at = opponents.AI_TRAIN
    if replace(
        dh,
        counter_m=at.counter_m,
        join_m=at.join_m,
        advance_after_contact=at.advance_after_contact,
    ) == at:
        dev = st.device
        dt = st.u["x"].dtype
        B = st.B
        return opponents.ai_like(
            st, at, sides=sides,
            counter_m=torch.full((B, 1), float(dh.counter_m), dtype=dt, device=dev),
            join_m=torch.full((B, 1), float(dh.join_m), dtype=dt, device=dev),
            advance_after_contact=torch.full((B, 1), bool(dh.advance_after_contact), dtype=torch.bool, device=dev),
        )
    return opponents.ai_like(st, dh, sides=sides)


ai_defend_hold._supports_sides = True


EXTRA_SCRIPTS = {
    "flank_hunter": flank_hunter,
    "ai_defend_hold": ai_defend_hold,
}
