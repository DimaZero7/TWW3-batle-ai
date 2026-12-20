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

import torch

from sim import orders as O
from sim import scripts as opponents
from sim import state as S

BIG = 1e9
TRAIN_FLANK_ID = "train_flank_id"


def flank_mode(u):
    """Only Stage 3 training can supply a logical ID. Physics always uses BATTLE_ID."""
    bid = u.get(TRAIN_FLANK_ID, u[S.BATTLE_ID])[:, 0].long()
    return torch.remainder(bid * 2654435761 + 17, 3)  # 0: left, 1: right, 2: both


def flank_hunter(st: S.State, sides: tuple[int, ...] = (1, 2)) -> O.Orders:
    """Stateless, BATTLE_ID-deterministic flank & sniper-hunting sparring opponent (West/East & Side 1/2 symmetric)."""
    base = opponents.ai_train(st, sides=sides)
    u = st.u
    B, N = st.B, st.N
    dev = st.device

    side = u["side"]
    standing = (side > 0) & (u["men"] > 0) & ~u["gone"] & ~u["r"]
    seen = opponents._seen(u)
    fighting = u["m"]
    x, z = u["x"], u["z"]
    is_rng = u["range"] > 0
    is_lord = u["lord"]
    is_mel = standing & ~is_rng & ~is_lord

    kind, tx, tz, target, run = base.kind, base.x, base.z, base.target, base.run

    # Keep the lord's tie-break on the original ID even when rotating the flank.
    bid = u[S.BATTLE_ID][:, 0].long()
    mode = flank_mode(u)

    # Map bounds clamping (`st.bounds` is half-width float, or box object)
    if isinstance(st.bounds, (int, float)):
        lim = max(float(st.bounds) - 25.0, 50.0)
        mx_lo, mx_hi, mz_lo, mz_hi = -lim, lim, -lim, lim
    else:
        mx_lo = float(st.bounds.min_x) + 25.0
        mx_hi = float(st.bounds.max_x) - 25.0
        mz_lo = float(st.bounds.min_z) + 25.0
        mz_hi = float(st.bounds.max_z) - 25.0

    # Pairwise distances and shooter value scores (shared across active sides; 0 host syncs)
    dx_u = x[:, None, :] - x[:, :, None]   # [B, i, j]
    dz_u = z[:, None, :] - z[:, :, None]
    d_ij = torch.sqrt(dx_u * dx_u + dz_u * dz_u)
    sh_val = (u["cost"].float() / 1000.0) + 0.8 * (u["range"] >= 190.0).float()  # [B, j]
    b_ar = torch.arange(B, device=dev)
    k_l = torch.where(mode == 0, torch.full((B,), 2, device=dev),
                      torch.where(mode == 2, torch.ones((B,), dtype=torch.long, device=dev),
                                  torch.zeros((B,), dtype=torch.long, device=dev)))
    k_r = torch.where(mode == 1, torch.full((B,), 2, device=dev),
                      torch.where(mode == 2, torch.ones((B,), dtype=torch.long, device=dev),
                                  torch.zeros((B,), dtype=torch.long, device=dev)))
    swept_any = torch.zeros((B, N), dtype=torch.bool, device=dev)

    for my_s in sides:
        en_s = 3 - my_s
        mine = standing & (side == my_s)
        foe = standing & (side == en_s) & seen
        foe_sh = foe & is_rng
        foe_mel = foe & ~is_rng & ~is_lord

        has_both = mine.any(dim=1) & foe_sh.any(dim=1)

        # Army centers & forward/right unit vectors (my army -> enemy army)
        m_cnt = mine.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        f_cnt = foe.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        mx = (x * mine.float()).sum(dim=1, keepdim=True) / m_cnt
        mz = (z * mine.float()).sum(dim=1, keepdim=True) / m_cnt
        fx_c = (x * foe.float()).sum(dim=1, keepdim=True) / f_cnt
        fz_c = (z * foe.float()).sum(dim=1, keepdim=True) / f_cnt
        dx_a = fx_c - mx
        dz_a = fz_c - mz
        dn_a = torch.sqrt(dx_a * dx_a + dz_a * dz_a).clamp(min=1e-4)
        ux = dx_a / dn_a                       # forward unit x [B, 1]
        uz = dz_a / dn_a                       # forward unit z [B, 1]
        rx = -uz                               # right unit x [B, 1]
        rz = ux                                # right unit z [B, 1]

        # Project all units into (lat, fwd) relative to enemy center
        lat = (x - fx_c) * rx + (z - fz_c) * rz
        fwd = (x - fx_c) * ux + (z - fz_c) * uz

        # Enemy infantry lateral span & front line fwd
        lat_en_min = torch.where(foe_mel, lat, torch.full_like(lat, BIG)).amin(dim=1, keepdim=True)
        lat_en_max = torch.where(foe_mel, lat, torch.full_like(lat, -BIG)).amax(dim=1, keepdim=True)
        has_fmel = foe_mel.any(dim=1, keepdim=True)
        lat_en_min = torch.where(has_fmel, lat_en_min, torch.full_like(lat_en_min, -60.0))
        lat_en_max = torch.where(has_fmel, lat_en_max, torch.full_like(lat_en_max, 60.0))
        fwd_en_line = torch.where(foe_mel, fwd, torch.full_like(fwd, 0.0))
        fmel_cnt = foe_mel.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        fwd_line_mean = torch.where(has_fmel, fwd_en_line.sum(dim=1, keepdim=True) / fmel_cnt, torch.zeros_like(fmel_cnt))

        # Select 2-3 outer melee flankers (free, not in melee) + Lord (free, not in melee)
        free_mel = mine & is_mel & ~fighting
        free_lord = mine & is_lord & ~fighting

        # Rank free melee by leftmost (`lat` asc) and rightmost (`lat` desc)
        lat_l_key = torch.where(free_mel, lat, torch.full_like(lat, BIG))
        lat_r_key = torch.where(free_mel, -lat, torch.full_like(lat, BIG))
        ord_l = lat_l_key.argsort(dim=1)
        ord_r = lat_r_key.argsort(dim=1)

        # Build flanker masks per battle deterministically from `mode`
        left_pick = torch.zeros((B, N), dtype=torch.bool, device=dev)
        right_pick = torch.zeros((B, N), dtype=torch.bool, device=dev)
        for rank_i in range(min(2, N)):
            sl_l = ord_l[:, rank_i]
            ok_l = (rank_i < k_l) & free_mel[b_ar, sl_l]
            left_pick[b_ar, sl_l] |= ok_l
            sl_r = ord_r[:, rank_i]
            ok_r = (rank_i < k_r) & free_mel[b_ar, sl_r] & ~left_pick[b_ar, sl_r]
            right_pick[b_ar, sl_r] |= ok_r

        # Lord hunts after t >= 25s (lets front engage slightly first, like WH3 VH AI!)
        lord_hunt = free_lord & (st.t[:, None] >= 25.0)
        lord_left = lord_hunt & (((mode == 0) | ((mode == 2) & ((bid & 1) == 0)))[:, None])

        hunters = (left_pick | right_pick | lord_hunt) & has_both[:, None]

        # If an opposing melee unit intercepts a hunter within <= 24m, let the hunter fight it honestly (no phasing!)
        d_fmel = torch.where(foe_mel[:, None, :], d_ij, torch.full_like(d_ij, BIG))
        near_fmel_d, near_fmel_i = d_fmel.min(dim=2)
        intercepted = hunters & (near_fmel_d <= 24.0)

        # Pick highest-value reachable visible shooter target: score = cost/1000 + 0.8*(range>=190) - dist/260
        score_ij = sh_val[:, None, :] - d_ij / 260.0
        score_ij = torch.where(foe_sh[:, None, :], score_ij, torch.full_like(score_ij, -BIG))
        best_sh_i = score_ij.argmax(dim=2)                                          # [B, i]
        best_sh_d = d_ij.gather(2, best_sh_i[..., None])[..., 0]
        sh_fwd = fwd.gather(1, best_sh_i)

        # Flank sweep waypoint: outside enemy infantry lateral edge by 55m, pushing to shooter's fwd depth
        is_left_h = left_pick | lord_left
        wp_lat = torch.where(is_left_h, lat_en_min - 55.0, lat_en_max + 55.0)
        wp_fwd = torch.maximum(sh_fwd, fwd_line_mean + 25.0)
        wp_x = (fx_c + wp_lat * rx + wp_fwd * ux).clamp(mx_lo, mx_hi)
        wp_z = (fz_c + wp_lat * rz + wp_fwd * uz).clamp(mz_lo, mz_hi)

        # Dive straight into shooter once past enemy infantry front line OR within 90m of target shooter
        past_line = (fwd >= fwd_line_mean - 15.0) | (best_sh_d <= 90.0)
        do_attack_sh = hunters & ~intercepted & past_line
        do_sweep = hunters & ~intercepted & ~past_line
        swept_any = swept_any | do_sweep

        kind = torch.where(intercepted, torch.full_like(kind, O.ATTACK), kind)
        target = torch.where(intercepted, near_fmel_i, target)
        run = torch.where(intercepted, torch.ones_like(run), run)

        kind = torch.where(do_attack_sh, torch.full_like(kind, O.ATTACK), kind)
        target = torch.where(do_attack_sh, best_sh_i, target)
        run = torch.where(do_attack_sh, torch.ones_like(run), run)

        kind = torch.where(do_sweep, torch.full_like(kind, O.MOVE), kind)
        tx = torch.where(do_sweep, wp_x, tx)
        tz = torch.where(do_sweep, wp_z, tz)
        target = torch.where(do_sweep, torch.full_like(target, -1), target)
        run = torch.where(do_sweep, torch.ones_like(run), run)

    # Terrain obstacle avoidance ONLY on sweep-overridden MOVE points (base ai_train points are already _around-idempotent)
    sweep_kind = torch.where(swept_any, torch.full_like(kind, O.MOVE), torch.full_like(kind, O.HOLD))
    ax_, az_ = opponents._around(u, sweep_kind, x, z, tx, tz)
    tx = torch.where(swept_any, ax_, tx)
    tz = torch.where(swept_any, az_, tz)
    return O.Orders(kind=kind, x=tx, z=tz, target=target, run=run)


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
    return opponents.ai_like(st, AI_DEFEND_HOLD, sides=sides)


ai_defend_hold._supports_sides = True


EXTRA_SCRIPTS = {
    "flank_hunter": flank_hunter,
    "ai_defend_hold": ai_defend_hold,
}
