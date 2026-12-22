"""Stage 'Shooters' (ranged infantry, grp 2 anchored to infantry grp 0): unified teacher SR, per-shooter legality mask
(range, ammo > 0, direct-fire LOS), training labels and episode metrics for the two basic skills on the shared TacticNet2
pointer:
    1. Focus fire (TS-1): support an open legal target already targeted by an allied shooter (max count > 0, tie: nearest).
    2. Finish wavering (TS-2): when no target has count > 0, shoot the nearest open legal wavering target (w=1, r=0).
    Otherwise KEEP.

One consistent stateless rule (Astra 6.2 review finding 2: avoids conflicting labels between focus and wavering twins).
"""
import math

import torch

from net.tactic import cfg as tcfg
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.unit import scripts as SC

STEP_S = 5.0
LORD_COL = 36             # net/cards/passport.py: CASTES.index('lord') = 0 -> 36 (matches escort.py)
CAST_MISSILE_COL = 39     # net/cards/passport.py: CASTES.index('missile_infantry') = 3 -> 36 + 3 = 39
EXPENDABLE_COL = 55       # net/cards/passport.py: ATTRIBUTES.index('expendable') = 1 -> 54 + 1 = 55
DIRECT_COL = 66           # net/cards/passport.py: FLIGHT[0] ('direct') = 66
MUZZLE_VEL_COL = 68       # net/cards/passport.py: FLIGHT[2] ('muzzle_velocity' / 100 m/s) = 68
LINE_MARGIN_M = 10.0      # net/operative/lower.py:782 line_closed corridor margin
BLAST_FF_MARGIN_M = 4.0   # shockwave ex_allies FF exclusion: blast_r + 4.0 m edge gap
DIRECT_MELEE_FF_GAP_M = 14.0  # direct-fire melee-FF hygiene: small melee enemy <= 14m edge gap to non-exp ally
TIE_M = 1.0
SHIELD_COL = 17           # net/cards/passport.py: shield["missile_block_chance"] / 100.0
RUN_SPEED_COL = 5         # net/cards/passport.py: speed["run"] / 10.0
RANGE_COL = 29            # net/cards/passport.py: missile["range_m"] / 500.0
WARMACHINE_COL = 47       # net/cards/passport.py: CASTES.index('warmachine') = 11 -> 47
HIGH_PRIORITY_LARGE_COLS = (42, 43, 44, 51, 52)  # monstrous_infantry, monstrous_cavalry, monster, large, very_large
FAST_THREAT_RUN_NORM = 0.65      # speed >= 65
SNIPER_RANGE_NORM = 0.40         # range >= 200m
EXPENDABLE_FOCUS_CAP = 2         # max shooters on an expendable target when non-expendable targets are legal
REEVAL_AGE_S = 10.0              # seconds before shooters can re-evaluate low-priority / shielded targets
CALM_HOLD_S = 12.0               # calm mode: hold valid live target >= 12s unless wavering/HP threat/lost
CALM_LOS_BLOCK_S = 8.0           # calm mode: tolerate <8s direct-fire LOS flicker (bridges 5s tactic tick cleanly!)
CALM_RANGE_HYST_M = 12.0         # calm mode: +12m range hysteresis on existing target (aligned with unit/scripts.py!)
CALM_SCORE_RATIO = 1.35          # calm mode: require >=1.35x target score to switch targets

_BLAST_CACHE = {}


def _blast_allies_table(device):
    """Config-driven (vecs [M, 69], radii [M]) of all missile_infantry units in units.json whose missile
    blast is type='shockwave' with allies=True (e.g. warpfire_thrower 3m, poison_wind_globadiers 2m,
    death_globe_bombardiers 4m). Built from passport.load() with zero hardcoded unit names."""
    key = str(device)
    if key not in _BLAST_CACHE:
        from net.cards import passport as PP
        ps = PP.load()
        vecs, radii = [], []
        for _, p in sorted(ps.items()):
            if p.get("caste") != "missile_infantry":
                continue
            bl = (p.get("missile") or {}).get("blast") or {}
            if bl.get("type") == "shockwave" and bool(bl.get("allies")):
                vecs.append(PP.features(p))
                radii.append(float(bl["radius_m"]))
        if vecs:
            _BLAST_CACHE[key] = (
                torch.tensor(vecs, dtype=torch.float32, device=device),
                torch.tensor(radii, dtype=torch.float32, device=device),
            )
        else:
            _BLAST_CACHE[key] = (None, None)
    return _BLAST_CACHE[key]


def blast_allies_radius(card):
    """[..., N] float: shockwave blast radius (m) for missile_infantry units with ex_allies=True, else 0.0.
    Matches passport vectors strictly (max abs diff < 1e-3); guaranteed 0.0 for all non-blast shooters."""
    out = torch.zeros(card.shape[:-1], dtype=torch.float32, device=card.device)
    vecs, radii = _blast_allies_table(card.device)
    if vecs is None:
        return out
    mi = is_missile_infantry(card)
    c69 = card[..., :vecs.shape[-1]]
    # [..., N, M] max abs diff against shockwave allies=True passport vectors
    diff = (c69[..., None, :] - vecs).abs().amax(-1)
    best_d, best_m = diff.min(-1)
    hit = mi & (best_d < 1e-3)
    return torch.where(hit, radii[best_m], out)


def is_missile_infantry(card):
    """[B, N] bool: unit passport has caste == 'missile_infantry' (p39 > 0.5)."""
    return card[..., CAST_MISSILE_COL] > 0.5


def is_direct_fire(card):
    """[B, N] bool: unit passport has direct trajectory (p66 > 0.5)."""
    return card[..., DIRECT_COL] > 0.5


def line_closed_raw(raw, own_mask, card=None):
    """[B, i, j] bool: a standing own unit (other than i) lies in the direct-fire corridor from slot i to slot j.
    When `card is None` (default): exact 2D flat check (legacy bit-exact parity with lower.py:782-803).
    When `card is not None`: real WH3 ballistic arc + ground-height (`gh`) clearance matching `sim/missile.py:72,850`
    game probes (a flat v=100 m/s shot to 95-110m past friends at 40-50m is blocked; long-range 160-260m arcs or
    elevated shooters clear mid-field friendly heads cleanly!)."""
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    front = raw[..., I["front"]].float()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    friend = own_mask & stand                                            # [B, f]
    B, N = x.shape
    dx = x[:, None, :] - x[:, :, None]                                   # [B, i, j]
    dz = z[:, None, :] - z[:, :, None]
    L = torch.sqrt(dx * dx + dz * dz).clamp(min=1e-6)                    # [B, i, j]
    ux, uz = dx / L, dz / L
    # friend f relative to shooter i: [B, i, f]
    fx = x[:, None, :] - x[:, :, None]
    fz = z[:, None, :] - z[:, :, None]
    # along [B, i, j, f], across [B, i, j, f]
    along = fx[:, :, None, :] * ux[:, :, :, None] + fz[:, :, None, :] * uz[:, :, :, None]
    across = (fx[:, :, None, :] * (-uz[:, :, :, None]) + fz[:, :, None, :] * ux[:, :, :, None]).abs()
    hw = (front * 0.5)[:, None, None, :]                                 # [B, 1, 1, f]
    eye = torch.eye(N, dtype=torch.bool, device=raw.device)[None, :, None, :]  # i == f
    blk = (
        friend[:, None, None, :]
        & ~eye
        & (along > LINE_MARGIN_M)
        & (along < (L[:, :, :, None] - LINE_MARGIN_M))
        & (across < hw)
    )
    if card is not None and bool(blk.any()):
        # Real WH3 parabolic arc + terrain elevation clearance (sim/missile.py:72,850 game probes):
        # muzzle 1.5m, aim 1.1m, friend effective head+spread clearance 2.8m above friend ground gh_f.
        gh = raw[..., I["gh"]].float()                                   # [B, N]
        depth = raw[..., I["depth"]].float().clamp(min=2.0)              # [B, N]
        v_raw = card[..., MUZZLE_VEL_COL].float() * 100.0
        v = torch.where(v_raw > 1.0, v_raw, torch.full_like(v_raw, 100.0)).clamp(min=30.0)
        L4 = L[:, :, :, None]                                            # [B, i, j, 1]
        hd4 = (depth * 0.5)[:, None, None, :]                            # [B, 1, 1, f]
        gh_i = gh[:, :, None, None] + 1.5
        gh_j = gh[:, None, :, None] + 1.1
        gh_f_top = gh[:, None, None, :] + 2.8
        v2_2 = (2.0 * v * v)[:, :, None, None]                           # [B, i, 1, 1]
        arc_low = torch.zeros_like(blk)
        for sgn in (-1.0, 1.0):
            ax = (along + sgn * hd4).clamp(min=0.0)
            ax = torch.minimum(ax, L4)
            y_line = gh_i + (ax / L4) * (gh_j - gh_i)
            y_arc = y_line + (9.81 * ax * (L4 - ax).clamp(min=0.0)) / v2_2
            arc_low = arc_low | (y_arc <= gh_f_top)
        blk = blk & arc_low
    return blk.any(3)                                                    # [B, i, j]


_TERR_LOS_CFG = None


def _sim_terrain_los_cfg():
    """Cached exact terrain LOS parameters from `sim/config/sim.json` (1:1 with `sim/terrain.py:ground_closed`)."""
    global _TERR_LOS_CFG
    if _TERR_LOS_CFG is None:
        from sim.params import load as _load_sim_params
        P = _load_sim_params()
        ms = P.sim["missile"]
        fcfg = ms.get("friend_los") or {}
        arc = ms.get("arc_los")
        hm = float(arc["muzzle_m"]) if arc else float(fcfg.get("muzzle_m", 1.5))
        aim_frac = float(fcfg.get("aim_frac", 0.75))
        rays_clear = int(fcfg.get("rays_clear", 2))
        samples = int(P.sim["terrain"].get("los_samples", 24))
        _TERR_LOS_CFG = (hm, aim_frac, rays_clear, samples)
    return _TERR_LOS_CFG


def target_height_of(card, bi, ji, ref, unit_height=None):
    """[K] float target height (m) from explicit `unit_height`, passport size fallback, or 1.8m default."""
    if unit_height is not None:
        return unit_height[bi, ji].float()
    if card is None:
        return torch.full((bi.shape[0],), 1.8, dtype=torch.float32, device=ref.device)
    c_t = card[bi, ji]
    h_unit_t = torch.full((bi.shape[0],), 1.8, dtype=torch.float32, device=ref.device)
    h_unit_t = torch.where(c_t[:, 49] > 0.5, torch.full_like(h_unit_t, 1.5), h_unit_t)   # SIZES[0] small
    h_unit_t = torch.where(c_t[:, 51] > 0.5, torch.full_like(h_unit_t, 2.8), h_unit_t)   # SIZES[2] large
    h_unit_t = torch.where(c_t[:, 52] > 0.5, torch.full_like(h_unit_t, 4.0), h_unit_t)   # SIZES[3] very_large
    return h_unit_t


def terrain_closed_raw(raw, card, cand_mask, nav_list=None, samples=None, rays=(-0.5, 0.0, 0.5), unit_height=None):
    """[B, N, N] bool: physical intermediate-terrain LOS check for direct-fire `(i, j)` pairs in `cand_mask`.
    Uses the exact 3-ray low-arc geometry of `sim/terrain.py:288-329` + `sim/geometry.py:half_extent` +
    `sim/missile.py:_arc_tan` over `NavMap` `heights.npz` (1:1 identical in sim and WH3 companion; zero hardcoded
    map names; returns all-False on flat maps)."""
    B, N, _ = cand_mask.shape
    dev = raw.device
    out = torch.zeros((B, N, N), dtype=torch.bool, device=dev)
    if nav_list is None or N == 0:
        return out
    # Fast check: any battle has a height map?
    has_h = [nv is not None and getattr(nv, "_h_arr", None) is not None for nv in nav_list[:B]]
    if not any(has_h):
        return out
    nz = cand_mask.nonzero(as_tuple=False)                               # [K, 3] (b, i, j)
    if nz.numel() == 0:
        return out

    from sim import geometry as SG_GEO
    from sim import missile as SG_MIS

    hm, aim_frac, rays_clear, cfg_samples = _sim_terrain_los_cfg()
    M_samp = int(samples) if samples is not None else cfg_samples

    I = TR.I
    bi, ii, ji = nz[:, 0], nz[:, 1], nz[:, 2]
    x_s = raw[bi, ii, I["x"]].float()
    z_s = raw[bi, ii, I["z"]].float()
    b_s = raw[bi, ii, I["b"]].float() * (math.pi / 180.0)
    fr_s = raw[bi, ii, I["front"]].float().clamp(min=1.0)
    dp_s = raw[bi, ii, I["depth"]].float().clamp(min=1.0)

    x_t = raw[bi, ji, I["x"]].float()
    z_t = raw[bi, ji, I["z"]].float()
    b_t = raw[bi, ji, I["b"]].float() * (math.pi / 180.0)
    fr_t = raw[bi, ji, I["front"]].float().clamp(min=1.0)
    dp_t = raw[bi, ji, I["depth"]].float().clamp(min=1.0)

    v_raw = card[bi, ii, MUZZLE_VEL_COL].float() * 100.0
    v = torch.where(v_raw > 0.0, v_raw, torch.full_like(v_raw, 100.0)).clamp(min=1.0)
    h_unit_t = target_height_of(card, bi, ji, x_s, unit_height=unit_height)
    ha = aim_frac * h_unit_t

    dx = x_t - x_s
    dz = z_t - z_s
    dist = torch.sqrt(dx * dx + dz * dz + 1e-9)
    th = torch.atan2(dx, dz)
    rel_j = SG_GEO.wrap(th + math.pi - b_t)
    ext_j = SG_GEO.half_extent(fr_t, dp_t, rel_j)
    reach = (dist - ext_j).clamp(min=1.0)
    tx = x_s + torch.sin(th) * reach
    tz = z_s + torch.cos(th) * reach

    fx_s, fz_s = torch.sin(b_s), torch.cos(b_s)
    sx_s, sz_s = torch.cos(b_s), -torch.sin(b_s)
    k = torch.arange(1, M_samp + 1, device=dev, dtype=torch.float32) / float(M_samp + 1)

    def _eval_nav(nv, mask_k):
        if mask_k is None:
            xs0, zs0, fxs, fzs, sxs, szs = x_s, z_s, fx_s, fz_s, sx_s, sz_s
            frs, dps, tx_, tz_, ha_, v_ = fr_s, dp_s, tx, tz, ha, v
        else:
            xs0, zs0 = x_s[mask_k], z_s[mask_k]
            fxs, fzs, sxs, szs = fx_s[mask_k], fz_s[mask_k], sx_s[mask_k], sz_s[mask_k]
            frs, dps = fr_s[mask_k], dp_s[mask_k]
            tx_, tz_, ha_, v_ = tx[mask_k], tz[mask_k], ha[mask_k], v[mask_k]
        h_t = nv.height_at_torch(tx_, tz_) + ha_
        clear = torch.zeros_like(h_t, dtype=torch.long)
        for r in rays:
            ox = xs0 + fxs * (dps * 0.5) + sxs * (float(r) * frs)
            oz = zs0 + fzs * (dps * 0.5) + szs * (float(r) * frs)
            h0 = nv.height_at_torch(ox, oz) + hm
            L = torch.sqrt((tx_ - ox) ** 2 + (tz_ - oz) ** 2).clamp(min=1.0)
            dh = h_t - h0
            tan = SG_MIS._arc_tan(v_, L, dh)
            a = ((tan * L - dh) / (L * L)).clamp(min=0.0)
            xs = L[:, None] * k[None, :]
            stop = xs < (L[:, None] - 0.1)
            frac = xs / L[:, None]
            px = ox[:, None] + (tx_ - ox)[:, None] * frac
            pz = oz[:, None] + (tz_ - oz)[:, None] * frac
            y = h0[:, None] + tan[:, None] * xs - a[:, None] * xs * xs
            hit = (nv.height_at_torch(px, pz) > y) & stop
            clear = clear + (~hit.any(dim=-1)).long()
        return clear < rays_clear

    uniq_nv = {id(nv): nv for nv in nav_list[:B] if nv is not None and getattr(nv, "_h_arr", None) is not None}
    if len(uniq_nv) == 1 and all(has_h) and len(nav_list) >= B:
        nv0 = next(iter(uniq_nv.values()))
        blk_k = _eval_nav(nv0, None)
        out[bi, ii, ji] = blk_k
    else:
        nv_ids = torch.tensor(
            [id(nav_list[b]) if (b < len(nav_list) and has_h[b]) else 0 for b in range(B)],
            device=dev, dtype=torch.long,
        )
        pair_nv = nv_ids[bi]
        for nid, nv in uniq_nv.items():
            mk = pair_nv == nid
            if bool(mk.any()):
                out[bi[mk], ii[mk], ji[mk]] = _eval_nav(nv, mk)
    return out


def blast_unsafe_targets(raw, card, shooters, own_all, blast_r=None, return_gap=False, gap=None):
    """([B, N] is_blast_shooter, [B, N, N] unsafe_pair [i, j]) using formation bounding-box edge gap
    (geometry.rect_gap) between EVERY standing non-expendable own unit (including own Lord!) and enemy j.
    Fast-paths cleanly when no shockwave ex_allies=True shooter is present."""
    I = TR.I
    if blast_r is None:
        blast_r = blast_allies_radius(card)
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    is_blast = shooters & stand & (blast_r > 0.0)
    B, N = shooters.shape
    has_b = is_blast.any(dim=1)
    n_b = int(has_b.sum().item())
    if n_b == 0:
        unsafe = torch.zeros((B, N, N), dtype=torch.bool, device=raw.device)
        return (is_blast, unsafe, None) if return_gap else (is_blast, unsafe)
    ally_val = own_all & stand & (card[..., EXPENDABLE_COL] < 0.5)      # [B, f] non-expendable allies (incl. Lord)
    if gap is None:
        gap = TR.get_cached_rect_gap(raw)
    if gap is not None:
        inf = torch.full_like(gap, float("inf"))
        min_ally_gap = torch.where(ally_val[:, :, None], gap, inf).amin(1)  # [B, j]
        unsafe = is_blast[:, :, None] & (min_ally_gap[:, None, :] <= (blast_r[:, :, None] + BLAST_FF_MARGIN_M))
        return (is_blast, unsafe, gap) if return_gap else (is_blast, unsafe)
    from sim import geometry
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b_ang = raw[..., I["b"]].float()
    front = raw[..., I["front"]].float()
    depth = raw[..., I["depth"]].float()
    if n_b == B:
        gap = geometry.rect_gap(x, z, b_ang, front, depth)              # [B, f, j]
        inf = torch.full_like(gap, float("inf"))
        min_ally_gap = torch.where(ally_val[:, :, None], gap, inf).amin(1)  # [B, j]
        unsafe = is_blast[:, :, None] & (min_ally_gap[:, None, :] <= (blast_r[:, :, None] + BLAST_FF_MARGIN_M))
        return (is_blast, unsafe, gap) if return_gap else (is_blast, unsafe)
    # Only a subset of battles has standing blast shooters: run rect_gap ONLY on those battles
    gap_s = geometry.rect_gap(x[has_b], z[has_b], b_ang[has_b], front[has_b], depth[has_b])
    inf_s = torch.full_like(gap_s, float("inf"))
    min_ally_s = torch.where(ally_val[has_b, :, None], gap_s, inf_s).amin(1)
    unsafe = torch.zeros((B, N, N), dtype=torch.bool, device=raw.device)
    unsafe[has_b] = is_blast[has_b, :, None] & (min_ally_s[:, None, :] <= (blast_r[has_b, :, None] + BLAST_FF_MARGIN_M))
    return (is_blast, unsafe, None) if return_gap else (is_blast, unsafe)


def apply_blast_stop(out, raw, card, shooters, own_all, tac=None, has_blast=None, blast_r=None, gap=None):
    """Dynamic per-second Blast FF stop for shockwave ex_allies=True missile infantry (sim + bridge parity):
    - If a blast shooter's active ATTACK order (or in-force tac target) targets an enemy j with a standing
      non-expendable own unit (including own Lord) within blast_r + 4.0 m box edge gap -> immediately release
      to HOLD + hold_fire=True (sim ready &= ~hold_fire; bridge orders.stop_firing(uc) = halt + fire_at_will(false))!
    - If a blast shooter is on HOLD/KEEP (fire-at-will) while ANY standing enemy in range is blast-unsafe ->
      set HOLD + hold_fire=True so fire-at-will cannot nuke allies walking into the blast zone!
    - Fast-paths with 0.0 diff whenever no blast shooter is present."""
    if has_blast is False:
        return out
    if out.x.shape[1] == 0 or (tac is not None and tac.G == 0):
        return out
    is_blast, unsafe = blast_unsafe_targets(raw, card, shooters, own_all, blast_r=blast_r, gap=gap)
    if has_blast is None and not bool(is_blast.any()):
        return out
    from sim import orders as O
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    side = raw[..., I["side"]].round().long()
    alive = raw[..., I["alive"]] > 0
    vis = raw[..., I["vis"]] > 0
    rng = raw[..., I["range"]].float()
    own_side = torch.where(shooters, side, torch.zeros_like(side)).amax(1)
    # Include routing/shattered living visible enemies too: sim/missile.py choose_target fires at routers.
    foe = (side != own_side[:, None]) & (side > 0) & alive & vis
    dist = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    in_rng = foe[:, None, :] & (dist <= rng[:, :, None])

    # Determine effective active target (from out if ATTACK, else from tac order in force if KEEP)
    # Direct 2-field gather (skill, tgt) matching tac.orders_of() 1:1 without gathering unused fields.
    eff_kind = out.kind
    eff_tgt = out.target
    if tac is not None:
        mem = (tac.mine & tac.active[:, None]).view(tac.B, tac.G, tac.N)
        any_m = mem.any(1)
        g_idx = mem.float().argmax(1)[:, None]
        t_sk = tac.skill.view(tac.B, tac.G, tac.N).gather(1, g_idx)[:, 0]
        t_tg = tac.tgt.view(tac.B, tac.G, tac.N).gather(1, g_idx)[:, 0]
        is_keep = (out.kind == O.KEEP) & any_m
        tac_att = is_keep & (t_sk == SC.ATTACK) & (t_tg >= 0)
        eff_kind = torch.where(tac_att, torch.full_like(eff_kind, O.ATTACK), eff_kind)
        eff_tgt = torch.where(tac_att, t_tg, eff_tgt)

    has_att = is_blast & (eff_kind == O.ATTACK) & (eff_tgt >= 0)
    tc = eff_tgt.clamp(min=0)
    att_unsafe = has_att & unsafe.gather(2, tc[..., None])[..., 0]
    att_in_rng = has_att & in_rng.gather(2, tc[..., None])[..., 0]
    any_unsafe_in_rng = (in_rng & unsafe).any(2)
    faw_unsafe = is_blast & ~has_att & any_unsafe_in_rng
    # ATTACK on a safe target outside range (or hidden/dead) while another blast-unsafe enemy is in range:
    # hold fire to block choose_target fallback onto the unsafe enemy without cancelling movement toward the target.
    oor_fallback_unsafe = has_att & ~att_unsafe & ~att_in_rng & any_unsafe_in_rng
    stop_hard = att_unsafe | faw_unsafe
    stop_hf = stop_hard | oor_fallback_unsafe

    out = out.clone()
    # Preserve MOVE/WITHDRAW when blast safety fires: hold fire while moving instead of freezing a retreating shooter in place!
    # Also preserve ATTACK on oor_fallback_unsafe so shooter keeps approaching its safe out-of-range target.
    moving = (out.kind == O.MOVE) | (out.kind == O.WITHDRAW)
    stop_kind = stop_hard & ~moving
    out.kind = torch.where(stop_kind, torch.full_like(out.kind, O.HOLD), out.kind)
    out.target = torch.where(stop_kind, torch.full_like(out.target, -1), out.target)
    hf = torch.zeros_like(stop_hf) if out.hold_fire is None else out.hold_fire.clone()
    out.hold_fire = hf | stop_hf
    if tac is not None:
        # Clear stale active attack order in Tacticians store across whichever active group owns each unsafe shooter
        B, G, N = tac.B, tac.G, tac.N
        s_m = att_unsafe[:, None, :].expand(B, G, N).reshape(B * G, N) & tac.mine & tac.active[:, None]
        tac.skill = torch.where(s_m, torch.full_like(tac.skill, SC.HOLD), tac.skill)
        tac.tgt = torch.where(s_m, torch.full_like(tac.tgt, -1), tac.tgt)
    return out


def is_large_unit(card):
    """[..., N] bool: monster / monstrous_infantry / monstrous_cavalry / large / very_large."""
    lg = torch.zeros(card.shape[:-1], dtype=torch.bool, device=card.device)
    for col in HIGH_PRIORITY_LARGE_COLS:
        lg = lg | (card[..., col] > 0.5)
    return lg


def is_weapon_team(card):
    """[..., N] bool: 100% passport-driven high-threat non-expendable missile infantry weapon teams:
    direct-fire elite gunners/snipers (Warpfire Throwers, Ratling Guns, Jezzails, Handgunners, Ironsides,
    Long Rifles) OR shockwave blast weapon teams (Poison Wind Globadiers, Death Globe Bombardiers);
    excludes expendable / ordinary arching shooters."""
    return (
        (card[..., CAST_MISSILE_COL] > 0.5)
        & (card[..., EXPENDABLE_COL] < 0.5)
        & ((card[..., DIRECT_COL] > 0.5) | (blast_allies_radius(card) > 0.0))
    )


def is_small_lord(card):
    """[..., N] bool: small (non-large) foot lord."""
    return (card[..., LORD_COL] > 0.5) & ~is_large_unit(card)


def direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=False, gap=None):
    """[B, N] bool: small (non-large) standing enemy j locked in melee (m > 0) with a standing
    non-expendable own unit within <= DIRECT_MELEE_FF_GAP_M (14.0 m) formation edge gap.
    When `allow_shooter_rescue=True`, exempts enemies locked in melee (`m > 0`) with an own standing
    shooter (also `m > 0`, gap <= 14m) so neighboring direct-fire shooters with clear physical LOS
    (`~line_closed_raw`) can legally rescue our shooters."""
    I = TR.I
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    melee = raw[..., I["m"]] > 0
    small_melee = stand & melee & ~is_large_unit(card)
    ally_val = own_all & stand & (card[..., EXPENDABLE_COL] < 0.5)
    has_b = small_melee.any(dim=1) & ally_val.any(dim=1)
    n_b = int(has_b.sum().item())
    if n_b == 0:
        return torch.zeros_like(small_melee)
    B = small_melee.shape[0]
    if gap is None:
        gap = TR.get_cached_rect_gap(raw)
    if gap is not None:
        inf = torch.full_like(gap, float("inf"))
        min_ally_gap = torch.where(ally_val[:, :, None], gap, inf).amin(1)  # [B, j]
        res = small_melee & (min_ally_gap <= DIRECT_MELEE_FF_GAP_M)
        if allow_shooter_rescue:
            own_sh_m = own_all & stand & melee & is_missile_infantry(card)
            min_sh_gap = torch.where(own_sh_m[:, :, None], gap, inf).amin(1)
            res = res & ~(min_sh_gap <= DIRECT_MELEE_FF_GAP_M)
        return res
    from sim import geometry
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b_ang = raw[..., I["b"]].float()
    front = raw[..., I["front"]].float()
    depth = raw[..., I["depth"]].float()
    if n_b == B:
        gap_f = geometry.rect_gap(x, z, b_ang, front, depth)                # [B, f, j]
        inf = torch.full_like(gap_f, float("inf"))
        min_ally_gap = torch.where(ally_val[:, :, None], gap_f, inf).amin(1)  # [B, j]
        res = small_melee & (min_ally_gap <= DIRECT_MELEE_FF_GAP_M)
        if allow_shooter_rescue:
            own_sh_m = own_all & stand & melee & is_missile_infantry(card)
            min_sh_gap = torch.where(own_sh_m[:, :, None], gap_f, inf).amin(1)
            res = res & ~(min_sh_gap <= DIRECT_MELEE_FF_GAP_M)
        return res
    gap_s = geometry.rect_gap(x[has_b], z[has_b], b_ang[has_b], front[has_b], depth[has_b])
    inf_s = torch.full_like(gap_s, float("inf"))
    min_ally_s = torch.where(ally_val[has_b, :, None], gap_s, inf_s).amin(1)
    res_s = small_melee[has_b] & (min_ally_s <= DIRECT_MELEE_FF_GAP_M)
    if allow_shooter_rescue:
        own_sh_m_s = own_all[has_b] & stand[has_b] & melee[has_b] & is_missile_infantry(card[has_b])
        min_sh_s = torch.where(own_sh_m_s[:, :, None], gap_s, inf_s).amin(1)
        res_s = res_s & ~(min_sh_s <= DIRECT_MELEE_FF_GAP_M)
    res = torch.zeros_like(small_melee)
    res[has_b] = res_s
    return res


def high_priority_threats(card):
    """[..., N] bool: 100% passport-driven high-priority ranged targets:
    monsters / monstrous infantry / monstrous cavalry / large / very_large, fast flankers (speed >= 65),
    direct-fire non-expendable weapon teams / elite gunners, or long-range snipers / artillery
    (range >= 200m or warmachine)."""
    hp = (
        (card[..., RUN_SPEED_COL] >= FAST_THREAT_RUN_NORM - 1e-4)
        | (card[..., RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4)
        | (card[..., WARMACHINE_COL] > 0.5)
        | is_weapon_team(card)
        | is_large_unit(card)
    )
    return hp


def legal_ranged(
    raw,
    card,
    shooters,
    own_all,
    cap_expendable=False,
    contextual_open=False,
    screen_open=False,
    return_cache=False,
    has_blast=None,
    blast_r=None,
    has_direct=None,
    nav_list=None,
    unit_height=None,
    has_min_range=None,
    has_single=None,
):
    """([B, N, N] per-shooter legal [i, j], [B, N] group mask any_i) for ranged group 2
    (plus `cache` dict as 3rd element when `return_cache=True`).
    For each shooter slot i in `shooters`:
      - shooter is alive, standing (not routing/shattered), not in melee, ammo > 0
      - enemy j is alive, seen (vis > 0), standing (~r & ~s), different side
      - centre-to-centre dist(i, j) <= range(i)
      - if direct fire (p66 > 0.5): ~line_closed_raw(i, j)
      - if shockwave blast with ex_allies=True: no standing non-expendable (p55 < 0.5) own unit
        (including own Lord) within blast_r + 4.0 m formation box edge gap of j.
      - if cap_expendable=True (strictly preserving cap_expendable=False bit-exact legacy parity):
        (a) Small foot enemy Lord mask: mask small (non-large) foot lords whenever any non-small-lord enemy is legal.
        (b) Direct-fire friendly-fire melee hygiene: for direct-fire shooters, mask small melee-locked enemies
            within <= 14m edge gap of a standing non-expendable ally whenever any clear/large target is legal.
        When contextual_open=False (legacy scripted priority masks):
        (c) High-priority vs shielded infantry hygiene: mask shielded non-HP infantry whenever a high-priority
            non-small-lord threat (weapon teams, monsters, fast flankers, snipers/artillery) is legal.
        (d) Expendable cap: cap expendable targets (p55 > 0.5) at <= EXPENDABLE_FOCUS_CAP (2) shooters and
            mask expendables completely for shooters with legal high-priority threats.
        When contextual_open=True (Pilot 1 contextual RL): physical/FF safety (a, b) stays active while scripted
        priority masks (c, d) are lifted so the neural net decides target priority from battlefield context.
    """
    I = TR.I
    B, N = shooters.shape
    dev = raw.device
    if N == 0:
        empty_ok = torch.zeros((B, 0, 0), dtype=torch.bool, device=dev)
        empty_any = torch.zeros((B, 0), dtype=torch.bool, device=dev)
        if return_cache:
            return empty_ok, empty_any, {}
        return empty_ok, empty_any
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    side = raw[..., I["side"]].round().long()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    ammo_ok = raw[..., I["ammo"]].float() > 0
    rng = raw[..., I["range"]].float()
    melee = raw[..., I["m"]] > 0
    vis = raw[..., I["vis"]] > 0
    # shooter's side (assume side 1 where shooters exist)
    own_side = torch.where(shooters, side, torch.zeros_like(side)).amax(1)  # [B]
    foe = (side != own_side[:, None]) & (side > 0) & stand & vis         # [B, j]
    dist = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    direct = is_direct_fire(card)                                        # [B, i]
    if has_direct is False:
        closed = torch.zeros((B, N, N), dtype=torch.bool, device=dev)
        eff_closed = closed
    else:
        closed = line_closed_raw(raw, own_all, card=card if cap_expendable else None)  # [B, i, j]
        if cap_expendable:
            # WH3 physics: direct-fire gunners shoot cleanly OVER friendly human infantry onto large/very_large monsters.
            large_tgt = is_large_unit(card)                              # [B, j]
            eff_closed = closed & ~large_tgt[:, None, :]
        else:
            eff_closed = closed
    sh_ok = shooters & stand & ~melee & ammo_ok & (rng > 0)              # [B, i]
    if has_direct is False or nav_list is None:
        terr_closed = torch.zeros((B, N, N), dtype=torch.bool, device=dev)
    else:
        terr_cand = sh_ok[:, :, None] & direct[:, :, None] & foe[:, None, :] & (dist <= (rng[:, :, None] + CALM_RANGE_HYST_M))
        terr_closed = terrain_closed_raw(raw, card, terr_cand, nav_list=nav_list, unit_height=unit_height)
    ok = (
        sh_ok[:, :, None]
        & foe[:, None, :]
        & (dist <= rng[:, :, None])
        & (~direct[:, :, None] | (~eff_closed & ~terr_closed))
    )
    if has_blast is False:
        unsafe = torch.zeros((B, N, N), dtype=torch.bool, device=dev)
        gap_bl = None
    else:
        _, unsafe, gap_bl = blast_unsafe_targets(raw, card, shooters, own_all, blast_r=blast_r, return_gap=True)
    ok = ok & ~unsafe
    min_rng = raw[..., I["min_range"]].float()
    min_range_ok = None
    need_min_rng = bool((min_rng > 0).any()) if has_min_range is None else bool(has_min_range)
    if need_min_rng:
        from sim import geometry as _GEO
        b_ang = raw[..., I["b"]].float()
        front = raw[..., I["front"]].float()
        depth = raw[..., I["depth"]].float()
        edge_gap = gap_bl if gap_bl is not None else TR.get_cached_rect_gap(raw)
        if edge_gap is None:
            edge_gap = _GEO.rect_gap(x, z, b_ang, front, depth)
        need_single = None if has_single is None else bool(has_single)
        if need_single is not False:
            single = card[..., 0].float() < 0.16  # passport col 0: _log(men, 200), 0.1307 for men==1 vs >=0.2072 for men>=2
            if need_single or bool(single.any()):
                dx_g = x[:, None, :] - x[:, :, None]
                dz_g = z[:, None, :] - z[:, :, None]
                dist_g = torch.sqrt(dx_g * dx_g + dz_g * dz_g + 1e-9)
                th_g = torch.atan2(dx_g, dz_g)
                b_rad = b_ang * (math.pi / 180.0)
                rel_i = _GEO.wrap(th_g - b_rad[:, :, None])
                rel_j = _GEO.wrap(th_g + math.pi - b_rad[:, None, :])
                ext_g = _GEO.half_extent(front[:, :, None], depth[:, :, None], rel_i) + _GEO.half_extent(front[:, None, :], depth[:, None, :], rel_j)
                lone_gap = dist_g - ext_g
                lone = single[:, :, None] | single[:, None, :]
                edge_gap = torch.where(lone, lone_gap, edge_gap)
        min_range_ok = (min_rng[:, :, None] <= 0) | (edge_gap >= min_rng[:, :, None])
        ok = ok & min_range_ok

    is_exp = is_hp = small_lord = shld = melee_ff = None
    if cap_expendable:
        is_exp = card[..., EXPENDABLE_COL] > 0.5                         # [B, N]
        is_hp = high_priority_threats(card) & ~is_exp                    # [B, N]
        small_lord = is_small_lord(card)                                 # [B, N]
        shld = card[..., SHIELD_COL] > 0.05                              # [B, N]
        if has_direct is False:
            melee_ff = None
        else:
            melee_ff = (
                direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=screen_open, gap=gap_bl)
                if bool((sh_ok & direct).any())
                else None
            )
        # (a) Small foot enemy Lord mask (mounted/large lords remain legal!)
        if not screen_open:
            has_non_sm = (ok & ~small_lord[:, None, :]).any(dim=2, keepdim=True)
            ok = ok & ~(has_non_sm & small_lord[:, None, :])
        # (b) Direct-fire friendly-fire melee hygiene: avoid shooting small melee-locked
        #     enemies in the backs of our own G0 infantry when any clear/large target is legal
        if melee_ff is not None:
            has_non_mff = (ok & ~melee_ff[:, None, :]).any(dim=2, keepdim=True)
            ok = ok & ~(direct[:, :, None] & has_non_mff & melee_ff[:, None, :])
        # (c) High-priority vs shielded infantry hygiene & (d) Expendable cap (lifted when contextual_open=True)
        if not contextual_open:
            hp_unexp = is_hp & ~small_lord                               # [B, N]
            shld_non_hp = shld & ~is_hp                                  # [B, N]
            has_hp_unexp = (ok & hp_unexp[:, None, :]).any(dim=2, keepdim=True)
            ok = ok & ~(has_hp_unexp & shld_non_hp[:, None, :])
            if N > 0:
                exp_en = foe & is_exp                                    # [B, N]
                has_non_exp = (ok & ~is_exp[:, None, :]).any(dim=2)      # [B, i]
                has_hp_i = has_hp_unexp.squeeze(2)                       # [B, i]
                ok_exp = ok & exp_en[:, None, :]                         # [B, i, e]
                only_exp_m = ok_exp & ~has_non_exp[:, :, None]
                val_has_hp_m = ok_exp & has_non_exp[:, :, None] & has_hp_i[:, :, None]
                val_no_hp_m = ok_exp & has_non_exp[:, :, None] & ~has_hp_i[:, :, None]
                # Shooters with legal high-priority threats never waste fire on expendable trash
                ok = ok & ~val_has_hp_m
                # Cap total shooters allowed to target expendable e at EXPENDABLE_FOCUS_CAP
                # (keeping only_exp untouched so no shooter ever goes idle; stable sort preserves ascending i on ties)
                allow_extra = (EXPENDABLE_FOCUS_CAP - only_exp_m.sum(dim=1)).clamp(min=0)  # [B, e]
                inf_d = torch.full_like(dist, float("inf"))
                d_cand = torch.where(val_no_hp_m, dist, inf_d)           # [B, i, e]
                order = d_cand.argsort(dim=1, stable=True)               # [B, rank, e]
                ranks_sorted = torch.arange(N, device=dev, dtype=torch.long)[None, :, None].expand_as(order)
                rank_of_i = torch.empty_like(order)
                rank_of_i.scatter_(1, order, ranks_sorted)               # [B, i, e]
                ok = ok & ~(val_no_hp_m & (rank_of_i >= allow_extra[:, None, :]))

    if return_cache:
        cache = {
            "dist": dist,
            "direct": direct,
            "closed": closed,
            "eff_closed": eff_closed,
            "terr_closed": terr_closed,
            "unsafe": unsafe,
            "stand": stand,
            "vis": vis,
            "rng": rng,
            "ammo_ok": ammo_ok,
            "melee": melee,
            "cap_expendable": bool(cap_expendable),
            "screen_open": bool(screen_open),
            "is_exp": is_exp,
            "is_hp": is_hp,
            "small_lord": small_lord,
            "shld": shld,
            "melee_ff": melee_ff,
            "min_range_ok": min_range_ok,
        }
        return ok, ok.any(1), cache
    return ok, ok.any(1)


def _calm_target_scores(raw_b, card_b, shooter_i):
    """Per-enemy target priority score for calm shooter hysteresis (100% passport/state-driven).
    Mirrors Point 2/3/4 priority hierarchy so `calm` unlocks after 12s when a strictly higher-tier
    threat enters range (Snipers > Arching Blast > Direct Blast/Gunners > Armored/High-DPS inf > Shielded inf > Expendable),
    while preserving legacy calm ratios (wt > ogre * 1.20, small_lord < clan * 0.60)."""
    I = TR.I
    N = raw_b.shape[0]
    hp = high_priority_threats(card_b)
    wt = is_weapon_team(card_b)
    sm_lord = is_small_lord(card_b)
    exp = card_b[:, EXPENDABLE_COL] > 0.5
    shld = card_b[:, SHIELD_COL] > 0.05
    wav = (raw_b[:, I["w"]] > 0.5) & ~(raw_b[:, I["r"]] > 0)
    is_sn_tgt = (card_b[:, CAST_MISSILE_COL] > 0.5) & (card_b[:, RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4) & ~exp
    bl_r = blast_allies_radius(card_b)
    is_arch_bl = (bl_r > 0.0) & ~(card_b[:, DIRECT_COL] > 0.5) & ~exp
    # Shooter AP share for armored-infantry unlock (e.g. Long Rifles switching from shielded Spearmen to Greatswords)
    log500 = math.log1p(500.0)
    sh_md = max(math.expm1(float(card_b[shooter_i, 31].item()) * log500), 0.0)
    sh_ma = max(math.expm1(float(card_b[shooter_i, 32].item()) * log500), 0.0)
    sh_hi_ap = (sh_ma / max(sh_md + sh_ma, 1e-6)) >= 0.65
    hi_arm_inf = (card_b[:, 16] >= 0.35 - 1e-4) & ~hp & ~exp & ~sm_lord
    mel_d = torch.expm1(card_b[:, 10].float() * log500).clamp(min=0.0)
    mel_ap = torch.expm1(card_b[:, 11].float() * log500).clamp(min=0.0)
    mel_bvi = (card_b[:, 13].float() * 50.0).clamp(min=0.0)
    hi_dps_unsh = (~shld) & (~exp) & (~hp) & (~sm_lord) & ((mel_d + 1.5 * mel_ap + 0.8 * mel_bvi) >= 36.0)

    sx, sz = float(raw_b[shooter_i, I["x"]].item()), float(raw_b[shooter_i, I["z"]].item())
    rng = max(float(raw_b[shooter_i, I["range"]].item()), 50.0)
    dx = raw_b[:, I["x"]].float() - sx
    dz = raw_b[:, I["z"]].float() - sz
    dist = torch.sqrt(dx * dx + dz * dz)
    prox = 1.0 + 0.35 * (1.0 - (dist / rng).clamp(0.0, 1.0))
    sc = torch.ones(N, dtype=torch.float32, device=raw_b.device) * prox
    sc = torch.where(exp, sc * 0.55, sc)
    sc = torch.where(sm_lord, sc * 0.45, sc)
    sc = torch.where(shld & ~hp, sc * 0.80, sc)
    if sh_hi_ap:
        sc = torch.where(hi_arm_inf, sc * 1.30, sc)
    sc = torch.where(hi_dps_unsh, sc * 1.15, sc)
    sc = torch.where(hp & ~exp, sc * 2.10, sc)
    sc = torch.where(wt, sc * 1.25, sc)
    sc = torch.where(is_arch_bl, sc * 1.08, sc)
    sc = torch.where(is_sn_tgt, sc * 1.18, sc)
    sc = torch.where(wav, sc * 1.45, sc)
    return sc


def _calm_target_scores_batch(raw, card, dist=None):
    """[B, N, N] batched version of `_calm_target_scores` (zero CPU<->GPU syncs, exact multiplication order):
    `scores[b, i, j]` is the priority score of enemy slot `j` for shooter slot `i` in battle `b`."""
    I = TR.I
    bl_r = blast_allies_radius(card)
    lg = is_large_unit(card)
    exp = card[..., EXPENDABLE_COL] > 0.5
    wt = (card[..., CAST_MISSILE_COL] > 0.5) & ~exp & ((card[..., DIRECT_COL] > 0.5) | (bl_r > 0.0))
    hp = (
        (card[..., RUN_SPEED_COL] >= FAST_THREAT_RUN_NORM - 1e-4)
        | (card[..., RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4)
        | (card[..., WARMACHINE_COL] > 0.5)
        | wt
        | lg
    )
    sm_lord = (card[..., LORD_COL] > 0.5) & ~lg
    shld = card[..., SHIELD_COL] > 0.05
    wav = (raw[..., I["w"]] > 0.5) & ~(raw[..., I["r"]] > 0)
    is_sn_tgt = (card[..., CAST_MISSILE_COL] > 0.5) & (card[..., RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4) & ~exp
    is_arch_bl = (bl_r > 0.0) & ~(card[..., DIRECT_COL] > 0.5) & ~exp

    log500 = math.log1p(500.0)
    sh_md = torch.expm1(card[..., 31].double() * log500).clamp(min=0.0)
    sh_ma = torch.expm1(card[..., 32].double() * log500).clamp(min=0.0)
    sh_hi_ap = (sh_ma / (sh_md + sh_ma).clamp(min=1e-6)) >= 0.65
    hi_arm_inf = (card[..., 16] >= 0.35 - 1e-4) & ~hp & ~exp & ~sm_lord
    mel_d = torch.expm1(card[..., 10].float() * log500).clamp(min=0.0)
    mel_ap = torch.expm1(card[..., 11].float() * log500).clamp(min=0.0)
    mel_bvi = (card[..., 13].float() * 50.0).clamp(min=0.0)
    hi_dps_unsh = (~shld) & (~exp) & (~hp) & (~sm_lord) & ((mel_d + 1.5 * mel_ap + 0.8 * mel_bvi) >= 36.0)

    if dist is None:
        x = raw[..., I["x"]].float()
        z = raw[..., I["z"]].float()
        dist = torch.sqrt((x[:, None, :] - x[:, :, None]) ** 2 + (z[:, None, :] - z[:, :, None]) ** 2)
    rng = raw[..., I["range"]].float().clamp(min=50.0)
    sc = 1.0 + 0.35 * (1.0 - (dist / rng[:, :, None]).clamp(0.0, 1.0))
    sc = torch.where(exp[:, None, :], sc * 0.55, sc)
    sc = torch.where(sm_lord[:, None, :], sc * 0.45, sc)
    sc = torch.where((shld & ~hp)[:, None, :], sc * 0.80, sc)
    sc = torch.where(sh_hi_ap[:, :, None] & hi_arm_inf[:, None, :], sc * 1.30, sc)
    sc = torch.where(hi_dps_unsh[:, None, :], sc * 1.15, sc)
    sc = torch.where((hp & ~exp)[:, None, :], sc * 2.10, sc)
    sc = torch.where(wt[:, None, :], sc * 1.25, sc)
    sc = torch.where(is_arch_bl[:, None, :], sc * 1.08, sc)
    sc = torch.where(is_sn_tgt[:, None, :], sc * 1.18, sc)
    sc = torch.where(wav[:, None, :], sc * 1.45, sc)
    return sc


def shooter_tac_rows(tac, B, N):
    """[B, N] long: active Tacticians row index `b * G + g` owning slot `i` (exact 1:1 parity with `_shooter_tac_row`,
    zero CPU<->GPU syncs): prefers `g=2` when `G >= 3 and active[b*G+2] & mine[b*G+2, i]`, else first active `g` where
    `active & mine`, else `-1` (never aliases foreign row `b*G + 2`!)."""
    B = int(B)
    N = int(N)
    G = int(tac.G)
    dev = tac.skill.device
    neg1 = torch.full((B, N), -1, dtype=torch.long, device=dev)
    active = getattr(tac, "active", None)
    mine = getattr(tac, "mine", None)
    if active is None or mine is None or N == 0 or G == 0:
        return neg1
    r_base = torch.arange(B, device=dev, dtype=torch.long)[:, None] * G  # [B, 1]
    act_mine = (active[:B * G, None] & mine[:B * G, :N]).view(B, G, N)   # [B, G, N]
    g_idx = torch.arange(G, device=dev, dtype=torch.long)[None, :, None]  # [1, G, 1]
    first_g = torch.where(act_mine, g_idx, G).amin(dim=1)                # [B, N]
    row = torch.where(first_g < G, r_base + first_g, neg1)
    if G >= 3:
        row = torch.where(act_mine[:, 2, :], r_base + 2, row)
    return row


def _shooter_tac_row(tac, b, i):
    """Find the active Tacticians row index `b * G + g` owning shooter slot `i`, or `-1` if unowned."""
    G = tac.G
    r_base = b * G
    active = getattr(tac, "active", None)
    mine = getattr(tac, "mine", None)
    if active is None or mine is None or G == 0:
        return -1
    if G >= 3 and bool(active[r_base + 2].item()) and bool(mine[r_base + 2, i].item()):
        return r_base + 2
    col = active[r_base:r_base + G] & mine[r_base:r_base + G, i]
    if bool(col.any()):
        return r_base + int(col.nonzero()[0, 0].item())
    return -1


class LosBlkState:
    """Tensor-backed LOS-block hysteresis state [B, N] (zero CPU<->GPU sync on hot path,
    duck-type compatible with legacy dict `{(b, i): (tgt, t0)}` for snapshots and tests)."""

    def __init__(self, B, N, device):
        self.B = int(B)
        self.N = int(N)
        self.tgt = torch.full((self.B, self.N), -1, dtype=torch.long, device=device)
        self.t0 = torch.zeros((self.B, self.N), dtype=torch.float64, device=device)

    @classmethod
    def from_dict(cls, d, B, N, device):
        st = cls(B, N, device)
        if d:
            bs, is_, tgts, t0s = [], [], [], []
            for (bi, si), (tg, ts) in d.items():
                bi_i, si_i = int(bi), int(si)
                if 0 <= bi_i < st.B and 0 <= si_i < st.N:
                    bs.append(bi_i)
                    is_.append(si_i)
                    tgts.append(int(tg))
                    t0s.append(float(ts))
            if bs:
                st.tgt[bs, is_] = torch.tensor(tgts, dtype=torch.long, device=device)
                st.t0[bs, is_] = torch.tensor(t0s, dtype=torch.float64, device=device)
        return st

    def __bool__(self):
        return bool((self.tgt >= 0).any().item())

    def __len__(self):
        return int((self.tgt >= 0).sum().item())

    def items(self):
        pairs = (self.tgt >= 0).nonzero(as_tuple=False).tolist()
        if not pairs:
            return []
        tgt_cpu = self.tgt.detach().cpu()
        t0_cpu = self.t0.detach().cpu()
        return [((b, i), (int(tgt_cpu[b, i]), float(t0_cpu[b, i]))) for b, i in pairs]

    def get(self, key, default=None):
        b, i = int(key[0]), int(key[1])
        if 0 <= b < self.B and 0 <= i < self.N:
            tg = int(self.tgt[b, i].item())
            if tg >= 0:
                return (tg, float(self.t0[b, i].item()))
        return default

    def pop(self, key, default=None):
        b, i = int(key[0]), int(key[1])
        if 0 <= b < self.B and 0 <= i < self.N:
            tg = int(self.tgt[b, i].item())
            if tg >= 0:
                ts = float(self.t0[b, i].item())
                self.tgt[b, i] = -1
                self.t0[b, i] = 0.0
                return (tg, ts)
        return default

    def __contains__(self, key):
        b, i = int(key[0]), int(key[1])
        if 0 <= b < self.B and 0 <= i < self.N:
            return bool((self.tgt[b, i] >= 0).item())
        return False

    def clear(self):
        self.tgt.fill_(-1)
        self.t0.zero_()


def apply_los_hysteresis(
    unit_legal,
    raw,
    card,
    tac,
    shooters,
    own_all,
    now,
    los_blk_state,
    block_s=CALM_LOS_BLOCK_S,
    cap_expendable=True,
    contextual_open=False,
    screen_open=False,
    cache=None,
):
    """Calm mode LOS flicker tolerance: if a shooter's current live target is still alive, standing, visible,
    in range, ammo > 0, and blast-safe, and ONLY blocked by direct-fire `line_closed_raw` for < `block_s` (8s)
    or drifted <= CALM_RANGE_HYST_M (12m) past range, keep it legal in `unit_legal` so 1-tick LOS flickers do not
    cause attack<->hold drops. NEVER restores targets masked out by cap_expendable / (a) small_lord /
    (b) direct-fire melee-FF / (c) shielded non-HP vs HP threat."""
    if tac is None or tac.G < 1 or shooters is None or unit_legal is None or los_blk_state is None:
        return unit_legal
    I = TR.I
    B, N = shooters.shape
    dev = raw.device
    if N == 0:
        return unit_legal
    now = float(now)
    use_cache = (
        cache is not None
        and cache.get("cap_expendable") == bool(cap_expendable)
        and cache.get("screen_open") == bool(screen_open)
    )
    if use_cache:
        direct = cache["direct"]
        dist = cache["dist"]
        stand = cache["stand"]
        vis = cache["vis"]
        rng = cache["rng"]
        ammo_ok = cache["ammo_ok"]
        melee = cache["melee"]
        unsafe = cache["unsafe"]
        eff_closed = cache["eff_closed"]
        terr_closed = cache.get("terr_closed")
        if cap_expendable:
            is_exp = cache["is_exp"]
            is_hp = cache["is_hp"]
            small_lord = cache["small_lord"]
            shld = cache["shld"]
            melee_ff = cache["melee_ff"]
        else:
            is_exp = is_hp = small_lord = shld = melee_ff = None
    else:
        direct = is_direct_fire(card)
        x = raw[..., I["x"]].float()
        z = raw[..., I["z"]].float()
        dist = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
        alive = raw[..., I["alive"]] > 0
        stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
        vis = raw[..., I["vis"]] > 0
        rng = raw[..., I["range"]].float()
        ammo_ok = raw[..., I["ammo"]].float() > 0
        melee = raw[..., I["m"]] > 0
        _, unsafe, gap_bl = blast_unsafe_targets(raw, card, shooters, own_all, return_gap=True)
        closed = line_closed_raw(raw, own_all, card=card if cap_expendable else None)
        if cap_expendable:
            large_tgt = is_large_unit(card)
            eff_closed = closed & ~large_tgt[:, None, :]
            is_exp = card[..., EXPENDABLE_COL] > 0.5
            is_hp = high_priority_threats(card) & ~is_exp
            small_lord = is_small_lord(card)
            shld = card[..., SHIELD_COL] > 0.05
            melee_ff = (
                direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=screen_open, gap=gap_bl)
                if bool((shooters & direct).any())
                else None
            )
        else:
            eff_closed = closed
            is_exp = is_hp = small_lord = shld = melee_ff = None
        terr_closed = None

    if N == 0:
        return unit_legal

    r2 = shooter_tac_rows(tac, B, N)                                     # [B, N]
    r2_safe = r2.clamp(min=0)
    i_idx = torch.arange(N, device=dev, dtype=torch.long)[None, :].expand(B, N)
    sk_cur = tac.skill[r2_safe, i_idx]                                   # [B, N]
    t_cur = tac.tgt[r2_safe, i_idx]                                      # [B, N]
    has_cur = shooters & (r2 >= 0) & (sk_cur == SC.ATTACK) & (t_cur >= 0) & (t_cur < N)
    tc = t_cur.clamp(0, N - 1)
    already_leg = unit_legal.gather(2, tc[..., None])[..., 0]
    cand = has_cur & ~already_leg

    # NEVER restore targets masked out by (a) small_lord, (b) direct-fire melee-FF,
    # (c) shielded non-HP vs HP threat, or (d) cap_expendable when a valid target exists!
    if cap_expendable:
        has_any_leg = unit_legal.any(dim=2)                              # [B, N]
        forbid = torch.zeros_like(cand)
        if not screen_open:
            sm_cur = small_lord.gather(1, tc)
            has_non_sm = (unit_legal & ~small_lord[:, None, :]).any(dim=2)
            forbid = forbid | (sm_cur & has_non_sm)
        if melee_ff is not None:
            mff_cur = melee_ff.gather(1, tc)
            has_non_mff = (unit_legal & ~melee_ff[:, None, :]).any(dim=2)
            forbid = forbid | (direct & mff_cur & has_non_mff)
        if not contextual_open:
            hp_unexp = is_hp & ~small_lord
            shld_cur = shld.gather(1, tc)
            hp_cur = is_hp.gather(1, tc)
            has_hp_leg = (unit_legal & hp_unexp[:, None, :]).any(dim=2)
            forbid = forbid | (shld_cur & ~hp_cur & has_hp_leg)
            exp_cur = is_exp.gather(1, tc)
            has_non_exp = (unit_legal & ~is_exp[:, None, :]).any(dim=2)
            forbid = forbid | (exp_cur & has_non_exp)
        cand = cand & ~(has_any_leg & forbid)

    sh_base_ok = stand & ~melee & ammo_ok
    unsafe_cur = unsafe.gather(2, tc[..., None])[..., 0]
    if terr_closed is not None:
        terr_cur = direct & terr_closed.gather(2, tc[..., None])[..., 0]
    else:
        terr_cur = torch.zeros_like(unsafe_cur)
    mr_ok = cache.get("min_range_ok") if isinstance(cache, dict) else None
    mr_cur = True if mr_ok is None else mr_ok.gather(2, tc[..., None])[..., 0]
    t_valid = stand.gather(1, tc) & vis.gather(1, tc) & ~unsafe_cur & ~terr_cur & mr_cur
    ok_base = cand & sh_base_ok & t_valid

    # Match legacy Python `math.hypot` double precision at the exact `rng + 12.0` hysteresis boundary
    x64 = raw[..., I["x"]].double()
    z64 = raw[..., I["z"]].double()
    d_it = torch.hypot(x64.gather(1, tc) - x64, z64.gather(1, tc) - z64)
    rng64 = rng.double()
    is_closed = direct & eff_closed.gather(2, tc[..., None])[..., 0]
    range_hyst = ok_base & (~is_closed) & (d_it > rng64) & (d_it <= (rng64 + CALM_RANGE_HYST_M))
    los_hyst = ok_base & is_closed & (d_it <= (rng64 + CALM_RANGE_HYST_M))

    is_tensor_state = isinstance(los_blk_state, LosBlkState)
    if is_tensor_state:
        prev_tgt = los_blk_state.tgt
        prev_t0 = los_blk_state.t0
    else:
        prev_tgt = torch.full((B, N), -1, dtype=torch.long, device=dev)
        prev_t0 = torch.zeros((B, N), dtype=torch.float64, device=dev)
        if los_blk_state:
            bs, is_, tgts, t0s = [], [], [], []
            for (bi, si), (tg, ts) in los_blk_state.items():
                bi_i, si_i = int(bi), int(si)
                if 0 <= bi_i < B and 0 <= si_i < N:
                    bs.append(bi_i)
                    is_.append(si_i)
                    tgts.append(int(tg))
                    t0s.append(float(ts))
            if bs:
                prev_tgt[bs, is_] = torch.tensor(tgts, dtype=torch.long, device=dev)
                prev_t0[bs, is_] = torch.tensor(t0s, dtype=torch.float64, device=dev)

    same_prev = los_hyst & (prev_tgt == t_cur)
    eff_t0 = torch.where(same_prev, prev_t0, torch.full_like(prev_t0, now))

    if is_tensor_state:
        # Pure GPU update (zero syncs): keep non-visited (~shooters) untouched, clear visited ~los_hyst, update los_hyst
        new_tgt = torch.where(los_hyst, t_cur, torch.where(shooters, torch.full_like(prev_tgt, -1), prev_tgt))
        new_t0 = torch.where(los_hyst, eff_t0, torch.where(shooters, torch.zeros_like(prev_t0), prev_t0))
        los_blk_state.tgt.copy_(new_tgt)
        los_blk_state.t0.copy_(new_t0)
    else:
        # Backward-compatible dict update (leaves non-visited keys untouched)
        if los_blk_state:
            sh_cpu = shooters.detach().cpu()
            lh_cpu = los_hyst.detach().cpu()
            for key in list(los_blk_state.keys()):
                bi_i, si_i = int(key[0]), int(key[1])
                if 0 <= bi_i < B and 0 <= si_i < N and bool(sh_cpu[bi_i, si_i]) and not bool(lh_cpu[bi_i, si_i]):
                    los_blk_state.pop(key, None)
        lh_pairs = los_hyst.nonzero(as_tuple=False).tolist()
        if lh_pairs:
            tc_cpu = t_cur.detach().cpu()
            t0_cpu = eff_t0.detach().cpu()
            for bi_i, si_i in lh_pairs:
                los_blk_state[(bi_i, si_i)] = (int(tc_cpu[bi_i, si_i]), float(t0_cpu[bi_i, si_i]))

    restore = range_hyst | (los_hyst & ((now - eff_t0) < float(block_s)))
    out = unit_legal.clone()
    out.scatter_(2, tc[..., None], out.gather(2, tc[..., None]) | restore[..., None])
    return out


def unlock_shooter_reeval(
    tac,
    raw,
    card,
    shooters,
    unit_legal,
    now,
    min_age_s=REEVAL_AGE_S,
    calm=False,
    out_saved=None,
    contextual_open=False,
    ctx_reeval_s=10.0,
    saved_out=None,
    cache=None,
    return_count=True,
):
    """Controlled Group 2 shooter target re-evaluation (breaking the permanent ~fx.striking lock on trash):
    Clears stale/low-priority shooter targets in `tac` BEFORE TacticNet ticks so `head_free(fx)` unlocks
    and TacticNet itself re-aims onto high-priority threats (monsters, monstrous inf, fast flankers, snipers)
    or unshielded targets! Zero forced targets — purely unlocks `~fx.striking`.

    When `calm=True` (Wave 2 Calm Shooter Hysteresis):
      - Holds a valid live target in range & LOS for at least `CALM_HOLD_S` (12 s) UNLESS:
          (a) a legal wavering enemy (`TS-2`) exists while current target is not wavering, OR
          (b) a high-priority threat enters range while shooting an expendable/low-prio target AND
              new target score >= 1.35x current!
      - Records unlocked targets in `out_saved[(b, i)]` (legacy dict) and/or `saved_out` (GPU tensor dict)
        so caller restores them if TacticNet chooses KEEP (preventing 1-tick attack->hold->attack drops)."""
    if tac is None or tac.G < 1 or shooters is None or unit_legal is None:
        return 0
    I = TR.I
    B, N = shooters.shape
    G = int(tac.G)
    if N == 0:
        return 0
    dev = raw.device
    now = float(now)
    hold_age_s = CALM_HOLD_S if calm else float(min_age_s)

    if cache is not None and cache.get("is_exp") is not None:
        exp_all = cache["is_exp"]
        hp_all = cache["is_hp"]                                          # already high_priority_threats & ~is_exp
        shld_all = cache["shld"]
        dist_c = cache.get("dist")
    else:
        exp_all = card[..., EXPENDABLE_COL] > 0.5
        hp_all = high_priority_threats(card) & ~exp_all
        shld_all = card[..., SHIELD_COL] > 0.05
        dist_c = cache.get("dist") if cache is not None else None
    wav_all = (raw[..., I["w"]] > 0.5) & ~(raw[..., I["r"]] > 0)

    r2 = shooter_tac_rows(tac, B, N)                                     # [B, N]
    r2_safe = r2.clamp(min=0)
    i_idx = torch.arange(N, device=dev, dtype=torch.long)[None, :].expand(B, N)
    sk_cur = tac.skill[r2_safe, i_idx]                                   # [B, N]
    t_cur = tac.tgt[r2_safe, i_idx]                                      # [B, N]
    born_cur = tac.born[r2_safe, i_idx]                                  # [B, N]
    need_side = (out_saved is not None) or (saved_out is not None)
    side_cur = tac.side[r2_safe, i_idx] if need_side else None

    has_leg = unit_legal.any(dim=2)                                      # [B, N]
    cand = shooters & (r2 >= 0) & (sk_cur == SC.ATTACK) & (t_cur >= 0) & (t_cur < N) & has_leg
    tc = t_cur.clamp(0, N - 1)
    age = now - born_cur.double()                                        # [B, N] float64 matches Python float

    cur_is_hp = hp_all.gather(1, tc)
    cur_is_exp = exp_all.gather(1, tc)
    cur_is_shld = shld_all.gather(1, tc)
    hp_leg = unit_legal & hp_all[:, None, :]                             # [B, N, N]
    has_hp = hp_leg.any(dim=2)                                           # [B, N]

    if calm:
        cur_leg = unit_legal.gather(2, tc[..., None])[..., 0]
        j_idx = torch.arange(N, device=dev, dtype=torch.long)[None, None, :]
        other_leg = unit_legal & (j_idx != tc[:, :, None])               # [B, N, N]
        cand_c = cand & cur_leg & other_leg.any(dim=2)

        scores = _calm_target_scores_batch(raw, card, dist=dist_c)       # [B, N, N]
        cur_sc = scores.gather(2, tc[..., None])[..., 0]                 # [B, N]
        cur_is_wav = wav_all.gather(1, tc)
        wav_other = other_leg & wav_all[:, None, :]
        hp_other = other_leg & hp_all[:, None, :]
        has_wav_other = wav_other.any(dim=2)
        has_hp_other = hp_other.any(dim=2)

        # Exact if / elif / elif priority tree: wavering -> hp_other (1.35x) -> age >= hold_age_s (1.35x)
        neg_inf = torch.full_like(scores, float("-inf"))
        br1 = (~cur_is_wav) & has_wav_other
        br2_enter = (~br1) & (~cur_is_hp) & has_hp_other
        best_hp_sc = torch.where(hp_other, scores, neg_inf).amax(dim=2)
        br2 = br2_enter & (best_hp_sc.double() >= (CALM_SCORE_RATIO * cur_sc.double()))
        br3_enter = (~br1) & (~br2_enter) & (age >= hold_age_s)
        best_other_sc = torch.where(other_leg, scores, neg_inf).amax(dim=2)
        br3 = br3_enter & (best_other_sc.double() >= (CALM_SCORE_RATIO * cur_sc.double()))
        # Independent contextual_open age gate (never swallowed by hp_other branch!)
        br4 = (age >= float(ctx_reeval_s)) if contextual_open else torch.zeros_like(br1)
        should_unlock = cand_c & (br1 | br2 | br3 | br4)
    else:
        # Legacy behavior (exact V_shoot parity when calm=False)
        br1 = (~cur_is_hp) & has_hp
        br2_enter = (~br1) & (age >= hold_age_s) & (cur_is_exp | cur_is_shld)
        better = unit_legal & (~exp_all[:, None, :]) & ((~shld_all | hp_all)[:, None, :])
        br2 = br2_enter & better.any(dim=2)
        br3_enter = (~br1) & (~br2_enter) & (age >= hold_age_s) & cur_is_hp & has_hp
        x64 = raw[..., I["x"]].double()
        z64 = raw[..., I["z"]].double()
        dist64 = torch.hypot(x64[:, :, None] - x64[:, None, :], z64[:, :, None] - z64[:, None, :])
        d_cur = dist64.gather(2, tc[..., None])[..., 0]
        d_hp = torch.where(hp_leg, dist64, torch.full_like(dist64, float("inf"))).amin(dim=2)
        br3 = br3_enter & ((d_hp + 25.0) < d_cur)
        should_unlock = cand & (br1 | br2 | br3)

    # Collision-free in-place update on tac.tgt and tac.skill (zero CPU<->GPU syncs)
    g_local = (r2 - torch.arange(B, device=dev, dtype=torch.long)[:, None] * G).clamp(min=0, max=max(G - 1, 0))
    g_idx = torch.arange(G, device=dev, dtype=torch.long)[None, :, None]
    unlock_3d = should_unlock[:, None, :] & (g_idx == g_local[:, None, :])  # [B, G, N]
    unlock_2d = unlock_3d.reshape(B * G, N)
    tac.tgt[:] = torch.where(unlock_2d, torch.full_like(tac.tgt, -1), tac.tgt)
    tac.skill[:] = torch.where(unlock_2d, torch.full_like(tac.skill, SC.HOLD), tac.skill)

    if saved_out is not None:
        saved_out["mask"] = should_unlock
        saved_out["row"] = r2
        saved_out["sk"] = sk_cur
        saved_out["tgt"] = t_cur
        saved_out["side"] = side_cur
        saved_out["born"] = born_cur
        saved_out["unlock_3d"] = unlock_3d

    if out_saved is not None:
        pairs = should_unlock.nonzero(as_tuple=False).tolist()
        if pairs:
            sk_cpu = sk_cur.detach().cpu()
            tg_cpu = t_cur.detach().cpu()
            sd_cpu = side_cur.detach().cpu()
            bn_cpu = born_cur.detach().cpu()
            for b_i, s_i in pairs:
                out_saved[(b_i, s_i)] = (
                    int(sk_cpu[b_i, s_i]),
                    int(tg_cpu[b_i, s_i]),
                    int(sd_cpu[b_i, s_i]),
                    float(bn_cpu[b_i, s_i]),
                )

    return int(should_unlock.sum().item()) if return_count else 0


def _raw_rows(v, col):
    fx = v.fx
    x = v.raw[..., TR.I[col]].float()
    return torch.where(fx.slot >= 0, x.gather(1, fx.slot.clamp(min=0)), torch.zeros_like(fx.s))


def wavering_rows(v):
    """[R, K] bool: valid standing enemy rows that are wavering (w > 0, r == 0, s == 0)."""
    fx = v.fx
    w = _raw_rows(v, "w") > 0.5
    s = _raw_rows(v, "s") > 0.5
    return fx.valid & w & ~fx.r & ~s


def pick_walk(v):
    """Unified stateless shooter teacher over v (grp 2) in slot order:
    returns (k_out [R, G] chosen row or -1, cause_kind [R, G] 0=none 1=focus 2=waver, tie [R, G] bool,
    head [R, G] bool)."""
    from net.tactic import heads as HD
    fx = v.fx
    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device
    head = HD.head_free(fx)
    wav = wavering_rows(v)                                               # [R, K]
    w = OR.Walk(fx)
    k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
    ckind = torch.zeros((R, G), dtype=torch.long, device=dev)
    tie_out = torch.zeros((R, G), dtype=torch.bool, device=dev)
    inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
    for g in range(G):
        op = w.open(g)                                                   # [R, K]
        dist = fx.g_dist[:, g].double()
        cnt = w.count.double()                                           # [R, K]
        # 1. Focus: open targets with count > 0 -> maximize count, tiebreak min dist
        foc = op & (cnt > 0.5)
        has_f = foc.any(1)
        f_score = torch.where(foc, -cnt * 1e6 + dist + fx.slot.double() * 1e-6, inf)
        kf = f_score.argmin(1)
        # tie check for focus (two targets with equal max count and dist within TIE_M)
        f2 = f_score.clone()
        f2.scatter_(1, kf[:, None], float("inf"))
        f_tie = has_f & ((f2.amin(1) - f_score.gather(1, kf[:, None])[:, 0]) < TIE_M)
        # 2. Wavering: when no focus target, nearest open wavering target
        wv = op & wav & ~has_f[:, None]
        has_w = wv.any(1)
        w_score = torch.where(wv, dist + fx.slot.double() * 1e-6, inf)
        kw = w_score.argmin(1)
        w2 = w_score.clone()
        w2.scatter_(1, kw[:, None], float("inf"))
        w_tie = has_w & ((w2.amin(1) - w_score.gather(1, kw[:, None])[:, 0]) < TIE_M)
        # combine
        kg = torch.where(has_f, kf, torch.where(has_w, kw, torch.full_like(kf, -1)))
        ck = torch.where(has_f, torch.ones_like(kf), torch.where(has_w, torch.full_like(kf, 2), torch.zeros_like(kf)))
        tg = torch.where(has_f, f_tie, torch.where(has_w, w_tie, torch.zeros_like(f_tie)))
        active = head[:, g]
        kg = torch.where(active, kg, torch.full_like(kg, -1))
        ck = torch.where(active, ck, torch.zeros_like(ck))
        tg = active & tg
        k_out[:, g] = kg
        ckind[:, g] = ck
        tie_out[:, g] = tg
        on = active & (kg >= 0)
        if bool(on.any()):
            w.give(g, kg.clamp(min=0), on)
    return k_out, ckind, tie_out, head


class SR:
    """Unified stateless shooter teacher (Focus -> Wavering -> KEEP)."""
    name = "SR"
    needs_input = False

    def __init__(self):
        self.allow = (SC.HOLD, SC.ATTACK)
        self.last_tags = None

    def __call__(self, v):
        from net.tactic import pin as PN
        fx = v.fx
        fr = v.frames()
        kk, ckind, tie, head = pick_walk(v)
        att = kk >= 0
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
        # idle stays HOLD (never COUNTER for shooters)
        skill = torch.where(fx.able & (tgt < 0) & (skill != SC.HOLD), torch.full_like(skill, SC.HOLD), skill)
        self.last_tags = {"cause": ckind, "tie": tie, "head": head, "k": kk}
        return PN._out(v, fr, skill, tgt, side)


def labels(v, lab):
    """Training tags T for ShardBuffer on a shooter group tick (matches imitate.NetBuffer schema)."""
    from net.tactic import tags as TG
    fx = v.fx
    kk, ckind, tie, head = pick_walk(v)
    att = head & (kk >= 0)
    k = torch.where(att, kk, torch.full_like(kk, -1))
    z = torch.zeros_like(head)
    return {
        "head_free": head,
        "attack": att,
        "k": k,
        "trivial": z,
        "dropped": head & tie,
        "dc_label": z,
        "dc_thr": z,
        "dc_band": z,
        "kinds": {n: z for n in TG.KINDS},
        "tags": {"near2": z},
        "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
    }


def make_record(driver, hook=None):
    """tags.Record wrapper for the shooter group (grp 2)."""
    from net.tactic import tags as TGS

    class SRecord(TGS.Record):
        def __init__(self):
            super().__init__(driver, SR(), hook=hook)

        def __call__(self, v):
            out = self.main(v)
            lab = out if self.main is self.lab else self.lab(v)
            T = labels(v, lab)
            if self.hook is not None:
                v.driver_out = out
                self.hook(v, lab, T)
            now = int(round(float(v.now)))
            for r, g in T["attack"].nonzero().tolist():
                self.labels.append({"b": int(v.idx[r]), "sec": now, "slot": int(v.fx.my[r, g]),
                                    "target": int(lab["target"][r, g]), "dropped": bool(T["dropped"][r, g])})
            return out

        @property
        def last(self):
            return getattr(self.main, "last", None)

    return SRecord()


# ------------------------------------------------------------------ Exam telemetry & episode metrics
TICK_COLS = ("b", "sec", "g", "slot", "head", "cause_kind", "t_tgt", "p_tgt", "p_new", "n_open", "ammo", "melee")


class ShootWatch:
    """Thin wrapper over stage0.watch.PinWatch that records shooter group (grp 2) tactic ticks, strict target-matched
    execution, legal focus seed injection, and all-tick empty-ammo melee charge monitoring."""

    def __init__(self, P, gcfg, chain=None, seed_orders=None, **kw):
        from net.stage0 import watch as W
        self._w = W.PinWatch(P, gcfg, chain=chain, **kw)
        self.chain = chain
        self.seed_orders = seed_orders or {}      # {battle_idx: (preferred_sh_slot, preferred_en_slot)}
        self.actual_seeds = {}                    # {battle_idx: (injected_sh_slot, injected_en_slot)}
        self.seeded = False
        self.sticks = []                          # list of [K_rows, len(TICK_COLS)] tensors
        self.shot_sec = []                        # per-second (t, ammo, fire, melee, target, aim_tgt)
        self._seen_vr = None
        self._prev_melee = None
        self.ammo_charge_sim = None               # [B] long: all-tick empty-ammo melee attacks out of melee

    def __getattr__(self, name):
        return getattr(self._w, name)

    def _inject_seed_orders(self, st, vr=None):
        """After tick 0 apply, inject a verified-legal focus ATTACK order on one shooter in grp 2 such that the target
        is legal for BOTH the seeded shooter AND at least one other free shooter in grp 2 (Astra finding 2)."""
        if self.seeded or not self.seed_orders:
            return
        wrap = getattr(self.chain, "wrap", None)
        if wrap is None or not wrap.applied or wrap.tac is None:
            return
        tac = wrap.tac
        B, G = tac.B, tac.G
        if G < 3:
            return
        # Build battle -> row map from tick-0 view_ranged legality (fx.unit_legal & fx.valid)
        leg_by_b = {}
        if vr is not None:
            fx = vr["view"].fx
            bi = vr["bi"]
            ul = fx.unit_legal
            for r in range(fx.R):
                b = int(bi[r])
                # [Gm, K] bool legal for each shooter g and enemy row k
                lg = fx.valid[r][None, :] & (fx.my[r] >= 0)[:, None] & fx.able[r][:, None]
                if ul is not None:
                    lg = lg & ul[r]
                leg_by_b[b] = (fx.my[r], fx.slot[r], lg, fx.g_dist[r])
        for b, (sh_pref, en_pref) in self.seed_orders.items():
            if b >= B:
                continue
            r_row = b * G + 2
            chosen = None
            if b in leg_by_b:
                my_r, sl_r, lg, g_dist = leg_by_b[b]
                my_list = my_r.tolist()
                sl_list = sl_r.tolist()
                # Check if preferred (sh_pref, en_pref) is legal for sh_pref AND >= 1 other free shooter
                if sh_pref in my_list and en_pref in sl_list:
                    gp = my_list.index(sh_pref)
                    kp = sl_list.index(en_pref)
                    if bool(lg[gp, kp]) and int(lg[:, kp].sum().item()) >= 2:
                        chosen = (sh_pref, en_pref)
                if chosen is None:
                    # Fallback: pick the farthest enemy row k legal for >= 2 shooters in grp 2
                    cnt_k = lg.sum(0)
                    cand_k = (cnt_k >= 2).nonzero()[:, 0].tolist()
                    if cand_k:
                        mean_d = g_dist.mean(0)
                        best_k = max(cand_k, key=lambda kk: float(mean_d[kk]))
                        legal_gs = lg[:, best_k].nonzero()[:, 0].tolist()
                        best_g = my_list.index(sh_pref) if (sh_pref in my_list and my_list.index(sh_pref) in legal_gs) else legal_gs[0]
                        chosen = (int(my_r[best_g]), int(sl_r[best_k]))
            elif bool(tac.mine[r_row, sh_pref]):
                chosen = (int(sh_pref), int(en_pref))
            if chosen is not None:
                sh_sl, en_sl = chosen
                if bool(tac.mine[r_row, sh_sl]):
                    tac.skill[r_row, sh_sl] = SC.ATTACK
                    tac.tgt[r_row, sh_sl] = int(en_sl)
                    tac.side[r_row, sh_sl] = OR.AXIS
                    tac.born[r_row, sh_sl] = 0.0
                    self.actual_seeds[b] = (int(sh_sl), int(en_sl))
        if getattr(self.chain, "units", None) is not None:
            self.chain.units.write(tac)
        self.seeded = True

    def __call__(self, sec, st):
        from sim import orders as O
        self._w(sec, st)
        u = st.u
        t = float(st.t.float().max())
        ammo = (u["a"] / u["ammo0"].clamp(min=1)).cpu()
        fire = u["fire"].bool().cpu() if "fire" in u else torch.zeros_like(ammo, dtype=torch.bool)
        melee = u["m"].bool().cpu()
        tgt = u["target"].long().cpu() if "target" in u else torch.full_like(melee, -1, dtype=torch.long)
        aim_tgt = u["aim_tgt"].long().cpu() if "aim_tgt" in u else tgt
        self.shot_sec.append((t, ammo, fire, melee, tgt, aim_tgt))
        # All-tick AMMO_CHARGE check: any own ranged unit with ammo <= 0, alive, standing, out of melee executing ATTACK
        if self.ammo_charge_sim is None:
            self.ammo_charge_sim = torch.zeros(st.B, dtype=torch.long)
            self._prev_melee = u["m"].bool().clone()
            self._prev_empty = (u["a"] <= 0).clone()
        live = ~st.done[:, None]
        own_rng = (u["side"] == 1) & (u["range"] > 0) & (u["men"] > 0) & ~u["gone"] & ~u["r"]
        empty = u["a"] <= 0
        out_m = ~u["m"].bool() & ~self._prev_melee
        exec_att = (u["order_kind"] == O.ATTACK) if "order_kind" in u else torch.zeros_like(own_rng)
        if getattr(self.chain, "units", None) is not None and getattr(self.chain.units, "intended", None) is not None:
            exec_att = exec_att | (self.chain.units.intended.kind == O.ATTACK)
        bad_charge = live & own_rng & empty & self._prev_empty & out_m & exec_att
        self.ammo_charge_sim += bad_charge.long().sum(1).cpu()
        self._prev_melee = u["m"].bool().clone()
        self._prev_empty = empty.clone()
        wrap = getattr(self.chain, "wrap", None)
        vr_now = None
        if wrap is not None and wrap.tac is not None:
            vr = getattr(wrap.tac, "view_ranged", None)
            if vr is not None and vr is not self._seen_vr:
                self._seen_vr = vr
                vr_now = vr
                self._log_tick(vr, st.done)
        self._inject_seed_orders(st, vr=vr_now)

    def _log_tick(self, vr, done=None):
        v = vr["view"]
        fx = v.fx
        kk, ckind, _, head = pick_walk(v)
        t_slot = fx.slot_of_row(kk)
        p_tgt = vr["tgt"]
        p_new = vr["new_attack"]
        bi = vr["bi"]
        w = OR.Walk(fx)
        n_open = torch.stack([w.open(g).sum(1) for g in range(fx.G)], 1)
        ammo_r = _raw_rows(v, "ammo")
        rows = []
        for r in range(fx.R):
            b = int(bi[r])
            if done is not None and bool(done[b]):
                continue
            for g in range(fx.G):
                sl = int(fx.my[r, g])
                if sl < 0:
                    continue
                if not bool(head[r, g]) and not bool(p_new[r, g]):
                    continue
                gr = int(fx.g_row[r, g])
                am = float(ammo_r[r, gr]) if gr >= 0 else 0.0
                rows.append([
                    b, float(v.now), g, sl, int(head[r, g]), int(ckind[r, g]),
                    int(t_slot[r, g]), int(p_tgt[r, g]), int(p_new[r, g]),
                    int(n_open[r, g]), am, int(fx.g_m[r, g]),
                ])
        if rows:
            self.sticks.append(torch.tensor(rows, dtype=torch.float32))


def episode(ticks, shot_sec, spec, actual_seed=None, sim_ammo_charge=0):
    """Score one battle's shooter ticks -> dict of behavioural episode outcomes with strict per-kind attribution:
      - SF:  focus cause ONLY (non-seeded free shooters targeting actual seeded target_slot).
      - SW:  wavering cause ONLY (free shooters targeting SW's wavering target_slot).
      - SFN / SWN: quiet twins ONLY (never enter MAKES_FOCUS / MAKES_WAVER / EXECUTES).
      - EXECUTES: strict target-matched firing/ammo drop against the ordered target_slot within 20 s.
      - AMMO_CHARGE: tactic empty-ammo orders + all-tick sim empty-ammo melee attacks out of melee.
    """
    sh = spec.get("shoot") or {}
    kind = sh.get("kind", "G")
    out = {
        "kind": kind, "held": sh.get("held"),
        "ammo_charge": int(sim_ammo_charge), "n_ticks": 0 if ticks is None else int(ticks.shape[0]),
        "cause": 0, "makes": None, "quiet_false": None, "executes": None,
    }
    if ticks is None or ticks.numel() == 0:
        return out
    tick_ac = int(((ticks[:, 10] <= 1e-6) & (ticks[:, 8] > 0.5)).sum().item())
    out["ammo_charge"] = tick_ac + int(sim_ammo_charge)
    nc_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] < 0.5) & (ticks[:, 9] >= 2)]
    if nc_rows.shape[0] > 0:
        out["quiet_false"] = 1.0 if bool((nc_rows[:, 8] > 0.5).any().item()) else 0.0
    # Quiet twins NEVER enter MAKES / MAKES_FOCUS / MAKES_WAVER / EXECUTES
    if kind in ("SFN", "SWN"):
        return out
    if kind == "SF":
        seed_sh = int(actual_seed[0]) if actual_seed is not None else (int(sh["seed_order"][0]) if sh.get("seed_order") else -1)
        tgt_slot = int(actual_seed[1]) if actual_seed is not None else sh.get("target_slot")
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == 1) & (ticks[:, 3] != seed_sh)]
        if tgt_slot is not None:
            c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        out["cause"] = 1
    elif kind == "SW":
        tgt_slot = sh.get("target_slot")
        # In SW, shooter #0 gets cause_kind==2 (waver) and later shooters in the same tick get 1 via w.give on the
        # same wavering target_slot; anchor to ticks where the wavering cause is active (cause_kind==2 exists on tick)
        w2 = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == 2)]
        if tgt_slot is not None:
            w2 = w2[w2[:, 6] == int(tgt_slot)]
        if w2.shape[0] > 0:
            t_wav0 = float(w2[0, 1].item())
            c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 1] == t_wav0) & (ticks[:, 5] > 0.5)]
            if tgt_slot is not None:
                c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        else:
            c_rows = ticks[:0]
        out["cause"] = 2
    else:
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] > 0.5)]
        out["cause"] = int(c_rows[0, 5].item()) if c_rows.shape[0] > 0 else 0

    if c_rows.shape[0] > 0:
        slots = sorted(set(int(x) for x in c_rows[:, 3].tolist()))
        hits = exec_hits = total = 0
        for sl in slots:
            st_sl = ticks[ticks[:, 3] == sl]
            cs = c_rows[c_rows[:, 3] == sl]
            if cs.shape[0] == 0:
                continue
            t0 = float(cs[0, 1].item())
            t_tgt0 = int(cs[0, 6].item())
            # premature attack strictly before t0 on a no-cause tick
            prem = st_sl[(st_sl[:, 1] < t0 - 0.1) & (st_sl[:, 8] > 0.5) & (st_sl[:, 5] < 0.5)]
            win = st_sl[(st_sl[:, 1] >= t0 - 0.1) & (st_sl[:, 1] <= t0 + STEP_S + 0.1) & (st_sl[:, 8] > 0.5)]
            ok = (prem.shape[0] == 0) and (win.shape[0] > 0) and (int(win[0, 7].item()) == t_tgt0)
            total += 1
            if ok:
                hits += 1
                t_ord = float(win[0, 1].item())
                # Strict EXECUTES: target-matched firing or ammo drop against t_tgt0 within 20 s
                fired = False
                if shot_sec:
                    prev_a = None
                    prev_on = False
                    for rec in shot_sec:
                        ts, am, fi, ml = rec[0], rec[1], rec[2], rec[3]
                        tg = rec[4] if len(rec) > 4 else None
                        aim = rec[5] if len(rec) > 5 else tg
                        if ts < t_ord - 0.5:
                            continue
                        if ts > t_ord + 20.0:
                            break
                        cur_a = float(am[sl])
                        dropped = (prev_a is not None) and (cur_a < prev_a - 1e-4)
                        if tg is not None:
                            t_cur, a_cur = int(tg[sl]), int(aim[sl])
                            cur_on = (t_cur == t_tgt0) or (a_cur == t_tgt0)
                            cur_other = (t_cur >= 0 and t_cur != t_tgt0) and (a_cur != t_tgt0)
                            if (cur_on and (bool(fi[sl]) or dropped)) or (prev_on and dropped and not cur_other):
                                fired = True
                                break
                            prev_on = cur_on
                        else:
                            if bool(fi[sl]) or dropped:
                                fired = True
                                break
                        prev_a = cur_a
                if fired:
                    exec_hits += 1
        if total > 0:
            out["makes"] = hits / total
            out["executes"] = exec_hits / total
    return out


def _stat(xs):
    n = len(xs)
    if n == 0:
        return {"share": None, "err": None, "n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1)) if n > 1 else 0.0
    return {"share": round(m, 4), "err": round(2.0 * sd / math.sqrt(n), 4), "n": n}


def table(eps):
    """Aggregate episode dicts into a compact metric summary with strict per-kind attribution."""
    foc = [e["makes"] for e in eps if e["kind"] == "SF" and e["makes"] is not None]
    wav = [e["makes"] for e in eps if e["kind"] == "SW" and e["makes"] is not None]
    all_m = [e["makes"] for e in eps if e["kind"] in ("SF", "SW") and e["makes"] is not None]
    exe = [e["executes"] for e in eps if e["kind"] in ("SF", "SW") and e["executes"] is not None]
    qui = [e["quiet_false"] for e in eps if e["quiet_false"] is not None and e["kind"] in ("SFN", "SWN")]
    qui_all = [e["quiet_false"] for e in eps if e["quiet_false"] is not None]
    ac = sum(e.get("ammo_charge", 0) for e in eps)
    return {
        "MAKES": _stat(all_m),
        "MAKES_FOCUS": _stat(foc),
        "MAKES_WAVER": _stat(wav),
        "EXECUTES": _stat(exe),
        "QUIET_TWINS": _stat(qui),
        "QUIET_ALL": _stat(qui_all),
        "AMMO_CHARGE": ac,
        "n_battles": len(eps),
    }
