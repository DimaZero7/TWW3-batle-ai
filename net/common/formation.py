"""Shared Positional Formation Geometry (pure Python, torch-free, identical for Sim & Bridge).

Implements Wave 2 positional deployment geometry (100% passport-driven, zero hardcoded unit names):
  1. Oblique Order (`OBLIQUE_LEFT`, `OBLIQUE_RIGHT`):
     - Refused wing (`max(2, n1 // 3)` shielded spears/swords) pulled `-32 m` back and shifted `+6 m`
       inward so its inner edge overlaps the hinge by `>= 4 m` (ZERO step gap!).
     - Center hinge (`1` spear/halberd at `f = -12 m`).
     - Strike wing Row 1 (unshielded high-AP greatswords promoted to Row 1 at `f = 0 m`) + ALL Row 2
       melee tucked behind the strike wing at `f = -32 m` + 1 flank hammer half-step outside strike wing.
     - Direct-fire handgunners placed in the hinge pocket angled `12 deg` toward the refused wing.
     - Arching shooters centered behind hinge + strike wing (`+0.20 * W`).
     - Anchor slide: when `anchor >= 0.5` on the refused flank, slides formation so wing tip sits `8-15 m`
       from the anchor edge (and shifts escorts to the open wing).
  2. 18 m Direct-Fire Firing Corridors (Mini-Chevron):
     - Active on `HOLD_CREST_*`, `REVERSE_SLOPE_*`, `OBLIQUE_*`, `CLOSE_TO_MIDRANGE`, AND `ASSAULT`
       whenever direct-fire shooters exist!
     - Opens `k = min(n_direct, max(1, (n1 - 1) // 2))` clean `18 m` edge-to-edge corridors in Row 1,
       places direct-fire shooters `24 m` behind each corridor throat, vacates Row 2 melee slots behind
       corridors (moving them to flank/strike support), and angles flanking Row 1 melee `9 deg` inward.
     - For `<= 2` direct shooters when no center corridor fits, places them as angled flank bastions (`15 deg`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CORRIDOR_GAP_M = 18.0
CORRIDOR_MIN_GAP_M = 16.0
CORRIDOR_ANGLE_DEG = 9.0
CORRIDOR_SHOOTER_BACK_M = 24.0
BASTION_ANGLE_DEG = 15.0
OBLIQUE_REFUSED_BACK_M = 32.0
OBLIQUE_HINGE_BACK_M = 12.0
OBLIQUE_OVERLAP_M = 6.0
OBLIQUE_POCKET_ANGLE_DEG = 12.0
MELEE_GAP_M = 6.0
SHOOTER_GAP_M = 6.0
SHOOTER_MIN_STEP_M = 36.0
ANCHOR_CLEARANCE_M = 10.0
BOX_GAP_M = 2.0


def unit_passport_attrs(key: str, passports: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract normalized passport combat attributes (zero hardcoded unit names)."""
    p = passports.get(str(key or "")) or {}
    m = p.get("missile") or {}
    ml = p.get("melee") or {}
    sh = float((p.get("shield") or {}).get("missile_block_chance") or 0.0)
    rng = float(m.get("range_m") or 0.0)
    direct = bool(m.get("direct"))
    bvl = float(ml.get("bonus_v_large") or 0.0)
    ap = float(ml.get("ap_damage") or 0.0)
    base_dmg = float(ml.get("damage") or 0.0)
    run = float((p.get("speed") or {}).get("run") or 0.0)
    caste = str(p.get("caste") or "")
    men = int(p.get("men") or (p.get("entity") or {}).get("men") or 80)
    # Default width estimate if caller doesn't supply laid `ow`
    default_w = 4.0 if men <= 1 else (30.0 if rng > 0.0 else 28.0)
    return {
        "shielded": sh > 0.0,
        "shield_val": sh,
        "anti_large": bvl >= 6.0,
        "bvl": bvl,
        "ap": ap,
        "dmg": base_dmg + ap,
        "range_m": rng,
        "direct": direct and (rng > 0.0),
        "ranged": (caste == "missile_infantry") or (rng > 0.0),
        "run": run,
        "caste": caste,
        "men": men,
        "default_w": default_w,
    }


def passable_lateral_span(
    cx: float,
    cz: float,
    heading_deg: float,
    max_half_s: float,
    f_samples: Sequence[float] = (0.0, 20.0, -25.0),
    G: Optional[Mapping[str, Any]] = None,
    nav: Any = None,
    margin_m: float = 8.0,
    own_zone: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, float]:
    """Scan laterally along `[-max_half_s, +max_half_s]` (4 m step) across `f_samples` in `(cx, cz, heading_deg)`
    axes and return the widest continuous passable interval `[sL, sR]` (preferring the interval containing `s = 0`
    when its width is `>= 24 m`, else the widest interval breaking ties by proximity to `0`).

    When `own_zone` is provided, samples outside the deployment zone polygon (with 4 m edge margin) are also
    treated as unavailable (accounting for tilted ridges near zone corners).
    Works identically with either `crest.ground` dict `G` or `NavMap` `nav` (`sim == bridge` parity).
    When neither terrain grid nor `own_zone` is supplied (flat map), returns `(-max_half_s, +max_half_s)`.
    """
    mh = max(0.0, float(max_half_s))
    has_g = (G is not None) and (G.get("blk") is not None)
    has_nav = (nav is not None) and bool(getattr(nav, "has_terrain", False)) and (getattr(nav, "_b_arr", None) is not None)
    if (not has_g and not has_nav and own_zone is None) or mh <= 0.0:
        return (-mh, mh)

    rad = math.radians(float(heading_deg))
    ca, sa = math.cos(rad), math.sin(rad)
    m_pad = max(0.0, float(margin_m))

    oz_check = None
    if own_zone is not None:
        oz_x, oz_z = float(own_zone["x"]), float(own_zone["z"])
        oz_rad = math.radians(float(own_zone["b"]))
        oz_c, oz_s = math.cos(oz_rad), math.sin(oz_rad)
        oz_hf = float(own_zone["front"]) / 2.0 - 4.0
        oz_hd = float(own_zone["depth"]) / 2.0 - 4.0

        def _outside_zone(wx: float, wz: float) -> bool:
            dx, dz = wx - oz_x, wz - oz_z
            sl = dx * oz_c - dz * oz_s
            fl = dx * oz_s + dz * oz_c
            return (abs(sl) > oz_hf) or (abs(fl) > oz_hd)

        oz_check = _outside_zone

    if has_g:
        blk = G["blk"]
        st = max(float(G.get("step", 1.0)), 1e-6)
        x0, z0 = float(G["x0"]), float(G["z0"])
        bh, bw = int(blk.shape[0]), int(blk.shape[1])
        x_min, x_max = x0 + m_pad, x0 + (bw - 1) * st - m_pad
        z_min, z_max = z0 + m_pad, z0 + (bh - 1) * st - m_pad
        r_pix = int(math.ceil(m_pad / st))

        def _is_blk(wx: float, wz: float, check_zone: bool) -> bool:
            if check_zone and oz_check is not None and oz_check(wx, wz):
                return True
            if wx < x_min or wx > x_max or wz < z_min or wz > z_max:
                return True
            ix = int(round((wx - x0) / st))
            iz = int(round((wz - z0) / st))
            if not (0 <= ix < bw and 0 <= iz < bh):
                return True
            return bool(blk[max(iz - r_pix, 0):iz + r_pix + 1, max(ix - r_pix, 0):ix + r_pix + 1].max() > 0)
    elif has_nav:
        def _is_blk(wx: float, wz: float, check_zone: bool) -> bool:
            if check_zone and oz_check is not None and oz_check(wx, wz):
                return True
            return bool(nav.is_blocked_pt(wx, wz, r_m=m_pad, margin=m_pad))
    else:
        def _is_blk(wx: float, wz: float, check_zone: bool) -> bool:
            return oz_check(wx, wz) if (check_zone and oz_check is not None) else False

    step_s = 4.0
    s_vals: List[float] = []
    cur = -mh
    while cur < mh - 1e-6:
        s_vals.append(cur)
        cur += step_s
    s_vals.append(mh)

    ok_flags: List[bool] = []
    for s in s_vals:
        good = True
        for df in f_samples:
            df_f = float(df)
            wx = float(cx) + s * ca + df_f * sa
            wz = float(cz) - s * sa + df_f * ca
            # Forward lookahead samples (df > 0) test terrain passability ahead of the deployment line,
            # NOT the deployment zone front boundary (front-edge deployments sit right at the zone edge!).
            if _is_blk(wx, wz, check_zone=(df_f <= 0.0)):
                good = False
                break
        ok_flags.append(good)

    runs: List[Tuple[float, float]] = []
    i = 0
    n_s = len(s_vals)
    while i < n_s:
        if ok_flags[i]:
            j = i
            while j + 1 < n_s and ok_flags[j + 1]:
                j += 1
            runs.append((s_vals[i], s_vals[j]))
            i = j + 1
        else:
            i += 1

    if not runs:
        return (0.0, 0.0)

    for lo, hi in runs:
        if lo <= 0.0 <= hi and (hi - lo) >= 24.0:
            return (float(lo), float(hi))

    def _dist0(r: Tuple[float, float]) -> float:
        if r[0] <= 0.0 <= r[1]:
            return 0.0
        return min(abs(r[0]), abs(r[1]))

    best = max(runs, key=lambda r: (round(r[1] - r[0], 3), -_dist0(r)))
    return (float(best[0]), float(best[1]))


def choose_front_row_count(
    melee_units: Sequence[Any],
    span_width_m: float,
    n_corridors: int = 0,
    melee_gap_m: float = MELEE_GAP_M,
    corridor_m: float = CORRIDOR_GAP_M,
    min_front: int = 6,
    max_front: int = 10,
) -> int:
    """Select the widest Row-1 melee count `n1` in `[min_front, max_front]` that genuinely fits inside
    `span_width_m` with full `corridor_m` (18 m) direct-fire corridors, normal `melee_gap_m` (6 m) gaps,
    and 12 m edge/turn clearance. Falls back cleanly to `min(n_m, min_front)` on narrow mountain passes."""
    n_m = len(melee_units)
    if n_m <= 0:
        return 0
    widths: List[float] = []
    for u in melee_units:
        if isinstance(u, (int, float)):
            widths.append(float(u))
        else:
            widths.append(float(u.get("w") or u.get("ow") or 28.0))
    lo = min(n_m, max(1, int(min_front)))
    hi = min(n_m, max(lo, int(max_front)))
    span = float(span_width_m)
    for n1 in range(hi, lo - 1, -1):
        n_corr_eff = min(max(0, int(n_corridors)), max(0, n1 - 1))
        n_other = max(0, n1 - 1 - n_corr_eff)
        need = sum(widths[:n1]) + n_corr_eff * float(corridor_m) + n_other * float(melee_gap_m) + 12.0
        if need <= span + 1e-6:
            return int(n1)
    return int(lo)


def choose_shooter_rows(
    shooters: Sequence[Any],
    front_span_m: float,
    min_step_m: float = SHOOTER_MIN_STEP_M,
    unit_w_m: float = 30.0,
    max_row1: int = 9,
) -> List[List[Any]]:
    """Split remaining shooters into 1 wide row (when they fit inside `front_span_m` at `>= min_step_m`)
    or 2 balanced rows otherwise, keeping shooters across the full G0 frontage."""
    n = len(shooters)
    if n <= 0:
        return []
    if n == 1:
        return [list(shooters)]
    usable = max(0.0, float(front_span_m) - float(unit_w_m))
    cap1 = max(1, int(usable // max(float(min_step_m), 1.0)) + 1)
    r1_max = min(n, max(1, int(max_row1)), cap1)
    if r1_max >= n:
        return [list(shooters)]
    # Promote long-range direct-fire snipers (range_m >= 200m) into Row 1 so they are never buried in Row 2
    # behind shorter-range gunners (recovering +25-40m reach and unobstructed direct-fire lanes).
    ordered = list(shooters)
    if ordered and all(isinstance(u, Mapping) and ("range_m" in u) for u in ordered):
        ordered.sort(
            key=lambda u: (
                0 if (bool(u.get("direct")) and float(u.get("range_m", 0.0)) >= 200.0) else (1 if bool(u.get("direct")) else 2),
                -float(u.get("range_m", 0.0)),
                int(u.get("slot_no", 0)),
            )
        )
    # When 2 rows are needed, avoid leaving a lone straggler when balanced split fits cleanly
    r1_n = min(r1_max, max((n + 1) // 2, min(r1_max, 5)))
    return [ordered[:r1_n], ordered[r1_n:]]


def wide_shooter_step(
    k_r: int,
    target_half_s: float,
    unit_w_m: float = 30.0,
    min_step_m: float = SHOOTER_MIN_STEP_M,
    max_step_m: float = 56.0,
) -> float:
    """Compute centered step for a row of `k_r` shooters to spread cleanly across `[-target_half_s, +target_half_s]`."""
    if k_r <= 1:
        return float(min_step_m)
    fit_step = (2.0 * float(target_half_s) - float(unit_w_m)) / float(k_r - 1)
    return max(float(min_step_m), min(float(max_step_m), fit_step))


def choose_corridor_gaps(n1: int, n_direct: int) -> List[int]:
    """Select `k = min(n_direct, max(1, (n1 - 1) // 2))` non-adjacent interior Row-1 gap indices (0..n1-2)
    so each corridor has dedicated left & right flanking melee units that can angle 9 deg inward."""
    if n_direct <= 0 or n1 < 3:
        return []
    k = min(int(n_direct), max(1, (n1 - 1) // 2))
    n_gaps = n1 - 1
    if k == 1:
        return [n_gaps // 2]
    if k == 2:
        if n_gaps >= 5:  # n1 == 6: gaps 0,1,2,3,4 -> symmetric [1, 3]
            return [1, 3]
        if n_gaps == 4:  # n1 == 5: gaps 0,1,2,3 -> non-adjacent [1, 3]
            return [1, 3]
        if n_gaps == 3:  # n1 == 4: gaps 0,1,2 -> non-adjacent [0, 2]
            return [0, 2]
        return [0]
    # General k >= 3: pick every second gap centered in Row 1
    out: List[int] = []
    start = 1 if (n_gaps - 1 >= 2 * (k - 1) + 1) else 0
    for j in range(k):
        idx = start + 2 * j
        if idx < n_gaps:
            out.append(idx)
    return out


def _row_coords_with_corridors(
    ws: Sequence[float],
    min_step: float,
    base_gap: float,
    corridor_gaps: Sequence[int],
    corridor_gap_m: float = CORRIDOR_GAP_M,
) -> Tuple[List[float], float]:
    """Compute centered lateral `s` coordinates for a row, widening `corridor_gaps` to exact `corridor_gap_m`."""
    k = len(ws)
    if k == 0:
        return [], 0.0
    if k == 1:
        return [0.0], float(ws[0]) / 2.0
    corr_set = set(corridor_gaps)
    xs = [0.0]
    for i in range(k - 1):
        if i in corr_set:
            step = 0.5 * (float(ws[i]) + float(ws[i + 1])) + float(corridor_gap_m)
        else:
            step = max(float(min_step), 0.5 * (float(ws[i]) + float(ws[i + 1])) + float(base_gap))
        xs.append(xs[-1] + step)
    mid = 0.5 * (xs[0] + xs[-1])
    xs = [x - mid for x in xs]
    outer_half = max(abs(x) + float(w) / 2.0 for x, w in zip(xs, ws))
    return xs, outer_half


def _fit_row_within_span(
    xs: List[float],
    ws: Sequence[float],
    max_half: float,
    min_gap: float = 4.0,
    corridor_gaps: Sequence[int] = (),
    min_corridor_gap: float = CORRIDOR_MIN_GAP_M,
) -> List[float]:
    """If a row exceeds `[-max_half, +max_half]`, compress non-overlapping gaps gently to fit inside zone
    while strictly preserving `>= min_corridor_gap` (16.0 m) on every corridor gap."""
    if not xs:
        return xs
    oh = max(abs(x) + float(w) / 2.0 for x, w in zip(xs, ws))
    if oh <= max_half or len(xs) <= 1:
        return xs
    n_gaps = len(xs) - 1
    corr_set = set(corridor_gaps)
    total_w = sum(float(w) for w in ws)
    avail_gaps = max(0.0, 2.0 * max_half - total_w)
    cur_gaps = [xs[i + 1] - xs[i] - 0.5 * (float(ws[i]) + float(ws[i + 1])) for i in range(n_gaps)]
    floors = [float(min_corridor_gap) if i in corr_set else float(min_gap) for i in range(n_gaps)]
    floor_sum = sum(floors)
    extra_avail = max(0.0, avail_gaps - floor_sum)
    cur_extras = [max(0.0, cur_gaps[i] - floors[i]) for i in range(n_gaps)]
    # Prioritize corridor gaps up to their target width (e.g. 18m) before distributing excess to normal gaps
    g_out = list(floors)
    if extra_avail > 1e-6 and corr_set:
        corr_want = sum(cur_extras[i] for i in corr_set if i < n_gaps)
        if corr_want > 1e-6:
            c_alloc = min(extra_avail, corr_want)
            c_scale = c_alloc / corr_want
            for i in corr_set:
                if i < n_gaps:
                    g_out[i] += cur_extras[i] * c_scale
            extra_avail -= c_alloc
    if extra_avail > 1e-6:
        other_want = sum(cur_extras[i] for i in range(n_gaps) if i not in corr_set)
        if other_want > 1e-6:
            o_scale = min(1.0, extra_avail / other_want)
            for i in range(n_gaps):
                if i not in corr_set:
                    g_out[i] += cur_extras[i] * o_scale
    out = [0.0]
    for i in range(n_gaps):
        out.append(out[-1] + 0.5 * (float(ws[i]) + float(ws[i + 1])) + g_out[i])
    mid = 0.5 * (out[0] + out[-1])
    return [x - mid for x in out]


def projected_half_sizes(front: float, depth: float, db: float) -> Tuple[float, float]:
    """Half spans across and along the layout axes, for a relative bearing in degrees."""
    angle = math.radians(db)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    return 0.5 * (front * c + depth * s), 0.5 * (front * s + depth * c)


def _resolve_overlaps_local(
    items: List[Dict[str, Any]],
    max_half_s: float,
    depth_clear_m: float = 21.0,
    lat_gap_m: float = 4.5,
    min_center_dist_m: float = 10.0,
) -> None:
    """Resolve local overlaps using measured front/depth when available. Keep ordered w for output."""
    spans = []
    for it in items:
        db = float(it.get("db", 0.0))
        if "depth" in it:
            spans.append(projected_half_sizes(float(it.get("front", it["w"])), float(it["depth"]), db))
        else:
            # Layout templates without a simulator state supply a nominal centre spacing.
            hw = 0.5 * float(it["w"])
            spans.append((hw, 0.5 * depth_clear_m + hw * abs(math.sin(math.radians(db)))))

    def _pair_depth_clear(i: int, j: int) -> float:
        gap = BOX_GAP_M if "depth" in items[i] or "depth" in items[j] else 0.0
        return spans[i][1] + spans[j][1] + gap

    def _pair_side_clear(i: int, j: int) -> float:
        return max(spans[i][0] + spans[j][0] + lat_gap_m, min_center_dist_m)

    def _collides(i: int, j: int, s: float, f: float) -> bool:
        ds, df = abs(s - items[j]["s"]), abs(f - items[j]["f"])
        # A centre computed at exactly the clearance boundary can round just inside it.
        return ((df + 1e-6 < _pair_depth_clear(i, j) and ds + 1e-6 < _pair_side_clear(i, j))
                or math.hypot(ds, df) + 1e-6 < min_center_dist_m)

    def _collides_other(i: int, s: float, f: float) -> bool:
        return any(_collides(i, k, s, f) for k in range(len(items)) if k != i)

    for _ in range(16):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if _collides(i, j, a["s"], a["f"]):
                    need_s = _pair_side_clear(i, j)
                    d_clr = _pair_depth_clear(i, j)
                    pa, pb = a.get("prio", 2), b.get("prio", 2)
                    t_idx = j if pb >= pa else i
                    target = items[t_idx]
                    other = items[i if t_idx == j else j]
                    sgn = 1.0 if target["s"] >= other["s"] else -1.0
                    c1 = other["s"] + sgn * need_s
                    c2 = other["s"] - sgn * need_s
                    hs = spans[t_idx][0]
                    if abs(c1) + hs <= max_half_s and not _collides_other(t_idx, c1, target["f"]):
                        target["s"] = c1
                    elif abs(c2) + hs <= max_half_s and not _collides_other(t_idx, c2, target["f"]):
                        target["s"] = c2
                    else:
                        target["f"] = other["f"] - max(d_clr, min_center_dist_m)
                    moved = True
        if not moved:
            break


def build_oblique_local(
    melee_units: Sequence[Dict[str, Any]],
    shooter_units: Sequence[Dict[str, Any]],
    lord_units: Sequence[Dict[str, Any]],
    escort_units: Sequence[Dict[str, Any]],
    *,
    oblique_side: int,
    max_half_s: float,
    anchor_info: Optional[Mapping[str, Any]] = None,
    use_corridors: bool = True,
    span_width_m: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build canonical local `(s, f, db, w)` placements for `OBLIQUE_LEFT` (`oblique_side=-1`)
    or `OBLIQUE_RIGHT` (`oblique_side=+1`, exact mirror `s -> -s, db -> -db`).

    Each input unit dict must have: `id`, `w`, `shielded`, `anti_large`, `bvl`, `ap`, `direct`, `range_m`, `slot_no`.
    Returns `(items, meta)` where each item is `{id, s, f, db, w, role}`.
    """
    assert oblique_side in (-1, 1), oblique_side
    n_m = len(melee_units)
    if n_m == 0:
        return [], {"oblique_ratio": 1.0, "anchor_slid": False, "corridors": []}

    # Promote long-range direct snipers (range_m >= 200m) first for open corridors / Echelon 1
    direct_sh = sorted(
        [u for u in shooter_units if u["direct"]],
        key=lambda u: (-float(u.get("range_m", 0.0)), int(u.get("slot_no", 0))),
    )
    arch_sh = [u for u in shooter_units if not u["direct"]]

    # --- 1. Partition front melee into Refused Wing, Center Hinge, Strike Row 1, and Row 2 Reserve ---
    # Keep >= 2 units in strike reserve when n_m >= 8 (max_front = min(8, n_m - 2)), while adapting to real
    # passable span_width_m so open maps expand cleanly to 8 front units and mountain passes stay compact (6).
    eff_span = float(span_width_m) if span_width_m is not None else (2.0 * float(max_half_s))
    min_f = min(6, (n_m + 2) // 2) if n_m > 6 else n_m
    max_f = min(8, n_m - 2) if n_m >= 8 else n_m
    n_corr_est = min(len(direct_sh), 2) if (use_corridors and direct_sh) else 0
    # Reserve ~32 m lateral allowance for the half-step flank hammer outside the strike wing
    n1 = choose_front_row_count(
        melee_units,
        max(0.0, eff_span - 32.0),
        n_corridors=n_corr_est,
        melee_gap_m=MELEE_GAP_M,
        corridor_m=CORRIDOR_GAP_M,
        min_front=min_f,
        max_front=max_f,
    )
    if n1 >= 5:
        n_ref = max(2, n1 // 3)
        n_hinge = 1
        n_strike = n1 - n_ref - n_hinge
    elif n1 >= 3:
        n_ref = 1
        n_hinge = 1
        n_strike = n1 - 2
    else:
        n_ref = 1 if n1 >= 2 else 0
        n_hinge = 0
        n_strike = n1 - n_ref

    used: set = set()

    def _pick(pool: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        out = []
        for u in pool:
            if len(out) >= count:
                break
            if u["id"] not in used:
                used.add(u["id"])
                out.append(u)
        return out

    # Strike wing Row 1: shielded line infantry first, then cheap/low-AP screens (ap < 10);
    # keep unshielded high-AP shock infantry (e.g. Greatswords, Censer Bearers, Halberdiers) protected in Row 2!
    strike_pool = sorted(
        melee_units,
        key=lambda u: (0 if u["shielded"] else (1 if u["ap"] < 10.0 else 2), 0 if not u["anti_large"] else 1, u["ap"], u["slot_no"]),
    )
    strike_r1 = _pick(strike_pool, n_strike)

    # Center hinge: prefer spear / halberd (anti-large)
    hinge_pool = sorted(
        melee_units,
        key=lambda u: (0 if u["anti_large"] else 1, 0 if u["shielded"] else 1, -u["bvl"], u["slot_no"]),
    )
    hinge_u = _pick(hinge_pool, n_hinge)

    # Refused wing: shielded spears / swords (outermost refused tip prefers shielded anti-large)
    ref_pool = sorted(
        melee_units,
        key=lambda u: (0 if (u["shielded"] and u["anti_large"]) else (1 if u["shielded"] else 2), -u["bvl"], u["slot_no"]),
    )
    ref_u = _pick(ref_pool, n_ref)
    # Put best anti-large on outer refused tip (index 0, leftmost)
    ref_u.sort(key=lambda u: (0 if u["anti_large"] else 1, -u["bvl"], u["slot_no"]))

    # Row 2 reserve: ALL remaining melee units tucked behind the strike wing!
    row2_u = [u for u in melee_units if u["id"] not in used]
    row2_u.sort(key=lambda u: (-u["ap"], 0 if u["anti_large"] else 1, u["slot_no"]))

    # --- 2. Compute canonical OBLIQUE_LEFT coordinates (refused on -s, strike on +s) ---
    # Open up to k full 18 m corridors inside strike_r1 when width fits cleanly (NEVER compress below 18 m!).
    strike_corr_gaps: List[int] = []
    if use_corridors and direct_sh and len(strike_r1) >= 2:
        max_k = len(choose_corridor_gaps(len(strike_r1), len(direct_sh))) if len(strike_r1) >= 3 else (1 if len(direct_sh) >= 2 else 0)
        base_front_w = (
            sum(float(u["w"]) for u in ref_u)
            + sum(float(u["w"]) for u in hinge_u)
            + sum(float(u["w"]) for u in strike_r1)
            - (OBLIQUE_OVERLAP_M if (ref_u and hinge_u) else 0.0)
            + (float(row2_u[-1]["w"]) + MELEE_GAP_M if row2_u else 0.0)
        )
        n_front_gaps = max(0, len(ref_u) + len(hinge_u) + len(strike_r1) - 1)
        span_budget = min(eff_span, 2.0 * float(max_half_s)) - 8.0
        for k_try in range(max_k, 0, -1):
            cand_cg = choose_corridor_gaps(len(strike_r1), k_try) if len(strike_r1) >= 3 else [0]
            nc = len(cand_cg)
            est_w = base_front_w + nc * CORRIDOR_GAP_M + max(0, n_front_gaps - nc) * MELEE_GAP_M
            if est_w <= span_budget + 1e-6:
                strike_corr_gaps = cand_cg
                break
    strike_corr_set = set(strike_corr_gaps)

    # Place hinge at s_hinge = 0.0 temporarily (we re-center the full formation after!)
    items: List[Dict[str, Any]] = []
    w_hinge = float(hinge_u[0]["w"]) if hinge_u else 28.0
    s_hinge = 0.0
    if hinge_u:
        items.append({
            "id": hinge_u[0]["id"], "s": s_hinge, "f": -OBLIQUE_HINGE_BACK_M,
            "db": 0.0, "w": w_hinge, "role": "hinge", "prio": 0,
        })

    # Refused wing (left of hinge, f = -32m, inner edge overlaps hinge left edge by +6m -> ZERO step gap!)
    ref_xs: List[float] = []
    if ref_u:
        w_in = float(ref_u[-1]["w"])
        s_in = (s_hinge - 0.5 * w_hinge) + OBLIQUE_OVERLAP_M - 0.5 * w_in
        cur_xs = [s_in]
        for idx in range(len(ref_u) - 2, -1, -1):
            step = max(36.0, 0.5 * (float(ref_u[idx]["w"]) + float(ref_u[idx + 1]["w"])) + MELEE_GAP_M)
            cur_xs.insert(0, cur_xs[0] - step)
        ref_xs = cur_xs
        for u, sx in zip(ref_u, ref_xs):
            items.append({
                "id": u["id"], "s": sx, "f": -OBLIQUE_REFUSED_BACK_M,
                "db": 0.0, "w": float(u["w"]), "role": "refused", "prio": 0,
            })

    # Strike wing Row 1 (right of hinge, f = 0.0)
    strike_xs: List[float] = []
    corridor_s_list: List[float] = []
    if strike_r1:
        first_gap = MELEE_GAP_M
        s0 = (s_hinge + 0.5 * w_hinge) + first_gap + 0.5 * float(strike_r1[0]["w"])
        strike_xs = [s0]
        for i in range(len(strike_r1) - 1):
            is_c = i in strike_corr_set
            g_use = CORRIDOR_GAP_M if is_c else MELEE_GAP_M
            step = max(38.0 if not is_c else 0.0, 0.5 * (float(strike_r1[i]["w"]) + float(strike_r1[i + 1]["w"])) + g_use)
            strike_xs.append(strike_xs[-1] + step)
            if is_c:
                right_edge_l = strike_xs[i] + 0.5 * float(strike_r1[i]["w"])
                left_edge_r = strike_xs[i + 1] - 0.5 * float(strike_r1[i + 1]["w"])
                corridor_s_list.append(0.5 * (right_edge_l + left_edge_r))
        strike_dbs = [0.0] * len(strike_r1)
        for cg in strike_corr_gaps:
            strike_dbs[cg] = CORRIDOR_ANGLE_DEG
            strike_dbs[cg + 1] = -CORRIDOR_ANGLE_DEG
        for u, sx, db_u in zip(strike_r1, strike_xs, strike_dbs):
            items.append({
                "id": u["id"], "s": sx, "f": 0.0,
                "db": db_u, "w": float(u["w"]), "role": "strike_r1", "prio": 0,
            })

    # Row 2 melee reserve tucked behind the strike wing at f = -32m + 1 flank hammer half-step outside strike wing
    if row2_u and strike_xs:
        step_est = (strike_xs[-1] - strike_xs[0]) / max(len(strike_xs) - 1, 1) if len(strike_xs) > 1 else 38.0
        hammer = row2_u[-1]
        inner_r2 = row2_u[:-1]
        # Flank hammer half-step outside outer strike tip
        s_ham = strike_xs[-1] + max(0.55 * step_est, 0.5 * (float(strike_r1[-1]["w"]) + float(hammer["w"])) + MELEE_GAP_M)
        items.append({
            "id": hammer["id"], "s": s_ham, "f": -26.0,
            "db": 0.0, "w": float(hammer["w"]), "role": "hammer", "prio": 1,
        })
        if inner_r2:
            # Candidate staggered slots behind hinge + strike wing (vacating any strike corridor!)
            all_strike_s = ([s_hinge] if hinge_u else []) + list(strike_xs)
            cand_mids = [0.5 * (all_strike_s[i] + all_strike_s[i + 1]) for i in range(len(all_strike_s) - 1)]
            if corridor_s_list:
                cand_mids = [m for m in cand_mids if all(abs(m - cs) > 18.0 for cs in corridor_s_list)]
            # Ensure we have enough slots (extend outside strike wing if needed)
            next_out = s_ham + max(36.0, float(hammer["w"]) + MELEE_GAP_M)
            while len(cand_mids) < len(inner_r2):
                cand_mids.append(next_out)
                next_out += 36.0
            # Keep strictly right of refused wing (s > s_hinge + 8m) so zero overlap with refused wing at f=-32m
            min_r2_s = (ref_xs[-1] + 0.5 * float(ref_u[-1]["w"]) + 20.0) if ref_xs else -max_half_s
            r2_s_placed: List[float] = []
            for idx_r, u in enumerate(inner_r2):
                sc = max(cand_mids[idx_r], min_r2_s)
                if r2_s_placed:
                    need = 0.5 * (float(inner_r2[idx_r - 1]["w"]) + float(u["w"])) + MELEE_GAP_M
                    sc = max(sc, r2_s_placed[-1] + need)
                r2_s_placed.append(sc)
                items.append({
                    "id": u["id"], "s": sc, "f": -OBLIQUE_REFUSED_BACK_M,
                    "db": 0.0, "w": float(u["w"]), "role": "strike_r2", "prio": 1,
                })
    elif row2_u:
        for idx_r, u in enumerate(row2_u):
            items.append({
                "id": u["id"], "s": (idx_r - (len(row2_u) - 1) / 2.0) * 38.0, "f": -OBLIQUE_REFUSED_BACK_M,
                "db": 0.0, "w": float(u["w"]), "role": "strike_r2", "prio": 1,
            })

    # Re-center melee group around s = 0 BEFORE placing shooters, lord, and anchor slide
    m_s_lo = min(it["s"] - 0.5 * it["w"] for it in items)
    m_s_hi = max(it["s"] + 0.5 * it["w"] for it in items)
    m_mid = 0.5 * (m_s_lo + m_s_hi)
    for it in items:
        it["s"] -= m_mid
    s_hinge -= m_mid
    corridor_s_list = [cs - m_mid for cs in corridor_s_list]
    m_s_lo -= m_mid
    m_s_hi -= m_mid
    W_melee = max(m_s_hi - m_s_lo, 40.0)

    # Clamp outer hammer before placing shooters so local cover uses final melee lateral positions
    for it in items:
        if it["role"] == "hammer":
            lim_h = max(0.0, float(max_half_s) - 0.5 * it["w"] - 2.0)
            it["s"] = max(-lim_h, min(lim_h, it["s"]))
    m_s_lo = min(it["s"] - 0.5 * it["w"] for it in items)
    m_s_hi = max(it["s"] + 0.5 * it["w"] for it in items)

    all_melee_items = [
        it for it in items
        if it["role"] in ("refused", "hinge", "strike_r1", "strike_r2", "hammer")
    ]

    def _local_cover_f(sq: float) -> float:
        """Rear-most local covering melee coordinate across ALL 5 oblique melee roles."""
        if not all_melee_items:
            return 0.0
        cover = [
            it["f"] for it in all_melee_items
            if abs(it["s"] - sq) <= 0.5 * it["w"] + 12.0
        ]
        if cover:
            return float(min(cover))
        nearest = min(all_melee_items, key=lambda it: abs(it["s"] - sq))
        return float(nearest["f"])

    def _local_front_v4_f(sq: float) -> float:
        """Forward-most local melee coordinate within +-18m+half_w (v4 depth reference)."""
        if not all_melee_items:
            return 0.0
        near = [
            it["f"] for it in all_melee_items
            if abs(it["s"] - sq) <= 0.5 * it["w"] + 18.0
        ]
        if near:
            return float(max(near))
        nearest = min(all_melee_items, key=lambda it: abs(it["s"] - sq))
        return float(nearest["f"])

    def _collides_placed(sc: float, fc: float, wc: float, db_c: float = 0.0) -> bool:
        extra_c = 0.5 * wc * math.sin(math.radians(abs(db_c))) if abs(db_c) > 1e-3 else 0.0
        for it in items:
            df_c = abs(fc - it["f"])
            ds_c = abs(sc - it["s"])
            need_c = max(0.5 * (wc + it["w"]) + 4.5, 10.0)
            db_i = abs(float(it.get("db", 0.0)))
            extra_i = 0.5 * float(it["w"]) * math.sin(math.radians(db_i)) if db_i > 1e-3 else 0.0
            d_clr = 15.0 + extra_c + extra_i
            if (df_c < d_clr and ds_c < need_c) or (math.hypot(ds_c, df_c) < 10.0):
                return True
        return False

    # --- 3. Lord behind the hinge (resolved against melee before placing shooters) ---
    for i, u in enumerate(lord_units):
        items.append({
            "id": u["id"], "s": s_hinge + (i - (len(lord_units) - 1) / 2.0) * 10.0,
            "f": -25.0, "db": 0.0, "w": float(u["w"]), "role": "lord", "prio": 2,
        })
    if lord_units:
        _resolve_overlaps_local(items, max_half_s=max_half_s)

    # --- 4. Direct-fire shooters pinned to open 18 m strike corridors at >= 36 m behind local cover ---
    # Keep 18m corridor lateral center s = cs and >= 37.4m behind local cover (buffer for +-2.8 deg WH3 bearing).
    oblique_min_standoff_m = 37.4
    oblique_target_standoff_m = 40.0
    oblique_v4_depth_bound_m = 52.4
    rem_direct = list(direct_sh)
    for cs in corridor_s_list:
        if not rem_direct:
            break
        u_c = rem_direct.pop(0)
        w_c = min(float(u_c["w"]), 32.0)
        f_cov_c = _local_cover_f(cs)
        f_c = min(f_cov_c - oblique_min_standoff_m, -oblique_min_standoff_m)
        items.append({
            "id": u_c["id"], "s": cs, "f": f_c,
            "db": 0.0, "w": w_c, "role": "direct_corridor", "prio": 2,
        })

    # --- 5. All remaining shooters (rem_direct + arching) spread WIDELY behind local melee cover ---
    # Target f_cover - 40m (hard minimum <= f_cover - 36m across ALL 5 melee roles: refused/hinge/strike_r1/
    # strike_r2/hammer). When a nominal slot overlaps e.g. both strike_r1 (f=0) and hammer/strike_r2 (f=-26/-32),
    # shift laterally to the nearest covered slot where BOTH f <= f_cover - 36m AND f >= max_near - 54m hold!
    rem_sh = rem_direct + arch_sh
    if rem_sh:
        sh_lo = max(-float(max_half_s) + 16.0, m_s_lo + 14.0)
        sh_hi = min(float(max_half_s) - 16.0, m_s_hi - 14.0)
        if sh_hi < sh_lo:
            lim = max(float(max_half_s) - 18.0, 10.0)
            sh_lo, sh_hi = -lim, lim
        avail_sh_w = max(0.0, sh_hi - sh_lo)
        # Split into 1 wide echelon whenever shooters fit at >= SHOOTER_MIN_STEP_M (36 m), else 2 shallow echelons
        max_r1 = max(1, int(avail_sh_w // SHOOTER_MIN_STEP_M) + 1)
        if len(rem_sh) <= max_r1:
            sh_echelons = [rem_sh]
        else:
            r1n = min(max_r1, max((len(rem_sh) + 1) // 2, 4))
            sh_echelons = [rem_sh[:r1n], rem_sh[r1n:]]

        # Order Echelon 1 so any remaining direct shooters sit near the hinge/refused pocket (-s..0)
        for ri, row_u in enumerate(sh_echelons):
            k_r = len(row_u)
            if k_r == 1:
                row_ss = [0.5 * (sh_lo + sh_hi)]
            else:
                # Stagger Echelon 2 slightly inward so it doesn't stack directly behind Echelon 1
                inset = 18.0 if (ri > 0 and avail_sh_w > 72.0) else 0.0
                lo_r, hi_r = sh_lo + inset, sh_hi - inset
                if hi_r <= lo_r:
                    lo_r, hi_r = sh_lo, sh_hi
                step_r = (hi_r - lo_r) / float(k_r - 1)
                row_ss = [lo_r + idx_s * step_r for idx_s in range(k_r)]
            for u, sq in zip(row_u, row_ss):
                wu = min(float(u["w"]), 30.0)
                s_min_u = max(-float(max_half_s) + 0.5 * wu + 2.0, m_s_lo + 2.0)
                s_max_u = min(float(max_half_s) - 0.5 * wu - 2.0, m_s_hi - 2.0)
                if s_max_u < s_min_u:
                    s_min_u, s_max_u = sh_lo, sh_hi

                # Tier 1: search nearest covered lateral slot satisfying BOTH standoff (<= f_cover - 37.4m)
                # AND v4 local-front depth (>= max_near - 52.4m) with zero collisions.
                # For 2-echelon narrow mountain passes, bound lateral search to +-42m so shooters stay evenly spread!
                best_t1: Optional[Tuple[float, float, float]] = None
                sq_clamped = max(s_min_u, min(s_max_u, sq))
                t1_rad = (s_max_u - s_min_u) if len(sh_echelons) == 1 else 42.0
                t1_lo = max(s_min_u, sq_clamped - t1_rad)
                t1_hi = min(s_max_u, sq_clamped + t1_rad)
                n_steps = max(1, int(round((t1_hi - t1_lo) / 2.0)))
                cand_ss = [t1_lo + (t1_hi - t1_lo) * (k / float(n_steps)) for k in range(n_steps + 1)]
                cand_ss.append(sq_clamped)
                is_dir = bool(u["direct"])
                for sc in cand_ss:
                    f_cov = _local_cover_f(sc)
                    f_v4 = _local_front_v4_f(sc)
                    f_hi_ok = f_cov - oblique_min_standoff_m
                    f_lo_ok = f_v4 - oblique_v4_depth_bound_m
                    if f_hi_ok < f_lo_ok - 1e-6:
                        continue
                    db_cand = (-OBLIQUE_POCKET_ANGLE_DEG) if (is_dir and sc <= s_hinge + 30.0) else 0.0
                    f_pref = f_cov - (oblique_target_standoff_m if ri == 0 else 56.0)
                    f_try_list = [
                        max(f_lo_ok, min(f_hi_ok, f_pref)),
                        f_hi_ok,
                        max(f_lo_ok, min(f_hi_ok, f_cov - 44.0)),
                        max(f_lo_ok, min(f_hi_ok, f_cov - 48.0)),
                        f_lo_ok,
                    ]
                    for fc in f_try_list:
                        if fc > f_hi_ok + 1e-6 or fc < f_lo_ok - 1e-6:
                            continue
                        if _collides_placed(sc, fc, wu, db_cand):
                            continue
                        cost = (sc - sq_clamped) ** 2 + 2.0 * (fc - f_pref) ** 2
                        if best_t1 is None or cost < best_t1[0]:
                            best_t1 = (cost, sc, fc)
                            break

                if best_t1 is not None:
                    _, sq_use, f_cand = best_t1
                else:
                    # Tier 2 (narrow/2-row mountain pass fallback): preserve nominal spread & hard >= 37.4m standoff
                    sq_use = sq_clamped
                    f_cov = _local_cover_f(sq_use)
                    f_cand = f_cov - (oblique_target_standoff_m if ri == 0 else 56.0)
                    f_cand = min(f_cand, f_cov - oblique_min_standoff_m)
                    db_cand = (-OBLIQUE_POCKET_ANGLE_DEG) if (is_dir and sq_use <= s_hinge + 30.0) else 0.0
                    extra_u = 0.5 * wu * math.sin(math.radians(abs(db_cand))) if abs(db_cand) > 1e-3 else 0.0
                    for _ in range(5):
                        blockers = [
                            it["f"] - (
                                15.5 + extra_u + (
                                    0.5 * float(it["w"]) * math.sin(math.radians(abs(float(it.get("db", 0.0)))))
                                    if abs(float(it.get("db", 0.0))) > 1e-3 else 0.0
                                )
                            )
                            for it in items
                            if abs(it["s"] - sq_use) < 0.5 * (it["w"] + wu) + 5.0
                            and abs(it["f"] - f_cand) < (
                                15.5 + extra_u + (
                                    0.5 * float(it["w"]) * math.sin(math.radians(abs(float(it.get("db", 0.0)))))
                                    if abs(float(it.get("db", 0.0))) > 1e-3 else 0.0
                                )
                            )
                        ]
                        if not blockers:
                            break
                        f_cand = min(f_cand, min(blockers))
                    f_cand = min(f_cand, f_cov - oblique_min_standoff_m)

                db_u = (-OBLIQUE_POCKET_ANGLE_DEG) if (is_dir and sq_use <= s_hinge + 30.0) else 0.0
                items.append({
                    "id": u["id"], "s": sq_use, "f": f_cand,
                    "db": db_u, "w": wu,
                    "role": "hinge_pocket" if is_dir else "arching",
                    "prio": 2,
                })

    # --- 6. Escort (G3): shift to open wing (+s) if refused flank has anchor >= 0.5 ---
    anchor_ref = 0.0
    anchor_edge_ref = None
    if anchor_info is not None:
        if oblique_side == -1:
            anchor_ref = float(anchor_info.get("anchor_L", 0.0))
            anchor_edge_ref = anchor_info.get("anchor_edge_s_L")
        else:
            anchor_ref = float(anchor_info.get("anchor_R", 0.0))
            anchor_edge_ref = anchor_info.get("anchor_edge_s_R")

    if escort_units:
        sh_items = [it for it in items if it["role"] in ("hinge_pocket", "arching", "direct_corridor")]
        s_sh_lo = min((it["s"] - 0.5 * it["w"] for it in sh_items), default=-60.0)
        s_sh_hi = max((it["s"] + 0.5 * it["w"] for it in sh_items), default=60.0)
        f_esc_mid = (sum(it["f"] for it in sh_items) / len(sh_items)) if sh_items else -42.0
        # ALWAYS assign 1 escort to LEFT flank (s_min - 12m) and 1 escort to RIGHT flank (s_max + 12m)
        # whenever len(escort_units) >= 2 (NEVER stack both escorts on one wing leaving the opposite flank naked!).
        for ei, u in enumerate(escort_units):
            is_left = (ei % 2 == 0)
            sgn = -1.0 if is_left else 1.0
            we = float(u["w"])
            s_e = (s_sh_lo - 0.5 * we - 12.0) if is_left else (s_sh_hi + 0.5 * we + 12.0)
            s_e = max(-(max_half_s - 0.5 * we - 4.0), min(max_half_s - 0.5 * we - 4.0, s_e))
            items.append({
                "id": u["id"], "s": s_e, "f": f_esc_mid,
                "db": sgn * 35.0, "w": we, "role": "escort", "prio": 3,
            })

    # Fit lateral span inside [-max_half_s, +max_half_s] WITHOUT crushing 18 m strike corridors:
    # clamp non-front outer items (escort/hammer/shooters) first; only uniform-scale if front melee itself overflows.
    for it in items:
        if it["role"] in ("escort", "hammer", "arching", "hinge_pocket"):
            lim_i = max(0.0, float(max_half_s) - 0.5 * it["w"] - 2.0)
            it["s"] = max(-lim_i, min(lim_i, it["s"]))
    s_lo_all = min(it["s"] - 0.5 * it["w"] for it in items)
    s_hi_all = max(it["s"] + 0.5 * it["w"] for it in items)
    if (s_hi_all - s_lo_all) > 2.0 * max_half_s:
        scale_s = (2.0 * max_half_s - 8.0) / max(s_hi_all - s_lo_all, 1.0)
        mid_all = 0.5 * (s_lo_all + s_hi_all)
        for it in items:
            it["s"] = (it["s"] - mid_all) * scale_s
        corridor_s_list = [(cs - mid_all) * scale_s for cs in corridor_s_list]

    # Resolve any residual local overlaps cleanly
    _resolve_overlaps_local(items, max_half_s=max_half_s)

    # Mirror for OBLIQUE_RIGHT (`oblique_side == +1`): exact (s, db) -> (-s, -db)
    if oblique_side == 1:
        for it in items:
            it["s"] = -it["s"]
            it["db"] = -it["db"]
        corridor_s_list = [-cs for cs in corridor_s_list]

    # Anchor slide (after mirroring, in real world-local s!) so refused wing tip sits ~10 m (8-15m) from anchor edge
    anchor_slid = False
    if anchor_ref >= 0.5 and anchor_edge_ref is not None:
        if oblique_side == -1:
            tip_s = min(it["s"] - 0.5 * it["w"] for it in items)
            target_tip = float(anchor_edge_ref) + ANCHOR_CLEARANCE_M
            ds_slide = target_tip - tip_s
        else:
            tip_s = max(it["s"] + 0.5 * it["w"] for it in items)
            target_tip = float(anchor_edge_ref) - ANCHOR_CLEARANCE_M
            ds_slide = target_tip - tip_s
        # Bound slide so we don't jump completely outside zone (clamp_into_zone will do final exact clamp)
        ds_slide = max(-90.0, min(90.0, ds_slide))
        for it in items:
            it["s"] += ds_slide
        anchor_slid = abs(ds_slide) > 1.0

    # Compute oblique concentration ratio (feature, NOT a mask!)
    if strike_xs and len(strike_r1) >= 1:
        w_strike = max((strike_xs[-1] + 0.5 * float(strike_r1[-1]["w"])) - (strike_xs[0] - 0.5 * float(strike_r1[0]["w"])), 20.0)
        oblique_ratio = float(len(strike_r1) + len(row2_u)) / max(1.0, float(n_m) * (w_strike / W_melee))
    else:
        oblique_ratio = 1.0

    return items, {
        "oblique_ratio": round(oblique_ratio, 3),
        "anchor_refused": anchor_ref,
        "anchor_slid": anchor_slid,
        "corridors": [round(cs, 1) for cs in corridor_s_list],
        "n_refused": len(ref_u),
        "n_strike_r1": len(strike_r1),
        "n_row2": len(row2_u),
    }


def apply_corridors_to_standard_rows(
    m_rows: List[List[Dict[str, Any]]],
    m_coords: List[Tuple[List[float], float]],
    shooters: Sequence[Dict[str, Any]],
    *,
    max_half_s: float,
    m_step_eff: float,
    melee_gap_m: float = MELEE_GAP_M,
) -> Dict[str, Any]:
    """Upgrade standard Row 1 + Row 2 melee & direct-fire shooters with 18 m Mini-Chevron Firing Corridors.

    Returns dict with:
      - `r1_xs`: updated Row 1 `s`-coords
      - `r1_dbs`: per-unit Row 1 angle offsets (`+9 deg` left of corridor, `-9 deg` right of corridor)
      - `r2_xs`: updated Row 2 `s`-coords (slots directly behind corridors vacated to flank/support!)
      - `corridor_shooters`: list of `{unit, s, f_rel_r1, db, w}` for direct-fire shooters placed in corridors
        (at `f = -24 m` behind Row 1 throat) or as angled flank bastions (`+-15 deg` when `<= 2` direct & no corridor fits)
      - `remaining_shooters`: remaining shooters (arching + any excess direct) to place in standard back rows
      - `corridor_s`: list of corridor centerline `s` coordinates
    """
    if not m_rows or not shooters:
        return {
            "r1_xs": m_coords[0][0] if m_coords else [],
            "r1_dbs": [0.0] * len(m_rows[0]) if m_rows else [],
            "r2_xs": m_coords[1][0] if len(m_coords) > 1 else [],
            "corridor_shooters": [],
            "remaining_shooters": list(shooters),
            "corridor_s": [],
        }

    row1 = m_rows[0]
    n1 = len(row1)
    # Promote long-range direct snipers (range_m >= 200m) first for corridors / flank bastions / Row 1
    direct_sh = sorted(
        [u for u in shooters if u["direct"]],
        key=lambda u: (-float(u.get("range_m", 0.0)), int(u.get("slot_no", 0))),
    )
    arch_sh = [u for u in shooters if not u["direct"]]
    if not direct_sh:
        return {
            "r1_xs": m_coords[0][0],
            "r1_dbs": [0.0] * n1,
            "r2_xs": m_coords[1][0] if len(m_coords) > 1 else [],
            "corridor_shooters": [],
            "remaining_shooters": list(shooters),
            "corridor_s": [],
        }

    corr_gaps = choose_corridor_gaps(n1, len(direct_sh))
    ws1 = [float(u["w"]) for u in row1]
    total_w1 = sum(ws1)
    min_norm_gap = 4.0

    # Enforce minimum 16.0m corridor gap even when max_half_s is tight:
    # reduce corridor count k -> k-1 -> ... -> 0 if units + 16m corridors + 4m normal gaps exceed 2*max_half_s!
    if corr_gaps:
        k_try = len(corr_gaps)
        while k_try > 0:
            cand_cg = choose_corridor_gaps(n1, k_try)
            n_corr = len(cand_cg)
            n_other = max(0, (n1 - 1) - n_corr)
            min_span = total_w1 + n_corr * CORRIDOR_MIN_GAP_M + n_other * min_norm_gap
            if min_span <= 2.0 * max_half_s + 1e-6:
                corr_gaps = cand_cg
                break
            k_try -= 1
        else:
            corr_gaps = []

    # Fallback when no center corridor fits with >= 16.0m gap:
    # place up to 2 direct shooters as angled flank bastions (15 deg) if they fit outside Row 1 within max_half_s,
    # otherwise leave all shooters cleanly in remaining_shooters behind Row 1 (NEVER narrow <16m corridors!).
    if not corr_gaps:
        r1_xs = _fit_row_within_span(list(m_coords[0][0]), ws1, max_half_s, min_gap=min_norm_gap)
        m0_half = max((abs(x) + 0.5 * w for x, w in zip(r1_xs, ws1)), default=0.0)
        bastions: List[Dict[str, Any]] = []
        used_b = set()
        for idx_b, u in enumerate(direct_sh[:2]):
            sgn = -1.0 if idx_b == 0 else 1.0
            wb = min(float(u["w"]), 30.0)
            s_min_clear = m0_half + 0.5 * wb + 6.0
            s_max_zone = max_half_s - 0.5 * wb - 2.0
            if s_min_clear <= s_max_zone + 1e-6:
                sb = sgn * min(s_max_zone, m0_half + 0.5 * wb + 12.0)
                bastions.append({
                    "unit": u, "s": sb, "f_rel_r1": -10.0,
                    "db": -sgn * BASTION_ANGLE_DEG, "w": wb,
                })
                used_b.add(u["id"])
        rem_sh_fb = [u for u in direct_sh if u["id"] not in used_b] + arch_sh
        return {
            "r1_xs": r1_xs,
            "r1_dbs": [0.0] * n1,
            "r2_xs": m_coords[1][0] if len(m_coords) > 1 else [],
            "corridor_shooters": bastions,
            "remaining_shooters": rem_sh_fb,
            "corridor_s": [],
        }

    # Build Row 1 with clean 18 m corridors (strictly preserving >= 16.0 m corridor gap under span fit!)
    r1_xs, _ = _row_coords_with_corridors(ws1, m_step_eff, melee_gap_m, corr_gaps, CORRIDOR_GAP_M)
    r1_xs = _fit_row_within_span(
        r1_xs, ws1, max_half_s, min_gap=min_norm_gap, corridor_gaps=corr_gaps, min_corridor_gap=CORRIDOR_MIN_GAP_M
    )
    r1_dbs = [0.0] * n1
    corr_s: List[float] = []
    for g in corr_gaps:
        # Exact edge-to-edge gap midpoint (handles asymmetric neighbor infantry widths cleanly!)
        right_edge_l = r1_xs[g] + 0.5 * ws1[g]
        left_edge_r = r1_xs[g + 1] - 0.5 * ws1[g + 1]
        corr_s.append(0.5 * (right_edge_l + left_edge_r))
        r1_dbs[g] = CORRIDOR_ANGLE_DEG
        r1_dbs[g + 1] = -CORRIDOR_ANGLE_DEG

    # Assign 1 direct shooter per corridor at f = -24 m behind Row 1 throat
    corridor_shooters: List[Dict[str, Any]] = []
    used_direct = set()
    for cs, u in zip(corr_s, direct_sh):
        wb = min(float(u["w"]), 32.0)
        corridor_shooters.append({
            "unit": u, "s": cs, "f_rel_r1": -CORRIDOR_SHOOTER_BACK_M,
            "db": 0.0, "w": wb,
        })
        used_direct.add(u["id"])
    rem_sh = [u for u in direct_sh if u["id"] not in used_direct] + arch_sh

    # Vacate Row 2 melee slots directly behind corridors -> move them to non-corridor gaps / outer flanks!
    r2_xs: List[float] = []
    if len(m_rows) > 1 and m_rows[1]:
        row2 = m_rows[1]
        ws2 = [float(u["w"]) for u in row2]
        step_est = (r1_xs[-1] - r1_xs[0]) / max(n1 - 1, 1) if n1 > 1 else m_step_eff
        # Interior non-corridor gaps first
        open_slots = [
            0.5 * (r1_xs[g] + r1_xs[g + 1])
            for g in range(n1 - 1)
            if g not in set(corr_gaps) and all(abs(0.5 * (r1_xs[g] + r1_xs[g + 1]) - cs) > 22.0 for cs in corr_s)
        ]
        # Outer flank support slots (half-step outside left & right ends of Row 1)
        left_out = r1_xs[0] - 0.55 * step_est
        right_out = r1_xs[-1] + 0.55 * step_est
        toggle = 0
        while len(open_slots) < len(row2):
            if toggle % 2 == 0:
                open_slots.insert(0, left_out)
                left_out -= max(m_step_eff, 36.0)
            else:
                open_slots.append(right_out)
                right_out += max(m_step_eff, 36.0)
            toggle += 1
        # Select symmetric subset of open_slots matching len(row2)
        if len(open_slots) > len(row2):
            open_slots.sort()
            idxs = [int(round(i * (len(open_slots) - 1) / max(len(row2) - 1, 1))) for i in range(len(row2))]
            for j in range(1, len(idxs)):
                if idxs[j] <= idxs[j - 1]:
                    idxs[j] = min(len(open_slots) - 1, idxs[j - 1] + 1)
            r2_xs = [open_slots[idx] for idx in idxs]
        else:
            r2_xs = sorted(open_slots[:len(row2)])
        # Ensure non-overlap among Row 2 units AND keep laterally clear of every corridor_s (NEVER re-center onto corr_s!)
        r2_xs.sort()
        for _ in range(4):
            # 1. Push any Row 2 unit overlapping a corridor shooter laterally clear of corr_s
            for i in range(len(r2_xs)):
                min_clear = 0.5 * (ws2[i] + 32.0) + 4.0
                for cs in corr_s:
                    if abs(r2_xs[i] - cs) < min_clear:
                        left_c = cs - min_clear
                        right_c = cs + min_clear
                        lim_i = max_half_s - 0.5 * ws2[i]
                        # Prefer side that stays inside [-lim_i, +lim_i] and closer to current position
                        cands_lr = []
                        if abs(left_c) <= lim_i + 1e-6:
                            cands_lr.append((abs(left_c - r2_xs[i]), left_c))
                        if abs(right_c) <= lim_i + 1e-6:
                            cands_lr.append((abs(right_c - r2_xs[i]), right_c))
                        if cands_lr:
                            r2_xs[i] = min(cands_lr, key=lambda t: t[0])[1]
                        else:
                            r2_xs[i] = left_c if abs(left_c) < abs(right_c) else right_c
            # 2. Enforce pairwise non-overlap in Row 2
            r2_xs.sort()
            for i in range(1, len(r2_xs)):
                need = 0.5 * (ws2[i - 1] + ws2[i]) + melee_gap_m
                if r2_xs[i] - r2_xs[i - 1] < need:
                    r2_xs[i] = r2_xs[i - 1] + need
            # 3. Clamp to [-max_half_s, +max_half_s] by shifting minimally (preserving corridor clearance!)
            lo_ov = min(x - 0.5 * w for x, w in zip(r2_xs, ws2)) + max_half_s
            hi_ov = max(x + 0.5 * w for x, w in zip(r2_xs, ws2)) - max_half_s
            if lo_ov < 0.0 and hi_ov <= 0.0:
                r2_xs = [x - lo_ov for x in r2_xs]
            elif hi_ov > 0.0 and lo_ov >= 0.0:
                r2_xs = [x - hi_ov for x in r2_xs]
            elif lo_ov < 0.0 or hi_ov > 0.0:
                r2_xs = _fit_row_within_span(r2_xs, ws2, max_half_s, min_gap=4.0)
                break

    return {
        "r1_xs": r1_xs,
        "r1_dbs": r1_dbs,
        "r2_xs": r2_xs,
        "corridor_shooters": corridor_shooters,
        "remaining_shooters": rem_sh,
        "corridor_s": corr_s,
    }


def _g0_centers_and_ref(
    g0_pts: Sequence[Tuple[float, float]],
    own_zone: Dict[str, float],
    height_at: Any,
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float, float, float]:
    """Compute `(g0_front_xy, g0_all_xy, f_g0_front, f_g0_all, s_g0_front, h_ref)` in `own_zone` axes."""
    zx, zz = float(own_zone["x"]), float(own_zone["z"])
    zrad = math.radians(float(own_zone["b"]))
    cz, sz = math.cos(zrad), math.sin(zrad)

    g0_all_cx = sum(p[0] for p in g0_pts) / len(g0_pts)
    g0_all_cz = sum(p[1] for p in g0_pts) / len(g0_pts)
    g0_fs = [(p[0] - zx) * sz + (p[1] - zz) * cz for p in g0_pts]
    max_f = max(g0_fs)
    front_pts = [p for p, fv in zip(g0_pts, g0_fs) if fv >= max_f - 35.0] or list(g0_pts)
    g0_fx = sum(p[0] for p in front_pts) / len(front_pts)
    g0_fz = sum(p[1] for p in front_pts) / len(front_pts)

    f_front = (g0_fx - zx) * sz + (g0_fz - zz) * cz
    s_front = (g0_fx - zx) * cz - (g0_fz - zz) * sz
    f_all = (g0_all_cx - zx) * sz + (g0_all_cz - zz) * cz
    h_ref = min(float(height_at(g0_fx, g0_fz)), float(height_at(g0_all_cx, g0_all_cz)))
    return (g0_fx, g0_fz), (g0_all_cx, g0_all_cz), f_front, f_all, s_front, h_ref


def g2_cliff_split_counts(
    g0_pts: Sequence[Tuple[float, float]],
    g2_pts: Sequence[Tuple[float, float]],
    own_zone: Dict[str, float],
    seg_blocked: Any,
    height_at: Any,
    *,
    max_drop_m: float = 15.0,
) -> Tuple[int, int]:
    """Count `(n_cliff_split, n_low)` among `G2` shooters relative to `G0` front-line & overall centers:
      - `n_cliff_split`: any of 3 interior segment points `t in (0.25, 0.50, 0.75)` from `G2` to `G0` hits `blocked == 1`.
      - `n_low`: `h_g2 < h_g0 - max_drop_m` (15m)."""
    if not g0_pts or not g2_pts:
        return 0, 0
    (g0_fx, g0_fz), (g0_ax, g0_az), _, _, _, h_ref = _g0_centers_and_ref(g0_pts, own_zone, height_at)
    n_split = 0
    n_low = 0
    for ux, uz in g2_pts:
        hit = False
        for gx, gz in ((g0_fx, g0_fz), (g0_ax, g0_az)):
            for t in (0.25, 0.50, 0.75):
                if seg_blocked(ux + t * (gx - ux), uz + t * (gz - uz)):
                    hit = True
                    break
            if hit:
                break
        if hit:
            n_split += 1
        if float(height_at(ux, uz)) < h_ref - float(max_drop_m):
            n_low += 1
    return n_split, n_low


def repair_g2_cliff_split(
    g0_pts: Sequence[Tuple[float, float]],
    g2_specs: Sequence[Tuple[Any, float, float, float, float]],
    all_pts: Dict[Any, Tuple[float, ...]],
    own_zone: Dict[str, float],
    is_blocked: Any,
    seg_blocked: Any,
    height_at: Any,
    *,
    edge_pad: float = 4.0,
    min_behind_m: float = 18.0,
    max_drop_m: float = 15.0,
) -> Dict[Any, Tuple[float, float]]:
    """Shared sim+live geometric repair for `G2` shooters split from `G0` by an impassable cliff wall
    or dropped > 15m below `G0` (e.g. `gen_mountains_01` `OBLIQUE_LEFT`):
    nudges ONLY affected `G2` shooters onto the clear side of the cliff inside `own_zone`, strictly
    `>= min_behind_m` (18m) behind `G0`, with zero rectangle overlaps and zero cliff barriers."""
    if not g0_pts or not g2_specs:
        return {}
    zx, zz = float(own_zone["x"]), float(own_zone["z"])
    zrad = math.radians(float(own_zone["b"]))
    cz, sz = math.cos(zrad), math.sin(zrad)
    half_f = float(own_zone["front"]) / 2.0 - float(edge_pad)
    half_d = float(own_zone["depth"]) / 2.0 - float(edge_pad)

    (g0_fx, g0_fz), (g0_ax, g0_az), f_front, f_all, s_front, h_ref = _g0_centers_and_ref(g0_pts, own_zone, height_at)
    g0_sf_loc: List[Tuple[float, float]] = [
        ((float(gx) - zx) * cz - (float(gz) - zz) * sz, (float(gx) - zx) * sz + (float(gz) - zz) * cz)
        for gx, gz in g0_pts
    ]

    def _local_cover_f_g0(sc: float) -> float:
        cov = [gf for gs, gf in g0_sf_loc if abs(gs - sc) <= 28.0]
        if cov:
            return float(min(cov))
        return float(min(g0_sf_loc, key=lambda t: abs(t[0] - sc))[1])

    # Track every unit's (s_loc, f_loc, hs, hf) in own_zone axes for exact non-overlap checking
    boxes_cur: Dict[Any, Tuple[float, float, float, float]] = {}
    for oid, tup in all_pts.items():
        ox, oz = float(tup[0]), float(tup[1])
        os_loc = (ox - zx) * cz - (oz - zz) * sz
        of_loc = (ox - zx) * sz + (oz - zz) * cz
        ohs = float(tup[2]) if len(tup) >= 4 else 16.0
        ohf = float(tup[3]) if len(tup) >= 4 else 6.0
        boxes_cur[oid] = (os_loc, of_loc, ohs, ohf)
    overrides: Dict[Any, Tuple[float, float]] = {}

    def _seg_clear(nx: float, nz: float) -> bool:
        for gx, gz in ((g0_fx, g0_fz), (g0_ax, g0_az)):
            for t in (0.25, 0.50, 0.75):
                if seg_blocked(nx + t * (gx - nx), nz + t * (gz - nz)):
                    return False
        return True

    def _box_overlaps(uid_c: Any, sc: float, fc: float, hs_c: float, hf_c: float, pad_m: float) -> bool:
        for oid, (os_l, of_l, ohs, ohf) in boxes_cur.items():
            if oid == uid_c:
                continue
            if abs(sc - os_l) < (hs_c + ohs + pad_m) and abs(fc - of_l) < (hf_c + ohf + pad_m):
                return True
        return False

    for uid, ux0, uz0, hs_u, hf_u in g2_specs:
        bad_blk = bool(is_blocked(ux0, uz0))
        bad_seg = not _seg_clear(ux0, uz0)
        bad_low = float(height_at(ux0, uz0)) < h_ref - float(max_drop_m)
        if not (bad_blk or bad_seg or bad_low):
            continue

        s0 = (ux0 - zx) * cz - (uz0 - zz) * sz
        f_lim = min(f_front, f_all) - float(min_behind_m)
        if f_lim < -half_d + hf_u:
            f_lim = f_front - float(min_behind_m)
        f_hi = min(half_d - hf_u, f_lim)
        f_lo = -half_d + hf_u
        s_lo = -half_f + hs_u
        s_hi = half_f - hs_u
        if f_hi < f_lo or s_hi < s_lo:
            continue

        # Build clean 6m x 4m candidate grid inside own_zone strictly behind G0
        s_pref = 0.65 * s_front + 0.35 * s0
        f_pref = max(f_lo, min(f_hi, f_front - 40.0))
        cands = []
        s_cur = s_lo
        while s_cur <= s_hi + 1e-6:
            f_cur = f_hi
            while f_cur >= f_lo - 1e-6:
                d_pref = (s_cur - s_pref) ** 2 + 1.5 * (f_cur - f_pref) ** 2
                cands.append((d_pref, s_cur, f_cur))
                f_cur -= 4.0
            s_cur += 6.0
        cands.sort(key=lambda t: t[0])

        chosen = None
        for enforce_standoff in (True, False):
            for enforce_h in (True, False):
                for pad_m in (5.0, 2.5, 1.0, 0.25):
                    for _, sc, fc in cands:
                        if enforce_standoff and (_local_cover_f_g0(sc) - fc) < 36.5:
                            continue
                        if _box_overlaps(uid, sc, fc, hs_u, hf_u, pad_m):
                            continue
                        nx = zx + sc * cz + fc * sz
                        nz = zz - sc * sz + fc * cz
                        if is_blocked(nx, nz):
                            continue
                        if not _seg_clear(nx, nz):
                            continue
                        if enforce_h and float(height_at(nx, nz)) < h_ref - float(max_drop_m):
                            continue
                        chosen = (nx, nz, sc, fc)
                        break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break

        if chosen is not None:
            nx, nz, sc, fc = chosen
            boxes_cur[uid] = (sc, fc, hs_u, hf_u)
            overrides[uid] = (nx, nz)

    return overrides


def is_slot_laterally_covered(
    sh_s: float,
    sh_f: float,
    sh_hd: float,
    g0_sf: Sequence[Tuple[float, float, float, float]],
    *,
    lat_margin_m: float = 14.0,
    min_edge_clear_m: float = 6.0,
) -> bool:
    """True iff shooter slot `(sh_s, sh_f)` (half-depth `sh_hd`) is laterally covered behind live `G0` infantry
    `g0_sf = [(g_s, g_f, g_hw, g_hd), ...]` along the combat forward axis:
      1. At least one live `G0` unit lies within lateral cover reach `|g_s - sh_s| <= g_hw + lat_margin_m`
         (covers both direct rear slots and 18 m direct-fire corridors, while rejecting unguarded flank overhang).
      2. At least one such laterally-covering `G0` unit has its rear edge `(g_f - g_hd)` strictly ahead of
         the shooter's front edge `(sh_f + sh_hd)` by `>= min_edge_clear_m`."""
    if not g0_sf:
        return False
    sh_front = float(sh_f) + float(sh_hd)
    for g_s, g_f, g_hw, g_hd in g0_sf:
        if abs(float(g_s) - float(sh_s)) <= float(g_hw) + float(lat_margin_m):
            if (float(g_f) - float(g_hd)) - sh_front >= float(min_edge_clear_m):
                return True
    return False


def nudge_displaced_shooter(
    ux0: float,
    uz0: float,
    hs_u: float,
    hf_u: float,
    g0_boxes: Sequence[Tuple[float, float, float, float]],
    other_boxes: Sequence[Tuple[float, float, float, float]],
    own_zone: Dict[str, float],
    is_blocked: Any,
    *,
    edge_pad: float = 4.0,
    min_clearances: Sequence[float] = (36.0, 25.0, 12.0),
    lat_margin_m: float = 14.0,
    min_edge_clear_m: float = 8.0,
) -> Optional[Tuple[float, float]]:
    """Shared sim+bridge local cliff/rock avoidance ONLY for a displaced `G2` shooter whose initial slot
    is blocked/OOB inside `own_zone`:
      - Searches passable, in-zone, non-overlapping slots that lie:
        1) within `G0`'s covered lateral flank span `[g0_s_lo, g0_s_hi]`,
        2) laterally covered behind the local `G0` front (`is_slot_laterally_covered`), and
        3) closest to the original shooter row depth & lateral slot (penalizing forward protrusion).
      - Tries clearance tiers in `min_clearances` (`36 m -> 25 m -> 12 m`) with rectangle non-overlap checks.
      - Returns `(nx, nz)` or `None` (caller falls back to legacy passable nudge only if even 12 m finds nothing)."""
    if not g0_boxes:
        return None
    zx, zz = float(own_zone["x"]), float(own_zone["z"])
    zrad = math.radians(float(own_zone["b"]))
    cz, sz = math.cos(zrad), math.sin(zrad)
    s_lim = float(own_zone["front"]) / 2.0 - float(edge_pad) - float(hs_u)
    f_lim = float(own_zone["depth"]) / 2.0 - float(edge_pad) - float(hf_u)
    if s_lim <= 0.0 or f_lim <= 0.0:
        return None

    s0 = (float(ux0) - zx) * cz - (float(uz0) - zz) * sz
    f0 = (float(ux0) - zx) * sz + (float(uz0) - zz) * cz

    g0_sf: List[Tuple[float, float, float, float]] = []
    for gx, gz, g_hs, g_hf in g0_boxes:
        gs = (float(gx) - zx) * cz - (float(gz) - zz) * sz
        gf = (float(gx) - zx) * sz + (float(gz) - zz) * cz
        g0_sf.append((gs, gf, float(g_hs), float(g_hf)))
    g0_s_lo = min(gs - g_hs for gs, _, g_hs, _ in g0_sf)
    g0_s_hi = max(gs + g_hs for gs, _, g_hs, _ in g0_sf)

    oth_sf: List[Tuple[float, float, float, float]] = []
    for ox, oz, o_hs, o_hf in other_boxes:
        os_l = (float(ox) - zx) * cz - (float(oz) - zz) * sz
        of_l = (float(ox) - zx) * sz + (float(oz) - zz) * cz
        oth_sf.append((os_l, of_l, float(o_hs), float(o_hf)))

    ds_grid = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0, -70.0, 70.0, -80.0, 80.0)
    df_grid = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, -60.0)
    anchors_s = [s0]
    s_clamped = max(g0_s_lo, min(g0_s_hi, s0))
    if abs(s_clamped - s0) > 1.0:
        anchors_s.append(s_clamped)

    seen = set()
    cands: List[Tuple[float, float, float, float, float]] = []
    for sa in anchors_s:
        for df in df_grid:
            fc = f0 + df
            if abs(fc) > f_lim:
                continue
            for ds in ds_grid:
                sc = sa + ds
                if abs(sc) > s_lim:
                    continue
                if sc < g0_s_lo - 1e-6 or sc > g0_s_hi + 1e-6:
                    continue
                key = (round(sc, 2), round(fc, 2))
                if key in seen:
                    continue
                seen.add(key)
                if not is_slot_laterally_covered(
                    sc, fc, float(hf_u), g0_sf,
                    lat_margin_m=lat_margin_m, min_edge_clear_m=min_edge_clear_m,
                ):
                    continue
                nx = zx + sc * cz + fc * sz
                nz = zz - sc * sz + fc * cz
                if is_blocked(nx, nz):
                    continue
                fwd_pen = 500.0 if (fc > f0 + 4.0) else 0.0
                cost = (sc - s0) ** 2 + 2.5 * (fc - f0) ** 2 + fwd_pen
                cands.append((cost, sc, fc, nx, nz))

    if not cands:
        return None
    cands.sort(key=lambda t: t[0])

    def _local_cover_f_nudge(sc: float) -> float:
        cov = [gf for gs, gf, g_hs, _ in g0_sf if abs(gs - sc) <= g_hs + 12.0]
        if cov:
            return float(min(cov))
        return float(min(g0_sf, key=lambda t: abs(t[0] - sc))[1])

    cands_safe = [c for c in cands if (_local_cover_f_nudge(c[1]) - c[2]) >= 36.5]
    cands_rest = [c for c in cands if (_local_cover_f_nudge(c[1]) - c[2]) < 36.5]

    hs_f, hf_f = float(hs_u), float(hf_u)
    for pool in (cands_safe, cands_rest):
        if not pool:
            continue
        for min_d in min_clearances:
            min_d2 = float(min_d) * float(min_d)
            for _, sc, fc, nx, nz in pool:
                ok = True
                for os_l, of_l, o_hs, o_hf in oth_sf:
                    ds_o = sc - os_l
                    df_o = fc - of_l
                    if (ds_o * ds_o + df_o * df_o) < min_d2:
                        ok = False
                        break
                    if abs(ds_o) < (hs_f + o_hs + 2.0) and abs(df_o) < (hf_f + o_hf + 2.0):
                        ok = False
                        break
                if ok:
                    return (float(nx), float(nz))
    return None


def build_archetype_local(
    archetype: str,
    melee: Sequence[Mapping[str, Any]],
    shooters: Sequence[Mapping[str, Any]],
    lords: Sequence[Mapping[str, Any]],
    escort: Sequence[Mapping[str, Any]],
    *,
    max_half_s: float = 180.0,
    span_width_m: float = 0.0,
) -> List[Dict[str, Any]]:
    """Shared local `(s, f, db, w)` layout for the 4 L<->R-symmetric S3 tactical archetypes
    (used 1:1 by both simulator `s1_branch._deploy_plan_units` and WH3 `bridge/companion/deploy._layout_points`):
      - `WIDE_SKIRMISH_LINE`: wide 1-rank shooter line (ZERO 2-rank stacking) behind a spread front melee screen.
      - `DOUBLE_ENVELOPMENT`: refused center + shooters in fire pocket, strong forward left & right melee horns angled inward.
      - `DEEP_RESERVE`: two-echelon defense — sturdy front melee line, shooters behind, dedicated 2nd-line melee reserve behind shooters.
      - `SPLIT_WINGS`: two independent left & right task forces (each with melee screen + rear shooters) framing an open center kill-zone."""
    row_half_cap = min(float(max_half_s), max(100.0, 0.5 * float(span_width_m))) if span_width_m > 0.0 else float(max_half_s)
    m_all = list(melee) + list(escort)
    s_all = list(shooters)
    l_all = list(lords)
    items: List[Dict[str, Any]] = []

    def _add_row(units, f_off, s_min, s_max, db=0.0, prio=1, min_step=34.0, w_cap=32.0):
        k = len(units)
        if k == 0:
            return []
        ws = [min(float(u.get("w", 28.0)), w_cap) for u in units]
        if k == 1:
            xs = [0.5 * (s_min + s_max)]
        else:
            avail = max(10.0, (s_max - s_min) - 0.5 * (ws[0] + ws[-1]))
            step = max(min_step, avail / float(k - 1))
            tot = step * float(k - 1)
            if tot > avail:
                step = avail / float(k - 1)
                tot = avail
            mid = 0.5 * (s_min + s_max)
            xs = [mid - 0.5 * tot + i * step for i in range(k)]
        xs = _fit_row_within_span(xs, ws, row_half_cap, min_gap=4.0)
        out_xs = []
        for u, sc, w in zip(units, xs, ws):
            items.append({
                "id": u["id"], "s": float(sc), "f": float(f_off),
                "db": float(db), "w": float(w), "prio": int(prio),
            })
            out_xs.append(float(sc))
        return out_xs

    if archetype == "WIDE_SKIRMISH_LINE":
        # Wide single-rank shooter line (zero 2-rank stacking) behind a spread front melee screen
        n_m = len(m_all)
        n1 = min(n_m, max(6, min(10, int(2.0 * row_half_cap // 34.0))))
        m1, m2 = m_all[:n1], m_all[n1:]
        _add_row(m1, +24.0, -row_half_cap + 12.0, +row_half_cap - 12.0, db=0.0, prio=0, min_step=36.0, w_cap=30.0)
        if m2:
            _add_row(m2, +2.0, -row_half_cap * 0.72, +row_half_cap * 0.72, db=0.0, prio=1, min_step=36.0, w_cap=30.0)
        # ALL shooters in 1 wide rank with clean >= 34m separation
        sh_f = -24.0 if not m2 else -26.0
        _add_row(s_all, sh_f, -row_half_cap + 8.0, +row_half_cap - 8.0, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
        if l_all:
            _add_row(l_all, 0.0 if not m2 else -12.0, -10.0, 10.0, db=0.0, prio=2, min_step=12.0, w_cap=12.0)

    elif archetype == "DOUBLE_ENVELOPMENT":
        # Cannae / horns: strong forward left & right melee wings angled inward + refused center & fire pocket
        # Sort heaviest/shielded into center/horns symmetrically
        m_sorted = sorted(m_all, key=lambda u: (0 if u.get("shielded") else 1, -float(u.get("ap", 0.0)), int(u.get("slot_no", 0))))
        n_m = len(m_sorted)
        n_ctr = max(1, min(4, int(round(n_m * 0.30))))
        # Guarantee exact L<->R wing count symmetry (`len(m_left) == len(m_right)`) by assigning odd remainder to center!
        if (n_m - n_ctr) % 2 == 1:
            n_ctr = (n_ctr + 1) if n_ctr < n_m - 2 else max(1, n_ctr - 1)
        rem_m = m_sorted[n_ctr:]
        m_ctr = m_sorted[:n_ctr]
        m_left = rem_m[0::2]
        m_right = rem_m[1::2]
        wing_in = max(48.0, row_half_cap * 0.34)
        wing_out = max(wing_in + 36.0, row_half_cap - 10.0)
        # Left horn (s < 0, forward +24m, angled +12 deg right toward pocket)
        _add_row(m_left[:4], +24.0, -wing_out, -wing_in, db=+12.0, prio=0, min_step=34.0, w_cap=28.0)
        if len(m_left) > 4:
            _add_row(m_left[4:], 0.0, -wing_out, -wing_in, db=+8.0, prio=1, min_step=34.0, w_cap=28.0)
        # Right horn (s > 0, forward +24m, angled -12 deg left toward pocket)
        _add_row(m_right[:4], +24.0, +wing_in, +wing_out, db=-12.0, prio=0, min_step=34.0, w_cap=28.0)
        if len(m_right) > 4:
            _add_row(m_right[4:], 0.0, +wing_in, +wing_out, db=-8.0, prio=1, min_step=34.0, w_cap=28.0)
        # Refused center
        _add_row(m_ctr, -8.0, -wing_in + 12.0, +wing_in - 12.0, db=0.0, prio=0, min_step=34.0, w_cap=28.0)
        # Shooters inside open center firing pocket
        if len(s_all) <= 5:
            _add_row(s_all, -38.0, -row_half_cap * 0.72, +row_half_cap * 0.72, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
        else:
            half_s = (len(s_all) + 1) // 2
            _add_row(s_all[:half_s], -34.0, -row_half_cap * 0.72, +row_half_cap * 0.72, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
            _add_row(s_all[half_s:], -56.0, -row_half_cap * 0.65, +row_half_cap * 0.65, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
        if l_all:
            _add_row(l_all, -22.0, -10.0, 10.0, db=0.0, prio=2, min_step=12.0, w_cap=12.0)

    elif archetype == "DEEP_RESERVE":
        # Two-echelon defense: front shield line + shooters + dedicated 2nd-line counter-punch reserve behind shooters
        m_front_pref = [u for u in m_all if u.get("shielded") and not u.get("anti_large")]
        m_res_pref = [u for u in m_all if u not in m_front_pref]
        n_res = max(2, min(5, int(round(len(m_all) * 0.35))))
        ordered = m_front_pref + m_res_pref
        m_res = ordered[-n_res:]
        m_fr = ordered[:-n_res]
        if not m_fr:
            m_fr, m_res = m_all, []
        _add_row(m_fr[:7], +28.0, -row_half_cap * 0.85, +row_half_cap * 0.85, db=0.0, prio=0, min_step=36.0, w_cap=28.0)
        if len(m_fr) > 7:
            _add_row(m_fr[7:], +6.0, -row_half_cap * 0.75, +row_half_cap * 0.75, db=0.0, prio=1, min_step=36.0, w_cap=28.0)
        # Shooters in protected mid-layer
        if len(s_all) <= 6:
            _add_row(s_all, -16.0, -row_half_cap * 0.85, +row_half_cap * 0.85, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
        else:
            half_s = (len(s_all) + 1) // 2
            _add_row(s_all[:half_s], -14.0, -row_half_cap * 0.85, +row_half_cap * 0.85, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
            _add_row(s_all[half_s:], -36.0, -row_half_cap * 0.75, +row_half_cap * 0.75, db=0.0, prio=2, min_step=36.0, w_cap=30.0)
        # Dedicated 2nd-line reserve behind shooters
        res_f = -46.0 if len(s_all) <= 6 else -60.0
        _add_row(m_res, res_f, -row_half_cap * 0.78, +row_half_cap * 0.78, db=0.0, prio=1, min_step=38.0, w_cap=28.0)
        if l_all:
            _add_row(l_all, 0.0, -10.0, 10.0, db=0.0, prio=2, min_step=12.0, w_cap=12.0)

    elif archetype == "SPLIT_WINGS":
        # Two self-contained left & right task forces framing an open center fire-corridor (~60-70m gap)
        m_left = m_all[0::2]
        m_right = m_all[1::2]
        s_left = s_all[0::2]
        s_right = s_all[1::2]
        gap_half = max(32.0, min(46.0, row_half_cap * 0.24))
        wing_out = max(gap_half + 42.0, row_half_cap - 8.0)
        # Left wing (melee screen + own rear shooters)
        _add_row(m_left[:4], +22.0, -wing_out, -gap_half, db=+6.0, prio=0, min_step=34.0, w_cap=28.0)
        if len(m_left) > 4:
            _add_row(m_left[4:], -2.0, -wing_out, -gap_half, db=+4.0, prio=1, min_step=34.0, w_cap=28.0)
        _add_row(s_left, -30.0, -wing_out, -gap_half, db=+4.0, prio=2, min_step=34.0, w_cap=28.0)
        # Right wing (melee screen + own rear shooters)
        _add_row(m_right[:4], +22.0, +gap_half, +wing_out, db=-6.0, prio=0, min_step=34.0, w_cap=28.0)
        if len(m_right) > 4:
            _add_row(m_right[4:], -2.0, +gap_half, +wing_out, db=-4.0, prio=1, min_step=34.0, w_cap=28.0)
        _add_row(s_right, -30.0, +gap_half, +wing_out, db=-4.0, prio=2, min_step=34.0, w_cap=28.0)
        if l_all:
            _add_row(l_all, -40.0, -10.0, 10.0, db=0.0, prio=2, min_step=12.0, w_cap=12.0)

    if items:
        _resolve_overlaps_local(items, max_half_s=row_half_cap, depth_clear_m=21.0)
    return items
