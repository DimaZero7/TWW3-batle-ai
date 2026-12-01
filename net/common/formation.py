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


def _resolve_overlaps_local(
    items: List[Dict[str, Any]],
    max_half_s: float,
    depth_clear_m: float = 15.0,
    lat_gap_m: float = 4.5,
    min_center_dist_m: float = 10.0,
) -> None:
    """Fast pairwise local (s, f) overlap guard ensuring ZERO unit box overlaps (DP.errors == 0)
    and pairwise center separation >= `min_center_dist_m` (10 m)."""
    for _ in range(12):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                df = abs(a["f"] - b["f"])
                ds = abs(a["s"] - b["s"])
                need_s = max(0.5 * (a["w"] + b["w"]) + lat_gap_m, min_center_dist_m)
                too_close = (df < depth_clear_m and ds < need_s) or (math.hypot(ds, df) < min_center_dist_m)
                if too_close:
                    pa, pb = a.get("prio", 2), b.get("prio", 2)
                    target = b if pb >= pa else a
                    other = a if target is b else b
                    sgn = 1.0 if target["s"] >= other["s"] else -1.0
                    cand_s = other["s"] + sgn * need_s
                    if abs(cand_s) + 0.5 * target["w"] <= max_half_s:
                        target["s"] = cand_s
                    elif abs(other["s"] - sgn * need_s) + 0.5 * target["w"] <= max_half_s:
                        target["s"] = other["s"] - sgn * need_s
                    else:
                        target["f"] = min(a["f"], b["f"]) - max(depth_clear_m, min_center_dist_m)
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

    # --- 1. Partition front melee into Refused Wing, Center Hinge, Strike Row 1, and Row 2 Reserve ---
    n1 = min(6, (n_m + 2) // 2) if n_m > 6 else n_m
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

    # Strike wing Row 1: promote unshielded high-AP greatswords FIRST, then highest AP
    strike_pool = sorted(
        melee_units,
        key=lambda u: (0 if (not u["shielded"] and u["ap"] >= 10.0) else (1 if not u["shielded"] else 2), -u["ap"], u["slot_no"]),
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
    direct_sh = [u for u in shooter_units if u["direct"]]
    arch_sh = [u for u in shooter_units if not u["direct"]]

    # Check if we also open an 18m corridor inside the strike wing (when >= 3 direct shooters & >= 2 strike units
    # AND lateral span can comfortably hold a >= 16m corridor without compressing below CORRIDOR_MIN_GAP_M!)
    est_front_w = (
        sum(float(u["w"]) for u in ref_u)
        + sum(float(u["w"]) for u in hinge_u)
        + sum(float(u["w"]) for u in strike_r1)
        + max(0, len(ref_u) + len(hinge_u) + len(strike_r1) - 2) * MELEE_GAP_M
        + CORRIDOR_MIN_GAP_M
    )
    strike_corr_gap = (
        use_corridors
        and len(direct_sh) >= 3
        and len(strike_r1) >= 2
        and (est_front_w <= 2.0 * max_half_s - 8.0)
    )
    strike_step_gap = CORRIDOR_GAP_M if strike_corr_gap else MELEE_GAP_M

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
            g_use = strike_step_gap if (strike_corr_gap and i == 0) else MELEE_GAP_M
            step = max(38.0 if g_use < 12.0 else 0.0, 0.5 * (float(strike_r1[i]["w"]) + float(strike_r1[i + 1]["w"])) + g_use)
            strike_xs.append(strike_xs[-1] + step)
            if strike_corr_gap and i == 0:
                right_edge_l = strike_xs[0] + 0.5 * float(strike_r1[0]["w"])
                left_edge_r = strike_xs[1] - 0.5 * float(strike_r1[1]["w"])
                corridor_s_list.append(0.5 * (right_edge_l + left_edge_r))
        for i, (u, sx) in enumerate(zip(strike_r1, strike_xs)):
            db_u = 0.0
            if strike_corr_gap and i == 0:
                db_u = CORRIDOR_ANGLE_DEG
            elif strike_corr_gap and i == 1:
                db_u = -CORRIDOR_ANGLE_DEG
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
    W_melee = max(m_s_hi - m_s_lo, 40.0)

    # --- 3. Lord behind the hinge ---
    for i, u in enumerate(lord_units):
        items.append({
            "id": u["id"], "s": s_hinge + (i - (len(lord_units) - 1) / 2.0) * 10.0,
            "f": -25.0, "db": 0.0, "w": float(u["w"]), "role": "lord", "prio": 2,
        })

    # --- 4. Direct-fire handgunners in hinge pocket (angled -12 deg toward refused left wing!) ---
    #    (+ 1 aligned to strike corridor if opened!)
    pocket_sh = list(direct_sh)
    corr_sh = None
    if corridor_s_list and len(pocket_sh) >= 3:
        corr_sh = pocket_sh.pop(-1)
        w_c = min(float(corr_sh["w"]), 32.0)
        items.append({
            "id": corr_sh["id"], "s": corridor_s_list[0], "f": -CORRIDOR_SHOOTER_BACK_M,
            "db": 0.0, "w": w_c, "role": "direct_corridor", "prio": 2,
        })

    sh_f_pocket = -52.0
    if pocket_sh:
        n_pk = len(pocket_sh)
        pk_step = max(SHOOTER_MIN_STEP_M, 38.0)
        for idx_p, u in enumerate(pocket_sh):
            w_p = min(float(u["w"]), 30.0)
            s_p = s_hinge + 10.0 + (idx_p - (n_pk - 1) / 2.0) * pk_step
            items.append({
                "id": u["id"], "s": s_p, "f": sh_f_pocket,
                "db": -OBLIQUE_POCKET_ANGLE_DEG, "w": w_p, "role": "hinge_pocket", "prio": 2,
            })

    # --- 5. Arching shooters centered behind hinge + strike wing (+0.20 * W_melee) ---
    sh_f_arch_vals: List[float] = []
    if arch_sh:
        arch_center_s = 0.20 * W_melee
        # Split arching into 1 or 2 compact rows (max 4 per row so they fit cleanly behind strike wing)
        if len(arch_sh) <= 4:
            a_rows = [arch_sh]
        else:
            r1n = (len(arch_sh) + 1) // 2
            a_rows = [arch_sh[:r1n], arch_sh[r1n:]]
        f_arch0 = -78.0 if pocket_sh else -56.0
        for ri, a_row in enumerate(a_rows):
            f_row = f_arch0 - ri * 30.0
            sh_f_arch_vals.append(f_row)
            ws_a = [min(float(u["w"]), 30.0) for u in a_row]
            step_a = max(SHOOTER_MIN_STEP_M, 38.0)
            xs_a, _ = _row_coords_with_corridors(ws_a, step_a, SHOOTER_GAP_M, [])
            for u, sx, wa in zip(a_row, xs_a, ws_a):
                items.append({
                    "id": u["id"], "s": arch_center_s + sx, "f": f_row,
                    "db": 0.0, "w": wa, "role": "arching", "prio": 2,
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
        f_esc_mid = (sum(it["f"] for it in sh_items) / len(sh_items)) if sh_items else -56.0
        if anchor_ref >= 0.5 and len(escort_units) == 2:
            # Anchor protects refused left flank -> place BOTH escorts guarding the open right wing!
            w_e0, w_e1 = float(escort_units[0]["w"]), float(escort_units[1]["w"])
            s_open = min(max_half_s - 0.5 * max(w_e0, w_e1) - 4.0, s_sh_hi + 0.5 * max(w_e0, w_e1) + 14.0)
            items.append({
                "id": escort_units[0]["id"], "s": s_open, "f": max(-46.0, f_esc_mid + 16.0),
                "db": 35.0, "w": w_e0, "role": "escort", "prio": 3,
            })
            items.append({
                "id": escort_units[1]["id"], "s": s_open, "f": min(-78.0, f_esc_mid - 16.0),
                "db": 35.0, "w": w_e1, "role": "escort", "prio": 3,
            })
        else:
            for ei, u in enumerate(escort_units):
                sgn = -1.0 if ei == 0 else 1.0
                we = float(u["w"])
                s_e = (s_sh_lo - 0.5 * we - 14.0) if ei == 0 else (s_sh_hi + 0.5 * we + 14.0)
                s_e = max(-(max_half_s - 0.5 * we - 4.0), min(max_half_s - 0.5 * we - 4.0, s_e))
                items.append({
                    "id": u["id"], "s": s_e, "f": f_esc_mid,
                    "db": sgn * 35.0, "w": we, "role": "escort", "prio": 3,
                })

    # Fit lateral span inside [-max_half_s, +max_half_s] if extremely wide
    s_lo_all = min(it["s"] - 0.5 * it["w"] for it in items)
    s_hi_all = max(it["s"] + 0.5 * it["w"] for it in items)
    if (s_hi_all - s_lo_all) > 2.0 * max_half_s:
        scale_s = (2.0 * max_half_s - 8.0) / max(s_hi_all - s_lo_all, 1.0)
        mid_all = 0.5 * (s_lo_all + s_hi_all)
        for it in items:
            it["s"] = (it["s"] - mid_all) * scale_s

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
    direct_sh = [u for u in shooters if u["direct"]]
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
        # Ensure non-overlap among Row 2 units AND keep >= 20m laterally clear of any corridor_s!
        for i in range(1, len(r2_xs)):
            need = 0.5 * (ws2[i - 1] + ws2[i]) + melee_gap_m
            if r2_xs[i] - r2_xs[i - 1] < need:
                r2_xs[i] = r2_xs[i - 1] + need
        # Clamp within max_half_s
        r2_xs = _fit_row_within_span(r2_xs, ws2, max_half_s, min_gap=4.0)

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

        # Build clean 10m candidate grid inside own_zone strictly behind G0
        s_pref = 0.65 * s_front + 0.35 * s0
        f_pref = max(f_lo, min(f_hi, f_front - 36.0))
        cands = []
        s_cur = s_lo
        while s_cur <= s_hi + 1e-6:
            f_cur = f_hi
            while f_cur >= f_lo - 1e-6:
                d_pref = (s_cur - s_pref) ** 2 + 1.5 * (f_cur - f_pref) ** 2
                cands.append((d_pref, s_cur, f_cur))
                f_cur -= 10.0
            s_cur += 10.0
        cands.sort(key=lambda t: t[0])

        chosen = None
        for enforce_h in (True, False):
            for pad_m in (5.0, 2.5, 1.0):
                for _, sc, fc in cands:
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
            nx, nz, sc, fc = chosen
            boxes_cur[uid] = (sc, fc, hs_u, hf_u)
            overrides[uid] = (nx, nz)

    return overrides
