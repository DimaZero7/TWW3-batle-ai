"""Geometric Flank Anchor Detector (pure NumPy, torch-free, shared by Sim & Bridge).

Detects hard terrain anchors (cliffs, impassable obstacles, map borders) and soft anchors
(forests / water fords) on the left (-s) and right (+s) flanks of a battle line, plus a
coarse 10 m grid flood-fill false-anchor check (confirming the enemy cannot walk around
behind the obstacle to f < -60 m without crossing our line) and flank height delta
`dh_flank = (h_flank_band - h_line) / 10.0` (so -25 m river pits are visibly distinct
from elevated ridges).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _extract_grids(nav_or_G: Any, map_half: float = 512.0) -> Dict[str, Any]:
    """Normalize either a `NavMap` or a `crest.ground()` dict `G` into a uniform grid descriptor."""
    if nav_or_G is None:
        return {
            "blk": None,
            "bx0": -float(map_half), "bz0": -float(map_half), "bst": 1.0,
            "x_min": -float(map_half), "x_max": float(map_half),
            "z_min": -float(map_half), "z_max": float(map_half),
            "h": None, "hx0": -float(map_half), "hz0": -float(map_half), "hst": 1.0,
            "g": None, "gx0": -float(map_half), "gz0": -float(map_half), "gst": 1.0,
            "soft_codes": (),
        }
    if isinstance(nav_or_G, dict):
        # crest.ground() format: {"h", "x0", "z0", "step", "g", "blk", "forest", "water"}
        h = nav_or_G.get("h")
        blk = nav_or_G.get("blk")
        g = nav_or_G.get("g")
        x0 = float(nav_or_G.get("x0", -map_half))
        z0 = float(nav_or_G.get("z0", -map_half))
        st = float(nav_or_G.get("step", 1.0))
        ref = blk if blk is not None else h
        if ref is not None:
            hh, ww = ref.shape[:2]
            x_min, x_max = x0, x0 + (ww - 1) * st
            z_min, z_max = z0, z0 + (hh - 1) * st
        else:
            x_min, x_max = -float(map_half), float(map_half)
            z_min, z_max = -float(map_half), float(map_half)
        soft_codes = tuple(nav_or_G.get("forest") or ()) + tuple(nav_or_G.get("water") or ())
        return {
            "blk": None if blk is None else np.asarray(blk, dtype=np.uint8),
            "bx0": x0, "bz0": z0, "bst": st,
            "x_min": x_min, "x_max": x_max, "z_min": z_min, "z_max": z_max,
            "h": None if h is None else np.asarray(h, dtype=np.float32),
            "hx0": x0, "hz0": z0, "hst": st,
            "g": None if g is None else np.asarray(g),
            "gx0": x0, "gz0": z0, "gst": st,
            "soft_codes": soft_codes,
        }
    # NavMap instance
    blk = getattr(nav_or_G, "_b_arr", None)
    h = getattr(nav_or_G, "_h_arr", None)
    return {
        "blk": blk,
        "bx0": float(getattr(nav_or_G, "_bx0", -map_half)),
        "bz0": float(getattr(nav_or_G, "_bz0", -map_half)),
        "bst": float(getattr(nav_or_G, "_bst", 1.0)),
        "x_min": float(getattr(nav_or_G, "_x_min", -map_half)),
        "x_max": float(getattr(nav_or_G, "_x_max", map_half)),
        "z_min": float(getattr(nav_or_G, "_z_min", -map_half)),
        "z_max": float(getattr(nav_or_G, "_z_max", map_half)),
        "h": h,
        "hx0": float(getattr(nav_or_G, "_hx0", -map_half)),
        "hz0": float(getattr(nav_or_G, "_hz0", -map_half)),
        "hst": float(getattr(nav_or_G, "_hst", 1.0)),
        "g": None, "gx0": -float(map_half), "gz0": -float(map_half), "gst": 1.0,
        "soft_codes": (),
    }


def _sample_hard_soft(grid: Dict[str, Any], xs: np.ndarray, zs: np.ndarray, border_margin: float = 8.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(is_hard, is_soft)` boolean arrays matching `xs.shape`."""
    oob = (
        (xs < grid["x_min"] + border_margin)
        | (xs > grid["x_max"] - border_margin)
        | (zs < grid["z_min"] + border_margin)
        | (zs > grid["z_max"] - border_margin)
    )
    blk = grid["blk"]
    if blk is not None:
        bh, bw = blk.shape
        ix = np.clip(np.rint((xs - grid["bx0"]) / grid["bst"]).astype(np.int64), 0, bw - 1)
        iz = np.clip(np.rint((zs - grid["bz0"]) / grid["bst"]).astype(np.int64), 0, bh - 1)
        hard = oob | (blk[iz, ix] > 0)
    else:
        hard = oob

    g = grid["g"]
    soft_codes = grid["soft_codes"]
    if g is not None and soft_codes:
        gh, gw = g.shape
        ixg = np.clip(np.rint((xs - grid["gx0"]) / grid["gst"]).astype(np.int64), 0, gw - 1)
        izg = np.clip(np.rint((zs - grid["gz0"]) / grid["gst"]).astype(np.int64), 0, gh - 1)
        soft = hard | np.isin(g[izg, ixg], soft_codes)
    else:
        soft = hard
    return hard, soft


def _sample_heights(grid: Dict[str, Any], xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
    h = grid["h"]
    if h is None:
        return np.zeros_like(xs, dtype=np.float64)
    hh, hw = h.shape
    ix = np.clip(np.rint((xs - grid["hx0"]) / grid["hst"]).astype(np.int64), 0, hw - 1)
    iz = np.clip(np.rint((zs - grid["hz0"]) / grid["hst"]).astype(np.int64), 0, hh - 1)
    return h[iz, ix].astype(np.float64)


def _has_bypass_corridor(
    grid: Dict[str, Any],
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    fx: float,
    fz: float,
    half_width_m: float,
    sigma: int,
    c_line_m: float = 0.0,
    step_m: float = 10.0,
) -> bool:
    """Coarse 10 m grid BFS flood-fill confirming whether an enemy can walk around BEHIND the flank
    obstacle (`d > c_line_m`) from the enemy side (`f >= +150 m`) to our rear (`f <= -60 m`) without
    crossing our anchored line! Returns True if a bypass behind the obstacle exists (FALSE anchor)."""
    # Lateral range covers from inside our outer wing (-20m inside tip) out to full map bounds
    # (>= 320m past wing tip) so open bypass corridors at 180m+ are ALWAYS detected.
    map_span = math.hypot(grid["x_max"] - grid["x_min"], grid["z_max"] - grid["z_min"])
    d_max = min(1100.0, max(320.0, map_span - half_width_m + 20.0))
    d_vals = np.arange(-20.0, d_max + 0.1, step_m)  # distance outward from wing tip
    f_vals = np.arange(-80.0, 170.1, step_m)  # forward coordinate along facing
    nd, nf = len(d_vals), len(f_vals)
    s_grid = sigma * (half_width_m + d_vals)[:, None]
    f_grid = f_vals[None, :]
    xs = cx + s_grid * rx + f_grid * fx
    zs = cz + s_grid * rz + f_grid * fz
    hard, _ = _sample_hard_soft(grid, xs, zs, border_margin=6.0)

    # Mark our anchored battle line (up to the obstacle's inner face `c_line_m` at f in [-25, +25]) as sealed
    seal_d = max(0.0, float(c_line_m)) + step_m * 0.5
    line_mask = (d_vals[:, None] <= seal_d) & (f_grid >= -25.0) & (f_grid <= 25.0)
    passable = (~hard) & (~line_mask)

    # Seed BFS from enemy side (f >= +150 m) on passable flank cells
    visited = np.zeros((nd, nf), dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    f_start_idx = [j for j, fv in enumerate(f_vals) if fv >= 150.0]
    f_rear_lim = -60.0
    for i in range(nd):
        for j in f_start_idx:
            if passable[i, j] and not visited[i, j]:
                visited[i, j] = True
                q.append((i, j))

    # 4-connected BFS (avoiding diagonal corner squeezes across 1-cell cliffs)
    while q:
        ci, cj = q.popleft()
        if f_vals[cj] <= f_rear_lim and d_vals[ci] >= 0.0:
            return True
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = ci + di, cj + dj
            if 0 <= ni < nd and 0 <= nj < nf and passable[ni, nj] and not visited[ni, nj]:
                visited[ni, nj] = True
                q.append((ni, nj))
    return False


def detect_flank_anchors(
    nav_or_G: Any,
    line_center: Tuple[float, float],
    line_bearing_deg: float,
    half_width_m: float,
    *,
    map_half: float = 512.0,
) -> Dict[str, Any]:
    """Detect geometric flank anchors on left (`-1`) and right (`+1`) sides of a battle line.

    Scans `f in [-60, +150]` step `10 m` laterally out to `120 m` from each wing tip (`+-half_width_m`).
      - Hard anchor (`1.0`): `c_hard(f) <= 45 m` on `>= 80%` of samples AND flood-fill confirms no bypass
        corridor around behind the obstacle to `f <= -60 m`.
      - Soft anchor (`0.5`): `c_soft(f) <= 45 m` on `>= 80%` of samples (forest / water).
      - Flank height delta `dh_flank = (h_flank_band - h_line) / 10.0` (clipped to `[-5, 5]`).

    Returns dict with:
      - `features`: np.ndarray[6] float32 = `(anchor_L, anchor_R, clearance_L/100, clearance_R/100, dh_L, dh_R)`
      - `anchor_L`, `anchor_R`: float in `{0.0, 0.5, 1.0}`
      - `hard_L`, `hard_R`: float in `{0.0, 0.5, 1.0}` (alias of `anchor_L` / `anchor_R`)
      - `clearance_L`, `clearance_R`: float in `[0.0, 120.0]` m
      - `dh_L`, `dh_R`: float in `[-5.0, 5.0]` (height delta / 10 m)
      - `anchor_edge_s_L`, `anchor_edge_s_R`: lateral `s` coordinate of nearest obstacle edge along line (`f in [-30, +30]`)
      - `false_anchor_L`, `false_anchor_R`: bool (True if hard scan triggered but BFS found a bypass!)
    """
    grid = _extract_grids(nav_or_G, map_half=map_half)
    cx, cz = float(line_center[0]), float(line_center[1])
    hw = max(float(half_width_m), 10.0)
    rad = math.radians(float(line_bearing_deg))
    fx, fz = math.sin(rad), math.cos(rad)
    rx, rz = math.cos(rad), -math.sin(rad)

    # Mean height along our battle line (f = 0, s in [-hw, +hw])
    s_line = np.linspace(-hw, hw, 15)
    h_line = float(_sample_heights(grid, cx + s_line * rx, cz + s_line * rz).mean())

    f_scan = np.arange(-60.0, 150.1, 10.0)      # 22 samples
    d_scan = np.arange(0.0, 120.1, 4.0)         # 31 lateral steps (0..120m)
    line_band_mask = (f_scan >= -30.0) & (f_scan <= 30.0)

    # Flank height band: s from sigma*hw to sigma*(hw + 60), f in [-30, +60]
    d_hband = np.linspace(10.0, 60.0, 6)
    f_hband = np.linspace(-30.0, 60.0, 7)

    res_side: Dict[str, Dict[str, Any]] = {}
    for label, sigma in (("L", -1), ("R", 1)):
        s_pts = sigma * (hw + d_scan)[None, :]              # [1, nd]
        f_pts = f_scan[:, None]                             # [nf, 1]
        xs = cx + s_pts * rx + f_pts * fx
        zs = cz + s_pts * rz + f_pts * fz
        hard, soft = _sample_hard_soft(grid, xs, zs, border_margin=8.0)

        # First hit distance along d_scan for each f sample (120.0 if clear)
        has_h = hard.any(axis=1)
        idx_h = np.argmax(hard, axis=1)
        c_hard = np.where(has_h, d_scan[idx_h], 120.0)

        has_s = soft.any(axis=1)
        idx_s = np.argmax(soft, axis=1)
        c_soft = np.where(has_s, d_scan[idx_s], 120.0)

        hard_cov = float(np.mean(c_hard <= 45.0))
        soft_cov = float(np.mean(c_soft <= 45.0))
        near_f = (f_scan >= -40.0) & (f_scan <= 80.0)
        soft_near_cov = float(np.mean(c_soft[near_f] <= 60.0))

        # Flank height delta & steep flank slope coverage (cliff/ridge drop or wall next to wing tip)
        s_hb = (sigma * (hw + d_hband))[:, None]
        f_hb = f_hband[None, :]
        h_band_grid = _sample_heights(grid, cx + s_hb * rx + f_hb * fx, cz + s_hb * rz + f_hb * fz)
        h_flank = float(h_band_grid.mean())
        dh = float(np.clip((h_flank - h_line) / 10.0, -5.0, 5.0))
        steep_cov = 0.0
        if grid["h"] is not None and h_band_grid.shape[0] >= 2:
            d_step = float(d_hband[1] - d_hband[0])
            rad_slope = np.abs(np.diff(h_band_grid, axis=0)) / max(d_step, 1.0)
            drop_from_line = np.abs(h_band_grid - h_line)
            steep_f = (rad_slope.max(axis=0) >= 0.30) | (drop_from_line.max(axis=0) >= 12.0)
            steep_cov = float(np.mean(steep_f))

        false_anchor = False
        anchor_val = 0.0
        c_line_hard = float(np.median(c_hard[line_band_mask]))
        if hard_cov >= 0.80:
            if _has_bypass_corridor(grid, cx, cz, rx, rz, fx, fz, hw, sigma, c_line_m=c_line_hard, step_m=10.0):
                false_anchor = True
            else:
                anchor_val = 1.0
        if anchor_val == 0.0 and (not false_anchor):
            if soft_cov >= 0.80:
                # Full soft anchor (continuous forest / water ford)
                anchor_val = 0.5
            elif soft_cov >= 0.35 or soft_near_cov >= 0.40 or steep_cov >= 0.45:
                # Genuine partial soft / steep-slope flank anchor (natural WH3 cliffs, steep drops, forests)
                eff_cov = max(soft_cov, soft_near_cov, steep_cov)
                anchor_val = round(0.25 + 0.25 * min(1.0, eff_cov / 0.80), 3)

        clearance_m = float(np.min(c_hard))
        # Edge s near our line (f in [-30, +30]) for deploy anchor slide (use hard if hard anchor, else soft)
        c_line = float(np.min(c_hard[line_band_mask])) if anchor_val >= 1.0 else float(np.min(c_soft[line_band_mask]))
        anchor_edge_s = float(sigma * (hw + c_line))

        res_side[label] = {
            "anchor": anchor_val,
            "clearance": clearance_m,
            "dh": dh,
            "edge_s": anchor_edge_s,
            "false_anchor": false_anchor,
            "hard_cov": round(hard_cov, 3),
            "soft_cov": round(soft_cov, 3),
            "steep_cov": round(steep_cov, 3),
        }

    L, R = res_side["L"], res_side["R"]
    feats = np.asarray(
        [
            L["anchor"],
            R["anchor"],
            L["clearance"] / 100.0,
            R["clearance"] / 100.0,
            L["dh"],
            R["dh"],
        ],
        dtype=np.float32,
    )
    return {
        "features": feats,
        "anchor_L": float(L["anchor"]),
        "anchor_R": float(R["anchor"]),
        "hard_L": float(L["anchor"]),
        "hard_R": float(R["anchor"]),
        "clearance_L": float(L["clearance"]),
        "clearance_R": float(R["clearance"]),
        "dh_L": float(L["dh"]),
        "dh_R": float(R["dh"]),
        "anchor_edge_s_L": float(L["edge_s"]),
        "anchor_edge_s_R": float(R["edge_s"]),
        "false_anchor_L": bool(L["false_anchor"]),
        "false_anchor_R": bool(R["false_anchor"]),
    }
