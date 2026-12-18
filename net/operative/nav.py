"""Fast (<3ms CPU) terrain corridor & elevation planner for cohesive formation movement.

Uses captured map passable.npz + heights.npz (when available; graceful no-op on flat maps).
100% general across all captured maps (zero hardcoded map names or coordinates):
  1. Corridor passability raycast across full army lateral width -> detects & avoids cliffs that bisect marches.
  2. Height-aware standoff/advance refinement -> avoids dropping into deep valleys (>8m below start & enemy)
     when a higher crest/slope exists nearby within passable corridors.
  3. Safe map-bounds clamping -> guarantees zones never collapse into map corners.
"""
from functools import lru_cache
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

SAFE_EDGE_MARGIN_M = 45.0
VALLEY_DROP_THRESH_M = 8.0
PIT_DROP_THRESH_M = 12.0
_RING = tuple((math.sin(2*math.pi*i/24), math.cos(2*math.pi*i/24)) for i in range(24))


class NavMap:
    """Lightweight vectorized wrapper around passable.npz and heights.npz for one battle map."""

    def __init__(
        self,
        blocked: Optional[Tuple[np.ndarray, float, float, float]] = None,
        heights: Optional[Tuple[np.ndarray, float, float, float]] = None,
        map_half: float = 512.0,
        ground_cls: Optional[Tuple[np.ndarray, float, float, float]] = None,
    ):
        self.blocked = blocked
        self.heights = heights
        self.ground_cls = ground_cls
        self.map_half = float(map_half)
        self._tap_grids = {}
        self._square_grids = {}
        self._b_arr_torch: Dict[str, Any] = {}
        self._b_dilated_torch: Dict[Tuple[str, int], Any] = {}
        self._h_arr_torch: Dict[str, Any] = {}
        self._g_arr_torch: Dict[str, Any] = {}
        if blocked is not None:
            B, x0, z0, st = blocked
            self._b_arr = np.asarray(B, dtype=np.uint8)
            self._bx0, self._bz0, self._bst = float(x0), float(z0), float(st)
            self._bh, self._bw = self._b_arr.shape
            self._x_min = self._bx0
            self._x_max = self._bx0 + (self._bw - 1) * self._bst
            self._z_min = self._bz0
            self._z_max = self._bz0 + (self._bh - 1) * self._bst
        else:
            self._b_arr = None
            self._x_min, self._x_max = -self.map_half, self.map_half
            self._z_min, self._z_max = -self.map_half, self.map_half

        if heights is not None:
            H, hx0, hz0, hst = heights
            self._h_arr = np.asarray(H, dtype=np.float32)
            self._hx0, self._hz0, self._hst = float(hx0), float(hz0), float(hst)
            self._hh, self._hw = self._h_arr.shape
            self._h_mean = float(self._h_arr.mean())
        else:
            self._h_arr = None
            self._h_mean = 0.0

        if ground_cls is not None:
            GC, gx0, gz0, gst = ground_cls
            self._g_arr = np.asarray(GC, dtype=np.int8)
            self._gx0, self._gz0, self._gst = float(gx0), float(gz0), float(gst)
            self._gh, self._gw = self._g_arr.shape
        else:
            self._g_arr = None

    def ground_class_torch(self, xs, zs):
        """Return integer normalized ground classes (`GROUND_CLASS` via `sim.ground.classes_of`) on cached grid."""
        import torch

        if self._g_arr is None:
            return torch.zeros_like(xs, dtype=torch.int64)
        dk = str(xs.device)
        g_t = self._g_arr_torch.get(dk)
        if g_t is None:
            g_t = torch.from_numpy(self._g_arr).to(device=xs.device, dtype=torch.int64)
            self._g_arr_torch[dk] = g_t
        ix = torch.floor((xs.to(torch.float32) - float(self._gx0)) / float(self._gst)).to(torch.long).clamp(0, self._gw - 1)
        iz = torch.floor((zs.to(torch.float32) - float(self._gz0)) / float(self._gst)).to(torch.long).clamp(0, self._gh - 1)
        return g_t[iz, ix]

    @property
    def has_terrain(self) -> bool:
        return (self._b_arr is not None) or (self._h_arr is not None)

    def bounds(self, margin: float = SAFE_EDGE_MARGIN_M) -> Tuple[float, float, float, float]:
        return (
            self._x_min + margin,
            self._x_max - margin,
            self._z_min + margin,
            self._z_max - margin,
        )

    def clamp_xy(self, x: float, z: float, margin: float = SAFE_EDGE_MARGIN_M) -> Tuple[float, float]:
        x0, x1, z0, z1 = self.bounds(margin)
        return (max(x0, min(x1, float(x))), max(z0, min(z1, float(z))))

    def heights_at(self, xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
        xs = np.asarray(xs, dtype=np.float64)
        zs = np.asarray(zs, dtype=np.float64)
        if self._h_arr is None:
            return np.zeros_like(xs, dtype=np.float64)
        ix = np.clip(np.rint((xs - self._hx0) / self._hst).astype(np.int64), 0, self._hw - 1)
        iz = np.clip(np.rint((zs - self._hz0) / self._hst).astype(np.int64), 0, self._hh - 1)
        return self._h_arr[iz, ix].astype(np.float64)

    def height_at(self, x: float, z: float) -> float:
        if self._h_arr is None:
            return 0.0
        ix = min(max(int(round((float(x) - self._hx0) / self._hst)), 0), self._hw - 1)
        iz = min(max(int(round((float(z) - self._hz0) / self._hst)), 0), self._hh - 1)
        return float(self._h_arr[iz, ix])

    def height_at_torch(self, xs, zs):
        """Exact GPU/Torch bilinear height lookup matching `sim/terrain.py:165-180` (zero host sync!)."""
        import torch

        xs_f = xs.float()
        if self._h_arr is None:
            return torch.zeros_like(xs_f)
        zs_f = zs.float()
        dev = xs_f.device
        dk = str(dev)
        h_t = self._h_arr_torch.get(dk)
        if h_t is None:
            h_t = torch.from_numpy(self._h_arr).to(device=dev, dtype=torch.float32)
            self._h_arr_torch[dk] = h_t
        fx = ((xs_f - self._hx0) / self._hst).clamp(0.0, float(self._hw - 1))
        fz = ((zs_f - self._hz0) / self._hst).clamp(0.0, float(self._hh - 1))
        i0 = fx.floor().long().clamp(max=max(self._hw - 2, 0))
        j0 = fz.floor().long().clamp(max=max(self._hh - 2, 0))
        i1 = (i0 + 1).clamp(max=self._hw - 1)
        j1 = (j0 + 1).clamp(max=self._hh - 1)
        ax = fx - i0.float()
        az = fz - j0.float()
        return (
            h_t[j0, i0] * (1.0 - ax) * (1.0 - az)
            + h_t[j0, i1] * ax * (1.0 - az)
            + h_t[j1, i0] * (1.0 - ax) * az
            + h_t[j1, i1] * ax * az
        )

    def blocked_mask(self, xs: np.ndarray, zs: np.ndarray, r_m: float = 4.0, margin: float = SAFE_EDGE_MARGIN_M) -> np.ndarray:
        """Vectorized bool mask: True where (xs, zs) is OOB or within r_m of blocked terrain (float32 floor parity with sim/ground.py)."""
        xs = np.asarray(xs, dtype=np.float32)
        zs = np.asarray(zs, dtype=np.float32)
        x0, x1, z0, z1 = self.bounds(margin)
        oob = (xs < x0) | (xs > x1) | (zs < z0) | (zs > z1)
        if self._b_arr is None:
            return oob
        ix = np.floor((xs - np.float32(self._bx0)) / np.float32(self._bst)).astype(np.int64)
        iz = np.floor((zs - np.float32(self._bz0)) / np.float32(self._bst)).astype(np.int64)
        in_g = (ix >= 0) & (ix < self._bw) & (iz >= 0) & (iz < self._bh)
        ixc = np.clip(ix, 0, self._bw - 1)
        izc = np.clip(iz, 0, self._bh - 1)
        blk = self._b_arr[izc, ixc] > 0
        if r_m >= self._bst:
            dr = int(math.ceil(r_m / self._bst))
            # 4 cardinal + 4 diagonal taps at radius dr (fast vectorized approximation of disk check)
            for dx, dz in ((-dr, 0), (dr, 0), (0, -dr), (0, dr), (-dr, -dr), (-dr, dr), (dr, -dr), (dr, dr)):
                blk = blk | (self._b_arr[np.clip(izc + dz, 0, self._bh - 1), np.clip(ixc + dx, 0, self._bw - 1)] > 0)
        return oob | (~in_g) | blk

    def blocked_mask_torch(self, xs, zs, r_m: float = 4.0, margin: float = SAFE_EDGE_MARGIN_M):
        """Exact GPU/Torch twin of `blocked_mask` (float32, floor, 8-way disk taps, zero GPU->CPU sync!)."""
        import torch

        dev = xs.device
        xs32 = xs.to(torch.float32)
        zs32 = zs.to(torch.float32)
        x0, x1, z0, z1 = self.bounds(margin)
        oob = (xs32 < x0) | (xs32 > x1) | (zs32 < z0) | (zs32 > z1)
        if self._b_arr is None:
            return oob
        # Nine taps, not full square dilation. Factor the immutable stencil by axis.
        dr = math.ceil(r_m / self._bst) if r_m >= self._bst else 0
        key = (dev, dr)
        if key not in self._tap_grids:
            grid = self._b_arr > 0
            if dr:
                for axis, size in enumerate(grid.shape):
                    idx = np.arange(size)
                    grid = (grid | np.take(grid, (idx-dr).clip(0, size-1), axis)
                            | np.take(grid, (idx+dr).clip(0, size-1), axis))
            self._tap_grids[key] = torch.from_numpy(grid).to(dev)
        b_t = self._tap_grids[key]
        ix = torch.floor((xs32 - float(self._bx0)) / float(self._bst)).to(torch.long)
        iz = torch.floor((zs32 - float(self._bz0)) / float(self._bst)).to(torch.long)
        in_g = (ix >= 0) & (ix < self._bw) & (iz >= 0) & (iz < self._bh)
        ixc = ix.clamp(0, self._bw - 1)
        izc = iz.clamp(0, self._bh - 1)
        blk = b_t[izc, ixc]
        return oob | (~in_g) | blk

    def is_blocked_pt_torch(self, xs, zs, r_m: float = 6.0, margin: float = SAFE_EDGE_MARGIN_M):
        """Exact GPU/Torch twin of `is_blocked_pt` (float32 floor, full `(2*r+1)x(2*r+1)` square via cached `max_pool2d`)."""
        import torch
        import torch.nn.functional as F

        dev = xs.device
        xs32 = xs.to(torch.float32)
        zs32 = zs.to(torch.float32)
        x0, x1, z0, z1 = self.bounds(margin)
        oob = (xs32 < x0) | (xs32 > x1) | (zs32 < z0) | (zs32 > z1)
        if self._b_arr is None:
            return oob
        dk = str(dev)
        b_t = self._b_arr_torch.get(dk)
        if b_t is None:
            b_t = torch.from_numpy(self._b_arr).to(device=dev)
            self._b_arr_torch[dk] = b_t
        r = int(math.ceil(float(r_m) / self._bst))
        dil_key = (dk, r)
        dil = self._b_dilated_torch.get(dil_key)
        if dil is None:
            if r > 0:
                dil = (F.max_pool2d((b_t > 0).float()[None, None], kernel_size=2 * r + 1, stride=1, padding=r)[0, 0] > 0.5)
            else:
                dil = b_t > 0
            self._b_dilated_torch[dil_key] = dil
        ix = torch.floor((xs32 - float(self._bx0)) / float(self._bst)).to(torch.long)
        iz = torch.floor((zs32 - float(self._bz0)) / float(self._bst)).to(torch.long)
        in_g = (ix >= 0) & (ix < self._bw) & (iz >= 0) & (iz < self._bh)
        ixc = ix.clamp(0, self._bw - 1)
        izc = iz.clamp(0, self._bh - 1)
        return oob | (~in_g) | dil[izc, ixc]

    def _blocked_ring(self, points, radius, margin):
        """Scalar is_blocked_pt semantics: FP64 bounds, FP32 floor, full square stencil."""
        xs, zs = np.asarray(points).T
        x0, x1, z0, z1 = self.bounds(margin)
        outside = (xs < x0) | (xs > x1) | (zs < z0) | (zs > z1)
        r = math.ceil(radius / self._bst)
        if r not in self._square_grids:
            grid = self._b_arr > 0
            for axis in (0, 1):
                src = np.moveaxis(grid, axis, 0)
                dst = src.copy()
                for offset in range(1, min(r+1, len(src))):
                    dst[offset:] |= src[:-offset]
                    dst[:-offset] |= src[offset:]
                grid = np.moveaxis(dst, 0, axis)
            self._square_grids[r] = grid
        ix = np.floor((xs.astype(np.float32) - np.float32(self._bx0)) / np.float32(self._bst)).astype(np.intp)
        iz = np.floor((zs.astype(np.float32) - np.float32(self._bz0)) / np.float32(self._bst)).astype(np.intp)
        outside |= (ix < 0) | (ix >= self._bw) | (iz < 0) | (iz >= self._bh)
        return outside | self._square_grids[r][iz.clip(0, self._bh-1), ix.clip(0, self._bw-1)]

    def nearest_passable(
        self,
        x: float,
        z: float,
        r_m: float = 6.0,
        max_r: float = 64.0,
        step_m: float = 4.0,
        margin: float = SAFE_EDGE_MARGIN_M,
        toward_xy: Optional[Tuple[float, float]] = None,
        area_check=None,
        quantize_decimals: Optional[int] = 1,
    ) -> Optional[Tuple[float, float]]:
        """Deterministic ring search for the nearest passable world point when `(x, z)` is blocked.
        When `quantize_decimals` is set (default 1, matching WH3 bridge 0.1m serialization), every candidate
        is quantized BEFORE checking `is_blocked_pt` and `area_check` so the emitted float/JSON coordinate
        can never flip back onto a blocked grid cell. Returns `(x, z)` unchanged if already passable."""
        xf, zf = float(x), float(z)
        xq = round(xf, quantize_decimals) if quantize_decimals is not None else xf
        zq = round(zf, quantize_decimals) if quantize_decimals is not None else zf
        if (not self.is_blocked_pt(xf, zf, r_m=r_m, margin=margin)) and (not self.is_blocked_pt(xq, zq, r_m=r_m, margin=margin)):
            return (xf, zf)
        if self._b_arr is None:
            cx, cz = self.clamp_xy(xf, zf, margin=margin)
            if quantize_decimals is not None:
                cx, cz = round(cx, quantize_decimals), round(cz, quantize_decimals)
            return (cx, cz)
        tx_ref = float(toward_xy[0]) if toward_xy is not None else xf
        tz_ref = float(toward_xy[1]) if toward_xy is not None else zf
        best_in: Optional[Tuple[float, float, float, float]] = None
        best_any: Optional[Tuple[float, float, float, float]] = None
        quant = float if quantize_decimals is None else lambda v: round(v, quantize_decimals)
        st = max(float(step_m), 2.0)
        rad = st
        while rad <= float(max_r) + 1e-6:
            points = [(quant(xf + rad*s), quant(zf + rad*c)) for s, c in _RING]
            for i in np.flatnonzero(~self._blocked_ring(points, r_m, margin)):
                cx, cz = points[i]
                d_orig = math.hypot(cx - xf, cz - zf)
                d_ref = math.hypot(cx - tx_ref, cz - tz_ref)
                cand = (round(d_orig, 3), round(d_ref, 3), cx, cz)
                if area_check is not None and area_check(cx, cz):
                    if best_in is None or cand[:2] < best_in[:2]:
                        best_in = cand
                if best_any is None or cand[:2] < best_any[:2]:
                    best_any = cand
            if best_in is not None:
                return (best_in[2], best_in[3])
            if area_check is None and best_any is not None:
                return (best_any[2], best_any[3])
            rad += st
        if best_any is not None:
            return (best_any[2], best_any[3])
        return None

    def is_blocked_pt(self, x: float, z: float, r_m: float = 6.0, margin: float = SAFE_EDGE_MARGIN_M) -> bool:
        x0, x1, z0, z1 = self.bounds(margin)
        if x < x0 or x > x1 or z < z0 or z > z1:
            return True
        if self._b_arr is None:
            return False
        r = int(math.ceil(float(r_m) / self._bst))
        ix = int(math.floor(float((np.float32(x) - np.float32(self._bx0)) / np.float32(self._bst))))
        iz = int(math.floor(float((np.float32(z) - np.float32(self._bz0)) / np.float32(self._bst))))
        if not (0 <= ix < self._bw and 0 <= iz < self._bh):
            return True
        return bool(self._b_arr[max(iz - r, 0):iz + r + 1, max(ix - r, 0):ix + r + 1].max() > 0)

    def formation_blocked(self, cx, cz, bearing, front, depth):
        """Closed oriented footprint vs blocked grid squares (including the forward teleport edge)."""
        rad = math.radians(bearing)
        c, sn = math.cos(rad), math.sin(rad)
        w, d = front / 2, depth / 2
        hx, hz = abs(c) * w + abs(sn) * d, abs(sn) * w + abs(c) * d
        if (cx - hx < self._x_min or cx + hx > self._x_max
                or cz - hz < self._z_min or cz + hz > self._z_max):
            return True
        if self._b_arr is None:
            return False
        # Include the serialized forward teleport point when rounding takes it past the edge.
        if self.is_blocked_pt(round(cx + sn * d, 2), round(cz + c * d, 2), r_m=0., margin=0.):
            return True
        # Same floor convention as is_blocked_pt. Include cells touching the lower edges too.
        step = self._bst
        x0 = max(0, math.ceil((cx - hx - self._bx0) / step) - 1)
        z0 = max(0, math.ceil((cz - hz - self._bz0) / step) - 1)
        x1 = math.floor((cx + hx - self._bx0) / step) + 1
        z1 = math.floor((cz + hz - self._bz0) / step) + 1
        iz, ix = np.nonzero(self._b_arr[z0:z1, x0:x1])
        if not ix.size:
            return False
        # AABB slice tests the two grid axes. SAT on both formation axes completes the test.
        dx = self._bx0 + (x0 + ix + 0.5) * step - cx
        dz = self._bz0 + (z0 + iz + 0.5) * step - cz
        pad = (abs(c) + abs(sn)) * step / 2
        return bool(((np.abs(dx * c - dz * sn) <= w + pad)
                     & (np.abs(dx * sn + dz * c) <= d + pad)).any())

    def obstacle_candidates(self, cx, cz, bearing, front, depth, radius):
        """Candidate centres just beyond exposed obstacle edges, in grid and formation axes."""
        if self._b_arr is None:
            return np.empty((0, 2))
        step = self._bst
        x0 = max(0, math.floor((cx - radius - self._bx0) / step))
        z0 = max(0, math.floor((cz - radius - self._bz0) / step))
        x1 = max(0, math.ceil((cx + radius - self._bx0) / step))
        z1 = max(0, math.ceil((cz + radius - self._bz0) / step))
        mask = self._b_arr[z0:z1, x0:x1].astype(bool)
        p = np.pad(mask, 1)
        interior = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        iz, ix = np.nonzero(mask & ~interior)
        cells = np.column_stack((self._bx0 + (x0 + ix + 0.5) * step,
                                 self._bz0 + (z0 + iz + 0.5) * step))
        rad = math.radians(bearing)
        c, sn = math.cos(rad), math.sin(rad)
        axes = np.array([[c, -sn], [sn, c]])
        half = np.array([front, depth]) / 2
        candidates = []
        for axis in np.vstack((axes, np.eye(2))):
            reach = np.abs(axes @ axis) @ half + np.abs(axis).sum() * step / 2 + 0.02
            # Project the original centre onto each supporting line. Also sample along
            # the contour so a projection blocked by a neighbour can slide around it.
            side = np.sign(([cx, cz] - cells) @ axis)
            for sign in (-1, 1):
                edge = cells + sign * reach * axis
                candidates.append(edge)
                near = edge[side == sign]
                candidates.append([cx, cz] + ((near - [cx, cz]) @ axis)[:, None] * axis)
        return np.unique(np.round(np.vstack(candidates), 5), axis=0)

    def frames_blocked(
        self,
        cx: float,
        cz: float,
        heading_deg: float,
        s_off: Sequence[float],
        f_off: Sequence[float],
        r_m: float = 6.0,
        margin: float = SAFE_EDGE_MARGIN_M,
    ) -> bool:
        """True if any frame center (s_off, f_off) around (cx, cz, heading_deg) is blocked or OOB."""
        rad = math.radians(float(heading_deg))
        c, sn = math.cos(rad), math.sin(rad)
        for s1, f1 in zip(s_off, f_off):
            wx = cx + s1 * c + f1 * sn
            wz = cz - s1 * sn + f1 * c
            if self.is_blocked_pt(wx, wz, r_m=r_m, margin=margin):
                return True
        return False

    def corridor_stats(
        self,
        start_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        heading_deg: float,
        half_w: float = 95.0,
        n_rays: int = 7,
        step_m: float = 10.0,
        r_m: float = 4.0,
        margin: float = 20.0,
    ) -> Dict[str, Any]:
        """Raycast `n_rays` across [-half_w, +half_w] laterally from start_xy to target_xy.

        Returns blocked_frac, bisect_frac (share of rays hitting impassable terrain along march),
        dest_blocked_frac, cliff_bisects (bool), and destination mean_height.
        """
        sx, sz = float(start_xy[0]), float(start_xy[1])
        tx, tz = float(target_xy[0]), float(target_xy[1])
        dist = math.hypot(tx - sx, tz - sz)
        rad = math.radians(float(heading_deg))
        # Right vector (+s) in game/sim axes: (cos(h), -sin(h))
        rx, rz = math.cos(rad), -math.sin(rad)
        lats = np.linspace(-float(half_w), float(half_w), int(max(n_rays, 3)))
        n_steps = max(4, min(48, int(math.ceil(dist / max(step_m, 4.0))) + 1))
        ts = np.linspace(0.08, 1.0, n_steps)  # skip start edge noise, include full destination

        # [n_rays, n_steps]
        px = sx + (tx - sx) * ts[None, :] + lats[:, None] * rx
        pz = sz + (tz - sz) * ts[None, :] + lats[:, None] * rz
        blk = self.blocked_mask(px, pz, r_m=r_m, margin=margin)
        ray_hit = blk.any(axis=1)
        dest_blk = blk[:, -1]
        h_dest = self.heights_at(px[:, -1], pz[:, -1])

        blocked_frac = float(blk.mean())
        bisect_frac = float(ray_hit.mean())
        dest_blocked_frac = float(dest_blk.mean())
        # Interior rays hitting blocked terrain indicates a cliff cutting through the formation
        inner_hit = bool(ray_hit[1:-1].any()) if len(ray_hit) >= 3 else bool(ray_hit.any())
        cliff_bisects = inner_hit or (bisect_frac >= 0.25)

        return {
            "blocked_frac": blocked_frac,
            "bisect_frac": bisect_frac,
            "dest_blocked_frac": dest_blocked_frac,
            "cliff_bisects": cliff_bisects,
            "mean_height": float(h_dest.mean()),
        }

    def corridor_clear_score(
        self,
        origin_xy: Tuple[float, float],
        heading_deg: float,
        lookahead_m: float = 220.0,
        half_w: float = 95.0,
        footprint_xy: Optional[Sequence[Tuple[float, float]]] = None,
        r_m: float = 5.0,
    ) -> Dict[str, Any]:
        """Evaluate deploy/march lane cleanliness from origin_xy along heading_deg for lookahead_m."""
        rad = math.radians(float(heading_deg))
        ux, uz = math.sin(rad), math.cos(rad)
        tx = float(origin_xy[0]) + float(lookahead_m) * ux
        tz = float(origin_xy[1]) + float(lookahead_m) * uz
        # Clamp lookahead endpoint inside map so we don't penalize map edges beyond lookahead
        tx, tz = self.clamp_xy(tx, tz, margin=25.0)
        st = self.corridor_stats(origin_xy, (tx, tz), heading_deg, half_w=half_w, n_rays=7, step_m=10.0, r_m=r_m, margin=16.0)
        fp_blocked = 0
        if footprint_xy:
            fxs = np.array([p[0] for p in footprint_xy], dtype=np.float64)
            fzs = np.array([p[1] for p in footprint_xy], dtype=np.float64)
            fp_blocked = int(self.blocked_mask(fxs, fzs, r_m=r_m, margin=16.0).sum())
            h_origin = float(self.heights_at(fxs, fzs).mean())
        else:
            h_origin = self.height_at(origin_xy[0], origin_xy[1])
        # Higher score is better: zero footprint blocks, zero corridor cliff bisection, prefer higher ground
        score = (
            -500.0 * fp_blocked
            - 220.0 * st["bisect_frac"]
            - 180.0 * st["blocked_frac"]
            + 0.4 * h_origin
        )
        return {
            **st,
            "footprint_blocked": fp_blocked,
            "origin_height": h_origin,
            "score": float(score),
        }

    def avoid_pit_xy(
        self,
        x: float,
        z: float,
        heading_deg: float,
        start_h: Optional[float] = None,
        s_off: Sequence[float] = (),
        f_off: Sequence[float] = (),
        r_m: float = 6.0,
        margin: float = SAFE_EDGE_MARGIN_M,
        max_df: float = 20.0,
        ds_grid: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float, bool]:
        """If `(x, z)` sits in a deep lowland pit relative to `start_h` (`h < start_h - 12m`, NEVER `map_mean`!),
        search lateral/ridge offsets `ds_grid` (default `+-40..120m`) and `ds=0` rear ridge offsets `df <= max_df`,
        picking the highest ground whose full formation footprint (passed `(s_off, f_off)` or default 5-point
        lateral span `+-60m`) is passable."""
        cx, cz = self.clamp_xy(x, z, margin=margin)
        if self._h_arr is None or start_h is None:
            return cx, cz, False
        h_cur = self.height_at(cx, cz)
        if h_cur >= float(start_h) - PIT_DROP_THRESH_M:
            return cx, cz, False
        rad = math.radians(float(heading_deg))
        ux, uz = math.sin(rad), math.cos(rad)
        rx, rz = math.cos(rad), -math.sin(rad)
        fp_s = tuple(s_off) if (s_off and f_off) else (-60.0, -30.0, 0.0, 30.0, 60.0)
        fp_f = tuple(f_off) if (s_off and f_off) else (0.0, 0.0, 0.0, 0.0, 0.0)
        df_cands = [df for df in (-60.0, -40.0, -20.0, 0.0, 20.0) if df <= float(max_df) + 1e-6]
        if not df_cands:
            df_cands = [float(max_df)]
        ds_cands = (
            tuple(float(v) for v in ds_grid)
            if ds_grid is not None
            else (-120.0, -90.0, -60.0, -40.0, 0.0, 40.0, 60.0, 90.0, 120.0)
        )
        best_xy = (cx, cz)
        best_score = h_cur
        for ds in ds_cands:
            for df in df_cands:
                if ds == 0.0 and df == 0.0:
                    continue
                tx = cx + ds * rx + df * ux
                tz = cz + ds * rz + df * uz
                ccx, ccz = self.clamp_xy(tx, tz, margin=margin)
                if abs(ccx - tx) > 6.0 or abs(ccz - tz) > 6.0:
                    continue
                if self.frames_blocked(ccx, ccz, heading_deg, fp_s, fp_f, r_m=r_m, margin=margin):
                    continue
                hc = self.height_at(ccx, ccz)
                # Prefer highest passable ground with light lateral distance tie-break
                sc = hc - 0.02 * abs(ds) - 0.02 * abs(df)
                if sc > best_score:
                    best_score = sc
                    best_xy = (ccx, ccz)
        moved = math.hypot(best_xy[0] - cx, best_xy[1] - cz) > 1.0
        return best_xy[0], best_xy[1], moved

    def refine_zone(
        self,
        start_xy: Tuple[float, float],
        nominal_zone: Tuple[float, float, float],
        ec_xy: Tuple[float, float],
        s_off: Sequence[float],
        f_off: Sequence[float],
        mode: str = "LR",
        own_rng: float = 0.0,
        r_m: float = 6.0,
        margin: float = SAFE_EDGE_MARGIN_M,
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        """Refine nominal (zx, zz, heading) for LR/LS/LM using corridor passability + terrain height.

        Samples a compact (df, ds) grid around nominal_zone (<2ms CPU):
          - Rejects OOB / blocked formation footprints and backwards drags behind start_xy.
          - Strongly avoids cliffs bisecting the march corridor.
          - Strongly avoids deep lowland pits (`h < start_h - 12m` or `h < map_mean - 12m`), expanding
            lateral/ridge search to `+-40..120m` to pick high flank/crest ground over river valleys!
        """
        zx0, zz0, h0_deg = float(nominal_zone[0]), float(nominal_zone[1]), float(nominal_zone[2])
        zx0, zz0 = self.clamp_xy(zx0, zz0, margin=margin)
        if not self.has_terrain:
            return zx0, zz0, h0_deg, {"refined": False, "reason": "flat"}

        sx, sz = float(start_xy[0]), float(start_xy[1])
        ex, ez = float(ec_xy[0]), float(ec_xy[1])
        rad0 = math.radians(h0_deg)
        ux0, uz0 = math.sin(rad0), math.cos(rad0)
        rx0, rz0 = math.cos(rad0), -math.sin(rad0)

        s_arr = np.asarray(s_off, dtype=np.float64) if len(s_off) else np.array([0.0], dtype=np.float64)
        f_arr = np.asarray(f_off, dtype=np.float64) if len(f_off) else np.array([0.0], dtype=np.float64)
        half_w = float(min(max(np.abs(s_arr).max() + 18.0, 60.0), 105.0))
        d_nom_fwd = (zx0 - sx) * ux0 + (zz0 - sz) * uz0
        d_start_ec = math.hypot(ex - sx, ez - sz)

        h_start = self.height_at(sx, sz)
        h_ec = self.height_at(ex, ez)
        h_ref = min(h_start, h_ec)
        h_nom = float(
            self.heights_at(
                zx0 + s_arr * math.cos(rad0) + f_arr * math.sin(rad0),
                zz0 - s_arr * math.sin(rad0) + f_arr * math.cos(rad0),
            ).mean()
        )
        nom_in_pit = (self._h_arr is not None) and (h_nom < h_start - PIT_DROP_THRESH_M)

        d_nom_ec = math.hypot(ex - zx0, ez - zz0)
        # Quick nominal check: LM assaults across valleys (never expands to +-120m pit avoidance);
        # LR caps pit lateral search to +-90m and rejects candidates >35m further from enemy than nominal!
        nom_st = self.corridor_stats((sx, sz), (zx0, zz0), h0_deg, half_w=half_w, n_rays=7, step_m=10.0, r_m=4.0, margin=20.0)
        nom_blk = self.frames_blocked(zx0, zz0, h0_deg, s_off, f_off, r_m=r_m, margin=margin)
        backed_off = (d_nom_ec > 110.0) and (nom_st["cliff_bisects"] or nom_blk or (d_nom_fwd < 70.0 and d_start_ec > 130.0))
        if mode == "LM":
            df_grid = (0.0, -20.0, -40.0, 40.0, 80.0, 120.0) if backed_off else (0.0, -20.0, -40.0)
            ds_grid = (
                (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0)
                if (nom_st["cliff_bisects"] or nom_blk)
                else (0.0, -30.0, 30.0)
            )
        elif nom_in_pit:
            df_grid = (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0)
            if mode == "LR":
                ds_grid = (-90.0, -60.0, -40.0, 0.0, 40.0, 60.0, 90.0)
            else:
                ds_grid = (-120.0, -90.0, -60.0, -40.0, 0.0, 40.0, 60.0, 90.0, 120.0)
        else:
            df_grid = (-40.0, -20.0, 0.0, 20.0, 40.0, 70.0, 100.0) if (mode == "LR" and backed_off) else (-40.0, -20.0, 0.0, 20.0, 40.0)
            ds_grid = (
                (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
                if (nom_st["cliff_bisects"] or nom_blk)
                else (-60.0, -30.0, 0.0, 30.0, 60.0)
            )

        best_score = -1e18
        best_res = None
        min_fwd_allowed = -8.0 if d_nom_fwd <= 12.0 else max(0.0, min(12.0, d_nom_fwd * 0.25))
        # During an active forward march (d_nom_fwd > 20m) in LR/LM, never pick a candidate further from Ec
        # than where we already stand (prevents mid-march backwards/sideways U-turns!).
        if mode in ("LR", "LM") and d_nom_fwd > 20.0 and not (nom_in_pit and mode == "LR"):
            max_ec_slack = 0.0
        else:
            max_ec_slack = 30.0 if (nom_in_pit and mode != "LM") else 10.0

        for df in df_grid:
            for ds in ds_grid:
                tx = zx0 + ds * rx0 + df * ux0
                tz = zz0 + ds * rz0 + df * uz0
                cx_c, cz_c = self.clamp_xy(tx, tz, margin=margin)
                if abs(cx_c - tx) > 6.0 or abs(cz_c - tz) > 6.0:
                    continue
                # Never drag backwards behind start_xy or increase distance to enemy over start_xy
                fwd_prog = (cx_c - sx) * ux0 + (cz_c - sz) * uz0
                if fwd_prog < min_fwd_allowed:
                    continue
                d_cand_ec = math.hypot(ex - cx_c, ez - cz_c)
                if d_cand_ec > d_start_ec + max_ec_slack:
                    continue
                if df > 0.0 and d_cand_ec < 45.0:
                    continue
                if mode == "LR" and nom_in_pit and d_cand_ec > d_nom_ec + 35.0:
                    continue
                # Face Ec from candidate if shifted laterally > 25m
                if abs(ds) >= 25.0 and d_cand_ec > 25.0:
                    h_c = math.degrees(math.atan2(ex - cx_c, ez - cz_c)) % 360.0
                else:
                    h_c = h0_deg

                if self.frames_blocked(cx_c, cz_c, h_c, s_off, f_off, r_m=r_m, margin=margin):
                    continue

                rad_c = math.radians(h_c)
                cc, snc = math.cos(rad_c), math.sin(rad_c)
                fxs = cx_c + s_arr * cc + f_arr * snc
                fzs = cz_c - s_arr * snc + f_arr * cc
                h_cand = float(self.heights_at(fxs, fzs).mean())

                cst = self.corridor_stats((sx, sz), (cx_c, cz_c), h_c, half_w=half_w, n_rays=7, step_m=10.0, r_m=4.0, margin=20.0)
                corridor_pen = -260.0 * cst["bisect_frac"] - 180.0 * cst["blocked_frac"]

                if mode == "LM":
                    # Assaulting across a valley to kill the enemy: mild elevation tie-break only (no pit/valley avoidance)
                    elev_score = 0.4 * (h_cand - h_start)
                else:
                    # Elevation scoring: reward ridge/high ground, strongly penalize valley traps & deep pits
                    elev_score = 1.8 * (h_cand - h_start)
                    if h_cand < h_ref - VALLEY_DROP_THRESH_M:
                        elev_score -= 4.5 * ((h_ref - VALLEY_DROP_THRESH_M) - h_cand)
                    if self._h_arr is not None:
                        pit_drop = max(0.0, (h_start - PIT_DROP_THRESH_M) - h_cand)
                        if pit_drop > 0.0:
                            elev_score -= 10.0 * pit_drop

                # Range reach preference for LR: mildly prefer keeping shooters in range of target;
                # when backed off behind an obstacle, reward clear forward progress past it instead of inchworming 40m/30s!
                rng_pen = 0.0
                if mode == "LR" and own_rng > 0.0 and df < 0.0:
                    rng_pen = -0.35 * abs(df)
                fwd_bonus = (0.10 * df) if (backed_off and df > 0.0 and cst["bisect_frac"] < 0.15) else 0.0

                reg_pen = -0.06 * abs(ds) - (0.02 * df if (backed_off and df > 0.0) else 0.08 * abs(df))
                score = corridor_pen + elev_score + rng_pen + fwd_bonus + reg_pen
                if score > best_score:
                    best_score = score
                    best_res = (
                        cx_c,
                        cz_c,
                        h_c,
                        {
                            "refined": (abs(ds) > 1e-3 or abs(df) > 1e-3),
                            "pit_avoided": bool(nom_in_pit and (h_cand > h_nom + 4.0)),
                            "ds": ds,
                            "df": df,
                            "h_start": round(h_start, 1),
                            "h_ec": round(h_ec, 1),
                            "h_nom": round(h_nom, 1),
                            "h_cand": round(h_cand, 1),
                            "bisect_frac": round(cst["bisect_frac"], 3),
                            "blocked_frac": round(cst["blocked_frac"], 3),
                            "nom_bisect_frac": round(nom_st["bisect_frac"], 3),
                            "score": round(score, 2),
                        },
                    )

        if best_res is None:
            return zx0, zz0, h0_deg, {"refined": False, "reason": "no_clear_candidate"}
        return best_res


def _find_map_folder(terrain_path: Optional[str]) -> Optional[Any]:
    """Pure-Python (torch-free) map folder resolver matching bridge.companion.unit_input.map_folder."""
    import json
    from pathlib import Path
    from sim.maps import MAPS

    want = str(terrain_path or "").replace("/", "\\").strip("\\").lower()
    root = Path(MAPS)
    if not want or not root.exists():
        return None
    for meta in sorted(root.glob("*/meta.json")):
        try:
            m = json.loads(meta.read_text(encoding="utf-8")).get("map") or ""
        except Exception:
            continue
        if m.replace("/", "\\").strip("\\").lower() == want:
            return meta.parent
    folder = root / want.split("\\")[-1]
    if (folder / "heights.npz").exists() or (folder / "passable.npz").exists():
        return folder
    # Fallback: match trailing map token like wh3_main_macro_ksl_plains_01 -> ksl_plains_01
    tail = want.split("\\")[-1]
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and sub.name.lower() in tail and ((sub / "heights.npz").exists() or (sub / "passable.npz").exists()):
            return sub
    return None


def nav_map_from_ground(G: Optional[Dict[str, Any]], map_half: float = 512.0) -> Optional[NavMap]:
    """Construct a `NavMap` directly from a `crest.ground()` / `s1_ground.ground()` dict `G`
    (so synthetic maps compute real `corr_w`, `slope_u`, and elevation instead of pinning flat defaults!)."""
    if not isinstance(G, dict):
        return None
    x0 = float(G.get("x0", -map_half))
    z0 = float(G.get("z0", -map_half))
    st = float(G.get("step", 1.0))
    blk = G.get("blk")
    h = G.get("h")
    blocked = (np.asarray(blk, dtype=np.uint8), x0, z0, st) if blk is not None else None
    heights = (np.asarray(h, dtype=np.float32), x0, z0, st) if h is not None else None
    if blocked is None and heights is None:
        return None
    return NavMap(blocked=blocked, heights=heights, map_half=map_half)


@lru_cache(maxsize=32)
def load_nav_map(terrain_path: Optional[str]) -> Optional[NavMap]:
    """Load and cache NavMap(passable.npz + heights.npz) for a terrain path, map name, or synthetic s1_ground map.
    Returns None on flat maps."""
    if not terrain_path or terrain_path == "flat":
        return None
    try:
        from net.strategist import s1_ground as SG
        if SG.is_synth(str(terrain_path)):
            return nav_map_from_ground(SG.ground(str(terrain_path)))
    except Exception:
        pass
    try:
        folder = _find_map_folder(terrain_path)
        if folder is None:
            return None
        blocked = None
        heights = None
        ground_cls = None
        p_path = folder / "passable.npz"
        h_path = folder / "heights.npz"
        m_path = folder / "meta.json"
        if p_path.exists():
            d = np.load(p_path)
            blocked = (np.array(d["blocked"], dtype=np.uint8), float(d["x0"]), float(d["z0"]), float(d["step"]))
        if h_path.exists():
            h = np.load(h_path)
            arr_key = "height" if "height" in h else ("h" if "h" in h else list(h.keys())[0])
            hx0, hz0, hst = float(h["x0"]), float(h["z0"]), float(h["step"])
            heights = (np.array(h[arr_key], dtype=np.float32), hx0, hz0, hst)
            if "ground" in h and m_path.exists():
                import json as _json
                from sim import ground as _GRD
                names = _json.loads(m_path.read_text(encoding="utf-8")).get("ground_names")
                if names:
                    ground_cls = (_GRD.classes_of(h["ground"], names), hx0, hz0, hst)
        if blocked is None and heights is None and ground_cls is None:
            return None
        return NavMap(blocked=blocked, heights=heights, ground_cls=ground_cls)
    except Exception:
        return None
