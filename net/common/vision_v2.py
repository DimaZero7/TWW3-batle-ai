"""Stage 2 Observable Vision Features, Edge Geometry, and 1s History Ring (`net/common/vision_v2.py`).

100% observable (`sim == bridge` parity by construction):
  - `NODE_V2_DIM = 155` (Passport 75 + Live 22 + is_own 1 + Eff 28 + dStats 15 + Ground 3 + Order 3 + Hist 5 + Threat 3)
  - `EDGE_V2_DIM = 18`  (Geometry 10 + Fire/Forest/Trees 8 via unified `observable_fire_geometry`)
  - `HistoryRing1s` with real `dt_s`/`t_sec` gap invalidation, pre-NaN guards on all 3 (`ammo`, `hp`, `mp`),
    `reload_s.clamp(min=5.0)` silent-aim scaling, and `gather()` / `clone()` for CRN rollouts.
  - Zero `card8`, zero reverse float lookup on `p69`, zero `vis == 0` leakage, strict `classes_of(ground) == 1`.
"""
from __future__ import annotations

import math
import zlib
from functools import lru_cache
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from net.cards import passport as PP
from net.operative import frame as FR
from net.tactic import cfg as tcfg
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from sim import geometry as GEO
from sim import ground as GRD
from sim import missile as MIS
from sim import terrain as TER
from sim.params import load as load_params

PASSPORT_EXT_COLS: Tuple[str, ...] = (
    "m_bvl",             # missile bonus_v_large / 50
    "blast_r",           # shockwave blast radius / 10
    "blast_allies",      # 1.0 if shockwave hurts allies
    "min_range",         # missile min_range_m / 100
    "fire_arc",          # missile fire_arc_deg / 180
    "shots_per_volley",  # missile shots_per_volley / 10
)
PASSPORT_EXT_DIM = len(PASSPORT_EXT_COLS)
PASSPORT_V2_DIM = PP.SIZE + PASSPORT_EXT_DIM  # 69 + 6 = 75

EDGE_NAMES_V2: Tuple[str, ...] = (
    # Geometry (10)
    "dist_log",
    "rect_gap",
    "range_margin",
    "cos_i_to_j",
    "sin_i_to_j",
    "cos_j_to_i",
    "sin_j_to_i",
    "closing_speed",
    "dh_ij",
    "same_side",
    # Fire & Forest (8)
    "min_range_margin",
    "arc_margin",
    "terrain_clear_frac",
    "friendly_clear_frac",
    "blast_unsafe",
    "forest_path_frac",
    "trunk_keep",
    "has_trees",
)
EDGE_V2_DIM = len(EDGE_NAMES_V2)
assert EDGE_V2_DIM == 18

# Active TR.EFFECTS without the 10 WAIT/invisible phases or 12 permanent duration=None timers
ACTIVE_EFF_ON_IDX = tuple(i for i, e in enumerate(TR.EFFECTS) if e[1] != "wait")
ACTIVE_EFF_LEFT_IDX = tuple(i for i, e in enumerate(TR.EFFECTS) if e[1] != "wait" and e[2] is not None)
assert len(ACTIVE_EFF_ON_IDX) == 20
assert len(ACTIVE_EFF_LEFT_IDX) == 8

EFF_V2_DIM = len(ACTIVE_EFF_ON_IDX) + len(ACTIVE_EFF_LEFT_IDX)  # 28
NODE_V2_DIM_BASE = PASSPORT_V2_DIM + 22 + 1 + EFF_V2_DIM + RW.C + 3 + 3 + 5  # 152
NODE_V2_DIM = NODE_V2_DIM_BASE + 3  # 155 (with geometric threat_geom[3])

SIZE_HEIGHT_M: Dict[str, float] = {
    "very_small": 1.2,
    "small": 1.5,
    "medium": 1.8,
    "large": 2.8,
    "very_large": 4.0,
}


@lru_cache(maxsize=1)
def _passport_db():
    return PP.load()


def is_val_family(family_id: str) -> bool:
    """Canonical deterministic 20% held-out family split shared identically across Steps 3A, 3B, and 3C."""
    return (zlib.crc32(str(family_id).encode("utf-8")) % 5) == 0


@lru_cache(maxsize=1024)
def passport_ext_row(key: str) -> Tuple[Tuple[float, ...], float, float, float]:
    """Return `(ext6_tuple, unit_height_m, veg_ignore_m, reload_s)` strictly by `unit_key`."""
    ps = _passport_db()
    p = ps.get(key) if key else None
    if not p:
        return (0.0,) * PASSPORT_EXT_DIM, 1.8, 0.0, 0.0
    m = p.get("missile") or {}
    bl = m.get("blast") or {}
    is_sw = bl.get("type") == "shockwave"
    ext = (
        float(m.get("bonus_v_large") or 0.0) / 50.0,
        float(bl.get("radius_m") or 0.0) / 10.0 if is_sw else 0.0,
        1.0 if (is_sw and bool(bl.get("allies"))) else 0.0,
        float(m.get("min_range_m") or 0.0) / 100.0,
        float(m.get("fire_arc_deg") or 0.0) / 180.0,
        float(m.get("shots_per_volley") or (1.0 if m else 0.0)) / 10.0,
    )
    P = load_params()
    if key in P.units:
        st_p = P.static(key)
        h_m = float(st_p["height"])
        veg_m = float(st_p["veg_m"])
        reload_s = float(st_p.get("reload") or 0.0)
    else:
        h_m = float(p.get("height_m") or SIZE_HEIGHT_M.get(str(p.get("size") or "medium"), 1.8))
        veg_m = 0.0
        reload_s = float(m.get("reload_s") or 0.0) if m else 0.0
    return ext, h_m, veg_m, reload_s


def build_passport_ext(keys: Sequence[str], device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    """Build `[N, 75]` extended passport and static `(unit_h, veg_m, reload_s)` `[N]` by `unit_key`."""
    ps = _passport_db()
    card69 = torch.from_numpy(PP.table(list(keys), ps)).float().to(device)
    N = len(keys)
    ext_arr = np.zeros((N, PASSPORT_EXT_DIM), dtype=np.float32)
    h_arr = np.full((N,), 1.8, dtype=np.float32)
    veg_arr = np.zeros((N,), dtype=np.float32)
    rel_arr = np.zeros((N,), dtype=np.float32)
    for i, k in enumerate(keys):
        e, h, vg, rls = passport_ext_row(k or "")
        ext_arr[i] = e
        h_arr[i] = h
        veg_arr[i] = vg
        rel_arr[i] = rls
    ext6 = torch.from_numpy(ext_arr).to(device)
    return {
        "card75": torch.cat([card69, ext6], dim=-1),
        "ext6": ext6,
        "unit_h": torch.from_numpy(h_arr).to(device),
        "veg_m": torch.from_numpy(veg_arr).to(device),
        "reload_s": torch.from_numpy(rel_arr).to(device),
    }


def build_passport_ext_batch(
    keys_batch: Sequence[Sequence[str]],
    device: str | torch.device = "cpu",
) -> Dict[str, torch.Tensor]:
    """Batched `[B, N, ...]` version of `build_passport_ext`."""
    B = len(keys_batch)
    N = max((len(r) for r in keys_batch), default=0)
    ps = _passport_db()
    c69 = np.zeros((B, N, PP.SIZE), dtype=np.float32)
    ext = np.zeros((B, N, PASSPORT_EXT_DIM), dtype=np.float32)
    uh = np.full((B, N), 1.8, dtype=np.float32)
    vg = np.zeros((B, N), dtype=np.float32)
    rl = np.zeros((B, N), dtype=np.float32)
    for b, row in enumerate(keys_batch):
        if len(row) > 0:
            c69[b, :len(row)] = PP.table(list(row), ps)
        for i, k in enumerate(row):
            e, h, v, rls = passport_ext_row(k or "")
            ext[b, i] = e
            uh[b, i] = h
            vg[b, i] = v
            rl[b, i] = rls
    c69_t = torch.from_numpy(c69).to(device)
    ext_t = torch.from_numpy(ext).to(device)
    return {
        "card75": torch.cat([c69_t, ext_t], dim=-1),
        "ext6": ext_t,
        "unit_h": torch.from_numpy(uh).to(device),
        "veg_m": torch.from_numpy(vg).to(device),
        "reload_s": torch.from_numpy(rl).to(device),
    }


def passport_75_from_state(st: Any, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    """Extract `[B, N, 75]` passport and static metadata directly from simulator `State.keys`."""
    return build_passport_ext_batch(st.keys, device=device)


def resolve_card75(
    card: torch.Tensor,
    keys_batch: Optional[Sequence[Sequence[str]]] = None,
) -> torch.Tensor:
    """Return `[B, N, 75]` from either an already extended tensor (`75`) or `(card69, keys_batch)`.
    Never runs reverse float lookup on `p69`; if only 69 cols are passed without keys, zero-pads ext6."""
    if card.shape[-1] == PASSPORT_V2_DIM:
        return card.float()
    if card.shape[-1] != PP.SIZE:
        raise ValueError(f"Expected card dim {PP.SIZE} or {PASSPORT_V2_DIM}, got {card.shape[-1]}")
    if keys_batch is not None:
        return build_passport_ext_batch(keys_batch, device=card.device)["card75"]
    z = torch.zeros((*card.shape[:-1], PASSPORT_EXT_DIM), dtype=torch.float32, device=card.device)
    return torch.cat([card.float(), z], dim=-1)


def observable_masks(raw: torch.Tensor, side: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(own_alive, en_vis, mask)` each `[B, N]` bool strictly from observable `raw` fields."""
    I = TR.I
    s = raw[..., I["side"]].round().long()
    alive = (raw[..., I["alive"]] > 0) & (s > 0)
    sd = side.view(-1, 1).to(s.device)
    own = alive & (s == sd)
    en = alive & (s != sd) & (raw[..., I["vis"]] > 0)
    return own, en, own | en


def nav_row_groups(nav_list, batch_size, device):
    """Group rows by object identity, including unhashable NavMap implementations."""
    groups = {}
    if nav_list is not None:
        for i, nav in enumerate(nav_list[:batch_size]):
            if nav is not None:
                groups.setdefault(id(nav), (nav, []))[1].append(i)
    for nav, rows in groups.values():
        idx = slice(None) if len(rows) == batch_size else torch.tensor(rows, device=device)
        yield nav, idx


def _terrain_height_for_queries(
    raw: torch.Tensor,
    g_map: Dict[str, torch.Tensor],
    bi: torch.Tensor,
    px: torch.Tensor,
    pz: torch.Tensor,
    nav_list: Optional[Sequence[Any]],
) -> torch.Tensor:
    """Query ground heights `[K, M]` using `sim.terrain` (exact `place`) with `nav_list` fallback only if `terr < 0`."""
    terr_b = g_map["terr"][bi, 0]
    has_g = (terr_b >= 0) & bool(TER._MAPS)
    if bool(has_g.all()):
        g_k = {k: v[bi] for k, v in g_map.items()}
        return TER.height(g_k, px, pz)
    out = torch.zeros_like(px)
    if bool(has_g.any()):
        idx_g = has_g.nonzero(as_tuple=False).view(-1)
        bi_g = bi[idx_g]
        g_k = {k: v[bi_g] for k, v in g_map.items()}
        out[idx_g] = TER.height(g_k, px[idx_g], pz[idx_g])
    if nav_list is not None:
        for nv, rows in nav_row_groups(nav_list, raw.shape[0], px.device):
            if getattr(nv, "_h_arr", None) is None:
                continue
            use = ~has_g
            if not isinstance(rows, slice):
                use = use & torch.isin(bi, rows)
            idx = use.nonzero(as_tuple=True)[0]
            if idx.numel():
                place = {k: g_map[k][bi[idx]] for k in TER.PLACE}
                mx, mz = TER.to_map(place, px[idx], pz[idx])
                out[idx] = nv.height_at_torch(mx, mz)
    return out


def _eval_fire_geom_pairs(
    raw: torch.Tensor,
    card75: torch.Tensor,
    side: torch.Tensor,
    x_q: torch.Tensor,
    z_q: torch.Tensor,
    b_q: torch.Tensor,
    gh_q: torch.Tensor,
    q_slot: torch.Tensor,
    q_mask: torch.Tensor,
    *,
    unit_h: Optional[torch.Tensor] = None,
    veg_m: Optional[torch.Tensor] = None,
    nav_list: Optional[Sequence[Any]] = None,
    rays: Tuple[float, ...] = (-0.5, 0.0, 0.5),
    forest_samples: int = 8,
    cand_mode: bool = False,
    candidate_fast: bool = False,
    _no_pack: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shared pair geometry, optionally restricted to the six position features."""
    I = TR.I
    B, N = raw.shape[:2]
    Q = q_slot.shape[1]
    dev = raw.device
    _, _, mask = observable_masks(raw, side)
    # All six candidate channels vanish for non-missile or masked-out query slots.
    # Pack active missile queries on both CPU and CUDA (identical-battle fast path
    # plus general active-row/query compaction for multi-battle rollouts).
    if not torch.is_grad_enabled() and not _no_pack and candidate_fast and cand_mode:
        keep = q_mask & (card75[..., 28].gather(1, q_slot.clamp_min(0)) > .5)
        result = raw.new_zeros((B, Q, N, 6), dtype=torch.float32)
        if B == 0 or Q == 0:
            return result, mask
        counts = keep.sum(dim=1)
        max_q = int(counts.max().item())
        if max_q == 0:
            return result, mask
        side_norm = side.to(dev)
        if side_norm.shape[0] == 1 and B > 1:
            side_norm = side_norm.expand(B, *side_norm.shape[1:])
        same_nav = nav_list is None or (len(nav_list) >= B and all(n is nav_list[0] for n in nav_list))
        if B > 1 and same_nav and all(
            t is None or torch.equal(t, t[:1].expand_as(t)) for t in (raw, card75, side_norm, unit_h, veg_m)
        ):
            packed, _ = _eval_fire_geom_pairs(
                raw[:1], card75[:1], side_norm[:1],
                *(t[keep][None] for t in (x_q, z_q, b_q, gh_q, q_slot, q_mask)),
                unit_h=None if unit_h is None else unit_h[:1],
                veg_m=None if veg_m is None else veg_m[:1],
                nav_list=None if nav_list is None else nav_list[:1],
                rays=rays, forest_samples=forest_samples, cand_mode=True, candidate_fast=True,
                _no_pack=True,
            )
            result[keep] = packed[0]
            return result, mask
        keep_row = counts > 0
        if max_q < Q or not bool(keep_row.all()):
            kr_idx = keep_row.nonzero(as_tuple=True)[0]
            keep_act = keep.index_select(0, kr_idx)
            order = keep_act.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :max_q]
            packed_nav = None if nav_list is None else [
                nav_list[i] if i < len(nav_list) else None for i in kr_idx.tolist()
            ]
            packed, _ = _eval_fire_geom_pairs(
                raw.index_select(0, kr_idx),
                card75.index_select(0, kr_idx),
                side_norm.index_select(0, kr_idx),
                *(t.index_select(0, kr_idx).gather(1, order) for t in (x_q, z_q, b_q, gh_q, q_slot, q_mask)),
                unit_h=None if unit_h is None else unit_h.index_select(0, kr_idx),
                veg_m=None if veg_m is None else veg_m.index_select(0, kr_idx),
                nav_list=packed_nav,
                rays=rays, forest_samples=forest_samples, cand_mode=True, candidate_fast=True,
                _no_pack=True,
            )
            out_act = raw.new_zeros((kr_idx.shape[0], Q, N, 6), dtype=torch.float32)
            out_act.scatter_(1, order[:, :, None, None].expand(-1, -1, N, 6), packed)
            result.index_copy_(0, kr_idx, out_act)
            return result, mask
    pair_mask = q_mask[:, :, None] & mask[:, None, :]

    def _nz(t: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)

    x = _nz(raw[..., I["x"]])
    z = _nz(raw[..., I["z"]])
    b = _nz(raw[..., I["b"]])
    gh = _nz(raw[..., I["gh"]])
    front = _nz(raw[..., I["front"]]).clamp(min=1.0)
    depth = _nz(raw[..., I["depth"]]).clamp(min=1.0)
    side_l = _nz(raw[..., I["side"]]).round().long()
    standing = (_nz(raw[..., I["alive"]]) > 0) & ~(_nz(raw[..., I["r"]]) > 0) & ~(_nz(raw[..., I["s"]]) > 0)
    g_map = TR.ground_of(raw)

    sl_q = q_slot.clamp(min=0)
    front_q = front.gather(1, sl_q)
    depth_q = depth.gather(1, sl_q)
    side_q = side_l.gather(1, sl_q)
    stand_q = standing.gather(1, sl_q)
    mv_q = (_nz(raw[..., I["mv"]]) > 0.5).gather(1, sl_q)
    arc_q_live = _nz(raw[..., I["arc"]]).gather(1, sl_q)

    xi_m = torch.where(q_mask, _nz(x_q), torch.zeros((), dtype=torch.float32, device=dev))
    zi_m = torch.where(q_mask, _nz(z_q), torch.zeros((), dtype=torch.float32, device=dev))
    ghi_m = torch.where(q_mask, _nz(gh_q), torch.zeros((), dtype=torch.float32, device=dev))
    b_q = torch.where(q_mask, _nz(b_q), torch.zeros((), dtype=torch.float32, device=dev))

    xj_m = torch.where(mask, x, torch.zeros((), dtype=torch.float32, device=dev))
    zj_m = torch.where(mask, z, torch.zeros((), dtype=torch.float32, device=dev))
    ghj_m = torch.where(mask, gh, torch.zeros((), dtype=torch.float32, device=dev))

    dx = xj_m[:, None, :] - xi_m[:, :, None]
    dz = zj_m[:, None, :] - zi_m[:, :, None]
    d = torch.sqrt((dx * dx + dz * dz).clamp(min=1e-6))
    ux = dx / d
    uz = dz / d

    if not candidate_fast:
        # 0. dist_log
        dist_log = torch.log1p(d / 50.0) / 3.0

        # 1. rect_gap (world rotation/translation invariant)
        if not cand_mode and Q == N:
            rgap = GEO.rect_gap(xj_m, zj_m, b, front, depth)
        else:
            x_cat = torch.cat([xi_m, xj_m], dim=1)
            z_cat = torch.cat([zi_m, zj_m], dim=1)
            b_cat = torch.cat([b_q.float(), b], dim=1)
            f_cat = torch.cat([front_q, front], dim=1)
            d_cat = torch.cat([depth_q, depth], dim=1)
            rgap = GEO.rect_gap(x_cat, z_cat, b_cat, f_cat, d_cat)[:, :Q, Q:]
        rect_gap_norm = (rgap / 100.0).clamp(-1.0, 4.0)

    # Static passport properties of query slots
    c_q = card75.float().gather(1, sl_q[..., None].expand(B, Q, card75.shape[-1]))
    has_miss = c_q[..., 28] > 0.5
    has_miss_f = has_miss.float()
    rng_m = (c_q[..., 29] * 500.0).clamp(min=0.0)
    is_direct = has_miss & (c_q[..., SG.DIRECT_COL] > 0.5)
    v_raw = c_q[..., SG.MUZZLE_VEL_COL] * 100.0
    muzzle_v = torch.where(v_raw > 1.0, v_raw, torch.full_like(v_raw, 100.0)).clamp(min=1.0)
    m_bvl_idx = PP.SIZE
    blast_r_m = c_q[..., m_bvl_idx + 1] * 10.0
    blast_allies = c_q[..., m_bvl_idx + 2] > 0.5
    min_rng_m = c_q[..., m_bvl_idx + 3] * 100.0
    pass_arc_deg = c_q[..., m_bvl_idx + 4] * 180.0
    exp_mask = card75[..., 55].float() > 0.5

    # 2. range_margin (0 for non-missile)
    range_margin = ((rng_m[:, :, None] - d) / 100.0).clamp(-2.0, 2.0) * has_miss_f[:, :, None]

    # 3, 4, 5, 6. facing cosines & signed sines
    bri = b_q.float() * (math.pi / 180.0)
    fxi, fzi = torch.sin(bri), torch.cos(bri)
    rxi, rzi = fzi, -fxi

    brj = b * (math.pi / 180.0)

    cos_i_to_j = (ux * fxi[:, :, None] + uz * fzi[:, :, None]).clamp(-1.0, 1.0)
    sin_i_to_j = (ux * rxi[:, :, None] + uz * rzi[:, :, None]).clamp(-1.0, 1.0)

    j_idx = torch.arange(N, device=dev)[None, None, :]
    self_ij = (q_slot[:, :, None] == j_idx) & (q_slot[:, :, None] >= 0) if cand_mode else torch.eye(N, dtype=torch.bool, device=dev)[None]
    cos_i_to_j = torch.where(self_ij, torch.zeros_like(cos_i_to_j), cos_i_to_j)
    sin_i_to_j = torch.where(self_ij, torch.zeros_like(sin_i_to_j), sin_i_to_j)
    if not candidate_fast:
        fxj, fzj = torch.sin(brj), torch.cos(brj)
        rxj, rzj = fzj, -fxj
        cos_j_to_i = ((-ux) * fxj[:, None, :] + (-uz) * fzj[:, None, :]).clamp(-1.0, 1.0)
        sin_j_to_i = ((-ux) * rxj[:, None, :] + (-uz) * rzj[:, None, :]).clamp(-1.0, 1.0)
        cos_j_to_i = torch.where(self_ij, torch.zeros_like(cos_j_to_i), cos_j_to_i)
        sin_j_to_i = torch.where(self_ij, torch.zeros_like(sin_j_to_i), sin_j_to_i)

        # 7. closing_speed
        vx = _nz(raw[..., I["vx"]])
        vz = _nz(raw[..., I["vz"]])
        vx_q = vx.gather(1, sl_q)
        vz_q = vz.gather(1, sl_q)
        vx_qi = torch.where(q_mask, vx_q, torch.zeros((), dtype=torch.float32, device=dev))
        vz_qi = torch.where(q_mask, vz_q, torch.zeros((), dtype=torch.float32, device=dev))
        vx_m = torch.where(mask, vx, torch.zeros((), dtype=torch.float32, device=dev))
        vz_m = torch.where(mask, vz, torch.zeros((), dtype=torch.float32, device=dev))
        dvx = vx_qi[:, :, None] - vx_m[:, None, :]
        dvz = vz_qi[:, :, None] - vz_m[:, None, :]
        closing = ((dvx * ux + dvz * uz) / 10.0).clamp(-3.0, 3.0)
        closing = torch.where(self_ij, torch.zeros_like(closing), closing)

        # 8. dh_ij
        dh_ij = ((ghi_m[:, :, None] - ghj_m[:, None, :]) / 20.0).clamp(-2.0, 2.0)

        # 9. same_side
        same_side = (side_q[:, :, None] == side_l[:, None, :]).float() * (~self_ij).float()

    # 10. min_range_margin (0 for non-missile)
    min_range_margin = ((d - min_rng_m[:, :, None]) / 50.0).clamp(-2.0, 2.0) * has_miss_f[:, :, None]

    # 11. arc_margin (rad / pi; 0 for non-missile)
    ang_i_to_j = torch.atan2(sin_i_to_j, cos_i_to_j).abs()
    eff_arc_deg = torch.where(mv_q, arc_q_live, pass_arc_deg)
    eff_arc_rad = eff_arc_deg.clamp(min=0.0, max=180.0) * (math.pi / 180.0)
    arc_margin = ((eff_arc_rad[:, :, None] - ang_i_to_j) / math.pi) * has_miss_f[:, :, None]
    arc_margin = torch.where(self_ij, torch.zeros_like(arc_margin), arc_margin)

    # Parabolic LOS params (matching shootgrp.py:190-292 & fire_geom_proto.py)
    P = load_params()
    ms_cfg = P.sim["missile"]
    fcfg = ms_cfg.get("friend_los") or {}
    arc_cfg = ms_cfg.get("arc_los")
    hm = float(arc_cfg["muzzle_m"]) if arc_cfg else float(fcfg.get("muzzle_m", 1.5))
    aim_frac = float(fcfg.get("aim_frac", 0.75))
    M_samp = int(P.sim["terrain"].get("los_samples", 24))
    h_unit = torch.full((B, N), 1.8, dtype=torch.float32, device=dev) if unit_h is None else unit_h.float()
    ha = aim_frac * h_unit[:, None, :]

    opp_pair = pair_mask & ~self_ij & (side_q[:, :, None] != side_l[:, None, :])
    in_rng_opp = opp_pair & has_miss[:, :, None] & (d <= (rng_m[:, :, None] * 1.15 + 1.0))
    dir_eval = in_rng_opp & is_direct[:, :, None]

    # 12. terrain_clear_frac (3-ray low-arc check on sparse direct-fire in-range pairs)
    terrain_clear_frac = torch.where(has_miss[:, :, None] & ~self_ij, torch.ones_like(d), torch.zeros_like(d))
    has_g_terr = bool((g_map["terr"][:, 0] >= 0).any()) and bool(TER._MAPS)
    has_nav_h = nav_list is not None and any(nv is not None and getattr(nv, "_h_arr", None) is not None for nv in nav_list[:B])
    nz = dir_eval.nonzero(as_tuple=False)
    friendly_clear_frac = terrain_clear_frac.clone()

    def bundle(indices):
        bi, ii, ji = indices.unbind(1)
        # Compute target extent only for real rays, keeping atan2/sin/cos in Torch.
        th = torch.atan2(dx[bi, ii, ji], dz[bi, ii, ji])
        rel = GEO.wrap(th + math.pi - brj[bi, ji])
        reach = (d[bi, ii, ji] - GEO.half_extent(front[bi, ji], depth[bi, ji], rel)).clamp_min(1.)
        x0, z0 = xi_m[bi, ii], zi_m[bi, ii]
        tx = x0 + th.sin()*reach
        tz = z0 + th.cos()*reach
        offset = x0.new_tensor(rays)[:, None] * front_q[bi, ii]
        half = depth_q[bi, ii]*.5
        ox = x0 + fxi[bi, ii]*half + rxi[bi, ii]*offset
        oz = z0 + fzi[bi, ii]*half + rzi[bi, ii]*offset
        length = ((tx-ox)**2 + (tz-oz)**2).sqrt().clamp_min(1.)
        return bi, ii, ji, tx, tz, ox, oz, length

    def trajectory(samples, trees=False):
        # One endpoint lookup for all rays plus the common target.
        def height(px, pz):
            return _terrain_height_for_queries(raw, g_map, bi, px, pz, nav_list)
        h = height(torch.cat((tx[None], ox)).T, torch.cat((tz[None], oz)).T).T
        h0 = h[1:] + hm
        dh = h[0] + ha[bi, 0, ji] - h0
        tan = MIS._arc_tan(muzzle_v[bi, ii].expand_as(L), L, dh)
        a = ((tan*L - dh)/(L*L)).clamp_min(0.)
        ks = torch.arange(samples, device=dev, dtype=torch.float32)
        ks = (ks+.5)/samples if trees else (ks+1)/(samples+1)
        xp = L[..., None]*ks
        frac = ks if trees else xp/L[..., None]
        px = ox[..., None] + (tx-ox)[..., None]*frac
        pz = oz[..., None] + (tz-oz)[..., None]*frac
        y = h0[..., None] + tan[..., None]*xp - a[..., None]*xp*xp
        if not trees:
            ground = height(px.transpose(0, 1).flatten(1), pz.transpose(0, 1).flatten(1))
            hit = (ground.view(len(bi), len(rays), samples).transpose(0, 1) > y) & (xp < L[..., None]-.1)
            return (~hit.any(-1)).float().mean(0)
        step = (L/samples)[..., None]
        sl = tan[..., None] - 2.*a[..., None]*xp
        flown = torch.cumsum(step*torch.sqrt(1.+sl*sl), -1)
        vg = 0. if veg_m is None else veg_m[bi, q_slot[bi, ii]].float()[:, None]
        # Share the ray dimension while preserving ground._at_many map transforms.
        g_k = {k: v[bi] for k, v in g_map.items()}
        px_f = px.transpose(0, 1).flatten(1)
        pz_f = pz.transpose(0, 1).flatten(1)
        top_v, base_v, lam_v = GRD._at_many(g_k, ("top", "base", "lam"), px_f, pz_f)
        def _unpack(values):
            return values.reshape(len(bi), len(rays), samples).transpose(0, 1)
        live = (flown > vg) & (y <= _unpack(top_v)) & (y >= _unpack(base_v) - 0.5)
        keep = torch.exp(-(_unpack(lam_v) * step * live.float()).sum(-1))
        return sum(keep.unbind(0)) / len(rays)

    if nz.shape[0]:
        bi, ii, ji, tx, tz, ox, oz, L = bundle(nz)
        if has_g_terr or has_nav_h:
            terrain_clear_frac[bi, ii, ji] = trajectory(M_samp)
        qi_slot = q_slot[bi, ii]
        sq_p = side_q[bi, ii]
        ally_p = (side_l[bi] == sq_p[:, None]) & standing[bi] & mask[bi]
        k_idx = torch.arange(N, device=dev)[None, :]
        ally_p = ally_p & (k_idx != qi_slot[:, None]) & (k_idx != ji[:, None])
        gh_f_top = ghj_m[bi] + 2.2
        hw_k = (front[bi] * 0.5)
        hd_k = (depth[bi].clamp(min=2.0) * 0.5)
        v2_2 = (2.0 * muzzle_v[bi, ii] * muzzle_v[bi, ii])[:, None]
        h_i_r = (ghi_m[bi, ii] + hm)[:, None]
        h_j_r = (ghj_m[bi, ji] + ha[bi, 0, ji])[:, None]
        xj_b, zj_b = xj_m[bi], zj_m[bi]

        length = L[..., None]
        fx = xj_b - ox[..., None]
        fz = zj_b - oz[..., None]
        ux_r = ((tx-ox)/L)[..., None]
        uz_r = ((tz-oz)/L)[..., None]
        along = fx*ux_r + fz*uz_r
        across = (fx*(-uz_r) + fz*ux_r).abs()
        corridor = (ally_p & (along > SG.LINE_MARGIN_M)
                    & (along < length-SG.LINE_MARGIN_M) & (across < hw_k))
        # Only test both ends of allies actually intersecting a ray.
        ray, pair, ally = corridor.nonzero(as_tuple=True)
        if ray.numel():
            a = along[ray, pair, ally]
            half = hd_k[pair, ally]
            limit = L[ray, pair]
            ax = torch.stack((a-half, a+half)).clamp_min(0.).minimum(limit)
            h = h_i_r[pair, 0]
            line = h + (ax/limit)*(h_j_r[pair, 0]-h)
            arc = line + 9.81*ax*(limit-ax).clamp_min(0.)/v2_2[pair, 0]
            blocked = (arc <= gh_f_top[pair, ally]).any(0)
            clear = torch.ones_like(L)
            clear[ray[blocked], pair[blocked]] = 0.
            friendly_clear_frac[bi, ii, ji] = clear.mean(0)

    # 14. blast_unsafe (1.0 when blast-allies shooter would catch a standing non-expendable ally)
    is_blast = has_miss & stand_q & blast_allies & (blast_r_m > 0.0)
    blast_unsafe = torch.zeros_like(d)
    has_b = (is_blast & opp_pair.any(dim=-1)).any(dim=1)
    if bool(has_b.any()):
        ally_val = standing & mask & ~exp_mask
        gap_s = GEO.rect_gap(xj_m[has_b], zj_m[has_b], b[has_b], front[has_b], depth[has_b])
        ally_s = ally_val[has_b]
        side_l_s = side_l[has_b]
        side_q_s = side_q[has_b]
        is_blast_s = is_blast[has_b]
        inf_s = torch.full_like(gap_s, 1e6)
        ally_gap_s = torch.full((gap_s.shape[0], Q, N), 1e6, dtype=gap_s.dtype, device=dev)
        for sv in torch.unique(side_q_s[is_blast_s]).tolist():
            sa_f = (side_l_s == sv) & ally_s
            min_g = torch.where(sa_f[:, :, None], gap_s, inf_s).amin(dim=1)
            mq = is_blast_s & (side_q_s == sv)
            ally_gap_s = torch.where(mq[:, :, None], min_g[:, None, :], ally_gap_s)
        blast_unsafe[has_b] = (
            is_blast_s[:, :, None] & opp_pair[has_b]
            & (ally_gap_s <= (blast_r_m[has_b, :, None] + SG.BLAST_FF_MARGIN_M))
        ).float()

    if candidate_fast:
        edge = torch.stack((range_margin, min_range_margin, arc_margin,
                            terrain_clear_frac, friendly_clear_frac, blast_unsafe), dim=-1)
        return _masked_edges(edge, pair_mask), mask

    # 15. forest_path_frac (8 samples via strictly normalized classes_of == 1 / GROUND_CLASS['forest'] == 1)
    forest_path_frac = torch.zeros_like(d)
    has_g_layer = GRD.on(g_map) and bool((g_map["terr"][:, 0] >= 0).any())
    has_nav_g = nav_list is not None and any(nv is not None and hasattr(nv, "ground_class_torch") for nv in nav_list[:B])
    eval_f = pair_mask & ~self_ij
    if (has_g_layer or has_nav_g) and bool(eval_f.any()):
        ks = (torch.arange(forest_samples, device=dev, dtype=torch.float32) + 0.5) / float(forest_samples)
        px = xi_m[:, :, None, None] + (xj_m[:, None, :, None] - xi_m[:, :, None, None]) * ks[None, None, None, :]
        pz = zi_m[:, :, None, None] + (zj_m[:, None, :, None] - zi_m[:, :, None, None]) * ks[None, None, None, :]
        if has_g_layer and bool((g_map["terr"][:, 0] >= 0).all()):
            cls_p = GRD.classes(g_map, px.reshape(B, -1), pz.reshape(B, -1)).view(B, Q, N, forest_samples)
            forest_path_frac = (cls_p == 1).float().mean(dim=-1)
        else:
            for bi_i in range(B):
                if not bool(eval_f[bi_i].any()):
                    continue
                if has_g_layer and int(g_map["terr"][bi_i, 0].item()) >= 0:
                    gb = {k: v[bi_i:bi_i + 1] for k, v in g_map.items()}
                    cls_b = GRD.classes(gb, px[bi_i].reshape(1, -1), pz[bi_i].reshape(1, -1)).view(Q, N, forest_samples)
                    forest_path_frac[bi_i] = (cls_b == 1).float().mean(dim=-1)
                elif nav_list is not None and bi_i < len(nav_list) and nav_list[bi_i] is not None and hasattr(nav_list[bi_i], "ground_class_torch"):
                    gc_b = nav_list[bi_i].ground_class_torch(px[bi_i], pz[bi_i])
                    forest_path_frac[bi_i] = (gc_b == 1).float().mean(dim=-1)
        forest_path_frac = torch.where(self_ij, torch.zeros_like(forest_path_frac), forest_path_frac)

    # 16 & 17. trunk_keep and has_trees (from trees.npz registry, strictly gated by has_trees)
    has_trees_b = torch.zeros((B,), dtype=torch.bool, device=dev)
    if has_g_layer:
        g_out, _, _ = GRD._device(dev)
        mid = g_map["terr"][:, 0].clamp(min=0)
        has_trees_b = g_out["has_trees"][mid] & (g_map["terr"][:, 0] >= 0)
    has_trees = has_trees_b[:, None, None].expand(B, Q, N).float()
    trunk_keep = torch.zeros_like(d)
    eval_tr = has_trees_b[:, None, None] & opp_pair & has_miss[:, :, None]
    if bool(eval_tr.any()):
        bi, ii, ji, tx, tz, ox, oz, L = bundle(eval_tr.nonzero())
        trunk_keep[bi, ii, ji] = trajectory(int(P.sim["terrain"]["trees"]["samples"]), trees=True)

    edge = torch.stack(
        [
            dist_log,
            rect_gap_norm,
            range_margin,
            cos_i_to_j,
            sin_i_to_j,
            cos_j_to_i,
            sin_j_to_i,
            closing,
            dh_ij,
            same_side,
            min_range_margin,
            arc_margin,
            terrain_clear_frac,
            friendly_clear_frac,
            blast_unsafe,
            forest_path_frac,
            trunk_keep,
            has_trees,
        ],
        dim=-1,
    )
    return _masked_edges(edge, pair_mask), mask


def _masked_edges(edge: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
    return torch.where(
        pair_mask[..., None],
        torch.nan_to_num(edge, nan=0.0, posinf=0.0, neginf=0.0),
        torch.zeros((), dtype=edge.dtype, device=edge.device),
    )


def observable_fire_geometry(
    raw: torch.Tensor,
    card75: torch.Tensor,
    side: torch.Tensor,
    *,
    unit_h: Optional[torch.Tensor] = None,
    veg_m: Optional[torch.Tensor] = None,
    candidates: Optional[Dict[str, torch.Tensor]] = None,
    candidate_fast: bool = False,
    nav_list: Optional[Sequence[Any]] = None,
    rays: Tuple[float, ...] = (-0.5, 0.0, 0.5),
    forest_samples: int = 8,
    now: Optional[float] = None,
    cache: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 18 channels per pair. Fast candidates return channels (2, 10, 11, 12, 13, 14)."""
    I = TR.I
    B, N = raw.shape[:2]
    dev = raw.device
    own, _, mask = observable_masks(raw, side)
    if candidates is None:
        # Caller owns one immutable observation per tick. Keep strong references
        # (inference tensors have no version counter) and never cache a graph.
        reuse = cache is not None and now is not None and not torch.is_grad_enabled()
        if reuse:
            refs = (raw, card75, side, unit_h, veg_m, *(nav_list or ()))
            key = (now, tuple(rays), forest_samples,
                   tuple(t._version if torch.is_tensor(t) and not torch.is_inference(t) else None for t in refs))
            entry = cache.get("fire")
            if entry and entry[0] == key and all(a is b for a, b in zip(entry[1], refs)):
                return entry[2]
        q_slot = torch.arange(N, dtype=torch.long, device=dev)[None, :].expand(B, N)
        edge, m_out = _eval_fire_geom_pairs(
            raw, card75, side,
            raw[..., I["x"]].float(), raw[..., I["z"]].float(),
            raw[..., I["b"]].float(), raw[..., I["gh"]].float(),
            q_slot, mask,
            unit_h=unit_h, veg_m=veg_m, nav_list=nav_list,
            rays=rays, forest_samples=forest_samples, cand_mode=False,
        )
        if reuse:
            cache["fire"] = (key, refs, (edge, m_out))
        return edge, m_out

    g_slot = candidates["g_slot"]  # [B, G]
    cx, cz, cb = candidates["x"], candidates["z"], candidates["b"]  # [B, G, C]
    G, C = cx.shape[1], cx.shape[2]
    if "gh" in candidates and candidates["gh"] is not None:
        cgh = candidates["gh"]
    else:
        cgh = raw[..., I["gh"]].float().gather(1, g_slot.clamp(min=0))[..., None].expand(B, G, C)
    q_slot = g_slot[:, :, None].expand(B, G, C).reshape(B, G * C)
    q_ok = (q_slot >= 0) & own.gather(1, q_slot.clamp(min=0))
    edge_q, m_out = _eval_fire_geom_pairs(
        raw, card75, side,
        cx.reshape(B, G * C), cz.reshape(B, G * C),
        cb.reshape(B, G * C), cgh.reshape(B, G * C),
        q_slot, q_ok,
        unit_h=unit_h, veg_m=veg_m, nav_list=nav_list,
        rays=rays, forest_samples=forest_samples, cand_mode=True, candidate_fast=candidate_fast,
    )
    return edge_q.view(B, G, C, N, edge_q.shape[-1]), m_out


class HistoryRing1s:
    """1s ring buffer for `(da_5s, silent_aim, d_hp_5s, d_mp_5s, hist_valid)`.

    Guarantees:
      (a) Tracks per-battle real timestamps `t_sec` (`dt_s` gap check): any missing step or time jump (`> max_gap_s`)
          or non-advancing duplicate (`dt_s <= 0.25`) breaks the contiguous 5s window so `hist_valid = 0`!
      (b) Checks finite/missing guards on ALL THREE `(ammo, hp, mp)` BEFORE `NaN -> 0` so no false spikes occur.
      (c) `silent_aim` normalized by `reload_s.clamp(min=5.0)`.
      (d) Full `gather(idx)` and `clone()` parity for `HybridRollout`.
    """

    def __init__(
        self,
        B: int,
        N: int,
        max_steps: int = 25,
        max_gap_s: float = 1.5,
        device: str | torch.device = "cpu",
    ):
        self.B, self.N = int(B), int(N)
        self.max_steps = int(max_steps)
        self.max_gap_s = float(max_gap_s)
        self.device = device
        self.head = 0
        with torch.inference_mode(False):
            self._buf_a = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
            self._buf_hp = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
            self._buf_mp = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
            self._buf_fire = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.bool, device=device)
            self._buf_valid = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.bool, device=device)
            self._buf_step_ok = torch.zeros((self.max_steps, self.B), dtype=torch.bool, device=device)
            self._buf_t = torch.full((self.max_steps, self.B), float("nan"), dtype=torch.float64, device=device)
            self._arange_m = torch.arange(self.max_steps, dtype=torch.long, device=device)
            self.last_t = torch.full((self.B,), float("nan"), dtype=torch.float64, device=device)
            self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)

    def _chron(self, buf: torch.Tensor) -> torch.Tensor:
        if self.head == 0:
            return buf.clone()
        return torch.cat([buf[self.head:], buf[:self.head]], dim=0)

    @property
    def buf_a(self) -> torch.Tensor:
        return self._chron(self._buf_a)

    @property
    def buf_hp(self) -> torch.Tensor:
        return self._chron(self._buf_hp)

    @property
    def buf_mp(self) -> torch.Tensor:
        return self._chron(self._buf_mp)

    @property
    def buf_fire(self) -> torch.Tensor:
        return self._chron(self._buf_fire)

    @property
    def buf_valid(self) -> torch.Tensor:
        return self._chron(self._buf_valid)

    @property
    def buf_step_ok(self) -> torch.Tensor:
        return self._chron(self._buf_step_ok)

    @property
    def buf_t(self) -> torch.Tensor:
        return self._chron(self._buf_t)

    def clone(self) -> "HistoryRing1s":
        return self.gather(list(range(self.B)))

    def gather(self, idx_list: Sequence[int]) -> "HistoryRing1s":
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=self.device)
        dst = HistoryRing1s.__new__(HistoryRing1s)
        dst.B, dst.N = len(idx_list), self.N
        dst.max_steps, dst.max_gap_s, dst.device = self.max_steps, self.max_gap_s, self.device
        dst.head = self.head
        with torch.inference_mode(False):
            for attr in ("_buf_a", "_buf_hp", "_buf_mp", "_buf_fire", "_buf_valid", "_buf_step_ok", "_buf_t"):
                setattr(dst, attr, getattr(self, attr)[:, idx].clone())
            dst._arange_m = self._arange_m.clone() if torch.is_inference(self._arange_m) else self._arange_m
            dst.last_t = self.last_t[idx].clone()
            dst.steps = self.steps[idx].clone()
        return dst

    def push(
        self,
        ammo: torch.Tensor,
        hp: torch.Tensor,
        mp: torch.Tensor,
        fire: torch.Tensor,
        obs_ok: torch.Tensor,
        *,
        t_sec: Optional[float | torch.Tensor] = None,
        raw_missing_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Push one 1s observation snapshot. Check finiteness & missing BEFORE zeroing NaNs."""
        a_f = ammo.to(self.device).float()
        hp_f = hp.to(self.device).float()
        mp_f = mp.to(self.device).float()
        fire_b = fire.to(self.device).bool()
        obs_b = obs_ok.to(self.device).bool()

        # (b) NaN / missing guard BEFORE any NaN -> 0 on ALL THREE (ammo, hp, mp)!
        finite_ok = torch.isfinite(a_f) & torch.isfinite(hp_f) & torch.isfinite(mp_f)
        valid_now = obs_b & finite_ok
        if raw_missing_mask is not None:
            valid_now = valid_now & (~raw_missing_mask.to(self.device).bool())

        a_clean = torch.where(valid_now, a_f, torch.zeros_like(a_f))
        hp_clean = torch.where(valid_now, hp_f, torch.zeros_like(hp_f))
        mp_clean = torch.where(valid_now, mp_f, torch.zeros_like(mp_f))

        # (a) Real timestamp / dt_s gap check per battle
        if t_sec is None:
            t_b = torch.where(self.steps > 0, self.last_t + 1.0, torch.zeros_like(self.last_t))
        elif torch.is_tensor(t_sec):
            t_b = t_sec.to(self.device).to(torch.float64).reshape(-1)
            if t_b.numel() == 1 and self.B > 1:
                t_b = t_b.expand(self.B)
        else:
            t_b = torch.full((self.B,), float(t_sec), dtype=torch.float64, device=self.device)

        has_prev = self.steps > 0
        dt_b = t_b - self.last_t
        step_ok_now = (~has_prev) | (torch.isfinite(dt_b) & (dt_b > 0.25) & (dt_b <= self.max_gap_s))

        if torch.is_inference(self._buf_a):
            with torch.inference_mode(False):
                for attr in ("_buf_a", "_buf_hp", "_buf_mp", "_buf_fire", "_buf_valid", "_buf_step_ok", "_buf_t"):
                    setattr(self, attr, getattr(self, attr).clone())
                if torch.is_inference(self._arange_m):
                    self._arange_m = self._arange_m.clone()
                if torch.is_inference(self.last_t):
                    self.last_t = self.last_t.clone()
                if torch.is_inference(self.steps):
                    self.steps = self.steps.clone()
        self.head = (self.head - 1) % self.max_steps
        h = self.head
        self._buf_a[h].copy_(a_clean)
        self._buf_hp[h].copy_(hp_clean)
        self._buf_mp[h].copy_(mp_clean)
        self._buf_fire[h].copy_(fire_b)
        self._buf_valid[h].copy_(valid_now)
        self._buf_step_ok[h].copy_(step_ok_now)
        self._buf_t[h].copy_(t_b)
        self.last_t = t_b
        self.steps = self.steps + 1

    def features(self, reload_s: torch.Tensor, has_miss: torch.Tensor) -> torch.Tensor:
        """Return `[B, N, 5]`: `(da_5s, silent_aim, d_hp_5s, d_mp_5s, hist_valid)`."""
        if not bool((self.steps > 0).any()):
            return torch.zeros((self.B, self.N, 5), dtype=torch.float32, device=self.device)
        if self.max_steps <= 5:
            return torch.zeros((self.B, self.N, 5), dtype=torch.float32, device=self.device)

        # Compare t (logical 0) vs t - 5s (logical 5): require >= 6 valid 1s samples & unbroken transitions [0..4]
        M = self.max_steps
        h0 = self.head
        k5 = 5
        h5 = (h0 + k5) % M
        has_6 = self.steps >= 6
        span_s = self._buf_t[h0] - self._buf_t[h5]
        # Steps t_0..t_4 must each have valid transition from predecessor (logical [0..k5-1])
        if h0 + k5 <= M:
            step_ok_k5 = self._buf_step_ok[h0 : h0 + k5].all(dim=0)
        else:
            idx_k5 = (h0 + self._arange_m[:k5]) % M
            step_ok_k5 = self._buf_step_ok.index_select(0, idx_k5).all(dim=0)
        chain_ok = (
            has_6
            & step_ok_k5
            & torch.isfinite(span_s)
            & (span_s >= 4.0)
            & (span_s <= (5.0 + self.max_gap_s))
        )
        if h0 + k5 + 1 <= M:
            valid_k6 = self._buf_valid[h0 : h0 + k5 + 1].all(dim=0)
        else:
            idx_k6 = (h0 + self._arange_m[: k5 + 1]) % M
            valid_k6 = self._buf_valid.index_select(0, idx_k6).all(dim=0)
        win_valid = valid_k6 & chain_ok[:, None]

        a_now, a_prev = self._buf_a[h0], self._buf_a[h5]
        hp_now, hp_prev = self._buf_hp[h0], self._buf_hp[h5]
        mp_now, mp_prev = self._buf_mp[h0], self._buf_mp[h5]

        da_5s = torch.where(win_valid, (a_prev - a_now).clamp(min=0.0), torch.zeros_like(a_now))
        d_hp_5s = torch.where(win_valid, (hp_now - hp_prev).clamp(-1.0, 1.0), torch.zeros_like(hp_now))
        d_mp_5s = torch.where(win_valid, (mp_now - mp_prev).clamp(-1.0, 1.0), torch.zeros_like(mp_now))

        # silent_aim: contiguous 1s streak where buf_valid, fire=True, da==0, AND contiguous 1s transitions
        # Note step_ok[s] guards transition (t_{s+1} -> t_s), so step s in streak requires step_ok[s-1] (or s==0).
        if h0 == 0:
            buf_a_c = self._buf_a
            buf_fire_c = self._buf_fire
            buf_valid_c = self._buf_valid
            buf_step_ok_c = self._buf_step_ok
        else:
            order = (h0 + self._arange_m) % M
            buf_a_c = self._buf_a.index_select(0, order)
            buf_fire_c = self._buf_fire.index_select(0, order)
            buf_valid_c = self._buf_valid.index_select(0, order)
            buf_step_ok_c = self._buf_step_ok.index_select(0, order)
        step_trans = torch.ones((M, self.B), dtype=torch.bool, device=self.device)
        if M > 1:
            step_trans[1:] = buf_step_ok_c[:-1].cumprod(dim=0).bool()
        step_idx = self._arange_m[:, None]
        step_present = step_idx < self.steps[None, :]
        step_ok = (
            step_present[:, :, None]
            & step_trans[:, :, None]
            & buf_valid_c
            & buf_fire_c
            & ((buf_a_c - a_now[None]).abs() < 1e-4)
        )
        streak_s = step_ok.long().cumprod(dim=0).sum(dim=0).float()
        denom_s = reload_s.to(self.device).float().clamp(min=5.0)
        silent_aim = torch.where(
            has_miss.to(self.device).bool() & (a_now > 0) & self._buf_valid[h0],
            (streak_s / denom_s).clamp(0.0, 1.0),
            torch.zeros_like(a_now),
        )
        return torch.stack([da_5s, silent_aim, d_hp_5s, d_mp_5s, win_valid.float()], dim=-1)


def build_node_v2(
    raw: torch.Tensor,
    card75: torch.Tensor,
    side: torch.Tensor,
    *,
    ox: Optional[torch.Tensor] = None,
    oz: Optional[torch.Tensor] = None,
    hist5: Optional[torch.Tensor] = None,
    axes: Optional[FR.Axes] = None,
    bounds: Optional[float] = None,
    nav_list: Optional[Sequence[Any]] = None,
    include_threat: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Tuple[int, int]]]:
    """Build Stage 2 Node features (`[B, N, 155]` with threat or `152` without), strictly observable & NaN-safe."""
    I = TR.I
    own, en, mask = observable_masks(raw, side)
    if axes is None:
        axes = FR.Axes.of(
            torch.where(mask[..., None], torch.nan_to_num(raw.float(), nan=0.0, posinf=0.0, neginf=0.0), torch.zeros((), dtype=torch.float32, device=raw.device)),
            side, bounds,
        )

    B, N = raw.shape[:2]
    dev = raw.device
    c = tcfg()
    spd = float(c["speed_ms"])
    size = float(c["size_m"])
    place_m = float(FR.cfg()["place_m"])
    h_m = float(c["height_m"])
    h_cap = float(c["height_cap"])

    def _nf(k_name: str) -> torch.Tensor:
        return torch.where(mask, torch.nan_to_num(raw[..., I[k_name]].float(), nan=0.0, posinf=0.0, neginf=0.0), torch.zeros((), dtype=torch.float32, device=dev))

    # 1) Live (22) in field axes FR.Axes (strictly NaN-safe via torch.where)
    x_safe, z_safe = _nf("x"), _nf("z")
    s_pos, f_pos = axes.local(x_safe, z_safe)
    h0 = FR.ground_at(raw, axes.cx[:, None], axes.cz[:, None])
    dh = ((_nf("gh") - h0) / h_m).clamp(-h_cap, h_cap)
    hdg = axes.heading[:, None].float()
    rel = (_nf("b") - hdg) * TR.DEG
    hr = hdg * TR.DEG
    co, sn = torch.cos(hr), torch.sin(hr)
    vx, vz = _nf("vx"), _nf("vz")
    live = torch.stack(
        [
            s_pos / place_m,
            f_pos / place_m,
            torch.cos(rel),
            torch.sin(rel),
            (vx * co - vz * sn) / spd,
            (vx * sn + vz * co) / spd,
            _nf("front") / size,
            _nf("depth") / size,
            _nf("men"),
            _nf("hp"),
            _nf("mp"),
            _nf("ms") / 7.0,
            _nf("r"),
            _nf("s"),
            _nf("w"),
            _nf("m"),
            _nf("mv"),
            _nf("f"),
            _nf("fire"),
            _nf("fat") / 5.0,
            _nf("ammo"),
            dh,
        ],
        dim=-1,
    )

    # 2) Side (1): is_own
    is_own = own.float().unsqueeze(-1)

    # 3) Active Effects (28): 20 `on` + 8 `left`
    d = RW._on_device(dev)
    e0 = I["e_" + TR.EFFECTS[0][0]]
    clk = raw[..., e0:e0 + TR.E].float()
    on_full = (clk > 0) & (d["seen"] | own[..., None])
    dur = d["dur"]
    left_full = (
        torch.where(dur > 0, (1.0 - clk / dur.clamp(min=1e-6)).clamp(0.0, 1.0), torch.zeros_like(clk))
        * on_full.float()
        * own.float()[..., None]
    )
    eff28 = torch.cat([on_full[..., ACTIVE_EFF_ON_IDX].float(), left_full[..., ACTIVE_EFF_LEFT_IDX]], dim=-1)

    # 4) DeltaStats (15): stats_now - base_passport_norm
    a_has = raw[..., I["a_has"]].long() * mask.long()
    has = (a_has[..., None] & d["abits"]) != 0
    a_on = raw[..., I["a_on0"]:I["a_on0"] + TR.A].float() * mask.float().unsqueeze(-1)
    active = (a_on > 0) & has
    passive = (d["full"] <= 0) & has
    rx_m = raw[..., I["rx"]].float() * mask.float()
    c69 = card75[..., :PP.SIZE].float()
    if bool(on_full.any()) or bool((active | passive).any()) or bool((rx_m != 0).any()):
        now_stats = RW.stats_now(c69, on_full, active | passive, rx_m)
        base_stats = c69[..., d["cols"]]
        dstats = now_stats - base_stats
    else:
        dstats = torch.zeros((B, N, RW.C), dtype=torch.float32, device=dev)

    # 5) Ground under unit box (3): strictly classes_of == 1 (forest), 2 (shallow), 4 (slow)
    g_map = TR.ground_of(raw)
    ground3 = torch.zeros((B, N, 3), dtype=torch.float32, device=dev)
    has_g_terr = GRD.on(g_map) and bool((g_map["terr"][:, 0] >= 0).any())
    if has_g_terr:
        P = load_params()
        nf, nd = (int(v) for v in P.sim["terrain"]["ground"]["points"])
        u_box = {
            "x": x_safe,
            "z": z_safe,
            "b": _nf("b"),
            "terr": g_map["terr"],
            **{k: g_map[k] for k in TER.PLACE},
        }
        px, pz = GRD.points(u_box, _nf("front").clamp(min=1.0), _nf("depth").clamp(min=1.0), nf, nd)
        cls_u = GRD.classes(u_box, px, pz)
        ground3 = torch.stack(
            [(cls_u == 1).float().mean(-1), (cls_u == 2).float().mean(-1), (cls_u == 4).float().mean(-1)],
            dim=-1,
        )
    if nav_list is not None and not (GRD.on(g_map) and bool((g_map["terr"][:, 0] >= 0).all())):
        ux_w, uz_w = TER.to_map(g_map, raw[..., I["x"]].float(), raw[..., I["z"]].float())
        for bi_i in range(B):
            if has_g_terr and int(g_map["terr"][bi_i, 0].item()) >= 0:
                continue
            nv = nav_list[bi_i] if bi_i < len(nav_list) else None
            if nv is not None and hasattr(nv, "ground_class_torch"):
                gc = nv.ground_class_torch(ux_w[bi_i], uz_w[bi_i])
                ground3[bi_i, :, 0] = (gc == 1).float()
                ground3[bi_i, :, 1] = (gc == 2).float()
                ground3[bi_i, :, 2] = (gc == 4).float()

    # 6) Order (3, own only): NaN-safe via torch.where(order_valid, ..., 0.0), NEVER NaN * 0!
    if ox is not None and oz is not None:
        ox_f = ox.to(dev).float()
        oz_f = oz.to(dev).float()
        order_valid = own & torch.isfinite(ox_f) & torch.isfinite(oz_f)
        ox_s = torch.where(order_valid, ox_f, torch.zeros_like(ox_f))
        oz_s = torch.where(order_valid, oz_f, torch.zeros_like(oz_f))
        dx_o = ox_s - raw[..., I["x"]].float()
        dz_o = oz_s - raw[..., I["z"]].float()
        br = raw[..., I["b"]].float() * (math.pi / 180.0)
        fx, fz = torch.sin(br), torch.cos(br)
        rx, rz = fz, -fx
        ord_r = ((dx_o * rx + dz_o * rz) / 100.0).clamp(-4.0, 4.0)
        ord_f = ((dx_o * fx + dz_o * fz) / 100.0).clamp(-4.0, 4.0)
        zero_o = torch.zeros_like(ord_r)
        order3 = torch.stack(
            [
                torch.where(order_valid, ord_r, zero_o),
                torch.where(order_valid, ord_f, zero_o),
                order_valid.float(),
            ],
            dim=-1,
        )
    else:
        order3 = torch.zeros((B, N, 3), dtype=torch.float32, device=dev)

    # 7) History (5): NaN-safe & valid-gated BEFORE NaN -> 0
    if hist5 is None:
        hist5_t = torch.zeros((B, N, 5), dtype=torch.float32, device=dev)
    else:
        hf = hist5.to(dev).float()
        h_ok = mask & torch.isfinite(hf).all(dim=-1) & (hf[..., 4] > 0.5)
        hf_safe = torch.where(torch.isfinite(hf), hf, torch.zeros_like(hf))
        hist5_t = torch.where(h_ok[..., None], hf_safe, torch.zeros_like(hf_safe))

    blocks = [
        ("passport75", card75.float()),
        ("live22", live),
        ("side1", is_own),
        ("eff28", eff28),
        ("dstats15", dstats),
        ("ground3", ground3),
        ("order3", order3),
        ("hist5", hist5_t),
    ]

    # 8) Optional geometric threat (3, own only): lf, rf, bf from observable positions
    if include_threat:
        P = load_params()
        rad_t = float(P.sim["threat"]["range_m"])
        stand_en = en & ~(_nf("r") > 0.5) & ~(_nf("s") > 0.5)
        x, z, b = x_safe, z_safe, _nf("b")
        dx_t = x[:, None, :] - x[:, :, None]
        dz_t = z[:, None, :] - z[:, :, None]
        dist_t = torch.sqrt(dx_t * dx_t + dz_t * dz_t + 1e-9)
        rel_i = GEO.wrap(torch.atan2(dx_t, dz_t) - b[:, :, None] * (math.pi / 180.0)) * (180.0 / math.pi)
        thr = stand_en[:, None, :] & (dist_t <= rad_t)
        lf = (own & (thr & (rel_i < -60.0) & (rel_i > -120.0)).any(dim=2)).float()
        rf = (own & (thr & (rel_i > 60.0) & (rel_i < 120.0)).any(dim=2)).float()
        bf = (own & (thr & (rel_i.abs() >= 120.0)).any(dim=2)).float()
        blocks.append(("threat3", torch.stack([lf, rf, bf], dim=-1)))

    slices: Dict[str, Tuple[int, int]] = {}
    off = 0
    for name, t in blocks:
        d_blk = t.shape[-1]
        slices[name] = (off, off + d_blk)
        off += d_blk

    node = torch.cat([t for _, t in blocks], dim=-1)
    node = torch.where(
        mask[..., None],
        torch.nan_to_num(node, nan=0.0, posinf=0.0, neginf=0.0),
        torch.zeros((), dtype=node.dtype, device=dev),
    )
    return node, mask, slices


def build_v2_inputs(
    raw: torch.Tensor,
    card75: torch.Tensor,
    side: torch.Tensor,
    *,
    axes: Optional[FR.Axes] = None,
    bounds: Optional[float] = None,
    ox: Optional[torch.Tensor] = None,
    oz: Optional[torch.Tensor] = None,
    hist5: Optional[torch.Tensor] = None,
    unit_h: Optional[torch.Tensor] = None,
    veg_m: Optional[torch.Tensor] = None,
    nav_list: Optional[Sequence[Any]] = None,
    include_threat: bool = True,
) -> Dict[str, Any]:
    """Single entry point building Node (`155` or `152`), Edge (`18`), and `mask [B, N]`."""
    node, mask, slices = build_node_v2(
        raw, card75, side,
        ox=ox, oz=oz, hist5=hist5, axes=axes, bounds=bounds,
        nav_list=nav_list, include_threat=include_threat,
    )
    edge, _ = observable_fire_geometry(
        raw, card75, side, unit_h=unit_h, veg_m=veg_m, nav_list=nav_list,
    )
    return {"node": node, "edge": edge, "mask": mask, "slices": slices}
