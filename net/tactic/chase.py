"""TP-1 («Провожать опасного бегущего» / Chase-Off Dangerous Routing Enemies):
shared strategic-value (SV), map-edge distance (`edge_k`), chase row/pair features,
and the stateless observable-only TP-1 infantry teacher.

All mechanics & runtime hooks are gated behind `net/config/tactic.json` `orders.chase.on`
(default `False` -> 100.0% bit-exact legacy behavior).
"""
from __future__ import annotations

import contextlib
import copy
import math
import os

import torch

from net.tactic import cfg as tcfg
from net.tactic import raw as TR
from net.tactic import rows as RW

CHASE_ROW_DIM = 7       # [r*(1-s), s, log1p(sv)/log1p(5000), clamp(edge_k/100, 0, 4), near_en_prox, sh_threat_prox, local_sv_ratio]
CHASE_PAIR_DIM = 14     # [sv_ratio, speed_margin, chase_held_k, dist_gk, edge_k, near_en_prox_g, sh_threat_prox, local_sv_ratio_g, men_k, cost_k, is_lord_k, is_missile_k, is_exp_k, cheaper_margin_g]
LOG1P_5000 = math.log1p(5000.0)
CK_INF_TP1 = 13         # cause kind code for TP-1 chase-off (alongside stage4 CK_INF_PIN=1, TI1=11, TI2=12)

_CP_UNIT_CACHE: dict[str, tuple[float, float, float]] | None = None
_CP_TENSOR_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
_DEFAULT_MAP_HALF: float | None = None


def chase_cfg() -> dict:
    """Return `orders.chase` config dict from `net/config/tactic.json`."""
    return (tcfg().get("orders") or {}).get("chase") or {}


_CTX_DEPTH: int = 0


def chase_on(override: bool | None = None) -> bool:
    """True iff TP-1 chase-off mode is enabled (default False -> bit-exact legacy).
    Respects `BAI_CHASE_ON=1` env var when no explicit `chase_ctx` is active (for subprocesses like `reexam` & WH3)."""
    if override is not None:
        return bool(override)
    if _CTX_DEPTH == 0:
        env = os.environ.get("BAI_CHASE_ON")
        if env in ("1", "true", "TRUE", "on"):
            return True
        if env in ("0", "false", "FALSE", "off"):
            return False
    return bool(chase_cfg().get("on", False))


@contextlib.contextmanager
def chase_ctx(on: bool = True, **overrides):
    """Temporarily toggle `orders.chase.on` (and optional sub-keys) inside `net/config/tactic.json` cache."""
    global _CTX_DEPTH
    orders = tcfg()["orders"]
    had = "chase" in orders
    old = copy.deepcopy(orders.get("chase"))
    cur = copy.deepcopy(old) if isinstance(old, dict) else {}
    cur["on"] = bool(on)
    cur.update(overrides)
    orders["chase"] = cur
    _CTX_DEPTH += 1
    try:
        yield cur
    finally:
        _CTX_DEPTH -= 1
        if had:
            orders["chase"] = old
        else:
            orders.pop("chase", None)


def default_map_half() -> float:
    """Default flat-battle map half-width (`sim.params.load().map_half`)."""
    global _DEFAULT_MAP_HALF
    if _DEFAULT_MAP_HALF is None:
        from sim.params import load
        _DEFAULT_MAP_HALF = float(load().map_half)
    return _DEFAULT_MAP_HALF


def _ammo_cal(params=None) -> tuple[float, float]:
    if params is None:
        from sim.params import load
        params = load()
    cal = (params.sim.get("morale") or {}).get("collapse") or {}
    return float(cal.get("ammo_slope", 14.0)), float(cal.get("ammo_midpoint", 0.25))


def _cp_of_passport(u: dict, abilities: dict) -> tuple[float, float, float]:
    """Exact `(cp_fixed, cp_missile, cost)` matching `sim/params.py:337-339`."""
    cp = u.get("combat_potential") or {}
    cost = float(u.get("multiplayer_cost", 0.0))
    cp_fixed = float(cp.get("melee", cost)) + sum(
        float(sum((abilities.get(a) or {}).get("cp") or (0.0, 0.0))) for a in (u.get("abilities") or ())
    )
    cp_missile = float(cp.get("missile", 0.0))
    return cp_fixed, cp_missile, cost


def _load_cp_units(params=None) -> dict[str, tuple[float, float, float]]:
    global _CP_UNIT_CACHE
    use_default = params is None
    if use_default and _CP_UNIT_CACHE is not None:
        return _CP_UNIT_CACHE
    if use_default:
        from sim.params import load
        params = load()
    from net.cards import passport as PP
    abilities = params.abilities or {}
    # Include both sim/config/units.json and any extra passports in passport.load()
    all_u = PP.load()
    out: dict[str, tuple[float, float, float]] = {}
    for k, u in all_u.items():
        out[k] = _cp_of_passport(u, abilities)
    for k, u in (params.units or {}).items():
        if k not in out:
            out[k] = _cp_of_passport(u, abilities)
    if use_default:
        _CP_UNIT_CACHE = out
    return out


def cp_for_key(key: str, params=None) -> tuple[float, float, float]:
    """Unified `(cp_fixed, cp_missile, cost)` for unit `key`.
    Raises `KeyError` on unknown keys — NEVER silently substitutes 0."""
    tbl = _load_cp_units(params)
    if key not in tbl:
        raise KeyError(f"Unknown unit key {key!r}: cannot compute strategic_value without silently substituting 0")
    return tbl[key]


def strategic_value_from_keys(keys, hp: torch.Tensor, ammo_frac: torch.Tensor, params=None) -> torch.Tensor:
    """Compute exact `strategic_value` matching `sim/morale.py:223-229` from unit keys + hp + ammo_frac.
    Raises `KeyError` on any non-empty unknown unit key."""
    slope, mid = _ammo_cal(params)
    dev, dt = hp.device, hp.dtype
    cp_f = torch.zeros_like(hp)
    cp_m = torch.zeros_like(hp)
    if hp.dim() == 1:
        for i, k in enumerate(keys):
            if k:
                f_, m_, _ = cp_for_key(k, params)
                cp_f[i], cp_m[i] = f_, m_
    else:
        for b, row in enumerate(keys):
            for i, k in enumerate(row):
                if k:
                    f_, m_, _ = cp_for_key(k, params)
                    cp_f[b, i], cp_m[b, i] = f_, m_
    share = torch.sigmoid(slope * (ammo_frac.clamp(0.0, 1.0) - mid))
    return (cp_f + cp_m * share) * hp.clamp(0.0, 1.0)


def _cp_table(device: torch.device):
    """Cached passport-vector -> `(cp_fixed, cp_missile, cost)` lookup table on `device`.
    Verified collision-free across all units in `net/cards/passport.load()`."""
    key = str(device)
    if key not in _CP_TENSOR_CACHE:
        from net.cards import passport as PP
        from sim.params import load
        P = load()
        ps = PP.load()
        abilities = P.abilities or {}
        vecs, cpf, cpm, costs = [], [], [], []
        for k, u in sorted(ps.items()):
            vecs.append(PP.features(u))
            f_, m_, c_ = _cp_of_passport(u, abilities)
            cpf.append(f_)
            cpm.append(m_)
            costs.append(c_)
        slope, mid = _ammo_cal(P)
        _CP_TENSOR_CACHE[key] = (
            torch.tensor(vecs, dtype=torch.float32, device=device),
            torch.tensor(cpf, dtype=torch.float32, device=device),
            torch.tensor(cpm, dtype=torch.float32, device=device),
            torch.tensor(costs, dtype=torch.float32, device=device),
            slope,
            mid,
        )
    return _CP_TENSOR_CACHE[key]


@torch.no_grad()
def cp_from_card(card: torch.Tensor, strict: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve `(cp_fixed, cp_missile, cost)` identically in sim, bridge, and replay batches from passport
    vectors `card [..., 69]`.
    - Exact passport match (`max_abs_diff < 1e-3`): uses exact `(cp_fixed, cp_missile, cost)` from `sim/params.py`.
    - All-zero padding slot: returns `(0, 0, 0)`.
    - Non-zero unknown passport: raises `ValueError` if `strict=True`, else decodes `cost = expm1(p27 * log1p(5000))`
      (NEVER silently substitutes `0.0` for a real unit with cost > 0).
    Evaluates only non-zero slots in bounded chunks to avoid `[R, K, P, 69]` VRAM spikes."""
    vecs, cpf, cpm, costs, _, _ = _cp_table(card.device)
    p69 = card[..., :vecs.shape[-1]].to(torch.float32)
    nonzero = p69.abs().amax(-1) > 1e-6
    out_f = torch.zeros(card.shape[:-1], dtype=card.dtype, device=card.device)
    out_m = torch.zeros_like(out_f)
    out_c = torch.zeros_like(out_f)
    flat_nz = nonzero.reshape(-1)
    if not bool(flat_nz.any()):
        return out_f, out_m, out_c
    p_nz = p69.reshape(-1, p69.shape[-1])[flat_nz]
    n_nz = p_nz.shape[0]
    best_d = torch.empty((n_nz,), dtype=torch.float32, device=card.device)
    best_i = torch.empty((n_nz,), dtype=torch.long, device=card.device)
    chunk_sz = 2048
    for s_i in range(0, n_nz, chunk_sz):
        e_i = min(s_i + chunk_sz, n_nz)
        d_ch = (p_nz[s_i:e_i, None, :] - vecs).abs().amax(-1)
        bd, bi = d_ch.min(-1)
        best_d[s_i:e_i] = bd
        best_i[s_i:e_i] = bi
    hit = best_d < 1e-3
    unknown = ~hit
    nz_f = torch.zeros((n_nz,), dtype=card.dtype, device=card.device)
    nz_m = torch.zeros_like(nz_f)
    nz_c = torch.zeros_like(nz_f)
    if bool(unknown.any()):
        if strict:
            raise ValueError(
                f"Unknown unit passport vector encountered in cp_from_card (max_diff={float(best_d[unknown].min()):.4f})"
            )
        cost_fb = torch.expm1(p_nz[..., 27].clamp(min=0.0) * LOG1P_5000).clamp(min=0.0).to(card.dtype)
        nz_f = torch.where(unknown, cost_fb, nz_f)
        nz_c = torch.where(unknown, cost_fb, nz_c)
    if bool(hit.any()):
        nz_f = torch.where(hit, cpf[best_i].to(card.dtype), nz_f)
        nz_m = torch.where(hit, cpm[best_i].to(card.dtype), nz_m)
        nz_c = torch.where(hit, costs[best_i].to(card.dtype), nz_c)
    out_f.reshape(-1)[flat_nz] = nz_f
    out_m.reshape(-1)[flat_nz] = nz_m
    out_c.reshape(-1)[flat_nz] = nz_c
    return out_f, out_m, out_c


def strategic_value_from_raw(raw: torch.Tensor, card: torch.Tensor, strict: bool = False) -> torch.Tensor:
    """`[..., N]` exact `strategic_value` from tactic/unit raw tensor + passport `card [..., N, 69]`.
    Matches `sim/morale.py:223-229` identically in sim and bridge."""
    _, _, _, _, slope, mid = _cp_table(raw.device)
    cp_f, cp_m, _ = cp_from_card(card, strict=strict)
    hp = raw[..., TR.I["hp"]].clamp(0.0, 1.0)
    ammo = raw[..., TR.I["ammo"]].clamp(0.0, 1.0)
    share = torch.sigmoid(slope * (ammo - mid))
    return (cp_f + cp_m * share) * hp


def strategic_value_from_rows(rows: torch.Tensor, mask: torch.Tensor | None = None,
                              strict: bool = False) -> torch.Tensor:
    """`[..., K]` exact `strategic_value` from tactic input rows `[..., K, 185]`.
    Matches `sim/morale.py:223-229` identically across sim, bridge, live walk, and replay batches."""
    _, _, _, _, slope, mid = _cp_table(rows.device)
    cp_f, cp_m, _ = cp_from_card(rows[..., :69], strict=strict)
    hp = rows[..., RW.RI["hp"]].clamp(0.0, 1.0)
    ammo = rows[..., RW.RI["ammo"]].clamp(0.0, 1.0)
    share = torch.sigmoid(slope * (ammo - mid))
    sv = (cp_f + cp_m * share) * hp
    if mask is not None:
        sv = torch.where(mask, sv, torch.zeros_like(sv))
    return sv


def cost_from_rows(rows: torch.Tensor, mask: torch.Tensor | None = None, strict: bool = False) -> torch.Tensor:
    """`[..., K]` unit multiplayer cost from rows `[..., K, 185]` via the same unified passport table."""
    _, _, cost = cp_from_card(rows[..., :69], strict=strict)
    if mask is not None:
        cost = torch.where(mask, cost, torch.zeros_like(cost))
    return cost


# ------------------------------------------------------------------ map-edge distance (100% sim <-> bridge parity)

def _resolve_half(bounds, R: int, bi: torch.Tensor | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return `[R]` float map half-size for flat battles (handles None, scalar, [B], or [R] tensors)."""
    if bounds is None:
        return torch.full((R,), default_map_half(), dtype=dtype, device=device)
    if torch.is_tensor(bounds):
        bd = bounds.to(device=device, dtype=dtype)
        if bd.dim() == 0:
            bd = bd.expand(R)
        elif bd.numel() == 1:
            bd = bd.reshape(1).expand(R)
        elif bd.shape[0] == R:
            pass
        elif bi is not None and int(bi.max().item()) < bd.shape[0]:
            bd = bd[bi]
        else:
            bd = bd.reshape(-1)[:R]
        # Replace NaN (stored in NetBuffer when bounds was None) with default_map_half()
        return torch.where(torch.isfinite(bd), bd, torch.full_like(bd, default_map_half()))
    return torch.full((R,), float(bounds), dtype=dtype, device=device)


def edge_distance_xy(x: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None,
                     field: dict | None = None, bounds=None, bi: torch.Tensor | None = None) -> torch.Tensor:
    """`[R, K]` exact distance (m, clamped `>= 0`) from world `(x, z)` to nearest playable map edge.
    - Flat battle (`field is None` or `~field["on"]`): `min(half - |x|, half - |z|).clamp(min=0)`
    - Captured map (`field["on"]`): transforms `(x, z)` into the turned playable rectangle `{x, z, b, front, depth}`
      (from `inputs.field_of`), giving 100% translation/rotation-invariant parity between sim and bridge."""
    R = x.shape[0]
    half = _resolve_half(bounds, R, bi, x.device, x.dtype)[:, None]
    d_flat = torch.minimum(half - x.abs(), half - z.abs()).clamp(min=0.0)
    if field is not None and bool(field["on"].any()):
        th = field["b"].to(x.dtype)[:, None] * (math.pi / 180.0)
        dx = x - field["x"].to(x.dtype)[:, None]
        dz = z - field["z"].to(x.dtype)[:, None]
        c, s = torch.cos(th), torch.sin(th)
        s_loc = dx * c - dz * s
        f_loc = dx * s + dz * c
        d_field = torch.minimum(
            field["front"].to(x.dtype)[:, None] * 0.5 - s_loc.abs(),
            field["depth"].to(x.dtype)[:, None] * 0.5 - f_loc.abs(),
        ).clamp(min=0.0)
        d = torch.where(field["on"][:, None], d_field, d_flat)
    else:
        d = d_flat
    if mask is not None:
        d = torch.where(mask, d, torch.zeros_like(d))
    return d


def edge_distance_of_rows(raw: torch.Tensor, parcel, slot: torch.Tensor, mask: torch.Tensor,
                          bounds=None) -> torch.Tensor:
    """`[R, K]` exact map-edge distance of tactic rows from `(raw, parcel, slot, mask, bounds)`."""
    from net.tactic import inputs as TIN
    S = raw[parcel.bi]                                                    # [R, N, RAW]
    s0 = slot.clamp(min=0)
    x = S[..., TR.I["x"]].gather(1, s0)
    z = S[..., TR.I["z"]].gather(1, s0)
    field = TIN.field_of(raw, parcel)
    return edge_distance_xy(x, z, mask=mask, field=field, bounds=bounds, bi=parcel.bi)


def edge_distance_of_view(v) -> torch.Tensor:
    """`[R, K]` exact map-edge distance for a tactic `View` (uses `v.inp["edge_k"]` if present, else computes
    from `v.raw`, `v.parcel`, `v.fx.slot`, `v.fx.mask`, `v.bounds`)."""
    if isinstance(v.inp, dict) and "edge_k" in v.inp:
        return v.inp["edge_k"]
    fx = v.fx
    if v.raw is not None:
        if v.parcel is not None and v.raw.shape[0] != fx.R:
            return edge_distance_of_rows(v.raw, v.parcel, fx.slot, fx.mask, bounds=v.bounds)
        # Note: lower.Tacticians stores View.raw already sliced to S = raw[bi] of shape [r, N, RAW]!
        from net.tactic import parcel as PC
        R = fx.R
        s0 = fx.slot.clamp(min=0)
        x = v.raw[..., TR.I["x"]].gather(1, s0)
        z = v.raw[..., TR.I["z"]].gather(1, s0)
        p_bi = torch.arange(R, device=x.device)
        p_fake = PC.Parcel(p_bi, v.parcel.mine, v.parcel.target, v.parcel.cx, v.parcel.cz,
                           v.parcel.sin, v.parcel.cos, v.parcel.line, v.parcel.group) if v.parcel is not None else None
        from net.tactic import inputs as TIN
        field = TIN.field_of(v.raw, p_fake) if p_fake is not None else None
        bi_for_bd = v.parcel.bi if v.parcel is not None else None
        return edge_distance_xy(x, z, mask=fx.mask, field=field, bounds=v.bounds, bi=bi_for_bd)
    return torch.full((fx.R, fx.K), default_map_half(), dtype=fx.s.dtype, device=fx.s.device) * fx.mask.to(fx.s.dtype)


# ------------------------------------------------------------------ model chase bypass features (live == replay)

def router_mask(rows: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """`[..., K]` bool: unit row is currently routing and NOT shattered (`r & ~s`)."""
    RI = RW.RI
    rm = (rows[..., RI["r"]] > 0.5) & ~(rows[..., RI["s"]] > 0.5)
    if mask is not None:
        rm = rm & mask
    return rm


def _is_g0_group(rows: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """`[M]` bool: True iff the active `own_group` is melee infantry `G0` (NOT lord `G1`, NOT missile `G2`).
    Guarantees literal 0.0 TP-1 interference on `TL-1` (lord) and `TS-1..4` (shooters) even when enemies rout."""
    RI = RW.RI
    valid = mask if mask is not None else (rows[..., :69].abs().amax(-1) > 1e-6)
    own_grp = valid & (rows[..., RI["own_group"]] > 0.5)
    is_g0_u = own_grp & ~(rows[..., RI["p28"]] > 0.5) & ~(rows[..., RI["p36"]] > 0.5)
    return is_g0_u.any(dim=-1)


def _scene_geom_from_rows(rows: torch.Tensor, mask: torch.Tensor | None, sv: torch.Tensor):
    """Shared observable geometry from `rows` (`live == replay == sim == bridge`):
    returns `(dist_kk, near_en_prox, sh_threat_prox, local_sv_ratio, valid, own_grp, own_all, stand_own, stand_en)`."""
    RI = RW.RI
    r_b = rows[..., RI["r"]] > 0.5
    s_b = rows[..., RI["s"]] > 0.5
    valid = mask if mask is not None else (rows[..., :69].abs().amax(-1) > 1e-6)
    own_grp = valid & (rows[..., RI["own_group"]] > 0.5)
    own_all = valid & (own_grp | (rows[..., RI["own_other"]] > 0.5))
    en_all = valid & ((rows[..., RI["enemy_target"]] > 0.5) | (rows[..., RI["enemy_other"]] > 0.5))
    stand_own = own_all & ~r_b & ~s_b
    stand_en = en_all & ~r_b & ~s_b
    is_missile = rows[..., RI["p28"]] > 0.5
    own_sh = stand_own & is_missile
    own_mel = stand_own & ~is_missile

    rx = rows[..., RI["right"]] * 100.0
    rf = rows[..., RI["forward"]] * 100.0
    dist_kk = torch.hypot(rx[..., :, None] - rx[..., None, :], rf[..., :, None] - rf[..., None, :])  # [..., K, K]
    big = torch.full_like(dist_kk, 1e6)

    d_en_i = torch.where(stand_en[..., None, :], dist_kk, big).amin(-1)
    near_en_prox = torch.where(own_all, 1.0 - (d_en_i / 100.0).clamp(0.0, 1.0), torch.zeros_like(d_en_i))

    d_mel_e = torch.where(own_mel[..., :, None], dist_kk, big).amin(-2)
    screened = (d_mel_e[..., None, :] < dist_kk) | (d_mel_e[..., None, :] <= 25.0)
    unscr_se = own_sh[..., :, None] & stand_en[..., None, :] & ~screened
    d_unscr = torch.where(unscr_se, dist_kk, big).amin(dim=(-2, -1))
    sh_prox = (1.0 - (d_unscr / 100.0).clamp(0.0, 1.0))[..., None].expand_as(d_en_i)
    sh_threat_prox = torch.where(own_all, sh_prox, torch.zeros_like(d_en_i))

    in_150 = dist_kk <= 150.0
    own_sv_150 = (sv[..., None, :] * (in_150 & stand_own[..., None, :]).to(sv.dtype)).sum(-1)
    en_sv_150 = (sv[..., None, :] * (in_150 & stand_en[..., None, :]).to(sv.dtype)).sum(-1)
    ratio_150 = torch.where(
        en_sv_150 > 1.0,
        (own_sv_150 / en_sv_150.clamp(min=1.0)).clamp(0.0, 3.0) / 3.0,
        torch.ones_like(own_sv_150),
    )
    local_sv_ratio = torch.where(own_all, ratio_150, torch.zeros_like(ratio_150))
    return dist_kk, near_en_prox, sh_threat_prox, local_sv_ratio, valid, own_grp, own_all, stand_own, stand_en


def chase_row_feats(rows: torch.Tensor, mask: torch.Tensor | None = None,
                    edge_k: torch.Tensor | None = None, sv: torch.Tensor | None = None) -> torch.Tensor:
    """`[M, K, 7]` zero-init row bypass features (strictly gated to `G0` infantry scenes with `r & ~s`):
      0: `r * (1 - s)` (routing, not shattered)
      1: `s` (shattered)
      2: `log1p(sv) / log1p(5000)` (exact strategic value log-scaled)
      3: `clamp(edge_k / 100.0, 0, 4)` (distance to nearest map edge / 100 m)
      4: `near_en_prox` (`1 - clamp(min_dist(own_i, stand_en)/100, 0, 1)` on own rows, 0 on enemy rows)
      5: `sh_threat_prox` (`1 - clamp(min_unscreened_dist(own_sh, stand_en)/100, 0, 1)` on own rows, 0 on enemy rows)
      6: `local_sv_ratio` (`clamp(own_sv_150 / max(en_sv_150, 1), 0, 3) / 3` on own rows, 0 on enemy rows)
    """
    RI = RW.RI
    r_b = rows[..., RI["r"]] > 0.5
    s_b = rows[..., RI["s"]] > 0.5
    r = r_b.to(rows.dtype)
    s = s_b.to(rows.dtype)
    r_only = r * (1.0 - s)
    if sv is None:
        sv = strategic_value_from_rows(rows, mask=mask)
    sv_log = torch.log1p(sv.clamp(min=0.0)) / LOG1P_5000
    if edge_k is None:
        edge_n = torch.full_like(sv_log, min(default_map_half() / 100.0, 4.0))
    else:
        edge_n = (edge_k.to(rows.dtype) / 100.0).clamp(0.0, 4.0)

    _, near_en_prox, sh_threat_prox, local_sv_ratio, valid, _, _, _, _ = _scene_geom_from_rows(rows, mask, sv)
    out = torch.stack([r_only, s, sv_log, edge_n, near_en_prox, sh_threat_prox, local_sv_ratio], dim=-1)
    if mask is not None:
        out = out * mask[..., None].to(out.dtype)
    # Gate strictly to G0 infantry scenes with at least one routing non-shattered unit (`r & ~s`)!
    has_router = (r_b & ~s_b & valid).any(dim=-1)
    gate = (has_router & _is_g0_group(rows, mask=mask))[:, None, None].to(out.dtype)
    return out * gate


def chase_pair_feats(rows: torch.Tensor, g_row: torch.Tensor, pair: torch.Tensor,
                     mask: torch.Tensor | None = None, sv: torch.Tensor | None = None,
                     edge_k: torch.Tensor | None = None) -> torch.Tensor:
    """`[M, G, K, 14]` zero-init pair bypass features (identical in live walk AND replay batch; strictly gated
    to `G0` infantry groups and routing non-shattered target slots `k`):
      0: `sv_ratio = clamp(sv_g / sv_k, 0, 3) / 3.0`
      1: `speed_margin = clamp((run_g - 0.985 * run_k) / 5.0, -2, 2)`
      2: `chase_held_k = (pair[..., 5] >= 0.25)`
      3: `dist_gk = clamp(dist(g, k) / 100.0, 0, 2)`
      4: `edge_k_norm = clamp(edge_k / 100.0, 0, 4)`
      5: `near_en_prox_g` (own unit `g` proximity to nearest standing enemy)
      6: `sh_threat_prox` (unscreened standing-enemy proximity to any own shooter)
      7: `local_sv_ratio_g` (local standing SV ratio within 150 m of `g`)
      8: `men_k` (remaining men fraction of target `k`)
      9: `cost_k_norm = clamp(cost_k / 1500.0, 0, 2)`
     10: `is_lord_or_hero_k`
     11: `is_missile_k`
     12: `is_exp_k`
     13: `cheaper_margin_g = clamp(sv_g / max(min_elig_own_g0_sv, 1) - 1, 0, 3) / 3` (`0` iff `g` is cheapest eligible G0 escort)
    """
    RI = RW.RI
    M, K = rows.shape[0], rows.shape[1]
    G = g_row.shape[1]
    if sv is None:
        sv = strategic_value_from_rows(rows, mask=mask)                    # [M, K]
    cost = cost_from_rows(rows, mask=mask)                                 # [M, K]
    dist_kk, near_en_prox, sh_threat_prox, local_sv_ratio, _, own_grp, _, stand_own, _ = _scene_geom_from_rows(rows, mask, sv)

    sv_g = sv.gather(1, g_row)                                             # [M, G]
    sv_k = sv[:, None, :]                                                  # [M, 1, K]
    sv_ratio = torch.where(
        sv_k > 1e-3,
        (sv_g[:, :, None] / sv_k.clamp(min=1e-3)).clamp(0.0, 3.0) / 3.0,
        torch.zeros((M, G, K), dtype=rows.dtype, device=rows.device),
    )
    run = rows[..., RI["p5"]] * 10.0                                       # [M, K] m/s
    run_g = run.gather(1, g_row)                                           # [M, G]
    speed_margin = ((run_g[:, :, None] - 0.985 * run[:, None, :]) / 5.0).clamp(-2.0, 2.0)
    chase_held_k = (pair[..., 5] >= 0.25).to(rows.dtype)                   # [M, G, K]

    d_gk = dist_kk.gather(1, g_row[..., None].expand(-1, -1, K))           # [M, G, K]
    dist_gk_n = (d_gk / 100.0).clamp(0.0, 2.0)
    if edge_k is None:
        edge_n = torch.full((M, 1, K), min(default_map_half() / 100.0, 4.0), dtype=rows.dtype, device=rows.device).expand(M, G, K)
    else:
        edge_n = (edge_k.to(rows.dtype)[:, None, :] / 100.0).clamp(0.0, 4.0).expand(M, G, K)

    near_g = near_en_prox.gather(1, g_row)[:, :, None].expand(M, G, K)
    sh_g = sh_threat_prox.gather(1, g_row)[:, :, None].expand(M, G, K)
    loc_g = local_sv_ratio.gather(1, g_row)[:, :, None].expand(M, G, K)

    men_k = rows[..., RI["men"]][:, None, :].clamp(0.0, 1.0).expand(M, G, K)
    cost_k_n = (cost[:, None, :] / 1500.0).clamp(0.0, 2.0).expand(M, G, K)
    is_lh_k = ((rows[..., RI["p36"]] > 0.5) | (rows[..., RI["p37"]] > 0.5)).to(rows.dtype)[:, None, :].expand(M, G, K)
    is_mis_k = (rows[..., RI["p28"]] > 0.5).to(rows.dtype)[:, None, :].expand(M, G, K)
    is_exp_k = (rows[..., RI["p55"]] > 0.5).to(rows.dtype)[:, None, :].expand(M, G, K)

    # Cheaper-eligible-escort margin in G0 (strictly observable from rows: standing, not in melee, sv_o >= 0.45*sv_k, catchable)
    c = chase_cfg()
    min_sv_ratio = float(c.get("min_sv_ratio", 0.45))
    leash_m = float(c.get("leash_m", 95.0))
    catch_s = float(c.get("catch_s", 45.0))
    not_melee = ~(rows[..., RI["m"]] > 0.5)
    cand_o = own_grp & stand_own & not_melee & ~(rows[..., RI["p28"]] > 0.5)  # [M, K]
    # Eligible (o, k): cand_o & (sv_o >= min_sv_ratio * sv_k) & catchable & (near_en_prox_o < 0.40 -> d_en > 60m)
    d_catch_ok = dist_kk + catch_s * (0.985 * run[:, None, :] - run[:, :, None]).clamp(min=0.0)
    elig_ok = (
        cand_o[:, :, None]
        & (sv[:, :, None] >= min_sv_ratio * sv[:, None, :])
        & (d_catch_ok <= leash_m + 5.0)
        & (near_en_prox[:, :, None] <= 0.42)
    )  # [M, K_o, K_k]
    big_sv = torch.full((M, K, K), 1e9, dtype=rows.dtype, device=rows.device)
    min_elig_sv_k = torch.where(elig_ok, sv[:, :, None].expand(M, K, K), big_sv).amin(1)  # [M, K]
    has_elig = min_elig_sv_k < 1e8
    cheaper_margin_g = torch.where(
        has_elig[:, None, :],
        ((sv_g[:, :, None] / min_elig_sv_k[:, None, :].clamp(min=1.0)) - 1.0).clamp(0.0, 3.0) / 3.0,
        torch.zeros((M, G, K), dtype=rows.dtype, device=rows.device),
    )

    out = torch.stack([
        sv_ratio, speed_margin, chase_held_k, dist_gk_n, edge_n,
        near_g, sh_g, loc_g, men_k, cost_k_n, is_lh_k, is_mis_k, is_exp_k, cheaper_margin_g,
    ], dim=-1)
    if mask is not None:
        out = out * mask[:, None, :, None].to(out.dtype)
    ir_k = router_mask(rows, mask=mask)[:, None, :, None]
    g0_m = _is_g0_group(rows, mask=mask)[:, None, None, None]
    return out * (ir_k & g0_m).to(out.dtype)


# ------------------------------------------------------------------ TP-1 observable-only teacher & record adapter

def tp1_teacher(v, skill: torch.Tensor, tgt: torch.Tensor, side: torch.Tensor,
                k_out: torch.Tensor, cause: torch.Tensor, w=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Observable-only TP-1 chase-off layer applied AFTER `pick_walk_inf_s4` on remaining free G0 melee units.
    Never modifies any unit already assigned by T0-1 / TI-1 / TI-2 (or under `v.must`), guaranteeing 0.0%
    conflict with legacy standing causes.

    Returns updated `(skill, tgt, side, k_out, cause)`.
    """
    from net.tactic import heads as HD
    from net.tactic import orders as OR
    from net.unit import scripts as SC

    fx = v.fx
    if not fx.chase_on or not bool(fx.chase_ok.any()):
        return skill, tgt, side, k_out, cause

    c = chase_cfg()
    min_edge_m = float(c.get("min_edge_m", 80.0))
    leash_m = float(c.get("leash_m", 95.0))
    min_sv_ratio = float(c.get("min_sv_ratio", 0.45))
    min_cost = float(c.get("min_cost", 700.0))
    min_men = float(c.get("min_men", 0.15))
    min_missile_men = float(c.get("min_missile_men", 0.40))
    no_enemy_near_m = float(c.get("no_enemy_near_m", 60.0))
    shooter_threat_m = float(c.get("shooter_threat_m", 45.0))
    local_ratio_m = float(c.get("local_ratio_m", 150.0))
    catch_s = float(c.get("catch_s", 45.0))

    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device
    x = fx.rr["rows"]
    who = fx.rr["who"]
    RI = RW.RI

    if w is None:
        w = OR.Walk(fx, skill=skill.clone(), t_row=fx.row_of_slot(tgt), side=side.clone())

    sv = strategic_value_from_rows(x, mask=fx.mask)                       # [R, K]
    cost = cost_from_rows(x, mask=fx.mask)                                 # [R, K]
    edge_k = edge_distance_of_view(v)                                      # [R, K]
    men = x[..., RI["men"]]                                                # [R, K]
    is_lord = x[..., RI["p36"]] > 0.5
    is_hero = x[..., RI["p37"]] > 0.5
    is_missile = x[..., RI["p28"]] > 0.5
    is_exp = x[..., RI["p55"]] > 0.5
    is_high_val = is_lord | is_hero | (~is_exp & (cost >= min_cost)) | (is_missile & (men >= min_missile_men))
    men_ok = is_lord | is_hero | (men >= min_men)

    # Standing enemies & friendlies (strictly observable from rows!)
    stand_en = fx.enemy & ~fx.r & ~fx.shattered                            # [R, K]
    own_all = ((who == RW.OWN_GROUP) | (who == RW.OWN_OTHER)) & fx.mask
    stand_own = own_all & ~fx.r & ~fx.shattered                            # [R, K]
    own_sh = stand_own & is_missile                                        # [R, K]
    own_mel = stand_own & ~is_missile                                      # [R, K]

    # Tick-level veto 1: unscreened standing enemy <= 45 m of own shooter
    # Screened iff a standing own melee unit is strictly closer to that enemy than the shooter (or <= 25 m of it).
    sh_veto = torch.zeros(R, dtype=torch.bool, device=dev)
    if bool((own_sh.any(1) & stand_en.any(1)).any()):
        d_se = fx.dist                                                     # [R, sh, en]
        near_se = own_sh[:, :, None] & stand_en[:, None, :] & (d_se <= shooter_threat_m)
        if bool(near_se.any()):
            d_me = torch.where(own_mel[:, :, None], fx.dist, torch.full_like(fx.dist, OR.INF)).amin(1)  # [R, en]
            screened = (d_me[:, None, :] < d_se) | (d_me[:, None, :] <= 25.0)
            sh_veto = (near_se & ~screened).any(dim=(1, 2))

    # Active chasers currently in force
    ch_in = v.order.get("chase")
    if ch_in is None:
        ch_in = torch.zeros((R, G), dtype=torch.bool, device=dev)
    active_chasers = (fx.able & ch_in & (v.order["skill"] == SC.ATTACK) & (v.order["tgt"] >= 0)).sum(1)  # [R]

    # Free G0 melee candidates not already assigned this tick (note: v.must on tick 0 is still head_free and eligible!)
    head_ch = HD.head_free_chase(fx)
    already_given = (k_out >= 0) | ((skill == SC.ATTACK) & (tgt >= 0))
    cand_g = head_ch & ~fx.g_m & fx.can_chase_g & ~already_given  # [R, G]

    # No standing enemy within 60 m of escort g
    d_g_sten = torch.where(stand_en[:, None, :], fx.g_dist, torch.full_like(fx.g_dist, OR.INF)).amin(2)  # [R, G]
    cand_g = cand_g & (d_g_sten > no_enemy_near_m)

    # Free G0 count for quota: max(1, min(2, free_g0 // 2)) when free_g0 >= 1 else 0
    free_g0 = (fx.able & ~fx.g_m & fx.can_chase_g & ~fx.striking & ~already_given).sum(1)  # [R]
    quota = torch.where(free_g0 >= 1, torch.clamp(free_g0 // 2, min=1, max=2), torch.zeros_like(free_g0))

    # Tick-level veto 2: local standing strength ratio < 1.0 within 150 m of group's able standing units
    # Compute mean (s, f) of able G0 units (center of group)
    g_s = fx.s.gather(1, fx.g_row)
    g_f = fx.f.gather(1, fx.g_row)
    g_cnt = fx.able.float().sum(1).clamp(min=1.0)
    cx = (g_s * fx.able.float()).sum(1) / g_cnt
    cz = (g_f * fx.able.float()).sum(1) / g_cnt
    d_cen = torch.sqrt((fx.s - cx[:, None]) ** 2 + (fx.f - cz[:, None]) ** 2)  # [R, K]
    in_loc = d_cen <= local_ratio_m
    own_sv_loc = torch.where(stand_own & in_loc, sv, torch.zeros_like(sv)).sum(1)
    en_sv_loc = torch.where(stand_en & in_loc, sv, torch.zeros_like(sv)).sum(1)
    ratio_veto = (en_sv_loc > 1e-3) & (own_sv_loc < en_sv_loc)

    tick_ok = ~sh_veto & ~ratio_veto & (active_chasers < quota)

    sv_g_all = sv.gather(1, fx.g_row)                                      # [R, G]
    run_g_all = fx.run.gather(1, fx.g_row)                                 # [R, G]

    # Qualifying router pool (before per-escort walk check)
    qual_k_base = fx.chase_ok & is_high_val & men_ok & (edge_k >= min_edge_m)  # [R, K]

    skill = skill.clone()
    tgt = tgt.clone()
    side = side.clone()
    k_out = k_out.clone()
    cause = cause.clone()

    for r in tick_ok.nonzero()[:, 0].tolist():
        rem_slots = int((quota[r] - active_chasers[r]).item())
        if rem_slots <= 0:
            continue
        k_cands = (qual_k_base[r] & (w.count[r] < 1.0)).nonzero()[:, 0].tolist()
        if not k_cands:
            continue
        # Prioritize highest-value router first (tie-break: lowest battle slot)
        k_cands.sort(key=lambda ki: (-float(sv[r, ki].item()), int(fx.slot[r, ki].item())))
        avail_g = cand_g[r].nonzero()[:, 0].tolist()
        if not avail_g:
            continue

        used_g = set()
        for ki in k_cands:
            if rem_slots <= 0:
                break
            if float(w.count[r, ki].item()) >= 1.0:
                continue
            sv_k = float(sv[r, ki].item())
            v_k = float(fx.run[r, ki].item())
            best = None  # (sv_g, d0, g)
            for g in avail_g:
                if g in used_g:
                    continue
                if not bool(w.open_chase(g)[r, ki].item()):
                    continue
                d0 = float(fx.g_dist[r, g, ki].item())
                if d0 > leash_m:
                    continue
                sv_g = float(sv_g_all[r, g].item())
                if sv_g < min_sv_ratio * sv_k:
                    continue
                v_g = float(run_g_all[r, g].item())
                if d0 + catch_s * max(0.0, 0.985 * v_k - v_g) > leash_m:
                    continue
                key_t = (sv_g, d0, g)
                if best is None or key_t < best:
                    best = key_t
            if best is None:
                continue
            _, _, g_pick = best
            used_g.add(g_pick)
            rem_slots -= 1
            on_r = torch.zeros((R,), dtype=torch.bool, device=dev)
            on_r[r] = True
            k_t = torch.zeros((R,), dtype=torch.long, device=dev)
            k_t[r] = ki
            w.give(g_pick, k_t, on_r)
            skill[r, g_pick] = SC.ATTACK
            tgt[r, g_pick] = fx.slot[r, ki]
            side[r, g_pick] = w.side[r, g_pick]
            k_out[r, g_pick] = ki
            cause[r, g_pick] = CK_INF_TP1

    return skill, tgt, side, k_out, cause


def pick_walk_inf_tp1(v, base=None):
    """Unified stateless grp 0 infantry teacher: T0-1 + TI-1 + TI-2 + TP-1 chase-off.
    When `orders.chase.on == False`, produces bit-for-bit identical output to `stage4.pick_walk_inf_s4`."""
    from net.tactic import orders as OR
    from net.tactic import pin as PN
    from net.tactic import stage4 as S4
    from net.tactic import exam_pin as EP

    if base is None:
        base = EP.build_under("TEACH")
    if not v.fx.chase_on:
        return S4.pick_walk_inf_s4(v, base=base)

    # Run standing Stage 4 walk first (without fill_default yet so TP-1 can assign idle units cleanly)
    out_s4, k_out, cause, elig0 = S4.pick_walk_inf_s4(v, base=base)
    fx = v.fx
    skill = out_s4["skill"].clone()
    tgt = out_s4["target"].clone()
    side = out_s4["side"].clone()
    w = OR.Walk(fx, skill=skill.clone(), t_row=fx.row_of_slot(tgt), side=side.clone())
    skill, tgt, side, k_out, cause = tp1_teacher(v, skill, tgt, side, k_out, cause, w=w)
    # Re-apply default fill only to remaining tgt < 0 units (already handled for non-TP1 units)
    skill = OR.fill_default(fx, skill, tgt, base.idle, base.back, command=v.command, side=side)
    out = PN._out(v, {k: out_s4[k] for k in ("frames", "fell", "kept", "must", "forced", "let_go")}, skill, tgt, side)
    return out, k_out, cause, elig0


class TEACH_TP1_INF:
    """Stateless grp 0 infantry teacher combining Stage 4 (T0-1 + TI-1 + TI-2) with TP-1 chase-off."""
    name = "TEACH_TP1_INF"
    needs_input = False

    def __init__(self):
        from net.tactic import exam_pin as EP
        from net.unit import scripts as SC
        self.base = EP.build_under("TEACH")
        self.allow = getattr(self.base, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))
        self.last_tags = None

    def __call__(self, v):
        from net.tactic import pin as PN
        out, k_out, cause, elig0 = pick_walk_inf_tp1(v, base=self.base)
        self.last_tags = {
            "cause": cause,
            "u": torch.full_like(out["target"], -1),
            "cell": PN.cell(v.fx, out["target"]),
            "k": k_out,
            "elig": elig0,
        }
        return out


def labels_inf_tp1(v, lab, teacher=None):
    """ShardBuffer label adapter for TP-1 + Stage 4 infantry:
    - Preserves `head_free_legacy` + `head_free_chase` (`heads.head_free(fx)`) so chase-only ticks get real loss weight!
    - Marks TP-1 cause AND chase-open ticks as non-trivial (`trivial = False`) so neither causes nor quiet twins
      are thinned out!
    - Ensures `dc_keys = False`, `dc_label = False`, `dropped = False` on TP-1 chase decisions so positive chase
      labels and quiet-twin KEEP labels both receive 100% full loss weight."""
    from net.tactic import heads as HD
    from net.tactic import stage4 as S4
    from net.unit import scripts as SC

    T = S4.labels_inf_s4(v, lab, teacher=teacher)
    fx = v.fx
    if not fx.chase_on:
        return T

    head_ch = HD.head_free_chase(fx)
    head_all = T["head_free"] | head_ch
    o = v.order
    att_all = head_all & (lab["skill"] == SC.ATTACK) & (lab["target"] >= 0) & (
        (lab["target"] != o["tgt"]) | (o["skill"] != SC.ATTACK)
    )
    k_all = fx.row_of_slot(torch.where(att_all, lab["target"], torch.full_like(lab["target"], -1)))

    tags = getattr(teacher, "last_tags", None) or {}
    ck = tags.get("cause")
    is_tp1 = (ck == CK_INF_TP1) if ck is not None else torch.zeros_like(head_all)
    chase_slot = head_ch | is_tp1

    T["head_free"] = head_all
    T["attack"] = T["attack"] | att_all
    T["k"] = torch.where(att_all, k_all, T["k"])
    T["trivial"] = T["trivial"] & ~chase_slot
    T["dc_label"] = torch.where(chase_slot, torch.zeros_like(T["dc_label"]), T["dc_label"])
    T["dc_thr"] = torch.where(chase_slot, torch.zeros_like(T["dc_thr"]), T["dc_thr"])
    T["dc_band"] = torch.where(chase_slot, torch.zeros_like(T["dc_band"]), T["dc_band"])
    T["dropped"] = torch.where(chase_slot, torch.zeros_like(T["dropped"]), T["dropped"])
    T["dc_keys"] = torch.where(is_tp1[..., None], torch.zeros_like(T["dc_keys"]), T["dc_keys"])
    # Also ensure routing chase candidates are NEVER marked don't-care on chase-open slots (quiet twins must train KEEP!)
    T["dc_keys"] = T["dc_keys"] & ~(chase_slot[..., None] & fx.chase_ok[:, None, :])
    return T


def make_record_inf_tp1(player, hook=None):
    from net.tactic import tags as TGS

    class TP1Record(TGS.Record):
        def __init__(self):
            super().__init__(player, TEACH_TP1_INF(), hook=hook)

        def __call__(self, v):
            out = self.main(v)
            lab = out if self.main is self.lab else self.lab(v)
            T = labels_inf_tp1(v, lab, self.lab)
            if self.hook is not None:
                v.driver_out = out
                self.hook(v, lab, T)
            return out

        @property
        def last(self):
            return getattr(self.main, "last", None)

    return TP1Record()
