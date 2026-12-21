"""One observable deployment policy for simulation and WH3."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from net.common.intent import EFFECTS, PACES, MissionContext
from net.common.vision_v2 import build_passport_ext
from net.operative.army import roles
from net.operative.nav import NavMap
from net.strategist.features import canonical_roster_order
from net.strategist.realizer import BOX_GAP_M, GroupSpec, ParametricPlan, realize_plan
from net.tactic import cfg as tactic_cfg
from sim import geometry, scenario
from sim.params import load

MODES, GROUPS, ROLES = 3, 6, 5
# Six Gaussian coordinates per group, all other decisions are categorical.
GEOM = 6

V6_D_MODEL = 96
V6_N_HEADS = 4
V6_HARD_CAP = 40
V6_CAPACITY = 10


def sizes_for(n_groups: int = GROUPS):
    return (GEOM, ROLES, len(EFFECTS), len(PACES), int(n_groups) + 1)


SIZES = sizes_for(GROUPS)
SIGMA = .25


def max_groups_for(n_own: int, *, min_groups: int = 1, hard_cap: int = V6_HARD_CAP,
                   capacity: int = V6_CAPACITY) -> int:
    """Dynamic group ceiling without a soft cap. Guarantees max_groups * capacity >= n_own."""
    if n_own <= 0:
        return 0
    min_needed = (n_own + capacity - 1) // capacity
    target = max(min_groups, min(n_own // 2, hard_cap))
    return min(n_own, max(min_needed, target))


@lru_cache(maxsize=64)
def _grid(nav, zone, bounds):
    x0, x1, z0, z1 = bounds
    dx, dz = (x1-x0)/24, (z1-z0)/24
    t = np.arange(24)+.5
    x, z = np.meshgrid(x0+t*dx, z0+t*dz)
    h = nav.heights_at(x, z)
    gz, gx = np.gradient(h, dz, dx)
    blocked = nav.blocked_mask(x, z, 0)
    forest = nav.ground_class_torch(torch.from_numpy(x), torch.from_numpy(z)).numpy() == 1
    cx, cz, bearing, front, depth = zone
    a = math.radians(bearing)
    c, s = math.cos(a), math.sin(a)
    lat = (x-cx)*c - (z-cz)*s
    fwd = (x-cx)*s + (z-cz)*c
    inside = (abs(lat) <= front/2) & (abs(fwd) <= depth/2)
    # Approximate horizon features only. Exact direct rays belong to realize_plan.
    ahead = nav.heights_at(x+dx*s, z+dz*c)
    far = nav.heights_at(x+2*dx*s, z+2*dz*c)
    layers = (h/100, gx, gz, np.hypot(gx, gz), ~blocked, nav.blocked_mask(x, z, min(dx, dz)/2),
              forest, inside, lat/front, fwd/depth, (far-h)/50, (ahead-.5*(far+h))/10)
    return torch.from_numpy(np.stack(layers).astype(np.float32))


def map_features(nav, zone, context):
    return _grid(nav, tuple(float(zone[k]) for k in ("x", "z", "b", "front", "depth")),
                 context.map_bounds)


def mission(task, attacker, nav, limit=600.0):
    return MissionContext(task, "attacker" if attacker == 1 else "defender", 0., limit, nav.bounds(0))


def observation(own, visible, zone, nav: NavMap, context: MissionContext):
    """Encode the prefiltered roster from features.visible_enemies."""
    units = list(own) + list(visible)
    card = build_passport_ext([u.key for u in units])["card75"]
    geom = torch.tensor([[u.start[0]/512, u.start[1]/512, (u.width or 0.)/100, float(i < len(own))]
                         for i, u in enumerate(units)])
    side = geom[:, -1].bool()
    meta = torch.tensor([float(context.mission_type == "destroy"), float(context.mission_type == "hold"),
                         float(context.side_role == "attacker"), context.time_sec/900,
                         (context.time_limit_sec or 0.)/900, *(v/512 for v in context.map_bounds),
                         sum(context.score_state)], dtype=torch.float32)
    return torch.cat((card, geom), -1), side, ~side, map_features(nav, zone, context), meta


def batch_inputs(rows, device):
    return tuple((nn.utils.rnn.pad_sequence(col, batch_first=True) if i < 3 else torch.stack(col)).to(device)
                 for i, col in enumerate(zip(*rows)))


class GenericStrategistNet(nn.Module):
    arch_version = "v3"

    def __init__(self, n_groups: int = GROUPS):
        super().__init__()
        self.n_groups = int(n_groups)
        self.sizes = sizes_for(self.n_groups)
        self.army = nn.Sequential(nn.Linear(79, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cnn = nn.Sequential(nn.Conv2d(12, 24, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(), nn.Flatten())
        self.shared = nn.Sequential(nn.Linear(384+288+10, 192), nn.LayerNorm(192), nn.SiLU())
        self.modes = nn.Linear(192, MODES)
        self.heads = nn.ModuleDict({name: nn.Linear(192, MODES*self.n_groups*n)
                                    for name, n in zip(("geom", "assign", "effect", "pace", "sync"), self.sizes)})
        with torch.no_grad():
            self.heads["effect"].bias.view(-1, len(EFFECTS))[:, -1] = -2.
            self.heads["sync"].bias.view(-1, self.n_groups+1)[:, 0] = 1.

    def forward(self, units, own, visible_enemy, grid, mission_features):
        h = self.army(units.masked_fill(~(own | visible_enemy).unsqueeze(-1), 0.))

        def pool(mask):
            # Canonical reduction order gives bitwise permutation invariance.
            values = h.masked_fill(~mask.unsqueeze(-1), 0.).sort(1).values
            total = values.sum(1)
            maximum = h.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
            return (total/mask.sum(1, keepdim=True).clamp_min(1),
                    maximum.masked_fill(~mask.any(1, keepdim=True), 0.), total)

        x = self.shared(torch.cat((*pool(own), *pool(visible_enemy), self.cnn(grid), mission_features), 1))
        return self.modes(x), torch.cat([head(x).view(-1, MODES, self.n_groups, n)
                                         for head, n in zip(self.heads.values(), self.sizes)], -1)

    def evaluate_traces(self, inputs, parent, modes, traces):
        del parent, modes, traces
        return self(*inputs)

    @torch.no_grad()
    def propose(self, own, visible, zone, nav, context, params=None):
        args = batch_inputs([observation(own, visible, zone, nav, context)], next(self.parameters()).device)
        logits, means = self(*args)
        return realize_modes(logits[0], means[0], own, zone, nav, params)

    deploy = propose


def _sinusoidal_pe(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional encoding for variable group IDs."""
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device, dtype=torch.float32) / max(half, 1))
    angles = positions.to(torch.float32).unsqueeze(-1) * freq
    pe = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if dim % 2 == 1:
        pe = F.pad(pe, (0, 1))
    return pe


def _affine_zone_uv(units: torch.Tensor, grid: torch.Tensor, meta: torch.Tensor):
    """Recover zone-local (u, v) and zone front width (in metres) from grid channels 8:10 and meta map bounds."""
    x0, x1, z0, z1 = (meta[:, i].to(torch.float64) for i in (5, 6, 7, 8))
    dx_total = x1 - x0
    dz_total = z1 - z0
    span_x = dx_total * (23.0 / 24.0)
    span_z = dz_total * (23.0 / 24.0)
    gx0 = x0 + dx_total * (0.5 / 24.0)
    gz0 = z0 + dz_total * (0.5 / 24.0)
    g8 = grid[:, 8].to(torch.float64)
    g9 = grid[:, 9].to(torch.float64)
    valid_x = span_x.abs() > 1e-6
    valid_z = span_z.abs() > 1e-6
    safe_sx = torch.where(valid_x, span_x, torch.ones_like(span_x))
    safe_sz = torch.where(valid_z, span_z, torch.ones_like(span_z))
    au = torch.where(valid_x, (g8[:, 0, -1] - g8[:, 0, 0]) / safe_sx, torch.zeros_like(safe_sx))
    bu = torch.where(valid_z, (g8[:, -1, 0] - g8[:, 0, 0]) / safe_sz, torch.zeros_like(safe_sz))
    cu = g8[:, 0, 0] - au * gx0 - bu * gz0
    av = torch.where(valid_x, (g9[:, 0, -1] - g9[:, 0, 0]) / safe_sx, torch.zeros_like(safe_sx))
    bv = torch.where(valid_z, (g9[:, -1, 0] - g9[:, 0, 0]) / safe_sz, torch.zeros_like(safe_sz))
    cv = g9[:, 0, 0] - av * gx0 - bv * gz0
    has_affine = (au.abs() + bu.abs() + av.abs() + bv.abs()) > 1e-6
    ux = units[..., 75].to(torch.float64)
    uz = units[..., 76].to(torch.float64)
    lu = torch.where(has_affine[:, None], 0.5 + au[:, None] * ux + bu[:, None] * uz + cu[:, None], ux)
    lv = torch.where(has_affine[:, None], 0.5 + av[:, None] * ux + bv[:, None] * uz + cv[:, None], uz)
    norm_u = torch.hypot(au, bu)
    zone_front_m = torch.where(norm_u > 1e-6, 512.0 / norm_u.clamp_min(1e-6), torch.full_like(norm_u, 500.0))
    return lu, lv, zone_front_m.to(units.dtype)


def _canonical_own_perm(units: torch.Tensor, own: torch.Tensor, grid: torch.Tensor, meta: torch.Tensor):
    """Canonical ordering of valid own tokens using observable features only (no uid leak).

    Matches features.canonical_roster_order() using zone-local (u, v) recovered from grid channels 8:10.
    Returns (own_src_idx [B, M], own_mask [B, M], zone_front_m [B]).
    """
    B, N, _ = units.shape
    dev = units.device
    own_cnt = own.sum(dim=1)
    M = int(own_cnt.max().item()) if B > 0 else 0
    lu, lv, zone_front_m = _affine_zone_uv(units, grid, meta)
    if M == 0:
        return (torch.zeros((B, 0), dtype=torch.long, device=dev),
                torch.zeros((B, 0), dtype=torch.bool, device=dev),
                zone_front_m)

    # Compact valid own indices into [B, M] without any host sync other than M above.
    raw_idx = (~own).long().argsort(dim=1, stable=True)[:, :M]
    valid = torch.arange(M, device=dev)[None, :] < own_cnt[:, None]
    safe_idx = raw_idx.clamp(0, max(N - 1, 0))

    # Build rounded observable sort key: (card75_r4, width_r4, local_u_r3, local_v_r3).
    # Quantizing local (u, v) at 1e-3 eliminates FP32 grid-inversion / flip_sides boundary flips
    # while keeping ~0.4-1.9m resolution across 400-1900m zones.
    safe_units = units.masked_fill(~own.unsqueeze(-1), 0.)
    card = safe_units.gather(1, safe_idx.unsqueeze(-1).expand(-1, -1, units.shape[-1]))[..., :75]
    width = safe_units.gather(1, safe_idx.unsqueeze(-1).expand(-1, -1, units.shape[-1]))[..., 77:78]
    lu_m = lu.masked_fill(~own, 0.).gather(1, safe_idx).unsqueeze(-1)
    lv_m = lv.masked_fill(~own, 0.).gather(1, safe_idx).unsqueeze(-1)
    k_card = torch.round(torch.cat((card.to(torch.float64), width.to(torch.float64)), dim=-1) * 10000.0).to(torch.int64)
    k_uv = torch.round(torch.cat((lu_m, lv_m), dim=-1) * 1000.0).to(torch.int64)
    k_int = torch.cat((k_card, k_uv), dim=-1)

    # Pairwise lexicographic comparison in [B, M, M].
    idx_vec = torch.arange(M, device=dev)
    i_idx = idx_vec[None, :, None]
    j_idx = idx_vec[None, None, :]
    diff = k_int[:, :, None, :] != k_int[:, None, :, :]
    has_diff = diff.any(dim=-1)
    first_diff = diff.to(torch.int8).argmax(dim=-1)
    ki = k_int.unsqueeze(2).expand(-1, -1, M, -1).gather(-1, first_diff.unsqueeze(-1)).squeeze(-1)
    kj = k_int.unsqueeze(1).expand(-1, M, -1, -1).gather(-1, first_diff.unsqueeze(-1)).squeeze(-1)
    i_after_j = (has_diff & (ki > kj)) | (~has_diff & (i_idx > j_idx))
    rank = (i_after_j & valid[:, None, :]).sum(dim=-1)
    rank_full = torch.where(valid, rank, idx_vec[None, :])
    src_vals = torch.where(valid, raw_idx, torch.full_like(raw_idx, -1))
    own_src_idx = torch.full((B, M), -1, dtype=torch.long, device=dev).scatter(1, rank_full, src_vals)
    return own_src_idx, valid, zone_front_m


def canonical_own_order_from_obs(units: torch.Tensor, own: torch.Tensor,
                                 grid: torch.Tensor, meta: torch.Tensor):
    """Single source of truth for canonical own-unit ordering shared by teacher_v6 and encode().

    Accepts either unbatched (observation()) or batched tensors and returns
    (own_src_idx [B, M], own_mask [B, M], zone_front_m [B]).
    """
    if units.ndim == 2:
        units = units.unsqueeze(0)
        own = own.unsqueeze(0)
        grid = grid.unsqueeze(0)
        meta = meta.unsqueeze(0)
    return _canonical_own_perm(units, own, grid, meta)


class _PreLNBlock(nn.Module):
    """Pre-LN Self-Attention + optional Cross-Attention + FFN block, safe for all-masked rows."""

    def __init__(self, d_model: int, n_heads: int, *, cross_attn: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cross_attn_enabled = cross_attn
        if cross_attn:
            self.ln_cross = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, q: torch.Tensor, q_mask: torch.Tensor,
                kv: torch.Tensor | None = None, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        has_q = q_mask.any(dim=1)
        if q.shape[1] > 0 and bool(has_q.any()):
            kpm = ~q_mask
            if not bool(has_q.all()):
                kpm = kpm.clone()
                kpm[~has_q, 0] = False
            h = self.ln1(q)
            attn_out, _ = self.self_attn(h, h, h, key_padding_mask=kpm, need_weights=False)
            q = q + attn_out * q_mask.unsqueeze(-1)
        if self.cross_attn_enabled and kv is not None and kv.shape[1] > 0:
            if kv_mask is None:
                h = self.ln_cross(q)
                c_out, _ = self.cross_attn(h, kv, kv, need_weights=False)
                q = q + c_out * q_mask.unsqueeze(-1)
            else:
                has_kv = kv_mask.any(dim=1)
                if bool(has_kv.any()):
                    kpm_kv = ~kv_mask
                    if not bool(has_kv.all()):
                        kpm_kv = kpm_kv.clone()
                        kpm_kv[~has_kv, 0] = False
                    h = self.ln_cross(q)
                    c_out, _ = self.cross_attn(h, kv, kv, key_padding_mask=kpm_kv, need_weights=False)
                    q = q + c_out * (q_mask.unsqueeze(-1) & has_kv[:, None, None])
        q = q + self.ffn(self.ln2(q)) * q_mask.unsqueeze(-1)
        return q.masked_fill(~q_mask.unsqueeze(-1), 0.)


class _PreLNCrossOnlyBlock(nn.Module):
    """Pre-LN Cross-Attention (Own <- Enemy) with strict N_en == 0 safety."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, q: torch.Tensor, q_mask: torch.Tensor,
                kv: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        if kv.shape[1] > 0 and q.shape[1] > 0:
            has_kv = kv_mask.any(dim=1)
            if bool(has_kv.any()):
                kpm = ~kv_mask
                if not bool(has_kv.all()):
                    kpm = kpm.clone()
                    kpm[~has_kv, 0] = False
                hq = self.ln_q(q)
                out, _ = self.attn(hq, kv, kv, key_padding_mask=kpm, need_weights=False)
                q = q + out * (q_mask.unsqueeze(-1) & has_kv[:, None, None])
        q = q + self.ffn(self.ln_ff(q)) * q_mask.unsqueeze(-1)
        return q.masked_fill(~q_mask.unsqueeze(-1), 0.)


class GenericStrategistNetV6(nn.Module):
    """Autoregressive factorized pointer strategist with dynamic group count (no soft_cap, no G!)."""

    arch_version = "v6"

    def __init__(self, d_model: int = V6_D_MODEL, n_heads: int = V6_N_HEADS, n_modes: int = MODES,
                 hard_cap: int = V6_HARD_CAP, capacity: int = V6_CAPACITY):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_modes = int(n_modes)
        self.hard_cap = int(hard_cap)
        self.capacity = int(capacity)
        D = self.d_model

        # Encoder
        self.unit_mlp = nn.Sequential(
            nn.Linear(79, D), nn.SiLU(),
            nn.Linear(D, D), nn.LayerNorm(D),
        )
        self.own_self_layers = nn.ModuleList([_PreLNBlock(D, self.n_heads) for _ in range(2)])
        self.own_enemy_cross = _PreLNCrossOnlyBlock(D, self.n_heads)

        # Map CNN: 12->24 (12x12) -> 32 (6x6) -> D (6x6 = 36 tokens)
        self.map_cnn = nn.Sequential(
            nn.Conv2d(12, 24, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, D, 3, 1, 1), nn.SiLU(),
        )
        self.map_pos = nn.Linear(2, D)
        self.map_glob = nn.Sequential(nn.Linear(2 * D, 288), nn.SiLU())

        # Permutation-invariant context: own(mean+max+logcnt) + en(mean+max+logcnt) + map(288) + meta(10)
        ctx_in = 4 * D + 2 + 288 + 10
        self.shared = nn.Sequential(nn.Linear(ctx_in, 192), nn.LayerNorm(192), nn.SiLU())
        self.modes = nn.Linear(192, self.n_modes)
        self.mode_emb = nn.Embedding(self.n_modes, 192)
        self.z_mode_proj = nn.Linear(192, D)

        # Stage 1 decoder: factorized autoregressive pointer loop
        self.group_mlp = nn.Sequential(nn.Linear(2 * D + 4, D), nn.LayerNorm(D), nn.SiLU())
        self.q_assign = nn.Linear(2 * D, D)
        self.k_assign = nn.Linear(D, D)
        self.new_group_head = nn.Sequential(
            nn.Linear(4 * D + 2, D), nn.SiLU(),
            nn.Linear(D, 1),
        )

        # Stage 2 decoder: shared heads over created groups 0 .. G_act - 1
        # z_mode_d is concatenated directly so even 1-unit groups receive mode/mission/context.
        self.q_pool = nn.Linear(D, D)
        self.k_pool = nn.Linear(D, D)
        self.group_final_proj = nn.Sequential(nn.Linear(4 * D + 5, D), nn.LayerNorm(D), nn.SiLU())
        self.group_layers = nn.ModuleList([_PreLNBlock(D, self.n_heads, cross_attn=True) for _ in range(2)])

        self.head_geom = nn.Linear(D, GEOM)
        self.head_effect = nn.Linear(D, len(EFFECTS))
        self.head_pace = nn.Linear(D, len(PACES))
        self.q_sync = nn.Linear(D, D)
        self.k_sync = nn.Linear(D, D)
        self.k_sync_none = nn.Parameter(torch.zeros(D))
        self.b_sync_none = nn.Parameter(torch.tensor(1.0))

        with torch.no_grad():
            self.head_effect.bias[-1] = -2.0

    def config(self) -> dict:
        return dict(d_model=self.d_model, n_heads=self.n_heads, n_modes=self.n_modes,
                    hard_cap=self.hard_cap, capacity=self.capacity)

    def encode(self, units: torch.Tensor, own: torch.Tensor, visible_enemy: torch.Tensor,
               grid: torch.Tensor, mission_features: torch.Tensor,
               *, own_order: torch.Tensor | None = None) -> dict:
        valid = own | visible_enemy
        x = units.masked_fill(~valid.unsqueeze(-1), 0.)
        h_all = self.unit_mlp(x)

        # Canonicalize valid own tokens: prefer exact FP64 own_order from features.canonical_roster_order()
        # when supplied (deploy/propose/plan_batch/teacher/replay), falling back to FP32 grid recovery.
        if own_order is not None:
            own_src_idx = own_order.to(units.device, dtype=torch.long)
            own_mask = own_src_idx >= 0
            _, _, zone_front_m = _affine_zone_uv(units, grid, mission_features)
        else:
            own_src_idx, own_mask, zone_front_m = _canonical_own_perm(units, own, grid, mission_features)
        own_cnt = own.sum(dim=1)
        M = own_src_idx.shape[1]
        D = self.d_model
        safe_own_idx = own_src_idx.clamp_min(0)
        own_seq = h_all.gather(1, safe_own_idx.unsqueeze(-1).expand(-1, -1, D)) * own_mask.unsqueeze(-1)
        own_widths = x[..., 77].gather(1, safe_own_idx) * own_mask

        # Enemy tokens (all valid enemy rows).
        en_cnt = visible_enemy.sum(dim=1)
        E_max = int(en_cnt.max().item()) if units.shape[0] > 0 else 0
        if E_max > 0:
            en_raw_idx = (~visible_enemy).long().argsort(dim=1, stable=True)[:, :E_max]
            en_mask = torch.arange(E_max, device=units.device)[None, :] < en_cnt[:, None]
            en_seq = h_all.gather(1, en_raw_idx.unsqueeze(-1).expand(-1, -1, D)) * en_mask.unsqueeze(-1)
        else:
            en_mask = torch.zeros((units.shape[0], 0), dtype=torch.bool, device=units.device)
            en_seq = torch.zeros((units.shape[0], 0, D), dtype=h_all.dtype, device=units.device)

        # Own self-attention (2 Pre-LN layers) + Own <- Enemy cross-attention (N_en == 0 safe).
        for layer in self.own_self_layers:
            own_seq = layer(own_seq, own_mask)
        own_seq = self.own_enemy_cross(own_seq, own_mask, en_seq, en_mask)

        # Map CNN -> 36 tokens with zone-local (u_cell, v_cell) coords + global pool (288).
        map_feat = self.map_cnn(grid)  # [B, D, 6, 6]
        map_coords = F.avg_pool2d(grid[:, 8:10], kernel_size=4, stride=4).flatten(2).transpose(1, 2)
        map_tokens = map_feat.flatten(2).transpose(1, 2) + self.map_pos(map_coords)
        map_glob = self.map_glob(torch.cat((map_tokens.mean(1), map_tokens.amax(1)), dim=-1))

        # Scale-invariant global context pooling (mean + max + log1p(count)).
        def pool(seq: torch.Tensor, mask: torch.Tensor):
            if seq.shape[1] == 0:
                z = torch.zeros((seq.shape[0], D), dtype=seq.dtype, device=seq.device)
                zc = torch.zeros((seq.shape[0], 1), dtype=seq.dtype, device=seq.device)
                return z, z, zc
            vals = seq.masked_fill(~mask.unsqueeze(-1), 0.).sort(1).values
            cnt = mask.sum(1, keepdim=True)
            mean = vals.sum(1) / cnt.clamp_min(1)
            maximum = seq.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
            maximum = maximum.masked_fill(~mask.any(1, keepdim=True), 0.)
            log_cnt = torch.log1p(cnt.to(seq.dtype)) / math.log1p(80.0)
            return mean, maximum, log_cnt

        ctx = self.shared(torch.cat((*pool(own_seq, own_mask), *pool(en_seq, en_mask),
                                     map_glob, mission_features), dim=-1))
        mode_logits = self.modes(ctx)
        return dict(
            own_seq=own_seq,
            own_mask=own_mask,
            own_src_idx=own_src_idx,
            own_widths=own_widths,
            own_cnt=own_cnt,
            zone_front_m=zone_front_m,
            map_tokens=map_tokens,
            ctx=ctx,
            mode_logits=mode_logits,
        )

    def _expand_enc(self, enc: dict, parent: torch.Tensor) -> dict:
        return {k: v[parent] for k, v in enc.items()}

    def _mode_latents(self, ctx: torch.Tensor, modes: torch.Tensor):
        z_mode = ctx + self.mode_emb(modes)
        z_mode_d = self.z_mode_proj(z_mode)
        return z_mode, z_mode_d

    def _group_state_step(self, u_t, z_mode_d, g_sum, g_max, g_cnt, g_create, g_cur,
                          max_groups, n_own_f, step_t: int, G_lim: int):
        """Compute factorized pointer logits (z_new, s_exist, exist_mask, can_new, has_exist)."""
        B = u_t.shape[0]
        dev = u_t.device
        cap = float(self.capacity)
        log_cap = math.log1p(cap)
        g_idx = torch.arange(G_lim, device=dev)[None, :]
        open_mask = g_idx < g_cur[:, None]
        exist_mask = open_mask & (g_cnt < self.capacity)
        has_exist = exist_mask.any(dim=-1)
        can_new = g_cur < max_groups

        safe_cnt = g_cnt.clamp_min(1).to(u_t.dtype)
        mean_g = torch.where(open_mask.unsqueeze(-1), g_sum / safe_cnt.unsqueeze(-1), torch.zeros_like(g_sum))
        max_g = torch.where(open_mask.unsqueeze(-1), g_max, torch.zeros_like(g_max))
        cnt_f = g_cnt.to(u_t.dtype)
        scalars = torch.stack((
            cnt_f / cap,
            torch.log1p(cnt_f) / log_cap,
            cnt_f / n_own_f[:, None].clamp_min(1.0),
            g_create.to(u_t.dtype) / n_own_f[:, None].clamp_min(1.0),
        ), dim=-1)
        h_g = self.group_mlp(torch.cat((mean_g, max_g, scalars), dim=-1)) * open_mask.unsqueeze(-1)
        q_u = self.q_assign(torch.cat((u_t, z_mode_d), dim=-1))
        k_g = self.k_assign(h_g)
        s_exist = (q_u.unsqueeze(1) * k_g).sum(dim=-1) / math.sqrt(self.d_model)

        # Summary of currently open groups for NEW_GROUP decision.
        open_cnt = open_mask.sum(dim=1, keepdim=True).clamp_min(1)
        ex_mean = (h_g * open_mask.unsqueeze(-1)).sum(dim=1) / open_cnt
        ex_max = h_g.masked_fill(~open_mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        ex_max = ex_max.masked_fill(~open_mask.any(dim=1, keepdim=True), 0.)
        g_cur_frac = g_cur.to(u_t.dtype) / max_groups.to(u_t.dtype).clamp_min(1.0)
        step_frac = torch.full((B,), float(step_t), dtype=u_t.dtype, device=dev) / n_own_f.clamp_min(1.0)
        new_in = torch.cat((u_t, z_mode_d, ex_mean, ex_max, g_cur_frac[:, None], step_frac[:, None]), dim=-1)
        z_new = self.new_group_head(new_in).squeeze(-1)
        return z_new, s_exist, exist_mask, can_new, has_exist

    def _decode_stage2(self, own_seq, own_mask, own_widths, own_cnt, zone_front_m, map_tokens,
                       z_mode_d, assign, g_create, active):
        """Shared Stage 2 decoder producing (geom, effect, pace, sync, links) over 0 .. G_out - 1."""
        B, U_max, D = own_seq.shape
        G_out = active.shape[1]
        dev = own_seq.device
        dtype = own_seq.dtype
        if G_out == 0:
            return (
                torch.zeros((B, 0, GEOM), dtype=dtype, device=dev),
                torch.zeros((B, 0, len(EFFECTS)), dtype=dtype, device=dev),
                torch.zeros((B, 0, len(PACES)), dtype=dtype, device=dev),
                torch.zeros((B, 0, 1), dtype=dtype, device=dev),
                torch.ones((B, 0, 1), dtype=torch.bool, device=dev),
            )

        g_idx = torch.arange(G_out, device=dev)[None, :, None]
        mem = (assign[:, None, :] == g_idx) & own_mask[:, None, :]  # [B, G_out, U_max]
        cnt = mem.sum(dim=-1)  # [B, G_out]
        cnt_f = cnt.to(dtype)
        safe_cnt = cnt_f.clamp_min(1.0)

        # Member mean & max pooling.
        mem_f = mem.to(dtype)
        mean_g = torch.bmm(mem_f, own_seq) / safe_cnt.unsqueeze(-1)
        # Max pooling via broadcast mask (U_max <= 80, G_out <= 40).
        if U_max > 0:
            masked_u = own_seq.unsqueeze(1).masked_fill(~mem.unsqueeze(-1), -torch.inf)
            max_g = masked_u.amax(dim=2).masked_fill(~active.unsqueeze(-1), 0.)
            # 1-head attention pooling from z_mode_d over members of each group.
            q_p = self.q_pool(z_mode_d)  # [B, D]
            k_p = self.k_pool(own_seq)   # [B, U_max, D]
            attn_logits = (q_p.unsqueeze(1) * k_p).sum(dim=-1) / math.sqrt(D)  # [B, U_max]
            attn_g = attn_logits.unsqueeze(1).masked_fill(~mem, -1e9)
            has_mem = mem.any(dim=-1)
            if not bool(has_mem.all()):
                attn_g = attn_g.clone()
                attn_g[~has_mem, 0] = 0.0
            attn_w = attn_g.softmax(dim=-1) * mem_f
            attn_pool = torch.bmm(attn_w, own_seq)
            sum_w = (own_widths.unsqueeze(1) * mem_f).sum(dim=-1) * 100.0  # metres
        else:
            max_g = torch.zeros_like(mean_g)
            attn_pool = torch.zeros_like(mean_g)
            sum_w = torch.zeros((B, G_out), dtype=dtype, device=dev)

        cap = float(self.capacity)
        n_own_f = own_cnt.to(dtype)[:, None].clamp_min(1.0)
        scalars = torch.stack((
            cnt_f / cap,
            torch.log1p(cnt_f) / math.log1p(cap),
            sum_w / zone_front_m[:, None].clamp_min(1.0),
            g_create.to(dtype) / n_own_f,
            cnt_f / n_own_f,
        ), dim=-1)
        z_mode_exp = z_mode_d.unsqueeze(1).expand(-1, G_out, -1)
        g_emb = self.group_final_proj(torch.cat((mean_g, max_g, attn_pool, z_mode_exp, scalars), dim=-1))
        pe = _sinusoidal_pe(torch.arange(G_out, device=dev), D).to(dtype)
        g_emb = (g_emb + pe.unsqueeze(0)) * active.unsqueeze(-1)

        for layer in self.group_layers:
            g_emb = layer(g_emb, active, map_tokens, None)

        geom = self.head_geom(g_emb)
        effect = self.head_effect(g_emb)
        pace = self.head_pace(g_emb)

        q_s = self.q_sync(g_emb)
        k_s = self.k_sync(g_emb)
        none_score = (q_s * self.k_sync_none).sum(dim=-1, keepdim=True) / math.sqrt(D) + self.b_sync_none
        pair_score = torch.bmm(q_s, k_s.transpose(1, 2)) / math.sqrt(D)
        sync = torch.cat((none_score, pair_score), dim=-1)

        eye = torch.eye(G_out, dtype=torch.bool, device=dev)
        links = F.pad(active[:, None, :] & ~eye[None, :, :], (1, 0), value=True)
        return geom, effect, pace, sync, links

    def _run_decoder(self, enc: dict, modes: torch.Tensor, *, greedy: bool = True,
                     sample: bool = False, teacher_assign: torch.Tensor | None = None,
                     teacher_order: torch.Tensor | None = None,
                     teacher_mask: torch.Tensor | None = None,
                     teacher_active: torch.Tensor | None = None) -> dict:
        own_seq = enc["own_seq"]
        own_mask = enc["own_mask"]
        own_src_idx = enc["own_src_idx"]
        own_widths = enc["own_widths"]
        own_cnt = enc["own_cnt"]
        zone_front_m = enc["zone_front_m"]
        map_tokens = enc["map_tokens"]
        ctx = enc["ctx"]
        B, U_max, D = own_seq.shape
        dev = own_seq.device
        dtype = own_seq.dtype

        teacher_forced = teacher_assign is not None
        if teacher_forced:
            U_max = teacher_assign.shape[1]
            if teacher_mask is not None:
                own_mask = teacher_mask.to(dev)
            if teacher_order is not None:
                # Reorder encoded own embeddings strictly by trace["order"] (source slot indices in inputs[0]).
                ord_t = teacher_order.to(dev)
                # Map from source slot index back to position inside own_src_idx.
                if own_src_idx.shape[1] > 0:
                    match = (ord_t[:, :, None] == own_src_idx[:, None, :]) & own_mask[:, :, None]
                    pos_in_enc = match.to(torch.int8).argmax(dim=-1)
                    own_seq = own_seq.gather(1, pos_in_enc.unsqueeze(-1).expand(-1, -1, D)) * own_mask.unsqueeze(-1)
                    own_widths = own_widths.gather(1, pos_in_enc) * own_mask
            own_cnt = own_mask.sum(dim=1)

        _, z_mode_d = self._mode_latents(ctx, modes)
        max_groups = torch.tensor(
            [max_groups_for(int(n), hard_cap=self.hard_cap, capacity=self.capacity) for n in own_cnt.tolist()],
            dtype=torch.long, device=dev,
        )
        if teacher_forced and teacher_active is not None:
            G_lim = int(teacher_active.shape[1])
        else:
            G_lim = int(max_groups.max().item()) if B > 0 else 0

        g_sum = torch.zeros((B, G_lim, D), dtype=dtype, device=dev)
        g_max = torch.full((B, G_lim, D), -torch.inf, dtype=dtype, device=dev)
        g_cnt = torch.zeros((B, G_lim), dtype=torch.long, device=dev)
        g_create = torch.zeros((B, G_lim), dtype=torch.long, device=dev)
        g_cur = torch.zeros((B,), dtype=torch.long, device=dev)
        n_own_f = own_cnt.to(dtype)

        assign_list, forced_list, unforced_list, lp_assign_list = [], [], [], []
        z_new_list, s_exist_list, exist_mask_list, can_new_list, has_exist_list, is_new_list = [], [], [], [], [], []

        for t in range(U_max):
            u_t = own_seq[:, t]
            valid_u = own_mask[:, t]
            if G_lim == 0:
                gid = torch.zeros((B,), dtype=torch.long, device=dev)
                assign_list.append(gid)
                forced_list.append(valid_u)
                unforced_list.append(torch.zeros_like(valid_u))
                lp_assign_list.append(torch.zeros((B,), dtype=dtype, device=dev))
                continue
            z_new, s_exist, exist_mask, can_new, has_exist = self._group_state_step(
                u_t, z_mode_d, g_sum, g_max, g_cnt, g_create, g_cur, max_groups, n_own_f, t, G_lim
            )
            forced = valid_u & ~has_exist
            both = valid_u & has_exist & can_new
            exist_only = valid_u & has_exist & ~can_new

            safe_s = s_exist.masked_fill(~exist_mask, -1e9)
            if not bool(has_exist.all()):
                safe_s = safe_s.clone()
                safe_s[~has_exist, 0] = 0.0
            log_p_exist_cond = safe_s.log_softmax(dim=-1)
            log_p_new = F.logsigmoid(z_new)
            log_p_old = F.logsigmoid(-z_new)

            if teacher_forced:
                gid = teacher_assign[:, t].to(dev).long()
            elif sample and not greedy:
                is_new_draw = torch.bernoulli(torch.sigmoid(z_new)).bool()
                ex_draw = torch.distributions.Categorical(logits=safe_s).sample()
                gid_both = torch.where(is_new_draw, g_cur, ex_draw)
                gid = torch.where(both, gid_both, torch.where(exist_only, ex_draw, g_cur))
            else:
                full_ex_lp = (log_p_old[:, None] + log_p_exist_cond).masked_fill(~exist_mask, -torch.inf)
                best_ex_lp, best_ex = full_ex_lp.max(dim=-1)
                gid_both = torch.where(log_p_new >= best_ex_lp, g_cur, best_ex)
                best_ex_only = safe_s.argmax(dim=-1)
                gid = torch.where(both, gid_both, torch.where(exist_only, best_ex_only, g_cur))

            chosen_is_new = valid_u & (gid == g_cur)
            gid_safe = gid.clamp(0, G_lim - 1)
            lp_ex_chosen = log_p_exist_cond.gather(-1, gid_safe.unsqueeze(-1)).squeeze(-1)
            lp_t = torch.where(
                both,
                torch.where(chosen_is_new, log_p_new, log_p_old + lp_ex_chosen),
                torch.where(exist_only, lp_ex_chosen, torch.zeros_like(log_p_new)),
            )
            unforced = valid_u & has_exist
            lp_t = torch.where(unforced, lp_t, torch.zeros_like(lp_t))

            # Out-of-place group state update so autograd stays clean.
            sel = (torch.arange(G_lim, device=dev)[None, :] == gid_safe[:, None]) & valid_u[:, None]
            g_sum = g_sum + u_t.unsqueeze(1) * sel.unsqueeze(-1).to(dtype)
            g_max = torch.where(sel.unsqueeze(-1), torch.maximum(g_max, u_t.unsqueeze(1)), g_max)
            g_cnt = g_cnt + sel.long()
            g_create = torch.where(chosen_is_new[:, None] & sel, torch.full_like(g_create, t), g_create)
            g_cur = g_cur + chosen_is_new.long()

            assign_list.append(gid)
            forced_list.append(forced)
            unforced_list.append(unforced)
            lp_assign_list.append(lp_t)
            z_new_list.append(z_new)
            s_exist_list.append(s_exist)
            exist_mask_list.append(exist_mask)
            can_new_list.append(can_new)
            has_exist_list.append(has_exist)
            is_new_list.append(chosen_is_new)

        if U_max > 0:
            assign = torch.stack(assign_list, dim=1)
            forced_t = torch.stack(forced_list, dim=1)
            unforced_t = torch.stack(unforced_list, dim=1)
            lp_assign = torch.stack(lp_assign_list, dim=1)
        else:
            assign = torch.zeros((B, 0), dtype=torch.long, device=dev)
            forced_t = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            unforced_t = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            lp_assign = torch.zeros((B, 0), dtype=dtype, device=dev)

        if z_new_list:
            z_new_t = torch.stack(z_new_list, dim=1)
            s_exist_t = torch.stack(s_exist_list, dim=1)
            exist_mask_t = torch.stack(exist_mask_list, dim=1)
            can_new_t = torch.stack(can_new_list, dim=1)
            has_exist_t = torch.stack(has_exist_list, dim=1)
            chosen_is_new_t = torch.stack(is_new_list, dim=1)
        else:
            z_new_t = torch.zeros((B, 0), dtype=dtype, device=dev)
            s_exist_t = torch.zeros((B, 0, G_lim), dtype=dtype, device=dev)
            exist_mask_t = torch.zeros((B, 0, G_lim), dtype=torch.bool, device=dev)
            can_new_t = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            has_exist_t = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            chosen_is_new_t = torch.zeros((B, 0), dtype=torch.bool, device=dev)

        if teacher_forced and teacher_active is not None:
            active = teacher_active.to(dev).bool()
            G_out = active.shape[1]
        else:
            G_out = int(g_cur.max().item()) if B > 0 else 0
            active = torch.arange(G_out, device=dev)[None, :] < g_cur[:, None]
            g_create = g_create[:, :G_out]

        if g_create.shape[1] < G_out:
            g_create = F.pad(g_create, (0, G_out - g_create.shape[1]))
        elif g_create.shape[1] > G_out:
            g_create = g_create[:, :G_out]

        geom, effect, pace, sync, links = self._decode_stage2(
            own_seq, own_mask, own_widths, own_cnt, zone_front_m, map_tokens,
            z_mode_d, assign, g_create, active,
        )

        return dict(
            mode_logits=enc["mode_logits"],
            modes=modes,
            order=teacher_order.to(dev) if (teacher_forced and teacher_order is not None) else own_src_idx,
            unit_mask=own_mask,
            assign=assign,
            forced=forced_t,
            unforced=unforced_t,
            lp_assign=lp_assign,
            z_new=z_new_t,
            s_exist=s_exist_t,
            exist_mask=exist_mask_t,
            can_new=can_new_t,
            has_exist=has_exist_t,
            chosen_is_new=chosen_is_new_t,
            active=active,
            geom=geom,
            effect=effect,
            pace=pace,
            sync=sync,
            links=links,
            g_cur=g_cur,
        )

    def forward(self, units, own, visible_enemy, grid, mission_features, *,
                mode: torch.Tensor | None = None, greedy: bool = True, sample: bool = False,
                own_order: torch.Tensor | None = None):
        enc = self.encode(units, own, visible_enemy, grid, mission_features, own_order=own_order)
        if mode is None:
            if sample and not greedy:
                mode = torch.distributions.Categorical(logits=enc["mode_logits"]).sample()
            else:
                mode = enc["mode_logits"].argmax(dim=-1)
        return self._run_decoder(enc, mode, greedy=greedy, sample=sample)

    def evaluate_traces(self, inputs, parent: torch.Tensor, modes: torch.Tensor, traces: dict) -> dict:
        """Encode parent scenes once, expand on parent indices, and run teacher-forced decoder."""
        parent_order = None
        tr_order = traces.get("order")
        tr_mask = traces.get("unit_mask")
        if tr_order is not None and tr_mask is not None and parent.numel() > 0 and tr_order.shape[1] > 0:
            B_parent = int(inputs[0].shape[0])
            M = int(tr_order.shape[1])
            dev = inputs[0].device
            po = torch.full((B_parent, M), -1, dtype=torch.long, device=dev)
            ord_dev = tr_order.to(dev, dtype=torch.long)
            msk_dev = tr_mask.to(dev, dtype=torch.bool)
            # Fill each referenced parent row with its exact canonical order (all branches of a parent share it).
            # Unreferenced rows stay all -1 (all-False own_mask is safely masked through Pre-LN blocks).
            masked_ord = torch.where(msk_dev, ord_dev, torch.full_like(ord_dev, -1))
            po[parent.to(dev)] = masked_ord
            parent_order = po
        enc = self.encode(*inputs, own_order=parent_order)
        exp_enc = self._expand_enc(enc, parent)
        return self._run_decoder(
            exp_enc,
            modes,
            teacher_assign=traces["assign"],
            teacher_order=tr_order,
            teacher_mask=tr_mask,
            teacher_active=traces.get("active"),
        )

    def _build_plan_and_trace(self, dec: dict, idx: int, own, zone, boxes, *,
                              sample: bool = False, greedy: bool = True):
        """Convert single-row decoder output dict into (ParametricPlan, trace_dict, collect_lp)."""
        mode_logits = dec["mode_logits"][idx].detach().cpu().float()
        mode_id = int(dec["modes"][idx].item())
        lp_mode = float(mode_logits.log_softmax(-1)[mode_id].item())

        order = dec["order"][idx].detach().cpu()
        unit_mask = dec["unit_mask"][idx].detach().cpu()
        n_own = int(unit_mask.sum().item())
        order = order[:n_own]
        unit_mask = unit_mask[:n_own]
        assign = dec["assign"][idx, :n_own].detach().cpu()
        forced = dec["forced"][idx, :n_own].detach().cpu()
        unforced = dec["unforced"][idx, :n_own].detach().cpu()
        lp_assign = dec["lp_assign"][idx, :n_own].detach().cpu().float()

        active = dec["active"][idx].detach().cpu()
        g_act = int(active.sum().item())
        active = active[:g_act]

        geom_mu = dec["geom"][idx, :g_act].detach().cpu().float()
        eff_logits = dec["effect"][idx, :g_act].detach().cpu().float()
        pace_logits = dec["pace"][idx, :g_act].detach().cpu().float()
        sync_logits = dec["sync"][idx, :g_act, :g_act + 1].detach().cpu().float()
        links = dec["links"][idx, :g_act, :g_act + 1].detach().cpu()

        if sample and not greedy:
            geom = geom_mu + SIGMA * torch.randn_like(geom_mu)
            effects = torch.distributions.Categorical(logits=eff_logits).sample()
            paces = torch.distributions.Categorical(logits=pace_logits).sample()
            sync_masked = sync_logits.masked_fill(~links, -1e9)
            pointer = torch.distributions.Categorical(logits=sync_masked).sample()
        else:
            geom = geom_mu
            effects = eff_logits.argmax(dim=-1)
            paces = pace_logits.argmax(dim=-1)
            sync_masked = sync_logits.masked_fill(~links, -torch.inf)
            pointer = sync_masked.argmax(dim=-1)

        # Exact Stage 2 log-prob for collect/replay parity verification.
        lp_geom = float((-0.5 * ((geom_mu - geom) / SIGMA).square().sum(-1) * active).sum().item())
        lp_eff = float((eff_logits.log_softmax(-1).gather(-1, effects[:, None]).squeeze(-1) * active).sum().item())
        lp_pace = float((pace_logits.log_softmax(-1).gather(-1, paces[:, None]).squeeze(-1) * active).sum().item())
        lp_sync = float((sync_logits.masked_fill(~links, -1e9).log_softmax(-1)
                         .gather(-1, pointer[:, None]).squeeze(-1) * active).sum().item())
        lp_total = lp_mode + float((lp_assign * unforced).sum().item()) + lp_geom + lp_eff + lp_pace + lp_sync

        teams = [[] for _ in range(g_act)]
        for t in range(n_own):
            src_slot = int(order[t].item())
            gid = int(assign[t].item())
            teams[gid].append(own[src_slot].uid)

        specs = []
        for gid, (u, v, angle, width, depth, lead) in enumerate(geometry_values(geom).tolist()):
            members = tuple(teams[gid])
            if members:
                w, d = footprint(members, boxes)
                specs.append(GroupSpec(
                    gid, (u, v), zone["b"] + 45 * angle, w * width, d * depth,
                    EFFECTS[int(effects[gid])], members, normalized=True,
                    sync_to=int(pointer[gid]) - 1, t_effect=180 * lead, pace=PACES[int(paces[gid])],
                ))

        trace = dict(
            order=order,
            unit_mask=unit_mask,
            assign=assign,
            forced=forced,
            active=active,
            geom=geom,
            effect=effects,
            pace=paces,
            sync=pointer,
            links=links,
        )
        return ParametricPlan(tuple(specs)), trace, lp_total

    @torch.no_grad()
    def _boxes(self, own, params=None):
        _, _, boxes = roster_info(own, params)
        return boxes

    @torch.no_grad()
    def plan_batch(self, inputs, scenes, *, k: int = 1, max_retries: int = 20,
                   slot_maps: list[dict[int, int]] | None = None):
        """Encode parent scenes once and realize greedy + k-1 sampled plans per parent."""
        # Compute exact FP64 canonical own order per scene BEFORE FP32 grid handling (flip_sides-exact).
        order_rows = []
        for own, zone, _nav, params in scenes:
            canon = canonical_roster_order(own, zone, params)
            slot_of = {u.uid: idx for idx, u in enumerate(own)}
            order_rows.append(torch.tensor([slot_of[u.uid] for u in canon], dtype=torch.long))
        max_u = max((t.numel() for t in order_rows), default=0)
        own_order = torch.full((len(scenes), max_u), -1, dtype=torch.long, device=inputs[0].device)
        for i, row in enumerate(order_rows):
            if row.numel() > 0:
                own_order[i, :row.numel()] = row.to(inputs[0].device)
        enc = self.encode(*inputs, own_order=own_order)
        logits_cpu = enc["mode_logits"].detach().cpu().float()
        B = len(scenes)
        plans, modes, traces, parent_ids, slots = [], [], [], [], []
        distinct, collect_lps, group_counts = [], [], []
        rejected = fallback = 0

        for i, (own, zone, nav, params) in enumerate(scenes):
            boxes = self._boxes(own, params)
            slot_map = (dict(slot_maps[i]) if slot_maps is not None
                        else {u.uid: slot_idx for slot_idx, u in enumerate(own)})
            p_idx = torch.tensor([i], dtype=torch.long, device=enc["ctx"].device)
            sub_enc = self._expand_enc(enc, p_idx)
            greedy_plan = None
            greedy_trace = None
            greedy_lp = 0.0
            best_mode = -1
            mode_order = logits_cpu[i].argsort(descending=True).tolist()
            for m in mode_order:
                m_t = torch.tensor([m], dtype=torch.long, device=enc["ctx"].device)
                dec = self._run_decoder(sub_enc, m_t, greedy=True, sample=False)
                proposal, tr, lp = self._build_plan_and_trace(dec, 0, own, zone, boxes, greedy=True, sample=False)
                if greedy_trace is None:
                    greedy_plan, greedy_trace, greedy_lp = proposal, tr, lp
                try:
                    realized = realize_plan(proposal, own, zone, nav, params=params, strict_groups=True)
                    greedy_plan, greedy_trace, greedy_lp, best_mode = realized, tr, lp, m
                    break
                except ValueError:
                    continue
            if best_mode < 0:
                fallback += 1
                greedy_plan = _fallback_pack(greedy_plan.groups, own, zone, nav, params, strict_groups=True)

            seen = set()
            row_groups = []
            for j in range(k):
                if j == 0 and (best_mode >= 0 or k == 1):
                    plan, mode, tr, lp = greedy_plan, best_mode, greedy_trace, greedy_lp
                else:
                    for _ in range(max_retries):
                        m = int(torch.distributions.Categorical(logits=logits_cpu[i]).sample())
                        m_t = torch.tensor([m], dtype=torch.long, device=enc["ctx"].device)
                        dec = self._run_decoder(sub_enc, m_t, greedy=False, sample=True)
                        proposal, tr, lp = self._build_plan_and_trace(dec, 0, own, zone, boxes, greedy=False, sample=True)
                        try:
                            plan = realize_plan(proposal, own, zone, nav, params=params, strict_groups=True)
                        except ValueError:
                            rejected += 1
                            continue
                        if (plan.places, plan.groups) not in seen:
                            mode = m
                            break
                    else:
                        plan, mode, tr, lp = greedy_plan, -1, greedy_trace, greedy_lp
                seen.add((plan.places, plan.groups))
                plans.append(plan)
                modes.append(mode)
                traces.append(tr)
                parent_ids.append(i)
                slots.append(dict(slot_map))
                collect_lps.append(lp)
                row_groups.append(len(plan.groups))
            distinct.append(min(modes[-k:]) >= 0 and len(seen) == k)
            group_counts.append(row_groups)

        return dict(
            plans=plans,
            modes=modes,
            traces=traces,
            parent_ids=parent_ids,
            slots=slots,
            distinct=distinct,
            collect_lps=collect_lps,
            group_counts=group_counts,
            rejected=rejected,
            fallback=fallback,
        )

    @torch.no_grad()
    def propose(self, own, visible, zone, nav, context, params=None):
        args = batch_inputs([observation(own, visible, zone, nav, context)], next(self.parameters()).device)
        out = self.plan_batch(args, [(own, zone, nav, params)], k=1)
        return out["plans"][0], out["modes"][0]

    deploy = propose


def roster_info(own, params=None):
    """Match the realizer's simulator boxes, including engines and single entities."""
    params = params or load()
    roster = sorted(own, key=lambda u: (u.key, u.start, u.width or 0., u.uid))
    cards = build_passport_ext([u.key for u in roster])["card75"].numpy()
    role_ids = {"line": 0, "anti": 0, "shooter": 1, "art": 1, "sniper": 1, "fast": 2, "lord": 3}
    ids = [4 if role_ids[r] == 1 and c[66] > .5 else role_ids[r]
           for r, c in zip(roles(cards), cards)]
    units = [dict(key=u.key, width=round(u.width or params.static(u.key)["width"], 2),
                  x=0., z=0., b=0.) for u in roster]
    st = scenario.build([{"sides": {1: {"units": units}, 2: {"units": [dict(units[0])]}}}], params)
    front, depth = geometry.dims(st.u, params.sim["formation"]["spacing_m"])
    boxes = {u.uid: (float(front[0, i]), float(depth[0, i])) for i, u in enumerate(roster)}
    return roster, torch.tensor(ids), boxes


def footprint(members, boxes):
    # One rank at the realizer's uniform file pitch, no empty outer gap.
    w, d = zip(*(boxes[i] for i in members))
    return max(w)*len(w) + BOX_GAP_M*(len(w)-1), max(d)


def geometry_values(raw):
    u, v, angle, width, depth, time = raw.unbind(-1)
    return torch.stack((u.sigmoid(), v.sigmoid(), angle.tanh(),
                        .85+1.35*(width-1.6).sigmoid(), .85+1.35*(depth-1.6).sigmoid(),
                        time.sigmoid()), -1)


def group_soft_cap(n_groups: int, capacity: int) -> int:
    """Cap groups at 5 when n_groups >= 6 so greedy draw_plan splits melee into <=5-unit wings."""
    return min(5, capacity) if int(n_groups) >= 6 else capacity


def draw_plan(values, info, zone, sample=False):
    """Return a plan and its complete conditional action trace for replay on the GPU."""
    roster, role, boxes = info
    n_groups = int(values.shape[-2])
    sizes = sizes_for(n_groups)
    if values.shape[-1] != sum(sizes):
        raise ValueError(f"Expected last dim {sum(sizes)} for n_groups={n_groups}, got {values.shape[-1]}")
    geom, assign, effect, pace, sync = values.detach().cpu().split(sizes, -1)

    def choose(scores):
        if sample:
            scores = scores - torch.empty_like(scores).exponential_().log()
        return scores.argmax(-1)

    capacity = int(tactic_cfg()["max_group"])
    soft_cap = group_soft_cap(n_groups, capacity)
    counts = torch.zeros(n_groups, dtype=torch.long)
    teams = [[] for _ in range(n_groups)]
    masks, choices = [], []
    for unit, scores in zip(roster, assign.T[role]):
        allowed = counts < soft_cap
        if not allowed.any():
            allowed = counts < capacity
        if not allowed.any():
            raise ValueError("Roster exceeds group capacity")
        gid = int(choose(scores.masked_fill(~allowed, -torch.inf)))
        counts[gid] += 1
        teams[gid].append(unit.uid)
        masks.append(allowed)
        choices.append(gid)
    active = counts > 0
    links = nn.functional.pad(active[None] & ~torch.eye(n_groups, dtype=torch.bool), (1, 0), value=True)
    pointer = choose(sync.masked_fill(~links, -torch.inf))
    effects, paces = choose(effect), choose(pace)
    if sample:
        geom = geom + SIGMA*torch.randn_like(geom)
    specs = []
    for gid, (u, v, angle, width, depth, lead) in enumerate(geometry_values(geom).tolist()):
        members = tuple(teams[gid])
        if members:
            w, d = footprint(members, boxes)
            specs.append(GroupSpec(gid, (u, v), zone["b"]+45*angle, w*width, d*depth,
                                   EFFECTS[effects[gid]], members, normalized=True,
                                   sync_to=int(pointer[gid])-1, t_effect=180*lead, pace=PACES[paces[gid]]))
    return ParametricPlan(tuple(specs)), dict(geom=geom, role=role, allowed=torch.stack(masks),
                                             assign=torch.tensor(choices), active=active, links=links,
                                             effect=effects, pace=paces, sync=pointer)


def decode_plan(values, own, zone, params=None):
    return draw_plan(values, roster_info(own, params), zone)[0]


def _pad_2d(tensors: list[torch.Tensor], *, pad_value=0, col0_true: bool = False) -> torch.Tensor:
    max_r = max(t.shape[0] for t in tensors)
    max_c = max(t.shape[1] for t in tensors)
    out = tensors[0].new_full((len(tensors), max_r, max_c), pad_value)
    if col0_true:
        out[:, :, 0] = True
    for i, t in enumerate(tensors):
        r, c = t.shape
        out[i, :r, :c] = t
    return out


def stack_traces(traces, device):
    """Stack action traces with 2D padding support for variable U_b and G_b."""
    result = {}
    for key in traces[0]:
        vals = [t[key] for t in traces]
        first = vals[0]
        if first.ndim == 2 and key in ("links", "allowed"):
            result[key] = _pad_2d(vals, pad_value=False, col0_true=(key == "links")).to(device)
        elif first.ndim == 2:
            result[key] = _pad_2d(vals, pad_value=0).to(device)
        elif first.ndim == 0:
            result[key] = torch.stack(vals).to(device)
        else:
            result[key] = nn.utils.rnn.pad_sequence(vals, batch_first=True).to(device)
    return result


def _action_stats_v6(cur_eval: dict, ref_eval: dict, modes: torch.Tensor, trace: dict):
    """Exact proposal log-prob (sum) and scale-invariant KL (sum of means) for GenericStrategistNetV6."""
    cur_ml = cur_eval["mode_logits"]
    ref_ml = ref_eval["mode_logits"]
    p_m = cur_ml.log_softmax(dim=-1)
    q_m = ref_ml.log_softmax(dim=-1)
    lp_mode = p_m.gather(-1, modes[:, None]).squeeze(-1)
    kl_mode = (p_m.exp() * (p_m - q_m)).sum(dim=-1)

    # Stage 1: factorized autoregressive pointer loop.
    unforced = cur_eval["unforced"]
    lp_assign_sum = (cur_eval["lp_assign"] * unforced).sum(dim=-1)

    if unforced.shape[1] > 0:
        z_c, z_r = cur_eval["z_new"], ref_eval["z_new"]
        s_c, s_r = cur_eval["s_exist"], ref_eval["s_exist"]
        ex_mask = cur_eval["exist_mask"]
        can_new = cur_eval["can_new"]
        has_ex = cur_eval["has_exist"]
        both = unforced & can_new
        ex_only = unforced & ~can_new

        # Exact Bernoulli KL(p_new_cur || p_new_ref).
        p_c = torch.sigmoid(z_c)
        lp_c1, lp_c0 = F.logsigmoid(z_c), F.logsigmoid(-z_c)
        lp_r1, lp_r0 = F.logsigmoid(z_r), F.logsigmoid(-z_r)
        kl_bern = p_c * (lp_c1 - lp_r1) + (1.0 - p_c) * (lp_c0 - lp_r0)

        # Exact Categorical KL(p_exist_cur || p_exist_ref) over valid exist_mask.
        safe_sc = s_c.masked_fill(~ex_mask, -1e9)
        safe_sr = s_r.masked_fill(~ex_mask, -1e9)
        if not bool(has_ex.all()):
            safe_sc = safe_sc.clone()
            safe_sr = safe_sr.clone()
            safe_sc[~has_ex, 0] = 0.0
            safe_sr[~has_ex, 0] = 0.0
        lpe_c = safe_sc.log_softmax(dim=-1)
        lpe_r = safe_sr.log_softmax(dim=-1)
        pe_c = lpe_c.exp() * ex_mask
        kl_cat = (pe_c * (lpe_c - lpe_r)).sum(dim=-1)

        kl_step = torch.where(
            both,
            kl_bern + (1.0 - p_c) * kl_cat,
            torch.where(ex_only, kl_cat, torch.zeros_like(kl_bern)),
        )
        n_unf = unforced.sum(dim=-1).clamp_min(1)
        kl_assign_mean = (kl_step * unforced).sum(dim=-1) / n_unf
    else:
        kl_assign_mean = torch.zeros_like(kl_mode)

    # Stage 2: shared group heads over active groups.
    active = trace["active"].to(cur_ml.device).bool()
    n_act = active.sum(dim=-1).clamp_min(1)
    if active.shape[1] > 0:
        tr_geom = trace["geom"].to(cur_ml.device)
        lp_g_all = -0.5 * ((cur_eval["geom"] - tr_geom) / SIGMA).square().sum(dim=-1)
        kl_g_all = 0.5 * ((cur_eval["geom"] - ref_eval["geom"]) / SIGMA).square().sum(dim=-1)
        lp_geom = (lp_g_all * active).sum(dim=-1)
        kl_geom = (kl_g_all * active).sum(dim=-1) / n_act

        def cat_head(a, b, choice, mask=None):
            if mask is not None:
                a = a.masked_fill(~mask, -1e9)
                b = b.masked_fill(~mask, -1e9)
            pa, pb = a.log_softmax(dim=-1), b.log_softmax(dim=-1)
            lp_h = pa.gather(-1, choice.to(a.device)[..., None]).squeeze(-1)
            kl_h = (pa.exp() * (pa - pb)).sum(dim=-1)
            return (lp_h * active).sum(dim=-1), (kl_h * active).sum(dim=-1) / n_act

        lp_eff, kl_eff = cat_head(cur_eval["effect"], ref_eval["effect"], trace["effect"])
        lp_pace, kl_pace = cat_head(cur_eval["pace"], ref_eval["pace"], trace["pace"])
        links = cur_eval["links"]
        lp_sync, kl_sync = cat_head(cur_eval["sync"], ref_eval["sync"], trace["sync"], links)
    else:
        zero = torch.zeros_like(kl_mode)
        lp_geom = lp_eff = lp_pace = lp_sync = zero
        kl_geom = kl_eff = kl_pace = kl_sync = zero

    lp_total = lp_mode + lp_assign_sum + lp_geom + lp_eff + lp_pace + lp_sync
    kl_total = kl_mode + kl_assign_mean + kl_geom + kl_eff + kl_pace + kl_sync
    return lp_total, kl_total


def action_stats(output, reference, *args):
    """Latent proposal log score and conditional KL.

    Supports both:
    - v6: action_stats(cur_eval, ref_eval, modes, trace) OR action_stats(cur_eval, ref_eval, parent, modes, trace)
    - v3: action_stats(output, reference, parent, modes, trace)
    """
    if isinstance(output, dict):
        if len(args) == 2:
            modes, trace = args
        elif len(args) == 3:
            _, modes, trace = args
        else:
            raise TypeError(f"Expected 4 or 5 args for v6 action_stats, got {len(args) + 2}")
        return _action_stats_v6(output, reference, modes, trace)

    if len(args) != 3:
        raise TypeError(f"Expected 5 args for legacy action_stats, got {len(args) + 2}")
    parent, modes, trace = args
    logits, heads = output
    old_logits, old_heads = reference
    row = torch.arange(len(parent), device=parent.device)

    def categorical(x, y, choice, mask=None):
        if mask is not None:
            x, y = (v.masked_fill(~mask, -1e9) for v in (x, y))
        p, q = x.log_softmax(-1), y.log_softmax(-1)
        return p.gather(-1, choice[..., None]).squeeze(-1), (p.exp()*(p-q)).sum(-1)

    score, kl = categorical(logits[parent], old_logits[parent], modes)
    sizes = sizes_for(int(heads.shape[-2]))
    cur, old = [x[parent, modes].split(sizes, -1) for x in (heads, old_heads)]
    active = trace["active"]
    score = score - .5*((cur[0]-trace["geom"])/SIGMA).square().sum(-1).mul(active).sum(-1)
    kl = kl + .5*((cur[0]-old[0])/SIGMA).square().sum(-1).mul(active).sum(-1)
    for i, key in enumerate(("assign", "effect", "pace", "sync"), 1):
        a, b = cur[i], old[i]
        mask, used = None, active
        if key == "assign":
            a, b = (x.transpose(1, 2)[row[:, None], trace["role"]] for x in (a, b))
            mask = trace["allowed"]
            used = mask.any(-1)
        elif key == "sync":
            mask = trace["links"]
        lp, div = categorical(a, b, trace[key], mask)
        score, kl = score+(lp*used).sum(-1), kl+(div*used).sum(-1)
    return score, kl


def _fallback_pack(groups, own, zone, nav, params, *, strict_groups: bool = False):
    g_count = len(groups)
    front = max(1e-6, float(zone["front"]))
    depth = max(1e-6, float(zone["depth"]))
    cols_auto = max(1, min(g_count, round(math.sqrt(g_count * front / depth))))
    seen_cols = []
    for c in (cols_auto, min(g_count, max(2, cols_auto * 2)), max(1, cols_auto // 2), 2, g_count, 1):
        if c not in seen_cols:
            seen_cols.append(c)
    for cols in seen_cols:
        rows = math.ceil(g_count / cols)
        for reverse in (False, True):
            layout = []
            for i, g in enumerate(reversed(groups) if reverse else groups):
                anchor = ((i % cols + .5) / cols, (i // cols + .5) / rows)
                layout.append(replace(g, anchor=anchor, theta=zone["b"]))
            try:
                return realize_plan(ParametricPlan(tuple(layout)), own, zone, nav,
                                    params=params, strict_groups=strict_groups)
            except ValueError:
                continue
    raise ValueError("No feasible deployment in any mode or packing")


def realize_modes(logits, means, own, zone, nav, params, info=None):
    info = info or roster_info(own, params)
    for mode in logits.argsort(descending=True).tolist():
        proposal = draw_plan(means[mode], info, zone)[0]
        try:
            return realize_plan(proposal, own, zone, nav, params=params), mode
        except ValueError:
            continue
    groups = draw_plan(means[int(logits.argmax())], info, zone)[0].groups
    return _fallback_pack(groups, own, zone, nav, params), -1


def save_generic_strategist(path, model, meta):
    arch = getattr(model, "arch_version", "v3")
    if arch == "v6":
        cfg = model.config()
        torch.save(dict(kind="generic_strategist", arch_version="v6", config=cfg,
                        net=model.state_dict(), meta=dict(meta, arch_version="v6", config=cfg)), path)
        return
    if arch == "v3":
        n_groups = int(model.n_groups)
        torch.save(dict(kind="generic_strategist", arch_version="v3", n_groups=n_groups,
                        net=model.state_dict(), meta=dict(meta, arch_version="v3", n_groups=n_groups)), path)
        return
    raise ValueError(f"Unknown generic strategist arch_version: {arch!r}")


def load_generic_strategist(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("kind") != "generic_strategist":
        raise ValueError("Expected generic strategist checkpoint")
    arch = data.get("arch_version")
    meta = dict(data["meta"])
    if arch == "v6":
        cfg = dict(data.get("config", meta.get("config", {})))
        model = GenericStrategistNetV6(**cfg).to(device)
        model.load_state_dict(data["net"])
        meta.setdefault("arch_version", "v6")
        meta.setdefault("config", model.config())
        model.meta = meta
        return model.eval()
    if arch == "v3":
        n_groups = data.get("n_groups", meta.get("n_groups"))
        if n_groups is None:
            geom_bias = data["net"]["heads.geom.bias"]
            sync_bias = data["net"]["heads.sync.bias"]
            n_groups = int(geom_bias.numel() // (MODES * GEOM))
            if sync_bias.numel() != MODES * n_groups * (n_groups + 1):
                raise ValueError(f"Inconsistent strategist head shapes: geom={geom_bias.numel()}, sync={sync_bias.numel()}")
        n_groups = int(n_groups)
        model = GenericStrategistNet(n_groups=n_groups).to(device)
        model.load_state_dict(data["net"])
        meta.setdefault("n_groups", n_groups)
        model.meta = meta
        return model.eval()
    raise ValueError(f"Unknown generic strategist arch_version: {arch!r}")


__all__ = [
    "MODES", "GROUPS", "ROLES", "GEOM", "SIZES", "SIGMA",
    "V6_D_MODEL", "V6_N_HEADS", "V6_HARD_CAP", "V6_CAPACITY",
    "sizes_for", "max_groups_for", "map_features", "mission", "observation",
    "batch_inputs", "GenericStrategistNet", "GenericStrategistNetV6",
    "roster_info", "footprint", "geometry_values", "group_soft_cap",
    "draw_plan", "decode_plan", "stack_traces", "action_stats", "realize_modes",
    "save_generic_strategist", "load_generic_strategist",
    "canonical_roster_order", "canonical_own_order_from_obs",
]
