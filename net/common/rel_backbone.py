"""Unified Pairwise-Biased Relational Entity Backbone (`RelEntityBackbone`) + 1-step SPR Physics Head.

Design (Neon-1 / Hydrogen-3 Phase 2 specification):
  - Computed STRICTLY ONCE per 5s tick on the full battlefield `[B, N]` (N <= 40) and shared across
    OperativeNet and TacticNet3 (eliminates 24x per-group re-encoding and frozen `card8` bottleneck).
  - Input is 100% observable (`sim == bridge` parity by construction):
      * Full 69-dim static unit passport (`net/cards/passport.py`)
      * Observable unit state in field axes (`net/operative/frame.py`, `net/tactic/rows.py` enemy-masked)
      * Pairwise geometric relation tensor `E_ij [B, N, N, 12]`, strictly world-rotation & translation invariant:
          0: log-scaled center distance `log1p(d / 50) / 3`
          1: exact formation rectangle gap `clamp(rect_gap / 100, -1, 4)`
          2: missile range margin `clamp((range_m - d) / 100, -2, 2) * has_missile_i`
          3: cos angle from i's facing to j (`+1` = straight ahead of i)
          4: sin angle from i's facing to j (`+1` = right of i, `-1` = left)
          5: cos angle from j's facing to i (`+1` = i faces j's frontal shield, `0` = flank, `-1` = rear)
          6: abs(sin angle from j's facing to i) (`1` = pure 90-deg flank)
          7: relative closing speed `((v_i - v_j) . u_ij) / 10` (m/s / 10)
          8: elevation delta `clamp((gh_i - gh_j) / 20, -2, 2)`
          9: observable direct-fire geometric LOS (`1.0` clear / arching shooter, `0.0` blocked by standing ally or non-shooter)
         10: same-side indicator (`1.0` ally pair, `0.0` otherwise)
         11: opposite-side indicator (`1.0` enemy pair, `0.0` otherwise)
  - 3-layer Pre-LN Transformer (`d_model=128`, `n_heads=4`, `d_ff=256`) with pairwise attention bias +
    attention-weighted edge value aggregation.
  - Zero-init migration helper (`RelZeroAdapter`) guarantees `max_diff == 0.0` when attached to
    pretrained `OperativeNet` (`hybrid_v14_ppo`) and `TacticNet3` (`s4_rl_p13`).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.cards.passport import SIZE as PASSPORT_DIM
from net.operative import frame as FR
from net.tactic import cfg as tcfg
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from sim import geometry as GEO

EDGE_DIM = 12
EDGE_NAMES = (
    "dist_log",
    "rect_gap",
    "range_margin",
    "cos_i_to_j",
    "sin_i_to_j",
    "cos_j_to_i",
    "abs_sin_j_to_i",
    "closing_speed",
    "dh_ij",
    "direct_los",
    "same_side",
    "opp_side",
)

# Node feature layout (100% observable, enemy hidden fields masked identically to net/tactic/rows.py):
#   passport (69) + live (22) + side_oh (2) + eff (50) + cstats (15) + arsenal (24) = 182
NODE_DIM = PASSPORT_DIM + 22 + 2 + 2 * TR.E + RW.C + 3 * TR.A
assert NODE_DIM == 182, NODE_DIM

SPR_TARGETS = ("d_hp", "d_mp", "in_melee", "firing", "routing")
SPR_HORIZONS = (5, 15)


def observable_masks(raw: torch.Tensor, side: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(own_alive, en_vis, mask)` each `[B, N]` bool strictly from observable `raw` fields."""
    I = TR.I
    s = raw[..., I["side"]].round().long()
    alive = (raw[..., I["alive"]] > 0) & (s > 0)
    sd = side.view(-1, 1).to(s.device)
    own = alive & (s == sd)
    en = alive & (s != sd) & (raw[..., I["vis"]] > 0)
    mask = own | en
    return own, en, mask


def compute_direct_los(
    x: torch.Tensor,
    z: torch.Tensor,
    gh: torch.Tensor,
    front: torch.Tensor,
    depth: torch.Tensor,
    card: torch.Tensor,
    side_l: torch.Tensor,
    standing: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """[B, N, N] observable geometric direct-fire LOS from unit i to unit j.

    Uses strictly observable fields `(x, z, gh, front, depth, side, standing, passport)`:
      - For non-missile units: 0.0.
      - For arching missile units (`direct <= 0.5`): 1.0 to visible enemies within 1.15 * range, else 0.0.
      - For direct-fire missile units (`direct > 0.5`): 1.0 if enemy j is within 1.15 * range AND no standing
        friendly unit k (k != i, j) blocks the line of sight between i and j (lateral offset < max(0.5*front_k, 4m)
        and ray height at k < gh_k + 2.2m), else 0.0.
    Fully vectorized over `[B, N, N, N]`, world rotation/translation invariant!
    """
    B, N = x.shape
    dev = x.device
    has_miss = card[..., 28] > 0.5
    is_direct = has_miss & (card[..., SG.DIRECT_COL] > 0.5)
    rng_m = (card[..., SG.RANGE_COL] * 500.0).clamp(min=0.0)

    dx = x[:, None, :] - x[:, :, None]                                         # [B, N, N] i -> j
    dz = z[:, None, :] - z[:, :, None]
    d2 = dx * dx + dz * dz
    d = torch.sqrt(d2.clamp(min=1e-6))

    opp = mask[:, :, None] & mask[:, None, :] & (side_l[:, :, None] != side_l[:, None, :])
    in_rng = opp & has_miss[:, :, None] & (d <= (rng_m[:, :, None] * 1.15 + 1.0))

    # Default: arching shooters have unobstructed LOS to in-range enemies
    los = in_rng.float()

    # Check friendly standing blockers for direct-fire units
    need_dir = is_direct & mask
    if bool(need_dir.any()):
        # Segment i -> j, test every k as potential friendly standing blocker
        # t_ijk = ((p_k - p_i) . (p_j - p_i)) / |p_j - p_i|^2
        ux = dx / d                                                            # [B, N, N]
        uz = dz / d
        # [B, i, j, k]
        pk_x = x[:, None, None, :] - x[:, :, None, None]                       # k - i
        pk_z = z[:, None, None, :] - z[:, :, None, None]
        proj = pk_x * ux[:, :, :, None] + pk_z * uz[:, :, :, None]             # along ray (m)
        t_frac = proj / d[:, :, :, None].clamp(min=1.0)
        perp = (pk_x * (-uz[:, :, :, None]) + pk_z * ux[:, :, :, None]).abs()  # lateral dist (m)

        # Effective blocker half-width (observable front/depth)
        rad_k = (0.5 * torch.maximum(front, depth)).clamp(min=4.0, max=30.0)   # [B, N]
        # Ray height at k (linear interpolation of observable ground height + unit eye height 1.6m)
        h_i = gh[:, :, None, None] + 1.6
        h_j = gh[:, None, :, None] + 1.6
        h_ray = h_i + t_frac.clamp(0.0, 1.0) * (h_j - h_i)
        h_blk = gh[:, None, None, :] + 2.2

        idx = torch.arange(N, device=dev)
        not_ij = (idx[None, None, :] != idx[:, None, None]) & (idx[None, None, :] != idx[None, :, None])  # [N, N, N]
        ally_k = (side_l[:, :, None, None] == side_l[:, None, None, :]) & standing[:, None, None, :] & mask[:, None, None, :]

        blocked_k = (
            ally_k
            & not_ij[None]
            & (t_frac > 0.05)
            & (t_frac < 0.95)
            & (perp < rad_k[:, None, None, :])
            & (h_ray < h_blk)
        )
        any_blk = blocked_k.any(dim=-1)                                        # [B, N, N]
        dir_los = (in_rng & ~any_blk).float()
        los = torch.where(is_direct[:, :, None], dir_los, los)

    return los * (mask[:, :, None] & mask[:, None, :]).float()


def build_edge_features(
    raw: torch.Tensor,
    card: torch.Tensor,
    side: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute world-rotation-invariant pairwise geometric relation tensor `E_ij [B, N, N, 12]` and `mask [B, N]`.

    Strictly observable: uses only `(x, z, b, vx, vz, front, depth, gh, side, alive, vis, r, s)` from `raw`
    and static passport columns from `card`. Hidden enemies are zeroed out completely.
    """
    I = TR.I
    own, en, mask = observable_masks(raw, side)
    pair_mask = mask[:, :, None] & mask[:, None, :]

    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b = raw[..., I["b"]].float()
    vx = raw[..., I["vx"]].float()
    vz = raw[..., I["vz"]].float()
    front = raw[..., I["front"]].float().clamp(min=1.0)
    depth = raw[..., I["depth"]].float().clamp(min=1.0)
    gh = raw[..., I["gh"]].float()
    side_l = raw[..., I["side"]].round().long()
    standing = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)

    # Zero hidden / dead slots before pairwise math so hidden enemies never leak into any pair
    mf = mask.float()
    x_m = x * mf
    z_m = z * mf
    vx_m = vx * mf
    vz_m = vz * mf
    gh_m = gh * mf

    dx = x_m[:, None, :] - x_m[:, :, None]                                     # [B, N, N] i -> j
    dz = z_m[:, None, :] - z_m[:, :, None]
    d = torch.sqrt((dx * dx + dz * dz).clamp(min=1e-6))
    ux = dx / d
    uz = dz / d

    # 0. Log center distance
    dist_log = torch.log1p(d / 50.0) / 3.0

    # 1. Exact formation rectangle gap (edge-to-edge, world rotation invariant!)
    rgap = GEO.rect_gap(x_m, z_m, b, front, depth)                             # [B, N, N]
    rect_gap_norm = (rgap / 100.0).clamp(-1.0, 4.0)

    # 2. Missile range margin of i towards j
    has_miss = (card[..., 28].float() > 0.5).float()
    rng_m = (card[..., SG.RANGE_COL].float() * 500.0).clamp(min=0.0)
    range_margin = ((rng_m[:, :, None] - d) / 100.0).clamp(-2.0, 2.0) * has_miss[:, :, None]

    # Facing vectors: (sin b, cos b), right vectors: (cos b, -sin b)
    br = b * (math.pi / 180.0)
    fx = torch.sin(br)
    fz = torch.cos(br)
    rx = fz
    rz = -fx

    # 3, 4. Angle from i's facing to j
    cos_i_to_j = (ux * fx[:, :, None] + uz * fz[:, :, None]).clamp(-1.0, 1.0)
    sin_i_to_j = (ux * rx[:, :, None] + uz * rz[:, :, None]).clamp(-1.0, 1.0)

    # 5, 6. Angle from j's facing to i (frontal shield / flank / rear!)
    # Vector j -> i is (-ux, -uz)
    cos_j_to_i = ((-ux) * fx[:, None, :] + (-uz) * fz[:, None, :]).clamp(-1.0, 1.0)
    sin_j_to_i = ((-ux) * rx[:, None, :] + (-uz) * rz[:, None, :]).clamp(-1.0, 1.0)
    abs_sin_j_to_i = sin_j_to_i.abs()

    # Zero directional cosines on diagonal (i == j)
    B, N = x.shape
    eye = torch.eye(N, dtype=torch.bool, device=raw.device)[None]
    cos_i_to_j = torch.where(eye, torch.zeros_like(cos_i_to_j), cos_i_to_j)
    sin_i_to_j = torch.where(eye, torch.zeros_like(sin_i_to_j), sin_i_to_j)
    cos_j_to_i = torch.where(eye, torch.zeros_like(cos_j_to_i), cos_j_to_i)
    abs_sin_j_to_i = torch.where(eye, torch.zeros_like(abs_sin_j_to_i), abs_sin_j_to_i)

    # 7. Relative closing speed of i and j along i -> j
    dvx = vx_m[:, :, None] - vx_m[:, None, :]
    dvz = vz_m[:, :, None] - vz_m[:, None, :]
    closing = ((dvx * ux + dvz * uz) / 10.0).clamp(-3.0, 3.0)
    closing = torch.where(eye, torch.zeros_like(closing), closing)

    # 8. Elevation delta (gh_i - gh_j) / 20
    dh_ij = ((gh_m[:, :, None] - gh_m[:, None, :]) / 20.0).clamp(-2.0, 2.0)

    # 9. Observable geometric direct-fire LOS
    dlos = compute_direct_los(x_m, z_m, gh_m, front, depth, card.float(), side_l, standing, mask)

    # 10, 11. Same / opposite side
    same_side = (side_l[:, :, None] == side_l[:, None, :]).float() * (~eye).float()
    opp_side = (side_l[:, :, None] != side_l[:, None, :]).float()

    edge = torch.stack(
        [
            dist_log,
            rect_gap_norm,
            range_margin,
            cos_i_to_j,
            sin_i_to_j,
            cos_j_to_i,
            abs_sin_j_to_i,
            closing,
            dh_ij,
            dlos,
            same_side,
            opp_side,
        ],
        dim=-1,
    )
    edge = torch.where(pair_mask[..., None], edge, torch.zeros((), dtype=edge.dtype, device=edge.device))
    return edge, mask


def build_node_features(
    raw: torch.Tensor,
    card: torch.Tensor,
    side: torch.Tensor,
    axes: Optional[FR.Axes] = None,
    bounds: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `[B, N, 182]` observable per-unit features in field axes + `mask [B, N]`."""
    I = TR.I
    own, en, mask = observable_masks(raw, side)
    if axes is None:
        axes = FR.Axes.of(raw, side, bounds)

    c = tcfg()
    spd = float(c["speed_ms"])
    size = float(c["size_m"])
    place_m = float(FR.cfg()["place_m"])
    h_m = float(c["height_m"])
    h_cap = float(c["height_cap"])

    s_pos, f_pos = axes.local(raw[..., I["x"]].float(), raw[..., I["z"]].float())
    h0 = FR.ground_at(raw, axes.cx[:, None], axes.cz[:, None])
    dh = ((raw[..., I["gh"]].float() - h0) / h_m).clamp(-h_cap, h_cap)

    hdg = axes.heading[:, None].float()
    rel = (raw[..., I["b"]].float() - hdg) * TR.DEG
    hr = hdg * TR.DEG
    co, sn = torch.cos(hr), torch.sin(hr)
    vx, vz = raw[..., I["vx"]].float(), raw[..., I["vz"]].float()

    live = torch.stack(
        [
            s_pos / place_m,
            f_pos / place_m,
            torch.cos(rel),
            torch.sin(rel),
            (vx * co - vz * sn) / spd,
            (vx * sn + vz * co) / spd,
            raw[..., I["front"]].float() / size,
            raw[..., I["depth"]].float() / size,
            raw[..., I["men"]].float(),
            raw[..., I["hp"]].float(),
            raw[..., I["mp"]].float(),
            raw[..., I["ms"]].float() / 7.0,
            raw[..., I["r"]].float(),
            raw[..., I["s"]].float(),
            raw[..., I["w"]].float(),
            raw[..., I["m"]].float(),
            raw[..., I["mv"]].float(),
            raw[..., I["f"]].float(),
            raw[..., I["fire"]].float(),
            raw[..., I["fat"]].float() / 5.0,
            raw[..., I["ammo"]].float(),
            dh,
        ],
        dim=-1,
    )
    side_oh = torch.stack([own.float(), en.float()], dim=-1)

    # Effects, current stats, and arsenal (exact same enemy masking as net/tactic/rows.py!)
    d = RW._on_device(raw.device)
    e0 = I["e_" + TR.EFFECTS[0][0]]
    clk = raw[..., e0:e0 + TR.E].float()
    mine_f = own.float()
    on = (clk > 0) & (d["seen"] | own[..., None])
    dur = d["dur"]
    left = torch.where(dur > 0, (1.0 - clk / dur.clamp(min=1e-6)).clamp(0.0, 1.0), torch.zeros_like(clk)) * on.float() * mine_f[..., None]
    eff = torch.stack([on.float(), left], dim=-1).flatten(-2)

    has = (raw[..., I["a_has"]].long()[..., None] & d["abits"]) != 0
    act, full = d["act"], d["full"]
    a_on = raw[..., I["a_on0"]:I["a_on0"] + TR.A].float()
    a_cd = raw[..., I["a_cd0"]:I["a_cd0"] + TR.A].float()
    active = (a_on > 0) & has
    passive = (full <= 0) & has
    on_share = torch.where(
        en[..., None],
        active.float(),
        torch.where(act > 0, (a_on / act.clamp(min=1e-6)).clamp(0.0, 1.0), torch.zeros_like(a_on)) * has.float(),
    )
    cd_share = torch.where(full > 0, (a_cd / full.clamp(min=1e-6)).clamp(0.0, 1.0), torch.zeros_like(a_cd)) * has.float() * mine_f[..., None]
    ars = torch.stack([has.float(), cd_share, on_share], dim=-1).flatten(-2)

    now = RW.stats_now(card.float(), on, active | passive, raw[..., I["rx"]].float())
    node = torch.cat([card.float(), live, side_oh, eff, now, ars], dim=-1)
    node = torch.where(mask[..., None], node, torch.zeros((), dtype=node.dtype, device=node.device))
    return node, mask


def build_rel_inputs(
    raw: torch.Tensor,
    card: torch.Tensor,
    side: torch.Tensor,
    axes: Optional[FR.Axes] = None,
    bounds: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Single entry point shared 1:1 by sim and WH3 bridge."""
    node, mask = build_node_features(raw, card, side, axes=axes, bounds=bounds)
    edge, _ = build_edge_features(raw, card, side)
    return {"node": node, "edge": edge, "mask": mask}


class RelTransformerLayer(nn.Module):
    """Pre-LN Multi-Head Self-Attention with pairwise geometric bias + attention-weighted edge readout."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, d_edge_val: int = 16, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(d_edge_val, n_heads)
        self.edge_val_proj = nn.Linear(n_heads * d_edge_val, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ls1 = nn.Parameter(torch.full((d_model,), 0.1))

        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.ls2 = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, x: torch.Tensor, edge_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D], edge_emb: [B, N, N, d_e], mask: [B, N] bool."""
        B, N, D = x.shape
        H, Dh = self.n_heads, self.d_head

        h = self.ln1(x)
        qkv = self.qkv(h).view(B, N, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)                                       # [B, H, N, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        bias = self.edge_bias(edge_emb).permute(0, 3, 1, 2)                    # [B, H, N, N]
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + bias
        # Mask invalid keys in FP32 so FP16/BF16 autocast never overflows on -1e9
        key_ok = mask[:, None, None, :]                                        # [B, 1, 1, N]
        logits_f = logits.float().masked_fill(~key_ok, -1e9)
        attn = F.softmax(logits_f, dim=-1)
        attn = (attn * mask[:, None, :, None].float()).to(v.dtype)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        # Edge value readout: [B, H, N, N] x [B, 1, N, N, d_e] -> [B, H, N, d_e]
        e_agg = torch.einsum("bhij,bijd->bhid", attn, edge_emb).transpose(1, 2).contiguous().view(B, N, -1)
        x = x + self.drop(self.ls1 * (self.out_proj(ctx) + self.edge_val_proj(e_agg)))

        h2 = self.ln2(x)
        x = x + self.drop(self.ls2 * self.ff2(F.gelu(self.ff1(h2))))
        return torch.where(mask[..., None], x, torch.zeros((), dtype=x.dtype, device=x.device))


class RelEntityBackbone(nn.Module):
    """Unified 3-layer width-128 relational transformer computed ONCE per `[B, 40]` battlefield tick."""

    def __init__(
        self,
        d_node: int = NODE_DIM,
        d_edge: int = EDGE_DIM,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 256,
        d_edge_val: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.node_in = nn.Sequential(
            nn.Linear(d_node, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(d_edge, d_edge_val),
            nn.GELU(),
            nn.Linear(d_edge_val, d_edge_val),
        )
        self.layers = nn.ModuleList(
            RelTransformerLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, d_edge_val=d_edge_val, dropout=dropout)
            for _ in range(n_layers)
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward_tensors(self, node: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[B, N, d_model] entity embeddings from pre-built observable tensors."""
        h = self.node_in(node)
        h = torch.where(mask[..., None], h, torch.zeros((), dtype=h.dtype, device=h.device))
        e = self.edge_in(edge)
        for layer in self.layers:
            h = layer(h, e, mask)
        h = self.ln_out(h)
        return torch.where(mask[..., None], h, torch.zeros((), dtype=h.dtype, device=h.device))

    def forward(
        self,
        raw: torch.Tensor,
        card: torch.Tensor,
        side: torch.Tensor,
        axes: Optional[FR.Axes] = None,
        bounds: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        inp = build_rel_inputs(raw, card, side, axes=axes, bounds=bounds)
        h = self.forward_tensors(inp["node"], inp["edge"], inp["mask"])
        return {"h": h, "mask": inp["mask"], "node": inp["node"], "edge": inp["edge"]}


class ZeroInitRelProj(nn.Module):
    """Exact 0-init linear residual projection (`max_diff == 0.0` at step 0) for OperativeNet / TacticNet3."""

    def __init__(self, d_in: int = 128, d_out: int = 128):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    def forward(self, h_full: torch.Tensor, slot: torch.Tensor, mask: torch.Tensor, bi: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Gather `[B, N, d_in]` into `[R, K, d_out]` by `slot [R, K]` (and optional battle index `bi [R]`)."""
        src = h_full if bi is None else h_full[bi]
        sl_c = slot.clamp(min=0)
        gathered = src.gather(1, sl_c[..., None].expand(-1, -1, src.shape[-1]))
        out = self.proj(gathered)
        return torch.where(mask[..., None], out, torch.zeros((), dtype=out.dtype, device=out.device))


class SPRPhysicsHead(nn.Module):
    """1-step physical self-prediction head (`+5s` and `+15s`: ΔHP, ΔMP, melee, firing, routing)."""

    def __init__(self, d_in: int, d_hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, len(SPR_HORIZONS) * len(SPR_TARGETS)),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [..., d_in] -> [..., 2, 5] where dim -2 is (+5s, +15s) and dim -1 is (d_hp, d_mp, melee, fire, rout)."""
        out = self.net(z)
        return out.view(*z.shape[:-1], len(SPR_HORIZONS), len(SPR_TARGETS))
