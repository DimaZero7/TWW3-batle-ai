"""Stage 2 Relational Entity Backbone (`RelEntityBackboneV2`) + Physical SPR Head v2.

Computed ONCE per 5s tick on the full battlefield `[B, N]` (`N <= 40`) and shared across
`TacticNet4` (every 5s) and `OperativeNet2` (every 15s, reusing the 5s tick embedding).
Zero `card8`, 100% observable (`sim == bridge` parity), SE(2)-invariant, zero `vis == 0` leak.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import rel_backbone as RB1
from net.common import remaining_value as RV
from net.common import vision_v2 as V2
from net.operative import frame as FR

SPR_V2_HORIZONS: Tuple[int, ...] = (5, 15)
SPR_V2_TARGETS: Tuple[str, ...] = (
    "d_hp",
    "d_mp",
    "melee",
    "real_ammo_spent",
    "rout",
    "terrain_los",
)


class RelEntityBackboneV2(nn.Module):
    """Unified 3-layer width-128 Pre-LN Relational Transformer (`Node=155/152`, `Edge=18`, `0 card8`)."""

    def __init__(
        self,
        d_node: int = V2.NODE_V2_DIM,
        d_edge: int = V2.EDGE_V2_DIM,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 256,
        d_edge_val: int = 16,
        dropout: float = 0.0,
        include_threat: bool = True,
    ):
        super().__init__()
        self.d_node = int(d_node)
        self.d_edge = int(d_edge)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.d_edge_val = int(d_edge_val)
        self.include_threat = bool(include_threat)
        self.node_in = nn.Sequential(
            nn.Linear(self.d_node, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(self.d_edge, self.d_edge_val),
            nn.GELU(),
            nn.Linear(self.d_edge_val, self.d_edge_val),
        )
        self.layers = nn.ModuleList(
            RB1.RelTransformerLayer(
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                d_edge_val=self.d_edge_val,
                dropout=float(dropout),
            )
            for _ in range(self.n_layers)
        )
        self.ln_out = nn.LayerNorm(self.d_model)

    def init_transformer_from_v1(self, bb_v1_or_sd: Any) -> Dict[str, Any]:
        """Transfer compatible Pre-LN `RelTransformerLayer` + `ln_out` weights from a Rel v1 model or state_dict."""
        if isinstance(bb_v1_or_sd, nn.Module):
            sd = bb_v1_or_sd.state_dict()
        elif isinstance(bb_v1_or_sd, Mapping):
            sd = dict(bb_v1_or_sd)
        else:
            raise TypeError(f"Expected nn.Module or mapping, got {type(bb_v1_or_sd).__name__}")
        layers_sd = {k[len("layers."):]: v for k, v in sd.items() if k.startswith("layers.")}
        ln_sd = {k[len("ln_out."):]: v for k, v in sd.items() if k.startswith("ln_out.")}
        if not layers_sd or not ln_sd:
            raise KeyError("Provided Rel v1 checkpoint does not contain 'layers.*' and 'ln_out.*'")
        self.layers.load_state_dict(layers_sd, strict=True)
        self.ln_out.load_state_dict(ln_sd, strict=True)
        return {"transferred_layers": len(layers_sd), "transferred_ln_out": len(ln_sd)}

    def forward_tensors(self, node: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[B, N, d_model] embeddings from pre-built observable `(node, edge, mask)` tensors."""
        h = self.node_in(node.float())
        h = torch.where(mask[..., None], h, torch.zeros((), dtype=h.dtype, device=h.device))
        e = self.edge_in(edge.float())
        for layer in self.layers:
            h = layer(h, e, mask)
        h = self.ln_out(h)
        return torch.where(mask[..., None], h, torch.zeros((), dtype=h.dtype, device=h.device))

    def forward(
        self,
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
    ) -> Dict[str, torch.Tensor]:
        inp = V2.build_v2_inputs(
            raw,
            card75,
            side,
            axes=axes,
            bounds=bounds,
            ox=ox,
            oz=oz,
            hist5=hist5,
            unit_h=unit_h,
            veg_m=veg_m,
            nav_list=nav_list,
            include_threat=self.include_threat,
        )
        h = self.forward_tensors(inp["node"], inp["edge"], inp["mask"])
        return {"h": h, "edge": inp["edge"], "mask": inp["mask"], "node": inp["node"]}


def maybe_compile_forward_tensors(
    bb: Optional[RelEntityBackboneV2],
    *,
    device: Any = None,
    no_compile: bool = False,
) -> bool:
    """Compile frozen `bb.forward_tensors` with `dynamic=True` on CUDA without altering `state_dict` keys."""
    if no_compile or bb is None:
        return False
    if getattr(bb, "_forward_tensors_compiled", False):
        return True
    if device is None:
        first_p = next(bb.parameters(), None)
        device = first_p.device if first_p is not None else torch.device("cpu")
    if torch.device(device).type != "cuda":
        return False
    if any(p.requires_grad for p in bb.parameters()):
        return False
    from sim import compiled as _C
    if _C.FORCE_EAGER:
        return False
    bb.eval()
    bb.forward_tensors = _C.compiled(bb.forward_tensors, dynamic=True)
    bb._forward_tensors_compiled = True
    return True


class SPRPhysicsHeadV2(nn.Module):
    """Step-3A self-supervised physics head (`+5s/+15s`, masked `* has_trees` trunk head, aux `V_rem`)."""

    def __init__(
        self,
        d_model: int = 128,
        d_hidden: int = 128,
        with_aux_vrem: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.unit_head = nn.Sequential(
            nn.Linear(self.d_model, int(d_hidden)),
            nn.GELU(),
            nn.Linear(int(d_hidden), int(d_hidden)),
            nn.GELU(),
            nn.Linear(int(d_hidden), len(SPR_V2_HORIZONS) * len(SPR_V2_TARGETS)),
        )
        self.trunk_q = nn.Linear(self.d_model, 32)
        self.trunk_k = nn.Linear(self.d_model, 32)
        # Strictly predict +5s future trunk_keep from observable [h_i, h_j] only (zero current edge[...,16] leakage!)
        self.trunk_out = nn.Sequential(
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.v_rem_head = (
            RV.TwinRemainingValueHead(summary_dim=self.d_model, econ_dim=0, num_bins=51)
            if with_aux_vrem
            else None
        )

    def forward(
        self,
        h: torch.Tensor,
        edge: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        econ_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, N, D = h.shape
        unit_raw = self.unit_head(h).view(B, N, len(SPR_V2_HORIZONS), len(SPR_V2_TARGETS))
        out: Dict[str, torch.Tensor] = {"unit_pred": unit_raw}
        pair = F.gelu(self.trunk_q(h)[:, :, None, :] + self.trunk_k(h)[:, None, :, :])
        out["trunk_logit"] = self.trunk_out(pair).squeeze(-1)
        if self.v_rem_head is not None:
            if mask is not None:
                mf = mask.float().unsqueeze(-1)
                h_pool = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            else:
                h_pool = h.mean(dim=1)
            vr = self.v_rem_head(h_pool, econ_feats=None)
            out["v_rem_logits_0"] = vr["logits_0"]
            out["v_rem_logits_1"] = vr["logits_1"]
            out["v_rem_pred"] = vr["v_mean"]
        return out


def compute_spr_v2_loss(
    pred: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    spr_head: SPRPhysicsHeadV2,
    *,
    trunk_weight: float = 0.5,
    vrem_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute masked Step-3A multi-horizon SPR loss + `* has_trees` trunk loss + optional aux `V_rem`."""
    up = pred["unit_pred"]  # [B, N, 2, 6]
    # Continuous targets (d_hp, d_mp, real_ammo_spent): indices (0, 1, 3)
    # Binary targets (melee, rout, terrain_los): indices (2, 4, 5)
    gt = targets["unit_gt"]  # [B, N, 2, 6]
    valid_h = targets["unit_valid"] & mask[:, :, None]  # [B, N, 2]
    vf = valid_h.float()
    denom = vf.sum().clamp(min=1.0)

    cont_idx = (0, 1, 3)
    loss_cont = torch.zeros((), dtype=torch.float32, device=up.device)
    for ci in cont_idx:
        l_ci = F.smooth_l1_loss(up[..., ci].float(), gt[..., ci].float(), beta=0.1, reduction="none")
        loss_cont = loss_cont + (l_ci * vf).sum() / denom

    bin_idx = (2, 4, 5)
    loss_bin = torch.zeros((), dtype=torch.float32, device=up.device)
    tlv = targets.get("terr_los_valid")
    for bi_t in bin_idx:
        if bi_t == 5 and tlv is not None:
            vf_b = (valid_h & tlv.bool() & mask[:, :, None]).float()
            denom_b = vf_b.sum().clamp(min=1.0)
        else:
            vf_b = vf
            denom_b = denom
        l_bi = F.binary_cross_entropy_with_logits(
            up[..., bi_t].float(), gt[..., bi_t].float().clamp(0.0, 1.0), reduction="none",
        )
        loss_bin = loss_bin + (l_bi * vf_b).sum() / denom_b

    # Strictly mask trunk_keep loss by `* has_trees` so maps without trees.npz contribute 0.0!
    loss_trunk = torch.zeros((), dtype=torch.float32, device=up.device)
    if "trunk_logit" in pred and "trunk_gt" in targets and "trunk_mask" in targets and "has_trees" in targets:
        tm = targets["trunk_mask"].bool() & targets["has_trees"].bool()[:, None, None]
        if bool(tm.any()):
            tl = F.binary_cross_entropy_with_logits(
                pred["trunk_logit"].float(),
                targets["trunk_gt"].float().clamp(0.0, 1.0),
                reduction="none",
            )
            loss_trunk = (tl * tm.float()).sum() / tm.float().sum().clamp(min=1.0)

    loss_vrem = torch.zeros((), dtype=torch.float32, device=up.device)
    if (
        spr_head.v_rem_head is not None
        and "v_rem_logits_0" in pred
        and "v_rem_gt" in targets
    ):
        vr_tgt = targets["v_rem_gt"].float()
        vr_w = targets.get("v_rem_valid")
        l0 = spr_head.v_rem_head.support.loss(pred["v_rem_logits_0"], vr_tgt, weights=vr_w)["loss"]
        l1 = spr_head.v_rem_head.support.loss(pred["v_rem_logits_1"], vr_tgt, weights=vr_w)["loss"]
        loss_vrem = 0.5 * (l0 + l1)

    total = loss_cont + loss_bin + float(trunk_weight) * loss_trunk + float(vrem_weight) * loss_vrem
    stats = {
        "loss": float(total.detach().item()),
        "cont": float(loss_cont.detach().item()),
        "bin": float(loss_bin.detach().item()),
        "trunk": float(loss_trunk.detach().item()),
        "vrem": float(loss_vrem.detach().item()),
    }
    return total, stats
