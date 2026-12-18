"""Standalone remaining-utility critic on frozen BB2 observations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from net.common import remaining_value as RV
from net.common import vision_v2 as V2
from net.operative import ckpt as OC


def pool_bb2_512(h_bb2: torch.Tensor, raw_state: torch.Tensor) -> torch.Tensor:
    """Pool side 1 and visible opponents in HybridRollout slot order."""
    if h_bb2.ndim != 3 or h_bb2.shape[-1] != 128 or h_bb2.shape[:2] != raw_state.shape[:2]:
        raise ValueError("Expected BB2 [B,N,128] aligned with raw_state [B,N,F]")
    if h_bb2.shape[1] == 0:
        return h_bb2.new_zeros((h_bb2.shape[0], 512))
    side = torch.ones(h_bb2.shape[0], dtype=torch.long, device=raw_state.device)
    own_alive, en_vis_alive, _ = V2.observable_masks(raw_state, side)

    def pool(mask):
        valid = mask.unsqueeze(-1)
        count = valid.sum(dim=1)
        # Multiplication by zero would propagate NaNs from hidden slots.
        mean = h_bb2.masked_fill(~valid, 0.0).sum(dim=1) / count.clamp_min(1)
        peak = h_bb2.masked_fill(~valid, -torch.inf).amax(dim=1)
        return mean, peak.masked_fill(count == 0, 0.0)

    return torch.cat((*pool(own_alive), *pool(en_vis_alive)), dim=-1)


class BB2RemainingValueHead(RV.TwinRemainingValueHead):
    def __init__(
        self, summary_dim: int = 512, econ_dim: int = 12, hidden: int = 96,
        n_bins: int = 51, v_min: float = -5.0, v_max: float = 5.0, sigma_ratio: float = 0.75,
    ):
        super().__init__(summary_dim=summary_dim, econ_dim=econ_dim, hidden=hidden,
                         num_bins=n_bins, v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio)
        # HL-Gauss centers and edges are non-persistent buffers.
        self.config = dict(summary_dim=summary_dim, econ_dim=econ_dim, hidden=hidden,
                           n_bins=n_bins, v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio)


def save_vrem_v2(path: str | Path, head: BB2RemainingValueHead, meta: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OC._atomic_save_obj({
        "kind": "vrem_v2", "config": head.config, "meta": dict(meta),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }, path)


def load_vrem_v2(
    path: str | Path, device: str | torch.device = "cpu",
) -> tuple[BB2RemainingValueHead, dict[str, Any]]:
    OC._verify_sidecar_if_present(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("kind") != "vrem_v2":
        raise ValueError(f"{path}: expected a standalone vrem_v2 checkpoint")
    head = BB2RemainingValueHead(**ck["config"])
    head.load_state_dict(ck["state_dict"], strict=True)
    return head.to(device).eval().requires_grad_(False), ck["meta"]
