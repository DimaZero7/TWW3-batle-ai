"""Stage 2 Operative Network (`OperativeNet2`: rel_mix=1.0 constructively, 0 card8, 0 paint_cards).

Features:
  - Strict `rel_mix = 1.0` consumer of shared `RelEntityBackboneV2` `rel_h [B, N, 128]`.
  - Permutation-invariant `GroupUnitPooling` over binary `members [B,G,K]` and `targets [B,G,K]` +
    `group_numbers[10]`, `combat_numbers[8]`, `verb_oh[4]`, `pace_oh[3]`, plus membership back-injection
    `M^T @ G_tok` and `norm(T^T) @ G_tok`.
  - Zero `card8`, zero `paint_cards`, zero `prev[82]`, zero `enc.number[G]`.
  - `MapEncoder[17x32x32]` (`OIN.layers(card=0)`), `2x Council`.
  - 100% compatible with `ONN.HEADS`, `ONN.choose`, `ONN.Ctx`, `strict_given`, `train_gumbel_crn.py`,
    and `TwinRemainingValueHead(summary_dim=128, econ_dim=12, num_bins=51)` — zero `ONN._lp_ent` patching!
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import remaining_value as RV
from net.operative import cfg as ocfg
from net.operative import groups as GR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.tactic import decide as DC
from net.tactic import net as NT

OP_MAP_CHANNELS_V2 = len(OIN.layers(card=0))
assert OP_MAP_CHANNELS_V2 == 17


class GroupUnitPooling(nn.Module):
    """Permutation-invariant pooling over binary `members [B,G,K]` & `targets [B,G,K]` + back-injection."""

    def __init__(self, width: int = 128):
        super().__init__()
        self.width = int(width)
        in_dim = (
            3 * self.width
            + GR.NUMBERS
            + GR.COMBAT_NUMBERS
            + len(DC.VERBS)
            + len(DC.PACES)
        )
        self.group_proj = nn.Sequential(
            nn.Linear(in_dim, self.width),
            nn.GELU(),
            nn.Linear(self.width, self.width),
        )
        self.back_inj = nn.Linear(2 * self.width, self.width)

    def forward(
        self,
        h_u: torch.Tensor,         # [B, K, W]
        members: torch.Tensor,     # [B, G, K] bool
        targets: torch.Tensor,     # [B, G, K] bool
        tok_numbers: torch.Tensor, # [B, G, 18]
        verb_oh: torch.Tensor,     # [B, G, 4]
        pace_oh: torch.Tensor,     # [B, G, 3]
        mask: torch.Tensor,        # [B, K] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m_f = members.float()
        t_f = targets.float()

        mean_m = torch.bmm(m_f, h_u) / m_f.sum(dim=2, keepdim=True).clamp(min=1.0)
        has_m = members.any(dim=2)[..., None].float()
        max_m = h_u[:, None, :, :].masked_fill(~members[..., None], -1e9).amax(dim=2) * has_m
        mean_t = torch.bmm(t_f, h_u) / t_f.sum(dim=2, keepdim=True).clamp(min=1.0)

        g_in = torch.cat([mean_m, max_m, mean_t, tok_numbers.float(), verb_oh.float(), pace_oh.float()], dim=-1)
        g_tok = self.group_proj(g_in) * has_m

        # Back-injection: M^T @ G_tok and norm(T^T) @ G_tok
        m_back = torch.bmm(m_f.transpose(1, 2), g_tok)
        t_cnt = t_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        t_norm = t_f / t_cnt
        t_back = torch.bmm(t_norm.transpose(1, 2), g_tok)

        h_u_out = h_u + self.back_inj(torch.cat([m_back, t_back], dim=-1))
        h_u_out = torch.where(mask[..., None], h_u_out, torch.zeros((), dtype=h_u_out.dtype, device=h_u_out.device))
        return h_u_out, g_tok


class OperativeEncoderV2(nn.Module):
    """Pure Stage-2 Operative Encoder (`rel_mix=1.0`, `Map[17x32x32]`, `2x Council`, 0 `card8`, 0 `number[g]`)."""

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.d_model = int(d_model)
        self.place_proj = nn.Linear(3, self.d_model)
        self.pool = GroupUnitPooling(width=self.d_model)
        self.map = NT.Stack((OP_MAP_CHANNELS_V2, 48, 64, 64), self.d_model)
        self.summary = nn.Linear(self.d_model + 1 + len(DC.VERBS) + len(DC.PACES), self.d_model)
        self.council = DC.Council()

    @staticmethod
    def _extract_map17(mp: torch.Tensor) -> torch.Tensor:
        if mp.shape[1] == OP_MAP_CHANNELS_V2:
            return mp
        if mp.shape[1] == len(OIN.LAYERS):
            # Drop the 16 card_mine / card_enemy channels (indices 6:22) if fed legacy 33-ch map
            return torch.cat([mp[:, :6], mp[:, 22:]], dim=1)
        raise ValueError(f"Expected 17 or 33 map channels, got {mp.shape[1]}")

    def forward(self, inp: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mask = inp["mask"]
        rel_h = inp["rel_h"]
        zero = torch.zeros((), dtype=rel_h.dtype, device=mask.device)
        sl_c = inp["slot"].clamp(min=0)
        h_gathered = rel_h.gather(1, sl_c[..., None].expand(-1, -1, self.d_model))
        h_u = torch.where(mask[..., None], h_gathered + self.place_proj(inp["place"].float()), zero)

        mp17 = self._extract_map17(inp["map"].float())
        vec, fmap = self.map(mp17)

        tok_nums = ONN._tok_numbers(inp)
        B, G, K = inp["members"].shape
        dev = mask.device
        verb_oh = inp.get("verb_oh")
        pace_oh = inp.get("pace_oh")
        if verb_oh is None:
            verb_oh = torch.zeros((B, G, len(DC.VERBS)), dtype=torch.float32, device=dev)
        if pace_oh is None:
            pace_oh = torch.zeros((B, G, len(DC.PACES)), dtype=torch.float32, device=dev)

        h_u2, g_tok = self.pool(
            h_u, inp["members"], inp["targets"], tok_nums, verb_oh, pace_oh, mask,
        )
        s = self.summary(torch.cat([vec, inp["numbers"].float(), inp["command"].float()], dim=1))

        busy = inp["tokens"][..., 0] > 0.5
        busy_cols = busy.any(dim=0)
        if bool(busy_cols.any()):
            g_act = g_tok[:, busy_cols]
            b_act = busy[:, busy_cols]
            mm = torch.cat([mask, b_act], dim=1)
            x = torch.cat([h_u2, g_act], dim=1)
            after, sm = self.council(x, s, mm)
            toks = g_tok.clone()
            toks[:, busy_cols] = torch.where(b_act[..., None], after[:, K:], g_act)
            units_out = after[:, :K]
        else:
            after, sm = self.council(h_u2, s, mask)
            toks = g_tok
            units_out = after
        return {"units": units_out, "tokens": toks, "summary": sm, "map": fmap, "mask": mask}


class OperativeNet2(nn.Module):
    """OperativeNet2 (`kind="operative_v2"`, `rel_mix=1.0`, `ONN.HEADS` + `TwinRemainingValueHead` compatible)."""

    kind = "operative_v2"

    def __init__(self, d_model: int = 128, with_v_rem: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.enc = OperativeEncoderV2(d_model=self.d_model)
        self.heads = ONN.Heads()
        self.v_rem = (
            RV.TwinRemainingValueHead(summary_dim=self.d_model, econ_dim=RV.ECON_FEAT_DIM, num_bins=51)
            if with_v_rem
            else None
        )

    @staticmethod
    def _with_group_oh(inp: Dict[str, torch.Tensor], ctx: ONN.Ctx) -> Dict[str, torch.Tensor]:
        if "verb_oh" in inp and "pace_oh" in inp:
            return inp
        out = dict(inp)
        on_f = ctx.groups.on.float().unsqueeze(-1)
        if "verb_oh" not in out:
            vb = ctx.groups.verb.clamp(0, len(DC.VERBS) - 1)
            out["verb_oh"] = F.one_hot(vb, num_classes=len(DC.VERBS)).float() * on_f
        if "pace_oh" not in out:
            pc = ctx.groups.pace.clamp(0, len(DC.PACES) - 1)
            out["pace_oh"] = F.one_hot(pc, num_classes=len(DC.PACES)).float() * on_f
        return out

    def forward(
        self,
        inp: Dict[str, torch.Tensor],
        ctx: ONN.Ctx,
        act: Optional[Dict[str, torch.Tensor]] = None,
        greedy: bool = False,
        labels: Optional[Dict[str, torch.Tensor]] = None,
        verbs_open: Optional[Sequence[str]] = None,
        max_changes: Optional[int] = None,
        g_order: Optional[Sequence[int]] = None,
        collect_kl: bool = False,
        force_keep: Optional[torch.Tensor] = None,
        collect_group_steps: bool = False,
        strict_given: bool = False,
        return_aux: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
        inp_e = self._with_group_oh(inp, ctx)
        enc = self.enc(inp_e)
        act_safe = act
        oob_given: Optional[torch.Tensor] = None
        if act is not None and strict_given:
            B = ctx.raw.shape[0]
            G = ctx.groups.G
            K = ctx.slot.shape[1]
            c = ONN.cfg()
            bounds_map = {
                "keep": (0, 3),
                "comp": (-1, G),
                "form": (0, 2),
                "target": (-1, max(K + 1, 1)),
                "turn": (0, max(int(c["sectors"]), 1)),
                "cell": (0, max(int(c["cells"]) * int(c["cells"]), 1)),
                "verb": (0, len(ONN.DC.VERBS)),
                "pace": (0, len(ONN.DC.PACES)),
            }
            act_safe = {}
            oob_given = torch.zeros(B, dtype=torch.bool, device=ctx.raw.device)
            for h_name, t_val in act.items():
                lo, hi = bounds_map.get(h_name, (0, 1 << 20))
                bad = (t_val < lo) | (t_val >= hi)
                if h_name == "keep":
                    # Only active groups evaluate `keep`
                    bad = bad & ctx.groups.on
                oob_given = oob_given | bad.reshape(B, -1).any(dim=1)
                act_safe[h_name] = t_val.clamp(lo, max(hi - 1, lo))

        out = ONN.choose(
            enc,
            inp_e,
            ctx,
            self.heads,
            act_safe,
            greedy,
            labels,
            verbs_open=verbs_open,
            max_changes=max_changes,
            g_order=g_order,
            collect_kl=collect_kl,
            force_keep=force_keep,
            collect_group_steps=collect_group_steps,
            strict_given=strict_given,
            return_aux=return_aux,
            fast_infer=not self.training and not torch.is_grad_enabled(),
        )
        if oob_given is not None:
            out["masked_given"] = out["masked_given"] | oob_given
        return out, enc


class OperativeCriticV2(nn.Module):
    """Scalar + optional HL-Gauss `V_rem` critic sharing `OperativeEncoderV2` architecture."""

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.enc = OperativeEncoderV2(d_model=d_model)
        self.value = nn.Linear(d_model, 1)

    def forward(self, inp: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.value(self.enc(inp)["summary"])[:, 0]
