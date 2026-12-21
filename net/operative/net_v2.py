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
from net.common.intent import D_OP_INTENT
from net.operative import cfg as ocfg
from net.operative import groups as GR
from net.operative import inputs as OIN
from net.operative import net as ONN
from net.tactic import cfg as tcfg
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


REFORMS = ("NONE", "SPLIT", "TRANSFER", "SWAP")


class AtomicKind(nn.Linear):
    """Unit input scale so Adam updates match original logit units."""
    gain = 1.

    def forward(self, summary):
        return super().forward(summary)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.gain != 1.:
            destination[prefix+"weight"] = destination[prefix+"weight"]*self.gain

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix+"weight"
        if key in state_dict and self.gain != 1.:
            state_dict[key] = state_dict[key]/self.gain
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Stage3Heads(nn.Module):
    """Factorized single transaction. Unit pointers address observation rows, never UIDs."""

    def __init__(self, width):
        super().__init__()
        self.kind = AtomicKind(width, 4)
        self.groups = nn.Linear(width, 2)
        self.units = nn.Linear(width, 2)
        # Each coordination field has a zero-index residual (inherit the decoded order).
        self.coord = nn.Linear(width, 5 + GR.GMAX+2 + 14 + 3)
        # Pre-action state trend under KEEP, one target per parent.
        # Q_rem_60, Q_rem_180, d_trade_60, d_trade_180, logit_stall, logit_timeout
        self.trend = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 6))
        # Risk-aware 0-init residual mapping stop-grad([d_trade_60, d_trade_180]) -> summary.
        self.trend_to_summary = nn.Linear(2, width)
        # Risk-aware 0-init residual mapping stop-grad([sigmoid(logit_stall), tanh(Q_rem_180)]) -> summary.
        self.trend_risk_to_summary = nn.Linear(2, width)
        # 0-init frame-invariant Strategist -> Operative intent residual -> group tokens.
        self.intent_to_tokens = nn.Linear(D_OP_INTENT, width)
        for layer in (
            self.kind, self.groups, self.units, self.coord, self.trend[-1],
            self.trend_to_summary, self.trend_risk_to_summary, self.intent_to_tokens,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.kind.bias[:1], .5)  # NONE prior, ~35.5% with all kinds legal

    def forward(self, enc, trend=None):
        summary = enc["summary"]
        if trend is None:
            trend = self.trend(summary)
        tokens = enc["tokens"] + summary[:, None]
        return dict(kind=self.kind(summary), groups=self.groups(tokens), units=self.units(enc["units"]),
                    coord=self.coord(tokens), trend=trend)


class _Decision:
    """Shared conditional sampling, greedy decoding and exact teacher-forced replay."""

    def __init__(self, heads, ctx, given, greedy, collect, return_aux):
        self.h, self.ctx, self.given = heads, ctx, given or {}
        self.greedy, self.collect = greedy, collect
        self.score = return_aux or collect or torch.is_grad_enabled() or not greedy or bool(given)
        self.act, self.steps = {}, []
        self.lp = heads["kind"].new_zeros(len(ctx.own), dtype=torch.float32)
        self.count = torch.zeros_like(self.lp)
        self.bad = torch.zeros_like(self.lp, dtype=torch.bool)

    def pick(self, name, logits, legal, use, *, record_kl: bool = True):
        valid = legal | ~use[..., None]
        scores = logits.masked_fill(~valid, ONN.NEG)
        choice = ONN._pick(scores, self.given.get(name), self.greedy, strict=False)
        if name in self.given:
            self.bad |= ((choice != self.given[name]) & use).reshape(len(use), -1).any(1)
        choice = torch.where(use, choice, 0)
        self.act[name] = choice
        has_choice = valid.sum(-1) > 1
        score_use = use & has_choice
        if self.score:
            lp = scores.float().log_softmax(-1).gather(-1, choice.unsqueeze(-1)).squeeze(-1)
            self.lp = self.lp + (lp*score_use).reshape(len(use), -1).sum(1)
            self.count += score_use.reshape(len(use), -1).sum(1)
        if self.collect and record_kl:
            self.steps.append((name, scores.flatten(0, -2), score_use.flatten()))
        return choice

    def reform(self, budget):
        old = self.ctx.groups
        rows = self.ctx.row_group
        on = old.on
        b, g = on.shape
        idx = torch.arange(b, device=on.device)
        n = old.members().sum(2)
        other = ~torch.eye(g, dtype=torch.bool, device=on.device)
        split = (n > 1)[:, :, None] & ~on[:, None, :]
        transfer = ((n > 1)[:, :, None] & on[:, None, :] & other
                    & (n[:, None, :] < int(tcfg()["max_group"])))
        swap = on[:, :, None] & on[:, None, :] & other
        pairs = torch.stack((torch.zeros_like(split), split, transfer, swap), 1)
        legal = pairs.any(-1).any(-1)
        legal[:, 0] = True
        if budget < 2:
            legal[:, 1:] = False
        kind = self.pick("atomic", self.h["kind"], legal, legal[:, 0])
        active = kind != 0
        pair = pairs[idx, kind]
        src = self.pick("src", self.h["groups"][..., 0], pair.any(-1), active)
        dst = self.pick("dst", self.h["groups"][..., 1], pair[idx, src], active)
        first = self.pick("first", self.h["units"][..., 0], rows == src[:, None], active)
        second = self.pick("second", self.h["units"][..., 1], rows == dst[:, None], kind == 3)
        col = torch.arange(rows.shape[1], device=on.device)
        new = torch.where(active[:, None] & (col == first[:, None]), dst[:, None], rows)
        return torch.where((kind == 3)[:, None] & (col == second[:, None]), src[:, None], new), active

    def coordinate(self, out, *, coord_has_adapter: bool = True):
        new, use = out["new"], out["task"]
        g = new.G
        effect, sync, lead, pace = self.h["coord"].split((5, GR.GMAX+2, 14, 3), -1)
        if coord_has_adapter:
            partners = new.on[:, None, :] & ~torch.eye(g, dtype=torch.bool, device=use.device)
            valid = F.pad(partners, (2, 0), value=True)
            self.pick("sync", sync[..., :g+2], valid, use)
        else:
            self.act["sync"] = torch.zeros_like(use, dtype=torch.long)
        # Ground O2/T4 to Stage 2's trained action space: verbs ("hold", "destroy") and pace="any".
        effect_valid = torch.ones_like(effect, dtype=torch.bool)
        effect_valid[..., 3:] = False
        speed_valid = torch.zeros_like(pace, dtype=torch.bool)
        speed_valid[..., 0] = True
        self.pick("effect", effect, effect_valid, use)
        if coord_has_adapter:
            self.pick("lead", lead, torch.ones_like(lead, dtype=torch.bool), use)
        else:
            self.act["lead"] = torch.zeros_like(use, dtype=torch.long)
        # Static single-choice mask: skip kl_steps without a CUDA host sync.
        self.pick("speed", pace, speed_valid, use, record_kl=False)
        # Zero inherits V2 verb/pace. Explicit choices drive both T4 and IntentState.
        for key, field, vocabulary, names in (
            ("effect", new.verb, DC.VERBS, ("hold", "destroy", "tie", "avoid")),
            ("speed", new.pace, DC.PACES, ("slow", "fast")),
        ):
            table = field.new_tensor([0] + [vocabulary.index(s) for s in names])
            a = self.act[key]
            field.copy_(torch.where(a > 0, table[a], field))
        for key in ("first", "second"):
            self.act[key+"_slot"] = self.ctx.slot.gather(1, self.act[key][:, None])[:, 0].clamp_min(0)
        out["stage3"] = self.act
        out["trend"] = self.h["trend"]
        out["lp"] = out["lp"].float() + self.lp
        out["n_choices"] = out["n_choices"] + self.count
        out["masked_given"] |= self.bad
        if self.collect:
            out["kl_steps"].extend(self.steps)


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

        with torch.random.fork_rng(devices=[]):
            self.stage3 = Stage3Heads(self.d_model)
        self._coord_has_adapter = True

    _STAGE3_COUPLED_PREFIXES = (
        "trend_to_summary.",
        "trend_risk_to_summary.",
        "intent_to_tokens.",
    )

    def stage3_parameters(self):
        return self.stage3.parameters()

    def stage3_coupled_parameters(self):
        return (
            p for name, p in self.stage3.named_parameters()
            if name.startswith(self._STAGE3_COUPLED_PREFIXES)
        )

    def stage3_head_parameters(self):
        return (
            p for name, p in self.stage3.named_parameters()
            if not name.startswith(self._STAGE3_COUPLED_PREFIXES)
        )

    def legacy_parameters(self):
        return (p for name, p in self.named_parameters() if not name.startswith("stage3."))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "stage3."
        if not any(k.startswith(key) for k in state_dict):
            # Only a wholly absent extension denotes a legacy checkpoint.
            for name, value in self.stage3.state_dict().items():
                state_dict[key+name] = value if name.startswith("trend.0.") else torch.zeros_like(value)
            state_dict[key+"kind.bias"][0] = .5
        else:
            # 0-init backward compatibility for older Stage 3 checkpoints lacking optional residuals.
            for name in (
                "trend_to_summary.weight",
                "trend_to_summary.bias",
                "trend_risk_to_summary.weight",
                "trend_risk_to_summary.bias",
                "intent_to_tokens.weight",
                "intent_to_tokens.bias",
            ):
                full = key + name
                if full not in state_dict:
                    state_dict[full] = torch.zeros_like(self.stage3.state_dict()[name])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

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
        stage3_intent: bool = False,
        stage3_action=None,
        coord_has_adapter: Optional[bool] = None,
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

        rows = None
        init_used_ch = None
        enc_choose = enc
        if stage3_intent:
            if max_changes is None:
                max_changes = ctx.groups.G
            trend = self.stage3.trend(enc["summary"])
            trend_risk = torch.stack(
                (torch.sigmoid(trend[:, 4]), torch.tanh(trend[:, 1])), dim=-1
            ).detach().to(dtype=enc["summary"].dtype)
            summary_delta = (
                self.stage3.trend_to_summary(trend[:, 2:4].detach().to(dtype=enc["summary"].dtype))
                + self.stage3.trend_risk_to_summary(trend_risk)
            )
            op_intent = inp_e.get("op_intent")
            if op_intent is not None:
                op_int_t = op_intent.to(dtype=enc["tokens"].dtype, device=enc["tokens"].device)
                int_mask = (
                    ctx.groups.on.to(device=enc["tokens"].device)
                    & (op_int_t[..., 11] > 0.5)
                ).to(dtype=enc["tokens"].dtype).unsqueeze(-1)
                tok_intent = self.stage3.intent_to_tokens(op_int_t) * int_mask
                enc_s3 = dict(enc, summary=enc["summary"] + summary_delta, tokens=enc["tokens"] + tok_intent)
            else:
                enc_s3 = dict(enc, summary=enc["summary"] + summary_delta)
            enc_choose = dict(enc_s3, tokens=enc_s3["tokens"] + summary_delta[:, None])
            decision = _Decision(self.stage3(enc_s3, trend=trend), ctx, stage3_action, greedy, collect_kl, return_aux)
            rows, atomic = decision.reform(max_changes)
            # Charge 1 change for an atomic REFORM against max_changes.
            init_used_ch = atomic.long()
            # Only lock active groups whose membership changed so untouched groups can still MOVE.
            g_ids = torch.arange(ctx.groups.G, device=rows.device)[None, :, None]
            old_mem = (ctx.row_group[:, None, :] == g_ids) & ctx.own[:, None, :]
            new_mem = (rows[:, None, :] == g_ids) & ctx.own[:, None, :]
            touched = ctx.groups.on & (old_mem != new_mem).any(dim=2)
            force_keep = touched if force_keep is None else (force_keep | touched)
        out = ONN.choose(
            enc_choose,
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
            atomic_rows=rows,
            init_used_ch=init_used_ch,
            fast_infer=not self.training and not torch.is_grad_enabled(),
        )
        if oob_given is not None:
            out["masked_given"] = out["masked_given"] | oob_given
        if stage3_intent:
            if coord_has_adapter is None:
                coord_has_adapter = bool(getattr(self, "_coord_has_adapter", True))
            decision.coordinate(out, coord_has_adapter=coord_has_adapter)
        return out, enc


class OperativeCriticV2(nn.Module):
    """Scalar + optional HL-Gauss `V_rem` critic sharing `OperativeEncoderV2` architecture."""

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.enc = OperativeEncoderV2(d_model=d_model)
        self.value = nn.Linear(d_model, 1)

    def forward(self, inp: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.value(self.enc(inp)["summary"])[:, 0]
