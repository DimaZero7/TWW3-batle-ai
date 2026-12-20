"""Residual Distributional Critic `V_rem` (51-bin HL-Gauss + 2-head ensemble) for Group B SCOR-CF.

Strictly predicts the REMAINING campaign utility from state `s_t` to battle end:
    target(s_t) = 0.0                   if done(s_t)
    target(s_t) = U_term - Phi(s_t)     if not done(s_t)

Zero double-counting invariant with `net/common/campaign_reward.py`:
  - Full battle (`done_next = True`):
        Q_hat(s_t, a) = U_term - Phi(s_t)
  - Truncated branch (`done_next = False` at horizon `t + H`):
        Q_hat(s_t, a) = (Phi(s_{t+H}) - Phi(s_t)) + V_rem(s_{t+H})
    When `V_rem(s_{t+H}) == U_term - Phi(s_{t+H})`, `Phi(s_{t+H})` cancels identically -> `U_term - Phi(s_t)`.

Support bounds `[-5.0, +5.0]` strictly enclose the full theoretical extrema of `U_term - Phi(s_t)`
(`[-4.83, +4.08]` under `campaign_reward.DEFAULT_CONFIG`), guaranteeing 0.0% out-of-range targets.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.common import campaign_reward as CR


ECON_FEAT_DIM = 12


class HLGaussSupport(nn.Module):
    """51-bin Histogram Loss with Gaussian smoothing (Farebrother et al., 2024)."""

    def __init__(
        self,
        num_bins: int = 51,
        v_min: float = -5.0,
        v_max: float = 5.0,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        if int(num_bins) < 3:
            raise ValueError(f"num_bins must be >= 3, got {num_bins}")
        if float(v_max) <= float(v_min):
            raise ValueError(f"v_max ({v_max}) must exceed v_min ({v_min})")
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins - 1)
        self.sigma = max(float(sigma_ratio) * self.bin_width, 1e-6)

        centers = torch.linspace(self.v_min, self.v_max, self.num_bins, dtype=torch.float32)
        edges = torch.linspace(
            self.v_min - 0.5 * self.bin_width,
            self.v_max + 0.5 * self.bin_width,
            self.num_bins + 1,
            dtype=torch.float32,
        )
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("edges", edges, persistent=False)

    def target_probs(self, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert scalar targets `[...]` to HL-Gauss categorical probabilities `[..., K]` and OOB mask `[...]`."""
        y = targets.float()
        oob = (y < self.v_min) | (y > self.v_max)
        y_cl = y.clamp(self.v_min, self.v_max).unsqueeze(-1)
        edges = self.edges.to(device=y.device, dtype=torch.float32)
        inv_s2 = 1.0 / (self.sigma * math.sqrt(2.0))
        cdf = 0.5 * (1.0 + torch.erf((edges - y_cl) * inv_s2))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return probs, oob

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.centers.to(device=logits.device, dtype=torch.float32)
        return (probs * centers).sum(dim=-1)

    def distribution_std(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.centers.to(device=logits.device, dtype=torch.float32)
        mean = (probs * centers).sum(dim=-1, keepdim=True)
        var = (probs * (centers - mean).square()).sum(dim=-1).clamp(min=0.0)
        return torch.sqrt(var + 1e-12)

    def loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        probs, oob = self.target_probs(targets)
        log_p = F.log_softmax(logits.float(), dim=-1)
        ce = -(probs * log_p).sum(dim=-1)
        if weights is not None:
            w = weights.float().clamp(min=0.0)
            loss_val = (ce * w).sum() / w.sum().clamp(min=1e-8)
        else:
            loss_val = ce.mean()
        pred = self.expected_value(logits)
        return {
            "loss": loss_val,
            "ce_per_item": ce,
            "oob_frac": oob.float().mean(),
            "pred": pred,
            "mae": (pred - targets.float()).abs().mean(),
        }


def starting_gold_ratio(st_root: Any, own_side: int = 1) -> torch.Tensor:
    """Compute fixed starting army gold ratio `r0 = G_own / G_enemy` `[B]` from `st_root`."""
    u = st_root.u
    cost = u["cost"].float().clamp(min=0.0)
    side = u["side"]
    en_side = 2 if int(own_side) == 1 else 1
    g_own = (cost * (side == int(own_side)).float()).sum(dim=-1).clamp(min=1e-6)
    g_en = (cost * (side == en_side).float()).sum(dim=-1).clamp(min=1e-6)
    return g_own / g_en


def state_potential_from_root(
    st: Any,
    st_root: Any,
    *,
    own_side: int = 1,
    cfg: CR.CampaignRewardConfig = CR.DEFAULT_CONFIG,
) -> torch.Tensor:
    """Compute exact `Phi(s_t)` `[B]` anchored at `st_root` (`Phi(st_root) == 0.0`)."""
    r0 = starting_gold_ratio(st_root, own_side=own_side)
    phi0 = CR.state_potential(st_root, r0=r0, own_side=own_side, cfg=cfg)
    return CR.state_potential(st, r0=r0, phi0=phi0, own_side=own_side, cfg=cfg)


def rollout_outcome_kind(
    rollout: Any,
    *,
    timeout_on_horizon: bool = False,
    own_side: int = 1,
) -> torch.Tensor:
    """Map `HybridRollout` battle state to canonical `CR.OutcomeKind` tensor `[B]`."""
    st = rollout.st
    B = int(st.B)
    dev = st.device
    own_s = int(own_side)
    is_att = st.attacker == own_s

    # Check frozen terminal status first, then current physical battle end
    u = st.u
    alive_stand = (u["men"] > 0) & ~u["gone"] & ~u["r"]
    own_up = (alive_stand & (u["side"] == own_s)).any(dim=1)
    en_up = (alive_stand & (u["side"] != own_s) & (u["side"] > 0)).any(dim=1)
    phys_fin = (~own_up) | (~en_up) | st.done
    phys_win = phys_fin & own_up & (~en_up)
    phys_loss = phys_fin & (~own_up) & en_up
    phys_mutual = phys_fin & (~own_up) & (~en_up)
    phys_to = phys_fin & own_up & en_up

    term_paid = rollout.term_paid
    stalled = rollout.stalled
    r_win = rollout.term_win if own_s == 1 else rollout.term_loss
    r_loss = rollout.term_loss if own_s == 1 else rollout.term_win

    out = torch.full((B,), int(CR.OutcomeKind.ONGOING), dtype=torch.long, device=dev)

    # Frozen outcomes recorded at exact first terminal second
    paid_win = term_paid & r_win & (~rollout.term_stall)
    paid_stall_att = term_paid & rollout.term_stall & is_att
    paid_stall_def = term_paid & rollout.term_stall & (~is_att)
    paid_loss = term_paid & r_loss & (~rollout.term_stall)
    paid_mutual = term_paid & (~paid_win) & (~paid_loss) & (~rollout.term_stall)

    out = torch.where(paid_win, torch.full_like(out, int(CR.OutcomeKind.ROUT_WIN)), out)
    out = torch.where(paid_loss, torch.full_like(out, int(CR.OutcomeKind.ROUT_LOSS)), out)
    out = torch.where(paid_stall_att, torch.full_like(out, int(CR.OutcomeKind.STALL_ATT)), out)
    out = torch.where(paid_stall_def, torch.full_like(out, int(CR.OutcomeKind.STALL_DEF)), out)
    out = torch.where(paid_mutual, torch.full_like(out, int(CR.OutcomeKind.MUTUAL_DESTRUCTION)), out)

    # Unpaid natural/stall ends at current step
    unpaid = ~term_paid
    out = torch.where(unpaid & phys_win, torch.full_like(out, int(CR.OutcomeKind.ROUT_WIN)), out)
    out = torch.where(unpaid & phys_loss, torch.full_like(out, int(CR.OutcomeKind.ROUT_LOSS)), out)
    out = torch.where(unpaid & phys_mutual, torch.full_like(out, int(CR.OutcomeKind.MUTUAL_DESTRUCTION)), out)
    out = torch.where(unpaid & phys_to & is_att, torch.full_like(out, int(CR.OutcomeKind.TIMEOUT_ATT)), out)
    out = torch.where(unpaid & phys_to & (~is_att), torch.full_like(out, int(CR.OutcomeKind.TIMEOUT_DEF)), out)
    out = torch.where(unpaid & (~phys_fin) & stalled & is_att, torch.full_like(out, int(CR.OutcomeKind.STALL_ATT)), out)
    out = torch.where(unpaid & (~phys_fin) & stalled & (~is_att), torch.full_like(out, int(CR.OutcomeKind.STALL_DEF)), out)

    if timeout_on_horizon:
        still_open = out == int(CR.OutcomeKind.ONGOING)
        out = torch.where(still_open & is_att, torch.full_like(out, int(CR.OutcomeKind.TIMEOUT_ATT)), out)
        out = torch.where(still_open & (~is_att), torch.full_like(out, int(CR.OutcomeKind.TIMEOUT_DEF)), out)
    return out


def _terminal_u_nosync(
    st: Any,
    outcome: torch.Tensor,
    *,
    r0: torch.Tensor,
    is_attacker: torch.Tensor,
    own_side: int = 1,
    cfg: CR.CampaignRewardConfig = CR.DEFAULT_CONFIG,
) -> torch.Tensor:
    """Exact sync-free equivalent of `CR.state_terminal_utility(...)["U"]` for masked updates.

    Avoids the unconditional `.item()` check in `campaign_reward.compute_terminal_utility`.
    """
    u = st.u
    men, men0, hp, cost, side = u["men"], u["men0"], u["hp"], u["cost"], u["side"]
    c = cost.float().clamp(min=0.0)
    h = hp.float().clamp(0.0, 1.0)
    out_i = outcome.long()

    en_side = 2 if int(own_side) == 1 else 1
    m_own = (side == int(own_side)).to(c.dtype)
    m_en = (side == en_side).to(c.dtype)
    g_own = (c * m_own).sum(dim=-1).clamp(min=1e-6)
    g_en = (c * m_en).sum(dim=-1).clamp(min=1e-6)
    a_e, a_o, _ = CR.side_weights(r0.to(c.dtype), cfg)

    is_win = out_i == int(CR.OutcomeKind.ROUT_WIN)
    is_loss = out_i == int(CR.OutcomeKind.ROUT_LOSS)
    is_t_att = out_i == int(CR.OutcomeKind.TIMEOUT_ATT)
    is_t_def = out_i == int(CR.OutcomeKind.TIMEOUT_DEF)
    is_mutual = out_i == int(CR.OutcomeKind.MUTUAL_DESTRUCTION)
    is_generic_stall = out_i == int(CR.OutcomeKind.STALL)
    att_b = is_attacker.bool()
    is_stall_att = (out_i == int(CR.OutcomeKind.STALL_ATT)) | (is_generic_stall & att_b)
    is_stall_def = (out_i == int(CR.OutcomeKind.STALL_DEF)) | (is_generic_stall & ~att_b)
    is_terminal = is_win | is_loss | is_t_att | is_t_def | is_mutual | is_stall_att | is_stall_def

    zero_b = torch.zeros_like(g_own)
    thr_own = torch.where(
        is_win,
        torch.full_like(g_own, cfg.wipe_thresh_winner),
        torch.where(is_loss, torch.full_like(g_own, cfg.wipe_thresh_loser), zero_b),
    )
    thr_en = torch.where(
        is_win,
        torch.full_like(g_own, cfg.wipe_thresh_loser),
        torch.where(is_loss, torch.full_like(g_own, cfg.wipe_thresh_winner), zero_b),
    )
    thr_unit = torch.where(side == int(own_side), thr_own.unsqueeze(-1), thr_en.unsqueeze(-1))

    present = (side != 0).to(c.dtype)
    wipe = CR.unit_wipe_exact(men, men0, thr_unit, cfg=cfg) * present
    l_frac = CR.unit_loss_frac(h, wipe, cfg=cfg) * present

    E = ((c * l_frac * m_en).sum(dim=-1) / g_en).clamp(0.0, 1.0)
    O = ((c * l_frac * m_own).sum(dim=-1) / g_own).clamp(0.0, 1.0)
    X = a_e * E - a_o * O

    H_e = ((c * (1.0 - h).clamp(0.0, 1.0) * m_en).sum(dim=-1) / g_en).clamp(0.0, 1.0)
    g = (H_e / max(cfg.timeout_dmg_gate, 1e-6)).clamp(0.0, 1.0)

    stall_pen_val = max(float(cfg.stall_penalty), float(cfg.outcome_weight))
    u_base = torch.where(
        is_win,
        cfg.outcome_weight + X,
        torch.where(
            is_loss,
            -cfg.outcome_weight + X,
            torch.where(
                is_mutual,
                X,
                torch.where(
                    is_t_att,
                    cfg.timeout_att_base + X - cfg.timeout_att_camp_penalty * (1.0 - g),
                    torch.where(
                        is_t_def,
                        -cfg.timeout_def_camp_penalty * (1.0 - g) + cfg.timeout_def_trade_scale * g * X,
                        torch.where(
                            is_stall_att,
                            torch.full_like(X, -stall_pen_val),
                            zero_b,
                        ),
                    ),
                ),
            ),
        ),
    )
    return torch.where(is_terminal, u_base, zero_b).float()


class CampaignTracker:
    """Tracks frozen `campaign_reward` terminal utilities on the EXACT second each battle terminates.

    Prevents batch-neighbor contamination when battle `i` ends at `t=110s` while battle `j` runs until `t=900s`.
    """

    def __init__(
        self,
        rollout: Any,
        *,
        own_side: int = 1,
        cfg: CR.CampaignRewardConfig = CR.DEFAULT_CONFIG,
    ):
        self.own_side = int(own_side)
        self.cfg = cfg
        self.r0 = starting_gold_ratio(rollout.st_root, own_side=self.own_side)
        self.phi0 = CR.state_potential(rollout.st_root, r0=self.r0, own_side=self.own_side, cfg=self.cfg)
        B = int(rollout.B)
        dev = rollout.device
        self.frozen = torch.zeros(B, dtype=torch.bool, device=dev)
        self.u_term = torch.zeros(B, dtype=torch.float32, device=dev)
        self.outcome = torch.full((B,), int(CR.OutcomeKind.ONGOING), dtype=torch.long, device=dev)

    def potential(self, st: Any) -> torch.Tensor:
        return CR.state_potential(st, r0=self.r0, phi0=self.phi0, own_side=self.own_side, cfg=self.cfg)

    def update(self, rollout: Any, *, timeout_on_horizon: bool = False) -> None:
        oc = rollout_outcome_kind(rollout, timeout_on_horizon=timeout_on_horizon, own_side=self.own_side)
        is_term = oc != int(CR.OutcomeKind.ONGOING)
        just_now = is_term & (~self.frozen)
        u_now = _terminal_u_nosync(
            rollout.st,
            oc,
            r0=self.r0,
            is_attacker=(rollout.st.attacker == self.own_side),
            own_side=self.own_side,
            cfg=self.cfg,
        )
        self.u_term = torch.where(just_now, u_now, self.u_term)
        self.outcome = torch.where(just_now, oc, self.outcome)
        self.frozen = self.frozen | just_now

    def gather(self, idx_list: Any) -> "CampaignTracker":
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=self.r0.device)
        dst = CampaignTracker.__new__(CampaignTracker)
        dst.own_side = self.own_side
        dst.cfg = self.cfg
        dst.r0 = self.r0[idx].clone()
        dst.phi0 = self.phi0[idx].clone()
        dst.frozen = self.frozen[idx].clone()
        dst.u_term = self.u_term[idx].clone()
        dst.outcome = self.outcome[idx].clone()
        return dst


def remaining_target(
    u_term: torch.Tensor,
    phi_t: torch.Tensor,
    done_t: torch.Tensor,
) -> torch.Tensor:
    """Exact remaining-utility target for `V_rem(s_t)`: strictly `0.0` on terminal states, `U_term - Phi(s_t)` otherwise."""
    return torch.where(done_t.bool(), torch.zeros_like(u_term, dtype=torch.float32), (u_term - phi_t).float())


def truncated_branch_return(
    phi_t: torch.Tensor,
    phi_next: torch.Tensor,
    u_term_next: torch.Tensor,
    done_next: torch.Tensor,
    v_rem_next: torch.Tensor,
) -> torch.Tensor:
    """Exact truncated return `Q_hat_H(s_t, a)` with ZERO double-counting on both terminal and bootstrapped branches:
      - If `done_next`: `U_term - Phi(s_t)` (terminal `Phi=0`, `V_rem=0`).
      - Else: `(Phi(s_{t+H}) - Phi(s_t)) + V_rem(s_{t+H})`.
    """
    d = done_next.bool()
    return torch.where(
        d,
        (u_term_next - phi_t).float(),
        (phi_next - phi_t + v_rem_next).float(),
    )


def extract_economy_features(
    st: Any,
    st_root: Any,
    sec: float | torch.Tensor,
    *,
    card: Optional[torch.Tensor] = None,
    max_sec: float = 900.0,
    own_side: int = 1,
    cfg: CR.CampaignRewardConfig = CR.DEFAULT_CONFIG,
) -> torch.Tensor:
    """Compact `[B, 12]` battle-economy & clock feature vector for `TwinRemainingValueHead`."""
    u = st.u
    B = int(st.B)
    dev = st.device
    en_side = 2 if int(own_side) == 1 else 1
    cost = u["cost"].float().clamp(min=0.0)
    side = u["side"]
    m_own = (side == int(own_side)).float()
    m_en = (side == en_side).float()
    g_own = (cost * m_own).sum(dim=-1).clamp(min=1e-6)
    g_en = (cost * m_en).sum(dim=-1).clamp(min=1e-6)

    alive = ((u["men"] > 0) & (~u["gone"])).float()
    stand = alive * (~u["r"]).float()
    hp = u["hp"].float().clamp(0.0, 1.0)

    own_hp = (cost * hp * alive * m_own).sum(dim=-1) / g_own
    en_hp = (cost * hp * alive * m_en).sum(dim=-1) / g_en
    own_st = (cost * hp * stand * m_own).sum(dim=-1) / g_own
    en_st = (cost * hp * stand * m_en).sum(dim=-1) / g_en

    r0 = starting_gold_ratio(st_root, own_side=own_side)
    phi0 = CR.state_potential(st_root, r0=r0, own_side=own_side, cfg=cfg)
    phi = CR.state_potential(st, r0=r0, phi0=phi0, own_side=own_side, cfg=cfg)
    _, _, z_gold = CR.side_weights(r0, cfg=cfg)

    if torch.is_tensor(sec):
        t_frac = (sec.float().to(dev) / max(float(max_sec), 1.0)).clamp(0.0, 1.0)
    else:
        t_frac = torch.full((B,), min(max(float(sec) / max(float(max_sec), 1.0), 0.0), 1.0), device=dev)
    rem_frac = 1.0 - t_frac
    is_att = (st.attacker == int(own_side)).float()

    if card is not None:
        is_lord = card[..., 36] > 0.5  # passport.py CASTES.index('lord') = 36
        own_lord_up = ((is_lord & (side == int(own_side))) & (stand > 0.5)).any(dim=-1).float()
        en_lord_up = ((is_lord & (side == en_side)) & (stand > 0.5)).any(dim=-1).float()
    else:
        own_lord_up = torch.ones(B, device=dev)
        en_lord_up = torch.ones(B, device=dev)

    in_melee = u.get("m")
    if in_melee is not None:
        melee_frac = ((in_melee.float() > 0.5) * alive * m_own).sum(dim=-1) / m_own.sum(dim=-1).clamp(min=1.0)
    else:
        melee_frac = torch.zeros(B, device=dev)

    return torch.stack(
        [
            phi,
            t_frac,
            rem_frac,
            own_hp,
            en_hp,
            own_st,
            en_st,
            z_gold,
            is_att,
            own_lord_up,
            en_lord_up,
            melee_frac,
        ],
        dim=-1,
    )


def _make_hl_tower(in_dim: int, hidden: int, num_bins: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, num_bins),
    )
    nn.init.zeros_(net[-1].bias)
    nn.init.normal_(net[-1].weight, mean=0.0, std=0.02)
    return net


class TwinRemainingValueHead(nn.Module):
    """2-head ensemble of 51-bin HL-Gauss critics predicting `V_rem(s_t) = E[U_term - Phi(s_t)]`.

    Designed to sit atop frozen or trainable `OperativeNet.enc["summary"]` (`W=128`) plus
    explicit 12-dim battle-economy/clock features (`ECON_FEAT_DIM`).
    """

    def __init__(
        self,
        summary_dim: int = 128,
        econ_dim: int = ECON_FEAT_DIM,
        hidden: int = 128,
        num_bins: int = 51,
        v_min: float = -5.0,
        v_max: float = 5.0,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.summary_dim = int(summary_dim)
        self.econ_dim = int(econ_dim)
        self.in_dim = self.summary_dim + self.econ_dim
        self.support = HLGaussSupport(
            num_bins=num_bins, v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio,
        )
        self.head_0 = _make_hl_tower(self.in_dim, int(hidden), int(num_bins))
        self.head_1 = _make_hl_tower(self.in_dim, int(hidden), int(num_bins))

    def _concat_in(self, summary: torch.Tensor, econ_feats: Optional[torch.Tensor]) -> torch.Tensor:
        s = summary.float()
        if self.econ_dim == 0:
            return s
        if econ_feats is None:
            e = torch.zeros((*s.shape[:-1], self.econ_dim), dtype=s.dtype, device=s.device)
        else:
            e = econ_feats.float()
        return torch.cat([s, e], dim=-1)

    def forward(
        self,
        summary: torch.Tensor,
        econ_feats: Optional[torch.Tensor] = None,
        *,
        done: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self._concat_in(summary, econ_feats)
        logits_0 = self.head_0(x)
        logits_1 = self.head_1(x)
        v0 = self.support.expected_value(logits_0)
        v1 = self.support.expected_value(logits_1)
        std0 = self.support.distribution_std(logits_0)
        std1 = self.support.distribution_std(logits_1)

        if done is not None:
            live = (~done.bool()).float()
            v0 = v0 * live
            v1 = v1 * live
            std0 = std0 * live
            std1 = std1 * live

        v_mean = 0.5 * (v0 + v1)
        epistemic_std = 0.5 * (v0 - v1).abs()
        aleatoric_std = 0.5 * (std0 + std1)
        return {
            "logits_0": logits_0,
            "logits_1": logits_1,
            "v0": v0,
            "v1": v1,
            "v_mean": v_mean,
            "epistemic_std": epistemic_std,
            "aleatoric_std": aleatoric_std,
        }

    def compute_loss(
        self,
        summary: torch.Tensor,
        targets: torch.Tensor,
        econ_feats: Optional[torch.Tensor] = None,
        *,
        done: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        bootstrap_mask: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute HL-Gauss CE loss for both ensemble heads (masking terminal targets to 0.0)."""
        out = self.forward(summary, econ_feats, done=done)
        y = targets.float()
        if done is not None:
            y = torch.where(done.bool(), torch.zeros_like(y), y)
        w0 = weights
        w1 = weights
        if bootstrap_mask is not None:
            m0, m1 = bootstrap_mask
            w0 = m0.float() if w0 is None else (w0.float() * m0.float())
            w1 = m1.float() if w1 is None else (w1.float() * m1.float())
        l0 = self.support.loss(out["logits_0"], y, weights=w0)
        l1 = self.support.loss(out["logits_1"], y, weights=w1)
        total_loss = 0.5 * (l0["loss"] + l1["loss"])

        pred = out["v_mean"]
        err = pred - y
        var_y = y.var(unbiased=False).clamp(min=1e-6)
        ev = 1.0 - (err.var(unbiased=False) / var_y)
        return {
            "loss": total_loss,
            "loss_0": l0["loss"],
            "loss_1": l1["loss"],
            "oob_frac": torch.maximum(l0["oob_frac"], l1["oob_frac"]),
            "mae": err.abs().mean(),
            "rmse": torch.sqrt(err.square().mean() + 1e-12),
            "ev": ev,
            "epistemic_mean": out["epistemic_std"].mean(),
            "aleatoric_mean": out["aleatoric_std"].mean(),
            "pred": pred,
            "epistemic_std": out["epistemic_std"],
        }
