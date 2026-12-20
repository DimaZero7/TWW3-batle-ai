"""Unified Battle Economy & Telescopic PBRS Judge (`net/common/campaign_reward.py`).

Implements the 6-agent council consensus (`FINAL_SYNTHESIS.md` §2.2) as a single source of truth
for Strategist, Operative, Tactic, PPO, and CF:

  1. Real WH3 `db.pack` campaign wipe-out thresholds (`0.05` winner / `0.20` loser) on physical
     `men / men0` WITHOUT zeroing units that fled off-map (`gone=True` preserves remaining models).
     Fractional models in `sim/battle.py` use exact linear interpolation between `floor(m)` and `floor(m)+1`;
     single entities (`men0 == 1`) wipe strictly on actual death (`men <= 0`).
  2. Bounded unit loss fraction (NEVER > 100% of unit cost):
       `V(h, W) = (1 - W) * (0.40 + 0.60 * h)`
       `loss_frac = 0.60 * (1 - h) + W * (0.40 + 0.60 * h) <= 1.0`
     (living damaged unit costs up to 60% of its gold; full wipe pays the exact remaining 40%+ up to 100%).
  3. Antisymmetric terminal utility (`r = G_own / G_enemy` fixed at `t = 0`):
       `z = clip(ln(r) / ln(1.6), -1, 1)`
       `a_E = 0.8 - 0.4 * z`, `a_O = 0.8 + 0.4 * z` (`[0.4, 1.2]`)
       `X = a_E * E - a_O * O` (`[-1.2, +1.2]`)
       Natural battle (`Y in {+1, -1, 0}`): `U = 1.5 * Y + X - P_exec` (`P_exec <= 0.15`).
     Strict victory dominance: `min U_win (+0.30) > max U_loss (-0.30)` (gap >= 0.60; >= 0.45 with max `P_exec`).
     Exact self-play antisymmetry: `U(1/r, -Y, O, E) == -U(r, Y, E, O)`.
  4. Anti-camping timeout (`900s`):
       `H_e = sum_e (cost_e * clip(hp0_e - hp_e, 0, 1)) / G_enemy`
       `g = clip(H_e / 0.20, 0, 1)`
       Defender timeout: `-2.1 * (1 - g) + 0.15 * g * X - P_exec` (0-damage corner camp -> `-2.10`).
       Attacker timeout: `-1.5 + X - 0.6 * (1 - g) - P_exec`.
  5. Telescopic PBRS potential `Phi(s)` with smooth dual-threshold finish-off ramp
     (`0.5 * R_0.05 + 0.5 * R_0.20`) + temporary morale-break bonus (`routing`), zeroed on
     terminal states (`Phi(s_T) = 0`) -> `sum(dPhi) + (U - Phi_last) == U` with ZERO double-counting.

Native PyTorch API operates on `[B, N]` / `[B]` tensors (CPU/CUDA, `torch.compile`-safe).
Pure NumPy mirror (`*_np`) shares identical config & math for torch-free CPU validation and parity tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allow importing config, enums, and NumPy mirror on torch-free CPU hosts
    torch = None  # type: ignore[assignment]


class OutcomeKind(IntEnum):
    """Canonical battle outcome classification (decoupled from rollout truncation)."""

    ONGOING = 0
    ROUT_WIN = 1
    ROUT_LOSS = 2
    TIMEOUT_ATT = 3
    TIMEOUT_DEF = 4
    MUTUAL_DESTRUCTION = 5
    TRUNCATED = 6
    INVALID = 7
    STALL_ATT = 8
    STALL_DEF = 9
    STALL = 10


TERMINAL_OUTCOMES = frozenset({
    int(OutcomeKind.ROUT_WIN),
    int(OutcomeKind.ROUT_LOSS),
    int(OutcomeKind.TIMEOUT_ATT),
    int(OutcomeKind.TIMEOUT_DEF),
    int(OutcomeKind.MUTUAL_DESTRUCTION),
    int(OutcomeKind.STALL_ATT),
    int(OutcomeKind.STALL_DEF),
    int(OutcomeKind.STALL),
})

NON_TERMINAL_OUTCOMES = frozenset({
    int(OutcomeKind.ONGOING),
    int(OutcomeKind.TRUNCATED),
    int(OutcomeKind.INVALID),
})


@dataclass(frozen=True)
class CampaignRewardConfig:
    """Single source of truth for all §2.2 economic & PBRS constants."""

    wipe_thresh_winner: float = 0.05       # db.pack unit_minimum_strength
    wipe_thresh_loser: float = 0.20        # db.pack losing_unit_minimum_strength
    hp_loss_weight: float = 0.60           # 60% of unit gold for recoverable HP loss
    wipe_base_weight: float = 0.40         # remaining 40% base value lost on permanent wipe
    outcome_weight: float = 1.50           # Y in {+1, -1} multiplier
    weight_center: float = 0.80            # a_E = 0.8 - 0.4*z, a_O = 0.8 + 0.4*z
    weight_slope: float = 0.40
    ratio_ref: float = 1.60                # z = clip(ln(r) / ln(1.6), -1, 1)
    timeout_dmg_gate: float = 0.20         # g = clip(H_e / 0.20, 0, 1)
    timeout_def_camp_penalty: float = 2.10 # -2.1 * (1 - g)
    timeout_def_trade_scale: float = 0.15  # +0.15 * g * X
    timeout_att_base: float = -1.50        # -1.5 + X - 0.6 * (1 - g)
    timeout_att_camp_penalty: float = 0.60
    stall_penalty: float = 1.50            # attacker stall penalty: -max(stall_penalty, outcome_weight)
    p_exec_max: float = 0.15               # hard cap on execution hygiene penalty
    ramp_width: float = 0.15               # R_theta(x) = clip((theta + 0.15 - x) / 0.15, 0, 1)^2
    routing_phi_weight: float = 0.15       # temporary routing/fled morale-break weight inside Phi(s)
    single_entity_max_men: float = 1.5     # men0 <= 1.5 treated as single entity (lord/hero/monster)


DEFAULT_CONFIG = CampaignRewardConfig()


# ===========================================================================
# Native PyTorch Implementation (`torch.Tensor`, GPU/CPU, compile-friendly)
# ===========================================================================

def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed in this environment. Use the `*_np` NumPy reference functions "
            "or run inside an environment with `torch`."
        )


def side_weights(
    r: "torch.Tensor",
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Compute `(a_E, a_O, z)` from starting gold ratio `r = G_own / G_enemy`."""
    _require_torch()
    r_safe = r.clamp(min=1e-6)
    z = (torch.log(r_safe) / math.log(cfg.ratio_ref)).clamp(-1.0, 1.0)
    a_e = cfg.weight_center - cfg.weight_slope * z
    a_o = cfg.weight_center + cfg.weight_slope * z
    return a_e, a_o, z


def unit_wipe_exact(
    men: "torch.Tensor",
    men0: "torch.Tensor",
    threshold: "torch.Tensor | float",
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> "torch.Tensor":
    """Exact WH3 wipe indicator `[B, N]` in `[0, 1]` with fractional-model linear interpolation.

    - Does NOT touch `gone`: units that fled off-map keep their physical remaining `men`.
    - Single entities (`men0 <= 1.5`): wiped iff `men <= 0` (`men <= 1e-6`).
    - Multi-model units (`men0 > 1.5`):
        `k = floor(m)`, `f = m - k`,
        `W = (1 - f) * 1[k < theta * men0] + f * 1[(k + 1) < theta * men0]` (and `1.0` when `m <= 0`).
    """
    _require_torch()
    out_dtype = men.float().dtype
    # Evaluate threshold boundaries in float64 to prevent float32 rounding bugs (e.g. 5/100 @ 0.05, 20/100 @ 0.20)
    m = men.to(torch.float64).clamp(min=0.0)
    m0 = men0.to(torch.float64).clamp(min=1.0)
    thr = (
        threshold.to(dtype=torch.float64, device=m.device)
        if torch.is_tensor(threshold)
        else torch.as_tensor(float(threshold), dtype=torch.float64, device=m.device)
    )

    k = torch.floor(m)
    f = m - k
    cutoff = thr * m0 - 1e-6
    w_k = ((k <= 0.0) | (k < cutoff)).to(torch.float64)
    w_k1 = (((k + 1.0) <= 0.0) | ((k + 1.0) < cutoff)).to(torch.float64)
    multi_wipe = torch.where(m <= 1e-6, torch.ones_like(m), (1.0 - f) * w_k + f * w_k1)

    single_wipe = (m <= 1e-6).to(torch.float64)
    is_single = m0 <= cfg.single_entity_max_men
    return torch.where(is_single, single_wipe, multi_wipe).to(out_dtype)


def unit_wipe_ramp(
    men: "torch.Tensor",
    men0: "torch.Tensor",
    hp: Optional["torch.Tensor"] = None,
    gone: Optional["torch.Tensor"] = None,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> "torch.Tensor":
    """Smooth outcome-agnostic finish-off ramp `W_tilde` in `[0, 1]` used ONLY inside `Phi(s)`.

    Multi-model units:
      `R_theta(x) = clip((theta + ramp_width - x) / ramp_width, 0, 1)^2`
      `W_tilde = 0.5 * R_0.05(men / men0) + 0.5 * R_0.20(men / men0)`
    Single entities:
      `1.0` if `men <= 0`, else smooth low-HP ramp `0.5 * clip((0.25 - hp) / 0.25, 0, 1)^2`
      (zeroed while fled off-map so fleeing lords don't look dead).
    """
    _require_torch()
    m = men.float().clamp(min=0.0)
    m0 = men0.float().clamp(min=1.0)
    x = (m / m0).clamp(0.0, 1.0)
    rw = max(cfg.ramp_width, 1e-6)

    r_win = ((cfg.wipe_thresh_winner + rw - x) / rw).clamp(0.0, 1.0).square()
    r_los = ((cfg.wipe_thresh_loser + rw - x) / rw).clamp(0.0, 1.0).square()
    multi_ramp = torch.where(m <= 1e-6, torch.ones_like(m), 0.5 * r_win + 0.5 * r_los)

    if hp is not None:
        h = hp.float().clamp(0.0, 1.0)
        se_alive_ramp = 0.5 * ((0.25 - h) / 0.25).clamp(0.0, 1.0).square()
        if gone is not None:
            se_alive_ramp = torch.where(gone.bool(), torch.zeros_like(se_alive_ramp), se_alive_ramp)
    else:
        se_alive_ramp = torch.zeros_like(m)
    single_ramp = torch.where(m <= 1e-6, torch.ones_like(m), se_alive_ramp)

    is_single = m0 <= cfg.single_entity_max_men
    return torch.where(is_single, single_ramp, multi_ramp)


def unit_loss_frac(
    hp: "torch.Tensor",
    wipe: "torch.Tensor",
    hp0: Optional["torch.Tensor"] = None,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> "torch.Tensor":
    """Strategic loss fraction per unit `[B, N]` strictly bounded in `[0, 1]`.

    Residual campaign value: `V(h, W) = (1 - W) * (0.40 + 0.60 * h)`.
    For full-HP start (`hp0 = 1`):
      `loss_frac = 0.60 * (1 - h) + W * (0.40 + 0.60 * h) = 1 - (1 - W) * (0.40 + 0.60 * h)`.
    Never exceeds `1.0` (eliminating >100% unit-price inflation).
    """
    _require_torch()
    h = hp.float().clamp(0.0, 1.0)
    w = wipe.float().clamp(0.0, 1.0)
    v_now = (1.0 - w) * (cfg.wipe_base_weight + cfg.hp_loss_weight * h)
    if hp0 is None:
        v_start = torch.ones_like(h)
    else:
        h0 = hp0.float().clamp(0.0, 1.0)
        v_start = cfg.wipe_base_weight + cfg.hp_loss_weight * h0
    return (v_start - v_now).clamp(0.0, 1.0)


def compute_potential(
    men: "torch.Tensor",
    men0: "torch.Tensor",
    hp: "torch.Tensor",
    cost: "torch.Tensor",
    side: "torch.Tensor",
    routing: Optional["torch.Tensor"] = None,
    gone: Optional["torch.Tensor"] = None,
    *,
    hp0: Optional["torch.Tensor"] = None,
    r0: Optional["torch.Tensor"] = None,
    phi0: Optional["torch.Tensor"] = None,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> "torch.Tensor":
    """Intermediate PBRS potential `Phi(s)` `[B]` (outcome-agnostic, zero at clean start).

    Combines:
      - `a_E * E_tilde(s) - a_O * O_tilde(s)` using the smooth dual-threshold ramp `0.5*R_0.05 + 0.5*R_0.20`,
      - temporary morale-break term `w_rout * (a_E * R_e - a_O * R_o)` for routing/fled living strength.
    On terminal states callers MUST set `Phi(s_T) = 0` (handled automatically by `pbrs_step_rewards`).
    """
    _require_torch()
    c = cost.float().clamp(min=0.0)
    en_side = 2 if int(own_side) == 1 else 1
    m_own = (side == int(own_side)).to(c.dtype)
    m_en = (side == en_side).to(c.dtype)

    g_own = (c * m_own).sum(dim=-1).clamp(min=1e-6)
    g_en = (c * m_en).sum(dim=-1).clamp(min=1e-6)
    r = (g_own / g_en) if r0 is None else r0.to(c.dtype)
    a_e, a_o, _ = side_weights(r, cfg)

    w_tilde = unit_wipe_ramp(men, men0, hp=hp, gone=gone, cfg=cfg)
    l_frac = unit_loss_frac(hp, w_tilde, hp0=hp0, cfg=cfg)

    e_tilde = (c * l_frac * m_en).sum(dim=-1) / g_en
    o_tilde = (c * l_frac * m_own).sum(dim=-1) / g_own
    phi = a_e * e_tilde - a_o * o_tilde

    if cfg.routing_phi_weight > 0.0 and (routing is not None or gone is not None):
        broke = torch.zeros_like(side, dtype=torch.bool)
        if routing is not None:
            broke = broke | routing.bool()
        if gone is not None:
            broke = broke | gone.bool()
        alive_hp = hp.float().clamp(0.0, 1.0) * (men.float() > 1e-6).to(c.dtype)
        broke_val = c * alive_hp * broke.to(c.dtype)
        r_en = (broke_val * m_en).sum(dim=-1) / g_en
        r_own = (broke_val * m_own).sum(dim=-1) / g_own
        phi = phi + cfg.routing_phi_weight * (a_e * r_en - a_o * r_own)

    if phi0 is not None:
        phi = phi - phi0.to(phi.dtype)
    return phi


def compute_terminal_utility(
    men: "torch.Tensor",
    men0: "torch.Tensor",
    hp: "torch.Tensor",
    cost: "torch.Tensor",
    side: "torch.Tensor",
    outcome: "torch.Tensor",
    *,
    hp0: Optional["torch.Tensor"] = None,
    r0: Optional["torch.Tensor"] = None,
    p_exec: Optional["torch.Tensor"] = None,
    is_attacker: Optional["torch.Tensor"] = None,
    allow_non_terminal: bool = False,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> Dict[str, "torch.Tensor"]:
    """Compute exact terminal campaign utility `u_base` / `u_total = u_base - P_exec` `[B]`.

    `outcome` is an integer tensor `[B]` of `OutcomeKind` values:
      - `ROUT_WIN`: own threshold `0.05`, enemy threshold `0.20`, `u_base = +1.5 + X`
      - `ROUT_LOSS`: own threshold `0.20`, enemy threshold `0.05`, `u_base = -1.5 + X`
      - `MUTUAL_DESTRUCTION`: physical death only (`thr=0`), `u_base = X`
      - `TIMEOUT_ATT`: physical death only (`thr=0`), `u_base = -1.5 + X - 0.6*(1 - g)`
      - `TIMEOUT_DEF`: physical death only (`thr=0`), `u_base = -2.1*(1 - g) + 0.15*g*X`
      - `STALL_ATT` (or `STALL` with `is_attacker=True`): `u_base = -max(stall_penalty, 1.5)`
      - `STALL_DEF` (or `STALL` with `is_attacker=False`): `u_base = 0.0`
      - `ONGOING` / `TRUNCATED` / `INVALID`: raises `ValueError` unless `allow_non_terminal=True`
        (when allowed, outputs `u_base = 0.0`, `u_total = 0.0`, `is_terminal = False`).
    """
    _require_torch()
    c = cost.float().clamp(min=0.0)
    h = hp.float().clamp(0.0, 1.0)
    h0 = torch.ones_like(h) if hp0 is None else hp0.float().clamp(0.0, 1.0)
    out_i = outcome.long()

    is_ongoing = out_i == int(OutcomeKind.ONGOING)
    is_trunc = out_i == int(OutcomeKind.TRUNCATED)
    is_invalid = out_i == int(OutcomeKind.INVALID)
    is_non_term = is_ongoing | is_trunc | is_invalid
    if (not allow_non_terminal) and bool(is_non_term.any().item()):
        bad_vals = sorted(set(int(v) for v in out_i[is_non_term].detach().cpu().tolist()))
        raise ValueError(
            f"compute_terminal_utility received non-terminal/invalid outcomes {bad_vals} "
            "(ONGOING=0, TRUNCATED=6, INVALID=7). Pass allow_non_terminal=True only for masked mixed batches."
        )

    is_generic_stall = out_i == int(OutcomeKind.STALL)
    if is_attacker is None and bool(is_generic_stall.any().item()):
        raise ValueError("OutcomeKind.STALL requires `is_attacker` boolean tensor (or use STALL_ATT / STALL_DEF).")

    en_side = 2 if int(own_side) == 1 else 1
    m_own = (side == int(own_side)).to(c.dtype)
    m_en = (side == en_side).to(c.dtype)

    g_own = (c * m_own).sum(dim=-1).clamp(min=1e-6)
    g_en = (c * m_en).sum(dim=-1).clamp(min=1e-6)
    r = (g_own / g_en) if r0 is None else r0.to(c.dtype)
    a_e, a_o, z = side_weights(r, cfg)

    is_win = out_i == int(OutcomeKind.ROUT_WIN)
    is_loss = out_i == int(OutcomeKind.ROUT_LOSS)
    is_t_att = out_i == int(OutcomeKind.TIMEOUT_ATT)
    is_t_def = out_i == int(OutcomeKind.TIMEOUT_DEF)
    is_mutual = out_i == int(OutcomeKind.MUTUAL_DESTRUCTION)
    is_stall_att = out_i == int(OutcomeKind.STALL_ATT)
    is_stall_def = out_i == int(OutcomeKind.STALL_DEF)
    if is_attacker is not None:
        att_b = is_attacker.bool()
        is_stall_att = is_stall_att | (is_generic_stall & att_b)
        is_stall_def = is_stall_def | (is_generic_stall & ~att_b)

    is_terminal = is_win | is_loss | is_t_att | is_t_def | is_mutual | is_stall_att | is_stall_def
    if (not allow_non_terminal) and not bool(is_terminal.all().item()):
        raise ValueError("Unknown OutcomeKind value passed to compute_terminal_utility")

    # Per-battle winner/loser thresholds broadcast to [B, N]; timeouts/draws/stalls apply 0.0 (actual death only)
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
    wipe = unit_wipe_exact(men, men0, thr_unit, cfg=cfg) * present
    l_frac = unit_loss_frac(h, wipe, hp0=h0, cfg=cfg) * present

    own_loss_gold = (c * l_frac * m_own).sum(dim=-1)
    en_loss_gold = (c * l_frac * m_en).sum(dim=-1)
    own_wipe_gold = (c * wipe * m_own).sum(dim=-1)
    en_wipe_gold = (c * wipe * m_en).sum(dim=-1)

    E = (en_loss_gold / g_en).clamp(0.0, 1.0)
    O = (own_loss_gold / g_own).clamp(0.0, 1.0)
    X = a_e * E - a_o * O

    # Physical HP damage dealt to enemy for anti-camping timeout gate
    phys_dmg_en = (h0 - h).clamp(0.0, 1.0)
    H_e = ((c * phys_dmg_en * m_en).sum(dim=-1) / g_en).clamp(0.0, 1.0)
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
    u_base = torch.where(is_terminal, u_base, zero_b)

    if p_exec is not None:
        pe = p_exec.to(u_base.dtype).clamp(0.0, cfg.p_exec_max)
        pe = torch.where(is_terminal, pe, zero_b)
    else:
        pe = torch.zeros_like(u_base)
    u_total = u_base - pe

    return {
        "U": u_total,
        "u_base": u_base,
        "u_total": u_total,
        "is_terminal": is_terminal,
        "E": E,
        "O": O,
        "X": X,
        "H_e": H_e,
        "g": g,
        "a_E": a_e,
        "a_O": a_o,
        "z": z,
        "P_exec": pe,
        "own_loss_gold": own_loss_gold,
        "en_loss_gold": en_loss_gold,
        "own_wipe_gold": own_wipe_gold,
        "en_wipe_gold": en_wipe_gold,
        "wipe": wipe,
    }


def pbrs_step_rewards(
    phi_seq: "torch.Tensor",
    terminal_u: "torch.Tensor",
    terminal_mask: "torch.Tensor",
    *,
    gamma: float = 1.0,
    truncated_mask: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Compute telescopic per-step PBRS rewards `[T, B]` from potential sequence `phi_seq` `[T + 1, B]`.

    Arguments:
      - `phi_seq`: `[T + 1, B]` potentials `[Phi(s_0), Phi(s_1), ..., Phi(s_T)]` (where `Phi(s_0) == 0`
        for full-health start; `Phi(s_{t+1})` is automatically zeroed on terminal steps!).
      - `terminal_u`: `[T, B]` (or `[B]` broadcast) terminal utility `U` on steps where `terminal_mask` is True.
      - `terminal_mask`: `[T, B]` bool mask marking true terminal steps (`ROUT_WIN`, `ROUT_LOSS`,
        `TIMEOUT_*`, `MUTUAL_DESTRUCTION`).
      - `truncated_mask`: optional `[T, B]` bool mask for rollout cutoffs (`TRUNCATED`); on truncated
        steps `Phi(s_{t+1})` is KEPT (NOT zeroed) and `terminal_u` is NOT added — critic bootstraps `V(s_T)`.

    Exact telescoping invariant (at `gamma = 1.0`, `Phi(s_0) = 0`, single terminal step `t_end`):
      `sum_{t=0}^{t_end} r_t == U_T` (0 double-counting, machine precision!).
    """
    _require_torch()
    assert phi_seq.dim() == 2, f"Expected phi_seq [T+1, B], got {tuple(phi_seq.shape)}"
    T = phi_seq.shape[0] - 1
    term = terminal_mask.bool()
    if truncated_mask is not None:
        term = term & ~truncated_mask.bool()

    phi_t = phi_seq[:-1]
    phi_next = torch.where(term, torch.zeros_like(phi_seq[1:]), phi_seq[1:])
    u_mat = terminal_u.unsqueeze(0).expand(T, -1) if terminal_u.dim() == 1 else terminal_u
    return torch.where(term, u_mat.to(phi_t.dtype), torch.zeros_like(phi_t)) + float(gamma) * phi_next - phi_t


def state_potential(
    st: Any,
    *,
    r0: Optional["torch.Tensor"] = None,
    phi0: Optional["torch.Tensor"] = None,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> "torch.Tensor":
    """Convenience wrapper extracting tensors directly from `sim.state.State`."""
    u = st.u
    return compute_potential(
        u["men"], u["men0"], u["hp"], u["cost"], u["side"],
        routing=u.get("r"), gone=u.get("gone"),
        r0=r0, phi0=phi0, own_side=own_side, cfg=cfg,
    )


def state_terminal_utility(
    st: Any,
    outcome: "torch.Tensor",
    *,
    r0: Optional["torch.Tensor"] = None,
    p_exec: Optional["torch.Tensor"] = None,
    is_attacker: Optional["torch.Tensor"] = None,
    allow_non_terminal: bool = False,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> Dict[str, "torch.Tensor"]:
    """Convenience wrapper computing terminal `u_base` / `u_total` directly from `sim.state.State`."""
    u = st.u
    return compute_terminal_utility(
        u["men"], u["men0"], u["hp"], u["cost"], u["side"],
        outcome=outcome, r0=r0, p_exec=p_exec, is_attacker=is_attacker,
        allow_non_terminal=allow_non_terminal, own_side=own_side, cfg=cfg,
    )


# ===========================================================================
# Pure-NumPy Reference Mirror (exact same formulas; runnable without PyTorch)
# ===========================================================================

def side_weights_np(
    r: np.ndarray | float,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_arr = np.maximum(np.asarray(r, dtype=np.float64), 1e-6)
    z = np.clip(np.log(r_arr) / math.log(cfg.ratio_ref), -1.0, 1.0)
    a_e = cfg.weight_center - cfg.weight_slope * z
    a_o = cfg.weight_center + cfg.weight_slope * z
    return a_e, a_o, z


def unit_wipe_exact_np(
    men: np.ndarray,
    men0: np.ndarray,
    threshold: np.ndarray | float,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    m = np.maximum(np.asarray(men, dtype=np.float64), 0.0)
    m0 = np.maximum(np.asarray(men0, dtype=np.float64), 1.0)
    # Cast float32 thresholds cleanly via float(x) or float64 tolerance so 5/100 @ 0.05 & 20/100 @ 0.20 never falsely wipe
    thr_raw = np.asarray(threshold)
    if thr_raw.dtype == np.float32:
        thr = np.round(thr_raw.astype(np.float64), 7)
    else:
        thr = thr_raw.astype(np.float64)

    k = np.floor(m)
    f = m - k
    cutoff = thr * m0 - 1e-6
    w_k = ((k <= 0.0) | (k < cutoff)).astype(np.float64)
    w_k1 = (((k + 1.0) <= 0.0) | ((k + 1.0) < cutoff)).astype(np.float64)
    multi = np.where(m <= 1e-6, 1.0, (1.0 - f) * w_k + f * w_k1)
    single = (m <= 1e-6).astype(np.float64)
    return np.where(m0 <= cfg.single_entity_max_men, single, multi)


def unit_wipe_ramp_np(
    men: np.ndarray,
    men0: np.ndarray,
    hp: Optional[np.ndarray] = None,
    gone: Optional[np.ndarray] = None,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    m = np.maximum(np.asarray(men, dtype=np.float64), 0.0)
    m0 = np.maximum(np.asarray(men0, dtype=np.float64), 1.0)
    x = np.clip(m / m0, 0.0, 1.0)
    rw = max(cfg.ramp_width, 1e-6)
    r_win = np.clip((cfg.wipe_thresh_winner + rw - x) / rw, 0.0, 1.0) ** 2
    r_los = np.clip((cfg.wipe_thresh_loser + rw - x) / rw, 0.0, 1.0) ** 2
    multi = np.where(m <= 1e-6, 1.0, 0.5 * r_win + 0.5 * r_los)

    if hp is not None:
        h = np.clip(np.asarray(hp, dtype=np.float64), 0.0, 1.0)
        se_alive = 0.5 * (np.clip((0.25 - h) / 0.25, 0.0, 1.0) ** 2)
        if gone is not None:
            se_alive = np.where(np.asarray(gone, dtype=bool), 0.0, se_alive)
    else:
        se_alive = np.zeros_like(m)
    single = np.where(m <= 1e-6, 1.0, se_alive)
    return np.where(m0 <= cfg.single_entity_max_men, single, multi)


def unit_loss_frac_np(
    hp: np.ndarray,
    wipe: np.ndarray,
    hp0: Optional[np.ndarray] = None,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    h = np.clip(np.asarray(hp, dtype=np.float64), 0.0, 1.0)
    w = np.clip(np.asarray(wipe, dtype=np.float64), 0.0, 1.0)
    v_now = (1.0 - w) * (cfg.wipe_base_weight + cfg.hp_loss_weight * h)
    if hp0 is None:
        v_start = np.ones_like(h)
    else:
        h0 = np.clip(np.asarray(hp0, dtype=np.float64), 0.0, 1.0)
        v_start = cfg.wipe_base_weight + cfg.hp_loss_weight * h0
    return np.clip(v_start - v_now, 0.0, 1.0)


def compute_potential_np(
    men: np.ndarray,
    men0: np.ndarray,
    hp: np.ndarray,
    cost: np.ndarray,
    side: np.ndarray,
    routing: Optional[np.ndarray] = None,
    gone: Optional[np.ndarray] = None,
    *,
    hp0: Optional[np.ndarray] = None,
    r0: Optional[np.ndarray] = None,
    phi0: Optional[np.ndarray] = None,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    c = np.maximum(np.asarray(cost, dtype=np.float64), 0.0)
    s_arr = np.asarray(side, dtype=np.int64)
    en_side = 2 if int(own_side) == 1 else 1
    m_own = (s_arr == int(own_side)).astype(np.float64)
    m_en = (s_arr == en_side).astype(np.float64)

    g_own = np.maximum((c * m_own).sum(axis=-1), 1e-6)
    g_en = np.maximum((c * m_en).sum(axis=-1), 1e-6)
    r = (g_own / g_en) if r0 is None else np.asarray(r0, dtype=np.float64)
    a_e, a_o, _ = side_weights_np(r, cfg)

    w_tilde = unit_wipe_ramp_np(men, men0, hp=hp, gone=gone, cfg=cfg)
    l_frac = unit_loss_frac_np(hp, w_tilde, hp0=hp0, cfg=cfg)

    e_tilde = (c * l_frac * m_en).sum(axis=-1) / g_en
    o_tilde = (c * l_frac * m_own).sum(axis=-1) / g_own
    phi = a_e * e_tilde - a_o * o_tilde

    if cfg.routing_phi_weight > 0.0 and (routing is not None or gone is not None):
        broke = np.zeros_like(s_arr, dtype=bool)
        if routing is not None:
            broke = broke | np.asarray(routing, dtype=bool)
        if gone is not None:
            broke = broke | np.asarray(gone, dtype=bool)
        alive_hp = np.clip(np.asarray(hp, dtype=np.float64), 0.0, 1.0) * (np.asarray(men, dtype=np.float64) > 1e-6)
        broke_val = c * alive_hp * broke.astype(np.float64)
        r_en = (broke_val * m_en).sum(axis=-1) / g_en
        r_own = (broke_val * m_own).sum(axis=-1) / g_own
        phi = phi + cfg.routing_phi_weight * (a_e * r_en - a_o * r_own)

    if phi0 is not None:
        phi = phi - np.asarray(phi0, dtype=np.float64)
    return phi


def compute_terminal_utility_np(
    men: np.ndarray,
    men0: np.ndarray,
    hp: np.ndarray,
    cost: np.ndarray,
    side: np.ndarray,
    outcome: np.ndarray,
    *,
    hp0: Optional[np.ndarray] = None,
    r0: Optional[np.ndarray] = None,
    p_exec: Optional[np.ndarray] = None,
    is_attacker: Optional[np.ndarray] = None,
    allow_non_terminal: bool = False,
    own_side: int = 1,
    cfg: CampaignRewardConfig = DEFAULT_CONFIG,
) -> Dict[str, np.ndarray]:
    c = np.maximum(np.asarray(cost, dtype=np.float64), 0.0)
    h = np.clip(np.asarray(hp, dtype=np.float64), 0.0, 1.0)
    h0 = np.ones_like(h) if hp0 is None else np.clip(np.asarray(hp0, dtype=np.float64), 0.0, 1.0)
    s_arr = np.asarray(side, dtype=np.int64)
    out_i = np.asarray(outcome, dtype=np.int64)

    is_ongoing = out_i == int(OutcomeKind.ONGOING)
    is_trunc = out_i == int(OutcomeKind.TRUNCATED)
    is_invalid = out_i == int(OutcomeKind.INVALID)
    is_non_term = is_ongoing | is_trunc | is_invalid
    if (not allow_non_terminal) and bool(np.any(is_non_term)):
        bad_vals = sorted(set(int(v) for v in out_i[is_non_term].ravel().tolist()))
        raise ValueError(
            f"compute_terminal_utility_np received non-terminal/invalid outcomes {bad_vals} "
            "(ONGOING=0, TRUNCATED=6, INVALID=7). Pass allow_non_terminal=True only for masked mixed batches."
        )

    is_generic_stall = out_i == int(OutcomeKind.STALL)
    if bool(np.any(is_generic_stall)) and is_attacker is None:
        raise ValueError("OutcomeKind.STALL requires `is_attacker` boolean array (or use STALL_ATT / STALL_DEF).")

    en_side = 2 if int(own_side) == 1 else 1
    m_own = (s_arr == int(own_side)).astype(np.float64)
    m_en = (s_arr == en_side).astype(np.float64)

    g_own = np.maximum((c * m_own).sum(axis=-1), 1e-6)
    g_en = np.maximum((c * m_en).sum(axis=-1), 1e-6)
    r = (g_own / g_en) if r0 is None else np.asarray(r0, dtype=np.float64)
    a_e, a_o, z = side_weights_np(r, cfg)

    is_win = out_i == int(OutcomeKind.ROUT_WIN)
    is_loss = out_i == int(OutcomeKind.ROUT_LOSS)
    is_t_att = out_i == int(OutcomeKind.TIMEOUT_ATT)
    is_t_def = out_i == int(OutcomeKind.TIMEOUT_DEF)
    is_mutual = out_i == int(OutcomeKind.MUTUAL_DESTRUCTION)
    is_stall_att = out_i == int(OutcomeKind.STALL_ATT)
    is_stall_def = out_i == int(OutcomeKind.STALL_DEF)
    if is_attacker is not None:
        att_b = np.asarray(is_attacker, dtype=bool)
        is_stall_att = is_stall_att | (is_generic_stall & att_b)
        is_stall_def = is_stall_def | (is_generic_stall & ~att_b)

    is_terminal = is_win | is_loss | is_t_att | is_t_def | is_mutual | is_stall_att | is_stall_def
    if (not allow_non_terminal) and not bool(np.all(is_terminal)):
        raise ValueError("Unknown OutcomeKind value passed to compute_terminal_utility_np")

    thr_own = np.where(is_win, cfg.wipe_thresh_winner, np.where(is_loss, cfg.wipe_thresh_loser, 0.0))
    thr_en = np.where(is_win, cfg.wipe_thresh_loser, np.where(is_loss, cfg.wipe_thresh_winner, 0.0))
    thr_unit = np.where(s_arr == int(own_side), np.expand_dims(thr_own, -1), np.expand_dims(thr_en, -1))

    present = (s_arr != 0).astype(np.float64)
    wipe = unit_wipe_exact_np(men, men0, thr_unit, cfg=cfg) * present
    l_frac = unit_loss_frac_np(h, wipe, hp0=h0, cfg=cfg) * present

    own_loss_gold = (c * l_frac * m_own).sum(axis=-1)
    en_loss_gold = (c * l_frac * m_en).sum(axis=-1)
    own_wipe_gold = (c * wipe * m_own).sum(axis=-1)
    en_wipe_gold = (c * wipe * m_en).sum(axis=-1)

    E = np.clip(en_loss_gold / g_en, 0.0, 1.0)
    O = np.clip(own_loss_gold / g_own, 0.0, 1.0)
    X = a_e * E - a_o * O

    phys_dmg_en = np.clip(h0 - h, 0.0, 1.0)
    H_e = np.clip((c * phys_dmg_en * m_en).sum(axis=-1) / g_en, 0.0, 1.0)
    g = np.clip(H_e / max(cfg.timeout_dmg_gate, 1e-6), 0.0, 1.0)

    stall_pen_val = max(float(cfg.stall_penalty), float(cfg.outcome_weight))
    u_base = np.where(
        is_win,
        cfg.outcome_weight + X,
        np.where(
            is_loss,
            -cfg.outcome_weight + X,
            np.where(
                is_mutual,
                X,
                np.where(
                    is_t_att,
                    cfg.timeout_att_base + X - cfg.timeout_att_camp_penalty * (1.0 - g),
                    np.where(
                        is_t_def,
                        -cfg.timeout_def_camp_penalty * (1.0 - g) + cfg.timeout_def_trade_scale * g * X,
                        np.where(is_stall_att, -stall_pen_val, 0.0),
                    ),
                ),
            ),
        ),
    )
    u_base = np.where(is_terminal, u_base, 0.0)

    if p_exec is not None:
        pe = np.clip(np.asarray(p_exec, dtype=np.float64), 0.0, cfg.p_exec_max)
        pe = np.where(is_terminal, pe, 0.0)
    else:
        pe = np.zeros_like(u_base)
    u_total = u_base - pe

    return {
        "U": u_total,
        "u_base": u_base,
        "u_total": u_total,
        "is_terminal": is_terminal,
        "E": E,
        "O": O,
        "X": X,
        "H_e": H_e,
        "g": g,
        "a_E": a_e,
        "a_O": a_o,
        "z": z,
        "P_exec": pe,
        "own_loss_gold": own_loss_gold,
        "en_loss_gold": en_loss_gold,
        "own_wipe_gold": own_wipe_gold,
        "en_wipe_gold": en_wipe_gold,
        "wipe": wipe,
    }


def pbrs_step_rewards_np(
    phi_seq: np.ndarray,
    terminal_u: np.ndarray,
    terminal_mask: np.ndarray,
    *,
    gamma: float = 1.0,
    truncated_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    phi = np.asarray(phi_seq, dtype=np.float64)
    assert phi.ndim == 2, f"Expected phi_seq [T+1, B], got {phi.shape}"
    T = phi.shape[0] - 1
    term = np.asarray(terminal_mask, dtype=bool)
    if truncated_mask is not None:
        term = term & ~np.asarray(truncated_mask, dtype=bool)
    phi_t = phi[:-1]
    phi_next = np.where(term, 0.0, phi[1:])
    u_arr = np.asarray(terminal_u, dtype=np.float64)
    if u_arr.ndim == 1:
        u_arr = np.broadcast_to(u_arr[None, :], (T, phi.shape[1]))
    return np.where(term, u_arr, 0.0) + float(gamma) * phi_next - phi_t
