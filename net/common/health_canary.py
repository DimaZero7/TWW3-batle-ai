"""Reusable Activation / Input / Weight Health Canary CLI for Stage 3 Hybrid stacks.

Strictly read-only on checkpoints. Runs a short `HybridRollout` on `SPR_TRAIN_MAPS`
(or held-out `SPR_TRAIN_MAPS[-1:]` validation pool) with PyTorch forward hooks and
prints + optionally writes a JSON PASS/WARN/FAIL health report covering:

  1. Live activation health (`O2.enc.map.vec`, `O2.enc.map.convs.2`,
     `O2.heads.where_a`, `O2.heads.where_a_in` post-ReLU, and final masked `O2.heads.turn` histogram).
  2. Live input health (`op_intent[12]` per-channel std/nonzero_frac flagging col 9 OR 10,
     `history5` valid fraction for `sec >= 6`, `node_v2` / `edge_v2` / `group_proj` unexpected-zero
     check against explicit whitelists; FP64 accumulation for variance/std).
  3. Stage 3 residual & adapter health (`||trend_to_summary||/||summary||`,
     `||trend_risk_to_summary||/||summary||`, `||intent_to_tokens||/||tokens||`,
     `TAC.intent_adapter.W2` max abs, `coord_has_adapter` consistency, BB2 parity).
  4. Mixed-group shooter check intercepted at `TacticNet4` player output BEFORE `OR.masks()` / `bad_mixed`,
     checking `ACT_ATTACK`, `k_pick`, `fx.unit_ranged`, and the exact `fx.unit_legal` used on that tick.
     Returns `WARN` (never `PASS`) when no mixed-group shooter picks were observed.
  5. Optional `--compare-op-ckpt` per-row weight-delta / true weight-decay scaling check.

Example:
  python -m net.common.health_canary \\
      --op-ckpt tmp/s3v10/op_lateforks_18it/best.pt \\
      --tac-ckpt tmp/s3v10/op_lateforks_18it/tactic_v4_s3_best.pt \\
      --strat-ckpt tmp/s3v8/ckpt/strat_v6_rl_best.pt \\
      --n-battles 8 --horizon 180 --device cpu \\
      --out tmp/s3v10/health_canary.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.common import hybrid_snapshot as HS
from net.common import intent as INT
from net.common import rel_backbone_v2 as RB2
from net.common import vision_v2 as V2
from net.operative import ckpt as OC
from net.operative import train_operative_v2 as OP_V2
from net.tactic import net_v4 as TV4
from net.tactic import shootgrp as SG
from sim import battle as sim_battle
from sim.params import load as load_params

# Explicit whitelists of columns expected to be zero in typical/no-artillery/open-field battles.
# Derived from `net/common/vision_v2.py` block layout:
#   passport75 [0:75], live22 [75:97], side1 [97:98], eff28 [98:126],
#   dstats15 [126:141], ground3 [141:144], order3 [144:147], hist5 [147:152], threat3 [152:155].
_NODE_V2_WHITELIST: Set[int] = set().union(
    range(0, 75),      # Rare passport flags/attributes/missile ext vary by sampled roster.
    range(75, 97),     # Live dynamic flags (e.g. routing/shattered/cast states) may stay 0 in short rollouts.
    range(98, 126),    # Active effects/buffs/debuffs often sparse in non-magic rosters.
    range(126, 141),   # Stat deltas only nonzero when buffs/debuffs/fatigue modify base stats.
    range(141, 144),   # Ground terrain classes absent on flat/open maps.
    range(144, 147),   # Order destination delta may be 0 before movement orders.
    range(152, 155),   # Threat flags only trigger once enemy stands within threat range on flanks/rear.
)
_NODE_V2_MUST_BE_NONZERO: Set[int] = {
    97,                # side1 (is_own)
    151,               # hist5 valid flag (once sec >= 6)
}
_EDGE_V2_WHITELIST: Set[int] = {
    10,  # min_range_margin (artillery)
    11,  # arc_margin (missile)
    12,  # terrain_clear_frac (depends on terrain/missiles)
    13,  # friendly_clear_frac (depends on missiles)
    14,  # blast_unsafe (shockwave artillery)
    15,  # forest_path_frac (treeless maps)
    16,  # trunk_keep (treeless maps)
    17,  # has_trees (treeless maps)
}


def _group_proj_whitelist(width: int = 128) -> Set[int]:
    base_vp = 3 * width + 18
    return {
        base_vp + 2,   # verb: tie (masked in Stage 3 grounding)
        base_vp + 3,   # verb: avoid (masked in Stage 3 grounding)
        base_vp + 5,   # pace: slow (masked in Stage 3 grounding)
        base_vp + 6,   # pace: fast (masked in Stage 3 grounding)
    } | set(range(3 * width + 10, 3 * width + 18))


def _eval_mixed_shooter_pick(view: Any, raw_out: Any) -> tuple[int, int, int]:
    """Inspect pre-mask TacticNet4 output (`orig_player.last`) for mixed-group shooter picks.

    Returns `(n_attack_picks, n_invalid_picks, n_kept)`.
    """
    fx = getattr(view, "fx", None)
    if fx is None or not isinstance(raw_out, dict):
        return 0, 0, 0
    ur = getattr(fx, "unit_ranged", None)
    ul = getattr(fx, "unit_legal", None)
    ranged_row = getattr(fx, "ranged", None)
    act_map = raw_out.get("act") or {}
    act_choice = act_map.get("action")
    k_pick = raw_out.get("k")
    if ur is None or ul is None or act_choice is None or k_pick is None:
        return 0, 0, 0
    is_mixed_row = (
        torch.ones(ur.shape[0], dtype=torch.bool, device=ur.device)
        if ranged_row is None
        else ~ranged_row.bool()
    )
    mix_sh = is_mixed_row[:, None] & ur.bool() & fx.able.bool()
    if not bool(mix_sh.any()):
        return 0, 0, 0
    n_kept = int((mix_sh & (act_choice == TV4.ACT_KEEP)).sum().item())
    is_att = mix_sh & (act_choice == TV4.ACT_ATTACK) & (k_pick >= 0)
    n_att = int(is_att.sum().item())
    if n_att <= 0:
        return 0, 0, n_kept
    kc = k_pick.clamp(0, max(ul.shape[2] - 1, 0))
    ok_leg = ul.gather(2, kc[..., None])[..., 0]
    n_inv = int((is_att & ~ok_leg).sum().item())
    return n_att, n_inv, n_kept


class _PlayerProxy:
    """Non-mutating proxy preserving `.net`, `.allow`, `.needs_input` while inspecting `orig_player.last`."""

    def __init__(self, orig_player: Any, on_pick: Any) -> None:
        self._orig = orig_player
        self._on_pick = on_pick

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)

    def __call__(self, view: Any) -> Any:
        out = self._orig(view)
        raw_out = getattr(self._orig, "last", None)
        if raw_out is None:
            raw_out = out
        self._on_pick(view, raw_out)
        return out


def _check_out_safe(out_path: Optional[Path], input_paths: Sequence[Optional[Path]]) -> None:
    """Refuse to write `--out` onto any input checkpoint or its `.sha256` sidecar."""
    if out_path is None:
        return
    out_res = out_path.expanduser().resolve(strict=False)
    for raw_p in input_paths:
        if raw_p is None:
            continue
        p = Path(raw_p)
        candidates = (p, Path(str(p) + ".sha256"))
        for cand in candidates:
            cand_res = cand.expanduser().resolve(strict=False)
            if out_res == cand_res:
                raise ValueError(f"Refusing to overwrite input path with --out: {out_path} == {cand}")
            if out_res.exists() and cand_res.exists():
                try:
                    if os.path.samefile(out_res, cand_res):
                        raise ValueError(f"Refusing to overwrite input file with --out (samefile): {out_path} == {cand}")
                except OSError:
                    pass


class _ActStats:
    """Running per-channel positive-activation statistics accumulated in FP64."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.total_el: int = 0
        self.pos_sum: Optional[torch.Tensor] = None
        self.val_sum: Optional[torch.Tensor] = None
        self.sq_sum: Optional[torch.Tensor] = None

    def update_ch(self, x: torch.Tensor, ch_dim: int = 1, ch_limit: Optional[int] = None) -> None:
        t = x.detach().to(dtype=torch.float64)
        if t.numel() == 0:
            return
        if ch_limit is not None:
            t = t.narrow(ch_dim, 0, min(int(ch_limit), int(t.shape[ch_dim])))
        reduce_dims = tuple(i for i in range(t.ndim) if i != ch_dim)
        if not reduce_dims:
            t = t.unsqueeze(0)
            reduce_dims = (0,)
        n_el = 1
        for d in reduce_dims:
            n_el *= int(t.shape[d])
        pos = (t > 0.0).double().sum(dim=reduce_dims).cpu()
        s1 = t.sum(dim=reduce_dims).cpu()
        s2 = (t * t).sum(dim=reduce_dims).cpu()
        self.calls += 1
        self.total_el += n_el
        if self.pos_sum is None:
            self.pos_sum, self.val_sum, self.sq_sum = pos, s1, s2
        else:
            self.pos_sum += pos
            self.val_sum += s1
            self.sq_sum += s2

    def summary(self) -> Dict[str, Any]:
        if self.calls == 0 or self.pos_sum is None or self.total_el == 0:
            return {"calls": 0, "n_channels": 0, "active_frac_mean": 0.0, "active_frac_min": 0.0, "dead_channels": 0, "dead_frac": 0.0}
        denom = float(self.total_el)
        af = self.pos_sum / denom
        mean = self.val_sum / denom
        var = (self.sq_sum / denom - mean * mean).clamp_min(0.0)
        std = var.sqrt()
        dead = int((af <= 0.0).sum().item())
        return {
            "calls": self.calls,
            "n_channels": int(af.numel()),
            "active_frac_mean": round(float(af.mean().item()), 6),
            "active_frac_min": round(float(af.min().item()), 6),
            "active_frac_max": round(float(af.max().item()), 6),
            "dead_channels": dead,
            "dead_frac": round(dead / max(int(af.numel()), 1), 6),
            "std_mean": round(float(std.mean().item()), 8),
            "std_min": round(float(std.min().item()), 8),
        }


class _ColStats:
    """Running per-column nonzero fraction and std accumulated in FP64."""

    def __init__(self) -> None:
        self.total_rows: int = 0
        self.nz: Optional[torch.Tensor] = None
        self.s1: Optional[torch.Tensor] = None
        self.s2: Optional[torch.Tensor] = None

    def update(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> None:
        t = x.detach().to(dtype=torch.float64)
        if t.ndim < 2 or t.numel() == 0:
            return
        d = t.shape[-1]
        t_flat = t.reshape(-1, d)
        if mask is not None:
            m_flat = mask.detach().bool().reshape(-1)
            if m_flat.shape[0] == t_flat.shape[0]:
                t_flat = t_flat[m_flat]
        if t_flat.shape[0] == 0:
            return
        n_rows = int(t_flat.shape[0])
        nz = (t_flat.abs() > 1e-12).double().sum(dim=0).cpu()
        s1 = t_flat.sum(dim=0).cpu()
        s2 = (t_flat * t_flat).sum(dim=0).cpu()
        self.total_rows += n_rows
        if self.nz is None:
            self.nz, self.s1, self.s2 = nz, s1, s2
        else:
            self.nz += nz
            self.s1 += s1
            self.s2 += s2

    def summary(self, whitelist: Optional[Set[int]] = None, must_nonzero: Optional[Set[int]] = None) -> Dict[str, Any]:
        if self.total_rows == 0 or self.nz is None:
            return {"rows": 0, "n_cols": 0, "unexpected_zero_cols": [], "must_nonzero_dead": []}
        denom = float(self.total_rows)
        nz_f = (self.nz / denom).tolist()
        mean = self.s1 / denom
        var = (self.s2 / denom - mean * mean).clamp_min(0.0)
        std_l = var.sqrt().tolist()
        wl = whitelist or set()
        mn = must_nonzero or set()
        unexpected_zero = [i for i, f in enumerate(nz_f) if f <= 0.0 and i not in wl]
        must_dead = [i for i in sorted(mn) if i < len(nz_f) and nz_f[i] <= 0.0]
        return {
            "rows": self.total_rows,
            "n_cols": len(nz_f),
            "nonzero_frac": [round(v, 6) for v in nz_f],
            "std": [round(v, 8) for v in std_l],
            "unexpected_zero_cols": unexpected_zero,
            "must_nonzero_dead": must_dead,
        }


def _sample_canary_entries(n_battles: int, seed: int, pool: str) -> List[Dict[str, Any]]:
    from net.common import train_spr_v2 as spr

    maps = spr.SPR_TRAIN_MAPS[:-1] if pool == "spr_train" else spr.SPR_TRAIN_MAPS[-1:]
    gen = spr.SGEN.ScenarioGenerator(train_maps=spr.SPR_TRAIN_MAPS, load_terrain=True)
    entries: List[Dict[str, Any]] = []
    cursor = int(seed)
    want_val = pool == "spr_val"
    for _ in range(n_battles * 100):
        if len(entries) >= n_battles:
            break
        cursor += 1
        pair = len(entries) // 2
        name = maps[pair % len(maps)]
        forms = spr.SGEN.ENEMY_FORMATIONS
        attacker = 1 + (len(entries) % 2)
        entry = gen.sample_scenario(
            cursor,
            mode="equal_1x",
            split="val" if want_val else "train",
            attacker=attacker,
            map_name=name,
            enemy_formation=forms[(pair // len(maps)) % len(forms)],
            ood=False,
        )
        if pool != "any" and V2.is_val_family(entry["family_id"]) != want_val:
            continue
        entry["plan"] = {"task": "destroy" if attacker == 1 else "hold"}
        entries.append(entry)
    if not entries:
        raise RuntimeError(f"Could not sample any scenarios for pool={pool!r} seed={seed}")
    return entries


def _is_stage3_plan(pl: Any) -> bool:
    if pl is None:
        return False
    if hasattr(pl, "places") and hasattr(pl, "groups"):
        return True
    if isinstance(pl, (list, tuple)) and len(pl) > 0:
        return True
    if isinstance(pl, dict) and "groups" in pl:
        return True
    return False


def _build_canary_spec(
    entries: Sequence[Dict[str, Any]],
    P: Any,
    device: str,
    *,
    seed: int,
    horizon: int,
    strat_net: Any = None,
) -> Dict[str, Any]:
    """Build a `HybridRollout` batch spec, matching `train_generic_strat._plan_spec` for V6 & V3."""
    per_side = max(
        20,
        max(
            max(len(s.get("units", ())) for s in entry["army"]["sides"].values())
            for entry in entries
        ),
    )
    rng = random.Random(int(seed))
    spec = OP_V2.TV4_TR._build_batch_spec_from_entries(
        list(entries), P, device, rng=rng, bid_base=1, per_side=per_side,
    )
    if strat_net is not None:
        from net.strategist import generic_net as GN
        from net.strategist import train_generic_strat as shared
        rows, scenes = [], []
        for entry, nav in zip(entries, spec["nav_list"], strict=True):
            own, enemy, zone, nav, ctx = shared.observable_scene(entry, nav, max(int(horizon), 60))
            rows.append(GN.observation(own, enemy, zone, nav, ctx))
            scenes.append((own, zone, nav, P))
        inputs = GN.batch_inputs(rows, device)
        fp32_inputs = tuple(t.float() if t.is_floating_point() else t for t in inputs)
        if getattr(strat_net, "arch_version", "v3") == "v6":
            out = strat_net.plan_batch(fp32_inputs, scenes, k=1)
            plans = out["plans"]
            slots = out["slots"]
        else:
            logits, means = (t.float().cpu() for t in strat_net(*fp32_inputs))
            plans, slots = [], []
            for i, scene in enumerate(scenes):
                info = GN.roster_info(scene[0], P)
                greedy, _best = GN.realize_modes(logits[i], means[i], *scene, info=info)
                plans.append(greedy)
                slots.append({u.uid: u.uid for u in scene[0]})
        # Exact parity with `train_generic_strat.py:507`.
        spec.update(plans=[p if getattr(p, "places", None) else p.groups for p in plans], uid_to_slot=slots)
    return spec


def _compare_op_checkpoints(cur_op_ckpt: Path, ref_op_ckpt: Path) -> Dict[str, Any]:
    """Compare per-row weight deltas between `cur_op_ckpt` and `ref_op_ckpt` (read-only).

    Distinguishes true weight-decay shrinkage (`0 < alpha < 1`, tiny orthogonal residual)
    from weight growth (`alpha >= 1`) or real gradient updates, and tracks zero-ref rows separately.
    """
    cur_raw = torch.load(cur_op_ckpt, map_location="cpu", weights_only=False)
    ref_raw = torch.load(ref_op_ckpt, map_location="cpu", weights_only=False)
    cur_sd = cur_raw.get("net", cur_raw)
    ref_sd = ref_raw.get("net", ref_raw)
    layers: Dict[str, Any] = {}
    pure_wd_layers: List[str] = []
    dead_zero_layers: List[str] = []
    for k in sorted(cur_sd):
        if k not in ref_sd or not torch.is_tensor(cur_sd[k]) or not torch.is_tensor(ref_sd[k]):
            continue
        wc = cur_sd[k].detach().to(dtype=torch.float64)
        wr = ref_sd[k].detach().to(dtype=torch.float64)
        if wc.shape != wr.shape or wc.ndim < 2 or not k.endswith(".weight"):
            continue
        wc_r = wc.reshape(wc.shape[0], -1)
        wr_r = wr.reshape(wr.shape[0], -1)
        diff = wc_r - wr_r
        dn = diff.norm(dim=1)
        rn = wr_r.norm(dim=1)
        cn = wc_r.norm(dim=1)
        zero_both = (cn <= 0.0) & (rn <= 0.0)
        zero_ref_grown = (rn <= 1e-12) & (cn > 0.0)
        nz_ref = rn > 1e-12
        denom_sq = (wr_r * wr_r).sum(dim=1).clamp_min(1e-24)
        alpha = (wc_r * wr_r).sum(dim=1) / denom_sq
        ortho = (wc_r - alpha[:, None] * wr_r).norm(dim=1) / rn.clamp_min(1e-12)
        ratio = dn / rn.clamp_min(1e-12)
        pure_wd = nz_ref & (alpha > 0.90) & (alpha < 1.0) & (dn > 0.0) & (ortho < 1e-3)
        frac_zero = float(zero_both.double().mean().item())
        frac_pure_wd = float(pure_wd[nz_ref].double().mean().item()) if bool(nz_ref.any()) else 0.0
        layers[k] = {
            "out_rows": int(wc.shape[0]),
            "delta_ratio_mean": round(float(ratio[nz_ref].mean().item()) if bool(nz_ref.any()) else 0.0, 8),
            "delta_ratio_max": round(float(ratio.max().item()), 8),
            "alpha_min": round(float(alpha[nz_ref].min().item()) if bool(nz_ref.any()) else 1.0, 8),
            "alpha_max": round(float(alpha[nz_ref].max().item()) if bool(nz_ref.any()) else 1.0, 8),
            "ortho_max": round(float(ortho[nz_ref].max().item()) if bool(nz_ref.any()) else 0.0, 8),
            "zero_both_frac": round(frac_zero, 4),
            "zero_ref_grown_rows": int(zero_ref_grown.sum().item()),
            "pure_wd_frac": round(frac_pure_wd, 4),
        }
        if frac_zero >= 1.0:
            dead_zero_layers.append(k)
        elif bool(nz_ref.any()) and frac_pure_wd >= 0.95:
            pure_wd_layers.append(k)
    return {
        "ref_ckpt": str(ref_op_ckpt),
        "n_compared_layers": len(layers),
        "dead_zero_layers": dead_zero_layers,
        "pure_wd_layers": pure_wd_layers,
        "layers": layers,
    }


def _check_status(val: bool, warn_cond: bool = False) -> str:
    if not val:
        return "FAIL"
    return "WARN" if warn_cond else "PASS"


def _worst_status(statuses: Sequence[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def run_canary(
    *,
    op_ckpt: Path,
    tac_ckpt: Path,
    strat_ckpt: Optional[Path] = None,
    n_battles: int = 8,
    horizon: int = 180,
    device: str = "cpu",
    pool: str = "spr_train",
    seed: int = 20261222,
    compare_op_ckpt: Optional[Path] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute read-only activation/input/weight canary and return structured report dict."""
    _check_out_safe(out_path, (op_ckpt, tac_ckpt, strat_ckpt, compare_op_ckpt))
    dev = torch.device(device)
    P = copy.deepcopy(load_params())
    sim_battle.freeze_params_cache(P, device=str(dev))

    bundle = OC.restore_bundle(op_ckpt, str(dev))
    op_net = bundle["net"].eval()
    bb = bundle["rel_backbone"]
    if bb is not None:
        bb.eval()
    tac_net = OP_V2.load_frozen_tactic4(tac_ckpt, str(dev))
    tac_net.eval()

    bb_parity_ok = True
    bb_parity_err: Optional[str] = None
    if bb is not None:
        try:
            OP_V2._verify_bb2_allclose(bb, getattr(tac_net, "_bundled_rel_backbone", None), "O2 vs T4")
        except Exception as exc:
            bb_parity_ok = False
            bb_parity_err = str(exc)

    strat_net = None
    if strat_ckpt is not None:
        from net.strategist import generic_net as GN
        strat_net = GN.load_generic_strategist(strat_ckpt, str(dev))
        strat_net.eval()

    entries = _sample_canary_entries(max(1, int(n_battles)), int(seed), pool)
    job_spec = _build_canary_spec(
        entries, P, str(dev), seed=int(seed), horizon=int(horizon), strat_net=strat_net,
    )
    plans_list = job_spec.get("plans")
    use_stage3 = bool(plans_list is not None and all(_is_stage3_plan(pl) for pl in plans_list))

    flags_daf, flags_wave = OP_V2._tactic4_flags(tac_net)
    ck = bundle["ck"]
    roll = HS.HybridRollout(
        job_spec,
        op_net,
        tac_net,
        P,
        str(dev),
        stage3_intent=use_stage3,
        rel_backbone=bb,
        rel_mix=1.0,
        check_parcels=False,
        greedy_op=True,
        greedy_tac=True,
        disable_assault_fill=bool(ck.get("disable_assault_fill", flags_daf)),
        wave1_retreat_safe=bool(ck.get("wave1_retreat_safe", flags_wave)),
    )

    act_map_vec = _ActStats()
    act_map_conv2 = _ActStats()
    act_where_a = _ActStats()
    act_where_a_in = _ActStats()
    turn_hist = torch.zeros(16, dtype=torch.long)

    col_op_intent = _ColStats()
    col_node_v2 = _ColStats()
    col_edge_v2 = _ColStats()
    col_group_proj = _ColStats()
    hist5_valid_num = 0
    hist5_valid_den = 0

    s3_ratios: Dict[str, List[float]] = {
        "trend_to_summary": [],
        "trend_risk_to_summary": [],
        "intent_to_tokens": [],
    }
    enc_cache: Dict[str, torch.Tensor] = {}
    op_intent_active_mask: List[Optional[torch.Tensor]] = [None]

    mixed_shooter_picks = 0
    mixed_shooter_invalid_pre_mask = 0
    mixed_shooter_kept = 0
    mixed_shooter_guard_drops = 0

    handles: List[Any] = []
    orig_build_op = roll._build_op_input
    orig_op_forward = op_net.forward
    orig_player = roll.engine.tac.player
    orig_tick_tactic = roll.engine.tick_tactic
    try:
        def _wrapped_build_op(raw_t, sec, hist5=None, *, groups=None, destinations=None):
            inp = orig_build_op(raw_t, sec, hist5=hist5, groups=groups, destinations=destinations)
            oi = inp.get("op_intent")
            if oi is not None:
                cur_g = roll.groups if groups is None else groups
                on_m = cur_g.on.to(oi.device) & (oi[..., 11] > 0.5)
                col_op_intent.update(oi, mask=on_m)
                op_intent_active_mask[0] = on_m.detach()
            else:
                op_intent_active_mask[0] = None
            return inp

        def _wrapped_op_forward(*args, **kwargs):
            out, enc = orig_op_forward(*args, **kwargs)
            act_d = out.get("act") if isinstance(out, dict) else None
            task_m = out.get("task") if isinstance(out, dict) else None
            if isinstance(act_d, dict) and "turn" in act_d and torch.is_tensor(task_m):
                turns = act_d["turn"].detach()
                tm = task_m.detach().bool()
                if turns.shape == tm.shape and bool(tm.any()):
                    for c in turns[tm].reshape(-1).cpu().tolist():
                        if 0 <= int(c) < turn_hist.numel():
                            turn_hist[int(c)] += 1
            return out, enc

        def _on_player_pick(view, raw_out):
            nonlocal mixed_shooter_picks, mixed_shooter_invalid_pre_mask, mixed_shooter_kept
            n_att, n_inv, n_kept = _eval_mixed_shooter_pick(view, raw_out)
            mixed_shooter_picks += n_att
            mixed_shooter_invalid_pre_mask += n_inv
            mixed_shooter_kept += n_kept

        def _wrapped_tick_tactic(raw_t, card_t, bounds, **kwargs):
            nonlocal mixed_shooter_guard_drops
            tac = roll.engine.tac
            before = int(tac.counts.get("ended_unit_illegal", 0)) if isinstance(getattr(tac, "counts", None), dict) else 0
            out = orig_tick_tactic(raw_t, card_t, bounds, **kwargs)
            after = int(tac.counts.get("ended_unit_illegal", 0)) if isinstance(getattr(tac, "counts", None), dict) else 0
            if after > before:
                mixed_shooter_guard_drops += (after - before)
            return out

        if hasattr(op_net, "enc"):
            def _h_enc(_m, _in, out):
                if isinstance(out, dict):
                    if "summary" in out:
                        enc_cache["summary"] = out["summary"].detach().to(dtype=torch.float64)
                    if "tokens" in out:
                        enc_cache["tokens"] = out["tokens"].detach().to(dtype=torch.float64)
            handles.append(op_net.enc.register_forward_hook(_h_enc))
            if hasattr(op_net.enc, "map"):
                handles.append(op_net.enc.map.vec.register_forward_hook(
                    lambda _m, _in, out: act_map_vec.update_ch(out, ch_dim=1)
                ))
                if len(op_net.enc.map.convs) >= 3:
                    handles.append(op_net.enc.map.convs[2].register_forward_hook(
                        lambda _m, _in, out: act_map_conv2.update_ch(out, ch_dim=1)
                    ))
            if hasattr(op_net.enc, "pool") and hasattr(op_net.enc.pool, "group_proj"):
                handles.append(op_net.enc.pool.group_proj[0].register_forward_pre_hook(
                    lambda _m, args: col_group_proj.update(args[0]) if args else None
                ))

        if hasattr(op_net, "heads"):
            handles.append(op_net.heads.where_a.register_forward_pre_hook(
                lambda _m, args: act_where_a_in.update_ch(args[0], ch_dim=1, ch_limit=64) if args else None
            ))
            handles.append(op_net.heads.where_a.register_forward_hook(
                lambda _m, _in, out: act_where_a.update_ch(out, ch_dim=1)
            ))

        if hasattr(op_net, "stage3"):
            def _h_t2s(_m, _in, out):
                s = enc_cache.get("summary")
                if s is not None and s.numel() > 0:
                    denom = s.norm(dim=-1).mean().clamp_min(1e-12)
                    s3_ratios["trend_to_summary"].append(float((out.detach().double().norm(dim=-1).mean() / denom).item()))

            def _h_tr2s(_m, _in, out):
                s = enc_cache.get("summary")
                if s is not None and s.numel() > 0:
                    denom = s.norm(dim=-1).mean().clamp_min(1e-12)
                    s3_ratios["trend_risk_to_summary"].append(float((out.detach().double().norm(dim=-1).mean() / denom).item()))

            def _h_i2t(_m, _in, out):
                tok = enc_cache.get("tokens")
                if tok is not None and tok.numel() > 0:
                    m = op_intent_active_mask[0]
                    if m is not None and m.shape == tok.shape[:2]:
                        if not bool(m.any()):
                            return
                        o_sel = out.detach().double()[m]
                        t_sel = tok[m]
                    else:
                        o_sel = out.detach().double().reshape(-1, out.shape[-1])
                        t_sel = tok.reshape(-1, tok.shape[-1])
                    denom = t_sel.norm(dim=-1).mean().clamp_min(1e-12)
                    s3_ratios["intent_to_tokens"].append(float((o_sel.norm(dim=-1).mean() / denom).item()))

            handles.append(op_net.stage3.trend_to_summary.register_forward_hook(_h_t2s))
            handles.append(op_net.stage3.trend_risk_to_summary.register_forward_hook(_h_tr2s))
            handles.append(op_net.stage3.intent_to_tokens.register_forward_hook(_h_i2t))

        if bb is not None and isinstance(bb, RB2.RelEntityBackboneV2):
            def _h_node(_m, args):
                nonlocal hist5_valid_num, hist5_valid_den
                if not args:
                    return
                x = args[0]
                row_m = x[..., :98].abs().sum(dim=-1) > 0.0
                col_node_v2.update(x, mask=row_m)
                if roll.sec >= 6 and x.shape[-1] >= 152:
                    hist5_valid_num += int((row_m & (x[..., 151] > 0.5)).sum().item())
                    hist5_valid_den += int(row_m.sum().item())

            handles.append(bb.node_in[0].register_forward_pre_hook(_h_node))
            handles.append(bb.edge_in[0].register_forward_pre_hook(
                lambda _m, args: col_edge_v2.update(args[0]) if args else None
            ))

        roll._build_op_input = _wrapped_build_op
        op_net.forward = _wrapped_op_forward
        roll.engine.tac.player = _PlayerProxy(orig_player, _on_player_pick)
        roll.engine.tick_tactic = _wrapped_tick_tactic

        step_fn = OP_V2.PR.stepper(str(dev), True, len(entries))
        with torch.no_grad():
            for _ in range(max(1, int(horizon))):
                done = roll.step_second(step_fn)
                if bool(done.all()):
                    break
    finally:
        for h in handles:
            h.remove()
        roll._build_op_input = orig_build_op
        op_net.forward = orig_op_forward
        roll.engine.tac.player = orig_player
        roll.engine.tick_tactic = orig_tick_tactic

    op_raw = INT._unwrap_orig_mod(op_net)
    tac_raw = INT._unwrap_orig_mod(tac_net)
    adapter = getattr(tac_raw, "intent_adapter", None)
    w2 = getattr(getattr(adapter, "W2", None), "weight", None)
    w2_max = float(w2.detach().abs().max().item()) if w2 is not None else 0.0
    op_flag = bool(getattr(op_raw, "_coord_has_adapter", True))
    eff_flag = INT.effective_coord_has_adapter(op_net, tac_net)
    coord_consistent = (op_flag == (w2_max > 0.0))

    act_summary = {
        "O2.enc.map.vec": act_map_vec.summary(),
        "O2.enc.map.convs.2": act_map_conv2.summary(),
        "O2.heads.where_a": act_where_a.summary(),
        "O2.heads.where_a_in": act_where_a_in.summary(),
        "O2.heads.turn": {
            "counts": turn_hist.tolist(),
            "total": int(turn_hist.sum().item()),
            "unique_used": int((turn_hist > 0).sum().item()),
        },
    }
    oi_sum = col_op_intent.summary()
    col9_dead = False
    col10_dead = False
    if oi_sum.get("rows", 0) > 0:
        nz_oi = oi_sum["nonzero_frac"]
        col9_dead = nz_oi[9] <= 0.0
        col10_dead = nz_oi[10] <= 0.0
    cols9_10_dead = col9_dead or col10_dead

    hist_checked = hist5_valid_den > 0
    must_nz_node = _NODE_V2_MUST_BE_NONZERO if hist_checked else {97}
    node_sum = col_node_v2.summary(whitelist=_NODE_V2_WHITELIST, must_nonzero=must_nz_node)
    edge_sum = col_edge_v2.summary(whitelist=_EDGE_V2_WHITELIST)
    gp_sum = col_group_proj.summary(whitelist=_group_proj_whitelist(int(getattr(op_raw, "d_model", 128))))

    hist5_valid_frac = (hist5_valid_num / hist5_valid_den) if hist_checked else None
    s3_ratio_means = {k: round(sum(v) / len(v), 8) if v else 0.0 for k, v in s3_ratios.items()}
    inv_rate = (mixed_shooter_invalid_pre_mask / mixed_shooter_picks) if mixed_shooter_picks > 0 else 0.0

    # Status checks (no empty-sample PASS!)
    act_status = _worst_status([
        _check_status(
            act_summary[name]["dead_frac"] < 0.9 if act_summary[name]["calls"] > 0 else True,
            warn_cond=(act_summary[name]["calls"] == 0 or act_summary[name]["dead_frac"] > 0.25),
        )
        for name in ("O2.enc.map.vec", "O2.enc.map.convs.2", "O2.heads.where_a", "O2.heads.where_a_in")
    ])
    oi_status = _check_status(
        not cols9_10_dead if oi_sum.get("rows", 0) > 0 else True,
        warn_cond=(oi_sum.get("rows", 0) == 0),
    )
    in_status = _worst_status([
        oi_status,
        _check_status(not node_sum.get("must_nonzero_dead"), warn_cond=bool(node_sum.get("unexpected_zero_cols"))),
        _check_status(True, warn_cond=bool(edge_sum.get("unexpected_zero_cols"))),
        _check_status(True, warn_cond=bool(gp_sum.get("unexpected_zero_cols"))),
    ])
    s3_has_samples = bool(s3_ratios["trend_to_summary"]) and bool(s3_ratios["intent_to_tokens"])
    s3_status = _check_status(
        bb_parity_ok,
        warn_cond=(not coord_consistent or not s3_has_samples),
    )
    mixed_status = _check_status(
        inv_rate == 0.0,
        warn_cond=(mixed_shooter_picks == 0),
    )

    overall = _worst_status([act_status, in_status, s3_status, mixed_status])
    report: Dict[str, Any] = {
        "overall": overall,
        "meta": {
            "op_ckpt": str(op_ckpt),
            "tac_ckpt": str(tac_ckpt),
            "strat_ckpt": None if strat_ckpt is None else str(strat_ckpt),
            "strat_loaded": strat_net is not None,
            "stage3_intent": use_stage3,
            "n_battles": len(entries),
            "horizon": int(horizon),
            "sec_reached": int(roll.sec),
            "pool": pool,
            "device": str(dev),
        },
        "statuses": {
            "activations": act_status,
            "inputs": in_status,
            "stage3_residuals": s3_status,
            "mixed_shooter": mixed_status,
        },
        "activations": act_summary,
        "inputs": {
            "op_intent": oi_sum,
            "op_intent_col9_dead": col9_dead,
            "op_intent_col10_dead": col10_dead,
            "op_intent_cols_9_10_dead": cols9_10_dead,
            "history5_checked": hist_checked,
            "history5_valid_frac": None if hist5_valid_frac is None else round(hist5_valid_frac, 6),
            "node_v2": {k: node_sum[k] for k in ("rows", "n_cols", "unexpected_zero_cols", "must_nonzero_dead")},
            "edge_v2": {k: edge_sum[k] for k in ("rows", "n_cols", "unexpected_zero_cols")},
            "group_proj": {k: gp_sum[k] for k in ("rows", "n_cols", "unexpected_zero_cols")},
        },
        "stage3_residuals": {
            "bb2_parity_ok": bb_parity_ok,
            "bb2_parity_error": bb_parity_err,
            "sample_counts": {k: len(v) for k, v in s3_ratios.items()},
            "ratio_means": s3_ratio_means,
            "tac_intent_adapter_w2_max": round(w2_max, 8),
            "op_coord_has_adapter": op_flag,
            "effective_coord_has_adapter": eff_flag,
            "coord_has_adapter_consistent": coord_consistent,
        },
        "mixed_shooter": {
            "picks": mixed_shooter_picks,
            "invalid_picks": mixed_shooter_invalid_pre_mask,
            "kept": mixed_shooter_kept,
            "guard_drops_total": mixed_shooter_guard_drops,
            "invalid_pick_rate": round(inv_rate, 6),
        },
    }
    if compare_op_ckpt is not None:
        report["weight_delta"] = _compare_op_checkpoints(op_ckpt, compare_op_ckpt)
    return report


def format_report(report: Dict[str, Any]) -> str:
    st = report["statuses"]
    m = report["meta"]
    lines = [
        f"=== HEALTH CANARY: {report['overall']} ===",
        f"op={m['op_ckpt']}  tac={m['tac_ckpt']}  stage3={m['stage3_intent']}  n={m['n_battles']}  sec={m['sec_reached']}/{m['horizon']}  dev={m['device']}",
        f"[1] Activations ({st['activations']}):",
    ]
    for k in ("O2.enc.map.vec", "O2.enc.map.convs.2", "O2.heads.where_a", "O2.heads.where_a_in"):
        a = report["activations"][k]
        lines.append(
            f"    {k:22s} calls={a['calls']:3d} active_mean={a['active_frac_mean']:.3f} "
            f"dead={a['dead_channels']}/{a['n_channels']}"
        )
    th = report["activations"]["O2.heads.turn"]
    lines.append(f"    {'O2.heads.turn':22s} unique={th['unique_used']}/16 total={th['total']} hist={th['counts']}")

    inp = report["inputs"]
    lines.append(f"[2] Inputs ({st['inputs']}):")
    lines.append(
        f"    op_intent rows={inp['op_intent']['rows']} col9_dead={inp['op_intent_col9_dead']} col10_dead={inp['op_intent_col10_dead']}"
    )
    if inp["op_intent"]["rows"] > 0:
        lines.append(f"      nz={inp['op_intent']['nonzero_frac']}")
        lines.append(f"      std={inp['op_intent']['std']}")
    hf_str = "skipped(<6s)" if not inp["history5_checked"] else f"{inp['history5_valid_frac']:.4f}"
    lines.append(f"    history5_valid_frac={hf_str}")
    lines.append(
        f"    node_v2 unexpected_zero={inp['node_v2']['unexpected_zero_cols']} "
        f"must_dead={inp['node_v2']['must_nonzero_dead']}"
    )
    lines.append(f"    edge_v2 unexpected_zero={inp['edge_v2']['unexpected_zero_cols']}")
    lines.append(f"    group_proj unexpected_zero={inp['group_proj']['unexpected_zero_cols']}")

    s3 = report["stage3_residuals"]
    lines.append(f"[3] Stage 3 residuals & adapter ({st['stage3_residuals']}):")
    lines.append(f"    bb2_parity_ok={s3['bb2_parity_ok']} counts={s3['sample_counts']} ratios={s3['ratio_means']}")
    lines.append(
        f"    tac_W2_max={s3['tac_intent_adapter_w2_max']} op_flag={s3['op_coord_has_adapter']} "
        f"eff_flag={s3['effective_coord_has_adapter']} consistent={s3['coord_has_adapter_consistent']}"
    )

    ms = report["mixed_shooter"]
    lines.append(
        f"[4] Mixed-group shooter ({st['mixed_shooter']}): "
        f"picks={ms['picks']} invalid={ms['invalid_picks']} kept={ms['kept']} "
        f"guard_drops={ms['guard_drops_total']} rate={ms['invalid_pick_rate']:.6f}"
    )

    if "weight_delta" in report:
        wd = report["weight_delta"]
        lines.append(
            f"[5] Weight delta vs {wd['ref_ckpt']}: layers={wd['n_compared_layers']} "
            f"dead_zero={len(wd['dead_zero_layers'])} pure_wd={len(wd['pure_wd_layers'])}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Read-only activation/input/weight health canary for Stage 3 Hybrid.")
    p.add_argument("--op-ckpt", type=Path, required=True)
    p.add_argument("--tac-ckpt", type=Path, required=True)
    p.add_argument("--strat-ckpt", type=Path, default=None)
    p.add_argument("--compare-op-ckpt", type=Path, default=None)
    p.add_argument("--n-battles", type=int, default=8)
    p.add_argument("--horizon", type=int, default=180)
    p.add_argument("--pool", choices=("spr_train", "spr_val", "any"), default="spr_train")
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--fail-exit", action="store_true", help="Exit with code 2 when overall status is FAIL.")
    args = p.parse_args(argv)

    _check_out_safe(args.out, (args.op_ckpt, args.tac_ckpt, args.strat_ckpt, args.compare_op_ckpt))
    report = run_canary(
        op_ckpt=args.op_ckpt,
        tac_ckpt=args.tac_ckpt,
        strat_ckpt=args.strat_ckpt,
        n_battles=args.n_battles,
        horizon=args.horizon,
        device=args.device,
        pool=args.pool,
        seed=args.seed,
        compare_op_ckpt=args.compare_op_ckpt,
        out_path=args.out,
    )
    print(format_report(report), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    if args.fail_exit and report["overall"] == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
