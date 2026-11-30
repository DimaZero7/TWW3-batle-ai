"""S1 Strategist 8-Plan Branching Trainer & Exam (Step 2, <= 30 min GPU).

8 BattlePlan actions (geometry-only availability mask, ZERO tactical heuristics):
  0..2: HOLD_CREST_1..3      (crest.find ridge 1..3)
  3..5: REVERSE_SLOPE_1..3   (30 m behind ridge 1..3 facing enemy, shooters behind line)
  6:    CLOSE_TO_MIDRANGE    (front-edge deploy + t=0 LR)
  7:    ASSAULT              (front-edge deploy + t=0 LS)

Disjoint maps & compositions:
  - Train maps : ksl_plains_01 + synthetic families (ridge, none, shift) via s1_ground
  - Exam maps  : kho_wastes_01, ksl_river_01 + synthetic family (low)
  - Archetypes : 16 total (12 train / 4 held-out exam) parameterized by
                 (ranged_share, range_adv, artillery, fast), instantiable at BOTH 12x12 and 20x20
                 with exact same class proportions for Astra #5's transfer check.

Training objective:
  - Soft CE to q = softmax((s - s_max) / sigma) over legal plans
  - Pairwise margin loss max(0, 0.05 - (l_i - l_j)) for legal pairs with s_i - s_j > 2*sigma
  - 0.1 * KL(pi || pi_S0_3) anchor (S0-3 KEEP -> CLOSE_TO_MIDRANGE, ridge k -> HOLD_CREST_k)
  - Left-right reflection augmentation + B1 FeatureMask & sim_live_gate
  - Stop-check before training if a single plan wins > 80% of scenes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    torch._inductor.config.max_fusion_size = 16
except Exception:
    pass

from net.common import battle_plan as BP
from net.common import branch_rollout as BR
from net.common import sim_live_mask as B1
from net.matchup import duel as DU
from net.operative import nav as NAV
from net.operative import o4_outranged as O4
from net.strategist import crest as CR
from net.strategist import deploy as SDP
from net.strategist import s1_ground as SG
from net.tactic import ckpt as TC
from net.tactic import pin as PN
from sim import battle as sim_battle
from sim import scenario
from sim import state as S
from sim import terrain
from sim.params import load as load_params

KIND_S1_BRANCH = "strategist_s1_branch_v1"
ACTIONS = BP.S1_PLANS
N_ACTIONS = len(ACTIONS)  # 8
REVERSE_BACK_M = BP.REVERSE_SLOPE_BACK_M  # 30.0 m (within 25-35 m)
LIMIT_S = 420
EARLY_STOP_RATIO = 3.0

# 16 composition archetypes (12 train / 4 held-out exam):
# Each defines proportional composition (inf_share, rng_share, art_n_20, fast_n_20, own_range_tier, en_range_tier,
# enemy_art_n_20, enemy_fast_n_20, task)
ARCHETYPES_TRAIN: List[Dict[str, Any]] = [
    {"name": "tr_balanced_hold",      "own": "emp", "en": "skv", "own_rng": 0.35, "own_art": 0, "own_fast": 0, "en_rng": 0.30, "en_art": 2, "en_fast": 2, "task": "hold"},
    {"name": "tr_gunline_vs_rush",    "own": "emp", "en": "skv", "own_rng": 0.45, "own_art": 2, "own_fast": 0, "en_rng": 0.10, "en_art": 0, "en_fast": 4, "task": "hold"},
    {"name": "tr_melee_vs_art",       "own": "emp", "en": "skv", "own_rng": 0.10, "own_art": 0, "own_fast": 2, "en_rng": 0.35, "en_art": 3, "en_fast": 1, "task": "hold"},
    {"name": "tr_midrange_vs_jezz",   "own": "emp", "en": "skv", "own_rng": 0.40, "own_art": 0, "own_fast": 2, "en_rng": 0.40, "en_art": 2, "en_fast": 2, "task": "hold"},
    {"name": "tr_art_duel",           "own": "emp", "en": "skv", "own_rng": 0.30, "own_art": 3, "own_fast": 2, "en_rng": 0.30, "en_art": 2, "en_fast": 2, "task": "hold"},
    {"name": "tr_heavy_inf_attack",   "own": "emp", "en": "skv", "own_rng": 0.20, "own_art": 1, "own_fast": 2, "en_rng": 0.35, "en_art": 1, "en_fast": 1, "task": "destroy"},
    {"name": "tr_cav_wing_hold",      "own": "emp", "en": "skv", "own_rng": 0.30, "own_art": 1, "own_fast": 4, "en_rng": 0.25, "en_art": 1, "en_fast": 3, "task": "hold"},
    {"name": "tr_pure_melee_hold",    "own": "emp", "en": "skv", "own_rng": 0.00, "own_art": 0, "own_fast": 3, "en_rng": 0.15, "en_art": 0, "en_fast": 2, "task": "hold"},
    {"name": "tr_xbow_hill_def",      "own": "emp", "en": "emp", "own_rng": 0.45, "own_art": 1, "own_fast": 1, "en_rng": 0.30, "en_art": 1, "en_fast": 2, "task": "hold"},
    {"name": "tr_outranged_emp_art",  "own": "emp", "en": "emp", "own_rng": 0.35, "own_art": 0, "own_fast": 2, "en_rng": 0.35, "en_art": 3, "en_fast": 2, "task": "hold"},
    {"name": "tr_skv_horde_attack",   "own": "emp", "en": "skv", "own_rng": 0.35, "own_art": 1, "own_fast": 1, "en_rng": 0.20, "en_art": 0, "en_fast": 3, "task": "destroy"},
    {"name": "tr_skirmish_counter",   "own": "emp", "en": "skv", "own_rng": 0.50, "own_art": 1, "own_fast": 2, "en_rng": 0.45, "en_art": 1, "en_fast": 2, "task": "hold"},
]

ARCHETYPES_HELD: List[Dict[str, Any]] = [
    {"name": "ho_showcase_mix",       "own": "emp", "en": "skv", "own_rng": 0.42, "own_art": 0, "own_fast": 0, "en_rng": 0.32, "en_art": 2, "en_fast": 3, "task": "hold"},
    {"name": "ho_heavy_art_siege",    "own": "emp", "en": "skv", "own_rng": 0.25, "own_art": 1, "own_fast": 3, "en_rng": 0.40, "en_art": 3, "en_fast": 2, "task": "hold"},
    {"name": "ho_assault_longrifle",  "own": "emp", "en": "emp", "own_rng": 0.35, "own_art": 2, "own_fast": 2, "en_rng": 0.40, "en_art": 2, "en_fast": 2, "task": "destroy"},
    {"name": "ho_rush_vs_monsters",   "own": "emp", "en": "skv", "own_rng": 0.30, "own_art": 0, "own_fast": 2, "en_rng": 0.15, "en_art": 1, "en_fast": 4, "task": "hold"},
]

UNIT_POOLS = {
    "emp": {
        "lord": "wh_main_emp_cha_general_0",
        "inf": ["wh_main_emp_inf_halberdiers", "wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_greatswords"],
        "rng": ["wh_main_emp_inf_handgunners", "wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_huntsmen_0"],
        "rng_held": ["wh3_dlc25_emp_inf_nuln_ironsides", "wh3_dlc25_emp_inf_hochland_long_rifles", "wh_main_emp_inf_crossbowmen"],
        "art": ["wh_main_emp_art_mortar", "wh_main_emp_art_great_cannon"],
        "fast": ["wh_main_emp_cav_empire_knights", "wh_main_emp_cav_reiksguard"],
        "fast_held": ["wh_main_emp_cav_demigryph_knights_0", "wh3_dlc25_emp_cav_knights_of_the_black_rose"],
        "faction": "wh_main_emp_empire",
    },
    "skv": {
        "lord": "wh2_main_skv_cha_warlord_0",
        "inf": ["wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1", "wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_1"],
        "rng": ["wh2_dlc12_skv_inf_warplock_jezzails_0", "wh2_main_skv_inf_skavenslave_slingers_0", "wh2_main_skv_inf_gutter_runner_slingers_0"],
        "rng_held": ["wh2_dlc12_skv_inf_ratling_gun_0", "wh2_dlc12_skv_inf_warplock_jezzails_0", "wh2_main_skv_inf_gutter_runner_slingers_1"],
        "art": ["wh2_main_skv_art_warp_lightning_cannon", "wh2_main_skv_art_plagueclaw_catapult"],
        "fast": ["wh2_dlc16_skv_mon_wolf_rats_0", "wh2_main_skv_mon_rat_ogres"],
        "fast_held": ["wh2_dlc16_skv_mon_brood_horror_0", "wh2_dlc16_skv_mon_wolf_rats_1"],
        "faction": "wh2_main_skv_skaven",
    },
}


def build_roster_for_archetype(arch: Dict[str, Any], per_side: int, rng: random.Random, held: bool = False) -> Tuple[List[str], List[str]]:
    """Build (own_keys, enemy_keys) of length `per_side` (lord first) preserving exact class proportions
    across 12x12 and 20x20."""
    def _one(fac: str, rng_share: float, art_20: int, fast_20: int) -> List[str]:
        pool = UNIT_POOLS[fac]
        n_non_lord = max(per_side - 1, 1)
        scale = n_non_lord / 19.0
        n_art = min(int(round(art_20 * scale)), max(n_non_lord // 4, 0))
        n_fast = min(int(round(fast_20 * scale)), max(n_non_lord // 3, 0))
        n_rng = min(int(round(rng_share * n_non_lord)), max(n_non_lord - n_art - n_fast - 2, 0))
        n_inf = max(n_non_lord - n_art - n_fast - n_rng, 0)
        rk = pool["rng_held"] if held else pool["rng"]
        fk = pool["fast_held"] if held else pool["fast"]
        keys = [pool["lord"]]
        for i in range(n_inf):
            keys.append(pool["inf"][(i + rng.randint(0, 3)) % len(pool["inf"])])
        for i in range(n_rng):
            keys.append(rk[(i + rng.randint(0, len(rk) - 1)) % len(rk)])
        for i in range(n_art):
            keys.append(pool["art"][i % len(pool["art"])])
        for i in range(n_fast):
            keys.append(fk[i % len(fk)])
        return keys[:per_side]

    return (
        _one(arch["own"], arch["own_rng"], arch["own_art"], arch["own_fast"]),
        _one(arch["en"], arch["en_rng"], arch["en_art"], arch["en_fast"]),
    )


def map_zones(map_name: str, rng: Optional[random.Random] = None) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return (own_zone, enemy_zone) for captured or synthetic map."""
    if map_name in ("ksl_plains_01", "kho_wastes_01", "ksl_river_01"):
        meta = json.loads((Path("sim/maps") / map_name / "meta.json").read_text(encoding="utf-8"))
        zs = meta.get("game_deployment_zones") or meta.get("deployment_zones")
        oz = {"x": float(zs[0]["x"]), "z": float(zs[0]["z"]), "b": float(zs[0]["bearing_deg"]),
              "front": float(zs[0]["width"]), "depth": float(zs[0]["depth"])}
        ez = {"x": float(zs[1]["x"]), "z": float(zs[1]["z"]), "b": float(zs[1]["bearing_deg"]),
              "front": float(zs[1]["width"]), "depth": float(zs[1]["depth"])}
        return oz, ez
    if SG.is_synth(map_name):
        pool, k, _ = SG.parse(map_name)
        e = SG.entry(pool, k)
        a = math.radians(e["phi"])
        oz = {"x": float(e["cx"]), "z": float(e["cz"]), "b": float(e["phi"]) % 360.0, "front": 416.0, "depth": 176.0}
        apart = 368.0
        ez = {"x": float(e["cx"]) + apart * math.sin(a), "z": float(e["cz"]) + apart * math.cos(a),
              "b": (float(e["phi"]) + 180.0) % 360.0, "front": 416.0, "depth": 176.0}
        return oz, ez
    oz = {"x": -184.0, "z": 0.0, "b": 90.0, "front": 416.0, "depth": 176.0}
    ez = {"x": 184.0, "z": 0.0, "b": 270.0, "front": 416.0, "depth": 176.0}
    return oz, ez


def legal_s1_plans(fd: Dict[str, Any], G: Dict[str, Any], own_zone: Dict[str, float]) -> List[bool]:
    """Geometry-only availability mask over the 8 S1 plans (ZERO tactical heuristics!).
    - HOLD_CREST_k (0..2): ridge k exists and is geometrically valid (fits zone, passable).
    - REVERSE_SLOPE_k (3..5): HOLD_CREST_k is valid AND 30 m behind ridge k stays inside own_zone & passable.
    - CLOSE_TO_MIDRANGE (6), ASSAULT (7): always geometrically available."""
    cands = fd.get("cands") or []
    legal = [False] * N_ACTIONS
    legal[6] = True  # CLOSE_TO_MIDRANGE
    legal[7] = True  # ASSAULT
    half_d = float(own_zone["depth"]) / 2.0
    half_f = float(own_zone["front"]) / 2.0
    zb = math.radians(float(own_zone["b"]))
    cz_c, cz_s = math.cos(zb), math.sin(zb)

    for k in range(3):
        if k >= len(cands):
            continue
        tok = cands[k]
        if not bool(tok.get("valid", False)):
            continue
        legal[k] = True  # HOLD_CREST_{k+1}
        rev = BP.reverse_slope_token(tok, back_m=REVERSE_BACK_M)
        dx = rev["x"] - float(own_zone["x"])
        dz = rev["z"] - float(own_zone["z"])
        s_loc = dx * cz_c - dz * cz_s
        f_loc = dx * cz_s + dz * cz_c
        # Geometry-only check: reverse-slope center stays inside zone with >=18 m margin & unblocked
        in_zone = (abs(s_loc) <= half_f - 24.0) and (-half_d + 18.0 <= f_loc <= half_d - 18.0)
        unblocked = int(CR._node(G, "blk", rev["x"], rev["z"])) == 0
        if in_zone and unblocked:
            legal[3 + k] = True  # REVERSE_SLOPE_{k+1}
    return legal


# ------------------------------------------------------------------ S1 compact features & reflection

S1_GLOBAL_DIM = 20
S1_RIDGE_DIM = 10
S1_FEAT_DIM = S1_GLOBAL_DIM + 3 * S1_RIDGE_DIM  # 50 clean scalars

# Lateral `s` indices inside each ridge block (offset 0 within ridge block) for exact reflection!
S1_BINARY_COLS = (0, 7, 13, 18, 19)  # task, own_art>0, en_art>0, own_fast>0, en_fast>0


def _army_summary(keys: Sequence[str], passports: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """(inf_share, rng_share, art_share, fast_share, eff_rng_m, max_rng_m) over non-lord units."""
    non_lord = [k for k in keys[1:]] if len(keys) > 1 else list(keys)
    n = max(len(non_lord), 1)
    n_inf = n_rng = n_art = n_fast = 0
    rngs: List[float] = []
    for k in non_lord:
        p = passports.get(k) or {}
        caste = str(p.get("caste") or "")
        rm = float((p.get("missile") or {}).get("range_m") or 0.0)
        run = float((p.get("speed") or {}).get("run") or 0.0)
        if caste == "warmachine" or rm >= 250.0:
            n_art += 1
        elif caste == "missile_infantry" or rm > 0.0:
            n_rng += 1
        elif run >= 6.5:
            n_fast += 1
        else:
            n_inf += 1
        if rm > 0.0:
            rngs.append(rm)
    eff_rng = min(rngs) if rngs else 0.0
    max_rng = max(rngs) if rngs else 0.0
    return n_inf / n, n_rng / n, n_art / n, n_fast / n, eff_rng, max_rng


def extract_s1_features(
    own_keys: Sequence[str],
    enemy_keys: Sequence[str],
    fd: Dict[str, Any],
    G: Dict[str, Any],
    own_zone: Dict[str, float],
    passports: Dict[str, Any],
    task: str = "hold",
) -> np.ndarray:
    """Extract compact 50-dim S1 feature vector (20 global + 3 x 10 ridge descriptors)."""
    o_inf, o_rng, o_art, o_fast, o_erng, o_mrng = _army_summary(own_keys, passports)
    e_inf, e_rng, e_art, e_fast, e_erng, e_mrng = _army_summary(enemy_keys, passports)
    cen = fd["centre"]
    h_cen = float(cen["h0"])
    cands = fd.get("cands") or []

    glob = [
        1.0 if task == "destroy" else 0.0,
        o_inf, o_rng, o_art, o_fast,
        o_erng / 300.0, o_mrng / 500.0,
        1.0 if o_art > 0.0 else 0.0,
        e_inf, e_rng, e_art, e_fast,
        e_mrng / 500.0,
        1.0 if e_art > 0.0 else 0.0,
        (e_mrng - o_erng) / 200.0,
        float(own_zone["front"]) / 416.0,
        float(own_zone["depth"]) / 176.0,
        float(cen["band"]),
        1.0 if o_fast > 0.0 else 0.0,
        1.0 if e_fast > 0.0 else 0.0,
    ]
    assert len(glob) == S1_GLOBAL_DIM

    ridge_feats: List[float] = []
    for k in range(3):
        if k < len(cands) and bool(cands[k].get("valid", False)):
            t = cands[k]
            rev = BP.reverse_slope_token(t, back_m=REVERSE_BACK_M)
            h_rev = float(CR.height(G, rev["x"], rev["z"]))
            rev_blk = float(int(CR._node(G, "blk", rev["x"], rev["z"])) == 0)
            ridge_feats.extend([
                float(t["s"]) / 200.0,          # offset 0: lateral s (negated on reflection!)
                float(t["f"]) / 100.0,          # offset 1: forward f
                float(t["band"]),               # offset 2: crest slope band
                float(t["band_p25"]),           # offset 3: p25 slope band
                float(t["rise60"]) / 20.0,      # offset 4: rise over 60m
                float(t["back20"]) / 10.0,      # offset 5: reverse slope drop 20m behind crest
                float(t["forest"]),             # offset 6: forest cover share
                (float(t["h0"]) - h_cen) / 20.0,# offset 7: height vs zone center
                (h_rev - float(t["h0"])) / 10.0,# offset 8: reverse-slope height drop behind crest
                rev_blk,                        # offset 9: reverse-slope passability
            ])
        else:
            ridge_feats.extend([0.0] * S1_RIDGE_DIM)

    vec = np.asarray(glob + ridge_feats, dtype=np.float32)
    assert vec.shape == (S1_FEAT_DIM,)
    return vec


def reflect_s1_sample(
    x: np.ndarray,
    legal: np.ndarray,
    scores: Optional[np.ndarray] = None,
    q: Optional[np.ndarray] = None,
    s03_probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact left-right reflection augmentation: negates lateral `s` and reverses ridge slots 0..n_valid-1
    (keeping crest.find's ascending-`s` left-to-right ordering!)."""
    xr = x.copy()
    valid_k = [k for k in range(3) if bool(legal[k])]
    perm_k = [0, 1, 2]
    if len(valid_k) >= 2:
        rev_k = list(reversed(valid_k))
        for dst_k, src_k in zip(valid_k, rev_k):
            perm_k[dst_k] = src_k

    # Reorder ridge blocks & negate lateral `s` (offset 0 of each ridge block)
    for dst_k in range(3):
        src_k = perm_k[dst_k]
        b0_dst = S1_GLOBAL_DIM + dst_k * S1_RIDGE_DIM
        b0_src = S1_GLOBAL_DIM + src_k * S1_RIDGE_DIM
        xr[b0_dst:b0_dst + S1_RIDGE_DIM] = x[b0_src:b0_src + S1_RIDGE_DIM]
        xr[b0_dst] = -xr[b0_dst]

    act_perm = [perm_k[0], perm_k[1], perm_k[2], 3 + perm_k[0], 3 + perm_k[1], 3 + perm_k[2], 6, 7]
    out: Dict[str, Any] = {"x": xr, "legal": legal[act_perm].copy()}
    if scores is not None:
        out["scores"] = scores[act_perm].copy()
    if q is not None:
        out["q"] = q[act_perm].copy()
    if s03_probs is not None:
        out["s03_probs"] = s03_probs[act_perm].copy()
    return out


# ------------------------------------------------------------------ S1 Network & Checkpoint

class StratBranchNet(nn.Module):
    """Compact S1 8-plan policy MLP (~20k params) with frozen B1 FeatureMask buffers."""

    def __init__(self, in_dim: int = S1_FEAT_DIM, hidden: int = 128, n_actions: int = N_ACTIONS):
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_actions = int(n_actions)
        self.b1 = B1.FeatureMask(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor, legal: Optional[torch.Tensor] = None) -> torch.Tensor:
        xm = self.b1(x)
        h = F.relu(self.fc1(xm))
        h = F.relu(self.fc2(h))
        logits = self.head(h)
        if legal is not None:
            logits = torch.where(legal, logits, torch.full_like(logits, -1e9))
        return logits


def save_s1_branch(path: str | Path, net: StratBranchNet, extra: Optional[Dict[str, Any]] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".part"
    with open(tmp, "wb") as fh:
        torch.save({"kind": KIND_S1_BRANCH, "in_dim": net.in_dim, "n_actions": net.n_actions,
                    "net": net.state_dict(), **(extra or {})}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(p))


def restore_s1_branch(path: str | Path, device: str = "cpu") -> Tuple[StratBranchNet, Dict[str, Any]]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    if ck.get("kind") != KIND_S1_BRANCH:
        raise ValueError(f"Expected {KIND_S1_BRANCH}, got {ck.get('kind')!r}")
    net = StratBranchNet(in_dim=int(ck["in_dim"]), n_actions=int(ck["n_actions"])).to(device)
    net.load_state_dict(ck["net"])
    return net, ck


def s0_3_anchor_probs(s03_logits_4: np.ndarray, legal_8: np.ndarray, eps: float = 0.02) -> np.ndarray:
    """Map S0-3 4-way probabilities (0=KEEP, 1..3=crest 1..3) onto 8 S1 actions:
    KEEP -> CLOSE_TO_MIDRANGE (6), crest k -> HOLD_CREST_k (k-1), smoothed over legal actions."""
    lg = np.asarray(s03_logits_4, dtype=np.float64)
    lg = lg - np.max(lg)
    p4 = np.exp(lg)
    p4 = p4 / max(p4.sum(), 1e-12)
    p8 = np.zeros(N_ACTIONS, dtype=np.float64)
    p8[6] = p4[0]
    for k in range(min(3, len(p4) - 1)):
        if bool(legal_8[k]):
            p8[k] = p4[1 + k]
        else:
            p8[6] += p4[1 + k]
    leg_f = np.asarray(legal_8, dtype=np.float64)
    n_leg = max(leg_f.sum(), 1.0)
    p8 = (1.0 - eps) * (p8 * leg_f) + eps * (leg_f / n_leg)
    p8 = p8 / max(p8.sum(), 1e-12)
    return p8.astype(np.float32)


# ------------------------------------------------------------------ Scene generation & plan deployment

def _deploy_plan_units(
    keys: Sequence[str],
    passports: Dict[str, Any],
    own_zone: Dict[str, float],
    tok: Dict[str, Any],
    plan_name: str,
) -> List[Dict[str, Any]]:
    """Lay out `keys` (lord first) inside `own_zone` according to one of the 8 S1 plans (0 errors)."""
    lord_k = keys[0]
    rest = list(keys[1:])
    melee = [k for k in rest if float(((passports.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) <= 0.0]
    ranged = [k for k in rest if float(((passports.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) > 0.0]

    zb = float(own_zone["b"])
    half_f = float(own_zone["front"]) / 2.0 - 12.0
    half_d = float(own_zone["depth"]) / 2.0 - 12.0

    if plan_name in ("CLOSE_TO_MIDRANGE", "ASSAULT"):
        anc_b = zb
        rad = math.radians(zb)
        # Front-edge deployment near forward edge of own_zone
        anc_x = float(own_zone["x"]) + (half_d - 22.0) * math.sin(rad)
        anc_z = float(own_zone["z"]) + (half_d - 22.0) * math.cos(rad)
    elif plan_name.startswith("REVERSE_SLOPE_"):
        rev = BP.reverse_slope_token(tok, back_m=REVERSE_BACK_M)
        anc_x, anc_z, anc_b = float(rev["x"]), float(rev["z"]), float(rev["b"])
    else:
        anc_x, anc_z, anc_b = float(tok["x"]), float(tok["z"]), float(tok["b"])

    # Clamp anchor safely inside own_zone
    zrad = math.radians(zb)
    cz, sz = math.cos(zrad), math.sin(zrad)
    dx, dz = anc_x - float(own_zone["x"]), anc_z - float(own_zone["z"])
    s_loc = max(-half_f + 40.0, min(half_f - 40.0, dx * cz - dz * sz))
    f_loc = max(-half_d + 35.0, min(half_d - 20.0, dx * sz + dz * cz))
    anc_x = float(own_zone["x"]) + s_loc * cz + f_loc * sz
    anc_z = float(own_zone["z"]) - s_loc * sz + f_loc * cz

    rad = math.radians(anc_b)
    ca, sa = math.cos(rad), math.sin(rad)

    def _place_row(u_keys: List[str], f_off: float, step_m: float, stagger: float = 0.0) -> List[Dict[str, Any]]:
        res = []
        k_n = len(u_keys)
        for i, uk in enumerate(u_keys):
            s_c = (i - (k_n - 1) / 2.0) * step_m + stagger
            s_c = max(-half_f + 16.0, min(half_f - 16.0, s_c))
            ux = anc_x + s_c * ca + f_off * sa
            uz = anc_z - s_c * sa + f_off * ca
            res.append({"key": uk, "x": ux, "z": uz, "b": anc_b, "general": False})
        return res

    placed: List[Dict[str, Any]] = []
    # Front & staggered 2nd melee row
    m1 = melee[:min(6, (len(melee) + 1) // 2)] if len(melee) > 6 else melee
    m2 = melee[len(m1):]
    placed.extend(_place_row(m1, 0.0, 42.0))
    cur_f = 0.0
    if m2:
        cur_f -= 34.0
        placed.extend(_place_row(m2, cur_f, 42.0, stagger=21.0))
    # Lord tucked behind melee center
    lord_f = -18.0 if not m2 else -17.0
    placed.insert(0, {"key": lord_k, "x": anc_x + lord_f * sa, "z": anc_z + lord_f * ca, "b": anc_b, "general": True})
    # Shooters immediately behind infantry line (tighter on reverse slope so they stay on reverse slope!)
    if ranged:
        sh_gap = 26.0 if plan_name.startswith("REVERSE_SLOPE_") else 34.0
        r1 = ranged[:min(5, (len(ranged) + 1) // 2)] if len(ranged) > 5 else ranged
        r2 = ranged[len(r1):]
        cur_f -= sh_gap
        placed.extend(_place_row(r1, cur_f, 38.0))
        if r2:
            cur_f -= 32.0
            placed.extend(_place_row(r2, cur_f, 38.0))
    return placed


def generate_s1_scenes(
    n_scenes: int,
    *,
    split: str = "train",
    per_side: int = 12,
    seed: int = 20261130,
) -> List[Dict[str, Any]]:
    """Generate `n_scenes` disjoint S1 scenes for `split` ('train' or 'exam')."""
    P = load_params()
    rng = random.Random(seed)
    archs = ARCHETYPES_TRAIN if split == "train" else ARCHETYPES_HELD
    held = split != "train"

    if split == "train":
        # Train maps: ksl_plains_01 + synthetic families ridge / none / shift
        train_maps = ["ksl_plains_01"] * 4
        for k in range(12):
            train_maps.append(SG.name("train", k, "ridge"))
            train_maps.append(SG.name("train", k, "shift"))
            if k % 3 == 0:
                train_maps.append(SG.name("train", k, "none"))
    else:
        # Held-out exam maps: kho_wastes_01, ksl_river_01 + synthetic family low
        train_maps = ["kho_wastes_01"] * 4 + ["ksl_river_01"] * 4 + [SG.name("held", k, "low") for k in range(8)]

    synth_to_reg = [m for m in set(train_maps) if SG.is_synth(m)]
    if synth_to_reg:
        SG.register(synth_to_reg)

    scenes: List[Dict[str, Any]] = []
    for i in range(int(n_scenes)):
        arch = archs[i % len(archs)]
        mp = train_maps[i % len(train_maps)]
        own_k, en_k = build_roster_for_archetype(arch, per_side, rng, held=held)
        oz, ez = map_zones(mp, rng)
        G = SG.ground(mp)
        n_find = min(max(len(own_k) - 1, 1), 10)
        fd = CR.find(G, oz, n_find)
        legal = legal_s1_plans(fd, G, oz)
        feats = extract_s1_features(own_k, en_k, fd, G, oz, P.units, task=arch["task"])
        en_script = rng.choice(["ai_like", "human", "hold_shoot"])
        scenes.append({
            "scene_id": i,
            "seed": seed + i * 31,
            "split": split,
            "per_side": per_side,
            "map": mp,
            "archetype": arch["name"],
            "own_fac": UNIT_POOLS[arch["own"]]["faction"],
            "en_fac": UNIT_POOLS[arch["en"]]["faction"],
            "own_keys": own_k,
            "en_keys": en_k,
            "task": arch["task"],
            "enemy_script": en_script,
            "own_zone": oz,
            "enemy_zone": ez,
            "fd": fd,
            "legal": legal,
            "features": feats,
        })
    return scenes


# ------------------------------------------------------------------ Auto-Budget (Astra #2)

def compute_s1_budget(
    r12: float,
    r20: float,
    *,
    max_minutes: float = 30.0,
    calib_min: float = 2.0,
    train_min: float = 1.0,
    avg_plans: float = 5.5,
    avg_battle_s: float = 300.0,
    n_noise_pairs: int = 16,
    n_transfer_scenes: int = 6,
    n_exam_pairs: int = 24,
    n_exam_allplans: int = 8,
) -> Dict[str, Any]:
    """Compute exact S1 scene counts from measured `r12`, `r20` guaranteeing total wall time <= `max_minutes`.
    Subtracts calibration, training, transfer check (Astra #5), noise calibration, and 20x20 exam FIRST."""
    r12 = max(float(r12), 1.0)
    r20 = max(float(r20), 1.0)
    transfer_min = (n_transfer_scenes * avg_plans * avg_battle_s) * (1.0 / r12 + 1.0 / r20) / 60.0
    noise_min = (n_noise_pairs * 2 * avg_battle_s) / r12 / 60.0
    exam_pairs_min = (n_exam_pairs * 2 * avg_battle_s) / r20 / 60.0
    exam_allplans_min = (n_exam_allplans * (avg_plans - 1.0) * avg_battle_s) / r20 / 60.0
    exam_min = exam_pairs_min + exam_allplans_min

    fixed_min = calib_min + train_min + transfer_min + noise_min + exam_min
    rem_min = max(0.0, max_minutes - fixed_min)
    cost_per_scene_min = (avg_plans * avg_battle_s) / r12 / 60.0
    n_train_scenes = int(math.floor(rem_min / max(cost_per_scene_min, 1e-6)))
    # Cap at 96 scenes (Opus protocol ceiling)
    n_train_scenes = min(96, max(0, n_train_scenes))
    rollout_min = n_train_scenes * cost_per_scene_min
    total_min = fixed_min + rollout_min

    return {
        "r12": round(r12, 2),
        "r20": round(r20, 2),
        "max_minutes": max_minutes,
        "n_train_scenes": n_train_scenes,
        "n_transfer_scenes": n_transfer_scenes,
        "n_noise_pairs": n_noise_pairs,
        "n_exam_pairs": n_exam_pairs,
        "n_exam_allplans": n_exam_allplans,
        "calib_min": round(calib_min, 2),
        "transfer_min": round(transfer_min, 2),
        "noise_min": round(noise_min, 2),
        "rollout_min": round(rollout_min, 2),
        "train_min": round(train_min, 2),
        "exam_min": round(exam_min, 2),
        "total_est_min": round(total_min, 2),
        "fits_budget": total_min <= max_minutes + 1e-6,
    }


# ------------------------------------------------------------------ Batched Scene Evaluation

@torch.no_grad()
def evaluate_scene_plans(
    scenes: Sequence[Dict[str, Any]],
    plan_indices_per_scene: Sequence[Sequence[int]],
    tac_player: Any,
    *,
    P: Any = None,
    device: str = "cpu",
    batch_size: int = 128,
    limit_s: int = LIMIT_S,
    compile: Any = None,
    seed_offset: int = 0,
) -> List[Dict[int, float]]:
    """Run all requested `(scene, plan_idx)` rollouts in batched GPU waves with common random numbers per scene."""
    P = P or load_params()
    jobs: List[Tuple[int, int]] = []
    for si, p_list in enumerate(plan_indices_per_scene):
        for pi in p_list:
            jobs.append((si, int(pi)))
    if not jobs:
        return [{} for _ in scenes]

    # Group by per_side so tensor shapes match cleanly within each batch
    results: List[Dict[int, float]] = [{} for _ in scenes]
    by_size: Dict[int, List[Tuple[int, int]]] = {}
    for si, pi in jobs:
        by_size.setdefault(int(scenes[si]["per_side"]), []).append((si, pi))

    for per_side, size_jobs in by_size.items():
        for start in range(0, len(size_jobs), batch_size):
            chunk = size_jobs[start:start + batch_size]
            armies = []
            maps = []
            atts = []
            en_names = []
            init_ptrs = []
            bids = []
            for si, pi in chunk:
                sc = scenes[si]
                pname = ACTIONS[pi]
                cands = sc["fd"].get("cands") or []
                if pname.startswith("HOLD_CREST_") or pname.startswith("REVERSE_SLOPE_"):
                    rk = int(pname.rsplit("_", 1)[1]) - 1
                    tok = cands[rk] if rk < len(cands) else sc["fd"]["centre"]
                else:
                    tok = sc["fd"]["centre"]
                own_u = _deploy_plan_units(sc["own_keys"], P.units, sc["own_zone"], tok, pname)
                en_u = _deploy_plan_units(sc["en_keys"], P.units, sc["enemy_zone"], {"x": sc["enemy_zone"]["x"], "z": sc["enemy_zone"]["z"], "b": sc["enemy_zone"]["b"]}, "HOLD_CREST_1")
                armies.append({
                    "attacker": 1 if sc["task"] == "destroy" else 2,
                    "sides": {
                        1: {"faction": sc["own_fac"], "units": own_u, "ai": False, "skirmish": False},
                        2: {"faction": sc["en_fac"], "units": en_u, "ai": True, "skirmish": True},
                    },
                })
                maps.append(sc["map"])
                atts.append(1 if sc["task"] == "destroy" else 0)
                en_names.append(sc["enemy_script"])
                init_ptrs.append("LR" if pname == "CLOSE_TO_MIDRANGE" else ("LS" if pname == "ASSAULT" else "KEEP"))
                bids.append(int(sc["seed"]) + int(seed_offset))

            st = scenario.build(armies, P, device=device, per_side=per_side)
            st.u[S.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(len(chunk), st.N).clone()
            for m in dict.fromkeys(maps):
                if m and m != "flat":
                    sel = [x == m for x in maps]
                    terrain.set_map(st, DU.map_id(m), battles=sel)
            from net.unit import ckpt as UT
            card = UT.cards(st, device).float()
            ctrl = BR.StackController(st, card, P, tac_player, att=atts, map_names=maps, visible=True)
            enemy_fn = BR.make_enemy_fn(en_names)

            def _opening_cb(st_cur, c_cur, raw_cur, sec_cur):
                if sec_cur == 0:
                    for b_i, ptr in enumerate(init_ptrs):
                        if ptr in ("LR", "LS"):
                            f = c_cur.level.facts(c_cur.wrap, raw_cur, c_cur.setup.card, b_i, sec_cur)
                            if f is not None and not f["melee"]:
                                f4 = O4.enrich_facts_o4(c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b_i, f)
                                c_cur.level.apply(c_cur.wrap, raw_cur, b_i, ptr, f4, c_cur.units, sec_cur)
                                c_cur.moved_t[b_i] = True

            BR.rollout_seconds(st, ctrl, enemy_fn, limit_s, compile=compile, op_cb=_opening_cb, early_stop_ratio=EARLY_STOP_RATIO)
            sc_vec = BR.trade_score(st).detach().cpu().tolist()
            for (si, pi), val in zip(chunk, sc_vec):
                results[si][pi] = float(val)
    return results


# ------------------------------------------------------------------ Astra #5 Transfer Check (12x12 vs 20x20)

def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) < 2:
        return 1.0
    ra = np.argsort(np.argsort(np.asarray(a, dtype=np.float64))).astype(np.float64)
    rb = np.argsort(np.argsort(np.asarray(b, dtype=np.float64))).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


def run_transfer_check(
    n_scenes: int,
    tac_player: Any,
    *,
    P: Any = None,
    device: str = "cpu",
    sigma: float = 0.04,
    compile: Any = None,
) -> Dict[str, Any]:
    """Astra #5 paired 12x12 vs 20x20 plan-ranking transfer check on IDENTICAL maps, zones, and proportions."""
    t0 = time.perf_counter()
    sc12 = generate_s1_scenes(n_scenes, split="train", per_side=12, seed=710000)
    sc20 = generate_s1_scenes(n_scenes, split="train", per_side=20, seed=710000)
    # Match exact maps, zones, legal masks, enemy scripts
    for a, b in zip(sc12, sc20):
        b["map"] = a["map"]
        b["own_zone"] = a["own_zone"]
        b["enemy_zone"] = a["enemy_zone"]
        b["enemy_script"] = a["enemy_script"]
        b["legal"] = list(a["legal"])
        b["fd"] = a["fd"]

    p_lists = [[k for k, ok in enumerate(s["legal"]) if ok] for s in sc12]
    res12 = evaluate_scene_plans(sc12, p_lists, tac_player, P=P, device=device, batch_size=128, compile=compile)
    res20 = evaluate_scene_plans(sc20, p_lists, tac_player, P=P, device=device, batch_size=160, compile=compile)

    rhos, top1_eq, within_sig = [], [], []
    for r12_s, r20_s in zip(res12, res20):
        ks = sorted(r12_s.keys())
        if len(ks) < 2:
            continue
        v12 = [r12_s[k] for k in ks]
        v20 = [r20_s[k] for k in ks]
        rhos.append(_spearman(v12, v20))
        b12 = ks[int(np.argmax(v12))]
        b20 = ks[int(np.argmax(v20))]
        top1_eq.append(1.0 if b12 == b20 else 0.0)
        within_sig.append(1.0 if (max(v20) - r20_s[b12]) <= sigma else 0.0)

    return {
        "n_scenes": len(rhos),
        "mean_spearman": round(float(np.mean(rhos)) if rhos else 0.0, 4),
        "top1_agreement": round(float(np.mean(top1_eq)) if top1_eq else 0.0, 4),
        "within_sigma_agreement": round(float(np.mean(within_sig)) if within_sig else 0.0, 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ------------------------------------------------------------------ Training & Held-Out Exam

def train_s1_from_dataset(
    X: np.ndarray,
    legal: np.ndarray,
    scores: np.ndarray,
    sigma: float,
    *,
    s03_anchor: Optional[np.ndarray] = None,
    b1_mask: Optional[np.ndarray] = None,
    b1_mu: Optional[np.ndarray] = None,
    epochs: int = 60,
    lr: float = 1e-3,
    kl_weight: float = 0.1,
    margin: float = 0.05,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[StratBranchNet, Dict[str, Any]]:
    """Train S1 StratBranchNet with soft CE + pairwise margin (>2*sigma) + 0.1 KL anchor + reflection aug.
    Aborts cleanly BEFORE training if 1 plan wins > 80% of scenes!"""
    N_sc = X.shape[0]
    winners = []
    for i in range(N_sc):
        leg_idx = np.nonzero(legal[i])[0]
        if leg_idx.size > 0:
            winners.append(int(leg_idx[np.argmax(scores[i, leg_idx])]))
    counts = {ACTIONS[k]: int(sum(1 for w in winners if w == k)) for k in range(N_ACTIONS)}
    top_share = max(counts.values()) / max(len(winners), 1)
    if top_share > 0.80:
        return StratBranchNet().to(device), {
            "aborted": True,
            "reason": f"single_plan_dominance:{top_share:.3f}>0.80",
            "winner_counts": counts,
        }

    # Build soft targets q = softmax((s - s_max)/sigma) + reflection augmentation
    X_aug, L_aug, S_aug, Q_aug, A_aug = [], [], [], [], []
    sig = max(float(sigma), 0.01)
    for i in range(N_sc):
        leg = legal[i].astype(bool)
        sc = scores[i].astype(np.float64)
        sc_leg = np.where(leg, sc, -1e9)
        smax = float(np.max(sc_leg))
        ex = np.where(leg, np.exp(np.clip((sc - smax) / sig, -40.0, 0.0)), 0.0)
        q = (ex / max(ex.sum(), 1e-12)).astype(np.float32)
        anc = s03_anchor[i] if s03_anchor is not None else (leg.astype(np.float32) / max(leg.sum(), 1.0))

        X_aug.append(X[i]); L_aug.append(leg); S_aug.append(scores[i]); Q_aug.append(q); A_aug.append(anc)
        ref = reflect_s1_sample(X[i], leg, scores=scores[i], q=q, s03_probs=anc)
        X_aug.append(ref["x"]); L_aug.append(ref["legal"]); S_aug.append(ref["scores"])
        Q_aug.append(ref["q"]); A_aug.append(ref["s03_probs"])

    Xt = torch.tensor(np.asarray(X_aug, dtype=np.float32), device=device)
    Lt = torch.tensor(np.asarray(L_aug, dtype=bool), device=device)
    St = torch.tensor(np.asarray(S_aug, dtype=np.float32), device=device)
    Qt = torch.tensor(np.asarray(Q_aug, dtype=np.float32), device=device)
    At = torch.tensor(np.asarray(A_aug, dtype=np.float32), device=device)

    torch.manual_seed(seed)
    net = StratBranchNet(in_dim=X.shape[1], n_actions=N_ACTIONS).to(device)
    if b1_mask is not None and b1_mu is not None:
        net.b1.set_mask(b1_mask, b1_mu)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(int(epochs)):
        logits = net(Xt, Lt)
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        # 1. Soft CE to q
        ce = -(Qt * torch.where(Lt, log_p, torch.zeros_like(log_p))).sum(-1).mean()
        # 2. Pairwise ranking margin for s_i - s_j > 2*sigma
        diff_s = St[:, :, None] - St[:, None, :]
        pair_m = (diff_s > 2.0 * sig) & Lt[:, :, None] & Lt[:, None, :]
        diff_l = logits[:, :, None] - logits[:, None, :]
        pair_loss = F.relu(margin - diff_l)
        rank_l = (pair_loss * pair_m.float()).sum() / pair_m.float().sum().clamp(min=1.0)
        # 3. 0.1 * KL(pi || pi_S0_3)
        kl = (p * torch.where(Lt, log_p - torch.log(At.clamp(min=1e-7)), torch.zeros_like(log_p))).sum(-1).mean()
        loss = ce + rank_l + kl_weight * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    with torch.no_grad():
        pred = net(Xt[:N_sc * 2:2], Lt[:N_sc * 2:2]).argmax(-1).cpu().numpy()
        within_sig = []
        for i in range(N_sc):
            leg_idx = np.nonzero(legal[i])[0]
            best_s = float(np.max(scores[i, leg_idx]))
            within_sig.append(1.0 if (best_s - float(scores[i, pred[i]])) <= sig else 0.0)

    return net.eval(), {
        "aborted": False,
        "n_scenes": N_sc,
        "sigma": round(sig, 4),
        "winner_counts": counts,
        "top_plan_share": round(top_share, 4),
        "train_within_sigma": round(float(np.mean(within_sig)), 4),
        "final_loss": round(last_loss, 5),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_s1_exam(
    net: StratBranchNet,
    tac_player: Any,
    *,
    n_pairs: int = 24,
    n_allplans: int = 8,
    sigma: float = 0.04,
    P: Any = None,
    device: str = "cpu",
    compile: Any = None,
) -> Dict[str, Any]:
    """20x20 held-out exam on kho_wastes_01, ksl_river_01, low + 4 held-out archetypes."""
    t0 = time.perf_counter()
    P = P or load_params()
    scenes = generate_s1_scenes(n_pairs, split="exam", per_side=20, seed=810000)

    net_picks, def_picks, plan_lists = [], [], []
    with torch.no_grad():
        for i, sc in enumerate(scenes):
            xt = torch.tensor(sc["features"][None], dtype=torch.float32, device=device)
            lt = torch.tensor([sc["legal"]], dtype=torch.bool, device=device)
            pk = int(net(xt, lt)[0].argmax().item())
            # Default plan: BattlePlan heuristic (CLOSE_TO_MIDRANGE if outranged+ranged, ASSAULT if destroy, else HOLD_CREST_1/CLOSE)
            bp = BP.assess_battle_plan(
                [{"n": f"o_{j}", "key": k} for j, k in enumerate(sc["own_keys"])],
                [{"n": f"e_{j}", "key": k} for j, k in enumerate(sc["en_keys"])],
                P.units, task=sc["task"],
            )
            if bp.doctrine == "CLOSE_TO_MIDRANGE":
                df = 6
            elif bp.doctrine == "ASSAULT":
                df = 7
            else:
                df = 0 if sc["legal"][0] else 6
            net_picks.append(pk)
            def_picks.append(df)
            if i < n_allplans:
                plan_lists.append([k for k, ok in enumerate(sc["legal"]) if ok])
            else:
                plan_lists.append(sorted({pk, df}))

    res = evaluate_scene_plans(scenes, plan_lists, tac_player, P=P, device=device, batch_size=160, compile=compile)
    diffs = [res[i][net_picks[i]] - res[i][def_picks[i]] for i in range(n_pairs)]
    mean_d = float(np.mean(diffs))
    se_d = float(np.std(diffs, ddof=1) / math.sqrt(max(len(diffs), 1))) if len(diffs) > 1 else 0.0
    ci_lo = mean_d - 1.96 * se_d

    oracle_within = []
    for i in range(min(n_allplans, n_pairs)):
        best_s = max(res[i].values())
        oracle_within.append(1.0 if (best_s - res[i][net_picks[i]]) <= sigma else 0.0)

    return {
        "n_pairs": n_pairs,
        "n_allplans": min(n_allplans, n_pairs),
        "mean_diff": round(mean_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "passed_pair_gate": (mean_d >= 0.0) and (ci_lo > -0.02),
        "heldout_within_sigma": round(float(np.mean(oracle_within)) if oracle_within else 0.0, 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="S1 Strategist 8-plan branching trainer & exam")
    ap.add_argument("cmd", choices=("budget", "transfer", "train", "exam"))
    ap.add_argument("--r12", type=float, default=90.0)
    ap.add_argument("--r20", type=float, default=40.0)
    ap.add_argument("--out", default="tmp/step2/s1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.cmd == "budget":
        print(json.dumps(compute_s1_budget(args.r12, args.r20), indent=2))
        return

    P = load_params()
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if tac_ckpt.is_file():
        tac_net, _, _ = TC.restore(str(tac_ckpt), args.device)
        tac_player = PN.NetPlayer(tac_net.eval(), greedy=True)
    else:
        tac_player = PN.PLAYERS["TEACH"]()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "transfer":
        rep = run_transfer_check(6, tac_player, P=P, device=args.device, compile=None)
        (out_dir / "transfer.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "train":
        bud = compute_s1_budget(args.r12, args.r20)
        scenes = generate_s1_scenes(bud["n_train_scenes"], split="train", per_side=12)
        # 1. Noise calibration sigma on 16 scenes
        n_noise = min(bud["n_noise_pairs"], len(scenes))
        noise_lists = [[0 if scenes[i]["legal"][0] else 6] for i in range(n_noise)]
        na = evaluate_scene_plans(scenes[:n_noise], noise_lists, tac_player, P=P, device=args.device, compile=None, seed_offset=0)
        nb = evaluate_scene_plans(scenes[:n_noise], noise_lists, tac_player, P=P, device=args.device, compile=None, seed_offset=100000)
        ndiffs = [na[i][noise_lists[i][0]] - nb[i][noise_lists[i][0]] for i in range(n_noise)]
        sigma = max(float(np.std(ndiffs, ddof=1) / math.sqrt(2.0)) if len(ndiffs) > 1 else 0.04, 0.01)
        # 2. Evaluate all legal plans per train scene
        p_lists = [[k for k, ok in enumerate(s["legal"]) if ok] for s in scenes]
        res = evaluate_scene_plans(scenes, p_lists, tac_player, P=P, device=args.device, compile=None)
        X = np.stack([s["features"] for s in scenes], axis=0)
        L = np.asarray([s["legal"] for s in scenes], dtype=bool)
        S_mat = np.full((len(scenes), N_ACTIONS), -1e9, dtype=np.float32)
        for i, r in enumerate(res):
            for k, v in r.items():
                S_mat[i, k] = v
        net, info = train_s1_from_dataset(X, L, S_mat, sigma, device=args.device)
        if not info.get("aborted"):
            save_s1_branch(out_dir / "s1_branch.pt", net, extra={"budget": bud, "train": info})
        (out_dir / "train_report.json").write_text(json.dumps({"budget": bud, "train": info}, indent=2), encoding="utf-8")
        print(json.dumps({"budget": bud, "train": info}, indent=2))
    elif args.cmd == "exam":
        net, ck = restore_s1_branch(args.ckpt or (out_dir / "s1_branch.pt"), device=args.device)
        rep = run_s1_exam(net, tac_player, P=P, device=args.device, compile=None)
        (out_dir / "exam_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
