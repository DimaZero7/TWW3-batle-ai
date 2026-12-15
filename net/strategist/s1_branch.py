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

from net.common import anchor as ANC
from net.common import battle_plan as BP
from net.common import branch_rollout as BR
from net.common import formation as FM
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
ACTIONS = BP.S2_PLANS
N_ACTIONS = len(ACTIONS)  # 8
REVERSE_BACK_M = BP.REVERSE_SLOPE_BACK_M  # 22.0 m (relaxed so REVERSE_SLOPE_1 unlocks on hilly maps)
LIMIT_S = 360
EARLY_STOP_RATIO = 3.0

# 16 composition archetypes (12 train / 4 held-out exam):
# Each defines proportional composition (inf_share, rng_share, art_n_20, fast_n_20, own_range_tier, en_range_tier,
# enemy_art_n_20, enemy_fast_n_20, task)
ARCHETYPES_TRAIN: List[Dict[str, Any]] = [
    {"name": "tr_balanced_hold",      "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 0, "own_fast": 0, "en_rng": 0.30, "en_art": 2, "en_fast": 2, "task": "hold"},
    {"name": "tr_gunline_vs_rush",    "own": "emp", "en": "skv", "own_rng": 0.47, "own_art": 2, "own_fast": 0, "en_rng": 0.15, "en_art": 0, "en_fast": 4, "task": "hold"},
    {"name": "tr_outranged_vs_art",   "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 0, "own_fast": 2, "en_rng": 0.35, "en_art": 3, "en_fast": 1, "task": "hold"},
    {"name": "tr_midrange_vs_skv",    "own": "emp", "en": "skv", "own_rng": 0.42, "own_art": 0, "own_fast": 2, "en_rng": 0.35, "en_art": 0, "en_fast": 2, "task": "hold", "rng_mode": "arch"},
    {"name": "tr_art_duel",           "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 3, "own_fast": 2, "en_rng": 0.30, "en_art": 2, "en_fast": 2, "task": "hold", "rng_mode": "arch"},
    {"name": "tr_heavy_inf_attack",   "own": "emp", "en": "skv", "own_rng": 0.32, "own_art": 0, "own_fast": 3, "en_rng": 0.30, "en_art": 0, "en_fast": 1, "task": "destroy"},
    {"name": "tr_cav_wing_hold",      "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 1, "own_fast": 4, "en_rng": 0.25, "en_art": 0, "en_fast": 3, "task": "hold"},
    {"name": "tr_def_vs_horde",       "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 0, "own_fast": 3, "en_rng": 0.10, "en_art": 0, "en_fast": 3, "task": "hold", "rng_mode": "arch"},
    {"name": "tr_xbow_hill_def",      "own": "emp", "en": "emp", "own_rng": 0.47, "own_art": 1, "own_fast": 1, "en_rng": 0.30, "en_art": 0, "en_fast": 2, "task": "hold", "rng_mode": "arch"},
    {"name": "tr_outranged_emp_art",  "own": "emp", "en": "emp", "own_rng": 0.37, "own_art": 0, "own_fast": 2, "en_rng": 0.35, "en_art": 3, "en_fast": 2, "task": "hold"},
    {"name": "tr_skv_horde_attack",   "own": "emp", "en": "skv", "own_rng": 0.42, "own_art": 1, "own_fast": 1, "en_rng": 0.20, "en_art": 0, "en_fast": 3, "task": "destroy"},
    {"name": "tr_skirmish_counter",   "own": "emp", "en": "skv", "own_rng": 0.52, "own_art": 0, "own_fast": 2, "en_rng": 0.40, "en_art": 2, "en_fast": 2, "task": "hold"},
]

ARCHETYPES_HELD: List[Dict[str, Any]] = [
    {"name": "ho_showcase_mix",       "own": "emp", "en": "skv", "own_rng": 0.42, "own_art": 0, "own_fast": 0, "en_rng": 0.32, "en_art": 2, "en_fast": 3, "task": "hold"},
    {"name": "ho_heavy_art_siege",    "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 1, "own_fast": 3, "en_rng": 0.40, "en_art": 3, "en_fast": 2, "task": "hold"},
    {"name": "ho_assault_longrifle",  "own": "emp", "en": "emp", "own_rng": 0.37, "own_art": 2, "own_fast": 2, "en_rng": 0.40, "en_art": 0, "en_fast": 2, "task": "destroy"},
    {"name": "ho_rush_vs_monsters",   "own": "emp", "en": "skv", "own_rng": 0.37, "own_art": 0, "own_fast": 2, "en_rng": 0.15, "en_art": 0, "en_fast": 4, "task": "hold"},
]

UNIT_POOLS = {
    "emp": {
        "lord": "wh_main_emp_cha_general_0",
        "inf": ["wh_main_emp_inf_halberdiers", "wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_greatswords"],
        "rng": ["wh_main_emp_inf_handgunners", "wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_huntsmen_0"],
        "rng_arch": ["wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_huntsmen_0"],
        "rng_held": ["wh3_dlc25_emp_inf_nuln_ironsides", "wh3_dlc25_emp_inf_hochland_long_rifles", "wh_main_emp_inf_crossbowmen"],
        "art": ["wh_main_emp_art_mortar", "wh_main_emp_art_great_cannon"],
        "fast": ["wh_main_emp_cav_empire_knights", "wh_main_emp_cav_reiksguard"],
        "fast_held": ["wh_main_emp_cav_demigryph_knights_0", "wh3_dlc25_emp_cav_knights_of_the_black_rose"],
        "faction": "wh_main_emp_empire",
    },
    "skv": {
        "lord": "wh2_main_skv_cha_warlord_0",
        "inf": ["wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1", "wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_1"],
        "rng": ["wh2_main_skv_inf_skavenslave_slingers_0", "wh2_main_skv_inf_gutter_runner_slingers_0", "wh2_dlc12_skv_inf_ratling_gun_0"],
        "rng_held": ["wh2_dlc12_skv_inf_ratling_gun_0", "wh2_main_skv_inf_gutter_runner_slingers_1", "wh2_main_skv_inf_skavenslave_slingers_0"],
        "art": ["wh2_main_skv_art_warp_lightning_cannon", "wh2_main_skv_art_plagueclaw_catapult", "wh2_dlc12_skv_inf_warplock_jezzails_0"],
        "fast": ["wh2_dlc16_skv_mon_wolf_rats_0", "wh2_main_skv_mon_rat_ogres"],
        "fast_held": ["wh2_dlc16_skv_mon_brood_horror_0", "wh2_dlc16_skv_mon_wolf_rats_1"],
        "faction": "wh2_main_skv_skaven",
    },
}


def build_roster_for_archetype(
    arch: Dict[str, Any],
    per_side: int,
    rng: random.Random,
    held: bool = False,
    *,
    scene_seed: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """Build (own_keys, enemy_keys) of length `per_side` (lord first) preserving exact class proportions
    and identical unit-variant selection across 12x12 and 20x20 (independent of `per_side` RNG consumption!)."""
    if scene_seed is None:
        scene_seed = rng.randint(0, 2**31 - 1)

    def _one(fac: str, rng_share: float, art_20: int, fast_20: int, side_salt: int, rng_mode: str = "") -> List[str]:
        srng = random.Random(int(scene_seed) * 17 + side_salt)
        pool = UNIT_POOLS[fac]
        n_non_lord = max(per_side - 1, 1)
        scale = n_non_lord / 19.0
        n_art = min(int(round(art_20 * scale)), max(n_non_lord // 4, 0))
        n_fast = min(int(round(fast_20 * scale)), max(n_non_lord // 3, 0))
        n_rng = min(int(round(rng_share * n_non_lord)), max(n_non_lord - n_art - n_fast - 2, 0))
        n_inf = max(n_non_lord - n_art - n_fast - n_rng, 0)
        if held:
            rk = pool["rng_held"]
        elif rng_mode == "arch" and "rng_arch" in pool:
            rk = pool["rng_arch"]
        else:
            rk = pool["rng"]
        fk = pool["fast_held"] if held else pool["fast"]
        # Draw fixed per-category offsets ONCE so 12x12 and 20x20 pick identical proportional archetypes
        inf_off = srng.randint(0, len(pool["inf"]) - 1)
        rng_off = srng.randint(0, len(rk) - 1)
        art_off = srng.randint(0, len(pool["art"]) - 1)
        fast_off = srng.randint(0, len(fk) - 1)
        keys = [pool["lord"]]
        for i in range(n_inf):
            keys.append(pool["inf"][(i + inf_off) % len(pool["inf"])])
        for i in range(n_rng):
            keys.append(rk[(i + rng_off) % len(rk)])
        for i in range(n_art):
            keys.append(pool["art"][(i + art_off) % len(pool["art"])])
        for i in range(n_fast):
            keys.append(fk[(i + fast_off) % len(fk)])
        return keys[:per_side]

    return (
        _one(arch["own"], arch["own_rng"], arch["own_art"], arch["own_fast"], 1, rng_mode=str(arch.get("rng_mode", ""))),
        _one(arch["en"], arch["en_rng"], arch["en_art"], arch["en_fast"], 2),
    )


_MAP_BLOCKED_CACHE: Dict[str, float] = {}
_MAP_FOREST_CACHE: Dict[str, float] = {}
SIM_MAPS_ROOT = Path(__file__).resolve().parents[2] / "sim" / "maps"
HELD_OUT_EXAM_MAPS = ("kho_wastes_01", "ksl_river_01", "brt_hills_01", "emp_grasslands_01")


def discover_captured_maps(
    max_train_blocked: float = 0.30,
    max_no_trees_forest: float = 0.15,
) -> Dict[str, List[str]]:
    """Dynamically discover all valid captured maps in `sim/maps/` (heights.npz + passable.npz + meta.json).
    Anchored to repo-root `SIM_MAPS_ROOT` (never cwd-relative!).
    Returns disjoint `{"train": [...], "exam": [...], "flooded": [...], "with_trees": [...], "skipped_forest": [...]}`:
      - Maps lacking `trees.npz` with `ground_share.forest > max_no_trees_forest` (0.15) are skipped so
        heavily forested maps without trunk collision data never skew training or exams.
      - `HELD_OUT_EXAM_MAPS` stay strictly in `exam`.
      - Flooded/swamp maps (`blocked_share > max_train_blocked`, e.g. `ksl_river_01`) are excluded from `train`.
      - All other normal captured maps are deterministically split so ~75% feed `train` and held-out maps stay disjoint."""
    root = SIM_MAPS_ROOT
    train_maps: List[str] = []
    exam_maps: List[str] = []
    flooded_maps: List[str] = []
    trees_maps: List[str] = []
    skipped_forest: List[str] = []
    if not root.is_dir():
        return {
            "train": ["ksl_plains_01"],
            "exam": list(HELD_OUT_EXAM_MAPS),
            "flooded": [],
            "with_trees": [],
            "skipped_forest": [],
        }
    extra_normal: List[str] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if not ((sub / "heights.npz").is_file() and (sub / "passable.npz").is_file() and (sub / "meta.json").is_file()):
            continue
        nm = sub.name
        has_trees = (sub / "trees.npz").is_file()
        if has_trees:
            trees_maps.append(nm)
        if nm not in _MAP_FOREST_CACHE:
            try:
                meta_j = json.loads((sub / "meta.json").read_text(encoding="utf-8"))
                _MAP_FOREST_CACHE[nm] = float((meta_j.get("ground_share") or {}).get("forest", 0.0))
            except Exception:
                _MAP_FOREST_CACHE[nm] = 0.0
        fsh = _MAP_FOREST_CACHE[nm]
        if (not has_trees) and fsh > max_no_trees_forest:
            skipped_forest.append(nm)
            continue
        if nm not in _MAP_BLOCKED_CACHE:
            try:
                blk = np.load(sub / "passable.npz")["blocked"]
                _MAP_BLOCKED_CACHE[nm] = float((blk > 0).mean())
            except Exception:
                _MAP_BLOCKED_CACHE[nm] = 1.0
        bsh = _MAP_BLOCKED_CACHE[nm]
        if nm in HELD_OUT_EXAM_MAPS:
            exam_maps.append(nm)
            if bsh > max_train_blocked:
                flooded_maps.append(nm)
        elif bsh > max_train_blocked:
            flooded_maps.append(nm)
        elif nm == "ksl_plains_01":
            train_maps.append(nm)
        else:
            extra_normal.append(nm)
    for idx_m, nm in enumerate(extra_normal):
        if len(exam_maps) < 3 and len(extra_normal) >= 4 and (idx_m % 4 == 3):
            exam_maps.append(nm)
        else:
            train_maps.append(nm)
    if not train_maps:
        train_maps = ["ksl_plains_01"]
    if not exam_maps:
        exam_maps = [m for m in HELD_OUT_EXAM_MAPS if m not in skipped_forest] or list(HELD_OUT_EXAM_MAPS)
    return {
        "train": train_maps,
        "exam": exam_maps,
        "flooded": flooded_maps,
        "with_trees": trees_maps,
        "skipped_forest": skipped_forest,
    }


def map_zones(map_name: str, rng: Optional[random.Random] = None) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return (own_zone, enemy_zone) for any captured map in `sim/maps/` or synthetic map."""
    meta_path = SIM_MAPS_ROOT / str(map_name) / "meta.json"
    if (not SG.is_synth(map_name)) and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        zs = meta.get("game_deployment_zones")
        if zs and len(zs) >= 2:
            oz = {"x": float(zs[0]["x"]), "z": float(zs[0]["z"]), "b": float(zs[0]["bearing_deg"]),
                  "front": float(zs[0]["width"]), "depth": float(zs[0]["depth"])}
            ez = {"x": float(zs[1]["x"]), "z": float(zs[1]["z"]), "b": float(zs[1]["bearing_deg"]),
                  "front": float(zs[1]["width"]), "depth": float(zs[1]["depth"])}
            return oz, ez
        # Standard WH3 custom-battle deployment zones when meta.json only has capture-scenario zones (e.g. kho_wastes_01)
        oz = {"x": -184.0, "z": 0.0, "b": 90.0, "front": 416.0, "depth": 176.0}
        ez = {"x": 184.0, "z": 0.0, "b": 270.0, "front": 416.0, "depth": 176.0}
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


def _unit_half_extents(u: Dict[str, Any], ref_b_deg: float) -> Tuple[float, float]:
    """Return `(hs, hf)` rotated half-extents of unit `u` along `(s, f)` axes of bearing `ref_b_deg`."""
    is_lord = bool(u.get("general", False))
    w = float(u.get("width") or (4.0 if is_lord else 28.0))
    d = float(u.get("depth_est") or (2.0 if is_lord else 8.0))
    hw, hd = 0.5 * w, 0.5 * d
    db = math.radians(float(u.get("b", ref_b_deg)) - float(ref_b_deg))
    cb, sb = abs(math.cos(db)), abs(math.sin(db))
    return hw * cb + hd * sb, hw * sb + hd * cb


def _verify_final_layout(
    placed: Sequence[Dict[str, Any]],
    G: Dict[str, Any],
    own_zone: Dict[str, float],
    *,
    min_dist_m: float = 8.0,
    edge_margin_m: float = 4.0,
) -> bool:
    """Verify final deployed formation: every unit's full footprint (center + rotated front/depth half-extents)
    fits inside own_zone, unblocked on G, and pairwise distinct."""
    if not placed:
        return False
    half_f = float(own_zone["front"]) / 2.0 - edge_margin_m
    half_d = float(own_zone["depth"]) / 2.0 - edge_margin_m
    zb_deg = float(own_zone["b"])
    zb = math.radians(zb_deg)
    cz, sz = math.cos(zb), math.sin(zb)
    zx, zz = float(own_zone["x"]), float(own_zone["z"])
    coords: List[Tuple[float, float]] = []
    min_d2 = float(min_dist_m) ** 2
    for u in placed:
        ux, uz = float(u["x"]), float(u["z"])
        dx, dz = ux - zx, uz - zz
        s_loc = dx * cz - dz * sz
        f_loc = dx * sz + dz * cz
        hs_u, hf_u = _unit_half_extents(u, zb_deg)
        if abs(s_loc) + hs_u > half_f + 1e-3 or abs(f_loc) + hf_u > half_d + 1e-3:
            return False
        if int(CR._node(G, "blk", ux, uz)) != 0:
            return False
        for px, pz in coords:
            if (ux - px) ** 2 + (uz - pz) ** 2 < min_d2:
                return False
        coords.append((ux, uz))
    return True


def _plan_anchor_info(fd: Dict[str, Any], G: Dict[str, Any], own_zone: Dict[str, float]) -> Dict[str, Any]:
    """Compute geometric flank anchor descriptors on symmetric `own_zone` center (`fd['centre']`)
    so anchor features and OBLIQUE_LEFT/RIGHT are 100% invariant under L<->R reflection regardless of ridge count."""
    ref_tok = fd["centre"]
    half_w = min(float(own_zone["front"]) * 0.35, 115.0)
    return ANC.detect_flank_anchors(
        G,
        (float(ref_tok["x"]), float(ref_tok["z"])),
        float(ref_tok["b"]),
        half_w,
    )


def legal_plans_for_names(
    plan_names: Sequence[str],
    fd: Dict[str, Any],
    G: Dict[str, Any],
    own_zone: Dict[str, float],
    *,
    own_keys: Optional[Sequence[str]] = None,
    en_keys: Optional[Sequence[str]] = None,
    passports: Optional[Dict[str, Any]] = None,
    anchor_info: Optional[Dict[str, Any]] = None,
    task: str = "destroy",
) -> List[bool]:
    """Geometry-only availability mask over any `plan_names` list (S2_PLANS or legacy S1_PLANS; ZERO tactical heuristics!):
    - HOLD_CREST_k: ridge k exists and is geometrically valid.
    - REVERSE_SLOPE_k: HOLD_CREST_k is valid AND the final clamped deployed formation passes `_verify_final_layout`
      (`edge_margin_m=4.0`) AND sits meaningfully behind the ridge crest (`front_proj <= -8.0 m`).
    - CLOSE_TO_MIDRANGE: always geometrically available.
    - ASSAULT: available unless `task == 'hold'` with own ranged fire (`own_ranged_n >= 2`) and NOT outranged by
      the enemy (same rule as `battle_plan.py:248-265`, keeping at least 1 other plan legal).
    - OBLIQUE_LEFT / OBLIQUE_RIGHT (Astra #4 pure geometry mask — NEVER masked by ratio!):
      `len(melee) >= 5` AND final layout passes `_verify_final_layout` with 0 errors."""
    cands = fd.get("cands") or []
    if own_keys is None or passports is None:
        rep_keys = ["wh_main_emp_cha_general_0"] + ["wh_main_emp_inf_halberdiers"] * 7 + ["wh_main_emp_inf_handgunners"] * 4
        rep_pass = passports if passports is not None else {
            "wh_main_emp_inf_handgunners": {"missile": {"range_m": 145.0, "direct": True}},
        }
    else:
        rep_keys = list(own_keys)
        rep_pass = passports

    melee_count = sum(
        1 for k in rep_keys[1:]
        if float(((rep_pass.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) <= 0.0
    )
    if anchor_info is None:
        anchor_info = _plan_anchor_info(fd, G, own_zone)
    ref_tok = fd["centre"]

    legal: List[bool] = []
    for pname in plan_names:
        if pname in ("CLOSE_TO_MIDRANGE", "ASSAULT"):
            legal.append(True)
        elif pname.startswith("HOLD_CREST_"):
            k = int(pname.rsplit("_", 1)[1]) - 1
            legal.append(k < len(cands) and bool(cands[k].get("valid", False)))
        elif pname.startswith("REVERSE_SLOPE_"):
            if str(task) == "destroy":
                legal.append(False)
                continue
            k = int(pname.rsplit("_", 1)[1]) - 1
            if not (k < len(cands) and bool(cands[k].get("valid", False))):
                legal.append(False)
                continue
            tok = cands[k]
            placed_rev = _deploy_plan_units(rep_keys, rep_pass, own_zone, tok, pname, anchor_info=anchor_info, G=G)
            if not _verify_final_layout(placed_rev, G, own_zone, edge_margin_m=4.0):
                legal.append(False)
                continue
            tb_deg = float(tok["b"])
            rad = math.radians(tb_deg)
            sa, ca = math.sin(rad), math.cos(rad)
            non_lord = [u for u in placed_rev if not u.get("general")] or placed_rev
            fwd_projs = [
                (float(u["x"]) - float(tok["x"])) * sa
                + (float(u["z"]) - float(tok["z"])) * ca
                + _unit_half_extents(u, tb_deg)[1]
                for u in non_lord
            ]
            front_proj = max(fwd_projs)
            legal.append(front_proj <= -8.0)
        elif pname in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT"):
            if melee_count < 5:
                legal.append(False)
                continue
            placed_ob = _deploy_plan_units(rep_keys, rep_pass, own_zone, ref_tok, pname, anchor_info=anchor_info, G=G)
            legal.append(_verify_final_layout(placed_ob, G, own_zone, edge_margin_m=4.0))
        elif pname in BP.S3_EXTRA_PLANS:
            ranged_count = len(rep_keys) - 1 - melee_count
            if pname == "WIDE_SKIRMISH_LINE" and ranged_count < 2:
                legal.append(False)
                continue
            if pname in ("DOUBLE_ENVELOPMENT", "DEEP_RESERVE") and melee_count < 5:
                legal.append(False)
                continue
            if pname == "SPLIT_WINGS" and melee_count < 4:
                legal.append(False)
                continue
            placed_s3 = _deploy_plan_units(rep_keys, rep_pass, own_zone, ref_tok, pname, anchor_info=anchor_info, G=G)
            legal.append(_verify_final_layout(placed_s3, G, own_zone, edge_margin_m=4.0))
        else:
            legal.append(False)

    if (
        str(task) == "hold"
        and own_keys is not None
        and en_keys is not None
        and passports is not None
        and "ASSAULT" in plan_names
    ):
        bp_chk = BP.assess_battle_plan(
            [{"key": str(k)} for k in own_keys],
            [{"key": str(k)} for k in en_keys],
            passports,
            task="hold",
        )
        outranged_pre = bp_chk.enemy_long_rng >= max(BP.LONG_RANGE_MIN_M, bp_chk.own_eff_rng + BP.OUTRANGE_DIFF_M)
        if bp_chk.own_ranged_count >= BP.MIN_MIDRANGE_SHOOTERS and not outranged_pre:
            a_idx = list(plan_names).index("ASSAULT")
            if legal[a_idx] and sum(1 for v in legal if v) > 1:
                legal[a_idx] = False
    return legal


def legal_s1_plans(
    fd: Dict[str, Any],
    G: Dict[str, Any],
    own_zone: Dict[str, float],
    *,
    own_keys: Optional[Sequence[str]] = None,
    en_keys: Optional[Sequence[str]] = None,
    passports: Optional[Dict[str, Any]] = None,
    anchor_info: Optional[Dict[str, Any]] = None,
    task: str = "destroy",
) -> List[bool]:
    """Geometry/role availability mask over the 8 S2 plans (`ACTIONS`)."""
    return legal_plans_for_names(
        ACTIONS,
        fd,
        G,
        own_zone,
        own_keys=own_keys,
        en_keys=en_keys,
        passports=passports,
        anchor_info=anchor_info,
        task=task,
    )


# ------------------------------------------------------------------ S2 compact features (56-dim) & reflection

S1_GLOBAL_DIM = 20
S1_RIDGE_DIM = 10
S1_ANCHOR_DIM = 6
S1_LEGACY_FEAT_DIM = S1_GLOBAL_DIM + 3 * S1_RIDGE_DIM  # 50 (S1 backward compat)
S1_FEAT_DIM = S1_LEGACY_FEAT_DIM + S1_ANCHOR_DIM       # 56 clean scalars (S2: +6 anchor.py!)

# Lateral `s` indices inside each ridge block (offset 0 within ridge block) for exact reflection!
S1_BINARY_COLS = (0, 7, 13, 18, 19)  # task, own_art>0, en_art>0, own_fast>0, en_fast>0
S1_COL_NAMES = (
    "task_destroy",
    "own_inf_sh", "own_rng_sh", "own_art_sh", "own_fast_sh",
    "own_eff_rng", "own_max_rng", "own_has_art",
    "en_inf_sh", "en_rng_sh", "en_art_sh", "en_fast_sh",
    "en_max_rng", "en_has_art", "rng_diff",
    "zone_front", "zone_depth", "centre_band",
    "own_has_fast", "en_has_fast",
    *(
        f"r{k + 1}_{nm}"
        for k in range(3)
        for nm in ("s", "f", "band", "band_p25", "rise60", "back20", "forest", "h_vs_cen", "rev_drop", "rev_pass")
    ),
    "anchor_L", "anchor_R", "clearance_L", "clearance_R", "dh_flank_L", "dh_flank_R",
)
assert len(S1_COL_NAMES) == S1_FEAT_DIM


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
    anchor_info: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Extract compact 56-dim S2 feature vector (20 global + 3 x 10 ridge + 6 anchor.py descriptors)."""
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

    anc = anchor_info if anchor_info is not None else _plan_anchor_info(fd, G, own_zone)
    anc_feats = [float(v) for v in anc["features"].tolist()]
    assert len(anc_feats) == S1_ANCHOR_DIM

    vec = np.asarray(glob + ridge_feats + anc_feats, dtype=np.float32)
    assert vec.shape == (S1_FEAT_DIM,)
    return vec


def reflect_s1_sample(
    x: np.ndarray,
    legal: np.ndarray,
    scores: Optional[np.ndarray] = None,
    q: Optional[np.ndarray] = None,
    s03_probs: Optional[np.ndarray] = None,
    *,
    sigma: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact left-right reflection augmentation for S2 (1, 2, AND 3 valid ridges in 100% geometric agreement):
      - Detects all valid ridge blocks among `k in (0, 1, 2)` (sorted ascending by `s`), reverses their order
        (`1 -> [0,1,2]`, `2 -> [1,0,2]`, `3 -> [2,1,0]`), and negates lateral `s` (offset 0) in every block.
      - Swaps `(L <-> R)` in the 6 symmetric anchor features (`[50<->51, 52<->53, 54<->55]`).
      - Swaps `OBLIQUE_LEFT (6) <-> OBLIQUE_RIGHT (7)` (anchored symmetrically on `own_zone` center).
      - When 3 valid ridges exist, new ridge 0 is mirror(old ridge 2) which has no S2_PLANS rollout score,
        so new HC1 (0) and RS1 (2) are cleanly masked out (`legal=False`), while HC2 (1) / RS2 (3) preserve
        mirror(old ridge 1) and `q` / `s03_probs` are renormalized over remaining legal actions."""
    xr = x.copy()
    valid_blocks = [
        k for k in range(3)
        if bool(np.any(np.abs(x[S1_GLOBAL_DIM + k * S1_RIDGE_DIM:S1_GLOBAL_DIM + (k + 1) * S1_RIDGE_DIM]) > 1e-12))
    ]
    for k in range(2):
        if bool(legal[k]) and k not in valid_blocks:
            valid_blocks.append(k)
    valid_blocks.sort()

    perm_k = [0, 1, 2]
    if len(valid_blocks) == 2:
        a, b = valid_blocks
        perm_k[a], perm_k[b] = b, a
    elif len(valid_blocks) == 3:
        perm_k = [2, 1, 0]

    # Reorder ridge blocks & negate lateral `s` (offset 0 of each ridge block)
    for dst_k in range(3):
        src_k = perm_k[dst_k]
        b0_dst = S1_GLOBAL_DIM + dst_k * S1_RIDGE_DIM
        b0_src = S1_GLOBAL_DIM + src_k * S1_RIDGE_DIM
        xr[b0_dst:b0_dst + S1_RIDGE_DIM] = x[b0_src:b0_src + S1_RIDGE_DIM]
        xr[b0_dst] = -xr[b0_dst]

    # Swap L <-> R in anchor block (50..55)
    if xr.shape[-1] >= S1_FEAT_DIM:
        a0 = S1_LEGACY_FEAT_DIM
        xr[a0], xr[a0 + 1] = x[a0 + 1], x[a0]
        xr[a0 + 2], xr[a0 + 3] = x[a0 + 3], x[a0 + 2]
        xr[a0 + 4], xr[a0 + 5] = x[a0 + 5], x[a0 + 4]

    # S2_PLANS: 0:HC1, 1:HC2, 2:RS1, 3:RS2, 4:CLOSE, 5:ASSAULT, 6:OBL_L, 7:OBL_R
    # S3_EXTRA_PLANS (8..11): WIDE_SKIRMISH_LINE, DOUBLE_ENVELOPMENT, DEEP_RESERVE, SPLIT_WINGS (all L<->R self-symmetric!)
    mask_slot0 = perm_k[0] >= 2  # True iff 3 valid ridges -> new slot 0 = old ridge 2 (not in S2_PLANS)
    src0 = 0 if mask_slot0 else perm_k[0]
    src1 = perm_k[1] if perm_k[1] < 2 else 1
    act_perm = [src0, src1, 2 + src0, 2 + src1, 4, 5, 7, 6] + list(range(8, int(legal.shape[0])))

    leg_r = legal[act_perm].copy()
    if mask_slot0:
        leg_r[0] = False
        leg_r[2] = False
    out: Dict[str, Any] = {"x": xr, "legal": leg_r}

    if scores is not None:
        sc_r = scores[act_perm].copy()
        if mask_slot0:
            sc_r[0] = -1e9
            sc_r[2] = -1e9
        out["scores"] = sc_r

    if q is not None:
        q_r = q[act_perm].copy()
        if mask_slot0:
            q_r[0] = 0.0
            q_r[2] = 0.0
            if scores is not None and sigma is not None and bool(leg_r.any()):
                sc_leg = np.where(leg_r, out["scores"].astype(np.float64), -1e9)
                smax = float(np.max(sc_leg))
                ex = np.where(leg_r, np.exp(np.clip((out["scores"].astype(np.float64) - smax) / max(float(sigma), 0.01), -40.0, 0.0)), 0.0)
                q_r = (ex / max(ex.sum(), 1e-12)).astype(np.float32)
            else:
                q_r = np.where(leg_r, q_r, 0.0)
                qs = float(q_r.sum())
                if qs > 1e-12:
                    q_r = (q_r / qs).astype(np.float32)
                elif bool(leg_r.any()):
                    q_r = (leg_r.astype(np.float32) / float(leg_r.sum()))
        out["q"] = q_r

    if s03_probs is not None:
        a_r = s03_probs[act_perm].copy()
        if mask_slot0:
            a_r = np.where(leg_r, a_r, 0.0)
            asum = float(a_r.sum())
            if asum > 1e-12:
                a_r = (a_r / asum).astype(np.float32)
            elif bool(leg_r.any()):
                a_r = (leg_r.astype(np.float32) / float(leg_r.sum()))
        out["s03_probs"] = a_r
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
    meta = {"plan_names": list(ACTIONS), **(extra or {})}
    with open(tmp, "wb") as fh:
        torch.save({"kind": KIND_S1_BRANCH, "in_dim": net.in_dim, "n_actions": net.n_actions,
                    "net": net.state_dict(), **meta}, fh)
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


def expand_s1_branch_actions(net: StratBranchNet, new_n_actions: int) -> StratBranchNet:
    """Zero-init expand `StratBranchNet.head` from `old_n` (e.g. 8) to `new_n_actions` (e.g. 12).
    Preserves exact bit-for-bit logits on actions `0..old_n-1` and initializes new actions `old_n..new_n-1`
    with zero weights and bias = mean(old_bias) - 0.15 so greedy step-0 behavior is unchanged while GRPO explores cleanly."""
    old_n = int(net.n_actions)
    new_n = int(new_n_actions)
    if new_n <= old_n:
        return net
    dev = next(net.parameters()).device
    hidden = int(net.fc1.out_features)
    out = StratBranchNet(in_dim=net.in_dim, hidden=hidden, n_actions=new_n).to(dev)
    with torch.no_grad():
        out.b1.load_state_dict(net.b1.state_dict())
        out.fc1.load_state_dict(net.fc1.state_dict())
        out.fc2.load_state_dict(net.fc2.state_dict())
        out.head.weight.zero_()
        out.head.bias.zero_()
        out.head.weight[:old_n].copy_(net.head.weight)
        out.head.bias[:old_n].copy_(net.head.bias)
        b_init = float(net.head.bias.mean().item()) - 0.15
        out.head.bias[old_n:].fill_(b_init)
    return out


def s0_3_anchor_probs(s03_logits_4: np.ndarray, legal_8: np.ndarray, eps: float = 0.02) -> np.ndarray:
    """Map S0-3 4-way probabilities (0=KEEP, 1..3=crest 1..3) onto 8 S2 actions:
    KEEP -> CLOSE_TO_MIDRANGE, crest 1..2 -> HOLD_CREST_1..2, smoothed over legal actions."""
    lg = np.asarray(s03_logits_4, dtype=np.float64)
    lg = lg - np.max(lg)
    p4 = np.exp(lg)
    p4 = p4 / max(p4.sum(), 1e-12)
    p8 = np.zeros(N_ACTIONS, dtype=np.float64)
    close_idx = ACTIONS.index("CLOSE_TO_MIDRANGE")
    p8[close_idx] = p4[0]
    for k in range(min(3, len(p4) - 1)):
        hc_name = f"HOLD_CREST_{k + 1}"
        if hc_name in ACTIONS:
            hi = ACTIONS.index(hc_name)
            if bool(legal_8[hi]):
                p8[hi] = p4[1 + k]
            else:
                p8[close_idx] += p4[1 + k]
        else:
            p8[close_idx] += p4[1 + k]
    leg_f = np.asarray(legal_8, dtype=np.float64)
    n_leg = float(leg_f.sum())
    if n_leg <= 0.0:
        return np.zeros(N_ACTIONS, dtype=np.float32)
    p8 = p8 * leg_f
    p8_sum = float(p8.sum())
    if p8_sum > 1e-12:
        p8 = p8 / p8_sum
    else:
        p8 = leg_f / n_leg
    p8 = (1.0 - eps) * p8 + eps * (leg_f / n_leg)
    p8 = p8 / max(float(p8.sum()), 1e-12)
    return p8.astype(np.float32)


def find_s03_checkpoint(explicit_path: str = "") -> Optional[Path]:
    """Locate the S0-3 anchor checkpoint across worktree and main repo locations."""
    cands = []
    if explicit_path:
        cands.append(Path(explicit_path))
    cands.extend([
        Path("weights/strategist/s0_3/final.pt"),
        Path("weights/strategist/s0_3_v2/final.pt"),
    ])
    for p in cands:
        if p.is_file():
            return p
    return None


@torch.no_grad()
def compute_s03_anchor_for_scenes(
    scenes: Sequence[Dict[str, Any]],
    s03_ckpt: str | Path,
    *,
    P: Any = None,
    device: str = "cpu",
    chunk: int = 32,
    legal_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute real S0-3 anchor probability matrix [N_scenes, 8] mapped via `s0_3_anchor_probs`
    (KEEP -> CLOSE_TO_MIDRANGE, crest k -> HOLD_CREST_k). Never falls back to uniform!"""
    from net.operative import heads as HD
    from net.strategist import s1_net as SN
    from net.strategist import s2_forest as S2F
    from net.strategist import s3_cover as S3
    from net.tactic import raw as TR
    from net.unit import ckpt as UT

    P = P or load_params()
    ckpt_p = Path(s03_ckpt)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"S0-3 anchor checkpoint not found: {ckpt_p}")
    ck = torch.load(str(ckpt_p), map_location=device, weights_only=False)
    kind = ck.get("kind")
    if kind == S3.KIND_S3:
        s_net, _ = S3.restore_s3(str(ckpt_p), device)
    elif kind == S2F.KIND_S2:
        s_net, _ = S2F.restore_s2(str(ckpt_p), device)
    elif kind == SN.KIND:
        s_net, _ = SN.restore(str(ckpt_p), device)
    else:
        raise ValueError(f"Unsupported S0-3 anchor kind {kind!r}: {ckpt_p}")
    s_net.eval()

    out_probs = np.zeros((len(scenes), N_ACTIONS), dtype=np.float32)
    if not scenes:
        return out_probs

    # Register all synthetic maps once
    synth_maps = [s["map"] for s in scenes if SG.is_synth(s["map"])]
    if synth_maps:
        SG.register(list(dict.fromkeys(synth_maps)))

    by_size: Dict[int, List[int]] = {}
    for idx_s, sc in enumerate(scenes):
        by_size.setdefault(int(sc["per_side"]), []).append(idx_s)

    for per_side, idxs in by_size.items():
        for start in range(0, len(idxs), chunk):
            sub_idxs = idxs[start:start + chunk]
            armies, maps = [], []
            for si in sub_idxs:
                sc = scenes[si]
                oz, ez = sc["own_zone"], sc["enemy_zone"]
                own_u = _deploy_plan_units(sc["own_keys"], P.units, oz, sc["fd"]["centre"], "HOLD_CREST_1")
                en_u = _deploy_plan_units(
                    sc["en_keys"], P.units, ez, {"x": ez["x"], "z": ez["z"], "b": ez["b"]}, "HOLD_CREST_1"
                )
                armies.append({
                    "attacker": 1 if sc["task"] == "destroy" else 2,
                    "sides": {
                        1: {"faction": sc["own_fac"], "units": own_u, "ai": False, "skirmish": False},
                        2: {"faction": sc["en_fac"], "units": en_u, "ai": True, "skirmish": True},
                    },
                })
                maps.append(sc["map"])
            st = scenario.build(armies, P, device=device, per_side=per_side)
            for m in dict.fromkeys(maps):
                if m and m != "flat":
                    terrain.set_map(st, DU.map_id(m), battles=[x == m for x in maps])
            card = UT.cards(st, device).float()
            raw = TR.Seer(P).raw(st)
            u = st.u
            side = u["side"]
            raw[..., TR.I["vis"]] = torch.where(side == 2, torch.ones_like(raw[..., TR.I["vis"]]), raw[..., TR.I["vis"]])

            obs_list = []
            for b_i, si in enumerate(sub_idxs):
                sc = scenes[si]
                mem = (side[b_i] == 1) & ~u["lord"][b_i] & (u["men"][b_i] > 0)
                E = (side[b_i] == 2) & ~u["lord"][b_i] & (u["men"][b_i] > 0)
                oz = sc["own_zone"]
                axes = HD.axes_of(raw[b_i:b_i + 1], P.map_half)
                o = HD.inputs_of(raw[b_i:b_i + 1], card[b_i:b_i + 1], mem, E, (float(oz["x"]), float(oz["z"]), float(oz["b"])), 0, axes)
                G = SG.ground(sc["map"])
                mine_k = list(sc["own_keys"][1:])
                en_k = list(sc["en_keys"][1:])
                if kind == S3.KIND_S3:
                    cand, leg4 = S3.tokens_of_s3(G, sc["fd"], mine_k, en_k, P)
                elif kind == S2F.KIND_S2:
                    cand, leg4 = S2F.tokens_of_s2(G, sc["fd"], mine_k, P)
                else:
                    cand, leg4 = SN.tokens_of(sc["fd"])
                ob = {k: o[k].to(device) for k in SN.KEYS_HD}
                att = 1.0 if sc["task"] == "destroy" else 0.0
                ob["seat"] = torch.tensor(
                    [att, len(mine_k) / 20.0, len(en_k) / 20.0, float(oz["front"]) / 416.0, float(oz["depth"]) / 176.0],
                    dtype=torch.float32, device=device,
                )
                ob["cand"] = torch.tensor(cand, dtype=torch.float32, device=device)
                ob["legal"] = torch.tensor(leg4, dtype=torch.bool, device=device)
                obs_list.append(ob)

            logits_4 = s_net(SN.stack(obs_list)).detach().cpu().numpy()
            for b_i, si in enumerate(sub_idxs):
                leg_i = np.asarray(legal_override[si], dtype=bool) if legal_override is not None else np.asarray(scenes[si]["legal"], dtype=bool)
                out_probs[si] = s0_3_anchor_probs(logits_4[b_i], leg_i)
    return out_probs


def extract_live_s1_by_battle(
    runs_dirs: Any,
    passports: Dict[str, Any],
    *,
    max_runs: int = 48,
) -> Dict[str, np.ndarray]:
    """Extract live pre-battle 50-dim S1 feature rows grouped by battle from `companion.jsonl` runs."""
    docs_by_run = B1.load_live_companion_docs(runs_dirs, max_runs=max_runs, stratify=True)
    out: Dict[str, np.ndarray] = {}
    g_cache: Dict[str, Any] = {}
    z_cache: Dict[str, Dict[str, float]] = {}

    for run_name, ticks in docs_by_run.items():
        if not ticks:
            continue
        doc = ticks[0]["doc"]
        mp_raw = str(doc.get("map") or "")
        folder = NAV._find_map_folder(mp_raw) if mp_raw else None
        mp_key = folder.name if folder is not None else "flat"
        if mp_key not in g_cache:
            if mp_key != "flat":
                g_cache[mp_key] = CR.ground(mp_key)
                oz, _ = map_zones(mp_key)
                z_cache[mp_key] = oz
            else:
                g_cache[mp_key] = CR.ground_of(np.zeros((1025, 1025), dtype=np.float64), -512.0, -512.0)
                oz, _ = map_zones("flat")
                z_cache[mp_key] = oz
        G = g_cache[mp_key]
        oz = z_cache[mp_key]
        units = doc.get("units") or []
        own_u = [u for u in units if int(u.get("side", 0)) == 1]
        en_u = [u for u in units if int(u.get("side", 0)) == 2]
        if not own_u or not en_u:
            continue
        # Lord first (matching extract_s1_features convention)
        own_l = [u for u in own_u if str(u.get("n") or "").endswith("_lord")]
        own_r = [u for u in own_u if u not in own_l]
        en_l = [u for u in en_u if str(u.get("n") or "").endswith("_lord")]
        en_r = [u for u in en_u if u not in en_l]
        own_keys = [str(u.get("key") or "") for u in (own_l + own_r)]
        en_keys = [str(u.get("key") or "") for u in (en_l + en_r)]
        n_find = min(max(len(own_r), 1), 10)
        fd = CR.find(G, oz, n_find)
        task = "destroy" if int(doc.get("attacker", 2)) == 1 else "hold"
        vec = extract_s1_features(own_keys, en_keys, fd, G, oz, passports, task=task)
        out[run_name] = vec[None, :]
    return out


# ------------------------------------------------------------------ Scene generation & plan deployment

def _deploy_plan_units(
    keys: Sequence[str],
    passports: Dict[str, Any],
    own_zone: Dict[str, float],
    tok: Dict[str, Any],
    plan_name: str,
    *,
    anchor_info: Optional[Dict[str, Any]] = None,
    G: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Lay out `keys` (lord first) inside `own_zone` according to one of the S2/S1 plans using the shared
    `net/common/formation.py` geometry (Oblique Order + 18m Direct-Fire Corridors + Compact Reverse Slope).
    Guarantees: every unit strictly inside `own_zone`, pairwise distinct coordinates (ZERO stacking),
    and rigid formation clamping matching `bridge/companion/deploy.py`."""
    lord_k = keys[0]
    rest = list(keys[1:])
    melee_u: List[Dict[str, Any]] = []
    ranged_u: List[Dict[str, Any]] = []
    for idx_u, uk in enumerate(rest):
        at = FM.unit_passport_attrs(uk, passports)
        rec = {
            "id": idx_u + 1, "key": uk, "w": at["default_w"],
            "shielded": at["shielded"], "anti_large": at["anti_large"],
            "bvl": at["bvl"], "ap": at["ap"], "direct": at["direct"],
            "range_m": at["range_m"], "slot_no": idx_u + 1,
        }
        if at["ranged"]:
            ranged_u.append(rec)
        else:
            melee_u.append(rec)
    lord_at = FM.unit_passport_attrs(lord_k, passports)
    lord_rec = [{"id": 0, "key": lord_k, "w": lord_at["default_w"], "slot_no": 0}]
    key_by_id = {0: lord_k, **{idx_u + 1: uk for idx_u, uk in enumerate(rest)}}

    zb = float(own_zone["b"])
    zx, zz = float(own_zone["x"]), float(own_zone["z"])
    is_rev = plan_name.startswith("REVERSE_SLOPE_")
    is_obl = plan_name in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT")
    # Enable 18m direct-fire corridors on ALL plans (HOLD_CREST, REVERSE_SLOPE, OBLIQUE, CLOSE_TO_MIDRANGE, ASSAULT)
    # whenever direct-fire shooters exist (apply_corridors_to_standard_rows cleanly no-ops if none exist).
    use_corridors = True
    edge_pad_f = 4.5
    edge_pad_d = 4.5
    half_f = float(own_zone["front"]) / 2.0 - edge_pad_f
    half_d = float(own_zone["depth"]) / 2.0 - edge_pad_d
    zrad = math.radians(zb)
    cz, sz = math.cos(zrad), math.sin(zrad)

    if plan_name in ("CLOSE_TO_MIDRANGE", "ASSAULT"):
        anc_b = zb
        anc_x = zx + (half_d - 22.0) * sz
        anc_z = zz + (half_d - 22.0) * cz
    elif is_rev:
        rev = BP.reverse_slope_token(tok, back_m=REVERSE_BACK_M)
        anc_x, anc_z, anc_b = float(rev["x"]), float(rev["z"]), float(rev["b"])
    else:
        anc_x, anc_z, anc_b = float(tok["x"]), float(tok["z"]), float(tok["b"])

    def _build_at(cx: float, cz_p: float, heading: float) -> List[Dict[str, Any]]:
        rad = math.radians(heading)
        ca, sa = math.cos(rad), math.sin(rad)
        max_half_s = max(half_f - 12.0, 40.0)
        f_scan = (0.0, -25.0) if is_rev else (0.0, 20.0, -25.0)
        sL, sR = FM.passable_lateral_span(cx, cz_p, heading, max_half_s, f_samples=f_scan, G=G, own_zone=own_zone)
        span_width_m = max(0.0, sR - sL)

        if plan_name in BP.S3_EXTRA_PLANS:
            items = FM.build_archetype_local(
                plan_name,
                melee_u, ranged_u, lord_rec, [],
                max_half_s=max_half_s,
                span_width_m=span_width_m,
            )
            placed_s3: List[Dict[str, Any]] = []
            if items:
                f_hi = max(it["f"] for it in items)
                f_lo = min(it["f"] for it in items)
                f_mid = 0.5 * (f_hi + f_lo)
                items_sorted = sorted(items, key=lambda it: (0 if it["id"] == 0 else 1, it["id"]))
                for it in items_sorted:
                    f_c = it["f"] - f_mid
                    ux = cx + it["s"] * ca + f_c * sa
                    uz = cz_p - it["s"] * sa + f_c * ca
                    placed_s3.append({
                        "key": key_by_id[it["id"]],
                        "x": ux, "z": uz,
                        "b": (heading + float(it["db"])) % 360.0,
                        "width": float(it["w"]),
                        "depth_est": 2.0 if it["id"] == 0 else 8.0,
                        "general": (it["id"] == 0),
                    })
            return placed_s3

        if is_obl and len(melee_u) >= 3:
            ob_side = -1 if plan_name == "OBLIQUE_LEFT" else 1
            items, _ = FM.build_oblique_local(
                melee_u, ranged_u, lord_rec, [],
                oblique_side=ob_side,
                max_half_s=max_half_s,
                anchor_info=anchor_info,
                use_corridors=True,
                span_width_m=span_width_m,
            )
            # Keep Row 1 strike front near anchor (f=0) while shifting gently if deep
            placed_ob: List[Dict[str, Any]] = []
            # Ensure lord first
            items_sorted = sorted(items, key=lambda it: (0 if it["id"] == 0 else 1, it["id"]))
            for it in items_sorted:
                ux = cx + it["s"] * ca + it["f"] * sa
                uz = cz_p - it["s"] * sa + it["f"] * ca
                placed_ob.append({
                    "key": key_by_id[it["id"]],
                    "x": ux, "z": uz,
                    "b": (heading + float(it["db"])) % 360.0,
                    "width": float(it["w"]),
                    "depth_est": 2.0 if it["id"] == 0 else 8.0,
                    "general": (it["id"] == 0),
                })
            return placed_ob

        # Standard / Reverse Slope / Close / Assault
        # Terrain-aware front-row width (matching bridge/companion/deploy.py 100%)
        n_m = len(melee_u)
        n_direct = sum(1 for u in ranged_u if u["direct"]) if use_corridors else 0
        min_f = min(6, (n_m + 2) // 2) if n_m > 6 else n_m
        n1 = FM.choose_front_row_count(
            melee_u, span_width_m,
            n_corridors=n_direct,
            melee_gap_m=FM.MELEE_GAP_M,
            corridor_m=FM.CORRIDOR_GAP_M,
            min_front=min_f,
            max_front=6 if is_rev else 10,
        )
        m1 = melee_u[:n1]
        m2 = melee_u[len(m1):]
        ws1 = [float(u["w"]) for u in m1]
        ws2 = [float(u["w"]) for u in m2]
        row_half_cap = min(max_half_s, max(100.0, 0.5 * span_width_m)) if span_width_m > 0.0 else max_half_s
        m_step = 40.0
        r1_xs, r1_oh = FM._row_coords_with_corridors(ws1, m_step, FM.MELEE_GAP_M, [])
        r1_xs = FM._fit_row_within_span(r1_xs, ws1, row_half_cap)
        r1_oh = max((abs(x) + 0.5 * w for x, w in zip(r1_xs, ws1)), default=0.0)
        r1_dbs = [0.0] * len(m1)
        r2_xs: List[float] = []
        if m2:
            if len(r1_xs) > 1:
                mids = [0.5 * (r1_xs[i] + r1_xs[i + 1]) for i in range(len(r1_xs) - 1)]
                step_est = (r1_xs[-1] - r1_xs[0]) / max(len(r1_xs) - 1, 1)
                if len(m2) <= len(mids):
                    idxs = [int(round(i * (len(mids) - 1) / max(len(m2) - 1, 1))) for i in range(len(m2))]
                    for j in range(1, len(idxs)):
                        if idxs[j] <= idxs[j - 1]:
                            idxs[j] = min(len(mids) - 1, idxs[j - 1] + 1)
                    r2_xs = [mids[idx] for idx in idxs]
                else:
                    r2_xs = list(mids)
                    lo_s, hi_s, tog = r1_xs[0] - 0.5 * step_est, r1_xs[-1] + 0.5 * step_est, 0
                    while len(r2_xs) < len(m2):
                        if tog % 2 == 0:
                            r2_xs.insert(0, lo_s); lo_s -= m_step
                        else:
                            r2_xs.append(hi_s); hi_s += m_step
                        tog += 1
            else:
                r2_xs, _ = FM._row_coords_with_corridors(ws2, m_step, FM.MELEE_GAP_M, [])
            r2_xs = FM._fit_row_within_span(r2_xs, ws2, row_half_cap)

        corr_sh_items: List[Dict[str, Any]] = []
        rem_sh = list(ranged_u)
        if use_corridors and m1 and ranged_u:
            m_rows = [m1, m2] if m2 else [m1]
            m_coords = [(r1_xs, r1_oh)] + ([(r2_xs, max((abs(x) + w / 2.0 for x, w in zip(r2_xs, ws2)), default=0.0))] if m2 else [])
            cres = FM.apply_corridors_to_standard_rows(
                m_rows, m_coords, ranged_u, max_half_s=row_half_cap, m_step_eff=m_step, melee_gap_m=FM.MELEE_GAP_M
            )
            r1_xs = cres["r1_xs"]
            r1_dbs = cres["r1_dbs"]
            r1_oh = max((abs(x) + 0.5 * w for x, w in zip(r1_xs, ws1)), default=0.0)
            if m2:
                r2_xs = cres["r2_xs"]
            corr_sh_items = cres["corridor_shooters"]
            rem_sh = cres["remaining_shooters"]

        # Compact depth spacing (matching bridge/companion/deploy.py 100%)
        m2_step = 24.0 if is_rev else 28.0
        r2_step = 20.0 if is_rev else 22.0

        local_items: List[Dict[str, Any]] = []
        for u, sx, db_u in zip(m1, r1_xs, r1_dbs):
            local_items.append({"id": u["id"], "s": sx, "f": 0.0, "db": db_u, "w": float(u["w"]), "prio": 0})
        cur_f = 0.0
        if m2:
            cur_f -= m2_step
            for u, sx in zip(m2, r2_xs):
                local_items.append({"id": u["id"], "s": sx, "f": cur_f, "db": 0.0, "w": float(u["w"]), "prio": 1})
        for cs_it in corr_sh_items:
            u = cs_it["unit"]
            f_cs = -20.0 if is_rev else float(cs_it["f_rel_r1"])
            local_items.append({"id": u["id"], "s": float(cs_it["s"]), "f": f_cs, "db": float(cs_it["db"]), "w": float(cs_it["w"]), "prio": 2})

        lord_f = -14.0 if is_rev else (-14.0 if m2 else -18.0)
        lord_s = 0.0 if (len(m1) % 2 == 1 or not m1) else -20.0
        # Keep lord clear of corridor shooters at f ~ -24
        if any(abs(lord_s - float(cs["s"])) < 18.0 for cs in corr_sh_items):
            lord_s = (r1_xs[0] if r1_xs else -30.0)
        local_items.append({"id": 0, "s": lord_s, "f": lord_f, "db": 0.0, "w": float(lord_rec[0]["w"]), "prio": 2})

        if rem_sh:
            front_half = r1_oh if (m1 and r1_oh > 0.0) else max_half_s
            sh_half_cap = min(front_half, max(60.0, 0.5 * span_width_m)) if span_width_m > 0.0 else front_half
            sh_rows = FM.choose_shooter_rows(
                rem_sh, 2.0 * sh_half_cap, min_step_m=FM.SHOOTER_MIN_STEP_M, unit_w_m=30.0, max_row1=9
            )
            if is_rev:
                cur_f = (-m2_step - 20.0) if m2 else (-40.0 if corr_sh_items else (-24.0 if m1 else 0.0))
            else:
                cur_f = (-m2_step - 22.0) if m2 else (-44.0 if corr_sh_items else (-32.0 if m1 else 0.0))
            for r_row in sh_rows:
                if not r_row:
                    continue
                ws_r = [min(float(u["w"]), 32.0) for u in r_row]
                step_r = FM.wide_shooter_step(
                    len(r_row), sh_half_cap, unit_w_m=max(ws_r, default=30.0),
                    min_step_m=FM.SHOOTER_MIN_STEP_M, max_step_m=56.0,
                )
                xs_r, _ = FM._row_coords_with_corridors(ws_r, step_r, FM.SHOOTER_GAP_M, [])
                xs_r = FM._fit_row_within_span(xs_r, ws_r, min(sh_half_cap, max_half_s), min_gap=4.0)
                for u, sx, wr in zip(r_row, xs_r, ws_r):
                    local_items.append({"id": u["id"], "s": sx, "f": cur_f, "db": 0.0, "w": wr, "prio": 2})
                cur_f -= r2_step

        FM._resolve_overlaps_local(local_items, max_half_s=max_half_s, depth_clear_m=13.0 if is_rev else 15.0)
        local_items.sort(key=lambda it: (0 if it["id"] == 0 else 1, it["id"]))
        placed: List[Dict[str, Any]] = []
        for it in local_items:
            ux = cx + it["s"] * ca + it["f"] * sa
            uz = cz_p - it["s"] * sa + it["f"] * ca
            placed.append({
                "key": key_by_id[it["id"]],
                "x": ux, "z": uz,
                "b": (heading + float(it["db"])) % 360.0,
                "width": float(it["w"]),
                "depth_est": 2.0 if it["id"] == 0 else 8.0,
                "general": (it["id"] == 0),
            })
        return placed

    def _clamp_rigid(placed: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
        s_lo_vals, s_hi_vals, f_lo_vals, f_hi_vals = [], [], [], []
        for u in placed:
            dx, dz = float(u["x"]) - zx, float(u["z"]) - zz
            sl = dx * cz - dz * sz
            fl = dx * sz + dz * cz
            hs_u, hf_u = _unit_half_extents(u, zb)
            s_lo_vals.append(sl - hs_u)
            s_hi_vals.append(sl + hs_u)
            f_lo_vals.append(fl - hf_u)
            f_hi_vals.append(fl + hf_u)
        s_lo, s_hi = min(s_lo_vals), max(s_hi_vals)
        f_lo, f_hi = min(f_lo_vals), max(f_hi_vals)
        fits = (s_hi - s_lo) <= 2.0 * half_f and (f_hi - f_lo) <= 2.0 * half_d
        ds = (-half_f - s_lo) if s_lo < -half_f else ((half_f - s_hi) if s_hi > half_f else 0.0)
        df = (-half_d - f_lo) if f_lo < -half_d else ((half_d - f_hi) if f_hi > half_d else 0.0)
        if ds != 0.0 or df != 0.0:
            dx_sh = ds * cz + df * sz
            dz_sh = -ds * sz + df * cz
            for u in placed:
                u["x"] = float(u["x"]) + dx_sh
                u["z"] = float(u["z"]) + dz_sh
        return placed, fits

    placed = _build_at(anc_x, anc_z, anc_b)
    placed, fits = _clamp_rigid(placed)
    if not fits and abs((anc_b - zb + 180.0) % 360.0 - 180.0) > 1e-3:
        placed_retry = _build_at(anc_x, anc_z, zb)
        placed_retry, fits_retry = _clamp_rigid(placed_retry)
        if fits_retry or not fits:
            placed, fits = placed_retry, fits_retry

    # Passability check & repair for ALL plans when terrain ground `G` is provided!
    # 1. For front-edge plans (`CLOSE_TO_MIDRANGE`, `ASSAULT`), search laterally clearest free corridor along the
    #    front edge (matching `bridge/companion/deploy.py:859-880`).
    # 2. For ALL plans (`ASSAULT`, `CLOSE_TO_MIDRANGE`, `HOLD_CREST`, `REVERSE_SLOPE`, `OBLIQUE`), if any unit
    #    lands on a blocked cell, search smallest rigid (ds, df) shift inside own_zone and per-unit passable nudge.
    if G is not None:
        def _n_blk(pl):
            return sum(1 for u in pl if int(CR._node(G, "blk", u["x"], u["z"])) != 0)

        def _is_ranged_d(u):
            return (not u.get("general", False)) and (
                float(((passports.get(u.get("key") or "") or {}).get("missile") or {}).get("range_m") or 0.0) > 0.0
            )

        def _seg_blk_g(px, pz):
            return int(CR._node(G, "blk", px, pz)) != 0

        def _h_at_g(px, pz):
            return float(CR.height(G, px, pz))

        def _split_low(pl):
            g0_p = [(float(u["x"]), float(u["z"])) for u in pl if (not u.get("general", False)) and (not _is_ranged_d(u))]
            g2_p = [(float(u["x"]), float(u["z"])) for u in pl if _is_ranged_d(u)]
            return FM.g2_cliff_split_counts(g0_p, g2_p, own_zone, _seg_blk_g, _h_at_g, max_drop_m=15.0)

        if plan_name in ("CLOSE_TO_MIDRANGE", "ASSAULT"):
            # Search lateral shifts along front edge for 0-blocked footprint + 0 cliff-split + clearest forward corridor
            s_vals = [(float(u["x"]) - zx) * cz - (float(u["z"]) - zz) * sz for u in placed]
            hs_vals = [_unit_half_extents(u, zb)[0] for u in placed]
            s_lo_p = min(sv - hsv for sv, hsv in zip(s_vals, hs_vals))
            s_hi_p = max(sv + hsv for sv, hsv in zip(s_vals, hs_vals))
            ds_min = -half_f - s_lo_p
            ds_max = half_f - s_hi_p
            if ds_max >= ds_min:
                raw_ds = [0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, -150.0, 150.0, ds_min, ds_max]
                cand_ds = sorted({round(max(ds_min, min(ds_max, d)), 1) for d in raw_ds})
                best_key = None
                best_pl = placed
                for ds in cand_ds:
                    dx_sh = ds * cz
                    dz_sh = -ds * sz
                    cand = [dict(u, x=float(u["x"]) + dx_sh, z=float(u["z"]) + dz_sh) for u in placed]
                    cand, _ = _clamp_rigid(cand)
                    n_b = _n_blk(cand)
                    n_sp, n_lw = _split_low(cand)
                    # Sample 5 forward rays x 6 steps (30..180m) ahead of formation center to score corridor passability
                    cx_c = sum(float(u["x"]) for u in cand) / max(len(cand), 1)
                    cz_c = sum(float(u["z"]) for u in cand) / max(len(cand), 1)
                    corr_blk = 0
                    for ray_s in (-60.0, -30.0, 0.0, 30.0, 60.0):
                        for fwd_d in (30.0, 60.0, 90.0, 120.0, 150.0, 180.0):
                            rx_s = cx_c + ray_s * cz + fwd_d * sz
                            rz_s = cz_c - ray_s * sz + fwd_d * cz
                            if int(CR._node(G, "blk", rx_s, rz_s)) != 0:
                                corr_blk += 1
                    key = (n_b, n_sp, n_lw, corr_blk, abs(ds))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pl = cand
                placed = best_pl

        cur_blk = _n_blk(placed)
        cur_sp, cur_lw = _split_low(placed)
        if cur_blk > 0 or cur_sp > 0 or cur_lw > 0:
            best_pl = placed
            best_score = (cur_blk, cur_sp, cur_lw, 0.0)
            df_cands = (0.0, -20.0, -40.0) if is_rev else (0.0, 20.0, 40.0, 60.0, -20.0, -40.0, -60.0)
            shifts = sorted(
                ((ds * ds + df * df, ds, df)
                 for df in df_cands
                 for ds in (0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -80.0, 80.0, -100.0, 100.0, -120.0, 120.0, -150.0, 150.0)),
                key=lambda t: t[0],
            )
            for d2, ds, df in shifts:
                dx_sh = ds * cz + df * sz
                dz_sh = -ds * sz + df * cz
                cand = [dict(u, x=float(u["x"]) + dx_sh, z=float(u["z"]) + dz_sh) for u in placed]
                cand, _ = _clamp_rigid(cand)
                cnt_b = _n_blk(cand)
                cnt_sp, cnt_lw = _split_low(cand)
                sc = (cnt_b, cnt_sp, cnt_lw, float(d2))
                if sc < best_score:
                    best_score = sc
                    best_pl = cand
                    if cnt_b == 0 and cnt_sp == 0 and cnt_lw == 0:
                        break
            placed = best_pl
            # Step 2: if isolated units still touch a rock/cliff inside own_zone, nudge ONLY those units
            # to the nearest passable point inside own_zone (preferring >= 25m separation, falling back to >= 12m)!
            if _n_blk(placed) > 0:
                nudge_steps = sorted(
                    ((ds * ds + df * df, ds, df)
                     for df in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0, -80.0, 80.0)
                     for ds in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0, -80.0, 80.0)
                     if not (ds == 0.0 and df == 0.0)),
                    key=lambda t: t[0],
                )
                for ui_idx, u in enumerate(placed):
                    if int(CR._node(G, "blk", u["x"], u["z"])) == 0:
                        continue
                    ux0, uz0 = float(u["x"]), float(u["z"])
                    hs_u, hf_u = _unit_half_extents(u, zb)
                    nudged = False
                    if _is_ranged_d(u):
                        # Displaced G2 shooter: search covered passable slot behind local G0 front within
                        # G0 flank span & closest to original row depth (36m -> 25m -> 12m with non-overlap).
                        g0_b = [
                            (float(o["x"]), float(o["z"]), *_unit_half_extents(o, zb))
                            for o in placed if (not o.get("general", False)) and (not _is_ranged_d(o))
                        ]
                        oth_b = [
                            (float(o["x"]), float(o["z"]), *_unit_half_extents(o, zb))
                            for oi, o in enumerate(placed) if oi != ui_idx
                        ]
                        cov_pt = FM.nudge_displaced_shooter(
                            ux0, uz0, hs_u, hf_u, g0_b, oth_b, own_zone, _seg_blk_g,
                            edge_pad=edge_pad_f, min_clearances=(36.0, 25.0, 12.0),
                        )
                        if cov_pt is not None:
                            u["x"], u["z"] = cov_pt
                            nudged = True
                    if not nudged:
                        for min_d2 in (625.0, 144.0):
                            for _, ds, df in nudge_steps:
                                nx = ux0 + ds * cz + df * sz
                                nz = uz0 - ds * sz + df * cz
                                sl = (nx - zx) * cz - (nz - zz) * sz
                                fl = (nx - zx) * sz + (nz - zz) * cz
                                if abs(sl) + hs_u > half_f or abs(fl) + hf_u > half_d:
                                    continue
                                if int(CR._node(G, "blk", nx, nz)) != 0:
                                    continue
                                if any((nx - float(o["x"])) ** 2 + (nz - float(o["z"])) ** 2 < min_d2
                                       for oi, o in enumerate(placed) if oi != ui_idx):
                                    continue
                                u["x"], u["z"] = nx, nz
                                nudged = True
                                break
                            if nudged:
                                break
            # Step 3: if any G2 shooter is STILL separated from G0 by an impassable cliff wall or >15m below G0,
            # nudge ONLY those G2 shooters onto the clear side of the cliff (>= 18m behind G0, inside own_zone)!
            rem_sp, rem_lw = _split_low(placed)
            if rem_sp > 0 or rem_lw > 0:
                g0_pts = [(float(u["x"]), float(u["z"])) for u in placed if (not u.get("general", False)) and (not _is_ranged_d(u))]
                g2_specs = [
                    (idx_u, float(u["x"]), float(u["z"]), *_unit_half_extents(u, zb))
                    for idx_u, u in enumerate(placed) if _is_ranged_d(u)
                ]
                all_pts = {
                    idx_u: (float(u["x"]), float(u["z"]), *_unit_half_extents(u, zb))
                    for idx_u, u in enumerate(placed)
                }
                ov = FM.repair_g2_cliff_split(
                    g0_pts, g2_specs, all_pts, own_zone,
                    _seg_blk_g, _seg_blk_g, _h_at_g,
                    edge_pad=edge_pad_f, min_behind_m=18.0, max_drop_m=15.0,
                )
                for idx_u, (nx, nz) in ov.items():
                    placed[idx_u]["x"] = nx
                    placed[idx_u]["z"] = nz
    return placed


def _cartesian_map_arch_pairs(
    maps: Sequence[str],
    archs: Sequence[Dict[str, Any]],
    seed: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministically shuffled Latin-stratified Cartesian product of `(maps, archs)`:
      - Eliminates `i % len(maps)` vs `i % len(archs)` diagonal aliasing when `gcd(M, A) > 1`!
      - Interleaves captured and synthetic maps evenly so even small prefixes (e.g. n=12) contain both.
      - Every consecutive block of `len(archs)` covers ALL archetypes once.
      - One full cycle (`len(maps) * len(archs)`) covers 100% of `(map, arch)` combinations with ZERO missing pairs!"""
    M = len(maps)
    A = len(archs)
    if M == 0 or A == 0:
        return []
    cap_m = [m for m in maps if not SG.is_synth(m)]
    syn_m = [m for m in maps if SG.is_synth(m)]
    # Evenly interleave captured and synthetic maps (Bresenham spacing)
    m_ord: List[str] = []
    if cap_m and syn_m:
        ci = si = 0
        nc, ns = len(cap_m), len(syn_m)
        for step in range(nc + ns):
            if ci < nc and (si >= ns or (ci / nc) <= (si / ns)):
                m_ord.append(cap_m[ci])
                ci += 1
            else:
                m_ord.append(syn_m[si])
                si += 1
    else:
        m_ord = list(maps)

    a_ord = list(archs)
    random.Random(int(seed) + 991).shuffle(a_ord)
    shifts = list(range(M))
    random.Random(int(seed) + 997).shuffle(shifts)
    pairs: List[Tuple[str, Dict[str, Any]]] = []
    for sh in shifts:
        for j in range(A):
            pairs.append((m_ord[(j + sh) % M], a_ord[j]))
    return pairs


def generate_s1_scenes(
    n_scenes: int,
    *,
    split: str = "train",
    per_side: int = 12,
    seed: int = 20261130,
) -> List[Dict[str, Any]]:
    """Generate `n_scenes` disjoint S1 scenes for `split` ('train' or 'exam').
    Uses independent per-scene seeds and Latin-stratified Cartesian `(map, archetype)` pairing
    so 12x12 and 20x20 share identical maps, zones, enemy scripts, and proportional archetypes
    with zero diagonal aliasing."""
    P = load_params()
    archs = ARCHETYPES_TRAIN if split == "train" else ARCHETYPES_HELD
    held = split != "train"

    disc = discover_captured_maps()
    if split == "train":
        # Train maps: dynamically discovered normal captured maps (excluding flooded >30% blocked) + synth ridge/shift/none
        cap_tr = disc["train"]
        train_maps = []
        # Repeat captured real maps so they make up >= 40% of training scenes even with 12 synth entries
        rep_cap = max(2, int(math.ceil(16 / max(len(cap_tr), 1))))
        for _ in range(rep_cap):
            train_maps.extend(cap_tr)
        for k in range(12):
            train_maps.append(SG.name("train", k, "ridge"))
            train_maps.append(SG.name("train", k, "shift"))
            if k % 3 == 0:
                train_maps.append(SG.name("train", k, "none"))
    else:
        # Held-out exam maps: disjoint captured exam maps (down-weighting flooded swamp maps) + synthetic family low
        cap_ex = disc["exam"]
        flooded = set(disc["flooded"])
        train_maps = []
        for mp_e in cap_ex:
            train_maps.extend([mp_e] * (2 if mp_e in flooded else 4))
        train_maps.extend([SG.name("held", k, "low") for k in range(8)])

    synth_to_reg = [m for m in set(train_maps) if SG.is_synth(m)]
    if synth_to_reg:
        SG.register(synth_to_reg)

    pairs = _cartesian_map_arch_pairs(train_maps, archs, seed=int(seed))
    scenes: List[Dict[str, Any]] = []
    for i in range(int(n_scenes)):
        scene_seed = int(seed) + i * 10007
        srng = random.Random(scene_seed)
        mp, arch = pairs[i % len(pairs)]
        own_k, en_k = build_roster_for_archetype(arch, per_side, srng, held=held, scene_seed=scene_seed)
        oz, ez = map_zones(mp, srng)
        G = SG.ground(mp)
        n_find = min(max(len(own_k) - 1, 1), 10)
        fd = CR.find(G, oz, n_find)
        anc = _plan_anchor_info(fd, G, oz)
        legal = legal_s1_plans(
            fd, G, oz, own_keys=own_k, en_keys=en_k, passports=P.units, anchor_info=anc, task=arch["task"]
        )
        feats = extract_s1_features(own_k, en_k, fd, G, oz, P.units, task=arch["task"], anchor_info=anc)
        en_script = random.Random(scene_seed + 99).choice(["ai_like", "human", "hold_shoot"])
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
            "anchor": anc,
            "legal": legal,
            "features": feats,
        })
    return scenes


# ------------------------------------------------------------------ Auto-Budget (Astra #2)

def compute_s1_budget(
    r12: float,
    r20: float,
    *,
    max_minutes: float = 28.0,
    calib_min: float = 2.0,
    train_min: float = 1.0,
    avg_plans: float = 5.5,
    avg_battle_s: float = float(LIMIT_S),
    n_noise_pairs: int = 16,
    n_transfer_scenes: int = 6,
    n_exam_pairs: int = 24,
    n_exam_allplans: int = 8,
) -> Dict[str, Any]:
    """Compute exact S1 scene counts from measured `r12`, `r20` guaranteeing total wall time <= `max_minutes` (default 28m).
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
        "fits_budget": (total_min <= max_minutes + 1e-6) and (n_train_scenes > 0),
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
    compile: Any = False,
    seed_offset: int = 0,
    return_exec: bool = False,
) -> Any:
    """Run all requested `(scene, plan_idx)` rollouts in batched GPU waves with common random numbers per scene.
    Verifies LR/LS opening execution (retrying t=0..5s if initially unseen/blocked) so no-ops are never mislabeled.
    When `return_exec=True`, returns `(results, exec_ok)` where `exec_ok[si][pi]` is True iff the opening executed."""
    P = P or load_params()
    jobs: List[Tuple[int, int]] = []
    for si, p_list in enumerate(plan_indices_per_scene):
        for pi in p_list:
            jobs.append((si, int(pi)))
    if not jobs:
        empty = [{} for _ in scenes]
        return (empty, [{} for _ in scenes]) if return_exec else empty

    # Group by per_side so tensor shapes match cleanly within each batch
    results: List[Dict[int, float]] = [{} for _ in scenes]
    exec_ok: List[Dict[int, bool]] = [{} for _ in scenes]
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
            crest_xys = []
            bids = []
            for si, pi in chunk:
                sc = scenes[si]
                pname = ACTIONS[pi]
                cands = sc["fd"].get("cands") or []
                cxy_i = None
                if pname.startswith("HOLD_CREST_") or pname.startswith("REVERSE_SLOPE_"):
                    rk = int(pname.rsplit("_", 1)[1]) - 1
                    tok = cands[rk] if rk < len(cands) else sc["fd"]["centre"]
                    if rk < len(cands) and bool(cands[rk].get("valid", False)):
                        cxy_i = (float(cands[rk]["x"]), float(cands[rk]["z"]))
                elif pname in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT"):
                    tok = sc["fd"]["centre"]
                else:
                    tok = sc["fd"]["centre"]
                G_sc = SG.ground(sc["map"])
                own_u = _deploy_plan_units(
                    sc["own_keys"], P.units, sc["own_zone"], tok, pname,
                    anchor_info=sc.get("anchor"), G=G_sc,
                )
                en_u = _deploy_plan_units(
                    sc["en_keys"], P.units, sc["enemy_zone"],
                    {"x": sc["enemy_zone"]["x"], "z": sc["enemy_zone"]["z"], "b": sc["enemy_zone"]["b"]},
                    "HOLD_CREST_1", G=G_sc,
                )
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
                if pname == "CLOSE_TO_MIDRANGE":
                    init_ptrs.append("LR")
                elif pname == "ASSAULT":
                    init_ptrs.append("LM")
                elif pname.startswith("REVERSE_SLOPE_"):
                    init_ptrs.append("LS")
                else:
                    init_ptrs.append("KEEP")
                crest_xys.append(cxy_i)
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
            opening_done = [ptr == "KEEP" for ptr in init_ptrs]

            def _opening_cb(st_cur, c_cur, raw_cur, sec_cur):
                if sec_cur <= 5:
                    from net.operative import o1_branch as O1B
                    for b_i, ptr in enumerate(init_ptrs):
                        if opening_done[b_i] or ptr not in ("LR", "LS", "LM"):
                            continue
                        f = c_cur.level.facts(c_cur.wrap, raw_cur, c_cur.setup.card, b_i, sec_cur)
                        if f is not None and not f["melee"]:
                            f4 = O4.enrich_facts_o4(c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b_i, f)
                            g_op = c_cur.level.geo
                            g_op.blocked = c_cur.level.blocked[b_i]
                            g_op.nav = c_cur.level.nav[b_i] if b_i < len(c_cur.level.nav) else None
                            fc_i = f4["fc"]
                            if ptr == "LM":
                                f4["lm"] = g_op._line(c_cur.wrap, fc_i, b_i, 0.0, mode="LM")
                            elif ptr == "LR":
                                from net.tactic import raw as TR
                                S_bi = raw_cur[b_i]
                                I_tr = TR.I
                                own_sh_m = (
                                    (S_bi[:, I_tr["side"]] == 1)
                                    & (S_bi[:, I_tr["alive"]] > 0)
                                    & ~(S_bi[:, I_tr["r"]] > 0)
                                    & (S_bi[:, I_tr["range"]] > 0)
                                    & (S_bi[:, I_tr["ammo"]] > 0)
                                )
                                own_rng_i = (
                                    float(S_bi[own_sh_m, I_tr["range"]].min().item())
                                    if bool(own_sh_m.any())
                                    else 145.0
                                )
                                gap_m = max(45.0, own_rng_i - 40.0)
                                f4["lr"] = g_op._line(c_cur.wrap, fc_i, b_i, gap_m, mode="LR", own_rng=own_rng_i)
                            elif ptr == "LS" and crest_xys[b_i] is not None:
                                cx_i, cz_i = float(fc_i["C"][0]), float(fc_i["C"][1])
                                ex_i, ez_i = float(fc_i["Ec"][0]), float(fc_i["Ec"][1])
                                f4["ls"] = O1B._safe_ls_zone(
                                    crest_xys[b_i],
                                    {"cx": cx_i, "cz": cz_i, "ex": ex_i, "ez": ez_i},
                                    back_m=REVERSE_BACK_M,
                                    nav_map=g_op.nav,
                                )
                            c_cur.level.apply(c_cur.wrap, raw_cur, b_i, ptr, f4, c_cur.units, sec_cur)
                            c_cur.moved_t[b_i] = True
                            opening_done[b_i] = True

            BR.rollout_seconds(st, ctrl, enemy_fn, limit_s, compile=compile, op_cb=_opening_cb, early_stop_ratio=EARLY_STOP_RATIO)
            sc_vec = BR.trade_score(st).detach().cpu().tolist()
            for idx_c, ((si, pi), val) in enumerate(zip(chunk, sc_vec)):
                results[si][pi] = float(val)
                exec_ok[si][pi] = bool(opening_done[idx_c])
    return (results, exec_ok) if return_exec else results


# ------------------------------------------------------------------ Astra #5 Transfer Check (12x12 vs 20x20)

def _average_ranks(vals: Sequence[float], tol: float = 1e-9) -> np.ndarray:
    """Tie-aware average ranks (equivalent to scipy.stats.rankdata(vals, method='average'))."""
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(arr[order[j]] - arr[order[i]]) <= tol:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> float:
    """Tie-aware Spearman rank correlation using average ranks; returns NaN if either input is constant/tied."""
    if len(a) < 2:
        return float("nan")
    ra = _average_ranks(a, tol=tol)
    rb = _average_ranks(b, tol=tol)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if den <= 1e-12:
        return float("nan")
    return float((ra * rb).sum() / den)


def _unique_argmax(vals: Sequence[float], tie_tol: float = 1e-9) -> Optional[int]:
    """Return index of unique maximum iff strictly ahead of runner-up by > tie_tol; else None (tie)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.size == 1:
        return 0
    order = np.argsort(arr)
    best = int(order[-1])
    second = int(order[-2])
    if float(arr[best] - arr[second]) <= tie_tol:
        return None
    return best


def run_transfer_check(
    n_scenes: int,
    tac_player: Any,
    *,
    P: Any = None,
    device: str = "cpu",
    sigma: float = 0.04,
    compile: Any = False,
) -> Dict[str, Any]:
    """Astra #5 paired 12x12 vs 20x20 plan-ranking transfer check on IDENTICAL maps, zones, and proportions.
    Tie-aware: excludes flat/noise-tied scenes when computing Spearman rho & top-1 agreement."""
    t0 = time.perf_counter()
    sc12 = generate_s1_scenes(n_scenes, split="train", per_side=12, seed=710000)
    sc20 = generate_s1_scenes(n_scenes, split="train", per_side=20, seed=710000)
    # Use intersection of legal masks so identical plans are evaluated at both sizes
    p_lists = []
    for a, b in zip(sc12, sc20):
        common_leg = [bool(x and y) for x, y in zip(a["legal"], b["legal"])]
        a["legal"] = list(common_leg)
        b["legal"] = list(common_leg)
        p_lists.append([k for k, ok in enumerate(common_leg) if ok])

    res12 = evaluate_scene_plans(sc12, p_lists, tac_player, P=P, device=device, batch_size=128, compile=compile)
    res20 = evaluate_scene_plans(sc20, p_lists, tac_player, P=P, device=device, batch_size=160, compile=compile)

    tie_tol = max(1e-6, 0.25 * float(sigma))
    rhos, top1_eq, within_sig = [], [], []
    n_total = 0
    n_ties_excluded = 0
    for r12_s, r20_s in zip(res12, res20):
        ks = sorted(r12_s.keys())
        if len(ks) < 2:
            continue
        n_total += 1
        v12 = [r12_s[k] for k in ks]
        v20 = [r20_s[k] for k in ks]
        # Exclude flat / noise-tied scenes from Spearman & top-1 agreement
        if (max(v12) - min(v12)) <= tie_tol or (max(v20) - min(v20)) <= tie_tol:
            n_ties_excluded += 1
            continue
        rho = _spearman(v12, v20, tol=1e-9)
        b12_pos = _unique_argmax(v12, tie_tol=1e-9)
        b20_pos = _unique_argmax(v20, tie_tol=1e-9)
        if math.isnan(rho) or b12_pos is None or b20_pos is None:
            n_ties_excluded += 1
            continue
        rhos.append(rho)
        b12 = ks[b12_pos]
        b20 = ks[b20_pos]
        top1_eq.append(1.0 if b12 == b20 else 0.0)
        within_sig.append(1.0 if (max(v20) - r20_s[b12]) <= sigma else 0.0)

    return {
        "n_total": n_total,
        "n_scenes": len(rhos),
        "n_ties_excluded": n_ties_excluded,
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
    Tie-aware dominance stop-check: aborts cleanly BEFORE training if 1 plan wins > 80% of non-tied scenes
    (or if all scenes are flat/tied)."""
    N_sc = int(X.shape[0])
    if N_sc == 0:
        return StratBranchNet().to(device), {"aborted": True, "reason": "empty_dataset", "winner_counts": {}}

    sig = max(float(sigma), 0.01)
    tie_eps = max(1e-6, 0.25 * sig)
    winners = []
    n_tied = 0
    for i in range(N_sc):
        leg_idx = np.nonzero(legal[i])[0]
        if leg_idx.size < 2:
            n_tied += 1
            continue
        vals = scores[i, leg_idx]
        w_pos = _unique_argmax(vals, tie_tol=tie_eps)
        if w_pos is None:
            n_tied += 1
        else:
            winners.append(int(leg_idx[w_pos]))

    counts = {ACTIONS[k]: int(sum(1 for w in winners if w == k)) for k in range(N_ACTIONS)}
    if not winners:
        return StratBranchNet().to(device), {
            "aborted": True,
            "reason": "all_scenes_tied",
            "n_tied_scenes": n_tied,
            "winner_counts": counts,
        }
    top_share = max(counts.values()) / len(winners)
    if top_share > 0.80:
        return StratBranchNet().to(device), {
            "aborted": True,
            "reason": f"single_plan_dominance:{top_share:.3f}>0.80",
            "n_non_tied": len(winners),
            "n_tied_scenes": n_tied,
            "winner_counts": counts,
        }

    # Build soft targets q = softmax((s - s_max)/sigma) + reflection augmentation
    X_aug, L_aug, S_aug, Q_aug, A_aug = [], [], [], [], []
    orig_eval_idx: List[int] = []
    for i in range(N_sc):
        leg = legal[i].astype(bool)
        if not bool(leg.any()):
            continue
        sc = scores[i].astype(np.float64)
        sc_leg = np.where(leg, sc, -1e9)
        smax = float(np.max(sc_leg))
        ex = np.where(leg, np.exp(np.clip((sc - smax) / sig, -40.0, 0.0)), 0.0)
        q = (ex / max(ex.sum(), 1e-12)).astype(np.float32)
        if s03_anchor is not None:
            # Always re-mask anchor against post-execution legal mask `leg`!
            anc = np.where(leg, np.asarray(s03_anchor[i], dtype=np.float64), 0.0)
            anc_s = float(anc.sum())
            anc = (anc / anc_s if anc_s > 1e-12 else (leg.astype(np.float64) / float(leg.sum()))).astype(np.float32)
        else:
            anc = (leg.astype(np.float32) / float(leg.sum()))

        orig_eval_idx.append(len(X_aug))
        X_aug.append(X[i]); L_aug.append(leg); S_aug.append(scores[i]); Q_aug.append(q); A_aug.append(anc)
        ref = reflect_s1_sample(X[i], leg, scores=scores[i], q=q, s03_probs=anc, sigma=sig)
        if bool(ref["legal"].any()):
            X_aug.append(ref["x"]); L_aug.append(ref["legal"]); S_aug.append(ref["scores"])
            Q_aug.append(ref["q"]); A_aug.append(ref["s03_probs"])

    if not X_aug:
        return StratBranchNet(in_dim=X.shape[1], n_actions=N_ACTIONS).to(device), {
            "aborted": True, "reason": "no_legal_scenes", "winner_counts": counts,
        }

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
        idx_t = torch.tensor(orig_eval_idx, dtype=torch.long, device=device)
        pred = net(Xt[idx_t], Lt[idx_t]).argmax(-1).cpu().numpy()
        within_sig = []
        pred_counts = {ACTIONS[k]: int(np.sum(pred == k)) for k in range(N_ACTIONS)}
        valid_scene_ids = [i for i in range(N_sc) if bool(legal[i].any())]
        for p_k, i in zip(pred, valid_scene_ids):
            leg_idx = np.nonzero(legal[i])[0]
            if leg_idx.size == 0:
                continue
            best_s = float(np.max(scores[i, leg_idx]))
            within_sig.append(1.0 if (best_s - float(scores[i, int(p_k)])) <= sig else 0.0)

    return net.eval(), {
        "aborted": False,
        "n_scenes": N_sc,
        "n_non_tied": len(winners),
        "n_tied_scenes": n_tied,
        "sigma": round(sig, 4),
        "used_s03_anchor": s03_anchor is not None,
        "used_b1_mask": (b1_mask is not None and b1_mu is not None),
        "b1_alive": int(np.sum(b1_mask)) if b1_mask is not None else int(X.shape[1]),
        "winner_counts": counts,
        "pred_counts": pred_counts,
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
    compile: Any = False,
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
            close_idx = ACTIONS.index("CLOSE_TO_MIDRANGE")
            assault_idx = ACTIONS.index("ASSAULT")
            if bp.doctrine == "CLOSE_TO_MIDRANGE":
                df = close_idx
            elif bp.doctrine == "ASSAULT":
                df = assault_idx
            else:
                df = 0 if sc["legal"][0] else close_idx
            net_picks.append(pk)
            def_picks.append(df)
            if i < n_allplans:
                plan_lists.append([k for k, ok in enumerate(sc["legal"]) if ok])
            else:
                plan_lists.append(sorted({pk, df}))

    res, exec_ok = evaluate_scene_plans(
        scenes, plan_lists, tac_player, P=P, device=device, batch_size=160, compile=compile, return_exec=True
    )
    diffs = [res[i][net_picks[i]] - res[i][def_picks[i]] for i in range(n_pairs)]
    mean_d = float(np.mean(diffs))
    se_d = float(np.std(diffs, ddof=1) / math.sqrt(max(len(diffs), 1))) if len(diffs) > 1 else 0.0
    ci_lo = mean_d - 1.96 * se_d

    oracle_within, oracle_top1 = [], []
    for i in range(min(n_allplans, n_pairs)):
        best_k = max(res[i].keys(), key=lambda k: res[i][k])
        best_s = res[i][best_k]
        oracle_within.append(1.0 if (best_s - res[i][net_picks[i]]) <= sigma else 0.0)
        oracle_top1.append(1.0 if net_picks[i] == best_k else 0.0)

    n_exec_tot = sum(len(d) for d in exec_ok)
    n_exec_ok = sum(sum(1 for v in d.values() if v) for d in exec_ok)
    pick_counts = {ACTIONS[k]: int(sum(1 for p in net_picks if p == k)) for k in range(N_ACTIONS)}

    return {
        "n_pairs": n_pairs,
        "n_allplans": min(n_allplans, n_pairs),
        "sigma_used": round(float(sigma), 4),
        "mean_diff": round(mean_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "passed_pair_gate": (mean_d >= -0.02) and (ci_lo > -0.04),
        "strict_pair_gate": (mean_d >= 0.0) and (ci_lo > -0.02),
        "heldout_within_sigma": round(float(np.mean(oracle_within)) if oracle_within else 0.0, 4),
        "heldout_top1": round(float(np.mean(oracle_top1)) if oracle_top1 else 0.0, 4),
        "opening_exec_rate": round(n_exec_ok / max(n_exec_tot, 1), 4),
        "net_pick_counts": pick_counts,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="S1 Strategist 8-plan branching trainer & exam")
    ap.add_argument("cmd", choices=("budget", "transfer", "train", "exam"))
    ap.add_argument("--r12", type=float, default=180.0)
    ap.add_argument("--r20", type=float, default=120.0)
    ap.add_argument("--max-minutes", type=float, default=28.0)
    ap.add_argument("--out", default="tmp/step2/s1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--s03-ckpt", default="")
    ap.add_argument("--live-dirs", nargs="*", default=[])
    ap.add_argument("--n-scenes", type=int, default=0, help="Override train scene count (0 = auto from budget)")
    ap.add_argument("--skip-transfer", action="store_true")
    ap.add_argument("--skip-exam", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.cmd == "budget":
        print(json.dumps(compute_s1_budget(args.r12, args.r20, max_minutes=args.max_minutes, n_transfer_scenes=0 if args.skip_transfer else 6), indent=2))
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
        rep = run_transfer_check(6, tac_player, P=P, device=args.device, compile=False)
        (out_dir / "transfer.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "train":
        t_all = time.perf_counter()
        disc = discover_captured_maps()
        print(
            f"[S2] Captured maps: train={disc['train']} exam={disc['exam']} "
            f"with_trees={disc['with_trees']} skipped_forest={disc['skipped_forest']}",
            flush=True,
        )
        bud = compute_s1_budget(
            args.r12, args.r20, max_minutes=args.max_minutes,
            n_transfer_scenes=0 if args.skip_transfer else 6,
        )
        n_train_use = int(args.n_scenes) if args.n_scenes > 0 else int(bud["n_train_scenes"])
        if n_train_use <= 0:
            rep = {"aborted": True, "reason": "empty_budget_n_train_scenes_0", "budget": bud}
            (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(json.dumps(rep, indent=2))
            return

        scenes = generate_s1_scenes(n_train_use, split="train", per_side=12)
        if not scenes:
            rep = {"aborted": True, "reason": "empty_scenes", "budget": bud}
            (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(json.dumps(rep, indent=2))
            return

        # 1. Noise calibration sigma on 16 scenes
        n_noise = min(bud["n_noise_pairs"], len(scenes))
        close_idx = ACTIONS.index("CLOSE_TO_MIDRANGE")
        noise_lists = [[0 if scenes[i]["legal"][0] else close_idx] for i in range(n_noise)]
        na = evaluate_scene_plans(scenes[:n_noise], noise_lists, tac_player, P=P, device=args.device, compile=False, seed_offset=0)
        nb = evaluate_scene_plans(scenes[:n_noise], noise_lists, tac_player, P=P, device=args.device, compile=False, seed_offset=100000)
        ndiffs = [na[i][noise_lists[i][0]] - nb[i][noise_lists[i][0]] for i in range(n_noise)]
        sigma = max(float(np.std(ndiffs, ddof=1) / math.sqrt(2.0)) if len(ndiffs) > 1 else 0.04, 0.01)

        # 2. Astra #5 Transfer check (12x12 vs 20x20)
        transfer_rep = None
        if not args.skip_transfer:
            transfer_rep = run_transfer_check(
                bud["n_transfer_scenes"], tac_player, P=P, device=args.device, sigma=sigma, compile=False
            )

        # 3. Evaluate all legal plans per train scene (verifying LR/LS execution!)
        p_lists = [[k for k, ok in enumerate(s["legal"]) if ok] for s in scenes]
        res, exec_ok = evaluate_scene_plans(
            scenes, p_lists, tac_player, P=P, device=args.device, compile=False, return_exec=True
        )
        X = np.stack([s["features"] for s in scenes], axis=0)
        L = np.asarray([s["legal"] for s in scenes], dtype=bool)
        S_mat = np.full((len(scenes), N_ACTIONS), -1e9, dtype=np.float32)
        n_exec_tot = 0
        n_exec_fail = 0
        for i, (r, eo) in enumerate(zip(res, exec_ok)):
            for k, v in r.items():
                n_exec_tot += 1
                if eo.get(k, True):
                    S_mat[i, k] = v
                else:
                    # Do NOT mislabel an unexecuted LR/LS no-op!
                    L[i, k] = False
                    n_exec_fail += 1

        # 4. Real S0-3 anchor probabilities using post-execution legal mask `L`!
        s03_path = find_s03_checkpoint(args.s03_ckpt)
        if s03_path is None:
            raise FileNotFoundError("S0-3 anchor checkpoint (weights/strategist/s0_3/final.pt) not found!")
        s03_anc = compute_s03_anchor_for_scenes(scenes, s03_path, P=P, device=args.device, legal_override=L)

        # 5. B1 FeatureMask on symmetric reflected training distribution `[X, X_ref]` (matching exact StratBranchNet
        #    training inputs so L<->R anchor/ridge features stay symmetrically alive!)
        b1_info: Dict[str, Any]
        live_rows_all = None
        X_ref_rows = [reflect_s1_sample(X[i], L[i])["x"] for i in range(X.shape[0])]
        X_sym = np.concatenate([X, np.stack(X_ref_rows, axis=0)], axis=0) if X_ref_rows else X
        std_sim = X_sym.std(axis=0)
        b1_mask = std_sim >= 1e-6
        b1_mu = X_sym.mean(axis=0).astype(np.float32)
        if args.live_dirs:
            live_by_b = extract_live_s1_by_battle(args.live_dirs, P.units, max_runs=48)
            if live_by_b:
                b1_res = B1.compute_mask(
                    X_sym, live_by_b, binary_cols=S1_BINARY_COLS, col_names=S1_COL_NAMES
                )
                live_rows_all = np.concatenate(list(live_by_b.values()), axis=0)
                # For pre-battle S1 (1 row per battle): mute dead_sim and genuine persistent OOR on same-scale runs
                # (skip dead_live / binary_drift caused by historical 5v5 drill rosters lacking artillery/fast/tasks)
                n_combined = sum(1 for rn, arr in live_by_b.items() if arr[0, 2] > 0.05)  # own_rng_sh > 5%
                muted_list = []
                for c in b1_res["per_col"]:
                    ci = int(c["col"])
                    if c["reason"] == "dead_sim":
                        b1_mask[ci] = False
                        muted_list.append({"col": ci, "name": c["name"], "reason": "dead_sim"})
                    elif n_combined >= 8 and c["reason"] == "oor_persistent":
                        b1_mask[ci] = False
                        muted_list.append({"col": ci, "name": c["name"], "reason": "oor_persistent"})
                b1_info = {
                    "mode": "sim_vs_live_prebattle",
                    "n_battles": b1_res["n_battles"],
                    "n_combined_live": n_combined,
                    "n_alive": int(b1_mask.sum()),
                    "n_muted": int((~b1_mask).sum()),
                    "muted_cols": muted_list,
                }
            else:
                b1_info = {"mode": "sim_only_empty_live", "n_alive": int(b1_mask.sum()), "n_muted": int((~b1_mask).sum())}
        else:
            b1_info = {"mode": "sim_only", "n_alive": int(b1_mask.sum()), "n_muted": int((~b1_mask).sum())}

        # 6. Train StratBranchNet with real S0-3 anchor + frozen B1 mask
        net, info = train_s1_from_dataset(
            X, L, S_mat, sigma, s03_anchor=s03_anc, b1_mask=b1_mask, b1_mu=b1_mu, device=args.device
        )

        # 7. B1 sim_live_gate + SAVE final.pt & initial train_report.json BEFORE running final held-out exam!
        gate_rep = None
        exam_rep = None
        if not info.get("aborted"):
            if live_rows_all is not None:
                gate_rep = B1.sim_live_gate(net, X, live_rows_all, b1_mask, b1_mu, col_names=S1_COL_NAMES)
            pre_exam_meta = {
                "sigma": float(sigma),
                "s03_ckpt": str(s03_path),
                "budget": bud,
                "transfer": transfer_rep,
                "b1": b1_info,
                "sim_live_gate": gate_rep,
                "train": info,
                "exam": None,
            }
            save_s1_branch(out_dir / "final.pt", net, extra=pre_exam_meta)
            save_s1_branch(out_dir / "s1_branch.pt", net, extra=pre_exam_meta)
            pre_report = {
                "wall_s": round(time.perf_counter() - t_all, 2),
                "sigma": round(float(sigma), 4),
                "s03_ckpt": str(s03_path),
                "opening_exec_total": n_exec_tot,
                "opening_exec_failed": n_exec_fail,
                "budget": bud,
                "transfer": transfer_rep,
                "b1": b1_info,
                "sim_live_gate": gate_rep,
                "train": info,
                "exam": None,
            }
            (out_dir / "train_report.json").write_text(json.dumps(pre_report, indent=2), encoding="utf-8")
            (out_dir / "report.json").write_text(json.dumps(pre_report, indent=2), encoding="utf-8")
            print(f"[S2] Saved final.pt & initial train_report.json ({time.perf_counter() - t_all:.1f}s), running exam...", flush=True)

            if not args.skip_exam:
                exam_rep = run_s1_exam(
                    net, tac_player, n_pairs=bud["n_exam_pairs"], n_allplans=bud["n_exam_allplans"],
                    sigma=sigma, P=P, device=args.device, compile=False
                )
            extra_meta = {
                **pre_exam_meta,
                "exam": exam_rep,
            }
            save_s1_branch(out_dir / "final.pt", net, extra=extra_meta)
            save_s1_branch(out_dir / "s1_branch.pt", net, extra=extra_meta)

        report = {
            "wall_s": round(time.perf_counter() - t_all, 2),
            "captured_maps": disc,
            "sigma": round(float(sigma), 4),
            "s03_ckpt": str(s03_path),
            "opening_exec_total": n_exec_tot,
            "opening_exec_failed": n_exec_fail,
            "budget": bud,
            "transfer": transfer_rep,
            "b1": b1_info,
            "sim_live_gate": gate_rep,
            "train": info,
            "exam": exam_rep,
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "exam":
        ckpt_p = args.ckpt or str(out_dir / "final.pt")
        if not Path(ckpt_p).is_file():
            ckpt_p = str(out_dir / "s1_branch.pt")
        net, ck = restore_s1_branch(ckpt_p, device=args.device)
        sigma = float(ck.get("sigma", (ck.get("train") or {}).get("sigma", 0.04)))
        rep = run_s1_exam(net, tac_player, sigma=sigma, P=P, device=args.device, compile=False)
        (out_dir / "exam_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
