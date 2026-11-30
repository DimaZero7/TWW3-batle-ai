"""O1 Compact 82-Dim Operative Branching Trainer & Exam (Step 2, <= 60 min GPU).

Compact permutation-invariant 82-dim state:
  - 50 macro scalars: battle progress (7) + side forces x2 (16) + geometry (12) + fire (6) + terrain (4) + fact flags (5)
  - 32-dim DeepSets summary: own (up to 20 units x 8 cols -> mean 8 + max 8) + enemy (up to 20 x 8 -> mean 8 + max 8)
  - Network: MLP 82 -> 128 -> 128 -> 7 (~28k params) with frozen B1 FeatureMask(82) buffers.

7 Maneuvers (geometry/fact availability mask ONLY, ZERO script overrides over the net!):
  0: KEEP
  1: HOLD_CREST
  2: ADVANCE_MIDRANGE   (advance to own_rng - 40 m)
  3: ASSAULT_FRONT      (commit melee line LM)
  4: STOP_BRACE         (halt in place L0)
  5: PRESS_BATTERY      (advance/assault directly onto enemy long-range battery)
  6: RETIRE_REVERSE     (step 30 m back onto reverse slope behind crest)

Includes:
  - Astra #3 march-vs-contact horizon pilot (16 states to 180s, scoring 60/120/180s, noise-ties excluded)
  - Branching with common random numbers + '+15s later' hysteresis branch
  - Opus's 'wagging wolf' camper exam (8 scenes x 300s)
  - 24-pair 20x20 held-out exam vs Step 1 Operative (O4) + B1 sim_live_gate
  - Exact live `companion.jsonl` 82-dim feature extractor for end-to-end B1 masking & gating
  - Auto-budgeting from measured `r20` strictly <= 60 min GPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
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
from net.operative import nav as NAV
from net.operative import o4_outranged as O4
from net.strategist import crest as CR
from net.strategist import deploy as SDP
from net.strategist import s1_branch as S1B
from net.tactic import ckpt as TC
from net.tactic import pin as PN
from net.tactic import raw as TR
from sim import battle as sim_battle
from sim import orders as O
from sim import scripts as opponents
from sim import state as S
from sim.params import load as load_params

KIND_O1_BRANCH = "operative_o1_branch_v1"
MANEUVERS = (
    "KEEP",
    "HOLD_CREST",
    "ADVANCE_MIDRANGE",
    "ASSAULT_FRONT",
    "STOP_BRACE",
    "PRESS_BATTERY",
    "RETIRE_REVERSE",
)
N_MANEUVERS = len(MANEUVERS)  # 7
MACRO_DIM = 50
UNIT_COLS = 8
DEEPSETS_DIM = 4 * UNIT_COLS  # 32 (own mean+max + enemy mean+max)
O1_DIM = MACRO_DIM + DEEPSETS_DIM  # 82

# Indices of left/right flank wrap in macro vector (swapped on reflection)
IDX_FLANK_L = 30
IDX_FLANK_R = 31
O1_BINARY_COLS = (1, 2, 3, 4, 6, 45, 46, 47, 48, 49)
O1_DECISION_COLS = (23, 27, 28, 46, 48, 49)
O1_COL_NAMES = (
    # Progress (7): 0..6
    "sec", "doc_hold_crest", "doc_reverse_slope", "doc_close_midrange", "doc_assault",
    "maneuver_age", "had_contact",
    # Own forces (8): 7..14
    "own_inf_sh", "own_rng_sh", "own_art_sh", "own_fast_sh", "own_mon_sh",
    "own_morale", "own_rout_sh", "own_ammo_sh",
    # Enemy forces (8): 15..22
    "en_inf_sh", "en_rng_sh", "en_art_sh", "en_fast_sh", "en_mon_sh",
    "en_morale", "en_rout_sh", "en_ammo_sh",
    # Geometry (12): 23..34
    "front_gap", "width_ratio", "h_diff", "dist_crest", "rng_diff", "d_bat", "bat_cover",
    "flank_l", "flank_r", "widest_hole", "e_close", "e_clump",
    # Fire (6): 35..40
    "dmg_in_own_15", "dmg_in_en_15", "own_fire_sh", "en_fire_sh", "bat_dmg_dealt_30", "bat_dmg_recv_30",
    # Terrain (4): 41..44
    "corr_w", "forest_mid", "slope_u", "rear_edge",
    # Fact flags (5): 45..49
    "any_melee", "outranged", "has_crest", "has_battery", "enemy_near_150",
    # DeepSets (32): 50..81
    *(f"own_ds_mean_{c}" for c in ("inf", "rng", "art", "fast", "mon", "hp", "al", "dh")),
    *(f"own_ds_max_{c}" for c in ("inf", "rng", "art", "fast", "mon", "hp", "al", "dh")),
    *(f"en_ds_mean_{c}" for c in ("inf", "rng", "art", "fast", "mon", "hp", "al", "dh")),
    *(f"en_ds_max_{c}" for c in ("inf", "rng", "art", "fast", "mon", "hp", "al", "dh")),
)
assert len(O1_COL_NAMES) == O1_DIM

_CREST_CACHE: Dict[Tuple[Any, ...], Optional[Tuple[float, float]]] = {}


def find_best_crest_xy(
    map_name: Optional[str],
    own_zone: Optional[Dict[str, float]] = None,
    n_units: int = 10,
) -> Optional[Tuple[float, float]]:
    """Find best friendly ridge crest (x, z) inside `own_zone` via crest.find (cached, pure Python).
    Returns None on flat maps or when no valid ridge exists."""
    if not map_name or map_name == "flat":
        return None
    from net.strategist import s1_ground as SG
    mp_key = str(map_name)
    if not SG.is_synth(mp_key):
        folder = NAV._find_map_folder(mp_key)
        if folder is None:
            return None
        mp_key = folder.name
    if own_zone is None:
        oz, _ = S1B.map_zones(mp_key)
    else:
        oz = own_zone
    ckey = (
        mp_key,
        round(float(oz["x"]), 1), round(float(oz["z"]), 1),
        round(float(oz["b"]), 1), round(float(oz["front"]), 1), round(float(oz["depth"]), 1),
        int(min(max(n_units, 1), 10)),
    )
    if ckey in _CREST_CACHE:
        return _CREST_CACHE[ckey]
    try:
        G = SG.ground(mp_key)
        fd = CR.find(G, oz, ckey[-1])
        cands = fd.get("cands") or []
        res = None
        for c in cands:
            if bool(c.get("valid", False)):
                res = (float(c["x"]), float(c["z"]))
                break
    except Exception:
        res = None
    _CREST_CACHE[ckey] = res
    return res


def _passport_total_ammo(p: Dict[str, Any]) -> float:
    """Total entity starting ammo = per_man_ammo * men0 (matches sim/params.py static['ammo0']!)."""
    m = p.get("missile") or {}
    ammo_pm = float(m.get("ammo") or 0.0)
    if ammo_pm <= 0.0:
        return 0.0
    men0 = float(p.get("men") or (p.get("entity") or {}).get("men") or 1.0)
    return ammo_pm * max(men0, 1.0)


class O1Tracker:
    """Shared per-battle history tracker for BOTH simulator and live companion logs:
    computes exact 15s fire-delta (c35, c36), 30s battery-delta (c39, c40), AND live finite-diff velocity."""

    def __init__(self) -> None:
        self.hist: List[Tuple[float, float, float, float]] = []  # (sec, own_hp_sum, en_hp_sum, bat_hp_sum)
        self.own_n0: int = 0
        self.en_n0: int = 0
        self.bat_n0: int = 0
        self.prev_sec: Optional[float] = None
        self.prev_pos: Dict[str, Tuple[float, float, bool, bool]] = {}

    def clone(self) -> "O1Tracker":
        t = O1Tracker()
        t.hist = list(self.hist)
        t.own_n0, t.en_n0, t.bat_n0 = self.own_n0, self.en_n0, self.bat_n0
        t.prev_sec = self.prev_sec
        t.prev_pos = dict(self.prev_pos)
        return t

    def velocity_for(self, uid: str, x: float, z: float, mv: bool, melee: bool, alive: bool, sec: float) -> Tuple[float, float]:
        """Compute finite-difference (vx, vz) matching bridge/companion/unit_input.py:121-125."""
        if self.prev_sec is None or sec <= self.prev_sec or uid not in self.prev_pos or not alive:
            return 0.0, 0.0
        px, pz, pmv, pm = self.prev_pos[uid]
        if (not mv and not pmv) or (melee and pm):
            return 0.0, 0.0
        dt = max(sec - self.prev_sec, 1e-3)
        vx = max(-25.0, min(25.0, (x - px) / dt))
        vz = max(-25.0, min(25.0, (z - pz) / dt))
        return vx, vz

    def commit_positions(self, sec: float, pos_map: Dict[str, Tuple[float, float, bool, bool]]) -> None:
        if self.prev_sec is None or sec > self.prev_sec:
            self.prev_sec = float(sec)
            self.prev_pos = dict(pos_map)

    def fire_deltas(
        self,
        sec: float,
        own_units: List[Dict[str, float]],
        en_units: List[Dict[str, float]],
    ) -> Tuple[float, float, float, float]:
        """Record current HP sums and return (dmg_in_own_15, dmg_in_en_15, bat_dmg_dealt_30, bat_dmg_recv_30)."""
        own_hp = sum(max(0.0, min(1.0, u["hp"])) for u in own_units if u["alive"])
        en_hp = sum(max(0.0, min(1.0, u["hp"])) for u in en_units if u["alive"])
        bats = [u for u in en_units if u["alive"] and u["rng"] >= 200.0]
        bat_hp = sum(max(0.0, min(1.0, u["hp"])) for u in bats)
        if self.own_n0 == 0 and own_units:
            self.own_n0 = max(len(own_units), 1)
        if self.en_n0 == 0 and en_units:
            self.en_n0 = max(len(en_units), 1)
        if self.bat_n0 == 0 and bats:
            self.bat_n0 = max(len(bats), 1)

        if not self.hist or sec > self.hist[-1][0] + 1e-6:
            self.hist.append((float(sec), own_hp, en_hp, bat_hp))
        elif abs(sec - self.hist[-1][0]) <= 1e-6:
            self.hist[-1] = (float(sec), own_hp, en_hp, bat_hp)
        # Keep last 45s of history
        cutoff = float(sec) - 45.0
        while len(self.hist) > 2 and self.hist[0][0] < cutoff and self.hist[1][0] <= float(sec) - 30.0:
            self.hist.pop(0)

        def _ref_at(target_s: float) -> Tuple[float, float, float, float]:
            best = self.hist[0]
            for entry in self.hist:
                if entry[0] <= target_s + 1e-6:
                    best = entry
                else:
                    break
            return best

        _, o15, e15, _ = _ref_at(float(sec) - 15.0)
        _, o30, _, b30 = _ref_at(float(sec) - 30.0)
        dmg_own_15 = max(0.0, min(1.0, (o15 - own_hp) / max(self.own_n0, 1)))
        dmg_en_15 = max(0.0, min(1.0, (e15 - en_hp) / max(self.en_n0, 1)))
        bat_dealt_30 = max(0.0, min(1.0, (b30 - bat_hp) / max(self.bat_n0, 1))) if self.bat_n0 > 0 else 0.0
        bat_recv_30 = max(0.0, min(1.0, (o30 - own_hp) / max(self.own_n0, 1))) if len(bats) > 0 else 0.0
        return dmg_own_15, dmg_en_15, bat_dealt_30, bat_recv_30


def _unit_class_5(caste: str, rng: float, run: float, is_lord: bool, large: bool) -> int:
    """5-way unit class index: 0=infantry, 1=ranged, 2=artillery, 3=fast, 4=monster/lord."""
    if is_lord or caste in ("lord", "monster", "monstrous_infantry", "monstrous_cavalry"):
        return 4
    if caste == "warmachine" or rng >= 250.0:
        return 2
    if caste == "missile_infantry" or rng > 0.0:
        return 1
    if run >= 6.5 or caste in ("cavalry", "war_beast", "chariot"):
        return 3
    return 4 if large else 0


def _deepsets_pool_8(rows: List[List[float]]) -> np.ndarray:
    """Permutation-invariant mean(8) + max(8) = 16 dims over up to 20 unit rows of 8 cols."""
    if not rows:
        return np.zeros(2 * UNIT_COLS, dtype=np.float32)
    arr = np.asarray(rows[:20], dtype=np.float32)
    return np.concatenate([arr.mean(axis=0), arr.max(axis=0)], axis=0)


def _build_o1_vector(
    *,
    sec: float,
    doctrine: str,
    maneuver_age: float,
    had_contact: bool,
    own_units: List[Dict[str, float]],
    en_units: List[Dict[str, float]],
    crest_xy: Optional[Tuple[float, float]] = None,
    nav_map: Optional[NAV.NavMap] = None,
    dmg_in_own_15: float = 0.0,
    dmg_in_en_15: float = 0.0,
    bat_dmg_dealt_30: float = 0.0,
    bat_dmg_recv_30: float = 0.0,
    map_half: float = 512.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Shared pure-NumPy 82-dim O1 feature builder used identically by simulator rollouts AND live companion logs!

    Each unit dict in `own_units`/`en_units` has:
      x, z, vx, vz, hp, mp, alive, routing, melee, firing, ammo_frac, rng, run, cls5 (0..4), height, cost
    Returns `(feat_82 [82] float32, facts dict for geometry-only legal mask)`.
    """
    # 1. Progress (7)
    doc_oh = [1.0 if doctrine == d else 0.0 for d in BP.DOCTRINES]
    prog = [min(sec / 600.0, 2.0), *doc_oh, min(maneuver_age / 60.0, 5.0), 1.0 if had_contact else 0.0]

    def _side_stats(units: List[Dict[str, float]]):
        cls_hp = [0.0] * 5
        tot_hp = 0.0
        n_alive = 0
        n_rout = 0
        morales_m, morales_all = [], []
        ammo_vals = []
        sh_n = 0
        sh_fire = 0
        rngs = []
        bat_pts = []
        for u in units:
            if not u["alive"]:
                continue
            n_alive += 1
            hp_w = max(0.0, min(1.0, u["hp"]))
            tot_hp += hp_w
            cls_hp[int(u["cls5"])] += hp_w
            if u["routing"]:
                n_rout += 1
            else:
                morales_all.append(u["mp"])
                if u["melee"]:
                    morales_m.append(u["mp"])
                if u["rng"] > 0.0:
                    sh_n += 1
                    ammo_vals.append(u["ammo_frac"])
                    if u["ammo_frac"] > 0.0:
                        rngs.append(u["rng"])
                        if u["rng"] >= 200.0:
                            bat_pts.append((u["x"], u["z"], u["rng"]))
                    if u["firing"]:
                        sh_fire += 1
        denom = max(tot_hp, 1e-6)
        shares = [v / denom for v in cls_hp]
        mor = float(np.mean(morales_m)) if morales_m else (float(np.mean(morales_all)) if morales_all else 0.0)
        rout_sh = n_rout / max(n_alive, 1)
        ammo_sh = float(np.mean(ammo_vals)) if ammo_vals else 0.0
        fire_sh = sh_fire / max(sh_n, 1)
        return (
            shares + [mor, rout_sh, ammo_sh],
            fire_sh,
            min(rngs) if rngs else 0.0,
            max(rngs) if rngs else 0.0,
            sh_n,
            bat_pts,
        )

    o_vec, o_fire_sh, o_erng, o_mrng, o_sh_n, _ = _side_stats(own_units)
    e_vec, e_fire_sh, e_erng, e_mrng, e_sh_n, e_bats = _side_stats(en_units)
    forces = o_vec + e_vec  # 16

    # Standing non-routing centroids & axis u = C -> Ec
    o_st = [u for u in own_units if u["alive"] and not u["routing"]]
    e_st = [u for u in en_units if u["alive"] and not u["routing"]]
    if o_st:
        cx = float(np.mean([u["x"] for u in o_st]))
        cz = float(np.mean([u["z"] for u in o_st]))
        hc = float(np.mean([u["height"] for u in o_st]))
    else:
        cx = cz = hc = 0.0
    if e_st:
        ex = float(np.mean([u["x"] for u in e_st]))
        ez = float(np.mean([u["z"] for u in e_st]))
        he = float(np.mean([u["height"] for u in e_st]))
    else:
        ex, ez, he = cx + 100.0, cz, hc

    dx, dz = ex - cx, ez - cz
    dist_ce = max(math.hypot(dx, dz), 1e-3)
    ux, uz = dx / dist_ce, dz / dist_ce
    rx, rz = uz, -ux  # right vector perpendicular to u

    def _proj(us):
        al = [(u["x"] - cx) * ux + (u["z"] - cz) * uz for u in us]
        la = [(u["x"] - cx) * rx + (u["z"] - cz) * rz for u in us]
        return al, la

    o_al, o_la = _proj(o_st) if o_st else ([0.0], [0.0])
    e_al, e_la = _proj(e_st) if e_st else ([dist_ce], [0.0])

    front_gap = min(e_al) - max(o_al)
    o_width = max(max(o_la) - min(o_la), 10.0)
    e_width = max(max(e_la) - min(e_la), 10.0)
    width_ratio = min(o_width / e_width, 3.0)
    h_diff = (hc - he) / 10.0
    dist_crest = math.hypot(cx - crest_xy[0], cz - crest_xy[1]) / 50.0 if crest_xy is not None else 0.0
    rng_diff = (e_mrng - o_erng) / 100.0

    # Battery geometry
    has_battery = len(e_bats) > 0
    if has_battery:
        d_bat = min(math.hypot(bx - cx, bz - cz) / max(br, 1.0) for bx, bz, br in e_bats)
        bx0, bz0, _ = min(e_bats, key=lambda t: math.hypot(t[0] - cx, t[1] - cz))
        if nav_map is not None and nav_map.has_terrain:
            # Crest occlusion proxy: mid-point height above line-of-sight between own center & battery
            mx, mz = 0.5 * (cx + bx0), 0.5 * (cz + bz0)
            h_mid = nav_map.height_at(mx, mz)
            h_bat = nav_map.height_at(bx0, bz0)
            bat_cover = max(0.0, min(1.0, (h_mid - 0.5 * (hc + h_bat)) / 8.0))
        else:
            bat_cover = 0.0
    else:
        d_bat = 2.0
        bat_cover = 0.0

    flank_l = (min(o_la) - min(e_la)) / 100.0
    flank_r = (max(e_la) - max(o_la)) / 100.0

    # Widest hole in own front line
    s_sorted = sorted(o_la)
    widest_hole = max((b - a for a, b in zip(s_sorted, s_sorted[1:])), default=0.0) / 50.0

    # Enemy closing speed along -u and enemy clumping density
    if e_st:
        e_close = float(np.mean([-(u["vx"] * ux + u["vz"] * uz) for u in e_st])) / 5.0
        e_spread = max(float(np.std(e_al) + np.std(e_la)), 10.0)
        e_clump = min(len(e_st) / e_spread * 10.0, 3.0)
    else:
        e_close = 0.0
        e_clump = 0.0

    geom = [
        front_gap / 300.0, width_ratio, h_diff, dist_crest, rng_diff, d_bat, bat_cover,
        flank_l, flank_r, widest_hole, e_close, e_clump,
    ]
    assert len(geom) == 12

    # Fire (6)
    fire = [dmg_in_own_15, dmg_in_en_15, o_fire_sh, e_fire_sh, bat_dmg_dealt_30, bat_dmg_recv_30]

    # Terrain (4): corridor width, forest between lines, slope along u, rear margin to map edge
    if nav_map is not None and nav_map.has_terrain:
        h_deg = math.degrees(math.atan2(ux, uz)) % 360.0
        cst = nav_map.corridor_stats((cx, cz), (ex, ez), h_deg, half_w=90.0, n_rays=5, step_m=15.0)
        corr_w = max(0.0, 1.0 - cst["bisect_frac"]) * 1.8
        h_ahead = nav_map.height_at(cx + 40.0 * ux, cz + 40.0 * uz)
        slope_u = (h_ahead - hc) / 40.0
    else:
        corr_w = 1.8
        slope_u = 0.0
    forest_mid = 0.0
    rear_edge = min(map_half - abs(cx - 40.0 * ux), map_half - abs(cz - 40.0 * uz)) / 200.0
    terr = [corr_w, forest_mid, slope_u, max(0.0, rear_edge)]

    # Fact flags (5)
    any_melee = any(u["melee"] for u in o_st)
    outranged = (e_mrng >= 200.0) and (e_mrng >= o_erng + 40.0)
    has_crest = crest_xy is not None
    enemy_near_150 = front_gap <= 150.0
    flags = [
        1.0 if any_melee else 0.0,
        1.0 if outranged else 0.0,
        1.0 if has_crest else 0.0,
        1.0 if has_battery else 0.0,
        1.0 if enemy_near_150 else 0.0,
    ]

    macro = np.asarray(prog + forces + geom + fire + terr + flags, dtype=np.float32)
    assert macro.shape == (MACRO_DIM,), f"Expected {MACRO_DIM}, got {macro.shape}"

    # DeepSets unit summaries (32 = 16 own + 16 enemy)
    def _unit_rows(us):
        out = []
        for u in us:
            if not u["alive"]:
                continue
            oh = [1.0 if int(u["cls5"]) == c else 0.0 for c in range(5)]
            al = ((u["x"] - cx) * ux + (u["z"] - cz) * uz) / 200.0
            dh = (u["height"] - hc) / 10.0
            hp_c = max(0.0, min(1.0, float(u["hp"])))
            out.append(oh + [hp_c, al, dh])
        return out

    ds = np.concatenate([_deepsets_pool_8(_unit_rows(own_units)), _deepsets_pool_8(_unit_rows(en_units))], axis=0)
    feat = np.concatenate([macro, ds], axis=0).astype(np.float32)
    assert feat.shape == (O1_DIM,), f"Expected {O1_DIM}, got {feat.shape}"

    bat_centroid = None
    if has_battery:
        bat_centroid = (
            float(np.mean([bx for bx, _, _ in e_bats])),
            float(np.mean([bz for _, bz, _ in e_bats])),
        )

    facts = {
        "melee": any_melee,
        "has_crest": has_crest,
        "has_battery": has_battery,
        "enemy_near_150": enemy_near_150,
        "own_ranged_n": o_sh_n,
        "own_eff_rng": o_erng,
        "enemy_max_rng": e_mrng,
        "outranged": outranged,
        "front_gap": front_gap,
        "slope_u": slope_u,
        "h_diff": h_diff * 10.0,
        "crest_xy": crest_xy,
        "cx": cx, "cz": cz, "ex": ex, "ez": ez, "ux": ux, "uz": uz,
        "battery_pos": bat_centroid,
    }
    return feat, facts


def legal_o1_maneuvers(facts: Dict[str, Any]) -> List[bool]:
    """Geometry/fact availability mask over the 7 O1 maneuvers (ZERO tactical heuristics/overrides!)."""
    melee = bool(facts.get("melee", False))
    has_crest = bool(facts.get("has_crest", False))
    has_bat = bool(facts.get("has_battery", False))
    near_150 = bool(facts.get("enemy_near_150", False))
    has_rng = int(facts.get("own_ranged_n", 0)) > 0
    return [
        True,                                 # 0: KEEP
        has_crest and (not melee),            # 1: HOLD_CREST
        has_rng and (not melee),              # 2: ADVANCE_MIDRANGE
        not melee,                            # 3: ASSAULT_FRONT
        near_150 and (not melee),             # 4: STOP_BRACE
        has_bat and (not melee),              # 5: PRESS_BATTERY
        has_crest and (not melee),            # 6: RETIRE_REVERSE
    ]


def reflect_o1_features(x: np.ndarray) -> np.ndarray:
    """Left-right reflection of 82-dim O1 features: swaps left/right flank wrap."""
    xr = np.asarray(x, dtype=np.float32).copy()
    xr[..., IDX_FLANK_L], xr[..., IDX_FLANK_R] = x[..., IDX_FLANK_R].copy(), x[..., IDX_FLANK_L].copy()
    return xr


def extract_o1_from_sim(
    st: S.State,
    ctrl: BR.StackController,
    b: int,
    *,
    doctrine: str = "HOLD_CREST",
    maneuver_age: float = 0.0,
    had_contact: bool = False,
    crest_xy: Optional[Tuple[float, float]] = None,
    tracker: Optional[O1Tracker] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract 82-dim O1 feature vector from simulator `(State, StackController)` for battle `b`
    with exact 1:1 sim-vs-live parity (clamped hp/mp, unified alive/routing/ammo/large/map_half, real fire deltas)."""
    u = st.u
    P = ctrl.P
    nav_map = ctrl.level.nav[b] if b < len(ctrl.level.nav) else None
    own_u, en_u = [], []
    N = st.N
    for i in range(N):
        sd = int(u["side"][b, i].item())
        if sd not in (1, 2):
            continue
        if sd == 2 and not bool(u["vis"][b, i].item()):
            continue
        key = st.keys[b][i] if i < len(st.keys[b]) else ""
        p = P.units.get(key) or {}
        caste = str(p.get("caste") or "")
        rng = float(u["range"][b, i].item())
        run = float(u["run"][b, i].item())
        is_lord = bool(u["lord"][b, i].item())
        large = bool(u["large"][b, i].item())
        x_i = float(u["x"][b, i].item())
        z_i = float(u["z"][b, i].item())
        h_i = nav_map.height_at(x_i, z_i) if (nav_map is not None and nav_map.has_terrain) else 0.0
        ammo0 = float(u["ammo0"][b, i].item())
        hp_i = max(0.0, min(1.0, float(u["hp"][b, i].item())))
        mp_i = max(0.0, min(1.0, float(u["mp"][b, i].item())))
        men_i = float(u["men"][b, i].item())
        rec = {
            "x": x_i, "z": z_i,
            "vx": float(u["vx"][b, i].item()), "vz": float(u["vz"][b, i].item()),
            "hp": hp_i, "mp": mp_i,
            "alive": (men_i > 0.0) and (hp_i > 0.0) and (not bool(u["gone"][b, i].item())),
            "routing": bool(u["r"][b, i].item()),
            "melee": bool(u["m"][b, i].item()),
            "firing": bool(u["fire"][b, i].item()),
            "ammo_frac": min(1.0, max(0.0, float(u["a"][b, i].item()) / ammo0)) if ammo0 > 0.0 else 0.0,
            "rng": rng, "run": run,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(u["cost"][b, i].item()),
        }
        (own_u if sd == 1 else en_u).append(rec)

    dmg_o15 = dmg_e15 = bat_d30 = bat_r30 = 0.0
    if tracker is not None:
        dmg_o15, dmg_e15, bat_d30, bat_r30 = tracker.fire_deltas(float(ctrl.sec), own_u, en_u)
    map_half = float(nav_map.map_half) if nav_map is not None else 512.0

    return _build_o1_vector(
        sec=float(ctrl.sec),
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact,
        own_units=own_u,
        en_units=en_u,
        crest_xy=crest_xy,
        nav_map=nav_map,
        dmg_in_own_15=dmg_o15,
        dmg_in_en_15=dmg_e15,
        bat_dmg_dealt_30=bat_d30,
        bat_dmg_recv_30=bat_r30,
        map_half=map_half,
    )


def extract_o1_from_live_doc(
    doc: Dict[str, Any],
    passports: Dict[str, Any],
    *,
    sec: Optional[float] = None,
    doctrine: str = "HOLD_CREST",
    maneuver_age: float = 0.0,
    had_contact: bool = False,
    crest_xy: Optional[Tuple[float, float]] = None,
    nav_map: Optional[NAV.NavMap] = None,
    tracker: Optional[O1Tracker] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract the EXACT same 82-dim O1 feature vector from a live WH3 `companion.jsonl` `chain.doc`!"""
    if nav_map is None and doc.get("map"):
        nav_map = NAV.load_nav_map(doc.get("map"))
    t_s = float(sec) if sec is not None else float(doc.get("t", 0.0)) / 1000.0
    own_u, en_u = [], []
    pos_map: Dict[str, Tuple[float, float, bool, bool]] = {}
    for idx_u, u in enumerate(doc.get("units") or []):
        sd = int(u.get("side", 0))
        if sd not in (1, 2):
            continue
        if sd == 2 and not bool(u.get("v", True)):
            continue
        key = str(u.get("key") or "")
        p = passports.get(key) or {}
        caste = str(p.get("caste") or "")
        rng = float((p.get("missile") or {}).get("range_m") or 0.0)
        run = float((p.get("speed") or {}).get("run") or 0.0)
        ammo0 = _passport_total_ammo(p)
        uid = str(u.get("n") or f"u_{sd}_{idx_u}")
        is_lord = uid.endswith("_lord") or caste == "lord"
        large = str(p.get("size") or "small") != "small"
        x_i, z_i = float(u.get("x", 0.0)), float(u.get("z", 0.0))
        h_i = nav_map.height_at(x_i, z_i) if (nav_map is not None and nav_map.has_terrain) else 0.0
        men = float(u.get("men", 0.0))
        hp_i = max(0.0, min(1.0, float(u.get("hp", 0.0))))
        mp_i = max(0.0, min(1.0, float(u.get("mp", 1.0))))
        alive_i = (men > 0.0) and (hp_i > 0.0)
        mv_i = bool(u.get("mv", False))
        melee_i = bool(u.get("m", False))
        if "vx" in u and "vz" in u:
            vx_i, vz_i = float(u["vx"]), float(u["vz"])
        elif tracker is not None:
            vx_i, vz_i = tracker.velocity_for(uid, x_i, z_i, mv_i, melee_i, alive_i, t_s)
        else:
            vx_i, vz_i = 0.0, 0.0
        pos_map[uid] = (x_i, z_i, mv_i, melee_i)
        a_val = float(u.get("a", 0.0))
        rec = {
            "x": x_i, "z": z_i,
            "vx": vx_i, "vz": vz_i,
            "hp": hp_i, "mp": mp_i,
            "alive": alive_i,
            "routing": bool(u.get("r", False)) or bool(u.get("s", False)),
            "melee": melee_i,
            "firing": bool(u.get("fire", False)),
            "ammo_frac": min(1.0, max(0.0, a_val / ammo0)) if ammo0 > 0.0 else 0.0,
            "rng": rng, "run": run,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(p.get("cost") or 500.0),
        }
        (own_u if sd == 1 else en_u).append(rec)

    dmg_o15 = dmg_e15 = bat_d30 = bat_r30 = 0.0
    if tracker is not None:
        tracker.commit_positions(t_s, pos_map)
        dmg_o15, dmg_e15, bat_d30, bat_r30 = tracker.fire_deltas(t_s, own_u, en_u)
    map_half = float(nav_map.map_half) if nav_map is not None else 512.0

    return _build_o1_vector(
        sec=t_s,
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact,
        own_units=own_u,
        en_units=en_u,
        crest_xy=crest_xy,
        nav_map=nav_map,
        dmg_in_own_15=dmg_o15,
        dmg_in_en_15=dmg_e15,
        bat_dmg_dealt_30=bat_d30,
        bat_dmg_recv_30=bat_r30,
        map_half=map_half,
    )


def extract_live_o1_by_battle(
    runs_dirs: Any,
    passports: Dict[str, Any],
    *,
    run_names: Optional[Sequence[str]] = None,
    max_runs: int = 48,
    prefer_combined_arms: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract live 82-dim O1 feature matrices grouped by battle from `companion.jsonl` runs
    with real doctrine, maneuver_age, crest_xy, finite-difference velocities, and fire deltas.
    When `prefer_combined_arms=True` and real >=10-unit combined-arms runs exist in `runs_dirs`,
    uses those runs (avoiding skew from historical 5v5 pure-melee drills that had zero ranged/artillery)."""
    docs_by_run = B1.load_live_companion_docs(
        runs_dirs, run_names=run_names, max_runs=None if prefer_combined_arms else max_runs, stratify=not prefer_combined_arms
    )
    if prefer_combined_arms and run_names is None and docs_by_run:
        combined = {}
        for rn, tks in docs_by_run.items():
            if not tks:
                continue
            us = tks[0]["doc"].get("units") or []
            n1 = sum(1 for u in us if int(u.get("side", 0)) == 1)
            if n1 >= 10:
                combined[rn] = tks
        if len(combined) >= 2:
            docs_by_run = combined
        elif len(docs_by_run) > max_runs:
            keys = list(docs_by_run.keys())
            idxs = np.linspace(0, len(keys) - 1, max_runs, dtype=int).tolist()
            docs_by_run = {keys[i]: docs_by_run[keys[i]] for i in dict.fromkeys(idxs)}
    out: Dict[str, np.ndarray] = {}
    nav_cache: Dict[str, Any] = {}
    for run_name, ticks in docs_by_run.items():
        if not ticks:
            continue
        rows: List[np.ndarray] = []
        had_contact = False
        last_m_t = 0.0
        tracker = O1Tracker()
        # Infer doctrine + crest_xy from start BattlePlan or tick-0 doc
        doc0 = ticks[0]["doc"]
        mp0 = doc0.get("map")
        start0 = ticks[0].get("start") or {}
        bp0 = start0.get("battle_plan") if isinstance(start0, dict) else None
        if isinstance(bp0, dict) and bp0.get("doctrine") in BP.DOCTRINES:
            doctrine = str(bp0["doctrine"])
        else:
            u0 = doc0.get("units") or []
            own0 = [u for u in u0 if int(u.get("side", 0)) == 1]
            en0 = [u for u in u0 if int(u.get("side", 0)) == 2]
            task0 = "destroy" if int(doc0.get("attacker", 2)) == 1 else "hold"
            doctrine = BP.assess_battle_plan(own0, en0, passports, task=task0).doctrine
        crest_xy = None
        if isinstance(bp0, dict) and isinstance(bp0.get("crest_xy"), (list, tuple)) and len(bp0["crest_xy"]) >= 2:
            crest_xy = (float(bp0["crest_xy"][0]), float(bp0["crest_xy"][1]))
        else:
            n_own0 = sum(1 for u in (doc0.get("units") or []) if int(u.get("side", 0)) == 1)
            crest_xy = find_best_crest_xy(mp0, n_units=max(n_own0 - 1, 1))

        for tk in ticks:
            doc = tk["doc"]
            mp = doc.get("map")
            if mp not in nav_cache:
                nav_cache[mp] = NAV.load_nav_map(mp) if mp else None
            op_notes = tk.get("op") or []
            for note in op_notes:
                if isinstance(note, dict):
                    if note.get("plan_doctrine") in BP.DOCTRINES:
                        doctrine = str(note["plan_doctrine"])
                    ep = note.get("exec_ptr", note.get("ptr"))
                    if ep not in (None, "KEEP"):
                        last_m_t = float(note.get("sec", tk["sec"]))
            vec, facts = extract_o1_from_live_doc(
                doc,
                passports,
                sec=tk["sec"],
                doctrine=doctrine,
                maneuver_age=max(0.0, float(tk["sec"]) - last_m_t),
                had_contact=had_contact,
                crest_xy=crest_xy,
                nav_map=nav_cache[mp],
                tracker=tracker,
            )
            had_contact = had_contact or bool(facts["melee"])
            rows.append(vec)
        if rows:
            out[run_name] = np.stack(rows, axis=0)
    return out


# ------------------------------------------------------------------ Pure-geometry maneuver executor (ZERO overrides!)

def _battery_fc(fc: Dict[str, Any], battery_pos: Tuple[float, float]) -> Dict[str, Any]:
    """Build a battery-directed copy of `fc` whose target centroid `Ec` and axis `u/h` point directly
    at the enemy long-range battery cluster (making PRESS_BATTERY geometrically distinct from ASSAULT_FRONT!)."""
    fc_bat = dict(fc)
    cx, cz = float(fc["C"][0]), float(fc["C"][1])
    bx, bz = float(battery_pos[0]), float(battery_pos[1])
    dx, dz = bx - cx, bz - cz
    dist = max(math.hypot(dx, dz), 1e-3)
    ux, uz = dx / dist, dz / dist
    h_deg = math.degrees(math.atan2(ux, uz)) % 360.0
    fc_bat["Ec"] = (bx, bz)
    fc_bat["u"] = (ux, uz)
    fc_bat["h"] = h_deg
    fc_bat["e_front_E"] = 0.0
    fc_bat["e_cmin_E"] = 0.0
    return fc_bat


def apply_o1_maneuver(
    ctrl: BR.StackController,
    st: S.State,
    raw: torch.Tensor,
    b: int,
    maneuver_idx: int,
    facts: Dict[str, Any],
    sec: int,
) -> bool:
    """Turn O1 maneuver index (0..6) into a zone update via `ctrl.level` — pure geometry, ZERO tactical overrides.
    All 7 maneuvers are strictly distinct:
      0 KEEP            : no-op (returns False)
      1 HOLD_CREST      : LS to crest_xy facing enemy (verb='hold')
      2 ADVANCE_MIDRANGE: LR to max(45, own_eff_rng - 40) from main enemy front (verb='hold')
      3 ASSAULT_FRONT   : LM (verb='destroy', gap=0) onto main enemy cluster fc
      4 STOP_BRACE      : L0 halt in place (verb='hold')
      5 PRESS_BATTERY   : LR (verb='hold', gap=30m) directed specifically at enemy battery cluster fc_bat
      6 RETIRE_REVERSE  : LS 30m behind crest_xy on reverse slope (verb='hold')
    Returns True ONLY when a zone update actually executed (NEVER sets moved_t on a melee/unseen/missing no-op!)."""
    name = MANEUVERS[int(maneuver_idx)]
    if name == "KEEP":
        return False
    f = ctrl.level.facts(ctrl.wrap, raw, ctrl.setup.card, b, sec)
    if f is None or f["melee"]:
        return False
    f4 = O4.enrich_facts_o4(ctrl.level, ctrl.wrap, raw, ctrl.setup.card, b, f)
    g = ctrl.level.geo
    g.blocked = ctrl.level.blocked[b]
    g.nav = ctrl.level.nav[b]
    fc = f4["fc"]

    if name == "ADVANCE_MIDRANGE":
        own_rng = float(facts.get("own_eff_rng", 145.0)) or 145.0
        gap_m = max(45.0, own_rng - 40.0)
        f4["lr"] = g._line(ctrl.wrap, fc, b, gap_m, mode="LR", own_rng=own_rng)
        ctrl.level.apply(ctrl.wrap, raw, b, "LR", f4, ctrl.units, sec)
    elif name == "ASSAULT_FRONT":
        f4.pop("lm", None)
        ctrl.level.apply(ctrl.wrap, raw, b, "LM", f4, ctrl.units, sec)
    elif name == "STOP_BRACE":
        ctrl.level.apply(ctrl.wrap, raw, b, "L0", f4, ctrl.units, sec)
    elif name == "PRESS_BATTERY":
        bpos = facts.get("battery_pos")
        if bpos is None:
            return False
        fc_bat = _battery_fc(fc, bpos)
        own_rng = float(facts.get("own_eff_rng", 0.0))
        f4["lr"] = g._line(ctrl.wrap, fc_bat, b, 30.0, mode="LR", own_rng=own_rng)
        ctrl.level.apply(ctrl.wrap, raw, b, "LR", f4, ctrl.units, sec)
    elif name == "HOLD_CREST":
        cxy = facts.get("crest_xy")
        if cxy is None:
            return False
        h_deg = math.degrees(math.atan2(facts["ex"] - cxy[0], facts["ez"] - cxy[1])) % 360.0
        f4["ls"] = (float(cxy[0]), float(cxy[1]), h_deg)
        ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec)
    elif name == "RETIRE_REVERSE":
        cxy = facts.get("crest_xy")
        if cxy is None:
            return False
        h_deg = math.degrees(math.atan2(facts["ex"] - cxy[0], facts["ez"] - cxy[1])) % 360.0
        rx, rz = SDP.reverse_slope_shift(cxy[0], cxy[1], h_deg, back_m=BP.REVERSE_SLOPE_BACK_M)
        f4["ls"] = (float(rx), float(rz), h_deg)
        ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec)
    else:
        return False

    ctrl.moved_t[b] = True
    return True


# ------------------------------------------------------------------ O1 Network (~28k params)

class OpBranchNet(nn.Module):
    """Compact 82 -> 128 -> 128 -> 7 MLP (~28k params) with frozen B1 FeatureMask buffers."""

    def __init__(self, in_dim: int = O1_DIM, hidden: int = 128, n_actions: int = N_MANEUVERS):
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

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_o1_branch(path: str | Path, net: OpBranchNet, extra: Optional[Dict[str, Any]] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".part"
    with open(tmp, "wb") as fh:
        torch.save({"kind": KIND_O1_BRANCH, "in_dim": net.in_dim, "n_actions": net.n_actions,
                    "net": net.state_dict(), **(extra or {})}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(p))


def restore_o1_branch(path: str | Path, device: str = "cpu") -> Tuple[OpBranchNet, Dict[str, Any]]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    if ck.get("kind") != KIND_O1_BRANCH:
        raise ValueError(f"Expected {KIND_O1_BRANCH}, got {ck.get('kind')!r}")
    net = OpBranchNet(in_dim=int(ck["in_dim"]), n_actions=int(ck["n_actions"])).to(device)
    net.load_state_dict(ck["net"])
    return net, ck


# ------------------------------------------------------------------ Auto-Budget (Astra #2)

def compute_o1_budget(
    r20: float,
    *,
    H: int = 60,
    max_minutes: float = 60.0,
    calib_min: float = 2.0,
    distill_min: float = 2.0,
    avg_branches: float = 5.0,
    n_pilot: int = 16,
    n_exam_pairs: int = 24,
    n_exam_branch_states: int = 32,
    n_wolf_scenes: int = 8,
) -> Dict[str, Any]:
    """Compute exact O1 base/branch/DAgger counts from measured `r20` strictly <= `max_minutes` (60 min GPU)."""
    r20 = max(float(r20), 1.0)
    pilot_min = (n_pilot * avg_branches * 180.0) / r20 / 60.0
    wolf_min = (n_wolf_scenes * 300.0) / r20 / 60.0
    exam_pairs_min = (n_exam_pairs * 2 * 420.0) / r20 / 60.0
    exam_br_min = (n_exam_branch_states * avg_branches * H) / r20 / 60.0
    exam_min = wolf_min + exam_pairs_min + exam_br_min

    fixed_min = calib_min + distill_min + pilot_min + exam_min
    rem_min = max(0.0, max_minutes - fixed_min)

    # Full Opus nominal: 36 base (300s) + 144 branch states (5xH) + 24 DAgger (300s) + 80 DAgger states (5xH)
    nom_base_s = 36 * 300.0
    nom_br_s = 144 * avg_branches * H
    nom_dag_play_s = 24 * 300.0
    nom_dag_br_s = 80 * avg_branches * H
    nom_total_min = (nom_base_s + nom_br_s + nom_dag_play_s + nom_dag_br_s) / r20 / 60.0

    scale = min(1.0, rem_min / max(nom_total_min, 1e-6))
    n_base_battles = max(4, int(math.floor(36 * scale))) if scale > 0.0 else 0
    n_branch_states = min(n_base_battles * 4, int(math.floor(144 * scale)))
    n_dagger_battles = max(0, int(math.floor(24 * scale)))
    n_dagger_states = min(n_dagger_battles * 4, int(math.floor(80 * scale)))

    base_min = (n_base_battles * 300.0) / r20 / 60.0
    branch_min = (n_branch_states * avg_branches * H) / r20 / 60.0
    dagger_min = (n_dagger_battles * 300.0 + n_dagger_states * avg_branches * H) / r20 / 60.0
    total_min = fixed_min + base_min + branch_min + dagger_min

    return {
        "r20": round(r20, 2),
        "H": int(H),
        "max_minutes": max_minutes,
        "scale": round(scale, 4),
        "n_base_battles": n_base_battles,
        "n_branch_states": n_branch_states,
        "n_dagger_battles": n_dagger_battles,
        "n_dagger_states": n_dagger_states,
        "calib_min": round(calib_min, 2),
        "pilot_min": round(pilot_min, 2),
        "base_min": round(base_min, 2),
        "branch_min": round(branch_min, 2),
        "dagger_min": round(dagger_min, 2),
        "distill_min": round(distill_min, 2),
        "exam_min": round(exam_min, 2),
        "total_est_min": round(total_min, 2),
        "fits_budget": total_min <= max_minutes + 1e-6,
    }


# ------------------------------------------------------------------ Astra #3 March-vs-Contact Horizon Pilot

def _make_o1_enemy_fn(names: Sequence[str]) -> Any:
    """Per-battle enemy script callable supporting all sim.scripts names plus 'wagging_wolf'."""
    unique = list(dict.fromkeys(names))
    if len(unique) == 1:
        return make_wagging_wolf_enemy() if unique[0] == "wagging_wolf" else getattr(opponents, unique[0])
    fns = {nm: (make_wagging_wolf_enemy() if nm == "wagging_wolf" else getattr(opponents, nm)) for nm in unique}

    def mixed(st: S.State) -> O.Orders:
        out = O.hold(st.B, st.N, st.device)
        for nm, fn in fns.items():
            o = fn(st)
            m = torch.tensor([x == nm for x in names], dtype=torch.bool, device=st.device)[:, None]
            out = O.merge(out, o, m)
        return out

    return mixed


def _clamp_q_for_chosen(scores: np.ndarray, leg_arr: np.ndarray, chosen: int, s_keep: float, thr: float) -> np.ndarray:
    """Build soft target `q` over legal maneuvers.
    When `+15s` hysteresis selects `KEEP` (chosen == 0), clamps EVERY legal non-KEEP maneuver >= s_keep
    strictly below s_keep so no second-place action can accidentally become argmax(q)!"""
    sc_eff = scores.astype(np.float64).copy()
    t_eff = max(float(thr), 1e-4)
    if int(chosen) == 0:
        cap = float(s_keep) - 0.1 * t_eff
        for m_i in range(1, N_MANEUVERS):
            if leg_arr[m_i] and sc_eff[m_i] >= float(s_keep) - 1e-9:
                sc_eff[m_i] = cap
    rel = np.where(leg_arr, (sc_eff - float(s_keep)) / t_eff, -1e9)
    rel = rel - float(np.max(rel))
    ex = np.where(leg_arr, np.exp(np.clip(rel, -40.0, 0.0)), 0.0)
    q = (ex / max(float(ex.sum()), 1e-12)).astype(np.float32)
    return q


@torch.no_grad()
def run_horizon_pilot(
    snapshots: Sequence[Tuple[BR.BranchSnapshot, Dict[str, Any], bool]],
    enemy_fn: Any,
    *,
    device: str = "cpu",
    compile: Any = False,
    noise_thr: Optional[float] = None,
    enemy_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Astra #3 March-vs-Contact Horizon Pilot:
    1. Measures matching-horizon KEEP doublet noise thr_H at 60s, 120s, AND 180s!
    2. Runs each snapshot's legal maneuvers ONCE to 180s, strictly asserting every horizon snapshot
       (60s, 120s, 180s) up to battle completion was captured (NEVER silently substituting final score!).
    3. Compares 60s and 120s winners against 180s distinguishable winners (using thr_180), selecting
       the shortest horizon achieving >= 70% agreement (overall & march), or 120s max within budget."""
    t0 = time.perf_counter()

    def _efn_for(idx_s: int, n_arms: int):
        if enemy_names is not None:
            return _make_o1_enemy_fn([enemy_names[idx_s]] * n_arms)
        return enemy_fn

    # 1. Matching-horizon KEEP doublet noise thr_by_H at 60s, 120s, 180s
    if noise_thr is None:
        diffs_by_h: Dict[int, List[float]] = {60: [], 120: [], 180: []}
        for idx_s, (snap, _, _) in enumerate(snapshots[:min(8, len(snapshots))]):
            st_p, ctrl_p = snap.gather([0, 0], battle_id_offsets=[0, 500000])
            st0 = st_p.clone()
            s0 = ctrl_p.sec
            n_reads: Dict[int, List[float]] = {}

            def _watch_n(sec_now, st_cur, _c):
                dt = sec_now - s0
                for h_s in (60, 120, 180):
                    if dt >= h_s and h_s not in n_reads:
                        n_reads[h_s] = BR.trade_score(st_cur, st0).detach().cpu().tolist()

            BR.rollout_seconds(st_p, ctrl_p, _efn_for(idx_s, 2), 180, compile=compile, watch_cb=_watch_n)
            ran_s = ctrl_p.sec - s0
            for h_s in (60, 120, 180):
                if h_s <= ran_s:
                    assert h_s in n_reads, f"Noise doublet missed {h_s}s snapshot (ran {ran_s}s)"
                elif h_s not in n_reads:
                    assert bool(st_p.done.all()), f"Noise doublet stopped early at {ran_s}s without done.all()"
                    n_reads[h_s] = BR.trade_score(st_p, st0).detach().cpu().tolist()
                diffs_by_h[h_s].append(n_reads[h_s][0] - n_reads[h_s][1])

        thr_by_H = {}
        for h_s in (60, 120, 180):
            ds = diffs_by_h[h_s]
            sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.02
            thr_by_H[h_s] = max(1.5 * sd, 0.015)
    else:
        t_val = float(noise_thr)
        thr_by_H = {60: t_val, 120: t_val, 180: t_val}

    thr_180 = float(thr_by_H[180])
    records: List[Dict[str, Any]] = []
    for idx_s, (snap, facts, is_contact) in enumerate(snapshots):
        legal = legal_o1_maneuvers(facts)
        leg_idx = [m for m, ok in enumerate(legal) if ok]
        if len(leg_idx) < 2:
            continue
        st_b, ctrl_b = snap.gather([0] * len(leg_idx))
        st0 = st_b.clone()
        reads: Dict[int, List[float]] = {}
        start_sec = ctrl_b.sec
        fired = [False]

        def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= start_sec and not fired[0]:
                fired[0] = True
                for bi, m_idx in enumerate(leg_idx):
                    apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur)

        def _watch(sec_now, st_cur, _c):
            dt = sec_now - start_sec
            for h_s in (60, 120, 180):
                if dt >= h_s and h_s not in reads:
                    reads[h_s] = BR.trade_score(st_cur, st0).detach().cpu().tolist()

        BR.rollout_seconds(st_b, ctrl_b, _efn_for(idx_s, len(leg_idx)), 180, compile=compile, op_cb=_fork_op, watch_cb=_watch)
        assert fired[0] or bool(st_b.done.all()), f"Pilot fork never fired at start_sec={start_sec}"
        ran_s = ctrl_b.sec - start_sec
        for h_s in (60, 120, 180):
            if h_s <= ran_s:
                assert h_s in reads, f"Pilot missed {h_s}s snapshot despite running {ran_s}s!"
            elif h_s not in reads:
                # Only allowed if ALL branches genuinely terminated early before h_s
                assert bool(st_b.done.all()), f"Pilot stopped at {ran_s}s without done.all(); missing {h_s}s!"
                reads[h_s] = BR.trade_score(st_b, st0).detach().cpu().tolist()

        keep_pos = leg_idx.index(0)
        best_180_pos = int(np.argmax(reads[180]))
        best_120_pos = int(np.argmax(reads[120]))
        best_60_pos = int(np.argmax(reads[60]))
        distinguishable = (reads[180][best_180_pos] - reads[180][keep_pos]) > thr_180

        records.append({
            "idx": idx_s,
            "phase": "contact" if is_contact else "march",
            "distinguishable": distinguishable,
            "early_done": ran_s < 180,
            "best_60": leg_idx[best_60_pos],
            "best_120": leg_idx[best_120_pos],
            "best_180": leg_idx[best_180_pos],
            "agree_60_180": (best_60_pos == best_180_pos),
            "agree_120_180": (best_120_pos == best_180_pos),
        })

    def _agg(sub):
        dist = [r for r in sub if r["distinguishable"]]
        ties = len(sub) - len(dist)
        a60 = float(np.mean([r["agree_60_180"] for r in dist])) if dist else 0.0
        a120 = float(np.mean([r["agree_120_180"] for r in dist])) if dist else 0.0
        return {"total": len(sub), "distinguishable": len(dist), "noise_ties": ties,
                "agree_60_180": round(a60, 4), "agree_120_180": round(a120, 4)}

    all_s = _agg(records)
    march_s = _agg([r for r in records if r["phase"] == "march"])
    contact_s = _agg([r for r in records if r["phase"] == "contact"])
    signal_share = all_s["distinguishable"] / max(all_s["total"], 1)

    ok_60 = (all_s["distinguishable"] > 0) and (all_s["agree_60_180"] >= 0.70) and (
        march_s["distinguishable"] == 0 or march_s["agree_60_180"] >= 0.70
    )
    ok_120 = (all_s["distinguishable"] > 0) and (all_s["agree_120_180"] >= 0.70) and (
        march_s["distinguishable"] == 0 or march_s["agree_120_180"] >= 0.70
    )
    if ok_60:
        recommended_H = 60
        pilot_status = "ok_60"
    elif ok_120:
        recommended_H = 120
        pilot_status = "ok_120"
    else:
        recommended_H = 120
        pilot_status = "fallback_120_below_70"

    return {
        "thr": round(float(thr_by_H[recommended_H]), 4),
        "thr_by_H": {str(k): round(float(v), 4) for k, v in thr_by_H.items()},
        "signal_share": round(signal_share, 4),
        "stop_low_signal": signal_share < 0.25,
        "recommended_H": recommended_H,
        "pilot_status": pilot_status,
        "all": all_s,
        "march": march_s,
        "contact": contact_s,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def run_horizon_pilot_batched(
    snaps_by_sec: Dict[int, Tuple[BR.BranchSnapshot, List[Dict[str, Any]], List[str]]],
    *,
    n_march: int = 8,
    n_contact: int = 8,
    batch_size: int = 128,
    compile: Any = False,
) -> Dict[str, Any]:
    """GPU-batched Astra #3 March-vs-Contact Horizon Pilot (exact same 16 states & 60/120/180s
    matching-horizon thr_by_H as `run_horizon_pilot`, but batched per timestamp for 8-10x faster GPU speed!)."""
    t0 = time.perf_counter()
    # Select up to n_march march items + n_contact contact items grouped by snapshot sec
    selected_by_sec: Dict[int, List[Dict[str, Any]]] = {}
    m_cnt = c_cnt = 0
    for s_t in sorted(snaps_by_sec.keys()):
        _, items, _ = snaps_by_sec[s_t]
        for it in items:
            if it["is_contact"] and c_cnt < n_contact:
                selected_by_sec.setdefault(s_t, []).append(it)
                c_cnt += 1
            elif (not it["is_contact"]) and m_cnt < n_march:
                selected_by_sec.setdefault(s_t, []).append(it)
                m_cnt += 1
    # Backfill up to n_march + n_contact if one phase was scarce
    target_tot = n_march + n_contact
    cur_tot = m_cnt + c_cnt
    if cur_tot < target_tot:
        used = {(s_t, it["b"]) for s_t, lst in selected_by_sec.items() for it in lst}
        for s_t in sorted(snaps_by_sec.keys()):
            _, items, _ = snaps_by_sec[s_t]
            for it in items:
                if cur_tot >= target_tot:
                    break
                if (s_t, it["b"]) not in used:
                    selected_by_sec.setdefault(s_t, []).append(it)
                    used.add((s_t, it["b"]))
                    cur_tot += 1

    # 1. Batched KEEP doublet noise at 60/120/180s (ONE GPU wave on earliest timestamp with items!)
    diffs_by_h: Dict[int, List[float]] = {60: [], 120: [], 180: []}
    noise_secs = sorted(selected_by_sec.keys())
    if noise_secs:
        ns0 = noise_secs[0]
        bsnap0, _, en_nms0 = snaps_by_sec[ns0]
        n_items = selected_by_sec[ns0][:8]
        idx_n: List[int] = []
        off_n: List[int] = []
        for it in n_items:
            idx_n.extend([int(it["b"]), int(it["b"])])
            off_n.extend([0, 500000])
        st_p, ctrl_p = bsnap0.gather(idx_n, battle_id_offsets=off_n)
        st0 = st_p.clone()
        s0 = ctrl_p.sec
        n_reads: Dict[int, List[float]] = {}

        def _watch_n(sec_now, st_cur, _c):
            dt = sec_now - s0
            for h_s in (60, 120, 180):
                if dt >= h_s and h_s not in n_reads:
                    n_reads[h_s] = BR.trade_score(st_cur, st0).detach().cpu().tolist()

        efn_n = _make_o1_enemy_fn([en_nms0[b] for b in idx_n])
        BR.rollout_seconds(st_p, ctrl_p, efn_n, 180, compile=compile, watch_cb=_watch_n)
        ran_s = ctrl_p.sec - s0
        for h_s in (60, 120, 180):
            if h_s <= ran_s:
                assert h_s in n_reads, f"Batched noise doublet missed {h_s}s snapshot (ran {ran_s}s)"
            elif h_s not in n_reads:
                assert bool(st_p.done.all()), f"Batched noise doublet stopped at {ran_s}s without done.all()"
                n_reads[h_s] = BR.trade_score(st_p, st0).detach().cpu().tolist()
            for j in range(len(n_items)):
                diffs_by_h[h_s].append(n_reads[h_s][2 * j] - n_reads[h_s][2 * j + 1])

    thr_by_H = {}
    for h_s in (60, 120, 180):
        ds = diffs_by_h[h_s]
        sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.02
        thr_by_H[h_s] = max(1.5 * sd, 0.015)
    thr_180 = float(thr_by_H[180])

    # 2. Batched pilot arms per snapshot timestamp (only 1-2 GPU waves total!)
    records: List[Dict[str, Any]] = []
    rec_idx = 0
    for s_t in sorted(selected_by_sec.keys()):
        bsnap, _, en_nms = snaps_by_sec[s_t]
        sel_items = selected_by_sec[s_t]
        arms: List[Tuple[int, int, int]] = []  # (local_item_idx, b_orig, m_idx)
        leg_lists: List[List[int]] = []
        for li, it in enumerate(sel_items):
            leg = legal_o1_maneuvers(it["facts"])
            leg_i = [m for m, ok in enumerate(leg) if ok]
            leg_lists.append(leg_i)
            if len(leg_i) >= 2:
                for m_idx in leg_i:
                    arms.append((li, int(it["b"]), m_idx))
        if not arms:
            continue

        reads_by_item: List[Dict[int, Dict[int, float]]] = [{60: {}, 120: {}, 180: {}} for _ in sel_items]
        early_by_item = [False] * len(sel_items)
        for start in range(0, len(arms), batch_size):
            chunk = arms[start:start + batch_size]
            idx_orig = [b for _, b, _ in chunk]
            st_b, ctrl_b = bsnap.gather(idx_orig)
            st0 = st_b.clone()
            start_sec = ctrl_b.sec
            fired = [False]
            c_reads: Dict[int, List[float]] = {}

            def _fork_cb(st_cur, c_cur, raw_cur, sec_cur):
                if sec_cur >= start_sec and not fired[0]:
                    fired[0] = True
                    for bi, (li, _, m_idx) in enumerate(chunk):
                        apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, sel_items[li]["facts"], sec_cur)

            def _watch_p(sec_now, st_cur, _c):
                dt = sec_now - start_sec
                for h_s in (60, 120, 180):
                    if dt >= h_s and h_s not in c_reads:
                        c_reads[h_s] = BR.trade_score(st_cur, st0).detach().cpu().tolist()

            efn_p = _make_o1_enemy_fn([en_nms[b] for b in idx_orig])
            BR.rollout_seconds(st_b, ctrl_b, efn_p, 180, compile=compile, op_cb=_fork_cb, watch_cb=_watch_p)
            assert fired[0] or bool(st_b.done.all()), f"Batched pilot fork never fired at start_sec={start_sec}"
            ran_s = ctrl_b.sec - start_sec
            for h_s in (60, 120, 180):
                if h_s <= ran_s:
                    assert h_s in c_reads, f"Batched pilot missed {h_s}s snapshot (ran {ran_s}s)"
                elif h_s not in c_reads:
                    assert bool(st_b.done.all()), f"Batched pilot stopped early at {ran_s}s without done.all()"
                    c_reads[h_s] = BR.trade_score(st_b, st0).detach().cpu().tolist()
                for bi, (li, _, m_idx) in enumerate(chunk):
                    reads_by_item[li][h_s][m_idx] = float(c_reads[h_s][bi])
                    if ran_s < 180:
                        early_by_item[li] = True

        for li, it in enumerate(sel_items):
            leg_i = leg_lists[li]
            if len(leg_i) < 2:
                continue
            v60 = [reads_by_item[li][60][m] for m in leg_i]
            v120 = [reads_by_item[li][120][m] for m in leg_i]
            v180 = [reads_by_item[li][180][m] for m in leg_i]
            keep_pos = leg_i.index(0)
            b60 = int(np.argmax(v60))
            b120 = int(np.argmax(v120))
            b180 = int(np.argmax(v180))
            distinguishable = (v180[b180] - v180[keep_pos]) > thr_180
            records.append({
                "idx": rec_idx,
                "phase": "contact" if it["is_contact"] else "march",
                "distinguishable": distinguishable,
                "early_done": early_by_item[li],
                "best_60": leg_i[b60],
                "best_120": leg_i[b120],
                "best_180": leg_i[b180],
                "agree_60_180": (b60 == b180),
                "agree_120_180": (b120 == b180),
            })
            rec_idx += 1

    def _agg(sub):
        dist = [r for r in sub if r["distinguishable"]]
        ties = len(sub) - len(dist)
        a60 = float(np.mean([r["agree_60_180"] for r in dist])) if dist else 0.0
        a120 = float(np.mean([r["agree_120_180"] for r in dist])) if dist else 0.0
        return {"total": len(sub), "distinguishable": len(dist), "noise_ties": ties,
                "agree_60_180": round(a60, 4), "agree_120_180": round(a120, 4)}

    all_s = _agg(records)
    march_s = _agg([r for r in records if r["phase"] == "march"])
    contact_s = _agg([r for r in records if r["phase"] == "contact"])
    signal_share = all_s["distinguishable"] / max(all_s["total"], 1)
    ok_60 = (all_s["distinguishable"] > 0) and (all_s["agree_60_180"] >= 0.70) and (
        march_s["distinguishable"] == 0 or march_s["agree_60_180"] >= 0.70
    )
    ok_120 = (all_s["distinguishable"] > 0) and (all_s["agree_120_180"] >= 0.70) and (
        march_s["distinguishable"] == 0 or march_s["agree_120_180"] >= 0.70
    )
    if ok_60:
        recommended_H, pilot_status = 60, "ok_60"
    elif ok_120:
        recommended_H, pilot_status = 120, "ok_120"
    else:
        recommended_H, pilot_status = 120, "fallback_120_below_70"

    return {
        "thr": round(float(thr_by_H[recommended_H]), 4),
        "thr_by_H": {str(k): round(float(v), 4) for k, v in thr_by_H.items()},
        "signal_share": round(signal_share, 4),
        "stop_low_signal": signal_share < 0.25,
        "recommended_H": recommended_H,
        "pilot_status": pilot_status,
        "all": all_s,
        "march": march_s,
        "contact": contact_s,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ------------------------------------------------------------------ Branch Labeling with +15s Hysteresis

@torch.no_grad()
def label_o1_state_with_hysteresis(
    snap: BR.BranchSnapshot,
    facts: Dict[str, Any],
    enemy_fn: Any,
    *,
    H: int = 60,
    thr: float = 0.03,
    later_delay_s: int = 15,
    doctrine: str = "HOLD_CREST",
    maneuver_age: float = 0.0,
    had_contact: bool = False,
    compile: Any = False,
) -> Dict[str, Any]:
    """Evaluate all legal maneuvers from `snap` for `H` seconds + `+15s later` hysteresis check on winner.
    Asserts fork & delay callbacks actually fired, re-checks legality at t+15s, and guarantees
    `argmax(q) == chosen` (clamping ALL actions >= s_keep when hysteresis selects KEEP)."""
    legal = legal_o1_maneuvers(facts)
    leg_idx = [m for m, ok in enumerate(legal) if ok]
    st_b, ctrl_b = snap.gather([0] * len(leg_idx))
    st0 = st_b.clone()
    start_sec = ctrl_b.sec
    fired = [False]

    def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur >= start_sec and not fired[0]:
            fired[0] = True
            for bi, m_idx in enumerate(leg_idx):
                apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur)

    BR.rollout_seconds(st_b, ctrl_b, enemy_fn, H, compile=compile, op_cb=_fork_op)
    assert fired[0] or bool(st_b.done.all()), f"Fork callback never fired at start_sec={start_sec}"
    sc_list = BR.trade_score(st_b, st0).detach().cpu().tolist()
    scores = np.full(N_MANEUVERS, -1e9, dtype=np.float32)
    for m_idx, val in zip(leg_idx, sc_list):
        scores[m_idx] = float(val)

    s_keep = float(scores[0])
    best_m = int(leg_idx[int(np.argmax(sc_list))])
    s_best = float(scores[best_m])

    # +15s later hysteresis branch when best_m != KEEP and beats KEEP by > thr
    chosen = 0
    s_later = s_keep
    later_fired = [False]
    later_legal = True
    if best_m != 0 and (s_best - s_keep) > thr:
        st_l, ctrl_l = snap.clone()
        st0_l = st_l.clone()
        later_sec = ctrl_l.sec + later_delay_s

        def _later_op(st_cur, c_cur, raw_cur, sec_cur):
            nonlocal later_legal
            if sec_cur >= later_sec and not later_fired[0]:
                later_fired[0] = True
                if not bool(st_cur.done[0]):
                    _, facts_l = extract_o1_from_sim(
                        st_cur, c_cur, 0,
                        doctrine=doctrine,
                        maneuver_age=maneuver_age + float(later_delay_s),
                        had_contact=had_contact,
                        crest_xy=facts.get("crest_xy"),
                    )
                    leg_l = legal_o1_maneuvers(facts_l)
                    if leg_l[best_m]:
                        apply_o1_maneuver(c_cur, st_cur, raw_cur, 0, best_m, facts_l, sec_cur)
                    else:
                        later_legal = False

        BR.rollout_seconds(st_l, ctrl_l, enemy_fn, H, compile=compile, op_cb=_later_op)
        assert later_fired[0] or bool(st_l.done[0]) or H <= later_delay_s, (
            f"Delay +15s callback never fired (later_sec={later_sec}, end_sec={ctrl_l.sec})"
        )
        s_later = float(BR.trade_score(st_l, st0_l)[0].item())
        if (s_best - s_later) > thr:
            chosen = best_m

    leg_arr = np.asarray(legal, dtype=bool)
    q = _clamp_q_for_chosen(scores, leg_arr, chosen, s_keep, thr)
    assert int(np.argmax(q)) == chosen, f"argmax(q)={int(np.argmax(q))} != chosen={chosen}"

    return {
        "legal": leg_arr,
        "scores": scores,
        "q": q,
        "label": chosen,
        "best_raw": best_m,
        "s_keep": s_keep,
        "s_best": s_best,
        "s_later": s_later,
        "fork_fired": bool(fired[0]),
        "later_fired": bool(later_fired[0]),
        "later_legal": bool(later_legal),
    }


@torch.no_grad()
def label_o1_snapshot_batch(
    batch_snap: BR.BranchSnapshot,
    items: Sequence[Dict[str, Any]],
    enemy_names_orig: Sequence[str],
    *,
    H: int = 60,
    thr: float = 0.03,
    later_delay_s: int = 15,
    batch_size: int = 128,
    compile: Any = False,
) -> List[Dict[str, Any]]:
    """High-throughput GPU-batched equivalent of `label_o1_state_with_hysteresis` over multiple battle slots
    captured in one `BranchSnapshot` (same `sec`). Preserves exact trigger assertions, `+15s` legality re-check,
    and full KEEP clamping."""
    if not items:
        return []
    # 1. Expand all (item_idx, b_orig, m_idx) branch arms
    arms: List[Tuple[int, int, int]] = []
    legals: List[List[bool]] = []
    for ii, it in enumerate(items):
        leg = legal_o1_maneuvers(it["facts"])
        legals.append(leg)
        for m_idx, ok in enumerate(leg):
            if ok:
                arms.append((ii, int(it["b"]), m_idx))

    scores_list = [np.full(N_MANEUVERS, -1e9, dtype=np.float32) for _ in items]
    for start in range(0, len(arms), batch_size):
        chunk = arms[start:start + batch_size]
        idx_orig = [b for _, b, _ in chunk]
        st_b, ctrl_b = batch_snap.gather(idx_orig)
        st0 = st_b.clone()
        start_sec = ctrl_b.sec
        fired = [False]
        efn = _make_o1_enemy_fn([enemy_names_orig[b] for b in idx_orig])

        def _fork_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= start_sec and not fired[0]:
                fired[0] = True
                for bi, (ii, _, m_idx) in enumerate(chunk):
                    apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, items[ii]["facts"], sec_cur)

        BR.rollout_seconds(st_b, ctrl_b, efn, H, compile=compile, op_cb=_fork_cb)
        assert fired[0] or bool(st_b.done.all()), f"Batched fork callback never fired at start_sec={start_sec}"
        sc_vec = BR.trade_score(st_b, st0).detach().cpu().tolist()
        for (ii, _, m_idx), val in zip(chunk, sc_vec):
            scores_list[ii][m_idx] = float(val)

    # 2. Identify items needing `+15s later` hysteresis branch
    later_jobs: List[Tuple[int, int, int]] = []  # (ii, b_orig, best_m)
    best_ms: List[int] = []
    for ii, (it, leg, sc_arr) in enumerate(zip(items, legals, scores_list)):
        leg_idx = [m for m, ok in enumerate(leg) if ok]
        best_m = int(leg_idx[int(np.argmax([sc_arr[m] for m in leg_idx]))])
        best_ms.append(best_m)
        if best_m != 0 and (float(sc_arr[best_m]) - float(sc_arr[0])) > thr:
            later_jobs.append((ii, int(it["b"]), best_m))

    s_later_map: Dict[int, float] = {}
    for start in range(0, len(later_jobs), batch_size):
        chunk = later_jobs[start:start + batch_size]
        idx_orig = [b for _, b, _ in chunk]
        st_l, ctrl_l = batch_snap.gather(idx_orig)
        st0_l = st_l.clone()
        later_sec = ctrl_l.sec + later_delay_s
        later_fired = [False]
        efn = _make_o1_enemy_fn([enemy_names_orig[b] for b in idx_orig])

        def _later_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= later_sec and not later_fired[0]:
                later_fired[0] = True
                for bi, (ii, _, bm) in enumerate(chunk):
                    if bool(st_cur.done[bi]):
                        continue
                    it = items[ii]
                    _, facts_l = extract_o1_from_sim(
                        st_cur, c_cur, bi,
                        doctrine=str(it.get("doctrine", "HOLD_CREST")),
                        maneuver_age=float(it.get("maneuver_age", 0.0)) + float(later_delay_s),
                        had_contact=bool(it.get("had_contact", False)),
                        crest_xy=it["facts"].get("crest_xy"),
                    )
                    if legal_o1_maneuvers(facts_l)[bm]:
                        apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, bm, facts_l, sec_cur)

        BR.rollout_seconds(st_l, ctrl_l, efn, H, compile=compile, op_cb=_later_cb)
        assert later_fired[0] or bool(st_l.done.all()) or H <= later_delay_s, (
            f"Batched +15s callback never fired at later_sec={later_sec}"
        )
        sc_l = BR.trade_score(st_l, st0_l).detach().cpu().tolist()
        for (ii, _, _), val in zip(chunk, sc_l):
            s_later_map[ii] = float(val)

    # 3. Assemble final labeled records with strict KEEP clamping
    out: List[Dict[str, Any]] = []
    for ii, (it, leg, sc_arr, best_m) in enumerate(zip(items, legals, scores_list, best_ms)):
        s_keep = float(sc_arr[0])
        s_best = float(sc_arr[best_m])
        s_later = s_later_map.get(ii, s_keep)
        chosen = best_m if (ii in s_later_map and (s_best - s_later) > thr) else 0
        leg_arr = np.asarray(leg, dtype=bool)
        q = _clamp_q_for_chosen(sc_arr, leg_arr, chosen, s_keep, thr)
        assert int(np.argmax(q)) == chosen
        out.append({
            "feat": it["feat"],
            "legal": leg_arr,
            "scores": sc_arr,
            "q": q,
            "label": chosen,
            "best_raw": best_m,
            "s_keep": s_keep,
            "s_best": s_best,
            "s_later": s_later,
        })
    return out


# ------------------------------------------------------------------ Distillation

def train_o1_from_dataset(
    X: np.ndarray,
    legal: np.ndarray,
    q_targets: np.ndarray,
    *,
    warmup_X: Optional[np.ndarray] = None,
    warmup_legal: Optional[np.ndarray] = None,
    warmup_probs: Optional[np.ndarray] = None,
    b1_mask: Optional[np.ndarray] = None,
    b1_mu: Optional[np.ndarray] = None,
    epochs: int = 60,
    lr: float = 1e-3,
    kl_weight: float = 0.2,
    device: str = "cpu",
    seed: int = 42,
    max_dominance: float = 0.80,
) -> Tuple[OpBranchNet, Dict[str, Any]]:
    """Distill compact 82-dim OpBranchNet with soft CE + reflection aug + 0.2*KL warmup anchor + B1 mask."""
    top_labs = [int(np.argmax(q_targets[i])) for i in range(X.shape[0])]
    counts = {MANEUVERS[k]: int(sum(1 for w in top_labs if w == k)) for k in range(N_MANEUVERS)}
    top_share = max(counts.values()) / max(len(top_labs), 1)
    if top_share > max_dominance:
        return OpBranchNet().to(device), {
            "aborted": True,
            "reason": f"single_maneuver_dominance:{top_share:.3f}>{max_dominance:.2f}",
            "label_counts": counts,
        }

    X_aug = np.concatenate([X, reflect_o1_features(X)], axis=0)
    L_aug = np.concatenate([legal, legal], axis=0)
    Q_aug = np.concatenate([q_targets, q_targets], axis=0)

    Xt = torch.tensor(X_aug, dtype=torch.float32, device=device)
    Lt = torch.tensor(L_aug, dtype=torch.bool, device=device)
    Qt = torch.tensor(Q_aug, dtype=torch.float32, device=device)

    has_warm = warmup_X is not None and len(warmup_X) > 0
    if has_warm:
        WX = torch.tensor(warmup_X, dtype=torch.float32, device=device)
        WL = torch.tensor(warmup_legal, dtype=torch.bool, device=device)
        WP = torch.tensor(warmup_probs, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    net = OpBranchNet(in_dim=X.shape[1], n_actions=N_MANEUVERS).to(device)
    if b1_mask is not None and b1_mu is not None:
        net.b1.set_mask(b1_mask, b1_mu)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(int(epochs)):
        logits = net(Xt, Lt)
        log_p = F.log_softmax(logits, dim=-1)
        ce = -(Qt * torch.where(Lt, log_p, torch.zeros_like(log_p))).sum(-1).mean()
        loss = ce
        if has_warm:
            w_lg = net(WX, WL)
            w_lp = F.log_softmax(w_lg, dim=-1)
            w_p = w_lp.exp()
            kl = (w_p * torch.where(WL, w_lp - torch.log(WP.clamp(min=1e-7)), torch.zeros_like(w_lp))).sum(-1).mean()
            loss = loss + kl_weight * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    with torch.no_grad():
        pred = net(Xt[:X.shape[0]], Lt[:X.shape[0]]).argmax(-1).cpu().numpy()
        agree = float(np.mean(pred == np.argmax(q_targets, axis=-1)))
        pred_counts = {MANEUVERS[k]: int(np.sum(pred == k)) for k in range(N_MANEUVERS)}

    return net.eval(), {
        "aborted": False,
        "n_states": int(X.shape[0]),
        "params": net.param_count(),
        "label_counts": counts,
        "pred_counts": pred_counts,
        "top_share": round(top_share, 4),
        "train_agreement": round(agree, 4),
        "final_loss": round(last_loss, 5),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ------------------------------------------------------------------ Opus "Wagging Wolf" Camper Exam

def make_wagging_wolf_enemy(fast_slot_offset: int = 1) -> Any:
    """Camper enemy: holds crest with shooters & battery while ONE fast unit darts 40-80 m forward
    every 10-20s and retreats back (tests anti-jitter, uphill-assault restraint, & battery response <=30s)."""
    def _enemy(st: S.State) -> O.Orders:
        u = st.u
        B, N = st.B, st.N
        dev = st.device
        o = opponents.hold_shoot(st, react_m=70.0, patience_s=9999.0)
        s2 = (u["side"] == 2) & (u["men"] > 0) & ~u["gone"] & ~u["r"] & ~u["lord"]
        fast = s2 & (u["run"] >= 6.5)
        if not bool(fast.any()):
            return o
        f_slot = fast.float().argmax(1)
        has_f = fast.any(1)
        s1 = (u["side"] == 1) & (u["men"] > 0) & ~u["gone"]
        ox = (u["x"] * s1.float()).sum(1) / s1.float().sum(1).clamp(min=1.0)
        oz = (u["z"] * s1.float()).sum(1) / s1.float().sum(1).clamp(min=1.0)
        ex = (u["x"] * s2.float()).sum(1) / s2.float().sum(1).clamp(min=1.0)
        ez = (u["z"] * s2.float()).sum(1) / s2.float().sum(1).clamp(min=1.0)
        dx, dz = ox - ex, oz - ez
        dn = torch.sqrt(dx * dx + dz * dz).clamp(min=1.0)
        ux, uz = dx / dn, dz / dn
        dart = ((st.t % 28.0) < 14.0) & has_f
        ar = torch.arange(B, device=dev)
        tx = torch.where(dart, ex + 65.0 * ux, ex - 10.0 * ux)
        tz = torch.where(dart, ez + 65.0 * uz, ez - 10.0 * uz)
        mask_f = torch.zeros((B, N), dtype=torch.bool, device=dev)
        mask_f[ar[has_f], f_slot[has_f]] = True
        o.kind = torch.where(mask_f, torch.full_like(o.kind, O.MOVE), o.kind)
        o.x = torch.where(mask_f, tx[:, None].expand(B, N), o.x)
        o.z = torch.where(mask_f, tz[:, None].expand(B, N), o.z)
        o.run = torch.where(mask_f, torch.ones_like(o.run), o.run)
        return o

    return _enemy


@torch.no_grad()
def run_wagging_wolf_exam(
    net: OpBranchNet,
    tac_player: Any,
    *,
    n_scenes: int = 8,
    limit_s: int = 300,
    decide_every_s: int = 10,
    P: Any = None,
    device: str = "cpu",
    compile: Any = False,
) -> Dict[str, Any]:
    """Opus 'wagging wolf' camper exam (8 scenes x 300s) with real crest_xy & tracker. Passes iff ALL THREE hold:
      1. executed maneuver switches <= 1.0 / min (never counting melee no-ops!),
      2. 0 uphill ASSAULT_FRONT or PRESS_BATTERY without range advantage,
      3. >= 1 outranged battery scene AND response (PRESS_BATTERY or ADVANCE_MIDRANGE) within <= 30 s
         measured from FIRST threat detection!"""
    t0 = time.perf_counter()
    P = P or load_params()
    st, card, maps = BR.build_showcase_batch(n_scenes, per_side=20, map_name="ksl_plains_01", P=P, device=device, attacker=2)
    ctrl = BR.StackController(st, card, P, tac_player, att=[0] * n_scenes, map_names=maps, visible=True)
    enemy_fn = make_wagging_wolf_enemy()
    crest_xy = find_best_crest_xy("ksl_plains_01", n_units=19)
    trackers = [O1Tracker() for _ in range(n_scenes)]

    switches = [0] * n_scenes
    last_m = [0] * n_scenes
    last_m_t = [0] * n_scenes
    had_contact = [False] * n_scenes
    uphill_assaults = 0
    first_threat_sec: List[Optional[int]] = [None] * n_scenes
    first_bat_resp: List[Optional[int]] = [None] * n_scenes

    def _op_cb(st_cur, c_cur, raw_cur, sec_cur):
        nonlocal uphill_assaults
        if sec_cur % decide_every_s != 0:
            return
        for b in range(n_scenes):
            if bool(st_cur.done[b]):
                continue
            vec, facts = extract_o1_from_sim(
                st_cur, c_cur, b,
                doctrine="CLOSE_TO_MIDRANGE",
                maneuver_age=float(sec_cur - last_m_t[b]),
                had_contact=had_contact[b],
                crest_xy=crest_xy,
                tracker=trackers[b],
            )
            had_contact[b] = had_contact[b] or bool(facts["melee"])
            if facts["has_battery"] and facts["outranged"] and first_threat_sec[b] is None:
                first_threat_sec[b] = int(sec_cur)
            leg = legal_o1_maneuvers(facts)
            xt = torch.tensor(vec[None], dtype=torch.float32, device=device)
            lt = torch.tensor([leg], dtype=torch.bool, device=device)
            act = int(net(xt, lt)[0].argmax().item())
            executed = False
            if act != 0 and act != last_m[b]:
                executed = apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur)
                if executed:
                    switches[b] += 1
                    last_m[b] = act
                    last_m_t[b] = sec_cur
            # Check uphill ASSAULT_FRONT or PRESS_BATTERY without range advantage
            if executed and MANEUVERS[act] in ("ASSAULT_FRONT", "PRESS_BATTERY") and facts["h_diff"] < -3.0 and (facts["own_eff_rng"] <= facts["enemy_max_rng"]):
                uphill_assaults += 1
            if first_threat_sec[b] is not None and first_bat_resp[b] is None and (
                MANEUVERS[act] in ("PRESS_BATTERY", "ADVANCE_MIDRANGE")
                or (last_m[b] in (MANEUVERS.index("PRESS_BATTERY"), MANEUVERS.index("ADVANCE_MIDRANGE")))
            ):
                first_bat_resp[b] = int(sec_cur)

    BR.rollout_seconds(st, ctrl, enemy_fn, limit_s, compile=compile, op_cb=_op_cb)
    max_sw_per_min = max(s / (limit_s / 60.0) for s in switches)
    mean_sw_per_min = float(np.mean([s / (limit_s / 60.0) for s in switches]))
    battery_outranged_scenes = 0
    battery_response_ok = 0
    for b in range(n_scenes):
        if first_threat_sec[b] is not None:
            battery_outranged_scenes += 1
            if first_bat_resp[b] is not None and (first_bat_resp[b] - first_threat_sec[b]) <= 30:
                battery_response_ok += 1

    bat_ok = (battery_outranged_scenes >= 1) and (battery_response_ok == battery_outranged_scenes)
    passed = (max_sw_per_min <= 1.0 + 1e-6) and (uphill_assaults == 0) and bat_ok
    return {
        "passed": passed,
        "n_scenes": n_scenes,
        "crest_xy": list(crest_xy) if crest_xy is not None else None,
        "mean_switches_per_min": round(mean_sw_per_min, 3),
        "max_switches_per_min": round(max_sw_per_min, 3),
        "uphill_assaults_no_rng_adv": uphill_assaults,
        "battery_outranged_scenes": battery_outranged_scenes,
        "battery_response_le30s": battery_response_ok,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _scene_crest_xy(sc: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    cands = (sc.get("fd") or {}).get("cands") or []
    for c in cands:
        if bool(c.get("valid", False)):
            return (float(c["x"]), float(c["z"]))
    return find_best_crest_xy(sc.get("map"), sc.get("own_zone"), n_units=max(len(sc.get("own_keys", [])) - 1, 1))


def _scene_doctrine(sc: Dict[str, Any], passports: Dict[str, Any]) -> str:
    bp = BP.assess_battle_plan(
        [{"n": f"o_{j}", "key": k} for j, k in enumerate(sc["own_keys"])],
        [{"n": f"e_{j}", "key": k} for j, k in enumerate(sc["en_keys"])],
        passports, task=sc["task"],
    )
    return bp.doctrine


def _build_o1_scene_batch(
    scenes: Sequence[Dict[str, Any]],
    tac_player: Any,
    P: Any,
    device: str,
    per_side: int = 20,
    enemy_override: Optional[Sequence[str]] = None,
) -> Tuple[S.State, BR.StackController, Any, List[str], List[Optional[Tuple[float, float]]], List[str]]:
    from net.matchup import duel as DU
    from net.unit import ckpt as UT
    from sim import scenario, terrain

    armies, maps, atts, en_names, bids, crests, docs = [], [], [], [], [], [], []
    for i, sc in enumerate(scenes):
        doc_i = _scene_doctrine(sc, P.units)
        cxy = _scene_crest_xy(sc)
        # Deploy according to doctrine so sim training covers all 4 doctrines & crest/reverse-slope/front-edge!
        if doc_i == "CLOSE_TO_MIDRANGE":
            pname = "CLOSE_TO_MIDRANGE"
            tok = sc["fd"]["centre"]
        elif doc_i == "ASSAULT":
            pname = "ASSAULT"
            tok = sc["fd"]["centre"]
        elif sc["legal"][3] and (i % 3 == 0):
            doc_i = "REVERSE_SLOPE"
            pname = "REVERSE_SLOPE_1"
            tok = sc["fd"]["cands"][0]
        elif sc["legal"][0]:
            pname = "HOLD_CREST_1"
            tok = sc["fd"]["cands"][0]
        else:
            pname = "HOLD_CREST_1"
            tok = sc["fd"]["centre"]
        own_u = S1B._deploy_plan_units(sc["own_keys"], P.units, sc["own_zone"], tok, pname)
        en_u = S1B._deploy_plan_units(
            sc["en_keys"], P.units, sc["enemy_zone"],
            {"x": sc["enemy_zone"]["x"], "z": sc["enemy_zone"]["z"], "b": sc["enemy_zone"]["b"]},
            "HOLD_CREST_1",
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
        en_nm = enemy_override[i] if enemy_override is not None else sc["enemy_script"]
        en_names.append(en_nm)
        bids.append(int(sc["seed"]))
        crests.append(cxy)
        docs.append(doc_i)

    st = scenario.build(armies, P, device=device, per_side=per_side)
    st.u[S.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(len(scenes), st.N).clone()
    for m in dict.fromkeys(maps):
        if m and m != "flat":
            terrain.set_map(st, DU.map_id(m), battles=[x == m for x in maps])
    card = UT.cards(st, device).float()
    ctrl = BR.StackController(st, card, P, tac_player, att=atts, map_names=maps, visible=True)
    return st, ctrl, _make_o1_enemy_fn(en_names), en_names, crests, docs


@torch.no_grad()
def run_o1_exam(
    net: OpBranchNet,
    tac_player: Any,
    *,
    o4_ckpt: str = "weights/operative/o0_4b/final.pt",
    n_pairs: int = 24,
    limit_s: int = 420,
    decide_every_s: int = 10,
    P: Any = None,
    device: str = "cpu",
    compile: Any = False,
) -> Dict[str, Any]:
    """24-pair 20x20 held-out exam: O1 OpBranchNet (ZERO script overrides, real crest_xy & tracker)
    vs Step 1 Operative (O4)."""
    t0 = time.perf_counter()
    P = P or load_params()
    scenes = S1B.generate_s1_scenes(n_pairs, split="exam", per_side=20, seed=910000)

    o4_net = None
    if Path(o4_ckpt).is_file():
        o4_net, _ = O4.restore_o4(o4_ckpt, device)
        o4_net.eval()

    # Arm A: O1 net (ZERO overrides!)
    st_a, ctrl_a, en_a, _, crests_a, docs_a = _build_o1_scene_batch(scenes, tac_player, P, device, per_side=20)
    last_m = [0] * n_pairs
    last_m_t = [0] * n_pairs
    had_c = [False] * n_pairs
    trackers = [O1Tracker() for _ in range(n_pairs)]
    o1_act_counts = {m: 0 for m in MANEUVERS}

    def _o1_cb(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur % decide_every_s != 0:
            return
        for b in range(n_pairs):
            if bool(st_cur.done[b]):
                continue
            vec, facts = extract_o1_from_sim(
                st_cur, c_cur, b,
                doctrine=docs_a[b],
                maneuver_age=float(sec_cur - last_m_t[b]),
                had_contact=had_c[b],
                crest_xy=crests_a[b],
                tracker=trackers[b],
            )
            had_c[b] = had_c[b] or bool(facts["melee"])
            leg = legal_o1_maneuvers(facts)
            act = int(net(torch.tensor(vec[None], dtype=torch.float32, device=device),
                          torch.tensor([leg], dtype=torch.bool, device=device))[0].argmax().item())
            o1_act_counts[MANEUVERS[act]] += 1
            if act != 0:
                if apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur):
                    last_m[b] = act
                    last_m_t[b] = sec_cur

    BR.rollout_seconds(st_a, ctrl_a, en_a, limit_s, compile=compile, op_cb=_o1_cb, early_stop_ratio=3.0)
    sc_o1 = BR.trade_score(st_a).detach().cpu().numpy()

    # Arm B: Step 1 Operative (O4)
    st_b, ctrl_b, en_b, _, _, _ = _build_o1_scene_batch(scenes, tac_player, P, device, per_side=20)
    from net.operative import heads as HD

    def _o4_cb(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur < 15 or (sec_cur - 15) % 10 != 0:
            return
        card_c = c_cur.setup.card
        for b in range(n_pairs):
            if bool(st_cur.done[b]):
                continue
            f = c_cur.level.facts(c_cur.wrap, raw_cur, card_c, b, sec_cur)
            if f is None:
                continue
            f4 = O4.enrich_facts_o4(c_cur.level, c_cur.wrap, raw_cur, card_c, b, f)
            order = c_cur.level.order[b]
            ptr = None
            if o4_net is not None:
                if b not in c_cur.axes_b:
                    c_cur.axes_b[b] = HD.axes_of(raw_cur[b:b + 1], c_cur.bounds)
                obs = O4.observe_o4(raw_cur[b:b + 1], card_c[b:b + 1], f4, order, sec_cur, c_cur.axes_b[b])
                lg = o4_net(HD.stack([obs]))[0]
                k = int(lg.argmax().item())
                ptr = None if k == 0 else O4.CANDIDATES_O4[k]
            else:
                ptr, _ = O4.teach_o4(f4, order, c_cur.level.c)
            ov = O4.outranged_override(f4, order, c_cur.level.c)
            if ov is not None:
                ptr = ov
            if ptr is not None and not f4["melee"]:
                c_cur.level.apply(c_cur.wrap, raw_cur, b, ptr, f4, c_cur.units, sec_cur)
                c_cur.moved_t[b] = True

    BR.rollout_seconds(st_b, ctrl_b, en_b, limit_s, compile=compile, op_cb=_o4_cb, early_stop_ratio=3.0)
    sc_o4 = BR.trade_score(st_b).detach().cpu().numpy()

    diffs = sc_o1 - sc_o4
    mean_d = float(np.mean(diffs))
    se_d = float(np.std(diffs, ddof=1) / math.sqrt(max(len(diffs), 1))) if len(diffs) > 1 else 0.0
    ci_lo = mean_d - 1.96 * se_d
    return {
        "n_pairs": n_pairs,
        "mean_o1": round(float(np.mean(sc_o1)), 4),
        "mean_o4": round(float(np.mean(sc_o4)), 4),
        "mean_diff": round(mean_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "passed_pair_gate": (mean_d >= -0.03),
        "strict_pair_gate": (mean_d >= 0.0) and (ci_lo > -0.02),
        "o1_action_counts": o1_act_counts,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ------------------------------------------------------------------ Full End-to-End DAgger Training Pipeline

@torch.no_grad()
def _collect_o1_trajectories_and_snapshots(
    scenes: Sequence[Dict[str, Any]],
    tac_player: Any,
    P: Any,
    device: str,
    *,
    policy_net: Optional[OpBranchNet] = None,
    o4_net: Optional[Any] = None,
    snap_secs: Sequence[int] = (15, 50, 90, 140),
    limit_s: int = 240,
    decide_every_s: int = 10,
    compile: Any = False,
) -> Tuple[np.ndarray, Dict[int, Tuple[BR.BranchSnapshot, List[Dict[str, Any]], List[str]]]]:
    """Run `scenes` in one batched 20x20 rollout, recording:
      - `sim_rows`: all 82-dim feature rows sampled every 5s (for B1 sim-vs-live distribution matching!),
      - `snaps_by_sec`: `{sec: (BranchSnapshot, items_for_branching, enemy_names)}` at each `snap_secs`."""
    from net.operative import heads as HD

    n_b = len(scenes)
    # Mix wagging_wolf on ~20% of scenes so O1 experiences camper + fast-dart dynamics during training too!
    en_ov = [
        "wagging_wolf" if (i % 5 == 4) else sc["enemy_script"]
        for i, sc in enumerate(scenes)
    ]
    st, ctrl, en_fn, en_names, crests, docs = _build_o1_scene_batch(
        scenes, tac_player, P, device, per_side=20, enemy_override=en_ov
    )
    trackers = [O1Tracker() for _ in range(n_b)]
    had_c = [False] * n_b
    last_m_t = [0] * n_b
    sim_rows: List[np.ndarray] = []
    snaps_by_sec: Dict[int, Tuple[BR.BranchSnapshot, List[Dict[str, Any]], List[str]]] = {}
    snap_set = set(int(s) for s in snap_secs)

    def _cb(st_cur, c_cur, raw_cur, sec_cur):
        # Sample 82-dim trajectory rows every 5s (matching live companion cadence) AND at snap_secs
        need_snap = sec_cur in snap_set
        need_dec = (sec_cur > 0 and sec_cur % decide_every_s == 0)
        need_log = (sec_cur % 5 == 0)
        if not (need_snap or need_dec or need_log):
            return

        snap_items: List[Dict[str, Any]] = []
        vecs_facts: List[Optional[Tuple[np.ndarray, Dict[str, Any]]]] = [None] * n_b
        for b in range(n_b):
            if bool(st_cur.done[b]):
                continue
            vec, facts = extract_o1_from_sim(
                st_cur, c_cur, b,
                doctrine=docs[b],
                maneuver_age=float(sec_cur - last_m_t[b]),
                had_contact=had_c[b],
                crest_xy=crests[b],
                tracker=trackers[b],
            )
            had_c[b] = had_c[b] or bool(facts["melee"])
            vecs_facts[b] = (vec, facts)
            if need_log:
                sim_rows.append(vec)
            if need_snap:
                leg = legal_o1_maneuvers(facts)
                if sum(leg) >= 2:
                    snap_items.append({
                        "b": b,
                        "feat": vec,
                        "facts": facts,
                        "doctrine": docs[b],
                        "maneuver_age": float(sec_cur - last_m_t[b]),
                        "had_contact": bool(had_c[b]),
                        "is_contact": bool(had_c[b] or facts["front_gap"] <= 150.0),
                    })

        if need_snap and snap_items:
            snaps_by_sec[int(sec_cur)] = (BR.BranchSnapshot.capture(st_cur, c_cur), snap_items, list(en_names))

        if need_dec:
            card_c = c_cur.setup.card
            for b in range(n_b):
                vf = vecs_facts[b]
                if vf is None or bool(st_cur.done[b]):
                    continue
                vec, facts = vf
                if policy_net is not None:
                    # DAgger: driven purely by O1 net (ZERO script overrides!)
                    leg = legal_o1_maneuvers(facts)
                    act = int(policy_net(
                        torch.tensor(vec[None], dtype=torch.float32, device=device),
                        torch.tensor([leg], dtype=torch.bool, device=device),
                    )[0].argmax().item())
                    if act != 0 and apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur):
                        last_m_t[b] = sec_cur
                else:
                    # Base rollout driver: O4 (or teacher) to expose realistic march/midrange/contact states
                    f = c_cur.level.facts(c_cur.wrap, raw_cur, card_c, b, sec_cur)
                    if f is None or f["melee"]:
                        continue
                    f4 = O4.enrich_facts_o4(c_cur.level, c_cur.wrap, raw_cur, card_c, b, f)
                    order = c_cur.level.order[b]
                    ptr = None
                    if o4_net is not None:
                        if b not in c_cur.axes_b:
                            c_cur.axes_b[b] = HD.axes_of(raw_cur[b:b + 1], c_cur.bounds)
                        obs = O4.observe_o4(raw_cur[b:b + 1], card_c[b:b + 1], f4, order, sec_cur, c_cur.axes_b[b])
                        k = int(o4_net(HD.stack([obs]))[0].argmax().item())
                        ptr = None if k == 0 else O4.CANDIDATES_O4[k]
                    else:
                        ptr, _ = O4.teach_o4(f4, order, c_cur.level.c)
                    ov = O4.outranged_override(f4, order, c_cur.level.c)
                    if ov is not None:
                        ptr = ov
                    if ptr is not None and not f4["melee"]:
                        c_cur.level.apply(c_cur.wrap, raw_cur, b, ptr, f4, c_cur.units, sec_cur)
                        c_cur.moved_t[b] = True
                        last_m_t[b] = sec_cur

    BR.rollout_seconds(st, ctrl, en_fn, limit_s, compile=compile, op_cb=_cb, early_stop_ratio=3.0)
    rows_arr = np.stack(sim_rows, axis=0) if sim_rows else np.zeros((0, O1_DIM), dtype=np.float32)
    return rows_arr, snaps_by_sec


def _select_stratified_items(
    snaps_by_sec: Dict[int, Tuple[BR.BranchSnapshot, List[Dict[str, Any]], List[str]]],
    target_n: int,
) -> Dict[int, List[Dict[str, Any]]]:
    """Select up to `target_n` items across captured snapshot timestamps, balanced across timestamps
    and prioritizing rich non-melee decision states (outranged / battery / crest / approach)."""
    secs = sorted(snaps_by_sec.keys())
    if not secs or target_n <= 0:
        return {}
    per_sec = max(1, int(math.ceil(target_n / len(secs))))
    out: Dict[int, List[Dict[str, Any]]] = {}
    tot = 0
    for s in secs:
        _, items, _ = snaps_by_sec[s]
        # Sort so diverse high-signal states (outranged, battery, crest, march/contact mix) come first
        ranked = sorted(
            items,
            key=lambda it: (
                int(bool(it["facts"].get("outranged"))) + int(bool(it["facts"].get("has_battery")))
                + int(bool(it["facts"].get("has_crest"))) + int(bool(it["facts"].get("enemy_near_150"))),
                -it["b"],
            ),
            reverse=True,
        )
        take = min(len(ranked), per_sec, max(0, target_n - tot))
        if take > 0:
            out[s] = ranked[:take]
            tot += take
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="O1 compact 82-dim Operative branching trainer & exam")
    ap.add_argument("cmd", choices=("budget", "train", "wolf_exam", "exam"))
    ap.add_argument("--r20", type=float, default=135.0)
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--max-minutes", type=float, default=35.0)
    ap.add_argument("--out", default="tmp/step2/o1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--o4-ckpt", default="weights/operative/o0_4b/final.pt")
    ap.add_argument("--live-dirs", nargs="*", default=[])
    ap.add_argument("--n-base", type=int, default=0, help="Override base battles (0 = auto from budget)")
    ap.add_argument("--n-branch", type=int, default=0, help="Override Round-1 branch states (0 = auto)")
    ap.add_argument("--n-dagger", type=int, default=0, help="Override DAgger battles (0 = auto)")
    ap.add_argument("--n-dagger-states", type=int, default=0, help="Override DAgger branch states (0 = auto)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.cmd == "budget":
        print(json.dumps(compute_o1_budget(args.r20, H=args.H, max_minutes=args.max_minutes), indent=2))
        return

    P = load_params()
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    tac_player = PN.NetPlayer(TC.restore(str(tac_ckpt), args.device)[0].eval(), greedy=True) if tac_ckpt.is_file() else PN.PLAYERS["TEACH"]()

    if args.cmd == "train":
        t_all = time.perf_counter()
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bud = compute_o1_budget(args.r20, H=args.H, max_minutes=args.max_minutes)
        n_base = args.n_base if args.n_base > 0 else max(12, bud["n_base_battles"])
        n_branch = args.n_branch if args.n_branch > 0 else max(32, bud["n_branch_states"])
        n_dag_b = args.n_dagger if args.n_dagger > 0 else max(8, bud["n_dagger_battles"])
        n_dag_s = args.n_dagger_states if args.n_dagger_states > 0 else max(24, bud["n_dagger_states"])

        o4_net = None
        if Path(args.o4_ckpt).is_file():
            o4_net, _ = O4.restore_o4(args.o4_ckpt, args.device)
            o4_net.eval()

        # 1. Base rollouts (36 battles, 20x20)
        print(f"[O1] Stage 1/7: base rollouts (n_base={n_base}, r20={args.r20}, max_min={args.max_minutes})", flush=True)
        base_scenes = S1B.generate_s1_scenes(n_base, split="train", per_side=20, seed=510000)
        sim_rows_1, snaps_1 = _collect_o1_trajectories_and_snapshots(
            base_scenes, tac_player, P, args.device,
            policy_net=None, o4_net=o4_net, snap_secs=(15, 50, 90, 140), limit_s=240, compile=False,
        )
        print(f"[O1] Stage 1 done ({time.perf_counter() - t_all:.1f}s): sim_rows={sim_rows_1.shape[0]}", flush=True)

        # 2. Astra #3 Batched Horizon Pilot (16 states: 8 march + 8 contact, 60/120/180s with matching-horizon thr)
        print(f"[O1] Stage 2/7: batched horizon pilot (16 states to 180s)", flush=True)
        pilot_rep = run_horizon_pilot_batched(snaps_1, n_march=8, n_contact=8, batch_size=128, compile=False)
        H_use = int(pilot_rep["recommended_H"])
        thr_use = float(pilot_rep["thr"])
        # Re-scale branch/DAgger counts for actual chosen H_use so H=120 stays strictly within max_minutes!
        bud = compute_o1_budget(args.r20, H=H_use, max_minutes=args.max_minutes)
        if args.n_branch <= 0:
            n_branch = max(32, bud["n_branch_states"])
        if args.n_dagger <= 0:
            n_dag_b = max(8, bud["n_dagger_battles"])
        if args.n_dagger_states <= 0:
            n_dag_s = max(24, bud["n_dagger_states"])
        print(
            f"[O1] Stage 2 done ({time.perf_counter() - t_all:.1f}s): H={H_use} thr={thr_use:.4f} "
            f"status={pilot_rep['pilot_status']} -> n_branch={n_branch}, n_dag={n_dag_b}/{n_dag_s}",
            flush=True,
        )

        # 3. Round-1 batched branching with +15s hysteresis
        print(f"[O1] Stage 3/7: Round-1 branching (target={n_branch} states, H={H_use}s)", flush=True)
        sel_1 = _select_stratified_items(snaps_1, n_branch)
        labeled_1: List[Dict[str, Any]] = []
        for s_t, items in sel_1.items():
            bsnap, _, en_nms = snaps_1[s_t]
            labeled_1.extend(label_o1_snapshot_batch(
                bsnap, items, en_nms, H=H_use, thr=thr_use, batch_size=128, compile=False
            ))
        print(f"[O1] Stage 3 done ({time.perf_counter() - t_all:.1f}s): labeled_1={len(labeled_1)}", flush=True)

        X1 = np.stack([r["feat"] for r in labeled_1], axis=0)
        L1 = np.stack([r["legal"] for r in labeled_1], axis=0)
        Q1 = np.stack([r["q"] for r in labeled_1], axis=0)

        # 4. Compute B1 FeatureMask on full diverse sim trajectories vs real live companion.jsonl runs
        live_by_b: Dict[str, np.ndarray] = {}
        live_all = None
        if args.live_dirs:
            live_by_b = extract_live_o1_by_battle(args.live_dirs, P.units, max_runs=48)
        if live_by_b:
            b1_res = B1.compute_mask(
                sim_rows_1, live_by_b, binary_cols=O1_BINARY_COLS, col_names=O1_COL_NAMES
            )
            b1_mask = b1_res["mask"]
            b1_mu = b1_res["mu"]
            live_all = np.concatenate(list(live_by_b.values()), axis=0)
            b1_info = {
                "mode": "sim_vs_live",
                "n_battles": b1_res["n_battles"],
                "n_sim": b1_res["n_sim"],
                "n_live": b1_res["n_live"],
                "n_alive": b1_res["n_alive"],
                "n_muted": b1_res["n_muted"],
                "decision_cols_alive": {int(c): bool(b1_mask[c]) for c in O1_DECISION_COLS},
                "all_decision_cols_alive": all(bool(b1_mask[c]) for c in O1_DECISION_COLS),
                "muted_cols": [
                    {"col": c["col"], "name": c["name"], "reason": c["reason"], "ks": c["ks"], "med": c["median_battle_metric"]}
                    for c in b1_res["per_col"] if not c["alive"]
                ],
            }
        else:
            std_s = sim_rows_1.std(axis=0)
            b1_mask = std_s >= 1e-6
            b1_mu = sim_rows_1.mean(axis=0).astype(np.float32)
            b1_info = {
                "mode": "sim_only",
                "n_alive": int(b1_mask.sum()),
                "n_muted": int((~b1_mask).sum()),
                "decision_cols_alive": {int(c): bool(b1_mask[c]) for c in O1_DECISION_COLS},
                "all_decision_cols_alive": all(bool(b1_mask[c]) for c in O1_DECISION_COLS),
            }

        # 5. Distill Round 1
        print(f"[O1] Stage 4/7: B1 mask (alive={b1_info['n_alive']}/82, decision_alive={b1_info['all_decision_cols_alive']}) & Distill Round 1", flush=True)
        net_r1, info_r1 = train_o1_from_dataset(
            X1, L1, Q1, b1_mask=b1_mask, b1_mu=b1_mu, epochs=60, device=args.device, seed=42
        )
        print(f"[O1] Stage 4 done ({time.perf_counter() - t_all:.1f}s): r1_aborted={info_r1.get('aborted')} counts={info_r1.get('label_counts')}", flush=True)

        # 6. DAgger Round 2 (24 battles driven by net_r1 with ZERO overrides -> 80 re-branched states -> merged)
        info_r2 = None
        net_final = net_r1
        sim_rows_all = sim_rows_1
        if not info_r1.get("aborted") and n_dag_b > 0 and n_dag_s > 0:
            print(f"[O1] Stage 5/7: DAgger Round 2 (n_dag_b={n_dag_b}, n_dag_s={n_dag_s}, H={H_use}s)", flush=True)
            dag_scenes = S1B.generate_s1_scenes(n_dag_b, split="train", per_side=20, seed=610000)
            sim_rows_2, snaps_2 = _collect_o1_trajectories_and_snapshots(
                dag_scenes, tac_player, P, args.device,
                policy_net=net_r1, o4_net=None, snap_secs=(20, 60, 100, 145), limit_s=240, compile=False,
            )
            if sim_rows_2.shape[0] > 0:
                sim_rows_all = np.concatenate([sim_rows_1, sim_rows_2], axis=0)
            sel_2 = _select_stratified_items(snaps_2, n_dag_s)
            labeled_2: List[Dict[str, Any]] = []
            for s_t, items in sel_2.items():
                bsnap, _, en_nms = snaps_2[s_t]
                labeled_2.extend(label_o1_snapshot_batch(
                    bsnap, items, en_nms, H=H_use, thr=thr_use, batch_size=128, compile=False
                ))
            if labeled_2:
                X_m = np.concatenate([X1, np.stack([r["feat"] for r in labeled_2], axis=0)], axis=0)
                L_m = np.concatenate([L1, np.stack([r["legal"] for r in labeled_2], axis=0)], axis=0)
                Q_m = np.concatenate([Q1, np.stack([r["q"] for r in labeled_2], axis=0)], axis=0)
                # Refresh B1 mask with combined sim trajectories (base + DAgger!) before final distill
                if live_by_b:
                    b1_res = B1.compute_mask(
                        sim_rows_all, live_by_b, binary_cols=O1_BINARY_COLS, col_names=O1_COL_NAMES
                    )
                    b1_mask = b1_res["mask"]
                    b1_mu = b1_res["mu"]
                    b1_info = {
                        "mode": "sim_vs_live_merged",
                        "n_battles": b1_res["n_battles"],
                        "n_sim": b1_res["n_sim"],
                        "n_live": b1_res["n_live"],
                        "n_alive": b1_res["n_alive"],
                        "n_muted": b1_res["n_muted"],
                        "decision_cols_alive": {int(c): bool(b1_mask[c]) for c in O1_DECISION_COLS},
                        "all_decision_cols_alive": all(bool(b1_mask[c]) for c in O1_DECISION_COLS),
                        "muted_cols": [
                            {"col": c["col"], "name": c["name"], "reason": c["reason"], "ks": c["ks"], "med": c["median_battle_metric"]}
                            for c in b1_res["per_col"] if not c["alive"]
                        ],
                    }
                net_final, info_r2 = train_o1_from_dataset(
                    X_m, L_m, Q_m, b1_mask=b1_mask, b1_mu=b1_mu, epochs=80, device=args.device, seed=43
                )
            print(f"[O1] Stage 5 done ({time.perf_counter() - t_all:.1f}s): labeled_2={len(labeled_2)} r2_aborted={info_r2.get('aborted') if info_r2 else None}", flush=True)
        else:
            X_m, L_m, Q_m = X1, L1, Q1

        aborted = bool(info_r1.get("aborted") or (info_r2 is not None and info_r2.get("aborted")))
        gate_rep = None
        exam_rep = None
        wolf_rep = None
        if not aborted:
            print(f"[O1] Stage 6/7: B1 sim_live_gate + 24-pair 20x20 held-out exam vs O4", flush=True)
            if live_all is not None:
                gate_rep = B1.sim_live_gate(net_final, sim_rows_all, live_all, b1_mask, b1_mu, col_names=O1_COL_NAMES)
            exam_rep = run_o1_exam(
                net_final, tac_player, o4_ckpt=args.o4_ckpt, n_pairs=24, P=P, device=args.device, compile=False
            )
            print(f"[O1] Stage 7/7: wagging wolf exam ({time.perf_counter() - t_all:.1f}s)", flush=True)
            wolf_rep = run_wagging_wolf_exam(
                net_final, tac_player, n_scenes=8, P=P, device=args.device, compile=False
            )
            extra_meta = {
                "H": H_use,
                "thr": float(thr_use),
                "budget": bud,
                "pilot": pilot_rep,
                "b1": b1_info,
                "round1": info_r1,
                "round2_dagger": info_r2,
                "sim_live_gate": gate_rep,
                "exam": exam_rep,
                "wolf_exam": wolf_rep,
            }
            save_o1_branch(out_dir / "final.pt", net_final, extra=extra_meta)
            save_o1_branch(out_dir / "o1_branch.pt", net_final, extra=extra_meta)

        report = {
            "wall_s": round(time.perf_counter() - t_all, 2),
            "aborted": aborted,
            "H": H_use,
            "thr": round(float(thr_use), 4),
            "budget": bud,
            "pilot": pilot_rep,
            "b1": b1_info,
            "round1": info_r1,
            "round2_dagger": info_r2,
            "sim_live_gate": gate_rep,
            "exam": exam_rep,
            "wolf_exam": wolf_rep,
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    net = restore_o1_branch(args.ckpt, args.device)[0] if args.ckpt else OpBranchNet().to(args.device).eval()
    if args.cmd == "wolf_exam":
        rep = run_wagging_wolf_exam(net, tac_player, P=P, device=args.device, compile=False)
    else:
        rep = run_o1_exam(net, tac_player, o4_ckpt=args.o4_ckpt, P=P, device=args.device, compile=False)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
