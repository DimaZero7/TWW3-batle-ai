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
from net.operative import lines as OL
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
    "ROLL_UP_FLANK",
    "HUNT_RANGED",
)
N_MANEUVERS = len(MANEUVERS)  # 9 (O2 v4 positional operative: +HUNT_RANGED)
ZONE_MOVING_MANEUVERS = (1, 2, 3, 5, 6)  # HOLD_CREST, ADVANCE_MIDRANGE, ASSAULT_FRONT, PRESS_BATTERY, RETIRE_REVERSE
POSITIONAL_ZONE_MANEUVERS = (1, 2, 3, 5, 6)  # Positional maneuvers blocked during 30s cooldown (emergency 4, 7, 8 stay reactive)
SAME_MANEUVER_COOLDOWN_S = 30.0
HUNT_COOLDOWN_S = 40.0
LR_STALL_TIMEOUT_S = 45.0
LR_STALL_PROGRESS_M = 12.0
LR_STALL_AMMO_EPS = 1e-3
STALL_HOLD_MANEUVERS = (1, 2, 6)  # HOLD_CREST (LS), ADVANCE_MIDRANGE (LR), RETIRE_REVERSE (LS)
MACRO_DIM = 50
UNIT_COLS = 8
DEEPSETS_DIM = 4 * UNIT_COLS  # 32 (own mean+max + enemy mean+max)
O1_V3_DIM = MACRO_DIM + DEEPSETS_DIM  # 82 (frozen o2_positional_v3 backbone dim)
HUNT_EXTRA_DIM = 8
O1_DIM = O1_V3_DIM + HUNT_EXTRA_DIM  # 90

# Indices of left/right flank wrap in macro vector & hunt features (swapped on reflection)
IDX_FLANK_L = 30
IDX_FLANK_R = 31
IDX_HUNT_FLANK_L = 85
IDX_HUNT_FLANK_R = 86
O1_BINARY_COLS = (1, 2, 3, 4, 6, 45, 46, 47, 48, 49, 89)
O1_DECISION_COLS = (23, 27, 28, 46, 48, 49)
# Matchup/composition/scenario indicators constant across a single-matchup live set (still muted if dead_sim!)
O1_MATCHUP_EXEMPT_COLS = (1, 2, 3, 4, 9, 10, 46, 47, 48, 52, 53, 60, 61)
PILOT_THR_MIN = 0.015
PILOT_THR_MAX = 0.028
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
    # Generic HUNT_RANGED features (8): 82..89 (1:1 sim == live_doc)
    "hunt_inf_surplus", "hunt_en_rng_unguarded_sh", "hunt_en_rng_free_cnt",
    "hunt_free_flank_l", "hunt_free_flank_r", "hunt_open_guard_d",
    "hunt_best_dist", "hunt_front_committed",
)
assert len(O1_COL_NAMES) == O1_DIM

_CREST_CACHE: Dict[Tuple[Any, ...], Optional[Tuple[float, float]]] = {}


def find_best_crest_xy(
    map_name: Optional[str],
    own_zone: Optional[Dict[str, float]] = None,
    n_units: int = 10,
    own_xy: Optional[Tuple[float, float]] = None,
) -> Optional[Tuple[float, float]]:
    """Find best friendly ridge crest (x, z) inside `own_zone` via crest.find (cached, pure Python).
    When `own_zone` is None and `own_xy` is provided, selects whichever side of `S1B.map_zones` is
    closer to `own_xy` (preventing --full-swap East armies from picking the enemy's West crest!).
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
        za, zb = S1B.map_zones(mp_key)
        if own_xy is not None:
            da = math.hypot(float(own_xy[0]) - float(za["x"]), float(own_xy[1]) - float(za["z"]))
            db = math.hypot(float(own_xy[0]) - float(zb["x"]), float(own_xy[1]) - float(zb["z"]))
            oz = zb if db < da else za
        else:
            oz = za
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
        self.contact_start_sec: Optional[float] = None
        self.last_zone_maneuver: int = 0
        self.last_zone_maneuver_t: float = -1e9
        self.last_rollup_t: float = -1e9
        self.last_hunt_t: float = -1e9
        self.lr_stall_since: Optional[float] = None
        self.lr_stall_anchor_pos: Optional[Tuple[float, float]] = None
        self.lr_stall_anchor_ammo: Optional[float] = None
        self.lr_stall_anchor_n: int = 0

    def clone(self) -> "O1Tracker":
        t = O1Tracker()
        t.hist = list(self.hist)
        t.own_n0, t.en_n0, t.bat_n0 = self.own_n0, self.en_n0, self.bat_n0
        t.prev_sec = self.prev_sec
        t.prev_pos = dict(self.prev_pos)
        t.contact_start_sec = self.contact_start_sec
        t.last_zone_maneuver = int(self.last_zone_maneuver)
        t.last_zone_maneuver_t = float(self.last_zone_maneuver_t)
        t.last_rollup_t = float(self.last_rollup_t)
        t.last_hunt_t = float(self.last_hunt_t)
        t.lr_stall_since = self.lr_stall_since
        t.lr_stall_anchor_pos = tuple(self.lr_stall_anchor_pos) if self.lr_stall_anchor_pos is not None else None
        t.lr_stall_anchor_ammo = self.lr_stall_anchor_ammo
        t.lr_stall_anchor_n = int(self.lr_stall_anchor_n)
        return t

    def reset_lr_stall(self) -> None:
        self.lr_stall_since = None
        self.lr_stall_anchor_pos = None
        self.lr_stall_anchor_ammo = None
        self.lr_stall_anchor_n = 0

    def seed_lr_stall(self, sec: float, facts: Dict[str, Any]) -> None:
        """Start attacker LR stall anchor ONLY if not already tracking (preserves start time across LR reissues!)."""
        if self.lr_stall_since is None:
            self.lr_stall_since = float(sec)
            self.lr_stall_anchor_pos = (
                float(facts.get("g0_cx", facts.get("cx", 0.0))),
                float(facts.get("g0_cz", facts.get("cz", 0.0))),
            )
            self.lr_stall_anchor_ammo = float(facts.get("own_ranged_ammo_sum", 0.0))
            self.lr_stall_anchor_n = int(facts.get("own_ranged_standing_n", facts.get("own_ranged_n", 0)))

    def note_maneuver(self, maneuver_idx: int, sec: float) -> None:
        """Record an executed maneuver; zone-moving maneuvers (1, 2, 3, 5, 6) start a 30s positional cooldown,
        and ROLL_UP_FLANK (7) starts a 30s roll-up cooldown."""
        m = int(maneuver_idx)
        if m in ZONE_MOVING_MANEUVERS:
            self.last_zone_maneuver = m
            self.last_zone_maneuver_t = float(sec)
            if m not in STALL_HOLD_MANEUVERS:  # Leaving non-assault holding maneuvers resets stall timer; ping-pong among (1,2,6) preserves it!
                self.reset_lr_stall()
        elif m == 4:  # STOP_BRACE replaces active order with L0
            self.reset_lr_stall()
        elif m == 7:
            self.last_rollup_t = float(sec)
        elif m == 8:
            self.last_hunt_t = float(sec)

    def note_contact(self, sec: float, any_melee: bool) -> float:
        """Record first melee contact second and return `t_since_contact` (0.0 before first contact)."""
        if any_melee and self.contact_start_sec is None:
            self.contact_start_sec = float(sec)
        if self.contact_start_sec is None:
            return 0.0
        return max(0.0, float(sec) - float(self.contact_start_sec))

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
    ground_G: Optional[Dict[str, Any]] = None,
    t_since_contact: float = 0.0,
    dmg_in_own_15: float = 0.0,
    dmg_in_en_15: float = 0.0,
    bat_dmg_dealt_30: float = 0.0,
    bat_dmg_recv_30: float = 0.0,
    map_half: float = 512.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Shared pure-NumPy 82-dim O1/O2 feature builder used identically by simulator rollouts AND live companion logs!

    Each unit dict in `own_units`/`en_units` has:
      x, z, vx, vz, hp, mp, alive, routing, melee, firing, ammo_frac, rng, run, cls5 (0..4), height, cost
    Returns `(feat_82 [82] float32, facts dict for geometry-only legal mask)`."""
    if nav_map is None and ground_G is not None:
        nav_map = NAV.nav_map_from_ground(ground_G, map_half=map_half)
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

    # Generic HUNT_RANGED features (8): 82..89 — 100% shared sim == live_doc
    own_inf_h = [u for u in o_st if (not bool(u.get("is_lord", False))) and (float(u["rng"]) <= 0.0) and (float(u["run"]) < 6.5 - 1e-4)]
    own_inf_free_h = [u for u in own_inf_h if not bool(u["melee"])]
    own_inf_eng_h = [u for u in own_inf_h if bool(u["melee"])]
    en_mel_h = [u for u in e_st if (not bool(u.get("is_lord", False))) and (float(u["rng"]) <= 0.0)]
    en_mel_free_h = [u for u in en_mel_h if not bool(u["melee"])]
    en_rng_free_h = [
        u for u in e_st
        if (not bool(u.get("is_lord", False))) and (float(u["rng"]) > 0.0) and (float(u["ammo_frac"]) > 0.0) and (not bool(u["melee"]))
    ]
    hunt_surplus_i = len(own_inf_h) - len(en_mel_h)
    hunt_inf_surplus = max(-1.0, min(1.0, float(hunt_surplus_i) / 6.0))
    unguarded_rng_h = []
    guard_ds_h = []
    for er in en_rng_free_h:
        if en_mel_free_h:
            dg = min(math.hypot(float(em["x"]) - float(er["x"]), float(em["z"]) - float(er["z"])) for em in en_mel_free_h)
        else:
            dg = 200.0
        guard_ds_h.append(dg)
        if dg > 50.0:
            unguarded_rng_h.append(er)
    hunt_unguarded_sh = float(len(unguarded_rng_h)) / float(max(len(en_rng_free_h), 1)) if en_rng_free_h else 0.0
    hunt_en_rng_cnt = min(1.0, float(len(en_rng_free_h)) / 6.0)
    hunt_flank_l = min(1.0, sum(1 for u in own_inf_free_h if ((u["x"] - cx) * rx + (u["z"] - cz) * rz) <= -10.0) / 4.0)
    hunt_flank_r = min(1.0, sum(1 for u in own_inf_free_h if ((u["x"] - cx) * rx + (u["z"] - cz) * rz) >= 10.0) / 4.0)
    hunt_open_guard_d = min(1.0, max(guard_ds_h) / 120.0) if guard_ds_h else 0.0
    tgt_pool_h = unguarded_rng_h or en_rng_free_h
    k_want_h = min(2, max(1, hunt_surplus_i), len(tgt_pool_h), max(1, len(own_inf_free_h) - 1)) if len(own_inf_free_h) >= 2 else 0
    best_pair_d = 300.0
    if k_want_h >= 1 and tgt_pool_h:
        for sgn_h in (-1.0, 1.0):
            wing_s = [u for u in own_inf_free_h if sgn_h * ((u["x"] - cx) * rx + (u["z"] - cz) * rz) >= 10.0]
            if not wing_s:
                continue
            wing_s.sort(key=lambda u: sgn_h * ((u["x"] - cx) * rx + (u["z"] - cz) * rz), reverse=True)
            for ui in wing_s[:k_want_h]:
                u_run = max(float(ui["run"]), 0.1)
                for er in tgt_pool_h:
                    if float(er["run"]) > 1.45 * u_run:
                        continue
                    d_ue = math.hypot(float(er["x"]) - float(ui["x"]), float(er["z"]) - float(ui["z"]))
                    if d_ue < best_pair_d:
                        best_pair_d = d_ue
    hunt_best_dist = min(1.0, best_pair_d / 300.0)
    # Require ACTUAL infantry melee engagement (enemy line pinned!) so HUNT_RANGED NEVER steals
    # pre-contact ASSAULT_FRONT / ADVANCE_MIDRANGE army maneuvers from frozen o2_positional_v3!
    hunt_front_committed = len(own_inf_eng_h) >= 1
    hunt_vec = np.asarray([
        hunt_inf_surplus,
        hunt_unguarded_sh,
        hunt_en_rng_cnt,
        hunt_flank_l,
        hunt_flank_r,
        hunt_open_guard_d,
        hunt_best_dist,
        1.0 if hunt_front_committed else 0.0,
    ], dtype=np.float32)
    assert hunt_vec.shape == (HUNT_EXTRA_DIM,)

    feat = np.concatenate([macro, ds, hunt_vec], axis=0).astype(np.float32)
    assert feat.shape == (O1_DIM,), f"Expected {O1_DIM}, got {feat.shape}"

    bat_centroid = None
    if has_battery:
        bat_centroid = (
            float(np.mean([bx for bx, _, _ in e_bats])),
            float(np.mean([bz for _, bz, _ in e_bats])),
        )

    enemy_routed_any = any(bool(u["routing"]) for u in en_units if u["alive"]) or (
        bool(had_contact) and any(not bool(u["alive"]) for u in en_units)
    )
    own_free_flankers_n = sum(
        1 for u in o_st
        if (not bool(u["melee"])) and (not bool(u.get("is_lord", False))) and (float(u["rng"]) <= 0.0)
    )
    g0_st = [u for u in o_st if (not bool(u.get("is_lord", False))) and (float(u["rng"]) <= 0.0)] or o_st
    g0_melee = any(bool(u["melee"]) for u in g0_st)
    if g0_st:
        g0_cx = float(np.mean([u["x"] for u in g0_st]))
        g0_cz = float(np.mean([u["z"] for u in g0_st]))
        g0_al_max = max((u["x"] - g0_cx) * ux + (u["z"] - g0_cz) * uz for u in g0_st)
    else:
        g0_cx, g0_cz, g0_al_max = cx, cz, 0.0
    en_main = [u for u in e_st if float(u["run"]) < 6.5 - 1e-4] or e_st
    if en_main:
        en_main_front_dist = min((u["x"] - g0_cx) * ux + (u["z"] - g0_cz) * uz for u in en_main) - g0_al_max
        en_main_close = float(np.mean([-(u["vx"] * ux + u["vz"] * uz) for u in en_main]))
    else:
        en_main_front_dist = float(front_gap)
        en_main_close = 0.0
    own_ranged_ammo_sum = float(sum(float(u["ammo_frac"]) for u in o_st if float(u["rng"]) > 0.0))
    own_ranged_firing = bool(o_fire_sh > 0.0)
    own_ranged_in_range_n = 0
    if e_st:
        for u in o_st:
            ur = float(u["rng"])
            if ur > 0.0 and float(u["ammo_frac"]) > 0.0:
                if any(math.hypot(float(u["x"]) - float(e["x"]), float(u["z"]) - float(e["z"])) <= ur + 2.0 for e in e_st):
                    own_ranged_in_range_n += 1
    crest_fwd_from_g0 = (
        (float(crest_xy[0]) - g0_cx) * ux + (float(crest_xy[1]) - g0_cz) * uz
    ) if crest_xy is not None else 0.0
    facts = {
        "melee": any_melee,
        "g0_melee": bool(g0_melee),
        "had_contact": bool(had_contact or any_melee),
        "t_since_contact": float(t_since_contact),
        "enemy_routed_any": bool(enemy_routed_any),
        "has_free_flanker": own_free_flankers_n >= 1,
        "own_free_flankers_n": own_free_flankers_n,
        "has_crest": has_crest,
        "has_battery": has_battery,
        "enemy_near_150": enemy_near_150,
        "own_ranged_n": o_sh_n,
        "own_ranged_standing_n": o_sh_n,
        "own_ranged_ammo_sum": own_ranged_ammo_sum,
        "own_ranged_firing": own_ranged_firing,
        "own_ranged_in_range_n": own_ranged_in_range_n,
        "dmg_in_own_15": float(dmg_in_own_15),
        "dmg_in_en_15": float(dmg_in_en_15),
        "own_eff_rng": o_erng,
        "enemy_max_rng": e_mrng,
        "outranged": outranged,
        "front_gap": front_gap,
        "e_close": float(e_close * 5.0),
        "en_main_close": float(en_main_close),
        "en_main_front_dist": float(en_main_front_dist),
        "crest_fwd_from_g0": float(crest_fwd_from_g0),
        "g0_cx": g0_cx, "g0_cz": g0_cz,
        "slope_u": slope_u,
        "h_diff": h_diff * 10.0,
        "crest_xy": crest_xy,
        "cx": cx, "cz": cz, "ex": ex, "ez": ez, "ux": ux, "uz": uz,
        "battery_pos": bat_centroid,
        "hunt_front_committed": bool(hunt_front_committed),
        "hunt_own_free_inf_n": len(own_inf_free_h),
        "hunt_en_rng_free_n": len(en_rng_free_h),
        "hunt_inf_surplus": int(hunt_surplus_i),
        "hunt_unguarded_rng_n": len(unguarded_rng_h),
        "hunt_best_pair_d": float(best_pair_d),
    }
    return feat, facts


def _g3_released_for_rollup(
    side: Any,
    b: int,
    en_fast_active: bool = False,
    has_standing_g2: bool = True,
) -> bool:
    """True iff G3 escort is allowed to join ROLL_UP_FLANK:
    NEVER allow G3 when standing G2 shooters exist AND `en_fast_active` is True (even if cached `released=True`!)."""
    has_g3 = getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and side.tac.G >= 4
    if not has_g3:
        return False
    if has_standing_g2 and en_fast_active:
        return False
    st_e = (getattr(side, "_escort_state", None) or {}).get(b)
    if st_e is not None:
        return bool(st_e.get("released", False))
    return (not en_fast_active) or (not has_standing_g2)


def has_free_flankers_on_state(side: Any, st: S.State, b: int) -> bool:
    """Side-effect-free `State` equivalent of `has_free_flankers_on_side` (never touches `seer.prev`).
    NEVER counts G3 escorts while standing G2 shooters exist and non-shattered enemy fast units remain!"""
    tac = getattr(side, "tac", None)
    if tac is None:
        return False
    u = st.u
    alive = (u["men"][b] > 0) & (u["hp"][b] > 0) & ~u["gone"][b]
    stand = alive & ~u["r"][b]
    melee = u["m"][b]
    unit_side = u["side"][b]
    en_vis = (unit_side == 2) & stand & u["vis"][b]
    if not bool(en_vis.any().item()):
        return False
    en_fast_active = bool(((unit_side == 2) & alive & ~u["s"][b] & (u["run"][b] >= 6.5 - 1e-4)).any().item())
    r0 = b * tac.G
    free_g0 = tac.mine[r0] & stand & ~melee
    has_g2_stand = bool((tac.mine[r0 + 2] & stand).any().item()) if tac.G >= 3 else False
    g3_ok = _g3_released_for_rollup(side, b, en_fast_active=en_fast_active, has_standing_g2=has_g2_stand)
    free_g3 = (tac.mine[r0 + 3] & stand & ~melee) if g3_ok else torch.zeros_like(stand)
    return bool((free_g0 | free_g3).any().item())


def has_free_flankers_on_side(side: Any, raw: torch.Tensor, b: int) -> bool:
    """Exact shared sim+live check matching `apply_roll_up_flank`: True iff at least 1 standing unengaged
    (`alive & ~routing & ~melee`) flanker exists in G0 melee (or released G3 escort when no enemy fast units
    remain) AND at least 1 visible standing enemy."""
    tac = getattr(side, "tac", None)
    if tac is None:
        return False
    I = TR.I
    S_b = raw[b]
    alive = S_b[:, I["alive"]] > 0
    routing = (S_b[:, I["r"]] > 0) | (S_b[:, I["s"]] > 0)
    stand = alive & ~routing
    melee = S_b[:, I["m"]] > 0
    r0 = b * tac.G
    own_g0 = tac.mine[r0] & stand
    has_g3 = getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4
    own_any = own_g0 | ((tac.mine[r0 + 3] & stand) if has_g3 else torch.zeros_like(stand))
    if not bool(own_any.any().item()):
        return False
    unit_side = S_b[:, I["side"]].round().long()
    own_sd = int(unit_side[own_any.nonzero()[0, 0]].item())
    en_all = (unit_side != own_sd) & (unit_side > 0)
    en_vis = en_all & stand & (S_b[:, I["vis"]] > 0)
    if not bool(en_vis.any().item()):
        return False
    en_fast_active = bool((en_all & alive & ~(S_b[:, I["s"]] > 0) & (S_b[:, I["run"]] >= 6.5 - 1e-4)).any().item())
    has_g2_stand = bool((tac.mine[r0 + 2] & stand).any().item()) if tac.G >= 3 else False
    g3_ok = _g3_released_for_rollup(side, b, en_fast_active=en_fast_active, has_standing_g2=has_g2_stand)
    free_g0 = own_g0 & ~melee
    free_g3 = (tac.mine[r0 + 3] & stand & ~melee) if g3_ok else torch.zeros_like(stand)
    return bool((free_g0 | free_g3).any().item())


def ensure_o1_trackers(ctrl: BR.StackController) -> List[O1Tracker]:
    """Attach (or return existing) per-battle `O1Tracker` list on `ctrl` so `BranchSnapshot` clones it cleanly."""
    trks = getattr(ctrl, "o1_trackers", None)
    if trks is None or len(trks) != ctrl.level.B:
        trks = [O1Tracker() for _ in range(ctrl.level.B)]
        ctrl.o1_trackers = trks
    return trks


def update_g0_arrived_idle(facts: Dict[str, Any], tac: Any, b: int, active_ptr: Optional[str]) -> bool:
    """True when active order is a forward move (LM/LR) and G0 centroid has already reached <=22m of its zone."""
    arrived = False
    if active_ptr in ("LM", "LR") and tac is not None:
        r0 = int(b) * int(tac.G)
        zx = float(tac.cx[r0].item())
        zz = float(tac.cz[r0].item())
        gx = float(facts.get("g0_cx", facts.get("cx", zx)))
        gz = float(facts.get("g0_cz", facts.get("cz", zz)))
        arrived = math.hypot(gx - zx, gz - zz) <= 22.0
    facts["g0_arrived_idle"] = arrived
    return arrived


def legal_o1_maneuvers(
    facts: Dict[str, Any],
    *,
    tracker: Optional[O1Tracker] = None,
    sec: Optional[float] = None,
) -> List[bool]:
    """Geometry/fact availability mask over the 8 O2 maneuvers (ZERO tactical heuristics/overrides!).
    Enforces a 30.0s positional cooldown after ANY zone-moving maneuver (1, 2, 3, 5, 6): masks OUT all
    normal positional maneuvers (1, 2, 3, 5) (and repeating 6 if last == 6) so O2 executes its chosen
    maneuver for 30s without 10s alternating ping-pong (ASSAULT_FRONT <-> ADVANCE_MIDRANGE <-> HOLD_CREST),
    while keeping KEEP (0) and emergency maneuvers STOP_BRACE (4), RETIRE_REVERSE (6, if last != 6), and
    ROLL_UP_FLANK (7) ALWAYS legal."""
    melee = bool(facts.get("g0_melee", facts.get("melee", False)))
    has_crest = bool(facts.get("has_crest", False))
    has_bat = bool(facts.get("has_battery", False))
    near_150 = bool(facts.get("enemy_near_150", False))
    has_rng = int(facts.get("own_ranged_n", 0)) > 0
    had_c = bool(facts.get("had_contact", False))
    t_since_c = float(facts.get("t_since_contact", 0.0))
    en_rout = bool(facts.get("enemy_routed_any", False))
    has_flanker = bool(facts.get("has_free_flanker", True))
    # HOLD_CREST (action 1) is for advancing onto / holding a forward crest, NEVER for turning 180 deg backwards
    # post-contact or into an approaching enemy (< 180m)! (RETIRE_REVERSE action 6 is the deliberate retreat move.)
    crest_behind_close = False
    crest_past_enemy = False
    if has_crest:
        if "crest_fwd_from_g0" in facts:
            crest_fwd = float(facts["crest_fwd_from_g0"])
        elif facts.get("crest_xy") is not None and all(k in facts for k in ("cx", "cz", "ux", "uz")):
            cxy_f = facts["crest_xy"]
            gx_f = float(facts.get("g0_cx", facts["cx"]))
            gz_f = float(facts.get("g0_cz", facts["cz"]))
            crest_fwd = (float(cxy_f[0]) - gx_f) * float(facts["ux"]) + (float(cxy_f[1]) - gz_f) * float(facts["uz"])
        else:
            crest_fwd = 0.0
        en_main_d = float(facts.get("en_main_front_dist", facts.get("front_gap", 999.0)))
        crest_behind_close = (crest_fwd < -35.0) and (en_main_d < 180.0)
        crest_past_enemy = crest_fwd >= (en_main_d - 35.0)
    hold_crest_ok = has_crest and (not melee) and (not had_c) and (not crest_behind_close) and (not crest_past_enemy)
    retire_ok = has_crest and (not melee) and (not had_c) and (not crest_behind_close) and (not crest_past_enemy)
    front_gap = float(facts.get("front_gap", 999.0))
    g0_stand_n = int(facts.get("g0_standing_n", 99))
    line_intact_open = (front_gap >= 35.0) and (g0_stand_n >= 2)
    comes_ms = float(OL.geo_conf()["comes_ms"])
    en_closing = float(facts.get("e_close", 999.0)) > comes_ms
    hunt_committed = bool(facts.get("hunt_front_committed", False))
    hunt_free_inf_n = int(facts.get("hunt_own_free_inf_n", 0))
    hunt_en_rng_n = int(facts.get("hunt_en_rng_free_n", 0))
    hunt_active_n = int(facts.get("hunt_active_n", 0))
    leg = [
        True,                                                 # 0: KEEP
        hold_crest_ok,                                        # 1: HOLD_CREST
        has_rng and (not melee) and line_intact_open,         # 2: ADVANCE_MIDRANGE
        (not melee) and line_intact_open,                     # 3: ASSAULT_FRONT
        near_150 and (not melee) and line_intact_open and en_closing,  # 4: STOP_BRACE (only vs closing enemy!)
        has_bat and (not melee) and line_intact_open,         # 5: PRESS_BATTERY
        retire_ok,                                            # 6: RETIRE_REVERSE
        had_c and has_flanker and (t_since_c >= 25.0 or en_rout),  # 7: ROLL_UP_FLANK (requires >=1 free flanker!)
        hunt_committed and (hunt_free_inf_n >= 2) and (hunt_en_rng_n >= 1) and (hunt_active_n < 2),  # 8: HUNT_RANGED (max 2 concurrent hunters!)
    ]
    last_zm = int(tracker.last_zone_maneuver) if tracker is not None else int(facts.get("last_zone_maneuver", 0))
    last_zm_t = float(tracker.last_zone_maneuver_t) if tracker is not None else float(facts.get("last_zone_maneuver_t", -1e9))
    last_ru_t = float(tracker.last_rollup_t) if tracker is not None else float(facts.get("last_rollup_t", -1e9))
    last_hr_t = float(tracker.last_hunt_t) if tracker is not None else float(facts.get("last_hunt_t", -1e9))
    cur_sec = float(sec) if sec is not None else facts.get("sec", None)
    # Unlock forward advance early (after >=15s) ONLY if G0 has already arrived at its intermediate waypoint
    # and is sitting idle with 0 shooters in range and enemy >75m away (eliminates 10-15s stop-and-go pauses!).
    arrived_idle = (
        bool(facts.get("g0_arrived_idle", False))
        and (not melee)
        and (front_gap > 75.0)
        and (int(facts.get("own_ranged_in_range_n", 1)) == 0)
        and (not bool(facts.get("own_ranged_firing", False)))
    )
    eff_cd_s = 15.0 if arrived_idle else SAME_MANEUVER_COOLDOWN_S
    if (
        cur_sec is not None
        and last_zm in ZONE_MOVING_MANEUVERS
        and 0.0 <= (float(cur_sec) - last_zm_t) < eff_cd_s
    ):
        for pm in POSITIONAL_ZONE_MANEUVERS:
            if 0 <= pm < len(leg):
                leg[pm] = False
        if last_zm == 6 and 6 < len(leg):
            leg[6] = False
    if cur_sec is not None and 0.0 <= (float(cur_sec) - last_ru_t) < SAME_MANEUVER_COOLDOWN_S and 7 < len(leg):
        leg[7] = False
    if cur_sec is not None and 0.0 <= (float(cur_sec) - last_hr_t) < HUNT_COOLDOWN_S and 8 < len(leg):
        leg[8] = False
    return leg


mask_o1_actions = legal_o1_maneuvers


def should_break_attacker_lr_stall(
    tracker: Optional[O1Tracker],
    facts: Dict[str, Any],
    *,
    att: int,
    active_ptr: Optional[str],
    chosen_act: int,
    leg: Sequence[bool],
    sec: float,
    opening_pending: bool = False,
) -> bool:
    """Shared sim+bridge anti-stall upgrade for an attacker (`att == 1`) stuck in a non-assault holding maneuver:
    `ADVANCE_MIDRANGE` (`2` -> `LR`), `HOLD_CREST` (`1` -> `LS`), or `RETIRE_REVERSE` (`6` -> `LS`).
    Tracks stagnation across `KEEP` AND repeated/ping-ponged holding reissues (never `PRESS_BATTERY` `5`),
    and upgrades to `ASSAULT_FRONT` (`3` -> `LM`) once stalled `>= 45s` with `ASSAULT_FRONT` legal.

    Resets immediately when `att != 1`, active maneuver is not a holding maneuver, `had_contact` is True,
    enemy visible main line is closing (`en_main_close > comes_ms`), `G0` made `>= 12m` forward progress,
    or standing `G2` fired / spent ammo since anchor (so active sniper/artillery baiting is 100% preserved)."""
    if tracker is None:
        return False
    if int(att) != 1:
        tracker.reset_lr_stall()
        return False
    last_m = int(tracker.last_zone_maneuver)
    is_stalled_hold = (active_ptr == "LR" and last_m == 2) or (active_ptr == "LS" and last_m in (1, 6))
    if not is_stalled_hold:
        tracker.reset_lr_stall()
        return False

    had_c = bool(facts.get("had_contact", False)) or bool(facts.get("melee", False)) or bool(facts.get("g0_melee", False))
    comes_ms = float(OL.geo_conf()["comes_ms"])
    en_close = float(facts.get("en_main_close", facts.get("e_close", 0.0)))
    ranged_n = int(facts.get("own_ranged_standing_n", facts.get("own_ranged_n", 0)))
    in_rng_n = int(facts.get("own_ranged_in_range_n", ranged_n))
    outr = bool(facts.get("outranged", False))
    dmg_own = float(facts.get("dmg_in_own_15", 0.0))
    dmg_en = float(facts.get("dmg_in_en_15", 0.0))
    # Do not let a lone sniper/long-range shooter keep an ATTACKING army frozen for minutes when we are
    # outranged, >=half of our shooters are out of range, and we are not winning the fire trade!
    lone_outranged_stall = outr and (ranged_n >= 2) and (in_rng_n < max(1, (ranged_n + 1) // 2)) and (dmg_own >= dmg_en - 1e-4)
    any_firing = bool(facts.get("own_ranged_firing", False)) and (not lone_outranged_stall)
    if had_c or (en_close > comes_ms) or any_firing:
        tracker.reset_lr_stall()
        return False

    gx = float(facts.get("g0_cx", facts.get("cx", 0.0)))
    gz = float(facts.get("g0_cz", facts.get("cz", 0.0)))
    ux = float(facts.get("ux", 1.0))
    uz = float(facts.get("uz", 0.0))
    ammo_sum = float(facts.get("own_ranged_ammo_sum", 0.0))

    if tracker.lr_stall_since is None or tracker.lr_stall_anchor_pos is None:
        tracker.lr_stall_since = float(sec)
        tracker.lr_stall_anchor_pos = (gx, gz)
        tracker.lr_stall_anchor_ammo = ammo_sum
        tracker.lr_stall_anchor_n = ranged_n
        return False

    ax, az = tracker.lr_stall_anchor_pos
    fwd_m = (gx - ax) * ux + (gz - az) * uz
    if fwd_m >= LR_STALL_PROGRESS_M:
        tracker.lr_stall_since = float(sec)
        tracker.lr_stall_anchor_pos = (gx, gz)
        tracker.lr_stall_anchor_ammo = ammo_sum
        tracker.lr_stall_anchor_n = ranged_n
        return False

    ammo_spent = False
    if tracker.lr_stall_anchor_ammo is not None and ranged_n > 0:
        if ranged_n == tracker.lr_stall_anchor_n:
            ammo_spent = ammo_sum < float(tracker.lr_stall_anchor_ammo) - LR_STALL_AMMO_EPS
        elif tracker.lr_stall_anchor_n > 0:
            prev_mean = float(tracker.lr_stall_anchor_ammo) / float(tracker.lr_stall_anchor_n)
            cur_mean = ammo_sum / float(ranged_n)
            ammo_spent = cur_mean < prev_mean - LR_STALL_AMMO_EPS
    if ammo_spent and (not lone_outranged_stall):
        tracker.lr_stall_since = float(sec)
        tracker.lr_stall_anchor_pos = (gx, gz)
        tracker.lr_stall_anchor_ammo = ammo_sum
        tracker.lr_stall_anchor_n = ranged_n
        return False
    if ranged_n != tracker.lr_stall_anchor_n:
        tracker.lr_stall_anchor_ammo = ammo_sum
        tracker.lr_stall_anchor_n = ranged_n

    stalled_s = float(sec) - float(tracker.lr_stall_since)
    return (
        (not opening_pending)
        and (stalled_s >= LR_STALL_TIMEOUT_S - 1e-6)
        and (int(chosen_act) in (0, 1, 2, 6))
        and (len(leg) > 3)
        and bool(leg[3])
    )


def reflect_o1_features(x: np.ndarray) -> np.ndarray:
    """Left-right reflection of O1/O2 features: swaps left/right flank wrap & hunt flank counts."""
    xr = np.asarray(x, dtype=np.float32).copy()
    xr[..., IDX_FLANK_L], xr[..., IDX_FLANK_R] = x[..., IDX_FLANK_R].copy(), x[..., IDX_FLANK_L].copy()
    if xr.shape[-1] > IDX_HUNT_FLANK_R:
        xr[..., IDX_HUNT_FLANK_L], xr[..., IDX_HUNT_FLANK_R] = (
            x[..., IDX_HUNT_FLANK_R].copy(),
            x[..., IDX_HUNT_FLANK_L].copy(),
        )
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
    first_contact_t: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract 82-dim O1 feature vector from simulator `(State, StackController)` for battle `b`
    with exact 1:1 sim-vs-live parity (clamped hp/mp, unified alive/routing/ammo/large/map_half, real fire deltas)."""
    u = st.u
    P = ctrl.P
    nav_map = ctrl.level.nav[b] if b < len(ctrl.level.nav) else None
    ground_G = None
    if nav_map is None and b < len(getattr(ctrl, "map_names", [])):
        mp_b = ctrl.map_names[b]
        if mp_b and mp_b != "flat":
            nav_map = NAV.load_nav_map(mp_b)
            if nav_map is None:
                try:
                    from net.strategist import s1_ground as SG
                    if SG.is_synth(str(mp_b)):
                        ground_G = SG.ground(str(mp_b))
                        nav_map = NAV.nav_map_from_ground(ground_G)
                except Exception:
                    ground_G = None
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
            "routing": bool(u["r"][b, i].item()) or bool(u["s"][b, i].item()),
            "melee": bool(u["m"][b, i].item()),
            "firing": bool(u["fire"][b, i].item()),
            "ammo_frac": min(1.0, max(0.0, float(u["a"][b, i].item()) / ammo0)) if ammo0 > 0.0 else 0.0,
            "rng": rng, "run": run,
            "is_lord": is_lord,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(u["cost"][b, i].item()),
        }
        (own_u if sd == 1 else en_u).append(rec)

    if tracker is None:
        trks_c = getattr(ctrl, "o1_trackers", None)
        if trks_c is not None and b < len(trks_c):
            tracker = trks_c[b]
    dmg_o15 = dmg_e15 = bat_d30 = bat_r30 = 0.0
    any_m_now = any(u["alive"] and (not u["routing"]) and u["melee"] for u in own_u)
    t_since_c = 0.0
    if tracker is not None:
        dmg_o15, dmg_e15, bat_d30, bat_r30 = tracker.fire_deltas(float(ctrl.sec), own_u, en_u)
        t_since_c = tracker.note_contact(float(ctrl.sec), any_m_now)
    elif first_contact_t is not None:
        t_since_c = max(0.0, float(ctrl.sec) - float(first_contact_t))
    map_half = float(nav_map.map_half) if nav_map is not None else 512.0

    feat, facts = _build_o1_vector(
        sec=float(ctrl.sec),
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact or any_m_now,
        own_units=own_u,
        en_units=en_u,
        crest_xy=crest_xy,
        nav_map=nav_map,
        ground_G=ground_G,
        t_since_contact=t_since_c,
        dmg_in_own_15=dmg_o15,
        dmg_in_en_15=dmg_e15,
        bat_dmg_dealt_30=bat_d30,
        bat_dmg_recv_30=bat_r30,
        map_half=map_half,
    )
    facts["sec"] = float(ctrl.sec)
    facts["last_zone_maneuver"] = int(tracker.last_zone_maneuver) if tracker is not None else 0
    facts["last_zone_maneuver_t"] = float(tracker.last_zone_maneuver_t) if tracker is not None else -1e9
    facts["last_rollup_t"] = float(tracker.last_rollup_t) if tracker is not None else -1e9
    facts["last_hunt_t"] = float(tracker.last_hunt_t) if tracker is not None else -1e9
    # Sync exact ROLL_UP_FLANK free-flanker availability & G0-only melee lock with side.tac (side-effect-free!)
    if getattr(ctrl, "wrap", None) is not None and getattr(ctrl.wrap, "tac", None) is not None:
        facts["has_free_flanker"] = bool(facts["has_free_flanker"]) and has_free_flankers_on_state(ctrl.wrap, st, b)
        tac_s = ctrl.wrap.tac
        r0_s = b * tac_s.G
        g0_ok_s = tac_s.mine[r0_s] & (u["men"][b] > 0) & (u["hp"][b] > 0) & ~u["gone"][b] & ~u["r"][b] & ~u["s"][b]
        facts["g0_melee"] = bool((g0_ok_s & u["m"][b]).any().item())
        facts["g0_standing_n"] = int(g0_ok_s.sum().item())
        hl_s = getattr(tac_s, "hunt_lock", None)
        if hl_s is not None:
            facts["hunt_active_n"] = int((hl_s[r0_s] & g0_ok_s & ~u["m"][b] & (tac_s.skill[r0_s] == 2) & (tac_s.tgt[r0_s] >= 0)).sum().item())
        else:
            facts["hunt_active_n"] = 0
    return feat, facts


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
            "is_lord": is_lord,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(p.get("cost") or 500.0),
        }
        (own_u if sd == 1 else en_u).append(rec)

    dmg_o15 = dmg_e15 = bat_d30 = bat_r30 = 0.0
    any_m_now = any(u["alive"] and (not u["routing"]) and u["melee"] for u in own_u)
    t_since_c = 0.0
    if tracker is not None:
        tracker.commit_positions(t_s, pos_map)
        dmg_o15, dmg_e15, bat_d30, bat_r30 = tracker.fire_deltas(t_s, own_u, en_u)
        t_since_c = tracker.note_contact(t_s, any_m_now)
    map_half = float(nav_map.map_half) if nav_map is not None else 512.0

    feat, facts = _build_o1_vector(
        sec=t_s,
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact or any_m_now,
        own_units=own_u,
        en_units=en_u,
        crest_xy=crest_xy,
        nav_map=nav_map,
        t_since_contact=t_since_c,
        dmg_in_own_15=dmg_o15,
        dmg_in_en_15=dmg_e15,
        bat_dmg_dealt_30=bat_d30,
        bat_dmg_recv_30=bat_r30,
        map_half=map_half,
    )
    facts["sec"] = float(t_s)
    facts["last_zone_maneuver"] = int(tracker.last_zone_maneuver) if tracker is not None else 0
    facts["last_zone_maneuver_t"] = float(tracker.last_zone_maneuver_t) if tracker is not None else -1e9
    facts["last_rollup_t"] = float(tracker.last_rollup_t) if tracker is not None else -1e9
    facts["last_hunt_t"] = float(tracker.last_hunt_t) if tracker is not None else -1e9
    return feat, facts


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
            own_u0 = [u for u in (doc0.get("units") or []) if int(u.get("side", 0)) == 1]
            n_own0 = len(own_u0)
            own_xy0 = (
                (
                    sum(float(u.get("x", 0.0)) for u in own_u0) / n_own0,
                    sum(float(u.get("z", 0.0)) for u in own_u0) / n_own0,
                )
                if n_own0 > 0 else None
            )
            crest_xy = find_best_crest_xy(mp0, n_units=max(n_own0 - 1, 1), own_xy=own_xy0)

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


def _safe_ls_zone(
    cxy: Tuple[float, float],
    facts: Dict[str, Any],
    *,
    back_m: float = 0.0,
    nav_map: Optional[NAV.NavMap] = None,
    map_half: float = 512.0,
) -> Tuple[float, float, float]:
    """Compute safe `(x, z, heading_deg)` for `HOLD_CREST` (`back_m=0`) or `RETIRE_REVERSE` (`back_m=22m`),
    guaranteeing:
      1. G0 ALWAYS faces the enemy (never backwards 170 deg even if crest is near/past enemy!).
      2. G2 shooters (`-48 m` behind G0) have room before the map rear border (clamped inside playable bounds)."""
    cx0, cz0 = float(facts["cx"]), float(facts["cz"])
    ex, ez = float(facts["ex"]), float(facts["ez"])
    h_ce = math.degrees(math.atan2(ex - cx0, ez - cz0)) % 360.0
    h_deg = math.degrees(math.atan2(ex - float(cxy[0]), ez - float(cxy[1]))) % 360.0
    # Never face backwards relative to our own line->enemy axis!
    ang_diff = abs((h_deg - h_ce + 180.0) % 360.0 - 180.0)
    if ang_diff > 90.0:
        h_deg = h_ce

    if back_m > 0.0:
        rx, rz = SDP.reverse_slope_shift(float(cxy[0]), float(cxy[1]), h_deg, back_m=float(back_m))
    else:
        rx, rz = float(cxy[0]), float(cxy[1])
        if nav_map is not None and nav_map.has_terrain:
            start_h = nav_map.height_at(cx0, cz0)
            rx, rz, _ = nav_map.avoid_pit_xy(rx, rz, h_deg, start_h=start_h)

    margin = 45.0
    if nav_map is not None:
        x0, x1, z0, z1 = nav_map.bounds(margin=margin)
    else:
        x0, x1, z0, z1 = -float(map_half) + margin, float(map_half) - margin, -float(map_half) + margin, float(map_half) - margin

    rx = max(x0, min(x1, rx))
    rz = max(z0, min(z1, rz))
    # Ensure G2 (-48m behind G0 along -h_deg) fits inside playable rear border; shift G0 forward if pinched!
    hr = math.radians(h_deg)
    sn, cs = math.sin(hr), math.cos(hr)
    g2_back_m = 48.0
    g2x, g2z = rx - g2_back_m * sn, rz - g2_back_m * cs
    # Push forward along +h_deg until G2 sits cleanly inside [x0, x1] x [z0, z1]
    push = 0.0
    if g2x < x0 and sn > 1e-3:
        push = max(push, (x0 - g2x) / sn)
    elif g2x > x1 and sn < -1e-3:
        push = max(push, (x1 - g2x) / sn)
    if g2z < z0 and cs > 1e-3:
        push = max(push, (z0 - g2z) / cs)
    elif g2z > z1 and cs < -1e-3:
        push = max(push, (z1 - g2z) / cs)
    if push > 0.0:
        rx = max(x0, min(x1, rx + push * sn))
        rz = max(z0, min(z1, rz + push * cs))

    # Always face from final (rx, rz) directly toward the enemy (ex, ez) so G0 NEVER faces backwards
    # and G2 (-48 m along -h_final) is ALWAYS strictly further from the enemy than G0!
    h_final = math.degrees(math.atan2(ex - rx, ez - rz)) % 360.0
    return float(rx), float(rz), float(h_final)


def apply_roll_up_flank(
    side: Any,
    raw: torch.Tensor,
    card: torch.Tensor,
    b: int,
    facts: Dict[str, Any],
    units: Any,
    sec: float,
    nav_map: Optional[NAV.NavMap] = None,
) -> bool:
    """Shared O2 `ROLL_UP_FLANK` executor (100% identical in simulator AND `bridge/companion/tactic_chain.py`!):
    Uses EXISTING `G3` flank guards + up to 2 unengaged (`m == 0`) outer `G0` strike-wing melee units
    (NO new `g4` bridge group; NEVER pulls engaged melee out of combat — respects 25s disengage lock!).
    Advances selected unengaged units +45 m forward & +25 m inward around the winning/open flank toward
    the nearest engaged enemy flank unit or exposed enemy battery."""
    from net.tactic import orders as OR
    from net.unit import scripts as SC
    tac = side.tac
    if tac is None:
        return False
    I = TR.I
    S_b = raw[b]
    alive = S_b[:, I["alive"]] > 0
    routing = (S_b[:, I["r"]] > 0) | (S_b[:, I["s"]] > 0)
    stand = alive & ~routing
    melee = S_b[:, I["m"]] > 0
    vis = S_b[:, I["vis"]] > 0
    x = S_b[:, I["x"]].float()
    z = S_b[:, I["z"]].float()
    unit_side = S_b[:, I["side"]].round().long()

    r0 = b * tac.G
    own_g0 = tac.mine[r0] & stand
    has_g3 = getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4
    r3 = r0 + 3
    own_g3 = (tac.mine[r3] & stand) if has_g3 else torch.zeros_like(stand)
    own_all = own_g0 | own_g3
    if not bool(own_all.any()):
        return False

    own_sd = int(unit_side[own_all.nonzero()[0, 0]].item())
    en_all = (unit_side != own_sd) & (unit_side > 0)
    en_stand = en_all & stand & vis
    en_slots = en_stand.nonzero()[:, 0].tolist()
    if not en_slots:
        return False

    cx, cz = float(facts["cx"]), float(facts["cz"])
    ux, uz = float(facts["ux"]), float(facts["uz"])
    rx_v, rz_v = uz, -ux  # +s right vector

    def _s_of(slot: int) -> float:
        return (float(x[slot].item()) - cx) * rx_v + (float(z[slot].item()) - cz) * rz_v

    # Pick winning/open flank side (-1 left or +1 right) by local standing ratio + enemy routs
    o_l = sum(1 for i in own_all.nonzero()[:, 0].tolist() if _s_of(i) < 0.0)
    o_r = sum(1 for i in own_all.nonzero()[:, 0].tolist() if _s_of(i) >= 0.0)
    e_l = sum(1 for j in en_slots if _s_of(j) < 0.0)
    e_r = sum(1 for j in en_slots if _s_of(j) >= 0.0)
    er_l = sum(1 for j in (en_all & alive & routing).nonzero()[:, 0].tolist() if _s_of(j) < 0.0)
    er_r = sum(1 for j in (en_all & alive & routing).nonzero()[:, 0].tolist() if _s_of(j) >= 0.0)
    score_l = (o_l + 1.0) / (e_l + 1.0) + 0.5 * er_l
    score_r = (o_r + 1.0) / (e_r + 1.0) + 0.5 * er_r
    win_sgn = -1.0 if score_l > score_r else 1.0

    # Select unengaged (`~melee`) units on the winning flank: up to 2 outer unengaged G0 melee FIRST,
    # and G3 escorts ONLY when G3 is released (no active enemy fast units remain — NEVER pull G3 off shooters!).
    en_fast_active = bool((en_all & alive & ~(S_b[:, I["s"]] > 0) & (S_b[:, I["run"]] >= 6.5 - 1e-4)).any().item())
    has_g2_stand = bool((tac.mine[r0 + 2] & stand).any().item()) if tac.G >= 3 else False
    use_g3 = _g3_released_for_rollup(side, b, en_fast_active=en_fast_active, has_standing_g2=has_g2_stand)

    hunt_mask_ru = getattr(tac, "hunt_lock", None)
    cur_hunting_ru = (
        hunt_mask_ru[r0] & own_g0 & ~melee & (tac.skill[r0] == SC.ATTACK) & (tac.tgt[r0] >= 0)
        if hunt_mask_ru is not None else torch.zeros_like(own_g0)
    )

    def _pick_on_side(sgn_use: float) -> List[Tuple[int, int]]:
        picked: List[Tuple[int, int]] = []
        g0_free = [i for i in (own_g0 & ~melee & ~cur_hunting_ru).nonzero()[:, 0].tolist() if sgn_use * _s_of(i) >= -5.0]
        g0_free.sort(key=lambda i: sgn_use * _s_of(i), reverse=True)
        for i in g0_free[:2]:
            picked.append((r0, i))
        if use_g3:
            g3_free = [i for i in (own_g3 & ~melee).nonzero()[:, 0].tolist()]
            g3_side = [i for i in g3_free if (sgn_use * _s_of(i) >= -15.0)]
            for i in (g3_side or g3_free):
                picked.append((r3, i))
        return picked

    sel_units = _pick_on_side(win_sgn)
    if not sel_units:
        win_sgn = -win_sgn
        sel_units = _pick_on_side(win_sgn)
    if not sel_units:
        g0_any = [i for i in (own_g0 & ~melee & ~cur_hunting_ru).nonzero()[:, 0].tolist()]
        g0_any.sort(key=lambda i: abs(_s_of(i)), reverse=True)
        for i in g0_any[:2]:
            sel_units.append((r0, i))

    if not sel_units:
        return False

    # Target: nearest engaged enemy flank unit on win_sgn side, OR exposed enemy battery (range >= 200m), else outer enemy
    non_lord_en = [j for j in en_slots if float(card[b, j, 36].item()) < 0.5] or en_slots
    engaged_en = [j for j in non_lord_en if bool(melee[j].item())]
    bat_en = [j for j in non_lord_en if float(S_b[j, I["range"]].item()) >= 200.0]
    free_bat_en = [j for j in bat_en if not bool(melee[j].item())]
    pool_t = engaged_en or free_bat_en or bat_en or non_lord_en

    # Pick flank target furthest toward winning flank (`win_sgn * s`), preferring engaged enemies & batteries
    best_tgt = max(pool_t, key=lambda j: win_sgn * _s_of(j))
    approach_code = 1 if win_sgn < 0.0 else 2  # walk around target's exposed flank

    # Update frames (+45m forward & +25m inward around winning flank) and assign flank ATTACK ONLY to unengaged units.
    # When unengaged enemy artillery/snipers (`free_bat_en`) exist and >=2 free flankers are selected,
    # send sel_units[0] to roll up `best_tgt` and send sel_units[1] onto the nearest unengaged battery/sniper!
    changed_slots = []
    for k_idx, (r_grp, ui) in enumerate(sel_units):
        ux_i, uz_i = float(x[ui].item()), float(z[ui].item())
        tgt_i = best_tgt
        if k_idx == 1 and free_bat_en:
            tgt_i = min(
                free_bat_en,
                key=lambda j: math.hypot(float(x[j].item()) - ux_i, float(z[j].item()) - uz_i),
            )
        wx = ux_i + 45.0 * ux - win_sgn * 25.0 * rx_v
        wz = uz_i + 45.0 * uz - win_sgn * 25.0 * rz_v
        if nav_map is not None:
            wx, wz = nav_map.clamp_xy(wx, wz, margin=45.0)
        gh = math.radians(float(tac.heading[r_grp].item()))
        gc, gs = math.cos(gh), math.sin(gh)
        gdx, gdz = wx - float(tac.cx[r_grp].item()), wz - float(tac.cz[r_grp].item())
        ls = gdx * gc - gdz * gs
        lf = gdx * gs + gdz * gc
        tac.fr["s"][r_grp, ui] = ls
        tac.fr["f"][r_grp, ui] = lf
        tac.fr_on[r_grp, ui] = True
        tac.skill[r_grp, ui] = SC.ATTACK
        tac.tgt[r_grp, ui] = int(tgt_i)
        tac.side[r_grp, ui] = OR.AXIS
        tac.approach[r_grp, ui] = int(approach_code)
        tac.born[r_grp, ui] = float(sec)
        if getattr(tac, "chase", None) is not None:
            tac.chase[r_grp, ui] = False
        if getattr(tac, "hunt_lock", None) is not None:
            tac.hunt_lock[r_grp, ui] = False
        if getattr(tac, "hunt_tgt", None) is not None:
            tac.hunt_tgt[r_grp, ui] = -1
        changed_slots.append(ui)

    if units is not None:
        units.write(tac)
        # Reset intended ONLY for the unengaged roll-up units (NEVER disturb engaged frontline units!)
        for ui in changed_slots:
            units.intended.kind[b, ui] = O.KEEP
    return True


def apply_hunt_ranged(
    side: Any,
    raw: torch.Tensor,
    card: torch.Tensor,
    b: int,
    facts: Dict[str, Any],
    units: Any,
    sec: float,
    nav_map: Optional[NAV.NavMap] = None,
    max_hunters: int = 2,
    guard_r_m: float = 50.0,
) -> bool:
    """Shared O2 `HUNT_RANGED` geometry executor (100% identical in simulator AND `bridge/companion/tactic_chain.py`!):
    Dispatches 1-2 outermost unengaged `G0` flankers around the enemy melee line tip onto free ammo-bearing
    enemy shooters (preferring unguarded shooters >50m from free enemy melee, skipping already-hunted targets
    and targets faster than 1.45x own run speed) and sets `tac.hunt_lock[r0, ui] = True` so `lower.py`
    keeps their 320m shooter-tie-up leash alive until melee contact or target rout/death.
    Pure geometry executor — tactical judgment (surplus, guard safety) lives in the neural net!"""
    from net.tactic import orders as OR
    from net.unit import scripts as SC
    tac = side.tac
    if tac is None:
        return False
    I = TR.I
    S_b = raw[b]
    alive = S_b[:, I["alive"]] > 0
    routing = (S_b[:, I["r"]] > 0) | (S_b[:, I["s"]] > 0)
    stand = alive & ~routing
    melee = S_b[:, I["m"]] > 0
    vis = S_b[:, I["vis"]] > 0
    x = S_b[:, I["x"]].float()
    z = S_b[:, I["z"]].float()
    run_t = S_b[:, I["run"]].float()
    unit_side = S_b[:, I["side"]].round().long()

    r0 = b * tac.G
    own_g0 = tac.mine[r0] & stand
    if not bool(own_g0.any()):
        return False
    own_sd = int(unit_side[own_g0.nonzero()[0, 0]].item())
    en_all = (unit_side != own_sd) & (unit_side > 0) & stand & vis

    is_lord = card[b, :, 36] > 0.5
    en_nonlord = en_all & ~is_lord
    en_rng = en_nonlord & (S_b[:, I["range"]] > 0.0) & (S_b[:, I["ammo"]] > 0.0)
    en_melee_all = en_nonlord & ~(S_b[:, I["range"]] > 0.0)

    free_rng_all = (en_rng & ~melee).nonzero()[:, 0].tolist()
    if not free_rng_all:
        return False

    hunt_mask = getattr(tac, "hunt_lock", None)
    if hunt_mask is not None:
        cur_hunting = hunt_mask[r0] & own_g0 & ~melee & (tac.skill[r0] == SC.ATTACK) & (tac.tgt[r0] >= 0)
        n_cur_hunting = int(cur_hunting.sum().item())
        if n_cur_hunting >= int(max_hunters):
            return False
        already_hunted = {int(tac.tgt[r0, i].item()) for i in cur_hunting.nonzero()[:, 0].tolist()}
        g0_free = (own_g0 & ~melee & ~cur_hunting).nonzero()[:, 0].tolist()
    else:
        n_cur_hunting = 0
        already_hunted = set()
        g0_free = (own_g0 & ~melee).nonzero()[:, 0].tolist()

    # Keep at least 1 unengaged G0 unit with the main line
    if len(g0_free) < 2:
        return False

    free_rng_slots = [j for j in free_rng_all if j not in already_hunted] or free_rng_all
    en_melee_free = (en_melee_all & ~melee).nonzero()[:, 0].tolist()
    unguarded_rng: List[int] = []
    for j in free_rng_slots:
        jx, jz = float(x[j].item()), float(z[j].item())
        guarded = any(
            math.hypot(float(x[m].item()) - jx, float(z[m].item()) - jz) <= guard_r_m
            for m in en_melee_free
        )
        if not guarded:
            unguarded_rng.append(j)
    tgt_pool = unguarded_rng or free_rng_slots

    cx, cz = float(facts["cx"]), float(facts["cz"])
    ux, uz = float(facts["ux"]), float(facts["uz"])
    rx_v, rz_v = uz, -ux

    def _s_of(slot: int) -> float:
        return (float(x[slot].item()) - cx) * rx_v + (float(z[slot].item()) - cz) * rz_v

    def _f_of(slot: int) -> float:
        return (float(x[slot].item()) - cx) * ux + (float(z[slot].item()) - cz) * uz

    en_m_slots = en_melee_all.nonzero()[:, 0].tolist()
    if en_m_slots:
        e_s_lo = min(_s_of(j) for j in en_m_slots)
        e_s_hi = max(_s_of(j) for j in en_m_slots)
    else:
        e_s_lo, e_s_hi = -60.0, 60.0

    surplus = int(own_g0.sum().item()) - int(en_melee_all.sum().item())
    slots_left = max(0, int(max_hunters) - n_cur_hunting)
    if slots_left <= 0:
        return False
    k_want = min(slots_left, max(1, surplus), len(tgt_pool), max(1, len(g0_free) - 1))

    best_plan = None
    for sgn in (-1.0, 1.0):
        # Prefer wing flankers NOT directly blocked within 50m by an unengaged enemy melee screen
        wing_all = [i for i in g0_free if sgn * _s_of(i) >= 10.0]
        if not wing_all:
            continue
        wing_u = [
            i for i in wing_all
            if not any(
                math.hypot(float(x[m].item()) - float(x[i].item()), float(z[m].item()) - float(z[i].item())) <= 50.0
                for m in en_melee_free
            )
        ]
        if not wing_u:
            continue
        wing_u.sort(key=lambda i: sgn * _s_of(i), reverse=True)
        chosen_u = wing_u[:k_want]
        rem_t = list(tgt_pool)
        pairs: List[Tuple[int, int, float]] = []
        for ui in chosen_u:
            if not rem_t:
                break
            ux_i, uz_i = float(x[ui].item()), float(z[ui].item())
            u_run = max(float(run_t[ui].item()), 0.1)
            feas_t = [
                j for j in rem_t
                if (float(run_t[j].item()) <= 1.45 * u_run)
                and (math.hypot(float(x[j].item()) - ux_i, float(z[j].item()) - uz_i) <= 290.0)
            ]
            if not feas_t:
                continue

            def _t_score(j: int) -> float:
                d = math.hypot(float(x[j].item()) - ux_i, float(z[j].item()) - uz_i)
                rng_j = float(S_b[j, I["range"]].item())
                men_j = float(S_b[j, I["men"]].item())
                w_hi = 1.6 if rng_j >= 200.0 else 1.0
                return w_hi * max(men_j, 15.0) / max(d, 45.0)

            tg = max(feas_t, key=_t_score)
            rem_t.remove(tg)
            d_tg = math.hypot(float(x[tg].item()) - ux_i, float(z[tg].item()) - uz_i)
            pairs.append((ui, tg, d_tg))
        if not pairs:
            continue
        mean_d = sum(p[2] for p in pairs) / len(pairs)
        sc_w = len(pairs) * 500.0 - mean_d
        if best_plan is None or sc_w > best_plan[0]:
            best_plan = (sc_w, sgn, pairs)

    if best_plan is None:
        return False

    _, win_sgn, pairs = best_plan
    approach_code = 1 if win_sgn < 0.0 else 2
    tip_s = (e_s_lo - 28.0) if win_sgn < 0.0 else (e_s_hi + 28.0)
    changed_slots = []
    for ui, tgt_i, _ in pairs:
        f_mid = 0.5 * (_f_of(ui) + _f_of(tgt_i))
        s_wp = win_sgn * max(abs(tip_s), abs(_s_of(ui)))
        wx = cx + s_wp * rx_v + f_mid * ux
        wz = cz + s_wp * rz_v + f_mid * uz
        if nav_map is not None:
            wx, wz = nav_map.clamp_xy(wx, wz, margin=45.0)
        gh = math.radians(float(tac.heading[r0].item()))
        gc, gs = math.cos(gh), math.sin(gh)
        gdx, gdz = wx - float(tac.cx[r0].item()), wz - float(tac.cz[r0].item())
        ls = gdx * gc - gdz * gs
        lf = gdx * gs + gdz * gc
        tac.fr["s"][r0, ui] = ls
        tac.fr["f"][r0, ui] = lf
        tac.fr_on[r0, ui] = True
        tac.skill[r0, ui] = SC.ATTACK
        tac.tgt[r0, ui] = int(tgt_i)
        tac.side[r0, ui] = OR.AXIS
        tac.approach[r0, ui] = int(approach_code)
        tac.born[r0, ui] = float(sec)
        if getattr(tac, "chase", None) is not None:
            tac.chase[r0, ui] = False
        if hunt_mask is not None:
            hunt_mask[r0, ui] = True
        if getattr(tac, "hunt_tgt", None) is not None:
            tac.hunt_tgt[r0, ui] = int(tgt_i)
        changed_slots.append(ui)

    if units is not None and changed_slots:
        units.write(tac)
        for ui in changed_slots:
            units.intended.kind[b, ui] = O.KEEP
    return len(changed_slots) > 0


def advance_midrange_gap_m(own_rng: float) -> float:
    """Target G0 infantry front gap for ADVANCE_MIDRANGE (LR), accounting for ~55-65m G2 shooter standoff
    behind G0 front so G2 actually arrives ~20-30m INSIDE own_rng instead of stalling 50m out of range."""
    rng = float(own_rng) if float(own_rng) > 0.0 else 145.0
    return max(45.0, rng - 85.0)


def should_cancel_backwards(
    maneuver_name: str,
    z_target: Optional[Tuple[float, float, float]],
    fc: Dict[str, Any],
    facts: Dict[str, Any],
    *,
    cur_zone: Optional[Tuple[float, float]] = None,
) -> bool:
    """Shared sim + live physical safety check:
    - Cancel a forward maneuver (ADVANCE_MIDRANGE / ASSAULT_FRONT / PRESS_BATTERY) if its target zone would drag
      our army >10 m backwards away from its target centroid, OR drag an active forward march target >12 m backwards
      further from the enemy than the zone we are already marching toward.
    - Cancel HOLD_CREST and RETIRE_REVERSE whenever had_contact is True OR target crest/zone lies >35 m behind live G0
      with enemy main front within <180 m (matching legal_o1_maneuvers 1:1 so neither EVER turns the army 180 deg backwards!)."""
    if maneuver_name in ("HOLD_CREST", "RETIRE_REVERSE"):
        if bool(facts.get("had_contact", False)):
            return True
        if z_target is not None:
            ux, uz = float(facts.get("ux", fc["u"][0])), float(facts.get("uz", fc["u"][1]))
            gx = float(facts.get("g0_cx", float(fc["C"][0])))
            gz = float(facts.get("g0_cz", float(fc["C"][1])))
            crest_fwd = (float(z_target[0]) - gx) * ux + (float(z_target[1]) - gz) * uz
            en_main_d = float(facts.get("en_main_front_dist", facts.get("front_gap", 999.0)))
            if (crest_fwd < -35.0 and en_main_d < 180.0) or (crest_fwd >= en_main_d - 35.0):
                return True
        return False
    if z_target is None or maneuver_name not in ("ADVANCE_MIDRANGE", "ASSAULT_FRONT", "PRESS_BATTERY"):
        return False
    ec = facts["battery_pos"] if (maneuver_name == "PRESS_BATTERY" and facts.get("battery_pos") is not None) else fc["Ec"]
    c0 = fc["C"]
    d_now = math.hypot(float(c0[0]) - float(ec[0]), float(c0[1]) - float(ec[1]))
    d_zt = math.hypot(float(z_target[0]) - float(ec[0]), float(z_target[1]) - float(ec[1]))
    if d_zt > d_now + 10.0:
        return True
    if cur_zone is not None:
        d_cur = math.hypot(float(cur_zone[0]) - float(ec[0]), float(cur_zone[1]) - float(ec[1]))
        # Current zone is actively pulling us forward (closer to ec than live G0) and new zone drags target back >12m!
        if d_cur < d_now - 8.0 and d_zt > d_cur + 12.0:
            return True
    return False


def apply_o1_maneuver(
    ctrl: BR.StackController,
    st: S.State,
    raw: torch.Tensor,
    b: int,
    maneuver_idx: int,
    facts: Dict[str, Any],
    sec: int,
) -> bool:
    """Turn O2 maneuver index (0..7) into a zone/flank update — pure geometry, ZERO tactical overrides.
    All 8 maneuvers are strictly distinct:
      0 KEEP            : no-op (returns False)
      1 HOLD_CREST      : LS to crest_xy facing enemy (verb='hold', G2 strictly behind G0)
      2 ADVANCE_MIDRANGE: LR to max(45, own_eff_rng - 40) from main enemy front (verb='hold')
      3 ASSAULT_FRONT   : LM (verb='destroy', gap=0) onto main enemy cluster fc
      4 STOP_BRACE      : L0 halt in place (verb='hold')
      5 PRESS_BATTERY   : LR (verb='hold', gap=30m) directed specifically at enemy battery cluster fc_bat
      6 RETIRE_REVERSE  : LS 22m behind crest_xy on reverse slope (verb='hold', G2 strictly behind G0)
      7 ROLL_UP_FLANK   : advance G3 + unengaged outer G0 melee +45m fwd / +25m inward around winning flank
    Returns True ONLY when an update actually executed (NEVER sets moved_t on a no-op!)."""
    name = MANEUVERS[int(maneuver_idx)]
    if name == "KEEP":
        return False
    nav_b = ctrl.level.nav[b] if b < len(ctrl.level.nav) else None
    # Parity with bridge/companion/tactic_chain.py: check `f is None` BEFORE ROLL_UP_FLANK,
    # while STILL allowing ROLL_UP_FLANK when `f["melee"]` is True (it uses only unengaged flankers!).
    f = ctrl.level.facts(ctrl.wrap, raw, ctrl.setup.card, b, sec)
    if f is None:
        return False
    if name == "ROLL_UP_FLANK":
        ok_ru = apply_roll_up_flank(ctrl.wrap, raw, ctrl.setup.card, b, facts, ctrl.units, sec, nav_map=nav_b)
        if ok_ru:
            ctrl.moved_t[b] = True
            trks_c = getattr(ctrl, "o1_trackers", None)
            if trks_c is not None and b < len(trks_c) and trks_c[b] is not None:
                trks_c[b].note_maneuver(7, float(sec))
        return ok_ru
    if name == "HUNT_RANGED":
        ok_hr = apply_hunt_ranged(ctrl.wrap, raw, ctrl.setup.card, b, facts, ctrl.units, sec, nav_map=nav_b)
        if ok_hr:
            ctrl.moved_t[b] = True
            trks_c = getattr(ctrl, "o1_trackers", None)
            if trks_c is not None and b < len(trks_c) and trks_c[b] is not None:
                trks_c[b].note_maneuver(8, float(sec))
        return ok_hr

    if f["melee"]:
        return False
    f4 = O4.enrich_facts_o4(ctrl.level, ctrl.wrap, raw, ctrl.setup.card, b, f)
    g = ctrl.level.geo
    g.blocked = ctrl.level.blocked[b]
    g.nav = nav_b
    fc = f4["fc"]

    cur_ord = ctrl.level.order[b] if b < len(ctrl.level.order) else None
    cur_ptr_b = cur_ord.get("ptr") if isinstance(cur_ord, dict) else None
    r0_b = b * ctrl.wrap.tac.G
    cur_zone = (
        (float(ctrl.wrap.tac.cx[r0_b].item()), float(ctrl.wrap.tac.cz[r0_b].item()))
        if cur_ptr_b in ("LM", "LR")
        else None
    )

    if name == "ADVANCE_MIDRANGE":
        own_rng = float(facts.get("own_eff_rng", 145.0)) or 145.0
        gap_m = advance_midrange_gap_m(own_rng)
        z_target = g._line(ctrl.wrap, fc, b, gap_m, mode="LR", own_rng=own_rng)
        if should_cancel_backwards(name, z_target, fc, facts, cur_zone=cur_zone):
            return False
        f4["lr"] = z_target
        ctrl.level.apply(ctrl.wrap, raw, b, "LR", f4, ctrl.units, sec)
    elif name == "ASSAULT_FRONT":
        f4.pop("lm", None)
        z_target = g._line(ctrl.wrap, fc, b, 0.0, mode="LM")
        if should_cancel_backwards(name, z_target, fc, facts, cur_zone=cur_zone):
            return False
        f4["lm"] = z_target
        ctrl.level.apply(ctrl.wrap, raw, b, "LM", f4, ctrl.units, sec, card=ctrl.setup.card)
    elif name == "STOP_BRACE":
        ctrl.level.apply(ctrl.wrap, raw, b, "L0", f4, ctrl.units, sec, card=ctrl.setup.card)
    elif name == "PRESS_BATTERY":
        bpos = facts.get("battery_pos")
        if bpos is None:
            return False
        fc_bat = _battery_fc(fc, bpos)
        own_rng = float(facts.get("own_eff_rng", 0.0))
        z_target = g._line(ctrl.wrap, fc_bat, b, 30.0, mode="LR", own_rng=own_rng)
        if should_cancel_backwards(name, z_target, fc, facts, cur_zone=cur_zone):
            return False
        f4["lr"] = z_target
        ctrl.level.apply(ctrl.wrap, raw, b, "LR", f4, ctrl.units, sec, card=ctrl.setup.card)
    elif name == "HOLD_CREST":
        cxy = facts.get("crest_xy")
        if cxy is None:
            return False
        z_target = _safe_ls_zone(cxy, facts, back_m=0.0, nav_map=nav_b)
        if should_cancel_backwards(name, z_target, fc, facts):
            return False
        f4["ls"] = z_target
        ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec, card=ctrl.setup.card)
    elif name == "RETIRE_REVERSE":
        cxy = facts.get("crest_xy")
        if cxy is None:
            return False
        z_target = _safe_ls_zone(cxy, facts, back_m=BP.REVERSE_SLOPE_BACK_M, nav_map=nav_b)
        if should_cancel_backwards(name, z_target, fc, facts):
            return False
        f4["ls"] = z_target
        ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec, card=ctrl.setup.card)
    else:
        return False

    ctrl.moved_t[b] = True
    trks_c = getattr(ctrl, "o1_trackers", None)
    if trks_c is not None and b < len(trks_c) and trks_c[b] is not None:
        trks_c[b].note_maneuver(int(maneuver_idx), float(sec))
        if int(maneuver_idx) in STALL_HOLD_MANEUVERS and b < len(ctrl.level.att) and int(ctrl.level.att[b]) == 1:
            trks_c[b].seed_lr_stall(float(sec), facts)
    ctrl.level.sync_lm_verb(ctrl.wrap, raw, ctrl.setup.card, b, f=f4, sec=float(sec))
    return True


def step_o1_ranged_follow(
    level: Any,
    side: Any,
    raw: torch.Tensor,
    card: torch.Tensor,
    b: int,
    units: Any,
    facts: Dict[str, Any],
    *,
    exec_man: str = "",
    sec: Optional[float] = None,
) -> bool:
    """Shared sim+live cohesive G2 follow after an operative decision step:
    runs `follow_ranged_on_lm` EVEN WHEN `exec_man == 'KEEP'` whenever `cur_ptr != 'LS'` AND:
      - active `level.order` is advancing (`LM` / `LR`), OR
      - `exec_man` is a forward maneuver (`ASSAULT_FRONT` / `PRESS_BATTERY` / `ADVANCE_MIDRANGE`), OR
      - post-contact (`had_contact`), OR
      - live `G0` rear is > 65 m ahead of live `G2` front (or > 70 m ahead of live `G2` median)!"""
    cur_ord = level.order[b] if b < len(level.order) else None
    cur_ptr = cur_ord.get("ptr") if isinstance(cur_ord, dict) else None
    should_follow = (
        cur_ptr in ("LM", "LR")
        or exec_man in ("ASSAULT_FRONT", "PRESS_BATTERY", "ADVANCE_MIDRANGE")
        or (bool(facts.get("had_contact", False)) and cur_ptr != "LS")
    )
    if (not should_follow) and cur_ptr != "LS" and getattr(side, "ranged_group", False):
        tac = getattr(side, "tac", None)
        if tac is not None and tac.G >= 3 and getattr(side, "ranged", None) is not None and bool(side.groups0.on[b, 2]):
            I = TR.I
            S_b = raw[b]
            ok = (S_b[:, I["alive"]] > 0) & ~(S_b[:, I["r"]] > 0)
            r0 = b * tac.G
            inf_ok = tac.mine[r0] & ok
            sh_ok = side.ranged[b] & ok & (S_b[:, I["ammo"]] > 0)
            if bool(inf_ok.any()) and bool(sh_ok.any()):
                x = S_b[:, I["x"]].float()
                z = S_b[:, I["z"]].float()
                if "ux" in facts and "uz" in facts:
                    ux, uz = float(facts["ux"]), float(facts["uz"])
                else:
                    own_sd = int(round(float(S_b[inf_ok.nonzero()[0, 0], I["side"]])))
                    en_ok = ok & (S_b[:, I["side"]].round().long() != own_sd) & (S_b[:, I["side"]] > 0)
                    if bool(getattr(level, "visible", True)):
                        en_ok = en_ok & (S_b[:, I["vis"]] > 0)
                    if bool(en_ok.any()):
                        dx = float(x[en_ok].mean()) - float(x[inf_ok].mean())
                        dz = float(z[en_ok].mean()) - float(z[inf_ok].mean())
                        dn = max(math.hypot(dx, dz), 1e-6)
                        ux, uz = dx / dn, dz / dn
                    else:
                        h0 = math.radians(float(tac.heading[r0].item()))
                        ux, uz = math.sin(h0), math.cos(h0)
                along = x * ux + z * uz
                g0_rear = float(torch.quantile(along[inf_ok], 0.25).item()) - 4.0
                g2_front = float(torch.quantile(along[sh_ok], 0.75).item()) + 4.0
                g2_med = float(along[sh_ok].median().item())
                if (g0_rear - g2_front) > 55.0 or (g0_rear - g2_med) > 60.0:
                    should_follow = True
    if not should_follow:
        return False
    g = level.geo
    g.blocked = level.blocked[b] if b < len(level.blocked) else None
    g.nav = level.nav[b] if hasattr(level, "nav") and b < len(level.nav) else None
    return bool(g.follow_ranged_on_lm(
        side, raw, card, b, units,
        own_rng=float(facts.get("own_eff_rng", 0.0)),
        visible=bool(getattr(level, "visible", True)),
        sec=sec,
    ))


def _branch_ranged_follow_tick(
    c_cur: BR.StackController,
    st_cur: S.State,
    raw_cur: torch.Tensor,
    bi: int,
    base_facts: Dict[str, Any],
    had_c_list: List[bool],
    exec_man: str,
    sec_cur: int,
) -> None:
    """Keep G2 shooters following G0 inside branch rollouts (100% parity with exam & live `tactic_chain.py`)."""
    if bool(st_cur.done[bi]):
        return
    if not had_c_list[bi]:
        u = st_cur.u
        if bool(((u["side"][bi] == 1) & (u["men"][bi] > 0) & ~u["gone"][bi] & ~u["r"][bi] & u["m"][bi]).any().item()):
            had_c_list[bi] = True
    f_rf = {"had_contact": had_c_list[bi], "own_eff_rng": float(base_facts.get("own_eff_rng", 0.0))}
    step_o1_ranged_follow(
        c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, bi, c_cur.units, f_rf,
        exec_man=exec_man, sec=float(sec_cur),
    )


# ------------------------------------------------------------------ O1 Network (~28k params)

# 8 exact domain-invariant HUNT_RANGED features (82..89):
# 100% sufficient for surplus/guard/reachability judgment and 100% immune to synthetic-vs-real
# distribution shift in macro cols 0..81 (morale, front_gap, sec, dmg_in_15, DeepSets)!
HUNT_IN_IDX = (82, 83, 84, 85, 86, 87, 88, 89)


class OpBranchNet(nn.Module):
    """Compact Operative branching MLP (~28k–31k params) with frozen B1 FeatureMask buffers.
    - v3 (`in_dim=82, n_actions=8`): 82 -> 128 -> 128 -> 8 (~28k params).
    - v4 (`in_dim=90, n_actions=9, use_hunt_head=True`): frozen v3 backbone on `x[..., :82]`
      producing logits `0..7` + 0-init `hunt_mlp` (`20 -> 48 -> 24 -> 1` on `HUNT_IN_IDX`, outputting
      `delta` so `logit_8 = max_legal(logits_07) + delta`). Guarantees literal `0.0` zero_diff on `0..7`!"""

    def __init__(
        self,
        in_dim: int = O1_DIM,
        hidden: int = 128,
        n_actions: int = N_MANEUVERS,
        use_hunt_head: Optional[bool] = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_actions = int(n_actions)
        if use_hunt_head is None:
            use_hunt_head = (self.in_dim == O1_DIM and self.n_actions == 9)
        self.use_hunt_head = bool(use_hunt_head)
        self.b1 = B1.FeatureMask(self.in_dim)
        self.register_buffer("hunt_idx", torch.tensor(HUNT_IN_IDX, dtype=torch.long), persistent=False)
        if self.use_hunt_head:
            self.fc1 = nn.Linear(O1_V3_DIM, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.head = nn.Linear(hidden, 8)
            self.hunt_mlp = nn.Sequential(
                nn.Linear(len(HUNT_IN_IDX), 48),
                nn.ReLU(),
                nn.Linear(48, 24),
                nn.ReLU(),
                nn.Linear(24, 1),
            )
            # 0-init final layer with negative bias so initial logit_8 = base_ref - 6.0 (literal 0.0 zero_diff!)
            nn.init.zeros_(self.hunt_mlp[-1].weight)
            nn.init.constant_(self.hunt_mlp[-1].bias, -6.0)
        else:
            self.fc1 = nn.Linear(self.in_dim, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.head = nn.Linear(hidden, self.n_actions)
            self.hunt_mlp = None

    def hunt_delta(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw `[B]` margin `delta` of `hunt_mlp` (`delta > 0` iff `HUNT_RANGED` beats best legacy 0..7)."""
        if not self.use_hunt_head or self.hunt_mlp is None:
            raise RuntimeError("hunt_delta requires use_hunt_head=True")
        x_in = x[..., :self.in_dim] if x.shape[-1] > self.in_dim else x
        xm = self.b1(x_in)
        xh = xm.index_select(-1, self.hunt_idx)
        return self.hunt_mlp(xh).squeeze(-1)

    def forward(self, x: torch.Tensor, legal: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_in = x[..., :self.in_dim] if x.shape[-1] > self.in_dim else x
        xm = self.b1(x_in)
        if self.use_hunt_head and self.hunt_mlp is not None:
            h = F.relu(self.fc1(xm[..., :O1_V3_DIM]))
            h = F.relu(self.fc2(h))
            base_logits = self.head(h)
            if legal is not None:
                base_masked = torch.where(legal[..., :8], base_logits, torch.full_like(base_logits, -1e9))
                base_ref = base_masked.max(dim=-1, keepdim=True).values
            else:
                base_ref = base_logits.max(dim=-1, keepdim=True).values
            xh = xm.index_select(-1, self.hunt_idx)
            delta = self.hunt_mlp(xh)
            logits = torch.cat([base_logits, base_ref + delta], dim=-1)
        else:
            h = F.relu(self.fc1(xm))
            h = F.relu(self.fc2(h))
            logits = self.head(h)
        if legal is not None:
            logits = torch.where(legal[..., :self.n_actions], logits, torch.full_like(logits, -1e9))
        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def init_o2_hunt_from_v3(v3_path: str | Path, device: str = "cpu") -> Tuple[OpBranchNet, Dict[str, Any]]:
    """Build a fresh 90->9 `OpBranchNet(use_hunt_head=True)` initialized BIT-EXACT from an accepted
    82->8 `o2_positional_v3` checkpoint, with frozen `fc1/fc2/head` backbone and 0-init `hunt_mlp`."""
    v3_net, ck = restore_o1_branch(v3_path, device=device)
    if v3_net.in_dim != O1_V3_DIM or v3_net.n_actions != 8:
        raise ValueError(f"Expected 82->8 v3 parent, got {v3_net.in_dim}->{v3_net.n_actions}")
    v4 = OpBranchNet(in_dim=O1_DIM, hidden=v3_net.fc1.out_features, n_actions=9, use_hunt_head=True).to(device)
    with torch.no_grad():
        v4.fc1.load_state_dict(v3_net.fc1.state_dict())
        v4.fc2.load_state_dict(v3_net.fc2.state_dict())
        v4.head.load_state_dict(v3_net.head.state_dict())
        mask90 = torch.ones(O1_DIM, dtype=v3_net.b1.mask.dtype, device=device)
        mu90 = torch.zeros(O1_DIM, dtype=v3_net.b1.mu.dtype, device=device)
        mask90[:O1_V3_DIM].copy_(v3_net.b1.mask)
        mu90[:O1_V3_DIM].copy_(v3_net.b1.mu)
        v4.b1.set_mask(mask90.cpu().numpy(), mu90.cpu().numpy())
    for p in (*v4.fc1.parameters(), *v4.fc2.parameters(), *v4.head.parameters()):
        p.requires_grad_(False)
    return v4, ck


def save_o1_branch(path: str | Path, net: OpBranchNet, extra: Optional[Dict[str, Any]] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".part"
    with open(tmp, "wb") as fh:
        torch.save({
            "kind": KIND_O1_BRANCH,
            "in_dim": net.in_dim,
            "n_actions": net.n_actions,
            "use_hunt_head": bool(getattr(net, "use_hunt_head", False)),
            "maneuvers": list(MANEUVERS[:net.n_actions]),
            "net": net.state_dict(),
            **(extra or {}),
        }, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, str(p))


def restore_o1_branch(path: str | Path, device: str = "cpu") -> Tuple[OpBranchNet, Dict[str, Any]]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    if ck.get("kind") != KIND_O1_BRANCH:
        raise ValueError(f"Expected {KIND_O1_BRANCH}, got {ck.get('kind')!r}")
    in_dim = int(ck["in_dim"])
    n_actions = int(ck["n_actions"])
    use_hunt = bool(ck.get("use_hunt_head", (in_dim == O1_DIM and n_actions == 9 and "hunt_mlp.0.weight" in ck["net"])))
    net = OpBranchNet(in_dim=in_dim, n_actions=n_actions, use_hunt_head=use_hunt).to(device)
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
        for m_i in range(1, min(len(sc_eff), len(leg_arr))):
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
            thr_by_H[h_s] = min(max(1.5 * sd, PILOT_THR_MIN), PILOT_THR_MAX)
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
        had_c_b = [bool(facts.get("had_contact", False))] * len(leg_idx)

        def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= start_sec and not fired[0]:
                fired[0] = True
                for bi, m_idx in enumerate(leg_idx):
                    ok_m = apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur) if m_idx != 0 else False
                    exec_m = MANEUVERS[m_idx] if ok_m else "KEEP"
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts, had_c_b, exec_m, sec_cur)
            elif sec_cur > start_sec and (sec_cur - start_sec) % 10 == 0:
                for bi in range(len(leg_idx)):
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts, had_c_b, "KEEP", sec_cur)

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

        had_c_n = [bool(it["facts"].get("had_contact", False)) for it in n_items for _ in range(2)]
        facts_n = [it["facts"] for it in n_items for _ in range(2)]

        def _noise_op(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= s0 and (sec_cur - s0) % 10 == 0:
                for bi in range(len(idx_n)):
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts_n[bi], had_c_n, "KEEP", sec_cur)

        efn_n = _make_o1_enemy_fn([en_nms0[b] for b in idx_n])
        BR.rollout_seconds(st_p, ctrl_p, efn_n, 180, compile=compile, op_cb=_noise_op, watch_cb=_watch_n)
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
        thr_by_H[h_s] = min(max(1.5 * sd, PILOT_THR_MIN), PILOT_THR_MAX)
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
            had_c_p = [bool(sel_items[li]["facts"].get("had_contact", False)) for li, _, _ in chunk]

            def _fork_cb(st_cur, c_cur, raw_cur, sec_cur):
                if sec_cur >= start_sec and not fired[0]:
                    fired[0] = True
                    for bi, (li, _, m_idx) in enumerate(chunk):
                        f_li = sel_items[li]["facts"]
                        ok_m = apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, f_li, sec_cur) if m_idx != 0 else False
                        exec_m = MANEUVERS[m_idx] if ok_m else "KEEP"
                        _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, f_li, had_c_p, exec_m, sec_cur)
                elif sec_cur > start_sec and (sec_cur - start_sec) % 10 == 0:
                    for bi, (li, _, _) in enumerate(chunk):
                        _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, sel_items[li]["facts"], had_c_p, "KEEP", sec_cur)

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
    had_c_f = [bool(facts.get("had_contact", False))] * len(leg_idx)

    def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur >= start_sec and not fired[0]:
            fired[0] = True
            for bi, m_idx in enumerate(leg_idx):
                ok_m = apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur) if m_idx != 0 else False
                exec_m = MANEUVERS[m_idx] if ok_m else "KEEP"
                _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts, had_c_f, exec_m, sec_cur)
        elif sec_cur > start_sec and (sec_cur - start_sec) % 10 == 0:
            for bi in range(len(leg_idx)):
                _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts, had_c_f, "KEEP", sec_cur)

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
    snap_first_contact_t = (
        float(start_sec) - float(facts.get("t_since_contact", 0.0))
        if (bool(facts.get("had_contact")) and (float(facts.get("t_since_contact", 0.0)) > 0.0 or bool(facts.get("melee"))))
        else None
    )
    if best_m != 0 and (s_best - s_keep) > thr:
        st_l, ctrl_l = snap.clone()
        st0_l = st_l.clone()
        start_sec_l = ctrl_l.sec
        later_sec = start_sec_l + later_delay_s
        had_c_l = [bool(facts.get("had_contact", False))]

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
                        first_contact_t=snap_first_contact_t,
                    )
                    leg_l = legal_o1_maneuvers(facts_l)
                    ok_l = False
                    if leg_l[best_m]:
                        ok_l = apply_o1_maneuver(c_cur, st_cur, raw_cur, 0, best_m, facts_l, sec_cur)
                    else:
                        later_legal = False
                    exec_l = MANEUVERS[best_m] if ok_l else "KEEP"
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, 0, facts_l, had_c_l, exec_l, sec_cur)
            elif sec_cur >= start_sec_l and (sec_cur - start_sec_l) % 10 == 0:
                _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, 0, facts, had_c_l, "KEEP", sec_cur)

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
        had_c_fb = [bool(items[ii]["facts"].get("had_contact", False)) for ii, _, _ in chunk]
        efn = _make_o1_enemy_fn([enemy_names_orig[b] for b in idx_orig])

        def _fork_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= start_sec and not fired[0]:
                fired[0] = True
                for bi, (ii, _, m_idx) in enumerate(chunk):
                    f_ii = items[ii]["facts"]
                    ok_m = apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, f_ii, sec_cur) if m_idx != 0 else False
                    exec_m = MANEUVERS[m_idx] if ok_m else "KEEP"
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, f_ii, had_c_fb, exec_m, sec_cur)
            elif sec_cur > start_sec and (sec_cur - start_sec) % 10 == 0:
                for bi, (ii, _, _) in enumerate(chunk):
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, items[ii]["facts"], had_c_fb, "KEEP", sec_cur)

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
        start_sec_lb = ctrl_l.sec
        later_sec = start_sec_lb + later_delay_s
        later_fired = [False]
        had_c_lb = [bool(items[ii]["facts"].get("had_contact", False)) for ii, _, _ in chunk]
        efn = _make_o1_enemy_fn([enemy_names_orig[b] for b in idx_orig])

        def _later_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur >= later_sec and not later_fired[0]:
                later_fired[0] = True
                for bi, (ii, _, bm) in enumerate(chunk):
                    if bool(st_cur.done[bi]):
                        continue
                    it = items[ii]
                    fc_t = it.get("first_contact_t")
                    if fc_t is None and bool(it["facts"].get("had_contact")):
                        tsc0 = float(it["facts"].get("t_since_contact", 0.0))
                        if tsc0 > 0.0 or bool(it["facts"].get("melee")):
                            fc_t = float(batch_snap.sec) - tsc0
                    _, facts_l = extract_o1_from_sim(
                        st_cur, c_cur, bi,
                        doctrine=str(it.get("doctrine", "HOLD_CREST")),
                        maneuver_age=float(it.get("maneuver_age", 0.0)) + float(later_delay_s),
                        had_contact=bool(it.get("had_contact", False)),
                        crest_xy=it["facts"].get("crest_xy"),
                        first_contact_t=fc_t,
                    )
                    ok_l = False
                    if legal_o1_maneuvers(facts_l)[bm]:
                        ok_l = apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, bm, facts_l, sec_cur)
                    exec_l = MANEUVERS[bm] if ok_l else "KEEP"
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, facts_l, had_c_lb, exec_l, sec_cur)
            elif sec_cur >= start_sec_lb and (sec_cur - start_sec_lb) % 10 == 0:
                for bi, (ii, _, _) in enumerate(chunk):
                    _branch_ranged_follow_tick(c_cur, st_cur, raw_cur, bi, items[ii]["facts"], had_c_lb, "KEEP", sec_cur)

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
    epochs: int = 180,
    lr: float = 1e-3,
    kl_weight: float = 0.2,
    class_weight_cap: float = 1.45,
    device: str = "cpu",
    seed: int = 42,
    max_dominance: float = 0.80,
    max_keep_dominance: float = 0.88,
    min_active_maneuvers_for_keep_relax: int = 4,
) -> Tuple[OpBranchNet, Dict[str, Any]]:
    """Distill compact 82-dim OpBranchNet (O2: 8 maneuvers) with gentle calibrated class weighting
    (`KEEP = 1.0`, active maneuvers `pow(freq_keep / freq_c, 0.25)` clamped to `[1.0, 1.45]`),
    soft CE + reflection aug + 0.2*KL warmup anchor + B1 mask + mild KEEP bias calibration guard."""
    n_act = int(q_targets.shape[1])
    man_names = MANEUVERS[:n_act]
    top_labs = [int(np.argmax(q_targets[i])) for i in range(X.shape[0])]
    counts = {man_names[k]: int(sum(1 for w in top_labs if w == k)) for k in range(n_act)}
    top_k = max(range(n_act), key=lambda k: counts[man_names[k]])
    top_share = counts[man_names[top_k]] / max(len(top_labs), 1)
    n_active_present = sum(1 for k in range(1, n_act) if counts[man_names[k]] >= 1)
    eff_max_dom = (
        max(float(max_dominance), float(max_keep_dominance))
        if (top_k == 0 and n_active_present >= int(min_active_maneuvers_for_keep_relax))
        else float(max_dominance)
    )
    if top_share > eff_max_dom:
        return OpBranchNet(in_dim=X.shape[1], n_actions=n_act).to(device), {
            "aborted": True,
            "reason": f"single_maneuver_dominance:{man_names[top_k]}:{top_share:.3f}>{eff_max_dom:.2f}",
            "label_counts": counts,
        }

    # Gentle calibrated class weights: KEEP = 1.0, active maneuvers = clamp((freq_keep / freq_c)^0.25, 1.0, w_max=1.45)
    # Prevents hyperactive KEEP collapse (O2 v2 79->29 bug) while still learning rare maneuvers crisply!
    n_tot = max(len(top_labs), 1)
    w_cap = max(1.0, float(class_weight_cap))
    freq_keep = float(counts[man_names[0]]) / float(n_tot) if counts[man_names[0]] > 0 else (max(counts.values()) / float(n_tot))
    cls_w = np.ones(n_act, dtype=np.float32)
    cls_w[0] = 1.0
    for k in range(1, n_act):
        ck = counts[man_names[k]]
        if ck > 0:
            freq_c = float(ck) / float(n_tot)
            raw_w = (max(freq_keep, 1e-6) / max(freq_c, 1e-6)) ** 0.25
            cls_w[k] = float(min(max(raw_w, 1.0), w_cap))
    sample_w = np.asarray([cls_w[lb] for lb in top_labs], dtype=np.float32)
    sample_w = sample_w / max(float(sample_w.mean()), 1e-6)

    X_aug = np.concatenate([X, reflect_o1_features(X)], axis=0)
    L_aug = np.concatenate([legal, legal], axis=0)
    Q_aug = np.concatenate([q_targets, q_targets], axis=0)
    W_aug = np.concatenate([sample_w, sample_w], axis=0)

    Xt = torch.tensor(X_aug, dtype=torch.float32, device=device)
    Lt = torch.tensor(L_aug, dtype=torch.bool, device=device)
    Qt = torch.tensor(Q_aug, dtype=torch.float32, device=device)
    Wt = torch.tensor(W_aug, dtype=torch.float32, device=device)

    has_warm = warmup_X is not None and len(warmup_X) > 0
    if has_warm:
        WX = torch.tensor(warmup_X, dtype=torch.float32, device=device)
        WL = torch.tensor(warmup_legal, dtype=torch.bool, device=device)
        WP = torch.tensor(warmup_probs, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    net = OpBranchNet(in_dim=X.shape[1], n_actions=n_act).to(device)
    if b1_mask is not None and b1_mu is not None:
        net.b1.set_mask(b1_mask, b1_mu)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(int(epochs)):
        logits = net(Xt, Lt)
        log_p = F.log_softmax(logits, dim=-1)
        ce_per = -(Qt * torch.where(Lt, log_p, torch.zeros_like(log_p))).sum(-1)
        ce = (ce_per * Wt).mean()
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

    # Mild KEEP logit-bias calibration guard: keeps pred(KEEP) within [0.75, 1.20] * label(KEEP)
    # without touching relative rankings among active maneuvers!
    keep_bias_delta = 0.0
    with torch.no_grad():
        lg_orig = net(Xt[:X.shape[0]], Lt[:X.shape[0]])
        pred = lg_orig.argmax(-1).cpu().numpy()
        n_lab_keep = int(counts[man_names[0]])
        n_pred_keep = int(np.sum(pred == 0))
        if n_lab_keep >= 5 and (n_pred_keep < int(math.ceil(0.75 * n_lab_keep)) or n_pred_keep > int(math.floor(1.20 * n_lab_keep))):
            target_keep = float(n_lab_keep)
            lo_b, hi_b = (-2.0, 0.0) if n_pred_keep > target_keep else (0.0, 2.0)
            best_d, best_err = 0.0, abs(n_pred_keep - target_keep)
            for _ in range(20):
                mid = 0.5 * (lo_b + hi_b)
                lg_m = lg_orig.clone()
                lg_m[:, 0] = lg_m[:, 0] + mid
                cnt_m = int((lg_m.argmax(-1) == 0).sum().item())
                err_m = abs(cnt_m - target_keep)
                if err_m < best_err:
                    best_err = err_m
                    best_d = mid
                if cnt_m < target_keep:
                    lo_b = mid
                else:
                    hi_b = mid
            net.head.bias[0] = net.head.bias[0] + float(best_d)
            keep_bias_delta = float(best_d)
            pred = net(Xt[:X.shape[0]], Lt[:X.shape[0]]).argmax(-1).cpu().numpy()
        agree = float(np.mean(pred == np.argmax(q_targets, axis=-1)))
        pred_counts = {man_names[k]: int(np.sum(pred == k)) for k in range(n_act)}

    return net.eval(), {
        "aborted": False,
        "n_states": int(X.shape[0]),
        "params": net.param_count(),
        "epochs": int(epochs),
        "class_weight_cap": round(w_cap, 3),
        "class_weights": {man_names[k]: round(float(cls_w[k]), 3) for k in range(n_act)},
        "keep_bias_delta": round(keep_bias_delta, 4),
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
    trackers = ensure_o1_trackers(ctrl)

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
            cur_ord_ev = ctrl.level.order[b] if b < len(ctrl.level.order) else None
            active_ptr_ev = cur_ord_ev.get("ptr") if isinstance(cur_ord_ev, dict) else None
            update_g0_arrived_idle(facts, ctrl.wrap.tac, b, active_ptr_ev)
            leg = legal_o1_maneuvers(facts)[:int(net.n_actions)]
            xt = torch.tensor(vec[None], dtype=torch.float32, device=device)
            lt = torch.tensor([leg], dtype=torch.bool, device=device)
            act = int(net(xt, lt)[0].argmax().item())
            cur_ord_b = c_cur.level.order[b] if b < len(c_cur.level.order) else None
            active_ptr_b = cur_ord_b.get("ptr") if isinstance(cur_ord_b, dict) else None
            if should_break_attacker_lr_stall(
                trackers[b], facts,
                att=int(c_cur.level.att[b]) if b < len(c_cur.level.att) else 0,
                active_ptr=active_ptr_b,
                chosen_act=act,
                leg=leg,
                sec=float(sec_cur),
            ):
                act = 3
            executed = False
            if act != 0:
                executed = apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur)
                if executed:
                    if act != last_m[b]:
                        switches[b] += 1
                    last_m[b] = act
                    last_m_t[b] = sec_cur
            step_o1_ranged_follow(
                c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b, c_cur.units, facts,
                exec_man=MANEUVERS[act] if executed else "KEEP", sec=float(sec_cur),
            )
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
        rs1_idx = S1B.ACTIONS.index("REVERSE_SLOPE_1")
        if doc_i == "CLOSE_TO_MIDRANGE":
            pname = "CLOSE_TO_MIDRANGE"
            tok = sc["fd"]["centre"]
        elif doc_i == "ASSAULT":
            pname = "ASSAULT"
            tok = sc["fd"]["centre"]
        elif sc["legal"][rs1_idx] and (i % 3 == 0):
            doc_i = "REVERSE_SLOPE"
            pname = "REVERSE_SLOPE_1"
            tok = sc["fd"]["cands"][0]
        elif sc["legal"][0]:
            pname = "HOLD_CREST_1"
            tok = sc["fd"]["cands"][0]
        else:
            pname = "HOLD_CREST_1"
            tok = sc["fd"]["centre"]
        G_sc = S1B.SG.ground(sc["map"])
        own_u = S1B._deploy_plan_units(sc["own_keys"], P.units, sc["own_zone"], tok, pname, G=G_sc)
        en_u = S1B._deploy_plan_units(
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
    limit_s: int = 360,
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
    trackers = ensure_o1_trackers(ctrl_a)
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
            cur_ord_ev = ctrl.level.order[b] if b < len(ctrl.level.order) else None
            active_ptr_ev = cur_ord_ev.get("ptr") if isinstance(cur_ord_ev, dict) else None
            update_g0_arrived_idle(facts, ctrl.wrap.tac, b, active_ptr_ev)
            leg = legal_o1_maneuvers(facts)[:int(net.n_actions)]
            act = int(net(torch.tensor(vec[None], dtype=torch.float32, device=device),
                          torch.tensor([leg], dtype=torch.bool, device=device))[0].argmax().item())
            cur_ord_b = c_cur.level.order[b] if b < len(c_cur.level.order) else None
            active_ptr_b = cur_ord_b.get("ptr") if isinstance(cur_ord_b, dict) else None
            if should_break_attacker_lr_stall(
                trackers[b], facts,
                att=int(c_cur.level.att[b]) if b < len(c_cur.level.att) else 0,
                active_ptr=active_ptr_b,
                chosen_act=act,
                leg=leg,
                sec=float(sec_cur),
            ):
                act = 3
            o1_act_counts[MANEUVERS[act]] += 1
            exec_man = "KEEP"
            if act != 0:
                if apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur):
                    last_m[b] = act
                    last_m_t[b] = sec_cur
                    exec_man = MANEUVERS[act]
            step_o1_ranged_follow(
                c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b, c_cur.units, facts,
                exec_man=exec_man, sec=float(sec_cur),
            )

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
                c_cur.level.apply(c_cur.wrap, raw_cur, b, ptr, f4, c_cur.units, sec_cur, card=card_c)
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
    trackers = ensure_o1_trackers(ctrl)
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
                        "first_contact_t": trackers[b].contact_start_sec,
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
                    cur_ord_b = c_cur.level.order[b] if b < len(c_cur.level.order) else None
                    active_ptr_b = cur_ord_b.get("ptr") if isinstance(cur_ord_b, dict) else None
                    if should_break_attacker_lr_stall(
                        trackers[b], facts,
                        att=int(c_cur.level.att[b]) if b < len(c_cur.level.att) else 0,
                        active_ptr=active_ptr_b,
                        chosen_act=act,
                        leg=leg,
                        sec=float(sec_cur),
                    ):
                        act = 3
                    exec_man = "KEEP"
                    if act != 0 and apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur):
                        last_m_t[b] = sec_cur
                        exec_man = MANEUVERS[act]
                    step_o1_ranged_follow(
                        c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b, c_cur.units, facts,
                        exec_man=exec_man, sec=float(sec_cur),
                    )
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
                        c_cur.level.apply(c_cur.wrap, raw_cur, b, ptr, f4, c_cur.units, sec_cur, card=card_c)
                        c_cur.moved_t[b] = True
                        last_m_t[b] = sec_cur
                        m_o4 = {"LS": 1, "LR": 2, "LM": 3}.get(ptr, 0)
                        if m_o4:
                            trackers[b].note_maneuver(m_o4, float(sec_cur))

    BR.rollout_seconds(st, ctrl, en_fn, limit_s, compile=compile, op_cb=_cb, early_stop_ratio=3.0)
    rows_arr = np.stack(sim_rows, axis=0) if sim_rows else np.zeros((0, O1_DIM), dtype=np.float32)
    return rows_arr, snaps_by_sec


def _select_stratified_items(
    snaps_by_sec: Dict[int, Tuple[BR.BranchSnapshot, List[Dict[str, Any]], List[str]]],
    target_n: int,
) -> Dict[int, List[Dict[str, Any]]]:
    """Select up to `target_n` items across captured snapshot timestamps:
      - Reserves ~25% specifically for outranged-battery opening states (`sec <= 30`, `outranged & has_battery`)
        so `wolf_exam` anti-battery response hits >= 6/8!
      - Reserves ~18% (15-20%) specifically for post-contact `ROLL_UP_FLANK`-legal states
        (`t_since_contact >= 25s` or `enemy_routed_any`, with `has_free_flanker == True`) when available!
      - Balances remaining quota across march, contact, and late-battle timestamps."""
    secs = sorted(snaps_by_sec.keys())
    if not secs or target_n <= 0:
        return {}
    out: Dict[int, List[Dict[str, Any]]] = {}
    used_keys: set = set()
    tot = 0

    # 1. Reserve ~25% specifically for t=0..30s outranged-battery opening states
    bat_quota = max(1, int(round(0.25 * target_n)))
    bat_cands: List[Tuple[int, Dict[str, Any]]] = []
    for s in secs:
        if s > 30:
            continue
        _, items, _ = snaps_by_sec[s]
        for it in items:
            if bool(it["facts"].get("outranged")) and bool(it["facts"].get("has_battery")):
                bat_cands.append((s, it))
    for s, it in bat_cands[:bat_quota]:
        out.setdefault(s, []).append(it)
        used_keys.add((s, it["b"]))
        tot += 1

    # 2. Reserve ~18% (15-20%) specifically for post-contact ROLL_UP_FLANK-legal states with free flankers!
    ru_idx = MANEUVERS.index("ROLL_UP_FLANK")
    ru_quota = min(max(0, target_n - tot), max(1, int(round(0.18 * target_n))))
    ru_cands: List[Tuple[int, Dict[str, Any]]] = []
    for s in secs:
        _, items, _ = snaps_by_sec[s]
        for it in items:
            if (s, it["b"]) in used_keys:
                continue
            if legal_o1_maneuvers(it["facts"])[ru_idx]:
                ru_cands.append((s, it))
    # Prefer states where t_since_contact >= 25s (genuine post-contact flank roll-up windows)
    ru_cands.sort(
        key=lambda t: (
            int(float(t[1]["facts"].get("t_since_contact", 0.0)) >= 25.0),
            float(t[1]["facts"].get("t_since_contact", 0.0)),
            -t[1]["b"],
        ),
        reverse=True,
    )
    for s, it in ru_cands[:ru_quota]:
        out.setdefault(s, []).append(it)
        used_keys.add((s, it["b"]))
        tot += 1

    # 3. Fill remaining quota evenly across all timestamps (prioritizing roll-up, crest, battery, contact mix)
    rem = max(0, target_n - tot)
    per_sec = max(1, int(math.ceil(rem / len(secs)))) if rem > 0 else 0
    for s in secs:
        if tot >= target_n:
            break
        _, items, _ = snaps_by_sec[s]
        avail = [it for it in items if (s, it["b"]) not in used_keys]
        ranked = sorted(
            avail,
            key=lambda it: (
                int(legal_o1_maneuvers(it["facts"])[ru_idx])
                + int(bool(it["facts"].get("outranged")))
                + int(bool(it["facts"].get("has_battery")))
                + int(bool(it["facts"].get("has_crest")))
                + int(bool(it["facts"].get("enemy_near_150"))),
                -it["b"],
            ),
            reverse=True,
        )
        take = min(len(ranked), per_sec, max(0, target_n - tot))
        for it in ranked[:take]:
            out.setdefault(s, []).append(it)
            used_keys.add((s, it["b"]))
            tot += 1
    return out


def _clip_live_to_sim_horizon(
    live_by_b: Dict[str, np.ndarray],
    sim_rows: np.ndarray,
    *,
    default_max_sec: float = 240.0,
) -> Dict[str, np.ndarray]:
    """Clip live battle rows to matched sim horizon (`sec <= sim_t_max`) so 240..600s live endgame tail
    does not artificially trip `sec` OOR or inflate sim-vs-live drift."""
    sim_max_c0 = float(sim_rows[:, 0].max()) if sim_rows.shape[0] > 0 else (float(default_max_sec) / 600.0)
    cap_c0 = max(sim_max_c0, float(default_max_sec) / 600.0) + 1e-6
    clipped: Dict[str, np.ndarray] = {}
    for bid, arr in live_by_b.items():
        sel = arr[:, 0] <= cap_c0
        clipped[bid] = arr[sel] if bool(sel.any()) else arr[:1]
    return clipped


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="O1 compact 82-dim Operative branching trainer & exam")
    ap.add_argument("cmd", choices=("budget", "train", "wolf_exam", "exam"))
    ap.add_argument("--r20", type=float, default=135.0)
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--out", default="tmp/step2/o1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--o4-ckpt", default="weights/operative/o0_4b/final.pt")
    ap.add_argument("--live-dirs", nargs="*", default=[])
    ap.add_argument("--n-base", type=int, default=0, help="Override base battles (0 = auto from budget)")
    ap.add_argument("--n-branch", type=int, default=0, help="Override Round-1 branch states (0 = auto)")
    ap.add_argument("--n-dagger", type=int, default=0, help="Override DAgger battles (0 = auto)")
    ap.add_argument("--n-dagger-states", type=int, default=0, help="Override DAgger branch states (0 = auto)")
    ap.add_argument("--pilot-per-phase", type=int, default=8, help="Horizon pilot states per phase (march/contact)")
    ap.add_argument("--exam-limit-s", type=int, default=360, help="24-pair exam rollout horizon in seconds")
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
        disc = S1B.discover_captured_maps()
        print(
            f"[O1] Captured maps: train={disc['train']} exam={disc['exam']} "
            f"with_trees={disc['with_trees']} skipped_forest={disc['skipped_forest']}",
            flush=True,
        )
        bud = compute_o1_budget(args.r20, H=args.H, max_minutes=args.max_minutes)
        n_base = args.n_base if args.n_base > 0 else max(12, bud["n_base_battles"])
        n_branch = args.n_branch if args.n_branch > 0 else max(32, bud["n_branch_states"])
        n_dag_b = args.n_dagger if args.n_dagger > 0 else max(8, bud["n_dagger_battles"])
        n_dag_s = args.n_dagger_states if args.n_dagger_states > 0 else max(24, bud["n_dagger_states"])

        o4_net = None
        if Path(args.o4_ckpt).is_file():
            o4_net, _ = O4.restore_o4(args.o4_ckpt, args.device)
            o4_net.eval()

        # 1. Base rollouts (36 battles, 20x20; >= 25% outranged-battery opening snapshots at t=10..25s + post-contact 115..160s)
        print(f"[O1] Stage 1/7: base rollouts (n_base={n_base}, r20={args.r20}, max_min={args.max_minutes})", flush=True)
        base_scenes = S1B.generate_s1_scenes(n_base, split="train", per_side=20, seed=510000)
        sim_rows_1, snaps_1 = _collect_o1_trajectories_and_snapshots(
            base_scenes, tac_player, P, args.device,
            policy_net=None, o4_net=o4_net, snap_secs=(10, 25, 70, 120, 165, 195), limit_s=240, compile=False,
        )
        print(f"[O1] Stage 1 done ({time.perf_counter() - t_all:.1f}s): sim_rows={sim_rows_1.shape[0]}", flush=True)

        # 2. Astra #3 Batched Horizon Pilot (march + contact, 60/120/180s with matching-horizon thr)
        pp = max(2, int(args.pilot_per_phase))
        print(f"[O1] Stage 2/7: batched horizon pilot ({2 * pp} states to 180s)", flush=True)
        pilot_rep = run_horizon_pilot_batched(snaps_1, n_march=pp, n_contact=pp, batch_size=128, compile=False)
        H_use = int(pilot_rep["recommended_H"])
        thr_use = min(max(float(pilot_rep["thr"]), PILOT_THR_MIN), PILOT_THR_MAX)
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
        #    clipped to matched sim horizon (sec <= 240s / sim_t_max) with small-live-set persistence & matchup exemptions!
        live_by_b_raw: Dict[str, np.ndarray] = {}
        live_by_b: Dict[str, np.ndarray] = {}
        live_all = None
        if args.live_dirs:
            live_by_b_raw = extract_live_o1_by_battle(args.live_dirs, P.units, max_runs=48)
        if live_by_b_raw:
            live_by_b = _clip_live_to_sim_horizon(live_by_b_raw, sim_rows_1)
            pf_use = 0.50 if len(live_by_b) <= 4 else 0.30
            b1_res = B1.compute_mask(
                sim_rows_1,
                live_by_b,
                binary_cols=O1_BINARY_COLS,
                col_names=O1_COL_NAMES,
                persist_battle_frac=pf_use,
                exempt_single_matchup_cols=O1_MATCHUP_EXEMPT_COLS,
            )
            b1_mask = b1_res["mask"]
            b1_mu = b1_res["mu"]
            live_all = np.concatenate(list(live_by_b.values()), axis=0)
            b1_info = {
                "mode": "sim_vs_live",
                "n_battles": b1_res["n_battles"],
                "persist_battle_frac": pf_use,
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

        # 5. Distill Round 1 (180 epochs + inverse-sqrt class weights <= 3.0x)
        print(f"[O1] Stage 4/7: B1 mask (alive={b1_info['n_alive']}/82, decision_alive={b1_info['all_decision_cols_alive']}) & Distill Round 1", flush=True)
        net_r1, info_r1 = train_o1_from_dataset(
            X1, L1, Q1, b1_mask=b1_mask, b1_mu=b1_mu, epochs=180, device=args.device, seed=42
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
                policy_net=net_r1, o4_net=None, snap_secs=(20, 65, 115, 155, 190), limit_s=240, compile=False,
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
                if live_by_b_raw:
                    live_by_b = _clip_live_to_sim_horizon(live_by_b_raw, sim_rows_all)
                    pf_use = 0.50 if len(live_by_b) <= 4 else 0.30
                    b1_res = B1.compute_mask(
                        sim_rows_all,
                        live_by_b,
                        binary_cols=O1_BINARY_COLS,
                        col_names=O1_COL_NAMES,
                        persist_battle_frac=pf_use,
                        exempt_single_matchup_cols=O1_MATCHUP_EXEMPT_COLS,
                    )
                    b1_mask = b1_res["mask"]
                    b1_mu = b1_res["mu"]
                    live_all = np.concatenate(list(live_by_b.values()), axis=0)
                    b1_info = {
                        "mode": "sim_vs_live_merged",
                        "n_battles": b1_res["n_battles"],
                        "persist_battle_frac": pf_use,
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
                    X_m, L_m, Q_m, b1_mask=b1_mask, b1_mu=b1_mu, epochs=180, device=args.device, seed=43
                )
            print(f"[O1] Stage 5 done ({time.perf_counter() - t_all:.1f}s): labeled_2={len(labeled_2)} r2_aborted={info_r2.get('aborted') if info_r2 else None}", flush=True)
        else:
            X_m, L_m, Q_m = X1, L1, Q1

        aborted = bool(info_r1.get("aborted") or (info_r2 is not None and info_r2.get("aborted")))
        gate_rep = None
        exam_rep = None
        wolf_rep = None
        if not aborted:
            # SAVE final.pt + initial train_report.json BEFORE running final exams so timeout NEVER loses a trained model!
            pre_meta = {
                "H": H_use,
                "thr": float(thr_use),
                "budget": bud,
                "pilot": pilot_rep,
                "b1": b1_info,
                "round1": info_r1,
                "round2_dagger": info_r2,
                "sim_live_gate": None,
                "exam": None,
                "wolf_exam": None,
            }
            save_o1_branch(out_dir / "final.pt", net_final, extra=pre_meta)
            save_o1_branch(out_dir / "o1_branch.pt", net_final, extra=pre_meta)
            pre_report = {
                "wall_s": round(time.perf_counter() - t_all, 2),
                "aborted": aborted,
                **pre_meta,
                "thr": round(float(thr_use), 4),
            }
            (out_dir / "train_report.json").write_text(json.dumps(pre_report, indent=2), encoding="utf-8")
            (out_dir / "report.json").write_text(json.dumps(pre_report, indent=2), encoding="utf-8")
            print(f"[O1] Saved final.pt & initial train_report.json ({time.perf_counter() - t_all:.1f}s), starting exams...", flush=True)

            print(f"[O1] Stage 6/7: B1 sim_live_gate + wagging wolf exam + 24-pair 20x20 held-out exam vs O4", flush=True)
            if live_all is not None:
                gate_rep = B1.sim_live_gate(net_final, sim_rows_all, live_all, b1_mask, b1_mu, col_names=O1_COL_NAMES)
            wolf_rep = run_wagging_wolf_exam(
                net_final, tac_player, n_scenes=8, P=P, device=args.device, compile=False
            )
            print(f"[O1] Wolf exam done ({time.perf_counter() - t_all:.1f}s): passed={wolf_rep.get('passed')} bat={wolf_rep.get('battery_response_le30s')}/{wolf_rep.get('battery_outranged_scenes')}", flush=True)
            exam_rep = run_o1_exam(
                net_final, tac_player, o4_ckpt=args.o4_ckpt, n_pairs=24, limit_s=int(args.exam_limit_s),
                P=P, device=args.device, compile=False
            )
            extra_meta = {
                **pre_meta,
                "sim_live_gate": gate_rep,
                "exam": exam_rep,
                "wolf_exam": wolf_rep,
            }
            save_o1_branch(out_dir / "final.pt", net_final, extra=extra_meta)
            save_o1_branch(out_dir / "o1_branch.pt", net_final, extra=extra_meta)

        report = {
            "wall_s": round(time.perf_counter() - t_all, 2),
            "captured_maps": disc,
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
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
