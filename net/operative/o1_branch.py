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
            out.append(oh + [u["hp"], al, dh])
        return out

    ds = np.concatenate([_deepsets_pool_8(_unit_rows(own_units)), _deepsets_pool_8(_unit_rows(en_units))], axis=0)
    feat = np.concatenate([macro, ds], axis=0).astype(np.float32)
    assert feat.shape == (O1_DIM,), f"Expected {O1_DIM}, got {feat.shape}"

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
        "battery_pos": (e_bats[0][0], e_bats[0][1]) if has_battery else None,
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
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract 82-dim O1 feature vector from simulator `(State, StackController)` for battle `b`."""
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
        rec = {
            "x": x_i, "z": z_i,
            "vx": float(u["vx"][b, i].item()), "vz": float(u["vz"][b, i].item()),
            "hp": float(u["hp"][b, i].item()), "mp": float(u["mp"][b, i].item()),
            "alive": (float(u["men"][b, i].item()) > 0.0) and (not bool(u["gone"][b, i].item())),
            "routing": bool(u["r"][b, i].item()),
            "melee": bool(u["m"][b, i].item()),
            "firing": bool(u["fire"][b, i].item()),
            "ammo_frac": (float(u["a"][b, i].item()) / ammo0) if ammo0 > 0.0 else 0.0,
            "rng": rng, "run": run,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(u["cost"][b, i].item()),
        }
        (own_u if sd == 1 else en_u).append(rec)

    return _build_o1_vector(
        sec=float(ctrl.sec),
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact,
        own_units=own_u,
        en_units=en_u,
        crest_xy=crest_xy,
        nav_map=nav_map,
        map_half=float(st.bounds),
    )


def extract_o1_from_live_doc(
    doc: Dict[str, Any],
    passports: Dict[str, Any],
    *,
    sec: Optional[float] = None,
    doctrine: str = "HOLD_CREST",
    maneuver_age: float = 0.0,
    had_contact: bool = False,
    nav_map: Optional[NAV.NavMap] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract the EXACT same 82-dim O1 feature vector from a live WH3 `companion.jsonl` `chain.doc`!"""
    if nav_map is None and doc.get("map"):
        nav_map = NAV.load_nav_map(doc.get("map"))
    own_u, en_u = [], []
    for u in doc.get("units") or []:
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
        ammo0 = float((p.get("missile") or {}).get("ammo") or 0.0)
        is_lord = str(u.get("n") or "").endswith("_lord") or caste == "lord"
        large = str(p.get("size") or "") in ("large", "very_large")
        x_i, z_i = float(u.get("x", 0.0)), float(u.get("z", 0.0))
        h_i = nav_map.height_at(x_i, z_i) if (nav_map is not None and nav_map.has_terrain) else 0.0
        men = float(u.get("men", 0.0))
        rec = {
            "x": x_i, "z": z_i,
            "vx": float(u.get("vx", 0.0)), "vz": float(u.get("vz", 0.0)),
            "hp": float(u.get("hp", 0.0)), "mp": float(u.get("mp", 1.0)),
            "alive": men > 0.0 and float(u.get("hp", 0.0)) > 0.0,
            "routing": bool(u.get("r", False)) or bool(u.get("s", False)),
            "melee": bool(u.get("m", False)),
            "firing": bool(u.get("fire", False)),
            "ammo_frac": min(1.0, float(u.get("a", 0.0)) / max(ammo0, 1.0)) if ammo0 > 0.0 else (1.0 if float(u.get("a", 0.0)) > 0 else 0.0),
            "rng": rng, "run": run,
            "cls5": _unit_class_5(caste, rng, run, is_lord, large),
            "height": h_i,
            "cost": float(p.get("cost") or 500.0),
        }
        (own_u if sd == 1 else en_u).append(rec)

    t_s = float(sec) if sec is not None else float(doc.get("t", 0.0)) / 1000.0
    return _build_o1_vector(
        sec=t_s,
        doctrine=doctrine,
        maneuver_age=maneuver_age,
        had_contact=had_contact,
        own_units=own_u,
        en_units=en_u,
        nav_map=nav_map,
    )


def extract_live_o1_by_battle(
    runs_dirs: Any,
    passports: Dict[str, Any],
    *,
    run_names: Optional[Sequence[str]] = None,
    max_runs: int = 24,
) -> Dict[str, np.ndarray]:
    """Extract live 82-dim O1 feature matrices grouped by battle from `companion.jsonl` runs."""
    docs_by_run = B1.load_live_companion_docs(runs_dirs, run_names=run_names, max_runs=max_runs)
    out: Dict[str, np.ndarray] = {}
    for run_name, ticks in docs_by_run.items():
        rows: List[np.ndarray] = []
        had_contact = False
        nav_cache: Dict[str, Any] = {}
        for tk in ticks:
            doc = tk["doc"]
            mp = doc.get("map")
            if mp not in nav_cache:
                nav_cache[mp] = NAV.load_nav_map(mp) if mp else None
            vec, facts = extract_o1_from_live_doc(
                doc, passports, sec=tk["sec"], had_contact=had_contact, nav_map=nav_cache[mp]
            )
            had_contact = had_contact or bool(facts["melee"])
            rows.append(vec)
        if rows:
            out[run_name] = np.stack(rows, axis=0)
    return out


# ------------------------------------------------------------------ Pure-geometry maneuver executor (ZERO overrides!)

def apply_o1_maneuver(
    ctrl: BR.StackController,
    st: S.State,
    raw: torch.Tensor,
    b: int,
    maneuver_idx: int,
    facts: Dict[str, Any],
    sec: int,
) -> None:
    """Turn O1 maneuver index (0..6) into a zone update via `ctrl.level` — pure geometry, ZERO tactical overrides."""
    name = MANEUVERS[int(maneuver_idx)]
    if name == "KEEP":
        return
    f = ctrl.level.facts(ctrl.wrap, raw, ctrl.setup.card, b, sec)
    if f is None or f["melee"]:
        return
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
        ctrl.level.apply(ctrl.wrap, raw, b, "LM", f4, ctrl.units, sec)
    elif name == "STOP_BRACE":
        ctrl.level.apply(ctrl.wrap, raw, b, "L0", f4, ctrl.units, sec)
    elif name == "PRESS_BATTERY":
        # Advance/commit directly toward enemy battery cluster
        ctrl.level.apply(ctrl.wrap, raw, b, "LM", f4, ctrl.units, sec)
    elif name == "HOLD_CREST":
        cxy = facts.get("crest_xy")
        if cxy is not None:
            h_deg = math.degrees(math.atan2(facts["ex"] - cxy[0], facts["ez"] - cxy[1])) % 360.0
            f4["ls"] = (float(cxy[0]), float(cxy[1]), h_deg)
            ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec)
    elif name == "RETIRE_REVERSE":
        cxy = facts.get("crest_xy")
        if cxy is not None:
            h_deg = math.degrees(math.atan2(facts["ex"] - cxy[0], facts["ez"] - cxy[1])) % 360.0
            rx, rz = SDP.reverse_slope_shift(cxy[0], cxy[1], h_deg, back_m=BP.REVERSE_SLOPE_BACK_M)
            f4["ls"] = (float(rx), float(rz), h_deg)
            ctrl.level.apply(ctrl.wrap, raw, b, "LS", f4, ctrl.units, sec)
    ctrl.moved_t[b] = True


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

@torch.no_grad()
def run_horizon_pilot(
    snapshots: Sequence[Tuple[BR.BranchSnapshot, Dict[str, Any], bool]],
    enemy_fn: Any,
    *,
    device: str = "cpu",
    compile: Any = None,
    noise_thr: Optional[float] = None,
) -> Dict[str, Any]:
    """Astra #3 March-vs-Contact Horizon Pilot:
    Runs each snapshot's legal maneuvers ONCE to 180s, reading trade_score at 60s, 120s, 180s.
    Separates march vs contact AND excludes noise-ties (s_best_180 - s_KEEP_180 <= thr) when
    measuring >=70% agreement with 180s distinguishable winners!"""
    t0 = time.perf_counter()
    # 1. Estimate KEEP doublet noise if not given
    if noise_thr is None:
        diffs = []
        for snap, _, _ in snapshots[:min(8, len(snapshots))]:
            st_p, ctrl_p = snap.gather([0, 0], battle_id_offsets=[0, 500000])
            st0 = st_p.clone()
            BR.rollout_seconds(st_p, ctrl_p, enemy_fn, 60, compile=compile)
            sc = BR.trade_score(st_p, st0).detach().cpu().tolist()
            diffs.append(sc[0] - sc[1])
        sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.02
        thr = max(1.5 * sd, 0.015)
    else:
        thr = float(noise_thr)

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

        def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur == start_sec:
                for bi, m_idx in enumerate(leg_idx):
                    apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur)

        def _watch(sec_now, st_cur, _c):
            dt = sec_now - start_sec
            if dt in (60, 120, 180):
                reads[dt] = BR.trade_score(st_cur, st0).detach().cpu().tolist()

        BR.rollout_seconds(st_b, ctrl_b, enemy_fn, 180, compile=compile, op_cb=_fork_op, watch_cb=_watch)
        for h_s in (60, 120, 180):
            if h_s not in reads:
                reads[h_s] = BR.trade_score(st_b, st0).detach().cpu().tolist()

        keep_pos = leg_idx.index(0)
        best_180_pos = int(np.argmax(reads[180]))
        best_120_pos = int(np.argmax(reads[120]))
        best_60_pos = int(np.argmax(reads[60]))
        distinguishable = (reads[180][best_180_pos] - reads[180][keep_pos]) > thr

        records.append({
            "idx": idx_s,
            "phase": "contact" if is_contact else "march",
            "distinguishable": distinguishable,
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
    recommended_H = 60 if (all_s["agree_60_180"] >= 0.70 and (march_s["distinguishable"] == 0 or march_s["agree_60_180"] >= 0.70)) else 120

    return {
        "thr": round(thr, 4),
        "signal_share": round(signal_share, 4),
        "stop_low_signal": signal_share < 0.25,
        "recommended_H": recommended_H,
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
    compile: Any = None,
) -> Dict[str, Any]:
    """Evaluate all legal maneuvers from `snap` for `H` seconds + `+15s later` hysteresis check on winner."""
    legal = legal_o1_maneuvers(facts)
    leg_idx = [m for m, ok in enumerate(legal) if ok]
    st_b, ctrl_b = snap.gather([0] * len(leg_idx))
    st0 = st_b.clone()
    start_sec = ctrl_b.sec

    def _fork_op(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur == start_sec:
            for bi, m_idx in enumerate(leg_idx):
                apply_o1_maneuver(c_cur, st_cur, raw_cur, bi, m_idx, facts, sec_cur)

    BR.rollout_seconds(st_b, ctrl_b, enemy_fn, H, compile=compile, op_cb=_fork_op)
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
    if best_m != 0 and (s_best - s_keep) > thr:
        st_l, ctrl_l = snap.clone()
        st0_l = st_l.clone()
        later_sec = ctrl_l.sec + later_delay_s

        def _later_op(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur == later_sec and not bool(st_cur.done[0]):
                _, facts_l = extract_o1_from_sim(st_cur, c_cur, 0, crest_xy=facts.get("crest_xy"))
                apply_o1_maneuver(c_cur, st_cur, raw_cur, 0, best_m, facts_l, sec_cur)

        BR.rollout_seconds(st_l, ctrl_l, enemy_fn, H, compile=compile, op_cb=_later_op)
        s_later = float(BR.trade_score(st_l, st0_l)[0].item())
        if (s_best - s_later) > thr:
            chosen = best_m

    # Soft target q = softmax((s - s_KEEP)/thr) over legal maneuvers (damped toward KEEP when hysteresis held KEEP)
    leg_arr = np.asarray(legal, dtype=bool)
    sc_eff = scores.copy()
    if chosen == 0 and best_m != 0:
        sc_eff[best_m] = min(sc_eff[best_m], s_keep)
    rel = np.where(leg_arr, (sc_eff - s_keep) / max(thr, 1e-4), -1e9)
    rel = rel - np.max(rel)
    ex = np.where(leg_arr, np.exp(np.clip(rel, -40.0, 0.0)), 0.0)
    q = (ex / max(ex.sum(), 1e-12)).astype(np.float32)

    return {
        "legal": leg_arr,
        "scores": scores,
        "q": q,
        "label": chosen,
        "best_raw": best_m,
        "s_keep": s_keep,
        "s_best": s_best,
        "s_later": s_later,
    }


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
    epochs: int = 40,
    lr: float = 1e-3,
    kl_weight: float = 0.2,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[OpBranchNet, Dict[str, Any]]:
    """Distill compact 82-dim OpBranchNet with soft CE + reflection aug + 0.2*KL warmup anchor + B1 mask."""
    # Check 80% single-maneuver dominance stop condition
    top_labs = [int(np.argmax(q_targets[i])) for i in range(X.shape[0])]
    counts = {MANEUVERS[k]: int(sum(1 for w in top_labs if w == k)) for k in range(N_MANEUVERS)}
    top_share = max(counts.values()) / max(len(top_labs), 1)
    if top_share > 0.80:
        return OpBranchNet().to(device), {
            "aborted": True,
            "reason": f"single_maneuver_dominance:{top_share:.3f}>0.80",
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

    return net.eval(), {
        "aborted": False,
        "n_states": int(X.shape[0]),
        "params": net.param_count(),
        "label_counts": counts,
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
        # Identify one fast enemy unit per battle (side 2, run >= 6.5, non-lord)
        s2 = (u["side"] == 2) & (u["men"] > 0) & ~u["gone"] & ~u["r"] & ~u["lord"]
        fast = s2 & (u["run"] >= 6.5)
        if not bool(fast.any()):
            return o
        # Pick first fast slot per battle
        f_slot = fast.float().argmax(1)
        has_f = fast.any(1)
        # Own centroid
        s1 = (u["side"] == 1) & (u["men"] > 0) & ~u["gone"]
        ox = (u["x"] * s1.float()).sum(1) / s1.float().sum(1).clamp(min=1.0)
        oz = (u["z"] * s1.float()).sum(1) / s1.float().sum(1).clamp(min=1.0)
        # Enemy centroid
        ex = (u["x"] * s2.float()).sum(1) / s2.float().sum(1).clamp(min=1.0)
        ez = (u["z"] * s2.float()).sum(1) / s2.float().sum(1).clamp(min=1.0)
        dx, dz = ox - ex, oz - ez
        dn = torch.sqrt(dx * dx + dz * dz).clamp(min=1.0)
        ux, uz = dx / dn, dz / dn
        # Period 28s: dart +65m forward for 14s, retreat to enemy line for 14s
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
    compile: Any = None,
) -> Dict[str, Any]:
    """Opus 'wagging wolf' camper exam (8 scenes x 300s). Passes iff ALL THREE hold:
      1. maneuver switches <= 1.0 / min,
      2. 0 uphill ASSAULT_FRONT without range advantage,
      3. when outranged by enemy battery, PRESS_BATTERY or ADVANCE_MIDRANGE within <= 30 s."""
    t0 = time.perf_counter()
    P = P or load_params()
    st, card, maps = BR.build_showcase_batch(n_scenes, per_side=20, map_name="ksl_plains_01", P=P, device=device, attacker=2)
    ctrl = BR.StackController(st, card, P, tac_player, att=[0] * n_scenes, map_names=maps, visible=True)
    enemy_fn = make_wagging_wolf_enemy()

    switches = [0] * n_scenes
    last_m = [0] * n_scenes
    last_m_t = [0] * n_scenes
    had_contact = [False] * n_scenes
    uphill_assaults = 0
    battery_outranged_scenes = 0
    battery_response_ok = 0
    first_bat_resp = [None] * n_scenes
    saw_outranged_bat = [False] * n_scenes

    def _op_cb(st_cur, c_cur, raw_cur, sec_cur):
        nonlocal uphill_assaults
        if sec_cur % decide_every_s != 0:
            return
        for b in range(n_scenes):
            if bool(st_cur.done[b]):
                continue
            vec, facts = extract_o1_from_sim(
                st_cur, c_cur, b,
                maneuver_age=float(sec_cur - last_m_t[b]),
                had_contact=had_contact[b],
            )
            had_contact[b] = had_contact[b] or bool(facts["melee"])
            if facts["has_battery"] and facts["outranged"]:
                saw_outranged_bat[b] = True
            leg = legal_o1_maneuvers(facts)
            xt = torch.tensor(vec[None], dtype=torch.float32, device=device)
            lt = torch.tensor([leg], dtype=torch.bool, device=device)
            act = int(net(xt, lt)[0].argmax().item())
            if act != 0 and act != last_m[b]:
                switches[b] += 1
                last_m[b] = act
                last_m_t[b] = sec_cur
            # Check uphill ASSAULT_FRONT without range advantage
            if MANEUVERS[act] == "ASSAULT_FRONT" and facts["h_diff"] < -3.0 and (facts["own_eff_rng"] <= facts["enemy_max_rng"]):
                uphill_assaults += 1
            if saw_outranged_bat[b] and first_bat_resp[b] is None and MANEUVERS[act] in ("PRESS_BATTERY", "ADVANCE_MIDRANGE"):
                first_bat_resp[b] = sec_cur
            apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur)

    BR.rollout_seconds(st, ctrl, enemy_fn, limit_s, compile=compile, op_cb=_op_cb)
    max_sw_per_min = max(s / (limit_s / 60.0) for s in switches)
    mean_sw_per_min = float(np.mean([s / (limit_s / 60.0) for s in switches]))
    for b in range(n_scenes):
        if saw_outranged_bat[b]:
            battery_outranged_scenes += 1
            if first_bat_resp[b] is not None and first_bat_resp[b] <= 30:
                battery_response_ok += 1

    bat_ok = (battery_outranged_scenes == 0) or (battery_response_ok == battery_outranged_scenes)
    passed = (max_sw_per_min <= 1.0 + 1e-6) and (uphill_assaults == 0) and bat_ok
    return {
        "passed": passed,
        "n_scenes": n_scenes,
        "mean_switches_per_min": round(mean_sw_per_min, 3),
        "max_switches_per_min": round(max_sw_per_min, 3),
        "uphill_assaults_no_rng_adv": uphill_assaults,
        "battery_outranged_scenes": battery_outranged_scenes,
        "battery_response_le30s": battery_response_ok,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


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
    compile: Any = None,
) -> Dict[str, Any]:
    """24-pair 20x20 held-out exam: O1 OpBranchNet (ZERO script overrides) vs Step 1 Operative (O4)."""
    t0 = time.perf_counter()
    P = P or load_params()
    scenes = S1B.generate_s1_scenes(n_pairs, split="exam", per_side=20, seed=910000)

    o4_net = None
    if Path(o4_ckpt).is_file():
        o4_net, _ = O4.restore_o4(o4_ckpt, device)
        o4_net.eval()

    def _build_batch():
        armies, maps, atts, en_names, bids = [], [], [], [], []
        for sc in scenes:
            own_u = S1B._deploy_plan_units(sc["own_keys"], P.units, sc["own_zone"], sc["fd"]["centre"], "HOLD_CREST_1")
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
            en_names.append(sc["enemy_script"])
            bids.append(int(sc["seed"]))
        from net.matchup import duel as DU
        from net.unit import ckpt as UT
        from sim import scenario, terrain
        st = scenario.build(armies, P, device=device, per_side=20)
        st.u[S.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(n_pairs, st.N).clone()
        for m in dict.fromkeys(maps):
            if m and m != "flat":
                terrain.set_map(st, DU.map_id(m), battles=[x == m for x in maps])
        card = UT.cards(st, device).float()
        ctrl = BR.StackController(st, card, P, tac_player, att=atts, map_names=maps, visible=True)
        return st, ctrl, BR.make_enemy_fn(en_names)

    # Arm A: O1 net (ZERO overrides!)
    st_a, ctrl_a, en_a = _build_batch()
    last_m_t = [0] * n_pairs
    had_c = [False] * n_pairs

    def _o1_cb(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur % decide_every_s != 0:
            return
        for b in range(n_pairs):
            if bool(st_cur.done[b]):
                continue
            vec, facts = extract_o1_from_sim(st_cur, c_cur, b, maneuver_age=float(sec_cur - last_m_t[b]), had_contact=had_c[b])
            had_c[b] = had_c[b] or bool(facts["melee"])
            leg = legal_o1_maneuvers(facts)
            act = int(net(torch.tensor(vec[None], dtype=torch.float32, device=device),
                          torch.tensor([leg], dtype=torch.bool, device=device))[0].argmax().item())
            if act != 0:
                last_m_t[b] = sec_cur
            apply_o1_maneuver(c_cur, st_cur, raw_cur, b, act, facts, sec_cur)

    BR.rollout_seconds(st_a, ctrl_a, en_a, limit_s, compile=compile, op_cb=_o1_cb)
    sc_o1 = BR.trade_score(st_a).detach().cpu().numpy()

    # Arm B: Step 1 Operative (O4)
    st_b, ctrl_b, en_b = _build_batch()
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

    BR.rollout_seconds(st_b, ctrl_b, en_b, limit_s, compile=compile, op_cb=_o4_cb)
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
        "passed_pair_gate": (mean_d >= 0.0) and (ci_lo > -0.02),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="O1 compact 82-dim Operative branching trainer & exam")
    ap.add_argument("cmd", choices=("budget", "wolf_exam", "exam"))
    ap.add_argument("--r20", type=float, default=40.0)
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.cmd == "budget":
        print(json.dumps(compute_o1_budget(args.r20, H=args.H), indent=2))
        return

    P = load_params()
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    tac_player = PN.NetPlayer(TC.restore(str(tac_ckpt), args.device)[0].eval(), greedy=True) if tac_ckpt.is_file() else PN.PLAYERS["TEACH"]()
    net = restore_o1_branch(args.ckpt, args.device)[0] if args.ckpt else OpBranchNet().to(args.device).eval()
    if args.cmd == "wolf_exam":
        rep = run_wagging_wolf_exam(net, tac_player, P=P, device=args.device, compile=None)
    else:
        rep = run_o1_exam(net, tac_player, P=P, device=args.device, compile=None)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
