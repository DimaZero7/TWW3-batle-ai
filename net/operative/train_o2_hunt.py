"""O2 Positional v4 (`+HUNT_RANGED`) Trainer, CPU Preflight & 5-Gate GPU Acceptance Exam.

Trains ONLY the 0-init `hunt_mlp` (`90 -> 48 -> 24 -> 1`, output `delta` so
`logit_8 = max_legal(logits_07) + delta`) on top of the frozen accepted
`weights/operative/o2_positional_v3/final.pt` (`82 -> 128 -> 128 -> 8`) backbone.

Guarantees:
  - Literal `0.0` `zero_diff` on all 8 legacy maneuvers `0..7` (frozen backbone + `delta=-6.0` init)
  - 100% generic features (`82..89` computed inside shared `o1_branch._build_o1_vector`)
  - Exact 1:1 `sim == live_doc` parity on all 90 features (`max_diff < 1e-5`)
  - Pure factual legality mask (`leg[8]`) — neural net learns surplus, guard safety & reachability
  - Disjoint seed bands (`880M` train, `884M` S_hunt, `886M` H_hunt 6-axis held-out, `888M` GPU A/B)
  - Full 5-gate acceptance exam including 64-pair CRN GPU battle A/B (`v4` vs `v3`) with `hunt_lock` active.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace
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
from net.matchup import duel as DU
from net.operative import nav as NAV
from net.operative import o1_branch as O1B
from net.operative import o4_outranged as O4
from net.operative import opside as OPS
from net.strategist import crest as CR
from net.strategist import s1_branch as S1B
from net.strategist import s1_ground as SG_MAP
from net.tactic import chase as CH
from net.tactic import ckpt as TC
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.unit import ckpt as UT
from sim import orders as O
from sim import scenario
from sim import state as S
from sim import terrain
from sim.params import load as load_params

TRAIN_SEED_BASE = 880_000_000
VAL_SEED_BASE = 882_000_000
S_HUNT_SEED_BASE = 884_000_000
H_HUNT_SEED_BASE = 886_000_000
AB_SEED_BASE = 888_000_000

# Strictly disjoint map pools (train vs held-out axis `map`)
TRAIN_MAPS = (
    "flat",
    "emp_grasslands_01",
    "badlands_wastelands_01",
    "emp_forest_01",
    "kho_wastes_01",
    "ksl_plains_01",
    "brt_hills_01",
    "ksl_mountains_01",
)
HELD_MAPS = (
    "gen_mountains_01",
    "ksl_river_01",
    "dar_mountains_01",
)
assert set(TRAIN_MAPS).isdisjoint(set(HELD_MAPS))

# Strictly disjoint faction unit pools (train vs held-out axis `factions`)
TRAIN_FACTIONS = ("emp", "dwf", "hef", "brt")
HELD_FACTIONS = ("skv", "grn", "cth", "ksl")
assert set(TRAIN_FACTIONS).isdisjoint(set(HELD_FACTIONS))

_O1_CPU_KEYS = (
    "side", "vis", "range", "run", "lord", "large",
    "x", "z", "vx", "vz", "hp", "mp", "men", "gone",
    "r", "s", "m", "fire", "a", "ammo0", "cost",
)


def _memoize_map_loaders() -> None:
    if getattr(_memoize_map_loaders, "_done", False):
        return
    orig_blk = OPS.blocked_of
    orig_nav = NAV.load_nav_map
    orig_mid = DU.map_id
    blk_cache: Dict[Any, Any] = {}
    nav_cache: Dict[Any, Any] = {}
    mid_cache: Dict[Any, Any] = {}

    def _blk_cached(m):
        if m not in blk_cache:
            blk_cache[m] = orig_blk(m)
        return blk_cache[m]

    def _nav_cached(m):
        if m not in nav_cache:
            nav_cache[m] = orig_nav(m)
        return nav_cache[m]

    def _mid_cached(m):
        if m not in mid_cache:
            mid_cache[m] = orig_mid(m)
        return mid_cache[m]

    OPS.blocked_of = _blk_cached
    NAV.load_nav_map = _nav_cached
    DU.map_id = _mid_cached
    _memoize_map_loaders._done = True


def _faction_of_key(key: str) -> str:
    k = str(key).lower()
    for tag, fac in (
        ("_emp_", "emp"), ("_dwf_", "dwf"), ("_hef_", "hef"), ("_brt_", "brt"),
        ("_skv_", "skv"), ("_grn_", "grn"), ("_cth_", "cth"), ("_ksl_", "ksl"),
        ("_def_", "def"), ("_lzd_", "lzd"), ("_kho_", "kho"), ("_chs_", "chs"),
    ):
        if tag in k:
            return fac
    return "other"


def _build_unit_pools(P: Any, factions: Sequence[str]) -> Dict[str, List[str]]:
    fac_set = set(factions)
    lords: List[str] = []
    inf: List[str] = []
    rng_slow: List[str] = []
    rng_fast: List[str] = []
    for key, p in P.units.items():
        if _faction_of_key(key) not in fac_set:
            continue
        caste = str(p.get("caste") or "")
        run = float((p.get("speed") or {}).get("run") or 0.0)
        rng = float((p.get("missile") or {}).get("range_m") or 0.0)
        size = str(p.get("size") or "small")
        men = int(p.get("men") or 0)
        if men <= 0:
            continue
        if caste == "lord" and run < 6.5 and size == "small":
            lords.append(key)
        elif caste == "melee_infantry" and rng <= 0.0 and run < 6.0 and size == "small":
            inf.append(key)
        elif caste in ("missile_infantry", "missile_cavalry") and rng >= 70.0 and rng < 320.0:
            if caste == "missile_infantry" and run <= 4.6:
                rng_slow.append(key)
            elif run >= 5.2:
                rng_fast.append(key)
    # Fallback for lords / fast ranged if a held-out pool is narrow
    if not lords:
        for key, p in P.units.items():
            if _faction_of_key(key) in fac_set and str(p.get("caste") or "") == "lord":
                lords.append(key)
    if not rng_fast:
        for key, p in P.units.items():
            if _faction_of_key(key) in fac_set:
                rng = float((p.get("missile") or {}).get("range_m") or 0.0)
                run = float((p.get("speed") or {}).get("run") or 0.0)
                if rng >= 70.0 and run >= 5.0:
                    rng_fast.append(key)
    return {"lords": sorted(lords), "inf": sorted(inf), "rng_slow": sorted(rng_slow), "rng_fast": sorted(rng_fast)}


def hunt_teacher_label(feat: np.ndarray, facts: Dict[str, Any]) -> int:
    """100% generic tactical teacher for Operative action 8 (`HUNT_RANGED`).
    Positive (`1`) iff:
      - Front is committed (`own_inf_eng >= 1` or `front_gap <= 55m`)
      - At least 2 free own G0 infantry with >= 1 on a flank (`|s| >= 10m`)
      - Own standing infantry surplus `>= 1` over enemy standing melee
      - At least 1 unguarded (`>50m` from nearest free enemy melee) free ammo-bearing enemy shooter
      - Reachable slow shooter pair within `<= 285m` (`en_run <= 1.45 * own_run`)."""
    if not bool(facts.get("hunt_front_committed", False)):
        return 0
    if int(facts.get("hunt_own_free_inf_n", 0)) < 2:
        return 0
    if int(facts.get("hunt_inf_surplus", 0)) < 1:
        return 0
    if int(facts.get("hunt_unguarded_rng_n", 0)) < 1:
        return 0
    if float(facts.get("hunt_best_pair_d", 999.0)) > 285.0:
        return 0
    if max(float(feat[O1B.IDX_HUNT_FLANK_L]), float(feat[O1B.IDX_HUNT_FLANK_R])) <= 0.0:
        return 0
    return 1


def _build_hunt_scene(
    P: Any,
    pools: Dict[str, List[str]],
    *,
    seed: int,
    mode: str,
    map_name: str,
    angle_deg: float = 0.0,
    size_override: Optional[Tuple[int, int, int, int]] = None,
    guard_dist_override: Optional[float] = None,
    surplus_override: Optional[int] = None,
    need_ctrl: bool = False,
) -> Dict[str, Any]:
    """Build ONE real simulator State + StackController at a front-contact decision moment,
    extract exact 90-dim `O1` features + `facts` + `leg`, and verify `apply_hunt_ranged` geometry."""
    rnd = random.Random(seed)
    if size_override is not None:
        n_own_inf, n_own_rng, n_en_mel, n_en_rng = size_override
    else:
        n_own_inf = rnd.randint(6, 13)
        n_own_rng = rnd.randint(1, 5)
        if mode == "active":
            sur = surplus_override if surplus_override is not None else rnd.randint(1, 5)
            n_en_mel = max(2, n_own_inf - sur)
            n_en_rng = rnd.randint(1, 6)
        elif mode == "active_partial_guard":
            # Realistic mid-battle case: 1 enemy melee guards one side of the shooter line,
            # leaving >=1 enemy shooters on the other side UNGUARDED (unguarded_sh in 0.2..0.8)!
            sur = surplus_override if surplus_override is not None else rnd.randint(1, 5)
            n_en_mel = max(3, n_own_inf - sur)
            n_en_rng = rnd.randint(2, 6)
        elif mode == "quiet_guarded":
            sur = surplus_override if surplus_override is not None else rnd.randint(1, 4)
            n_en_mel = max(3, n_own_inf - sur)
            n_en_rng = rnd.randint(1, 6)
        elif mode == "quiet_no_surplus":
            sur = surplus_override if surplus_override is not None else rnd.randint(-3, 0)
            n_en_mel = max(3, min(14, n_own_inf - sur))
            n_en_rng = rnd.randint(1, 5)
        elif mode == "quiet_far_or_fast":
            sur = rnd.randint(1, 4)
            n_en_mel = max(2, n_own_inf - sur)
            n_en_rng = rnd.randint(1, 5)
        elif mode == "quiet_no_wing":
            sur = rnd.randint(1, 4)
            n_en_mel = max(2, n_own_inf - sur)
            n_en_rng = rnd.randint(1, 5)
        else:
            raise ValueError(f"Unknown mode {mode!r}")

    # Cap total units per side <= 19 (+1 lord = 20 max)
    n_own_rng = min(n_own_rng, max(0, 19 - n_own_inf))
    n_en_rng = min(n_en_rng, max(1, 19 - n_en_mel))

    own_lord = rnd.choice(pools["lords"])
    en_lord = rnd.choice(pools["lords"])
    own_inf_k = [rnd.choice(pools["inf"]) for _ in range(n_own_inf)]
    own_rng_k = [rnd.choice(pools["rng_slow"]) for _ in range(n_own_rng)]
    en_mel_k = [rnd.choice(pools["inf"]) for _ in range(n_en_mel)]

    use_fast_rng = (mode == "quiet_far_or_fast") and bool(pools["rng_fast"]) and (rnd.random() < 0.45)
    if use_fast_rng:
        en_rng_k = [rnd.choice(pools["rng_fast"]) for _ in range(n_en_rng)]
    else:
        en_rng_k = [rnd.choice(pools["rng_slow"]) for _ in range(n_en_rng)]

    # Base coordinate frame rotated by `angle_deg` (0 deg: own at -x facing +x)
    hd_own = (90.0 + angle_deg) % 360.0
    hd_en = (hd_own + 180.0) % 360.0
    rad = math.radians(hd_own)
    ux, uz = math.sin(rad), math.cos(rad)
    rx, rz = uz, -ux  # right vector
    ox, oz = rnd.uniform(-60.0, 60.0), rnd.uniform(-60.0, 60.0)

    def _pt(fwd: float, lat: float) -> Tuple[float, float]:
        return ox + fwd * ux + lat * rx, oz + fwd * uz + lat * rz

    own_units: List[Dict[str, Any]] = []
    en_units: List[Dict[str, Any]] = []

    # Own lord behind center
    lx, lz = _pt(-45.0, rnd.uniform(-15.0, 15.0))
    own_units.append({"key": own_lord, "x": lx, "z": lz, "b": hd_own, "width": 2.0, "depth_est": 2.0, "general": True})

    # Number of engaged frontline units (pinning enemy frontline!)
    n_pin = max(2, min(n_own_inf - 2, n_en_mel - (2 if mode == "quiet_guarded" else 0)))
    n_pin = max(1, min(n_pin, n_own_inf - 2, n_en_mel))
    n_free_own = n_own_inf - n_pin

    # Place pinned own + enemy melee face-to-face at fwd ~ 0..+12m
    step_pin = min(34.0, 220.0 / max(n_pin, 1))
    pin_s_vals: List[float] = []
    for i in range(n_pin):
        s = (i - (n_pin - 1) / 2.0) * step_pin + rnd.uniform(-2.0, 2.0)
        pin_s_vals.append(s)
        x1, z1 = _pt(-5.0 + rnd.uniform(-2.0, 2.0), s)
        own_units.append({"key": own_inf_k[i], "x": x1, "z": z1, "b": hd_own, "width": 28.0, "depth_est": 8.0, "general": False})

    # Place free own flankers on left/right wings (|s| >= 18m), OR strictly center (|s| < 6m) for quiet_no_wing!
    wing_bias = rnd.choice([-1.0, 0.0, 1.0])
    base_edge = (max(abs(s) for s in pin_s_vals) if pin_s_vals else 30.0) + 32.0
    for j in range(n_free_own):
        if mode == "quiet_no_wing":
            s = rnd.uniform(-6.0, 6.0)
            f = -24.0 - j * 12.0 + rnd.uniform(-3.0, 3.0)
        else:
            if wing_bias < 0:
                sgn = -1.0 if (j < max(1, n_free_own - 1)) else 1.0
            elif wing_bias > 0:
                sgn = 1.0 if (j < max(1, n_free_own - 1)) else -1.0
            else:
                sgn = -1.0 if (j % 2 == 0) else 1.0
            tier = j // 2
            s = sgn * (base_edge + tier * 32.0 + rnd.uniform(-4.0, 6.0))
            f = -18.0 - tier * 10.0 + rnd.uniform(-6.0, 8.0)
        x1, z1 = _pt(f, s)
        own_units.append({"key": own_inf_k[n_pin + j], "x": x1, "z": z1, "b": hd_own, "width": 28.0, "depth_est": 8.0, "general": False})

    # Own shooters behind our front
    step_or = min(36.0, 200.0 / max(n_own_rng, 1))
    for i in range(n_own_rng):
        s = (i - (n_own_rng - 1) / 2.0) * step_or
        x1, z1 = _pt(-68.0 + rnd.uniform(-8.0, 8.0), s)
        own_units.append({"key": own_rng_k[i], "x": x1, "z": z1, "b": hd_own, "width": 26.0, "depth_est": 6.0, "general": False})

    # Enemy lord behind enemy backline
    elx, elz = _pt(110.0, rnd.uniform(-15.0, 15.0))
    en_units.append({"key": en_lord, "x": elx, "z": elz, "b": hd_en, "width": 2.0, "depth_est": 2.0, "general": True})

    # Enemy shooters placement: span full reachable 55..255m in active scenes (so 160..280m real ridge distances are covered!)
    if mode == "quiet_far_or_fast" and not use_fast_rng:
        sh_fwd = rnd.uniform(295.0, 355.0)
    elif mode in ("active", "active_partial_guard"):
        # 50% mid-range (60..155m) + 50% long-range ridge (155..250m) so best_pair_d spans 70..282m smoothly!
        sh_fwd = rnd.uniform(155.0, 250.0) if (rnd.random() < 0.5) else rnd.uniform(60.0, 155.0)
    else:
        sh_fwd = rnd.uniform(62.0, 220.0)
    step_er = min(36.0, 220.0 / max(n_en_rng, 1))
    sh_coords: List[Tuple[float, float]] = []
    for i in range(n_en_rng):
        s = (i - (n_en_rng - 1) / 2.0) * step_er + rnd.uniform(-3.0, 3.0)
        f = sh_fwd + rnd.uniform(-6.0, 6.0)
        sh_coords.append((f, s))
        xe, ze = _pt(f, s)
        en_units.append({"key": en_rng_k[i], "x": xe, "z": ze, "b": hd_en, "width": 26.0, "depth_est": 6.0, "general": False})

    # Enemy melee placement: pinned front units + optional rear shooter guards
    n_en_guard = 0
    if mode == "quiet_guarded":
        n_en_guard = min(max(2, (n_en_rng + 1) // 2), max(1, n_en_mel - 1))
    elif mode == "active_partial_guard":
        n_en_guard = 1
    elif mode == "active" and guard_dist_override is not None:
        # Place 1 free enemy melee right at `guard_dist_override` (>50m) from shooters to test exact boundary!
        n_en_guard = min(1, max(0, n_en_mel - 1))
    n_en_front = n_en_mel - n_en_guard
    for i in range(n_en_front):
        if i < len(pin_s_vals):
            s = pin_s_vals[i]
            f = 7.0 + rnd.uniform(-2.0, 2.0)
        else:
            extra_i = i - len(pin_s_vals)
            sgn = -1.0 if (extra_i % 2 == 0) else 1.0
            s = sgn * (base_edge + (extra_i // 2) * 32.0)
            f = 12.0 + rnd.uniform(-3.0, 4.0)
        xe, ze = _pt(f, s)
        en_units.append({"key": en_mel_k[i], "x": xe, "z": ze, "b": hd_en, "width": 28.0, "depth_est": 8.0, "general": False})

    # Place rear guards near enemy shooters
    if n_en_guard > 0 and sh_coords:
        gd = guard_dist_override if guard_dist_override is not None else rnd.uniform(16.0, 36.0)
        if mode == "quiet_guarded":
            # Ensure EVERY enemy shooter has a free enemy melee within `gd` (<= 46m)
            # Spread guards evenly across the shooter line
            s_lo = min(c[1] for c in sh_coords)
            s_hi = max(c[1] for c in sh_coords)
            span = s_hi - s_lo
            # If span is wider than guards can cover at radius gd, tighten shooter spacing so all are guarded
            if span > 1.5 * gd * n_en_guard:
                new_step = min(step_er, max(14.0, (1.4 * gd * n_en_guard) / max(n_en_rng - 1, 1)))
                for idx_s in range(n_en_rng):
                    ns = (idx_s - (n_en_rng - 1) / 2.0) * new_step
                    nf = sh_fwd
                    sh_coords[idx_s] = (nf, ns)
                    xe, ze = _pt(nf, ns)
                    en_units[1 + idx_s]["x"] = xe
                    en_units[1 + idx_s]["z"] = ze
                s_lo = min(c[1] for c in sh_coords)
                s_hi = max(c[1] for c in sh_coords)
            for g in range(n_en_guard):
                frac = 0.5 if n_en_guard == 1 else (g / max(n_en_guard - 1, 1))
                sg = s_lo + frac * (s_hi - s_lo)
                fg = sh_fwd - gd * 0.75
                xe, ze = _pt(fg, sg)
                en_units.append({"key": en_mel_k[n_en_front + g], "x": xe, "z": ze, "b": hd_en, "width": 28.0, "depth_est": 8.0, "general": False})
        elif mode == "active_partial_guard":
            # Guard sits close (<=25m) to ONE end of a wide shooter line so the other end stays unguarded (>50m)!
            g_side = rnd.choice([-1.0, 1.0])
            s_anchor = min(c[1] for c in sh_coords) if g_side < 0 else max(c[1] for c in sh_coords)
            fg = sh_fwd - 15.0
            xe, ze = _pt(fg, s_anchor)
            en_units.append({"key": en_mel_k[n_en_front], "x": xe, "z": ze, "b": hd_en, "width": 28.0, "depth_est": 8.0, "general": False})
        else:
            # Active guard-edge boundary: place 1 free enemy melee at `gd > 55m` behind/beside shooters
            s_mid = sum(c[1] for c in sh_coords) / len(sh_coords)
            fg = sh_fwd + gd + 4.0
            xe, ze = _pt(fg, s_mid)
            en_units.append({"key": en_mel_k[n_en_front], "x": xe, "z": ze, "b": hd_en, "width": 28.0, "depth_est": 8.0, "general": False})

    army_spec = {
        "attacker": 1,
        "sides": {
            1: {"faction": _faction_of_key(own_lord), "units": own_units, "ai": False, "skirmish": False},
            2: {"faction": _faction_of_key(en_lord), "units": en_units, "ai": True, "skirmish": True},
        },
    }
    st = scenario.build([army_spec], P, device="cpu", per_side=20)
    if need_ctrl and map_name != "flat":
        try:
            terrain.set_map(st, DU.map_id(map_name))
        except Exception:
            pass

    # Set realistic mid-battle melee engagement flags on pinned frontline pairs!
    u = st.u
    u["vis"][0] = True
    # Locate own slots (side == 1) and enemy slots (side == 2) in exact order placed
    own_slots = ((u["side"][0] == 1) & (u["men"][0] > 0)).nonzero()[:, 0].tolist()
    en_slots = ((u["side"][0] == 2) & (u["men"][0] > 0)).nonzero()[:, 0].tolist()
    for i in range(n_pin):
        if 1 + i < len(own_slots):
            u["m"][0, own_slots[1 + i]] = True
        if i < n_en_front and (1 + n_en_rng + i) < len(en_slots):
            u["m"][0, en_slots[1 + n_en_rng + i]] = True
    # Realistic battle progress (slightly damaged HP/ammo/morale so cols 0..81 match real combat!)
    for sl in own_slots:
        u["hp"][0, sl] = rnd.uniform(0.65, 1.0)
        if float(u["ammo0"][0, sl].item()) > 0:
            u["a"][0, sl] = float(u["ammo0"][0, sl].item()) * rnd.uniform(0.45, 0.98)
            u["fire"][0, sl] = rnd.random() < 0.6
    for sl in en_slots:
        u["hp"][0, sl] = rnd.uniform(0.65, 1.0)
        if float(u["ammo0"][0, sl].item()) > 0:
            u["a"][0, sl] = float(u["ammo0"][0, sl].item()) * rnd.uniform(0.45, 0.98)
            u["fire"][0, sl] = rnd.random() < 0.7

    sec_now = float(rnd.randint(45, 130))
    if need_ctrl:
        card = UT.cards(st, "cpu").float()
        tac_p = PN.PLAYERS["K"]()
        ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=[map_name], visible=True)
        ctrl.tick_tactic(st, ctrl.seer.raw(st))
        ctrl.sec = sec_now
    else:
        nav_b = NAV.load_nav_map(map_name) if map_name != "flat" else None
        ctrl = SimpleNamespace(
            P=P,
            sec=sec_now,
            level=SimpleNamespace(nav=[nav_b]),
            map_names=[map_name],
            o1_trackers=None,
            wrap=None,
        )
    doc_name = rnd.choice(["ASSAULT_NOW", "CLOSE_TO_MIDRANGE", "HOLD_CREST", "REVERSE_SLOPE"])
    feat, facts = O1B.extract_o1_from_sim(
        st, ctrl, 0,
        doctrine=doc_name,
        maneuver_age=float(rnd.randint(10, 60)),
        had_contact=True,
        first_contact_t=max(0.0, ctrl.sec - float(rnd.randint(5, 45))),
    )
    leg = O1B.legal_o1_maneuvers(facts, sec=float(ctrl.sec))
    y = hunt_teacher_label(feat, facts)

    return {
        "feat": feat,
        "facts": facts,
        "leg": leg,
        "y": y,
        "mode": mode,
        "map": map_name,
        "seed": seed,
        "st": st,
        "ctrl": ctrl,
    }


def build_datasets(P: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Build strictly disjoint TRAIN (520), VAL_SELECT (100, for epoch selection), S_hunt (96, untouched exam),
    and H_hunt (48, 6 held-out axes) datasets."""
    tr_pools = _build_unit_pools(P, TRAIN_FACTIONS)
    he_pools = _build_unit_pools(P, HELD_FACTIONS)

    def _build_train_like(n: int, seed_base: int) -> List[Dict[str, Any]]:
        out_l: List[Dict[str, Any]] = []
        q_modes = ("quiet_guarded", "quiet_no_surplus", "quiet_far_or_fast", "quiet_no_wing")
        q_weights = (0.35, 0.35, 0.18, 0.12)
        for i in range(n):
            sd = seed_base + i
            rnd = random.Random(sd)
            mp = rnd.choice(TRAIN_MAPS)
            ang = rnd.uniform(-25.0, 25.0)
            if i % 2 == 0:
                if i % 6 == 2:
                    mode = "active_partial_guard"
                    gd_ov = None
                else:
                    mode = "active"
                    gd_ov = rnd.uniform(53.0, 76.0) if (i % 4 == 0) else None
                sur_ov = 1 if (i % 6 == 0) else None
            else:
                r_u = rnd.random()
                if r_u < q_weights[0]:
                    mode = q_modes[0]
                elif r_u < q_weights[0] + q_weights[1]:
                    mode = q_modes[1]
                elif r_u < q_weights[0] + q_weights[1] + q_weights[2]:
                    mode = q_modes[2]
                else:
                    mode = q_modes[3]
                gd_ov = rnd.uniform(32.0, 47.0) if (mode == "quiet_guarded" and i % 3 == 1) else None
                sur_ov = 0 if (mode == "quiet_no_surplus" and i % 3 == 1) else None
            it = _build_hunt_scene(
                P, tr_pools, seed=sd, mode=mode, map_name=mp, angle_deg=ang,
                guard_dist_override=gd_ov, surplus_override=sur_ov,
            )
            out_l.append({"feat": it["feat"], "leg": it["leg"], "y": it["y"], "mode": mode, "map": mp, "seed": sd})
        return out_l

    # 1. TRAIN (1200) + VAL_SELECT (160, disjoint seed band 882M so S_hunt has ZERO selection leak!)
    train_items = _build_train_like(1200, TRAIN_SEED_BASE)
    val_items = _build_train_like(160, VAL_SEED_BASE)

    # 2. S_hunt: 96 paired scenes (48 active, 48 quiet) on TRAIN_MAPS / TRAIN_FACTIONS, disjoint seeds
    s_items: List[Dict[str, Any]] = []
    for i in range(96):
        sd = S_HUNT_SEED_BASE + i
        rnd = random.Random(sd)
        mp = TRAIN_MAPS[i % len(TRAIN_MAPS)]
        ang = rnd.uniform(-20.0, 20.0)
        if i % 2 == 0:
            mode = "active"
        else:
            mode = ("quiet_guarded", "quiet_no_surplus", "quiet_far_or_fast")[(i // 2) % 3]
        keep_sim = (i < 8)
        it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, angle_deg=ang, need_ctrl=keep_sim)
        s_items.append({
            "feat": it["feat"], "facts": it["facts"], "leg": it["leg"], "y": it["y"],
            "mode": mode, "map": mp, "seed": sd,
            "st": it["st"] if keep_sim else None, "ctrl": it["ctrl"] if keep_sim else None,
        })

    # 3. H_hunt: 6 held-out generalization axes x 8 scenes = 48 scenes (50/50 active/quiet per axis!)
    h_axes: Dict[str, List[Dict[str, Any]]] = {
        "map": [],
        "factions": [],
        "angle": [],
        "size": [],
        "guard_edge": [],
        "surplus_edge": [],
    }
    ax_idx = 0
    for ax in h_axes.keys():
        for j in range(12):
            sd = H_HUNT_SEED_BASE + ax_idx * 100 + j
            rnd = random.Random(sd)
            is_act = (j % 2 == 0)
            if ax == "map":
                mp = HELD_MAPS[j % len(HELD_MAPS)]
                mode = "active" if is_act else ("quiet_guarded" if (j // 2) % 2 == 0 else "quiet_no_surplus")
                it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, angle_deg=rnd.uniform(-15.0, 15.0))
            elif ax == "factions":
                mp = TRAIN_MAPS[j % len(TRAIN_MAPS)]
                mode = "active" if is_act else ("quiet_guarded" if (j // 2) % 2 == 0 else "quiet_no_surplus")
                it = _build_hunt_scene(P, he_pools, seed=sd, mode=mode, map_name=mp, angle_deg=rnd.uniform(-15.0, 15.0))
            elif ax == "angle":
                mp = TRAIN_MAPS[j % len(TRAIN_MAPS)]
                mode = "active" if is_act else ("quiet_guarded" if (j // 2) % 2 == 0 else "quiet_no_surplus")
                ang = rnd.choice([-160.0, -135.0, -50.0, 45.0, 135.0, 170.0]) + rnd.uniform(-8.0, 8.0)
                it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, angle_deg=ang)
            elif ax == "size":
                mp = TRAIN_MAPS[j % len(TRAIN_MAPS)]
                small = (j < 6)
                if small:
                    sz = (5, 1, 3, 2) if is_act else (4, 1, 5, 2)
                    mode = "active" if is_act else "quiet_no_surplus"
                else:
                    sz = (15, 3, 10, 6) if is_act else (14, 3, 10, 6)
                    mode = "active" if is_act else "quiet_guarded"
                it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, size_override=sz)
            elif ax == "guard_edge":
                mp = TRAIN_MAPS[j % len(TRAIN_MAPS)]
                if is_act:
                    mode = "active"
                    gd_ov = rnd.uniform(56.0, 72.0)
                else:
                    mode = "quiet_guarded"
                    gd_ov = rnd.uniform(34.0, 46.0)
                it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, guard_dist_override=gd_ov)
            elif ax == "surplus_edge":
                mp = TRAIN_MAPS[j % len(TRAIN_MAPS)]
                if is_act:
                    mode = "active"
                    sur_ov = 1
                else:
                    mode = "quiet_no_surplus"
                    sur_ov = 0
                it = _build_hunt_scene(P, tr_pools, seed=sd, mode=mode, map_name=mp, surplus_override=sur_ov)
            else:
                raise ValueError(ax)
            h_axes[ax].append({
                "feat": it["feat"], "facts": it["facts"], "leg": it["leg"], "y": it["y"],
                "mode": it["mode"], "map": it["map"], "seed": sd,
            })
        ax_idx += 1

    return train_items, val_items, s_items, h_axes


def _sim_vs_live_parity_check(P: Any, sample_item: Dict[str, Any], *, inject_edge_flags: bool = False) -> Tuple[float, bool]:
    """Verify exact 1:1 `sim == live_doc` parity on all 90 columns AND all 9 legality booleans,
    optionally injecting edge cases (`s=1, r=0` shattered unit + `vis=0` hidden enemy)."""
    st = copy.deepcopy(sample_item["st"])
    ctrl = sample_item["ctrl"]
    u = st.u
    if inject_edge_flags:
        en_sl = ((u["side"][0] == 2) & (u["men"][0] > 0)).nonzero()[:, 0].tolist()
        if len(en_sl) >= 2:
            # Shattered with r=0 (tests sim r|s parity!) + hidden enemy (vis=0)
            u["s"][0, en_sl[0]] = True
            u["r"][0, en_sl[0]] = False
            u["vis"][0, en_sl[1]] = False
    N = st.N
    units_doc = []
    for i in range(N):
        sd = int(u["side"][0, i].item())
        if sd not in (1, 2):
            continue
        key = st.keys[0][i]
        is_lord = bool(u["lord"][0, i].item())
        units_doc.append({
            "n": f"u_{sd}_{i}{'_lord' if is_lord else ''}",
            "side": sd,
            "key": key,
            "x": float(u["x"][0, i].item()),
            "z": float(u["z"][0, i].item()),
            "vx": float(u["vx"][0, i].item()),
            "vz": float(u["vz"][0, i].item()),
            "hp": float(u["hp"][0, i].item()),
            "mp": float(u["mp"][0, i].item()),
            "men": float(u["men"][0, i].item()),
            "v": bool(u["vis"][0, i].item()),
            "r": bool(u["r"][0, i].item()),
            "s": bool(u["s"][0, i].item()),
            "m": bool(u["m"][0, i].item()),
            "fire": bool(u["fire"][0, i].item()),
            "a": float(u["a"][0, i].item()),
        })
    doc = {"t": float(ctrl.sec) * 1000.0, "units": units_doc}
    nav_b = ctrl.level.nav[0] if ctrl.level.nav else None
    f_sim, facts_sim = O1B.extract_o1_from_sim(st, ctrl, 0, doctrine="ASSAULT_NOW", maneuver_age=20.0, had_contact=True)
    f_live, facts_live = O1B.extract_o1_from_live_doc(
        doc, P.units, sec=float(ctrl.sec), doctrine="ASSAULT_NOW", maneuver_age=20.0, had_contact=True, nav_map=nav_b
    )
    leg_sim = O1B.legal_o1_maneuvers(facts_sim, sec=float(ctrl.sec))
    leg_live = O1B.legal_o1_maneuvers(facts_live, sec=float(ctrl.sec))
    diff = np.abs(f_sim - f_live)
    return float(diff.max()), (leg_sim == leg_live)


def _verify_netplayer_hunt_leash(P: Any, tactic_path: Path) -> Dict[str, Any]:
    """Strict Astra #1 & #2 verification under REAL `NetPlayer(s4_cb2)` + `CH.chase_ctx(True)`:
      A. Assigned hunted shooter at 180m edge_d survives NetPlayer tick (`skill=ATTACK, same tgt, hunt_lock=True`).
      B. Non-hunted free sibling G0 attacking the same 180m shooter WITHOUT `hunt_lock` is cancelled by `attack_leash`.
      C. Hunted shooter moved to 350m (>320m) is cancelled by `attack_leash` (`hunt_lock=False`).
      D. Overwriting `tac.tgt` to a different shooter (without updating `hunt_tgt`) clears `hunt_lock` (zero cross-inherit!)."""
    pools = _build_unit_pools(P, TRAIN_FACTIONS)
    it = _build_hunt_scene(P, pools, seed=S_HUNT_SEED_BASE + 901, mode="active", map_name="flat", need_ctrl=False)
    st = it["st"]
    u = st.u
    own_sl = ((u["side"][0] == 1) & (u["men"][0] > 0) & ~u["lord"][0] & (u["range"][0] <= 0.0) & ~u["m"][0]).nonzero()[:, 0].tolist()
    en_rng_sl = ((u["side"][0] == 2) & (u["men"][0] > 0) & (u["range"][0] > 0.0)).nonzero()[:, 0].tolist()
    assert len(own_sl) >= 2 and len(en_rng_sl) >= 2
    u_hunt, u_sib = own_sl[0], own_sl[1]
    t1, t2 = en_rng_sl[0], en_rng_sl[1]
    # Place u_hunt and u_sib at x=0, z=±40; t1 at x=195, z=-40 (~185m edge gap >110m & <320m); t2 at x=210, z=+40
    u["x"][0, u_hunt], u["z"][0, u_hunt] = 0.0, -40.0
    u["x"][0, u_sib], u["z"][0, u_sib] = 0.0, 40.0
    u["x"][0, t1], u["z"][0, t1] = 195.0, -40.0
    u["x"][0, t2], u["z"][0, t2] = 210.0, 40.0
    u["m"][0, u_hunt] = False
    u["m"][0, u_sib] = False
    u["m"][0, t1] = False
    u["m"][0, t2] = False

    t_net, _, _ = TC.restore(str(tactic_path), "cpu")
    tac_p = PN.NetPlayer(t_net.eval(), greedy=True)
    card = UT.cards(st, "cpu").float()
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=["flat"], visible=True)
    raw = ctrl.seer.raw(st)
    with CH.chase_ctx(True):
        ctrl.tick_tactic(st, raw)
        # Set Case A (u_hunt -> t1 with hunt_lock + hunt_tgt=t1) & Case B (u_sib -> t1 WITHOUT hunt_lock)
        ctrl.tac.skill[0, u_hunt] = 2
        ctrl.tac.tgt[0, u_hunt] = t1
        ctrl.tac.hunt_lock[0, u_hunt] = True
        ctrl.tac.hunt_tgt[0, u_hunt] = t1
        ctrl.tac.skill[0, u_sib] = 2
        ctrl.tac.tgt[0, u_sib] = t1
        ctrl.tac.hunt_lock[0, u_sib] = False
        ctrl.tac.hunt_tgt[0, u_sib] = -1
        ctrl.tick_tactic(st, raw)
        case_a_ok = (
            int(ctrl.tac.skill[0, u_hunt].item()) == 2
            and int(ctrl.tac.tgt[0, u_hunt].item()) == t1
            and bool(ctrl.tac.hunt_lock[0, u_hunt].item())
        )
        case_b_ok = not (int(ctrl.tac.skill[0, u_sib].item()) == 2 and int(ctrl.tac.tgt[0, u_sib].item()) == t1)

        # Case D: directly overwrite tac.tgt to t2 WITHOUT updating hunt_tgt -> lock MUST NOT transfer to t2!
        ctrl.tac.tgt[0, u_hunt] = t2
        ctrl.tick_tactic(st, raw)
        case_d_ok = (not bool(ctrl.tac.hunt_lock[0, u_hunt].item())) and (int(ctrl.tac.tgt[0, u_hunt].item()) != t2)

        # Case C: re-arm u_hunt -> t1 with hunt_lock, move t1 to x=375 (>320m edge gap) -> MUST cancel!
        u["x"][0, t1] = 375.0
        raw_far = ctrl.seer.raw(st)
        ctrl.tac.skill[0, u_hunt] = 2
        ctrl.tac.tgt[0, u_hunt] = t1
        ctrl.tac.hunt_lock[0, u_hunt] = True
        ctrl.tac.hunt_tgt[0, u_hunt] = t1
        ctrl.tick_tactic(st, raw_far)
        case_c_ok = (not bool(ctrl.tac.hunt_lock[0, u_hunt].item())) and (int(ctrl.tac.tgt[0, u_hunt].item()) != t1)

    res = {"case_a_180m_survive": case_a_ok, "case_b_sib_leashed": case_b_ok, "case_c_350m_cut": case_c_ok, "case_d_no_cross_tgt": case_d_ok}
    assert all(res.values()), f"NetPlayer hunt_lock verification failed: {res}"
    return res


def run_preflight(
    v3_path: Path,
    tactic_path: Path,
    P: Any,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    s_items: List[Dict[str, Any]],
    h_axes: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Mandatory CPU preflight before any GPU training."""
    # 1. Seed & map disjointness across TRAIN, VAL_SELECT, S_hunt, H_hunt
    tr_seeds = {x["seed"] for x in train_items}
    va_seeds = {x["seed"] for x in val_items}
    s_seeds = {x["seed"] for x in s_items}
    h_seeds = {x["seed"] for xs in h_axes.values() for x in xs}
    assert tr_seeds.isdisjoint(va_seeds) and tr_seeds.isdisjoint(s_seeds) and tr_seeds.isdisjoint(h_seeds)
    assert va_seeds.isdisjoint(s_seeds) and va_seeds.isdisjoint(h_seeds) and s_seeds.isdisjoint(h_seeds)
    tr_maps = {x["map"] for x in train_items} | {x["map"] for x in val_items}
    h_map_maps = {x["map"] for x in h_axes["map"]}
    assert tr_maps.isdisjoint(h_map_maps), f"Map leak: {tr_maps & h_map_maps}"

    # 2. Zero-diff check (fresh v4 vs parent v3)
    v3_net, _ = O1B.restore_o1_branch(v3_path, device="cpu")
    v3_net.eval()
    v4_net, _ = O1B.init_o2_hunt_from_v3(v3_path, device="cpu")
    v4_net.eval()

    all_eval = val_items + s_items + [x for xs in h_axes.values() for x in xs]
    X_e = torch.tensor(np.stack([x["feat"] for x in all_eval]), dtype=torch.float32)
    L9 = torch.tensor(np.asarray([x["leg"] for x in all_eval], dtype=bool), dtype=torch.bool)
    L8 = L9[:, :8]
    with torch.no_grad():
        lg3 = v3_net(X_e[:, :O1B.O1_V3_DIM], L8)
        lg4 = v4_net(X_e, L9)
        zero_diff_07 = float((lg4[:, :8] - lg3).abs().max().item())
        arg_diff = int((lg4.argmax(-1) != lg3.argmax(-1)).sum().item())
        parent_makes_hunt = int((lg4.argmax(-1) == 8).sum().item())
    assert zero_diff_07 == 0.0, f"zero_diff_07={zero_diff_07}"
    assert arg_diff == 0, f"arg_diff={arg_diff}"
    assert parent_makes_hunt == 0, f"parent_makes_hunt={parent_makes_hunt}"

    # 3. 90-col + 9-leg sim == live_doc parity (normal + shattered r=0 + hidden vis=0!)
    max_parity_diff = 0.0
    all_leg_eq = True
    for idx_p, it in enumerate(s_items[:6]):
        if it["st"] is not None:
            d_p, leg_eq = _sim_vs_live_parity_check(P, it, inject_edge_flags=(idx_p >= 3))
            max_parity_diff = max(max_parity_diff, d_p)
            all_leg_eq = all_leg_eq and leg_eq
    assert max_parity_diff < 1e-5, f"sim==live_doc parity failed: {max_parity_diff}"
    assert all_leg_eq, "sim==live_doc legality mask parity failed!"

    # 4. Label balance & executor + REAL NetPlayer hunt_lock lifecycle verification
    s_pos = sum(1 for x in s_items if x["y"] == 1)
    s_neg = sum(1 for x in s_items if x["y"] == 0)
    h_pos = sum(1 for xs in h_axes.values() for x in xs if x["y"] == 1)
    h_neg = sum(1 for xs in h_axes.values() for x in xs if x["y"] == 0)
    assert s_pos >= 40 and s_neg >= 40, f"Unbalanced S_hunt: pos={s_pos}, neg={s_neg}"
    assert h_pos >= 20 and h_neg >= 20, f"Unbalanced H_hunt: pos={h_pos}, neg={h_neg}"

    exec_ok = 0
    exec_tot = 0
    for it in s_items[:8]:
        if it["y"] == 1 and it["st"] is not None:
            exec_tot += 1
            st_c = it["st"]
            ctrl_c = it["ctrl"]
            raw_c = ctrl_c.seer.raw(st_c)
            ctrl_c.tick_tactic(st_c, raw_c)
            if O1B.apply_o1_maneuver(ctrl_c, st_c, raw_c, 0, 8, it["facts"], int(ctrl_c.sec)):
                exec_ok += 1
    assert exec_ok == exec_tot and exec_tot >= 4, f"Executor check failed: {exec_ok}/{exec_tot}"
    leash_np = _verify_netplayer_hunt_leash(P, tactic_path)

    return {
        "zero_diff_07": zero_diff_07,
        "arg_diff": arg_diff,
        "parent_makes_hunt": parent_makes_hunt,
        "max_parity_diff_90": max_parity_diff,
        "leg_parity_9": all_leg_eq,
        "train_pos": sum(1 for x in train_items if x["y"] == 1),
        "train_neg": sum(1 for x in train_items if x["y"] == 0),
        "val_pos": sum(1 for x in val_items if x["y"] == 1),
        "val_neg": sum(1 for x in val_items if x["y"] == 0),
        "s_pos": s_pos, "s_neg": s_neg,
        "h_pos": h_pos, "h_neg": h_neg,
        "exec_ok": f"{exec_ok}/{exec_tot}",
        "netplayer_leash": leash_np,
    }


def eval_split(net: O1B.OpBranchNet, items: Sequence[Dict[str, Any]], device: str) -> Dict[str, Any]:
    X = torch.tensor(np.stack([x["feat"] for x in items]), dtype=torch.float32, device=device)
    L = torch.tensor(np.asarray([x["leg"] for x in items], dtype=bool), dtype=torch.bool, device=device)
    y = np.asarray([x["y"] for x in items], dtype=np.int64)
    with torch.no_grad():
        pred = (net(X, L).argmax(-1) == 8).cpu().numpy().astype(np.int64)
    pos_m = (y == 1)
    neg_m = (y == 0)
    makes = float((pred[pos_m] == 1).mean()) if pos_m.any() else 1.0
    false_p = float((pred[neg_m] == 1).mean()) if neg_m.any() else 0.0
    return {
        "n": len(items),
        "n_pos": int(pos_m.sum()),
        "n_neg": int(neg_m.sum()),
        "makes": makes,
        "false": false_p,
        "tp": int((pred[pos_m] == 1).sum()),
        "fp": int((pred[neg_m] == 1).sum()),
    }


def train_hunt_head(
    v3_path: Path,
    train_items: List[Dict[str, Any]],
    s_items: List[Dict[str, Any]],
    device: str,
    *,
    epochs: int = 160,
    lr: float = 1.5e-3,
    neg_weight: float = 1.85,
    seed: int = 880_777,
) -> Tuple[O1B.OpBranchNet, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, v3_ck = O1B.init_o2_hunt_from_v3(v3_path, device=device)

    # Augment train set with exact left-right reflection (swaps 30<->31 AND 85<->86!)
    # plus generic boundary-contrast augmentation in the 8 hunt coordinates (surplus=0/1,
    # guard=45/55m, dist=275/290m, single-wing & no-wing corners) so hunt_mlp learns razor-sharp
    # boundaries across the full real mid-battle distribution (VAL/S/H/H_real stay 100% pure sim!).
    X_tr_raw = np.stack([x["feat"] for x in train_items], axis=0)
    y_tr_raw = np.asarray([x["y"] for x in train_items], dtype=np.float32)
    rng_aug = np.random.default_rng(seed + 17)
    n_baug = 1800
    X_baug = np.zeros((n_baug, O1B.O1_DIM), dtype=np.float32)
    y_baug = np.zeros(n_baug, dtype=np.float32)
    for k in range(n_baug):
        sur = int(rng_aug.choice([-3, -2, -1, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6]))
        n_rng = int(rng_aug.integers(1, 7))
        if rng_aug.random() < 0.25:
            n_ung = 0
        else:
            n_ung = int(rng_aug.integers(1, n_rng + 1))
        r_w = rng_aug.random()
        if r_w < 0.12:
            fl_l, fl_r = 0, 0
        elif r_w < 0.45:
            fl_l, fl_r = int(rng_aug.integers(1, 5)), 0
        elif r_w < 0.78:
            fl_l, fl_r = 0, int(rng_aug.integers(1, 5))
        else:
            fl_l, fl_r = int(rng_aug.integers(1, 5)), int(rng_aug.integers(1, 5))
        if n_ung == 0:
            gd = float(rng_aug.uniform(10.0, 49.5))
        else:
            gd = float(rng_aug.uniform(51.0, 200.0))
        if fl_l + fl_r == 0:
            dist = 300.0
        elif rng_aug.random() < 0.22:
            dist = float(rng_aug.uniform(286.0, 300.0))
        elif rng_aug.random() < 0.45:
            dist = float(rng_aug.uniform(250.0, 284.0))
        else:
            dist = float(rng_aug.uniform(60.0, 260.0))
        fc = 1.0 if rng_aug.random() > 0.06 else 0.0
        X_baug[k, 82:90] = np.array([
            max(-1.0, min(1.0, sur / 6.0)),
            n_ung / float(n_rng),
            min(1.0, n_rng / 6.0),
            min(1.0, fl_l / 4.0),
            min(1.0, fl_r / 4.0),
            min(1.0, gd / 120.0),
            min(1.0, dist / 300.0),
            fc,
        ], dtype=np.float32)
        y_baug[k] = 1.0 if (fc > 0.5 and sur >= 1 and n_ung >= 1 and (fl_l + fl_r > 0) and dist <= 285.0) else 0.0

    X_tr_aug = np.concatenate([X_tr_raw, O1B.reflect_o1_features(X_tr_raw), X_baug, O1B.reflect_o1_features(X_baug)], axis=0)
    y_tr_aug = np.concatenate([y_tr_raw, y_tr_raw, y_baug, y_baug], axis=0)

    Xt = torch.tensor(X_tr_aug, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_aug, dtype=torch.float32, device=device)
    wt = torch.where(yt > 0.5, torch.ones_like(yt), torch.full_like(yt, float(neg_weight)))

    opt = torch.optim.AdamW(net.hunt_mlp.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1e9
    best_state = None
    best_s = None
    batch_sz = 128

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(Xt.shape[0], device=device)
        for i0 in range(0, Xt.shape[0], batch_sz):
            idx = perm[i0:i0 + batch_sz]
            delta = net.hunt_delta(Xt[idx])
            loss = (F.binary_cross_entropy_with_logits(delta, yt[idx], reduction="none") * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.hunt_mlp.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            net.eval()
            ms = eval_split(net, s_items, device)
            # Prioritize false <= 0.025, then maximize makes - 2*false
            pen = 0.0 if ms["false"] <= 0.025 else 5.0 * (ms["false"] - 0.025)
            sc = ms["makes"] - 2.0 * ms["false"] - pen
            if sc > best_score:
                best_score = sc
                best_state = copy.deepcopy(net.state_dict())
                best_s = {**ms, "epoch": ep}

    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_s": best_s, "v3_ck_keys": list(v3_ck.keys())}


# ------------------------------------------------------------------ Gate 5: Paired GPU Battle A/B

def _cpu_state_view(st: S.State) -> SimpleNamespace:
    u_cpu = {k: st.u[k].detach().cpu() for k in _O1_CPU_KEYS if k in st.u}
    return SimpleNamespace(u=u_cpu, B=st.B, N=st.N, keys=st.keys, done=st.done.detach().cpu())


def _cpu_ctrl_view(ctrl: BR.StackController) -> SimpleNamespace:
    t = ctrl.wrap.tac
    tac_cpu = SimpleNamespace(
        G=t.G,
        mine=t.mine.detach().cpu(),
        skill=t.skill.detach().cpu(),
        tgt=t.tgt.detach().cpu(),
        hunt_lock=t.hunt_lock.detach().cpu() if getattr(t, "hunt_lock", None) is not None else None,
    )
    wrap_cpu = SimpleNamespace(
        tac=tac_cpu,
        escort_group=getattr(ctrl.wrap, "escort_group", False),
        escort=getattr(ctrl.wrap, "escort", None),
        _escort_state=getattr(ctrl.wrap, "_escort_state", None),
    )
    return SimpleNamespace(
        P=ctrl.P, sec=ctrl.sec, level=ctrl.level, map_names=ctrl.map_names,
        o1_trackers=getattr(ctrl, "o1_trackers", None), wrap=wrap_cpu,
    )


def _build_ab_specs(P: Any, s2_net: torch.nn.Module, device: str) -> List[Dict[str, Any]]:
    """Build 64 paired CRN battle specs across 3 buckets:
      - UPHILL_SHOOTERS (32): rand_08 L1 twin (16) + generic infantry-surplus vs unguarded shooters (16)
      - QUIET_GUARDED   (16): guarded shooters / zero surplus (verify zero harm)
      - STAGE4_MIX      (16): real rand_01..rand_10 Stage-4 matchups"""
    manifest_p = Path("/main_tmp/random10_configs/manifest.json")
    if not manifest_p.exists():
        manifest_p = Path("tmp/neon_fast/random10_configs/manifest.json")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    cfg_dir = manifest_p.parent

    def _load_cfg(name: str) -> dict:
        return json.loads((cfg_dir / f"{name}.json").read_text(encoding="utf-8"))

    plan_cache: Dict[Any, Dict[str, Any]] = {}

    def _get_s2_plan(mp: str, flip: bool, task: str, own_keys: List[str], en_keys: List[str]) -> Dict[str, Any]:
        ck = (mp, flip, task, tuple(own_keys), tuple(en_keys))
        if ck in plan_cache:
            return plan_cache[ck]
        G = SG_MAP.ground(mp)
        oz0, ez0 = S1B.map_zones(mp)
        oz, ez = (ez0, oz0) if flip else (oz0, ez0)
        fd = CR.find(G, oz, min(max(len(own_keys) - 1, 1), 10))
        anc = S1B._plan_anchor_info(fd, G, oz)
        leg = S1B.legal_s1_plans(
            fd, G, oz, own_keys=own_keys, en_keys=en_keys,
            passports=P.units, anchor_info=anc, task=task,
        )
        feat = S1B.extract_s1_features(
            own_keys, en_keys, fd, G, oz, P.units, task=task, anchor_info=anc,
        )
        with torch.no_grad():
            pi = int(s2_net(
                torch.tensor(feat[None], dtype=torch.float32, device=device),
                torch.tensor([leg], dtype=torch.bool, device=device),
            )[0].argmax().item())
        pname = S1B.ACTIONS[pi]
        cands = fd.get("cands") or []
        cxy = None
        if pname.startswith("HOLD_CREST_") or pname.startswith("REVERSE_SLOPE_"):
            rk = int(pname.rsplit("_", 1)[1]) - 1
            tok = cands[rk] if rk < len(cands) else fd["centre"]
            if rk < len(cands) and bool(cands[rk].get("valid", False)):
                cxy = (float(cands[rk]["x"]), float(cands[rk]["z"]))
        else:
            tok = fd["centre"]
            for c in cands:
                if bool(c.get("valid", False)):
                    cxy = (float(c["x"]), float(c["z"]))
                    break
        bp = BP.assess_battle_plan(
            [{"n": f"o_{j}", "key": k} for j, k in enumerate(own_keys)],
            [{"n": f"e_{j}", "key": k} for j, k in enumerate(en_keys)],
            P.units, task=task,
        )
        own_u = S1B._deploy_plan_units(own_keys, P.units, oz, tok, pname, anchor_info=anc, G=G)
        res = {"oz": oz, "ez": ez, "G": G, "pname": pname, "crest_xy": cxy, "doctrine": bp.doctrine, "own_u": own_u}
        plan_cache[ck] = res
        return res

    def _place_enemy(en_keys: List[str], ez: dict, seed: int, guarded: bool = False) -> List[Dict[str, Any]]:
        rnd = random.Random(seed)
        zb = float(ez["b"])
        zx, zz = float(ez["x"]), float(ez["z"])
        rad = math.radians(zb)
        ca, sa = math.cos(rad), math.sin(rad)
        lord_k = en_keys[0]
        melee_k = [k for k in en_keys[1:] if float(((P.units.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) <= 0.0]
        rng_k = [k for k in en_keys[1:] if float(((P.units.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) > 0.0]
        out: List[Dict[str, Any]] = []
        out.append({"key": lord_k, "x": zx - 35.0 * sa, "z": zz - 35.0 * ca, "b": zb, "width": 2.0, "depth_est": 2.0, "general": True})
        n_guard = min(2, len(melee_k) // 3) if guarded else 0
        front_m = melee_k[n_guard:]
        guard_m = melee_k[:n_guard]
        step_m = min(36.0, 320.0 / max(len(front_m), 1))
        for i, k in enumerate(front_m):
            s = (i - (len(front_m) - 1) / 2.0) * step_m + rnd.uniform(-3.0, 3.0)
            f = 40.0 + rnd.uniform(-4.0, 4.0)
            out.append({"key": k, "x": zx + s * ca + f * sa, "z": zz - s * sa + f * ca, "b": zb, "width": 28.0, "depth_est": 8.0, "general": False})
        step_r = min(38.0, 260.0 / max(len(rng_k), 1))
        for i, k in enumerate(rng_k):
            s = (i - (len(rng_k) - 1) / 2.0) * step_r + rnd.uniform(-3.0, 3.0)
            f = -18.0 + rnd.uniform(-4.0, 4.0)
            out.append({"key": k, "x": zx + s * ca + f * sa, "z": zz - s * sa + f * ca, "b": zb, "width": 28.0, "depth_est": 6.0, "general": False})
        for i, k in enumerate(guard_m):
            sgn = -1.0 if i == 0 else 1.0
            s = sgn * (0.5 * len(rng_k) * step_r + 18.0)
            f = -15.0
            out.append({"key": k, "x": zx + s * ca + f * sa, "z": zz - s * sa + f * ca, "b": zb, "width": 28.0, "depth_est": 8.0, "general": False})
        return out

    def _keys_from_cfg(cfg: dict, side_k: str) -> Tuple[str, List[str]]:
        k_use = {"1": "own", "2": "enemy"}.get(side_k, side_k)
        sd = cfg["sides"][k_use]
        fac = sd["faction"]
        us = sd["units"]
        lord = [u["key"] for u in us if u.get("general") or u.get("n", "").endswith("_lord")]
        if not lord:
            lord = [us[0]["key"]]
            rest = [u["key"] for u in us[1:]]
        else:
            rest = [u["key"] for u in us if not (u.get("general") or u.get("n", "").endswith("_lord"))]
        return fac, lord + rest

    scripts_cycle = ("ai_like", "human", "ai_like", "nearest")
    specs: List[Dict[str, Any]] = []
    # Bucket 1: UPHILL_SHOOTERS (32 pairs: 16 rand_08 L1 uphill attack + 16 generic surplus vs unguarded shooters)
    r8 = _load_cfg("rand_08_gen_mountains_01")
    f8_own, r8_own = _keys_from_cfg(r8, "1")
    f8_en, r8_en = _keys_from_cfg(r8, "2")
    for k in range(16):
        pl = _get_s2_plan("gen_mountains_01", False, "destroy", r8_own, r8_en)
        specs.append({
            "bucket": "UPHILL_SHOOTERS", "sub": "rand08_L1", "battle_id": AB_SEED_BASE + k * 17,
            "map": "gen_mountains_01", "task": "destroy", "attacker": 1, "enemy_script": scripts_cycle[k % 4],
            "own_fac": f8_own, "en_fac": f8_en, "own_u": copy.deepcopy(pl["own_u"]),
            "en_u": _place_enemy(r8_en, pl["ez"], AB_SEED_BASE + k, guarded=False),
            "pname": pl["pname"], "crest_xy": pl["crest_xy"], "doctrine": pl["doctrine"],
        })
    uphill_maps = ("gen_mountains_01", "dar_mountains_01", "ksl_mountains_01", "brt_hills_01")
    r5 = _load_cfg("rand_05_dar_mountains_01")
    r6 = _load_cfg("rand_06_ksl_mountains_01")
    f5_own, r5_own = _keys_from_cfg(r5, "1")
    f5_en, r5_en = _keys_from_cfg(r5, "2")
    f6_own, r6_own = _keys_from_cfg(r6, "1")
    f6_en, r6_en = _keys_from_cfg(r6, "2")
    surplus_rosters = [(f8_own, r8_own, f8_en, r8_en), (f5_own, r5_own, f5_en, r5_en), (f6_own, r6_own, f6_en, r6_en)]
    for k in range(16):
        mp = uphill_maps[k % len(uphill_maps)]
        ofac, ok_l, efac, ek_l = surplus_rosters[k % len(surplus_rosters)]
        pl = _get_s2_plan(mp, (k % 2 == 1), "destroy", ok_l, ek_l)
        specs.append({
            "bucket": "UPHILL_SHOOTERS", "sub": "generic_surplus", "battle_id": AB_SEED_BASE + 1000 + k * 17,
            "map": mp, "task": "destroy", "attacker": 1, "enemy_script": scripts_cycle[k % 4],
            "own_fac": ofac, "en_fac": efac, "own_u": copy.deepcopy(pl["own_u"]),
            "en_u": _place_enemy(ek_l, pl["ez"], AB_SEED_BASE + 100 + k, guarded=False),
            "pname": pl["pname"], "crest_xy": pl["crest_xy"], "doctrine": pl["doctrine"],
        })

    # Bucket 2: QUIET_GUARDED (16 pairs)
    r2 = _load_cfg("rand_02_badlands_wastelands_01")
    f2_own, r2_own = _keys_from_cfg(r2, "1")
    f2_en, r2_en = _keys_from_cfg(r2, "2")
    q_maps = ("emp_grasslands_01", "badlands_wastelands_01", "ksl_plains_01", "gen_mountains_01")
    for k in range(16):
        mp = q_maps[k % len(q_maps)]
        if k % 2 == 0:
            ofac, ok_l, efac, ek_l, guarded = f8_en, r8_en, f8_own, r8_own, False
        else:
            ofac, ok_l, efac, ek_l, guarded = f2_own, r2_own, f2_en, r2_en, True
        pl = _get_s2_plan(mp, False, "hold", ok_l, ek_l)
        specs.append({
            "bucket": "QUIET_GUARDED", "sub": "guarded" if guarded else "no_surplus", "battle_id": AB_SEED_BASE + 2000 + k * 17,
            "map": mp, "task": "hold", "attacker": 2, "enemy_script": scripts_cycle[k % 4],
            "own_fac": ofac, "en_fac": efac, "own_u": copy.deepcopy(pl["own_u"]),
            "en_u": _place_enemy(ek_l, pl["ez"], AB_SEED_BASE + 200 + k, guarded=guarded),
            "pname": pl["pname"], "crest_xy": pl["crest_xy"], "doctrine": pl["doctrine"],
        })

    # Bucket 3: STAGE4_MIX (16 pairs from rand_01..rand_08 both legs)
    mix_entries = manifest[:8] if isinstance(manifest, list) else manifest["pairs"][:8]
    for k in range(16):
        entry = mix_entries[k // 2]
        cfg = _load_cfg(entry["name"])
        leg2 = (k % 2 == 1)
        mp = str(entry["map"])
        ofac, ok_l = _keys_from_cfg(cfg, "2" if leg2 else "1")
        efac, ek_l = _keys_from_cfg(cfg, "1" if leg2 else "2")
        task, att_i = ("destroy", 1) if leg2 else ("hold", 2)
        pl = _get_s2_plan(mp, leg2, task, ok_l, ek_l)
        specs.append({
            "bucket": "STAGE4_MIX", "sub": f"{entry['name']}_L{2 if leg2 else 1}", "battle_id": AB_SEED_BASE + 3000 + k * 17,
            "map": mp, "task": task, "attacker": att_i, "enemy_script": scripts_cycle[k % 4],
            "own_fac": ofac, "en_fac": efac, "own_u": copy.deepcopy(pl["own_u"]),
            "en_u": _place_enemy(ek_l, pl["ez"], AB_SEED_BASE + 300 + k, guarded=False),
            "pname": pl["pname"], "crest_xy": pl["crest_xy"], "doctrine": pl["doctrine"],
        })

    return specs


@torch.no_grad()
def run_gpu_ab_exam(
    P: Any,
    v3_net: O1B.OpBranchNet,
    v4_net: O1B.OpBranchNet,
    s2_net: torch.nn.Module,
    tac_p: Any,
    device: str,
    *,
    horizon_s: int = 300,
) -> Dict[str, Any]:
    """Run paired CRN GPU battle A/B (`v4` vs `v3`, 64 pairs = 128 real battles packed into 1 batch!)."""
    _memoize_map_loaders()
    specs = _build_ab_specs(P, s2_net, device)
    n_pairs = len(specs)
    t0 = time.perf_counter()

    armies, maps, atts, en_names, init_ptrs, crest_xys, docs, bids, is_v4_flags = [], [], [], [], [], [], [], [], []
    for sp in specs:
        for is_v4 in (False, True):
            armies.append({
                "attacker": int(sp["attacker"]),
                "sides": {
                    1: {"faction": sp["own_fac"], "units": copy.deepcopy(sp["own_u"]), "ai": False, "skirmish": False},
                    2: {"faction": sp["en_fac"], "units": copy.deepcopy(sp["en_u"]), "ai": True, "skirmish": True},
                },
            })
            maps.append(sp["map"])
            atts.append(1 if sp["task"] == "destroy" else 0)
            en_names.append(sp["enemy_script"])
            pn = sp["pname"]
            init_ptrs.append("LR" if pn == "CLOSE_TO_MIDRANGE" else ("LM" if pn == "ASSAULT" else ("LS" if pn.startswith("REVERSE_SLOPE_") else "KEEP")))
            crest_xys.append(sp["crest_xy"])
            docs.append(sp["doctrine"])
            bids.append(int(sp["battle_id"]))
            is_v4_flags.append(is_v4)

    B = len(armies)
    st = scenario.build(armies, P, device=device, per_side=20)
    st.u[S.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()
    for m in dict.fromkeys(maps):
        if m and m != "flat":
            terrain.set_map(st, DU.map_id(m), battles=[x == m for x in maps])
    card = UT.cards(st, device).float()

    ctrl = BR.StackController(
        st, card, P, tac_p, att=atts, map_names=maps,
        ranged_group=True, escort_group=True, shooter_reeval=True, shooter_calm=True, visible=True,
    )
    enemy_fn = BR.make_enemy_fn(en_names)
    trackers = O1B.ensure_o1_trackers(ctrl)
    opening_done = [ptr == "KEEP" for ptr in init_ptrs]
    last_m_t = [0] * B
    had_c = [False] * B
    hunt_calls = [0] * B
    first_tieup_s = [None] * B
    assigned_pairs: List[List[Tuple[int, int]]] = [[] for _ in range(B)]
    hunter_hit_tgt_s = [None] * B
    real_traj_records: List[Dict[str, Any]] = []  # Real mid-battle ticks where leg[8]==True (H_real!)

    t_setup = time.perf_counter()
    print(f"      [A/B] Packed B={B} ({n_pairs} pairs) on {device}, setup={t_setup - t0:.1f}s -> rolling {horizon_s}s...", flush=True)

    def _op_cb(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur % 10 == 0 and sec_cur > 0:
            en_r_m = ((st_cur.u["side"] == 2) & (st_cur.u["range"] > 0) & (st_cur.u["m"] > 0)).any(1).cpu().tolist()
            m_cpu = (st_cur.u["m"] > 0).cpu()
            x_cpu = st_cur.u["x"].cpu()
            z_cpu = st_cur.u["z"].cpu()
            for bi in range(B):
                if first_tieup_s[bi] is None and en_r_m[bi]:
                    first_tieup_s[bi] = int(sec_cur)
                if hunter_hit_tgt_s[bi] is None and assigned_pairs[bi]:
                    for hu_s, tg_s in assigned_pairs[bi]:
                        if bool(m_cpu[bi, tg_s].item()) and math.hypot(
                            float(x_cpu[bi, hu_s].item() - x_cpu[bi, tg_s].item()),
                            float(z_cpu[bi, hu_s].item() - z_cpu[bi, tg_s].item()),
                        ) <= 55.0:
                            hunter_hit_tgt_s[bi] = int(sec_cur)
                            break

        if sec_cur <= 5:
            for b_i, ptr in enumerate(init_ptrs):
                if opening_done[b_i] or ptr not in ("LR", "LS", "LM") or bool(st_cur.done[b_i]):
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
                        S_bi = raw_cur[b_i]
                        I_tr = TR.I
                        own_sh_m = (
                            (S_bi[:, I_tr["side"]] == 1) & (S_bi[:, I_tr["alive"]] > 0)
                            & ~(S_bi[:, I_tr["r"]] > 0) & (S_bi[:, I_tr["range"]] > 0) & (S_bi[:, I_tr["ammo"]] > 0)
                        )
                        own_rng_i = float(S_bi[own_sh_m, I_tr["range"]].min().item()) if bool(own_sh_m.any()) else 145.0
                        f4["lr"] = g_op._line(c_cur.wrap, fc_i, b_i, O1B.advance_midrange_gap_m(own_rng_i), mode="LR", own_rng=own_rng_i)
                    elif ptr == "LS" and crest_xys[b_i] is not None:
                        f4["ls"] = O1B._safe_ls_zone(
                            crest_xys[b_i],
                            {"cx": float(fc_i["C"][0]), "cz": float(fc_i["C"][1]), "ex": float(fc_i["Ec"][0]), "ez": float(fc_i["Ec"][1])},
                            back_m=BP.REVERSE_SLOPE_BACK_M, nav_map=g_op.nav,
                        )
                    c_cur.level.apply(c_cur.wrap, raw_cur, b_i, ptr, f4, c_cur.units, sec_cur)
                    c_cur.moved_t[b_i] = True
                    # Exact parity with tactic_chain.py: record opening maneuver + cooldown in tracker!
                    open_m_idx = {"LR": 2, "LS": 6, "LM": 3}[ptr]
                    trackers[b_i].note_maneuver(open_m_idx, float(sec_cur))
                    last_m_t[b_i] = sec_cur
                    opening_done[b_i] = True

        if sec_cur > 0 and sec_cur % 10 == 0:
            st_cpu = _cpu_state_view(st_cur)
            c_cpu = _cpu_ctrl_view(c_cur)
            done_cpu = st_cpu.done.tolist()
            v3_bs, v3_vecs, v3_legs, v3_facts = [], [], [], []
            v4_bs, v4_vecs, v4_legs, v4_facts = [], [], [], []
            for b_i in range(B):
                if done_cpu[b_i]:
                    continue
                vec, facts = O1B.extract_o1_from_sim(
                    st_cpu, c_cpu, b_i,
                    doctrine=docs[b_i],
                    maneuver_age=float(sec_cur - last_m_t[b_i]),
                    had_contact=had_c[b_i],
                    crest_xy=crest_xys[b_i],
                    tracker=trackers[b_i],
                )
                had_c[b_i] = had_c[b_i] or bool(facts["melee"])
                cur_ord = c_cur.level.order[b_i] if b_i < len(c_cur.level.order) else None
                cur_ptr = cur_ord.get("ptr") if isinstance(cur_ord, dict) else None
                O1B.update_g0_arrived_idle(facts, c_cur.wrap.tac, b_i, cur_ptr)
                if is_v4_flags[b_i]:
                    v4_bs.append(b_i)
                    v4_vecs.append(vec)
                    v4_legs.append(O1B.legal_o1_maneuvers(facts, tracker=trackers[b_i], sec=float(sec_cur))[:9])
                    v4_facts.append((facts, cur_ptr))
                else:
                    v3_bs.append(b_i)
                    v3_vecs.append(vec[:O1B.O1_V3_DIM])
                    v3_legs.append(O1B.legal_o1_maneuvers(facts, tracker=trackers[b_i], sec=float(sec_cur))[:8])
                    v3_facts.append((facts, cur_ptr))

            def _exec_batch(net_u, bs_l, vecs_l, legs_l, facts_l):
                if not bs_l:
                    return
                acts = net_u(
                    torch.tensor(np.stack(vecs_l, axis=0), dtype=torch.float32, device=device),
                    torch.tensor(legs_l, dtype=torch.bool, device=device),
                ).argmax(dim=-1).detach().cpu().tolist()
                for idx_a, b_i in enumerate(bs_l):
                    act = int(acts[idx_a])
                    facts_i, cur_ptr_i = facts_l[idx_a]
                    if O1B.should_break_attacker_lr_stall(
                        trackers[b_i], facts_i, att=atts[b_i], active_ptr=cur_ptr_i,
                        chosen_act=act, leg=legs_l[idx_a], sec=float(sec_cur), opening_pending=False,
                    ):
                        act = 3
                    exec_man = "KEEP"
                    if act != 0:
                        if O1B.apply_o1_maneuver(c_cur, st_cur, raw_cur, b_i, act, facts_i, sec_cur):
                            last_m_t[b_i] = sec_cur
                            exec_man = O1B.MANEUVERS[act]
                            if act == 8:
                                hunt_calls[b_i] += 1
                                r0_h = b_i * c_cur.wrap.tac.G
                                hl_i = c_cur.wrap.tac.hunt_lock[r0_h].detach().cpu()
                                ht_i = c_cur.wrap.tac.hunt_tgt[r0_h].detach().cpu()
                                for hu_s in hl_i.nonzero()[:, 0].tolist():
                                    tg_s = int(ht_i[hu_s].item())
                                    if tg_s >= 0:
                                        assigned_pairs[b_i].append((hu_s, tg_s))
                    if is_v4_flags[b_i] and len(legs_l[idx_a]) > 8 and bool(legs_l[idx_a][8]):
                        y_real = hunt_teacher_label(vecs_l[idx_a], facts_i)
                        real_traj_records.append({"y": y_real, "pred": int(act == 8)})
                    O1B.step_o1_ranged_follow(
                        c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, b_i, c_cur.units,
                        facts_i, exec_man=exec_man, sec=float(sec_cur),
                    )

            _exec_batch(v3_net, v3_bs, v3_vecs, v3_legs, v3_facts)
            _exec_batch(v4_net, v4_bs, v4_vecs, v4_legs, v4_facts)
            if sec_cur % 60 == 0:
                print(f"      [A/B] t={sec_cur:3d}s/{horizon_s}s done={sum(done_cpu)}/{B} elapsed={time.perf_counter() - t_setup:.1f}s", flush=True)

    with CH.chase_ctx(True):
        BR.rollout_seconds(st, ctrl, enemy_fn, horizon_s, compile=False, op_cb=_op_cb, early_stop_ratio=3.0)

    elapsed = time.perf_counter() - t0
    u = st.u
    side = u["side"]
    alive = (u["men"] > 0) & ~u["gone"]
    hp_alive = u["hp"].clamp(0.0, 1.0) * alive.float()
    own_m, en_m = (side == 1), (side == 2)
    own_hp_left = ((hp_alive * own_m.float()).sum(1) / own_m.float().sum(1).clamp(min=1.0)).cpu().tolist()
    en_hp_left = ((hp_alive * en_m.float()).sum(1) / en_m.float().sum(1).clamp(min=1.0)).cpu().tolist()
    s1_str, s2_str = BR.side_standing_strength(st)
    out_m = u["r"] | (u["men"] <= 0) | u["gone"] | (side <= 0)
    gone1 = (out_m | (side != 1)).all(1)
    gone2 = (out_m | (side != 2)).all(1)
    win = torch.where(
        gone2 & ~gone1,
        torch.ones(B, dtype=torch.bool, device=device),
        torch.where(gone1 & ~gone2, torch.zeros(B, dtype=torch.bool, device=device), s1_str > s2_str),
    ).cpu().tolist()

    rows = []
    for k in range(n_pairs):
        i3, i4 = 2 * k, 2 * k + 1
        sc3 = own_hp_left[i3] - en_hp_left[i3]
        sc4 = own_hp_left[i4] - en_hp_left[i4]
        rows.append({
            "bucket": specs[k]["bucket"], "sub": specs[k]["sub"],
            "w3": int(win[i3]), "w4": int(win[i4]), "d_hp": sc4 - sc3,
            "hunt_calls": hunt_calls[i4],
            "tieup3": first_tieup_s[i3], "tieup4": first_tieup_s[i4],
            "hunter_hit4": hunter_hit_tgt_s[i4],
        })

    def _agg(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub_rows)
        t3 = [r["tieup3"] for r in sub_rows if r["tieup3"] is not None]
        t4 = [r["tieup4"] for r in sub_rows if r["tieup4"] is not None]
        hh4 = [r["hunter_hit4"] for r in sub_rows if r["hunter_hit4"] is not None]
        return {
            "n": n,
            "win_v3": sum(r["w3"] for r in sub_rows),
            "win_v4": sum(r["w4"] for r in sub_rows),
            "L_to_W": sum(1 for r in sub_rows if r["w3"] == 0 and r["w4"] == 1),
            "W_to_L": sum(1 for r in sub_rows if r["w3"] == 1 and r["w4"] == 0),
            "mean_d_hp": float(np.mean([r["d_hp"] for r in sub_rows])) if n else 0.0,
            "mean_hunt_calls": float(np.mean([r["hunt_calls"] for r in sub_rows])) if n else 0.0,
            "tieup_v3": f"{len(t3)}/{n} (med={float(np.median(t3)):.0f}s)" if t3 else f"0/{n}",
            "tieup_v4": f"{len(t4)}/{n} (med={float(np.median(t4)):.0f}s)" if t4 else f"0/{n}",
            "assigned_hunter_hit": f"{len(hh4)}/{n} (med={float(np.median(hh4)):.0f}s)" if hh4 else f"0/{n}",
        }

    rt_pos = [r for r in real_traj_records if r["y"] == 1]
    rt_neg = [r for r in real_traj_records if r["y"] == 0]
    h_real = {
        "n": len(real_traj_records),
        "n_pos": len(rt_pos),
        "n_neg": len(rt_neg),
        "makes": float(np.mean([r["pred"] == 1 for r in rt_pos])) if rt_pos else 1.0,
        "false": float(np.mean([r["pred"] == 1 for r in rt_neg])) if rt_neg else 0.0,
    }

    summary = {
        "elapsed_s": round(elapsed, 1),
        "ALL": _agg(rows),
        "UPHILL_SHOOTERS": _agg([r for r in rows if r["bucket"] == "UPHILL_SHOOTERS"]),
        "rand08_L1": _agg([r for r in rows if r["sub"] == "rand08_L1"]),
        "QUIET_GUARDED": _agg([r for r in rows if r["bucket"] == "QUIET_GUARDED"]),
        "STAGE4_MIX": _agg([r for r in rows if r["bucket"] == "STAGE4_MIX"]),
        "H_real_trajectory": h_real,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", type=Path, default=Path("weights/operative/o2_positional_v3/final.pt"))
    ap.add_argument("--s2", type=Path, default=Path("weights/strategist/s2_positional_v2/final.pt"))
    ap.add_argument("--tactic", type=Path, default=Path("weights/tactic/s4_cb2/final.pt"))
    ap.add_argument("--out", type=Path, default=Path("weights/operative/o2_positional_v4/final.pt"))
    ap.add_argument("--report", type=Path, default=Path("tmp/neon_fast/train_o2_hunt/exam_report.json"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--horizon", type=int, default=300)
    args = ap.parse_args()

    t_start = time.time()
    if args.device == "cpu":
        torch.set_num_threads(1)
    _memoize_map_loaders()
    P = load_params()
    print("[1/5] Building disjoint TRAIN (520) / VAL_SELECT (100) / S_hunt (96) / H_hunt (48, 6 axes)...", flush=True)
    train_items, val_items, s_items, h_axes = build_datasets(P)
    print(f"      Built in {time.time() - t_start:.1f}s", flush=True)

    print("[2/5] Running mandatory CPU preflight...", flush=True)
    pre = run_preflight(args.v3, args.tactic, P, train_items, val_items, s_items, h_axes)
    print("      PREFLIGHT OK:", json.dumps(pre), flush=True)
    if args.preflight_only:
        return

    print(f"[3/5] Training frozen-backbone hunt_mlp on {args.device} ({args.epochs} epochs, model selection on VAL_SELECT)...", flush=True)
    v4_net, tr_info = train_hunt_head(args.v3, train_items, val_items, args.device, epochs=args.epochs)
    print("      TRAIN DONE (VAL_SELECT):", json.dumps(tr_info["best_s"]), flush=True)

    print("[4/5] Evaluating Gates 1-4 (S_hunt, H_hunt 6 axes, O2_ret 0.0 drift, parity)...", flush=True)
    s_res = eval_split(v4_net, s_items, args.device)
    h_all_items = [x for xs in h_axes.values() for x in xs]
    h_res = eval_split(v4_net, h_all_items, args.device)
    h_by_axis = {ax: eval_split(v4_net, xs, args.device) for ax, xs in h_axes.items()}

    # Gate 3: exact 0.0 legacy drift on actions 0..7
    v3_net, _ = O1B.restore_o1_branch(args.v3, device=args.device)
    v3_net.eval()
    X_all = torch.tensor(np.stack([x["feat"] for x in s_items + h_all_items]), dtype=torch.float32, device=args.device)
    L_all = torch.tensor(np.asarray([x["leg"] for x in s_items + h_all_items], dtype=bool), dtype=torch.bool, device=args.device)
    with torch.no_grad():
        lg3 = v3_net(X_all[:, :O1B.O1_V3_DIM], L_all[:, :8])
        lg4 = v4_net(X_all, L_all)
        o2_ret_max_diff = float((lg4[:, :8] - lg3).abs().max().item())

    print("      S_hunt:", json.dumps(s_res), flush=True)
    print("      H_hunt:", json.dumps(h_res), flush=True)
    for ax, ar in h_by_axis.items():
        print(f"        axis {ax:13s}: makes={ar['makes']*100:5.1f}% false={ar['false']*100:4.1f}%", flush=True)
    print(f"      O2_ret_07_max_diff={o2_ret_max_diff:.8f}", flush=True)

    print(f"[5/5] Running Gate 5: 64-pair CRN GPU Battle A/B (v4 vs v3, {args.horizon}s)...", flush=True)
    s2_net, _ = S1B.restore_s1_branch(args.s2, device=args.device)
    s2_net.eval()
    t_net, _, _ = TC.restore(str(args.tactic), args.device)
    tac_p = PN.NetPlayer(t_net.eval(), greedy=True)
    ab_res = run_gpu_ab_exam(P, v3_net, v4_net, s2_net, tac_p, args.device, horizon_s=args.horizon)
    print("      GPU A/B:", json.dumps(ab_res, indent=2), flush=True)

    hr_tr = ab_res["H_real_trajectory"]
    gates = {
        "G1_S_hunt": (s_res["makes"] >= 0.90) and (s_res["false"] <= 0.03),
        "G2_H_hunt": (h_res["makes"] >= 0.85) and (h_res["false"] <= 0.03),
        "G2b_H_real": (hr_tr["makes"] >= 0.85) and (hr_tr["false"] <= 0.03),
        "G3_O2_ret": (o2_ret_max_diff == 0.0),
        "G4_parity_90": (pre["max_parity_diff_90"] < 1e-5) and bool(pre["leg_parity_9"]),
        "G5_gpu_ab": (
            ab_res["UPHILL_SHOOTERS"]["mean_d_hp"] >= 0.008
            and ab_res["UPHILL_SHOOTERS"]["win_v4"] >= ab_res["UPHILL_SHOOTERS"]["win_v3"]
            and ab_res["QUIET_GUARDED"]["mean_d_hp"] >= -0.005
            and ab_res["QUIET_GUARDED"]["W_to_L"] <= ab_res["QUIET_GUARDED"]["L_to_W"] + 1
            and ab_res["STAGE4_MIX"]["mean_d_hp"] >= -0.005
            and ab_res["STAGE4_MIX"]["W_to_L"] <= ab_res["STAGE4_MIX"]["L_to_W"] + 1
            and ab_res["ALL"]["mean_d_hp"] >= 0.004
            and ab_res["ALL"]["win_v4"] >= ab_res["ALL"]["win_v3"]
        ),
    }
    accepted = all(gates.values())

    report = {
        "accepted": accepted,
        "gates": gates,
        "preflight": pre,
        "S_hunt": s_res,
        "H_hunt": h_res,
        "H_by_axis": h_by_axis,
        "o2_ret_07_max_diff": o2_ret_max_diff,
        "gpu_ab": ab_res,
        "total_s": round(time.time() - t_start, 1),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if accepted:
        O1B.save_o1_branch(args.out, v4_net, extra={
            "parent": str(args.v3),
            "gates": gates,
            "S_hunt": s_res,
            "H_hunt": h_res,
            "gpu_ab_all": ab_res["ALL"],
        })
        print(f"[ACCEPTED] Saved {args.out} ({report['total_s']}s)", flush=True)
    else:
        cand_p = args.report.parent / "candidate_rejected.pt"
        O1B.save_o1_branch(cand_p, v4_net, extra={"gates": gates})
        print(f"[REJECTED] Gates={gates}; saved debug ckpt to {cand_p}", flush=True)


if __name__ == "__main__":
    main()
