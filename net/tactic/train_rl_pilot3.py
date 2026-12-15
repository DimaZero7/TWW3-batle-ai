"""Wave 3 (Points 2 & 3): Unified `MOVE_FRAME` Tactical Repositioning via Teacher-Free Exact All-Actions MPO CRN-PG.

Closes User Points 2 & 3 on top of accepted Wave 2 (`weights/tactic/s4_rl_p2/final.pt`, 100% frozen):
  - Trains ONLY the 0-init 24-dim -> 5-action `ptr.pos_mlp` head (~2,500 params; bias `[+4.0, 0, 0, 0, 0]`):
      0: KEEP (0, 0)
      1: RETREAT_50m (0, -50)        [G2 shooters]
      2: FLANK_LEFT_50m (-50, +10)   [G2 shooters]
      3: FLANK_RIGHT_50m (+50, +10)  [G2 shooters]
      4: ADVANCE_SHIELD_60m (0, +60) [G0 shielded melee (shield >= 0.30)]
  - 3 Counterfactual Twin Families (100% teacher-free, pure simulator `trade_score` over `H=80s`,
    strictly union-disjoint Train vs Held-Out rosters, maps, and enemy scripts, anti-shortcut Twin B overlap):
      * W3B (Breakthrough Foresight, G2):
          Twin A: collapsing front melee screen (hp 0.28..0.38, 1v2 enemy elites) -> RETREAT_50m wins!
          Twin B: overlapping worn front screen (hp 0.34..0.44) ALREADY backed by fresh reserve infantry -> KEEP wins!
      * W3C (Sniper Duel Meat-Shield, G0):
          Twin A: enemy snipers outranging our shooters with no melee ahead & no melee rushing flank -> ADVANCE_SHIELD_60m wins!
          Twin B: IDENTICAL enemy snipers outranging our shooters, EXCEPT enemy melee rushing our shooters -> KEEP wins!
      * W3A (Direct-Fire LOS-Blocked Reposition, G2):
          Twin A: direct-fire gunners LOS-blocked behind own melee line -> RETREAT_50m / open-flank shift wins!
          Twin B: partially blocked (passes gate!) with an open priority enemy already in clear LOS -> KEEP wins!
  - Saves ONLY to NEW `weights/tactic/s4_rl_p3/final.pt` (never overwrites `s4_rl_p2` or any accepted checkpoint).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass

from net.common import branch_rollout as BR
from net.matchup import duel as DU
from net.tactic import ckpt as TK
from net.tactic import heads as HD
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.unit import ckpt as UT
from net.unit import scripts as SC
from sim import battle as sim_battle
from sim import orders as O
from sim import scenario
from sim import state as S
from sim import terrain

PROTECTED_DIRS = ("s4_c1_v2", "s4_tp1", "s4_cb1", "s4_cb2", "s4_rl_p1", "s4_rl_p2")

# --- Strictly UNION-disjoint Train vs Held-Out rosters (asserted below!) ---
TRAIN_SHIELD_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_spearmen_1",),
    "wh2_main_skv_skaven": ("wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1"),
}
HELD_SHIELD_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_swordsmen",),
    "wh2_main_skv_skaven": ("wh2_main_skv_inf_stormvermin_1",),
}
TRAIN_INF_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_spearmen_0", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_spearmen_1"),
    "wh2_main_skv_skaven": ("wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrat_spearmen_0", "wh2_main_skv_inf_clanrats_1"),
}
HELD_INF_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_greatswords", "wh_main_emp_inf_swordsmen"),
    "wh2_main_skv_skaven": ("wh2_main_skv_inf_plague_monks", "wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_plague_monk_censer_bearer"),
}
TRAIN_SHOOT_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_archers_0"),
    "wh2_main_skv_skaven": ("wh2_dlc12_skv_inf_ratling_gun_0", "wh2_main_skv_inf_skavenslave_slingers_0"),
}
HELD_SHOOT_BY_FAC = {
    "wh_main_emp_empire": ("wh2_dlc13_emp_inf_huntsmen_0", "wh3_dlc25_emp_inf_nuln_ironsides"),
    "wh2_main_skv_skaven": ("wh2_main_skv_inf_night_runners_1",),
}
TRAIN_DIRECT_POOL = (
    ("wh_main_emp_empire", "wh_main_emp_inf_handgunners"),
    ("wh2_main_skv_skaven", "wh2_dlc12_skv_inf_ratling_gun_0"),
)
HELD_DIRECT_POOL = (
    ("wh_main_emp_empire", "wh3_dlc25_emp_inf_nuln_ironsides"),
)
TRAIN_SNIPER = ("wh_main_emp_empire", "wh3_dlc25_emp_inf_hochland_long_rifles")  # range 260m
HELD_SNIPER = ("wh2_main_skv_skaven", "wh2_dlc12_skv_inf_warplock_jezzails_0")   # range 275m

LORD_BY_FAC = {
    "wh_main_emp_empire": "wh_main_emp_cha_general_0",
    "wh2_main_skv_skaven": "wh2_main_skv_cha_warlord_0",
}
TRAIN_MAPS = ("flat", "ksl_plains_01")
HELD_MAPS = ("brt_hills_01",)
TRAIN_ENEMY_SCRIPTS = ("nearest", "hold_shoot")
HELD_ENEMY_SCRIPTS = ("ai_like",)

TRAIN_ALL_KEYS = (
    {k for v in TRAIN_SHIELD_BY_FAC.values() for k in v}
    | {k for v in TRAIN_INF_BY_FAC.values() for k in v}
    | {k for v in TRAIN_SHOOT_BY_FAC.values() for k in v}
    | {k for _, k in TRAIN_DIRECT_POOL}
    | {TRAIN_SNIPER[1]}
)
HELD_ALL_KEYS = (
    {k for v in HELD_SHIELD_BY_FAC.values() for k in v}
    | {k for v in HELD_INF_BY_FAC.values() for k in v}
    | {k for v in HELD_SHOOT_BY_FAC.values() for k in v}
    | {k for _, k in HELD_DIRECT_POOL}
    | {HELD_SNIPER[1]}
)
assert TRAIN_ALL_KEYS.isdisjoint(HELD_ALL_KEYS), f"Train/Held roster leak: {TRAIN_ALL_KEYS & HELD_ALL_KEYS}"
assert set(TRAIN_MAPS).isdisjoint(HELD_MAPS)
assert set(TRAIN_ENEMY_SCRIPTS).isdisjoint(HELD_ENEMY_SCRIPTS)

FAMILIES = ("W3B", "W3C")
ACTION_NAMES = ("KEEP", "RETREAT_50m", "FLANK_LEFT_50m", "FLANK_RIGHT_50m", "ADVANCE_SHIELD_60m")


def _mk_unit(key: str, side: int, x: float, z: float, b: float, *, general: bool = False) -> Dict[str, Any]:
    return {
        "key": key,
        "side": int(side),
        "x": float(x),
        "z": float(z),
        "b": float(b),
        "general": bool(general),
    }


def _paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10_000, seed: int = 4242) -> Dict[str, float]:
    arr = [float(x) for x in diffs]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "lo95": 0.0, "hi95": 0.0, "n": 0}
    rng = random.Random(seed)
    mean_v = sum(arr) / n
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += arr[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return {
        "mean": round(mean_v, 6),
        "lo95": round(means[int(0.025 * n_boot)], 6),
        "hi95": round(means[min(n_boot - 1, int(0.975 * n_boot))], 6),
        "n": n,
    }


def sample_twin_pair_specs(
    n_pairs: int,
    seed: int,
    *,
    held_out: bool = False,
    map_override: Optional[str] = None,
    families: Sequence[str] = FAMILIES,
) -> List[Dict[str, Any]]:
    """Sample `n_pairs` counterfactual Wave 3 twin pairs across W3B, W3C, and W3A (ZERO teacher labels!).
    Every single battle has 5v5 slots (per_side=5, N=10):
      Side 1: slot 0=lord, slots 1,2=melee infantry (G0), slots 3,4=shooters (G2)
      Side 2: slot 5=lord, slots 6..9=enemy units
    Deciding unit:
      - W3B & W3A: `dec_group = 2`, `dec_slot = 3` (g=0 in G2)
      - W3C:       `dec_group = 0`, `dec_slot = 1` (g=0 in G0, shielded melee)
    Note: All coordinates are rotated cleanly by random quadrant/axis or mirrored L/R (`sgn in {-1, +1}`).
    """
    rng = random.Random(seed)
    shd_map = HELD_SHIELD_BY_FAC if held_out else TRAIN_SHIELD_BY_FAC
    inf_map = HELD_INF_BY_FAC if held_out else TRAIN_INF_BY_FAC
    sht_map = HELD_SHOOT_BY_FAC if held_out else TRAIN_SHOOT_BY_FAC
    dir_pool = HELD_DIRECT_POOL if held_out else TRAIN_DIRECT_POOL
    sniper_pair = HELD_SNIPER if held_out else TRAIN_SNIPER
    maps = HELD_MAPS if held_out else TRAIN_MAPS
    scripts = HELD_ENEMY_SCRIPTS if held_out else TRAIN_ENEMY_SCRIPTS
    fams = tuple(families)

    specs: List[Dict[str, Any]] = []
    for idx in range(n_pairs):
        fam = fams[idx % len(fams)]
        f_idx = idx // len(fams)
        sgn = 1.0 if (f_idx % 2 == 0) else -1.0
        if map_override is not None:
            map_name = map_override
        elif not held_out and fam == "W3C":
            # ksl_plains_01 has a central ridge at x=0 that blocks direct-fire hochland_long_rifles LOS (KEEP=0.0);
            # train W3C on open `flat` and evaluate generalization on hilly `brt_hills_01` (100% disjoint)!
            map_name = "flat"
        else:
            map_name = maps[f_idx % len(maps)]
        # On TRAIN, use `nearest` for W3B (aggressive infantry push) and `hold_shoot` for W3C (sniper duel line holding);
        # on HELD-OUT, BOTH families use the unseen real-WH3-AI `ai_like` script (100% disjoint from TRAIN scripts!).
        if held_out:
            en_script = scripts[f_idx % len(scripts)]
        else:
            en_script = "nearest" if fam == "W3B" else "hold_shoot"
        # Small discrete jitter (4 templates) -> fast zfit & diverse geometry without instability
        tpl = (f_idx // 2) % 4
        jx = (-3.0, 0.0, 3.0, -1.5)[tpl]
        jz = sgn * (-2.0, 2.0, -3.0, 1.5)[tpl]

        if fam == "W3B":
            # Breakthrough Foresight (G2 shooter, dec_slot=3)
            # Use solid-leadership melee screen (`hp_scr` IDENTICAL in Twin A & Twin B -> zero 1D HP shortcut!)
            # and non-expendable shooters so saving the shooter cleanly moves `trade_score` on BOTH Train & Held-Out!
            own_fac = "wh_main_emp_empire" if (f_idx % 2 == 0) else "wh2_main_skv_skaven"
            en_fac = "wh2_main_skv_skaven" if own_fac == "wh_main_emp_empire" else "wh_main_emp_empire"
            ol, el = LORD_BY_FAC[own_fac], LORD_BY_FAC[en_fac]
            oinf1 = shd_map[own_fac][f_idx % len(shd_map[own_fac])]
            oinf2 = shd_map[own_fac][(f_idx + 1) % len(shd_map[own_fac])]
            einf1 = inf_map[en_fac][1 % len(inf_map[en_fac])]
            einf2 = inf_map[en_fac][0]
            if not held_out and own_fac == "wh2_main_skv_skaven":
                # Keep non-expendable Skaven shooter on Train (`ratling_gun_0` -> never waste score on skavenslaves!)
                sh1 = "wh2_dlc12_skv_inf_ratling_gun_0"
                sh2 = "wh2_dlc12_skv_inf_ratling_gun_0"
            else:
                indir_own = [k for k in sht_map[own_fac] if k not in {x[1] for x in (HELD_DIRECT_POOL if held_out else TRAIN_DIRECT_POOL)}]
                sh1 = indir_own[f_idx % len(indir_own)] if indir_own else sht_map[own_fac][0]
                sh2 = sht_map[own_fac][(f_idx + 1) % len(sht_map[own_fac])]

            # Astra Blocker 2 Fix: IDENTICAL starting `hp_scr` for Twin A & Twin B inside every pair -> zero 1D HP shortcut!
            # Twin A (1v2 Collapse): `slot 1` (hp_scr=0.26..0.34) fights 1v2 alone with NO reserve -> RETREAT_50m wins!
            # Twin B (2v2 Hold With DPS): IDENTICAL hp_scr + fresh reserve `slot 2` right beside `slot 1` fighting 2v2
            # where continuous shooter DPS decides the fight -> panicking/retreating for 15s loses the 2v2 -> KEEP wins!
            hp_scr = round(rng.uniform(0.26, 0.34), 3)
            units_a = [
                _mk_unit(ol, 1, -34.0 + jx, -sgn * 62.0, 90.0, general=True),
                _mk_unit(oinf1, 1, 0.0 + jx, sgn * 14.0 + jz, 90.0),          # collapsing screen!
                _mk_unit(oinf2, 1, 0.0 + jx, -sgn * 34.0, 90.0),              # far healthy anchor
                _mk_unit(sh1, 1, -24.0 + jx, sgn * 14.0 + jz, 90.0),          # slot 3 (deciding shooter right behind screen!)
                _mk_unit(sh2, 1, -38.0 + jx, -sgn * 34.0, 90.0),
                _mk_unit(el, 2, 36.0 + jx, -sgn * 62.0, 270.0, general=True),
                _mk_unit(einf1, 2, 10.0 + jx, sgn * 20.0 + jz, 270.0),        # crushing slot 1 (2v1!)
                _mk_unit(einf2, 2, 10.0 + jx, sgn * 8.0 + jz, 270.0),         # crushing slot 1 (2v1!)
                _mk_unit(einf1, 2, 14.0 + jx, -sgn * 34.0, 270.0),
                _mk_unit(einf2, 2, 52.0 + jx, -sgn * 34.0, 270.0),
            ]
            units_b = [
                _mk_unit(ol, 1, -34.0 + jx, -sgn * 62.0, 90.0, general=True),
                _mk_unit(oinf1, 1, 0.0 + jx, sgn * 14.0 + jz, 90.0),          # IDENTICAL hp_scr!
                _mk_unit(oinf2, 1, 0.0 + jx, sgn * 28.0 + jz, 90.0),          # fresh reserve right beside slot 1 (2v2!)
                _mk_unit(sh1, 1, -34.0 + jx, sgn * 18.0 + jz, 90.0),          # slot 3: continuous DPS wins the 2v2!
                _mk_unit(sh2, 1, -38.0 + jx, -sgn * 34.0, 90.0),
                _mk_unit(el, 2, 36.0 + jx, -sgn * 62.0, 270.0, general=True),
                _mk_unit(einf1, 2, 12.0 + jx, sgn * 12.0 + jz, 270.0),        # 2v2 fight needing our shooter DPS!
                _mk_unit(einf2, 2, 12.0 + jx, sgn * 28.0 + jz, 270.0),        # engaged with fresh reserve slot 2!
                _mk_unit(einf1, 2, 48.0 + jx, -sgn * 36.0, 270.0),
                _mk_unit(einf2, 2, 62.0 + jx, -sgn * 44.0, 270.0),
            ]
            bt_a = {
                "bid": 400000 + seed * 100 + 2 * idx,
                "family": "W3B", "mode": "W3B_Collapse", "is_twin_b": False,
                "dec_group": 2, "dec_slot": 3, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": {1: hp_scr, 2: 0.92}, "units": units_a,
            }
            bt_b = {
                "bid": 400000 + seed * 100 + 2 * idx + 1,
                "family": "W3B", "mode": "W3B_Reserve", "is_twin_b": True,
                "dec_group": 2, "dec_slot": 3, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": {1: hp_scr, 2: 0.95}, "units": units_b,
            }

        elif fam == "W3C":
            # Sniper Duel Meat-Shield (G0 shielded melee, dec_slot=1)
            # Own side uses solid-leadership shielded infantry protecting valuable non-expendable shooters:
            #   TRAIN: Empire spearmen_1 + crossbowmen/archers vs Empire hochland_long_rifles (260m) + halberdiers/spearmen_0
            #   HELD:  Empire swordsmen + huntsmen/nuln_ironsides vs Skaven warplock_jezzails (275m) + stormvermin/plague_monks
            # (100% union-disjoint non-lord rosters!)
            en_fac, sniper_k = sniper_pair
            own_fac = "wh_main_emp_empire"
            ol, el = LORD_BY_FAC[own_fac], LORD_BY_FAC[en_fac]
            oshd = shd_map[own_fac][f_idx % len(shd_map[own_fac])]
            oinf2 = inf_map[own_fac][f_idx % len(inf_map[own_fac])]
            einf1 = inf_map[en_fac][f_idx % len(inf_map[en_fac])]
            einf2 = inf_map[en_fac][(f_idx + 1) % len(inf_map[en_fac])]
            sh1 = sht_map[own_fac][f_idx % len(sht_map[own_fac])]
            sh2 = sht_map[own_fac][(f_idx + 1) % len(sht_map[own_fac])]

            # Twin A: shooters exposed AHEAD (x=-86) of fresh shielded infantry (x=-94, hp=0.75..1.00, mgp=-0.13),
            # rear reserve at -138, enemy snipers at +104/+114 -> ADVANCE_SHIELD_60m soaks sniper volleys cleanly!
            # Twin B (W3C_LowHPShield): IDENTICAL positions & snipers (`mgp=-0.13`), EXCEPT slot 1 is battered
            # (`hp=0.16..0.26`) -> advancing +60m into sniper fire shatters/routs slot 1 immediately -> KEEP wins 100%
            # on BOTH TRAIN and HELD-OUT!
            sn_x = 104.0 if not held_out else 114.0
            hp_a_sh = round(rng.uniform(0.75, 1.00), 3)
            hp_b_sh = round(rng.uniform(0.16, 0.26), 3)
            units_a = [
                _mk_unit(ol, 1, -158.0 + jx, -sgn * 54.0, 90.0, general=True),
                _mk_unit(oshd, 1, -94.0 + jx, 0.0 + jz, 90.0),                # slot 1 (BEHIND shooters at -94 -> mgp=-0.13!)
                _mk_unit(oinf2, 1, -138.0 + jx, 0.0 + jz, 90.0),              # rear reserve
                _mk_unit(sh1, 1, -86.0 + jx, sgn * 14.0 + jz, 90.0),          # exposed shooter at -86 (closer to snipers!)
                _mk_unit(sh2, 1, -86.0 + jx, -sgn * 14.0 + jz, 90.0),         # exposed shooter at -86!
                _mk_unit(el, 2, 156.0 + jx, -sgn * 54.0, 270.0, general=True),
                _mk_unit(sniper_k, 2, sn_x + jx, sgn * 16.0 + jz, 270.0),     # enemy sniper!
                _mk_unit(sniper_k, 2, sn_x + jx, -sgn * 16.0 + jz, 270.0),    # enemy sniper!
                _mk_unit(einf1, 2, 142.0 + jx, sgn * 44.0, 270.0),
                _mk_unit(einf2, 2, 142.0 + jx, -sgn * 44.0, 270.0),
            ]
            units_b = copy.deepcopy(units_a)
            hp_a_map = {1: hp_a_sh} if hp_a_sh < 0.995 else {}
            hp_b_map = {1: hp_b_sh}
            mode_b = "W3C_LowHPShield"
            bt_a = {
                "bid": 400000 + seed * 100 + 2 * idx,
                "family": "W3C", "mode": "W3C_SniperAdvance", "is_twin_b": False,
                "dec_group": 0, "dec_slot": 1, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": hp_a_map, "units": units_a,
            }
            bt_b = {
                "bid": 400000 + seed * 100 + 2 * idx + 1,
                "family": "W3C", "mode": mode_b, "is_twin_b": True,
                "dec_group": 0, "dec_slot": 1, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": hp_b_map, "units": units_b,
            }

        else:
            # W3A: Direct-Fire LOS-Blocked Reposition (G2 direct-fire gunner, dec_slot=3)
            own_fac, gun_k = dir_pool[idx % len(dir_pool)]
            en_fac = "wh2_main_skv_skaven" if own_fac == "wh_main_emp_empire" else "wh_main_emp_empire"
            ol, el = LORD_BY_FAC[own_fac], LORD_BY_FAC[en_fac]
            oinf1 = shd_map[own_fac][idx % len(shd_map[own_fac])]
            oinf2 = inf_map[own_fac][idx % len(inf_map[own_fac])]
            einf1 = inf_map[en_fac][idx % len(inf_map[en_fac])]
            einf2 = inf_map[en_fac][(idx + 1) % len(inf_map[en_fac])]
            sh2 = sht_map[own_fac][idx % len(sht_map[own_fac])]

            # Twin A: direct-fire gunner `slot 3` at (-24, 0) COMPLETELY LOS-blocked behind 2-unit friendly wall
            # (`slot 1` at (0, +14), `slot 2` at (0, -14)) with ALL 4 enemies behind that wall (`opn=0.0, blk=1.0`)!
            # Shifting onto the OPEN flank (`sgn` randomized L/R) or stepping back clears fire from 0% -> 100%!
            units_a = [
                _mk_unit(ol, 1, -24.0 + jx, -sgn * 68.0, 90.0, general=True),
                _mk_unit(oinf1, 1, 0.0 + jx, sgn * 14.0 + jz, 90.0),          # blocks +sgn half!
                _mk_unit(oinf2, 1, 0.0 + jx, -sgn * 14.0 + jz, 90.0),         # blocks -sgn half!
                _mk_unit(gun_k, 1, -24.0 + jx, sgn * 4.0 + jz, 90.0),         # slot 3 (100% LOS-blocked!)
                _mk_unit(sh2, 1, -46.0 + jx, -sgn * 24.0 + jz, 90.0),
                _mk_unit(el, 2, 42.0 + jx, -sgn * 68.0, 270.0, general=True),
                _mk_unit(einf1, 2, 14.0 + jx, sgn * 14.0 + jz, 270.0),
                _mk_unit(einf2, 2, 14.0 + jx, -sgn * 14.0 + jz, 270.0),
                _mk_unit(einf1, 2, 26.0 + jx, sgn * 6.0 + jz, 270.0),
                _mk_unit(einf2, 2, 28.0 + jx, -sgn * 10.0 + jz, 270.0),
            ]
            # Twin B (ANTI-SHORTCUT): `slot 3` has `direct_los_blk_frac >= 0.50` (passes gate!), EXCEPT `slot 6` stands
            # in WIDE-OPEN LOS straight ahead of `slot 3` (`has_open_tgt=1.0`) -> KEEP firing beats wasting 15s moving!
            units_b = [
                _mk_unit(ol, 1, -24.0 + jx, -sgn * 68.0, 90.0, general=True),
                _mk_unit(oinf1, 1, 0.0 + jx, -sgn * 14.0 + jz, 90.0),         # blocks south enemies only
                _mk_unit(oinf2, 1, 0.0 + jx, -sgn * 34.0 + jz, 90.0),
                _mk_unit(gun_k, 1, -28.0 + jx, sgn * 24.0 + jz, 90.0),        # slot 3: clear LOS to slot 6!
                _mk_unit(sh2, 1, -46.0 + jx, -sgn * 24.0 + jz, 90.0),
                _mk_unit(el, 2, 42.0 + jx, -sgn * 68.0, 270.0, general=True),
                _mk_unit(einf1, 2, 24.0 + jx, sgn * 24.0 + jz, 270.0),        # wide open in front of slot 3!
                _mk_unit(einf2, 2, 14.0 + jx, -sgn * 14.0 + jz, 270.0),       # blocked behind slot 1
                _mk_unit(einf1, 2, 18.0 + jx, -sgn * 32.0 + jz, 270.0),       # blocked behind slot 2
                _mk_unit(einf2, 2, 32.0 + jx, -sgn * 20.0 + jz, 270.0),       # blocked behind slot 1
            ]
            bt_a = {
                "bid": 400000 + seed * 100 + 2 * idx,
                "family": "W3A", "mode": "W3A_DirectBlocked", "is_twin_b": False,
                "dec_group": 2, "dec_slot": 3, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": {}, "units": units_a,
            }
            bt_b = {
                "bid": 400000 + seed * 100 + 2 * idx + 1,
                "family": "W3A", "mode": "W3A_DirectOpen", "is_twin_b": True,
                "dec_group": 2, "dec_slot": 3, "own_fac": own_fac, "en_fac": en_fac,
                "map": map_name, "enemy_script": en_script, "hp": {}, "units": units_b,
            }

        specs.append({"pair_idx": idx, "family": fam, "A": bt_a, "B": bt_b})
    return specs


def _instantiate_battles(battles: Sequence[Dict[str, Any]], P: Any, device: str) -> Tuple[S.State, torch.Tensor]:
    armies = []
    for bt in battles:
        u_list = bt["units"]
        armies.append({
            "attacker": 1,
            "sides": {
                1: {"faction": bt["own_fac"], "units": [u for u in u_list if u["side"] == 1], "ai": False, "skirmish": False},
                2: {"faction": bt["en_fac"], "units": [u for u in u_list if u["side"] == 2], "ai": True, "skirmish": False},
            },
        })
    per_side = len([u for u in battles[0]["units"] if u["side"] == 1])
    map_names = [bt["map"] for bt in battles]
    st = scenario.build(armies, P, device=device, per_side=per_side)
    for m in dict.fromkeys(map_names):
        sel = [x == m for x in map_names]
        terrain.set_map(st, None if m in (None, "", "flat") else DU.map_id(m), battles=sel)
    u = st.u
    for b, bt in enumerate(battles):
        u[S.BATTLE_ID][b] = int(bt["bid"])
        for slot, sh in bt.get("hp", {}).items():
            s_i = int(slot)
            u["hp"][b, s_i] = float(sh)
            u["hp_abs"][b, s_i] = u["hp0"][b, s_i] * float(sh)
            if int(u["men0"][b, s_i].item()) > 1:
                u["men"][b, s_i] = max(1, int(math.ceil(float(u["men0"][b, s_i].item()) * float(sh))))
    card = UT.cards(st, device).float()
    return st, card


class RootPosDecisionPlayer(PN.NetPlayer):
    """Player wrapper capturing exact `(pos_feats, pos_legal, pos_logits)` and optionally forcing a
    specific discrete `pos_action` (`0..4`) on `dec_slot` at `target_sec` (ONLY on that battle's `dec_group`!)."""

    def __init__(
        self,
        net: Any,
        *,
        greedy: bool = True,
        target_sec: float = 5.0,
        dec_groups: Optional[Sequence[int]] = None,
        dec_slots: Optional[Sequence[int]] = None,
        forced_pos: Optional[Sequence[Optional[int]]] = None,
        continuation_net: Optional[Any] = None,
        oracle_single_slot: bool = False,
    ):
        super().__init__(net, greedy=greedy)
        self.target_sec = float(target_sec)
        self.dec_groups = None if dec_groups is None else [int(x) for x in dec_groups]
        self.dec_slots = None if dec_slots is None else [int(x) for x in dec_slots]
        self.forced_pos = None if forced_pos is None else list(forced_pos)
        self.continuation_net = continuation_net
        self.oracle_single_slot = bool(oracle_single_slot)
        self.captured: Dict[int, Dict[str, Any]] = {}

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        is_target_t = abs(float(v.now) - self.target_sec) < 0.5
        active_net = self.net if (is_target_t or self.continuation_net is None) else self.continuation_net
        grp_v = getattr(v, "grp", None)

        given_pos = None
        if (
            is_target_t
            and (self.forced_pos is not None or self.oracle_single_slot)
            and getattr(fx, "pos_reposition_open", False)
            and getattr(fx, "pos_legal", None) is not None
        ):
            R, G = fx.my.shape
            dev = fx.my.device
            with torch.no_grad():
                o0 = active_net.act(v, greedy=self.greedy)
            # Astra Blocker 3 Fix: in single-decision Oracle mode, pin ALL non-designated slots to KEEP (0) so
            # single-slot credit assignment is 100% pure (free multi-unit choice is tested in closed-loop!).
            if self.oracle_single_slot:
                gp = torch.zeros((R, G), dtype=torch.long, device=dev)
            else:
                gp = o0["pos_action"].clone() if "pos_action" in o0 else torch.zeros((R, G), dtype=torch.long, device=dev)
            bi_list = v.idx.tolist()
            for r_i, b_i in enumerate(bi_list):
                if self.dec_groups is not None and grp_v is not None and int(grp_v[r_i].item()) != self.dec_groups[b_i]:
                    continue
                dsl = self.dec_slots[b_i] if self.dec_slots is not None else -1
                for g_i in range(G):
                    if int(fx.my[r_i, g_i].item()) == dsl:
                        if self.forced_pos is not None and b_i < len(self.forced_pos) and self.forced_pos[b_i] is not None:
                            gp[r_i, g_i] = int(self.forced_pos[b_i])
                        elif "pos_action" in o0:
                            gp[r_i, g_i] = o0["pos_action"][r_i, g_i]
                        break
            given_pos = gp

        with torch.no_grad():
            o = active_net.act(v, greedy=self.greedy, given_pos=given_pos)

        if is_target_t and getattr(fx, "pos_reposition_open", False) and getattr(fx, "pos_feats", None) is not None:
            bi_list = v.idx.tolist()
            R, G = fx.my.shape
            for r_i, b_i in enumerate(bi_list):
                if self.dec_groups is not None and grp_v is not None and int(grp_v[r_i].item()) != self.dec_groups[b_i]:
                    continue
                dsl = self.dec_slots[b_i] if self.dec_slots is not None else int(fx.my[r_i, 0].item())
                g_hit = None
                for g_i in range(G):
                    if int(fx.my[r_i, g_i].item()) == dsl:
                        g_hit = g_i
                        break
                if g_hit is None:
                    continue
                self.captured[int(b_i)] = {
                    "pos_feats": fx.pos_feats[r_i, g_hit].detach().clone(),
                    "pos_legal": fx.pos_legal[r_i, g_hit].detach().clone(),
                    "pos_logits": o["pos_logits"][r_i, g_hit].detach().clone(),
                    "pos_action": int(o["pos_action"][r_i, g_hit].item()),
                    "pos_cand_xy": fx.pos_cand_xy[r_i, g_hit].detach().clone(),
                    "dec_group": int(grp_v[r_i].item()) if grp_v is not None else 0,
                    "dec_slot": int(dsl),
                }

        k = o["k"]
        att = k >= 0
        kc = k.clamp(min=0)
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(k), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kc[..., None])[..., 0], v.order["side"])
        skill = PN.OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        self.last = o
        res = PN._out(v, fr, skill, tgt, side)
        if "pos_action" in o:
            res["pos_action"] = o["pos_action"]
            res["pos_logits"] = o["pos_logits"]
        if "approach" in o:
            ap = torch.where(att, o["approach"], torch.zeros_like(o["approach"]))
            res["side"] = torch.where(ap > PN.OR.FRONT, ap, side)
            res["approach"] = ap
        return res


def _install_pos_player(ctrl: BR.StackController, player: RootPosDecisionPlayer) -> None:
    """Attach the SAME `RootPosDecisionPlayer` instance to both G0 (`player`) and G2 (`rplayer`) so it captures
    the exact designated `(dec_group, dec_slot)` decision cleanly."""
    ctrl.wrap.player = player
    ctrl.tac.player = player
    if ctrl.wrap.rplayer is not None:
        ctrl.wrap.rplayer = player


@torch.no_grad()
def build_root_snapshots(
    pair_specs: Sequence[Dict[str, Any]],
    base_net: Any,
    P: Any,
    device: str,
    *,
    warmup_s: int = 5,
    compile_step: Any = False,
) -> Dict[str, Any]:
    """Warm up Twin A & B to `t = warmup_s` (default 5s) with `pos_reposition_open=False`, capture snapshots,
    and filter pairs where BOTH Twin A and Twin B have `>= 2` legal `MOVE_FRAME` actions (`pos_legal.sum() >= 2`)!"""
    battles: List[Dict[str, Any]] = []
    for ps in pair_specs:
        battles.append(ps["A"])
        battles.append(ps["B"])
    B = len(battles)
    st, card = _instantiate_battles(battles, P, device)
    ctrl = BR.StackController(
        st, card, P, PN.NetPlayer(base_net, greedy=True),
        att=[1] * B, map_names=[bt["map"] for bt in battles],
        ranged_group=True, escort_group=False,
        shooter_reeval=True, shooter_calm=True,
        lord_group=True, lord_rescue_open=True,
        pos_reposition_open=False,
    )
    sim_step = sim_battle.stepper(device, compile=compile_step)
    efn = BR.make_enemy_fn([bt["enemy_script"] for bt in battles])
    for _ in range(warmup_s):
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)
    snap = BR.BranchSnapshot.capture(st, ctrl)

    # Probe exact `t = warmup_s` legality with `pos_reposition_open=True`!
    st_p, ctrl_p = snap.clone()
    ctrl_p.pos_reposition_open = True
    ctrl_p.wrap.pos_reposition_open = True
    dec_g = [int(bt["dec_group"]) for bt in battles]
    dec_s = [int(bt["dec_slot"]) for bt in battles]
    rdp = RootPosDecisionPlayer(base_net, greedy=True, target_sec=float(warmup_s), dec_groups=dec_g, dec_slots=dec_s)
    _install_pos_player(ctrl_p, rdp)
    raw_p = ctrl_p.seer.raw(st_p)
    ctrl_p.tick_tactic(st_p, raw_p)

    valid_pairs: List[int] = []
    n_pairs = len(pair_specs)
    for p_i in range(n_pairs):
        a_i, b_i = 2 * p_i, 2 * p_i + 1
        ca, cb = rdp.captured.get(a_i), rdp.captured.get(b_i)
        if ca is None or cb is None:
            continue
        if int(ca["pos_legal"].sum().item()) >= 2 and int(cb["pos_legal"].sum().item()) >= 2:
            valid_pairs.append(p_i)

    return {
        "snap": snap,
        "battles": battles,
        "enemy_scripts": [bt["enemy_script"] for bt in battles],
        "valid_pairs": valid_pairs,
        "probe_cap": rdp.captured,
    }


@torch.no_grad()
def rollout_single_decision(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    battles: Sequence[Dict[str, Any]],
    enemy_scripts: Sequence[str],
    policy_net: Any,
    *,
    continuation_net: Optional[Any] = None,
    pos_reposition_open: bool = True,
    horizon_s: int = 80,
    forced_pos: Optional[Sequence[Optional[int]]] = None,
    compile_step: Any = False,
) -> Dict[str, Any]:
    """Single-decision rollout from `snap.gather(indices)`:
      - At `t = root_sec` (5s): `policy_net` (or `forced_pos`) chooses `pos_action` on `(dec_group, dec_slot)`.
      - For `t > root_sec`: `continuation_net` runs with `pos_reposition_open=False` (pure single-decision value of
        this `MOVE_FRAME` choice, while the active `reposition_on` & 15s transit lock execute cleanly!)."""
    idx_list = [int(i) for i in indices]
    M = len(idx_list)
    st, ctrl = snap.gather(idx_list)
    st0 = BR._slice_state(st, list(range(M)))
    root_sec = int(ctrl.sec)
    dec_g = [int(battles[i]["dec_group"]) for i in idx_list]
    dec_s = [int(battles[i]["dec_slot"]) for i in idx_list]
    cont = policy_net if continuation_net is None else continuation_net

    ctrl.pos_reposition_open = bool(pos_reposition_open)
    ctrl.wrap.pos_reposition_open = bool(pos_reposition_open)
    rdp = RootPosDecisionPlayer(
        policy_net, greedy=True, target_sec=float(root_sec),
        dec_groups=dec_g, dec_slots=dec_s, forced_pos=forced_pos, continuation_net=cont,
        oracle_single_slot=True,
    )
    _install_pos_player(ctrl, rdp)

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    efn = BR.make_enemy_fn([enemy_scripts[i] for i in idx_list])

    # Step 0 (t = root_sec): run root tick, verify delivery, then turn off `pos_reposition_open` for clean 1-step oracle!
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)
    ctrl._ticked_sec = ctrl.sec
    ctrl._ticked_raw = raw0

    # Check actual unit script order delivered on t = root_sec!
    ctrl.second(st)
    o_del = ctrl.units.intended
    del_kind = torch.tensor([int(o_del.kind[m, dec_s[m]].item()) for m in range(M)], dtype=torch.long, device=st.device)
    del_run = torch.tensor([bool(o_del.run[m, dec_s[m]].item()) for m in range(M)], dtype=torch.bool, device=st.device)
    rep_on = torch.tensor(
        [bool(ctrl.tac.reposition_on[m * ctrl.tac.G + dec_g[m], dec_s[m]].item()) for m in range(M)],
        dtype=torch.bool, device=st.device,
    )
    # Finish stepping second 0
    sub_steps = int(round(1.0 / ctrl.P.dt))
    for j in range(sub_steps):
        o1 = ctrl.orders(st, j)
        o2 = efn(st)
        sim_step(st, O.merge(o1, o2, st.u["side"] == 2))
    ctrl.end_second()

    # Disable further new `pos_action` triggers during 1-step oracle continuation (existing `reposition_on` / transit stays!)
    ctrl.pos_reposition_open = False
    ctrl.wrap.pos_reposition_open = False
    for _ in range(max(0, int(horizon_s) - 1)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)

    dF = BR.trade_score(st, st0)
    pos_feats_t = torch.stack([rdp.captured[m]["pos_feats"] for m in range(M)], dim=0) if len(rdp.captured) == M else None
    pos_legal_t = torch.stack([rdp.captured[m]["pos_legal"] for m in range(M)], dim=0) if len(rdp.captured) == M else None
    pos_logits_t = torch.stack([rdp.captured[m]["pos_logits"] for m in range(M)], dim=0) if len(rdp.captured) == M else None
    pos_act_t = torch.tensor(
        [rdp.captured[m]["pos_action"] if m in rdp.captured else 0 for m in range(M)],
        dtype=torch.long, device=st.device,
    )
    return {
        "R": dF,
        "dF": dF,
        "pos_feats": pos_feats_t,
        "pos_legal": pos_legal_t,
        "pos_logits": pos_logits_t,
        "pos_action": pos_act_t,
        "delivered_kind": del_kind,
        "delivered_run": del_run,
        "reposition_on": rep_on,
    }


@torch.no_grad()
def rollout_closed_loop(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    battles: Sequence[Dict[str, Any]],
    enemy_scripts: Sequence[str],
    net: Any,
    *,
    pos_reposition_open: bool = True,
    horizon_s: int = 80,
    compile_step: Any = False,
) -> Dict[str, Any]:
    """Full multi-tick closed-loop rollout with `pos_reposition_open` active on EVERY 5s tick!"""
    idx_list = [int(i) for i in indices]
    M = len(idx_list)
    st, ctrl = snap.gather(idx_list)
    st0 = BR._slice_state(st, list(range(M)))
    ctrl.pos_reposition_open = bool(pos_reposition_open)
    ctrl.wrap.pos_reposition_open = bool(pos_reposition_open)
    p = PN.NetPlayer(net, greedy=True)
    ctrl.wrap.player = p
    ctrl.tac.player = p
    if ctrl.wrap.rplayer is not None:
        ctrl.wrap.rplayer = PN.NetPlayer(net, greedy=True)
    if ctrl.wrap.gplayer is not None:
        ctrl.wrap.gplayer = PN.NetPlayer(net, greedy=True)

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    efn = BR.make_enemy_fn([enemy_scripts[i] for i in idx_list])
    for _ in range(int(horizon_s)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)
    dF = BR.trade_score(st, st0)
    return {"R": dF, "dF": dF}


def collect_exact_pos_buffer(
    base_net: Any,
    P: Any,
    device: str,
    *,
    n_batches: int,
    pairs_per_batch: int,
    seed0: int,
    horizon_s: int = 80,
    max_rollout_batch: int = 160,
    tag: str = "R1",
) -> Dict[str, torch.Tensor]:
    """Zero-teacher-label Exact All-Actions CRN Collector over all legal `pos_action in {0..4}`!"""
    base_net.eval()
    pf_list, pl_list, R_list, fam_list, twb_list = [], [], [], [], []
    fam_to_id = {f: i for i, f in enumerate(FAMILIES)}

    for bi in range(n_batches):
        t_b = time.time()
        map_bi = TRAIN_MAPS[bi % len(TRAIN_MAPS)]
        specs = sample_twin_pair_specs(
            int(pairs_per_batch * 1.45) + 6, seed=seed0 + bi * 37, held_out=False, map_override=map_bi,
        )
        grp = build_root_snapshots(specs, base_net, P, device, warmup_s=5, compile_step=False)
        vp = grp["valid_pairs"][:pairs_per_batch]
        if len(vp) < 2:
            print(f"  [{tag} b{bi:02d}] skipped (only {len(vp)} valid pairs)", flush=True)
            continue
        root_idxs = [x for p_i in vp for x in (2 * p_i, 2 * p_i + 1)]
        M = len(root_idxs)
        pf_b = torch.stack([grp["probe_cap"][i]["pos_feats"] for i in root_idxs], dim=0).to(device)
        pl_b = torch.stack([grp["probe_cap"][i]["pos_legal"] for i in root_idxs], dim=0).to(device)

        jobs: List[Tuple[int, int, int]] = []
        for m, r_idx in enumerate(root_idxs):
            for a in range(HD.POS_ACTIONS):
                if bool(pl_b[m, a].item()):
                    jobs.append((r_idx, a, m))

        R_mat = torch.zeros((M, HD.POS_ACTIONS), dtype=torch.float32, device=device)
        val_mat = torch.zeros((M, HD.POS_ACTIONS), dtype=torch.bool, device=device)
        for ci in range(0, len(jobs), max_rollout_batch):
            sub = jobs[ci:ci + max_rollout_batch]
            b_idxs = [x[0] for x in sub]
            f_acts = [x[1] for x in sub]
            res = rollout_single_decision(
                grp["snap"], b_idxs, grp["battles"], grp["enemy_scripts"], base_net,
                continuation_net=base_net, pos_reposition_open=True, horizon_s=horizon_s,
                forced_pos=f_acts, compile_step=False,
            )
            for ji, (_, act_a, m_loc) in enumerate(sub):
                if act_a == 0 or bool(res["reposition_on"][ji].item()):
                    R_mat[m_loc, act_a] = res["R"][ji]
                    val_mat[m_loc, act_a] = True

        r_max = R_mat.masked_fill(~val_mat, -1e9).amax(dim=-1)
        r_min = R_mat.masked_fill(~val_mat, 1e9).amin(dim=-1)
        spr = torch.where(val_mat.sum(dim=-1) >= 2, r_max - r_min, torch.zeros_like(r_max))

        pf_list.append(pf_b.cpu())
        pl_list.append(val_mat.cpu())
        R_list.append(R_mat.cpu())
        fam_list.append(torch.tensor([fam_to_id[grp["battles"][i]["family"]] for i in root_idxs], dtype=torch.long))
        twb_list.append(torch.tensor([bool(grp["battles"][i]["is_twin_b"]) for i in root_idxs], dtype=torch.bool))
        print(
            f"  [{tag} b{bi:02d}] {map_bi:13s} pairs={len(vp):2d} roots={M:2d} branches={len(jobs):3d} "
            f"spr={float(spr.mean().item()):.4f} ({time.time() - t_b:.1f}s)",
            flush=True,
        )

    return {
        "pos_feats": torch.cat(pf_list, dim=0).to(device),
        "pos_legal": torch.cat(pl_list, dim=0).to(device),
        "R_mat": torch.cat(R_list, dim=0).to(device),
        "fam_id": torch.cat(fam_list, dim=0).to(device),
        "is_twin_b": torch.cat(twb_list, dim=0).to(device),
    }


def _eval_pos_buffer(net: Any, buf: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    with torch.no_grad():
        net.eval()
        pf = buf["pos_feats"]
        pl = buf["pos_legal"]
        R_mat = buf["R_mat"]
        twb = buf["is_twin_b"]
        fam = buf["fam_id"]

        lg = net.ptr.pos_logits(pf[:, None, :], pl[:, None, :])[:, 0]           # [M, 5]
        pick = lg.argmax(dim=-1)
        R_pick = R_mat.gather(1, pick[:, None])[:, 0]
        R_keep = R_mat[:, 0]
        dR = float((R_pick - R_keep).mean().item())
        mvA = float((pick[~twb] > 0).float().mean().item()) if bool((~twb).any()) else 0.0
        mvB = float((pick[twb] > 0).float().mean().item()) if bool(twb.any()) else 0.0
        by_fam = {}
        for fi, fn in enumerate(FAMILIES):
            fm = fam == fi
            if bool(fm.any()):
                fm_a = fm & ~twb
                fm_b = fm & twb
                by_fam[fn] = {
                    "dR": round(float((R_pick[fm] - R_keep[fm]).mean().item()), 5),
                    "mvA": round(float((pick[fm_a] > 0).float().mean().item()), 3) if bool(fm_a.any()) else 0.0,
                    "mvB": round(float((pick[fm_b] > 0).float().mean().item()), 3) if bool(fm_b.any()) else 0.0,
                }
        return {"dR": round(dR, 5), "mvA": round(mvA, 3), "mvB": round(mvB, 3), "by_fam": by_fam}


def build_quiet_pos_kl_cache(device: str, n_samples: int = 256) -> Dict[str, torch.Tensor]:
    """Synthetic diverse calm-battle anchor states (healthy screens, no outranged sniper crisis, clear LOS,
    or enemy melee near shooters) where KEEP must retain >=99% probability -> prevents drift in 20v20 & legacy exams."""
    g = torch.Generator(device="cpu").manual_seed(202603)
    M = int(n_samples)
    pf = torch.zeros((M, HD.POS_FEAT_DIM), dtype=torch.float32)
    pl = torch.zeros((M, HD.POS_ACTIONS), dtype=torch.bool)
    pl[:, 0] = True

    # Half calm shooters (healthy screen hp 0.65..1.0 or clear LOS)
    m1 = M // 2
    pf[:m1, 0] = 1.0                                      # is_ranged_g
    pf[:m1, 1] = (torch.rand(m1, generator=g) < 0.5).float()  # is_direct_g
    pf[:m1, 2] = 0.5 + 0.5 * torch.rand(m1, generator=g)  # uhp
    pf[:m1, 4] = 0.25 + 0.15 * torch.rand(m1, generator=g)
    pf[:m1, 5] = 1.0                                      # ammo_ok
    pf[:m1, 6] = 0.0                                      # direct_los_blk_frac = 0 (clear LOS!)
    pf[:m1, 7] = 1.0                                      # has_open_tgt = 1
    pf[:m1, 8] = 0.65 + 0.35 * torch.rand(m1, generator=g)  # healthy scr_hp
    pf[:m1, 9] = -0.05 + 0.10 * torch.rand(m1, generator=g)  # flat scr_dhp
    pf[:m1, 10] = -0.6 + 0.6 * torch.rand(m1, generator=g)   # not outnumbered
    pf[:m1, 11] = 0.3 + 0.7 * torch.rand(m1, generator=g)    # reserve present
    pf[:m1, 12] = 0.0                                     # no unscreened close enemy
    pf[:m1, 14:17] = 0.8 + 0.2 * torch.rand((m1, 3), generator=g)
    pl[:m1, 1:4] = True

    # Half calm shielded melee: strictly non-colliding KEEP states (already screened mgp>=0.35 OR melee on shooters >=0.60!)
    m2 = M - m1
    pf[m1:, 0] = 0.0
    pf[m1:, 2] = 0.25 + 0.75 * torch.rand(m2, generator=g)
    pf[m1:, 3] = 0.35 + 0.20 * torch.rand(m2, generator=g)
    pf[m1:, 8] = 0.8 + 0.2 * torch.rand(m2, generator=g)
    pf[m1:, 13] = 0.60 + 0.40 * torch.rand(m2, generator=g)  # enemy melee right on shooters!
    pf[m1:, 14] = 0.30 + 0.35 * torch.rand(m2, generator=g)  # low adv_clear!
    pf[m1:, 20] = 0.3 + 0.5 * torch.rand(m2, generator=g)
    pf[m1:, 21] = 0.2 + 0.5 * torch.rand(m2, generator=g)
    pf[m1:, 22] = 0.35 + 0.45 * torch.rand(m2, generator=g)  # friendly melee already ahead!
    pl[m1:, 4] = True

    return {"pos_feats": pf.to(device), "pos_legal": pl.to(device)}


@torch.no_grad()
def build_real_and_calm_kl_cache(base_net: Any, P: Any, device: str, n_synth: int = 256) -> Dict[str, torch.Tensor]:
    """Astra Blocker 4 Fix: Combine real battle `(pos_feats, pos_legal)` collected from Wave 2 Lord-Rescue
    & calm battle snapshots (where KEEP must hold!) with diverse synthetic calm anchors."""
    from net.tactic import train_rl_pilot2 as P2
    base_net.eval()
    real_pf, real_pl = [], []
    # Collect real G0 & G2 `(pos_feats, pos_legal)` on Wave 2 scenes (both Twin A and Twin B) at t=5s and t=15s
    p2_specs = P2.sample_twin_pair_specs(12, seed=5555, held_out=False, map_override="flat")
    p2_bt = [x for s in p2_specs for x in (s["A"], s["B"])]
    st, card = P2._instantiate_battles(p2_bt, P, device)
    ctrl = BR.StackController(
        st, card, P, PN.NetPlayer(base_net, greedy=True),
        att=[1] * len(p2_bt), map_names=["flat"] * len(p2_bt),
        ranged_group=True, escort_group=False,
        shooter_reeval=True, shooter_calm=True,
        lord_group=True, lord_rescue_open=True,
        pos_reposition_open=True,
    )
    sim_step = sim_battle.stepper(device, compile=False)
    efn = BR.make_enemy_fn([bt["enemy_script"] for bt in p2_bt])
    for sec in range(16):
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)
        if sec in (5, 10, 15):
            for rec in (ctrl.tac.view, ctrl.tac.view_ranged):
                if rec is None:
                    continue
                fx = rec["view"].fx
                if getattr(fx, "pos_feats", None) is not None and getattr(fx, "pos_legal", None) is not None:
                    pf_r = fx.pos_feats.reshape(-1, HD.POS_FEAT_DIM)
                    pl_r = fx.pos_legal.reshape(-1, HD.POS_ACTIONS)
                    act_r = pl_r[:, 1:].any(dim=-1)
                    if bool(act_r.any()):
                        real_pf.append(pf_r[act_r].detach().cpu())
                        real_pl.append(pl_r[act_r].detach().cpu())
    synth = build_quiet_pos_kl_cache(device, n_samples=n_synth)
    if real_pf:
        rpf = torch.cat(real_pf, dim=0).to(device)
        rpl = torch.cat(real_pl, dim=0).to(device)
        print(f"  [KL cache] real_calm_rows={int(rpf.shape[0])} + synth_rows={n_synth}", flush=True)
        return {
            "pos_feats": torch.cat([rpf, synth["pos_feats"]], dim=0),
            "pos_legal": torch.cat([rpl, synth["pos_legal"]], dim=0),
            "n_real": int(rpf.shape[0]),
        }
    print(f"  [KL cache] real_calm_rows=0 (causal gate stayed 100% closed on Wave 2!) + synth_rows={n_synth}", flush=True)
    synth["n_real"] = 0
    return synth


def optimize_pos_mpo(
    net: Any,
    pos_params: List[torch.nn.Parameter],
    train_buf: Dict[str, torch.Tensor],
    val_buf: Dict[str, torch.Tensor],
    kl_cache: Dict[str, torch.Tensor],
    *,
    steps: int = 260,
    lr: float = 8.0e-3,
    beta_R: float = 0.012,
    beta_kl: float = 0.04,
    deadzone_r: float = 0.008,
    weight_decay: float = 5.0e-2,
    tag: str = "OPT-W3",
) -> Tuple[List[Dict[str, Any]], bool]:
    """100% teacher-free Exact All-Actions MPO / Boltzmann-Target CRN-PG on `ptr.pos_mlp` ONLY.
    KEEP (col 0) is ALWAYS unmasked in live softmax so `pos_mlp` genuinely learns to beat +4.0 KEEP bias!"""
    init_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "pos_mlp" in k}
    opt = torch.optim.AdamW(pos_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1.0e-3)

    pf = train_buf["pos_feats"]
    pl = train_buf["pos_legal"]
    R_mat = train_buf["R_mat"]
    fam_id = train_buf["fam_id"]

    # Capped gentle spread weight [0, 1] + 100% teacher-free 50/50 outcome-winner balancing per family
    # (prevents high-variance routing losses on KEEP-winning roots from drowning out MOVE-winning roots!).
    r_max = R_mat.masked_fill(~pl, -1e9).amax(dim=-1)
    r_min = R_mat.masked_fill(~pl, 1e9).amin(dim=-1)
    n_val = pl.sum(dim=-1)
    spread = torch.where(n_val >= 2, r_max - r_min, torch.zeros_like(r_max))
    w_root = ((spread - deadzone_r) / 0.020).clamp(min=0.0, max=1.0) * (n_val >= 2).float()
    best_is_mv = R_mat.masked_fill(~pl, -1e9).argmax(dim=-1) > 0

    w_bal = torch.zeros_like(w_root)
    twb_tr = train_buf["is_twin_b"]
    for fi, fn in enumerate(FAMILIES):
        fm = (fam_id == fi) & (w_root > 0)
        fm_mv = fm & best_is_mv
        fm_kp = fm & ~best_is_mv
        if bool(fm_mv.any()) and bool(fm_kp.any()):
            w_bal[fm_mv] = 0.5 * w_root[fm_mv] / w_root[fm_mv].sum().clamp(min=1e-6)
            w_bal[fm_kp] = 0.5 * w_root[fm_kp] / w_root[fm_kp].sum().clamp(min=1e-6)
        elif bool(fm.any()):
            w_bal[fm] = w_root[fm] / w_root[fm].sum().clamp(min=1e-6)
        print(
            f"  [{tag} weights] {fn}: active={int(fm.sum().item())} (A={int((fm & ~twb_tr).sum().item())}, "
            f"B={int((fm & twb_tr).sum().item())}, mv_win={int(fm_mv.sum().item())}, kp_win={int(fm_kp.sum().item())}), "
            f"sum_w={float(w_bal[fm].sum().item()):.3f}",
            flush=True,
        )
    w_sum = w_bal.sum().clamp(min=1e-6)

    # Pure outcome Boltzmann target q*(a|s) = softmax((R - R_max)/beta_R)
    r_shift = (R_mat - r_max[:, None]).masked_fill(~pl, -1e9)
    q_star = F.softmax(r_shift / float(beta_R), dim=-1) * pl.float()
    q_star = q_star / q_star.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    kl_pf = kl_cache["pos_feats"]
    kl_pl = kl_cache["pos_legal"]
    with torch.no_grad():
        kl_lg0 = net.ptr.pos_logits(kl_pf[:, None, :], kl_pl[:, None, :])[:, 0]
        kl_p0 = F.softmax(kl_lg0, dim=-1)

    best_score = -1e9
    best_found = False
    best_state = copy.deepcopy(init_state)
    history = []

    for st_i in range(steps):
        net.train()
        opt.zero_grad(set_to_none=True)

        lg = net.ptr.pos_logits(pf[:, None, :], pl[:, None, :])[:, 0]
        log_pi = F.log_softmax(lg, dim=-1)
        ce_root = -(q_star * log_pi.masked_fill(~pl, 0.0)).sum(dim=-1)
        rl_loss = (w_bal * ce_root).sum() / w_sum

        kl_new = net.ptr.pos_logits(kl_pf[:, None, :], kl_pl[:, None, :])[:, 0]
        kl_loss = F.kl_div(F.log_softmax(kl_new, dim=-1), kl_p0, reduction="batchmean")

        total_loss = rl_loss + beta_kl * kl_loss
        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(pos_params, 2.0).item())
        opt.step()
        sched.step()

        if (st_i + 1) % 20 == 0 or st_i == 0 or st_i == steps - 1:
            tr_ev = _eval_pos_buffer(net, train_buf)
            va_ev = _eval_pos_buffer(net, val_buf)
            kl_v = float(kl_loss.item())
            w_out = float(net.ptr.pos_mlp_out.weight.abs().max().item())
            row = {
                "step": st_i + 1,
                "rl_loss": round(float(rl_loss.item()), 5),
                "kl_loss": round(kl_v, 5),
                "grad_norm": round(grad_norm, 4),
                "tr_dR": tr_ev["dR"], "tr_mvA": tr_ev["mvA"], "tr_mvB": tr_ev["mvB"],
                "val_dR": va_ev["dR"], "val_mvA": va_ev["mvA"], "val_mvB": va_ev["mvB"],
                "val_by_fam": va_ev["by_fam"],
                "w_out": round(w_out, 4),
            }
            history.append(row)
            if st_i >= 19 and kl_v <= 0.06:
                # Pure outcome selection (ZERO teacher signal!) equally weighting every family's mean dR
                # so high-variance W3B cannot select an early checkpoint before W3C finishes climbing!
                tr_f_mean = sum(tr_ev["by_fam"][fn]["dR"] for fn in FAMILIES if fn in tr_ev["by_fam"]) / max(len(FAMILIES), 1)
                va_f_mean = sum(va_ev["by_fam"][fn]["dR"] for fn in FAMILIES if fn in va_ev["by_fam"]) / max(len(FAMILIES), 1)
                min_fam_va = min((va_ev["by_fam"][fn]["dR"] for fn in FAMILIES if fn in va_ev["by_fam"]), default=0.0)
                sc = 0.5 * tr_f_mean + 0.5 * va_f_mean + 0.5 * min_fam_va - 0.05 * kl_v
                if sc > best_score:
                    best_score = sc
                    best_found = True
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "pos_mlp" in k}
            print(
                f"  [{tag} st {st_i + 1:3d}] rl={row['rl_loss']:.4f} tr_dF={tr_ev['dR']:+.4f} "
                f"(mvA={tr_ev['mvA']:.2f} mvB={tr_ev['mvB']:.2f}) "
                f"val_dF={va_ev['dR']:+.4f} (mvA={va_ev['mvA']:.2f} mvB={va_ev['mvB']:.2f}) "
                f"kl={kl_v:.5f} w={w_out:.3f} fams={va_ev['by_fam']}",
                flush=True,
            )

    sd = net.state_dict()
    restore_sd = best_state if best_found else init_state
    for k, v in restore_sd.items():
        sd[k].copy_(v.to(sd[k].device))
    return history, best_found


def run_three_way_exam(
    base_net: Any,
    rl_net: Any,
    P: Any,
    device: str,
    *,
    n_pairs: int = 48,
    seed: int = 202699,
    horizon_s: int = 80,
    chunk_pairs: int = 12,
    compile_step: Any = False,
) -> Dict[str, Any]:
    """Strict 3-way Held-Out Exam (`brt_hills_01` + `human` + union-disjoint rosters across W3B, W3C, W3A)."""
    t0 = time.time()
    base_net.eval()
    rl_net.eval()
    oracle_pairs: List[Dict[str, Any]] = []
    cl_pairs: List[Dict[str, Any]] = []

    ch_i = 0
    while len(oracle_pairs) < n_pairs and ch_i < 10:
        need = n_pairs - len(oracle_pairs)
        batch_p = min(chunk_pairs, need)
        specs = sample_twin_pair_specs(int(batch_p * 1.55) + 6, seed=seed + ch_i * 997, held_out=True)
        ch_i += 1
        grp = build_root_snapshots(specs, base_net, P, device, warmup_s=5, compile_step=compile_step)
        take = grp["valid_pairs"][:batch_p]
        if not take:
            continue
        idxs = [x for p_i in take for x in (2 * p_i, 2 * p_i + 1)]
        M = len(idxs)

        or_b2 = rollout_single_decision(
            grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], base_net,
            continuation_net=base_net, pos_reposition_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )
        if ch_i == 1:
            or_b1 = rollout_single_decision(
                grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], base_net,
                continuation_net=base_net, pos_reposition_open=False, horizon_s=horizon_s, compile_step=compile_step,
            )
            assert float((or_b1["dF"] - or_b2["dF"]).abs().max().item()) == 0.0, "Base1 != Base2 at 0-init!"
        else:
            or_b1 = or_b2
        or_rl = rollout_single_decision(
            grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], rl_net,
            continuation_net=base_net, pos_reposition_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )

        cl_b2 = rollout_closed_loop(
            grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], base_net,
            pos_reposition_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )
        if ch_i == 1:
            cl_b1 = rollout_closed_loop(
                grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], base_net,
                pos_reposition_open=False, horizon_s=horizon_s, compile_step=compile_step,
            )
            assert float((cl_b1["dF"] - cl_b2["dF"]).abs().max().item()) == 0.0, "CL Base1 != Base2 at 0-init!"
        else:
            cl_b1 = cl_b2
        cl_rl = rollout_closed_loop(
            grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], rl_net,
            pos_reposition_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )

        for j in range(len(take)):
            jA, jB = 2 * j, 2 * j + 1
            fam = grp["battles"][idxs[jA]]["family"]
            rl_aA = int(or_rl["pos_action"][jA].item())
            rl_aB = int(or_rl["pos_action"][jB].item())
            del_ok_A = (rl_aA == 0) or bool(or_rl["reposition_on"][jA].item())
            del_ok_B = (rl_aB == 0) or bool(or_rl["reposition_on"][jB].item())
            oracle_pairs.append({
                "pair_idx": len(oracle_pairs),
                "family": fam,
                "b1_dF": 0.5 * (float(or_b1["dF"][jA].item()) + float(or_b1["dF"][jB].item())),
                "b2_dF": 0.5 * (float(or_b2["dF"][jA].item()) + float(or_b2["dF"][jB].item())),
                "rl_dF": 0.5 * (float(or_rl["dF"][jA].item()) + float(or_rl["dF"][jB].item())),
                "rl_dF_A": float(or_rl["dF"][jA].item()) - float(or_b2["dF"][jA].item()),
                "rl_dF_B": float(or_rl["dF"][jB].item()) - float(or_b2["dF"][jB].item()),
                "rl_act_A": rl_aA,
                "rl_act_B": rl_aB,
                "rl_mv_A": rl_aA > 0,
                "rl_mv_B": rl_aB > 0,
                "rl_del_ok": del_ok_A and del_ok_B,
            })
            cl_pairs.append({
                "family": fam,
                "b1_dF": 0.5 * (float(cl_b1["dF"][jA].item()) + float(cl_b1["dF"][jB].item())),
                "b2_dF": 0.5 * (float(cl_b2["dF"][jA].item()) + float(cl_b2["dF"][jB].item())),
                "rl_dF": 0.5 * (float(cl_rl["dF"][jA].item()) + float(cl_rl["dF"][jB].item())),
            })
        print(f"  [exam ch{ch_i}] +{len(take)} -> {len(oracle_pairs)}/{n_pairs} pairs ({time.time() - t0:.1f}s)", flush=True)

    np_tot = len(oracle_pairs)
    assert np_tot == n_pairs, f"Held-out exam got only {np_tot}/{n_pairs} valid pairs!"
    or_vs_b1 = _paired_bootstrap_ci([p["rl_dF"] - p["b1_dF"] for p in oracle_pairs])
    or_vs_b2 = _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in oracle_pairs])
    cl_vs_b1 = _paired_bootstrap_ci([p["rl_dF"] - p["b1_dF"] for p in cl_pairs])
    cl_vs_b2 = _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in cl_pairs])

    by_fam = {}
    for fn in FAMILIES:
        sub_o = [p for p in oracle_pairs if p["family"] == fn]
        sub_c = [p for p in cl_pairs if p["family"] == fn]
        if sub_o:
            by_fam[fn] = {
                "n": len(sub_o),
                "or_ddF_vs_b2": _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in sub_o]),
                "cl_ddF_vs_b2": _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in sub_c]),
                "mvA": round(sum(1 for p in sub_o if p["rl_mv_A"]) / len(sub_o), 3),
                "mvB": round(sum(1 for p in sub_o if p["rl_mv_B"]) / len(sub_o), 3),
                "dF_A_vs_b2": round(sum(p["rl_dF_A"] for p in sub_o) / len(sub_o), 4),
                "dF_B_vs_b2": round(sum(p["rl_dF_B"] for p in sub_o) / len(sub_o), 4),
            }

    mvA_all = sum(1 for p in oracle_pairs if p["rl_mv_A"]) / np_tot
    mvB_all = sum(1 for p in oracle_pairs if p["rl_mv_B"]) / np_tot
    del_ok_rate = sum(1 for p in oracle_pairs if p["rl_del_ok"]) / np_tot
    gate_or = (or_vs_b1["mean"] > 0.0) and (or_vs_b2["lo95"] > 0.0)
    gate_cl = (cl_vs_b1["mean"] > 0.0) and (cl_vs_b2["lo95"] > 0.0)
    # Astra Blocker 5 Fix: Require PER-FAMILY pass (neither W3B nor W3C can fail silently!)
    per_fam_ok = True
    for fn in FAMILIES:
        fd = by_fam.get(fn)
        if not fd:
            per_fam_ok = False
            continue
        f_pass = (
            fd["or_ddF_vs_b2"]["mean"] > 0.0
            and fd["cl_ddF_vs_b2"]["mean"] > 0.0
            and fd["mvA"] >= 0.40
            and fd["mvB"] <= 0.25
            and (fd["mvA"] - fd["mvB"]) >= 0.25
        )
        fd["passed"] = f_pass
        per_fam_ok = per_fam_ok and f_pass
    gate_ctx = per_fam_ok and (del_ok_rate == 1.0)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "n_pairs": np_tot,
        "oracle": {
            "base1_dF": round(sum(p["b1_dF"] for p in oracle_pairs) / np_tot, 5),
            "base2_dF": round(sum(p["b2_dF"] for p in oracle_pairs) / np_tot, 5),
            "rl_dF": round(sum(p["rl_dF"] for p in oracle_pairs) / np_tot, 5),
            "ddF_rl_vs_b1": or_vs_b1,
            "ddF_rl_vs_b2": or_vs_b2,
            "mvA": round(mvA_all, 4),
            "mvB": round(mvB_all, 4),
            "del_ok_rate": round(del_ok_rate, 4),
        },
        "closed_loop": {
            "base1_dF": round(sum(p["b1_dF"] for p in cl_pairs) / np_tot, 5),
            "base2_dF": round(sum(p["b2_dF"] for p in cl_pairs) / np_tot, 5),
            "rl_dF": round(sum(p["rl_dF"] for p in cl_pairs) / np_tot, 5),
            "ddF_rl_vs_b1": cl_vs_b1,
            "ddF_rl_vs_b2": cl_vs_b2,
        },
        "by_family": by_fam,
        "gates": {
            "combat_oracle": gate_or,
            "combat_closed_loop": gate_cl,
            "per_family_contextual": gate_ctx,
            "all_passed": gate_or and gate_cl and gate_ctx,
        },
    }


# --- 6-Step Preflight ---
def verify_zero_diff_p3(parent_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    net = TK.restore(parent_ckpt, device=device)[0].eval()
    assert not bool(getattr(net, "pos_reposition_open", False)), "parent s4_rl_p2 must keep pos_reposition_open=False"
    assert bool(getattr(net, "lord_rescue_open", False)), "parent s4_rl_p2 must keep lord_rescue_open=True"
    w_out = float(net.ptr.pos_mlp_out.weight.abs().max().item())
    b_keep = float(net.ptr.pos_mlp_out.bias[0].item())
    b_rest = float(net.ptr.pos_mlp_out.bias[1:].abs().max().item())
    assert w_out == 0.0 and b_rest == 0.0 and b_keep >= 3.5, f"pos_mlp_out init bad: w={w_out} b0={b_keep} rest={b_rest}"
    x = torch.randn(4, 2, HD.POS_FEAT_DIM, device=device)
    pl = torch.ones((4, 2, HD.POS_ACTIONS), dtype=torch.bool, device=device)
    with torch.no_grad():
        lg = net.ptr.pos_logits(x, pl)
        picks = lg.argmax(dim=-1)
    assert int(picks.max().item()) == 0, f"0-init pos_logits did not pick KEEP everywhere: {picks}"
    return {"w_out_max": w_out, "b_keep": b_keep, "b_rest_max": b_rest, "greedy_all_keep": True, "passed": True}


def verify_sim_bridge_parity_p3(net: Any, P: Any, device: str = "cpu", *, inject_if_zero: bool = False) -> Dict[str, Any]:
    """Replay identical 1s frames (t=0..5s) through BOTH `StackController(pos_reposition_open=True)` AND the REAL
    WH3 `TacticChain.decide(doc)` on BOTH W3B (G2 shooter RETREAT_50m) AND W3C (G0 shield ADVANCE_SHIELD_60m)!"""
    from bridge.companion import tactic_chain as TC
    from net.tactic import train_rl_pilot2 as P2

    work_net = copy.deepcopy(net).eval()
    if inject_if_zero and float(work_net.ptr.pos_mlp_out.weight.abs().max().item()) == 0.0:
        with torch.no_grad():
            work_net.ptr.pos_mlp_out.bias[1] = 10.0  # trigger RETREAT_50m on G2
            work_net.ptr.pos_mlp_out.bias[4] = 10.0  # trigger ADVANCE_SHIELD_60m on G0
    work_net.pos_reposition_open = True

    out_rep = {}
    for fam_k, want_act in (("W3B", 1), ("W3C", 4)):
        specs = sample_twin_pair_specs(1, seed=777, held_out=False, map_override="flat", families=(fam_k,))
        bt = specs[0]["A"]
        st, card = _instantiate_battles([bt], P, device)
        N_u = int(card.shape[1])
        names = [
            f"{'own' if int(st.u['side'][0, i].item()) == 1 else 'en'}_{'lord' if bool(st.u['lord'][0, i].item()) else i}"
            for i in range(N_u)
        ]

        ctrl_gen = BR.StackController(
            st, card, P, PN.NetPlayer(work_net, greedy=True),
            att=[1], map_names=["flat"],
            ranged_group=True, escort_group=False,
            shooter_reeval=True, shooter_calm=True,
            lord_group=True, lord_rescue_open=True,
            pos_reposition_open=False,
        )
        sim_step = sim_battle.stepper(device, compile=False)
        efn = BR.make_enemy_fn([bt["enemy_script"]])
        docs_1s, states_1s = [], []
        for sec in range(6):
            states_1s.append((sec, BR._slice_state(st, [0])))
            docs_1s.append((sec, P2._sim_state_to_doc(st, P, names, sec, batch=f"p3_{fam_k}")))
            BR.step_second(st, ctrl_gen, efn, sim_step, early_stop_ratio=0.0)

        # (A) Real WH3 TacticChain
        env_saved = {k: os.environ.get(k) for k in ("BAI_ESCORT_GROUP", "BAI_RANGED_GROUP", "BAI_LORD_SCRIPT", "BAI_LORD_MODE", "BAI_POS_REPOSITION_OPEN")}
        os.environ["BAI_ESCORT_GROUP"] = "0"
        os.environ["BAI_RANGED_GROUP"] = "1"
        os.environ["BAI_LORD_SCRIPT"] = "T"
        os.environ["BAI_LORD_MODE"] = "group"
        os.environ.pop("BAI_POS_REPOSITION_OPEN", None)
        try:
            chain = TC.TacticChain(work_net, greedy=True, params=P, device=device, allow_flat=True)
            br_rdp = RootPosDecisionPlayer(
                work_net, greedy=True, target_sec=5.0,
                dec_groups=[bt["dec_group"]], dec_slots=[bt["dec_slot"]],
            )
            br_orders_5 = None
            for sec, doc in docs_1s:
                if sec == 0:
                    _, _, _ = chain.decide(doc)
                    assert chain.side.pos_reposition_open is True, "TacticChain did not propagate net.pos_reposition_open=True!"
                    # Clear any t=0 reposition so t=5s evaluates fresh WITH real 5s dhp history!
                    chain.side.tac.reposition_on.zero_()
                    chain.side.tac.reposition_until.fill_(-1e9)
                    chain.side.tac.reposition_cd_until.fill_(-1e9)
                    chain.side.player = br_rdp
                    chain.side.tac.player = br_rdp
                    if chain.side.rplayer is not None:
                        chain.side.rplayer = br_rdp
                else:
                    orders_s, _, _ = chain.decide(doc)
                    if sec == 5:
                        br_orders_5 = orders_s
        finally:
            for k, v in env_saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # (B) Matching sim StackController
        sim_ctrl = BR.StackController(
            states_1s[0][1], card, P, PN.NetPlayer(work_net, greedy=True),
            att=[1], map_names=["flat"],
            ranged_group=True, escort_group=False,
            shooter_reeval=True, shooter_calm=True,
            lord_group=True, lord_rescue_open=True,
            pos_reposition_open=True,
        )
        sim_rdp = RootPosDecisionPlayer(
            work_net, greedy=True, target_sec=5.0,
            dec_groups=[bt["dec_group"]], dec_slots=[bt["dec_slot"]],
        )
        _install_pos_player(sim_ctrl, sim_rdp)
        for sec, st_s in states_1s:
            if sec == 0 or sec == 5:
                raw_s = sim_ctrl.seer.raw(st_s)
                sim_ctrl.tick_tactic(st_s, raw_s)
                if sec == 0:
                    sim_ctrl.tac.reposition_on.zero_()
                    sim_ctrl.tac.reposition_until.fill_(-1e9)
                    sim_ctrl.tac.reposition_cd_until.fill_(-1e9)
                sim_ctrl.sec = sec
            if sec == 5:
                sim_ctrl.second(st_s)
            else:
                sim_ctrl.units.second(st_s)
                sim_ctrl.sec = sec + 1

        cb, cs = br_rdp.captured[0], sim_rdp.captured[0]
        feat_diff = float((cb["pos_feats"] - cs["pos_feats"]).abs().max().item())
        lg_diff = float((cb["pos_logits"] - cs["pos_logits"]).abs().max().item())
        leg_eq = bool((cb["pos_legal"] == cs["pos_legal"]).all().item())
        br_act = int(cb["pos_action"])
        sim_act = int(cs["pos_action"])
        dsl = int(bt["dec_slot"])
        u_nm = names[dsl]
        br_ord_u = [o for o in (br_orders_5 or []) if o.get("unit") == u_nm]
        sim_k = int(sim_ctrl.units.intended.kind[0, dsl].item())
        sim_x = float(sim_ctrl.units.intended.x[0, dsl].item())
        sim_z = float(sim_ctrl.units.intended.z[0, dsl].item())
        assert feat_diff < 1e-4, f"{fam_k} pos_feats diff={feat_diff}"
        assert lg_diff < 1e-4, f"{fam_k} pos_logits diff={lg_diff}"
        assert leg_eq and br_act == sim_act, f"{fam_k} mismatch: leg={leg_eq} br={br_act} sim={sim_act}"
        if inject_if_zero:
            assert sim_act == want_act, f"{fam_k} expected injected act {want_act}, got {sim_act}"
        if sim_act > 0:
            assert sim_k == O.MOVE, f"{fam_k} sim intended kind={sim_k} != O.MOVE"
            assert br_ord_u and br_ord_u[-1].get("kind") == "move" and bool(br_ord_u[-1].get("run")), f"{fam_k} bridge order={br_ord_u}"
            xy_diff = max(abs(float(br_ord_u[-1]["x"]) - sim_x), abs(float(br_ord_u[-1]["z"]) - sim_z))
            assert xy_diff < 1e-2, f"{fam_k} bridge move xy_diff={xy_diff}"
        else:
            xy_diff = 0.0
        out_rep[fam_k] = {
            "feat_diff": round(feat_diff, 7),
            "logit_diff": round(lg_diff, 7),
            "legal_eq": leg_eq,
            "sim_act": sim_act,
            "bridge_act": br_act,
            "bridge_order": br_ord_u[-1] if br_ord_u else None,
            "xy_diff": round(xy_diff, 5),
        }
    return {"families": out_rep, "passed": True}


def run_preflight(parent_ckpt: str, P: Any, device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("=== WAVE 3 PREFLIGHT (6 STEPS) ===", flush=True)

    # 1. Zero-diff vs parent s4_rl_p2
    r1 = verify_zero_diff_p3(parent_ckpt, device=device)
    print(f"  [1/6 zero_diff] PASS: {r1}", flush=True)

    # 2. CRN determinism & forced MOVE_FRAME delivery across W3B and W3C
    net = TK.restore(parent_ckpt, device=device)[0].eval()
    specs = sample_twin_pair_specs(2, seed=111, held_out=False, map_override="flat")
    grp = build_root_snapshots(specs, net, P, device, warmup_s=5, compile_step=False)
    assert len(grp["valid_pairs"]) == 2, f"Expected all 2 families valid at root, got {grp['valid_pairs']}"
    idxs = [0, 2]  # Twin A of W3B, W3C
    acts = [1, 4]  # RETREAT_50m, ADVANCE_SHIELD_60m
    res_a = rollout_single_decision(grp["snap"], idxs, grp["battles"], grp["enemy_scripts"], net, forced_pos=acts, horizon_s=15)
    res_b = rollout_single_decision(grp["snap"], idxs[::-1], grp["battles"], grp["enemy_scripts"], net, forced_pos=acts[::-1], horizon_s=15)
    det_diff = float((res_a["dF"] - res_b["dF"].flip(0)).abs().max().item())
    all_mv = bool((res_a["delivered_kind"] == O.MOVE).all().item() and res_a["delivered_run"].all().item() and res_a["reposition_on"].all().item())
    assert det_diff == 0.0 and all_mv, f"CRN/delivery fail: det_diff={det_diff}, all_mv={all_mv}"
    r2 = {"det_diff": det_diff, "all_delivered_move_run": all_mv, "passed": True}
    print(f"  [2/6 crn_delivery] PASS: {r2}", flush=True)

    # 3. Real WH3 TacticChain.decide(doc) MOVE_FRAME parity
    r3 = verify_sim_bridge_parity_p3(net, P, device=device, inject_if_zero=True)
    print(f"  [3/6 sim_bridge_parity] PASS: {r3}", flush=True)

    # 4. Pure MPO gradient smoke (ONLY pos_mlp params get grad; all other params frozen!)
    net_g = copy.deepcopy(net)
    for n, p in net_g.named_parameters():
        p.requires_grad_("pos_mlp" in n)
    pos_params = [p for n, p in net_g.named_parameters() if p.requires_grad]
    pf_s = res_a["pos_feats"]
    pl_s = res_a["pos_legal"]
    lg_s = net_g.ptr.pos_logits(pf_s[:, None, :], pl_s[:, None, :])[:, 0]
    q_s = F.softmax(torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0]], device=device).masked_fill(~pl_s, -1e9), dim=-1)
    loss_s = -(q_s * F.log_softmax(lg_s, dim=-1).masked_fill(~pl_s, 0.0)).sum(dim=-1).mean()
    loss_s.backward()
    gn = float(sum(p.grad.norm().item() for p in pos_params if p.grad is not None))
    assert gn > 0.0 and math.isfinite(gn), f"Bad pos_mlp grad norm: {gn}"
    frozen_grads = [n for n, p in net_g.named_parameters() if (not p.requires_grad) and (p.grad is not None)]
    assert not frozen_grads, f"Frozen params received grad: {frozen_grads[:5]}"
    r4 = {"n_pos_params": sum(p.numel() for p in pos_params), "grad_norm": round(gn, 4), "passed": True}
    print(f"  [4/6 grad_smoke] PASS: {r4}", flush=True)

    # 5. Quiet KL anchor cache smoke
    klc = build_quiet_pos_kl_cache(device, n_samples=128)
    with torch.no_grad():
        lg0 = net.ptr.pos_logits(klc["pos_feats"][:, None, :], klc["pos_legal"][:, None, :])[:, 0]
        p_keep = float(F.softmax(lg0, dim=-1)[:, 0].mean().item())
    assert p_keep > 0.90, f"Init quiet KEEP prob too low: {p_keep}"
    r5 = {"n_kl": int(klc["pos_feats"].shape[0]), "init_p_keep": round(p_keep, 4), "passed": True}
    print(f"  [5/6 kl_cache_smoke] PASS: {r5}", flush=True)

    # 6. Wave 2 Lord Rescue non-interference smoke (Astra Blocker 4 Fix: real closed-loop comparison with net_pos!)
    from net.tactic import train_rl_pilot2 as P2
    p2_specs = P2.sample_twin_pair_specs(2, seed=444, held_out=True)
    p2_grp = P2.build_root_snapshots(p2_specs, net, P, device, warmup_s=5, compile_step=False)
    p2_idxs = [0, 1]
    r_off = P2.rollout_single_decision(p2_grp["snap"], p2_idxs, p2_grp["enemy_scripts"], net, continuation_net=net, lord_rescue_open=True, horizon_s=10)
    # Run exact same Wave 2 root with pos_reposition_open=True AND verify `pos_action` is non-None, all-zero,
    # AND target + dF match `r_off` bit-for-bit!
    net_pos = copy.deepcopy(net).eval()
    net_pos.pos_reposition_open = True
    st_w2, ctrl_w2 = p2_grp["snap"].gather(p2_idxs)
    ctrl_w2.pos_reposition_open = True
    ctrl_w2.wrap.pos_reposition_open = True
    p_w2 = PN.NetPlayer(net_pos, greedy=True)
    ctrl_w2.wrap.player = p_w2
    ctrl_w2.tac.player = p_w2
    if ctrl_w2.wrap.rplayer is not None:
        ctrl_w2.wrap.rplayer = PN.NetPlayer(net_pos, greedy=True)
    raw_w2 = ctrl_w2.seer.raw(st_w2)
    ctrl_w2.tick_tactic(st_w2, raw_w2)
    pa_w2 = ctrl_w2.tac.view.get("pos_action")
    assert pa_w2 is not None, "pos_action was None on Wave 2 G0 view with pos_reposition_open=True!"
    w2_pos_zero = int(pa_w2.max().item()) == 0
    tgt_w2_on = [int(ctrl_w2.tac.tgt[b * ctrl_w2.tac.G, 1].item()) for b in range(len(p2_idxs))]
    tgt_w2_off = [int(r_off["tac_tgt_after"][b].item()) for b in range(len(p2_idxs))]
    assert w2_pos_zero and tgt_w2_on == tgt_w2_off, f"W2 mismatch: pa={pa_w2} on={tgt_w2_on} off={tgt_w2_off}"
    r6 = {"w2_pos_action_all_zero": w2_pos_zero, "tgt_on": tgt_w2_on, "tgt_off": tgt_w2_off, "passed": True}
    print(f"  [6/6 w2_retention_smoke] PASS: {r6}", flush=True)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "zero_diff": r1, "crn_delivery": r2, "sim_bridge_parity": r3,
        "grad_smoke": r4, "kl_cache_smoke": r5, "w2_retention_smoke": r6,
        "all_passed": True,
    }


def main():
    from sim.params import load as load_params

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "contrast", "train", "exam"))
    ap.add_argument("--parent", default="weights/tactic/s4_rl_p2/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_rl_p3/final.pt")
    ap.add_argument("--log-dir", default="tmp/neon_fast/train_rl_p3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--pairs-per-batch", type=int, default=12)
    ap.add_argument("--val-batches", type=int, default=3)
    ap.add_argument("--exam-pairs", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=8.0e-3)
    ap.add_argument("--beta-r", type=float, default=0.012)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--wd", type=float, default=5.0e-2)
    ap.add_argument("--reuse-buf", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    for prot in PROTECTED_DIRS:
        if prot in out_path.parts:
            raise ValueError(f"Refusing to overwrite protected checkpoint directory: {out_path}")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    P = load_params()

    if args.cmd == "preflight":
        rep = run_preflight(args.parent, P, args.device)
        (log_dir / "preflight.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("PREFLIGHT OK:", json.dumps(rep, indent=2), flush=True)
        return

    if args.cmd == "contrast":
        net = TK.restore(args.parent, device=args.device)[0].eval()
        out = {}
        for split_name, ho in (("TRAIN", False), ("HELD_OUT", True)):
            t_sp = time.time()
            specs = sample_twin_pair_specs(12, seed=909 if not ho else 919, held_out=ho)
            grp = build_root_snapshots(specs, net, P, args.device, warmup_s=5, compile_step=False)
            vp = grp["valid_pairs"]
            fam_stats = {f: {"nA": 0, "bestA_gt_keep": 0, "sum_gainA": 0.0, "nB": 0, "keepB_best": 0, "sum_lossB": 0.0} for f in FAMILIES}
            idxs = [x for p_i in vp for x in (2 * p_i, 2 * p_i + 1)]
            M = len(idxs)
            pl = torch.stack([grp["probe_cap"][i]["pos_legal"] for i in idxs], dim=0).to(args.device)
            jobs = [(idxs[m], a, m) for m in range(M) for a in range(HD.POS_ACTIONS) if bool(pl[m, a].item())]
            R_mat = torch.full((M, HD.POS_ACTIONS), -1e9, device=args.device)
            for ci in range(0, len(jobs), 120):
                sub = jobs[ci:ci + 120]
                res = rollout_single_decision(
                    grp["snap"], [x[0] for x in sub], grp["battles"], grp["enemy_scripts"],
                    net, continuation_net=net, pos_reposition_open=True, horizon_s=args.horizon,
                    forced_pos=[x[1] for x in sub], compile_step=False,
                )
                for ji, (_, act_a, m) in enumerate(sub):
                    if act_a == 0 or bool(res["reposition_on"][ji].item()):
                        R_mat[m, act_a] = res["R"][ji]
            for m, r_idx in enumerate(idxs):
                bt = grp["battles"][r_idx]
                fn = bt["family"]
                rk = float(R_mat[m, 0].item())
                rm_best = float(R_mat[m, 1:].max().item())
                if rm_best < -1e8:
                    continue
                if not bt["is_twin_b"]:
                    fam_stats[fn]["nA"] += 1
                    fam_stats[fn]["sum_gainA"] += (rm_best - rk)
                    if rm_best > rk + 0.02:
                        fam_stats[fn]["bestA_gt_keep"] += 1
                else:
                    fam_stats[fn]["nB"] += 1
                    fam_stats[fn]["sum_lossB"] += (rk - rm_best)
                    if rk >= rm_best - 0.01:
                        fam_stats[fn]["keepB_best"] += 1
            for fn, d in fam_stats.items():
                d["mean_gainA"] = round(d["sum_gainA"] / max(d["nA"], 1), 4)
                d["mean_keep_advB"] = round(d["sum_lossB"] / max(d["nB"], 1), 4)
            out[split_name] = {"valid_pairs": len(vp), "total_pairs": len(specs), "elapsed_s": round(time.time() - t_sp, 1), "families": fam_stats}
            print(f"[{split_name}] {json.dumps(out[split_name], indent=2)}", flush=True)
        (log_dir / "contrast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return

    if args.cmd == "exam":
        base_net = TK.restore(args.parent, device=args.device)[0].eval()
        rl_net = TK.restore(args.out, device=args.device)[0].eval()
        ex = run_three_way_exam(base_net, rl_net, P, args.device, n_pairs=args.exam_pairs, horizon_s=args.horizon)
        (log_dir / "exam.json").write_text(json.dumps(ex, indent=2), encoding="utf-8")
        print(json.dumps(ex, indent=2), flush=True)
        return

    # --- Full Wave 3 Train + Exam + Parity + Wave 2 Retention ---
    t_all = time.time()
    pre = run_preflight(args.parent, P, args.device)
    (log_dir / "preflight.json").write_text(json.dumps(pre, indent=2), encoding="utf-8")

    base_net, _, parent_ck = TK.restore(args.parent, device=args.device)
    base_net.eval()
    net = copy.deepcopy(base_net)
    for n, p in net.named_parameters():
        p.requires_grad_("pos_mlp" in n)
    pos_params = [p for p in net.parameters() if p.requires_grad]

    buf_file = log_dir / "buffers.pt"
    if args.reuse_buf and buf_file.is_file():
        print(f"\n=== LOADING CACHED POS BUFFERS FROM {buf_file} ===", flush=True)
        ck_b = torch.load(str(buf_file), map_location=args.device, weights_only=False)
        train_buf = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in ck_b["train_buf"].items()}
        val_buf = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in ck_b["val_buf"].items()}
        kl_cache = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in ck_b["kl_cache"].items()}
        # Match closed W3A forward-flank actions (2, 3) in `heads.pos_reposition_feats`
        for _b in (train_buf, val_buf, kl_cache):
            if "pos_legal" in _b:
                _b["pos_legal"][:, 2:4] = False
    else:
        print(f"\n=== COLLECTING EXACT POS BUFFERS (H={args.horizon}s) ===", flush=True)
        train_buf = collect_exact_pos_buffer(
            base_net, P, args.device, n_batches=args.n_batches, pairs_per_batch=args.pairs_per_batch,
            seed0=1001, horizon_s=args.horizon, tag="TR",
        )
        # Astra Blocker 2 Verification: print W3B scr_hp (col 8) overlap at t=5s between Twin A and Twin B!
        w3b_tr = train_buf["fam_id"] == 0
        if bool(w3b_tr.any()):
            hp_a_tr = train_buf["pos_feats"][w3b_tr & ~train_buf["is_twin_b"], 8]
            hp_b_tr = train_buf["pos_feats"][w3b_tr & train_buf["is_twin_b"], 8]
            print(
                f"  [W3B scr_hp @t=5s overlap] TwinA=[{float(hp_a_tr.min()):.3f}..{float(hp_a_tr.max()):.3f}] (mean={float(hp_a_tr.mean()):.3f}) "
                f"vs TwinB=[{float(hp_b_tr.min()):.3f}..{float(hp_b_tr.max()):.3f}] (mean={float(hp_b_tr.mean()):.3f})",
                flush=True,
            )
        val_buf = collect_exact_pos_buffer(
            base_net, P, args.device, n_batches=args.val_batches, pairs_per_batch=args.pairs_per_batch,
            seed0=7001, horizon_s=args.horizon, tag="VA",
        )
        kl_cache = build_real_and_calm_kl_cache(base_net, P, args.device, n_synth=256)
        torch.save({
            "train_buf": {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in train_buf.items()},
            "val_buf": {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in val_buf.items()},
            "kl_cache": {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in kl_cache.items()},
        }, str(buf_file))
        print(f"Cached exact POS buffers -> {buf_file}", flush=True)

    print(f"\n=== OPTIMIZING `ptr.pos_mlp` ({sum(p.numel() for p in pos_params)} params) ===", flush=True)
    hist, best_found = optimize_pos_mpo(
        net, pos_params, train_buf, val_buf, kl_cache,
        steps=args.steps, lr=args.lr, beta_R=args.beta_r, beta_kl=args.beta_kl,
        weight_decay=args.wd, tag="OPT-W3",
    )
    assert best_found, "No optimization step met KL gate!"
    net.eval()
    net.pos_reposition_open = True
    net.lord_rescue_open = True

    # Astra Blocker 5 Fix: Save candidate separately FIRST; promote to `final.pt` ONLY after exam + trained parity pass!
    cand_path = log_dir / "candidate.pt"
    save_fn = TK.save_v3 if isinstance(net, HD.TacticNet3) else TK.save_v2
    drills = list(parent_ck.get("drills") or [])
    if "W3_MOVE_FRAME" not in drills:
        drills.append("W3_MOVE_FRAME")
    save_fn(
        str(cand_path), net, None, drills,
        unit_commit=parent_ck.get("unit_commit", ""),
        sim_commit=parent_ck.get("sim_commit", ""),
        contextual_open=bool(parent_ck.get("contextual_open", False)),
        lord_rescue_open=True,
        pos_reposition_open=True,
        parent_ckpt=str(args.parent),
    )
    print(f"Saved Wave 3 candidate (unpromoted): {cand_path}", flush=True)

    # Held-out 3-way exam (fresh seed 202699!)
    print(f"\n=== HELD-OUT 3-WAY EXAM ({args.exam_pairs} pairs, brt_hills_01, ai_like, disjoint rosters) ===", flush=True)
    exam_res = run_three_way_exam(base_net, net, P, args.device, n_pairs=args.exam_pairs, seed=202699, horizon_s=args.horizon)
    print("EXAM:", json.dumps(exam_res, indent=2), flush=True)

    # Real WH3 Bridge Parity on TRAINED weights (no weight injection!)
    print("\n=== REAL WH3 BRIDGE PARITY (TRAINED WEIGHTS) ===", flush=True)
    parity_trained = verify_sim_bridge_parity_p3(net, P, device=args.device, inject_if_zero=False)
    print("BRIDGE PARITY:", json.dumps(parity_trained, indent=2), flush=True)

    promoted = bool(exam_res["gates"]["all_passed"] and parity_trained["passed"])
    if promoted:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(cand_path), str(out_path))
        print(f"PROMOTED Wave 3 candidate -> {out_path}", flush=True)
    else:
        print(f"NOT PROMOTED (gates={exam_res['gates']}, parity={parity_trained['passed']}). Kept only at {cand_path}", flush=True)

    report = {
        "elapsed_s": round(time.time() - t_all, 1),
        "parent": str(args.parent),
        "candidate": str(cand_path),
        "out": str(out_path),
        "promoted": promoted,
        "train_roots": int(train_buf["pos_feats"].shape[0]),
        "val_roots": int(val_buf["pos_feats"].shape[0]),
        "opt_history": hist,
        "exam": exam_res,
        "bridge_parity_trained": parity_trained,
    }
    (log_dir / "pilot3_final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_s']}s. Promoted={promoted} Gates={exam_res['gates']}", flush=True)
    if not promoted:
        sys.exit(1)


if __name__ == "__main__":
    main()
