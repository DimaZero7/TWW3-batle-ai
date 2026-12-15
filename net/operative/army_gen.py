"""Stage-4 Diverse Army Generator (40 valid Empire & Skaven units, 6 gold-balanced archetypes).

Replaces the narrow 25-unit / 0-1 sniper template in `train_hybrid_ppo._sample_side_units`
with a genuinely diverse roster generator so Strategist, Operative and Tactic learn to adapt
to the actual units on the field rather than memorizing one fixed composition:

  1. `balanced`              : classic mixed army (1-2 snipers, 30-45% ranged, all roles)
  2. `double_sniper_gunline` : 2-3 snipers + direct-fire gunline + screen vs gunline/balanced/rush
  3. `heavy_melee_rush`      : 0-2 shooters, 85-100% heavy melee assault vs rush/balanced/gunline
  4. `elite_vs_swarm`        : asymmetric 14-16 elite armour vs 19-20 mass/AP swarm at equal gold
  5. `skirmish_stalk_wings`  : stalk, fast flankers, short-range & blast weapon teams
  6. `mirror_matchup`        : Empire vs Empire and Skaven vs Skaven with mixed sub-profiles

Explicitly EXCLUDES `wh2_dlc14_skv_inf_warp_grinder_0` (active abilities Warp-Quake / Seismic Snare
are not pressed by `net/` and misfire into thin air on `ai=True` at 36-60m).
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from net.operative import nav as NAV
from sim.params import load as load_params

EMP_FAC = "wh_main_emp_empire"
SKV_FAC = "wh2_main_skv_skaven"

EXCLUDED_STAGE4_UNITS = (
    "wh2_dlc14_skv_inf_warp_grinder_0",
)

# --- All 14 valid Empire Stage-4 units ---
EMP_LORD = "wh_main_emp_cha_general_0"
EMP_CHEAP_FRONT = (
    "wh_main_emp_inf_spearmen_0",
    "wh_main_emp_inf_spearmen_1",
    "wh_main_emp_inf_swordsmen",
)
EMP_AP_FRONT = (
    "wh_main_emp_inf_halberdiers",
    "wh_dlc04_emp_inf_flagellants_0",
)
EMP_ELITE_FRONT = (
    "wh_main_emp_inf_greatswords",
)
EMP_ARC_SH = (
    "wh2_dlc13_emp_inf_archers_0",
    "wh_main_emp_inf_crossbowmen",
)
EMP_DIRECT_SH = (
    "wh_main_emp_inf_handgunners",
    "wh3_dlc25_emp_inf_nuln_ironsides",
)
EMP_SKIRMISH_SH = (
    "wh_dlc04_emp_inf_free_company_militia_0",
    "wh2_dlc13_emp_inf_huntsmen_0",
)
EMP_SNIPER = (
    "wh3_dlc25_emp_inf_hochland_long_rifles",
)

EMP_ALL_MELEE = EMP_CHEAP_FRONT + EMP_AP_FRONT + EMP_ELITE_FRONT
EMP_ALL_RANGED = EMP_ARC_SH + EMP_DIRECT_SH + EMP_SKIRMISH_SH + EMP_SNIPER
EMP_ALL_VALID = (EMP_LORD,) + EMP_ALL_MELEE + EMP_ALL_RANGED  # 14 units

# --- All 26 valid Skaven Stage-4 units (excluding warp_grinder_0) ---
SKV_LORD = "wh2_main_skv_cha_warlord_0"
SKV_CHAFF = (
    "wh2_main_skv_inf_skavenslaves_0",
    "wh2_main_skv_inf_skavenslave_spearmen_0",
    "wh3_dlc29_skv_inf_pusbags",
)
SKV_CORE_FRONT = (
    "wh2_main_skv_inf_clanrats_0",
    "wh2_main_skv_inf_clanrat_spearmen_0",
    "wh2_main_skv_inf_clanrats_1",
    "wh2_main_skv_inf_clanrat_spearmen_1",
)
SKV_MELEE_DMG = (
    "wh2_main_skv_inf_plague_monks",
    "wh2_main_skv_inf_plague_monk_censer_bearer",
)
SKV_ELITE_FRONT = (
    "wh2_main_skv_inf_stormvermin_1",
    "wh2_main_skv_inf_stormvermin_0",
)
SKV_STALK_MELEE = (
    "wh2_dlc14_skv_inf_eshin_triads_0",
    "wh2_main_skv_inf_death_runners_0",
)
SKV_ARC_SH = (
    "wh2_main_skv_inf_skavenslave_slingers_0",
    "wh2_main_skv_inf_night_runners_1",
)
SKV_SKIRMISH_SH = (
    "wh2_main_skv_inf_night_runners_0",
    "wh2_main_skv_inf_gutter_runners_0",
    "wh2_main_skv_inf_gutter_runner_slingers_0",
    "wh2_main_skv_inf_gutter_runners_1",
    "wh2_main_skv_inf_gutter_runner_slingers_1",
)
SKV_WEAPON_SH = (
    "wh2_dlc12_skv_inf_ratling_gun_0",
    "wh2_main_skv_inf_warpfire_thrower",
    "wh2_main_skv_inf_poison_wind_globadiers",
    "wh2_main_skv_inf_death_globe_bombardiers",
)
SKV_SNIPER = (
    "wh2_dlc12_skv_inf_warplock_jezzails_0",
)

SKV_ALL_MELEE = SKV_CHAFF + SKV_CORE_FRONT + SKV_MELEE_DMG + SKV_ELITE_FRONT + SKV_STALK_MELEE
SKV_ALL_RANGED = SKV_ARC_SH + SKV_SKIRMISH_SH + SKV_WEAPON_SH + SKV_SNIPER
SKV_ALL_VALID = (SKV_LORD,) + SKV_ALL_MELEE + SKV_ALL_RANGED  # 26 units

ALL_VALID_STAGE4_UNITS = EMP_ALL_VALID + SKV_ALL_VALID  # 40 units total

ARCHETYPES = (
    "balanced",
    "double_sniper_gunline",
    "heavy_melee_rush",
    "elite_vs_swarm",
    "skirmish_stalk_wings",
    "mirror_matchup",
    "wild_random",
)

# 8-slot training/eval cycle: 6 structured archetypes (75%) + 2 `wild_random` slots (25%)
POOL_ARCHETYPE_CYCLE = (
    "balanced",
    "double_sniper_gunline",
    "heavy_melee_rush",
    "wild_random",
    "elite_vs_swarm",
    "skirmish_stalk_wings",
    "mirror_matchup",
    "wild_random",
)

DIVERSE_TRAIN_MAPS = ("ksl_plains_01", "brt_hills_01")


def _unit_cost(P, key: str) -> int:
    return int(P.units[key].get("multiplayer_cost", 500))


def _is_emp(fac: str) -> bool:
    return "emp" in str(fac).lower()


def _profile_pools(fac: str, profile: str) -> Dict[str, Tuple[str, ...]]:
    """Return role pools (`melee`, `ranged`, `sniper`, `flank_melee`) tailored to `profile`."""
    if _is_emp(fac):
        if profile == "double_sniper_gunline":
            return {
                "melee": EMP_CHEAP_FRONT + ("wh_main_emp_inf_halberdiers", "wh_main_emp_inf_greatswords"),
                "ranged": EMP_DIRECT_SH + EMP_DIRECT_SH + ("wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_huntsmen_0"),
                "sniper": EMP_SNIPER,
                "flank_melee": ("wh_main_emp_inf_halberdiers", "wh_dlc04_emp_inf_flagellants_0"),
            }
        if profile == "heavy_melee_rush":
            return {
                "melee": (
                    "wh_main_emp_inf_greatswords",
                    "wh_dlc04_emp_inf_flagellants_0",
                    "wh_main_emp_inf_halberdiers",
                    "wh_main_emp_inf_swordsmen",
                    "wh_main_emp_inf_spearmen_1",
                ),
                "ranged": ("wh_dlc04_emp_inf_free_company_militia_0", "wh2_dlc13_emp_inf_huntsmen_0", "wh_main_emp_inf_handgunners"),
                "sniper": EMP_SNIPER,
                "flank_melee": ("wh_dlc04_emp_inf_flagellants_0", "wh_main_emp_inf_greatswords"),
            }
        if profile == "elite":
            return {
                "melee": (
                    "wh_main_emp_inf_greatswords",
                    "wh_main_emp_inf_greatswords",
                    "wh_main_emp_inf_halberdiers",
                    "wh_dlc04_emp_inf_flagellants_0",
                ),
                "ranged": (
                    "wh3_dlc25_emp_inf_nuln_ironsides",
                    "wh3_dlc25_emp_inf_nuln_ironsides",
                    "wh_main_emp_inf_handgunners",
                    "wh2_dlc13_emp_inf_huntsmen_0",
                ),
                "sniper": EMP_SNIPER,
                "flank_melee": ("wh_main_emp_inf_greatswords", "wh_dlc04_emp_inf_flagellants_0"),
            }
        if profile == "swarm":
            return {
                "melee": EMP_CHEAP_FRONT + EMP_CHEAP_FRONT + ("wh_main_emp_inf_halberdiers", "wh_dlc04_emp_inf_flagellants_0"),
                "ranged": (
                    "wh2_dlc13_emp_inf_archers_0",
                    "wh_dlc04_emp_inf_free_company_militia_0",
                    "wh_main_emp_inf_crossbowmen",
                    "wh_main_emp_inf_handgunners",
                ),
                "sniper": EMP_SNIPER,
                "flank_melee": ("wh_dlc04_emp_inf_flagellants_0", "wh_main_emp_inf_swordsmen"),
            }
        if profile == "skirmish_stalk":
            return {
                "melee": (
                    "wh_dlc04_emp_inf_flagellants_0",
                    "wh_main_emp_inf_swordsmen",
                    "wh_main_emp_inf_spearmen_1",
                    "wh_main_emp_inf_halberdiers",
                ),
                "ranged": (
                    "wh2_dlc13_emp_inf_huntsmen_0",
                    "wh2_dlc13_emp_inf_huntsmen_0",
                    "wh_dlc04_emp_inf_free_company_militia_0",
                    "wh_dlc04_emp_inf_free_company_militia_0",
                    "wh_main_emp_inf_crossbowmen",
                    "wh2_dlc13_emp_inf_archers_0",
                ),
                "sniper": EMP_SNIPER,
                "flank_melee": ("wh_dlc04_emp_inf_flagellants_0", "wh_main_emp_inf_swordsmen"),
            }
        # balanced
        return {
            "melee": EMP_ALL_MELEE,
            "ranged": EMP_ARC_SH + EMP_DIRECT_SH + EMP_SKIRMISH_SH,
            "sniper": EMP_SNIPER,
            "flank_melee": ("wh_dlc04_emp_inf_flagellants_0", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_greatswords"),
        }

    # --- Skaven ---
    if profile == "double_sniper_gunline":
        return {
            "melee": SKV_CORE_FRONT + SKV_CHAFF + ("wh2_main_skv_inf_stormvermin_1", "wh2_main_skv_inf_stormvermin_0"),
            "ranged": SKV_WEAPON_SH + SKV_WEAPON_SH + ("wh2_main_skv_inf_gutter_runner_slingers_0", "wh2_main_skv_inf_night_runners_1"),
            "sniper": SKV_SNIPER,
            "flank_melee": SKV_STALK_MELEE + ("wh2_main_skv_inf_plague_monks",),
        }
    if profile == "heavy_melee_rush":
        return {
            "melee": (
                "wh2_main_skv_inf_plague_monks",
                "wh2_main_skv_inf_plague_monk_censer_bearer",
                "wh2_main_skv_inf_stormvermin_1",
                "wh2_main_skv_inf_stormvermin_0",
                "wh2_main_skv_inf_death_runners_0",
                "wh2_dlc14_skv_inf_eshin_triads_0",
                "wh2_main_skv_inf_clanrats_1",
                "wh2_main_skv_inf_clanrats_0",
            ),
            "ranged": ("wh2_main_skv_inf_warpfire_thrower", "wh2_main_skv_inf_poison_wind_globadiers", "wh2_main_skv_inf_gutter_runners_1"),
            "sniper": SKV_SNIPER,
            "flank_melee": SKV_STALK_MELEE + ("wh2_main_skv_inf_plague_monk_censer_bearer",),
        }
    if profile == "elite":
        return {
            "melee": (
                "wh2_main_skv_inf_stormvermin_1",
                "wh2_main_skv_inf_stormvermin_0",
                "wh2_main_skv_inf_plague_monk_censer_bearer",
                "wh2_main_skv_inf_death_runners_0",
                "wh2_dlc14_skv_inf_eshin_triads_0",
            ),
            "ranged": (
                "wh2_main_skv_inf_death_globe_bombardiers",
                "wh2_dlc12_skv_inf_ratling_gun_0",
                "wh2_main_skv_inf_gutter_runner_slingers_1",
                "wh2_main_skv_inf_poison_wind_globadiers",
            ),
            "sniper": SKV_SNIPER,
            "flank_melee": ("wh2_main_skv_inf_death_runners_0", "wh2_main_skv_inf_plague_monk_censer_bearer"),
        }
    if profile == "swarm":
        return {
            "melee": SKV_CHAFF + SKV_CORE_FRONT + ("wh2_main_skv_inf_plague_monks", "wh2_dlc14_skv_inf_eshin_triads_0"),
            "ranged": (
                "wh2_main_skv_inf_skavenslave_slingers_0",
                "wh2_main_skv_inf_night_runners_0",
                "wh2_main_skv_inf_night_runners_1",
                "wh2_main_skv_inf_warpfire_thrower",
                "wh2_main_skv_inf_poison_wind_globadiers",
                "wh2_dlc12_skv_inf_ratling_gun_0",
            ),
            "sniper": SKV_SNIPER,
            "flank_melee": ("wh2_dlc14_skv_inf_eshin_triads_0", "wh2_main_skv_inf_plague_monks"),
        }
    if profile == "skirmish_stalk":
        return {
            "melee": SKV_STALK_MELEE + SKV_STALK_MELEE + SKV_CORE_FRONT + ("wh2_main_skv_inf_plague_monks",),
            "ranged": SKV_SKIRMISH_SH + SKV_SKIRMISH_SH + ("wh2_main_skv_inf_warpfire_thrower", "wh2_main_skv_inf_poison_wind_globadiers"),
            "sniper": SKV_SNIPER,
            "flank_melee": SKV_STALK_MELEE,
        }
    # balanced
    return {
        "melee": SKV_ALL_MELEE,
        "ranged": SKV_ARC_SH + SKV_SKIRMISH_SH + SKV_WEAPON_SH,
        "sniper": SKV_SNIPER,
        "flank_melee": SKV_STALK_MELEE + ("wh2_main_skv_inf_plague_monks",),
    }


def _profile_counts(profile: str, n_units: int, rng: random.Random) -> Tuple[int, int, int]:
    """Return `(n_melee, n_ranged_non_sniper, n_sniper)` for `n_units` (including 1 lord)."""
    rem = max(int(n_units) - 1, 5)
    if profile == "double_sniper_gunline":
        n_sn = 3 if (rem >= 16 and rng.random() < 0.45) else 2
        n_rng_tot = max(n_sn + 3, min(rem - 5, int(round(rem * rng.uniform(0.45, 0.58)))))
        return rem - n_rng_tot, n_rng_tot - n_sn, n_sn
    if profile == "heavy_melee_rush":
        r = rng.random()
        n_rng_tot = 0 if r < 0.40 else (1 if r < 0.72 else 2)
        return rem - n_rng_tot, n_rng_tot, 0
    if profile == "elite":
        n_sn = 1 if rng.random() < 0.55 else (2 if rng.random() < 0.35 else 0)
        n_rng_tot = max(n_sn + 2, min(rem - 5, int(round(rem * rng.uniform(0.30, 0.46)))))
        return rem - n_rng_tot, n_rng_tot - n_sn, n_sn
    if profile == "swarm":
        n_sn = 1 if rng.random() < 0.35 else 0
        n_rng_tot = max(n_sn + 3, min(rem - 7, int(round(rem * rng.uniform(0.28, 0.44)))))
        return rem - n_rng_tot, n_rng_tot - n_sn, n_sn
    if profile == "skirmish_stalk":
        n_sn = 1 if rng.random() < 0.30 else 0
        n_rng_tot = max(n_sn + 4, min(rem - 5, int(round(rem * rng.uniform(0.40, 0.56)))))
        return rem - n_rng_tot, n_rng_tot - n_sn, n_sn
    # balanced
    n_sn = 2 if (rem >= 15 and rng.random() < 0.35) else (1 if rng.random() < 0.65 else 0)
    n_rng_tot = max(n_sn + 2, min(rem - 5, int(round(rem * rng.uniform(0.32, 0.46)))))
    return rem - n_rng_tot, n_rng_tot - n_sn, n_sn


def _roster_gold_bounds(fac: str, profile: str, n_units: int, P) -> Tuple[int, int]:
    """Conservative achievable `[min_gold, max_gold]` for `(fac, profile, n_units)`."""
    lord_k = EMP_LORD if _is_emp(fac) else SKV_LORD
    pools = _profile_pools(fac, profile)
    m_costs = [_unit_cost(P, k) for k in set(pools["melee"])]
    r_costs = [_unit_cost(P, k) for k in set(pools["ranged"])]
    sn_cost = _unit_cost(P, pools["sniper"][0])
    # Use typical counts for safe range estimation
    rem = max(n_units - 1, 5)
    if profile == "double_sniper_gunline":
        n_sn, n_r = 2, max(3, int(round(rem * 0.50)) - 2)
    elif profile == "heavy_melee_rush":
        n_sn, n_r = 0, 1
    elif profile == "skirmish_stalk":
        n_sn, n_r = 0, int(round(rem * 0.48))
    else:
        n_sn, n_r = 1, int(round(rem * 0.38)) - 1
    n_m = max(rem - n_r - n_sn, 1)
    lo = _unit_cost(P, lord_k) + n_m * min(m_costs) + n_r * min(r_costs) + n_sn * sn_cost
    hi = _unit_cost(P, lord_k) + n_m * max(m_costs) + n_r * max(r_costs) + n_sn * sn_cost
    # Keep a 10% inward margin so random variety never pins every unit to an extreme
    span = max(hi - lo, 1)
    return int(lo + 0.08 * span), int(hi - 0.08 * span)


def _sample_wild_roster_keys(
    fac: str,
    n_units: int,
    target_gold: int,
    rng: random.Random,
    P,
) -> Tuple[str, List[str], List[str], List[str], int]:
    """Full-random unconstrained roster from all valid Stage-4 units of `fac` (no role quotas!),
    tuned solely for gold parity close to `target_gold`."""
    is_emp = _is_emp(fac)
    lord_k = EMP_LORD if is_emp else SKV_LORD
    all_non_lord = list(EMP_ALL_MELEE + EMP_ALL_RANGED) if is_emp else list(SKV_ALL_MELEE + SKV_ALL_RANGED)
    uniq_sorted = sorted(set(all_non_lord), key=lambda k: (_unit_cost(P, k), k))
    sn_set = set(EMP_SNIPER if is_emp else SKV_SNIPER)
    rng_set = set(EMP_ALL_RANGED if is_emp else SKV_ALL_RANGED)

    rem = max(int(n_units) - 1, 5)
    picks = [rng.choice(all_non_lord) for _ in range(rem)]
    cur = _unit_cost(P, lord_k) + sum(_unit_cost(P, k) for k in picks)
    tol = max(180, int(0.025 * target_gold))
    for _ in range(80):
        diff = target_gold - cur
        if abs(diff) <= tol:
            break
        want_up = diff > 0
        idx = rng.randrange(len(picks))
        old_k = picks[idx]
        old_c = _unit_cost(P, old_k)
        cands = [k for k in uniq_sorted if (_unit_cost(P, k) > old_c if want_up else _unit_cost(P, k) < old_c)]
        if not cands:
            continue
        cands.sort(key=lambda k: abs((cur - old_c + _unit_cost(P, k)) - target_gold))
        pick = cands[0] if (len(cands) == 1 or rng.random() < 0.70) else cands[min(1, len(cands) - 1)]
        picks[idx] = pick
        cur = cur - old_c + _unit_cost(P, pick)

    melee = [k for k in picks if k not in rng_set]
    snipers = [k for k in picks if k in sn_set]
    ranged = [k for k in picks if (k in rng_set and k not in sn_set)]
    rng.shuffle(melee)
    rng.shuffle(ranged)
    rng.shuffle(snipers)
    return lord_k, melee, ranged, snipers, cur


def _wild_gold_bounds(fac: str, n_units: int, P) -> Tuple[int, int]:
    is_emp = _is_emp(fac)
    lord_k = EMP_LORD if is_emp else SKV_LORD
    all_non_lord = (EMP_ALL_MELEE + EMP_ALL_RANGED) if is_emp else (SKV_ALL_MELEE + SKV_ALL_RANGED)
    costs = [_unit_cost(P, k) for k in all_non_lord]
    rem = max(int(n_units) - 1, 5)
    lo = _unit_cost(P, lord_k) + rem * min(costs)
    hi = _unit_cost(P, lord_k) + rem * max(costs)
    span = max(hi - lo, 1)
    return int(lo + 0.12 * span), int(hi - 0.12 * span)


def _sample_roster_keys(
    fac: str,
    profile: str,
    n_units: int,
    target_gold: int,
    rng: random.Random,
    P,
) -> Tuple[str, List[str], List[str], List[str], int]:
    """Sample `(lord_key, melee_keys, ranged_keys, sniper_keys, total_gold)` tuned close to `target_gold`."""
    lord_k = EMP_LORD if _is_emp(fac) else SKV_LORD
    pools = _profile_pools(fac, profile)
    n_m, n_r, n_sn = _profile_counts(profile, n_units, rng)

    m_pool = list(pools["melee"])
    r_pool = list(pools["ranged"])
    sn_pool = list(pools["sniper"])

    # Deduplicated deterministically-sorted pools for targeted cost nudging (never violates archetype invariants!)
    m_uniq = sorted(set(m_pool), key=lambda k: (_unit_cost(P, k), k))
    r_uniq = sorted(set(r_pool), key=lambda k: (_unit_cost(P, k), k))

    melee = [rng.choice(m_pool) for _ in range(n_m)]
    ranged = [rng.choice(r_pool) for _ in range(n_r)]
    snipers = [rng.choice(sn_pool) for _ in range(n_sn)]

    # Ensure melee has at least 1 flanker when profile uses stalk/flank wings
    if profile == "skirmish_stalk" and melee and pools.get("flank_melee"):
        n_fl = min(len(melee), max(2, len(melee) // 3))
        for i in range(n_fl):
            melee[i] = rng.choice(pools["flank_melee"])

    def total_cost() -> int:
        return (
            _unit_cost(P, lord_k)
            + sum(_unit_cost(P, k) for k in melee)
            + sum(_unit_cost(P, k) for k in ranged)
            + sum(_unit_cost(P, k) for k in snipers)
        )

    cur = total_cost()
    tol = max(180, int(0.025 * target_gold))
    for _ in range(60):
        diff = target_gold - cur
        if abs(diff) <= tol:
            break
        want_up = diff > 0
        # Pick melee or ranged slot proportionally to their lengths
        use_melee = bool(melee) and (not ranged or rng.random() < len(melee) / max(len(melee) + len(ranged), 1))
        arr = melee if use_melee else ranged
        cand_pool = m_uniq if use_melee else r_uniq
        if not arr or len(cand_pool) < 2:
            arr = ranged if use_melee else melee
            cand_pool = r_uniq if use_melee else m_uniq
            if not arr or len(cand_pool) < 2:
                break
        idx = rng.randrange(len(arr))
        old_k = arr[idx]
        old_c = _unit_cost(P, old_k)
        cands = [k for k in cand_pool if (_unit_cost(P, k) > old_c if want_up else _unit_cost(P, k) < old_c)]
        if not cands:
            continue
        # Choose candidate that gets closest to target_gold with mild randomness
        cands.sort(key=lambda k: abs((cur - old_c + _unit_cost(P, k)) - target_gold))
        pick = cands[0] if (len(cands) == 1 or rng.random() < 0.75) else cands[1]
        arr[idx] = pick
        cur = cur - old_c + _unit_cost(P, pick)

    rng.shuffle(melee)
    rng.shuffle(ranged)
    return lord_k, melee, ranged, snipers, cur


def _layout_units(
    lord_k: str,
    melee: Sequence[str],
    ranged: Sequence[str],
    snipers: Sequence[str],
    rng: random.Random,
    *,
    side_sign: float,
    zone: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Place units neatly in 2-3 lines inside `zone` (or standard battlefield corridor)."""
    if zone is not None:
        zx = float(zone["x"])
        zz = float(zone["z"])
        b_deg = float(zone["b"])
        br = math.radians(b_deg)
        # Forward vector along bearing (sin b, cos b), right vector (cos b, -sin b)
        fx, fz = math.sin(br), math.cos(br)
        rx, rz = math.cos(br), -math.sin(br)
        front_lim = max(120.0, float(zone["front"]) * 0.5 - 22.0)
        depth_lim = max(45.0, float(zone["depth"]) * 0.5 - 18.0)

        def to_world(fwd: float, lat: float) -> Tuple[float, float]:
            fwd_c = max(-depth_lim, min(depth_lim, fwd))
            lat_c = max(-front_lim, min(front_lim, lat))
            return round(zx + fx * fwd_c + rx * lat_c, 1), round(zz + fz * fwd_c + rz * lat_c, 1)

        d_front = min(depth_lim - 6.0, rng.uniform(22.0, 42.0))
        d_mid = d_front - rng.uniform(34.0, 46.0)
        d_back = d_mid - rng.uniform(22.0, 32.0)
        max_span = 2.0 * front_lim
    else:
        b_deg = 90.0 if side_sign < 0 else 270.0
        x_front = side_sign * rng.uniform(115.0, 150.0)
        d_front = 0.0
        d_mid = -rng.uniform(36.0, 48.0)
        d_back = d_mid - rng.uniform(22.0, 30.0)
        max_span = 340.0

        def to_world(fwd: float, lat: float) -> Tuple[float, float]:
            # side_sign < 0 faces +x (fwd adds +x); side_sign > 0 faces -x (fwd adds -x)
            return round(x_front - side_sign * fwd, 1), round(lat, 1)

    lx, lz = to_world(d_back, rng.uniform(-16.0, 16.0))
    units: List[Dict[str, Any]] = [
        {"key": lord_k, "x": lx, "z": lz, "b": b_deg, "width": 10.0, "general": True}
    ]

    rng_all = list(ranged) + list(snipers)
    # Shuffle ranged + snipers so snipers are balanced across left/center/right flanks (Astra P1 #3)
    rng.shuffle(rng_all)
    # If melee-heavy (0-2 ranged), split melee into front wave + reserve/wing wave so units don't stack
    if len(melee) >= 13 and len(rng_all) <= 3:
        n_f = (len(melee) + 1) // 2
        front_m = list(melee[:n_f])
        back_m = list(melee[n_f:])
    else:
        front_m = list(melee)
        back_m = []

    span_m = min(max_span, max(120.0, len(front_m) * 32.0))
    for i, k in enumerate(front_m):
        lat = -0.5 * span_m + (i * span_m / max(len(front_m) - 1, 1)) if len(front_m) > 1 else 0.0
        ux, uz = to_world(d_front + rng.uniform(-3.0, 3.0), lat)
        units.append({"key": k, "x": ux, "z": uz, "b": b_deg, "width": 28.0})

    if back_m:
        span_bm = min(max_span * 0.94, max(100.0, len(back_m) * 32.0))
        for i, k in enumerate(back_m):
            lat = -0.5 * span_bm + (i * span_bm / max(len(back_m) - 1, 1)) if len(back_m) > 1 else 0.0
            ux, uz = to_world(d_mid + rng.uniform(-3.0, 3.0), lat)
            units.append({"key": k, "x": ux, "z": uz, "b": b_deg, "width": 28.0})

    if rng_all:
        if len(rng_all) >= 11 and not back_m:
            n_rf = (len(rng_all) + 1) // 2
            front_r, back_r = rng_all[:n_rf], rng_all[n_rf:]
        else:
            front_r, back_r = rng_all, []
        span_r = min(max_span * 0.94, max(80.0, len(front_r) * 34.0))
        r_depth = d_back if back_m else (d_front if not front_m else d_mid)
        for i, k in enumerate(front_r):
            lat = -0.5 * span_r + (i * span_r / max(len(front_r) - 1, 1)) if len(front_r) > 1 else 0.0
            ux, uz = to_world(r_depth + rng.uniform(-3.0, 3.0), lat)
            units.append({"key": k, "x": ux, "z": uz, "b": b_deg, "width": 30.0})
        if back_r:
            span_br = min(max_span * 0.92, max(80.0, len(back_r) * 34.0))
            br_depth = d_mid if not front_m else d_back
            for i, k in enumerate(back_r):
                lat = -0.5 * span_br + (i * span_br / max(len(back_r) - 1, 1)) if len(back_r) > 1 else 0.0
                ux, uz = to_world(br_depth + rng.uniform(-3.0, 3.0), lat)
                units.append({"key": k, "x": ux, "z": uz, "b": b_deg, "width": 30.0})

    return units


def _units_overlap(u1: Dict[str, Any], u2: Dict[str, Any], *, pad_lat: float = 2.0, min_depth: float = 12.0) -> bool:
    """Oriented footprint overlap check between two deployed unit rectangles (Astra P1 #3)."""
    dx = float(u1["x"]) - float(u2["x"])
    dz = float(u1["z"]) - float(u2["z"])
    if dx * dx + dz * dz > 2600.0:
        return False
    b = math.radians(float(u1.get("b", 90.0)))
    # Forward (sin b, cos b), lateral right (cos b, -sin b)
    fx, fz = math.sin(b), math.cos(b)
    rx, rz = math.cos(b), -math.sin(b)
    d_fwd = abs(dx * fx + dz * fz)
    d_lat = abs(dx * rx + dz * rz)
    w1 = float(u1.get("width", 28.0))
    w2 = float(u2.get("width", 28.0))
    return (d_lat < 0.5 * (w1 + w2) + pad_lat) and (d_fwd < min_depth)


def count_layout_overlaps(units: Sequence[Dict[str, Any]]) -> int:
    """Return count of overlapping unit pairs in `units`."""
    bad = 0
    n = len(units)
    for i in range(n):
        for j in range(i + 1, n):
            if _units_overlap(units[i], units[j]):
                bad += 1
    return bad


def _snap_units_passable_local(units: List[Dict[str, Any]], nav_map, zone: Optional[Dict[str, float]] = None) -> None:
    """Resolve BOTH blocked terrain AND footprint overlaps between any units inside `zone` (Astra P1 #3)."""
    has_terr = nav_map is not None and bool(getattr(nav_map, "has_terrain", False))
    if zone is not None:
        zx, zz = float(zone["x"]), float(zone["z"])
        zb = math.radians(float(zone["b"]))
        fx, fz = math.sin(zb), math.cos(zb)
        rx, rz = math.cos(zb), -math.sin(zb)
        hf = float(zone["front"]) * 0.5 - 12.0
        hd = float(zone["depth"]) * 0.5 - 12.0
    else:
        zx = zz = fx = fz = rx = rz = hf = hd = 0.0

    def in_zone(nx: float, nz: float) -> bool:
        if zone is None:
            return True
        lat = (nx - zx) * rx + (nz - zz) * rz
        fwd = (nx - zx) * fx + (nz - zz) * fz
        return abs(lat) <= hf and abs(fwd) <= hd

    offsets = sorted(
        ((dx * dx + dz * dz, dx, dz)
         for dx in range(-140, 141, 8)
         for dz in range(-140, 141, 8)
         if not (dx == 0 and dz == 0)),
        key=lambda t: t[0],
    )

    for _pass in range(2):
        moved_any = False
        for idx_u, u in enumerate(units):
            ux, uz = float(u["x"]), float(u["z"])
            is_blk = has_terr and nav_map.is_blocked_pt(ux, uz, r_m=2.0, margin=6.0)
            has_ov = any(
                j != idx_u and _units_overlap(u, o)
                for j, o in enumerate(units)
            )
            if not is_blk and not has_ov:
                continue
            for pad_l, min_d in ((2.5, 13.0), (1.0, 11.0), (0.0, 9.0)):
                found = False
                for _, dx, dz in offsets:
                    nx, nz = ux + dx, uz + dz
                    if not in_zone(nx, nz):
                        continue
                    if has_terr and nav_map.is_blocked_pt(nx, nz, r_m=2.0, margin=6.0):
                        continue
                    cand = {"x": nx, "z": nz, "b": u.get("b", 90.0), "width": u.get("width", 28.0)}
                    if any(
                        j != idx_u and _units_overlap(cand, o, pad_lat=pad_l, min_depth=min_d)
                        for j, o in enumerate(units)
                    ):
                        continue
                    u["x"] = round(nx, 1)
                    u["z"] = round(nz, 1)
                    found = True
                    moved_any = True
                    break
                if found:
                    break
        if not moved_any:
            break


def sample_diverse_pair(
    archetype: str,
    rng: random.Random,
    P,
    *,
    own_sign: float = -1.0,
    own_zone: Optional[Dict[str, float]] = None,
    enemy_zone: Optional[Dict[str, float]] = None,
    nav_map=None,
    own_fac_hint: Optional[str] = None,
    max_per_side: int = 20,
) -> Dict[str, Any]:
    """Generate a gold-balanced (`<= ~5%` diff) Stage-4 matchup pair for `archetype`.

    Returns dict with:
      `archetype`, `own_profile`, `en_profile`, `own_fac`, `en_fac`,
      `u1`, `u2`, `c1`, `c2`, `gold_diff_pct`.
    """
    max_n = min(int(max_per_side), 20)
    assert archetype in ARCHETYPES, f"unknown archetype: {archetype}"

    # 1. Choose factions
    if archetype == "mirror_matchup":
        fac = own_fac_hint if own_fac_hint in (EMP_FAC, SKV_FAC) else rng.choice((EMP_FAC, SKV_FAC))
        own_fac, en_fac = fac, fac
    elif archetype == "wild_random":
        own_fac = own_fac_hint if own_fac_hint in (EMP_FAC, SKV_FAC) else rng.choice((EMP_FAC, SKV_FAC))
        en_fac = rng.choice((EMP_FAC, SKV_FAC))
    else:
        own_fac = own_fac_hint if own_fac_hint in (EMP_FAC, SKV_FAC) else rng.choice((EMP_FAC, SKV_FAC))
        en_fac = SKV_FAC if own_fac == EMP_FAC else EMP_FAC

    # 2. Choose side profiles & unit counts
    if archetype == "wild_random":
        p1, p2 = "wild_random", "wild_random"
        n1 = rng.randint(12, max_n)
        n2 = rng.randint(12, max_n)
    elif archetype == "balanced":
        p1, p2 = "balanced", "balanced"
        n1 = rng.randint(15, max_n)
        n2 = max(14, min(max_n, n1 + rng.randint(-2, 2)))
    elif archetype == "double_sniper_gunline":
        other_p = rng.choice(("double_sniper_gunline", "double_sniper_gunline", "balanced", "heavy_melee_rush"))
        if rng.random() < 0.5:
            p1, p2 = "double_sniper_gunline", other_p
        else:
            p1, p2 = other_p, "double_sniper_gunline"
        n1 = rng.randint(16, max_n)
        n2 = max(15, min(max_n, n1 + rng.randint(-2, 2)))
    elif archetype == "heavy_melee_rush":
        other_p = rng.choice(("heavy_melee_rush", "heavy_melee_rush", "balanced", "double_sniper_gunline"))
        if rng.random() < 0.5:
            p1, p2 = "heavy_melee_rush", other_p
        else:
            p1, p2 = other_p, "heavy_melee_rush"
        n1 = rng.randint(16, max_n)
        n2 = max(15, min(max_n, n1 + rng.randint(-2, 2)))
    elif archetype == "elite_vs_swarm":
        if rng.random() < 0.5:
            p1, p2 = "elite", "swarm"
            n1 = rng.randint(14, min(16, max_n))
            n2 = rng.randint(min(19, max_n), max_n)
        else:
            p1, p2 = "swarm", "elite"
            n1 = rng.randint(min(19, max_n), max_n)
            n2 = rng.randint(14, min(16, max_n))
    elif archetype == "skirmish_stalk_wings":
        other_p = rng.choice(("skirmish_stalk", "skirmish_stalk", "balanced", "double_sniper_gunline"))
        if rng.random() < 0.5:
            p1, p2 = "skirmish_stalk", other_p
        else:
            p1, p2 = other_p, "skirmish_stalk"
        n1 = rng.randint(15, max_n)
        n2 = max(15, min(max_n, n1 + rng.randint(-2, 2)))
    else:  # mirror_matchup
        sub_pool = ("balanced", "double_sniper_gunline", "heavy_melee_rush", "elite", "skirmish_stalk")
        p1 = rng.choice(sub_pool)
        p2 = rng.choice(sub_pool)
        n1 = rng.randint(14, 16) if p1 == "elite" else rng.randint(16, max_n)
        n2 = rng.randint(14, 16) if p2 == "elite" else rng.randint(16, max_n)

    # 3. Compute overlapping gold target & retry up to 6 times for <= 5% gold parity
    best_pack = None
    best_ratio = 1e9
    for _ in range(6):
        if archetype == "wild_random":
            lo1, hi1 = _wild_gold_bounds(own_fac, n1, P)
            lo2, hi2 = _wild_gold_bounds(en_fac, n2, P)
        else:
            lo1, hi1 = _roster_gold_bounds(own_fac, p1, n1, P)
            lo2, hi2 = _roster_gold_bounds(en_fac, p2, n2, P)
        ov_lo = max(lo1, lo2)
        ov_hi = min(hi1, hi2)
        if ov_lo <= ov_hi:
            target_gold = rng.randint(ov_lo, ov_hi)
        else:
            # Overlap missed slightly -> pull counts 1 step closer and aim at midpoint
            target_gold = int(0.5 * (max(lo1, lo2) + min(hi1, hi2)))
            min_cnt = 12 if archetype == "wild_random" else 14
            if hi1 < lo2 and n1 < max_n:
                n1 += 1
            elif hi2 < lo1 and n2 < max_n:
                n2 += 1
            elif lo1 > hi2 and n1 > min_cnt:
                n1 -= 1
            elif lo2 > hi1 and n2 > min_cnt:
                n2 -= 1

        if archetype == "wild_random":
            l1, m1, r1, s1, c1 = _sample_wild_roster_keys(own_fac, n1, target_gold, rng, P)
            l2, m2, r2, s2, c2 = _sample_wild_roster_keys(en_fac, n2, c1, rng, P)
        else:
            l1, m1, r1, s1, c1 = _sample_roster_keys(own_fac, p1, n1, target_gold, rng, P)
            l2, m2, r2, s2, c2 = _sample_roster_keys(en_fac, p2, n2, c1, rng, P)
        ratio = abs(c1 - c2) / max(c1, c2, 1)
        if ratio < best_ratio:
            best_ratio = ratio
            best_pack = (l1, m1, r1, s1, c1, l2, m2, r2, s2, c2)
        if ratio <= 0.045:
            break

    assert best_pack is not None
    l1, m1, r1, s1, c1, l2, m2, r2, s2, c2 = best_pack
    u1 = _layout_units(l1, m1, r1, s1, rng, side_sign=own_sign, zone=own_zone)
    u2 = _layout_units(l2, m2, r2, s2, rng, side_sign=-own_sign, zone=enemy_zone)
    _snap_units_passable_local(u1, nav_map, zone=own_zone)
    _snap_units_passable_local(u2, nav_map, zone=enemy_zone)

    return {
        "archetype": archetype,
        "own_profile": p1,
        "en_profile": p2,
        "own_fac": own_fac,
        "en_fac": en_fac,
        "u1": u1,
        "u2": u2,
        "c1": c1,
        "c2": c2,
        "gold_diff_pct": round(100.0 * abs(c1 - c2) / max(c1, c2, 1), 2),
    }


def split_diverse_strat_pool(
    pool: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Canonical disjoint train/eval split (Astra P0 #1).

    If entries carry an explicit saved `"split"` (`"train"` / `"eval"`), honors it directly so
    CF, PPO, and external benchmarks ALWAYS see 100% identical disjoint halves (0 ID overlap).
    Otherwise stratifies 50/50 across `(map, archetype, own_faction, attacker, swap_z)`!
    """
    if not pool:
        return None, None
    if all(e.get("split") in ("train", "eval") for e in pool):
        train_p = [e for e in pool if e["split"] == "train"]
        eval_p = [e for e in pool if e["split"] == "eval"]
        t_ids = {e.get("id") for e in train_p if e.get("id") is not None}
        e_ids = {e.get("id") for e in eval_p if e.get("id") is not None}
        assert t_ids.isdisjoint(e_ids), "Train/eval ID overlap in saved strat_pool!"
        return train_p, eval_p

    buckets: Dict[Tuple[str, str, str, int, int], List[Dict[str, Any]]] = {}
    for e in pool:
        sides = e.get("army", {}).get("sides", {})
        s1 = sides.get("1") or sides.get(1) or {}
        key = (
            str(e.get("map", "")),
            str(e.get("archetype", "legacy")),
            str(s1.get("faction", "")),
            int(e.get("attacker", e.get("army", {}).get("attacker", 1))),
            int(bool(e.get("swap_z", False))),
        )
        buckets.setdefault(key, []).append(e)
    train_p: List[Dict[str, Any]] = []
    eval_p: List[Dict[str, Any]] = []
    odd_toggle = 0
    for k in sorted(buckets.keys()):
        for i, it in enumerate(buckets[k]):
            if len(buckets[k]) == 1:
                if odd_toggle % 2 == 0:
                    train_p.append(it)
                else:
                    eval_p.append(it)
                odd_toggle += 1
            elif i % 2 == 0:
                train_p.append(it)
            else:
                eval_p.append(it)
    return train_p, eval_p


def build_diverse_strategist_pool(
    out_path: str,
    strat_ckpt: str = "weights/strategist/s2_positional_v7/final.pt",
    n_per_map: int = 192,
    maps: Sequence[str] = DIVERSE_TRAIN_MAPS,
    seed: int = 20261210,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Build a diverse Strategist-deployed pool across all 6 archetypes & all 40 Stage-4 units.

    Default: `192` battles/map x 2 maps = `384` battles (`4` starts per elementary stratum
    `(map, archetype, own_faction, attacker, swap_z)` -> saved explicit `"split"` = `192` train / `192` eval,
    perfectly balanced across West/East zones, attacker/defender, factions, and all 6 archetypes).
    """
    from bridge.companion import deploy as DEP

    P = load_params()
    strat = DEP.StrategistS1Branch(strat_ckpt, task="auto", device=device)
    entries: List[Dict[str, Any]] = []
    t0 = time.time()

    for mi, mname in enumerate(maps):
        meta = json.loads((Path("sim/maps") / mname / "meta.json").read_text(encoding="utf-8"))
        zs = meta.get("game_deployment_zones") or []
        if len(zs) >= 2:
            z_west, z_east = (zs[0], zs[1]) if float(zs[0]["x"]) <= float(zs[1]["x"]) else (zs[1], zs[0])
            oz = {
                "x": float(z_west["x"]), "z": float(z_west["z"]), "b": float(z_west["bearing_deg"]),
                "front": float(z_west.get("width", z_west.get("front", 416.0))),
                "depth": float(z_west.get("depth", 176.0)),
            }
            ez = {
                "x": float(z_east["x"]), "z": float(z_east["z"]), "b": float(z_east["bearing_deg"]),
                "front": float(z_east.get("width", z_east.get("front", 416.0))),
                "depth": float(z_east.get("depth", 176.0)),
            }
        else:
            oz = {"x": -184.0, "z": 0.0, "b": 90.0, "front": 416.0, "depth": 176.0}
            ez = {"x": 184.0, "z": 0.0, "b": 270.0, "front": 416.0, "depth": 176.0}

        nav_mp = NAV.load_nav_map(mname)
        rng = random.Random(seed + mi * 997)
        strat_errs_total = 0

        for bi in range(n_per_map):
            arch = POOL_ARCHETYPE_CYCLE[bi % len(POOL_ARCHETYPE_CYCLE)]
            cyc = bi // len(POOL_ARCHETYPE_CYCLE)
            own_fac_hint = EMP_FAC if (cyc % 2 == 0) else SKV_FAC
            attacker = 1 if ((cyc // 2) % 2 == 0) else 2
            swap_z = ((cyc // 4) % 2 == 1)
            oz_b, ez_b = (ez, oz) if swap_z else (oz, ez)
            own_sign = 1.0 if swap_z else -1.0

            pair = sample_diverse_pair(
                arch, rng, P,
                own_sign=own_sign, own_zone=oz_b, enemy_zone=ez_b,
                nav_map=nav_mp, own_fac_hint=own_fac_hint, max_per_side=20,
            )
            u1, u2 = pair["u1"], pair["u2"]
            own_fac, en_fac = pair["own_fac"], pair["en_fac"]

            units_doc = []
            for j, u in enumerate(u1):
                nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
                men_j = int(u.get("men", P.units[u["key"]].get("men", 1 if j == 0 else 120)))
                units_doc.append({
                    "n": nm, "key": u["key"], "side": 1,
                    "x": float(u["x"]), "z": float(u["z"]), "b": float(u["b"]),
                    "men": men_j, "w": float(u["width"]),
                })
            for j, u in enumerate(u2):
                nm = "enemy_lord" if j == 0 else f"enemy_u_{j:02d}"
                men_j = int(u.get("men", P.units[u["key"]].get("men", 1 if j == 0 else 120)))
                units_doc.append({
                    "n": nm, "key": u["key"], "side": 2,
                    "x": float(u["x"]), "z": float(u["z"]), "b": float(u["b"]),
                    "men": men_j, "w": float(u["width"]),
                })
            doc = {
                "batch": f"div_{mname}_{bi}",
                "map": mname,
                "attacker": attacker,
                "factions": {"1": own_fac, "2": en_fac},
                "zones": {"own": oz_b, "enemy": ez_b},
                "units": units_doc,
            }
            _, rec = strat.decide(doc)
            if rec.get("errors"):
                strat_errs_total += 1
            places = rec.get("places") or {}
            u1_dep = []
            missing_places = 0
            for j, u in enumerate(u1):
                nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
                u_c = dict(u)
                if nm in places:
                    px, pz, pb, pw = places[nm]
                    u_c["x"] = round(float(px), 2)
                    u_c["z"] = round(float(pz), 2)
                    u_c["b"] = round(float(pb), 2)
                    u_c["width"] = round(float(pw), 2)
                else:
                    missing_places += 1
                u1_dep.append(u_c)
            assert missing_places == 0, f"Strategist missed {missing_places} places on div_{mname}_{bi}"
            _snap_units_passable_local(u1_dep, nav_mp, zone=oz_b)
            _snap_units_passable_local(u2, nav_mp, zone=ez_b)
            assert count_layout_overlaps(u1_dep) == 0, f"Own overlap on div_{mname}_{bi}"
            assert count_layout_overlaps(u2) == 0, f"Enemy overlap on div_{mname}_{bi}"

            entries.append({
                "id": f"div_{mname}_{bi:04d}",
                "map": mname,
                "per_side": 20,  # compatible with `build_stage4_batch(per_side=20)` filter; actual counts are 14..20
                "n_own": len(u1_dep),
                "n_en": len(u2),
                "archetype": arch,
                "own_profile": pair["own_profile"],
                "en_profile": pair["en_profile"],
                "c1": pair["c1"],
                "c2": pair["c2"],
                "gold_diff_pct": pair["gold_diff_pct"],
                "attacker": attacker,
                "swap_z": bool(swap_z),
                "plan": rec["battle_plan"],
                "plan_name": rec.get("plan_name", ""),
                "army": {
                    "attacker": attacker,
                    "sides": {
                        1: {"faction": own_fac, "units": u1_dep, "ai": False, "skirmish": False},
                        2: {"faction": en_fac, "units": u2, "ai": True, "skirmish": True},
                    },
                },
            })
        print(f"  [DIVERSE STRAT POOL] {mname}: {n_per_map} starts built (strat_errs={strat_errs_total}, {time.time()-t0:.1f}s)", flush=True)

    # Stamp explicit canonical stratified 50/50 split across (map, archetype, own_fac, attacker, swap_z)
    tr_tmp, ev_tmp = split_diverse_strat_pool(entries)
    tr_ids = {e["id"] for e in tr_tmp}
    for e in entries:
        e["split"] = "train" if e["id"] in tr_ids else "eval"
    # Shuffle deterministically within train/eval order so sequential slicing never groups by archetype
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(entries), encoding="utf-8")

    # Summary stats
    arch_cnt: Dict[str, int] = {}
    seen_keys = set()
    diffs = []
    tr_swap = sum(1 for e in entries if e["split"] == "train" and e["swap_z"])
    ev_swap = sum(1 for e in entries if e["split"] == "eval" and e["swap_z"])
    for e in entries:
        arch_cnt[e["archetype"]] = arch_cnt.get(e["archetype"], 0) + 1
        diffs.append(float(e["gold_diff_pct"]))
        for s in (1, 2):
            for u in e["army"]["sides"][s]["units"]:
                seen_keys.add(u["key"])
    print(
        f"=== DIVERSE STRAT POOL SAVED -> {out_p} ({len(entries)} starts, train={len(tr_tmp)} eval={len(ev_tmp)}, "
        f"swap_z tr={tr_swap} ev={ev_swap}, {time.time()-t0:.1f}s) | "
        f"unique_units={len(seen_keys)}/40 | gold_diff mean={sum(diffs)/max(len(diffs),1):.2f}% max={max(diffs):.2f}% | "
        f"arch={arch_cnt} ===",
        flush=True,
    )
    return entries


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/stage2_armies/strat_pool_diverse.json")
    ap.add_argument("--strat", default="weights/strategist/s2_positional_v7/final.pt")
    ap.add_argument("--n-per-map", type=int, default=192)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    build_diverse_strategist_pool(
        args.out, strat_ckpt=args.strat, n_per_map=args.n_per_map, seed=args.seed, device=args.device,
    )
