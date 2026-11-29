"""Scene generator for Tactic Stage 4 Wave 1 (5 Subtype-Targeted Drills across ALL 3 groups):
  1. TI-1 / TI-1N  (grp 0): Anti-Large Match (bvl >= 6 vs bvl == 0 on pinned large vs small)
  2. TI-2 / TI-2N  (grp 0): AP-to-Armor Match (high-AP vs low-AP on pinned armour >= 70 vs <= 30)
  3. TL-2 / TL-2N  (grp 1): Lord Finisher (bound vulnerable enemy lord hp < 0.50 & own hp >= 0.65;
                            bound wavering/shaken; quiet twin: healthy enemy lord / low own hp / unbound)
  4. TS-5 / TS-5N  (grp 2): Shooter AP/Monster Match (active-combat contrast armour >= 70 | large vs armour <= 30 & small,
                            with wrong subtype closer; quiet twins: same class / nearest matches / halted)
  5. TS-7 / TS-7N  (grp 2): Sniper Lord-Hunt Out-of-Melee ONLY (Hochland Long Rifles / Warplock Jezzails vs unengaged
                            enemy lord p36=1; CRITICAL quiet twin TS7N: enemy lord IN MELEE m == 1 -> KEEP!)

Strictly disjoint seed ranges (800M..840M):
    train : [800_000_000, 805_000_000)
    V4    : [805_000_000, 810_000_000)
    S4    : [810_000_000, 820_000_000)
    H4    : [820_000_000, 830_000_000)
    G4    : [830_000_000, 840_000_000)

Torch-free: runs on host CPU for preflight/scene-balance checks as well as in the training container.
"""
import contextlib
import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP

PER_SIDE = 9
_TRAIN_MAPS = ("flat", "ksl_plains_01")
_HELD_MAP = "kho_wastes_01"

SEED_RANGES = {
    "train": (800_000_000, 805_000_000),
    "V4":    (805_000_000, 810_000_000),
    "S4":    (810_000_000, 820_000_000),
    "H4":    (820_000_000, 830_000_000),
    "G4":    (830_000_000, 840_000_000),
}

# Unit subtype pools (verified against sim/config/units.json)
BVL_TRAIN = {
    "emp": ["wh_main_emp_inf_spearmen_0", "wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_halberdiers"],
    "skv": ["wh2_main_skv_inf_clanrat_spearmen_0", "wh2_main_skv_inf_skavenslave_spearmen_0", "wh2_main_skv_inf_stormvermin_0"],
}
BVL_HELD = {
    "emp": ["wh_main_emp_inf_halberdiers"],
    "skv": ["wh2_dlc14_skv_inf_eshin_triads_0"],
}
NO_BVL_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrats_1"],
}
NO_BVL_HELD = {
    "emp": ["wh_dlc04_emp_inf_flagellants_0"],
    "skv": ["wh2_main_skv_inf_plague_monks"],
}

LARGE_TRAIN = {
    "emp": ["wh_main_emp_cav_empire_knights", "wh_main_emp_cav_reiksguard"],
    "skv": ["wh2_main_skv_mon_rat_ogres"],
}
LARGE_HELD = {
    "emp": ["wh_main_emp_cav_demigryph_knights_0", "wh3_dlc25_emp_cav_knights_of_the_black_rose"],
    "skv": ["wh2_dlc16_skv_mon_brood_horror_0", "wh3_dlc29_skv_mon_stormfiend_grinderfists"],
}

HI_AP_INF_TRAIN = {
    "emp": ["wh_main_emp_inf_greatswords", "wh_main_emp_inf_halberdiers"],
    "skv": ["wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_plague_monk_censer_bearer"],
}
HI_AP_INF_HELD = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_death_runners_0", "wh2_dlc14_skv_inf_warp_grinder_0"],
}
LO_AP_INF_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_skavenslaves_0"],
}

HI_ARM_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_1"],
}
LO_ARM_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_skavenslaves_0"],
}

HI_AP_SH_TRAIN = {
    "emp": ["wh_main_emp_inf_handgunners", "wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],
}
HI_AP_SH_HELD = {
    "emp": ["wh3_dlc25_emp_inf_nuln_ironsides"],
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],
}
LO_AP_SH_TRAIN = {
    "emp": ["wh2_dlc13_emp_inf_archers_0", "wh2_dlc13_emp_inf_huntsmen_0"],
    "skv": ["wh2_main_skv_inf_skavenslave_slingers_0", "wh2_main_skv_inf_gutter_runner_slingers_0"],
}
LO_AP_SH_HELD = {
    "emp": ["wh_main_emp_inf_crossbowmen"],
    "skv": ["wh2_main_skv_inf_night_runners_1"],
}
SNIPERS = {
    "emp": ["wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],
}
SH_RANGES = {
    "wh_main_emp_inf_handgunners": 145.0,
    "wh3_dlc25_emp_inf_nuln_ironsides": 145.0,
    "wh3_dlc25_emp_inf_hochland_long_rifles": 260.0,
    "wh2_dlc12_skv_inf_warplock_jezzails_0": 275.0,
    "wh2_dlc12_skv_inf_ratling_gun_0": 145.0,
    "wh2_dlc13_emp_inf_archers_0": 130.0,
    "wh_main_emp_inf_crossbowmen": 160.0,
    "wh2_dlc13_emp_inf_huntsmen_0": 160.0,
    "wh2_main_skv_inf_skavenslave_slingers_0": 120.0,
    "wh2_main_skv_inf_gutter_runner_slingers_0": 140.0,
    "wh2_main_skv_inf_night_runners_1": 140.0,
}

DRILLS = ("TI1", "TI2", "TL2_LORD", "TL2_WAVER", "TS5", "TS7")
HELD_AXES = ("unit", "factions", "map")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


@contextlib.contextmanager
def ctx_s4(enemy_lord=True):
    """Context for Stage 4 Wave 1: 3-group mode (infantry + lord + ranged) with lord_group.enemy_lord=True."""
    c = scfg()
    keys = ("lord_script", "lord_buttons", "enemy_lord_fights", "ranged_group")
    old = {k: c.get(k) for k in keys}
    old_lg = copy.deepcopy(c.get("lord_group") or {})
    c.update(lord_script="group", lord_buttons=False, enemy_lord_fights=bool(enemy_lord), ranged_group=True)
    lg = dict(old_lg)
    lg["enemy_lord"] = bool(enemy_lord)
    c["lord_group"] = lg
    try:
        yield
    finally:
        c.update(old)
        c["lord_group"] = old_lg


def _factions(rnd, held):
    if held == "factions":
        return "skv", "skv"
    return rnd.choice((("emp", "skv"), ("skv", "emp"), ("emp", "emp")))


def _map_name(rnd, held):
    if held == "map":
        return _HELD_MAP
    return "ksl_plains_01" if rnd.random() < 0.25 else "flat"


def _make_ti1(seed, held=None):
    """TI-1 (Anti-Large Match): 2 anvils pinning 1 large + 1 small enemy; 1 bvl striker + 1 non-bvl striker
    placed so naive nearest crosses (bvl closer to small, non-bvl closer to large -> must cross-match!).
    Twin TI1N: enemies halted out of melee -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 101)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    anv1 = rnd.choice(NO_BVL_TRAIN[f1])
    anv2 = rnd.choice(NO_BVL_TRAIN[f1])
    bvl_u = rnd.choice(BVL_HELD[f1] if held == "unit" else BVL_TRAIN[f1])
    nbvl_u = rnd.choice(NO_BVL_HELD[f1] if held == "unit" else NO_BVL_TRAIN[f1])
    en_lg = rnd.choice(LARGE_HELD[f2] if held == "unit" else LARGE_TRAIN[f2])
    en_sm = rnd.choice(NO_BVL_TRAIN[f2])

    s0 = rnd.uniform(-45.0, 45.0)
    f0 = rnd.uniform(-10.0, 15.0)
    flip = rnd.choice((-1.0, 1.0))
    # Anvils at s0 +- 28m, f0 + 30m; strikers behind at f0 - 8m, crossed laterally by +-20m (delta_dist <= 35m < 60m)
    p_mine = [
        (*SP.world(mz, s0 - flip * 28.0, f0 + 30.0), b1),   # anvil 0 faces small
        (*SP.world(mz, s0 + flip * 28.0, f0 + 30.0), b1),   # anvil 1 faces large
        (*SP.world(mz, s0 - flip * 20.0, f0 - 8.0), b1),    # bvl striker (closer to small -> must cross to large!)
        (*SP.world(mz, s0 + flip * 20.0, f0 - 8.0), b1),    # non-bvl striker (closer to large -> must cross to small!)
    ]
    p_en_cause = [
        (*SP.world(mz, s0 - flip * 28.0, f0 + 52.0), b2),   # small charges anvil 0
        (*SP.world(mz, s0 + flip * 28.0, f0 + 52.0), b2),   # large charges anvil 1
    ]
    p_en_twin = [
        (*SP.world(mz, s0 - flip * 28.0, f0 + 110.0), b2),
        (*SP.world(mz, s0 + flip * 28.0, f0 + 110.0), b2),
    ]
    lx1, lz1 = SP.world(mz, s0, f0 - 45.0)
    lx2, lz2 = SP.world(mz, s0, f0 + 220.0)

    mine = [anv1, anv2, bvl_u, nbvl_u]
    theirs = [en_sm, en_lg]
    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None] * len(theirs)},
        "steady_boost": {"theirs": [True, True]},
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["places_theirs"] = p_en_cause
    cause["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    cause["recipe"] = "S4.TI1"
    cause["s4"] = {
        "drill": "TI1", "kind": "TI1", "cause": True, "held": held,
        "bvl_slot": 1 + 2, "nbvl_slot": 1 + 3,
        "small_slot": PER_SIDE + 1 + 0, "large_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TI1N"
    twin["s4"] = {"drill": "TI1", "kind": "TI1N", "cause": False, "held": held}
    return cause, twin


def _make_ti2(seed, held=None):
    """TI-2 (AP-to-Armor Match): 2 anvils pinning 1 high-armor (>=70) + 1 low-armor (<=30) small enemy;
    1 high-AP striker + 1 low-AP striker placed crossed (high-AP closer to low-armor, low-AP closer to high-armor).
    Twin TI2N: halted enemies -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 202)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    anv1 = rnd.choice(LO_AP_INF_TRAIN[f1])
    anv2 = rnd.choice(LO_AP_INF_TRAIN[f1])
    hi_ap = rnd.choice(HI_AP_INF_HELD[f1] if held == "unit" else HI_AP_INF_TRAIN[f1])
    lo_ap = rnd.choice(LO_AP_INF_TRAIN[f1])
    en_hi = rnd.choice(HI_ARM_EN_TRAIN[f2])
    en_lo = rnd.choice(LO_ARM_EN_TRAIN[f2])

    s0 = rnd.uniform(-45.0, 45.0)
    f0 = rnd.uniform(-10.0, 15.0)
    flip = rnd.choice((-1.0, 1.0))
    p_mine = [
        (*SP.world(mz, s0 - flip * 26.0, f0 + 30.0), b1),
        (*SP.world(mz, s0 + flip * 26.0, f0 + 30.0), b1),
        (*SP.world(mz, s0 - flip * 18.0, f0 - 6.0), b1),    # high-AP closer to low-armor -> crosses to high-armor
        (*SP.world(mz, s0 + flip * 18.0, f0 - 6.0), b1),    # low-AP closer to high-armor -> crosses to low-armor
    ]
    p_en_cause = [
        (*SP.world(mz, s0 - flip * 26.0, f0 + 52.0), b2),   # low-armor
        (*SP.world(mz, s0 + flip * 26.0, f0 + 52.0), b2),   # high-armor
    ]
    p_en_twin = [
        (*SP.world(mz, s0 - flip * 26.0, f0 + 110.0), b2),
        (*SP.world(mz, s0 + flip * 26.0, f0 + 110.0), b2),
    ]
    lx1, lz1 = SP.world(mz, s0, f0 - 45.0)
    lx2, lz2 = SP.world(mz, s0, f0 + 220.0)

    mine = [anv1, anv2, hi_ap, lo_ap]
    theirs = [en_lo, en_hi]
    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None] * len(theirs)},
        "steady_boost": {"theirs": [True, True]},
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["places_theirs"] = p_en_cause
    cause["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    cause["recipe"] = "S4.TI2"
    cause["s4"] = {
        "drill": "TI2", "kind": "TI2", "cause": True, "held": held,
        "hi_ap_slot": 1 + 2, "lo_ap_slot": 1 + 3,
        "lo_arm_slot": PER_SIDE + 1 + 0, "hi_arm_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TI2N"
    twin["s4"] = {"drill": "TI2", "kind": "TI2N", "cause": False, "held": held}
    return cause, twin


def _make_tl2_lord(seed, held=None):
    """TL-2a (Vulnerable Enemy Lord): enemy lord engaged/bound with our infantry at hp=0.35 (<0.50) while our lord
    has hp=1.0 (>=0.65) -> strike enemy lord!
    Twin TL2N_LORD: healthy enemy lord (hp=0.85 >= 0.50) or low own lord hp (0.50 < 0.65) -> follow TL-1 / KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 303)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-10.0, 10.0)
    mine = [rnd.choice(LO_AP_INF_TRAIN[f1]), rnd.choice(LO_AP_INF_TRAIN[f1])]
    theirs = [rnd.choice(LO_AP_INF_TRAIN[f2])]
    p_mine = [(*SP.world(mz, s0 - 20.0, f0 + 15.0), b1), (*SP.world(mz, s0 + 20.0, f0 + 15.0), b1)]
    p_theirs = [(*SP.world(mz, s0 + 20.0, f0 + 42.0), b2)]
    lx1, lz1 = SP.world(mz, s0, f0 - 10.0)
    lx2, lz2 = SP.world(mz, s0 - 20.0, f0 + 35.0)   # enemy lord right in front of anvil 0

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine, "places_theirs": p_theirs,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None, None], "theirs": [None]},
        "plan_theirs": [{"kind": "halt", "k": 0, "gap": 300.0, "run": False}],
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["recipe"] = "S4.TL2_LORD"
    cause["s4"] = {
        "drill": "TL2_LORD", "kind": "TL2_LORD", "cause": True, "held": held,
        "own_lord_hp": 1.0, "enemy_lord_hp": 0.35, "target_slot": PER_SIDE,
    }

    twin = copy.deepcopy(base)
    twin["recipe"] = "S4.TL2N_LORD"
    # Alternate healthy enemy lord (hp=0.85) and low own lord hp (hp=0.50)
    low_own = (int(seed) % 2 == 1)
    twin["s4"] = {
        "drill": "TL2_LORD", "kind": "TL2N_LORD", "cause": False, "held": held,
        "own_lord_hp": 0.50 if low_own else 1.0,
        "enemy_lord_hp": 0.35 if low_own else 0.85,
        "twin_mode": "low_own_hp" if low_own else "healthy_elord",
    }
    return cause, twin


def _make_tl2_waver(seed, held=None):
    """TL-2b (Bound Wavering/Shaken): 2 bound enemies (farther wavering/shaken, nearer steady) -> lord finishes wavering!
    Twin TL2N_WAVER: unbound halted enemies -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 404)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-10.0, 10.0)
    mine = [rnd.choice(LO_AP_INF_TRAIN[f1]), rnd.choice(LO_AP_INF_TRAIN[f1])]
    theirs = [rnd.choice(LO_AP_INF_TRAIN[f2]), rnd.choice(LO_AP_INF_TRAIN[f2])]
    p_mine = [(*SP.world(mz, s0 - 20.0, f0 + 20.0), b1), (*SP.world(mz, s0 + 30.0, f0 + 25.0), b1)]
    p_en_cause = [(*SP.world(mz, s0 - 20.0, f0 + 42.0), b2), (*SP.world(mz, s0 + 30.0, f0 + 47.0), b2)]
    p_en_twin = [(*SP.world(mz, s0 - 20.0, f0 + 110.0), b2), (*SP.world(mz, s0 + 30.0, f0 + 115.0), b2)]
    lx1, lz1 = SP.world(mz, s0 - 15.0, f0 - 8.0)   # closer to enemy 0 (steady), farther from enemy 1 (wavering!)
    lx2, lz2 = SP.world(mz, s0, f0 + 220.0)

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None, None], "theirs": [0.48, 0.48]},
        "steady_boost": {"theirs": [True, False]},
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["places_theirs"] = p_en_cause
    cause["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    cause["waver_theirs"] = [False, True]
    cause["recipe"] = "S4.TL2_WAVER"
    cause["s4"] = {
        "drill": "TL2_WAVER", "kind": "TL2_WAVER", "cause": True, "held": held,
        "target_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["steady_boost"] = {"theirs": [True, True]}
    twin["recipe"] = "S4.TL2N_WAVER"
    twin["s4"] = {"drill": "TL2_WAVER", "kind": "TL2N_WAVER", "cause": False, "held": held}
    return cause, twin


def _make_ts5(seed, held=None):
    """TS-5 (Shooter AP/Monster Match): advancing contrasting enemies (armour >= 70 | large) vs (armour <= 30 & small)
    with the WRONG subtype closer to our shooters -> high-AP shooters pick high-armor/large, low-AP pick low-armor small!
    Twins TS5N: cycle same-class (no contrast), nearest-matches (fire-at-will already right), and halted (idle) -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 505)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    is_hi_shooter = (int(seed) % 2 == 0)
    sh_pool = (HI_AP_SH_HELD[f1] if held == "unit" else HI_AP_SH_TRAIN[f1]) if is_hi_shooter else (
        LO_AP_SH_HELD[f1] if held == "unit" else LO_AP_SH_TRAIN[f1]
    )
    n_sh = rnd.choice((2, 3))
    sh_keys = [rnd.choice(sh_pool) for _ in range(n_sh)]
    inf_keys = [rnd.choice(LO_AP_INF_TRAIN[f1])]
    min_rng = min(SH_RANGES[k] for k in sh_keys)

    en_hi = rnd.choice((LARGE_HELD[f2] if held == "unit" else LARGE_TRAIN[f2]) if rnd.random() < 0.55 else HI_ARM_EN_TRAIN[f2])
    en_lo = rnd.choice(LO_ARM_EN_TRAIN[f2])

    s0 = rnd.uniform(-45.0, 45.0)
    f0 = rnd.uniform(-15.0, 15.0)
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 38.0, f0), b1) for i in range(n_sh)]
    # Infantry on flank for clear direct-fire LOS
    flank = rnd.choice((-1.0, 1.0))
    places_inf = [(*SP.world(mz, s0 + flank * 85.0, f0 + 25.0), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)
    lx2, lz2 = SP.world(mz, s0, f0 + min_rng + 180.0)

    d_near = min_rng * rnd.uniform(0.55, 0.65)
    d_far = min_rng * rnd.uniform(0.74, 0.84)
    # Wrong subtype closer: high-AP shooter sees low-armor closer, high-armor/large farther (and vice versa)
    en_near_key, en_far_key = (en_lo, en_hi) if is_hi_shooter else (en_hi, en_lo)
    p_near = (*SP.world(mz, s0 - flank * 18.0, f0 + d_near), b2)
    p_far = (*SP.world(mz, s0 + flank * 18.0, f0 + d_far), b2)

    mine = inf_keys + sh_keys
    p_mine = places_inf + places_sh
    theirs_cause = [en_near_key, en_far_key]
    p_theirs = [p_near, p_far]

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs_cause, "places_mine": p_mine, "places_theirs": p_theirs,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None, None]},
        "steady_boost": {"theirs": [True, True]},
        "enemy": "scene", "limit": 120, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    # Both enemies advance toward our flank infantry (closing >= 1.0 m/s toward shooters too!)
    cause["plan_theirs"] = [
        {"kind": "at", "k": 1, "run": False},
        {"kind": "at", "k": 1, "run": False},
    ]
    cause["recipe"] = "S4.TS5"
    cause["s4"] = {
        "drill": "TS5", "kind": "TS5", "cause": True, "held": held,
        "shooter_ap": "high" if is_hi_shooter else "low",
        "target_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    tmode = ("same_class", "nearest_ok", "halted")[int(seed) % 3]
    if tmode == "same_class":
        same_k = en_lo if is_hi_shooter else en_hi
        twin["theirs"] = [same_k, same_k]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    elif tmode == "nearest_ok":
        # Swap near/far so nearest ALREADY matches shooter's AP class -> KEEP!
        twin["theirs"] = [en_far_key, en_near_key]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    else:
        # Both halted out of melee (matches TS-1..4 parent quiet twins!) -> KEEP!
        twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                               {"kind": "halt", "k": 0, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TS5N"
    twin["s4"] = {"drill": "TS5", "kind": "TS5N", "cause": False, "held": held, "twin_mode": tmode}
    return cause, twin


def _make_ts7(seed, held=None):
    """TS-7 (Sniper Lord-Hunt Out-of-Melee ONLY): snipers (Hochland Long Rifles / Warplock Jezzails, p39=1 & p29>=0.50)
    with unengaged (~m) enemy lord (p36=1) in range -> shoot lord!
    CRITICAL quiet twin TS7N: enemy lord IN MELEE (m == 1, fighting our infantry where sim single_entity_in_melee = 0.0!)
    -> strictly KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 707)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    sn_key = rnd.choice(SNIPERS[f1])
    n_sh = rnd.choice((2, 3))
    sh_keys = [sn_key] * n_sh
    inf_keys = [rnd.choice(LO_AP_INF_TRAIN[f1])]
    en_keys = [rnd.choice(LO_ARM_EN_TRAIN[f2])]
    rng_m = SH_RANGES[sn_key]

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-15.0, 15.0)
    flank = rnd.choice((-1.0, 1.0))
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 38.0, f0), b1) for i in range(n_sh)]
    # Infantry on flank (clear direct-fire LOS to enemy lord)
    inf_s, inf_f = s0 + flank * 75.0, f0 + 90.0
    places_inf = [(*SP.world(mz, inf_s, inf_f), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)

    # Enemy infantry closer (~130m), enemy lord unengaged farther (~185-225m <= 260m)
    en_place = [(*SP.world(mz, s0 - flank * 35.0, f0 + 130.0), b2)]
    el_cause = (*SP.world(mz, s0 + flank * 10.0, f0 + rnd.uniform(175.0, min(rng_m - 25.0, 225.0))), b2)
    # Twin TS7N: enemy lord RIGHT ON TOP of our flank infantry (enters melee m == 1 immediately -> KEEP!)
    el_twin = (*SP.world(mz, inf_s, inf_f + 6.0), b2)

    mine = inf_keys + sh_keys
    p_mine = places_inf + places_sh
    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": en_keys, "places_mine": p_mine, "places_theirs": en_place,
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None]},
        "steady_boost": {"theirs": [True]},
        "plan_theirs": [{"kind": "halt", "k": 0, "gap": 300.0, "run": False}],
        "enemy": "scene", "limit": 120, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["lords"] = {1: (float(lx1), float(lz1), b1), 2: el_cause}
    cause["recipe"] = "S4.TS7"
    cause["s4"] = {
        "drill": "TS7", "kind": "TS7", "cause": True, "held": held,
        "target_slot": PER_SIDE, "enemy_lord_in_melee": False,
    }

    twin = copy.deepcopy(base)
    twin["lords"] = {1: (float(lx1), float(lz1), b1), 2: el_twin}
    twin["recipe"] = "S4.TS7N"
    twin["s4"] = {
        "drill": "TS7", "kind": "TS7N", "cause": False, "held": held,
        "target_slot": None, "enemy_lord_in_melee": True,
    }
    return cause, twin


_BUILDERS = {
    "TI1": _make_ti1,
    "TI2": _make_ti2,
    "TL2_LORD": _make_tl2_lord,
    "TL2_WAVER": _make_tl2_waver,
    "TS5": _make_ts5,
    "TS7": _make_ts7,
}


def set_specs(n, seed0, split="train", held=None, drills=DRILLS):
    """Build n balanced Stage 4 Wave 1 scenes (50% cause / 50% paired quiet twins across all 5 drills)."""
    assert_seed_range(split, seed0, max(n // 2, 1))
    out = []
    i = 0
    while len(out) < n:
        d = drills[i % len(drills)]
        c_sp, t_sp = _BUILDERS[d](int(seed0) + i, held=held)
        out.append(c_sp)
        if len(out) < n:
            out.append(t_sp)
        i += 1
    return out[:n]


def held_specs(n=108, seed0=820_000_000):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, split="H4", held=ax)
    return out
