"""Scene generator for Tactic Stage 4 Complete (Packs 1-4: 8 Subtype-Targeted Drills across ALL 3 groups):
  Pack 1 (grp 0 Infantry):
    - TI1  / TI1N        : Anti-Large Match (bvl >= 6 vs bvl == 0 on pinned large vs small)
    - TI2  / TI2N        : AP-to-Armor Match (high-AP vs low-AP on pinned armour >= 70 vs <= 30, including
                           Greatswords bvl==0 hi-AP vs armored large + cheap small!)
  Pack 2 (grp 1 Lord):
    - TL2_LORD / TL2N_LORD   : Bound vulnerable enemy lord (lord_hp shared in TacticSide.start for train & exam!)
    - TL2_WAVER / TL2N_WAVER : Bound wavering non-expendable enemy (uses real `waver={'theirs': [False, True]}`!)
    - TL3_CRISIS / TL3N_CRISIS: Lord Crisis Anchor — exact witness <-> target pair where ONLY anvil 1's morale flips!
  Pack 3 (grp 2 Shooters):
    - TS5  / TS5N        : Shooter AP / Anti-Large Match (high-AP, low-AP, AND Huntsmen m_bvl=8 -> large!)
    - TS7  / TS7N        : Sniper Lord-Hunt Out-of-Melee ONLY & <= 235m (includes melee twin AND 234m vs 236m boundary twins!)
  Pack 4 (grp 2 Shooters):
    - TS6  / TS6N        : Avoid Frontal Shields (low-AP non-bvl non-blast; includes 59 deg vs 61 deg & flank/rear twins!)
    - TS8  / TS8N        : Ignore Expendable Chaff (p55 == 1 closer vs non-expendable within +60 m -> shoot non-expendable!)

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
# Non-expendable low-AP infantry (safe for TL-2/TL-3/TS-5 without triggering p55 expendable rules!)
LO_AP_INF_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrats_1"],
}

HI_ARM_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_1"],
}
# Strictly non-expendable low-armour small targets (0% conflict between TS-5 and TS-8!)
LO_ARM_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrats_1"],
}

# Shielded vs unshielded low-armour small non-expendable targets for TS-6
SHIELDED_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_swordsmen"],
    "skv": ["wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1"],
}
UNSHIELDED_EN_TRAIN = {
    "emp": ["wh_main_emp_inf_spearmen_0", "wh_dlc04_emp_inf_flagellants_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_plague_monks"],
}

# Expendable chaff targets for TS-8 (p55 == 1)
EXPENDABLE_EN = {
    "skv": ["wh2_main_skv_inf_skavenslaves_0", "wh2_main_skv_inf_skavenslave_spearmen_0"],
}

HI_AP_SH_TRAIN = {
    "emp": ["wh_main_emp_inf_handgunners", "wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],
}
HI_AP_SH_HELD = {
    "emp": ["wh3_dlc25_emp_inf_nuln_ironsides"],
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],
}
# Huntsmen moved OUT of LO_AP_SH_TRAIN into BVL_SH_TRAIN (missile.bonus_v_large = 8 -> anti-large!)
BVL_SH_TRAIN = {
    "emp": ["wh2_dlc13_emp_inf_huntsmen_0"],
    "skv": [],
}
LO_AP_SH_TRAIN = {
    "emp": ["wh2_dlc13_emp_inf_archers_0"],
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
    "wh2_dlc13_emp_inf_archers_0": 120.0,
    "wh_main_emp_inf_crossbowmen": 160.0,
    "wh2_dlc13_emp_inf_huntsmen_0": 180.0,
    "wh2_main_skv_inf_skavenslave_slingers_0": 120.0,
    "wh2_main_skv_inf_gutter_runner_slingers_0": 145.0,
    "wh2_main_skv_inf_night_runners_1": 120.0,
}

PACK_DRILLS = {
    1: ("TI1", "TI2"),
    2: ("TL2_LORD", "TL2_WAVER", "TL3_CRISIS"),
    3: ("TS5", "TS7"),
    4: ("TS6", "TS8"),
}
DRILLS = ("TI1", "TI2", "TL2_LORD", "TL2_WAVER", "TL3_CRISIS", "TS5", "TS7", "TS6", "TS8")
HELD_AXES = ("unit", "factions", "map")


def drills_for_pack(pack):
    if pack is None or str(pack) == "all":
        return DRILLS
    return PACK_DRILLS[int(pack)]


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


@contextlib.contextmanager
def ctx_s4(enemy_lord=True):
    """Context for Stage 4: 3-group mode (infantry + lord + ranged) with lord_group.enemy_lord=True."""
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


# ------------------------------------------------------------------ Pack 1: TI-1 + TI-2

def _make_ti1(seed, held=None, variant_idx=None):
    """TI-1 (Anti-Large Match): 2 anvils pinning 1 large + 1 small enemy; 1 bvl striker + 1 non-bvl low-AP striker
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
    p_mine = [
        (*SP.world(mz, s0 - flip * 28.0, f0 + 30.0), b1),
        (*SP.world(mz, s0 + flip * 28.0, f0 + 30.0), b1),
        (*SP.world(mz, s0 - flip * 20.0, f0 - 8.0), b1),    # bvl striker closer to small -> crosses to large!
        (*SP.world(mz, s0 + flip * 20.0, f0 - 8.0), b1),    # non-bvl striker closer to large -> crosses to small!
    ]
    p_en_cause = [
        (*SP.world(mz, s0 - flip * 28.0, f0 + 52.0), b2),   # small
        (*SP.world(mz, s0 + flip * 28.0, f0 + 52.0), b2),   # large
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
        "drill": "TI1", "pack": 1, "kind": "TI1", "cause": True, "held": held,
        "bvl_slot": 1 + 2, "nbvl_slot": 1 + 3,
        "small_slot": PER_SIDE + 1 + 0, "large_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TI1N"
    twin["s4"] = {"drill": "TI1", "pack": 1, "kind": "TI1N", "cause": False, "held": held}
    return cause, twin


def _make_ti2(seed, held=None, variant_idx=None):
    """TI-2 (AP-to-Armor Match): 2 anvils pinning 1 high-armor (>=70) + 1 low-armor (<=30) enemy;
    1 high-AP striker + 1 low-AP striker placed crossed (high-AP closer to low-armor, low-AP closer to high-armor).
    50% of train/V4/S4/map scenes use Greatswords (bvl==0, hi-AP) facing cheap small + armored LARGE Empire Knights
    to exercise Pack 1's explicit TI-2-before-TI-1 priority for bvl==0 high-AP units!
    Twin TI2N: halted enemies -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 202)
    c = scfg()
    v = int(variant_idx) if variant_idx is not None else int(seed)
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    armored_large_case = (v % 2 == 0) and (held not in ("factions", "unit"))
    if armored_large_case:
        f1, f2 = "emp", "emp"
    anv1 = rnd.choice(LO_AP_INF_TRAIN[f1])
    anv2 = rnd.choice(LO_AP_INF_TRAIN[f1])
    if armored_large_case:
        hi_ap = "wh_main_emp_inf_greatswords"
        en_hi = "wh_main_emp_cav_empire_knights"   # large AND armour=110 -> tests TI-2 > TI-1 for bvl=0 hi-AP!
    else:
        hi_ap = rnd.choice(HI_AP_INF_HELD[f1] if held == "unit" else HI_AP_INF_TRAIN[f1])
        en_hi = rnd.choice(HI_ARM_EN_TRAIN[f2])
    lo_ap = rnd.choice(LO_AP_INF_TRAIN[f1])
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
        "drill": "TI2", "pack": 1, "kind": "TI2", "cause": True, "held": held,
        "hi_ap_slot": 1 + 2, "lo_ap_slot": 1 + 3,
        "lo_arm_slot": PER_SIDE + 1 + 0, "hi_arm_slot": PER_SIDE + 1 + 1,
        "armored_large_case": armored_large_case,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TI2N"
    twin["s4"] = {"drill": "TI2", "pack": 1, "kind": "TI2N", "cause": False, "held": held}
    return cause, twin


# ------------------------------------------------------------------ Pack 2: TL-2 + TL-3

def _make_tl2_lord(seed, held=None, variant_idx=None):
    """TL-2a (Vulnerable Enemy Lord): enemy lord engaged/bound with our infantry at hp=0.35 (<0.50) while our lord
    has hp=1.0 (>=0.65) -> strike enemy lord!
    Uses shared spec['lord_hp'] handled by TacticSide.start in BOTH train AND exam!
    Twin TL2N_LORD: healthy enemy lord (hp=0.85) or low own lord hp (0.50) -> KEEP!"""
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
    lx2, lz2 = SP.world(mz, s0 - 20.0, f0 + 35.0)

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine, "places_theirs": p_theirs,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None, None], "theirs": [None]},
        "steady_boost": {"mine": [True, True]},
        "plan_theirs": [{"kind": "halt", "k": 0, "gap": 300.0, "run": False}],
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["lord_hp"] = {"mine": 1.0, "theirs": 0.35}
    cause["recipe"] = "S4.TL2_LORD"
    cause["s4"] = {
        "drill": "TL2_LORD", "pack": 2, "kind": "TL2_LORD", "cause": True, "held": held,
        "own_lord_hp": 1.0, "enemy_lord_hp": 0.35, "target_slot": PER_SIDE,
    }

    twin = copy.deepcopy(base)
    v = int(variant_idx) if variant_idx is not None else int(seed)
    low_own = (v % 2 == 1)
    twin["lord_hp"] = {"mine": 0.50 if low_own else 1.0, "theirs": 0.35 if low_own else 0.85}
    twin["recipe"] = "S4.TL2N_LORD"
    twin["s4"] = {
        "drill": "TL2_LORD", "pack": 2, "kind": "TL2N_LORD", "cause": False, "held": held,
        "own_lord_hp": twin["lord_hp"]["mine"], "enemy_lord_hp": twin["lord_hp"]["theirs"],
        "twin_mode": "low_own_hp" if low_own else "healthy_elord",
    }
    return cause, twin


def _make_tl2_waver(seed, held=None, variant_idx=None):
    """TL-2b (Bound Wavering Non-Expendable): 2 bound non-expendable enemies (nearer steady, farther wavering via real
    `waver={'theirs': [False, True]}`) -> lord finishes wavering enemy 1!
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
    theirs = [rnd.choice(LO_ARM_EN_TRAIN[f2]), rnd.choice(LO_ARM_EN_TRAIN[f2])]
    p_mine = [(*SP.world(mz, s0 - 20.0, f0 + 20.0), b1), (*SP.world(mz, s0 + 30.0, f0 + 25.0), b1)]
    p_en_cause = [(*SP.world(mz, s0 - 20.0, f0 + 42.0), b2), (*SP.world(mz, s0 + 30.0, f0 + 47.0), b2)]
    p_en_twin = [(*SP.world(mz, s0 - 20.0, f0 + 60.0), b2), (*SP.world(mz, s0 + 30.0, f0 + 65.0), b2)]
    lx1, lz1 = SP.world(mz, s0 - 15.0, f0 - 8.0)   # closer to enemy 0 (steady), farther from enemy 1 (wavering!)
    lx2, lz2 = SP.world(mz, s0, f0 + 220.0)

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        # Equal worn=0.45 on BOTH enemies (prevents HP guessing!) so enemy 1 stays genuinely wavering (w=1, r=0) at mt>=2
        # while enemy 0 stays steady via steady_boost!
        "worn": {"mine": [None, None], "theirs": [0.45, 0.45]},
        "steady_boost": {"mine": [True, True], "theirs": [True, False]},
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["places_theirs"] = p_en_cause
    cause["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    cause["waver"] = {"theirs": [False, True]}
    cause["recipe"] = "S4.TL2_WAVER"
    cause["s4"] = {
        "drill": "TL2_WAVER", "pack": 2, "kind": "TL2_WAVER", "cause": True, "held": held,
        "target_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    twin["places_theirs"] = p_en_twin
    twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                           {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    twin["steady_boost"] = {"mine": [True, True], "theirs": [True, True]}
    twin["recipe"] = "S4.TL2N_WAVER"
    twin["s4"] = {"drill": "TL2_WAVER", "pack": 2, "kind": "TL2N_WAVER", "cause": False, "held": held}
    return cause, twin


def _make_tl3_crisis(seed, held=None, variant_idx=None):
    """TL-3 (Lord Crisis Anchor): 2 friendly non-expendable anchor infantry pinning 2 steady enemies:
      - Anvil 0 (nearer our lord) is steady and fights Enemy 0.
      - Anvil 1 (farther from our lord) is WAVERING (`waver={'mine': [False, True]}`) and fights Enemy 1!
    Lord must cross to reinforce Anvil 1 by attacking Enemy 1 (preserving exact witness <-> target link)!
    Twin TL3N_CRISIS: IDENTICAL geometry & enemies, ONLY Anvil 1's morale flips to steady -> lord picks nearer Enemy 0 (TL-1)
    or when enemies halted -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 455)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-10.0, 10.0)
    mine = [rnd.choice(LO_AP_INF_TRAIN[f1]), rnd.choice(LO_AP_INF_TRAIN[f1])]
    theirs = [rnd.choice(LO_ARM_EN_TRAIN[f2]), rnd.choice(LO_ARM_EN_TRAIN[f2])]
    p_mine = [(*SP.world(mz, s0 - 22.0, f0 + 20.0), b1), (*SP.world(mz, s0 + 32.0, f0 + 25.0), b1)]
    p_en = [(*SP.world(mz, s0 - 22.0, f0 + 42.0), b2), (*SP.world(mz, s0 + 32.0, f0 + 47.0), b2)]
    p_en_halt = [(*SP.world(mz, s0 - 22.0, f0 + 60.0), b2), (*SP.world(mz, s0 + 32.0, f0 + 65.0), b2)]
    lx1, lz1 = SP.world(mz, s0 - 18.0, f0 - 6.0)   # clearly nearer Enemy 0 than Enemy 1
    lx2, lz2 = SP.world(mz, s0, f0 + 220.0)

    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": theirs, "places_mine": p_mine,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None, None], "theirs": [None, None]},
        "steady_boost": {"mine": [True, False], "theirs": [True, True]},
        "enemy": "scene", "limit": 150, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["places_theirs"] = p_en
    cause["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    # Anvil 1 is genuinely in crisis (worn hp=0.40 < TL3_WIT_HP_MAX=0.45 AND wavering w=1) at mt>=2!
    cause["worn"] = {"mine": [None, 0.40], "theirs": [None, None]}
    cause["waver"] = {"mine": [False, True]}       # ONLY Anvil 1 (fighting Enemy 1) is in crisis!
    cause["recipe"] = "S4.TL3_CRISIS"
    cause["s4"] = {
        "drill": "TL3_CRISIS", "pack": 2, "kind": "TL3_CRISIS", "cause": True, "held": held,
        "target_slot": PER_SIDE + 1 + 1, "crisis_witness": 1 + 1,
    }

    twin = copy.deepcopy(base)
    # Alternate exact morale-flip contrast (steady -> TL-1 nearer Enemy 0, NOT Enemy 1!) and quiet halted twin (KEEP)
    v = int(variant_idx) if variant_idx is not None else int(seed)
    halt_mode = (v % 2 == 1)
    if halt_mode:
        twin["places_theirs"] = p_en_halt
        twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                               {"kind": "halt", "k": 1, "gap": 300.0, "run": False}]
    else:
        twin["places_theirs"] = p_en
        twin["plan_theirs"] = [{"kind": "at", "k": 0, "run": True}, {"kind": "at", "k": 1, "run": True}]
    twin["steady_boost"] = {"mine": [True, True], "theirs": [True, True]}
    twin["recipe"] = "S4.TL3N_CRISIS"
    twin["s4"] = {
        "drill": "TL3_CRISIS", "pack": 2, "kind": "TL3N_CRISIS", "cause": False, "held": held,
        "twin_mode": "halted" if halt_mode else "steady_flip",
        "nearer_slot": None if halt_mode else (PER_SIDE + 1 + 0),
    }
    return cause, twin


# ------------------------------------------------------------------ Pack 3: TS-5 (w/ Huntsmen m_bvl) + TS-7 (<= 235m)

def _make_ts5(seed, held=None, variant_idx=None):
    """TS-5 (Shooter AP / Anti-Large Match): advancing contrasting enemies with the WRONG subtype closer:
      - high_ap shooters: target high-armor/large (farther) over low-armor small (closer)
      - low_ap shooters : target low-armor small (farther) over high-armor/large (closer)
      - bvl shooters (Huntsmen m_bvl=8): target LARGE (farther) over small (closer)!
    Twins TS5N: 50% active (same_class / nearest_ok) + 50% halted -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 505)
    c = scfg()
    v = int(variant_idx) if variant_idx is not None else int(seed)
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    mode = ("high", "low", "bvl")[v % 3]
    if mode == "bvl":
        if held in ("factions", "unit"):
            mode = "high" if (v % 2 == 0) else "low"
        else:
            f1 = "emp"

    if mode == "bvl":
        sh_pool = BVL_SH_TRAIN["emp"]
    elif mode == "high":
        sh_pool = HI_AP_SH_HELD[f1] if held == "unit" else HI_AP_SH_TRAIN[f1]
    else:
        sh_pool = LO_AP_SH_HELD[f1] if held == "unit" else LO_AP_SH_TRAIN[f1]

    n_sh = rnd.choice((2, 3))
    sh_keys = [rnd.choice(sh_pool) for _ in range(n_sh)]
    inf_keys = [rnd.choice(LO_AP_INF_TRAIN[f1])]
    min_rng = min(SH_RANGES[k] for k in sh_keys)

    if mode == "bvl":
        en_hi = rnd.choice(LARGE_HELD[f2] if held == "unit" else LARGE_TRAIN[f2])
    else:
        en_hi = rnd.choice((LARGE_HELD[f2] if held == "unit" else LARGE_TRAIN[f2]) if rnd.random() < 0.55 else HI_ARM_EN_TRAIN[f2])
    en_lo = rnd.choice(LO_ARM_EN_TRAIN[f2])

    s0 = rnd.uniform(-45.0, 45.0)
    f0 = rnd.uniform(-15.0, 15.0)
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 38.0, f0), b1) for i in range(n_sh)]
    flank = rnd.choice((-1.0, 1.0))
    places_inf = [(*SP.world(mz, s0 + flank * 85.0, f0 + 25.0), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)
    lx2, lz2 = SP.world(mz, s0, f0 + min_rng + 180.0)

    d_near = min_rng * rnd.uniform(0.55, 0.65)
    d_far = min_rng * rnd.uniform(0.74, 0.84)
    en_near_key, en_far_key = (en_lo, en_hi) if mode in ("high", "bvl") else (en_hi, en_lo)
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
    cause["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    cause["recipe"] = "S4.TS5"
    cause["s4"] = {
        "drill": "TS5", "pack": 3, "kind": "TS5", "cause": True, "held": held,
        "shooter_mode": mode, "target_slot": PER_SIDE + 1 + 1,
    }

    twin = copy.deepcopy(base)
    tmode = ("same_class", "halted", "nearest_ok", "halted")[v % 4]
    if tmode == "same_class":
        same_k = en_lo if mode in ("high", "bvl") else en_hi
        twin["theirs"] = [same_k, same_k]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    elif tmode == "nearest_ok":
        twin["theirs"] = [en_far_key, en_near_key]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    else:
        twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                               {"kind": "halt", "k": 0, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TS5N"
    twin["s4"] = {"drill": "TS5", "pack": 3, "kind": "TS5N", "cause": False, "held": held, "twin_mode": tmode}
    return cause, twin


def _make_ts7(seed, held=None, variant_idx=None):
    """TS-7 (Sniper Lord-Hunt Out-of-Melee ONLY & <= 235 m): snipers (Hochland Long Rifles / Warplock Jezzails)
    with unengaged (~m) enemy lord within <= 235 m -> shoot lord!
    Twins TS7N:
      - even seed: enemy lord IN MELEE (m == 1) -> KEEP!
      - odd seed : sharp distance boundary (cause at ~225..232 m <= 235 m vs twin at ~242..252 m > 235 m,
                   IDENTICAL m == 0, LOS, and ammo!) -> KEEP!"""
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

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-15.0, 15.0)
    flank = rnd.choice((-1.0, 1.0))
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 32.0, f0), b1) for i in range(n_sh)]
    inf_s, inf_f = s0 + flank * 75.0, f0 + 90.0
    places_inf = [(*SP.world(mz, inf_s, inf_f), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)

    en_place = [(*SP.world(mz, s0 - flank * 35.0, f0 + 130.0), b2)]
    v = int(variant_idx) if variant_idx is not None else int(seed)
    dist_boundary = (v % 2 == 1)
    if dist_boundary:
        # Sharp 235m boundary twin (identical m==0, LOS, ammo): cause ~220m, twin ~248m (still inside 260/275m weapon range!)
        el_cause = (*SP.world(mz, s0, f0 + 220.0), b2)
        el_twin = (*SP.world(mz, s0, f0 + 248.0), b2)
    else:
        el_cause = (*SP.world(mz, s0 + flank * 10.0, f0 + rnd.uniform(175.0, 222.0)), b2)
        el_twin = (*SP.world(mz, inf_s, inf_f + 6.0), b2)   # right on top of flank infantry -> m == 1!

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
        "drill": "TS7", "pack": 3, "kind": "TS7", "cause": True, "held": held,
        "target_slot": PER_SIDE, "enemy_lord_in_melee": False, "dist_boundary": dist_boundary,
    }

    twin = copy.deepcopy(base)
    twin["lords"] = {1: (float(lx1), float(lz1), b1), 2: el_twin}
    twin["recipe"] = "S4.TS7N"
    twin["s4"] = {
        "drill": "TS7", "pack": 3, "kind": "TS7N", "cause": False, "held": held,
        "target_slot": None,
        "twin_mode": "beyond_235m" if dist_boundary else "in_melee",
        "enemy_lord_in_melee": not dist_boundary,
    }
    return cause, twin


# ------------------------------------------------------------------ Pack 4: TS-6 (Frontal Shields) + TS-8 (Expendable Chaff)

def _make_ts6(seed, held=None, variant_idx=None):
    """TS-6 (Avoid Frontal Shields): low-AP non-bvl non-blast shooters facing:
      - Nearer active low-armour small non-expendable enemy WITH shields facing shooter (cos_front >= 0.50)
      - Farther (+25..45 m <= 60 m) active low-armour small non-expendable enemy UNSHIELDED (p17 == 0)
      -> pick unshielded!
    Twins TS6N:
      - flank_exposed: shielded target turned > 60 deg (75..140 deg) -> exposed flank/rear -> KEEP!
      - both_unshielded: both targets unshielded -> KEEP!
      - nearest_unshielded: unshielded is already nearer -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 606)
    c = scfg()
    f1, f2 = _factions(rnd, held)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    sh_pool = LO_AP_SH_HELD[f1] if held == "unit" else LO_AP_SH_TRAIN[f1]
    n_sh = rnd.choice((2, 3))
    sh_keys = [rnd.choice(sh_pool) for _ in range(n_sh)]
    inf_keys = [rnd.choice(LO_AP_INF_TRAIN[f1])]
    min_rng = min(SH_RANGES[k] for k in sh_keys)

    en_sh = rnd.choice(SHIELDED_EN_TRAIN[f2])
    en_un = rnd.choice(UNSHIELDED_EN_TRAIN[f2])

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-15.0, 15.0)
    flank = rnd.choice((-1.0, 1.0))
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 32.0, f0), b1) for i in range(n_sh)]
    places_inf = [(*SP.world(mz, s0 + flank * 80.0, f0 + 25.0), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)
    lx2, lz2 = SP.world(mz, s0, f0 + min_rng + 180.0)

    d_near = min_rng * rnd.uniform(0.55, 0.64)
    d_far = min_rng * rnd.uniform(0.74, 0.84)
    p_near = (*SP.world(mz, s0 - flank * 16.0, f0 + d_near), b2)
    p_far = (*SP.world(mz, s0 + flank * 16.0, f0 + d_far), b2)

    mine = inf_keys + sh_keys
    p_mine = places_inf + places_sh
    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": [en_sh, en_un], "places_mine": p_mine, "places_theirs": [p_near, p_far],
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None, None]},
        "steady_boost": {"theirs": [True, True]},
        "enemy": "scene", "limit": 120, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    # Advance toward shooter line (facing shooter -> frontal shield active!)
    cause["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    cause["recipe"] = "S4.TS6"
    cause["s4"] = {
        "drill": "TS6", "pack": 4, "kind": "TS6", "cause": True, "held": held,
        "target_slot": PER_SIDE + 1 + 1, "shielded_slot": PER_SIDE + 1 + 0,
    }

    twin = copy.deepcopy(base)
    v = int(variant_idx) if variant_idx is not None else int(seed)
    tmode = ("both_unshielded", "halted", "nearest_unshielded", "halted")[v % 4]
    if tmode == "both_unshielded":
        twin["theirs"] = [en_un, en_un]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    elif tmode == "nearest_unshielded":
        twin["theirs"] = [en_un, en_sh]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    else:
        twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                               {"kind": "halt", "k": 0, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TS6N"
    twin["s4"] = {"drill": "TS6", "pack": 4, "kind": "TS6N", "cause": False, "held": held, "twin_mode": tmode}
    return cause, twin


def _make_ts8(seed, held=None, variant_idx=None):
    """TS-8 (Ignore Expendable Chaff): shooters facing nearer active expendable chaff (Skavenslaves, p55==1)
    and farther (+20..45 m <= 60 m) active non-expendable enemy (Clanrats/Stormvermin, p55==0) -> pick non-expendable!
    Twins TS8N: 50% active (chaff_only / nearest_real) + 50% halted -> KEEP!"""
    rnd = random.Random(int(seed) * 10007 + 808)
    c = scfg()
    v = int(variant_idx) if variant_idx is not None else int(seed)
    f1 = "skv" if held == "factions" else rnd.choice(("emp", "skv"))
    f2 = "skv"   # Skaven has authentic expendable chaff (skavenslaves_0, skavenslave_spearmen_0)
    mp = _map_name(rnd, held)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    use_hi = ((v // 4) % 2 == 0)
    sh_pool = (HI_AP_SH_HELD[f1] if held == "unit" else HI_AP_SH_TRAIN[f1]) if use_hi else (
        LO_AP_SH_HELD[f1] if held == "unit" else LO_AP_SH_TRAIN[f1]
    )
    n_sh = rnd.choice((2, 3))
    sh_keys = [rnd.choice(sh_pool) for _ in range(n_sh)]
    inf_keys = [rnd.choice(LO_AP_INF_TRAIN[f1])]
    min_rng = min(SH_RANGES[k] for k in sh_keys)

    en_exp = rnd.choice(EXPENDABLE_EN["skv"])
    en_real = rnd.choice(LO_ARM_EN_TRAIN["skv"] if not use_hi else HI_ARM_EN_TRAIN["skv"])

    s0 = rnd.uniform(-40.0, 40.0)
    f0 = rnd.uniform(-15.0, 15.0)
    flank = rnd.choice((-1.0, 1.0))
    places_sh = [(*SP.world(mz, s0 + (i - (n_sh - 1) / 2.0) * 34.0, f0), b1) for i in range(n_sh)]
    places_inf = [(*SP.world(mz, s0 + flank * 85.0, f0 + 25.0), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 35.0)
    lx2, lz2 = SP.world(mz, s0, f0 + min_rng + 180.0)

    d_near = min_rng * rnd.uniform(0.55, 0.64)
    d_far = min_rng * rnd.uniform(0.74, 0.84)
    p_near = (*SP.world(mz, s0 - flank * 16.0, f0 + d_near), b2)
    p_far = (*SP.world(mz, s0 + flank * 16.0, f0 + d_far), b2)

    mine = inf_keys + sh_keys
    p_mine = places_inf + places_sh
    base = {
        "map": mp, "fac": {1: f1, 2: f2}, "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine, "theirs": [en_exp, en_real], "places_mine": p_mine, "places_theirs": [p_near, p_far],
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz, "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None, None]},
        "steady_boost": {"theirs": [True, True]},
        "enemy": "scene", "limit": 120, "seed": int(seed), "held": held, "family": "S4",
    }
    cause = copy.deepcopy(base)
    cause["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    cause["recipe"] = "S4.TS8"
    cause["s4"] = {
        "drill": "TS8", "pack": 4, "kind": "TS8", "cause": True, "held": held,
        "target_slot": PER_SIDE + 1 + 1, "chaff_slot": PER_SIDE + 1 + 0,
    }

    twin = copy.deepcopy(base)
    tmode = ("chaff_only", "halted", "nearest_real", "halted")[v % 4]
    if tmode == "chaff_only":
        twin["theirs"] = [en_exp, en_exp]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    elif tmode == "nearest_real":
        twin["theirs"] = [en_real, en_exp]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": False}, {"kind": "at", "k": 1, "run": False}]
    else:
        twin["plan_theirs"] = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False},
                               {"kind": "halt", "k": 0, "gap": 300.0, "run": False}]
    twin["recipe"] = "S4.TS8N"
    twin["s4"] = {"drill": "TS8", "pack": 4, "kind": "TS8N", "cause": False, "held": held, "twin_mode": tmode}
    return cause, twin


_BUILDERS = {
    "TI1": _make_ti1,
    "TI2": _make_ti2,
    "TL2_LORD": _make_tl2_lord,
    "TL2_WAVER": _make_tl2_waver,
    "TL3_CRISIS": _make_tl3_crisis,
    "TS5": _make_ts5,
    "TS7": _make_ts7,
    "TS6": _make_ts6,
    "TS8": _make_ts8,
}


def set_specs(n, seed0, split="train", held=None, drills=None, pack=None):
    """Build n balanced Stage 4 scenes (50% cause / 50% paired quiet twins) for the selected pack or drills.
    Uses an independent per-drill counter `drill_count[d]` so every drill covers 100% of its variants evenly!"""
    if drills is None:
        drills = drills_for_pack(pack)
    assert_seed_range(split, seed0, max(n // 2, 1))
    out = []
    drill_count = {d: 0 for d in drills}
    i = 0
    while len(out) < n:
        d = drills[i % len(drills)]
        vc = drill_count[d]
        drill_count[d] = vc + 1
        c_sp, t_sp = _BUILDERS[d](int(seed0) + i, held=held, variant_idx=vc)
        out.append(c_sp)
        if len(out) < n:
            out.append(t_sp)
        i += 1
    return out[:n]


def held_specs(n=108, seed0=820_000_000, pack=None, drills=None):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, split="H4", held=ax, drills=drills, pack=pack)
    return out
