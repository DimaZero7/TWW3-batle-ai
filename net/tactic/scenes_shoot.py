"""Scene generator for Stage 'Shooters' (Empire & Skaven ranged infantry, arcing + direct fire).
Builds true twin pairs (identical units/slots/positions/worn, only cause toggled) + held-out axes:
    SF / SFN   Focus fire cause & twin: 2-4 shooters behind 1-3 infantry, 2-3 enemies in range; in SF one shooter
               starts with a legal ATTACK order on the FARTHER target (naive nearest fails!), free shooters must focus
               on it; in SFN the seed order is absent and all enemies are steady -> KEEP.
    SW / SWN   Finish wavering cause & twin: 2-4 shooters behind 1-3 infantry, 2-3 enemies in range, all worn equally
               (same HP/men so the net cannot guess from HP); in SW the FARTHER target starts wavering (w=1, r=0 via
               low morale/leadership delta); in SWN it is steady (w=0) -> KEEP.
    SG         General mixed battles (infantry + shooters + lord) vs stage scripts (human / nearest / hold_shoot).

Held-out axes (`held`):
    unit        wh_main_emp_inf_crossbowmen (arcing) and wh3_dlc25_emp_inf_nuln_ironsides (direct) - NEVER in train!
    factions    skv-skv (mirror)
    size        4 shooters (train: 2-3)
    range_edge  targets at 80-93% of min shooter range (train: 45-78%)
    angle       oblique offset +-35..50 deg (train: +-0..25 deg)
    map         kho_wastes_01 (train: flat 75% + ksl_plains_01 25%; held: kho_wastes_01 ONLY — strictly disjoint)
"""
import contextlib
import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP
from net.tactic import scenes as SN

_TRAIN_MAPS = ("flat", "ksl_plains_01")
_HELD_MAP = "kho_wastes_01"
assert _HELD_MAP not in _TRAIN_MAPS

# Disjoint seed ranges per split (checked by assert_seed_range)
SEED_RANGES = {
    "train": (200_000_000, 205_000_000),
    "V":     (205_000_000, 210_000_000),
    "S":     (210_000_000, 220_000_000),
    "H":     (220_000_000, 230_000_000),
    "G":     (230_000_000, 240_000_000),
}


def assert_seed_range(split, seed0, count):
    """Assert [seed0, seed0 + count) lies strictly inside SEED_RANGES[split]."""
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")

SHOOTERS_TRAIN = {
    "emp": [
        "wh2_dlc13_emp_inf_archers_0",             # arcing 130m
        "wh2_dlc13_emp_inf_huntsmen_0",            # arcing 160m
        "wh_dlc04_emp_inf_free_company_militia_0", # direct 90m
        "wh_main_emp_inf_handgunners",             # direct 145m
        "wh3_dlc25_emp_inf_hochland_long_rifles",  # direct 260m
    ],
    "skv": [
        "wh2_main_skv_inf_skavenslave_slingers_0", # arcing 120m
        "wh2_main_skv_inf_night_runners_1",        # arcing 140m
        "wh2_main_skv_inf_gutter_runner_slingers_0",
        "wh2_main_skv_inf_gutter_runner_slingers_1",
        "wh2_dlc12_skv_inf_warplock_jezzails_0",   # direct 275m
    ],
}
SHOOTERS_HELD = {
    "emp": ["wh_main_emp_inf_crossbowmen", "wh3_dlc25_emp_inf_nuln_ironsides"],
    "skv": ["wh2_main_skv_inf_gutter_runner_slingers_1"],
}
DIRECT_SET = {
    "wh_dlc04_emp_inf_free_company_militia_0",
    "wh_main_emp_inf_handgunners",
    "wh3_dlc25_emp_inf_nuln_ironsides",
    "wh3_dlc25_emp_inf_hochland_long_rifles",
    "wh2_dlc12_skv_inf_warplock_jezzails_0",
}
RANGES = {
    "wh2_dlc13_emp_inf_archers_0": 130.0,
    "wh_main_emp_inf_crossbowmen": 160.0,
    "wh2_dlc13_emp_inf_huntsmen_0": 160.0,
    "wh2_main_skv_inf_skavenslave_slingers_0": 120.0,
    "wh2_main_skv_inf_night_runners_1": 140.0,
    "wh2_main_skv_inf_gutter_runner_slingers_0": 140.0,
    "wh2_main_skv_inf_gutter_runner_slingers_1": 140.0,
    "wh_dlc04_emp_inf_free_company_militia_0": 90.0,
    "wh_main_emp_inf_handgunners": 145.0,
    "wh3_dlc25_emp_inf_nuln_ironsides": 145.0,
    "wh3_dlc25_emp_inf_hochland_long_rifles": 260.0,
    "wh2_dlc12_skv_inf_warplock_jezzails_0": 275.0,
}
INF_TRAIN = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0", "wh_main_emp_inf_spearmen_1",
            "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_0",
            "wh2_main_skv_inf_skavenslaves_0", "wh2_main_skv_inf_stormvermin_1"],
}
HELD_AXES = ("unit", "factions", "size", "range_edge", "angle", "map")
KINDS = ("SF", "SFN", "SW", "SWN")


@contextlib.contextmanager
def ctx():
    """Context for shooter drills: lord_script='group', ranged_group=True, buttons off."""
    k = ("lord_script", "lord_buttons", "enemy_lord_fights", "ranged_group")
    old = {x: scfg().get(x) for x in k}
    scfg().update(lord_script="group", lord_buttons=False, enemy_lord_fights=False, ranged_group=True)
    try:
        yield
    finally:
        scfg().update(old)


def _pick_factions(rnd, held):
    if held == "factions":
        return "skv", "skv"
    if held == "unit":
        return "emp", rnd.choice(("emp", "skv"))
    return rnd.choice((("emp", "skv"), ("skv", "emp"), ("emp", "emp")))


def _pick_shooters(rnd, fac, n_sh, held):
    pool = SHOOTERS_HELD[fac] if held == "unit" else SHOOTERS_TRAIN[fac]
    # Keep direct & arcing coherent within a scene so LOS layout is clean
    if rnd.random() < 0.5 and any(k in DIRECT_SET for k in pool):
        sub = [k for k in pool if k in DIRECT_SET]
    else:
        sub = [k for k in pool if k not in DIRECT_SET] or pool
    return [rnd.choice(sub) for _ in range(n_sh)]


def _base_scene(kind, seed, held=None):
    """Build one cause/twin pair (cause_spec, twin_spec) on seed. Returns (cause, twin)."""
    rnd = random.Random(int(seed) * 10007 + (17 if kind == "SW" else 3))
    c = scfg()
    fac1, fac2 = _pick_factions(rnd, held)
    factions = {1: c["factions"][fac1], 2: c["factions"][fac2]}
    mname = _HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.25 else "flat")
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    n_sh = 4 if held == "size" else rnd.choice((2, 3))
    n_inf = rnd.choice((1, 2))
    n_en = rnd.choice((2, 3))
    sh_keys = _pick_shooters(rnd, fac1, n_sh, held)
    inf_keys = [rnd.choice(INF_TRAIN[fac1]) for _ in range(n_inf)]
    en_keys = [rnd.choice(INF_TRAIN[fac2]) for _ in range(n_en)]
    min_rng = min(RANGES[k] for k in sh_keys)
    has_direct = any(k in DIRECT_SET for k in sh_keys)
    # Place shooters in a neat line along zone front, infantry on a flank (for direct fire) or ahead (for arcing)
    shift_s = rnd.uniform(-60.0, 60.0)
    sh_f = rnd.uniform(-20.0, 20.0)
    b1 = float(mz["b"])
    b2 = (b1 + 180.0) % 360.0
    spacing_sh = rnd.uniform(34.0, 44.0)
    sh_s = [shift_s + (i - (n_sh - 1) / 2.0) * spacing_sh for i in range(n_sh)]
    places_sh = []
    for s in sh_s:
        x, z = SP.world(mz, s, sh_f)
        places_sh.append((float(x), float(z), b1))
    # Infantry placement: for direct fire, stand on the side (clear LOS corridor!); for arcing, 35m ahead
    inf_places = []
    if has_direct:
        flank_sign = rnd.choice((-1.0, 1.0))
        base_s = (max(sh_s) + 55.0) if flank_sign > 0 else (min(sh_s) - 55.0)
        for i in range(n_inf):
            x, z = SP.world(mz, base_s + flank_sign * i * 42.0, sh_f + 30.0)
            inf_places.append((float(x), float(z), b1))
    else:
        for i in range(n_inf):
            s = shift_s + (i - (n_inf - 1) / 2.0) * 52.0
            x, z = SP.world(mz, s, sh_f + 35.0)
            inf_places.append((float(x), float(z), b1))
    # Lord behind infantry/shooters
    lx, lz = SP.world(mz, shift_s, sh_f - 30.0)
    # Enemy placement: n_en targets inside min_rng; ensure every enemy is in range of >= 2 shooters (100% SF legality)
    if held == "range_edge":
        d_near = min_rng * rnd.uniform(0.74, 0.80)
        d_far = min_rng * rnd.uniform(0.81, 0.88)
    else:
        d_near = min_rng * rnd.uniform(0.46, 0.60)
        d_far = min_rng * rnd.uniform(0.62, 0.75)
    ang_deg = rnd.uniform(32.0, 46.0) if held == "angle" else rnd.uniform(0.0, 22.0)
    ang_sign = rnd.choice((-1.0, 1.0))
    en_places = []
    en_dists = [d_near, d_far] + ([min_rng * rnd.uniform(0.54, 0.72)] if n_en == 3 else [])
    sh_cx = sum(p[0] for p in places_sh) / n_sh
    sh_cz = sum(p[1] for p in places_sh) / n_sh
    for idx_e, d_e in enumerate(en_dists):
        lat_off = (idx_e - (n_en - 1) / 2.0) * rnd.uniform(36.0, 48.0)
        ang = math.radians(ang_sign * ang_deg)
        s_e = shift_s + d_e * math.sin(ang) + lat_off * math.cos(ang)
        f_e = sh_f + d_e * math.cos(ang) - lat_off * math.sin(ang)
        x, z = SP.world(mz, s_e, f_e)
        # Clamp toward shooters' centroid if fewer than 2 shooters can reach (x, z) within min_rng - 4m
        for _ in range(8):
            n_reach = sum(
                1 for (sx, sz, _), sk in zip(places_sh, sh_keys)
                if math.hypot(x - sx, z - sz) <= RANGES[sk] - 4.0
            )
            if n_reach >= min(2, n_sh):
                break
            x = sh_cx + 0.90 * (x - sh_cx)
            z = sh_cz + 0.90 * (z - sh_cz)
        en_places.append((float(x), float(z), b2))
    # Enemy lord parked far behind
    elx, elz = SP.world(mz, shift_s, sh_f + min_rng + 160.0)
    # Shuffle slot order of mine (infantry + shooters) and theirs so slot index never leaks!
    mine_items = [(k, p, False) for k, p in zip(inf_keys, inf_places)] + [(k, p, True) for k, p in zip(sh_keys, places_sh)]
    rnd.shuffle(mine_items)
    mine_keys = [x[0] for x in mine_items]
    mine_places = [x[1] for x in mine_items]
    sh_indices = [i for i, x in enumerate(mine_items) if x[2]]
    # Target selection: SF targets the FARTHER enemy (idx 1) so naive nearest fails; SW randomizes across ALL enemies!
    target_orig = 1 if kind == "SF" else rnd.randrange(n_en)
    en_items = [(en_keys[i], en_places[i], i == target_orig) for i in range(n_en)]
    rnd.shuffle(en_items)
    theirs_keys = [x[0] for x in en_items]
    theirs_places = [x[1] for x in en_items]
    far_idx = next(i for i, x in enumerate(en_items) if x[2])
    # Worn shares: for SW/SWN all enemies share the SAME worn share (0.45..0.495) so HP/men don't leak wavering
    # and casualties tier is consistently -16 (50%+)
    if kind == "SW":
        w_val = rnd.uniform(0.45, 0.495)
        worn_theirs = [w_val for _ in range(n_en)]
    else:
        worn_theirs = [None for _ in range(n_en)]
    worn_mine = [None for _ in mine_keys]
    # Enemy plans: hold position (or slow walk for variety, keeping them in range during first 60s)
    plan_theirs = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in range(n_en)]
    # Pick seed shooter for SF (one shooter already ordered to ATTACK far_idx)
    seed_sh_local = rnd.choice(sh_indices)
    # In battle.scene_battles, slot 0 is side1 lord, slots 1.. are mine; slot PER_SIDE is side2 lord, PER_SIDE+1.. theirs
    from net.stage0.battle import PER_SIDE
    seed_sh_slot = 1 + seed_sh_local
    far_en_slot = PER_SIDE + 1 + far_idx

    base = {
        "map": mname,
        "factions": factions,
        "fac": {1: fac1, 2: fac2},
        "mine": mine_keys,
        "theirs": theirs_keys,
        "places_mine": mine_places,
        "places_theirs": theirs_places,
        "lords": {1: (float(lx), float(lz), b1), 2: (float(elx), float(elz), b2)},
        "mine_zone": mz,
        "enemy_zone": ez,
        "worn": {"mine": worn_mine, "theirs": worn_theirs},
        "plan_theirs": plan_theirs,
        "enemy": "scene",
        "limit": 120,
        "seed": int(seed),
        "held": held,
        "family": "TS",
    }
    cause = copy.deepcopy(base)
    twin = copy.deepcopy(base)
    if kind == "SF":
        cause["recipe"] = "TS.SF"
        cause["shoot"] = {
            "kind": "SF", "held": held, "seed_order": [seed_sh_slot, far_en_slot],
            "target_slot": far_en_slot, "waver_slots": [],
        }
        twin["recipe"] = "TS.SFN"
        twin["shoot"] = {
            "kind": "SFN", "held": held, "seed_order": None,
            "target_slot": None, "waver_slots": [], "twin_of": ["SF", int(seed)],
        }
    else:
        cause["recipe"] = "TS.SW"
        cause["shoot"] = {
            "kind": "SW", "held": held, "seed_order": None,
            "target_slot": far_en_slot, "waver_slots": [far_en_slot],
        }
        # In SW, far_idx starts wavering (morale=9, leadership=28); other enemies get steady_boost so only far_idx wavers
        cause["waver"] = {"theirs": [i == far_idx for i in range(n_en)]}
        cause["steady_boost"] = {"theirs": [i != far_idx for i in range(n_en)]}
        twin["recipe"] = "TS.SWN"
        twin["shoot"] = {
            "kind": "SWN", "held": held, "seed_order": None,
            "target_slot": None, "waver_slots": [], "twin_of": ["SW", int(seed)],
        }
        twin["steady_boost"] = {"theirs": [True for _ in range(n_en)]}
    return cause, twin


def set_specs(n, seed0, held=None, kinds=("SF", "SW")):
    """Build n scenes: equal mix of SF/SFN and SW/SWN pairs (50% cause, 50% true twins)."""
    out = []
    i = 0
    while len(out) < n:
        k = kinds[i % len(kinds)]
        c_sp, t_sp = _base_scene(k, int(seed0) + i, held=held)
        out.append(c_sp)
        if len(out) < n:
            out.append(t_sp)
        i += 1
    return out[:n]


def general_specs(n, seed0, held=False):
    """General mixed battles (infantry + 2-3 shooters + lord) vs stage scripts (human / nearest / hold_shoot)."""
    c = scfg()
    rnd = random.Random(int(seed0))
    out = []
    for i in range(n):
        fac1 = rnd.choice(("emp", "skv"))
        fac2 = rnd.choice(("emp", "skv"))
        mname = "ksl_plains_01" if rnd.random() < 0.5 else "flat"
        east = rnd.random() < 0.5
        mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
        n_inf = rnd.choice((3, 4))
        n_sh = rnd.choice((2, 3))
        sh_pool = SHOOTERS_HELD[fac1] if (held and fac1 == "emp") else SHOOTERS_TRAIN[fac1]
        mine_inf = [rnd.choice(INF_TRAIN[fac1]) for _ in range(n_inf)]
        mine_sh = [rnd.choice(sh_pool) for _ in range(n_sh)]
        theirs_inf = [rnd.choice(INF_TRAIN[fac2]) for _ in range(n_inf)]
        theirs_sh = [rnd.choice(SHOOTERS_TRAIN[fac2]) for _ in range(n_sh)]
        b1, b2 = float(mz["b"]), float(ez["b"])
        places_mine = []
        for j in range(n_inf):
            x, z = SP.world(mz, (j - (n_inf - 1) / 2.0) * 48.0, 20.0)
            places_mine.append((float(x), float(z), b1))
        for j in range(n_sh):
            x, z = SP.world(mz, (j - (n_sh - 1) / 2.0) * 48.0, -35.0)
            places_mine.append((float(x), float(z), b1))
        places_theirs = []
        for j in range(n_inf):
            x, z = SP.world(ez, (j - (n_inf - 1) / 2.0) * 48.0, 20.0)
            places_theirs.append((float(x), float(z), b2))
        for j in range(n_sh):
            x, z = SP.world(ez, (j - (n_sh - 1) / 2.0) * 48.0, -35.0)
            places_theirs.append((float(x), float(z), b2))
        lx1, lz1 = SP.world(mz, 0.0, -10.0)
        lx2, lz2 = SP.world(ez, 0.0, -10.0)
        en_script = rnd.choices(("human", "nearest", "hold_shoot"), weights=(0.55, 0.30, 0.15))[0]
        out.append({
            "map": mname,
            "factions": {1: c["factions"][fac1], 2: c["factions"][fac2]},
            "fac": {1: fac1, 2: fac2},
            "mine": mine_inf + mine_sh,
            "theirs": theirs_inf + theirs_sh,
            "places_mine": places_mine,
            "places_theirs": places_theirs,
            "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
            "mine_zone": mz,
            "enemy_zone": ez,
            "worn": {"mine": [None] * (n_inf + n_sh), "theirs": [None] * (n_inf + n_sh)},
            "enemy": en_script,
            "limit": 360,
            "seed": i,
            "recipe": "SG",
            "shoot": {"kind": "SG", "held": "general" if held else None},
        })
    return out
