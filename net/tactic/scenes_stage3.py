"""Scene generator for Stage 3A: TS-3 (Counter-Battery: Artillery & Enemy Shooters) + TS-4 (Approaching Fast Threat).

Strictly disjoint seed ranges (300M..340M) and standalone from scenes_shoot.py.
Paired twin scenes (50% cause / 50% twin, identical base seed, units, slots, positions, steady_boost):
    SC_ART / SCN_ART   TS-3 Artillery: enemy melee infantry (closer) + 1 enemy p47 artillery (farther, legal range,
                       ammo > 0, ~m, steady_boost). Twin SCN_ART: identical except enemy p47 has ammo = 0 -> KEEP.
    SC_RNG / SCN_RNG   TS-3 Enemy Shooters: enemy melee infantry (closer) + 1 enemy p39 shooter (farther, legal range,
                       ammo > 0, ~m, steady_boost). Twin SCN_RNG: identical except enemy p39 has ammo = 0 -> KEEP.
    ST / STN           TS-4 Approaching Fast Threat: enemy melee infantry + 1 enemy fast unit (p45 war_beast or p40
                       melee_cavalry, ~m, steady_boost) inside min(min_rng, 140 m), charging straight at our shooters
                       (closing >= 2.0 m/s, ~bad_fast). Twin STN: identical starting layout except fast unit holds
                       still (50%) or runs laterally at 85 deg (50%, speed ~8 m/s, bad_fast / closing < 2.0) -> KEEP.
    G3                 Mixed general battles (7-8 units + lord per side) with enemy artillery (p47), enemy shooters
                       (p39), and enemy fast units (p45/p40) on flat + ksl_plains_01, limit=360.
"""
import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP
from net.tactic import scenes_shoot as SS

_TRAIN_MAPS = ("flat", "ksl_plains_01")
_HELD_MAP = "kho_wastes_01"
assert _HELD_MAP not in _TRAIN_MAPS

SEED_RANGES = {
    "train": (300_000_000, 305_000_000),
    "V":     (305_000_000, 310_000_000),
    "S":     (310_000_000, 320_000_000),
    "H":     (320_000_000, 330_000_000),
    "G3":    (330_000_000, 340_000_000),
}


def assert_seed_range(split, seed0, count):
    """Assert [seed0, seed0 + count) lies strictly inside SEED_RANGES[split]."""
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


ctx = SS.ctx
SHOOTERS_TRAIN = SS.SHOOTERS_TRAIN
SHOOTERS_HELD = SS.SHOOTERS_HELD
DIRECT_SET = SS.DIRECT_SET
RANGES = SS.RANGES
INF_TRAIN = SS.INF_TRAIN

# Shooters with range >= 120 m for ST/STN so approaching fast targets are both <= 140 m and well above 45 m retreat
SHOOTERS_TRAIN_FAST = {
    fac: [k for k in ks if RANGES[k] >= 120.0]
    for fac, ks in SHOOTERS_TRAIN.items()
}
SHOOTERS_HELD_FAST = {
    fac: [k for k in ks if RANGES[k] >= 120.0]
    for fac, ks in SHOOTERS_HELD.items()
}

# Enemy artillery (p47 warmachine) — disjoint train vs held
ART_TRAIN = {
    "emp": [
        "wh_main_emp_art_mortar",
        "wh_main_emp_art_great_cannon",
        "wh_main_emp_art_helblaster_volley_gun",
    ],
    "skv": [
        "wh2_main_skv_art_plagueclaw_catapult",
    ],
}
ART_HELD = {
    "emp": ["wh_main_emp_art_helstorm_rocket_battery"],
    "skv": ["wh2_main_skv_art_warp_lightning_cannon"],
}

# Enemy fast flankers (p40 melee_cavalry / p45 war_beast) — disjoint train vs held
FAST_TRAIN = {
    "emp": [
        "wh_main_emp_cav_empire_knights",
        "wh_main_emp_cav_reiksguard",
        "wh_dlc04_emp_cav_knights_blazing_sun_0",
    ],
    "skv": [
        "wh2_dlc16_skv_mon_wolf_rats_0",
    ],
}
FAST_HELD = {
    "emp": ["wh3_dlc25_emp_cav_knights_of_the_black_rose"],
    "skv": ["wh2_dlc16_skv_mon_wolf_rats_1"],
}
FAST_RUN = {
    "wh_main_emp_cav_empire_knights": 7.8,
    "wh_main_emp_cav_reiksguard": 7.8,
    "wh_dlc04_emp_cav_knights_blazing_sun_0": 7.8,
    "wh3_dlc25_emp_cav_knights_of_the_black_rose": 7.8,
    "wh2_dlc16_skv_mon_wolf_rats_0": 9.5,
    "wh2_dlc16_skv_mon_wolf_rats_1": 9.5,
}

HELD_AXES = ("unit", "factions", "size", "range_edge", "angle", "map")
KINDS = ("SC_ART", "SC_RNG", "ST")


def _pick_factions(rnd, held):
    if held == "factions":
        return "skv", "skv"
    if held == "unit":
        return "emp", rnd.choice(("emp", "skv"))
    return rnd.choice((("emp", "skv"), ("skv", "emp"), ("emp", "emp")))


def _pick_shooters(rnd, fac, n_sh, held, fast_scene=False):
    if fast_scene:
        pool = SHOOTERS_HELD_FAST[fac] if held == "unit" else SHOOTERS_TRAIN_FAST[fac]
    else:
        pool = SHOOTERS_HELD[fac] if held == "unit" else SHOOTERS_TRAIN[fac]
    if rnd.random() < 0.5 and any(k in DIRECT_SET for k in pool):
        sub = [k for k in pool if k in DIRECT_SET]
    else:
        sub = [k for k in pool if k not in DIRECT_SET] or pool
    return [rnd.choice(sub) for _ in range(n_sh)]


def _clamp_in_range(x, z, places_sh, sh_keys, max_dist=None):
    """Pull (x, z) slightly toward shooter centroid if fewer than min(2, n_sh) shooters can reach it."""
    n_sh = len(places_sh)
    sh_cx = sum(p[0] for p in places_sh) / n_sh
    sh_cz = sum(p[1] for p in places_sh) / n_sh
    for _ in range(10):
        n_reach = sum(
            1 for (sx, sz, _), sk in zip(places_sh, sh_keys)
            if math.hypot(x - sx, z - sz) <= min(RANGES[sk] - 4.0, max_dist or 1e9)
        )
        if n_reach >= min(2, n_sh):
            break
        x = sh_cx + 0.90 * (x - sh_cx)
        z = sh_cz + 0.90 * (z - sh_cz)
    return float(x), float(z)


def _base_scene(kind, seed, held=None):
    """Build one cause/twin pair (cause_spec, twin_spec) for kind in ('SC_ART', 'SC_RNG', 'ST')."""
    from net.stage0.battle import PER_SIDE
    offset = {"SC_ART": 11, "SC_RNG": 29, "ST": 47}[kind]
    rnd = random.Random(int(seed) * 10007 + offset)
    c = scfg()
    fac1, fac2 = _pick_factions(rnd, held)
    factions = {1: c["factions"][fac1], 2: c["factions"][fac2]}
    mname = _HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.25 else "flat")
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)

    is_fast = kind == "ST"
    n_sh = 4 if held == "size" else rnd.choice((2, 3))
    n_inf = rnd.choice((1, 2))
    n_en_inf = rnd.choice((1, 2))
    n_en = n_en_inf + 1

    sh_keys = _pick_shooters(rnd, fac1, n_sh, held, fast_scene=is_fast)
    inf_keys = [rnd.choice(INF_TRAIN[fac1]) for _ in range(n_inf)]
    en_inf_keys = [rnd.choice(INF_TRAIN[fac2]) for _ in range(n_en_inf)]

    if kind == "SC_ART":
        tgt_pool = ART_HELD[fac2] if held == "unit" else ART_TRAIN[fac2]
        tgt_key = rnd.choice(tgt_pool)
    elif kind == "SC_RNG":
        tgt_pool = SHOOTERS_HELD[fac2] if held == "unit" else SHOOTERS_TRAIN[fac2]
        tgt_key = rnd.choice(tgt_pool)
    else:
        tgt_pool = FAST_HELD[fac2] if held == "unit" else FAST_TRAIN[fac2]
        tgt_key = rnd.choice(tgt_pool)

    min_rng = min(RANGES[k] for k in sh_keys)
    has_direct = any(k in DIRECT_SET for k in sh_keys)

    shift_s = rnd.uniform(-55.0, 55.0)
    sh_f = rnd.uniform(-20.0, 20.0)
    b1 = float(mz["b"])
    b2 = (b1 + 180.0) % 360.0
    spacing_sh = rnd.uniform(34.0, 42.0)
    sh_s = [shift_s + (i - (n_sh - 1) / 2.0) * spacing_sh for i in range(n_sh)]
    places_sh = []
    for s in sh_s:
        x, z = SP.world(mz, s, sh_f)
        places_sh.append((float(x), float(z), b1))

    # Place own infantry on a flank whenever direct-fire OR fast scene (clear LOS & clear charge lane!)
    flank_sign = rnd.choice((-1.0, 1.0))
    inf_places = []
    if has_direct or is_fast:
        base_s = (max(sh_s) + 55.0) if flank_sign > 0 else (min(sh_s) - 55.0)
        for i in range(n_inf):
            x, z = SP.world(mz, base_s + flank_sign * i * 42.0, sh_f + 30.0)
            inf_places.append((float(x), float(z), b1))
    else:
        for i in range(n_inf):
            s = shift_s + (i - (n_inf - 1) / 2.0) * 52.0
            x, z = SP.world(mz, s, sh_f + 35.0)
            inf_places.append((float(x), float(z), b1))

    lx, lz = SP.world(mz, shift_s, sh_f - 30.0)

    # Enemy placement
    ang_deg = rnd.uniform(30.0, 44.0) if held == "angle" else rnd.uniform(0.0, 20.0)
    ang_sign = rnd.choice((-1.0, 1.0))
    ang = math.radians(ang_sign * ang_deg)

    if is_fast:
        eff_rng = min(min_rng, 140.0)
        if held == "range_edge":
            d_tgt = eff_rng * rnd.uniform(0.84, 0.91)
            d_inf_lo, d_inf_hi = eff_rng * 0.56, eff_rng * 0.68
        else:
            d_tgt = eff_rng * rnd.uniform(0.82, 0.92)
            d_inf_lo, d_inf_hi = eff_rng * 0.50, eff_rng * 0.65
        d_tgt = min(d_tgt, 136.0)
        max_d_cap = min(min_rng - 4.0, 138.0)
    else:
        if held == "range_edge":
            d_inf_lo, d_inf_hi = min_rng * 0.56, min_rng * 0.68
            d_tgt = min_rng * rnd.uniform(0.78, 0.87)
        else:
            d_inf_lo, d_inf_hi = min_rng * 0.45, min_rng * 0.58
            d_tgt = min_rng * rnd.uniform(0.64, 0.78)
        max_d_cap = min_rng - 4.0

    # Place enemy infantry closer, target unit (art / shooter / fast) farther (so naive nearest fails!)
    en_keys_orig = en_inf_keys + [tgt_key]
    en_places_orig = []
    # Put target unit slightly on the clear side opposite our flank infantry in ST so it never clips our infantry
    lat_step = rnd.uniform(36.0, 46.0)
    for idx_e in range(n_en):
        is_tgt = idx_e == n_en - 1
        d_e = d_tgt if is_tgt else rnd.uniform(d_inf_lo, d_inf_hi)
        if is_fast and is_tgt:
            lat_off = -flank_sign * rnd.uniform(0.0, 18.0)
        elif is_fast:
            lat_off = flank_sign * (26.0 + idx_e * lat_step)
        else:
            lat_off = (idx_e - (n_en - 1) / 2.0) * lat_step
        s_e = shift_s + d_e * math.sin(ang) + lat_off * math.cos(ang)
        f_e = sh_f + d_e * math.cos(ang) - lat_off * math.sin(ang)
        x, z = SP.world(mz, s_e, f_e)
        x, z = _clamp_in_range(x, z, places_sh, sh_keys, max_dist=max_d_cap if is_tgt else (min_rng - 4.0))
        en_places_orig.append((x, z, b2))

    # Enemy lord parked far behind
    elx, elz = SP.world(mz, shift_s, sh_f + min_rng + 180.0)

    # Shuffle slot order of mine and theirs so slot index never leaks
    mine_items = [(k, p, False) for k, p in zip(inf_keys, inf_places)] + [(k, p, True) for k, p in zip(sh_keys, places_sh)]
    rnd.shuffle(mine_items)
    mine_keys = [x[0] for x in mine_items]
    mine_places = [x[1] for x in mine_items]
    sh_indices = [i for i, x in enumerate(mine_items) if x[2]]

    en_items = [(en_keys_orig[i], en_places_orig[i], i == n_en - 1) for i in range(n_en)]
    rnd.shuffle(en_items)
    theirs_keys = [x[0] for x in en_items]
    theirs_places = [x[1] for x in en_items]
    tgt_idx = next(i for i, x in enumerate(en_items) if x[2])
    tgt_slot = PER_SIDE + 1 + tgt_idx

    # Default enemy plans: halt (standing in range)
    plan_cause = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in range(n_en)]
    plan_twin = copy.deepcopy(plan_cause)

    if is_fast:
        # Pick the shooter closest to the fast unit's starting position as charge target
        tx, tz, _ = theirs_places[tgt_idx]
        target_sh_local = min(sh_indices, key=lambda idx_s: math.hypot(mine_places[idx_s][0] - tx, mine_places[idx_s][1] - tz))
        # Delay start slightly (from_s in 1.5..2.3 s) so at t=5s the fast unit is at full run speed, dist ~85-110m,
        # giving shooters clean aim+volley execution before the 45m retreat reflex triggers.
        spd_f = FAST_RUN.get(tgt_key, 8.0)
        from_s = rnd.uniform(1.8, 2.5) if (spd_f >= 9.0 or min_rng <= 130.0) else rnd.uniform(1.0, 2.0)
        plan_cause[tgt_idx] = {"kind": "at", "k": target_sh_local, "run": True, "from_s": round(from_s, 2)}

        # STN twin: 50% stationary hold, 50% running laterally at ~85 deg (speed ~8-9.5 m/s, bad_fast & closing < 2 m/s)
        if int(seed) % 2 == 0:
            plan_twin[tgt_idx] = {"kind": "hold"}
        else:
            sx, sz, _ = mine_places[target_sh_local]
            dx, dz = sx - tx, sz - tz
            dn = max(math.hypot(dx, dz), 1e-6)
            ux, uz = dx / dn, dz / dn
            # Rotate (ux, uz) by +-85 deg (away from our flank infantry)
            lat_rad = math.radians(-flank_sign * 85.0)
            rx = ux * math.cos(lat_rad) - uz * math.sin(lat_rad)
            rz = ux * math.sin(lat_rad) + uz * math.cos(lat_rad)
            plan_twin[tgt_idx] = {
                "kind": "point", "x": float(tx + rx * 180.0), "z": float(tz + rz * 180.0),
                "run": True, "from_s": round(from_s, 2),
            }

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
        "worn": {"mine": [None] * len(mine_keys), "theirs": [None] * n_en},
        "steady_boost": {"theirs": [True] * n_en},
        "enemy": "scene",
        "limit": 120,
        "seed": int(seed),
        "held": held,
        "family": "S3",
    }

    cause = copy.deepcopy(base)
    twin = copy.deepcopy(base)
    cause["plan_theirs"] = plan_cause
    twin["plan_theirs"] = plan_twin

    if kind == "SC_ART":
        cause["recipe"] = "S3.SC_ART"
        cause["shoot"] = {"kind": "SC_ART", "held": held, "target_slot": tgt_slot, "target_key": tgt_key}
        twin["recipe"] = "S3.SCN_ART"
        twin["empty_ammo"] = {"theirs": [i == tgt_idx for i in range(n_en)]}
        twin["shoot"] = {"kind": "SCN_ART", "held": held, "target_slot": None, "twin_of": ["SC_ART", int(seed)]}
    elif kind == "SC_RNG":
        cause["recipe"] = "S3.SC_RNG"
        cause["shoot"] = {"kind": "SC_RNG", "held": held, "target_slot": tgt_slot, "target_key": tgt_key}
        twin["recipe"] = "S3.SCN_RNG"
        twin["empty_ammo"] = {"theirs": [i == tgt_idx for i in range(n_en)]}
        twin["shoot"] = {"kind": "SCN_RNG", "held": held, "target_slot": None, "twin_of": ["SC_RNG", int(seed)]}
    else:
        cause["recipe"] = "S3.ST"
        cause["shoot"] = {"kind": "ST", "held": held, "target_slot": tgt_slot, "target_key": tgt_key}
        twin["recipe"] = "S3.STN"
        twin["shoot"] = {
            "kind": "STN", "held": held, "target_slot": None,
            "twin_mode": "hold" if int(seed) % 2 == 0 else "lateral",
            "twin_of": ["ST", int(seed)],
        }
    return cause, twin


def set_specs(n, seed0, held=None, kinds=KINDS):
    """Build n Stage 3A scenes: equal mix of SC_ART/SCN_ART, SC_RNG/SCN_RNG, ST/STN pairs (50% cause, 50% twins)."""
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


def general_s3_specs(n, seed0, held=False):
    """G3: Mixed 7-8v7-8 (+lord = 8-9/side) realistic general battles WITH enemy artillery (p47), enemy shooters (p39),
    and enemy fast units (p45/p40) on flat + ksl_plains_01, limit=360."""
    c = scfg()
    rnd = random.Random(int(seed0))
    out = []
    for i in range(n):
        fac1 = rnd.choice(("emp", "skv"))
        fac2 = rnd.choice(("emp", "skv"))
        mname = "ksl_plains_01" if rnd.random() < 0.5 else "flat"
        east = rnd.random() < 0.5
        mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
        b1, b2 = float(mz["b"]), float(ez["b"])

        # Our army: 4-5 infantry + 3 shooters (7-8 non-lord units <= PER_SIDE-1=8)
        n_my_inf = rnd.choice((4, 5))
        n_my_sh = 3
        sh_pool = SHOOTERS_HELD[fac1] if (held and fac1 == "emp") else SHOOTERS_TRAIN[fac1]
        mine_inf = [rnd.choice(INF_TRAIN[fac1]) for _ in range(n_my_inf)]
        mine_sh = [rnd.choice(sh_pool) for _ in range(n_my_sh)]

        # Enemy army: 3-4 infantry + 1 artillery + 1-2 shooters + 1-2 fasts (total 7-8 non-lord units <= 8)
        n_en_art = 1
        n_en_sh = rnd.choice((1, 2))
        n_en_fast = rnd.choice((1, 2))
        n_en_inf = min(4, 8 - (n_en_art + n_en_sh + n_en_fast))

        en_inf = [rnd.choice(INF_TRAIN[fac2]) for _ in range(n_en_inf)]
        en_art = [rnd.choice(ART_HELD[fac2] if held else ART_TRAIN[fac2]) for _ in range(n_en_art)]
        en_sh = [rnd.choice(SHOOTERS_TRAIN[fac2]) for _ in range(n_en_sh)]
        en_fast = [rnd.choice(FAST_HELD[fac2] if held else FAST_TRAIN[fac2]) for _ in range(n_en_fast)]

        places_mine = []
        for j in range(n_my_inf):
            x, z = SP.world(mz, (j - (n_my_inf - 1) / 2.0) * 48.0, 20.0)
            places_mine.append((float(x), float(z), b1))
        for j in range(n_my_sh):
            x, z = SP.world(mz, (j - (n_my_sh - 1) / 2.0) * 50.0, -35.0)
            places_mine.append((float(x), float(z), b1))

        places_theirs = []
        for j in range(n_en_inf):
            x, z = SP.world(ez, (j - (n_en_inf - 1) / 2.0) * 48.0, 22.0)
            places_theirs.append((float(x), float(z), b2))
        for j in range(n_en_sh):
            x, z = SP.world(ez, (j - (n_en_sh - 1) / 2.0) * 52.0, -24.0)
            places_theirs.append((float(x), float(z), b2))
        for j in range(n_en_art):
            x, z = SP.world(ez, (j - (n_en_art - 1) / 2.0) * 52.0, -56.0)
            places_theirs.append((float(x), float(z), b2))
        # Enemy fasts on the flanks
        for j in range(n_en_fast):
            side_s = (-1.0 if j == 0 else 1.0) * ((n_en_inf * 24.0) + 46.0)
            x, z = SP.world(ez, side_s, 10.0)
            places_theirs.append((float(x), float(z), b2))

        lx1, lz1 = SP.world(mz, 0.0, -12.0)
        lx2, lz2 = SP.world(ez, 0.0, -12.0)
        en_script = rnd.choices(("human", "nearest", "hold_shoot"), weights=(0.55, 0.30, 0.15))[0]
        mine_all = mine_inf + mine_sh
        theirs_all = en_inf + en_sh + en_art + en_fast
        out.append({
            "map": mname,
            "factions": {1: c["factions"][fac1], 2: c["factions"][fac2]},
            "fac": {1: fac1, 2: fac2},
            "mine": mine_all,
            "theirs": theirs_all,
            "places_mine": places_mine,
            "places_theirs": places_theirs,
            "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
            "mine_zone": mz,
            "enemy_zone": ez,
            "worn": {"mine": [None] * len(mine_all), "theirs": [None] * len(theirs_all)},
            "enemy": en_script,
            "limit": 360,
            "seed": int(seed0) + i,
            "recipe": "G3",
            "shoot": {"kind": "G3", "held": "general" if held else None},
        })
    return out
