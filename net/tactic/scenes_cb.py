"""Scene generator for Counter-Sniper & High-Threat Weapon-Team Priority (TS-9 / s4_cb1).

Strictly disjoint seed ranges (950M..990M), standalone from scenes_shoot.py / scenes_stage3.py / scenes_stage4.py.
Paired cause / quiet-twin scenes (50% cause, 50% twin — identical base seed, units, slots, positions):

  CB_SNIP / CBN_SNIP   Long-Range Counter-Sniper (d = 150..270 m, mixed 2..6 shooters + 4..14 enemy melee +
                       1..2 active enemy snipers at 160..270 m, optionally with closer lower-tier ranged or
                       wavering melee distractors so the net learns BOTH full 260-275 m sniper reach AND
                       that snipers override melee focus/wavering).
                       Twin CBN_SNIP: identical layout except all enemy ranged have ammo = 0 and no wavering -> KEEP.

  CB_WPN  / CBN_WPN    Passport-Driven High-Threat Weapon-Team Priority Hierarchy (higher-priority target always
                       placed FARTHER than lower-priority distractors so naive nearest fails!):
                         Tier 2  Sniper (p29 >= 0.40)
                       > Tier 3a Arching Blast Weapon Team (blast_r > 0 & ~direct: Globadiers [train], Bombardiers [held])
                       > Tier 3b Direct Blast Weapon Team (blast_r > 0 & direct: Warpfire Throwers)
                       > Tier 3c Direct Mid/Long Weapon Team (direct & ~exp & p29 >= 0.25: Ratling/Handgunners [train],
                                 Ironsides [held])
                       > Tier 4/5 Wavering Melee / Regular Archers & Slingers.
                       Twin CBN_WPN: identical layout except all enemy ranged have ammo = 0 and no wavering -> KEEP.

Held-out generalization axes (H_cb):
  unit       - held-out Death Globe Bombardiers (bl=4.0), Nuln Ironsides (145m dir), Crossbowmen (160m arch)
  factions   - skv vs skv
  size       - large 14..18 unit armies (matching real 18v18 WH3 battles)
  range_edge - 92..98% of max range (240..256m for Long Rifles, 252..270m for Jezzails)
  angle      - oblique 30..45 deg bearing offset
  map        - kho_wastes_01 & badlands_wastelands_01 (never in train)
"""
from __future__ import annotations

import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP
from net.tactic import scenes_shoot as SS

_TRAIN_MAPS = ("flat", "ksl_plains_01")
_HELD_MAPS = ("kho_wastes_01", "badlands_wastelands_01")
assert not (set(_TRAIN_MAPS) & set(_HELD_MAPS))

SEED_RANGES = {
    "train":  (950_000_000, 955_000_000),
    "V":      (955_000_000, 960_000_000),
    "S":      (960_000_000, 970_000_000),
    "H":      (970_000_000, 980_000_000),
    "paired": (980_000_000, 990_000_000),
}


def assert_seed_range(split: str, seed0: int, count: int) -> None:
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates [{lo}, {hi})")


ctx = SS.ctx
INF_TRAIN = SS.INF_TRAIN

SNIPERS = {
    "emp": ["wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],
}
ARCH_BLAST_TRAIN = ["wh2_main_skv_inf_poison_wind_globadiers"]
ARCH_BLAST_HELD = ["wh2_main_skv_inf_death_globe_bombardiers"]
DIR_BLAST_TRAIN = ["wh2_main_skv_inf_warpfire_thrower"]
DIR_GUN_TRAIN = {
    "emp": ["wh_main_emp_inf_handgunners"],
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],
}
DIR_GUN_HELD = {
    "emp": ["wh3_dlc25_emp_inf_nuln_ironsides"],
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],
}
REG_RNG_TRAIN = {
    "emp": ["wh2_dlc13_emp_inf_archers_0", "wh2_dlc13_emp_inf_huntsmen_0", "wh_dlc04_emp_inf_free_company_militia_0"],
    "skv": ["wh2_main_skv_inf_skavenslave_slingers_0", "wh2_main_skv_inf_night_runners_1",
            "wh2_main_skv_inf_gutter_runner_slingers_0"],
}
REG_RNG_HELD = {
    "emp": ["wh_main_emp_inf_crossbowmen"],
    "skv": ["wh2_main_skv_inf_gutter_runner_slingers_1"],
}

RANGES = {
    **SS.RANGES,
    "wh2_main_skv_inf_poison_wind_globadiers": 85.0,
    "wh2_main_skv_inf_death_globe_bombardiers": 85.0,
    "wh2_main_skv_inf_warpfire_thrower": 80.0,
    "wh2_dlc12_skv_inf_ratling_gun_0": 145.0,
}
DIRECT_SET = set(SS.DIRECT_SET) | {
    "wh2_main_skv_inf_warpfire_thrower",
    "wh2_dlc12_skv_inf_ratling_gun_0",
}

HELD_AXES = ("unit", "factions", "size", "range_edge", "angle", "map")
KINDS = ("CB_SNIP", "CB_WPN")


def _pick_factions(rnd, held, require_skv_enemy=False):
    if held == "factions":
        return "skv", "skv"
    if require_skv_enemy:
        return "emp", "skv"
    if held == "unit":
        return "emp", rnd.choice(("emp", "skv"))
    return rnd.choice((("emp", "skv"), ("skv", "emp"), ("emp", "emp")))


def _clamp_in_range(x, z, places_sh, sh_keys, target_sh_indices, max_dist_cap):
    """Pull (x, z) slightly toward target shooters' centroid until at least one target shooter reaches it cleanly."""
    if not target_sh_indices:
        return float(x), float(z)
    cx = sum(places_sh[i][0] for i in target_sh_indices) / len(target_sh_indices)
    cz = sum(places_sh[i][1] for i in target_sh_indices) / len(target_sh_indices)
    for _ in range(12):
        ok = any(
            math.hypot(x - places_sh[i][0], z - places_sh[i][1]) <= min(RANGES[sh_keys[i]] - 4.0, max_dist_cap)
            for i in target_sh_indices
        )
        if ok:
            break
        x = cx + 0.92 * (x - cx)
        z = cz + 0.92 * (z - cz)
    return float(x), float(z)


def _base_scene(kind: str, seed: int, held: str | None = None, mode_idx: int = 0):
    """Build one cause / quiet-twin pair for CB_SNIP or CB_WPN."""
    from net.stage0.battle import PER_SIDE
    offset = 17 if kind == "CB_SNIP" else 53
    rnd = random.Random(int(seed) * 10007 + offset)
    c = scfg()

    # Sub-contrast for CB_WPN: 0=Sniper vs Blast+Reg, 1=ArchBlast vs DirBlast+Reg,
    # 2=DirBlast vs DirGun+Reg, 3=DirGun vs Reg+Waver
    wpn_mode = int(mode_idx) % 4 if kind == "CB_WPN" else -1
    need_skv_enemy = (kind == "CB_WPN") and (wpn_mode in (0, 1, 2))
    fac1, fac2 = _pick_factions(rnd, held, require_skv_enemy=need_skv_enemy)
    factions = {1: c["factions"][fac1], 2: c["factions"][fac2]}

    if held == "map":
        mname = _HELD_MAPS[int(seed) % len(_HELD_MAPS)]
    else:
        mname = "ksl_plains_01" if rnd.random() < 0.25 else "flat"

    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)

    # Army sizes: include large realistic armies (especially on held=="size", also ~25% in train!)
    is_large_army = (held == "size") or (held is None and rnd.random() < 0.25)
    if is_large_army:
        n_sh = rnd.choice((4, 5, 6))
        n_inf = rnd.choice((5, 6, 7, 8))
        n_en_inf = rnd.choice((6, 8, 10, 11))
    else:
        n_sh = rnd.choice((2, 3, 4))
        n_inf = rnd.choice((1, 2, 3))
        n_en_inf = rnd.choice((2, 3, 4))

    # Build own shooters
    own_sn_pool = SNIPERS[fac1]
    own_gun_pool = DIR_GUN_HELD[fac1] if held == "unit" else DIR_GUN_TRAIN[fac1]
    own_reg_pool = REG_RNG_HELD[fac1] if held == "unit" else REG_RNG_TRAIN[fac1]
    own_other_pool = own_gun_pool + own_reg_pool

    if kind == "CB_SNIP":
        n_sn = 1 if (n_sh <= 3 or rnd.random() < 0.65) else 2
        sh_keys = [rnd.choice(own_sn_pool) for _ in range(n_sn)] + [
            rnd.choice(own_other_pool) for _ in range(n_sh - n_sn)
        ]
        sniper_local_idxs = list(range(n_sn))
    else:
        # CB_WPN: mix of snipers (in mode 0 or 35%) + mid/long shooters >= 120m so all weapon teams are cleanly reachable
        reach_pool = [k for k in own_other_pool if RANGES[k] >= 120.0] or own_other_pool
        if wpn_mode == 0 or rnd.random() < 0.35:
            sh_keys = [rnd.choice(own_sn_pool)] + [rnd.choice(reach_pool) for _ in range(n_sh - 1)]
        else:
            sh_keys = [rnd.choice(reach_pool) for _ in range(n_sh)]
        sniper_local_idxs = [i for i, k in enumerate(sh_keys) if RANGES[k] >= 200.0]

    inf_keys = [rnd.choice(INF_TRAIN[fac1]) for _ in range(n_inf)]
    en_inf_keys = [rnd.choice(INF_TRAIN[fac2]) for _ in range(n_en_inf)]

    # Build enemy ranged targets: (key, role_tag) where role_tag == "PRI" is the strictly highest-priority target
    en_rng_specs = []  # list of (key, role_tag)
    if kind == "CB_SNIP":
        pri_key = rnd.choice(SNIPERS[fac2])
        en_rng_specs.append((pri_key, "PRI"))
        if rnd.random() < 0.45:
            # Add a closer lower-tier enemy ranged distractor (weapon team or archer)
            if fac2 == "skv":
                d_pool = (ARCH_BLAST_HELD if held == "unit" else ARCH_BLAST_TRAIN) + DIR_BLAST_TRAIN + REG_RNG_TRAIN["skv"]
            else:
                d_pool = (DIR_GUN_HELD["emp"] if held == "unit" else DIR_GUN_TRAIN["emp"]) + REG_RNG_TRAIN["emp"]
            en_rng_specs.append((rnd.choice(d_pool), "DIST_RNG"))
    else:
        if wpn_mode == 0:
            # Sniper (PRI) vs Blast Weapon Team + Regular Shooter
            en_rng_specs.append((rnd.choice(SNIPERS[fac2]), "PRI"))
            bl_k = rnd.choice(ARCH_BLAST_HELD if held == "unit" else ARCH_BLAST_TRAIN) if rnd.random() < 0.5 else DIR_BLAST_TRAIN[0]
            en_rng_specs.append((bl_k, "DIST_RNG"))
            en_rng_specs.append((rnd.choice(REG_RNG_TRAIN[fac2]), "DIST_RNG"))
        elif wpn_mode == 1:
            # Arching Blast (Globadiers / held Bombardiers) (PRI) vs Direct Blast (Warpfire) + Regular Shooter
            pri_k = rnd.choice(ARCH_BLAST_HELD if held == "unit" else ARCH_BLAST_TRAIN)
            en_rng_specs.append((pri_k, "PRI"))
            en_rng_specs.append((DIR_BLAST_TRAIN[0], "DIST_RNG"))
            en_rng_specs.append((rnd.choice(REG_RNG_TRAIN[fac2]), "DIST_RNG"))
        elif wpn_mode == 2:
            # Direct Blast (Warpfire) (PRI) vs Direct Gunner (Ratling) + Regular Shooter
            en_rng_specs.append((DIR_BLAST_TRAIN[0], "PRI"))
            en_rng_specs.append((DIR_GUN_TRAIN["skv"][0], "DIST_RNG"))
            en_rng_specs.append((rnd.choice(REG_RNG_TRAIN["skv"]), "DIST_RNG"))
        else:
            # Direct Mid/Long Gunner (Ratling / Handgunners / held Ironsides) (PRI) vs Regular Shooter
            pri_k = rnd.choice(DIR_GUN_HELD[fac2] if held == "unit" else DIR_GUN_TRAIN[fac2])
            en_rng_specs.append((pri_k, "PRI"))
            en_rng_specs.append((rnd.choice(REG_RNG_HELD[fac2] if held == "unit" else REG_RNG_TRAIN[fac2]), "DIST_RNG"))

    # Keep total enemy count <= PER_SIDE - 1 (19)
    max_en_inf = max(1, (PER_SIDE - 1) - len(en_rng_specs))
    en_inf_keys = en_inf_keys[:max_en_inf]
    n_en_inf = len(en_inf_keys)
    # Keep total own count <= PER_SIDE - 1 (19)
    max_own_inf = max(1, (PER_SIDE - 1) - n_sh)
    inf_keys = inf_keys[:max_own_inf]
    n_inf = len(inf_keys)

    # Own placement: shooters in an unobstructed line (snipers on outer wing / front), own infantry on flank
    # so direct-fire LOS is cleanly open (just like scenes_stage3.py + Row-1 flank sniper deploy!)
    shift_s = rnd.uniform(-45.0, 45.0)
    sh_f = rnd.uniform(-35.0, 15.0)
    b1 = float(mz["b"])
    b2 = (b1 + 180.0) % 360.0
    spacing_sh = rnd.uniform(32.0, 40.0)
    sh_s = [shift_s + (i - (n_sh - 1) / 2.0) * spacing_sh for i in range(n_sh)]
    places_sh = []
    for s in sh_s:
        x, z = SP.world(mz, s, sh_f)
        places_sh.append((float(x), float(z), b1))

    flank_sign = rnd.choice((-1.0, 1.0))
    inf_places = []
    base_s = (max(sh_s) + 52.0) if flank_sign > 0 else (min(sh_s) - 52.0)
    for i in range(n_inf):
        row = i // 4
        col = i % 4
        x, z = SP.world(mz, base_s + flank_sign * col * 36.0, sh_f + 28.0 - row * 22.0)
        inf_places.append((float(x), float(z), b1))
    lx, lz = SP.world(mz, shift_s, sh_f - 35.0)

    # Enemy placement distances
    ang_deg = rnd.uniform(30.0, 44.0) if held == "angle" else rnd.uniform(0.0, 22.0)
    ang = math.radians(rnd.choice((-1.0, 1.0)) * ang_deg)

    if kind == "CB_SNIP":
        max_sn_rng = max(RANGES[sh_keys[i]] for i in sniper_local_idxs)
        if held == "range_edge":
            d_pri = max_sn_rng * rnd.uniform(0.91, 0.97)  # 237..252m for Long Rifles, 250..267m for Jezzails!
        else:
            d_pri = max_sn_rng * rnd.uniform(0.66, 0.96)  # 172..250m for Long Rifles, 182..264m for Jezzails!
        d_dist_rng = min(d_pri - rnd.uniform(22.0, 50.0), max_sn_rng * 0.80)
        d_inf_lo, d_inf_hi = min(105.0, d_pri * 0.45), min(175.0, d_pri * 0.72)
        clamp_sh = sniper_local_idxs
        max_d_cap = max_sn_rng - 4.0
    else:
        # CB_WPN: place PRI inside range of our shooters, and ALWAYS farther than DIST_RNG & closer melee!
        if wpn_mode == 0 and sniper_local_idxs:
            ref_rng = max(RANGES[sh_keys[i]] for i in sniper_local_idxs)
            clamp_sh = sniper_local_idxs
        else:
            ref_rng = min(RANGES[k] for k in sh_keys)
            clamp_sh = list(range(n_sh))
        if held == "range_edge":
            d_pri = ref_rng * rnd.uniform(0.84, 0.94)
        else:
            d_pri = ref_rng * rnd.uniform(0.68, 0.88)
        d_dist_rng = d_pri - rnd.uniform(16.0, 34.0)
        d_inf_lo, d_inf_hi = max(55.0, ref_rng * 0.42), max(70.0, d_dist_rng - 10.0)
        max_d_cap = ref_rng - 4.0

    # Assemble enemy items: (key, (x, z, b2), role_tag)
    en_all = []
    # 1. Melee infantry distractors (closer, spread across front)
    lat_inf = 34.0
    for i, ek in enumerate(en_inf_keys):
        row = i // 6
        col = i % 6
        row_n = min(6, n_en_inf - row * 6)
        lat_off = (col - (row_n - 1) / 2.0) * lat_inf + rnd.uniform(-6.0, 6.0)
        d_e = rnd.uniform(d_inf_lo, d_inf_hi) + row * 18.0
        s_e = shift_s + d_e * math.sin(ang) + lat_off * math.cos(ang)
        f_e = sh_f + d_e * math.cos(ang) - lat_off * math.sin(ang)
        x, z = SP.world(mz, s_e, f_e)
        en_all.append((ek, (float(x), float(z), b2), "INF"))

    # 2. Enemy ranged threats (PRI farthest, DIST_RNG closer)
    n_er = len(en_rng_specs)
    for idx_r, (rk, rtag) in enumerate(en_rng_specs):
        lat_off = (idx_r - (n_er - 1) / 2.0) * rnd.uniform(34.0, 48.0) + rnd.uniform(-10.0, 10.0)
        d_e = d_pri if rtag == "PRI" else max(62.0, d_dist_rng - idx_r * 8.0)
        s_e = shift_s + d_e * math.sin(ang) + lat_off * math.cos(ang)
        f_e = sh_f + d_e * math.cos(ang) - lat_off * math.sin(ang)
        x, z = SP.world(mz, s_e, f_e)
        x, z = _clamp_in_range(x, z, places_sh, sh_keys, clamp_sh, max_d_cap)
        en_all.append((rk, (float(x), float(z), b2), rtag))

    elx, elz = SP.world(mz, shift_s, sh_f + max(RANGES[k] for k in sh_keys) + 180.0)

    # Shuffle slots so slot index never leaks
    mine_items = [(k, p, False) for k, p in zip(inf_keys, inf_places)] + [(k, p, True) for k, p in zip(sh_keys, places_sh)]
    rnd.shuffle(mine_items)
    mine_keys = [x[0] for x in mine_items]
    mine_places = [x[1] for x in mine_items]

    rnd.shuffle(en_all)
    theirs_keys = [x[0] for x in en_all]
    theirs_places = [x[1] for x in en_all]
    theirs_tags = [x[2] for x in en_all]
    n_en = len(theirs_keys)
    pri_idx = next(i for i, t in enumerate(theirs_tags) if t == "PRI")
    pri_slot = PER_SIDE + 1 + pri_idx
    rng_mask = [t in ("PRI", "DIST_RNG") for t in theirs_tags]
    inf_idxs = [i for i, t in enumerate(theirs_tags) if t == "INF"]

    # In 30% of positive scenes, make one closer melee infantry unit waver so the net learns
    # that active Snipers / High-Threat Weapon Teams OVERRIDE wavering melee infantry!
    waver_idx = rnd.choice(inf_idxs) if (inf_idxs and rnd.random() < 0.30) else -1

    plan_halt = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in range(n_en)]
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
        "plan_theirs": plan_halt,
        "enemy": "scene",
        "limit": 120,
        "seed": int(seed),
        "held": held,
        "family": "CB1",
    }

    cause = copy.deepcopy(base)
    twin = copy.deepcopy(base)

    if waver_idx >= 0:
        cause["waver"] = {"theirs": [i == waver_idx for i in range(n_en)]}
        cause["steady_boost"] = {"theirs": [i != waver_idx for i in range(n_en)]}
        cause["worn"]["theirs"][waver_idx] = 0.48
        # Quiet twin must NOT waver (otherwise TS-2 would legitimately fire!)
        twin["worn"]["theirs"][waver_idx] = 0.48

    twin["empty_ammo"] = {"theirs": rng_mask}
    twin_kind = "CBN_SNIP" if kind == "CB_SNIP" else "CBN_WPN"

    cause["recipe"] = f"CB1.{kind}"
    cause["shoot"] = {
        "kind": kind, "held": held, "target_slot": pri_slot, "target_key": theirs_keys[pri_idx],
        "wpn_mode": wpn_mode, "has_waver_distractor": waver_idx >= 0,
    }
    twin["recipe"] = f"CB1.{twin_kind}"
    twin["shoot"] = {
        "kind": twin_kind, "held": held, "target_slot": None, "twin_of": [kind, int(seed)],
        "wpn_mode": wpn_mode,
    }
    return cause, twin


def set_specs(n: int, seed0: int, split: str = "S", held: str | None = None, kinds=KINDS, limit: int = 120) -> list[dict]:
    """Build n balanced cause/twin pairs (50% cause, 50% quiet twin) in disjoint seed range."""
    assert_seed_range(split, seed0, n)
    out = []
    i = 0
    wpn_c = 0
    while len(out) < n:
        kind = kinds[i % len(kinds)]
        m_idx = wpn_c if kind == "CB_WPN" else 0
        if kind == "CB_WPN":
            wpn_c += 1
        c_sp, t_sp = _base_scene(kind, int(seed0) + i, held=held, mode_idx=m_idx)
        c_sp["limit"] = int(limit)
        t_sp["limit"] = int(limit)
        out.append(c_sp)
        if len(out) < n:
            out.append(t_sp)
        i += 1
    return out


def held_specs(n_per_axis: int = 16, seed0: int = 970_000_000, limit: int = 120) -> list[dict]:
    """Build held-out H_cb across all 6 generalization axes."""
    total = int(n_per_axis) * len(HELD_AXES)
    assert_seed_range("H", seed0, total)
    out = []
    cur = int(seed0)
    for ax in HELD_AXES:
        out.extend(set_specs(n_per_axis, cur, split="H", held=ax, limit=limit))
        cur += n_per_axis
    return out
