"""Long-Range Sniper High-Value Infantry Focus (CB-2 / Point 3) scene generator.

Disjoint seed bands (991M..999M — zero overlap with S0..S4, TP-1, or CB-1 950M..990M).
All scenes are 50/50 paired (cause vs quiet-twin), 100% passport-driven, covering all 4 modes
at long sniper distance (155..255 m) where the legacy backbone previously had a KEEP cliff:
  - mode 0 (chaff_plus_elite)  : Closer expendable chaff + mid shielded inf + farther high-value elite -> elite!
  - mode 1 (armor_contrast_lr) : Closer low-armour inf + farther high-armour elite (Greatswords/Stormvermin) -> armored!
  - mode 2 (shield_contrast_lr): Closer frontally-shielded inf + farther unshielded inf at equal armour -> unshielded!
  - mode 3 (dps_contrast_lr)   : Closer weak unshielded inf + farther high-DPS unshielded inf (Plague Monks) -> high-DPS!

Quiet twins (`INFN`):
  - 34% `nearest_best` : highest-value enemy infantry is ALREADY nearest (marching straight at us) -> KEEP!
  - 33% `same_tier`    : all marching enemy infantry are identical units -> KEEP!
  - 33% `halted`       : exact same cause units, halted (`closing == 0`) -> KEEP!

Held-out axes `H_inf`: `range_edge` (225..256m), `angle` (30..44 deg), `map` (kho_wastes_01, badlands_wastelands_01),
`size` (6..10 enemies), `factions` (skv Jezzails vs emp), `unit` (held-out infantry: halberdiers, stormvermin_0,
death_runners_0 — strictly absent from training!).
"""
from __future__ import annotations

import contextlib
import copy
import math
import random

from net.stage0 import specs as SP
from net.tactic import scenes_cb as CBS
from net.tactic import scenes_stage4 as S4S

PER_SIDE = S4S.PER_SIDE

# Disjoint seed bands (991M..999M)
CB2_TRAIN_SEED_BASE = 991_000_000
CB2_EXAM_SEED_BASE = 995_000_000
CB2_HELD_SEED_BASE = 997_000_000

HELD_AXES = ("range_edge", "angle", "map", "size", "factions", "unit")

TRAIN_MAPS = ("flat", "ksl_plains_01", "ksl_river_01")
HELD_MAPS = ("kho_wastes_01", "badlands_wastelands_01")

SNIPERS = {
    "emp": ["wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],
}
RANGES = {
    "wh3_dlc25_emp_inf_hochland_long_rifles": 260.0,
    "wh2_dlc12_skv_inf_warplock_jezzails_0": 275.0,
}

OWN_INF = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_1"],
    "skv": ["wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1"],
}

# Strictly separated train vs held-out enemy infantry pools!
HELD_OUT_INF_KEYS = frozenset({
    "wh_main_emp_inf_halberdiers",
    "wh2_main_skv_inf_stormvermin_0",
    "wh2_main_skv_inf_death_runners_0",
})

CHAFF_EN = {
    "skv": ["wh2_main_skv_inf_skavenslaves_0", "wh2_main_skv_inf_skavenslave_spearmen_0"],
}
LO_SHIELD_EN = {
    "emp": ["wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_swordsmen"],
    "skv": ["wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_clanrat_spearmen_1"],
}
LO_UNSH_WEAK_EN = {
    "emp": ["wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0", "wh2_main_skv_inf_clanrat_spearmen_0"],
}
LO_UNSH_HIDPS_TRAIN = {
    "skv": ["wh2_main_skv_inf_plague_monks", "wh2_main_skv_inf_plague_monk_censer_bearer"],
}
LO_UNSH_HIDPS_HELD = {
    "emp": ["wh_main_emp_inf_halberdiers"],
    "skv": ["wh2_main_skv_inf_death_runners_0"],
}
HI_ARM_TRAIN = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_stormvermin_1"],
}
HI_ARM_HELD = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_stormvermin_0"],
}


@contextlib.contextmanager
def ctx():
    with CBS.ctx():
        yield


def _clamp_in_range(x, z, places_sh, sh_keys, idxs, max_d_cap):
    cx = sum(places_sh[i][0] for i in idxs) / len(idxs)
    cz = sum(places_sh[i][1] for i in idxs) / len(idxs)
    dx, dz = x - cx, z - cz
    d = math.hypot(dx, dz)
    if d > max_d_cap and d > 1e-6:
        scale = max_d_cap / d
        return cx + dx * scale, cz + dz * scale
    return x, z


def make_pair(seed: int, mode: int, held: str | None = None, variant_idx: int | None = None):
    """Build (cause_spec, twin_spec) for long-range sniper infantry focus (mode 0..3)."""
    rnd = random.Random(int(seed) * 10007 + 313 + int(mode) * 19)
    c = S4S.scfg()
    v = int(variant_idx) if variant_idx is not None else int(seed)

    # Choose factions cleanly per mode and held-out axis
    if held == "factions":
        f1 = "skv"
        f2 = "emp" if mode in (1, 2) else "skv"
    elif held == "unit":
        f1 = rnd.choice(("emp", "skv"))
        f2 = "emp" if mode in (2, 3) and (v % 2 == 0) else "skv"
    else:
        f1 = rnd.choice(("emp", "skv"))
        if mode == 0:
            f2 = "skv"  # Skaven has authentic expendable chaff
        elif mode == 3:
            f2 = "skv"  # Skaven has clean >=1.35x unshielded DPS contrast in train (Plague Monks vs Clanrats_0)
        else:
            f2 = rnd.choice(("emp", "skv"))

    mp = rnd.choice(HELD_MAPS) if held == "map" else rnd.choice(TRAIN_MAPS)
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    # Own army: 1 flank infantry (slot 1, out of direct-fire LOS) + 1..2 snipers (slots 2..3)
    sn_key = rnd.choice(SNIPERS[f1])
    n_sn = 1 if (v % 2 == 0) else 2
    sh_keys = [sn_key] * n_sn
    inf_keys = [rnd.choice(OWN_INF[f1])]
    sn_rng = RANGES[sn_key]

    s0 = rnd.uniform(-35.0, 35.0)
    f0 = rnd.uniform(-18.0, 18.0)
    flank = rnd.choice((-1.0, 1.0))
    places_sh = [(*SP.world(mz, s0 + (i - (n_sn - 1) / 2.0) * 32.0, f0), b1) for i in range(n_sn)]
    places_inf = [(*SP.world(mz, s0 + flank * 95.0, f0 + 25.0), b1)]
    lx1, lz1 = SP.world(mz, s0, f0 - 38.0)
    lx2, lz2 = SP.world(mz, s0, f0 + sn_rng + 180.0)

    # Enemy keys: near (worse) vs pri (high-value target) + optional extra worse distractors
    if mode == 0:
        # Chaff in front + optional shielded clanrat mid + elite (armored OR unshielded high-DPS) behind
        k_near = rnd.choice(CHAFF_EN["skv"])
        if held == "unit":
            k_pri = rnd.choice(HI_ARM_HELD["skv"] if (v % 2 == 0) else LO_UNSH_HIDPS_HELD["skv"])
        else:
            k_pri = rnd.choice(HI_ARM_TRAIN["skv"] if (v % 2 == 0) else LO_UNSH_HIDPS_TRAIN["skv"])
        k_mid = rnd.choice(LO_SHIELD_EN["skv"])
        en_extra = [k_mid]
    elif mode == 1:
        # Low-armor infantry in front + high-armor elite behind
        k_near = rnd.choice(LO_SHIELD_EN[f2] + LO_UNSH_WEAK_EN[f2])
        k_pri = rnd.choice(HI_ARM_HELD[f2] if held == "unit" else HI_ARM_TRAIN[f2])
        en_extra = []
    elif mode == 2:
        # Frontally-shielded infantry in front + unshielded infantry at equal armor tier behind
        if held == "unit" and f2 == "skv" and (v % 2 == 1):
            # High-armor shielded Stormvermin_1 vs high-armor unshielded Stormvermin_0!
            k_near = "wh2_main_skv_inf_stormvermin_1"
            k_pri = "wh2_main_skv_inf_stormvermin_0"
        elif held == "unit" and f2 == "emp":
            k_near = rnd.choice(LO_SHIELD_EN["emp"])
            k_pri = "wh_main_emp_inf_halberdiers"
        else:
            k_near = rnd.choice(LO_SHIELD_EN[f2])
            if f2 == "skv":
                k_pri = rnd.choice(LO_UNSH_HIDPS_TRAIN["skv"] + LO_UNSH_WEAK_EN["skv"])
            else:
                k_pri = rnd.choice(LO_UNSH_WEAK_EN["emp"])
        en_extra = []
    else:
        # Mode 3: weak unshielded infantry in front + >=1.35x high-DPS unshielded infantry behind
        k_near = rnd.choice(LO_UNSH_WEAK_EN[f2])
        if held == "unit":
            k_pri = rnd.choice(LO_UNSH_HIDPS_HELD[f2])
        else:
            k_pri = rnd.choice(LO_UNSH_HIDPS_TRAIN[f2])
        en_extra = []

    # Add extra lower-tier distractors in large-army (`size`) held-out or 40% of normal scenes
    n_extra_dist = rnd.randint(3, 5) if held == "size" else (rnd.randint(1, 2) if rnd.random() < 0.45 else 0)
    for _ in range(n_extra_dist):
        en_extra.append(k_near)

    # Distances: cover 155..256 m (full long-range sniper envelope!)
    ang_deg = rnd.uniform(28.0, 42.0) if held == "angle" else rnd.uniform(0.0, 18.0)
    ang = math.radians(rnd.choice((-1.0, 1.0)) * ang_deg)
    if held == "range_edge":
        d_pri = sn_rng * rnd.uniform(0.89, 0.96)          # 231..250m for Long Rifles, 245..264m for Jezzails!
        d_near = d_pri - rnd.uniform(26.0, 58.0)
    else:
        d_pri = sn_rng * rnd.uniform(0.68, 0.94)          # 177..244m for Long Rifles, 187..258m for Jezzails!
        d_near = max(130.0, d_pri - rnd.uniform(24.0, 62.0))

    # Build cause enemy placements: k_near strictly closest, k_pri farther within +110m & inside sn_rng
    # All enemy units face straight toward our snipers (`b2` + angle) and march via plan `at k=1` (shooter slot!)
    def _place_at(d_e, lat_off):
        se = s0 + d_e * math.sin(ang) + lat_off * math.cos(ang)
        fe = f0 + d_e * math.cos(ang) - lat_off * math.sin(ang)
        x, z = SP.world(mz, se, fe)
        x, z = _clamp_in_range(x, z, places_sh, sh_keys, list(range(n_sn)), sn_rng - 6.0)
        return (float(x), float(z), b2)

    p_near = _place_at(d_near, -flank * rnd.uniform(10.0, 22.0))
    p_pri = _place_at(d_pri, flank * rnd.uniform(10.0, 24.0))

    en_items = [(k_near, p_near, "NEAR"), (k_pri, p_pri, "PRI")]
    for idx_ex, kx in enumerate(en_extra):
        side_s = -1.0 if idx_ex % 2 == 0 else 1.0
        d_ex = min(d_pri - 4.0, max(d_near + 8.0, d_near + rnd.uniform(8.0, 28.0)))
        lat_ex = side_s * (36.0 + (idx_ex // 2) * 32.0) + rnd.uniform(-5.0, 5.0)
        en_items.append((kx, _place_at(d_ex, lat_ex), "DIST"))

    # Shuffle enemy slots so slot order never leaks
    rnd.shuffle(en_items)
    theirs_keys = [x[0] for x in en_items]
    theirs_places = [x[1] for x in en_items]
    theirs_tags = [x[2] for x in en_items]
    pri_idx = next(i for i, t in enumerate(theirs_tags) if t == "PRI")
    near_idx = next(i for i, t in enumerate(theirs_tags) if t == "NEAR")
    pri_slot = PER_SIDE + 1 + pri_idx

    mine = inf_keys + sh_keys
    p_mine = places_inf + places_sh
    n_en = len(theirs_keys)
    # `k=1` targets mine[1] = first sniper; run=True guarantees closing >= 2.5 m/s by t=5s even uphill!
    plan_march = [{"kind": "at", "k": 1, "run": True} for _ in range(n_en)]
    plan_halt = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in range(n_en)]

    base = {
        "map": mp,
        "fac": {1: f1, 2: f2},
        "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
        "mine": mine,
        "theirs": theirs_keys,
        "places_mine": p_mine,
        "places_theirs": theirs_places,
        "lords": {1: (float(lx1), float(lz1), b1), 2: (float(lx2), float(lz2), b2)},
        "mine_zone": mz,
        "enemy_zone": ez,
        "worn": {"mine": [None] * len(mine), "theirs": [None] * n_en},
        "steady_boost": {"theirs": [True] * n_en},
        "enemy": "scene",
        "limit": 120,
        "seed": int(seed),
        "held": held,
        "family": "CB2",
    }

    cause = copy.deepcopy(base)
    cause["plan_theirs"] = plan_march
    cause["recipe"] = f"CB2.INF_M{mode}"
    cause["shoot"] = {
        "kind": "CB2_INF",
        "mode": int(mode),
        "cause": True,
        "held": held,
        "target_slot": pri_slot,
        "d_pri": round(float(d_pri), 1),
        "d_near": round(float(d_near), 1),
    }

    twin = copy.deepcopy(base)
    tmode = ("nearest_best", "same_tier", "halted")[v % 3]
    if tmode == "nearest_best":
        # Swap places of PRI and NEAR so PRI is strictly closest! Also drop any mid distractors closer than PRI.
        tw_keys = [k_pri, k_near]
        tw_places = [p_near, p_pri]  # k_pri gets p_near (closest!), k_near gets p_pri (farther!)
        twin["theirs"] = tw_keys
        twin["places_theirs"] = tw_places
        twin["worn"]["theirs"] = [None, None]
        twin["steady_boost"]["theirs"] = [True, True]
        twin["plan_theirs"] = [{"kind": "at", "k": 1, "run": True}, {"kind": "at", "k": 1, "run": True}]
    elif tmode == "same_tier":
        # Identical marching enemy infantry units -> no contrast -> KEEP!
        same_k = k_pri if (v % 2 == 0) else k_near
        twin["theirs"] = [same_k] * n_en
        twin["plan_theirs"] = plan_march
    else:
        # Exact same cause units, halted (`closing == 0`) -> KEEP!
        twin["plan_theirs"] = plan_halt

    twin["recipe"] = f"CB2.INFN_M{mode}"
    twin["shoot"] = {
        "kind": "CB2_INFN",
        "mode": int(mode),
        "cause": False,
        "held": held,
        "twin_mode": tmode,
        "target_slot": None,
    }
    return cause, twin


def train_specs(n: int = 192, seed_base: int = CB2_TRAIN_SEED_BASE) -> list[dict]:
    """Balanced 50/50 cause/quiet-twin training scenes across modes 0..3 (zero held-out units!)."""
    out = []
    n_pairs = n // 2
    for i in range(n_pairs):
        mode = i % 4
        c, t = make_pair(seed_base + i, mode=mode, held=None, variant_idx=i)
        out.append(c)
        out.append(t)
    return out


def exam_specs(n: int = 96, seed_base: int = CB2_EXAM_SEED_BASE) -> list[dict]:
    """Balanced 50/50 main exam scenes across modes 0..3."""
    out = []
    n_pairs = n // 2
    for i in range(n_pairs):
        mode = i % 4
        c, t = make_pair(seed_base + i, mode=mode, held=None, variant_idx=i)
        out.append(c)
        out.append(t)
    return out


def held_specs(per_axis: int = 8, seed_base: int = CB2_HELD_SEED_BASE) -> list[dict]:
    """Balanced 50/50 held-out exam across all 6 held-out axes."""
    out = []
    n_pairs = per_axis // 2
    idx = 0
    for ax in HELD_AXES:
        for i in range(n_pairs):
            mode = i % 4
            c, t = make_pair(seed_base + idx, mode=mode, held=ax, variant_idx=i)
            out.append(c)
            out.append(t)
            idx += 1
    return out
