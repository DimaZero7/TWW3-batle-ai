"""Scene generator for Stage 3B (T0-4: Infantry Screen Fast Flankers Approaching Allied Shooters).

Strictly disjoint seed ranges (400M..440M), standalone from scenes_shoot.py and scenes_stage3.py:
    train: [400_000_000, 405_000_000)
    V3B:   [405_000_000, 410_000_000)
    S3B:   [410_000_000, 420_000_000)
    H3B:   [420_000_000, 430_000_000)  (held-out axes: unit, factions, map=kho_wastes_01)

Paired Twin Scenes (IF / IFN, 50/50 paired, identical base seed, units, slots, positions, steady_boost):
    IF  (cause=1): 2-3 melee infantry (grp 0) + 2 allied p39 shooters behind (grp 2) + lord (grp 1) vs
                   1-2 enemy melee infantry holding back (no pinned melee enemy, ~come_other) + 1 enemy fast
                   flanker (p45 war_beast or p40 melee_cavalry) on randomized left/right flank ~85-115 m from
                   our allied shooters at t=5 s, charging directly at our nearest allied shooter.
    IFN (cause=0): IDENTICAL geometry, units, slots, and starting positions, EXCEPT the enemy fast flanker is
                   holding still (50%) OR running laterally/away from our shooters (50%, closing < 0 against
                   all allied shooters) -> TEACH_S3B stays KEEP!

Uses ranged_group=True (scenes_shoot.ctx) so p39 shooters live in grp 2 and grp 0 is melee infantry only.
"""
import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP
from net.tactic import scenes_shoot as SS
from net.tactic import scenes_stage3 as S3S

_TRAIN_MAPS = ("flat", "ksl_plains_01")
_HELD_MAP = "kho_wastes_01"
assert _HELD_MAP not in _TRAIN_MAPS

SEED_RANGES = {
    "train": (400_000_000, 405_000_000),
    "V3B":   (405_000_000, 410_000_000),
    "S3B":   (410_000_000, 420_000_000),
    "H3B":   (420_000_000, 430_000_000),
}


def assert_seed_range(split, seed0, count):
    """Assert [seed0, seed0 + count) lies strictly inside SEED_RANGES[split]."""
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


ctx = SS.ctx

# Disjoint train vs held infantry, shooters, and fast flankers
INF_TRAIN = {
    "emp": [
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_spearmen_0",
        "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_greatswords",
    ],
    "skv": [
        "wh2_main_skv_inf_clanrats_0",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_inf_clanrat_spearmen_0",
        "wh2_main_skv_inf_skavenslaves_0",
    ],
}
INF_HELD = {
    "emp": ["wh_main_emp_inf_halberdiers"],
    "skv": ["wh2_main_skv_inf_stormvermin_1"],
}

SHOOTERS_TRAIN = SS.SHOOTERS_TRAIN
SHOOTERS_HELD = SS.SHOOTERS_HELD
FAST_TRAIN = S3S.FAST_TRAIN
FAST_HELD = S3S.FAST_HELD
FAST_RUN = S3S.FAST_RUN

HELD_AXES = ("unit", "factions", "map")


def _pick_factions(rnd, held):
    if held == "factions":
        return "skv", "skv"
    if held == "unit":
        return "emp", rnd.choice(("emp", "skv"))
    return rnd.choice((("emp", "skv"), ("skv", "emp"), ("emp", "emp")))


def _base_scene(seed, held=None):
    """Build one IF / IFN twin pair on `seed`."""
    from net.stage0.battle import PER_SIDE
    rnd = random.Random(int(seed) * 10007 + 73)
    c = scfg()
    fac1, fac2 = _pick_factions(rnd, held)
    factions = {1: c["factions"][fac1], 2: c["factions"][fac2]}
    mname = _HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.25 else "flat")
    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1 = float(mz["b"])
    b2 = (b1 + 180.0) % 360.0

    n_inf = rnd.choice((2, 3))
    n_sh = 2
    n_en_inf = rnd.choice((1, 2))
    n_en = n_en_inf + 1

    inf_pool1 = INF_HELD[fac1] if held == "unit" else INF_TRAIN[fac1]
    sh_pool1 = SHOOTERS_HELD[fac1] if held == "unit" else SHOOTERS_TRAIN[fac1]
    fast_pool2 = FAST_HELD[fac2] if held == "unit" else FAST_TRAIN[fac2]
    en_inf_pool2 = INF_HELD[fac2] if held == "unit" else INF_TRAIN[fac2]

    inf_keys = [rnd.choice(inf_pool1) for _ in range(n_inf)]
    sh_keys = [rnd.choice(sh_pool1) for _ in range(n_sh)]
    en_inf_keys = [rnd.choice(en_inf_pool2) for _ in range(n_en_inf)]
    fast_key = rnd.choice(fast_pool2)

    # Our formation: 2-3 melee infantry in front, 2 allied p39 shooters behind, lord behind shooters
    shift_s = rnd.uniform(-45.0, 45.0)
    inf_f = rnd.uniform(0.0, 20.0)
    inf_spacing = rnd.uniform(44.0, 52.0)
    inf_s = [shift_s + (i - (n_inf - 1) / 2.0) * inf_spacing for i in range(n_inf)]
    inf_places = []
    for s in inf_s:
        x, z = SP.world(mz, s, inf_f)
        inf_places.append((float(x), float(z), b1))

    sh_f = inf_f - rnd.uniform(44.0, 52.0)
    sh_spacing = rnd.uniform(36.0, 44.0)
    sh_s = [shift_s + (i - (n_sh - 1) / 2.0) * sh_spacing for i in range(n_sh)]
    places_sh = []
    for s in sh_s:
        x, z = SP.world(mz, s, sh_f)
        places_sh.append((float(x), float(z), b1))

    lx, lz = SP.world(mz, shift_s, sh_f - 32.0)

    # Enemy melee infantry holding well back in front (no melee/pin, ~come_other for our infantry)
    en_inf_f = inf_f + rnd.uniform(95.0, 125.0)
    en_inf_spacing = rnd.uniform(46.0, 56.0)
    en_inf_places = []
    for i in range(n_en_inf):
        s_e = shift_s + (i - (n_en_inf - 1) / 2.0) * en_inf_spacing
        x, z = SP.world(mz, s_e, en_inf_f)
        en_inf_places.append((float(x), float(z), b2))

    # Enemy fast flanker on randomized left or right flank:
    # Placed so at t=5 s (after ~2.8-3.8 s of running ~22-28 m) it is ~85-115 m from our nearest shooter,
    # ~55-90 m from our flank infantryman (well inside 150 m and d_ks+35 m, clearly >25 m closer than other inf,
    # and >35 m edge gap so unit counter doesn't preemptively trigger before tick 1).
    flank_sign = rnd.choice((-1.0, 1.0))
    near_sh_s = max(sh_s) if flank_sign > 0 else min(sh_s)
    spd_f = FAST_RUN.get(fast_key, 8.0)
    from_s = rnd.uniform(1.4, 2.1) if spd_f >= 9.0 else rnd.uniform(1.0, 1.7)
    # Start ~112-128 m from near_sh on the flank -> ~86-106 m at t=5 s (comfortably <= 130 m)
    flank_lat = rnd.uniform(96.0, 114.0)
    flank_fwd = rnd.uniform(18.0, 44.0)
    fast_s = near_sh_s + flank_sign * flank_lat
    fast_f = sh_f + flank_fwd
    fx_w, fz_w = SP.world(mz, fast_s, fast_f)
    # Face roughly toward our shooters
    sh_cx = sum(p[0] for p in places_sh) / n_sh
    sh_cz = sum(p[1] for p in places_sh) / n_sh
    fast_b = math.degrees(math.atan2(sh_cx - fx_w, sh_cz - fz_w)) % 360.0
    fast_place = (float(fx_w), float(fz_w), float(fast_b))

    # Enemy lord parked far behind
    elx, elz = SP.world(mz, shift_s, en_inf_f + 160.0)

    # Shuffle slot order of mine (infantry + shooters) and theirs (en_inf + fast) so slot index never leaks
    mine_items = [(k, p, False) for k, p in zip(inf_keys, inf_places)] + [(k, p, True) for k, p in zip(sh_keys, places_sh)]
    rnd.shuffle(mine_items)
    mine_keys = [x[0] for x in mine_items]
    mine_places = [x[1] for x in mine_items]
    sh_indices = [i for i, x in enumerate(mine_items) if x[2]]

    en_keys_orig = en_inf_keys + [fast_key]
    en_places_orig = en_inf_places + [fast_place]
    en_items = [(en_keys_orig[i], en_places_orig[i], i == n_en - 1) for i in range(n_en)]
    rnd.shuffle(en_items)
    theirs_keys = [x[0] for x in en_items]
    theirs_places = [x[1] for x in en_items]
    fast_idx = next(i for i, x in enumerate(en_items) if x[2])
    fast_slot = PER_SIDE + 1 + fast_idx

    # Enemy melee infantry halt immediately (standing still, no melee/pin, ~come_other)
    plan_cause = [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in range(n_en)]
    plan_twin = copy.deepcopy(plan_cause)

    # Nearest shooter to fast flanker is the charge target in IF
    target_sh_local = min(
        sh_indices,
        key=lambda idx_s: math.hypot(mine_places[idx_s][0] - fx_w, mine_places[idx_s][1] - fz_w),
    )
    plan_cause[fast_idx] = {"kind": "at", "k": target_sh_local, "run": True, "from_s": round(from_s, 2)}

    # IFN twin: 50% stationary hold, 50% running laterally/away from ALL our shooters (closing < 0 on all shooters!)
    if int(seed) % 2 == 0:
        plan_twin[fast_idx] = {"kind": "hold"}
        twin_mode = "hold"
    else:
        # Vector from fast flanker toward shooter centroid
        dx, dz = sh_cx - fx_w, sh_cz - fz_w
        dn = max(math.hypot(dx, dz), 1e-6)
        ux, uz = dx / dn, dz / dn
        # Rotate away from shooters by +-115 deg (toward outward/+f so closing < 0 on EVERY allied shooter!)
        ang_away = math.radians(rnd.choice((-1.0, 1.0)) * rnd.uniform(110.0, 145.0))
        rx = ux * math.cos(ang_away) - uz * math.sin(ang_away)
        rz = ux * math.sin(ang_away) + uz * math.cos(ang_away)
        # Verify moving point is genuinely moving away from BOTH shooters (dot < -0.1)
        if any(((mine_places[i][0] - fx_w) * rx + (mine_places[i][1] - fz_w) * rz) >= 0.0 for i in sh_indices):
            rx, rz = -ux, -uz
        plan_twin[fast_idx] = {
            "kind": "point",
            "x": float(fx_w + rx * 180.0),
            "z": float(fz_w + rz * 180.0),
            "run": True,
            "from_s": round(from_s, 2),
        }
        twin_mode = "away"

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
        "limit": 90,
        "seed": int(seed),
        "held": held,
        "family": "S3B",
    }

    cause = copy.deepcopy(base)
    twin = copy.deepcopy(base)
    cause["plan_theirs"] = plan_cause
    twin["plan_theirs"] = plan_twin

    cause["recipe"] = "S3B.IF"
    cause["t04"] = {
        "kind": "IF", "held": held, "target_slot": fast_slot, "target_key": fast_key,
        "flank": "right" if flank_sign > 0 else "left",
    }
    twin["recipe"] = "S3B.IFN"
    twin["t04"] = {
        "kind": "IFN", "held": held, "target_slot": None, "twin_mode": twin_mode,
        "twin_of": ["IF", int(seed)],
    }
    return cause, twin


def set_specs(n, seed0, held=None):
    """Build n Stage 3B scenes: 50/50 paired IF (cause=1) / IFN (cause=0 twin)."""
    out = []
    i = 0
    while len(out) < n:
        c_sp, t_sp = _base_scene(int(seed0) + i, held=held)
        out.append(c_sp)
        if len(out) < n:
            out.append(t_sp)
        i += 1
    return out[:n]
