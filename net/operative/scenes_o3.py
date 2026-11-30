"""Scene generator for Operative O0-3 ('Ranged Standoff LR Under Own Ranged Superiority').

Strictly disjoint seed ranges (750M..790M):
    train : [750_000_000, 760_000_000)
    V     : [760_000_000, 770_000_000)
    S     : [770_000_000, 780_000_000)
    H     : [780_000_000, 790_000_000)

Strictly disjoint shooter range pools:
    train / V / S   : 120..145 m ONLY (archers, handgunners, skavenslave_slingers, night_runners_1, gutter_runner_slingers)
    held == range_m : 160..275 m ONLY (crossbowmen, huntsmen, hochland_long_rifles, warplock_jezzails) — NEVER in train!

Scene kinds (mix of deploy + live non-deploy ptr states LS/LR):
  Cause:
    O3_LR        : att=1, own ammo-bearing ranged_share > enemy + 0.15, (gap > 0.85 * own_eff_range OR ptr=='LS'),
                   enemy holding (e_close < 1.0) -> LR.
  Paired twins & contrast cases:
    O3N_DEF      : att == 0 -> KEEP.
    O3N_COME     : enemy advancing (e_close >= 1.0) -> KEEP.
    O3N_IN_RANGE : already within 0.85 * own_eff_range (mix of deploy and ptr=='LR' lr_same=True) -> KEEP.
    O3N_BAL_LS   : own_rs <= enemy_rs + 0.15 (balanced ranged/melee) at same far gap -> LS (NOT LR!).
    O3_AMMO_EXIT : ptr == 'LR' with all own shooters empty_ammo (own_eff_range=0, own_rs=0) -> LS (gap>100m) / LM (gap<=100m).
"""
import math
import random

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import scenes_o2 as SO2
from net.stage0 import cfg as scfg

SEED_RANGES = {
    "train": (750_000_000, 760_000_000),
    "V":     (760_000_000, 770_000_000),
    "S":     (770_000_000, 780_000_000),
    "H":     (780_000_000, 790_000_000),
}

# Strictly <= 145 m in train/V/S so held-out range_m (160..275 m) NEVER leaks into train!
RANGED_O3_TRAIN = {
    "emp": [
        "wh2_dlc13_emp_inf_archers_0",          # 120 m
        "wh_main_emp_inf_handgunners",          # 145 m
    ],
    "skv": [
        "wh2_main_skv_inf_skavenslave_slingers_0",  # 120 m
        "wh2_main_skv_inf_night_runners_1",         # 120 m
        "wh2_main_skv_inf_gutter_runner_slingers_0",# 145 m
    ],
}

# Held-out unseen shooter units within train range band (145 m)
RANGED_O3_HELD_UNIT = {
    "emp": ["wh3_dlc25_emp_inf_nuln_ironsides"],     # 145 m
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],      # 145 m
}

# Strictly >= 160 m — ONLY used when held == "range_m"
RANGED_O3_HELD_RANGE = {
    "emp": [
        "wh_main_emp_inf_crossbowmen",               # 160 m
        "wh2_dlc13_emp_inf_huntsmen_0",              # 180 m
        "wh3_dlc25_emp_inf_hochland_long_rifles",    # 275 m
    ],
    "skv": [
        "wh2_dlc12_skv_inf_warplock_jezzails_0",     # 275 m
    ],
}

TWIN_KINDS = ("O3N_DEF", "O3N_COME", "O3N_IN_RANGE", "O3N_BAL_LS", "O3_AMMO_EXIT")
QUIET_TWIN_KINDS = ("O3N_DEF", "O3N_COME", "O3N_IN_RANGE")
HELD_AXES = ("unit", "map", "size", "range_m")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


def _draw_o3_army(rnd, fac, n, n_rng, held=None):
    mp = SO2.MELEE_HELD[fac] if held == "unit" else SO2.MELEE_TRAIN[fac]
    if held == "range_m":
        rp = RANGED_O3_HELD_RANGE[fac]
    elif held == "unit":
        rp = RANGED_O3_HELD_UNIT[fac]
    else:
        rp = RANGED_O3_TRAIN[fac]
    arr = [rnd.choice(rp) for _ in range(n_rng)] + [rnd.choice(mp) for _ in range(n - n_rng)]
    rnd.shuffle(arr)
    return arr


def scene(seed, split, held=None, twin=None):
    assert twin is None or twin in TWIN_KINDS, twin
    assert held is None or held in HELD_AXES, held

    rnd = random.Random(int(seed) * 31 + 17)
    sc = scfg()
    f1 = rnd.choice(("emp", "skv"))
    f2 = rnd.choice(("emp", "skv"))
    mp = SO2.HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.35 else "flat")
    n = 7 if held == "size" else rnd.choice((4, 5, 6))
    h = rnd.uniform(0.0, 360.0)
    hb = (h + 180.0) % 360.0
    fwd = (math.sin(math.radians(h)), math.cos(math.radians(h)))

    n_own_rng = max(2, int(math.ceil(n * 0.45)))
    n_en_rng = 0 if rnd.random() < 0.70 else max(0, n_own_rng - 2)
    mine = _draw_o3_army(rnd, f1, n, n_own_rng, held=held)
    theirs = _draw_o3_army(rnd, f2, n, n_en_rng, held=None if held == "range_m" else held)

    own_rng = O3.own_eff_range_keys(mine)
    lr_thresh = O3.LR_RANGE_FRAC * own_rng
    gap = lr_thresh + rnd.uniform(30.0, 150.0)
    att = 1
    sec = float(rnd.choice((30, 45, 60, 75, 90, 120)))
    born = 0.0
    # Non-deploy states mixed into train/V/S/H!
    r_state = rnd.random()
    if r_state < 0.50:
        ptr = "deploy"
        born = 0.0
    elif r_state < 0.85:
        ptr = "LS"
        born = max(15.0, sec - float(rnd.choice((15, 25, 40))))
        if rnd.random() < 0.45:
            # Active LS walk already inside 0.85 * R -> must still halt at LR!
            gap = max(65.0, lr_thresh * rnd.uniform(0.65, 0.96))
    else:
        ptr = "LR"
        born = max(15.0, sec - float(rnd.choice((20, 35, 50))))
    lr_same = False
    ls_same = False
    e_close_max = 0.0
    en_mode = "hold"
    empty_own_ammo = False

    if twin == "O3N_DEF":
        att = 0
    elif twin == "O3N_COME":
        e_close_max = round(rnd.uniform(1.8, 3.5), 2)
        en_mode = "walkin"
    elif twin == "O3N_IN_RANGE":
        gap = max(45.0, lr_thresh * rnd.uniform(0.45, 0.78))
        if rnd.random() < 0.50:
            ptr = "deploy"
            born = 0.0
            lr_same = False
        else:
            ptr = "LR"
            born = max(15.0, sec - float(rnd.choice((15, 30, 45))))
            lr_same = True
    elif twin == "O3N_BAL_LS":
        actual_own_rng = sum(1 for k in mine if O2.is_ranged_key(k))
        theirs = _draw_o3_army(rnd, f2, n, actual_own_rng, held=None if held == "range_m" else held)
        gap = max(150.0, lr_thresh + rnd.uniform(30.0, 120.0))
        ptr = "deploy"
        born = 0.0
        lr_same = False
    elif twin == "O3_AMMO_EXIT":
        # Own shooters ran out of ammo while on LR -> must exit LR (LS if above threshold else LM)!
        # Account for BOTH thresholds (FAR_GAP_M=100m when en_rs<=0.15, ASSAULT_RNG_GAP_M=140m when en_rs>0.15)
        # with >= 20m safety margins so actual formation depth NEVER flips the label!
        ptr = "LR"
        born = max(15.0, sec - float(rnd.choice((30, 45, 60))))
        empty_own_ammo = True
        lr_same = True
        en_rs_chk = O2.ranged_share_keys(theirs)
        if en_rs_chk > O2.ASSAULT_RNG_MARGIN:
            gap = rnd.uniform(160.0, 210.0) if (int(seed) % 2 == 0) else rnd.uniform(55.0, 115.0)
        else:
            gap = rnd.uniform(120.0, 190.0) if (int(seed) % 2 == 0) else rnd.uniform(50.0, 75.0)

    mid_x = rnd.uniform(-120.0, 120.0)
    mid_z = rnd.uniform(-120.0, 120.0)
    half_d = 10.0
    c_gap = gap + 2.0 * half_d
    mx, mz_c = mid_x - 0.5 * c_gap * fwd[0], mid_z - 0.5 * c_gap * fwd[1]
    ex, ez_c = mid_x + 0.5 * c_gap * fwd[0], mid_z + 0.5 * c_gap * fwd[1]

    places_mine = SO2._line_places(mx, mz_c, h, n)
    places_theirs = SO2._line_places(ex, ez_c, hb, n)
    lords = {
        1: (mx - 60.0 * fwd[0], mz_c - 60.0 * fwd[1], h),
        2: (ex + 60.0 * fwd[0], ez_c + 60.0 * fwd[1], hb),
    }

    own_rs = 0.0 if empty_own_ammo else O2.ranged_share_keys(mine)
    eff_rng = 0.0 if empty_own_ammo else float(own_rng)
    en_rs = O2.ranged_share_keys(theirs)
    snap_order = {
        "skill": 0, "ptr": ptr,
        "zone": (float(mx), float(mz_c), float(h)),
        "goal": (float(mx), float(mz_c)),
        "born": float(born),
    }
    snap_facts = {
        "att": att, "sec": sec, "melee": False, "comer": False,
        "e_close_max": e_close_max, "gap": round(float(gap), 3),
        "ls_same": ls_same, "lm_same": False, "lr_same": lr_same,
        "own_ranged_share": round(own_rs, 4),
        "enemy_ranged_share": round(en_rs, 4),
        "own_max_range": round(eff_rng, 2),
        "order_age": round(sec - born, 3),
        "ptr": ptr,
        "moving": (ptr == "LS"), "own_v": 2.2 if (ptr == "LS") else 0.0,
        "empty_own_ammo": empty_own_ammo,
    }
    teacher_ptr, teacher_why = O3.teach_o3(snap_facts, snap_order)
    if twin is None:
        assert teacher_ptr == "LR", f"O0-3 cause seed {seed} gave {teacher_ptr} ({teacher_why})!"
    elif twin == "O3N_BAL_LS":
        assert teacher_ptr == "LS", f"O0-3 O3N_BAL_LS seed {seed} gave {teacher_ptr} ({teacher_why})!"
    elif twin == "O3_AMMO_EXIT":
        want = "LM" if (gap <= O2.FAR_GAP_M or (en_rs > O2.ASSAULT_RNG_MARGIN and gap <= O2.ASSAULT_RNG_GAP_M)) else "LS"
        assert teacher_ptr == want, f"O0-3 O3_AMMO_EXIT seed {seed} gave {teacher_ptr} ({teacher_why}), want {want}!"
    else:
        assert teacher_ptr is None, f"O0-3 twin {twin} seed {seed} fired {teacher_ptr} ({teacher_why})!"

    empty_ammo_spec = {"mine": [O2.is_ranged_key(k) for k in mine], "theirs": [False] * n} if empty_own_ammo else None

    return {
        "kind": "o3",
        "seed": int(seed),
        "split": split,
        "held": held,
        "map": mp,
        "fac": {1: f1, 2: f2},
        "factions": {1: sc["factions"][f1], 2: sc["factions"][f2]},
        "mine": mine,
        "theirs": theirs,
        "places_mine": places_mine,
        "places_theirs": places_theirs,
        "lords": lords,
        "worn": {"mine": [None] * n, "theirs": [None] * n},
        "empty_ammo": empty_ammo_spec,
        "reserve": [],
        "enemy": "o1",
        "limit": 630,
        "o1": {
            "att": att, "enemy": en_mode,
            "sally_m": None, "comer": "nearest", "t_dec": 30.0,
            "cause": twin is None, "twin": twin, "held": held,
            "pose": [(x, z) for x, z, _ in places_theirs],
            "goals": [(x - 300.0 * fwd[0], z - 300.0 * fwd[1]) for x, z, _ in places_theirs],
        },
        "o3": {
            "kind": "O3_LR" if twin is None else twin,
            "cause": twin is None,
            "twin": twin,
            "snap_facts": snap_facts,
            "snap_order": snap_order,
            "teacher": teacher_ptr,
            "teacher_idx": O3.label_idx_o3(teacher_ptr),
            "teacher_why": teacher_why,
        },
    }


def set_specs(n, seed0, split, held=None):
    """Build n balanced O0-3 scenes: 50% O3_LR causes + 50% paired twins cycling TWIN_KINDS."""
    assert n % 2 == 0, f"n must be even, got {n}"
    n_pairs = n // 2
    assert_seed_range(split, seed0, n_pairs)
    causes, twins = [], []
    for i in range(n_pairs):
        sd = int(seed0) + i
        tk = TWIN_KINDS[i % len(TWIN_KINDS)]
        causes.append(scene(sd, split, held=held, twin=None))
        twins.append(scene(sd, split, held=held, twin=tk))
    return causes + twins


def held_specs(n=96, seed0=780_000_000):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, "H", held=ax)
    return out


def battle_eval_specs(n=16, seed0=775_000_000, empty_ammo=False):
    """Combined-arms battle specs (infantry + shooters + lord) vs passive holding enemy for live O0-3 vs O0-2 eval.
    When `empty_ammo=True`, battles start with live ammo in deploy so the operative FIRST enters LR, then
    own shooter ammo is depleted to test the authentic live `LR -> LS/LM` transition!"""
    assert_seed_range("S", seed0, n)
    out = []
    for i in range(n):
        sp = scene(int(seed0) + i, "S", held=None, twin=None)
        sp["limit"] = 360
        if empty_ammo:
            sp["deplete_after_lr"] = True
        out.append(sp)
    return out
