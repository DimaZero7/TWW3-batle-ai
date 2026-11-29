"""Scene generator for Operative O0-3 ('Ranged Standoff LR Under Own Ranged Superiority').

Strictly disjoint seed ranges (750M..790M):
    train : [750_000_000, 760_000_000)
    V     : [760_000_000, 770_000_000)
    S     : [770_000_000, 780_000_000)
    H     : [780_000_000, 790_000_000)

Scene kinds:
  Cause:
    O3_LR        : att=1, own_ranged_share > enemy_ranged_share + 0.15, gap > 0.85 * own_max_range,
                   enemy holding (e_close < 1.0) -> LR.
  Paired quiet twins:
    O3N_DEF      : att == 0 -> KEEP.
    O3N_COME     : enemy advancing (e_close >= 1.0) -> KEEP.
    O3N_IN_RANGE : already within 0.85 * own_max_range -> KEEP.
    O3N_BAL_LS   : own_rs <= enemy_rs + 0.15 (balanced ranged/melee) at same far gap -> LS (NOT LR!).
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

TWIN_KINDS = ("O3N_DEF", "O3N_COME", "O3N_IN_RANGE", "O3N_BAL_LS")
HELD_AXES = ("unit", "map", "size", "range_m")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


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
    mine = SO2._draw_mixed(rnd, f1, n, n_own_rng, held=held)
    theirs = SO2._draw_mixed(rnd, f2, n, n_en_rng, held=held)
    if held == "range_m":
        # Replace an existing ranged unit with a longer-range shooter (preserves exact ranged share!)
        long_p = ["wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_huntsmen_0"] if f1 == "emp" else ["wh2_dlc12_skv_inf_warplock_jezzails_0"]
        r_idx = next((i for i, k in enumerate(mine) if O2.is_ranged_key(k)), 0)
        mine[r_idx] = rnd.choice(long_p)

    own_rng = O3.own_max_range_keys(mine)
    lr_thresh = O3.LR_RANGE_FRAC * own_rng
    gap = lr_thresh + rnd.uniform(30.0, 150.0)
    att = 1
    sec = float(rnd.choice((30, 45, 60, 75)))
    born = 0.0
    ptr = "deploy"
    e_close_max = 0.0
    en_mode = "hold"

    if twin == "O3N_DEF":
        att = 0
    elif twin == "O3N_COME":
        e_close_max = round(rnd.uniform(1.8, 3.5), 2)
        en_mode = "walkin"
    elif twin == "O3N_IN_RANGE":
        gap = max(50.0, lr_thresh * rnd.uniform(0.55, 0.88))
    elif twin == "O3N_BAL_LS":
        # Balanced ranged share (no own superiority) at far gap > 140m -> teacher picks LS (not LR!)
        actual_own_rng = sum(1 for k in mine if O2.is_ranged_key(k))
        theirs = SO2._draw_mixed(rnd, f2, n, actual_own_rng, held=held)
        gap = max(150.0, lr_thresh + rnd.uniform(30.0, 120.0))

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

    own_rs = O2.ranged_share_keys(mine)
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
        "ls_same": False, "lm_same": False, "lr_same": False,
        "own_ranged_share": round(own_rs, 4),
        "enemy_ranged_share": round(en_rs, 4),
        "own_max_range": round(float(own_rng), 2),
        "order_age": round(sec - born, 3),
        "ptr": ptr,
        "moving": False, "own_v": 0.0,
    }
    teacher_ptr, teacher_why = O3.teach_o3(snap_facts, snap_order)
    if twin is None:
        assert teacher_ptr == "LR", f"O0-3 cause seed {seed} gave {teacher_ptr} ({teacher_why})!"
    elif twin == "O3N_BAL_LS":
        assert teacher_ptr == "LS", f"O0-3 O3N_BAL_LS seed {seed} gave {teacher_ptr} ({teacher_why})!"
    else:
        assert teacher_ptr is None, f"O0-3 twin {twin} seed {seed} fired {teacher_ptr} ({teacher_why})!"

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
