"""Scene generator for Operative O0-2 ('Close-In Assault LM vs Passive Holder / Enemy Ranged Superiority').

Strictly disjoint seed ranges (700M..740M):
    train : [700_000_000, 710_000_000)
    V     : [710_000_000, 720_000_000)
    S     : [720_000_000, 730_000_000)
    H     : [730_000_000, 740_000_000)

Scene kinds (balanced causes & paired quiet twins):
  Causes:
    O2_HOLD     : Passive holder (enemy='hold'), ptr='LS', gap in 45..92 m, order_age >= 20 s -> LM.
    O2_RNG      : Enemy ranged superiority (enemy_ranged_share > own_ranged_share + 0.15),
                  ptr='deploy', gap in 72..134 m -> LM.
    O2_LS       : O0-1 retention cause (att=1, ptr='deploy', gap in 200..360 m, enemy='sally') -> LS.
  Paired quiet twins (all 4 mandatory twins -> KEEP):
    O2N_DEF     : att == 0 (identical geometry/armies/order to cause) -> KEEP.
    O2N_COME    : enemy advancing (e_close_max >= 1.0 m/s, enemy='walkin') -> KEEP.
    O2N_OUR_RNG : we have ranged superiority (own_ranged_share > enemy_ranged_share), gap in 65..96 m, ptr='deploy' -> KEEP.
    O2N_MELEE   : already in melee (melee == True) -> KEEP.
    O2N_DEPLOY  : pure-melee deploy state (ptr='deploy', gap 30..99 m, order_age 30..615 s, e_close_max <= 0) -> KEEP.

Torch-free: runs on host CPU for preflight/balance checks as well as in the training container.
"""
import copy
import math
import random

from net.operative import o2_assault as O2
from net.stage0 import cfg as scfg
from net.stage0 import specs as SP

SEED_RANGES = {
    "train": (700_000_000, 710_000_000),
    "V":     (710_000_000, 720_000_000),
    "S":     (720_000_000, 730_000_000),
    "H":     (730_000_000, 740_000_000),
}

MELEE_TRAIN = {
    "emp": [
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_spearmen_0",
        "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_halberdiers",
    ],
    "skv": [
        "wh2_main_skv_inf_clanrats_0",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_inf_clanrat_spearmen_0",
        "wh2_main_skv_inf_skavenslaves_0",
    ],
}

MELEE_HELD = {
    "emp": ["wh_main_emp_inf_greatswords", "wh_dlc04_emp_inf_flagellants_0"],
    "skv": ["wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_1"],
}

RANGED_TRAIN = {
    "emp": [
        "wh_main_emp_inf_crossbowmen",
        "wh_main_emp_inf_handgunners",
        "wh2_dlc13_emp_inf_archers_0",
    ],
    "skv": [
        "wh2_dlc12_skv_inf_warplock_jezzails_0",
        "wh2_main_skv_inf_skavenslave_slingers_0",
        "wh2_main_skv_inf_night_runners_1",
    ],
}

RANGED_HELD = {
    "emp": ["wh3_dlc25_emp_inf_nuln_ironsides", "wh3_dlc25_emp_inf_hochland_long_rifles"],
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0", "wh2_main_skv_art_plagueclaw_catapult"],
}

CAUSE_KINDS = ("O2_HOLD", "O2_RNG")
TWIN_KINDS = ("O2N_DEF", "O2N_COME", "O2N_OUR_RNG", "O2N_MELEE", "O2N_DEPLOY")
HELD_AXES = ("unit", "map", "size", "gap_m")
TRAIN_MAPS = ("flat", "ksl_plains_01")
HELD_MAP = "ksl_river_01"


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


def _line_places(cx, cz, h_deg, n, row_m=48.0, rank_m=40.0):
    per = 5
    pts = []
    for i in range(n):
        r, c = divmod(i, per)
        k = min(per, n - r * per)
        s = (c - (k - 1) / 2.0) * row_m
        f = -r * rank_m
        x, z = SP.world({"x": cx, "z": cz, "b": h_deg}, s, f)
        pts.append((float(x), float(z), float(h_deg)))
    return pts


def _draw_mixed(rnd, fac, n, n_rng, held=None):
    mp = MELEE_HELD[fac] if held == "unit" else MELEE_TRAIN[fac]
    rp = RANGED_HELD[fac] if held == "unit" else RANGED_TRAIN[fac]
    arr = [rnd.choice(rp) for _ in range(n_rng)] + [rnd.choice(mp) for _ in range(n - n_rng)]
    rnd.shuffle(arr)
    return arr


def scene(seed, split, cause_kind="O2_HOLD", held=None, twin=None):
    """Build one O0-2 scene spec (cause or paired quiet twin) with both battle geometry AND exact snapshot facts
    for fast tick-level training/evaluation and full simulated rollouts."""
    assert cause_kind in CAUSE_KINDS + ("O2_LS",), cause_kind
    assert twin is None or twin in TWIN_KINDS, twin
    assert held is None or held in HELD_AXES, held

    rnd = random.Random(int(seed) * 29 + 13)
    sc = scfg()
    f1 = rnd.choice(("emp", "skv"))
    f2 = rnd.choice(("emp", "skv"))
    mp = HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.35 else "flat")
    n = 7 if held == "size" else rnd.choice((4, 5, 6))
    h = rnd.uniform(0.0, 360.0)
    hb = (h + 180.0) % 360.0
    fwd = (math.sin(math.radians(h)), math.cos(math.radians(h)))

    moving = False
    own_v = 0.0
    if cause_kind == "O2_HOLD":
        n_own_rng = 0 if rnd.random() < 0.7 else 1
        n_en_rng = n_own_rng
        moving = rnd.random() < 0.50
        if held == "gap_m":
            gap = rnd.uniform(52.0, 95.0) if moving else rnd.uniform(45.0, 68.0)
        else:
            gap = rnd.uniform(52.0, 96.0) if moving else rnd.uniform(45.0, 92.0)
        own_v = round(rnd.uniform(1.6, 3.0), 2) if moving else 0.0
        ptr = "LS"
        born = float(rnd.choice((30, 45, 60)))
        age = float(rnd.choice((20, 25, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180)))
        sec = min(240.0, born + age)
        if sec - born < 20.0:
            born = max(30.0, sec - 20.0)
        en_mode = "hold"
    elif cause_kind == "O2_RNG":
        n_own_rng = 0 if rnd.random() < 0.65 else 1
        n_en_rng = min(n - 1, max(n_own_rng + 2, int(math.ceil(n * 0.45))))
        gap = rnd.uniform(120.0, 138.0) if held == "gap_m" else rnd.uniform(72.0, 134.0)
        ptr = "deploy"
        sec = float(rnd.choice((30, 45, 60)))
        born = 0.0
        en_mode = "hold"
    else:  # O2_LS (O0-1 retention)
        n_own_rng = 0
        n_en_rng = 0
        gap = rnd.uniform(210.0, 360.0)
        ptr = "deploy"
        sec = 30.0
        born = 0.0
        en_mode = "sally"

    mine = _draw_mixed(rnd, f1, n, n_own_rng, held=held)
    theirs = _draw_mixed(rnd, f2, n, n_en_rng, held=held)

    mid_x = rnd.uniform(-140.0, 140.0)
    mid_z = rnd.uniform(-140.0, 140.0)
    half_d = 10.0
    c_gap = gap + 2.0 * half_d
    mx, mz_c = mid_x - 0.5 * c_gap * fwd[0], mid_z - 0.5 * c_gap * fwd[1]
    ex, ez_c = mid_x + 0.5 * c_gap * fwd[0], mid_z + 0.5 * c_gap * fwd[1]

    places_mine = _line_places(mx, mz_c, h, n)
    places_theirs = _line_places(ex, ez_c, hb, n)
    lords = {
        1: (mx - 60.0 * fwd[0], mz_c - 60.0 * fwd[1], h),
        2: (ex + 60.0 * fwd[0], ez_c + 60.0 * fwd[1], hb),
    }

    att = 1
    melee = False
    comer = False
    e_close_max = 0.0
    ls_same = (ptr == "LS")
    lm_same = False

    zone_drift = (0.0, 0.0)
    single_comer = False
    if twin == "O2N_DEF":
        att = 0
    elif twin == "O2N_COME":
        e_close_max = round(rnd.uniform(1.5, 5.2), 2)
        single_comer = rnd.random() < 0.45
        if rnd.random() < 0.35:
            sec = float(rnd.choice((300, 360, 420, 480, 540, 600)))
        en_mode = "walkin"
    elif twin == "O2N_OUR_RNG":
        # Own ranged superiority (e.g. 50%+ shooters vs pure melee enemy) -> stay KEEP (never LM!)
        n_own_r = max(2, (n + 1) // 2)
        mine = _draw_mixed(rnd, f1, n, n_own_r, held=held)
        theirs = _draw_mixed(rnd, f2, n, 0, held=held)
        ptr = "deploy"
        born = 0.0
        ls_same = False
        gap = rnd.uniform(65.0, 96.0)
        c_gap = gap + 2.0 * half_d
        mx, mz_c = mid_x - 0.5 * c_gap * fwd[0], mid_z - 0.5 * c_gap * fwd[1]
        ex, ez_c = mid_x + 0.5 * c_gap * fwd[0], mid_z + 0.5 * c_gap * fwd[1]
        places_mine = _line_places(mx, mz_c, h, n)
        places_theirs = _line_places(ex, ez_c, hb, n)
        lords = {
            1: (mx - 60.0 * fwd[0], mz_c - 60.0 * fwd[1], h),
            2: (ex + 60.0 * fwd[0], ez_c + 60.0 * fwd[1], hb),
        }
    elif twin == "O2N_MELEE":
        melee = True
    elif twin == "O2N_DEPLOY":
        # Pure-melee deploy state at close/mid gap (30..99 m), order_age 30..615 s -> KEEP!
        # Covers both stationary/retreating (e_close <= 0) AND late-battle single-unit comer (e_close 1.5..5.2).
        n_dep = n if held == "size" else rnd.choice((2, 3, 4, 5, 6))
        mine = _draw_mixed(rnd, f1, n_dep, 0, held=held)
        theirs = _draw_mixed(rnd, f2, n_dep, 0, held=held)
        ptr = "deploy"
        born = 0.0
        sec = float(rnd.choice((30, 45, 60, 90, 120, 180, 240, 300, 360, 420, 450, 480, 510, 540, 570, 600, 615)))
        ls_same = False
        lm_same = False
        r_ec = rnd.random()
        if r_ec < 0.35:
            e_close_max = 0.0
        elif r_ec < 0.65:
            e_close_max = round(rnd.uniform(-0.8, 0.4), 2)
        else:
            e_close_max = round(rnd.uniform(1.5, 5.2), 2)
            single_comer = rnd.random() < 0.65
        moving = rnd.random() < 0.35
        own_v = round(rnd.uniform(1.0, 2.8), 2) if moving else 0.0
        gap = rnd.uniform(30.0, 99.0)
        c_gap = gap + 2.0 * half_d
        mx, mz_c = mid_x - 0.5 * c_gap * fwd[0], mid_z - 0.5 * c_gap * fwd[1]
        ex, ez_c = mid_x + 0.5 * c_gap * fwd[0], mid_z + 0.5 * c_gap * fwd[1]
        places_mine = _line_places(mx, mz_c, h, n_dep)
        places_theirs = _line_places(ex, ez_c, hb, n_dep)
        lords = {
            1: (mx - 60.0 * fwd[0], mz_c - 60.0 * fwd[1], h),
            2: (ex + 60.0 * fwd[0], ez_c + 60.0 * fwd[1], hb),
        }
        en_mode = "hold"
        if rnd.random() < 0.5:
            drift_r = rnd.uniform(10.0, 80.0)
            drift_a = rnd.uniform(0.0, 2.0 * math.pi)
            zone_drift = (round(drift_r * math.cos(drift_a), 2), round(drift_r * math.sin(drift_a), 2))

    own_rs = O2.ranged_share_keys(mine)
    en_rs = O2.ranged_share_keys(theirs)

    snap_order = {
        "skill": 0, "ptr": ptr,
        "zone": (float(mx), float(mz_c), float(h)),
        "goal": (float(mx), float(mz_c)),
        "born": float(born),
        "zone_drift": zone_drift,
    }
    snap_facts = {
        "att": att, "sec": sec, "melee": melee, "comer": comer,
        "e_close_max": e_close_max, "gap": round(float(gap), 3),
        "ls_same": ls_same, "lm_same": lm_same,
        "own_ranged_share": round(own_rs, 4),
        "enemy_ranged_share": round(en_rs, 4),
        "order_age": round(sec - born, 3),
        "ptr": ptr,
        "moving": bool(moving and not melee),
        "own_v": float(own_v if (moving and not melee) else 0.0),
        "single_comer": bool(single_comer),
    }
    teacher_ptr, teacher_why = O2.teach_o2(snap_facts, snap_order)
    if twin is not None:
        assert teacher_ptr is None, f"O0-2 twin {twin} seed {seed} fired {teacher_ptr} ({teacher_why})!"
    elif cause_kind in CAUSE_KINDS:
        assert teacher_ptr == "LM", f"O0-2 cause {cause_kind} seed {seed} gave {teacher_ptr} ({teacher_why})!"
    else:
        assert teacher_ptr == "LS", f"O0-2 LS cause seed {seed} gave {teacher_ptr} ({teacher_why})!"

    return {
        "kind": "o2",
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
        "worn": {"mine": [None] * len(mine), "theirs": [None] * len(theirs)},
        "reserve": [],
        "enemy": "o1",
        "limit": 630,
        "o1": {
            "att": att, "enemy": en_mode,
            "sally_m": 80.0 if en_mode == "sally" else None,
            "comer": "nearest", "t_dec": 30.0,
            "cause": twin is None, "twin": twin, "held": held,
            "pose": [(x, z) for x, z, _ in places_theirs],
            "goals": [(x - 300.0 * fwd[0], z - 300.0 * fwd[1]) for x, z, _ in places_theirs],
        },
        "o2": {
            "kind": cause_kind if twin is None else twin,
            "cause_kind": cause_kind,
            "cause": twin is None,
            "twin": twin,
            "snap_facts": snap_facts,
            "snap_order": snap_order,
            "teacher": teacher_ptr,
            "teacher_idx": O2.label_idx_o2(teacher_ptr),
            "teacher_why": teacher_why,
        },
    }


def set_specs(n, seed0, split, held=None, include_ls=True):
    """Build n balanced O0-2 scenes: 50% causes (O2_HOLD, O2_RNG[, O2_LS]) + 50% paired quiet twins
    cycling all 4 twins (O2N_DEF, O2N_COME, O2N_OUR_RNG, O2N_MELEE)."""
    assert n % 2 == 0, f"n must be even, got {n}"
    n_pairs = n // 2
    assert_seed_range(split, seed0, n_pairs)
    ckinds = ("O2_HOLD", "O2_RNG", "O2_LS") if include_ls else CAUSE_KINDS
    causes, twins = [], []
    for i in range(n_pairs):
        sd = int(seed0) + i
        ck = ckinds[i % len(ckinds)]
        tk = TWIN_KINDS[i % len(TWIN_KINDS)]
        causes.append(scene(sd, split, cause_kind=ck, held=held, twin=None))
        twins.append(scene(sd, split, cause_kind=ck, held=held, twin=tk))
    return causes + twins


def held_specs(n=96, seed0=730_000_000):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, "H", held=ax, include_ls=False)
    return out
