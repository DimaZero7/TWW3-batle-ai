"""Scene generator for Operative O0-4 ('Outranged Counter-Advance Under Unanswered Long-Range Fire').

Strictly disjoint seed ranges (860M..900M):
    train : [860_000_000, 870_000_000)
    V     : [870_000_000, 880_000_000)
    S     : [880_000_000, 890_000_000)
    H     : [890_000_000, 900_000_000)

Strictly disjoint long-range enemy pools:
    train / V / S : Jezzails (275m), WLC (430m), Hochland Long Rifles (260m), Great Cannon (450m)
    held unit / range_m : Plagueclaw Catapult (400m), Mortar (380m), Helblaster (290m), Helstorm (480m)

Causes (5 balanced types):
    O4_DEF_LR     : att=0, own mixed (own_rs>=0.35, 120..160m) vs long-range (260..480m) at gap 195..340m -> LR
    O4_DEF_LM     : att=0, pure melee (own_rs=0) vs long-range at gap 114..128m -> LM
    O4_DEF_LS     : att=0, pure melee (own_rs=0) vs long-range at gap 170..310m -> LS
    O4_ATT_LR     : att=1, own mixed (own_rs>=0.35, 120..160m, balanced en_rs) vs long-range at gap 200..340m -> LR
    O4_LR_ART_LM  : att=0/1, ptr='LR', order_age>=25s, gap 95..126m (<= own_rng), enemy artillery >=280m -> LM

Quiet twins (7 balanced types -> MUST output KEEP):
    O4N_DEF_NO_ART       : att=0, enemy only short-range (<=160m) or melee at gap 200..320m -> KEEP
    O4N_DEF_EMPTY_AMMO   : att=0, enemy long-range units have ammo==0 -> KEEP
    O4N_DEF_OUT_OF_RANGE : att=0, enemy snipers (260..290m) at gap > en_rng + 90m -> KEEP
    O4N_COME             : att=0/1, enemy closing (e_close_max >= 1.8 m/s) -> KEEP
    O4N_IN_OWN_RNG       : att=0, ptr='deploy', already inside own_rng (gap <= own_rng - 18m) -> KEEP
    O4N_MATCHED_RNG      : att=0, both sides have matching long-range weapons (en_rng < own_rng + 40m) -> KEEP
    O4N_LR_HOLD          : ptr='LR', lr_same=True (mid-march gap 165..235m age 15/30s; arrived early age 15s<20s;
                           or arrived vs snipers <280m age 30s) -> KEEP (never abort active LR march!)
"""
import math
import random

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import o4_outranged as O4
from net.operative import scenes_o2 as SO2
from net.stage0 import cfg as scfg

SEED_RANGES = {
    "train": (860_000_000, 870_000_000),
    "V":     (870_000_000, 880_000_000),
    "S":     (880_000_000, 890_000_000),
    "H":     (890_000_000, 900_000_000),
}

# Short/mid-range own shooter pools (<= 160 m)
SHORT_RNG_TRAIN = {
    "emp": [
        "wh2_dlc13_emp_inf_archers_0",              # 120 m
        "wh_main_emp_inf_handgunners",              # 145 m
        "wh_main_emp_inf_crossbowmen",              # 160 m
    ],
    "skv": [
        "wh2_main_skv_inf_skavenslave_slingers_0",  # 120 m
        "wh2_main_skv_inf_gutter_runner_slingers_0",# 145 m
    ],
}

SHORT_RNG_HELD_UNIT = {
    "emp": [
        "wh3_dlc25_emp_inf_nuln_ironsides",         # 145 m
        "wh2_dlc13_emp_inf_huntsmen_0",             # 160 m
    ],
    "skv": [
        "wh2_dlc12_skv_inf_ratling_gun_0",          # 145 m
    ],
}

# Long-range enemy pools (>= 260 m), strictly disjoint between train/V/S and held (unit / range_m)!
LONG_RNG_TRAIN = {
    "emp": [
        "wh3_dlc25_emp_inf_hochland_long_rifles",   # 260 m
        "wh_main_emp_art_great_cannon",             # 450 m
    ],
    "skv": [
        "wh2_dlc12_skv_inf_warplock_jezzails_0",    # 275 m
        "wh2_main_skv_art_warp_lightning_cannon",   # 430 m
    ],
}

LONG_RNG_ART_TRAIN = {
    "emp": ["wh_main_emp_art_great_cannon"],            # 450 m
    "skv": ["wh2_main_skv_art_warp_lightning_cannon"],  # 430 m
}

LONG_RNG_SNIPER_TRAIN = {
    "emp": ["wh3_dlc25_emp_inf_hochland_long_rifles"],  # 260 m
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0"],   # 275 m
}

# Disjoint long-range pool for held == 'unit' or held == 'range_m' (290m, 380m, 400m, 480m)
LONG_RNG_HELD = {
    "emp": [
        "wh_main_emp_art_helblaster_volley_gun",    # 290 m
        "wh_main_emp_art_mortar",                   # 380 m
        "wh_main_emp_art_helstorm_rocket_battery",  # 480 m
    ],
    "skv": [
        "wh2_main_skv_art_plagueclaw_catapult",     # 400 m
    ],
}

LONG_RNG_SNIPER_HELD = {
    "emp": ["wh_main_emp_art_helblaster_volley_gun"],   # 290 m (fits cleanly inside map at gap = 380..420m)
    "skv": ["wh2_main_skv_art_plagueclaw_catapult"],    # 400 m (fits cleanly at gap = 490..510m -> wait, keep <=460m)
}

CAUSE_KINDS = ("O4_DEF_LR", "O4_DEF_LM", "O4_DEF_LS", "O4_ATT_LR", "O4_LR_ART_LM")
TWIN_KINDS = (
    "O4N_DEF_NO_ART",
    "O4N_DEF_EMPTY_AMMO",
    "O4N_DEF_OUT_OF_RANGE",
    "O4N_COME",
    "O4N_IN_OWN_RNG",
    "O4N_MATCHED_RNG",
    "O4N_LR_HOLD",
)
HELD_AXES = ("map", "size", "unit", "range_m")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


def _melee_pool(fac, held):
    return SO2.MELEE_HELD[fac] if held == "unit" else SO2.MELEE_TRAIN[fac]


def _short_rng_pool(fac, held):
    return SHORT_RNG_HELD_UNIT[fac] if held == "unit" else SHORT_RNG_TRAIN[fac]


def _long_rng_pool(fac, held, art_only=False, sniper_only=False):
    if held in ("unit", "range_m"):
        if sniper_only:
            # Helblaster 290m for emp, Plagueclaw 400m for skv -> cap gap inside map bounds
            return LONG_RNG_SNIPER_HELD[fac]
        return LONG_RNG_HELD[fac]
    if art_only:
        return LONG_RNG_ART_TRAIN[fac]
    if sniper_only:
        return LONG_RNG_SNIPER_TRAIN[fac]
    return LONG_RNG_TRAIN[fac]


def _build_army(rnd, fac, n, n_short=0, n_long=0, held=None, art_only=False, sniper_only=False, fixed_long=None):
    mp = _melee_pool(fac, held)
    sp = _short_rng_pool(fac, held)
    lp = [fixed_long] if fixed_long is not None else _long_rng_pool(fac, held, art_only=art_only, sniper_only=sniper_only)
    n_melee = max(0, n - n_short - n_long)
    arr = (
        [rnd.choice(lp) for _ in range(n_long)]
        + [rnd.choice(sp) for _ in range(n_short)]
        + [rnd.choice(mp) for _ in range(n_melee)]
    )
    rnd.shuffle(arr)
    return arr


def scene(seed, split, kind="O4_DEF_LR", held=None):
    assert kind in CAUSE_KINDS + TWIN_KINDS, kind
    assert held is None or held in HELD_AXES, held

    rnd = random.Random(int(seed) * 37 + 19)
    sc = scfg()
    f1 = rnd.choice(("emp", "skv"))
    f2 = rnd.choice(("emp", "skv"))
    mp = SO2.HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.35 else "flat")
    n = 7 if held == "size" else rnd.choice((4, 5, 6))
    h = rnd.uniform(0.0, 360.0)
    hb = (h + 180.0) % 360.0
    fwd = (math.sin(math.radians(h)), math.cos(math.radians(h)))

    att = 0
    sec = float(rnd.choice((30, 45, 60, 75, 90, 120)))
    ptr = "deploy"
    born = 0.0
    ls_same = False
    lm_same = False
    lr_same = False
    e_close_max = 0.0
    en_mode = "hold"
    empty_enemy_ammo = False
    moving = False
    own_v = 0.0

    n_mix_own = max(2, int(math.ceil(n * 0.40)))    # guarantees own_rs >= 0.35 (for n=4..7: 2/4=0.5, 2/5=0.4, 3/6=0.5, 3/7=0.43)
    n_en_lr = rnd.choice((1, 2))

    if kind == "O4_DEF_LR":
        att = 0
        mine = _build_army(rnd, f1, n, n_short=n_mix_own, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        own_rng = O3.own_eff_range_keys(mine)
        en_rng = O4.enemy_max_range_keys(theirs)
        gap_lo = max(195.0, own_rng + 30.0)
        gap_hi = min(340.0, en_rng + 25.0)
        gap = rnd.uniform(gap_lo, max(gap_lo + 10.0, gap_hi))
        if rnd.random() < 0.25:
            ptr = "LR"
            born = max(15.0, sec - float(rnd.choice((20, 35, 50))))
            lr_same = False
    elif kind == "O4_DEF_LM":
        att = 0
        mine = _build_army(rnd, f1, n, n_short=0, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        gap = rnd.uniform(115.0, 127.0)
    elif kind == "O4_DEF_LS":
        att = 0
        mine = _build_army(rnd, f1, n, n_short=0, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        en_rng = O4.enemy_max_range_keys(theirs)
        gap = rnd.uniform(170.0, min(310.0, en_rng + 25.0))
    elif kind == "O4_ATT_LR":
        att = 1
        mine = _build_army(rnd, f1, n, n_short=n_mix_own, n_long=0, held=held)
        # Keep enemy ranged share >= own so O0-4 (not O0-3) is the active cause!
        n_en_short = max(0, n_mix_own - n_en_lr)
        theirs = _build_army(rnd, f2, n, n_short=n_en_short, n_long=n_en_lr, held=held)
        own_rng = O3.own_eff_range_keys(mine)
        en_rng = O4.enemy_max_range_keys(theirs)
        gap_lo = max(200.0, own_rng + 30.0)
        gap_hi = min(340.0, en_rng + 25.0)
        gap = rnd.uniform(gap_lo, max(gap_lo + 10.0, gap_hi))
    elif kind == "O4_LR_ART_LM":
        att = rnd.choice((0, 1))
        mine = _build_army(rnd, f1, n, n_short=n_mix_own, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held, art_only=True)
        own_rng = O3.own_eff_range_keys(mine)
        ptr = "LR"
        sec = float(rnd.choice((60, 75, 90, 105, 120, 150)))
        born = sec - float(rnd.choice((25, 30, 45, 60)))
        lr_same = True
        gap_hi = min(own_rng - 18.0, 126.0)
        gap_lo = max(80.0, min(102.0, gap_hi - 18.0))
        gap = rnd.uniform(gap_lo, gap_hi)
    elif kind == "O4N_DEF_NO_ART":
        att = 0
        n_own_s = rnd.choice((0, n_mix_own))
        n_en_s = rnd.choice((0, 1, 2))
        mine = _build_army(rnd, f1, n, n_short=n_own_s, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=n_en_s, n_long=0, held=held)
        gap = rnd.uniform(200.0, 320.0)
    elif kind == "O4N_DEF_EMPTY_AMMO":
        att = 0
        n_own_s = rnd.choice((0, n_mix_own))
        mine = _build_army(rnd, f1, n, n_short=n_own_s, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        empty_enemy_ammo = True
        gap = rnd.uniform(195.0, 310.0)
    elif kind == "O4N_DEF_OUT_OF_RANGE":
        att = 0
        # Use sniper/mid-long pool so en_rng + 95..140m stays comfortably inside map bounds!
        if held in ("unit", "range_m"):
            f2 = "emp"      # Helblaster 290m -> gap 380..425m (cleanly inside map!)
        mine = _build_army(rnd, f1, n, n_short=rnd.choice((0, n_mix_own)), n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=0, n_long=n_en_lr, held=held, sniper_only=True)
        en_rng = O4.enemy_max_range_keys(theirs)
        gap = rnd.uniform(en_rng + 90.0, en_rng + 135.0)
    elif kind == "O4N_COME":
        att = rnd.choice((0, 1))
        mine = _build_army(rnd, f1, n, n_short=rnd.choice((0, n_mix_own)), n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        en_rng = O4.enemy_max_range_keys(theirs)
        own_rng = O3.own_eff_range_keys(mine)
        gap = rnd.uniform(max(190.0, own_rng + 25.0), min(320.0, en_rng + 25.0))
        e_close_max = round(rnd.uniform(1.8, 3.5), 2)
        en_mode = "walkin"
    elif kind == "O4N_IN_OWN_RNG":
        att = 0
        mine = _build_army(rnd, f1, n, n_short=n_mix_own, n_long=0, held=held)
        theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
        own_rng = O3.own_eff_range_keys(mine)
        ptr = "deploy"
        born = 0.0
        gap_hi = own_rng - 20.0
        gap_lo = max(65.0, gap_hi - 35.0)
        gap = rnd.uniform(gap_lo, gap_hi)
    elif kind == "O4N_MATCHED_RNG":
        att = 0
        f2 = f1
        lr_key = rnd.choice(_long_rng_pool(f1, held))
        # Both sides field the SAME long-range weapon (no short-range on mine so own_eff_range == en_rng!)
        mine = _build_army(rnd, f1, n, n_short=0, n_long=n_en_lr, held=held, fixed_long=lr_key)
        theirs = _build_army(rnd, f2, n, n_short=0, n_long=n_en_lr, held=held, fixed_long=lr_key)
        gap = rnd.uniform(210.0, 330.0)
    else:  # O4N_LR_HOLD: active LR march / early arrival / sniper-only arrival -> MUST stay KEEP!
        ptr = "LR"
        lr_same = True
        mine = _build_army(rnd, f1, n, n_short=n_mix_own, n_long=0, held=held)
        own_rng = O3.own_eff_range_keys(mine)
        r_sub = rnd.random()
        # Sub-case A (mid-march LR, gap > own_rng, age 15s or 30s) -> KEEP
        # Sub-case B (arrived early on LR, gap <= own_rng, order_age < 20s vs artillery) -> KEEP
        # Sub-case C (arrived on LR vs snipers < 280m, gap <= own_rng, age >= 25s; non-held only to keep held ranges disjoint) -> KEEP
        if r_sub < 0.50:
            att = rnd.choice((0, 1))
            theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held)
            en_rng = O4.enemy_max_range_keys(theirs)
            sec = float(rnd.choice((45, 60, 75, 90)))
            age = float(rnd.choice((15, 30)))
            born = max(15.0, sec - age)
            gap_lo = max(165.0, own_rng + 25.0)
            gap_hi = min(235.0, en_rng + 20.0)
            gap = rnd.uniform(gap_lo, max(gap_lo + 10.0, gap_hi))
            if rnd.random() < 0.60:
                moving = True
                own_v = round(rnd.uniform(1.5, 2.8), 2)
        elif r_sub < 0.75 or held in ("unit", "range_m"):
            att = 0
            theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held, art_only=True)
            sec = float(rnd.choice((45, 60, 75, 90)))
            age = float(rnd.choice((5, 10, 15)))
            born = max(15.0, sec - age)
            gap_hi = min(own_rng - 18.0, 128.0)
            gap_lo = max(85.0, min(105.0, gap_hi - 18.0))
            gap = rnd.uniform(gap_lo, gap_hi)
        else:
            att = 0
            theirs = _build_army(rnd, f2, n, n_short=rnd.choice((0, 1)), n_long=n_en_lr, held=held, sniper_only=True)
            sec = float(rnd.choice((60, 75, 90, 120)))
            age = float(rnd.choice((25, 30, 45)))
            born = max(15.0, sec - age)
            gap_hi = min(own_rng - 18.0, 128.0)
            gap_lo = max(85.0, min(105.0, gap_hi - 18.0))
            gap = rnd.uniform(gap_lo, gap_hi)

    mid_lim = 60.0 if kind == "O4N_DEF_OUT_OF_RANGE" else 110.0
    mid_x = rnd.uniform(-mid_lim, mid_lim)
    mid_z = rnd.uniform(-mid_lim, mid_lim)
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
    en_rs = 0.0 if empty_enemy_ammo else O2.ranged_share_keys(theirs)
    own_rng = O3.own_eff_range_keys(mine)
    en_rng = 0.0 if empty_enemy_ammo else O4.enemy_max_range_keys(theirs)

    snap_order = {
        "skill": 0, "ptr": ptr,
        "zone": (float(mx), float(mz_c), float(h)),
        "goal": (float(mx), float(mz_c)),
        "born": float(born),
    }
    snap_facts = {
        "att": att, "sec": sec, "melee": False, "comer": False,
        "e_close_max": e_close_max, "gap": round(float(gap), 3),
        "ls_same": ls_same, "lm_same": lm_same, "lr_same": lr_same,
        "own_ranged_share": round(own_rs, 4),
        "enemy_ranged_share": round(en_rs, 4),
        "own_max_range": round(float(own_rng), 2),
        "enemy_max_range": round(float(en_rng), 2),
        "order_age": round(sec - born, 3),
        "ptr": ptr,
        "moving": bool(moving), "own_v": float(own_v),
        "empty_enemy_ammo": empty_enemy_ammo,
    }
    teacher_ptr, teacher_why = O4.teach_o4(snap_facts, snap_order)
    want_map = {
        "O4_DEF_LR": "LR",
        "O4_DEF_LM": "LM",
        "O4_DEF_LS": "LS",
        "O4_ATT_LR": "LR",
        "O4_LR_ART_LM": "LM",
    }
    want = want_map.get(kind, None)
    assert teacher_ptr == want, (
        f"O0-4 {kind} seed {seed} (held={held}) gave {teacher_ptr} ({teacher_why}), want {want}! "
        f"gap={gap:.1f}, own_rng={own_rng}, en_rng={en_rng}, own_rs={own_rs:.2f}, en_rs={en_rs:.2f}"
    )

    empty_ammo_spec = {"mine": [False] * n, "theirs": [O2.is_ranged_key(k) for k in theirs]} if empty_enemy_ammo else None

    return {
        "kind": "o4",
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
            "cause": kind in CAUSE_KINDS, "twin": None if kind in CAUSE_KINDS else kind, "held": held,
            "pose": [(x, z) for x, z, _ in places_theirs],
            "goals": [(x - 300.0 * fwd[0], z - 300.0 * fwd[1]) for x, z, _ in places_theirs],
        },
        "o4": {
            "kind": kind,
            "cause": kind in CAUSE_KINDS,
            "twin": None if kind in CAUSE_KINDS else kind,
            "snap_facts": snap_facts,
            "snap_order": snap_order,
            "teacher": teacher_ptr,
            "teacher_idx": O4.label_idx_o4(teacher_ptr),
            "teacher_why": teacher_why,
        },
    }


def set_specs(n, seed0, split, held=None):
    """Build n balanced O0-4 scenes: 50% causes cycling CAUSE_KINDS + 50% quiet twins cycling TWIN_KINDS."""
    assert n % 2 == 0, f"n must be even, got {n}"
    n_pairs = n // 2
    assert_seed_range(split, seed0, n_pairs)
    causes, twins = [], []
    for i in range(n_pairs):
        sd = int(seed0) + i
        ck = CAUSE_KINDS[i % len(CAUSE_KINDS)]
        tk = TWIN_KINDS[i % len(TWIN_KINDS)]
        causes.append(scene(sd, split, kind=ck, held=held))
        twins.append(scene(sd, split, kind=tk, held=held))
    return causes + twins


def held_specs(n=112, seed0=890_000_000):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, "H", held=ax)
    return out


def battle_eval_specs(n=16, seed0=885_000_000):
    """Paired defending (att=0) Empire mixed army vs camping Skaven WLC + Jezzails battles for live O0-4 vs O0-3 eval."""
    assert_seed_range("S", seed0, n)
    sc = scfg()
    out = []
    for i in range(n):
        sd = int(seed0) + i
        rnd = random.Random(sd * 41 + 7)
        h = rnd.uniform(0.0, 360.0)
        hb = (h + 180.0) % 360.0
        fwd = (math.sin(math.radians(h)), math.cos(math.radians(h)))
        mine = [
            "wh_main_emp_inf_halberdiers",
            "wh_main_emp_inf_swordsmen",
            "wh_main_emp_inf_spearmen_1",
            "wh_main_emp_inf_handgunners",
            "wh_main_emp_inf_handgunners",
            "wh_main_emp_inf_crossbowmen",
        ]
        theirs = [
            "wh2_main_skv_inf_clanrats_1",
            "wh2_main_skv_inf_clanrat_spearmen_0",
            "wh2_main_skv_inf_stormvermin_0",
            "wh2_dlc12_skv_inf_warplock_jezzails_0",
            "wh2_dlc12_skv_inf_warplock_jezzails_0",
            "wh2_main_skv_art_warp_lightning_cannon",
        ]
        gap = rnd.uniform(240.0, 300.0)
        c_gap = gap + 20.0
        mx, mz_c = -0.5 * c_gap * fwd[0], -0.5 * c_gap * fwd[1]
        ex, ez_c = 0.5 * c_gap * fwd[0], 0.5 * c_gap * fwd[1]
        places_mine = SO2._line_places(mx, mz_c, h, len(mine))
        places_theirs = SO2._line_places(ex, ez_c, hb, len(theirs))
        lords = {
            1: (mx - 60.0 * fwd[0], mz_c - 60.0 * fwd[1], h),
            2: (ex + 60.0 * fwd[0], ez_c + 60.0 * fwd[1], hb),
        }
        out.append({
            "kind": "o4",
            "seed": sd,
            "split": "S",
            "held": None,
            "map": "flat",
            "fac": {1: "emp", 2: "skv"},
            "factions": {1: sc["factions"]["emp"], 2: sc["factions"]["skv"]},
            "mine": mine,
            "theirs": theirs,
            "places_mine": places_mine,
            "places_theirs": places_theirs,
            "lords": lords,
            "worn": {"mine": [None] * len(mine), "theirs": [None] * len(theirs)},
            "empty_ammo": None,
            "reserve": [],
            "enemy": "o1",
            "limit": 360,
            "o1": {
                "att": 0, "enemy": "hold",
                "sally_m": None, "comer": "nearest", "t_dec": 30.0,
                "cause": True, "twin": None, "held": None,
                "pose": [(x, z) for x, z, _ in places_theirs],
                "goals": [(x - 300.0 * fwd[0], z - 300.0 * fwd[1]) for x, z, _ in places_theirs],
            },
        })
    return out
