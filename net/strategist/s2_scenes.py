"""Scene & synthetic forest-map generator for Strategist S0-2 ('Shooters Avoid Forest unless ignore_trees').

Strictly disjoint seed ranges (500M..540M):
    train : [500_000_000, 510_000_000)
    V     : [510_000_000, 520_000_000)
    S     : [520_000_000, 530_000_000)
    H     : [530_000_000, 540_000_000)

Paired twin scenes (50% cause / 50% twins):
    SF_FOR    : Cause - forest patch covers non-ignore_trees shooters at KEEP, clean open site exists in 1..3.
    SFN_IGN   : Twin 1 - IDENTICAL map & forest at KEEP, shooters replaced by wh2_dlc13_emp_inf_huntsmen_0 (ignore_trees).
    SFN_MELEE : Twin 2 - IDENTICAL map & forest at KEEP, melee-only army -> teacher stays KEEP.
    SFN_CLEAR : Twin 3 - IDENTICAL shooter army, NO forest at KEEP (pinned candidate geometry) -> teacher stays KEEP.

Held-out axes H:
    unit        : unseen shooters (nuln_ironsides, hochland_long_rifles, ratling_gun)
    captured    : real captured map forest zones (ksl_plains_01, ksl_river_01)
    forest_geom : varied forest sizes/positions (asymmetric, wide, forward-only 15 m corridor strips)
"""
import copy
import hashlib
import json
import math
import random
from functools import lru_cache

import numpy as np

from net import ROOT
from net.strategist import crest as CR
from net.strategist import s1_scenes as S1
from net.strategist import s2_forest as S2F

KIND = "s2"
LIMIT_S = 600
STEP_M = 2.0
SIZE = 513
X0 = -512.0

SEED_RANGES = {
    "train": (500_000_000, 510_000_000),
    "V":     (510_000_000, 520_000_000),
    "S":     (520_000_000, 530_000_000),
    "H":     (530_000_000, 540_000_000),
}

# Disjoint synthetic forest map pools per split (whole maps never shared across splits)
POOLS = {
    "train":  (501_000_000, 24),
    "V":      (511_000_000, 10),
    "S":      (521_000_000, 12),
    "H_unit": (531_000_000, 10),
    "H_geom": (532_000_000, 12),
}

SHOOTERS_TRAIN = {
    "emp": [
        "wh_main_emp_inf_crossbowmen",
        "wh_main_emp_inf_handgunners",
        "wh2_dlc13_emp_inf_archers_0",
    ],
    "skv": [
        "wh2_dlc12_skv_inf_warplock_jezzails_0",
        "wh2_main_skv_inf_skavenslave_slingers_0",
    ],
}

SHOOTERS_HELD = {
    "emp": [
        "wh3_dlc25_emp_inf_nuln_ironsides",
        "wh3_dlc25_emp_inf_hochland_long_rifles",
    ],
    "skv": [
        "wh2_dlc12_skv_inf_ratling_gun_0",
    ],
}

HUNTSMEN_KEY = "wh2_dlc13_emp_inf_huntsmen_0"

MELEE_UNITS = {
    "emp": [
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_spearmen_0",
        "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_halberdiers",
        "wh_main_emp_inf_greatswords",
    ],
    "skv": [
        "wh2_main_skv_inf_clanrats_0",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_inf_clanrat_spearmen_0",
        "wh2_main_skv_inf_skavenslaves_0",
        "wh2_main_skv_inf_stormvermin_1",
    ],
}

TWIN_KINDS = ("SFN_IGN", "SFN_MELEE", "SFN_CLEAR")
HELD_AXES = ("unit", "captured", "forest_geom")
CAPTURED_MAPS = ("ksl_plains_01", "ksl_river_01")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


# ------------------------------------------------------------------ synthetic forest maps (with real trees.npz)

def map_entry(pool, k):
    s0, n = POOLS[pool]
    assert 0 <= k < n, (pool, k)
    rnd = random.Random(s0 + k * 97 + 13)
    phi = rnd.uniform(0.0, 360.0)
    a = math.radians(phi)
    # Place zone anchor ~180 m back from map centre along phi so both zones fit inside [-512, 512]
    back = 180.0
    cx = -back * math.sin(a) + rnd.uniform(-35.0, 35.0)
    cz = -back * math.cos(a) + rnd.uniform(-35.0, 35.0)
    if pool == "H_geom":
        mode = ("wide", "asymmetric", "corridor_strip")[k % 3]
        if mode == "wide":
            rx = rnd.uniform(75.0, 105.0)
            rf_back = rnd.uniform(65.0, 95.0)
            rf_fwd = rnd.uniform(70.0, 105.0)
            s_shift = rnd.choice((-1.0, 1.0)) * rnd.uniform(15.0, 40.0)
        elif mode == "asymmetric":
            rx = rnd.uniform(55.0, 85.0)
            rf_back = rnd.uniform(60.0, 90.0)
            rf_fwd = rnd.uniform(65.0, 95.0)
            s_shift = rnd.choice((-1.0, 1.0)) * rnd.uniform(20.0, 45.0)
        else:
            # Forward-only forest strip: starts 5..11 m ahead of KEEP so only 15 m forward firing corridor hits it!
            rx = rnd.uniform(65.0, 95.0)
            rf_back = -rnd.uniform(5.0, 11.0)
            rf_fwd = rnd.uniform(65.0, 95.0)
            s_shift = rnd.uniform(-25.0, 25.0)
    else:
        mode = "standard"
        # Include ~15% forward-corridor patches in train/V/S too so the corridor rule is learned cleanly
        if rnd.random() < 0.15:
            mode = "corridor"
            rx = rnd.uniform(60.0, 90.0)
            rf_back = -rnd.uniform(4.0, 10.0)
            rf_fwd = rnd.uniform(60.0, 90.0)
            s_shift = rnd.uniform(-25.0, 25.0)
        else:
            rx = rnd.uniform(55.0, 88.0)
            rf_back = rnd.uniform(65.0, 95.0)
            rf_fwd = rnd.uniform(65.0, 95.0)
            s_shift = rnd.uniform(-30.0, 30.0)
    return {
        "pool": pool, "k": int(k), "mode": mode, "phi": phi, "cx": cx, "cz": cz,
        "rx": rx, "rf_back": rf_back, "rf_fwd": rf_fwd, "s_shift": s_shift,
        "tree_density": rnd.uniform(0.042, 0.058),
    }


def map_name(pool, k):
    return f"s2for:{pool}:{int(k)}"


def parse_map_name(nm):
    _, pool, k = nm.split(":")
    return pool, int(k)


def _recipe_sha(nm):
    pool, k = parse_map_name(nm)
    r = {"entry": map_entry(pool, k), "STEP_M": STEP_M, "SIZE": SIZE, "X0": X0, "v": 1}
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:10]


def _write_map(nm):
    pool, k = parse_map_name(nm)
    e = map_entry(pool, k)
    d = ROOT / "build" / "s2_forest" / f"{nm.replace(':', '_')}__{_recipe_sha(nm)}"
    if (d / "meta.json").exists() and (d / "trees.npz").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    xs = X0 + STEP_M * np.arange(SIZE)
    X, Z = np.meshgrid(xs, xs)
    a = math.radians(e["phi"])
    fx, fz = math.sin(a), math.cos(a)
    sx, sz = math.cos(a), -math.sin(a)
    dx, dz = X - e["cx"], Z - e["cz"]
    # local coords along zone axes: s right, f forward
    s_loc = dx * sx + dz * sz - e["s_shift"]
    f_loc = dx * fx + dz * fz
    # Smooth rounded-rectangle / superellipse forest patch covering [-rx, +rx] x [-rf_back, +rf_fwd]
    f_mid = 0.5 * (e["rf_fwd"] - e["rf_back"])
    f_half = max(0.5 * (e["rf_fwd"] + e["rf_back"]), 12.0)
    ns = np.abs(s_loc) / max(e["rx"], 12.0)
    nf = np.abs(f_loc - f_mid) / f_half
    # Superellipse exponent 4 gives organic rounded woods that reliably cover shooters across the width
    in_forest = (ns ** 4 + nf ** 4) <= 1.0
    h = np.full((SIZE, SIZE), 200.0, dtype=np.float32)
    g = np.where(in_forest, 1, 0).astype(np.uint8)
    blk = np.zeros((SIZE, SIZE), dtype=np.uint8)
    # Generate realistic tree trunks inside forest cells (matches ksl_plains_01 density ~0.045/m^2, r~0.45, h~14)
    rng = np.random.default_rng(int(hashlib.sha256(f"{pool}:{k}:trees_v1".encode()).hexdigest()[:8], 16))
    fz_i, fx_i = np.nonzero(in_forest)
    area_m2 = float(len(fx_i)) * (STEP_M ** 2)
    n_trees = max(int(round(area_m2 * e["tree_density"])), 1) if len(fx_i) > 0 else 0
    if n_trees > 0:
        pick = rng.integers(0, len(fx_i), size=n_trees)
        tx = (X0 + fx_i[pick] * STEP_M + rng.uniform(0.0, STEP_M, size=n_trees)).astype(np.float32)
        tz = (X0 + fz_i[pick] * STEP_M + rng.uniform(0.0, STEP_M, size=n_trees)).astype(np.float32)
        ty = np.full(n_trees, 200.0, dtype=np.float32)
        tr = rng.uniform(0.32, 0.72, size=n_trees).astype(np.float32)
        th = rng.uniform(10.0, 22.0, size=n_trees).astype(np.float32)
    else:
        tx = tz = ty = tr = th = np.zeros(0, dtype=np.float32)
    np.savez(d / "heights.npz", height=h, clear=np.ones_like(g, dtype=np.uint8),
             ground=g, x0=X0, z0=X0, step=STEP_M)
    np.savez(d / "passable.npz", blocked=blk, x0=X0, z0=X0, step=STEP_M)
    np.savez(d / "trees.npz", x=tx, z=tz, y=ty, r=tr, h=th)
    (d / "meta.json").write_text(json.dumps({
        "name": nm,
        "ground_names": ["grass", "forest"],
        "entry": e,
        "n_trees": int(n_trees),
        "frame": {"min_x": -512, "max_x": 512, "min_z": -512, "max_z": 512},
        "note": "S0-2 synthetic forest patch with real tree trunks (net/strategist/s2_scenes.py)",
    }, indent=1), encoding="utf-8")
    return d


def folder(nm):
    return _write_map(nm)


@lru_cache(maxsize=256)
def ground(nm):
    d = folder(nm)
    H = np.load(d / "heights.npz")
    P = np.load(d / "passable.npz")
    names = json.loads((d / "meta.json").read_text(encoding="utf-8"))["ground_names"]
    code = {n: i for i, n in enumerate(names)}
    return CR.ground_of(
        H["height"], float(H["x0"]), float(H["z0"]), H["ground"], P["blocked"],
        [code[n] for n in ("forest",) if n in code],
        [code[n] for n in ("shallow_water", "deep_water") if n in code],
        float(H["step"]),
    )


def register(names):
    from net.matchup import duel as DU
    from sim import terrain
    for nm in dict.fromkeys(n for n in names if isinstance(n, str) and n.startswith("s2for:")):
        if nm not in DU._MAPS:
            DU._MAPS[nm] = terrain.load_npz(folder(nm) / "heights.npz")
    return DU._MAPS


# ------------------------------------------------------------------ captured map forest zone anchors

@lru_cache(maxsize=4)
def _captured_forest_anchors(mp):
    """Pre-indexed interior non-blocked forest cell coordinates (x, z) on a captured map."""
    G = CR.ground(mp)
    fmask = np.isin(G["g"], G["forest"]) & (G["blk"] == 0)
    fz, fx = np.nonzero(fmask)
    x = G["x0"] + fx * G["step"]
    z = G["z0"] + fz * G["step"]
    keep = (np.abs(x) <= 420.0) & (np.abs(z) <= 420.0)
    x, z = x[keep][::6], z[keep][::6]
    return x.astype(np.float64), z.astype(np.float64)


# ------------------------------------------------------------------ scene & twin generation

def _geom(fd):
    return [[round(float(t["s"]), 4), round(float(t["f"]), 4), round(float(t["turn"]), 4)] for t in fd["cands"]]


def _draw_armies(rnd, held=None, n_override=None):
    """Draw (f1, f2, mine, theirs, sh_indices) with mixed melee + non-ignore_trees shooters."""
    pool = SHOOTERS_HELD if held == "unit" else SHOOTERS_TRAIN
    f1 = rnd.choice(("emp", "skv"))
    f2 = rnd.choice(("emp", "skv"))
    if n_override is not None:
        n = int(n_override)
    else:
        n = rnd.choice((3, 4, 5, 6))
    n_sh = rnd.randint(max(2, n // 2), min(n - 1, 3)) if n >= 3 else 2
    n_mel = n - n_sh
    sh_key = rnd.choice(pool[f1])
    # Sometimes mix 2 shooter types from same faction
    sh_list = [rnd.choice(pool[f1]) if rnd.random() < 0.35 else sh_key for _ in range(n_sh)]
    mel_list = [rnd.choice(MELEE_UNITS[f1]) for _ in range(n_mel)]
    # Place shooters & melee in shuffled slot order (so slot index never leaks)
    items = [(k, True) for k in sh_list] + [(k, False) for k in mel_list]
    rnd.shuffle(items)
    mine = [x[0] for x in items]
    sh_idx = [i for i, x in enumerate(items) if x[1]]
    n_en = rnd.randint(max(3, n - 1), min(7, n + 1))
    theirs = [rnd.choice(MELEE_UNITS[f2]) for _ in range(n_en)]
    return f1, f2, mine, theirs, sh_idx


def _make_captured_zone(rnd, mp, mine, theirs, dz):
    """Find a valid deployment zone on captured map (ksl_plains_01 / ksl_river_01) where KEEP is forested
    (rfs >= 0.40), a clean open site exists (rfs <= 0.05), layout stands, and S0-1 crest.teach == 0
    (pure forest cause so twins cleanly stay KEEP)."""
    from net.stage0 import specs as SP
    G = CR.ground(mp)
    ax, az = _captured_forest_anchors(mp)
    # ksl_river_01 has a central river -> narrower zones fit cleanly on the dry banks
    zone_opts = ((240.0, 120.0, 240.0), (260.0, 140.0, 260.0)) if mp == "ksl_river_01" else (
        (416.0, 176.0, 368.0), (320.0, 150.0, 300.0)
    )
    n = len(mine)
    for _ in range(1200):
        idx = rnd.randrange(len(ax))
        cx = float(ax[idx]) + rnd.uniform(-16.0, 16.0)
        cz = float(az[idx]) + rnd.uniform(-16.0, 16.0)
        b = 15.0 * rnd.randrange(24)
        front, depth, apart = rnd.choice(zone_opts)
        mz, ez = S1.zone_pair(cx, cz, b, front, depth, apart)
        if not (S1._corners_in(mz) and S1._corners_in(ez)):
            continue
        if not (S1._zone_ok(G, mz) and S1._zone_ok(G, ez)):
            continue
        pts_m = CR.places({"x": mz["x"], "z": mz["z"], "b": mz["b"]}, n)
        if not CR.layout_ok(G, pts_m):
            continue
        pts_e = SP.rows(ez, len(theirs), dz)
        if not CR.layout_ok(G, pts_e):
            continue
        # Quick precheck on KEEP forest share before running full find_s2
        rfs_quick = S2F.ranged_forest_share(G, {"x": mz["x"], "z": mz["z"], "b": mz["b"]}, mine)
        if rfs_quick < S2F.KEEP_MIN_RFS:
            continue
        fd = S2F._found_s2_cached(mp, S2F._zkey_s2(mz), n, None)
        if not fd["centre"]["layout"]:
            continue
        # Ensure pure forest cause (S0-1 crest teacher silent & not a borderline hill -> twins cleanly stay KEEP)
        if CR.teach(fd, attack=False) != 0:
            continue
        cen_b = fd["centre"]["band"]
        if any(c["band"] >= 0.06 or (c["band"] - cen_b) >= 0.045 for c in fd["cands"]):
            continue
        k = S2F.teach_s2(fd, {"map": mp, "mine": mine, "att": 0}, G=G)
        if k > 0:
            return mz, ez, fd, k
    return None


def _make_synth_zone(rnd, pool, mine, theirs, dz):
    """Place a zone over a synthetic forest map from `pool` so KEEP is forested and a clean open site exists."""
    from net.stage0 import specs as SP
    n_pool = POOLS[pool][1]
    n = len(mine)
    front, depth, apart = 416.0, 176.0, 368.0
    for _ in range(400):
        k_map = rnd.randrange(n_pool)
        e = map_entry(pool, k_map)
        mp = map_name(pool, k_map)
        G = ground(mp)
        b = (e["phi"] + rnd.uniform(-15.0, 15.0)) % 360.0
        a = math.radians(b)
        s_jit = rnd.uniform(-18.0, 18.0)
        f_jit = rnd.uniform(-8.0, 8.0)
        cx = e["cx"] + s_jit * math.cos(a) + f_jit * math.sin(a)
        cz = e["cz"] - s_jit * math.sin(a) + f_jit * math.cos(a)
        mz, ez = S1.zone_pair(cx, cz, b, front, depth, apart)
        if not (S1._corners_in(mz) and S1._corners_in(ez)):
            continue
        rfs_quick = S2F.ranged_forest_share(G, {"x": mz["x"], "z": mz["z"], "b": mz["b"]}, mine)
        if rfs_quick < S2F.KEEP_MIN_RFS:
            continue
        fd = S2F._found_s2_cached(mp, S2F._zkey_s2(mz), n, None)
        if not fd["centre"]["layout"]:
            continue
        if not CR.layout_ok(G, SP.rows(ez, len(theirs), dz)):
            continue
        if CR.teach(fd, attack=False) != 0:
            continue
        k_t = S2F.teach_s2(fd, {"map": mp, "mine": mine, "att": 0}, G=G)
        if k_t > 0:
            return mp, mz, ez, fd, k_t, k_map
    return None


def scene(seed, split, held=None, twin=None):
    """Build one S0-2 cause scene (SF_FOR) or its paired counterfactual twin (SFN_IGN / SFN_MELEE / SFN_CLEAR)."""
    from net.stage0 import cfg as scfg
    from net.stage0 import specs as SP
    assert held is None or held in HELD_AXES, held
    assert twin is None or twin in TWIN_KINDS, twin
    rnd = random.Random(int(seed) * 13 + 7)
    # Captured river map has narrower zones -> keep n <= 4 for captured axis
    n_ov = rnd.choice((3, 4)) if held == "captured" else None
    f1, f2, mine, theirs, sh_idx = _draw_armies(rnd, held=held, n_override=n_ov)
    enemy = rnd.choice(("human", "nearest"))
    dz = rnd.uniform(-45.0, 45.0)
    att = 1 if rnd.random() < 0.25 else 0

    if held == "captured":
        # Balance ksl_plains_01 (60%) and ksl_river_01 (40%)
        mp_choice = "ksl_river_01" if (int(seed) % 5 in (1, 3)) else "ksl_plains_01"
        got = _make_captured_zone(rnd, mp_choice, mine, theirs, dz)
        if got is None:
            # Fallback to the other captured map in the same stream
            mp_choice = "ksl_plains_01" if mp_choice == "ksl_river_01" else "ksl_river_01"
            got = _make_captured_zone(rnd, mp_choice, mine, theirs, dz)
        assert got is not None, f"seed {seed}: no captured forest zone on {mp_choice}"
        mz, ez, fd, k_t = got
        mp = mp_choice
        pool_used = None
    else:
        if held == "unit":
            pool = "H_unit"
        elif held == "forest_geom":
            pool = "H_geom"
        else:
            pool = split if split in POOLS else "train"
        got = _make_synth_zone(rnd, pool, mine, theirs, dz)
        assert got is not None, f"seed {seed}: no synth forest scene in pool {pool}"
        mp, mz, ez, fd, k_t, _ = got
        pool_used = pool

    G = S2F.ground_of_name(mp)
    rfs_keep, rfs_cands, _ = S2F.candidate_rfs(G, fd, mine)
    sp = {
        "kind": KIND,
        "seed": int(seed),
        "split": split,
        "held": held,
        "twin": twin,
        "map": mp,
        "att": att,
        "fac": {1: f1, 2: f2},
        "factions": {1: scfg()["factions"][f1], 2: scfg()["factions"][f2]},
        "mine": list(mine),
        "theirs": list(theirs),
        "mine_zone": mz,
        "enemy_zone": ez,
        "enemy": enemy,
        "dz": dz,
        "places_theirs": SP.rows(ez, len(theirs), dz),
        "reserve": [],
        "limit": LIMIT_S,
        "s2": {
            "kind": "SF_FOR" if twin is None else twin,
            "cause": twin is None,
            "pool": pool_used,
            "sh_idx": sh_idx,
            "rfs_keep": round(rfs_keep, 4),
            "rfs_chosen": round(rfs_cands[k_t - 1], 4),
            "teacher_cause": int(k_t),
        },
    }

    if twin == "SFN_IGN":
        # IDENTICAL map, forest, zone, enemy, size, shooter slots -> shooters become Huntsmen (ignore_trees=True)
        rnd_t = random.Random(int(seed) * 31 + 101)
        new_mine = list(mine)
        for i in range(len(new_mine)):
            if i in sh_idx:
                new_mine[i] = HUNTSMEN_KEY
            elif f1 != "emp":
                new_mine[i] = rnd_t.choice(MELEE_UNITS["emp"])
        sp["mine"] = new_mine
        sp["fac"][1] = "emp"
        sp["factions"][1] = scfg()["factions"]["emp"]
        assert S2F.label_s2(sp) == 0, f"seed {seed}: SFN_IGN twin fired!"
    elif twin == "SFN_MELEE":
        # IDENTICAL map, forest, zone, enemy, faction, size -> shooters replaced by melee infantry
        rnd_t = random.Random(int(seed) * 31 + 202)
        new_mine = list(mine)
        for i in sh_idx:
            new_mine[i] = rnd_t.choice(MELEE_UNITS[f1])
        sp["mine"] = new_mine
        assert S2F.label_s2(sp) == 0, f"seed {seed}: SFN_MELEE twin fired!"
    elif twin == "SFN_CLEAR":
        # IDENTICAL shooter + melee army, zone, enemy -> NO forest at KEEP (pinned candidate geometry)
        sp["map"] = "flat"
        sp["s2"]["geom"] = _geom(fd)
        assert S2F.label_s2(sp) == 0, f"seed {seed}: SFN_CLEAR twin fired!"

    return sp


def set_specs(n, seed0, split, held=None):
    """Build n balanced S0-2 scenes: n//2 cause (SF_FOR) + n//2 paired twins cycling SFN_IGN / SFN_MELEE / SFN_CLEAR."""
    assert n % 2 == 0, f"n must be even for 50/50 cause/twin split, got {n}"
    n_pairs = n // 2
    assert_seed_range(split, seed0, n_pairs)
    causes = []
    twins = []
    for i in range(n_pairs):
        sd = int(seed0) + i
        tk = TWIN_KINDS[i % len(TWIN_KINDS)]
        causes.append(scene(sd, split, held=held, twin=None))
        twins.append(scene(sd, split, held=held, twin=tk))
    return causes + twins


def held_specs(n=96, seed0=530_000_000):
    """Build held-out set H across all 3 held axes (unit, captured, forest_geom), n//3 scenes per axis."""
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0, f"n={n} must be divisible by {2 * len(HELD_AXES)}"
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, "H", held=ax)
    return out


def battle_eval_specs(n=64, seed0=525_000_000):
    """Build n paired forest-zone cause battles (SF_FOR, att=0, defending against advancing enemy) in S seed range
    for real simulated battle validation (StratNet2 vs KEEP with weights/tactic/s3a/final.pt 3-group mode)."""
    assert_seed_range("S", seed0, n)
    out = []
    for i in range(n):
        sp = scene(int(seed0) + i, "S", held=None, twin=None)
        sp["att"] = 0
        sp["enemy"] = "human" if i % 2 == 0 else "nearest"
        out.append(sp)
    return out
