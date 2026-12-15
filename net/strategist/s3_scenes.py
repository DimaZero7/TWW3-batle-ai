"""Scene & synthetic forest-cover map generator for Strategist S0-3
('Forest Cover & Ambush for Small Melee vs Ranged/Large').

Strictly disjoint seed ranges (600M..640M):
    train : [600_000_000, 610_000_000)
    V     : [610_000_000, 620_000_000)
    S     : [620_000_000, 630_000_000)
    H     : [630_000_000, 640_000_000)

Paired twin scenes (50% cause / 50% twins cycling 4 quiet twins):
    SFM_COVER     : Cause - small melee army (has_non_ign_ranged == 0) vs enemy with ranged/large;
                    KEEP is open (forest < 0.20), legal forest-cover site (forest >= 0.70) exists in 1..3.
    SFM_NO_THREAT : Twin 1 - IDENTICAL map, zone, own army; enemy replaced by pure small melee -> KEEP.
    SFM_HAS_RNG   : Twin 2 - IDENTICAL map, zone, enemy; 1-2 own slots replaced by non-ign_trees shooters -> KEEP.
    SFM_ALREADY   : Twin 3 - IDENTICAL own & enemy armies; zone shifted onto forest so KEEP is in forest -> KEEP.
    SFM_NO_FOREST : Twin 4 - IDENTICAL own & enemy armies; flat open map (no forest) -> KEEP.

Held-out axes H:
    unit        : unseen small melee & unseen enemy ranged/large (ironsides, long_rifles, ratling, demigryphs, brood_horror)
    captured    : real captured maps (ksl_plains_01, ksl_river_01) with open KEEP + legal forest cover site
    forest_geom : varied forest shapes/positions (far flank, dual patches, rear ambush woods)
"""
import hashlib
import json
import math
import random
from functools import lru_cache

import numpy as np

from net import ROOT
from net.strategist import crest as CR
from net.strategist import s1_scenes as S1
from net.strategist import s3_cover as S3C

KIND = "s3"
LIMIT_S = 600
STEP_M = 2.0
SIZE = 513
X0 = -512.0

SEED_RANGES = {
    "train": (600_000_000, 610_000_000),
    "V":     (610_000_000, 620_000_000),
    "S":     (620_000_000, 630_000_000),
    "H":     (630_000_000, 640_000_000),
}

POOLS = {
    "train":  (601_000_000, 24),
    "V":      (611_000_000, 10),
    "S":      (621_000_000, 12),
    "H_unit": (631_000_000, 10),
    "H_geom": (632_000_000, 12),
}

SMALL_MELEE_TRAIN = {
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

SMALL_MELEE_HELD = {
    "emp": [
        "wh_main_emp_inf_greatswords",
        "wh_dlc04_emp_inf_flagellants_0",
    ],
    "skv": [
        "wh2_main_skv_inf_stormvermin_0",
        "wh2_main_skv_inf_stormvermin_1",
        "wh2_main_skv_inf_plague_monk_censer_bearer",
    ],
}

THREATS_TRAIN = {
    "emp": [
        "wh_main_emp_inf_crossbowmen",
        "wh_main_emp_inf_handgunners",
        "wh2_dlc13_emp_inf_archers_0",
        "wh_main_emp_cav_empire_knights",
        "wh_main_emp_cav_reiksguard",
        "wh_main_emp_art_mortar",
    ],
    "skv": [
        "wh2_dlc12_skv_inf_warplock_jezzails_0",
        "wh2_main_skv_inf_skavenslave_slingers_0",
        "wh2_main_skv_mon_rat_ogres",
        "wh2_main_skv_art_plagueclaw_catapult",
    ],
}

THREATS_HELD = {
    "emp": [
        "wh3_dlc25_emp_inf_nuln_ironsides",
        "wh3_dlc25_emp_inf_hochland_long_rifles",
        "wh_main_emp_cav_demigryph_knights_0",
        "wh3_dlc25_emp_cav_knights_of_the_black_rose",
    ],
    "skv": [
        "wh2_dlc12_skv_inf_ratling_gun_0",
        "wh2_dlc16_skv_mon_brood_horror_0",
        "wh3_dlc29_skv_mon_stormfiend_grinderfists",
    ],
}

OWN_SHOOTERS_TWIN = {
    "emp": ["wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_handgunners", "wh2_dlc13_emp_inf_archers_0"],
    "skv": ["wh2_dlc12_skv_inf_warplock_jezzails_0", "wh2_main_skv_inf_skavenslave_slingers_0"],
}

TWIN_KINDS = ("SFM_NO_THREAT", "SFM_HAS_RNG", "SFM_ALREADY", "SFM_NO_FOREST", "SFM_ATT")
HELD_AXES = ("unit", "captured", "forest_geom")
CAPTURED_MAPS = ("ksl_plains_01", "ksl_river_01")


def assert_seed_range(split, seed0, count):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


# ------------------------------------------------------------------ synthetic offset-forest maps

def map_entry(pool, k):
    s0, n = POOLS[pool]
    assert 0 <= k < n, (pool, k)
    rnd = random.Random(s0 + k * 101 + 19)
    phi = rnd.uniform(0.0, 360.0)
    a = math.radians(phi)
    back = 180.0
    cx = -back * math.sin(a) + rnd.uniform(-30.0, 30.0)
    cz = -back * math.cos(a) + rnd.uniform(-30.0, 30.0)
    side = rnd.choice((-1.0, 1.0))

    # Forest patches placed OFFSET from KEEP (forward/rear/flank inside the 416x176 zone) so ALL KEEP slots +
    # 15m firing corridors stay 100% clear of forest (rfs_keep == 0 on SFM_HAS_RNG!) while a full line fits cleanly in woods.
    patches = []
    f_side = rnd.choice((-1.0, 1.0))
    if pool == "H_geom":
        mode = ("far_flank", "dual_woods", "rear_ambush")[k % 3]
        if mode == "far_flank":
            patches.append({
                "s0": side * rnd.uniform(95.0, 125.0),
                "f0": f_side * rnd.uniform(50.0, 62.0),
                "rs": rnd.uniform(85.0, 105.0),
                "rf": rnd.uniform(28.0, 34.0),
            })
        elif mode == "dual_woods":
            for fg in (-1.0, 1.0):
                patches.append({
                    "s0": side * fg * rnd.uniform(45.0, 85.0),
                    "f0": fg * rnd.uniform(52.0, 62.0),
                    "rs": rnd.uniform(95.0, 118.0),
                    "rf": rnd.uniform(28.0, 34.0),
                })
        else:
            patches.append({
                "s0": side * rnd.uniform(20.0, 70.0),
                "f0": -rnd.uniform(50.0, 60.0),
                "rs": rnd.uniform(100.0, 125.0),
                "rf": rnd.uniform(28.0, 35.0),
            })
    else:
        mode = "dual" if rnd.random() < 0.30 else "single"
        if mode == "dual":
            for fg in (-1.0, 1.0):
                patches.append({
                    "s0": side * fg * rnd.uniform(35.0, 80.0),
                    "f0": fg * rnd.uniform(52.0, 62.0),
                    "rs": rnd.uniform(98.0, 122.0),
                    "rf": rnd.uniform(28.0, 34.0),
                })
        else:
            patches.append({
                "s0": side * rnd.uniform(25.0, 85.0),
                "f0": f_side * rnd.uniform(52.0, 62.0),
                "rs": rnd.uniform(102.0, 128.0),
                "rf": rnd.uniform(28.0, 34.0),
            })

    return {
        "pool": pool, "k": int(k), "mode": mode, "phi": phi, "cx": cx, "cz": cz,
        "patches": patches, "tree_density": rnd.uniform(0.044, 0.056),
    }


def map_name(pool, k):
    return f"s3cov:{pool}:{int(k)}"


def parse_map_name(nm):
    _, pool, k = nm.split(":")
    return pool, int(k)


def _recipe_sha(nm):
    pool, k = parse_map_name(nm)
    r = {"entry": map_entry(pool, k), "STEP_M": STEP_M, "SIZE": SIZE, "X0": X0, "v": 2}
    return hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:10]


def _write_map(nm):
    pool, k = parse_map_name(nm)
    e = map_entry(pool, k)
    d = ROOT / "build" / "s3_cover" / f"{nm.replace(':', '_')}__{_recipe_sha(nm)}"
    if (d / "meta.json").exists() and (d / "trees.npz").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    xs = X0 + STEP_M * np.arange(SIZE)
    X, Z = np.meshgrid(xs, xs)
    a = math.radians(e["phi"])
    fx, fz = math.sin(a), math.cos(a)
    sx, sz = math.cos(a), -math.sin(a)
    dx, dz = X - e["cx"], Z - e["cz"]
    s_loc = dx * sx + dz * sz
    f_loc = dx * fx + dz * fz
    in_forest = np.zeros_like(X, dtype=bool)
    for pt in e["patches"]:
        ns = np.abs(s_loc - pt["s0"]) / max(pt["rs"], 12.0)
        nf = np.abs(f_loc - pt["f0"]) / max(pt["rf"], 12.0)
        in_forest |= (ns ** 4 + nf ** 4) <= 1.0
    # Guarantee KEEP centre corridor [-22, +22] x [-25, +25] stays open on single-patch maps when patch edges brush it
    # (for SFM_ALREADY twin we shift zone centre onto pt["s0"], pt["f0"] where forest is 100%)
    keep_clear = (np.abs(s_loc) <= 22.0) & (np.abs(f_loc) <= 25.0)
    in_forest &= ~keep_clear

    h = np.full((SIZE, SIZE), 200.0, dtype=np.float32)
    g = np.where(in_forest, 1, 0).astype(np.uint8)
    blk = np.zeros((SIZE, SIZE), dtype=np.uint8)
    rng = np.random.default_rng(int(hashlib.sha256(f"{pool}:{k}:s3trees_v1".encode()).hexdigest()[:8], 16))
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
        "note": "S0-3 synthetic offset forest-cover patch with real tree trunks",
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
    for nm in dict.fromkeys(n for n in names if isinstance(n, str) and n.startswith("s3cov:")):
        if nm not in DU._MAPS:
            DU._MAPS[nm] = terrain.load_npz(folder(nm) / "heights.npz")
    return DU._MAPS


@lru_cache(maxsize=4)
def _captured_forest_anchors(mp):
    """Interior non-blocked forest cells (|x|,|z| <= 340 m) on a captured map."""
    G = CR.ground(mp)
    fmask = np.isin(G["g"], G["forest"]) & (G["blk"] == 0)
    fz, fx = np.nonzero(fmask)
    x = G["x0"] + fx * G["step"]
    z = G["z0"] + fz * G["step"]
    keep = (np.abs(x) <= 340.0) & (np.abs(z) <= 340.0)
    return x[keep][::6].astype(np.float64), z[keep][::6].astype(np.float64)


def _draw_armies(rnd, held=None, n_override=None):
    f1 = rnd.choice(("emp", "skv"))
    f2 = rnd.choice(("emp", "skv"))
    n = int(n_override) if n_override is not None else rnd.choice((3, 4))
    m_pool = SMALL_MELEE_HELD[f1] if held == "unit" else SMALL_MELEE_TRAIN[f1]
    t_pool = THREATS_HELD[f2] if held == "unit" else THREATS_TRAIN[f2]
    mine = [rnd.choice(m_pool) for _ in range(n)]

    n_en = 3 if held == "captured" else rnd.randint(max(3, n), min(6, n + 2))
    n_thr = rnd.randint(1, min(3, n_en - 1))
    thr_list = [rnd.choice(t_pool) for _ in range(n_thr)]
    en_mel = [rnd.choice(SMALL_MELEE_TRAIN[f2]) for _ in range(n_en - n_thr)]
    theirs = thr_list + en_mel
    rnd.shuffle(theirs)
    return f1, f2, mine, theirs


def _make_synth_zone(rnd, pool, mine, theirs, dz):
    from net.stage0 import specs as SP
    n_pool = POOLS[pool][1]
    n = len(mine)
    front, depth, apart = 416.0, 176.0, 368.0
    for _ in range(400):
        k_map = rnd.randrange(n_pool)
        e = map_entry(pool, k_map)
        mp = map_name(pool, k_map)
        G = ground(mp)
        b = (e["phi"] + rnd.uniform(-10.0, 10.0)) % 360.0
        a = math.radians(b)
        s_jit = rnd.uniform(-10.0, 10.0)
        f_jit = rnd.uniform(-8.0, 8.0)
        cx = e["cx"] + s_jit * math.cos(a) + f_jit * math.sin(a)
        cz = e["cz"] - s_jit * math.sin(a) + f_jit * math.cos(a)
        mz, ez = S1.zone_pair(cx, cz, b, front, depth, apart)
        if not (S1._corners_in(mz) and S1._corners_in(ez)):
            continue
        fd = S3C._found_s3_cached(mp, S3C._zkey(mz), n, None, False)
        if not fd["centre"]["layout"]:
            continue
        if float(fd["centre"]["forest"]) >= S3C.KEEP_OPEN_MAX_FOREST:
            continue
        if bool(S3C.slot_forest_many(G, [fd["centre"]["x"]], [fd["centre"]["z"]], [fd["centre"]["b"]], n).any()):
            continue
        if not CR.layout_ok(G, SP.rows(ez, len(theirs), dz)):
            continue
        if CR.teach(fd, attack=False) != 0:
            continue
        k_t = S3C.teach_s3(fd, {"map": mp, "mine": mine, "theirs": theirs, "att": 0}, G=G)
        if k_t > 0:
            return mp, mz, ez, fd, k_t
    return None


def _make_captured_zone(rnd, mp, mine, theirs, dz):
    from net.stage0 import specs as SP
    G = CR.ground(mp)
    ax, az = _captured_forest_anchors(mp)
    if len(ax) == 0:
        return None
    zone_opts = ((260.0, 140.0, 260.0),) if mp == "ksl_river_01" else ((320.0, 150.0, 300.0), (416.0, 176.0, 368.0))
    n = len(mine)
    for _ in range(1200):
        idx = rnd.randrange(len(ax))
        b = 15.0 * rnd.randrange(24)
        a = math.radians(b)
        ds = rnd.choice((-1.0, 1.0)) * rnd.uniform(60.0, 110.0)
        df = rnd.uniform(-40.0, 40.0)
        cx = float(ax[idx]) - (ds * math.cos(a) + df * math.sin(a))
        cz = float(az[idx]) - (-ds * math.sin(a) + df * math.cos(a))
        front, depth, apart = rnd.choice(zone_opts)
        mz, ez = S1.zone_pair(cx, cz, b, front, depth, apart)
        if not (S1._corners_in(mz) and S1._corners_in(ez)):
            continue
        if not (S1._zone_ok(G, mz) and S1._zone_ok(G, ez)):
            continue
        pts_m = CR.places({"x": mz["x"], "z": mz["z"], "b": mz["b"]}, n)
        if not CR.layout_ok(G, pts_m):
            continue
        if not CR.layout_ok(G, SP.rows(ez, len(theirs), dz)):
            continue
        if bool(S3C.slot_forest_many(G, [mz["x"]], [mz["z"]], [mz["b"]], n).any()):
            continue
        fd = S3C._found_s3_cached(mp, S3C._zkey(mz), n, None, False)
        if not fd["centre"]["layout"]:
            continue
        if float(fd["centre"]["forest"]) >= S3C.KEEP_OPEN_MAX_FOREST:
            continue
        if CR.teach(fd, attack=False) != 0:
            continue
        k_t = S3C.teach_s3(fd, {"map": mp, "mine": mine, "theirs": theirs, "att": 0}, G=G)
        if k_t > 0:
            # Ensure SFM_ALREADY shifted zone has no S0-1 crest trigger either
            ct = fd["cands"][k_t - 1]
            mz_sh = {**mz, "x": float(ct["x"]), "z": float(ct["z"]), "b": float(ct["b"])}
            fd_sh = S3C._found_s3_cached(mp, S3C._zkey(mz_sh), n, None, False)
            if CR.teach(fd_sh, attack=False) != 0:
                continue
            return mz, ez, fd, k_t
    return None


def scene(seed, split, held=None, twin=None):
    """Build one S0-3 cause scene (SFM_COVER) or its paired quiet twin."""
    from net.stage0 import cfg as scfg
    from net.stage0 import specs as SP
    assert held is None or held in HELD_AXES, held
    assert twin is None or twin in TWIN_KINDS, twin
    rnd = random.Random(int(seed) * 17 + 11)
    n_ov = 2 if held == "captured" else None
    f1, f2, mine, theirs = _draw_armies(rnd, held=held, n_override=n_ov)
    enemy = rnd.choice(("human", "nearest"))
    dz = rnd.uniform(-40.0, 40.0)
    att = 0

    if held == "captured":
        mp_choice = "ksl_river_01" if (int(seed) % 5 in (1, 3)) else "ksl_plains_01"
        got = _make_captured_zone(rnd, mp_choice, mine, theirs, dz)
        if got is None:
            mp_choice = "ksl_plains_01" if mp_choice == "ksl_river_01" else "ksl_river_01"
            got = _make_captured_zone(rnd, mp_choice, mine, theirs, dz)
        assert got is not None, f"seed {seed}: no captured cover zone on {mp_choice}"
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
        assert got is not None, f"seed {seed}: no synth cover scene in pool {pool}"
        mp, mz, ez, fd, k_t = got
        pool_used = pool

    chosen_tok = fd["cands"][k_t - 1]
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
        "mine_zone": dict(mz),
        "enemy_zone": dict(ez),
        "enemy": enemy,
        "dz": dz,
        "places_theirs": SP.rows(ez, len(theirs), dz),
        "reserve": [],
        "limit": LIMIT_S,
        "s3": {
            "kind": "SFM_COVER" if twin is None else twin,
            "cause": twin is None,
            "pool": pool_used,
            "keep_forest": round(float(fd["centre"]["forest"]), 4),
            "chosen_forest": round(float(chosen_tok["forest"]), 4),
            "teacher_cause": int(k_t),
        },
    }

    if twin == "SFM_NO_THREAT":
        rnd_t = random.Random(int(seed) * 37 + 101)
        sp["theirs"] = [rnd_t.choice(SMALL_MELEE_TRAIN[f2]) for _ in range(len(theirs))]
        assert S3C.label_s3(sp) == 0, f"seed {seed}: SFM_NO_THREAT fired!"
    elif twin == "SFM_HAS_RNG":
        rnd_t = random.Random(int(seed) * 37 + 202)
        new_mine = list(mine)
        n_sh = min(2, max(1, len(new_mine) // 2))
        sh_slots = rnd_t.sample(range(len(new_mine)), n_sh)
        for i in sh_slots:
            new_mine[i] = rnd_t.choice(OWN_SHOOTERS_TWIN[f1])
        sp["mine"] = new_mine
        assert S3C.label_s3(sp) == 0, f"seed {seed}: SFM_HAS_RNG fired!"
    elif twin == "SFM_ALREADY":
        # Shift zone centre onto the chosen forest-cover candidate so KEEP is ALREADY in forest (>= 0.70)!
        mz2 = dict(mz)
        mz2["x"] = float(chosen_tok["x"])
        mz2["z"] = float(chosen_tok["z"])
        mz2["b"] = float(chosen_tok["b"])
        sp["mine_zone"] = mz2
        assert S3C.label_s3(sp) == 0, f"seed {seed}: SFM_ALREADY fired!"
    elif twin == "SFM_NO_FOREST":
        sp["map"] = "flat"
        assert S3C.label_s3(sp) == 0, f"seed {seed}: SFM_NO_FOREST fired!"
    elif twin == "SFM_ATT":
        sp["att"] = 1
        assert S3C.label_s3(sp) == 0, f"seed {seed}: SFM_ATT fired!"

    return sp


def set_specs(n, seed0, split, held=None):
    """Build n balanced S0-3 scenes: n//2 cause (SFM_COVER) + n//2 paired twins cycling all 4 quiet twins."""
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


def held_specs(n=96, seed0=630_000_000):
    per = n // len(HELD_AXES)
    assert per * len(HELD_AXES) == n and per % 2 == 0, f"n={n} must be divisible by {2 * len(HELD_AXES)}"
    out = []
    for j, ax in enumerate(HELD_AXES):
        s0 = int(seed0) + j * 100_000
        out += set_specs(per, s0, "H", held=ax)
    return out


def battle_eval_specs(n=64, seed0=625_000_000, include_att1=True):
    """Build battle eval specs: 75% att==0 (defender cover) + 25% att==1 (attacker must NOT retreat into forest)."""
    assert_seed_range("S", seed0, n)
    out = []
    for i in range(n):
        sp = scene(int(seed0) + i, "S", held=None, twin=None)
        sp["att"] = 1 if (include_att1 and (i % 4 == 3)) else 0
        sp["enemy"] = "human" if i % 2 == 0 else "nearest"
        out.append(sp)
    return out
