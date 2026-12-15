"""Strategist S0-3 'Forest Cover & Ambush for Small Melee vs Ranged/Large':
candidate finder (find_s3), explicit per-candidate forest-cover features, stateless teacher (teach_s3),
tick-0 observer (observe_s3), and StratNet3 (cand [4, 31] -> [4, 33], exact zero-diff init from S0-2).

Pure-numpy finder / teacher / passport helpers are importable without torch so CPU preflight and
teacher-conflict checks run on torch-free hosts as well as inside the PyTorch container.
"""
import math
from functools import lru_cache

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

from net.cards import passport as PP
from net.strategist import crest as CR

KIND_S3 = "strategist_s3_v1"

# Candidate feature layout: S0-1 (29) + S0-2 (2) + S0-3 (2) = 33
CAND_COLS_S1 = (
    "keep", "crest", "valid", "band", "band_p25", "share05", "band_slot_min", "dband",
    "rise60", "rise100", "back20", "s", "f", "turn", "blocked", "forest", "water",
    *(f"prof{i}" for i in range(12)),
)
EXTRA_COLS_S2 = ("ranged_forest_share", "has_non_ign_ranged")
EXTRA_COLS_S3 = ("melee_forest_share", "enemy_ranged_or_large")
CAND_COLS_S2 = CAND_COLS_S1 + EXTRA_COLS_S2
CAND_COLS_S3 = CAND_COLS_S2 + EXTRA_COLS_S3
FEATS_S1 = len(CAND_COLS_S1)
FEATS_S2 = len(CAND_COLS_S2)
FEATS_S3 = len(CAND_COLS_S3)
assert FEATS_S1 == 29 and FEATS_S2 == 31 and FEATS_S3 == 33

F_RES_NAMES = ("keep", "crest", "valid", "band", "s", "f", "turn", "ranged_forest_share", "has_non_ign_ranged")
F_RES_IDX = tuple(CAND_COLS_S2.index(c) for c in F_RES_NAMES)

C_RES_NAMES = (
    "keep", "crest", "valid", "band", "forest", "s", "f", "turn",
    "has_non_ign_ranged", "melee_forest_share", "enemy_ranged_or_large",
)
C_RES_IDX = tuple(CAND_COLS_S3.index(c) for c in C_RES_NAMES)

# Forward firing corridor & shooter footprint offsets (matches s2_forest.py bit-for-bit)
SHOOTER_S_OFF = (-12.0, 0.0, 12.0)
SHOOTER_F_OFF = (-4.0, 0.0, 5.0, 10.0, 15.0)
SHOOTER_CENTER_F_IDX = (1, 2, 3, 4)
SHOOTER_BOX_THRESH = 0.25

# Teacher thresholds (S0-2 preserved + S0-3 cover)
CREST_MAX_RFS = 0.10
KEEP_MIN_RFS = 0.40
OPEN_MAX_RFS = 0.05

COVER_MIN_FOREST = 0.70
COVER_MAX_BLOCKED = 0.05
COVER_MAX_WATER = 0.05
KEEP_OPEN_MAX_FOREST = 0.20

OPEN_MIN_FROM_CENTRE = 32.0
OPEN_SEP_PRIMARY = 64.0
OPEN_SEP_FALLBACK = 36.0
TOP = 3


# ------------------------------------------------------------------ torch-free passport & unit helpers

@lru_cache(maxsize=512)
def _passport(key):
    return PP.load().get(key) or {}


@lru_cache(maxsize=512)
def is_ign_trees(key):
    """True iff unit has 'ignore_trees' attribute in units.json."""
    return "ignore_trees" in (_passport(key).get("attributes") or ())


@lru_cache(maxsize=512)
def is_missile_inf(key):
    """True iff unit caste == 'missile_infantry' (passport p39 > 0.5)."""
    return _passport(key).get("caste") == "missile_infantry"


@lru_cache(maxsize=512)
def is_ranged_unit(key):
    """True iff unit has a missile weapon or ranged caste (missile_infantry / missile_cavalry / warmachine)."""
    p = _passport(key)
    return bool(p.get("missile")) or p.get("caste") in ("missile_infantry", "missile_cavalry", "warmachine")


@lru_cache(maxsize=512)
def is_large_unit(key):
    """True iff unit size class is above 'small' (matches sim/params.py:249 size != 'small')."""
    return _passport(key).get("size", "small") != "small"


@lru_cache(maxsize=512)
def is_small_melee(key):
    """True iff unit is small non-ranged melee (takes no forest penalty, gains tree cover & forest vs large)."""
    return (not is_ranged_unit(key)) and (not is_large_unit(key))


def non_ign_ranged_mask(unit_keys, P=None):
    """[bool] per unit in unit_keys: p39 (missile_infantry) & ~ign_trees."""
    if P is not None:
        units = P.units
        out = []
        for k in unit_keys:
            ign = "ignore_trees" in ((units.get(k) or {}).get("attributes") or ())
            out.append(is_missile_inf(k) and not ign)
        return out
    return [is_missile_inf(k) and not is_ign_trees(k) for k in unit_keys]


def has_non_ign_ranged(unit_keys, P=None):
    """1.0 if own army has any (p39 & ~ign_trees) unit, else 0.0."""
    return 1.0 if any(non_ign_ranged_mask(unit_keys, P)) else 0.0


def enemy_ranged_or_large(enemy_keys):
    """1.0 if enemy army has any ranged unit (missile weapon / warmachine) or any large unit (size != 'small')."""
    return 1.0 if any(is_ranged_unit(k) or is_large_unit(k) for k in enemy_keys) else 0.0


def small_melee_share(unit_keys):
    """Fraction of own army that is small melee (0.0..1.0)."""
    if not unit_keys:
        return 0.0
    return float(sum(1 for k in unit_keys if is_small_melee(k))) / float(len(unit_keys))


def melee_forest_share(token, unit_keys):
    """Fraction of own small melee covered by forest on `token` (line forest share * small_melee_share)."""
    if token is None:
        return 0.0
    return float(token["forest"]) * small_melee_share(unit_keys)


# ------------------------------------------------------------------ forest corridor measurement (matches s2_forest.py)

def _slot_offsets_local(n):
    row_m, per, rank_m = CR._rows()
    out = []
    for i in range(int(n)):
        r, c = divmod(i, per)
        k = min(per, int(n) - r * per)
        out.append(((c - (k - 1) / 2.0) * row_m, -r * rank_m))
    return np.asarray(out, dtype=np.float64)


def _sample_offsets():
    pts = []
    center_idx = []
    for s in SHOOTER_S_OFF:
        for fi, f in enumerate(SHOOTER_F_OFF):
            if s == 0.0 and fi in SHOOTER_CENTER_F_IDX:
                center_idx.append(len(pts))
            pts.append((s, f))
    return np.asarray(pts, dtype=np.float64), np.asarray(center_idx, dtype=np.int64)


_SAMPLE_OFF, _CENTER_IDX = _sample_offsets()


def slot_forest_many(G, xs, zs, bs, n):
    """[L, n] bool: True iff slot i or its 15 m forward firing corridor hits forest ground."""
    xs = np.asarray(xs, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    L = len(xs)
    n = int(n)
    if L == 0 or n == 0 or G["g"] is None or not G["forest"]:
        return np.zeros((L, n), dtype=bool)
    slots = _slot_offsets_local(n)
    so = slots[:, None, 0] + _SAMPLE_OFF[None, :, 0]
    fo = slots[:, None, 1] + _SAMPLE_OFF[None, :, 1]
    r = np.radians(np.asarray(bs, dtype=np.float64))
    ca, sa = np.cos(r)[:, None, None], np.sin(r)[:, None, None]
    X = xs[:, None, None] + so[None, :, :] * ca + fo[None, :, :] * sa
    Z = zs[:, None, None] - so[None, :, :] * sa + fo[None, :, :] * ca
    g = CR._node(G, "g", X, Z)
    on_f = np.isin(g, G["forest"])
    center_hit = on_f[:, :, _CENTER_IDX].any(axis=2)
    box_hit = on_f.mean(axis=2) >= SHOOTER_BOX_THRESH
    return center_hit | box_hit


def ranged_forest_share(G, token, unit_keys, P=None):
    if token is None:
        return 0.0
    mask = non_ign_ranged_mask(unit_keys, P)
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return 0.0
    sf = slot_forest_many(G, [token["x"]], [token["z"]], [token["b"]], len(unit_keys))[0]
    return float(sf[idx].mean())


def candidate_rfs(G, fd, unit_keys, P=None):
    has_nir = has_non_ign_ranged(unit_keys, P)
    if has_nir < 0.5:
        return 0.0, [0.0 for _ in fd["cands"]], 0.0
    rfs_keep = ranged_forest_share(G, fd["centre"], unit_keys, P)
    rfs_cands = [ranged_forest_share(G, t, unit_keys, P) for t in fd["cands"]]
    return rfs_keep, rfs_cands, 1.0


def _is_legal_forest_cover(t, steep_max):
    return (
        bool(t.get("layout", False))
        and float(t["forest"]) >= COVER_MIN_FOREST
        and float(t["blocked"]) <= COVER_MAX_BLOCKED
        and float(t["water"]) <= COVER_MAX_WATER
        and float(t["steep"]) <= steep_max
    )


def _cand_feats_s1(t, cen, is_keep):
    """Exact copy of s1_net.cand_feats (torch-free)."""
    k = 1.0 if is_keep else 0.0
    return [
        k, 1.0 - k, float(t["valid"]), t["band"], t["band_p25"], t["share05"], t["band_slot_min"],
        t["band"] - cen["band"], t["rise60"] / 10.0, t["rise100"] / 10.0, t["back20"] / 10.0,
        t["s"] / 208.0, t["f"] / 88.0, t["turn"] / 20.0, t["blocked"], t["forest"], t["water"],
    ] + [v / 10.0 for v in t["profile"]]


# ------------------------------------------------------------------ candidate finder find_s3

def _find_s2_core(G, zone, n, geom=None):
    """Exact numpy equivalent of s2_forest.find_s2 (returns (fd2, every))."""
    if geom is not None:
        return CR.at(G, zone, n, geom), None
    c = CR.cfg()
    W = CR.front_m(n)
    top = int(c["top"])
    every = CR.lines(G, zone, n)
    ok = [t for t in every if t["legal"] and t["band"] >= float(c["site_band"])]
    sites = []
    for comp in CR.components([t["cell"] for t in ok]):
        best = max((ok[k] for k in comp), key=lambda t: (t["band"], -abs(t["turn"]), -abs(t["s"]), -abs(t["f"])))
        sites.append({**best, "lines": len(comp)})
    sites.sort(key=lambda t: -t["band"])
    crest_cands = sorted(sites[:top], key=lambda t: t["s"])
    centre = CR._token(G, zone, 0.0, 0.0, 0.0, W, n)
    legal = [t for t in every if t["legal"]]
    foot = min(legal, key=lambda t: (t["band"], abs(t["turn"]), abs(t["s"]), abs(t["f"]))) if legal else None

    cands = list(crest_cands)
    if legal:
        xs = np.array([t["x"] for t in legal], dtype=np.float64)
        zs = np.array([t["z"] for t in legal], dtype=np.float64)
        bs = np.array([t["b"] for t in legal], dtype=np.float64)
        sf_legal = slot_forest_many(G, xs, zs, bs, n).mean(axis=1)
        sf_centre = float(slot_forest_many(G, [centre["x"]], [centre["z"]], [centre["b"]], n).mean())
        if cands:
            cxs = np.array([t["x"] for t in cands], dtype=np.float64)
            czs = np.array([t["z"] for t in cands], dtype=np.float64)
            cbs = np.array([t["b"] for t in cands], dtype=np.float64)
            sf_cands = slot_forest_many(G, cxs, czs, cbs, n).mean(axis=1).tolist()
        else:
            sf_cands = []

        need_open = (sf_centre > OPEN_MAX_RFS) or (len(cands) == 0)
        if need_open:
            site_band = float(c["site_band"])
            open_idx = [
                i for i, t in enumerate(legal)
                if sf_legal[i] <= OPEN_MAX_RFS
                and t["band"] < site_band
                and math.hypot(t["s"], t["f"]) >= OPEN_MIN_FROM_CENTRE
            ]
            if not open_idx:
                open_idx = [
                    i for i, t in enumerate(legal)
                    if sf_legal[i] <= OPEN_MAX_RFS and math.hypot(t["s"], t["f"]) >= 16.0
                ]
            open_idx.sort(key=lambda i: (
                round(float(sf_legal[i]), 3),
                -round(float(legal[i]["band"]), 4),
                -round(float(legal[i]["h0"]), 2),
                math.hypot(float(legal[i]["s"]), float(legal[i]["f"])),
                abs(float(legal[i]["turn"])),
                float(legal[i]["s"]),
            ))

            def _pick_open(existing, need, sep):
                chosen = []
                all_cur = list(existing)
                for i in open_idx:
                    if len(chosen) >= need:
                        break
                    t = legal[i]
                    if any(math.hypot(t["s"] - e["s"], t["f"] - e["f"]) < sep for e in all_cur):
                        continue
                    chosen.append(t)
                    all_cur.append(t)
                return chosen

            if len(cands) >= top and open_idx and all(v > OPEN_MAX_RFS for v in sf_cands):
                worst_j = min(range(len(cands)), key=lambda j: (cands[j]["band"], -sf_cands[j]))
                keep_c = [cands[j] for j in range(len(cands)) if j != worst_j]
                add = _pick_open(keep_c, 1, OPEN_SEP_PRIMARY) or _pick_open(keep_c, 1, OPEN_SEP_FALLBACK)
                if not add and open_idx:
                    add = [legal[open_idx[0]]]
                if add:
                    cands[worst_j] = add[0]

            need = top - len(cands)
            if need > 0 and open_idx:
                add = _pick_open(cands, need, OPEN_SEP_PRIMARY)
                if len(add) < need:
                    add += _pick_open(cands + add, need - len(add), OPEN_SEP_FALLBACK)
                cands.extend(add[:need])

    fd2 = {
        "centre": centre,
        "cands": cands[:top],
        "sites": sites,
        "lines": len(every),
        "legal": len(legal),
        "foot": foot,
        "crest_n": len(crest_cands),
    }
    return fd2, every


def find_s3(G, zone, n, geom=None, has_nir=0.0):
    """Extend find_s2: allow up to 1-2 legal forest-cover candidates (forest >= 0.70, blocked <= 0.05, water <= 0.05)
    ONLY when has_non_ign_ranged == 0 AND KEEP is open (centre['forest'] < 0.20).
    Preserves ALL S0-1 and S0-2 candidates bit-for-bit!
    """
    c = CR.cfg()
    top = int(c["top"])
    steep_max = float(c["legal"]["steep"])

    fd2, every = _find_s2_core(G, zone, n, geom=geom)
    if geom is not None:
        if float(has_nir) < 0.5:
            out_cands = []
            for t in fd2["cands"]:
                if _is_legal_forest_cover(t, steep_max):
                    t2 = dict(t)
                    t2["valid"] = True
                    t2["legal"] = True
                    t2["forest_cover"] = True
                    out_cands.append(t2)
                else:
                    out_cands.append(t)
            return {**fd2, "cands": out_cands}
        return fd2

    # S0-2 preservation: whenever we have non-ignore_trees shooters, NEVER emit forest-cover candidates
    if float(has_nir) >= 0.5:
        return fd2

    # S0-1 & S0-2 twin preservation: only search for forest cover when map has forest AND KEEP is open (< 0.20)
    if G["g"] is None or not G["forest"] or float(fd2["centre"]["forest"]) >= KEEP_OPEN_MAX_FOREST:
        return fd2

    crest_n = int(fd2.get("crest_n", 0))
    crest_cands = list(fd2["cands"][:crest_n])
    open_cands = list(fd2["cands"][crest_n:])

    if len(crest_cands) >= top or not every:
        return fd2

    cov_idx = [
        i for i, t in enumerate(every)
        if _is_legal_forest_cover(t, steep_max) and math.hypot(t["s"], t["f"]) >= OPEN_MIN_FROM_CENTRE
    ]
    if not cov_idx:
        cov_idx = [
            i for i, t in enumerate(every)
            if _is_legal_forest_cover(t, steep_max) and math.hypot(t["s"], t["f"]) >= 16.0
        ]
    if not cov_idx:
        return fd2

    cov_idx.sort(key=lambda i: (
        -round(float(every[i]["forest"]), 3),
        -round(float(every[i]["band"]), 4),
        -round(float(every[i]["h0"]), 2),
        math.hypot(float(every[i]["s"]), float(every[i]["f"])),
        abs(float(every[i]["turn"])),
        float(every[i]["s"]),
    ))

    max_cov = min(2, top - len(crest_cands))

    def _pick_cov(existing, need, sep):
        chosen = []
        all_cur = list(existing)
        for i in cov_idx:
            if len(chosen) >= need:
                break
            t = every[i]
            if any(math.hypot(t["s"] - e["s"], t["f"] - e["f"]) < sep for e in all_cur):
                continue
            t2 = dict(t)
            t2["valid"] = True
            t2["legal"] = True
            t2["forest_cover"] = True
            chosen.append(t2)
            all_cur.append(t2)
        return chosen

    cov_chosen = _pick_cov(crest_cands, max_cov, OPEN_SEP_PRIMARY)
    if len(cov_chosen) < max_cov:
        cov_chosen += _pick_cov(crest_cands + cov_chosen, max_cov - len(cov_chosen), OPEN_SEP_FALLBACK)

    cands = crest_cands + cov_chosen
    # Fill remaining slot(s) up to top=3 with spaced open-field candidates from find_s2
    rem = top - len(cands)
    if rem > 0 and open_cands:
        for t in open_cands:
            if len(cands) >= top:
                break
            if any(math.hypot(t["s"] - e["s"], t["f"] - e["f"]) < OPEN_SEP_FALLBACK for e in cands):
                continue
            cands.append(t)

    return {
        **fd2,
        "cands": cands[:top],
        "cover_n": len(cov_chosen),
    }


# ------------------------------------------------------------------ map resolution (S0-1 + S0-2 + S0-3 maps)

def ground_of_name(mp):
    """Resolve crest.py ground dict for flat, captured, S0-1 synth:*, S0-2 s2for:*, or S0-3 s3cov:* maps."""
    if isinstance(mp, str) and mp.startswith("s3cov:"):
        from net.strategist import s3_scenes as S3S
        return S3S.ground(mp)
    if isinstance(mp, str) and mp.startswith("s2for:"):
        from net.strategist import s2_scenes as S2S
        return S2S.ground(mp)
    from net.strategist import s1_ground as SG
    return SG.ground(mp)


def register_maps(names):
    """Register synth:*, s2for:*, and s3cov:* maps in net/matchup/duel._MAPS."""
    from net.strategist import s1_ground as SG
    s1_names = [n for n in names if isinstance(n, str) and n.startswith("synth:")]
    s2_names = [n for n in names if isinstance(n, str) and n.startswith("s2for:")]
    s3_names = [n for n in names if isinstance(n, str) and n.startswith("s3cov:")]
    if s1_names:
        SG.register(s1_names)
    if s2_names:
        from net.strategist import s2_scenes as S2S
        S2S.register(s2_names)
    if s3_names:
        from net.strategist import s3_scenes as S3S
        S3S.register(s3_names)


def _zkey(z):
    return tuple(round(float(z[k]), 4) for k in ("x", "z", "b", "front", "depth"))


@lru_cache(maxsize=8192)
def _found_s3_cached(mp, zkey, n, geom, has_nir_flag):
    z = dict(zip(("x", "z", "b", "front", "depth"), zkey))
    G = ground_of_name(mp)
    return find_s3(G, z, n, geom=geom, has_nir=1.0 if has_nir_flag else 0.0)


def found_s3(spec, P=None):
    """Candidate finder output for any S0-1, S0-2, or S0-3 spec (LRU-cached)."""
    g = (spec.get("s3") or {}).get("geom")
    if g is None:
        g = (spec.get("s2") or {}).get("geom")
    if g is None:
        g = (spec.get("s1") or {}).get("geom")
    geom = None if g is None else tuple(map(tuple, g))
    hn = has_non_ign_ranged(spec["mine"], P) > 0.5
    return _found_s3_cached(spec["map"], _zkey(spec["mine_zone"]), len(spec["mine"]), geom, hn)


# ------------------------------------------------------------------ stateless teacher teach_s3

def teach_s3(fd, spec, P=None, G=None):
    """Stateless S0-3 teacher (zero conflict on S0-1 and S0-2):
      1. S0-1 crest: att == 0, crest.teach(fd) > 0, rfs_cand <= 0.10, enemy pure small melee -> pick crest.
         (Also preserves crest if enemy has ranged/large only when no legal S0-3 forest cover exists.)
      2. S0-2 shooters avoid forest: has_non_ign_ranged > 0.5 & rfs_keep >= 0.40 & legal open cand (rfs <= 0.05) -> best open.
      3. S0-3 small melee forest cover (defender only, att == 0): att == 0 & has_non_ign_ranged < 0.5
         & enemy_ranged_or_large > 0.5 & own small melee exists & KEEP open (forest < 0.20)
         & legal forest site (forest >= 0.70, blocked <= 0.05, water <= 0.05) -> best forest site.
      4. Else 0 (KEEP).
    """
    G = G if G is not None else ground_of_name(spec["map"])
    rfs_keep, rfs_cands, has_nir = candidate_rfs(G, fd, spec["mine"], P)
    e_rl = enemy_ranged_or_large(spec.get("theirs") or ())
    sm_sh = small_melee_share(spec["mine"])
    att = int(spec.get("att", 0))

    # Rule 1: S0-1 crest (pure small-melee enemy -> always preserve S0-1 bit-for-bit)
    k_crest = CR.teach(fd, attack=bool(att))
    if k_crest > 0 and rfs_cands[k_crest - 1] <= CREST_MAX_RFS and e_rl < 0.5:
        return int(k_crest)

    # Rule 2: S0-2 non-ignore_trees shooters avoid forest at KEEP
    if has_nir > 0.5 and rfs_keep >= KEEP_MIN_RFS:
        open_c = [
            j for j, t in enumerate(fd["cands"])
            if bool(t["valid"]) and rfs_cands[j] <= OPEN_MAX_RFS
        ]
        if open_c:
            best_j = min(
                open_c,
                key=lambda j: (
                    round(rfs_cands[j], 6),
                    -round(float(fd["cands"][j]["band"]), 4),
                    -round(float(fd["cands"][j]["h0"]), 2),
                    math.hypot(float(fd["cands"][j]["s"]), float(fd["cands"][j]["f"])),
                    abs(float(fd["cands"][j]["turn"])),
                    float(fd["cands"][j]["s"]),
                ),
            )
            return int(best_j + 1)

    # Rule 3: S0-3 small melee takes forest cover vs enemy ranged or large (defender only: att == 0)
    if (
        att == 0
        and has_nir < 0.5
        and e_rl > 0.5
        and sm_sh > 0.0
        and float(fd["centre"]["forest"]) < KEEP_OPEN_MAX_FOREST
    ):
        cov_c = [
            j for j, t in enumerate(fd["cands"])
            if bool(t["valid"])
            and float(t["forest"]) >= COVER_MIN_FOREST
            and float(t["blocked"]) <= COVER_MAX_BLOCKED
            and float(t["water"]) <= COVER_MAX_WATER
        ]
        if cov_c:
            best_j = min(
                cov_c,
                key=lambda j: (
                    -round(float(fd["cands"][j]["forest"]), 4),
                    -round(float(fd["cands"][j]["band"]), 4),
                    -round(float(fd["cands"][j]["h0"]), 2),
                    math.hypot(float(fd["cands"][j]["s"]), float(fd["cands"][j]["f"])),
                    abs(float(fd["cands"][j]["turn"])),
                    float(fd["cands"][j]["s"]),
                ),
            )
            return int(best_j + 1)

    # Fallback: if crest was valid on an open map with enemy ranged/large and no forest cover, still take crest
    if k_crest > 0 and rfs_cands[k_crest - 1] <= CREST_MAX_RFS:
        return int(k_crest)

    return 0


def label_s3(spec, P=None):
    fd = found_s3(spec, P=P)
    return teach_s3(fd, spec, P=P)


# ------------------------------------------------------------------ tokens & tick-0 observer

def tokens_of_s3(G, fd, unit_keys, enemy_keys, P=None):
    """(cand [4, 33], legal [4]) extending S0-2's [4, 31] with (melee_forest_share, enemy_ranged_or_large)."""
    rfs_keep, rfs_cands, has_nir = candidate_rfs(G, fd, unit_keys, P)
    e_rl = enemy_ranged_or_large(enemy_keys)
    mfs_keep = melee_forest_share(fd["centre"], unit_keys)
    rows = [_cand_feats_s1(fd["centre"], fd["centre"], True) + [rfs_keep, has_nir, mfs_keep, e_rl]]
    legal = [True]
    for j in range(TOP):
        t = fd["cands"][j] if j < len(fd["cands"]) else None
        if t is None:
            rows.append([0.0] * FEATS_S3)
            legal.append(False)
        else:
            mfs_j = melee_forest_share(t, unit_keys)
            rows.append(_cand_feats_s1(t, fd["centre"], False) + [rfs_cands[j], has_nir, mfs_j, e_rl])
            legal.append(bool(t["valid"]))
    return rows, legal


if torch is not None:

    @torch.no_grad()
    def observe_s3(specs, device="cpu", P=None, chunk=128, use_s1_found=False, use_s2_found=False):
        """Build tick-0 Strategist S0-3 observations (cand [4, 33], legal [4], plus all s1_net keys)."""
        from net.matchup import duel as DU
        from net.operative import heads as HD
        from net.stage0 import battle as BA
        from net.strategist import s1_net as SN
        from net.strategist import s1_scenes as SS
        from net.strategist import s2_forest as S2F
        from net.tactic import raw as TR
        from net.tactic import shootgrp as SHG
        from sim.params import load
        P = P or load()
        out = []
        for a in range(0, len(specs), chunk):
            part = specs[a:a + chunk]
            maps = [s["map"] for s in part]
            register_maps(maps)
            st, card = DU.build(BA.NAME, SN.pre_battles(part), device, P, BA.PER_SIDE, maps=maps)
            raw = TR.Seer(P).raw(st)
            u = st.u
            side = u["side"]
            raw[..., TR.I["vis"]] = torch.where(side == 2, torch.ones_like(raw[..., TR.I["vis"]]), raw[..., TR.I["vis"]])
            torch_nir = SHG.is_missile_infantry(card) & ~u["ign_trees"]
            torch_rl = (card[..., 28] > 0.5) | (card[..., 39] > 0.5) | (card[..., 41] > 0.5) | (card[..., 47] > 0.5) | (
                (card[..., 50] > 0.5) | (card[..., 51] > 0.5) | (card[..., 52] > 0.5)
            )
            for b, s in enumerate(part):
                mem = (side[b] == 1) & ~u["lord"][b] & (u["men"][b] > 0)
                E = (side[b] == 2) & ~u["lord"][b] & (u["men"][b] > 0)
                assert bool((torch_nir[b] & mem).any().item()) == (has_non_ign_ranged(s["mine"], P) > 0.5)
                assert bool((torch_rl[b] & E).any().item()) == (enemy_ranged_or_large(s["theirs"]) > 0.5)
                mz = s["mine_zone"]
                axes = HD.axes_of(raw[b:b + 1], P.map_half)
                o = HD.inputs_of(raw[b:b + 1], card[b:b + 1], mem, E,
                                 (float(mz["x"]), float(mz["z"]), float(mz["b"])), 0, axes)
                G = ground_of_name(s["map"])
                if use_s1_found:
                    fd = SS.found(s)
                elif use_s2_found:
                    fd = S2F.found_s2(s)
                else:
                    fd = found_s3(s, P=P)
                cand, legal = tokens_of_s3(G, fd, s["mine"], s["theirs"], P)
                ob = {k: o[k].detach().cpu() for k in SN.KEYS_HD}
                ob["seat"] = torch.tensor(SN.seat_of(s), dtype=torch.float32)
                ob["cand"] = torch.tensor(cand, dtype=torch.float32)
                ob["legal"] = torch.tensor(legal, dtype=torch.bool)
                out.append(ob)
        return out


    class StratNet3(nn.Module):
        """Extends StratNet2 with cand dim 33 (31 + melee_forest_share + enemy_ranged_or_large).
        Initializes bit-for-bit identically from weights/strategist/s0_2/final.pt with exact zeros on the 2 new
        cand columns and zero-init readout on the S0-3 cover residual MLP -> max_abs_diff == 0.0 at epoch 0."""

        def __init__(self, card=True):
            super().__init__()
            from net.operative import gframe as GF
            from net.operative import groups as GR
            from net.strategist import s1_net as SN
            from net.tactic import cfg as tcfg
            from net.tactic import decide as DC
            from net.tactic import net as NT
            W = int(tcfg()["council"]["width"])
            self.W = W
            self.analysis = NT.UnitAnalysis()
            A = int(tcfg()["analysis"]["out"])
            self.record = nn.Linear(A + 3 + len(GF.COLS), W)
            self.group = nn.Linear(W + GR.NUMBERS, W)
            self.enemy = nn.Linear(W, W)
            self.seat = nn.Linear(SN.SEAT, W)
            self.council = DC.Council()
            self.s1 = nn.Linear(2 * W + FEATS_S3, SN.HIDDEN)
            self.s2 = nn.Linear(SN.HIDDEN, 1)
            self.pick = nn.Linear(2 * W, 2)
            # Preserved S0-2 shooter-avoid-forest residual scorer (gated by has_non_ign_ranged)
            self.f1 = nn.Linear(len(F_RES_IDX), 32)
            self.f1b = nn.Linear(32, 32)
            self.f2 = nn.Linear(32, 1)
            # New S0-3 melee-forest-cover residual scorer (gated by (1 - has_non_ign_ranged) * enemy_ranged_or_large)
            self.c1 = nn.Linear(len(C_RES_IDX), 32)
            self.c1b = nn.Linear(32, 32)
            self.c2 = nn.Linear(32, 1)
            with torch.no_grad():
                for m in (self.s2, self.pick, self.f2, self.c2):
                    m.weight.zero_()
                    m.bias.zero_()
            self.keep_bias = nn.Parameter(torch.tensor(SN.KEEP_BIAS))
            if card:
                ck = torch.load(DC.CARD_CKPT, map_location="cpu", weights_only=False)
                self.analysis.load_state_dict(ck["analysis"])
            for p in self.analysis.parameters():
                p.requires_grad_(False)

        @torch.no_grad()
        def load_from_s2(self, s2_net):
            """Copy all weights from StratNet2 bit-for-bit; set the 2 new cand cols & c2 readout to exact 0."""
            self.analysis.load_state_dict(s2_net.analysis.state_dict())
            self.record.load_state_dict(s2_net.record.state_dict())
            self.group.load_state_dict(s2_net.group.state_dict())
            self.enemy.load_state_dict(s2_net.enemy.state_dict())
            self.seat.load_state_dict(s2_net.seat.state_dict())
            self.council.load_state_dict(s2_net.council.state_dict())
            self.s2.load_state_dict(s2_net.s2.state_dict())
            self.pick.load_state_dict(s2_net.pick.state_dict())
            self.f1.load_state_dict(s2_net.f1.state_dict())
            self.f1b.load_state_dict(s2_net.f1b.state_dict())
            self.f2.load_state_dict(s2_net.f2.state_dict())
            self.keep_bias.copy_(s2_net.keep_bias)
            old_in = s2_net.s1.weight.shape[1]
            assert old_in == 2 * self.W + FEATS_S2, (old_in, 2 * self.W + FEATS_S2)
            self.s1.weight[:, :old_in].copy_(s2_net.s1.weight)
            self.s1.weight[:, old_in:].zero_()
            self.s1.bias.copy_(s2_net.s1.bias)
            self.c2.weight.zero_()
            self.c2.bias.zero_()
            for p in self.analysis.parameters():
                p.requires_grad_(False)
            return self

        @classmethod
        def from_s2_ckpt(cls, path, device="cpu"):
            from net.strategist import s2_forest as S2F
            s2_net, ck = S2F.restore_s2(path, device="cpu")
            net = cls(card=False).load_from_s2(s2_net).to(device)
            return net, ck

        def forward(self, x):
            from net.unit.net import NEG
            mask = x["mask"]
            zero = torch.zeros((), device=mask.device)
            cards = self.analysis(x["rows"], mask)
            rec = torch.where(mask[..., None], F.relu(self.record(torch.cat([cards, x["place"], x["gframe"]], -1))), zero)

            def mean(sel):
                w = (sel & mask).float()
                return (rec * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)

            g = F.relu(self.group(torch.cat([mean(x["members"]), x["tokens"]], -1)))
            e = F.relu(self.enemy(mean(x["targets"])))
            s = self.seat(x["seat"])
            M = mask.shape[0]
            seq = torch.cat([rec, g[:, None], e[:, None]], 1)
            mm = torch.cat([mask, torch.ones((M, 2), dtype=torch.bool, device=mask.device)], 1)
            after, sm = self.council(seq, s, mm)
            ga = after[:, -2]
            cand = x["cand"]
            Cn = cand.shape[1]
            z = torch.cat([sm[:, None].expand(M, Cn, sm.shape[-1]), ga[:, None].expand(M, Cn, ga.shape[-1]), cand], -1)
            has_nir = cand[..., FEATS_S2 - 1]
            e_rl = cand[..., FEATS_S3 - 1]
            is_def = (1.0 - x["seat"][:, 0:1]).clamp(0.0, 1.0)
            f_res = self.f2(F.relu(self.f1b(F.relu(self.f1(cand[..., F_RES_IDX])))))[..., 0] * has_nir
            c_gate = is_def * (1.0 - has_nir) * e_rl
            c_res = self.c2(F.relu(self.c1b(F.relu(self.c1(cand[..., C_RES_IDX])))))[..., 0] * c_gate
            old_in = 2 * self.W + FEATS_S2
            z_old = torch.cat([sm[:, None].expand(M, Cn, sm.shape[-1]), ga[:, None].expand(M, Cn, ga.shape[-1]), cand[..., :FEATS_S2]], -1)
            h_s1 = F.linear(z_old, self.s1.weight[:, :old_in].contiguous(), self.s1.bias) + F.linear(
                cand[..., FEATS_S2:].contiguous(), self.s1.weight[:, old_in:].contiguous()
            )
            logit = self.s2(F.relu(h_s1))[..., 0] + f_res + c_res
            logit = logit + (self.pick(torch.cat([sm, ga], -1))[:, None, :] * cand[..., :2]).sum(-1)
            logit = logit + F.one_hot(torch.zeros((), dtype=torch.long, device=mask.device), Cn).float() * self.keep_bias
            return torch.where(x["legal"], logit, torch.full_like(logit, NEG))


    def save_s3(path, net, extra=None):
        import os
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with open(tmp, "wb") as fh:
            torch.save({"kind": KIND_S3, "net": net.state_dict(), **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


    def restore_s3(path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != KIND_S3:
            raise ValueError(f"not a {KIND_S3} checkpoint: {path}")
        net = StratNet3(card=False).to(device)
        net.load_state_dict(ck["net"])
        for p in net.analysis.parameters():
            p.requires_grad_(False)
        return net, ck
