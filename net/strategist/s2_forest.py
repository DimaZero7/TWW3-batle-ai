"""Strategist S0-2 'Shooters Avoid Forest unless ignore_trees':
candidate finder (find_s2), explicit per-candidate forest features, stateless teacher (teach_s2),
tick-0 observer (observe_s2), and StratNet2 (cand [4, 29] -> [4, 31], exact zero-diff init from S0-1).

Does NOT modify net/unit/scripts.py or break S0-1 (s1_net.py, s1_scenes.py, exam_s1.py).
"""
import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.strategist import crest as CR
from net.strategist import s1_net as SN

KIND_S2 = "strategist_s2_v1"
EXTRA_COLS = ("ranged_forest_share", "has_non_ign_ranged")
FEATS_S2 = SN.FEATS + len(EXTRA_COLS)
CAND_COLS_S2 = SN.CAND_COLS + EXTRA_COLS
assert FEATS_S2 == 31 and len(CAND_COLS_S2) == 31
F_RES_NAMES = ("keep", "crest", "valid", "band", "s", "f", "turn", "ranged_forest_share", "has_non_ign_ranged")
F_RES_IDX = tuple(CAND_COLS_S2.index(c) for c in F_RES_NAMES)

# Forward firing corridor & shooter footprint offsets (metres) for ranged_forest_share
SHOOTER_S_OFF = (-12.0, 0.0, 12.0)
SHOOTER_F_OFF = (-4.0, 0.0, 5.0, 10.0, 15.0)
SHOOTER_CENTER_F_IDX = (1, 2, 3, 4)          # f in (0, 5, 10, 15) along s = 0
SHOOTER_BOX_THRESH = 0.25                    # >=25% of 15 box+corridor samples on forest -> obstructed

# Teacher thresholds (spec)
CREST_MAX_RFS = 0.10
KEEP_MIN_RFS = 0.40
OPEN_MAX_RFS = 0.05

# Open-field candidate spacing (metres)
OPEN_MIN_FROM_CENTRE = 32.0
OPEN_SEP_PRIMARY = 64.0
OPEN_SEP_FALLBACK = 36.0


# ------------------------------------------------------------------ unit attributes & passport helpers

@lru_cache(maxsize=1)
def _params_units():
    from sim.params import load
    return load().units


@lru_cache(maxsize=256)
def is_ign_trees(key):
    """True iff unit has 'ignore_trees' in sim/params.py attributes (e.g. wh2_dlc13_emp_inf_huntsmen_0)."""
    u = _params_units().get(key)
    if u is None:
        return False
    return "ignore_trees" in (u.get("attributes") or ())


@lru_cache(maxsize=256)
def is_missile_inf(key):
    """True iff unit passport has p39 (missile_infantry) > 0.5 (passport.py / shootgrp.CAST_MISSILE_COL)."""
    from net.cards import passport as PP
    from net.tactic import shootgrp as SHG
    tab = PP.table([key])
    return bool(tab[0, SHG.CAST_MISSILE_COL] > 0.5)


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


# ------------------------------------------------------------------ forest corridor measurement

def _slot_offsets_local(n):
    """[n, 2] (su, fu) of every unit slot of n units in CR.places order, relative to line centre."""
    row_m, per, rank_m = CR._rows()
    out = []
    for i in range(int(n)):
        r, c = divmod(i, per)
        k = min(per, int(n) - r * per)
        out.append(((c - (k - 1) / 2.0) * row_m, -r * rank_m))
    return np.asarray(out, dtype=np.float64)


def _sample_offsets():
    """[P, 2] (ds, df) sample offsets for one unit slot + 15 m forward firing corridor, plus center-ray indices."""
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
    """[L, n] bool: for each line (xs[l], zs[l], bs[l]) and unit slot i in 0..n-1, True iff slot i or its
    15 m forward firing corridor hits forest ground (ground == FOREST)."""
    xs = np.asarray(xs, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    L = len(xs)
    n = int(n)
    if L == 0 or n == 0 or G["g"] is None or not G["forest"]:
        return np.zeros((L, n), dtype=bool)
    slots = _slot_offsets_local(n)                                       # [n, 2]
    # [n, P, 2] local offsets of every sample point of every unit slot
    so = slots[:, None, 0] + _SAMPLE_OFF[None, :, 0]                     # [n, P]
    fo = slots[:, None, 1] + _SAMPLE_OFF[None, :, 1]                     # [n, P]
    r = np.radians(np.asarray(bs, dtype=np.float64))                     # [L]
    ca, sa = np.cos(r)[:, None, None], np.sin(r)[:, None, None]
    X = xs[:, None, None] + so[None, :, :] * ca + fo[None, :, :] * sa    # [L, n, P]
    Z = zs[:, None, None] - so[None, :, :] * sa + fo[None, :, :] * ca    # [L, n, P]
    g = CR._node(G, "g", X, Z)
    on_f = np.isin(g, G["forest"])                                       # [L, n, P]
    center_hit = on_f[:, :, _CENTER_IDX].any(axis=2)                     # [L, n]
    box_hit = on_f.mean(axis=2) >= SHOOTER_BOX_THRESH                    # [L, n]
    return center_hit | box_hit


def ranged_forest_share(G, token, unit_keys, P=None):
    """Fraction of non-ignore_trees ranged units (p39 & ~ign_trees) placed on forest (at shooter slot or
    within 15 m forward firing corridor) when deploying unit_keys on `token`."""
    if token is None:
        return 0.0
    mask = non_ign_ranged_mask(unit_keys, P)
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return 0.0
    sf = slot_forest_many(G, [token["x"]], [token["z"]], [token["b"]], len(unit_keys))[0]
    return float(sf[idx].mean())


# ------------------------------------------------------------------ candidate finder find_s2 (terrain-only)

def find_s2(G, zone, n, geom=None):
    """Extend crest.find: slot 0 = KEEP (centre) + up to 3 legal candidate sites 1..3 combining crest.find
    crests (first, preserving S0-1 indices) and forest-free open-field sites inside the deployment zone.
    Strictly terrain-only (never depends on unit composition -> identical candidates across paired twins)."""
    if geom is not None:
        return CR.at(G, zone, n, geom)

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

    # Terrain-only forest corridor check across all n unit slots for every legal line
    if legal:
        xs = np.array([t["x"] for t in legal], dtype=np.float64)
        zs = np.array([t["z"] for t in legal], dtype=np.float64)
        bs = np.array([t["b"] for t in legal], dtype=np.float64)
        sf_legal = slot_forest_many(G, xs, zs, bs, n).mean(axis=1)       # [len(legal)]

        # Check terrain-only forest share on KEEP centre and on crest_cands
        sf_centre = float(slot_forest_many(G, [centre["x"]], [centre["z"]], [centre["b"]], n).mean())
        if cands:
            cxs = np.array([t["x"] for t in cands], dtype=np.float64)
            czs = np.array([t["z"] for t in cands], dtype=np.float64)
            cbs = np.array([t["b"] for t in cands], dtype=np.float64)
            sf_cands = slot_forest_many(G, cxs, czs, cbs, n).mean(axis=1).tolist()
        else:
            sf_cands = []

        # Only add open-field sites when KEEP has forest (> 0.05) OR crest.find found no crest sites (flat/open map).
        # This preserves S0-1 crest scenes bit-for-bit (never clones crest ridges into extra slots) while guaranteeing
        # identical terrain-only open candidates across SF_FOR / SFN_IGN / SFN_MELEE and unforced open sites on flat maps.
        need_open = (sf_centre > OPEN_MAX_RFS) or (len(cands) == 0)
        if need_open:
            # Exclude lines inside crest sites (band >= site_band) so open-field sites are true open-field sites
            site_band = float(c["site_band"])
            open_idx = [
                i for i, t in enumerate(legal)
                if sf_legal[i] <= OPEN_MAX_RFS
                and t["band"] < site_band
                and math.hypot(t["s"], t["f"]) >= OPEN_MIN_FROM_CENTRE
            ]
            # Fallback if all clean lines happen to be on mild slopes or closer to centre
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

            # If all 3 crest candidates are forested (> OPEN_MAX_RFS) and a clean open site exists, swap worst crest
            if len(cands) >= top and open_idx and all(v > OPEN_MAX_RFS for v in sf_cands):
                worst_j = min(range(len(cands)), key=lambda j: (cands[j]["band"], -sf_cands[j]))
                keep_c = [cands[j] for j in range(len(cands)) if j != worst_j]
                add = _pick_open(keep_c, 1, OPEN_SEP_PRIMARY) or _pick_open(keep_c, 1, OPEN_SEP_FALLBACK)
                if not add and open_idx:
                    add = [legal[open_idx[0]]]
                if add:
                    cands[worst_j] = add[0]

            # Fill remaining candidate slots up to top=3 with spaced forest-free open-field sites
            need = top - len(cands)
            if need > 0 and open_idx:
                add = _pick_open(cands, need, OPEN_SEP_PRIMARY)
                if len(add) < need:
                    add += _pick_open(cands + add, need - len(add), OPEN_SEP_FALLBACK)
                cands.extend(add[:need])

    return {
        "centre": centre,
        "cands": cands[:top],
        "sites": sites,
        "lines": len(every),
        "legal": len(legal),
        "foot": foot,
        "crest_n": len(crest_cands),
    }


# ------------------------------------------------------------------ map resolution (S0-1 + S0-2 maps)

def ground_of_name(mp):
    """Resolve crest.py ground dict for flat, captured, S0-1 synth:*, S0-2 s2for:*, or S0-3 s3cov:* maps."""
    if isinstance(mp, str) and mp.startswith("s2for:"):
        from net.strategist import s2_scenes as S2S
        return S2S.ground(mp)
    if isinstance(mp, str) and mp.startswith("s3cov:"):
        from net.strategist import s3_scenes as S3S
        return S3S.ground(mp)
    from net.strategist import s1_ground as SG
    return SG.ground(mp)


def register_maps(names):
    """Register S0-1 synth:*, S0-2 s2for:*, and S0-3 s3cov:* maps in net/matchup/duel._MAPS."""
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


def _zkey_s2(z):
    return tuple(round(float(z[k]), 4) for k in ("x", "z", "b", "front", "depth"))


@lru_cache(maxsize=8192)
def _found_s2_cached(mp, zkey, n, geom=None):
    z = dict(zip(("x", "z", "b", "front", "depth"), zkey))
    G = ground_of_name(mp)
    return find_s2(G, z, n, geom=geom)


def found_s2(spec):
    """Candidate finder output for any S0-1 or S0-2 spec (LRU-cached by map, zone, n, geom)."""
    g = (spec.get("s2") or {}).get("geom")
    if g is None:
        g = (spec.get("s1") or {}).get("geom")
    geom = None if g is None else tuple(map(tuple, g))
    return _found_s2_cached(spec["map"], _zkey_s2(spec["mine_zone"]), len(spec["mine"]), geom)


# ------------------------------------------------------------------ stateless teacher teach_s2

def candidate_rfs(G, fd, unit_keys, P=None):
    """(rfs_keep, [rfs_cands], has_nir) for fd and unit_keys."""
    has_nir = has_non_ign_ranged(unit_keys, P)
    if has_nir < 0.5:
        return 0.0, [0.0 for _ in fd["cands"]], 0.0
    rfs_keep = ranged_forest_share(G, fd["centre"], unit_keys, P)
    rfs_cands = [ranged_forest_share(G, t, unit_keys, P) for t in fd["cands"]]
    return rfs_keep, rfs_cands, 1.0


def teach_s2(fd, spec, P=None, G=None):
    """Stateless S0-2 teacher:
      1. If S0-1 crest cause fires (crest.teach > 0) AND that crest has ranged_forest_share <= 0.10: pick that crest.
      2. Else if has_non_ign_ranged > 0.5 AND KEEP has ranged_forest_share >= 0.40 AND a legal candidate c in 1..3
         has ranged_forest_share <= 0.05: pick best open legal candidate (lowest ranged_forest_share, tie-break
         highest crest/elevation then closest to centre).
      3. Else 0 (KEEP).
    """
    G = G if G is not None else ground_of_name(spec["map"])
    rfs_keep, rfs_cands, has_nir = candidate_rfs(G, fd, spec["mine"], P)

    # Rule 1: S0-1 crest preservation
    k_crest = CR.teach(fd, attack=bool(spec.get("att", 0)))
    if k_crest > 0 and rfs_cands[k_crest - 1] <= CREST_MAX_RFS:
        return int(k_crest)

    # Rule 2: non-ignore_trees shooters avoid forest at KEEP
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

    # Rule 3: KEEP
    return 0


def label_s2(spec, P=None):
    fd = found_s2(spec)
    return teach_s2(fd, spec, P=P)


# ------------------------------------------------------------------ tokens & tick-0 observer

def tokens_of_s2(G, fd, unit_keys, P=None):
    """(cand [4, 31], legal [4]) extending s1_net.tokens_of with (ranged_forest_share, has_non_ign_ranged)."""
    rfs_keep, rfs_cands, has_nir = candidate_rfs(G, fd, unit_keys, P)
    rows = [SN.cand_feats(fd["centre"], fd["centre"], True) + [rfs_keep, has_nir]]
    legal = [True]
    for j in range(SN.TOP):
        t = fd["cands"][j] if j < len(fd["cands"]) else None
        if t is None:
            rows.append([0.0] * FEATS_S2)
            legal.append(False)
        else:
            rows.append(SN.cand_feats(t, fd["centre"], False) + [rfs_cands[j], has_nir])
            legal.append(bool(t["valid"]))
    return rows, legal


@torch.no_grad()
def observe_s2(specs, device="cpu", P=None, chunk=128, use_s1_found=False):
    """Build tick-0 Strategist S0-2 observations (cand [4, 31], legal [4], plus all s1_net keys).
    If use_s1_found=True, uses s1_scenes.found(s) (useful for exact S0-1 zero-diff tests)."""
    from net.matchup import duel as DU
    from net.operative import heads as HD
    from net.stage0 import battle as BA
    from net.strategist import s1_scenes as SS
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
        # Consistency check between torch (card p39 & ~u["ign_trees"]) and numpy helpers
        torch_nir = SHG.is_missile_infantry(card) & ~u["ign_trees"]
        for b, s in enumerate(part):
            mem = (side[b] == 1) & ~u["lord"][b] & (u["men"][b] > 0)
            E = (side[b] == 2) & ~u["lord"][b] & (u["men"][b] > 0)
            has_nir_torch = bool((torch_nir[b] & mem).any().item())
            has_nir_np = has_non_ign_ranged(s["mine"], P) > 0.5
            assert has_nir_torch == has_nir_np, (
                f"ign_trees/p39 mismatch: torch={has_nir_torch} vs np={has_nir_np} on {s['mine']}"
            )
            mz = s["mine_zone"]
            axes = HD.axes_of(raw[b:b + 1], P.map_half)
            o = HD.inputs_of(raw[b:b + 1], card[b:b + 1], mem, E, (float(mz["x"]), float(mz["z"]), float(mz["b"])), 0,
                             axes)
            G = ground_of_name(s["map"])
            fd = SS.found(s) if use_s1_found else found_s2(s)
            cand, legal = tokens_of_s2(G, fd, s["mine"], P)
            ob = {k: o[k].detach().cpu() for k in SN.KEYS_HD}
            ob["seat"] = torch.tensor(SN.seat_of(s), dtype=torch.float32)
            ob["cand"] = torch.tensor(cand, dtype=torch.float32)
            ob["legal"] = torch.tensor(legal, dtype=torch.bool)
            out.append(ob)
    return out


# ------------------------------------------------------------------ StratNet2

class StratNet2(nn.Module):
    """Extends StratNet1 with cand input dim 31 (29 + ranged_forest_share + has_non_ign_ranged).
    Initializes bit-for-bit identically from weights/strategist/s0_1/final.pt with exact zeros on the 2 new cols."""

    def __init__(self, card=True):
        super().__init__()
        from net.operative import gframe as GF
        from net.operative import groups as GR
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
        self.s1 = nn.Linear(2 * W + FEATS_S2, SN.HIDDEN)
        self.s2 = nn.Linear(SN.HIDDEN, 1)
        self.pick = nn.Linear(2 * W, 2)
        # Fresh live-ReLU candidate-geometry residual scorer (9 invariant S0-2 cand cols -> 32 -> 32 -> 1,
        # gated by has_non_ign_ranged, zero-init readout -> exact 0 at init & exact 0 when no non-ign ranged units).
        self.f1 = nn.Linear(len(F_RES_IDX), 32)
        self.f1b = nn.Linear(32, 32)
        self.f2 = nn.Linear(32, 1)
        with torch.no_grad():
            for m in (self.s2, self.pick, self.f2):
                m.weight.zero_()
                m.bias.zero_()
        self.keep_bias = nn.Parameter(torch.tensor(SN.KEEP_BIAS))
        if card:
            ck = torch.load(DC.CARD_CKPT, map_location="cpu", weights_only=False)
            self.analysis.load_state_dict(ck["analysis"])
        for p in self.analysis.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def load_from_s1(self, s1_net):
        """Copy all weights from a StratNet1 bit-for-bit; set the 2 new cand columns in s1.weight to exact 0."""
        self.analysis.load_state_dict(s1_net.analysis.state_dict())
        self.record.load_state_dict(s1_net.record.state_dict())
        self.group.load_state_dict(s1_net.group.state_dict())
        self.enemy.load_state_dict(s1_net.enemy.state_dict())
        self.seat.load_state_dict(s1_net.seat.state_dict())
        self.council.load_state_dict(s1_net.council.state_dict())
        self.s2.load_state_dict(s1_net.s2.state_dict())
        self.pick.load_state_dict(s1_net.pick.state_dict())
        self.keep_bias.copy_(s1_net.keep_bias)
        old_in = s1_net.s1.weight.shape[1]
        assert old_in == 2 * self.W + SN.FEATS, (old_in, 2 * self.W + SN.FEATS)
        self.s1.weight[:, :old_in].copy_(s1_net.s1.weight)
        self.s1.weight[:, old_in:].zero_()
        self.s1.bias.copy_(s1_net.s1.bias)
        self.f2.weight.zero_()
        self.f2.bias.zero_()
        for p in self.analysis.parameters():
            p.requires_grad_(False)
        return self

    @classmethod
    def from_s1_ckpt(cls, path, device="cpu"):
        s1_net, ck = SN.restore(path, device="cpu")
        net = cls(card=False).load_from_s1(s1_net).to(device)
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
        Cn = x["cand"].shape[1]
        z = torch.cat([sm[:, None].expand(M, Cn, sm.shape[-1]), ga[:, None].expand(M, Cn, ga.shape[-1]), x["cand"]], -1)
        f_in = x["cand"][..., F_RES_IDX]
        f_res = self.f2(F.relu(self.f1b(F.relu(self.f1(f_in)))))[..., 0] * x["cand"][..., -1]
        logit = self.s2(F.relu(self.s1(z)))[..., 0] + f_res
        logit = logit + (self.pick(torch.cat([sm, ga], -1))[:, None, :] * x["cand"][..., :2]).sum(-1)
        logit = logit + F.one_hot(torch.zeros((), dtype=torch.long, device=mask.device), Cn).float() * self.keep_bias
        return torch.where(x["legal"], logit, torch.full_like(logit, NEG))


def save_s2(path, net, extra=None):
    import os
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".part"
    with open(tmp, "wb") as fh:
        torch.save({"kind": KIND_S2, "net": net.state_dict(), **(extra or {})}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def restore_s2(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != KIND_S2:
        raise ValueError(f"not a {KIND_S2} checkpoint: {path}")
    net = StratNet2(card=False).to(device)
    net.load_state_dict(ck["net"])
    for p in net.analysis.parameters():
        p.requires_grad_(False)
    return net, ck
