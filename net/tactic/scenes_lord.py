"""The scenes of drill TL-1 'the bound one' (tmp/drill_lord_t1/DRILL_v2.md section 6, core mode; BUILD_NOTES): thin over
tactic/scenes.make - the T0-1 recipes (A1-A6 make enemies our infantry binds) with my lord a group of one under the tactic level's own
pointer (stage0.json lord_script 'group', buttons off - ctx(); the enemy lord by ai_game's rule at his post, holding
only at the held value of the axis enemy_lord), started lord_back_m behind my units' middle and lateral_m aside (the
executor walks him to the T2 post, 20 m behind the centre pair). The T0-1 base is drawn with its lords at lord_back_m
(scenes._make: the registered layout) and the lords placed last. Kinds (the spec's 'lord' {kind, ...}):

    LB    cause base: a T0-1 cause recipe as it is (an enemy `at` a unit of mine binds) - LT attacks the nearest bound
    LN    N-L twin of LB (no cause): every enemy halts halt_m short of the unit it went at (T0-1's law 45-60 m: our
          infantry's counter-strike does not bind it; mostly outside his parcel mask, so most LN twins give his row no
          decided tick - 23 of ~160 in the probe sets) -> KEEP
    LF    F-L base: a cause scene with >= 2 enemies `at` distinct units of mine; 'near' = the one whose unit is nearest
          the lord's start (both bound -> near)
    LFf   F-L flip: LF with only 'near' halted short -> the far one is the bound one -> far
    L2    a cause base + one loose enemy that walks round the end of my row to stand loose_m beside the lord's start
          (>= loose_clear_m from every unit of mine): LD1's nearest legal, never LT's
    L3    a cause base whose binder (the unit the first `at` enemy goes at) starts worn (worn_l3 band), its enemy fresh:
          it routs in his run-in or soon; in half of them (LF bases) a second bound target exists
Twins (LN of LB, LFf of LF) are built from the SAME base spec (same seed, slots, places, units): only the enemies' plans
change. Quotas: 25 % LB, 25 % F-L (LF + LFf), 25 % LN, 25 % L2 / L3 (config stage0.json drills.lord.quota).

Axes (config drills.lord.axes; held = one axis at its held value, the rest training): factions, pace, unit (T0-1's
axes and held values, scenes.draw), size (T0-1's A2 sizes: our infantry 3/4/6/8, held 5/7 - DRILL_v2's 2/3/4/6 vs 5 is
not T0-1's law; A1 gives 2), lord_back_m (his start, spec; lord_lat_m has no held value), worn_l3 (L3's binder),
enemy_lord (trained: fights; held: holds - ctx(held), a held part played apart), map (no held value, as T0-1's:
_held_map). The lord's passport is not an axis: two passports, both in training (STAGES.md section 1).

    make(kind, seed, held=None)   one spec (kind above); the lord's fields in spec['lord'] (kind, base seed, twin_of,
                 near / far own-unit index, loose index, binder, axes)
    pair(kind, seed, held)        (base, twin) of LB / LN or LF / LFf of one seed
    set_specs(n, seed0, held)     n scenes by the quotas (twins next to their bases)
    general(n, seed0, sizes)      general battles of the stage, the supported script mix (no chain)
At most 8 non-lords a side (asserted); a scene plays config scene_limit_s (300 s: the lord's cause comes with the first
contacts, T0-1's 540 s of play after them are the infantry's).
"""
import contextlib
import copy
import math
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP
from net.tactic import scenes as SN

KINDS = ("LB", "LN", "LF", "LFf", "L2", "L3")
CAUSE_BASES = ("A1", "A2", "A3", "A4", "A5", "A6")


def c():
    return scfg()["drills"]["lord"]


def _band(name, held):
    a = c()["axes"][name]
    return a["held"] if held == name else a["train"]


def _uni(rnd, bands):
    lo, hi = rnd.choices(bands, weights=[max(b - a, 1e-6) for a, b in bands])[0]
    return rnd.uniform(lo, hi)


def _ats(sp):
    """[(enemy index, own unit index)] of the enemies `at` a unit of mine (distinct units, the first enemy a unit)."""
    out, seen = [], set()
    for i, p in enumerate(sp["plan_theirs"]):
        if p.get("kind") == "at" and p.get("k") is not None and p["k"] not in seen:
            seen.add(p["k"])
            out.append((i, int(p["k"])))
    return out


def _lord_start(sp, rnd, held):
    """(x, z, b) my lord's start: lord_back_m behind my units' middle along the zone's facing, lord_lat_m aside (sign
    drawn); None when he cannot stand there (the base is redrawn)."""
    mz = sp["mine_zone"]
    L = [SP.local(mz, x, z) for x, z, _ in sp["places_mine"]]
    ms = sum(p[0] for p in L) / len(L)
    mf = min(p[1] for p in L)
    back = _uni(rnd, _band("lord_back_m", held))
    lat = _uni(rnd, _band("lord_lat_m", held)) * rnd.choice((-1.0, 1.0))
    x, z = SP.world(mz, ms + lat, mf - back)
    if not SN.can_stand(sp["map"], x, z, float(mz["b"])):
        return None
    return (float(x), float(z), float(mz["b"])), back, abs(lat)


def _halt(p, rnd, held):
    return {"kind": "halt", "k": p.get("k") if p.get("k") is not None else 0,
            "gap": _uni(rnd, _band("halt_m", None)), "run": p.get("run", True)}


def _base(seed, held, multi, start=0):
    """(base spec, rnd) - a T0-1 cause recipe drawn from the seed (multi: >= 2 enemies `at` distinct units; held size:
    A2, T0-1's only recipe with that axis), the lord's start placed; the seed's own retries t >= start (the base at seed
    + t x 100003, as scenes.make's twins; spec['lord']['t'])."""
    rnd = random.Random(seed * 7907 + 3 + 7 * start)
    recs = ["A2"] if held == "size" else (c()["bases_multi"] if multi else list(CAUSE_BASES))
    for t in range(int(start), int(c()["redraw"])):
        rec = recs[(seed + t) % len(recs)]
        try:
            sp = SN._make(rec, seed + t * 100003, held if held in c()["t01_axes"] else None)
        except RuntimeError:
            continue
        if len(sp["mine"]) > 8 or len(sp["theirs"]) > 8:
            continue
        ats = _ats(sp)
        if not ats or (multi and len(ats) < 2):
            continue
        got = _lord_start(sp, rnd, held)
        if got is None:
            continue
        post = sp.pop("lord_post", None) or {}
        place, back, lat = got
        # (my lord at the drawn start; the enemy's at his T2 post when he fights - scenes.lord_spot, after the layout)
        two = SN.lord_spot(sp["map"], post.get(2), sp["lords"][2]) if post.get(2) else sp["lords"][2]
        sp["lords"] = {**sp["lords"], 1: place, 2: tuple(two)}
        sp["lord"] = {"base_recipe": rec, "base_seed": int(seed + t * 100003), "ats": ats, "t": t,
                      "axes": {"lord_back_m": back, "lord_lat_m": lat}}
        return sp, rnd
    raise RuntimeError(f"TL-1 base seed {seed}: no layout in {c()['redraw']} draws")


def _near_far(sp):
    """(near, far) of the `at` pairs: by the own unit's distance to the lord's start."""
    lx, lz = sp["lords"][1][:2]
    d = sorted(_ats(sp), key=lambda a: math.hypot(sp["places_mine"][a[1]][0] - lx, sp["places_mine"][a[1]][1] - lz))
    return d[0], d[-1]


def _loose(sp, rnd, held):
    """L2's loose enemy (module doc) appended to sp; False when no place."""
    mz = sp["mine_zone"]
    if len(sp["theirs"]) >= 8:
        return False
    L = [SP.local(mz, x, z) for x, z, _ in sp["places_mine"]]
    ls, lf = SP.local(mz, *sp["lords"][1][:2])
    s_lo, s_hi = min(p[0] for p in L), max(p[0] for p in L)
    f_hi = max(p[1] for p in L)
    clear = float(c()["loose_clear_m"])
    for _ in range(20):
        side = rnd.choice((-1.0, 1.0))
        px, pf = ls + side * _uni(rnd, [c()["loose_m"]]), lf + rnd.uniform(-10.0, 10.0)
        if min(math.hypot(px - q[0], pf - q[1]) for q in L) < clear:
            continue
        end = s_hi if side > 0 else s_lo
        w = SP.world(mz, end + side * rnd.uniform(60.0, 90.0), f_hi + 40.0)
        st = SP.world(mz, end + side * rnd.uniform(60.0, 120.0), f_hi + rnd.uniform(150.0, 220.0))
        p = SP.world(mz, px, pf)
        b = (float(mz["b"]) + 180.0) % 360.0
        if not all(SN.can_stand(sp["map"], *q, b) for q in (w, st, p)):
            continue
        key = SN._keys(rnd, sp["fac"][2], 1, held if held in c()["t01_axes"] else None)[0]
        sp["theirs"] = list(sp["theirs"]) + [key]
        sp["worn"]["theirs"] = list(sp["worn"]["theirs"]) + [None]
        sp["places_theirs"] = list(sp["places_theirs"]) + [(st[0], st[1], b)]
        sp["plan_theirs"] = list(sp["plan_theirs"]) + [{"kind": "point", "x": p[0], "z": p[1], "wx": w[0], "wz": w[1],
                                                         "run": sp["plan_theirs"][0].get("run", True)}]
        sp["lord"]["loose"] = len(sp["theirs"]) - 1
        return True
    return False


def _l3_multi(seed):
    """L3's binder has another bound enemy beside it (a multi-target base) on half the seeds, by a hash - not the seed's
    parity, which set_specs ties to L2 / L3 (review D)."""
    return (int(seed) * 2654435761 >> 7) % 2 == 1


@contextlib.contextmanager
def ctx(held=None):
    """stage0.json's lord keys while a spec is drawn and played (drill TL-1 through the group row): my lord a group
    (lord_script 'group'), buttons off, the enemy lord fighting by ai_game's rule - the held value of the axis
    enemy_lord: holding."""
    k = ("lord_script", "lord_buttons", "enemy_lord_fights")
    old = {x: scfg().get(x) for x in k}
    scfg().update(lord_script="group", lord_buttons=False, enemy_lord_fights=held != "enemy_lord")
    try:
        yield
    finally:
        scfg().update(old)


def make(kind, seed, held=None):
    """(module doc)."""
    with ctx(held):
        return _make1(kind, seed, held)


def _make1(kind, seed, held=None):
    assert kind in KINDS, kind
    if kind in ("LB", "LN"):
        return _pair("LB", seed, held)[kind == "LN"]
    if kind in ("LF", "LFf"):
        return _pair("LF", seed, held)[kind == "LFf"]
    t = 0
    while t < int(c()["redraw"]):
        sp, rnd = _base(seed, held, multi=(kind == "L3" and _l3_multi(seed)), start=t)
        t = sp["lord"]["t"] + 1
        if kind == "L2":
            if not _loose(sp, rnd, held):
                continue
        else:
            i, k = sp["lord"]["ats"][0]
            w = _uni(rnd, _band("worn_l3", held))
            sp["worn"]["mine"] = list(sp["worn"]["mine"])
            sp["worn"]["mine"][k] = w
            sp["worn"]["theirs"] = list(sp["worn"]["theirs"])
            sp["worn"]["theirs"][i] = None
            sp["lord"]["binder"] = k
            sp["lord"]["axes"]["worn_l3"] = w
            sp["axes"]["worn_share"] = [x for x in sp["worn"]["mine"] + sp["worn"]["theirs"] if x is not None]
        return _done(sp, kind, seed, held)
    raise RuntimeError(f"TL-1 {kind} seed {seed}: no layout")


def pair(kind, seed, held=None):
    """(base, twin) of one seed: LB / LN or LF / LFf (module doc) - the twin the base with only plans changed."""
    with ctx(held):
        return _pair(kind, seed, held)


def _pair(kind, seed, held=None):
    sp, rnd = _base(seed, held, multi=(kind == "LF"))
    tw = copy.deepcopy(sp)
    if kind == "LB":
        tw["plan_theirs"] = [_halt(p, rnd, held) if p.get("kind") in ("at", "nearest") else p for p in sp["plan_theirs"]]
        names = ("LB", "LN")
    else:
        (ni, nk), (fi, fk) = _near_far(sp)
        for s in (sp, tw):
            s["lord"]["near"], s["lord"]["far"] = [ni, nk], [fi, fk]
        tw["plan_theirs"] = [(_halt(p, rnd, held) if i == ni else p) for i, p in enumerate(sp["plan_theirs"])]
        names = ("LF", "LFf")
    a = _done(sp, names[0], seed, held)
    b = _done(tw, names[1], seed, held)
    b["lord"]["twin_of"] = [names[0], int(seed)]
    return a, b


def _done(sp, kind, seed, held):
    assert len(sp["mine"]) <= 8 and len(sp["theirs"]) <= 8, (len(sp["mine"]), len(sp["theirs"]))
    sp = SN._post(sp) if "lord_post" in sp else sp
    sp["limit"] = min(int(sp["limit"]), int(c()["scene_limit_s"]))
    sp.pop("end_s", None) if sp.get("end_s") and sp["end_s"] > sp["limit"] else None
    sp["lord"]["kind"] = kind
    sp["lord"]["held"] = held
    sp["lord"]["enemy_lord"] = "holds" if held == "enemy_lord" else "fights"
    # (the registry's identity: generator tactic.lord, the kind, the seed; the family = the pair's seed)
    sp.update(recipe="TL." + kind, family="TL", seed=int(seed), held=held, twin_of=None)
    sp["lord_kind"] = kind
    return sp


def set_specs(n, seed0, held=None):
    """n scenes by the quotas (config quota {LB, F, LN, L23}; pairs kept together), seeds seed0 + 10000 x part + i."""
    q = c()["quota"]
    tot = sum(q.values())
    want = {k: int(round(n * v / tot)) for k, v in q.items()}
    out = []
    for j, (part, m) in enumerate(want.items()):
        s0 = int(seed0) + 10000 * j
        if part == "LB":
            out += [pair("LB", s0 + i, held)[0] for i in range(m)]
        elif part == "LN":
            out += [pair("LB", s0 - 10000 * j + i, held)[1] for i in range(m)]     # (the twins of LB's seeds)
        elif part == "F":
            for i in range(max(1, m // 2)):
                out += list(pair("LF", s0 + i, held))
        else:
            out += [make("L2" if i % 2 == 0 else "L3", s0 + i, held) for i in range(m)]
    return out


def has_held(sp):
    """A general battle carries a held value of T0-1's axes (factions, unit) - kept out of TL-1's training."""
    hf = [list(x) for x in SN.bands("factions", "held")]
    hu = set(SN.bands("unit", "held"))
    fac = sp.get("fac") or [None, None, None]
    return [fac[1], fac[2]] in hf or bool(hu & set(sp["mine"])) or bool(hu & set(sp["theirs"]))


def general(n, seed0, sizes=None, held=False):
    """n general battles of the stage (specs.drill_general; my infantry sizes - config general_sizes, held: the held
    ones), the supported script mix only (config general_enemies: human, nearest, hold_shoot - no chain)."""
    rnd = SP.seeded(int(seed0))
    g = c()
    sz = sizes or (g["general_sizes_held"] if held else g["general_sizes"])
    hf = [list(x) for x in SN.bands("factions", "held")]
    hu = set(SN.bands("unit", "held"))
    out = []
    for _ in range(20 * int(n)):
        if len(out) == int(n):
            break
        sp = SP.drill_generals(1, rnd, sizes=sz, enemies=dict(g["general_enemies"]), limit=int(g["general_limit_s"]))[0]
        # (T0-1's held factions and held unit stay out of the training generals - review D; the held set keeps all)
        if not held and ([sp["fac"][1], sp["fac"][2]] in hf or hu & set(sp["mine"]) or hu & set(sp["theirs"])):
            continue
        out.append(sp)
    assert len(out) == int(n), f"TL-1 generals seed {seed0}: {len(out)} of {n} without held values"
    return out


def _held_map():
    """kho_wastes_01 as the held map: None - its zones are not checked to pass can_stand (module doc; T0-1's map axis
    has no held value either, scenes module doc)."""
    return None


# ------------------------------------------------------------------ the named traps (DRILL.md v1's list, core mode)
# (trap: (how it is built, what it checks on the play's lord log - lordgrp.trap_fails for the traps exam_lordgrp plays: 1, 8, 11, 19)). The crowd ones (2, 3, 9, 14)
# are [crowd] only; 6 (the melee flag flickers off while he touches) is a synthetic raw on lordtac.facts (tmp/tl1/cheap.py
# trap6: engaged = the flag OR an edge gap <= TOUCH_M), its bridge replay is not built; 13 (a bound enemy unseen) has no
# scene - the scenes' maps hide nobody - and is the code's rule (legal needs a row; an unseen enemy has none); 15 (touched
# only by our routing unit) and 16 (bound but moving faster than APPROACH_MS) are pin.pinned's own rules (hold = mine &
# ~r & m; slow) that LT reads, so every scene checks them through trap_fails' 'attack not LT's'; 20 (two tied) is the
# slot tie-break, counted by the independent LT (tmp/tl1/cheap.py lt_re ties).
TRAPS = {1: "loose 8-12 m beside him vs a bound one: never the loose one",
         4: "two bound at different distances: the nearer (F-L base)",
         5: "a nearer enemy arrives while he is engaged: no order while engaged",
         7: "his target routs while he fights, a second bound exists: an attack on it within 2 ticks of his being free",
         8: "the enemy lord fights and is bound: never his target",
         10: "the binder routs in his run-in, another bound: the other one",
         11: "the binder routs in his run-in, none other: no new attack until something is bound",
         12: "gate off: no order",
         17: "first tick in contact (mt 1): no attack on that target that tick",
         18: "running in to an issued target that stays bound: no new order",
         19: "nothing bound, an enemy near him: no order while nothing is bound"}


def trap(i, seed):
    """(spec, play options {gate_off, fights}) of trap i (TRAPS) at seed."""
    o = {"gate_off": i == 12, "fights": i == 8}
    if i == 1:
        old = c()["loose_m"]
        c()["loose_m"] = [8.0, 12.0]
        try:
            sp = make("L2", seed)
        finally:
            c()["loose_m"] = old
    elif i in (4, 18):
        sp = pair("LF", seed)[0]
    elif i in (5, 12, 17):
        sp = pair("LB", seed)[0]
        if i == 5 and len(sp["theirs"]) < 8:
            # (one more enemy `at` the anvil, starting 120 m farther: it comes while he fights)
            mz = sp["mine_zone"]
            ei, k = sp["lord"]["ats"][0]
            ex, ez, eb = sp["places_theirs"][ei]
            gs, gf = SP.local(mz, ex, ez)
            x, z = SP.world(mz, gs, gf + 120.0)
            if SN.can_stand(sp["map"], x, z, eb):
                sp["theirs"] = list(sp["theirs"]) + [sp["theirs"][ei]]
                sp["worn"]["theirs"] = list(sp["worn"]["theirs"]) + [None]
                sp["places_theirs"] = list(sp["places_theirs"]) + [(x, z, eb)]
                sp["plan_theirs"] = list(sp["plan_theirs"]) + [{"kind": "at", "k": k, "run": True}]
    elif i == 7:
        sp = pair("LF", seed)[0]
        ni = sp["lord"]["near"][0]
        sp["worn"]["theirs"] = list(sp["worn"]["theirs"])
        sp["worn"]["theirs"][ni] = 0.3
    elif i == 8:
        sp = pair("LB", seed)[0]
        mz = sp["mine_zone"]
        ei, k = sp["lord"]["ats"][0]
        ex, ez, eb = sp["places_theirs"][ei]
        gs, gf = SP.local(mz, ex, ez)
        x, z = SP.world(mz, gs, gf + 15.0)          # (15 m behind the anvil's enemy: he follows it in and fights)
        if SN.can_stand(sp["map"], x, z, eb):
            sp["lords"] = {**sp["lords"], 2: (float(x), float(z), float(eb))}
    elif i == 10:
        sp = make("L3", next(x for x in range(seed, seed + 50) if _l3_multi(x)))
    elif i == 11:
        sp = make("L3", next(x for x in range(seed, seed + 50) if not _l3_multi(x)))
    elif i == 19:
        sp = make("L2", seed)
        rnd = random.Random(seed * 31 + 7)
        sp["plan_theirs"] = [_halt(p, rnd, None) if p.get("kind") in ("at", "nearest") else p for p in sp["plan_theirs"]]
    else:
        raise KeyError(f"trap {i}: not a scene trap (module doc)")
    sp["lord"]["trap"] = int(i)
    sp["recipe"] = f"TL.T{i}"
    sp["lord_kind"] = f"T{i}"
    return sp, o
