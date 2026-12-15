"""The battle as text for an LLM (host python): the measures table, the events, the groups (the chain), and the
character map (ascii_frames, the exam's variant B).

lat / fwd are metres against our infantry line at the start (events.Facts.rel): lat + = our right, fwd + = towards the
enemy. Times are battle seconds.
"""
import math
import re

import numpy as np

from game.vision import events as E
from game.vision.record import ROLE_CODE

S = E.short


def tokens(text):
    """A rough count of Claude's text tokens (no tokenizer here): words ~4 letters a token, digits ~3 a token, every
    other symbol one token, runs of one symbol ~4 a token. Checked against nothing exact - an estimate."""
    n = 0
    for m in re.finditer(r"[A-Za-z]+|[А-Яа-яЁё]+|\d+|(.)\1{2,}|\S", text):
        s = m.group(0)
        if s[0].isdigit():
            n += math.ceil(len(s) / 3)
        elif s[0].isalpha():
            n += math.ceil(len(s) / (4 if s.isascii() else 2.5))
        elif len(s) > 2:
            n += math.ceil(len(s) / 4)
        else:
            n += 1
    return n


def _t(v):
    return "-" if v is None else str(v)


def _rout(fx, n):
    """The second the unit routed or died (a rout flagged only in the last frame counts: the army's collapse)."""
    s, T = fx.rout.get(n), fx.B.t[-1]
    return s if s is not None and (s < T or (fx.B.frames[-1].get(n) or {}).get("r")) else None


def _r(fx, n):
    s = _rout(fx, n)
    return "end" if s is not None and s >= fx.B.t[-1] else _t(s)


def header(fx):
    B = fx.B
    T, F = B.t[-1], B.frames
    men = [round(100 * sum((F[-1].get(n) or {}).get("men", 0) for n in S_) / max(1, sum(F[0][n]["men"] for n in S_)))
           for S_ in (fx.own, fx.en)]
    win = {B.own: "OURS", 0: "DRAW", None: "none"}.get(B.winner, "ENEMY")
    ro = [sum(1 for n in S_ if _rout(fx, n) is not None) for S_ in (fx.own, fx.en)]
    return [f"BATTLE {B.name} ({B.kind}, map {B.map or 'flat'}): end {T}s, winner {win}; men left ours {men[0]}% "
            f"enemy {men[1]}%; routed/dead ours {ro[0]}/{len(fx.own)}, enemy {ro[1]}/{len(fx.en)}",
            f"axes: lat + = our right, fwd + = toward enemy, m from our start infantry line (front {fx.line_lat[0]:.0f}.."
            f"{fx.line_lat[1]:+.0f}); roles L lord S sniper A art M missile F fast X monster I inf"]


def ground_text(fx):
    """Heights at the start: our infantry, the enemy, the lowest ground on the way between their middles."""
    B = fx.B
    if not B.map:
        return ["GROUND flat (no captured map)"]
    f = B.frames[0]
    own = [f[n] for n in fx.own if B.role[n] == "inf"] or [f[n] for n in fx.own]
    en = [f[n] for n in fx.en]
    mo = [sum(u[k] for u in own) / len(own) for k in ("x", "z")]
    me = [sum(u[k] for u in en) / len(en) for k in ("x", "z")]
    ho = float(np.median([_h(fx, u["x"], u["z"]) for u in own]))
    he = float(np.median([_h(fx, u["x"], u["z"]) for u in en]))
    way = [_h(fx, mo[0] + (me[0] - mo[0]) * k / 40, mo[1] + (me[1] - mo[1]) * k / 40) for k in range(41)]
    lo = min(way)
    return [f"GROUND at start: enemy {he - ho:+.0f} m against our infantry; lowest between {lo - ho:+.0f} m at "
            f"{100 * way.index(lo) / 40:.0f}% of the way to the enemy"]


def seen(fx, u, v=100.0, muzzle=1.5, aim=0.8):
    """Share of the ground 120-240 m ahead of the unit (+-100 m across, the enemy's side of the view) that a low-arc
    bullet (v m/s, from muzzle m over the ground to aim m over it) reaches without hitting the ground (the snipers'
    'behind a hill' check of tmp/old-build/diag_forest/render.py)."""
    B = fx.B
    if not B.map:
        return 1.0
    _ground(B.map)
    _, _, h, x0, z0, step = _G[B.map]

    def hh(x, z):
        iz = np.clip(np.round((z - z0) / step).astype(int), 0, h.shape[0] - 1)
        ix = np.clip(np.round((x - x0) / step).astype(int), 0, h.shape[1] - 1)
        return h[iz, ix]
    ok = n = 0
    g = 9.81
    for ahead in (120, 180, 240):
        for side in range(-100, 101, 25):
            tx = u["x"] + ahead * B.fwd[0] + side * B.rgt[0]
            tz = u["z"] + ahead * B.fwd[1] + side * B.rgt[1]
            L = math.hypot(tx - u["x"], tz - u["z"])
            y0 = float(hh(np.array(u["x"]), np.array(u["z"]))) + muzzle
            dh = float(hh(np.array(tx), np.array(tz))) + aim - y0
            A = g * L * L / (2 * v * v)
            tan = (L - math.sqrt(max(L * L - 4 * A * (A + dh), 0))) / (2 * A)
            k = np.linspace(0.02, 0.995, 120)
            xs = L * k
            y = y0 + tan * xs - g * (1 + tan * tan) / (2 * v * v) * xs * xs
            ok += not bool((hh(u["x"] + (tx - u["x"]) * k, u["z"] + (tz - u["z"]) * k) > y).any())
            n += 1
    return ok / n


def own_table(fx):
    B, F, T = fx.B, fx.B.frames, fx.B.t[-1]
    out = ["OURS name role | start lat,fwd forest% height | shots 0-60/0-150/all | melee | rout | orders/min | walk m",
           "(snipers: 'sees N%' - ground 120-240 m ahead their low-arc bullet reaches over the terrain)"]
    lv = _heights(fx)
    for n in sorted(fx.own, key=lambda n: fx.rel(F[0][n])[0]):
        u = F[0][n]
        la, fw = fx.rel(u)
        sh = fx.shots[n]
        o = fx.orders.get(n, [0, 1])
        shots = f"{_t(sh[60])}/{_t(sh[150])}/{_t(sh[T])}" if B.pp[n].get("missile") else "-"
        if B.role[n] == "sn":
            shots = f"sees {100 * seen(fx, u):.0f}% | " + shots
        out.append(f"{S(n)} {ROLE_CODE[B.role[n]]} | {la:+.0f},{fw:+.0f} f{_forest(fx, n, u)} h{lv[n]:+.0f} | {shots} | "
                   f"{_t(fx.melee.get(n))} | {_r(fx, n)} | {60 * o[0] / max(o[1], 1):.0f} | {fx.walk.get(n, 0):.0f}")
    return out


def enemy_table(fx):
    """The enemy's snipers, artillery, fast units, monsters and lord one a row; the rest a row a role."""
    B, F, T = fx.B, fx.B.frames, fx.B.t[-1]
    out = ["ENEMY name role | start lat,fwd | shots 0-150/all | melee | rout | men start>end"]
    rest = {}
    for n in sorted(fx.en, key=lambda n: fx.rel(F[0][n])[0]):
        r = B.role[n]
        if r in ("inf", "sh"):
            rest.setdefault(r, []).append(n)
            continue
        la, fw = fx.rel(F[0][n])
        sh = fx.shots[n]
        shots = f"{_t(sh[150])}/{_t(sh[T])}" if B.pp[n].get("missile") else "-"
        out.append(f"{S(n)} {ROLE_CODE[r]} | {la:+.0f},{fw:+.0f} | {shots} | {_t(fx.melee.get(n))} | "
                   f"{_r(fx, n)} | {F[0][n]['men']}>{(F[-1].get(n) or {}).get('men', 0)}")
    for r, ns in rest.items():
        lat = [fx.rel(F[0][n])[0] for n in ns]
        mel = [fx.melee[n] for n in ns if n in fx.melee]
        ro = [_rout(fx, n) for n in ns if _rout(fx, n) is not None]
        m0 = sum(F[0][n]["men"] for n in ns)
        m1 = sum((F[-1].get(n) or {}).get("men", 0) for n in ns)
        shots = f" shots 0-150 {sum(fx.shots[n][150] or 0 for n in ns)}" if r == "sh" else ""
        out.append(f"{ROLE_CODE[r]} x{len(ns)} lat {min(lat):+.0f}..{max(lat):+.0f}{shots}; first melee {_t(min(mel) if mel else None)}; "
                   f"routed {len(ro)}" + (f" first {min(ro)}" if ro else "") + f"; men {m0}>{m1}")
    return out


def events_text(fx):
    B, F, T = fx.B, fx.B.frames, fx.B.t[-1]
    out = ["EVENTS"]
    if fx.contact is not None:
        i = B.at(fx.contact)
        who = [n for n in fx.own if (F[i].get(n) or {}).get("m")]
        out.append(f"{fx.contact} contact: " + ", ".join(f"{S(a)} vs {S((F[i].get(a) or {}).get('t') or '?')}" for a in who))
    for s, n, m in fx.fast_first:
        la, fw = fx.rel(F[B.at(s)][n])
        v = F[B.at(s - 30)].get(m)
        came = f"; it was at {fx.rel(v)[0]:+.0f},{fx.rel(v)[1]:+.0f} 30 s before ({fx.flank(fx.rel(v)[0])})" if v else ""
        out.append(f"{s} FAST {S(m)} reaches our {ROLE_CODE[B.role[n]]} {S(n)} at lat {la:+.0f} ({fx.flank(la)}) "
                   f"fwd {fw:+.0f}{came}")
    for n in fx.own:
        if B.role[n] == "lord" and n in fx.melee:
            out.append(f"{fx.melee[n]} our lord in melee ({sum(1 for f in F if (f.get(n) or {}).get('m'))} s in all)")
    for side, S_, k in (("our", fx.own, 12), ("enemy", fx.en, 8)):
        rr = sorted((_rout(fx, n), n) for n in S_ if _rout(fx, n) is not None)
        early = [(s, n) for s, n in rr if s < T]
        last = len(rr) - len(early)
        out.append(f"{side} routs: " + (", ".join(f"{s} {S(n)}" for s, n in early[:k]) or "none before the end")
                   + (f" ... ({len(early)} in all)" if len(early) > k else "")
                   + (f"; {last} more only at the end ({T}s, the army's collapse)" if last else ""))
    mv = []
    for n in fx.own:                                              # where the routing went in their first 20 s
        s = _rout(fx, n)
        if s is None or s >= T or fx.dead.get(n) == s:
            continue
        a, b = F[B.at(s)].get(n), F[B.at(s + 20)].get(n)
        if B.alive(a) and B.alive(b):
            mv.append((fx.rel(b)[0] - fx.rel(a)[0], fx.rel(b)[1] - fx.rel(a)[1]))
    if mv:
        out.append(f"our routing units, first 20 s: {sum(1 for x in mv if x[1] < -10)} of {len(mv)} went back; mean "
                   f"fwd {sum(x[1] for x in mv) / len(mv):+.0f} m, sideways {sum(abs(x[0]) for x in mv) / len(mv):.0f} m")
    return out


def line_text(fx):
    B, T = fx.B, fx.B.t[-1]
    out = ["LINE front row = all but artillery within 40 m of the infantry's median fwd"]
    for s in sorted({0, fx.contact or 0, (fx.contact or 0) + 30}):
        if s > T:
            continue
        i = B.at(s)
        g, row = fx.gaps(i), fx.row(i)
        out.append(f"{s}s {len(row)} units lat {row[0][0]:+.0f}..{row[-1][0]:+.0f}; holes >{fx.gap_m:.0f} m: "
                   + ("; ".join(f"{w} m at lat {la:+d} ({fx.flank(la)}) {S(a)}|{S(b)}" for w, la, a, b in g) or "none")
                   if row else f"{s}s no front row")
    if fx.contact is not None:
        tr, n_ = fx.turned(B.at(fx.contact))
        out.append(f"{fx.contact}s facing: {len(tr)} of {n_} standing units turned >45 deg off their nearest enemy"
                   + (": " + " ".join(f"{S(n)} {d}" for n, d in tr[:8]) + (" ..." if len(tr) > 8 else "") if tr else ""))
    adv = [f"{s}s {fx.line_fwd(B.at(s)):+.0f}" for s in (30, 60, 120, 180) if s <= T and fx.line_fwd(B.at(s)) is not None]
    out.append("infantry line fwd: " + ", ".join(adv))
    c, by = fx.churn()
    out.append(f"ORDERS new per unit-minute (target change or point >8 m): {c} (" +
               ", ".join(f"{k} {v}" for k, v in by.items()) + "); a calm human ~1")
    return out


def groups_text(fx):
    B = fx.B
    if not B.groups:
        return ["GROUPS: none recorded (not the chain)"]
    verbs = {}
    for _, gs in B.groups:
        for g in gs:
            verbs[g["verb"]] = verbs.get(g["verb"], 0) + 1
    zm = fx.zone_moves()
    rf = sum(g.get("reformed", 0) for _, gs in B.groups for g in gs)
    in_h, in_raw = fx.inside_honest()
    in_str = f"{in_h} (raw {in_raw})" if in_h is not None else str(in_raw)
    out = [f"GROUPS (decided every 15 s, {len(B.groups)} decisions): verbs {verbs}; "
           f"zone moves {zm['zone_moves']}, rollups {zm['rollups']} (raw moved {zm['zone_moved_raw']}), "
           f"re-formed {rf}x; our units inside their areas {in_str}"]
    for g in B.groups[0][1]:
        la, fw = fx.rel({"x": g["cx"], "z": g["cz"]})
        out.append(f" g{g['g']} {g['verb']} zone {la:+.0f},{fw:+.0f}: " + " ".join(S(n) for n in g["units"]))
    return out


def _corridors_18m(fx):
    """1 if front row at t=0 and t=60 both have >= 2 gaps in 16..22 m, else 0."""
    B = fx.B
    T = B.t[-1]
    for i in (0, B.at(min(60, T))):
        r = fx.row(i)
        c = sum(1 for (l1, _, _, w1), (l2, _, _, w2) in zip(r, r[1:])
                if 16.0 <= (l2 - w2 / 2.0) - (l1 + w1 / 2.0) <= 22.0)
        if c < 2:
            return 0
    return 1


def _plan_sig(fx, h_item, zm):
    """Plan signature check (#8) from battle_plan (chain.start or deploy)."""
    B, F, T = fx.B, fx.B.frames, fx.B.t
    bp = B.plan if isinstance(B.plan, dict) else None
    pname = (bp or {}).get("plan_name")
    if not pname:
        return None
    checks = {}
    corridors = _corridors_18m(fx)
    en_routs = [s for n in fx.en if (s := _rout(fx, n)) is not None]
    t_en_rout = min(en_routs) if en_routs else None
    ru_secs = [op.get("sec") for op in B.op_notes
               if isinstance(op, dict) and op.get("exec_ptr") == "ROLL_UP_FLANK" and op.get("sec") is not None]
    rollup_ok = (not ru_secs) or (t_en_rout is not None and min(ru_secs) >= t_en_rout)
    C = fx.contact
    t_lim = C if C is not None else T[-1]
    passed = [rollup_ok]
    profile_checked = False

    if pname.startswith("OBLIQUE"):
        r0 = fx.row(0)
        if len(r0) >= 2:
            mid_lat = float(np.median([x[0] for x in r0]))
            left = [x for x in r0 if x[0] < mid_lat]
            right = [x for x in r0 if x[0] >= mid_lat]
            if not left or not right:
                h = len(r0) // 2
                left, right = r0[:h], r0[h:]
            l_fwd = float(np.median([x[1] for x in left]))
            r_fwd = float(np.median([x[1] for x in right]))
            s_is_left = l_fwd >= r_fwd
            s_names = {x[2] for x in (left if s_is_left else right)}
            r_names = {x[2] for x in (right if s_is_left else left)}
            on_s = (lambda la: la < mid_lat) if s_is_left else (lambda la: la >= mid_lat)
            if C is not None:
                fc = F[B.at(C)]
                s_f = [fx.rel(fc[n])[1] for n in s_names if fx.live(fc.get(n))]
                r_f = [fx.rel(fc[n])[1] for n in r_names if fx.live(fc.get(n))]
                if s_f and r_f:
                    gap_sr = round(float(np.median(s_f) - np.median(r_f)), 1)
                    checks["refused_back"] = gap_sr
                    passed.append(gap_sr >= 30.0)
                    profile_checked = True
                w_melee = [n for n in fx.own if n in fx.melee and C <= fx.melee[n] <= C + 30]
                if w_melee:
                    sh_s = sum(1 for n in w_melee
                               if n in F[B.at(fx.melee[n])] and on_s(fx.rel(F[B.at(fx.melee[n])][n])[0])) / len(w_melee)
                    checks["strike_contact"] = round(sh_s, 2)
                    passed.append(sh_s >= 0.7)
                    profile_checked = True
            s_en_routs = [s for n in fx.en if (s := _rout(fx, n)) is not None
                          and n in F[B.at(s)] and on_s(fx.rel(F[B.at(s)][n])[0])]
            t_s_rout = min(s_en_routs) if s_en_routs else None
            ru_wing = (zm["rollups"] <= 3) and ((not ru_secs) or (t_s_rout is not None and min(ru_secs) >= t_s_rout))
            checks["oblique_rollup"] = ru_wing
            passed.append(ru_wing)
            profile_checked = True
    elif pname.startswith("REVERSE_SLOPE"):
        cxy = bp.get("crest_xy")
        if cxy is not None and len(cxy) >= 2:
            cf = fx.rel({"x": cxy[0], "z": cxy[1]})[1]
            ok_c = tot_c = 0
            t_e40 = t_up = prev_lf = None
            was_behind = False
            for i, s in enumerate(T):
                lf = fx.line_fwd(i)
                f = F[i]
                en_f = [fx.rel(f[m])[1] for m in fx.en if fx.live(f.get(m))]
                if t_e40 is None and any(ef <= cf + 40.0 for ef in en_f):
                    t_e40 = s
                if t_e40 is None and lf is not None and lf < cf - 5.0:
                    was_behind = True
                if (t_up is None and t_e40 is not None and was_behind and s >= t_e40
                        and prev_lf is not None and prev_lf < cf - 5.0
                        and lf is not None and lf >= cf - 5.0):
                    t_up = s
                if lf is not None:
                    prev_lf = lf
                if s <= t_lim and lf is not None and en_f:
                    own_p = [f[n] for n in fx.own if B.role[n] == "inf" and fx.live(f.get(n))]
                    en_p = [f[m] for m in fx.en if fx.live(f.get(m))]
                    if own_p and en_p:
                        dmin = min(math.hypot(u["x"] - v["x"], u["z"] - v["z"]) for u in own_p for v in en_p)
                        if dmin > 80.0:
                            tot_c += 1
                            ok_c += (15.0 <= (cf - lf) <= 35.0)
            if tot_c:
                sh = round(ok_c / tot_c, 2)
                checks["behind_crest"] = sh
                passed.append(sh >= 0.8)
                profile_checked = True
            if t_e40 is not None:
                push_ok = t_up is not None and 0 <= (t_up - t_e40) <= 15
                checks["crest_push"] = push_ok
                passed.append(push_ok)
                profile_checked = True
        if h_item and h_item.get("dh") is not None:
            dh_ok = h_item["dh"] >= 2.0
            checks["dh_plus2"] = dh_ok
            passed.append(dh_ok)
            profile_checked = True
    elif pname in ("ADVANCE_RIDGE", "CLOSE_TO_MIDRANGE", "ASSAULT"):
        grps = bp.get("groups") or {}
        g0 = set(grps.get("infantry") or [n for n in fx.own if B.role[n] == "inf"])
        g2 = set(grps.get("ranged") or [n for n in fx.own if B.role[n] in ("sh", "sn")])
        ok_c = tot_c = 0
        for i, s in enumerate(T):
            if C is not None and s >= C:
                break
            f = F[i]
            f0 = [fx.rel(f[n])[1] for n in g0 if fx.live(f.get(n))]
            f2 = [fx.rel(f[n])[1] for n in g2 if fx.live(f.get(n))]
            if f0 and f2:
                tot_c += 1
                med0, p10_0 = float(np.median(f0)), float(np.percentile(f0, 10))
                med2 = float(np.median(f2))
                ok_c += (med2 <= med0 and (p10_0 - med2) <= 70.0)
        coh = round(ok_c / tot_c, 2) if tot_c else 1.0
        checks["cohesion"] = coh
        passed.append(coh >= 0.9)
        profile_checked = True
        if h_item and h_item.get("pit") is not None:
            pit8 = h_item["pit"] >= -8.0
            checks["pit8"] = pit8
            passed.append(pit8)
    elif pname.startswith("HOLD_CREST"):
        cxy = bp.get("crest_xy")
        if cxy is not None and len(cxy) >= 2:
            cf = fx.rel({"x": cxy[0], "z": cxy[1]})[1]
            ok_c = tot_c = 0
            for i, s in enumerate(T):
                if s > t_lim:
                    break
                lf = fx.line_fwd(i)
                if lf is not None:
                    tot_c += 1
                    ok_c += (abs(lf - cf) <= 15.0)
            if tot_c:
                sh = round(ok_c / tot_c, 2)
                checks["hold_crest"] = sh
                passed.append(sh >= 0.8)
                profile_checked = True
    elif pname.startswith("KILLZONE"):
        checks["corridors_18m"] = bool(corridors)
        passed.append(bool(corridors))
        profile_checked = True

    checks["rollup_after_rout"] = rollup_ok
    if not all(passed):
        plan_ok = False
    elif not profile_checked:
        checks["profile_checked"] = False
        plan_ok = None
    else:
        plan_ok = True
    return {"ok": plan_ok, "plan_name": pname, "corridors_18m": corridors, "checks": checks}


def scorecard(fx):
    """Honest 10-point battle scorecard dict (n/a items excluded from denominator)."""
    B, F, T = fx.B, fx.B.frames, fx.B.t
    na = []

    # 1 line
    holes = fx.line_holes()
    it_line = {"ok": len(holes) == 0, "v": len(holes), "holes": holes}

    # 2 early_fire
    fl = fx.fire_lag()
    if fl is None:
        it_fire = {"ok": None}
        na.append("early_fire")
    else:
        it_fire = {"ok": fl["share"] >= 0.8, **fl}

    # 3 apm
    apm = fx.apm()
    it_apm = {"ok": apm["all"] <= E.APM_ALL and apm["sh"] <= E.APM_SH, **apm}

    # 4 inside
    in_h, in_raw = fx.inside_honest()
    if in_h is None:
        it_inside = {"ok": None}
        na.append("inside")
    else:
        it_inside = {"ok": in_h >= E.INSIDE_MIN, "share": in_h, "raw": in_raw}

    # 5 height
    if not B.map:
        it_height = {"ok": None}
        na.append("height")
    else:
        dh = None
        if fx.contact is not None:
            fc = F[B.at(fx.contact)]
            own_m = [fc[n] for n in fx.own if fx.live(fc.get(n)) and fc[n].get("m")]
            en_m = [fc[u["t"]] for u in own_m
                    if u.get("t") and u["t"] in fc and B.side.get(u["t"]) != B.own and B.alive(fc[u["t"]])]
            if not en_m and own_m:
                en_m = [fc[m] for m in fx.en if B.alive(fc.get(m)) and fc[m].get("m")
                        and any(math.hypot(fc[m]["x"] - u["x"], fc[m]["z"] - u["z"]) <= 30.0 for u in own_m)]
            if own_m and en_m:
                dh = round(float(np.median([_h(fx, u["x"], u["z"]) for u in own_m])) -
                           float(np.median([_h(fx, v["x"], v["z"]) for v in en_m])), 1) + 0.0
        inf0 = [_h(fx, F[0][n]["x"], F[0][n]["z"]) for n in fx.own if B.role[n] == "inf" and n in F[0]]
        if not inf0:
            inf0 = [_h(fx, F[0][n]["x"], F[0][n]["z"]) for n in fx.own if n in F[0]]
        base0 = float(np.median(inf0)) if inf0 else 0.0
        t_lim = fx.contact if fx.contact is not None else T[-1]
        pit = 0.0
        for i, s in enumerate(T):
            if s > t_lim:
                break
            hs = [_h(fx, F[i][n]["x"], F[i][n]["z"]) for n in fx.own if B.role[n] == "inf" and fx.live(F[i].get(n))]
            if hs:
                pit = min(pit, float(np.median(hs)) - base0)
        pit = round(pit, 1) + 0.0
        it_height = {"ok": (dh is None or dh >= E.DH_MIN) and pit >= E.PIT_M, "dh": dh, "pit": pit}

    # 6 fast
    it_fast = {"ok": len(fx.fast_first) <= 1, "n": len(fx.fast_first),
               "hits": [[s, S(n), S(m)] for s, n, m in fx.fast_first]}

    # 7 facing
    fb = fx.facing_back()
    it_facing = {"ok": fb["back_pct"] <= E.BACK_PCT, **fb}

    # 8 plan
    ps = _plan_sig(fx, it_height if it_height["ok"] is not None else None, apm)
    if ps is None:
        it_plan = {"ok": None}
        na.append("plan")
    else:
        it_plan = ps
        if ps.get("ok") is None:
            na.append("plan")
        elif not ps["plan_name"].startswith("KILLZONE"):
            na.append("plan.corridors")

    # 9 lord
    ls = fx.lord_solo()
    if ls is None:
        it_lord = {"ok": None}
        na.append("lord")
    else:
        it_lord = {"ok": ls["routed"] is None and ls["solo_s"] <= E.LORD_SOLO_S, **ls}

    # 10 melee_reorders
    mr = fx.melee_reorders()
    if mr is None:
        it_mr = {"ok": None}
        na.append("melee_reorders")
    else:
        it_mr = {"ok": mr["n"] == 0, **mr}

    items = {
        "line": it_line, "early_fire": it_fire, "apm": it_apm, "inside": it_inside, "height": it_height,
        "fast": it_fast, "facing": it_facing, "plan": it_plan, "lord": it_lord, "melee_reorders": it_mr,
    }
    score = sum(1 for v in items.values() if v.get("ok") is True)
    of = sum(1 for v in items.values() if v.get("ok") is not None)
    return {
        "battle": B.name,
        "plan": (B.plan or {}).get("plan_name") if isinstance(B.plan, dict) else None,
        "score": score,
        "of": of,
        "na": na,
        "items": items,
    }


def score_text(sc):
    """5-line human/LLM summary header for the 10-point scorecard."""
    it = sc["items"]
    st = lambda v: "n/a" if v.get("ok") is None else ("ok" if v["ok"] else "FAIL")
    na_s = f" (n/a {', '.join(sc['na'])})" if sc["na"] else ""
    l1 = f"SCORE {sc['score']}/{sc['of']}{na_s} | plan {sc['plan'] or 'none'} | battle {sc['battle']}"

    # line 2: 1 line | 2 fire | 3 apm
    ln = it["line"]
    s1 = f"1 line {st(ln)} {ln['v']} holes"
    fi = it["early_fire"]
    if fi["ok"] is None:
        s2 = "2 fire n/a"
    else:
        lt = ", ".join(f"{u} {'never' if d is None else f'+{d}s'}" for u, d in list(fi["late"].items())[:4])
        s2 = f"2 fire {fi['n_ok']}/{fi['n']} <={E.FIRE_LAG_S}s {st(fi)}" + (f" (late {lt})" if lt else "")
    ap = it["apm"]
    src_tag = f" [{ap['src']}]" if ap["src"] != "companion" else ""
    s3 = (f"3 apm {ap['all']} all {ap['sh']} sh{src_tag} {st(ap)} "
          f"(zone {ap['zone_moves']}, rollup {ap['rollups']}, raw {ap['zone_moved_raw']})")
    l2 = f"{s1} | {s2} | {s3}"

    # line 3: 4 inside | 5 height | 6 fast
    ins = it["inside"]
    s4 = "4 inside n/a" if ins["ok"] is None else f"4 inside {ins['share']} (raw {ins['raw']}) {st(ins)}"
    ht = it["height"]
    if ht["ok"] is None:
        s5 = "5 height n/a"
    else:
        dh_s = "dh n/a" if ht["dh"] is None else f"dh {ht['dh']:+.1f} {'ok' if ht['dh'] >= E.DH_MIN else 'FAIL'}"
        pit_s = f"pit {ht['pit']:+.1f} m {'ok' if ht['pit'] >= E.PIT_M else 'FAIL'}"
        s5 = f"5 height {dh_s}, {pit_s}"
    fa = it["fast"]
    s6 = f"6 fast {fa['n']} reached shooters {st(fa)}"
    l3 = f"{s4} | {s5} | {s6}"

    # line 4: 7 facing | 9 lord | 10 melee_reorders
    fc = it["facing"]
    w_s = f" ({' '.join(fc['worst'])})" if fc["worst"] else ""
    s7 = f"7 facing back {fc['back_pct']}% {st(fc)}{w_s}"
    lo = it["lord"]
    if lo["ok"] is None:
        s9 = "9 lord n/a"
    else:
        r_s = f" routed {lo['routed']}s" if lo["routed"] is not None else ""
        s9 = f"9 lord {st(lo)}{r_s} solo {lo['solo_s']:g} s"
    mr = it["melee_reorders"]
    if mr["ok"] is None:
        s10 = "10 melee re-orders n/a"
    else:
        by_s = " ".join(f"{k} {v}" for k, v in mr["by"].items() if v)
        s10 = f"10 melee re-orders {mr['n']} {st(mr)}" + (f" ({by_s})" if by_s else "")
    l4 = f"{s7} | {s9} | {s10}"

    # line 5: 8 plan
    pl = it["plan"]
    if pl["ok"] is None:
        l5 = f"8 plan {pl['plan_name']} n/a (unchecked)" if pl.get("plan_name") else "8 plan n/a"
    else:
        parts = []
        for k, v in pl["checks"].items():
            if k == "rollup_after_rout":
                parts.append("rollup after rout ok" if v else "rollup before rout FAIL")
            elif k == "pit8":
                parts.append("pit-8 ok" if v else "pit-8 FAIL")
            elif isinstance(v, bool):
                parts.append(f"{k} {'ok' if v else 'FAIL'}")
            else:
                ok_k = (v >= 0.9 if k == "cohesion" else
                        v >= 30.0 if k == "refused_back" else
                        v >= 0.7 if k == "strike_contact" else v >= 0.8)
                parts.append(f"{k} {v} {'ok' if ok_k else 'FAIL'}")
        l5 = f"8 plan {pl['plan_name']}: " + "; ".join(parts)

    return "\n".join([l1, l2, l3, l4, l5])


def table(fx, sc=None):
    """The measures and the events (~1.6-2 k tokens): scorecard, ground, ours, the enemy, events, line, orders, groups."""
    sc = scorecard(fx) if sc is None else sc
    return "\n".join([score_text(sc)] + header(fx) + ground_text(fx) + own_table(fx) + enemy_table(fx) +
                     events_text(fx) + line_text(fx) + groups_text(fx))


def _forest(fx, n, u):
    """Forest share of the unit's box at the start, % (sim/maps ground)."""
    B = fx.B
    if not B.map:
        return 0
    g, names = _ground(B.map)
    if "forest" not in names:
        return 0
    _, _, h, x0, z0, step = _G[B.map]
    if g.shape != h.shape:
        return 0
    code = names.index("forest")
    fr, dp = B.dims(n, u)
    b = math.radians(u.get("b") or 0)
    k = tot = 0
    for a in np.linspace(-fr / 2, fr / 2, 7):
        for c in np.linspace(-dp / 2, dp / 2, 4):
            x = u["x"] + a * math.cos(b) + c * math.sin(b)
            z = u["z"] - a * math.sin(b) + c * math.cos(b)
            iz, ix = _grid_idx(x, z, g.shape, x0, z0, step)
            k += g[iz, ix] == code
            tot += 1
    return round(100 * k / tot)


_G = {}


def _grid_idx(x, z, shape, x0, z0, step):
    iz = min(max(int(round((z - z0) / step)), 0), shape[0] - 1)
    ix = min(max(int(round((x - x0) / step)), 0), shape[1] - 1)
    return iz, ix


def _ground(name):
    if name not in _G:
        import json

        from sim.maps import MAPS
        d = np.load(MAPS / name / "heights.npz")
        names = json.loads((MAPS / name / "meta.json").read_text(encoding="utf-8")).get("ground_names") or []
        h = d["height"]
        g = d["ground"] if "ground" in d.files else np.zeros((1, 1), int)
        x0 = float(d["x0"]) if "x0" in d.files else -512.0
        z0 = float(d["z0"]) if "z0" in d.files else -512.0
        step = float(d["step"]) if "step" in d.files else 1.0
        _G[name] = (g, names, h, x0, z0, step)
    return _G[name][:2]


def _h(fx, x, z):
    """Terrain height at world point (x, z), m (0.0 if no captured map)."""
    B = fx.B
    if not B.map:
        return 0.0
    _ground(B.map)
    _, _, h, x0, z0, step = _G[B.map]
    iz, ix = _grid_idx(x, z, h.shape, x0, z0, step)
    return float(h[iz, ix])


def _heights(fx):
    """{unit: height at the start - the infantry's median height, m}."""
    B = fx.B
    if not B.map:
        return {n: 0 for n in B.role}
    base = float(np.median([_h(fx, B.frames[0][n]["x"], B.frames[0][n]["z"])
                            for n in fx.own if B.role[n] == "inf"] or [0]))
    return {n: _h(fx, B.frames[0][n]["x"], B.frames[0][n]["z"]) - base for n in B.role if n in B.frames[0]}


def ascii_frames(fx, frames, cols=48, rows=18):
    """Character maps of the chosen frames (one crop): terrain '.' plain, '^' high (top quarter), '_' low (bottom
    quarter), 'T' forest, '#' cannot stand; ours upper case by role (I inf, S, M, A, F, X, L), the enemy lower case;
    in melee: ours '*', enemy '+'; routing: ours '!', enemy '?'; a group's zone (the chain) its digit."""
    from game.vision import draw
    B = fx.B
    l0, l1, f0, f1 = draw.crop(fx, [s for s, _ in frames])
    cw, rh = (l1 - l0) / cols, (f1 - f0) / rows
    base = [["."] * cols for _ in range(rows)]
    if B.map:
        g, names = _ground(B.map)
        _, _, h, x0, z0, step = _G[B.map]
        forest_code = names.index("forest") if "forest" in names else None
        has_ground = (g.shape == h.shape)
        hs = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                la, fw = l0 + (c + 0.5) * cw, f1 - (r + 0.5) * rh
                x, z = la * B.rgt[0] + fw * B.fwd[0], la * B.rgt[1] + fw * B.fwd[1]
                iz, ix = _grid_idx(x, z, h.shape, x0, z0, step)
                hs[r, c] = h[iz, ix]
                if forest_code is not None and has_ground and g[iz, ix] == forest_code:
                    base[r][c] = "T"
        q1, q3 = np.percentile(hs, 25), np.percentile(hs, 75)
        for r in range(rows):
            for c in range(cols):
                if base[r][c] == ".":
                    base[r][c] = "^" if hs[r, c] >= q3 else ("_" if hs[r, c] <= q1 else ".")
    out = [f"MAP {B.name}: {cols}x{rows} chars, 1 char = {cw:.0f} m across x {rh:.0f} m deep; top = toward enemy, "
           f"left = our left; '.' plain '^' high '_' low 'T' forest; ours UPPER (I S M A F X L), enemy lower; "
           f"melee ours '*' enemy '+'; routing ours '!' enemy '?'; digit = a group's zone"]
    for sec, labels in frames:
        grid = [row[:] for row in base]
        f = B.frames[B.at(sec)]
        gs = [g for t, g in B.groups if t <= sec]
        if gs:
            for g in gs[-1]:
                la, fw = B.view(g["cx"], g["cz"])
                c, r = int((la - l0) / cw), int((f1 - fw) / rh)
                if 0 <= r < rows and 0 <= c < cols:
                    grid[r][c] = str(g["g"] % 10)
        for n, u in f.items():
            if not B.alive(u):
                continue
            own = B.side[n] == B.own
            ch = ROLE_CODE[B.role[n]]
            ch = ch if own else ch.lower()
            if u.get("r"):
                ch = "!" if own else "?"
            elif u.get("m"):
                ch = "*" if own else "+"
            la, fw = B.view(u["x"], u["z"])
            wid = B.dims(n, u)[0]
            k = max(1, int(round(wid / cw)))
            c0, r = int((la - l0) / cw - k / 2 + 0.5), int((f1 - fw) / rh)
            if 0 <= r < rows:
                for c in range(c0, c0 + k):
                    if 0 <= c < cols:
                        grid[r][c] = ch
        st = [sum(1 for n, u in f.items() if B.alive(u) and not u.get("r") and (B.side[n] == B.own) == o)
              for o in (True, False)]
        out.append(f"t={sec}s {', '.join(labels)} | standing ours {st[0]} enemy {st[1]}")
        out += ["".join(row) for row in grid]
    return "\n".join(out)
