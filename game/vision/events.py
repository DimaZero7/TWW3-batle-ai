"""What happened in a battle, as events and measures (host python): the frames' times for the strip and the text.

The view's coordinates (record.Battle.view): lat - metres to our right, fwd - metres towards the enemy; both against our
infantry line at the start (lat from the middle of its front, fwd from its median rank).
"""
import math
import statistics

GAP_M = 50.0          # a hole: neighbours of the front row (within ROW_M of the infantry's median fwd) this far apart
ROW_M = 40.0
FAST_REACH_M = 30.0   # a fast enemy in melee this near our missile unit in melee (or targeting each other)
ORDER_M = 8.0         # a new order: the target changes or the order point moves this far (the person's ~1 a minute)
FIRE_LAG_S = 60       # max seconds after first enemy enters range for a shooter to start firing
APM_ALL = 1.5         # max honest new orders per unit-minute (all own units)
APM_SH = 2.0          # max honest new orders per unit-minute (shooters sh/sn)
INSIDE_MIN = 0.7      # min honest inside-area share (live non-lord units)
DH_MIN = -3.0         # min contact height delta (our melee median - enemy melee median), m
PIT_M = -12.0         # min infantry height drop relative to start before contact, m
BACK_DEG = 90.0       # standing unit turned more than this off nearest live enemy counts as facing back
BACK_PCT = 5.0        # max share (%) of standing unit samples turned > BACK_DEG
LORD_SOLO_S = 10.0    # max seconds our lord fights in melee with no live ally within 40 m
HOLE_LIFE_S = 5.0     # min duration (s) of a same-neighbours front-row gap to count as a hole episode


def short(n):
    return n.removeprefix("own_").removeprefix("enemy_")


class Facts:
    def __init__(self, B, gap_m=GAP_M):
        self.B, self.gap_m = B, gap_m
        F = B.frames
        own0 = [B.view(u["x"], u["z"]) for n, u in F[0].items() if B.side[n] == B.own and B.role[n] == "inf"]
        if not own0:
            own0 = [B.view(u["x"], u["z"]) for n, u in F[0].items() if B.side[n] == B.own]
        lo, hi = min(p[0] for p in own0), max(p[0] for p in own0)
        self.lat0, self.fwd0 = (lo + hi) / 2, statistics.median(p[1] for p in own0)
        self.line_lat = (lo - self.lat0, hi - self.lat0)
        self.own = [n for n in B.role if B.side[n] == B.own]
        self.en = [n for n in B.role if B.side[n] != B.own]
        self._scan()

    def rel(self, u):
        r, f = self.B.view(u["x"], u["z"])
        return r - self.lat0, f - self.fwd0

    def flank(self, lat):
        lo, hi = self.line_lat
        third = (hi - lo) / 3
        if lat < lo - 15:
            return "left, beyond the line"
        if lat > hi + 15:
            return "right, beyond the line"
        return "left" if lat < lo + third else ("right" if lat > hi - third else "centre")

    def _scan(self):
        B, F, T = self.B, self.B.frames, self.B.t
        self.melee, self.rout, self.dead, self.contact = {}, {}, {}, None
        self.fast_hits, self.fire_s, self.walk, self.orders = [], {}, {}, {}
        self.shots = {}
        units = list(B.role)
        for i, s in enumerate(T):
            f = F[i]
            for n in units:
                u = f.get(n)
                if not u:
                    continue
                if (u.get("men") or 0) <= 0:
                    self.dead.setdefault(n, s)
                    self.rout.setdefault(n, s)
                    continue
                if u.get("m"):
                    self.melee.setdefault(n, s)
                    if self.contact is None and B.side[n] == B.own:
                        self.contact = s
                if u.get("r"):
                    self.rout.setdefault(n, s)
                if u.get("fire"):
                    self.fire_s[n] = self.fire_s.get(n, 0) + 1
                if i:
                    p = F[i - 1].get(n)
                    if p:
                        self.walk[n] = self.walk.get(n, 0.0) + math.hypot(u["x"] - p["x"], u["z"] - p["z"])
                        new = ((u.get("t") or "") != (p.get("t") or "") and (u.get("t") or "") != "") or \
                            math.hypot((u.get("ox") or 0) - (p.get("ox") or 0), (u.get("oz") or 0) - (p.get("oz") or 0)) > ORDER_M
                        c = self.orders.setdefault(n, [0, 0])
                        c[0] += new
                        c[1] += 1
            for n in self.own:                                    # fast enemies on our missile units
                if B.role[n] not in ("sn", "sh", "art"):
                    continue
                u = f.get(n)
                if not B.alive(u) or not u.get("m"):
                    continue
                for m in self.en:
                    v = f.get(m)
                    if B.role[m] != "fast" or not B.alive(v):
                        continue
                    d = math.hypot(u["x"] - v["x"], u["z"] - v["z"])
                    if (v.get("m") and (v.get("t") == n or d < FAST_REACH_M)) or u.get("t") == m:
                        self.fast_hits.append((s, n, m))
        first = {}
        for s, n, m in self.fast_hits:
            first.setdefault(n, (s, m))
        self.fast_first = sorted((s, n, m) for n, (s, m) in first.items())
        a0 = {n: (F[0].get(n) or {}).get("a") or 0 for n in units}
        for n in units:
            by = {}
            for lim in (60, 150, T[-1]):
                i = B.at(min(lim, T[-1]))
                by[lim] = a0[n] - ((F[i].get(n) or {}).get("a") or 0) if B.alive(F[i].get(n)) or lim == T[-1] else None
            self.shots[n] = by
        # the shots of a unit gone: its last alive ammunition
        for n in units:
            last = None
            for i in range(len(T)):
                if B.alive(F[i].get(n)):
                    last = F[i][n].get("a") or 0
            if last is not None:
                self.shots[n][T[-1]] = a0[n] - last

    def churn(self, side=None):
        """New orders a unit a minute (alive units' seconds), all and by role."""
        side = self.B.own if side is None else side
        tot, by = [0, 0], {}
        for n, (a, b) in self.orders.items():
            if self.B.side[n] != side:
                continue
            tot[0] += a
            tot[1] += b
            r = by.setdefault(self.B.role[n], [0, 0])
            r[0] += a
            r[1] += b
        return round(60 * tot[0] / max(tot[1], 1), 1), {k: round(60 * a / max(b, 1), 1) for k, (a, b) in by.items()}

    def row(self, i):
        """Our front row at frame i: [(lat, fwd, name, front_m)] standing, not artillery, within ROW_M of the infantry."""
        B, f = self.B, self.B.frames[i]
        p = [(self.rel(f[n]), n) for n in self.own
             if B.role[n] != "art" and B.alive(f.get(n)) and not f[n].get("r")]
        inf = [q[1] for q, n in p if B.role[n] == "inf"] or [q[1] for q, n in p]
        if not inf:
            return []
        med = statistics.median(inf)
        return sorted((q[0], q[1], n, B.dims(n, f[n])[0]) for q, n in p if abs(q[1] - med) < ROW_M)

    def gaps(self, i):
        """Holes of the front row at frame i: [(width m, lat of the hole's middle, left unit, right unit)]."""
        r = self.row(i)
        out = []
        for (l1, _, n1, w1), (l2, _, n2, w2) in zip(r, r[1:]):
            g = (l2 - w2 / 2) - (l1 + w1 / 2)
            if g > self.gap_m:
                out.append((round(g), round((l1 + l2) / 2), n1, n2))
        return out

    def turned(self, i, deg=45.0):
        """Our standing units at frame i facing more than deg off their nearest standing enemy: [(name, off deg)]."""
        B, f = self.B, self.B.frames[i]
        ens = [v for m, v in f.items() if B.side[m] != B.own and B.alive(v) and not v.get("r")]
        out, n_ = [], 0
        for n in self.own:
            u = f.get(n)
            if not B.alive(u) or u.get("r") or not ens:
                continue
            v = min(ens, key=lambda v: math.hypot(v["x"] - u["x"], v["z"] - u["z"]))
            a = math.degrees(math.atan2(v["x"] - u["x"], v["z"] - u["z"]))
            off = abs(((u.get("b") or 0) - a + 180) % 360 - 180)
            n_ += 1
            if off > deg:
                out.append((n, round(off)))
        return out, n_

    def line_fwd(self, i):
        B, f = self.B, self.B.frames[i]
        p = [self.rel(f[n])[1] for n in self.own if B.role[n] == "inf" and B.alive(f.get(n)) and not f[n].get("r")]
        return statistics.median(p) if p else None

    def group_moves(self):
        """The operative's decisions: [(sec, group, verb, moved, reformed, n units, zone lat / fwd)]."""
        out = []
        for sec, gs in self.B.groups:
            for g in gs:
                r, f = self.B.view(g["cx"], g["cz"])
                out.append((sec, g["g"], g["verb"], g.get("moved"), g.get("reformed"), len(g["units"]),
                            round(r - self.lat0), round(f - self.fwd0)))
        return out

    def inside_share(self):
        """Share of our units' seconds inside the area the chain gave them (companion chain.inside; None: no chain)."""
        v = [x for d in self.B.inside.values() for x in d.values()]
        return round(sum(v) / len(v), 2) if v else None

    def live(self, u):
        """Alive and not routing."""
        return self.B.alive(u) and not u.get("r")

    def standing(self, u):
        """Alive, not routing, not in melee, and not moving."""
        return self.live(u) and not u.get("m") and not u.get("mv")

    def line_holes(self):
        """Front-row gap episodes (same neighbours living >= HOLE_LIFE_S) for t <= contact (or battle end)."""
        B = self.B
        t_lim = self.contact if self.contact is not None else B.t[-1]
        active, out = {}, []
        for i, s in enumerate(B.t):
            if s > t_lim:
                break
            cur = {(n1, n2): (w, la) for w, la, n1, n2 in self.gaps(i)}
            for pair in list(active):
                if pair not in cur:
                    t0, t1, mw, mla = active.pop(pair)
                    if t1 - t0 >= HOLE_LIFE_S:
                        out.append({"t0": t0, "t1": t1, "w": mw, "lat": mla, "l": short(pair[0]), "r": short(pair[1])})
            for pair, (w, la) in cur.items():
                if pair not in active:
                    active[pair] = [s, s, w, la]
                else:
                    active[pair][1] = s
                    if w > active[pair][2]:
                        active[pair][2], active[pair][3] = w, la
        for pair, (t0, t1, mw, mla) in active.items():
            if t1 - t0 >= HOLE_LIFE_S:
                out.append({"t0": t0, "t1": t1, "w": mw, "lat": mla, "l": short(pair[0]), "r": short(pair[1])})
        return sorted(out, key=lambda x: (x["t0"], -x["w"]))

    def new_orders(self):
        """Deduplicated new orders from companion B.orders_sent: [(sec, o)] (skips kind=='keep')."""
        if hasattr(self, "_new_orders"):
            return self._new_orders
        out, prev = [], {}
        for sec, o in self.B.orders_sent:
            if not isinstance(o, dict):
                continue
            k, u = o.get("kind"), o.get("unit")
            if not u or k == "keep":
                continue
            p = prev.get(u)
            is_new = False
            if p is None or k != p.get("kind"):
                is_new = True
            elif k == "attack":
                if (o.get("target") or "") != (p.get("target") or ""):
                    is_new = True
            elif k in ("move", "withdraw"):
                if math.hypot((o.get("x") or 0) - (p.get("x") or 0),
                              (o.get("z") or 0) - (p.get("z") or 0)) > ORDER_M:
                    is_new = True
            elif k == "hold":
                of, pf = o.get("face"), p.get("face")
                ow, pw = o.get("width"), p.get("width")
                if of is not None and pf is not None:
                    if abs((of - pf + 180) % 360 - 180) > 20.0:
                        is_new = True
                elif of is not None and pf is None:
                    is_new = True
                if ow is not None and pw is not None:
                    if abs(ow - pw) > 5.0:
                        is_new = True
                elif ow is not None and pw is None:
                    is_new = True
            if is_new:
                out.append((sec, o))
                prev[u] = o
        self._new_orders = out
        return out

    def zone_moves(self):
        """Honest zone move counts from B.op_notes (legacy O2) OR B.groups (HybridChain per-group cx/cz shifts)."""
        ptrs = {"LS", "LR", "LM", "L0"}
        moves, rollups, prev_z = 0, 0, None
        if self.B.op_notes:
            for op in self.B.op_notes:
                if not isinstance(op, dict):
                    continue
                ep = op.get("exec_ptr")
                z = op.get("zone")
                if ep in ("ROLL_UP_FLANK", "HUNT_RANGED"):
                    rollups += 1
                elif ep in ptrs and isinstance(z, (list, tuple)) and len(z) >= 2:
                    if prev_z is None or math.hypot(z[0] - prev_z[0], z[1] - prev_z[1]) > ORDER_M:
                        moves += 1
                if isinstance(z, (list, tuple)) and len(z) >= 2:
                    prev_z = (z[0], z[1])
        else:
            prev_g = {}
            for _sec, gs in self.B.groups:
                for g in gs:
                    gid = g.get("g", g.get("id"))
                    cx, cz = g.get("cx"), g.get("cz")
                    if gid is None or cx is None or cz is None:
                        continue
                    p = prev_g.get(gid)
                    if p is not None and math.hypot(float(cx) - p[0], float(cz) - p[1]) > ORDER_M:
                        moves += 1
                    prev_g[gid] = (float(cx), float(cz))
        raw = sum(g.get("moved", 0) for _, gs in self.B.groups for g in gs)
        return {"zone_moves": moves, "rollups": rollups, "zone_moved_raw": raw}

    def apm(self):
        """Honest orders per live unit-minute (all own & sh/sn); falls back to frame churn when no companion."""
        B = self.B
        own_set = set(self.own)
        sh_set = {n for n in self.own if B.role.get(n) in ("sh", "sn")}
        zm = self.zone_moves()
        if not B.orders_sent:
            all_a = all_b = sh_a = sh_b = 0
            for n, (a, b) in self.orders.items():
                if n not in own_set:
                    continue
                all_a += a
                all_b += b
                if n in sh_set:
                    sh_a += a
                    sh_b += b
            all_v = round(60.0 * all_a / max(all_b, 1), 1)
            sh_v = round(60.0 * sh_a / max(sh_b, 1), 1) if sh_set else 0.0
            return {"all": all_v, "sh": sh_v, "src": "frames", **zm}
        live_s = {}
        for i in range(1, len(B.t)):
            dt = B.t[i] - B.t[i - 1]
            if dt <= 0:
                continue
            f = B.frames[i]
            for n in self.own:
                if self.live(f.get(n)):
                    live_s[n] = live_s.get(n, 0.0) + dt
        all_n = sh_n = 0
        for _, o in self.new_orders():
            u = o.get("unit")
            if u in own_set:
                all_n += 1
                if u in sh_set:
                    sh_n += 1
        all_s = sum(live_s.values())
        sh_s = sum(live_s.get(n, 0.0) for n in sh_set)
        all_v = round(60.0 * all_n / max(all_s, 1.0), 1)
        sh_v = round(60.0 * sh_n / max(sh_s, 1.0), 1) if sh_set else 0.0
        return {"all": all_v, "sh": sh_v, "src": "companion", **zm}

    def inside_honest(self):
        """Honest inside-area share (live own non-lord units only) and raw inside_share."""
        B = self.B
        if not B.inside:
            return None, None
        lords = set(((B.plan or {}).get("groups") or {}).get("lord") or [])
        lords |= {n for n in self.own if B.role.get(n) == "lord"}
        hit = tot = 0
        for sec, d in B.inside.items():
            f = B.frames[B.at(sec)]
            for n, ok in d.items():
                if n in lords:
                    continue
                if self.live(f.get(n)):
                    tot += 1
                    hit += bool(ok)
        return (round(hit / tot, 2) if tot else None), self.inside_share()

    def fire_lag(self):
        """Share of eligible shooters (sh/sn/art with missile) firing within FIRE_LAG_S of first enemy in range."""
        B, F, T = self.B, self.B.frames, self.B.t
        a0 = {n: (F[0].get(n) or {}).get("a") or 0 for n in self.own}
        n_ok = n_tot = 0
        late = {}
        for n in self.own:
            if B.role.get(n) not in ("sh", "sn", "art"):
                continue
            mi = (B.pp.get(n) or {}).get("missile")
            rng = (mi or {}).get("range_m") or 0
            if not mi or rng <= 0:
                continue
            t_rng = t_fire = None
            for i, s in enumerate(T):
                f = F[i]
                u = f.get(n)
                if not self.live(u):
                    break
                if t_rng is None:
                    for m in self.en:
                        v = f.get(m)
                        if self.live(v) and math.hypot(u["x"] - v["x"], u["z"] - v["z"]) <= rng:
                            t_rng = s
                            break
                if t_rng is not None and t_fire is None:
                    if u.get("fire") or (u.get("a") or 0) < a0[n]:
                        t_fire = s
                        break
            if t_rng is None:
                continue
            rs = self.rout.get(n)
            if rs is not None and rs < t_rng + FIRE_LAG_S and (t_fire is None or t_fire - t_rng > FIRE_LAG_S):
                continue
            if T[-1] < t_rng + FIRE_LAG_S and t_fire is None:
                continue
            n_tot += 1
            if t_fire is not None and t_fire - t_rng <= FIRE_LAG_S:
                n_ok += 1
            else:
                late[short(n)] = None if t_fire is None else int(t_fire - t_rng)
        if n_tot == 0:
            return None
        return {"share": round(n_ok / n_tot, 2), "n_ok": n_ok, "n": n_tot, "late": late}

    def facing_back(self):
        """Standing units turned > BACK_DEG off nearest live enemy, sampled every 5 s."""
        B, F, T = self.B, self.B.frames, self.B.t
        back = tot = 0
        u_back, u_tot = {}, {}
        seen_i = set()
        for sec in range(T[0], T[-1] + 1, 5):
            i = B.at(sec)
            if i in seen_i:
                continue
            seen_i.add(i)
            f = F[i]
            ens = [v for m, v in f.items() if B.side[m] != B.own and self.live(v)]
            if not ens:
                continue
            for n in self.own:
                u = f.get(n)
                if not self.standing(u):
                    continue
                v = min(ens, key=lambda v: math.hypot(v["x"] - u["x"], v["z"] - u["z"]))
                a = math.degrees(math.atan2(v["x"] - u["x"], v["z"] - u["z"]))
                off = abs(((u.get("b") or 0) - a + 180) % 360 - 180)
                tot += 1
                u_tot[n] = u_tot.get(n, 0) + 1
                if off > BACK_DEG:
                    back += 1
                    u_back[n] = u_back.get(n, 0) + 1
        pct = round(100.0 * back / tot, 1) if tot else 0.0
        worst = [short(n) for n, _ in sorted(((n, u_back[n] / u_tot[n]) for n in u_back),
                                             key=lambda kv: (-kv[1], -u_back[kv[0]], kv[0]))[:3]]
        return {"back_pct": pct, "worst": worst}

    def lord_solo(self):
        """Our lord's rout/death second and seconds fighting in melee with no live own ally within 40 m."""
        B, F, T = self.B, self.B.frames, self.B.t
        lords = [n for n in self.own if B.role.get(n) == "lord"]
        if not lords:
            return None
        lord_set = set(lords)
        routed = None
        for n in lords:
            s = self.rout.get(n)
            if s is not None and (s < T[-1] or (F[-1].get(n) or {}).get("r") or not B.alive(F[-1].get(n))):
                routed = s if routed is None else min(routed, s)
        solo_max = 0.0
        for n in lords:
            solo = 0.0
            for i in range(1, len(T)):
                dt = T[i] - T[i - 1]
                if dt <= 0:
                    continue
                f = F[i]
                u = f.get(n)
                if not (self.live(u) and u.get("m")):
                    continue
                near = any(self.live(f.get(m)) and math.hypot(u["x"] - f[m]["x"], u["z"] - f[m]["z"]) <= 40.0
                           for m in self.own if m not in lord_set)
                if not near:
                    solo += dt
            solo_max = max(solo_max, solo)
        return {"routed": routed, "solo_s": round(solo_max, 1)}

    def melee_reorders(self):
        """New companion orders sent to own units already in melee (excluding plain hold & same-target attack)."""
        B = self.B
        if not B.orders_sent:
            return None
        own_set = set(self.own)
        by = {"move": 0, "attack": 0, "withdraw": 0, "face": 0}
        for sec, o in self.new_orders():
            n = o.get("unit")
            if n not in own_set:
                continue
            u = B.frames[B.at(sec)].get(n)
            if not (self.live(u) and u.get("m")):
                continue
            k = o.get("kind")
            if k == "hold":
                if o.get("face") is None and o.get("width") is None:
                    continue
                by["face"] += 1
            elif k == "attack":
                tg = o.get("target") or ""
                if tg and tg == (u.get("t") or ""):
                    continue
                by["attack"] += 1
            elif k in ("move", "withdraw"):
                by[k] += 1
        return {"n": sum(by.values()), "by": by}

    def timeline(self):
        """[(sec, priority, text)]: the battle's moments (lower priority first when frames are few)."""
        B, ev = self.B, []
        ev.append((0, 0, "start"))
        if self.contact is not None:
            ev.append((self.contact, 1, "contact"))
        orouts = sorted((s, n) for n, s in self.rout.items() if n in self.own and s < B.t[-1])
        if orouts:
            ev.append((orouts[0][0], 1, f"rout1 {short(orouts[0][1])}"))
        for s, n, m in self.fast_first[:1]:
            ev.append((s, 1, f"fast>{short(n)}"))
        lords = [n for n in self.own if B.role[n] == "lord"]
        if lords and lords[0] in self.melee:
            ev.append((self.melee[lords[0]], 2, "lord melee"))
        if self.contact is not None:
            i0 = B.at(self.contact)
            for i in range(i0, len(B.t)):
                if B.t[i] > self.contact + 90:
                    break
                g = self.gaps(i)
                if g and max(x[0] for x in g) >= 1.5 * self.gap_m:
                    ev.append((B.t[i], 3, f"hole {max(x[0] for x in g)} m"))
                    break
        for sec, gs in B.groups:
            if sec > 0 and any(g.get("reformed") for g in gs):
                ev.append((sec, 3, "regroup"))
                break
        ev.append((B.t[-1], 0, "end"))
        return sorted(ev)


def pick_frames(fx, n=8, every=45):
    """Frame seconds for the strip: the timeline's moments (merged within 8 s), then evenly in the longest spans."""
    B = fx.B
    ev = fx.timeline()
    chosen = {}
    for s, pr, txt in sorted(ev, key=lambda e: (e[1], e[0])):
        near = [c for c in chosen if abs(c - s) <= 8]
        if near:
            chosen[near[0]].append(txt)
        elif len(chosen) < n:
            chosen[s] = [txt]
    while len(chosen) < n:
        ts = sorted(chosen)
        span = max(zip(ts, ts[1:]), key=lambda p: p[1] - p[0])
        if span[1] - span[0] < min(every, 20):
            break
        mid = B.t[B.at((span[0] + span[1]) / 2)]
        if mid in chosen:
            break
        chosen[mid] = []
    return sorted(chosen.items())
