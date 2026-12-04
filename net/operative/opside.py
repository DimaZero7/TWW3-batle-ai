"""The scripted operative of the game probe plan `holder` (tmp/op1/design_merged.md, 'The kill check' and its
amendments; the review tmp/astra/holder_review/out/REVIEW.md): over the tactic level's one side (net/tactic/side.Side)
it moves the own group's zone through the existing path lower.Tacticians.apply(groups, task, moved=True) and leads the
hidden lord. The numbers: net/config/operative.json o1_probe (ASSUMPTIONS of the kill check). The simulator's side and
the bridge's companion (bridge/companion/tactic_chain.py, BAI_OP_SCRIPT=holder:M|D) call it alike.

    OpScript(arm, names=None)      arm 'M' | 'D'
    step(side, raw, card, sec, units=None) -> {b: (x, z, heading)} the lord's MOVEs of this tick, or {}
              raw [B, N, len(tactic raw.RAW)], card [B, N, 69]; units: lower.Units (written after a zone change)
    lord_orders(out, hide, lord)   the lord's rows of the orders out set to those MOVEs (at a run, facing E)
    notes                          the decisions not yet logged (pop_notes())

Every decide_s from start_s, per battle (B = 1 on the bridge):
    E        the enemy piece (operative/teacher.pieces in the zone's axes; no lord) nearest the members' centroid C,
             chosen once at the first decision and kept (reselected once if none of it stands); the axis u = C -> E's
             standing centroid; E_close = E's standing units' mean velocity toward C; a comer - an opposing standing
             unit coming at a standing member (the unit script's Facts.comes) within comer_gap_m edge to edge;
             quiet = E_close < still_ms, no comer, no member in melee
    edges    a unit's footprint (front x depth turned by its facing) projected on u; E's front = the least projected
             edge of its standing units; our true front = the largest of our standing members' (logged each tick)
    line     a RIGID move of the zone: turned to face along u, then shifted so that the standing members' frames'
             centroid lies on the line through E's centroid along u and the members' front (their frames' f + their
             depth / 2: they stand in the frames facing u) is gap m from E's front - M: the 'taken' bound (the frames' front TAKEN_M + taken_margin_m short of E's nearest centre: the
             unit script's reflex 'taken' holds a unit whose frame an enemy holds, so gap 0 cannot be walked); D: l60_m,
             never nearer than that bound. Computed once; the members' 'last' order (the unit script's memory,
             lower.Units.intended) set to KEEP ('no order yet': under 'counter' a unit out of its frame after a HOLD
             stands where it is); the arrival's point - the centroid of the standing members' new frames
    HALT     the zone turned to face u (kept at its turn if the members' places do not fit its tiles so) and placed on
             the standing members; each member's frame centred where it stands
             (tactic Tacticians.fr in the zone's axes); their 'last' order a HOLD, so the script's HOLD (another kind
             than the MOVE in force: the 8 m re-issue gate passes it) reaches the game this second
    hygiene  no zone change while a member is in melee
    M        at start_s: the line ('march'); nothing more
    D        at start_s, if not E_close >= comes_ms and no comer (else the next tick): the line at l60_m ('go'); then:
             E_close >= comes_ms or a comer - before the arrival HALT ('halt'), after it 'met'; the standing members'
             centroid within arrive_m of the arrival's point - 'at'; no_sally_s of UNINTERRUPTED quiet (from the last
             observation that was not quiet - melee, a comer, E closing, a missing observation, the arrival or the
             halt) in 'at' / 'halt' / 'met' - the line as M ('march', once): no_sally when E never came, else halt_stood
    lord     each tick from start_s: lord_back_m behind the standing members' centroid along u and never ahead of the
             rearmost member; a MOVE only when that point moved lord_regive_m from the last one sent; none in melee
"""
import math

import torch

from net.operative import cfg
from net.tactic import raw as TR

ARMS = ("M", "D")


def conf():
    return cfg()["o1_probe"]


def parse(spec):
    """'holder:M' | 'holder:D' -> 'M' | 'D'; None / '' -> None."""
    if not spec:
        return None
    plan, _, arm = str(spec).partition(":")
    if plan != "holder" or arm not in ARMS:
        raise ValueError(f"op script {spec!r}: holder:M or holder:D")
    return arm


def blocked_of(terrain_path):
    """(blocked [rows, cols] uint8, x0, z0, step) of the captured map's 'cannot stand' grid (sim/maps/<name>/passable.npz,
    the battle's terrain path as the document's 'map'), None: no captured map (the flat battle) or no grid."""
    try:
        import numpy as np
        from bridge.companion import unit_input as UI
        folder = UI.map_folder(terrain_path)
        if folder is None or not (folder / "passable.npz").exists():
            return None
        d = np.load(folder / "passable.npz")
        return d["blocked"], float(d["x0"]), float(d["z0"]), float(d["step"])
    except Exception:
        return None


def extent(front, depth, b, ux, uz):
    """The half extent along the unit vector (ux, uz) of footprints front x depth facing b (degrees)."""
    h = b * TR.DEG
    fwd = (torch.sin(h) * ux + torch.cos(h) * uz).abs()
    right = (torch.cos(h) * ux - torch.sin(h) * uz).abs()
    return front / 2 * right + depth / 2 * fwd


def _preserve_g2_spacing(s_map, f_map, sh_slots, min_lat=26.0, min_row_depth=22.0,
                         hz2=None, dz2=None, hw_map=None, hd_map=None, max_row_depth=32.0):
    """Preserve full G2 lateral spread & 2-row staggered spacing when shifting/advancing G2 shooters:
      - Never squeezes wider existing spacing; expands collapsed slots to >= min_lat (26m, ~140-160m for 9 shooters)
        within each row.
      - Keeps/restores 2 rows (>= 6 shooters or existing depth span >= 10m) with >= min_row_depth (22m)
        between front and back rows (pulling back row rearward so front row never encroaches on G0).
      - When corridor-deployed G2 has an over-stretched depth span (> max_row_depth + 4m, e.g. 85m between
        corridor handgunners and rear crossbows), compacts the 2 rows to a cohesive ~26m volley box so all
        shooters march and fire together at 40-48m behind G0 instead of stranding back crossbows 130m behind!
      - Centers overall lateral mean near 0.0 so G2 stays aligned directly behind G0's lateral center.
      - When hz2/dz2 are provided, keeps frames cleanly inside the zone box so subsequent frame_walk ticks
        cannot reset or clump shooters!
    Returns (new_s_map, new_f_map, changed)."""
    if len(sh_slots) <= 1:
        return dict(s_map), dict(f_map), False
    orig_s = {i: float(s_map[i]) for i in sh_slots}
    orig_f = {i: float(f_map[i]) for i in sh_slots}
    f_vals = [orig_f[i] for i in sh_slots]
    f_span = max(f_vals) - min(f_vals)
    use_two_rows = (len(sh_slots) >= 6) or (f_span >= 10.0)

    if use_two_rows:
        by_f = sorted(sh_slots, key=lambda i: (-orig_f[i], orig_s[i], i))
        n_front = (len(sh_slots) + 1) // 2
        if f_span >= 10.0 and f_span <= max_row_depth + 4.0:
            f_mid = 0.5 * (max(f_vals) + min(f_vals))
            r1_cand = [i for i in by_f if orig_f[i] >= f_mid]
            r2_cand = [i for i in by_f if orig_f[i] < f_mid]
            if r1_cand and r2_cand and max(len(r1_cand), len(r2_cand)) <= max(n_front + 1, 5):
                rows = [r1_cand, r2_cand]
            else:
                rows = [by_f[:n_front], by_f[n_front:]]
        else:
            rows = [by_f[:n_front], by_f[n_front:]]
    else:
        rows = [list(sh_slots)]

    new_s = dict(orig_s)
    new_f = dict(orig_f)

    # Compact over-stretched corridor+archer depth (> max_row_depth + 4m) into a cohesive 2-row volley box (~26m deep)
    if len(rows) == 2 and rows[0] and rows[1] and f_span > max_row_depth + 4.0:
        half_d = 0.5 * max(min_row_depth + 4.0, 26.0)
        for i in rows[0]:
            new_f[i] = +half_d
        for i in rows[1]:
            new_f[i] = -half_d

    # 1. Enforce >= min_lat lateral spacing within each row without shrinking wider spreads
    row_ords = []
    for row in rows:
        r_ord = sorted(row, key=lambda i: (new_s[i], i))
        xs = [new_s[i] for i in r_ord]
        if len(xs) >= 2:
            mid0 = 0.5 * (xs[0] + xs[-1])
            for k in range(1, len(xs)):
                if xs[k] - xs[k - 1] < min_lat:
                    xs[k] = xs[k - 1] + min_lat
            mid1 = 0.5 * (xs[0] + xs[-1])
            shift = mid0 - mid1
            for i, v in zip(r_ord, xs):
                new_s[i] = v + shift
        row_ords.append(r_ord)

    # 2. Enforce >= min_row_depth separation between front and back rows (pull back row rearwards!)
    if len(rows) == 2 and rows[0] and rows[1]:
        r1, r2 = rows[0], rows[1]
        f1_min = min(new_f[i] for i in r1)
        f2_max = max(new_f[i] for i in r2)
        if f1_min - f2_max < min_row_depth:
            pull = min_row_depth - (f1_min - f2_max)
            for i in r2:
                new_f[i] = new_f[i] - pull
        # Keep both rows laterally centered around 0.0 (preserves natural checkerboard stagger when row counts differ)
        for r_ord in row_ords:
            if len(r_ord) >= 2:
                rmid = 0.5 * (min(new_s[i] for i in r_ord) + max(new_s[i] for i in r_ord))
                if abs(rmid) > 8.0:
                    for i in r_ord:
                        new_s[i] -= rmid

    # 3. Re-center overall lateral mean around 0.0 so G2 stays aligned behind G0's lateral center,
    #    and keep depth span centered around 0.0 so frames stay cleanly inside G2's zone tiles!
    mean_s = sum(new_s[i] for i in sh_slots) / len(sh_slots)
    if abs(mean_s) > 4.0:
        for i in sh_slots:
            new_s[i] -= mean_s
    mid_f = 0.5 * (max(new_f[i] for i in sh_slots) + min(new_f[i] for i in sh_slots))
    if abs(mid_f) > 8.0:
        for i in sh_slots:
            new_f[i] -= mid_f

    # 4. If zone half-extents (hz2, dz2) are given, keep every slot strictly inside [-hz2+hw, hz2-hw] x [-dz2+hd, dz2-hd]
    #    while preserving row ordering & spacing so subsequent frame_walk ticks never reset G2 into a tight ball!
    if hz2 is not None:
        for r_ord in row_ords:
            if not r_ord:
                continue
            lim_s = min(max(0.0, float(hz2) - (float(hw_map[i]) if hw_map is not None else 24.0)) for i in r_ord)
            if lim_s > 1.0 and any(abs(new_s[i]) > lim_s for i in r_ord):
                xs = [max(-lim_s, min(lim_s, new_s[i])) for i in r_ord]
                if len(xs) >= 2:
                    step_s = min(min_lat, (2.0 * lim_s) / max(len(xs) - 1, 1))
                    if any(xs[k] - xs[k - 1] < step_s - 1e-3 for k in range(1, len(xs))):
                        span_s = step_s * (len(xs) - 1)
                        xs = [-0.5 * span_s + k * step_s for k in range(len(xs))]
                for i, v in zip(r_ord, xs):
                    new_s[i] = v
    if dz2 is not None:
        for i in sh_slots:
            lim_f = max(0.0, float(dz2) - (float(hd_map[i]) if hd_map is not None else 24.0))
            if lim_f > 1.0:
                new_f[i] = max(-lim_f, min(lim_f, new_f[i]))

    changed = any(
        abs(new_s[i] - orig_s[i]) > 1e-3 or abs(new_f[i] - orig_f[i]) > 1e-3
        for i in sh_slots
    )
    return new_s, new_f, changed


def _live_g0_rear_f(S_b, inf_live_sl, s_axis, c_axis):
    """Actual live rear-row forward projection (q25 minus 4m half-depth) of standing G0 infantry units
    along unit axis `(s_axis, c_axis)`. Returns None if no standing G0 units exist."""
    if not inf_live_sl:
        return None
    I = TR.I
    vals = torch.tensor(
        [float(S_b[ii, I["x"]].item()) * s_axis + float(S_b[ii, I["z"]].item()) * c_axis for ii in inf_live_sl],
        dtype=torch.float32,
    )
    return float(torch.quantile(vals, 0.25).item()) - 4.0


class OpScript:
    def __init__(self, arm, names=None, B=1, blocked=None, nav=None):
        assert arm in ARMS, arm
        self.arm, self.names, self.c = arm, names, conf()
        self.blocked = blocked             # (blocked_of: the map's 'cannot stand' grid; None - none)
        self.nav = nav                     # (nav.NavMap: corridor + height planner; None - legacy flat/blocked)
        self.last_nav_info = None
        self.phase = ["wait"] * B
        self.goal = [None] * B
        self.ref = [None] * B              # (the quiet clock's start: the last observation that was not quiet)
        self.E = [None] * B
        self.resel = [False] * B
        self.came = [False] * B
        self.marched = [False] * B
        self.lord_pt = [None] * B
        self.flags = [dict(no_sally=False, halt_stood=False) for _ in range(B)]
        self._last_g2_follow_t = [None] * B
        self._g2_start_h = [None] * B
        self.next_t = float(self.c["start_s"])
        self.notes = []

    def pop_notes(self):
        n, self.notes = self.notes, []
        return n

    def _name(self, i):
        return self.names[i] if self.names is not None and 0 <= i < len(self.names) else int(i)

    def _pick(self, side, raw, ef, C, b):
        from net.operative import teacher as TE
        I = TR.I
        x, z = raw[b, :, I["x"]], raw[b, :, I["z"]]
        tac = side.tac
        r0 = b * tac.G
        try:
            ax = type("Axes", (), {})()
            ax.cx, ax.cz, ax.heading = tac.cx[r0:r0 + 1], tac.cz[r0:r0 + 1], tac.heading[r0:r0 + 1]
            ps = TE.pieces(raw[b:b + 1], ax, ef[None])[0]
        except Exception:                       # (no pieces: E's standing infantry as one piece)
            ps = []
        if not ps:
            return ef.nonzero()[:, 0].tolist()
        cen = [torch.stack([x[p].mean(), z[p].mean()]) for p in ps]
        k = min(range(len(ps)), key=lambda i: float(((cen[i] - C) ** 2).sum()))
        return list(ps[k])

    def _facts(self, side, raw, card, b, visible=False):
        """The tick's facts of battle b (module doc) or None (no standing member or no standing E). visible: the foes
        are only the seen ones (raw 'vis' - inputs.select's enemies; tmp/engine/design_merged.md 5); False - every foe,
        seen or not (the game probe's and the legacy teacher's)."""
        from net.tactic import side as TS
        from net.unit import scripts as SC
        I = TR.I
        tac = side.tac
        r0 = b * tac.G
        S = raw[b]
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        mem = tac.mine[r0] & ok
        if not bool(mem.any()):
            return None
        own = int(round(float(S[mem.nonzero()[0, 0], I["side"]])))
        x, z = S[:, I["x"]], S[:, I["z"]]
        foe = ok & (S[:, I["side"]].round().long() != own) & (S[:, I["side"]] > 0)
        if visible:
            foe = foe & (S[:, I["vis"]] > 0)
        lord = card[b, :, TS.LORD_CARD] > 0.5 if card is not None else torch.zeros_like(foe)
        ef = foe & ~lord
        C = torch.stack([x[mem].mean(), z[mem].mean()])
        if self.E[b] is None and bool(ef.any()):
            self.E[b] = self._pick(side, raw, ef, C, b)
        E = torch.zeros_like(ef)
        if self.E[b] is not None:
            E[self.E[b]] = True
        E = E & ef
        if not bool(E.any()) and not self.resel[b] and bool(ef.any()):
            self.resel[b] = True
            self.E[b] = self._pick(side, raw, ef, C, b)
            E = torch.zeros_like(ef)
            E[self.E[b]] = True
            E = E & ef
        if not bool(E.any()):
            return None
        Ec = torch.stack([x[E].mean(), z[E].mean()])
        d = Ec - C
        u = d / max(float(torch.sqrt((d ** 2).sum())), 1e-6)
        ux, uz = float(u[0]), float(u[1])
        h = math.degrees(math.atan2(ux, uz)) % 360.0
        along = (x - C[0]) * ux + (z - C[1]) * uz
        fr, dp, bb = S[:, I["front"]], S[:, I["depth"]], S[:, I["b"]]
        ext = extent(fr, dp, bb, ux, uz)
        e_front = float((along - ext)[E].min())
        e_cmin = float(along[E].min())
        our_front = float((along + ext)[mem].max())
        tx, tz = C[0] - x, C[1] - z
        tn = torch.sqrt(tx * tx + tz * tz).clamp(min=1e-6)
        close = (S[:, I["vx"]] * tx + S[:, I["vz"]] * tz) / tn
        e_close = float(close[E].mean())
        f = SC.Facts.__new__(SC.Facts)
        f.raw = raw[b:b + 1, :, :TR.BASE]
        comes = f.comes()[0]                                                   # [i, j] j comes at i
        dx, dz = x[None, :] - x[:, None], z[None, :] - z[:, None]               # [i, j] from i to j
        dn = torch.sqrt(dx * dx + dz * dz).clamp(min=1e-6)
        ei = extent(fr[:, None], dp[:, None], bb[:, None], dx / dn, dz / dn)
        ej = extent(fr[None, :], dp[None, :], bb[None, :], dx / dn, dz / dn)
        near = (dn - ei - ej) <= float(self.c["comer_gap_m"])
        comer = bool((comes & near & mem[:, None] & foe[None, :]).any())
        melee = bool((S[:, I["m"]] > 0)[mem].any())
        a_E = (x - Ec[0]) * ux + (z - Ec[1]) * uz
        e_front_E, e_cmin_E = float((a_E - ext)[E].min()), float(a_E[E].min())
        return dict(C=C, u=(ux, uz), h=h, mem=mem, E=E, e_front=e_front, e_cmin=e_cmin, gap=e_front - our_front,
                    Ec=(float(Ec[0]), float(Ec[1])), e_front_E=e_front_E, e_cmin_E=e_cmin_E,
                    e_close=e_close, comer=comer, melee=melee, dep=dp, x=x, z=z, along=along)

    # -- the zone's moves
    def _line(self, side, fc, b, gap, mode=None, own_rng=0.0):
        """(cx, cz, heading) of the rigid move (module doc 'line'): the zone turned to face u, the standing members'
        frames' centroid put on the line through E's centroid along u, L m short of it - L sets the gap (or the
        'taken' bound, whichever is farther). When self.nav (NavMap) is attached, refines the zone for corridor
        passability (avoiding cliffs bisecting the march) and elevation (avoiding valley traps)."""
        from net.unit import scripts as SC
        tac = side.tac
        r0 = b * tac.G
        ux, uz = fc["u"]
        mem = fc["mem"]
        s_, f_ = tac.fr["s"][r0][mem], tac.fr["f"][r0][mem]
        hd = tac.fr["hd"][r0][mem]
        ms, mf = float(s_.mean()), float(f_.mean())
        ex, ez = fc["Ec"]
        a_front = float((f_ - mf + fc["dep"][mem] / 2).max())       # (our front ahead of the frames' centroid)
        a_frame = float((f_ - mf + hd).max())                        # (the frames' front ahead of it)
        L_line = gap - fc["e_front_E"] + a_front
        L_bound = a_frame - fc["e_cmin_E"] + SC.TAKEN_M + float(self.c["taken_margin_m"])
        L = L_bound if gap <= 0 else max(L_line, L_bound)
        h = fc["h"] * TR.DEG
        c, sn = math.cos(h), math.sin(h)
        # a frame centre on 'cannot stand' ground: the game drops a MOVE there silently (h13, run 20261121-055845: two
        # of four units never set off) - the whole line steps back along u by blocked_step_m until none is
        for _ in range(int(self.c["blocked_steps"]) + 1):
            fx, fz = ex - L * ux, ez - L * uz                        # (the frames' centroid's new place)
            cx, cz = fx - (ms * c + mf * sn), fz - (-ms * sn + mf * c)
            if not self._on_blocked(cx, cz, c, sn, s_, f_):
                break
            L += float(self.c["blocked_step_m"])
        self.last_L = L
        h_out = fc["h"]
        if self.nav is not None and self.nav.has_terrain:
            cx, cz, h_out, self.last_nav_info = self.nav.refine_zone(
                (float(fc["C"][0]), float(fc["C"][1])),
                (cx, cz, h_out),
                (float(ex), float(ez)),
                s_.tolist(),
                f_.tolist(),
                mode=mode or ("LM" if gap <= 0 else "LR"),
                own_rng=float(own_rng),
                r_m=float(self.c["blocked_r_m"]),
            )
        elif self.blocked is not None:
            xb0, xb1, zb0, zb1 = self._map_bounds_xy(45.0)
            cx = max(xb0, min(xb1, cx))
            cz = max(zb0, min(zb1, cz))
        return cx, cz, h_out

    def _map_bounds_xy(self, margin=28.0):
        """Playable (x_min, x_max, z_min, z_max) derived from passable.npz grid if loaded, else None."""
        if self.blocked is None:
            return None
        B, x0, z0, st = self.blocked
        return (
            x0 + margin,
            x0 + (B.shape[1] - 1) * st - margin,
            z0 + margin,
            z0 + (B.shape[0] - 1) * st - margin,
        )

    def _bounds_xy(self, margin=32.0):
        """Playable (x_min, x_max, z_min, z_max) clamped inside [-480.0, 480.0] even when nav/blocked is None."""
        lim = min(480.0, max(0.0, 512.0 - float(margin)))
        if self.nav is not None:
            xb0, xb1, zb0, zb1 = self.nav.bounds(margin=margin)
            return max(-480.0, xb0), min(480.0, xb1), max(-480.0, zb0), min(480.0, zb1)
        if self.blocked is not None:
            xb0, xb1, zb0, zb1 = self._map_bounds_xy(margin)
            return max(-480.0, xb0), min(480.0, xb1), max(-480.0, zb0), min(480.0, zb1)
        return (-lim, lim, -lim, lim)

    def _pt_blocked_or_oob(self, x, z, margin=32.0):
        """True if world point (x, z) lies outside safe map bounds [-480, 480] or within blocked_r_m of impassable terrain."""
        xb0, xb1, zb0, zb1 = self._bounds_xy(margin)
        if x < xb0 or x > xb1 or z < zb0 or z > zb1:
            return True
        if self.blocked is None:
            if self.nav is not None and hasattr(self.nav, "is_blocked_pt"):
                return bool(self.nav.is_blocked_pt(x, z, r_m=float(self.c["blocked_r_m"]), margin=margin))
            return False
        B, x0, z0, st = self.blocked
        r = int(math.ceil(float(self.c["blocked_r_m"]) / st))
        ix, iz = int(round((x - x0) / st)), int(round((z - z0) / st))
        if not (0 <= ix < B.shape[1] and 0 <= iz < B.shape[0]):
            return True
        return bool(B[max(iz - r, 0):iz + r + 1, max(ix - r, 0):ix + r + 1].max() > 0)

    def _clamp_pt(self, px, pz, margin=45.0):
        """Clamp world point (px, pz) inside playable nav/map bounds (always within [-480.0, 480.0])."""
        xb0, xb1, zb0, zb1 = self._bounds_xy(margin)
        return max(xb0, min(xb1, float(px))), max(zb0, min(zb1, float(pz)))

    def _safe_rigid_pull_back(self, cx2, cz2, h2_deg, pull_f, s_fwd, c_fwd, sh_sl, s_map, f_map,
                              hz2=None, dz2=None, hw_map=None, hd_map=None):
        """Rigidly pull G2 center backwards by `pull_f` along `(s_fwd, c_fwd)` while guaranteeing
        in-bounds (`_clamp_pt` within [-480, 480]) and passable (`_pt_blocked_or_oob`) placement for all shooter slots.
        Returns `(new_cx2, new_cz2, per_slot_overrides)`."""
        h2_rad = float(h2_deg) * TR.DEG
        c2, s2 = math.cos(h2_rad), math.sin(h2_rad)

        def _bad_cnt(tx, tz, ov=None):
            ov = ov or {}
            cnt = 1 if self._pt_blocked_or_oob(tx, tz, margin=32.0) else 0
            for i in sh_sl:
                ns, nf = ov.get(i, (s_map[i], f_map[i]))
                wx = tx + ns * c2 + nf * s2
                wz = tz - ns * s2 + nf * c2
                if self._pt_blocked_or_oob(wx, wz, margin=32.0):
                    cnt += 1
            return cnt

        tx, tz = self._clamp_pt(cx2 - pull_f * s_fwd, cz2 - pull_f * c_fwd, margin=32.0)
        if _bad_cnt(tx, tz) == 0:
            return tx, tz, {}

        # Try clearing blocked/OOB slots at pulled position without moving forward (max_fwd_off=0.0)
        rx, rz, ov = self._clear_ranged_zone(
            tx, tz, h2_deg, sh_sl, s_map, f_map,
            hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map, max_fwd_off=0.0,
        )
        rx, rz = self._clamp_pt(rx, rz, margin=32.0)
        best = (_bad_cnt(rx, rz, ov), 0.0, rx, rz, ov)
        if best[0] == 0:
            return rx, rz, ov

        # Fallback: test partial rigid backward pulls (0.75, 0.5, 0.25, 0.0) clamped in-bounds,
        # preferring fewest blocked/OOB slots then largest backward pull
        for frac in (0.75, 0.5, 0.25, 0.0):
            px, pz = self._clamp_pt(cx2 - frac * pull_f * s_fwd, cz2 - frac * pull_f * c_fwd, margin=32.0)
            bc = _bad_cnt(px, pz)
            cand = (bc, 1.0 - frac, px, pz, {})
            if cand < best:
                best = cand
                if bc == 0:
                    break
        return best[2], best[3], best[4]

    def _on_blocked(self, cx, cz, c, sn, s_, f_):
        """Any frame centre (s_, f_ in the zone (cx, cz) turned c, sn) within blocked_r_m of 'cannot stand' ground."""
        if self.blocked is None:
            return False
        B, x0, z0, st = self.blocked
        r = int(math.ceil(float(self.c["blocked_r_m"]) / st))
        for s1, f1 in zip(s_.tolist(), f_.tolist()):
            x, z = cx + s1 * c + f1 * sn, cz - s1 * sn + f1 * c
            ix, iz = int(round((x - x0) / st)), int(round((z - z0) / st))
            if 0 <= ix < B.shape[1] and 0 <= iz < B.shape[0] and \
                    B[max(iz - r, 0):iz + r + 1, max(ix - r, 0):ix + r + 1].max() > 0:
                return True
        return False

    def _clear_ranged_zone(self, cx2, cz2, h2_deg, sh_slots, s_map, f_map, hz2=None, dz2=None,
                           hw_map=None, hd_map=None, max_fwd_off=20.0):
        """Ensure rigidly-translated Group 2 shooter frames never land out-of-bounds or on impassable terrain
        (preventing WH3 silent MOVE drops like frozen xbow_2 AND preventing shooter clumping).
        1. Clamp (cx2, cz2) so all shooter frames stay inside playable map bounds.
        2. Search small rigid zone shifts (preserving exact 2-row & lateral formation spacing!) to clear blocked ground.
        3. If isolated boulders still touch 1-2 individual slots, nudge ONLY those slots to the nearest passable
           point inside Group 2's zone while keeping >= 22 m separation from every other shooter frame.
        Returns (cx2_new, cz2_new, per_slot_sf_overrides {slot: (s_new, f_new)})."""
        if not sh_slots:
            return cx2, cz2, {}
        hr = h2_deg * TR.DEG
        c, sn = math.cos(hr), math.sin(hr)
        xb0, xb1, zb0, zb1 = self._bounds_xy(32.0)

        # Step 1: rigid map-bounds clamp so entire formation stays inside playable area
        xs = [cx2 + s_map[i] * c + f_map[i] * sn for i in sh_slots]
        zs = [cz2 - s_map[i] * sn + f_map[i] * c for i in sh_slots]
        if min(xs) < xb0:
            cx2 += (xb0 - min(xs))
        elif max(xs) > xb1:
            cx2 -= (max(xs) - xb1)
        if min(zs) < zb0:
            cz2 += (zb0 - min(zs))
        elif max(zs) > zb1:
            cz2 -= (max(zs) - zb1)

        def _blocked_slots(cx_t, cz_t):
            bad = []
            for i in sh_slots:
                wx = cx_t + s_map[i] * c + f_map[i] * sn
                wz = cz_t - s_map[i] * sn + f_map[i] * c
                if self._pt_blocked_or_oob(wx, wz):
                    bad.append(i)
            return bad

        g2_ms_c = sum(s_map[i] for i in sh_slots) / len(sh_slots)
        g2_mf_c = sum(f_map[i] for i in sh_slots) / len(sh_slots)
        has_terr = self.nav is not None and self.nav.has_terrain

        def _cliff_ahead_bisect(cx_t, cz_t):
            if not has_terr:
                return 0.0
            mx = cx_t + g2_ms_c * c + g2_mf_c * sn
            mz = cz_t - g2_ms_c * sn + g2_mf_c * c
            tx_a, tz_a = self.nav.clamp_xy(mx + 90.0 * sn, mz + 90.0 * c, margin=16.0)
            if math.hypot(tx_a - mx, tz_a - mz) < 12.0:
                return 0.0
            st = self.nav.corridor_stats(
                (mx, mz), (tx_a, tz_a), h2_deg, half_w=60.0, n_rays=7, step_m=10.0, r_m=4.0, margin=16.0
            )
            return float(st["bisect_frac"])

        init_bad = _blocked_slots(cx2, cz2)
        init_bisect = _cliff_ahead_bisect(cx2, cz2)
        if not init_bad and init_bisect < 0.45:
            return cx2, cz2, {}

        # Step 2: score small rigid formation shifts (clear blocked ground AND avoid tucking behind a cliff!)
        # When orig_bad == 0 (100% passable) and orig_bisect >= 0.45 (real cliff wall directly ahead),
        # limit lateral search to |ds| <= 48m so G2 steps off cliff shadow without +91m flank exile;
        # when orig_bad > 0 (units literally on blocked cliff/OOB), keep full +-96m passability search.
        df_cands = [df for df in (0.0, -12.0, -24.0, -36.0, -48.0, 12.0, 20.0) if df <= max_fwd_off]
        if not init_bad:
            ds_cands = (0.0, -16.0, 16.0, -32.0, 32.0, -48.0, 48.0)
        else:
            ds_cands = (0.0, -16.0, 16.0, -32.0, 32.0, -48.0, 48.0, -64.0, 64.0, -80.0, 80.0, -96.0, 96.0)
        best_cx, best_cz, best_bad = cx2, cz2, init_bad
        best_score = -500.0 * len(init_bad) - 150.0 * init_bisect
        for ds in ds_cands:
            for df in df_cands:
                if ds == 0.0 and df == 0.0:
                    continue
                tx = cx2 + ds * c + df * sn
                tz = cz2 - ds * sn + df * c
                bad = _blocked_slots(tx, tz)
                bisect = _cliff_ahead_bisect(tx, tz)
                score = -500.0 * len(bad) - 150.0 * bisect - 0.5 * math.hypot(ds, df)
                if score > best_score + 1e-6:
                    best_score = score
                    best_cx, best_cz, best_bad = tx, tz, bad
        if not best_bad:
            return best_cx, best_cz, {}

        # Step 3: per-slot passable nudge for any remaining blocked slot, keeping >= 38 m min separation
        # Respect max_fwd_off strictly so Step 3 can NEVER push a shooter forward ahead of G0!
        cx2, cz2 = best_cx, best_cz
        placed = {i: (s_map[i], f_map[i]) for i in sh_slots if i not in best_bad}
        overrides = {}
        min_sep_sq = 38.0 * 38.0
        df_nudge = [df for df in (0.0, -12.0, 12.0, -24.0, 24.0, -36.0, 36.0, -48.0, 48.0, -60.0) if df <= max_fwd_off]
        nudge_steps = sorted(
            ((ds * ds + df * df, ds, df)
             for df in df_nudge
             for ds in (0.0, -14.0, 14.0, -28.0, 28.0, -42.0, 42.0, -56.0, 56.0)
             if not (ds == 0.0 and df == 0.0)),
            key=lambda t: t[0],
        )
        for i in best_bad:
            s0, f0 = s_map[i], f_map[i]
            hw_i = hw_map[i] if hw_map is not None else 24.0
            hd_i = hd_map[i] if hd_map is not None else 24.0
            chosen = None
            for _, ds, df in nudge_steps:
                ns, nf = s0 + ds, f0 + df
                if hz2 is not None and (ns - hw_i < -hz2 or ns + hw_i > hz2):
                    continue
                if dz2 is not None and (nf - hd_i < -dz2 or nf + hd_i > dz2):
                    continue
                wx = cx2 + ns * c + nf * sn
                wz = cz2 - ns * sn + nf * c
                if self._pt_blocked_or_oob(wx, wz):
                    continue
                if any((ns - ps) ** 2 + (nf - pf) ** 2 < min_sep_sq for (ps, pf) in placed.values()):
                    continue
                chosen = (ns, nf)
                break
            if chosen is None:
                # Fallback without zone-box clamp (still requires passable + >= 22m separation)
                for _, ds, df in nudge_steps:
                    ns, nf = s0 + ds, f0 + df
                    wx = cx2 + ns * c + nf * sn
                    wz = cz2 - ns * sn + nf * c
                    if self._pt_blocked_or_oob(wx, wz):
                        continue
                    if any((ns - ps) ** 2 + (nf - pf) ** 2 < min_sep_sq for (ps, pf) in placed.values()):
                        continue
                    chosen = (ns, nf)
                    break
            if chosen is not None:
                overrides[i] = chosen
                placed[i] = chosen
            else:
                placed[i] = (s0, f0)
        return cx2, cz2, overrides

    def _stop(self, side, fc, b):
        """(cx, cz, heading) of the HALT's zone and the members' frames {slot: (s, f)} where they stand: the zone
        faces u if the members' places fit in its tiles there (within 1 m), else it keeps its turn."""
        from net.tactic import cfg as tcfg
        tac = side.tac
        r0 = b * tac.G
        sl = fc["mem"].nonzero()[:, 0].tolist()
        px = [float(fc["x"][i]) for i in sl]
        pz = [float(fc["z"][i]) for i in sl]
        so = [float(tac.fr["s"][r0, i]) for i in sl]
        fo = [float(tac.fr["f"][r0, i]) for i in sl]
        ms, mf = sum(so) / len(sl), sum(fo) / len(sl)
        tile = float(tcfg()["tile_m"])
        hz, dz_ = float(tac.cols[r0]) * tile / 2, float(tac.rows[r0]) * tile / 2
        best = None
        for hdeg in (fc["h"], float(tac.heading[r0])):
            h = hdeg * TR.DEG
            c, sn = math.cos(h), math.sin(h)
            cx = sum(px) / len(sl) - (ms * c + mf * sn)
            cz = sum(pz) / len(sl) - (-ms * sn + mf * c)
            fr, worst = {}, 0.0
            for i, X, Zz in zip(sl, px, pz):
                dx, dz = X - cx, Zz - cz
                s1, f1 = dx * c - dz * sn, dx * sn + dz * c
                hw, hd = float(tac.fr["hw"][r0, i]), float(tac.fr["hd"][r0, i])
                worst = max(worst, abs(s1) + hw - hz, abs(f1) + hd - dz_, 0.0)
                fr[i] = (s1, f1)
            if best is None or worst < best[2] - 1e-6:
                best = ((cx, cz, hdeg), fr, worst)
            if worst <= 1.0:
                break
        return best[0], best[1]

    def _enemy_heading_deg(self, raw, b, ref_x, ref_z, fallback_deg, own_side, visible=True):
        """Return a heading guaranteed to face toward standing enemies (never > 90 deg backwards)."""
        I = TR.I
        S = raw[b]
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        foe = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0)
        if visible:
            foe_vis = foe & (S[:, I["vis"]] > 0)
            if bool(foe_vis.any()):
                foe = foe_vis
        if not bool(foe.any()):
            return float(fallback_deg) % 360.0
        ex = float(S[foe, I["x"]].float().mean().item())
        ez = float(S[foe, I["z"]].float().mean().item())
        dx, dz = ex - float(ref_x), ez - float(ref_z)
        if math.hypot(dx, dz) < 1e-3:
            return float(fallback_deg) % 360.0
        h_en = math.degrees(math.atan2(dx, dz)) % 360.0
        ang_err = abs((float(fallback_deg) - h_en + 180.0) % 360.0 - 180.0)
        return h_en if ang_err > 90.0 else (float(fallback_deg) % 360.0)

    def _g2_should_freeze(self, side, raw, b, cx2_new, cz2_new, zx0, zz0, h0_deg, allow_ranged_retire, frames=None):
        """Group-level G2 zone stability deadband (shared by sim & live):
        Keep G2's existing zone/positions frozen so shooters stand still and fire full volleys when:
          - not a forced retire/crest move (`allow_ranged_retire=False`),
          - no standing G2 shooter is in melee and nearest visible enemy to any G2 shooter > 45 m,
          - at least one standing G2 shooter is already inside firing range of a visible standing enemy,
          - proposed new G2 zone shifts by < 28 m from current G2 zone,
          - G0 is within 80 m of current G2 and current G2 remains strictly behind G0 by >= 18 m,
          - current G2 heading already faces toward the enemy (within 55 deg of h0_deg)."""
        if allow_ranged_retire:
            return False
        tac = side.tac
        r0 = b * tac.G
        r2 = r0 + 2
        if not bool(tac.fr_on[r2].any()):
            return False
        I = TR.I
        S = raw[b]
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        sh_ok = tac.mine[r2] & ok
        if not bool(sh_ok.any()):
            return False
        if bool((sh_ok & (S[:, I["m"]] > 0)).any()):
            return False
        sh_sl = (sh_ok & tac.fr_on[r2]).nonzero()[:, 0].tolist()
        if not sh_sl:
            return False
        cur_cx2 = float(tac.cx[r2].item())
        cur_cz2 = float(tac.cz[r2].item())
        cur_h2 = float(tac.heading[r2].item())
        if abs((cur_h2 - float(h0_deg) + 180.0) % 360.0 - 180.0) > 55.0:
            return False
        # Compute true world-space centroids of current G2 frames vs proposed G2 & new G0 frames
        # (independent of zfit tile-padding offset between tac.cx and unit frame centers!)
        hr = float(h0_deg) * TR.DEG
        c1, s1 = math.cos(hr), math.sin(hr)
        hr2 = cur_h2 * TR.DEG
        c2, s2 = math.cos(hr2), math.sin(hr2)
        g2_cur_pts = [
            (
                cur_cx2 + float(tac.fr["s"][r2, j].item()) * c2 + float(tac.fr["f"][r2, j].item()) * s2,
                cur_cz2 - float(tac.fr["s"][r2, j].item()) * s2 + float(tac.fr["f"][r2, j].item()) * c2,
            )
            for j in sh_sl
        ]
        g2_new_pts = [
            (
                float(cx2_new) + float(tac.fr["s"][r2, j].item()) * c1 + float(tac.fr["f"][r2, j].item()) * s1,
                float(cz2_new) - float(tac.fr["s"][r2, j].item()) * s1 + float(tac.fr["f"][r2, j].item()) * c1,
            )
            for j in sh_sl
        ]
        g2_cur_mx = sum(p[0] for p in g2_cur_pts) / len(g2_cur_pts)
        g2_cur_mz = sum(p[1] for p in g2_cur_pts) / len(g2_cur_pts)
        g2_new_mx = sum(p[0] for p in g2_new_pts) / len(g2_new_pts)
        g2_new_mz = sum(p[1] for p in g2_new_pts) / len(g2_new_pts)
        if math.hypot(g2_new_mx - g2_cur_mx, g2_new_mz - g2_cur_mz) >= 28.0:
            return False

        inf_sl = (tac.mine[r0] & ok & tac.fr_on[r0]).nonzero()[:, 0].tolist()
        inf_live_sl = (tac.mine[r0] & ok).nonzero()[:, 0].tolist()
        if inf_sl:
            g0_new_pts = [
                (
                    float(zx0) + (float(frames[ii][0]) if (frames and ii in frames) else float(tac.fr["s"][r0, ii].item())) * c1
                    + (float(frames[ii][1]) if (frames and ii in frames) else float(tac.fr["f"][r0, ii].item())) * s1,
                    float(zz0) - (float(frames[ii][0]) if (frames and ii in frames) else float(tac.fr["s"][r0, ii].item())) * s1
                    + (float(frames[ii][1]) if (frames and ii in frames) else float(tac.fr["f"][r0, ii].item())) * c1,
                )
                for ii in inf_sl
            ]
            g0_mx = sum(p[0] for p in g0_new_pts) / len(g0_new_pts)
            g0_mz = sum(p[1] for p in g0_new_pts) / len(g0_new_pts)
            f_g0_zone_rear = min(px * s1 + pz * c1 for px, pz in g0_new_pts) - 4.0
        else:
            g0_mx, g0_mz = float(zx0), float(zz0)
            f_g0_zone_rear = g0_mx * s1 + g0_mz * c1 - 4.0
        f_g0_live_rear = _live_g0_rear_f(S, inf_live_sl, s1, c1)
        if f_g0_live_rear is not None:
            f_g0_rear = f_g0_live_rear
            g0_mx = float(S[inf_live_sl, I["x"]].float().mean().item())
            g0_mz = float(S[inf_live_sl, I["z"]].float().mean().item())
        else:
            f_g0_rear = f_g0_zone_rear
        g2_cur_fs = sorted(px * s1 + pz * c1 for px, pz in g2_cur_pts)
        max_g2_front = g2_cur_fs[-1] + 4.0
        med_g2_f = g2_cur_fs[len(g2_cur_fs) // 2]
        # Verify current G2 frames stay strictly behind new G0 rear edge by >= 18 m AND not lagging > 70 m
        # (do NOT freeze G2 when lagging > 70 m behind live G0 rear even if 1 long-range huntsman is in range!).
        if max_g2_front > f_g0_rear - 18.0:
            return False
        if (f_g0_rear - max_g2_front) > 70.0 or (f_g0_rear - med_g2_f) > 95.0:
            return False
        lat_gap = abs((g0_mx - g2_cur_mx) * c1 - (g0_mz - g2_cur_mz) * s1)
        if lat_gap > 80.0:
            return False

        own_side = int(round(float(S[sh_sl[0], I["side"]].item())))
        foe = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0) & (S[:, I["vis"]] > 0)
        if not bool(foe.any()):
            return False
        sx = S[sh_ok, I["x"]].float()
        sz = S[sh_ok, I["z"]].float()
        srng = S[sh_ok, I["range"]].float()
        sammo = S[sh_ok, I["ammo"]].float() > 0
        ex = S[foe, I["x"]].float()
        ez = S[foe, I["z"]].float()
        dist = torch.sqrt((sx[:, None] - ex[None, :]) ** 2 + (sz[:, None] - ez[None, :]) ** 2)
        if float(dist.min().item()) <= 45.0:
            return False
        any_in_range = bool(((dist <= srng[:, None]) & sammo[:, None]).any().item())
        if not any_in_range:
            return False
        return True

    def _g2_preserve_world_slots(self, side, raw, b, zh0, r0, r2, sh_sl, inf_live_sl):
        """For `L0` (`STOP_BRACE`) and opening `deploy -> LM`: inspect each alive `G2` shooter's current world
        target slot against passability (`_pt_blocked_or_oob`, including `nav.is_blocked_pt`) and lateral cover
        behind live `G0` infantry along the combat forward axis.
          - If ALL slots are safe: return `(True, {})` so `G2`'s `cx/cz/heading/frames` stay untouched (`task[b,2]=False`).
          - If SOME slots are unsafe (blocked/OOB or ahead/outside lateral cover): repair ONLY the unsafe slot(s)
            into the nearest safe covered world position inside `G2`'s existing frame axes, returning `(True, repairs)`
            while preserving world targets of every safe slot bit-for-bit.
          - If NO slots are safe (or `G2` faces >90 deg off enemy): return `(False, {})` to let normal `_apply` run."""
        from net.common import formation as FM
        if not sh_sl or not inf_live_sl:
            return False, {}
        tac = side.tac
        I = TR.I
        S_b = raw[b]
        cur_cx2 = float(tac.cx[r2].item())
        cur_cz2 = float(tac.cz[r2].item())
        cur_h2_deg = float(tac.heading[r2].item())
        own_sd = int(round(float(S_b[sh_sl[0], I["side"]].item())))
        ref_x = float(S_b[sh_sl, I["x"]].float().mean().item())
        ref_z = float(S_b[sh_sl, I["z"]].float().mean().item())
        h_cov_deg = self._enemy_heading_deg(raw, b, ref_x, ref_z, float(zh0), own_sd, visible=True)
        if abs((cur_h2_deg - h_cov_deg + 180.0) % 360.0 - 180.0) > 90.0:
            return False, {}

        h_cov = h_cov_deg * TR.DEG
        c_cov, s_cov = math.cos(h_cov), math.sin(h_cov)
        hr2 = cur_h2_deg * TR.DEG
        c2, s2 = math.cos(hr2), math.sin(hr2)

        g0_sf = []
        for k in inf_live_sl:
            gx = float(S_b[k, I["x"]].item())
            gz = float(S_b[k, I["z"]].item())
            fr_k = max(float(S_b[k, I["front"]].item()), 20.0)
            dp_k = max(float(S_b[k, I["depth"]].item()), 6.0)
            bk = float(S_b[k, I["b"]].item()) * TR.DEG
            g_hw = max(
                0.5 * fr_k * abs(math.cos(bk) * c_cov + math.sin(bk) * s_cov)
                + 0.5 * dp_k * abs(math.sin(bk) * c_cov - math.cos(bk) * s_cov),
                12.0,
            )
            g_hd = max(0.5 * dp_k, 4.0)
            g_s = gx * c_cov - gz * s_cov
            g_f = gx * s_cov + gz * c_cov
            g0_sf.append((g_s, g_f, g_hw, g_hd))

        cur_w = {}
        sh_hd_map = {}
        safe_sl = []
        unsafe_sl = []
        for i in sh_sl:
            si = float(tac.fr["s"][r2, i].item())
            fi = float(tac.fr["f"][r2, i].item())
            wx = cur_cx2 + si * c2 + fi * s2
            wz = cur_cz2 - si * s2 + fi * c2
            cur_w[i] = (wx, wz)
            sh_hd = max(0.5 * float(S_b[i, I["depth"]].item()), 4.0)
            sh_hd_map[i] = sh_hd
            sh_s = wx * c_cov - wz * s_cov
            sh_f = wx * s_cov + wz * c_cov
            bad_blk = self._pt_blocked_or_oob(wx, wz, margin=32.0)
            covered = FM.is_slot_laterally_covered(
                sh_s, sh_f, sh_hd, g0_sf, lat_margin_m=14.0, min_edge_clear_m=6.0,
            )
            if (not bad_blk) and covered:
                safe_sl.append(i)
            else:
                unsafe_sl.append(i)

        if not unsafe_sl:
            return True, {}
        if not safe_sl:
            return False, {}

        # Repair ONLY the unsafe slot(s), preserving all safe slots' world targets untouched
        placed_w = {i: cur_w[i] for i in safe_sl}
        g0_s_lo = min(gs - g_hw for gs, _, g_hw, _ in g0_sf)
        g0_s_hi = max(gs + g_hw for gs, _, g_hw, _ in g0_sf)
        ds_grid = (0.0, -12.0, 12.0, -24.0, 24.0, -36.0, 36.0, -48.0, 48.0, -60.0, 60.0, -72.0, 72.0)
        df_grid = (0.0, -12.0, -24.0, -36.0, -48.0, -60.0, -72.0, -84.0, 12.0)
        repairs = {}

        for i in unsafe_sl:
            wx0, wz0 = cur_w[i]
            sh_hd = sh_hd_map[i]
            s0_c = wx0 * c_cov - wz0 * s_cov
            f0_c = wx0 * s_cov + wz0 * c_cov
            anchors = [(s0_c, f0_c)]
            s_cl = max(g0_s_lo, min(g0_s_hi, s0_c))
            near_g0 = min(g0_sf, key=lambda g: abs(g[0] - s_cl))
            f_cl = near_g0[1] - near_g0[3] - sh_hd - 18.0
            if abs(s_cl - s0_c) > 2.0 or f0_c > f_cl + 2.0:
                anchors.append((s_cl, min(f0_c, f_cl)))

            seen = set()
            valid = []
            for sa, fa in anchors:
                for df in df_grid:
                    fc = fa + df
                    for ds in ds_grid:
                        sc = sa + ds
                        key = (round(sc, 1), round(fc, 1))
                        if key in seen:
                            continue
                        seen.add(key)
                        if not FM.is_slot_laterally_covered(
                            sc, fc, sh_hd, g0_sf, lat_margin_m=14.0, min_edge_clear_m=6.0,
                        ):
                            continue
                        nx = sc * c_cov + fc * s_cov
                        nz = -sc * s_cov + fc * c_cov
                        if self._pt_blocked_or_oob(nx, nz, margin=32.0):
                            continue
                        d2 = (nx - wx0) ** 2 + (nz - wz0) ** 2
                        valid.append((d2, nx, nz))
            if not valid:
                return False, {}
            valid.sort(key=lambda t: t[0])

            chosen = None
            for min_sep in (28.0, 18.0, 10.0):
                min_sep2 = min_sep * min_sep
                for _, nx, nz in valid:
                    if all((nx - px) ** 2 + (nz - pz) ** 2 >= min_sep2 for px, pz in placed_w.values()):
                        chosen = (nx, nz)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                return False, {}
            nx, nz = chosen
            dx_i, dz_i = nx - cur_cx2, nz - cur_cz2
            repairs[i] = (dx_i * c2 - dz_i * s2, dx_i * s2 + dz_i * c2)
            placed_w[i] = (nx, nz)

        return True, repairs

    def _apply(self, side, raw, b, zone, units, frames=None, verb=None, allow_ranged_retire=False,
               preserve_g2_world_slots=False):
        """The zone of battle b through lower.Tacticians.apply(moved=True); frames {slot: (s, f)} (a HALT) written in
        the zone's axes; the members' 'last' order KEEP (a move) or HOLD (a HALT); the arrival's point.
        verb: optional decide.VERBS index written to g.verb[b, 0] (None preserves side.groups0.verb bit-for-bit).
        Combined arms (G >= 3, ranged group 2): moves ranged group 2 rigidly with grp 0 so shooters stay strictly
        behind infantry (and on allow_ranged_retire=True / LS crest & reverse-slope moves, ALWAYS pulls G2 back
        to -45..-52 m behind G0 along line facing so G2 is NEVER left in front of G0!)."""
        from net.tactic import cfg as tcfg
        from net.tactic import decide as DC
        from sim import orders as O
        tac = side.tac
        B = tac.B
        g = side.groups0.clone()
        if tac.G == 1:
            g.member = torch.where(tac.mine.view(B, tac.G, tac.N)[:, 0], torch.zeros_like(g.member),
                                   torch.full_like(g.member, -1))
        g.cx, g.cz, g.heading = (tac.cx.view(B, tac.G).clone(), tac.cz.view(B, tac.G).clone(),
                                 tac.heading.view(B, tac.G).clone())
        old_cx, old_cz = float(g.cx[b, 0].item()), float(g.cz[b, 0].item())
        old_h0_deg = float(g.heading[b, 0].item())
        if verb is not None:
            g.verb[b, 0] = int(verb)
        task = torch.zeros((B, tac.G), dtype=torch.bool, device=tac.dev)
        zx0, zz0, zh0 = float(zone[0]), float(zone[1]), float(zone[2])
        if self.nav is not None:
            zx0, zz0 = self.nav.clamp_xy(zx0, zz0, margin=45.0)
        elif self.blocked is not None:
            xb0, xb1, zb0, zb1 = self._map_bounds_xy(45.0)
            zx0 = max(xb0, min(xb1, zx0))
            zz0 = max(zb0, min(zb1, zz0))
        zone = (zx0, zz0, zh0)
        g.cx[b, 0], g.cz[b, 0], g.heading[b, 0] = zone
        task[b, 0] = True
        r0 = b * tac.G
        r2_overrides = {}
        g2_frozen = False
        if tac.G >= 3 and bool(g.on[b, 2]):
            # Combined-arms ranged group: rigid translation + rotation behind infantry group 0, always verb='hold'.
            # Rotating the offset (old_cx2 - old_cx0, old_cz2 - old_cz0) keeps shooters rigidly BEHIND G0 even when
            # heading swings 90+ deg in endgame, and _clear_ranged_zone keeps every shooter off blocked ground / OOB!
            r2 = r0 + 2
            S_b0 = raw[b]
            ok_b0 = (S_b0[:, TR.I["alive"]] > 0) & ~(S_b0[:, TR.I["r"]] > 0)
            sh_any0 = (tac.mine[r2] & ok_b0).nonzero()[:, 0].tolist()
            sh_fr0 = (tac.mine[r2] & ok_b0 & tac.fr_on[r2]).nonzero()[:, 0].tolist()
            inf_live0 = (tac.mine[r0] & ok_b0).nonzero()[:, 0].tolist()
            preserved_g2 = False
            if (
                (not allow_ranged_retire)
                and ((frames is not None) or bool(preserve_g2_world_slots))
                and sh_fr0
                and len(sh_fr0) == len(sh_any0)
                and inf_live0
            ):
                preserved_g2, rep_ov = self._g2_preserve_world_slots(
                    side, raw, b, zh0, r0, r2, sh_fr0, inf_live0,
                )
                if preserved_g2:
                    g2_frozen = True
                    r2_overrides.update(rep_ov)
            if not preserved_g2:
                old_h0 = old_h0_deg * TR.DEG
                c0, s0 = math.cos(old_h0), math.sin(old_h0)
                rx = float(g.cx[b, 2].item()) - old_cx
                rz = float(g.cz[b, 2].item()) - old_cz
                f_rel = rx * s0 + rz * c0
                # Keep Group 2 shooters centered directly behind Group 0 infantry (s_rel = 0.0) so repeated heading
                # adjustments or terrain nudges NEVER accumulate lateral drift leaving shooters outside the melee shield!
                s_rel = 0.0
                if allow_ranged_retire:
                    # LS (HOLD_CREST / RETIRE_REVERSE): strictly -45..-52 m behind G0 along line facing!
                    f_rel = max(-52.0, min(-45.0, f_rel))
                else:
                    # Cohesive forward firing standoff: ~45-58 m behind G0 center (never lagging 75m+ behind G0!)
                    f_rel = max(-58.0, min(-45.0, f_rel))
                new_h0_deg = float(zone[2])
                if sh_any0:
                    own_sd0 = int(round(float(S_b0[sh_any0[0], TR.I["side"]].item())))
                    # Measure enemy direction from our ACTUAL standing shooters' centroid (NEVER from forward target zx0, zz0,
                    # which on PRESS_BATTERY can already lie past the enemy melee centroid and falsely swing G2 90-120 deg sideways!)
                    ref_x0 = float(S_b0[sh_any0, TR.I["x"]].float().mean().item())
                    ref_z0 = float(S_b0[sh_any0, TR.I["z"]].float().mean().item())
                    new_h0_deg = self._enemy_heading_deg(raw, b, ref_x0, ref_z0, new_h0_deg, own_sd0, visible=True)
                new_h0 = new_h0_deg * TR.DEG
                c1, s1 = math.cos(new_h0), math.sin(new_h0)
                # Anchor G2 behind ACTUAL LIVE standing G0 infantry (NOT G0's projected future zone 180m downfield!)
                # When G0's projected zone is far ahead of live G0 (e.g. PRESS_BATTERY / ASSAULT_FRONT march), pull the
                # G2 anchor back onto actual live G0 so G2 NEVER outruns our infantry into enemy jaws!
                h0_g_rad0 = zh0 * TR.DEG
                c0_g0, s0_g0 = math.cos(h0_g_rad0), math.sin(h0_g_rad0)
                inf_fr0 = (tac.mine[r0] & ok_b0 & tac.fr_on[r0]).nonzero()[:, 0].tolist()
                g0_base_f0 = zx0 * s0_g0 + zz0 * c0_g0
                if inf_fr0:
                    f_g0_zone_rear0 = min(
                        g0_base_f0 + (float(frames[ii][1]) if (frames and ii in frames) else float(tac.fr["f"][r0, ii].item()))
                        for ii in inf_fr0
                    ) - 4.0
                else:
                    f_g0_zone_rear0 = g0_base_f0 - 4.0
                f_g0_live_rear0 = _live_g0_rear_f(S_b0, inf_live0, s0_g0, c0_g0)
                excess_proj0 = max(0.0, f_g0_zone_rear0 - f_g0_live_rear0) if f_g0_live_rear0 is not None else 0.0
                if excess_proj0 > 0.0 and len(inf_live0) >= 2:
                    anc_x0 = float(S_b0[inf_live0, TR.I["x"]].float().mean().item())
                    anc_z0 = float(S_b0[inf_live0, TR.I["z"]].float().mean().item())
                else:
                    anc_x0, anc_z0 = zx0, zz0
                cx2 = anc_x0 + s_rel * c1 + f_rel * s1
                cz2 = anc_z0 - s_rel * s1 + f_rel * c1
                # For forward LR/LM moves, NEVER drag Group 2 backwards away from the enemy as long as old G2
                # remains strictly behind live G0 (<= -24 m); never allow G2 to stay ahead of live G0!
                old_cx2, old_cz2 = float(g.cx[b, 2].item()), float(g.cz[b, 2].item())
                old_behind_new = (old_cx2 - anc_x0) * s1 + (old_cz2 - anc_z0) * c1
                if (not allow_ranged_retire) and frames is None and ((cx2 - old_cx2) * s1 + (cz2 - old_cz2) * c1) < -10.0:
                    if old_behind_new <= -24.0:
                        cx2, cz2 = old_cx2, old_cz2
                # Clamp G2 inside playable map bounds; if rear border prevents G2 from sitting >= 35 m behind G0,
                # push G0 forward just enough along +facing so G0 stays strictly ahead of G2 inside map bounds!
                cx2, cz2 = self._clamp_pt(cx2, cz2, margin=45.0)
                g2_rel_fwd = (cx2 - zx0) * s1 + (cz2 - zz0) * c1
                if allow_ranged_retire and g2_rel_fwd > -35.0:
                    # Rear map border pinched G2 against G0 -> shift G0 forward to preserve >= 45m G0-ahead-of-G2 margin
                    push_fwd = (-f_rel) - (-g2_rel_fwd)
                    zx0, zz0 = self._clamp_pt(zx0 + push_fwd * s1, zz0 + push_fwd * c1, margin=45.0)
                    zone = (zx0, zz0, zh0)
                    g.cx[b, 0], g.cz[b, 0] = zx0, zz0
                    cx2, cz2 = self._clamp_pt(zx0 + f_rel * s1, zz0 + f_rel * c1, margin=45.0)

                S_b = raw[b]
                ok_b = (S_b[:, TR.I["alive"]] > 0) & ~(S_b[:, TR.I["r"]] > 0)
                sh_sl = (tac.mine[r2] & ok_b & tac.fr_on[r2]).nonzero()[:, 0].tolist()
                if sh_sl:
                    tile = float(tcfg()["tile_m"])
                    hz2 = float(tac.cols[r2]) * tile / 2
                    dz2 = float(tac.rows[r2]) * tile / 2
                    s_map = {i: float(tac.fr["s"][r2, i].item()) for i in sh_sl}
                    f_map = {i: float(tac.fr["f"][r2, i].item()) for i in sh_sl}
                    hw_map = {i: float(tac.fr["hw"][r2, i].item()) for i in sh_sl}
                    hd_map = {i: float(tac.fr["hd"][r2, i].item()) for i in sh_sl}
                    # Preserve full G2 lateral spread (>= 26m) & 2-row depth separation (>= 22m) inside r2 tile box
                    s_map, f_map, sp_changed = _preserve_g2_spacing(
                        s_map, f_map, sh_sl, hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map,
                    )
                    if sp_changed:
                        for i in sh_sl:
                            r2_overrides[i] = (s_map[i], f_map[i])
                    # Align G2 laterally behind G0's actual frame center (never drifting onto an unguarded flank!),
                    # UNLESS aligning pulls G2 behind an impassable cliff ridge blocking its firing lane!
                    inf_sl = (tac.mine[r0] & ok_b & tac.fr_on[r0]).nonzero()[:, 0].tolist()
                    if inf_sl and not allow_ranged_retire:
                        g0_ms = sum(
                            float(frames[ii][0]) if (frames and ii in frames) else float(tac.fr["s"][r0, ii].item())
                            for ii in inf_sl
                        ) / len(inf_sl)
                        g2_ms = sum(s_map[i] for i in sh_sl) / len(sh_sl)
                        g2_mf = sum(f_map[i] for i in sh_sl) / len(sh_sl)
                        ds_align = g0_ms - g2_ms
                        if abs(ds_align) > 4.0:
                            cand_cx2, cand_cz2 = self._clamp_pt(cx2 + ds_align * c1, cz2 - ds_align * s1, margin=45.0)
                            skip_align = False
                            if self.nav is not None and self.nav.has_terrain:
                                ox_g2 = cx2 + g2_ms * c1 + g2_mf * s1
                                oz_g2 = cz2 - g2_ms * s1 + g2_mf * c1
                                ax_g2 = cand_cx2 + g2_ms * c1 + g2_mf * s1
                                az_g2 = cand_cz2 - g2_ms * s1 + g2_mf * c1
                                o_tx, o_tz = self.nav.clamp_xy(ox_g2 + 90.0 * s1, oz_g2 + 90.0 * c1, margin=16.0)
                                a_tx, a_tz = self.nav.clamp_xy(ax_g2 + 90.0 * s1, az_g2 + 90.0 * c1, margin=16.0)
                                orig_st = self.nav.corridor_stats(
                                    (ox_g2, oz_g2), (o_tx, o_tz), new_h0_deg,
                                    half_w=60.0, n_rays=7, step_m=10.0, r_m=4.0, margin=16.0,
                                )
                                cand_st = self.nav.corridor_stats(
                                    (ax_g2, az_g2), (a_tx, a_tz), new_h0_deg,
                                    half_w=60.0, n_rays=7, step_m=10.0, r_m=4.0, margin=16.0,
                                )
                                if (
                                    cand_st["bisect_frac"] > orig_st["bisect_frac"] + 0.15
                                    or cand_st["blocked_frac"] > orig_st["blocked_frac"] + 0.15
                                ):
                                    skip_align = True
                            if not skip_align:
                                cx2, cz2 = cand_cx2, cand_cz2
                    cx2, cz2, clr_overrides = self._clear_ranged_zone(
                        cx2, cz2, new_h0_deg, sh_sl, s_map, f_map,
                        hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map,
                        max_fwd_off=0.0 if allow_ranged_retire else 15.0,
                    )
                    r2_overrides.update(clr_overrides)
                    # Strict post-shift G2-behind-G0 invariant in world coordinates onto G0's forward axis (s0_g, c0_g)
                    # (exact even when G0 heading zh0 and G2 heading new_h0_deg differ!):
                    # EVERY G2 shooter's front edge (+4m) must sit >= 18.0 m behind min(G0_zone_rear, G0_live_rear).
                    # Skip when < 2 standing G0 survivors remain so a single stray/rallied G0 unit can NEVER drag G2 off the map!
                    h0_g_rad = zh0 * TR.DEG
                    c0_g, s0_g = math.cos(h0_g_rad), math.sin(h0_g_rad)
                    g0_base_f = zx0 * s0_g + zz0 * c0_g
                    inf_live_sl = (tac.mine[r0] & ok_b).nonzero()[:, 0].tolist()
                    if len(inf_live_sl) >= 2:
                        if inf_sl:
                            g0_f_vals = [
                                g0_base_f + (float(frames[ii][1]) if (frames and ii in frames) else float(tac.fr["f"][r0, ii].item()))
                                for ii in inf_sl
                            ]
                            f_g0_zone_rear = min(g0_f_vals) - 4.0
                        else:
                            f_g0_zone_rear = g0_base_f - 4.0
                        f_g0_live_rear = _live_g0_rear_f(S_b, inf_live_sl, s0_g, c0_g)
                        if allow_ranged_retire:
                            f_g0_rear = min(f_g0_zone_rear, f_g0_live_rear) if f_g0_live_rear is not None else f_g0_zone_rear
                        else:
                            f_g0_rear = f_g0_live_rear if f_g0_live_rear is not None else f_g0_zone_rear
                        g2_limit_center_f = f_g0_rear - 18.0 - 4.0
                        cur_sf = {i: r2_overrides.get(i, (s_map[i], f_map[i])) for i in sh_sl}
                        cur_s_m = {i: cur_sf[i][0] for i in sh_sl}
                        cur_f_m = {i: cur_sf[i][1] for i in sh_sl}
                        max_g2_world_f = max(
                            (cx2 + ns * c1 + nf * s1) * s0_g + (cz2 - ns * s1 + nf * c1) * c0_g
                            for ns, nf in cur_sf.values()
                        )
                        excess_f = max_g2_world_f - g2_limit_center_f
                        if excess_f > 0.0:
                            cx2, cz2, pb_ov = self._safe_rigid_pull_back(
                                cx2, cz2, new_h0_deg, excess_f, s0_g, c0_g,
                                sh_sl, cur_s_m, cur_f_m, hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map,
                            )
                            if pb_ov:
                                r2_overrides.update(pb_ov)
                                cur_sf = {i: r2_overrides.get(i, (s_map[i], f_map[i])) for i in sh_sl}
                            rem_excess = max(
                                (cx2 + ns * c1 + nf * s1) * s0_g + (cz2 - ns * s1 + nf * c1) * c0_g
                                for ns, nf in cur_sf.values()
                            ) - g2_limit_center_f
                            if rem_excess > 0.0 and abs((new_h0_deg - zh0 + 180.0) % 360.0 - 180.0) <= 60.0:
                                # Rigidly pull ALL shooters' local f back together only if passable & in-bounds
                                cand_ov = {i: (ns, nf - rem_excess) for i, (ns, nf) in cur_sf.items()}
                                if all(
                                    not self._pt_blocked_or_oob(cx2 + ns * c1 + nf * s1, cz2 - ns * s1 + nf * c1, margin=32.0)
                                    for ns, nf in cand_ov.values()
                                ):
                                    r2_overrides.update(cand_ov)
                # Group-level G2 stability deadband (evaluated on FINAL clamped cx2, cz2!): if G2 is already firing
                # cleanly, unthreatened, strictly behind G0, and final shift < 28m, keep G2 frozen so volleys finish!
                if self._g2_should_freeze(side, raw, b, cx2, cz2, zx0, zz0, new_h0_deg, allow_ranged_retire, frames=frames):
                    g2_frozen = True
                    r2_overrides = {}
                else:
                    g.cx[b, 2] = cx2
                    g.cz[b, 2] = cz2
                    g.heading[b, 2] = new_h0_deg
                    g.verb[b, 2] = DC.VERBS.index("hold")
                    task[b, 2] = True
                    side.groups0.cx[b, 2] = g.cx[b, 2]
                    side.groups0.cz[b, 2] = g.cz[b, 2]
                    side.groups0.heading[b, 2] = g.heading[b, 2]
        task = task & g.on
        tac.apply(g, task, task.clone(), side.hidden(raw))
        if r2_overrides:
            r2 = r0 + 2
            for i, (ns, nf) in r2_overrides.items():
                tac.fr["s"][r2, i] = ns
                tac.fr["f"][r2, i] = nf
                tac.fr_on[r2, i] = True
        if frames:
            tile = float(tcfg()["tile_m"])
            hz, dz_ = float(tac.cols[r0]) * tile / 2, float(tac.rows[r0]) * tile / 2
            for i, (s, f) in frames.items():
                hw, hd = float(tac.fr["hw"][r0, i]), float(tac.fr["hd"][r0, i])
                tac.fr["s"][r0, i] = max(-hz + hw, min(hz - hw, s))           # (kept inside the zone)
                tac.fr["f"][r0, i] = max(-dz_ + hd, min(dz_ - hd, f))
                tac.fr_on[r0, i] = True
        # Final post-apply clamp guarantee: even if tac.apply re-fitted frames or G0/G2 headings differ,
        # project EVERY G2 slot in world coordinates onto G0's forward axis so NO shooter projects ahead
        # of (f_g0_rear - 18.0 m), AND guarantee clamped in-bounds passable placement!
        if tac.G >= 3 and bool(task[b, 2]):
            r2 = r0 + 2
            h0_f = float(tac.heading[r0].item()) * TR.DEG
            c_f, s_f = math.cos(h0_f), math.sin(h0_f)
            h2_deg_f = float(tac.heading[r2].item())
            h2_f = h2_deg_f * TR.DEG
            c2_f, s2_f = math.cos(h2_f), math.sin(h2_f)
            g0_cx_f, g0_cz_f = float(tac.cx[r0].item()), float(tac.cz[r0].item())
            g2_cx_f, g2_cz_f = float(tac.cx[r2].item()), float(tac.cz[r2].item())
            S_chk = raw[b]
            ok_chk = (S_chk[:, TR.I["alive"]] > 0) & ~(S_chk[:, TR.I["r"]] > 0)
            inf_chk = (tac.mine[r0] & ok_chk & tac.fr_on[r0]).nonzero()[:, 0].tolist()
            inf_live_chk = (tac.mine[r0] & ok_chk).nonzero()[:, 0].tolist()
            sh_chk = (tac.mine[r2] & ok_chk & tac.fr_on[r2]).nonzero()[:, 0].tolist()
            if sh_chk:
                if len(inf_live_chk) >= 2:
                    if inf_chk:
                        f_g0_zone_rear_f = min(g0_cx_f * s_f + g0_cz_f * c_f + float(tac.fr["f"][r0, ii].item()) for ii in inf_chk) - 4.0
                    else:
                        f_g0_zone_rear_f = g0_cx_f * s_f + g0_cz_f * c_f - 4.0
                    f_g0_live_rear_f = _live_g0_rear_f(S_chk, inf_live_chk, s_f, c_f)
                    if allow_ranged_retire:
                        f_g0_rear_f = min(f_g0_zone_rear_f, f_g0_live_rear_f) if f_g0_live_rear_f is not None else f_g0_zone_rear_f
                    else:
                        f_g0_rear_f = f_g0_live_rear_f if f_g0_live_rear_f is not None else f_g0_zone_rear_f
                    s_chk_m = {ii: float(tac.fr["s"][r2, ii].item()) for ii in sh_chk}
                    f_chk_m = {ii: float(tac.fr["f"][r2, ii].item()) for ii in sh_chk}
                    max_g2_wf = max(
                        (g2_cx_f + s_chk_m[ii] * c2_f + f_chk_m[ii] * s2_f) * s_f
                        + (g2_cz_f - s_chk_m[ii] * s2_f + f_chk_m[ii] * c2_f) * c_f
                        for ii in sh_chk
                    )
                    limit_wf = f_g0_rear_f - 18.0 - 4.0
                    if max_g2_wf > limit_wf:
                        # Shift G2 zone rigidly backwards with bounds + passability validation!
                        pull_f = max_g2_wf - limit_wf
                        tile_f = float(tcfg()["tile_m"])
                        hz2_f = float(tac.cols[r2]) * tile_f / 2
                        dz2_f = float(tac.rows[r2]) * tile_f / 2
                        hw_chk = {ii: float(tac.fr["hw"][r2, ii].item()) for ii in sh_chk}
                        hd_chk = {ii: float(tac.fr["hd"][r2, ii].item()) for ii in sh_chk}
                        ncx2, ncz2, pb_ov = self._safe_rigid_pull_back(
                            g2_cx_f, g2_cz_f, h2_deg_f, pull_f, s_f, c_f,
                            sh_chk, s_chk_m, f_chk_m, hz2=hz2_f, dz2=dz2_f, hw_map=hw_chk, hd_map=hd_chk,
                        )
                        tac.cx[r2] = ncx2
                        tac.cz[r2] = ncz2
                        side.groups0.cx[b, 2] = tac.cx[r2]
                        side.groups0.cz[b, 2] = tac.cz[r2]
                        for ii, (ns, nf) in pb_ov.items():
                            tac.fr["s"][r2, ii] = ns
                            tac.fr["f"][r2, ii] = nf
                            tac.fr_on[r2, ii] = True
                # Guarantee every final G2 world position lies strictly inside [-480, 480] / map bounds even on flat maps!
                xb0_g2, xb1_g2, zb0_g2, zb1_g2 = self._bounds_xy(32.0)
                g2_cx_cl = max(xb0_g2, min(xb1_g2, float(tac.cx[r2].item())))
                g2_cz_cl = max(zb0_g2, min(zb1_g2, float(tac.cz[r2].item())))
                tac.cx[r2] = g2_cx_cl
                tac.cz[r2] = g2_cz_cl
                side.groups0.cx[b, 2] = g2_cx_cl
                side.groups0.cz[b, 2] = g2_cz_cl
                for ii in sh_chk:
                    si_cur = float(tac.fr["s"][r2, ii].item())
                    fi_cur = float(tac.fr["f"][r2, ii].item())
                    wx_i = g2_cx_cl + si_cur * c2_f + fi_cur * s2_f
                    wz_i = g2_cz_cl - si_cur * s2_f + fi_cur * c2_f
                    wx_c = max(xb0_g2, min(xb1_g2, wx_i))
                    wz_c = max(zb0_g2, min(zb1_g2, wz_i))
                    if abs(wx_c - wx_i) > 1e-4 or abs(wz_c - wz_i) > 1e-4:
                        dx_i, dz_i = wx_c - g2_cx_cl, wz_c - g2_cz_cl
                        tac.fr["s"][r2, ii] = dx_i * c2_f - dz_i * s2_f
                        tac.fr["f"][r2, ii] = dx_i * s2_f + dz_i * c2_f
        # Sync G3 escort corners rigidly with translated G2 zone so escorts move in lockstep with shooters
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4 and (
            bool(task[b, 2]) or (not bool(g.on[b, 2]) and bool(task[b, 0]))
        ):
            from net.tactic import escort as ESC
            ESC.sync_escort_to_ranged_zone(side, raw, b)
        if units is None:
            return
        units.write(tac)
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
            from net.tactic import escort as ESC
            ESC.apply_escort_facing(side, units)
        S = raw[b]
        ok = (S[:, TR.I["alive"]] > 0) & ~(S[:, TR.I["r"]] > 0)
        not_m = ~(S[:, TR.I["m"]] > 0)
        mem = tac.mine[r0] & ok
        mem_reset = (mem & not_m)
        # NEVER wipe G2 shooters' `intended` memory to O.KEEP (preserving shooter_calm last-order hysteresis!).
        # Shooters already received updated `units.area` via `units.write(tac)`.
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4 and not g2_frozen:
            st_e = (getattr(side, "_escort_state", None) or {}).get(b)
            if allow_ranged_retire or st_e is None or not st_e.get("released", False):
                mem_reset = mem_reset | (tac.mine[r0 + 3] & ok & not_m)
        # NEVER overwrite units.intended.kind to O.HOLD (which falsely trips scripts.py's `last.kind == HOLD` latch
        # and freezes walking infantry/halberds mid-path facing 159-172 deg backwards!). Always reset to O.KEEP only;
        # reissue.Gate tracks the real last-sent order in `gate.last`.
        units.intended.kind[b] = torch.where(mem_reset, torch.full_like(units.intended.kind[b], O.KEEP), units.intended.kind[b])
        if bool(mem.any()):
            self.goal[b] = torch.stack([units.area["x"][b][mem].mean(), units.area["z"][b][mem].mean()])

    def follow_ranged_on_lm(self, side, raw, card, b, units, own_rng=0.0, visible=False, sec=None):
        """Combined-arms cohesive shooter follow (G >= 3, ranged_group active): advances Group 2's zone forward
        behind advancing/fighting G0 infantry (on ASSAULT_FRONT, PRESS_BATTERY, ADVANCE_MIDRANGE, or whenever
        unengaged G2 lags > 75m behind G0!) so shooters stay at optimal firing standoff (~45-55m behind G0's
        rear edge, clamped strictly >= 18m behind G0 rear and >= 55m from enemy front, facing enemy), while
        respecting the 28m stability deadband when shooters are already firing cleanly inside range."""
        from net.tactic import decide as DC
        from net.tactic import side as TS
        from sim import orders as O
        tac = side.tac
        if not getattr(side, "ranged_group", False) or tac.G < 3 or getattr(side, "ranged", None) is None:
            return False
        if not bool(side.groups0.on[b, 2]):
            return False
        I = TR.I
        S = raw[b]
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        r0 = b * tac.G
        r2 = r0 + 2
        inf_ok = tac.mine[r0] & ok
        sh_ok = side.ranged[b] & ok & (S[:, I["ammo"]] > 0)
        if not bool(inf_ok.any()) or not bool(sh_ok.any()):
            return False
        # Do not force-relocate G2 while any shooter is actively fighting in melee
        if bool((sh_ok & (S[:, I["m"]] > 0)).any()):
            return False
        own_side = int(round(float(S[inf_ok.nonzero()[0, 0], I["side"]])))
        lord = card[b, :, TS.LORD_CARD] > 0.5 if card is not None else torch.zeros_like(ok)
        en_ok = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0) & ~lord
        if visible:
            en_ok = en_ok & (S[:, I["vis"]] > 0)
        if not bool(en_ok.any()):
            return False

        x, z = S[:, I["x"]].float(), S[:, I["z"]].float()
        # Check nearest enemy threat to shooters AND whether shooters are already firing in range
        dist_se = torch.sqrt((x[sh_ok][:, None] - x[en_ok][None, :]) ** 2 + (z[sh_ok][:, None] - z[en_ok][None, :]) ** 2)
        min_en_sh = float(dist_se.min().item())
        if min_en_sh <= 45.0:
            return False
        # Do not march shooters forward while a fast enemy (speed >= 6.5) is threatening within 85 m!
        if card is not None:
            fast_en = en_ok & (card[b, :, 5] >= 0.65 - 1e-4)
            if bool(fast_en.any()):
                d_fast = torch.sqrt((x[sh_ok][:, None] - x[fast_en][None, :]) ** 2 + (z[sh_ok][:, None] - z[fast_en][None, :]) ** 2)
                if float(d_fast.min().item()) <= 85.0:
                    return False
        sh_rng_t = S[sh_ok, I["range"]].float()
        min_sh_rng = float(sh_rng_t.min().item() or 145.0)
        in_range_cnt = int((dist_se <= sh_rng_t[:, None]).any(dim=1).sum().item())
        any_in_range = in_range_cnt > 0
        any_firing = bool((sh_ok & (S[:, I["fire"]] > 0)).any().item())

        inf_cx, inf_cz = float(x[inf_ok].mean()), float(z[inf_ok].mean())
        # Compute enemy direction from main non-fast enemies so flanking wolves/brood cannot rotate (ux, uz) sideways!
        if card is not None:
            en_nonfast = en_ok & (card[b, :, 5] < 0.65 - 1e-4)
            en_dir_mask = en_nonfast if bool(en_nonfast.any()) else en_ok
        else:
            en_dir_mask = en_ok
        eff_rng = float(own_rng) if own_rng > 0.0 else min_sh_rng
        dist_se_main = torch.sqrt(
            (x[sh_ok][:, None] - x[en_dir_mask][None, :]) ** 2
            + (z[sh_ok][:, None] - z[en_dir_mask][None, :]) ** 2
        )
        en_main_dist_se = float(dist_se_main.min().item())
        en_cx, en_cz = float(x[en_dir_mask].mean()), float(z[en_dir_mask].mean())
        dx, dz = en_cx - inf_cx, en_cz - inf_cz
        dist_ie = math.hypot(dx, dz)
        if dist_ie < 1e-3:
            return False
        ux, uz = dx / dist_ie, dz / dist_ie
        h_raw = math.degrees(math.atan2(ux, uz)) % 360.0
        cur_h2_deg = float(tac.heading[r2].item()) % 360.0
        h0_deg = float(tac.heading[r0].item()) % 360.0

        def _ang_diff(a, b_):
            return (float(a) - float(b_) + 180.0) % 360.0 - 180.0

        # Clamp G2 heading rotation so G2 advances smoothly behind G0 facing forward without 55 deg mid-combat wheeling:
        # at most +-18 deg from current G2 heading (unless G2 was facing >90 deg backwards from G0) AND +-22 deg from G0.
        h_deg = h_raw
        if abs(_ang_diff(cur_h2_deg, h0_deg)) <= 90.0:
            d2 = max(-18.0, min(18.0, _ang_diff(h_deg, cur_h2_deg)))
            h_deg = (cur_h2_deg + d2) % 360.0
        d0 = max(-22.0, min(22.0, _ang_diff(h_deg, h0_deg)))
        h_deg = (h0_deg + d0) % 360.0

        # When G2 trails >55m behind G0 along a vector aligned with G0->en_main, project follow progress along
        # the G2->G0 axis (ax_x, ax_z) while keeping h_deg facing en_main, so diagonal shifts never fake wing projection!
        sh_cx, sh_cz = float(x[sh_ok].mean()), float(z[sh_ok].mean())
        d_ig = math.hypot(inf_cx - sh_cx, inf_cz - sh_cz)
        ax_x, ax_z = ux, uz
        if d_ig > 55.0:
            g2g0_ux = (inf_cx - sh_cx) / d_ig
            g2g0_uz = (inf_cz - sh_cz) / d_ig
            if g2g0_ux * ux + g2g0_uz * uz > 0.25:
                ax_x, ax_z = g2g0_ux, g2g0_uz

        along = (x - inf_cx) * ax_x + (z - inf_cz) * ax_z
        lat = (x - inf_cx) * ax_z - (z - inf_cz) * ax_x
        fr, dp, bb = S[:, I["front"]].float(), S[:, I["depth"]].float(), S[:, I["b"]].float()
        ext = extent(fr, dp, bb, ax_x, ax_z)
        # Exclude wide-flanking fast wolves (lat outside G0 corridor) from 1D en_front projection so a flanker
        # 200m sideways cannot clamp en_front behind G0 and strand all 9 shooters! (2D checks above still guard G2.)
        g0_lat_lim = max(float(lat[inf_ok].abs().max().item()) + 55.0, 140.0)
        if card is not None:
            en_main = en_ok & ((card[b, :, 5] < 0.65 - 1e-4) | (lat.abs() <= g0_lat_lim))
        else:
            en_main = en_ok & (lat.abs() <= g0_lat_lim)
        en_front_mask = en_main if bool(en_main.any()) else en_ok
        en_front = float((along - ext)[en_front_mask].min())
        # Non-LS cohesive follow: anchor strictly to ACTUAL LIVE standing G0 infantry rear (never a stale rear G0 zone!)
        inf_rear = float(torch.quantile(along[inf_ok], 0.25).item()) - 4.0
        if min_en_sh > 90.0:
            en_front = max(en_front, inf_rear + 10.0)
        inf_fr_sl = (inf_ok & tac.fr_on[r0]).nonzero()[:, 0].tolist()
        sh_front_cur = float(torch.quantile(along[sh_ok], 0.75).item())
        sh_med_cur = float(along[sh_ok].median().item())

        comfort_m = min(0.80 * eff_rng, 115.0)
        lag_from_g0 = inf_rear - sh_med_cur
        front_lag = inf_rear - sh_front_cur
        # Plant-feet-and-shoot guard: when enemy main body is already inside effective firing range
        # (<= eff_rng + 10m), >=3 shooters are in range (or actively firing), and G2 hasn't fallen behind
        # live G0 rear (>125m normally, or >70m when short-range shooters like 120m archers are stranded >15m
        # beyond their own max range!), stand still and pour volleys cleanly without ASSAULT G2 churn!
        sh_n_tot = int(sh_ok.sum().item())
        sh_min_d = dist_se_main.min(dim=1).values  # [n_sh] each shooter's OWN distance to nearest enemy
        short_sh_stranded = bool((sh_min_d > sh_rng_t + 10.0).any().item())
        lag_lim_m = 45.0 if short_sh_stranded else 125.0
        if (in_range_cnt >= 3 or any_firing) and en_main_dist_se <= eff_rng + 10.0 and lag_from_g0 <= lag_lim_m:
            return False
        # Lagging > 60m behind live G0 rear: use responsive 15s cooldown (still 30s when within <= 60m and firing!)
        lagging_gt_70 = (front_lag > 60.0) or (lag_from_g0 > 60.0)
        if sec is not None and (any_in_range or any_firing):
            while len(self._last_g2_follow_t) <= b:
                self._last_g2_follow_t.append(None)
            last_ft = self._last_g2_follow_t[b]
            cd_s = 15.0 if lagging_gt_70 else 30.0
            if last_ft is not None and (float(sec) - float(last_ft)) < cd_s:
                return False

        # Trigger follow if G2 lags behind live G0 rear, OR median shooters out of range!
        # During pure approach march (0 shooters in range, not firing, enemy > 95m away), follow more responsively
        # and close to -32 m behind live G0 rear so G2 marches WITH G0 instead of stalling 30-60s at spawn!
        pure_march = (not any_firing) and (in_range_cnt == 0) and (min_en_sh > 95.0)
        lagging_behind_g0 = (
            lagging_gt_70
            or (front_lag > (36.0 if pure_march else 55.0))
            or (pure_march and lag_from_g0 > 46.0)
        )
        out_of_comfort = (en_front - sh_med_cur) > comfort_m
        stranded_follow = short_sh_stranded and (lag_from_g0 > 45.0)
        if any_firing and (not lagging_behind_g0) and (not stranded_follow):
            return False
        if (not lagging_behind_g0) and (not out_of_comfort) and (not stranded_follow):
            return False

        # Preserve full G2 lateral spread (>= 26m) & cohesive 2-row staggered depth (~26m) BEFORE computing zone target!
        from net.tactic import cfg as tcfg
        sh_sl = (sh_ok & tac.fr_on[r2]).nonzero()[:, 0].tolist()
        tile_g2 = float(tcfg()["tile_m"])
        hz2_g2 = float(tac.cols[r2]) * tile_g2 / 2
        dz2_g2 = float(tac.rows[r2]) * tile_g2 / 2
        s_map = {i: float(tac.fr["s"][r2, i].item()) for i in sh_sl}
        f_map = {i: float(tac.fr["f"][r2, i].item()) for i in sh_sl}
        hw_g2 = {i: float(tac.fr["hw"][r2, i].item()) for i in sh_sl}
        hd_g2 = {i: float(tac.fr["hd"][r2, i].item()) for i in sh_sl}
        s_map, f_map, sp_changed = _preserve_g2_spacing(
            s_map, f_map, sh_sl, hz2=hz2_g2, dz2=dz2_g2, hw_map=hw_g2, hd_map=hd_g2,
        )

        # Target front shooter row: tighter (-32m) during pure approach march, -46m in close combat
        # (clamped strictly >= 22m behind live G0 rear and >= 55m from main enemy front!)
        standoff_behind_g0 = 32.0 if pure_march else 46.0
        target_front = min(inf_rear - standoff_behind_g0, inf_rear - 22.0, en_front - 55.0)
        # Ensure G2 center never lags > 70m behind G0 rear when enemy is far enough ahead
        if sh_sl:
            ms2 = sum(s_map[i] for i in sh_sl) / len(sh_sl)
            mf2 = sum(f_map[i] for i in sh_sl) / len(sh_sl)
            sh_front_off = max(f_map[i] - mf2 for i in sh_sl)
        else:
            s2_t, f2_t = tac.fr["s"][r2][sh_ok], tac.fr["f"][r2][sh_ok]
            ms2, mf2 = float(s2_t.mean()), float(f2_t.mean())
            sh_front_off = float((f2_t - mf2).max())
        if (inf_rear - (target_front - sh_front_off)) > 70.0 and (en_front - 55.0) > target_front:
            target_front = min(inf_rear - 22.0, en_front - 55.0, inf_rear - 70.0 + sh_front_off)

        cur_cx2, cur_cz2, cur_h2 = float(tac.cx[r2].item()), float(tac.cz[r2].item()), float(tac.heading[r2].item()) * TR.DEG
        cc2, cs2 = math.cos(cur_h2), math.sin(cur_h2)
        s2_cur, f2_cur = tac.fr["s"][r2][sh_ok], tac.fr["f"][r2][sh_ok]
        cur_fx = cur_cx2 + s2_cur * cc2 + f2_cur * cs2
        cur_fz = cur_cz2 - s2_cur * cs2 + f2_cur * cc2
        cur_f_along = (cur_fx - inf_cx) * ax_x + (cur_fz - inf_cz) * ax_z
        cur_frame_front = float(torch.quantile(cur_f_along, 0.75).item())
        df_frame = target_front - cur_frame_front
        if df_frame < 12.0 and not (sp_changed and df_frame >= -2.0):
            return False
        df_sh = target_front - sh_front_cur
        if df_sh < 12.0 and not (sp_changed and df_sh >= -2.0) and lag_from_g0 <= 60.0:
            return False

        # Place Group 2's frames centroid aligned behind G0's actual lateral center (inf_cx, inf_cz)
        cen_along = target_front - sh_front_off
        h_rad = h_deg * TR.DEG
        c_h, s_h = math.cos(h_rad), math.sin(h_rad)
        fx_new, fz_new = inf_cx + cen_along * ax_x, inf_cz + cen_along * ax_z

        # Pit avoidance on G2: stay laterally aligned behind G0 (+-30m max) and never exile G2 +-120m off-flank!
        if self.nav is not None and self.nav.has_terrain:
            while len(self._g2_start_h) <= b:
                self._g2_start_h.append(None)
            sh_x_mean, sh_z_mean = float(x[sh_ok].mean()), float(z[sh_ok].mean())
            h_cur_g2 = self.nav.height_at(sh_x_mean, sh_z_mean)
            h_cur_g0 = self.nav.height_at(inf_cx, inf_cz)
            if self._g2_start_h[b] is None:
                self._g2_start_h[b] = max(h_cur_g2, h_cur_g0)
            start_h = max(float(self._g2_start_h[b]), h_cur_g2)
            fp_s = [s_map[i] - ms2 for i in sh_sl] if sh_sl else ()
            fp_f = [f_map[i] - mf2 for i in sh_sl] if sh_sl else ()
            fx_new, fz_new, _ = self.nav.avoid_pit_xy(
                fx_new, fz_new, h_deg,
                start_h=start_h, s_off=fp_s, f_off=fp_f,
                r_m=float(self.c["blocked_r_m"]), max_df=0.0,
                ds_grid=(-30.0, 0.0, 30.0),
            )

        cx2 = fx_new - (ms2 * c_h + mf2 * s_h)
        cz2 = fz_new - (-ms2 * s_h + mf2 * c_h)
        cx2, cz2 = self._clamp_pt(cx2, cz2, margin=28.0)
        # Clear blocked terrain & map bounds rigidly (with per-slot passable fallback) for Group 2
        r2_overrides = {i: (s_map[i], f_map[i]) for i in sh_sl} if sp_changed else {}
        if sh_sl:
            tile = float(tcfg()["tile_m"])
            hz2 = float(tac.cols[r2]) * tile / 2
            dz2 = float(tac.rows[r2]) * tile / 2
            hw_map = {i: float(tac.fr["hw"][r2, i].item()) for i in sh_sl}
            hd_map = {i: float(tac.fr["hd"][r2, i].item()) for i in sh_sl}
            cx2, cz2, clr_overrides = self._clear_ranged_zone(
                cx2, cz2, h_deg, sh_sl, s_map, f_map,
                hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map, max_fwd_off=0.0,
            )
            r2_overrides.update(clr_overrides)

        # Compute the COMPLETE candidate placement (including G2-behind-G0 rigid pullback and final map-bounds
        # clamping) BEFORE mutating tac / side.groups0 / units, then reject the entire follow if ANY moved alive
        # shooter's final world slot moves backward along the forward advance axis (ax_x, ax_z)!
        cand_cx2, cand_cz2 = float(cx2), float(cz2)
        h2_rad_cand = h_deg * TR.DEG
        c2_cand, s2_cand = math.cos(h2_rad_cand), math.sin(h2_rad_cand)
        cand_s = {
            ii: float(r2_overrides[ii][0]) if ii in r2_overrides else float(tac.fr["s"][r2, ii].item())
            for ii in sh_sl
        }
        cand_f = {
            ii: float(r2_overrides[ii][1]) if ii in r2_overrides else float(tac.fr["f"][r2, ii].item())
            for ii in sh_sl
        }
        cand_slot_changed = bool(r2_overrides)
        if sh_sl:
            g0_rear_world_f = (inf_cx * ax_x + inf_cz * ax_z) + inf_rear
            max_g2_u = max(
                (cand_cx2 + cand_s[ii] * c2_cand + cand_f[ii] * s2_cand) * ax_x
                + (cand_cz2 - cand_s[ii] * s2_cand + cand_f[ii] * c2_cand) * ax_z
                for ii in sh_sl
            )
            pull_f = max_g2_u - (g0_rear_world_f - 18.0 - 4.0)
            s_pull, c_pull = ax_x, ax_z
            # Also check projection onto G0's own heading forward axis when G0 and G2 headings differ
            if inf_fr_sl:
                h0_lm = float(tac.heading[r0].item()) * TR.DEG
                c0_lm, s0_lm = math.cos(h0_lm), math.sin(h0_lm)
                g0_cx_lm, g0_cz_lm = float(tac.cx[r0].item()), float(tac.cz[r0].item())
                f_g0_zone_h0 = min(
                    g0_cx_lm * s0_lm + g0_cz_lm * c0_lm + float(tac.fr["f"][r0, ii].item()) for ii in inf_fr_sl
                ) - 4.0
                f_g0_live_h0 = _live_g0_rear_f(S, inf_ok.nonzero()[:, 0].tolist(), s0_lm, c0_lm)
                # Non-LS cohesive follow: anchor to live G0 rear so a stale rear G0 zone never pulls G2 backwards!
                f_g0_rear_h0 = f_g0_live_h0 if f_g0_live_h0 is not None else f_g0_zone_h0
                max_g2_h0 = max(
                    (cand_cx2 + cand_s[ii] * c2_cand + cand_f[ii] * s2_cand) * s0_lm
                    + (cand_cz2 - cand_s[ii] * s2_cand + cand_f[ii] * c2_cand) * c0_lm
                    for ii in sh_sl
                )
                pull_h0 = max_g2_h0 - (f_g0_rear_h0 - 18.0 - 4.0)
                if pull_h0 > pull_f:
                    pull_f = pull_h0
                    s_pull, c_pull = s0_lm, c0_lm
            if pull_f > 0.0:
                tile_lm = float(tcfg()["tile_m"])
                hz2_lm = float(tac.cols[r2]) * tile_lm / 2
                dz2_lm = float(tac.rows[r2]) * tile_lm / 2
                hw_lm = {ii: float(tac.fr["hw"][r2, ii].item()) for ii in sh_sl}
                hd_lm = {ii: float(tac.fr["hd"][r2, ii].item()) for ii in sh_sl}
                cand_cx2, cand_cz2, pb_ov = self._safe_rigid_pull_back(
                    cand_cx2, cand_cz2, h_deg, pull_f, s_pull, c_pull,
                    sh_sl, cand_s, cand_f, hz2=hz2_lm, dz2=dz2_lm, hw_map=hw_lm, hd_map=hd_lm,
                )
                if pb_ov:
                    cand_slot_changed = True
                    for ii, (ns, nf) in pb_ov.items():
                        cand_s[ii] = float(ns)
                        cand_f[ii] = float(nf)
            # Guarantee every final G2 world position lies strictly inside [-480, 480] / map bounds even on flat maps!
            xb0_lm, xb1_lm, zb0_lm, zb1_lm = self._bounds_xy(32.0)
            cand_cx2 = max(xb0_lm, min(xb1_lm, cand_cx2))
            cand_cz2 = max(zb0_lm, min(zb1_lm, cand_cz2))
            for ii in sh_sl:
                wx_i = cand_cx2 + cand_s[ii] * c2_cand + cand_f[ii] * s2_cand
                wz_i = cand_cz2 - cand_s[ii] * s2_cand + cand_f[ii] * c2_cand
                wx_c = max(xb0_lm, min(xb1_lm, wx_i))
                wz_c = max(zb0_lm, min(zb1_lm, wz_i))
                if abs(wx_c - wx_i) > 1e-4 or abs(wz_c - wz_i) > 1e-4:
                    dx_i, dz_i = wx_c - cand_cx2, wz_c - cand_cz2
                    cand_s[ii] = dx_i * c2_cand - dz_i * s2_cand
                    cand_f[ii] = dx_i * s2_cand + dz_i * c2_cand
                    cand_slot_changed = True

            # Per-shooter forward-only world-slot guard: reject the entire follow if ANY alive moved shooter's
            # final world position steps backward along the advance axis (ax_x, ax_z)!
            for ii in sh_sl:
                final_wx = cand_cx2 + cand_s[ii] * c2_cand + cand_f[ii] * s2_cand
                final_wz = cand_cz2 - cand_s[ii] * s2_cand + cand_f[ii] * c2_cand
                fwd_delta = (final_wx - float(x[ii].item())) * ax_x + (final_wz - float(z[ii].item())) * ax_z
                if fwd_delta < -1e-3:
                    return False
        else:
            if (cand_cx2 - sh_cx) * ax_x + (cand_cz2 - sh_cz) * ax_z < -1e-3:
                return False

        shift_m = math.hypot(cand_cx2 - cur_cx2, cand_cz2 - cur_cz2)
        # Keep 28m group-level deadband while within <= 70m and in range (prevent 10s jitter!),
        # but NEVER freeze a > 70m lagging G2 group behind advancing G0!
        if any_in_range and (not lagging_gt_70) and shift_m < 28.0:
            return False
        if shift_m < 15.0 and not cand_slot_changed:
            return False

        B = tac.B
        g = side.groups0.clone()
        g.cx = tac.cx.view(B, tac.G).clone()
        g.cz = tac.cz.view(B, tac.G).clone()
        g.heading = tac.heading.view(B, tac.G).clone()
        g.cx[b, 2], g.cz[b, 2], g.heading[b, 2] = cand_cx2, cand_cz2, h_deg
        g.verb[b, 2] = DC.VERBS.index("hold")
        side.groups0.cx[b, 2] = g.cx[b, 2]
        side.groups0.cz[b, 2] = g.cz[b, 2]
        side.groups0.heading[b, 2] = g.heading[b, 2]
        task = torch.zeros((B, tac.G), dtype=torch.bool, device=tac.dev)
        task[b, 2] = True
        task = task & g.on
        tac.apply(g, task, task.clone(), side.hidden(raw))
        if sh_sl and cand_slot_changed:
            for ii in sh_sl:
                tac.fr["s"][r2, ii] = cand_s[ii]
                tac.fr["f"][r2, ii] = cand_f[ii]
                tac.fr_on[r2, ii] = True
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
            from net.tactic import escort as ESC
            ESC.sync_escort_to_ranged_zone(side, raw, b)
        if units is not None:
            units.write(tac)
            if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
                from net.tactic import escort as ESC
                ESC.apply_escort_facing(side, units)
            # Do NOT wipe G2 shooters' `intended` memory (preserves shooter_calm last-order hysteresis!).
            # Only reset unreleased escorts so they jog smoothly into the new corner posts.
            if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
                st_e = (getattr(side, "_escort_state", None) or {}).get(b)
                if st_e is None or not st_e.get("released", False):
                    esc_reset = tac.mine[r0 + 3] & ok & ~(S[:, I["m"]] > 0)
                    units.intended.kind[b] = torch.where(
                        esc_reset, torch.full_like(units.intended.kind[b], O.KEEP), units.intended.kind[b]
                    )
        if sec is not None:
            while len(self._last_g2_follow_t) <= b:
                self._last_g2_follow_t.append(None)
            self._last_g2_follow_t[b] = float(sec)
        return True

    def step(self, side, raw, card, sec, units=None):
        """(module doc)."""
        if sec < self.next_t:
            return {}
        while self.next_t <= sec:
            self.next_t += float(self.c["decide_s"])
        c = self.c
        lord = {}
        for b, ph in enumerate(self.phase):
            fc = self._facts(side, raw, card, b)
            if fc is None:
                self.ref[b] = float(sec)
                self.notes.append({"sec": float(sec), "b": b, "arm": self.arm, "act": "unseen", "phase": ph})
                continue
            come = fc["e_close"] >= float(c["comes_ms"]) or fc["comer"]
            quiet = fc["e_close"] < float(c["still_ms"]) and not fc["comer"] and not fc["melee"]
            if not quiet or self.ref[b] is None:
                self.ref[b] = float(sec)
            self.came[b] = self.came[b] or (come and ph != "wait")
            act, zone, frames = None, None, None
            if fc["melee"]:
                act = "hygiene"
            elif ph == "wait":
                if self.arm == "M":
                    zone, act = self._line(side, fc, b, 0.0), "march"
                elif come:
                    act = "wait"
                else:
                    zone, act = self._line(side, fc, b, float(c["l60_m"])), "go"
            elif ph == "go":
                if come:
                    zone, frames = self._stop(side, fc, b)
                    act = "halt"
                elif self.goal[b] is not None and \
                        float(torch.sqrt(((fc["C"] - self.goal[b]) ** 2).sum())) <= float(c["arrive_m"]):
                    act = "at"
            elif ph in ("at", "halt", "met"):
                if come and ph != "met":
                    act = "met"
                elif quiet and not self.marched[b] and sec - self.ref[b] >= float(c["no_sally_s"]) \
                        and (ph != "halt" or c.get("halt_resume")):
                    zone, act = self._line(side, fc, b, 0.0), "march"
                    self.marched[b] = True
                    self.flags[b]["no_sally" if not self.came[b] else "halt_stood"] = True
            if act in ("halt", "at"):
                self.ref[b] = float(sec)
            if act in ("go", "halt", "at", "march", "met"):
                self.phase[b] = act
            if zone is not None:
                from net.operative import lines as LN
                from net.tactic import decide as DC
                in_close = bool(fc["melee"]) or (float(fc["gap"]) <= LN.LM_DESTROY_GAP_M)
                vb = DC.VERBS.index("destroy") if (act == "march" and in_close) else DC.VERBS.index("hold")
                self._apply(side, raw, b, zone, units, frames, verb=vb)
            elif self.phase[b] == "march":
                from net.operative import lines as LN
                from net.tactic import decide as DC
                if bool(fc["melee"]) or (float(fc["gap"]) <= LN.LM_DESTROY_GAP_M):
                    r0_m = b * side.tac.G
                    d_idx = DC.VERBS.index("destroy")
                    if float(side.tac.order[r0_m, d_idx].item()) < 0.5:
                        side.tac.order[r0_m, :len(DC.VERBS)] = 0.0
                        side.tac.order[r0_m, d_idx] = 1.0
                        if getattr(side, "groups0", None) is not None:
                            side.groups0.verb[b, 0] = d_idx
            # the lord (module doc)
            li = side.hide[b].nonzero()[:, 0].tolist()
            lact = None
            if li:
                I = TR.I
                L = raw[b, li[0]]
                if float(L[I["alive"]]) > 0 and not float(L[I["r"]]) > 0 and not float(L[I["m"]]) > 0:
                    ux, uz = fc["u"]
                    a_c = 0.0                                 # (along u from C)
                    rear = float(fc["along"][fc["mem"]].min())
                    a = min(a_c - float(c["lord_back_m"]), rear)
                    px, pz = float(fc["C"][0]) + a * ux, float(fc["C"][1]) + a * uz
                    lp = self.lord_pt[b]
                    if lp is None:
                        lp = (float(L[I["x"]]), float(L[I["z"]]))
                    if math.hypot(px - lp[0], pz - lp[1]) > float(c["lord_regive_m"]):
                        self.lord_pt[b] = (px, pz)
                        lord[b] = (px, pz, fc["h"])
                        lact = [round(px, 1), round(pz, 1)]
                else:
                    lact = "lord in melee / out"
            self.notes.append({"sec": float(sec), "b": b, "arm": self.arm, "act": act, "phase": self.phase[b],
                               "C": [round(float(v), 1) for v in fc["C"]], "gap_front": round(fc["gap"], 1),
                               "e_close": round(fc["e_close"], 2), "comer": fc["comer"], "melee": fc["melee"],
                               "quiet_s": round(float(sec) - self.ref[b], 1),
                               "E": [self._name(i) for i in (self.E[b] or [])],
                               "zone": None if zone is None else [round(float(v), 1) for v in zone],
                               "halt_frames": None if not frames else {self._name(i): [round(v, 1) for v in sf]
                                                                       for i, sf in frames.items()},
                               "lord": lact, **self.flags[b]})
        return lord

    @staticmethod
    def lord_orders(out, hide, lord):
        """(module doc) out sim.orders.Orders [B, N]; hide [B, N] the lord's rows; lord {b: (x, z, heading)}."""
        from sim import orders as O
        m = torch.zeros_like(hide)
        x, z, f = out.x.clone(), out.z.clone(), out.face.clone()
        for b, (lx, lz, h) in lord.items():
            m[b] = hide[b]
            x[b] = torch.where(hide[b], torch.full_like(x[b], lx), x[b])
            z[b] = torch.where(hide[b], torch.full_like(z[b], lz), z[b])
            f[b] = torch.where(hide[b], torch.full_like(f[b], h), f[b])
        out.kind = torch.where(m, torch.full_like(out.kind, O.MOVE), out.kind)
        out.target = torch.where(m, torch.full_like(out.target, -1), out.target)
        out.run = torch.where(m, torch.ones_like(out.run), out.run)
        out.x, out.z, out.face = x, z, f
        return out
