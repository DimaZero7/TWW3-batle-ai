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

    def _pt_blocked_or_oob(self, x, z, margin=28.0):
        """True if world point (x, z) lies outside safe map bounds or within blocked_r_m of impassable terrain."""
        if self.blocked is None:
            return False
        B, x0, z0, st = self.blocked
        xb0, xb1, zb0, zb1 = self._map_bounds_xy(margin)
        if x < xb0 or x > xb1 or z < zb0 or z > zb1:
            return True
        r = int(math.ceil(float(self.c["blocked_r_m"]) / st))
        ix, iz = int(round((x - x0) / st)), int(round((z - z0) / st))
        if not (0 <= ix < B.shape[1] and 0 <= iz < B.shape[0]):
            return True
        return bool(B[max(iz - r, 0):iz + r + 1, max(ix - r, 0):ix + r + 1].max() > 0)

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
        if self.blocked is None or not sh_slots:
            return cx2, cz2, {}
        hr = h2_deg * TR.DEG
        c, sn = math.cos(hr), math.sin(hr)
        xb0, xb1, zb0, zb1 = self._map_bounds_xy(28.0)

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

        if not _blocked_slots(cx2, cz2):
            return cx2, cz2, {}

        # Step 2: try small rigid formation shifts (prefer smallest shift, never pushing past max_fwd_off)
        df_cands = [df for df in (0.0, -12.0, -24.0, -36.0, -48.0, 12.0, 20.0) if df <= max_fwd_off]
        ds_cands = (0.0, -16.0, 16.0, -32.0, 32.0, -48.0, 48.0)
        shifts = sorted(((ds * ds + df * df, ds, df) for ds in ds_cands for df in df_cands), key=lambda t: t[0])
        best_cx, best_cz, best_bad = cx2, cz2, _blocked_slots(cx2, cz2)
        for _, ds, df in shifts:
            tx = cx2 + ds * c + df * sn
            tz = cz2 - ds * sn + df * c
            bad = _blocked_slots(tx, tz)
            if len(bad) < len(best_bad):
                best_cx, best_cz, best_bad = tx, tz, bad
                if not bad:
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

    def _apply(self, side, raw, b, zone, units, frames=None, verb=None, allow_ranged_retire=False):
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
        if tac.G >= 3 and bool(g.on[b, 2]):
            # Combined-arms ranged group: rigid translation + rotation behind infantry group 0, always verb='hold'.
            # Rotating the offset (old_cx2 - old_cx0, old_cz2 - old_cz0) keeps shooters rigidly BEHIND G0 even when
            # heading swings 90+ deg in endgame, and _clear_ranged_zone keeps every shooter off blocked ground / OOB!
            r2 = r0 + 2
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
                f_rel = max(-75.0, min(-48.0, f_rel))
            new_h0_deg = float(zone[2])
            new_h0 = new_h0_deg * TR.DEG
            c1, s1 = math.cos(new_h0), math.sin(new_h0)
            cx2 = zx0 + s_rel * c1 + f_rel * s1
            cz2 = zz0 - s_rel * s1 + f_rel * c1
            # For forward LR/LM moves, avoid dragging Group 2 backwards ONLY if old G2 remains strictly behind new G0
            # (by >= 28 m); NEVER allow G2 to stay ahead of or on top of G0, and NEVER cancel retreat on LS!
            old_cx2, old_cz2 = float(g.cx[b, 2].item()), float(g.cz[b, 2].item())
            old_behind_new = (old_cx2 - zx0) * s1 + (old_cz2 - zz0) * c1
            if (not allow_ranged_retire) and frames is None and ((cx2 - old_cx2) * s1 + (cz2 - old_cz2) * c1) < -10.0:
                if old_behind_new <= -28.0:
                    cx2, cz2 = old_cx2, old_cz2
            # Clamp G2 inside playable map bounds; if rear border prevents G2 from sitting >= 35 m behind G0,
            # push G0 forward just enough along +facing so G0 stays strictly ahead of G2 inside map bounds!
            def _clamp_pt(px, pz, margin=45.0):
                if self.nav is not None:
                    return self.nav.clamp_xy(px, pz, margin=margin)
                if self.blocked is not None:
                    xb0, xb1, zb0, zb1 = self._map_bounds_xy(margin)
                    return max(xb0, min(xb1, px)), max(zb0, min(zb1, pz))
                return px, pz

            cx2, cz2 = _clamp_pt(cx2, cz2, margin=45.0)
            g2_rel_fwd = (cx2 - zx0) * s1 + (cz2 - zz0) * c1
            if allow_ranged_retire and g2_rel_fwd > -35.0:
                # Rear map border pinched G2 against G0 -> shift G0 forward to preserve >= 45m G0-ahead-of-G2 margin
                push_fwd = (-f_rel) - (-g2_rel_fwd)
                zx0, zz0 = _clamp_pt(zx0 + push_fwd * s1, zz0 + push_fwd * c1, margin=45.0)
                zone = (zx0, zz0, zh0)
                g.cx[b, 0], g.cz[b, 0] = zx0, zz0
                cx2, cz2 = _clamp_pt(zx0 + f_rel * s1, zz0 + f_rel * c1, margin=45.0)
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
                cx2, cz2, r2_overrides = self._clear_ranged_zone(
                    cx2, cz2, new_h0_deg, sh_sl, s_map, f_map,
                    hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map,
                    max_fwd_off=0.0 if allow_ranged_retire else 15.0,
                )
                # Strict post-shift G2-behind-G0 invariant: EVERY G2 shooter's front edge (+4m) must sit
                # >= 18.0 m behind G0's rear edge (min G0 unit f - 4m) along fwd=(s1, c1) BEFORE writing frames!
                g0_base_f = zx0 * s1 + zz0 * c1
                inf_sl = (tac.mine[r0] & ok_b & tac.fr_on[r0]).nonzero()[:, 0].tolist()
                if inf_sl:
                    g0_f_vals = [
                        g0_base_f + (float(frames[ii][1]) if (frames and ii in frames) else float(tac.fr["f"][r0, ii].item()))
                        for ii in inf_sl
                    ]
                    f_g0_rear = min(g0_f_vals) - 4.0
                else:
                    f_g0_rear = g0_base_f - 4.0
                g2_limit_center_f = f_g0_rear - 18.0 - 4.0
                g2_base_f = cx2 * s1 + cz2 * c1
                cur_sf = {i: r2_overrides.get(i, (s_map[i], f_map[i])) for i in sh_sl}
                max_g2_center_f = max(g2_base_f + nf for _, nf in cur_sf.values())
                excess_f = max_g2_center_f - g2_limit_center_f
                if excess_f > 0.0:
                    cand_cx2, cand_cz2 = _clamp_pt(cx2 - excess_f * s1, cz2 - excess_f * c1, margin=28.0)
                    if not any(
                        self._pt_blocked_or_oob(cand_cx2 + ns * c1 + nf * s1, cand_cz2 - ns * s1 + nf * c1)
                        for ns, nf in cur_sf.values()
                    ):
                        cx2, cz2 = cand_cx2, cand_cz2
                        g2_base_f = cx2 * s1 + cz2 * c1
                    max_nf = g2_limit_center_f - g2_base_f
                    for i, (ns, nf) in cur_sf.items():
                        if nf > max_nf:
                            r2_overrides[i] = (ns, max_nf)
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
        # Final post-apply clamp guarantee: even if tac.apply re-fitted frames, NO G2 shooter may ever
        # project ahead of (f_g0_rear - 18.0 m) before units.write(tac)!
        if tac.G >= 3 and bool(task[b, 2]):
            r2 = r0 + 2
            h0_f = float(tac.heading[r0].item()) * TR.DEG
            c_f, s_f = math.cos(h0_f), math.sin(h0_f)
            g0_cx_f, g0_cz_f = float(tac.cx[r0].item()), float(tac.cz[r0].item())
            g2_cx_f, g2_cz_f = float(tac.cx[r2].item()), float(tac.cz[r2].item())
            S_chk = raw[b]
            ok_chk = (S_chk[:, TR.I["alive"]] > 0) & ~(S_chk[:, TR.I["r"]] > 0)
            inf_chk = (tac.mine[r0] & ok_chk & tac.fr_on[r0]).nonzero()[:, 0].tolist()
            sh_chk = (tac.mine[r2] & ok_chk & tac.fr_on[r2]).nonzero()[:, 0].tolist()
            if sh_chk:
                if inf_chk:
                    f_g0_rear_f = min(g0_cx_f * s_f + g0_cz_f * c_f + float(tac.fr["f"][r0, ii].item()) for ii in inf_chk) - 4.0
                else:
                    f_g0_rear_f = g0_cx_f * s_f + g0_cz_f * c_f - 4.0
                max_nf_f = (f_g0_rear_f - 18.0 - 4.0) - (g2_cx_f * s_f + g2_cz_f * c_f)
                for ii in sh_chk:
                    cur_nf = float(tac.fr["f"][r2, ii].item())
                    if cur_nf > max_nf_f:
                        tac.fr["f"][r2, ii] = max_nf_f
        # Sync G3 escort corners rigidly with translated G2 zone so escorts move in lockstep with shooters
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4 and bool(task[b, 2]):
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
        if tac.G >= 3 and bool(g.on[b, 2]):
            mem_reset = mem_reset | (tac.mine[r0 + 2] & ok & not_m)
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
            st_e = (getattr(side, "_escort_state", None) or {}).get(b)
            if allow_ranged_retire or st_e is None or not st_e.get("released", False):
                mem_reset = mem_reset | (tac.mine[r0 + 3] & ok & not_m)
        kind = O.HOLD if frames else O.KEEP
        units.intended.kind[b] = torch.where(mem_reset, torch.full_like(units.intended.kind[b], kind), units.intended.kind[b])
        if bool(mem.any()):
            self.goal[b] = torch.stack([units.area["x"][b][mem].mean(), units.area["z"][b][mem].mean()])

    def follow_ranged_on_lm(self, side, raw, card, b, units, own_rng=0.0, visible=False):
        """Combined-arms LM shooter escort (G >= 3, ranged_group active): advances Group 2's zone forward behind
        advancing/fighting infantry so shooters stay ~45-55m behind infantry (inside ~0.70 * own_rng of the enemy
        front, never ahead of infantry and never closer than 55m to the enemy front), preventing the 170-200m
        infantry/shooter split during LM assaults. Returns True if Group 2's zone was updated."""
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
        own_side = int(round(float(S[inf_ok.nonzero()[0, 0], I["side"]])))
        lord = card[b, :, TS.LORD_CARD] > 0.5 if card is not None else torch.zeros_like(ok)
        en_ok = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0) & ~lord
        if visible:
            en_ok = en_ok & (S[:, I["vis"]] > 0)
        if not bool(en_ok.any()):
            return False

        x, z = S[:, I["x"]].float(), S[:, I["z"]].float()
        inf_cx, inf_cz = float(x[inf_ok].mean()), float(z[inf_ok].mean())
        en_cx, en_cz = float(x[en_ok].mean()), float(z[en_ok].mean())
        dx, dz = en_cx - inf_cx, en_cz - inf_cz
        dist_ie = math.hypot(dx, dz)
        if dist_ie < 1e-3:
            return False
        ux, uz = dx / dist_ie, dz / dist_ie
        h_deg = math.degrees(math.atan2(ux, uz)) % 360.0

        along = (x - inf_cx) * ux + (z - inf_cz) * uz
        fr, dp, bb = S[:, I["front"]].float(), S[:, I["depth"]].float(), S[:, I["b"]].float()
        ext = extent(fr, dp, bb, ux, uz)
        en_front = float((along - ext)[en_ok].min())
        inf_rear = float(torch.quantile(along[inf_ok], 0.25).item())
        sh_front_cur = float(along[sh_ok].max())

        # Already comfortably in range (front shooter row <= 95m from enemy front, back row <= 143m): don't disrupt fire!
        eff_rng = float(own_rng) if own_rng > 0.0 else 145.0
        comfort_m = min(0.70 * eff_rng, 95.0)
        if (en_front - sh_front_cur) <= comfort_m:
            return False

        # Target front shooter row: ~45m behind infantry centroid, strictly behind rearmost infantry (-20m),
        # and never closer than 55m to the enemy front!
        target_front = min(-45.0, inf_rear - 20.0, en_front - 55.0)
        # Compare against BOTH actual shooter front AND current Group 2 assigned frames' front so we NEVER
        # pull shooters backwards if LR/LM already placed their frames ahead!
        s2, f2 = tac.fr["s"][r2][sh_ok], tac.fr["f"][r2][sh_ok]
        cur_cx2, cur_cz2, cur_h2 = float(tac.cx[r2].item()), float(tac.cz[r2].item()), float(tac.heading[r2].item()) * TR.DEG
        cc2, cs2 = math.cos(cur_h2), math.sin(cur_h2)
        cur_fx = cur_cx2 + s2 * cc2 + f2 * cs2
        cur_fz = cur_cz2 - s2 * cs2 + f2 * cc2
        cur_frame_front = float(((cur_fx - inf_cx) * ux + (cur_fz - inf_cz) * uz).max().item())
        if (target_front - sh_front_cur) < 18.0 or (target_front - cur_frame_front) < 15.0:
            return False

        ms2, mf2 = float(s2.mean()), float(f2.mean())
        sh_front_off = float((f2 - mf2).max())
        # Place Group 2's frames centroid so its front row sits at target_front along u
        cen_along = target_front - sh_front_off
        h_rad = h_deg * TR.DEG
        c_h, s_h = math.cos(h_rad), math.sin(h_rad)
        fx_new, fz_new = inf_cx + cen_along * ux, inf_cz + cen_along * uz
        cx2 = fx_new - (ms2 * c_h + mf2 * s_h)
        cz2 = fz_new - (-ms2 * s_h + mf2 * c_h)
        # Clear blocked terrain & map bounds rigidly (with per-slot passable fallback) for Group 2
        from net.tactic import cfg as tcfg
        sh_sl = (sh_ok & tac.fr_on[r2]).nonzero()[:, 0].tolist()
        r2_overrides = {}
        if sh_sl:
            tile = float(tcfg()["tile_m"])
            hz2 = float(tac.cols[r2]) * tile / 2
            dz2 = float(tac.rows[r2]) * tile / 2
            s_map = {i: float(tac.fr["s"][r2, i].item()) for i in sh_sl}
            f_map = {i: float(tac.fr["f"][r2, i].item()) for i in sh_sl}
            hw_map = {i: float(tac.fr["hw"][r2, i].item()) for i in sh_sl}
            hd_map = {i: float(tac.fr["hd"][r2, i].item()) for i in sh_sl}
            cx2, cz2, r2_overrides = self._clear_ranged_zone(
                cx2, cz2, h_deg, sh_sl, s_map, f_map,
                hz2=hz2, dz2=dz2, hw_map=hw_map, hd_map=hd_map, max_fwd_off=15.0,
            )

        if math.hypot(cx2 - cur_cx2, cz2 - cur_cz2) < 15.0 and not r2_overrides:
            return False

        B = tac.B
        g = side.groups0.clone()
        g.cx = tac.cx.view(B, tac.G).clone()
        g.cz = tac.cz.view(B, tac.G).clone()
        g.heading = tac.heading.view(B, tac.G).clone()
        g.cx[b, 2], g.cz[b, 2], g.heading[b, 2] = cx2, cz2, h_deg
        g.verb[b, 2] = DC.VERBS.index("hold")
        side.groups0.cx[b, 2] = g.cx[b, 2]
        side.groups0.cz[b, 2] = g.cz[b, 2]
        side.groups0.heading[b, 2] = g.heading[b, 2]
        task = torch.zeros((B, tac.G), dtype=torch.bool, device=tac.dev)
        task[b, 2] = True
        task = task & g.on
        tac.apply(g, task, task.clone(), side.hidden(raw))
        if r2_overrides:
            for i, (ns, nf) in r2_overrides.items():
                tac.fr["s"][r2, i] = ns
                tac.fr["f"][r2, i] = nf
                tac.fr_on[r2, i] = True
        if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
            from net.tactic import escort as ESC
            ESC.sync_escort_to_ranged_zone(side, raw, b)
        if units is not None:
            units.write(tac)
            if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
                from net.tactic import escort as ESC
                ESC.apply_escort_facing(side, units)
            # Only reset shooters (and unreleased escorts) not already in melee so they jog smoothly into the advanced line
            sh_reset = tac.mine[r2] & ok & ~(S[:, I["m"]] > 0)
            if getattr(side, "escort_group", False) and getattr(side, "escort", None) is not None and tac.G >= 4:
                st_e = (getattr(side, "_escort_state", None) or {}).get(b)
                if st_e is None or not st_e.get("released", False):
                    sh_reset = sh_reset | (tac.mine[r0 + 3] & ok & ~(S[:, I["m"]] > 0))
            units.intended.kind[b] = torch.where(
                sh_reset, torch.full_like(units.intended.kind[b], O.KEEP), units.intended.kind[b]
            )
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
                from net.tactic import decide as DC
                vb = DC.VERBS.index("destroy") if act == "march" else DC.VERBS.index("hold")
                self._apply(side, raw, b, zone, units, frames, verb=vb)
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
