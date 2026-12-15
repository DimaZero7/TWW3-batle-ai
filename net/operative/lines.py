"""Drill O0-1 'advance on the holder': the operative level's interface for this drill (tmp/op1/design_merged.md FINAL,
tmp/op1/design_opus.md 3; the numbers net/config/operative.json o1). One own group (all units but the lord); every
decide_s from start_s the level answers KEEP or Hold(line) with a pointer into the code's short list; the code only turns
the pointer into a zone (net/operative/opside.py's geometry, the zone moved through lower.Tacticians.apply(moved=True))
and decides nothing.

    E          the enemy piece (operative/teacher.pieces, no lord) nearest the members' centroid C, picked anew each tick
    POINTERS   deploy (the start's zone: the order in force before any decision), L0 (here: the zone placed on the
               members where they stand - opside's HALT form), LS (the stand-off line: the zone moved rigidly so that
               our front is standoff_m from E's front on the axis C -> E, facing E), LM (the dumb move's line: onto E -
               opside's arm M bound; not in the level's list)
    Level(B, att, blocked)   the batch's state: the order in force per battle (skill, pointer, zone, goal, born), the
               mission bit att [B], moved [B] (the zone moved once: the lord follows)
    level.facts(side, raw, card, b, sec)   the tick's facts of battle b (None: no standing member or no E) - the
               teacher's scalars (att, sec, melee, comer, e_close_max, gap, ls_same) and the level's input row
    level.apply(side, raw, b, ptr, f, units, sec)   the pointer's zone given (KEEP is no call)
    level.lord(side, raw, b, f)   the lord's order of the tick after a zone move: ('move', x, z, h) | ('hold',) | None
    INPUT      the names of the level's input row (row()); MOTION - its motion columns (the leakage check zeroes them)
Hygiene (a mask, not a choice): no zone change while a member is in melee.
"""
import math

import torch

from net.operative import cfg
from net.operative import opside as OPS
from net.tactic import raw as TR

POINTERS = ("deploy", "L0", "LS", "LM")
SKILLS = ("hold", "attack", "reserve", "flank")      # (the head's four; only hold open in this drill)
INPUT = ("att", "t", "own_n", "own_melee", "e_n", "gap", "e_right", "e_fwd", "u_sin", "u_cos",
         "sk_hold", "sk_attack", "sk_reserve", "sk_flank", "p_deploy", "p_L0", "p_LS", "p_LM",
         "order_dist", "order_age", "order_to_LS", "to_LS",
         "own_v_mean", "own_v_max", "e_close_mean", "e_close_max", "e_v_mean", "e_v_max", "comer")
MOTION = ("own_v_mean", "own_v_max", "e_close_mean", "e_close_max", "e_v_mean", "e_v_max", "comer")
PLACE_M = 1024.0      # (operative.json place_m: positions / 1024 m)
SPEED_MS = 3.0        # (speeds / 3 m/s: the infantry's run, sim/config/units.json speed.run)
LM_DESTROY_GAP_M = 75.0   # LM/sync_lm_verb keeps cohesive verb='hold' while real_gap > 75m; switches to 'destroy' <= 75m
LM_STALL_MIN_AGE_S = 20.0  # Minimum age (s) of an LM order before a stopped G0 vs non-closing enemy switches to 'destroy'
LS_CLOSE_DESTROY_GAP_M = 55.0  # Even under LS, never lock G0 in passive 'hold' once enemy closes <= 55m or in melee
FAST_ENEMY_RUN_MS = 6.5   # Ignore isolated fast wolf-rats / light cav (run >= 6.5 m/s) unless no slow enemies remain


def real_g0_enemy_gap(side, raw, card, b, visible=True):
    """True 2D physical distance (meters) from actual live standing G0 infantry units (`raw["x"], raw["z"]`)
    to the nearest standing non-fast enemy main-body unit (infantry / monsters / ranged — ignoring isolated
    fast wolf-rats / light cav with `run >= 6.5` unless no slow enemies remain).
    Returns `float('inf')` if no standing G0 or no standing enemy exists."""
    from net.tactic import side as TS
    tac = getattr(side, "tac", None)
    if tac is None:
        return float("inf")
    r0 = b * tac.G
    I = TR.I
    S = raw[b]
    ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0) & ~(S[:, I["s"]] > 0)
    g0_ok = tac.mine[r0] & ok
    if not bool(g0_ok.any()):
        return float("inf")
    own_side = int(round(float(S[g0_ok.nonzero()[0, 0], I["side"]].item())))
    foe = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0)
    if visible:
        foe = foe & (S[:, I["vis"]] > 0)
    if card is not None:
        lord = card[b, :, TS.LORD_CARD] > 0.5
        foe_nl = foe & ~lord
        if bool(foe_nl.any()):
            foe = foe_nl
    if not bool(foe.any()):
        return float("inf")
    is_fast = S[:, I["run"]] >= (FAST_ENEMY_RUN_MS - 1e-4)
    if card is not None:
        is_fast = is_fast | (card[b, :, 5] >= (FAST_ENEMY_RUN_MS / 10.0) - 1e-4)
    foe_main = foe & ~is_fast
    en_use = foe_main if bool(foe_main.any()) else foe
    gx = S[g0_ok, I["x"]].float()
    gz = S[g0_ok, I["z"]].float()
    ex = S[en_use, I["x"]].float()
    ez = S[en_use, I["z"]].float()
    dist = torch.sqrt((gx[:, None] - ex[None, :]) ** 2 + (gz[:, None] - ez[None, :]) ** 2)
    return float(dist.min().item())


def conf():
    return cfg()["o1"]


def geo_conf():
    """opside's numbers with the drill's own laid over (the comer's reach, the lord's; the stand-off is the level's
    own standoff_m - opside's l60_m stays the game probe's arm D)."""
    c = dict(OPS.conf())
    o = conf()
    c.update(comer_gap_m=o["comer_gap_m"], comes_ms=o["comes_ms"], still_ms=o["still_ms"],
             lord_back_m=o["lord_back_m"], lord_regive_m=o["lord_regive_m"])
    return c


class Level:
    def __init__(self, B, att, blocked=None, visible=None, nav=None):
        self.B = B
        # (the teacher's predicates on the seen foes only - the network's selection, design_merged 5; config
        # o1.visible, default False: the legacy teacher of the 22.11 exams)
        self.visible = bool(conf().get("visible", False)) if visible is None else bool(visible)
        self.att = [int(a) for a in att]
        self.geo = OPS.OpScript("D", B=B)
        self.geo.c = geo_conf()
        self.blocked = list(blocked) if blocked is not None else [None] * B
        self.nav = list(nav) if nav is not None else [None] * B
        self.order = [None] * B
        self.moved = [False] * B
        self.lord_pt = [None] * B
        self.lord_held = [False] * B
        self.contact = [False] * B          # (a member was seen in melee at a tick since the zone's first move)
        self.c = conf()

    def _order0(self, side, b, C):
        tac = side.tac
        r0 = b * tac.G
        return {"skill": 0, "ptr": "deploy", "zone": (float(tac.cx[r0]), float(tac.cz[r0]), float(tac.heading[r0])),
                "goal": (float(C[0]), float(C[1])), "born": 0.0}

    def facts(self, side, raw, card, b, sec, visible=None):
        """(module doc) -> dict or None. visible None: the level's own (self.visible)."""
        g = self.geo
        g.blocked = self.blocked[b]
        g.nav = self.nav[b] if hasattr(self, "nav") else None
        g.E[b], g.resel[b] = None, False                 # (E picked anew: the level keeps no memory but its order)
        fc = g._facts(side, raw, card, b, visible=self.visible if visible is None else bool(visible))
        if fc is None:
            return None
        if self.order[b] is None:
            self.order[b] = self._order0(side, b, fc["C"])
        I = TR.I
        S = raw[b]
        C = fc["C"]
        mem, E = fc["mem"], fc["E"]
        vx, vz = S[:, I["vx"]], S[:, I["vz"]]
        sp = torch.sqrt(vx * vx + vz * vz)
        tx, tz = C[0] - fc["x"], C[1] - fc["z"]
        tn = torch.sqrt(tx * tx + tz * tz).clamp(min=1e-6)
        close = (vx * tx + vz * tz) / tn
        ls = g._line(side, fc, b, float(self.c["standoff_m"]), mode="LS")
        L = g.last_L
        ex, ez = fc["Ec"]
        ux, uz = fc["u"]
        gls = (ex - L * ux, ez - L * uz)                   # (the members' frames' centroid on LS)
        o = self.order[b]
        d_ols = math.hypot(o["zone"][0] - ls[0], o["zone"][1] - ls[1])
        f = {"att": self.att[b], "sec": float(sec), "melee": bool(fc["melee"]), "comer": bool(fc["comer"]),
             "e_close_max": float(close[E].max()), "e_close_mean": float(close[E].mean()), "gap": float(fc["gap"]),
             "ls_same": o["ptr"] == "LS" and d_ols <= float(self.c["same_line_m"]),
             "fc": fc, "ls": ls, "gls": gls}
        # the level's input row (INPUT)
        tac = side.tac
        r0 = b * tac.G
        zh = float(tac.heading[r0]) * TR.DEG
        dx, dz = ex - float(C[0]), ez - float(C[1])
        e_r, e_f = dx * math.cos(zh) - dz * math.sin(zh), dx * math.sin(zh) + dz * math.cos(zh)
        rel = fc["h"] * TR.DEG - zh
        sk = [0.0] * 4
        sk[o["skill"]] = 1.0
        pt = [0.0] * 4
        if o["ptr"] in POINTERS:
            pt[POINTERS.index(o["ptr"])] = 1.0
        d_go = math.hypot(float(C[0]) - o["goal"][0], float(C[1]) - o["goal"][1])
        d_ls = math.hypot(float(C[0]) - gls[0], float(C[1]) - gls[1])
        k = PLACE_M
        row = [float(self.att[b]), min(float(sec) / 600.0, 2.0), float(mem.sum()) / 10.0, float(fc["melee"]),
               float(E.sum()) / 10.0, f["gap"] / k, e_r / k, e_f / k, math.sin(rel), math.cos(rel), *sk, *pt,
               d_go / k, min((float(sec) - o["born"]) / 60.0, 5.0), d_ols / k, d_ls / k,
               float(sp[mem].mean()) / SPEED_MS, float(sp[mem].max()) / SPEED_MS,
               f["e_close_mean"] / SPEED_MS, f["e_close_max"] / SPEED_MS,
               float(sp[E].mean()) / SPEED_MS, float(sp[E].max()) / SPEED_MS, float(fc["comer"])]
        assert len(row) == len(INPUT)
        f["row"] = row
        return f

    def apply(self, side, raw, b, ptr, f, units, sec, card=None):
        """The pointer's zone (module doc) through opside's _apply; the order in force set (born = sec).
        LM sets verb='destroy' (decide.VERBS index 0) and skill=1 ('attack') ONLY when real live 2D distance
        (G0 -> nearest non-fast enemy main body) <= 60m OR G0 is already in melee; otherwise keeps verb='hold'
        so the marching infantry wall & 18m corridors stay intact all the way to charge distance."""
        from net.tactic import decide as DC
        g = self.geo
        g.blocked = self.blocked[b]
        g.nav = self.nav[b] if hasattr(self, "nav") else None
        fc = f["fc"]
        frames = None
        if ptr == "LS":
            zone = f["ls"]
            verb = DC.VERBS.index("hold")
            skill = SKILLS.index("hold")
        elif ptr == "LR":
            zone = f["lr"] if "lr" in f else g._line(side, fc, b, float(f.get("lr_gap", self.c["standoff_m"])))
            verb = DC.VERBS.index("hold")
            skill = SKILLS.index("hold")
        elif ptr == "LM":
            zone = f["lm"] if "lm" in f else g._line(side, fc, b, 0.0)
            S = raw[b]
            I = TR.I
            ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0) & ~(S[:, I["s"]] > 0)
            r0_chk = b * side.tac.G
            g0_in_melee = bool((side.tac.mine[r0_chk] & ok & (S[:, I["m"]] > 0)).any().item())
            real_gap = real_g0_enemy_gap(side, raw, card, b, visible=self.visible)
            in_close = g0_in_melee or (real_gap <= LM_DESTROY_GAP_M)
            verb = DC.VERBS.index("destroy") if in_close else DC.VERBS.index("hold")
            skill = SKILLS.index("attack") if in_close else SKILLS.index("hold")
        elif ptr == "L0":
            zone, frames = g._stop(side, fc, b)
            verb = DC.VERBS.index("hold")
            skill = SKILLS.index("hold")
        else:
            raise ValueError(ptr)
        prev_ord = self.order[b] if b < len(self.order) else None
        prev_ptr = prev_ord.get("ptr") if isinstance(prev_ord, dict) else None
        preserve_g2 = (ptr == "L0") or (
            ptr == "LM" and ((prev_ptr == "deploy") or (prev_ord is None and not self.moved[b]))
        )
        g._apply(
            side, raw, b, zone, units, frames, verb=verb,
            allow_ranged_retire=(ptr == "LS"),
            preserve_g2_world_slots=preserve_g2,
        )
        goal = g.goal[b]
        gl = (float(goal[0]), float(goal[1])) if goal is not None else (float(fc["C"][0]), float(fc["C"][1]))
        # Record actual clamped G0 zone from tac (in case rear-border guard shifted G0 forward to keep G2 behind!)
        r0 = b * side.tac.G
        z_final = (float(side.tac.cx[r0].item()), float(side.tac.cz[r0].item()), float(side.tac.heading[r0].item()))
        self.order[b] = {"skill": int(skill), "ptr": ptr, "zone": z_final, "goal": gl, "born": float(sec)}
        self.moved[b] = True

    def sync_lm_verb(self, side, raw, card, b, f=None, sec=None):
        """Upgrade G0 verb from 'hold' -> 'destroy' whenever G0 is in melee (`g0_in_melee`) OR within close contact
        (`real_gap <= 55m` even under `ptr == 'LS'`, or `real_gap <= 75m` for non-LS), OR when `ptr == 'LM'` has
        stalled after initial march (`order_age >= 20s`, G0 stopped: `own_v_max < still_ms` & no G0 `mv`, enemy not
        closing: `e_close_max < comes_ms`, `real_gap > 75m`, e.g. cliff-shortened LM line).
        Keeps advancing infantry wall & 18m corridors intact in 'hold' all the way to 75m charge distance, and never
        locks G0 in passive 'hold' once enemies close to <= 55m, enter melee, or LM stalls without contact."""
        from net.tactic import decide as DC
        from net.tactic import side as TS
        o = self.order[b] if b < len(self.order) else None
        is_ls = isinstance(o, dict) and o.get("ptr") == "LS"
        is_lm = isinstance(o, dict) and o.get("ptr") == "LM"
        tac = getattr(side, "tac", None)
        if tac is None:
            return False
        r0 = b * tac.G
        d_idx = DC.VERBS.index("destroy")
        S = raw[b]
        I = TR.I
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0) & ~(S[:, I["s"]] > 0)
        g0_ok = tac.mine[r0] & ok
        g0_in_melee = bool((g0_ok & (S[:, I["m"]] > 0)).any().item())
        if float(tac.order[r0, d_idx].item()) > 0.5:
            if hasattr(tac, "lm_breakout") and bool(tac.lm_breakout[r0].item()):
                if g0_in_melee or real_g0_enemy_gap(side, raw, card, b, visible=self.visible) <= 110.0:
                    tac.lm_breakout[r0] = False
            return False
        lm_stalled = False
        if not g0_in_melee:
            real_gap = real_g0_enemy_gap(side, raw, card, b, visible=self.visible)
            if is_ls:
                if real_gap > LS_CLOSE_DESTROY_GAP_M:
                    return False
            elif real_gap > LM_DESTROY_GAP_M:
                cur_sec = float(sec) if sec is not None else (
                    float(f["sec"]) if isinstance(f, dict) and f.get("sec") is not None else None
                )
                if (
                    is_lm
                    and cur_sec is not None
                    and math.isfinite(real_gap)
                    and (cur_sec - float(o.get("born", 0.0))) >= LM_STALL_MIN_AGE_S
                    and bool(g0_ok.any())
                ):
                    gc = geo_conf()
                    still_ms = float(gc["still_ms"])
                    comes_ms = float(gc["comes_ms"])
                    vx = S[:, I["vx"]].float()
                    vz = S[:, I["vz"]].float()
                    sp = torch.sqrt(vx * vx + vz * vz)
                    own_v_max = float(sp[g0_ok].max().item())
                    own_mv_any = bool((S[g0_ok, I["mv"]] > 0).any().item())
                    if (own_v_max < still_ms) and (not own_mv_any):
                        own_side = int(round(float(S[g0_ok.nonzero()[0, 0], I["side"]].item())))
                        foe = ok & (S[:, I["side"]].round().long() != own_side) & (S[:, I["side"]] > 0)
                        if self.visible:
                            foe = foe & (S[:, I["vis"]] > 0)
                        if card is not None:
                            lord = card[b, :, TS.LORD_CARD] > 0.5
                            foe_nl = foe & ~lord
                            if bool(foe_nl.any()):
                                foe = foe_nl
                        if bool(foe.any()):
                            is_fast = S[:, I["run"]] >= (FAST_ENEMY_RUN_MS - 1e-4)
                            if card is not None:
                                is_fast = is_fast | (card[b, :, 5] >= (FAST_ENEMY_RUN_MS / 10.0) - 1e-4)
                            foe_main = foe & ~is_fast
                            en_use = foe_main if bool(foe_main.any()) else foe
                            cx = S[g0_ok, I["x"]].float().mean()
                            cz = S[g0_ok, I["z"]].float().mean()
                            tx = cx - S[en_use, I["x"]].float()
                            tz = cz - S[en_use, I["z"]].float()
                            tn = torch.sqrt(tx * tx + tz * tz).clamp(min=1e-6)
                            e_close = (vx[en_use] * tx + vz[en_use] * tz) / tn
                            e_close_max = float(e_close.max().item())
                            lm_stalled = e_close_max < comes_ms
                if not lm_stalled:
                    return False
        tac.order[r0, :len(DC.VERBS)] = 0.0
        tac.order[r0, d_idx] = 1.0
        if hasattr(tac, "lm_breakout"):
            tac.lm_breakout[r0] = bool(lm_stalled)
        if getattr(side, "groups0", None) is not None:
            side.groups0.verb[b, 0] = d_idx
        if isinstance(o, dict):
            o["skill"] = SKILLS.index("attack")
        return True

    def lord(self, side, raw, b, f):
        """The lord's order of this tick after the zone's first move, at most one a tick: ('move', x, z, heading) -
        lord_back_m behind C along u, never ahead of the rearmost member - while the group walks (no member seen in
        melee since the move) and the point moved lord_regive_m from the last one sent, or at once when he stands
        ahead of the rearmost member; after the group's first contact no re-give, only ('hold',) once if a stale MOVE
        left him ahead of the rearmost member; None - nothing (also while he is in melee, routs or is gone)."""
        if not self.moved[b] or f is None:
            return None
        if f["melee"]:
            self.contact[b] = True
        li = side.hide[b].nonzero()[:, 0].tolist()
        if not li:
            return None
        I = TR.I
        L = raw[b, li[0]]
        if not float(L[I["alive"]]) > 0 or float(L[I["r"]]) > 0 or float(L[I["m"]]) > 0:
            return None
        fc = f["fc"]
        ux, uz = fc["u"]
        rear = float(fc["along"][fc["mem"]].min())
        ahead = (float(L[I["x"]]) - float(fc["C"][0])) * ux + (float(L[I["z"]]) - float(fc["C"][1])) * uz > rear
        if self.contact[b]:
            if ahead and self.lord_pt[b] is not None and not self.lord_held[b]:
                self.lord_held[b] = True
                return ("hold",)
            return None
        a = min(-float(self.c["lord_back_m"]), rear)
        px, pz = float(fc["C"][0]) + a * ux, float(fc["C"][1]) + a * uz
        lp = self.lord_pt[b] or (float(L[I["x"]]), float(L[I["z"]]))
        if math.hypot(px - lp[0], pz - lp[1]) <= float(self.c["lord_regive_m"]) and not ahead:
            return None
        self.lord_pt[b] = (px, pz)
        return ("move", px, pz, fc["h"])
