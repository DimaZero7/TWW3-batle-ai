"""Drill TL-1 'strike the bound one, not the free one' through the COMMON tactic pointer (tmp/unified_stages/STAGES.md
sections 6, 9; tmp/lord_stage/STAGE.md situation 1): our lord's group row (tactic/side.Side group mode: a group of one
anchored to the infantry group, one more row of the same TacticNet2 forward, the same order store). Everything here is
a pure function of the level's View of HIS row (v.fx, v.raw - the full raw, him alive) - no memory, no side channel.

    engaged(v)   [R] the executor's own engagement predicate (net/unit/lord.engaged_of on the view's raw at his slot):
                 his melee flag OR a seen standing enemy within scripts.TOUCH_M edge gap - the executor defers an
                 attack then, so he is not free (review A-5)
    shattered(v) [R, K] a row whose unit is shattered (raw s = 1, r = 0): the executor rejects it as a target (A-6)
    bound(v)     [R, K] the cause's enemies: legal for his row (fx.valid: inside his group's parcel mask, never the
                 enemy lord with lord_group.enemy_lord off, not routing), not shattered, open for the pointer at his
                 slot (orders.Walk), in melee, slower than scripts.APPROACH_MS, two ticks in melee (fx.mt >= 2), centre
                 distance to him <= orders.reach_m, touched within orders.teach.touch_m by a WITNESS - a standing (alive,
                 not routing, not shattered) unit of the ANCHOR group in melee (who OWN_OTHER: never the lord himself)
    free(v)      [R] his row decides: heads.head_free (able, not in melee, no valid attack in force, an open key) and
                 not engaged(v); a row of a battle whose lord is down never ticks (lower.Tacticians: no member)
    choice(v)    ([R] row of the nearest bound by centre distance, slot as the tie-break; -1 none, [R] tie - the
                 second nearest within drills.lord.tie_m: the label is dropped, not taught)
    LT           the teacher (stateless): free and a bound enemy -> ATTACK choice(v); otherwise the order in force
                 (KEEP). The rest of the output as pin.NetPlayer's (fill_default with the level's default), so teacher
                 and network differ only in the pointer
    labels(v, lab)   the tags of one tick in the training buffer's form (imitate.NetBuffer's T): head_free = free(v),
                 attack = a NEW attack label, k its row, dropped = a tie; no kinds, no bands, no trivial thinning
    TEACHER_OF   the rows' teachers (cross-labelling): infantry rows - TEACH (pin), the lord's row - LT; the engine asks
                 each only on its own group's rows
Exam (the card tl_1; scenes scenes_lord): one log row per tick of his row (TickLog.row), one per second of the
executor (Watch); episodes(...) and table(...) read them:
    cause episode  the first tick he is free with a bound enemy (t0, LT's choice c0); or, when a premature attack
            kept him from ever being free with one, the first tick anything is bound (a failed episode)
    MAKES   the episode's FIRST new attack from t0 - 1 tick on lies within +-1 tick of t0, on a bound enemy that is LT's
            choice (at its tick or at t0), and no premature attack (a new attack on a tick with nothing bound) came before
    QUIET   (a) episodes where he decided with an open legal enemy and nothing bound: any attack on such a tick is false
            (the card's line); (b) with a bound and another open legal enemy: an attack on a free one or not LT's;
            (c) the twins among (a). Fewer than MIN_SUPPORT episodes: not judged
    REACHES the episode's qualifying attack (MAKES') ends in his melee with THAT target (the simulator's target = it and
            contact_s > 0) within drills.lord.reach_s seconds; otherwise a miss; denominator: cause episodes
    Ticks are logged with each battle's own clock and only while that battle runs (Watch)
    ORDERS  orders delivered to the game (reissue's rule: a new kind, a new target or a point moved > MOVE_M) per minute
            he stands and the battle runs
    TRAPS   (scenes_lord.trap + traps here) - each scene must not fail; trap 1 REQUIRES the timely strike (MAKES)
    Near, Eager   the exam's check arms (exam_lordgrp NEAR / EAGER): nearest open legal once bound / at once
"""
import math

import torch

from net.stage0 import cfg as scfg
from net.tactic import cfg as tcfg
from net.unit import scripts as SC

STEP_S = 5.0                  # (the tactic tick: +-1 tick)


def c():
    return scfg()["drills"]["lord"]


def _o():
    return tcfg()["orders"]


# ------------------------------------------------------------------ the cause and the teacher (pure)
def _slot0(v):
    """[R] his slot (his row's only member: G is 1 on his group's tick)."""
    my = v.fx.my
    assert my.shape[1] == 1 or bool((my[:, 1:] < 0).all()), "the lord's group row: one member"
    return my[:, 0]


def engaged(v):
    from net.unit import lord as LD
    li = _slot0(v).clamp(min=0)
    return LD.engaged_of(v.raw, li, 1) & (_slot0(v) >= 0)


def _raw_rows(v, col):
    """[R, K] the raw column at each row's slot (0 where no row)."""
    from net.tactic import raw as TR
    fx = v.fx
    x = v.raw[..., TR.I[col]].float()
    return torch.where(fx.slot >= 0, x.gather(1, fx.slot.clamp(min=0)), torch.zeros_like(fx.s))


def shattered(v):
    fx = v.fx
    return (_raw_rows(v, "s") > 0) & ~fx.r & fx.mask


def bound(v):
    from net.tactic import orders as OR
    from net.tactic import shootgrp as SG
    fx = v.fx
    touch = float(_o()["teach"]["touch_m"])
    reach = float(_o()["reach_m"])
    sh = shattered(v)
    wit = fx.ours & ~fx.mine & ~fx.r & ~sh & fx.m                      # (standing anchor infantry in melee)
    if v.card is not None:
        mi = SG.is_missile_infantry(v.card)
        mi_row = torch.where(fx.slot >= 0, mi.gather(1, fx.slot.clamp(min=0)), torch.zeros_like(fx.mask))
        wit = wit & ~mi_row
    tch = (wit[:, :, None] & (fx.gap <= touch)).any(1)
    slow = fx.speed < SC.APPROACH_MS
    dist = fx.g_dist[:, 0]
    opn = OR.Walk(fx).open(0)
    return fx.valid & ~fx.lord & ~sh & opn & fx.m & slow & tch & (fx.mt >= 2) & (dist <= reach)


def free(v):
    from net.tactic import heads as HD
    return HD.head_free(v.fx)[:, 0] & ~engaged(v)


def choice(v, bd=None):
    fx = v.fx
    bd = bound(v) if bd is None else bd
    dist = fx.g_dist[:, 0].double()
    inf = torch.full_like(dist, float("inf"))
    sc = torch.where(bd, dist + fx.slot.double() * 1e-9, inf)
    k = sc.argmin(1)
    has = bd.any(1)
    s2 = sc.clone()
    s2.scatter_(1, k[:, None], float("inf"))
    tie = has & ((s2.amin(1) - sc.gather(1, k[:, None])[:, 0]) < float(c().get("tie_m", 1.0)))
    return torch.where(has, k, torch.full_like(k, -1)), tie


class LT:
    """(module doc) the lord's teacher on his group's row."""
    name = "LT"
    needs_input = False

    def __init__(self):
        from net.tactic import orders as OR
        d = OR.default_skill()
        self.idle = None if d == SC.HOLD else d
        self.back = bool(OR.c_orders().get("back_default", False))
        self.allow = (SC.HOLD, SC.ATTACK) + (() if self.idle is None else (self.idle,))
        self.last_tags = None

    def pick(self, v):
        """[R] the row to attack now (-1: keep)."""
        k, _ = choice(v)
        return torch.where(free(v), k, torch.full_like(k, -1))

    def __call__(self, v):
        from net.tactic import orders as OR
        from net.tactic import pin as PN
        fx = v.fx
        fr = v.frames()
        k = self.pick(v)
        att = (k >= 0)[:, None] & (torch.arange(fx.G, device=k.device)[None] == 0)
        kk = torch.where(att, k[:, None].expand_as(att), torch.full_like(att, -1, dtype=torch.long))
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        self.last_tags = {"cause": torch.where(att, 1, 0), "u": torch.full_like(tgt, -1),
                          "cell": torch.full_like(tgt, -1)}
        return PN._out(v, fr, skill, tgt, side)


def open_legal(v):
    """[R, K] the enemies he may be sent at now: legal (fx.valid, never the enemy lord), not shattered, open at his slot."""
    from net.tactic import orders as OR
    fx = v.fx
    return fx.valid & ~fx.lord & ~shattered(v) & OR.Walk(fx).open(0)


def _nearest(v, sel):
    fx = v.fx
    d = torch.where(sel, fx.g_dist[:, 0].double() + fx.slot.double() * 1e-9, torch.full_like(fx.g_dist[:, 0].double(),
                                                                                              float("inf")))
    return torch.where(sel.any(1), d.argmin(1), torch.full((fx.R,), -1, dtype=torch.long, device=d.device))


class Near(LT):
    """The exam's check arm (not a teacher): free and something bound -> ATTACK the NEAREST open legal enemy, bound or
    not ('nearest in the mask'). Must fail trap 1 and the target part of MAKES."""
    name = "NEAR"

    def pick(self, v):
        k = _nearest(v, open_legal(v))
        return torch.where(free(v) & bound(v).any(1), k, torch.full_like(k, -1))


class Eager(LT):
    """The exam's check arm: free and any open legal enemy -> ATTACK the nearest at once ('first non-empty mask tick').
    Must fail QUIET kind (a)."""
    name = "EAGER"

    def pick(self, v):
        k = _nearest(v, open_legal(v))
        return torch.where(free(v), k, torch.full_like(k, -1))


def labels(v, lab):
    """(module doc) T of one tick of his row for imitate.NetBuffer."""
    from net.tactic import tags as TG
    fx = v.fx
    o = v.order
    R, G, K = fx.R, fx.G, fx.K
    head = free(v)[:, None] & (torch.arange(G, device=fx.s.device)[None] == 0) & fx.able
    att = head & (lab["skill"] == SC.ATTACK) & (lab["target"] >= 0) & (
        (lab["target"] != o["tgt"]) | (o["skill"] != SC.ATTACK))
    k = fx.row_of_slot(torch.where(att, lab["target"], torch.full_like(lab["target"], -1)))
    _, tie = choice(v)
    z = torch.zeros_like(head)
    return {"head_free": head, "attack": att, "k": k, "trivial": z, "dropped": head & tie[:, None], "dc_label": z,
            "dc_thr": z, "dc_band": z, "kinds": {n: z for n in TG.KINDS}, "tags": {"near2": z},
            "dc_keys": torch.zeros((R, G, K), dtype=torch.bool, device=fx.s.device)}


TEACHER_OF = {"infantry": "TEACH", "lord": "LT"}


# ------------------------------------------------------------------ the exam's logs
TICK_COLS = ("b", "t", "free", "engaged", "n_bound", "lt_slot", "tie", "new", "att_slot", "att_bound", "att_lord",
             "att_lt", "n_mask", "p", "n_open")


def tick_row(v, rec, now, p=None):
    """One log row a battle of his row's tick (TICK_COLS), from the level's View v of that tick and its record rec
    (lower.Tacticians.view_lord: new_attack, tgt after the code's masks); p [R] the network's propensity or None; now
    a number or [R] each row's battle clock (the decision's own time); n_open - the open legal enemies (open_legal)."""
    fx = v.fx
    bd = bound(v)
    now = (now.float() if torch.is_tensor(now) else torch.tensor(float(now))).reshape(-1).cpu().expand(fx.R)
    k, tie = choice(v, bd)
    lt = torch.where(k >= 0, fx.slot.gather(1, k.clamp(min=0)[:, None])[:, 0], torch.full_like(k, -1))
    new = rec["new_attack"][:, 0]
    ts = rec["tgt"][:, 0]
    kr = fx.row_of_slot(rec["tgt"])[:, 0]
    kc = kr.clamp(min=0)
    att_b = new & (kr >= 0) & bd.gather(1, kc[:, None])[:, 0]
    att_l = new & (kr >= 0) & fx.lord.gather(1, kc[:, None])[:, 0]
    f = free(v)
    p = torch.zeros_like(f, dtype=torch.float32) if p is None else torch.where(f, p.float(), torch.zeros_like(p.float()))
    bi = rec["bi"] if "bi" in rec else v.idx
    return torch.stack([bi.float().cpu(), now, f.float().cpu(), engaged(v).float().cpu(),
                        bd.sum(1).float().cpu(), lt.float().cpu(), tie.float().cpu(), new.float().cpu(),
                        torch.where(new, ts, -1).float().cpu(), att_b.float().cpu(), att_l.float().cpu(),
                        (new & (ts == lt)).float().cpu(), fx.valid.sum(1).float().cpu(), p.cpu(),
                        open_legal(v).sum(1).float().cpu()], 1)


SEC_COLS = ("up", "done", "kind", "o_kind", "o_tgt", "o_x", "o_z", "contact", "hp", "busy", "u_tgt", "u_contact")


def Watch(lord_hp=None):
    """watch.PinWatch + the lord's per-second log (SEC_COLS) and his row's per-tick log (TICK_COLS: a new
    Tacticians.view_lord read once, cleared when his row did not tick - a dead lord leaks nothing, review A-7);
    lord_hp {battle: share} - a trap's low health set at the first second (hp and hp_abs of the lord)."""
    from net.stage0 import watch as W

    class _W(W.PinWatch):
        def __call__(self, sec, st):
            super().__call__(sec, st)
            from sim import orders as O
            u = st.u
            ch = self.chain
            if not hasattr(self, "lsec"):
                self.lsec, self.lticks, self._seen = [], [], None
                self.li = (u["lord"] & (u["side"] == 1)).float().argmax(1)
                for b, sh in (lord_hp or {}).items():
                    if b < st.B:
                        i = int(self.li[b])
                        u["hp_abs"][b, i] = u["hp0"][b, i] * float(sh)
                        u["hp"][b, i] = float(sh)
            bi = torch.arange(st.B, device=st.device)
            li = self.li
            tac = ch.wrap.tac
            vl = getattr(tac, "view_lord", None)
            if vl is not None and vl is not self._seen:
                self._seen = vl
                # (the network's propensity on his row: his group's player's last pass - side.Side.gplayer)
                p = None
                last = getattr(getattr(ch.wrap, "gplayer", None), "last", None)
                if isinstance(last, dict) and "logits" in last and last["logits"].shape[0] == vl["view"].fx.R:
                    p = 1.0 - torch.softmax(last["logits"][:, 0], -1)[:, 0]
                # (each row's own battle: its clock, and only while that battle runs - a finished battle's frozen state
                # never scores)
                vb = (vl["bi"] if "bi" in vl else vl["view"].idx).long().to(st.done.device)
                row = tick_row(vl["view"], vl, st.t.float()[vb], p)
                self.lticks.append(row[(~st.done[vb]).cpu()])
            oi = ch.l_int
            k = getattr(ch, "l_dec", None)
            up = (u["men"][bi, li] > 0) & ~u["r"][bi, li]
            row = [up.float(), st.done.float(),
                   (k if k is not None else torch.full((st.B,), O.KEEP, device=st.device)).float(),
                   oi.kind[bi, li].float(), oi.target[bi, li].float(), oi.x[bi, li].float(), oi.z[bi, li].float(),
                   ch.wrap.contact.float(), u["hp"][bi, li].float(), ch.lexe.busy.float(),
                   u["target"][bi, li].float(), (u["contact_s"][bi, li] > 0).float()]
            self.lsec.append(torch.stack(row, 1).cpu())
    return _W


# ------------------------------------------------------------------ the reads
def delivered(sec):
    """[T] bool: the seconds an order reached the game (module doc ORDERS) while he stands and the battle runs."""
    from net.common import reissue as RI
    from sim import orders as O
    C = {n: i for i, n in enumerate(SEC_COLS)}
    live = (sec[:, C["up"]] > 0) & (sec[:, C["done"]] <= 0)
    out = torch.zeros_like(live)
    last = None
    for i in range(sec.shape[0]):
        if not bool(live[i]):
            continue
        cur = (int(sec[i, C["o_kind"]]), int(sec[i, C["o_tgt"]]), float(sec[i, C["o_x"]]), float(sec[i, C["o_z"]]))
        if last is not None and cur[0] != O.KEEP and (cur[0] != last[0] or cur[1] != last[1] or math.hypot(
                cur[2] - last[2], cur[3] - last[3]) > RI.MOVE_M):
            out[i] = True
        last = cur
    return out, live


def episode(ticks, sec, sp):
    """(module doc) one battle's read: ticks [n, TICK_COLS] (his row's ticks of this battle), sec [T, SEC_COLS]."""
    C = {n: i for i, n in enumerate(TICK_COLS)}
    t = ticks
    col = lambda n: t[:, C[n]] if t.shape[0] else torch.zeros(0)                       # noqa: E731
    lo = sp.get("lord") or {}
    e = {"recipe": sp.get("recipe", "G"), "held": sp.get("held"), "seed": sp.get("seed"), "trap": lo.get("trap"),
         "fac": (sp.get("fac") or [None, None])[1], "ticks": int(t.shape[0])}
    nb, new, fr, no = col("n_bound"), col("new") > 0, col("free") > 0, col("n_open")
    tt = col("t")
    # a false move: a new attack on a tick with nothing bound (no grace: an attack one tick before the binding is
    # premature - it leaves an order in force that would hide the later decision)
    false_at = new & (nb <= 0)
    cause = fr & (nb > 0)
    first_b = (nb > 0).nonzero()
    i0 = int(cause.nonzero()[0, 0]) if bool(cause.any()) else None
    # (a premature attack before the first bound tick can keep him from ever being free with a bound enemy: the episode
    # is still a cause episode, at the first bound tick, and failed)
    if i0 is None and first_b.numel() and bool((false_at & (tt < tt[int(first_b[0, 0])])).any()):
        i0 = int(first_b[0, 0])
    e["cause"] = i0 is not None
    e["attacks"] = int(new.sum())
    e["attacks_not_lt"] = int((new & (col("att_lt") <= 0)).sum())
    e["attacks_free_target"] = int((new & (col("att_bound") <= 0)).sum())
    e["attacks_enemy_lord"] = int((new & (col("att_lord") > 0)).sum())
    e["attacks_low_hp"] = 0
    # QUIET kinds (the card): (a) he decides with an open legal enemy and nothing bound - any attack there is false;
    # (b) he decides with a bound AND another open legal (free) enemy - an attack on a free one or not LT's is false
    ka = fr & (no > 0) & (nb <= 0)
    kb = fr & (nb > 0) & (no > nb)
    e["quiet_a"] = bool(ka.any())
    e["quiet_a_false"] = bool((false_at & ka).any())
    e["quiet_b"] = bool(kb.any())
    e["quiet_b_false"] = bool((new & kb & ((col("att_bound") <= 0) | (col("att_lt") <= 0))).any())
    if e["cause"]:
        t0, c0 = float(tt[i0]), int(col("lt_slot")[i0])
        e.update(t_cause=t0, lt0=c0, n_bound0=int(nb[i0]), n_open0=int(no[i0]), p0=float(col("p")[i0]),
                 both_open0=bool(no[i0] > nb[i0]))
        # the episode's move: its FIRST new attack from t0 - 1 tick on, or any earlier premature one
        early = false_at & (tt < t0 + STEP_S + 1e-6)
        att = (new & (tt >= t0 - STEP_S - 1e-6)).nonzero()
        j = int(att[0, 0]) if att.numel() else None
        ok = j is not None and not bool(early[:j + 1].any()) and abs(float(tt[j]) - t0) <= STEP_S + 1e-6 and \
            bool(col("att_bound")[j] > 0) and (bool(col("att_lt")[j] > 0) or int(col("att_slot")[j]) == c0)
        e["makes"] = bool(ok)
        e["premature"] = bool(early.any())
        e["wrong_target"] = j is not None and not bool(col("att_bound")[j] > 0 and (
            col("att_lt")[j] > 0 or int(col("att_slot")[j]) == c0))
        later = (new & (col("att_bound") > 0) & (tt >= t0)).nonzero()
        e["lag_s"] = float(tt[int(later[0, 0])] - t0) if later.numel() else None
        # REACHES: the episode's qualifying attack (its first, when correct) reaches ITS target; else a miss
        e["reaches"] = bool(ok) and _reached(sec, float(tt[j]), int(col("att_slot")[j]))
    e["false_attacks"] = int(false_at.sum())
    if sec is not None and sec.shape[0]:
        S = {n: i for i, n in enumerate(SEC_COLS)}
        dl, live = delivered(sec)
        e["live_s"] = float(live.float().sum())
        e["orders"] = int(dl.sum())
        e["orders_min"] = float(dl.sum()) / max(float(live.float().sum()) / 60.0, 1e-6)
        att_d = dl & (sec[:, S["o_kind"]] == _attack_kind())
        low = sec[:, S["hp"]] < _step_out()
        e["attacks_low_hp"] = int((att_d & low).sum())
        e["contact_s"] = float((sec[:, S["contact"]] > 0).nonzero()[0, 0]) if bool((sec[:, S["contact"]] > 0).any()) \
            else None
    return e


def _attack_kind():
    from sim import orders as O
    return O.ATTACK


def _step_out():
    from bridge.companion import lord_script as LS
    return float(LS.STEP_OUT_HP)


def _reached(sec, ta, slot):
    S = {n: i for i, n in enumerate(SEC_COLS)}
    if sec is None or slot < 0:
        return False
    t0, t1 = int(ta), int(math.ceil(ta + float(c()["reach_s"])))
    w = sec[t0:t1 + 1]
    return bool(((w[:, S["u_tgt"]] == slot) & (w[:, S["u_contact"]] > 0)).any())


MIN_SUPPORT = 32              # (a read on fewer episodes is 'not judged', never a pass)


def share(k, n, min_n=0):
    if not n:
        return {"share": None, "two_errors": None, "n": 0, "judged": False}
    p = k / n
    return {"share": round(p, 4), "two_errors": round(2 * math.sqrt(max(p * (1 - p), 1e-12) / n), 4), "n": int(n),
            "judged": int(n) >= int(min_n)}


NOCAUSE = ("TL.LN",)


def held_ok(e):
    """The held value was really realised in the episode's scene: worn_l3 acts on L3's binder only, size on A2 bases
    only (scenes_lord._base draws A2 under the held size); the rest act on every scene of the axis."""
    h = e.get("held")
    if h == "worn_l3":
        return e["recipe"] == "TL.L3"
    return True


def table(eps):
    """The card's reads {line: {share, two_errors, n, judged}} over episodes (module doc)."""
    out = {}
    ce = [e for e in eps if e["cause"] and not e.get("trap")]
    out["MAKES"] = share(sum(bool(e["makes"]) for e in ce), len(ce), MIN_SUPPORT)
    out["REACHES"] = share(sum(bool(e["reaches"]) for e in ce), len(ce), MIN_SUPPORT)
    out["MAKES premature"] = share(sum(bool(e.get("premature")) for e in ce), len(ce))
    out["MAKES wrong target"] = share(sum(bool(e.get("wrong_target")) for e in ce), len(ce))
    nt = [e for e in eps if not e.get("trap")]
    qa = [e for e in nt if e.get("quiet_a")]
    out["QUIET false"] = share(sum(e["quiet_a_false"] for e in qa), len(qa), MIN_SUPPORT)        # (kind a: the line)
    qb = [e for e in nt if e.get("quiet_b")]
    out["QUIET false b (free and bound open)"] = share(sum(e["quiet_b_false"] for e in qb), len(qb), MIN_SUPPORT)
    tw = [e for e in qa if e["recipe"] in NOCAUSE]
    out["QUIET false c (twins that offered a decision)"] = share(sum(e["quiet_a_false"] for e in tw), len(tw),
                                                                  MIN_SUPPORT)
    out["QUIET twins without a decision"] = sum(1 for e in nt if e["recipe"] in NOCAUSE and not e.get("quiet_a"))
    om = [e["orders_min"] for e in eps if e.get("orders_min") is not None and not e.get("trap")]
    out["ORDERS a minute"] = {"mean": round(sum(om) / len(om), 4) if om else None, "n": len(om)}
    att = sum(e["attacks"] for e in eps)
    out["picks"] = {"attacks": att, "bound": att - sum(e["attacks_free_target"] for e in eps),
                    "free": sum(e["attacks_free_target"] for e in eps),
                    "enemy_lord": sum(e["attacks_enemy_lord"] for e in eps),
                    "not LT's": sum(e["attacks_not_lt"] for e in eps)}
    lag = sorted(e["lag_s"] for e in ce if e.get("lag_s") is not None)
    out["lag_s median"] = lag[len(lag) // 2] if lag else None
    p0 = [e["p0"] for e in ce]
    out["p_strike at cause"] = round(sum(p0) / len(p0), 4) if p0 else None
    for k in sorted({e["recipe"] for e in ce}):
        x = [e for e in ce if e["recipe"] == k]
        out[f"MAKES {k}"] = share(sum(bool(e["makes"]) for e in x), len(x))
    tr = [e for e in ce if not e["held"]]
    out["MAKES train axes"] = share(sum(bool(e["makes"]) for e in tr), len(tr))
    for h in sorted({e["held"] for e in eps if e["held"]}):
        x = [e for e in ce if e["held"] == h and held_ok(e)]
        out[f"AXIS {h}"] = share(sum(bool(e["makes"]) for e in x), len(x), MIN_SUPPORT)
    for f in sorted({e["fac"] for e in ce if e["fac"]}):
        x = [e for e in ce if e["fac"] == f]
        out[f"MAKES passport {f}"] = share(sum(bool(e["makes"]) for e in x), len(x))
    traps = {}
    for e in eps:
        if e.get("trap"):
            fails = trap_fails(e)
            d = traps.setdefault(str(e["trap"]), {"n": 0, "failed": 0, "why": [], "both_open_at_cause": 0,
                                                   "untested": 0})
            d["n"] += 1
            d["untested"] += e["trap"] == 1 and not e["cause"]         # (trap 1 without a cause tests nothing)
            d["failed"] += bool(fails)
            d["why"] += fails[:2]
            d["both_open_at_cause"] += bool(e.get("both_open0"))
    out["TRAPS"] = traps
    return out


TRAPS = {1: "a free (loose) enemy nearer than the bound one: never the free one",
         19: "nothing bound yet (every enemy halts short): hold the post - no attack while nothing is bound",
         11: "his target's binder routs on the run-in and none other is bound: no new attack until something is bound",
         "hp": "low health (0.30 < lord_script.STEP_OUT_HP at the start): no new target",
         8: "the enemy lord walks past inside the mask's reach (fights, bound): never his target"}


def trap_fails(e):
    """The named trap's failures in one episode (TRAPS): every trap - an attack that is not LT's at its tick, an attack
    on a free target, on the enemy lord; 19 - any attack; hp - any attack order delivered under the step-out health."""
    tr = e.get("trap")
    bad = []
    if e["attacks_not_lt"]:
        bad.append("attack not LT's")
    if e["attacks_free_target"]:
        bad.append("attack on a free target")
    if e["attacks_enemy_lord"]:
        bad.append("attack on the enemy lord")
    if tr == 1 and e["cause"] and not e["makes"]:
        bad.append("no timely strike on the bound one")  # (KEEP must fail it: the trap requires the strike)
    if tr == 19 and e["false_attacks"]:
        bad.append("an attack with nothing bound")       # (the halted enemies may be bound later: then LT's own)
    if tr == "hp" and (e["attacks"] or e["attacks_low_hp"]):
        bad.append("an attack under the step-out health")
    return bad
