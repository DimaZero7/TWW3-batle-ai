"""Drill T0-2 'pin and strike' of the tactic level (tmp/tactic_slice/design_flank_v2.md; stage0_results.md binding):
the facts of the teacher's rule and the players - each a callable in the place of teacher.drive in lower.Tacticians,
returning the level's output for a tick (tactic/orders.py: module doc). They read the level's input only (orders.Facts:
the rows and the orders in force); the code's masks (orders.masks) stand over all of them.

    pinned(fx)   [R, K] valid(e), in melee, its speed under scripts.APPROACH_MS, and a standing unit of ours (fx.ours) in melee
                 whose formation is within scripts.TOUCH_M of e's
    K            keep everything; a unit that must change (no frame, or the code's causes) holds at the open cell nearest it
    T            the teacher (design section 2): in slot order - in melee: keep; forced: attack the nearest e of cand(i)
                 if any, else hold at the open cell nearest it; free(i) with cand(i): attack the nearest e of cand(i);
                 else keep. cand(i) = {e pinned, open for i, centre within orders.reach_m, i the nearest free unit of its
                 side class to e not yet given an order in this walk}. No memory
    D            dumb move 2: a free unit attacks the nearest valid open enemy within reach, pinned or not (D35: an enemy
                 within 35 m edge to edge - the counter's reach, scripts.CHARGE_M + run x LEAD_S)
    A1           the pilot's player (tmp/tactic_slice/pilot/attack_players.py) as a level output: an enemy touched in
                 melee by a standing unit of mine at this tick and the one before (its memory) gets up to two strikers,
                 one a side (the side by where the unit stands across the enemy's front), each the nearest free unit of
                 that side within reach (free: standing, not in melee, no task); the task ends when the target routs,
                 dies or is unseen, or the unit routs: hold in the frame in force (its deployment frame)
    P4           everyone under 'counter' from the first tick (a reference)
    T_recall     T, and a striker out of melee farther than 30 m from its target (edge to edge) whose target has no other
                 unit of mine within scripts.STICK_M gets 'hold' (a reference; design section 6)
    T_nohyg      T without its melee row; run with lower.Tacticians(hygiene=False) (a reference)
    TC           T, and my units under 'hold' (no target) get 'counter' (the unit script's 'meet': a charge on the enemy
                 coming at the unit within ~35 m) - a reference; P4 is the same without T's attacks (also named C)
    T_wait2, T_nonear, T_nospeed, T_sign   T with one of its four differences from A1 turned to A1's rule (Teacher
                 doc: e pinned on two ticks; free(i) without 'no enemy within STICK_M'; pinned without the speed rule;
                 the nearest free unit by the side's sign); T_a1rules - all four
    TCw          TC with the two-tick wait (the teacher's cause (a) over the default 'counter')
    second(fx)   [R, K] cause (b) 'take the second one': e valid, not in melee, comes at a standing unit u of mine
                 (orders.comes: the unit script's rule of coming) that is in melee or that a nearer coming enemy also
                 comes at
    TIn<R>       TCw + cause (b): a free unit (T's free, and no enemy coming at itself within its counter's reach -
                 come_own) takes the nearest target of either cause; cause (b): e with no holder of an attack order
                 on it (one interceptor an enemy, inside the cap), the unit the nearest such interceptor to e, e's
                 centre within R m; no two-tick wait for (b). TIp / TIi - a pinned target first / a second enemy
                 first, R 150 m (the loose trigger: second(tight=False))
    TIt<R>       TIn<R> with the tight trigger (second(tight=True): u in melee only); TI - the same at
                 R = config orders.second_m. Cause (b) is measured and NOT taught: the game probe `tight` of
                 14.11 has it below 'strike the pinned one' at both engine steps (config _teach_why); TEACH = TCw
    DH, DP       D restricted to enemies that come at one of my units / at none (coming_at), the default skill
    A player built on the level's default (default="config": TIn*, TIt*, TIp, TIi, DH, DP) hands a unit it leaves under
    'hold' without a target config orders.default_skill; K, T, D, D35, TCw, C keep their own fixed skill. Every Teacher
    keeps last_tags {cause (0 none, 1 cause (a), 2 cause (b), 3 a dumb player's), u (the battle's slot of the unit a
    cause (b) target came at), cell (cell())} [r, G] of its last tick (watch.PinWatch's measures by cause)
    TEACH            the drill's teacher and labeller (config orders.teach): its base, the wait read off fx.mt, and the
                 labeller's options of tmp/tactic_slice/review_attack_v23 G.5 - pinned()'s touch, come_own()'s free /
                 reach_m, through_own() (no_through); every other player keeps 4 m, the counter's reach, no through rule
    NetPlayer(net, greedy)  the network (tactic/heads.TacticNet2) as a player: its pointer's attacks, the default by
                 orders.fill_default as TEACH's (class doc)
    Teacher.shut     the branch test's two masks (tactic/replay.py), set by a wrapper before each call: None, or {units,
                 targets} [r, S] bool by the view's rows and the battle's slots - my units closed to every attack order of
                 the walk (they keep the order in force; the default fill still applies) and enemies closed as targets, so
                 the rest of the army does not repair a branch
"""
import torch

from net.tactic import orders as OR
from net.unit import scripts as SC

D35_M = SC.CHARGE_M + 5.0            # D35: 'meet at ~35 m' (scripts.py: the counter's reach, ~35 m edge to edge)
RECALL_M = 30.0                      # T_recall: farther than this from its target (design section 6, a setting)


def pinned(fx, speed=True, touch=None):
    """[R, K] (module doc); speed False: without the speed rule on e (A1's); touch - the edge gap of 'touches', m (None:
    scripts.TOUCH_M, 4 m - every player but TEACH and every measure column: cell, unpinned_attacks)."""
    hold = fx.ours & ~fx.r & fx.m          # [R, K] the witnesses in melee: my units; an anchored row's - the other groups'
    touch = hold[:, :, None] & (fx.gap <= (SC.TOUCH_M if touch is None else float(touch)))     # [R, a, e]
    slow = (fx.speed < SC.APPROACH_MS) if speed else torch.ones_like(fx.valid)
    return fx.valid & fx.m & slow & touch.any(1)


def coming_at(fx):
    """([R, u, e] e comes at my standing unit u - orders.comes, [R, e] the row of the nearest such u by the edge gap, -1
    none): standing enemies only."""
    at = OR.comes(fx) & (fx.mine & ~fx.r)[:, :, None] & (fx.enemy & ~fx.r)[:, None, :]
    gu = torch.where(at, fx.gap, torch.full_like(fx.gap, OR.INF))
    return at, torch.where(at.any(1), gu.argmin(1), torch.full_like(fx.slot, -1))


def second(fx, tight=False, nearest_m=None):
    """([R, e] e is a second enemy, [R, e] the row of its unit u, -1 none): valid, not in melee, and it comes at a
    standing unit u of mine (orders.comes) that is in melee, or (not tight: the loose trigger) that another standing
    enemy coming at it nearer (edge gap) than e also comes at; u the nearest such unit to e. tight: u in melee only -
    the case the game probe meetfar measured (the loose one is true before any melee in an advancing line). Whether a unit of mine already holds an attack order on e
    is the walk's (Teacher: count 0). nearest_m (TIu, review_attack_v22 A.1): instead - the NEAREST standing unit of
    mine that e comes at (coming_at) is in melee and within nearest_m of e edge to edge; u that unit."""
    at, cu = coming_at(fx)
    if nearest_m is not None:
        cuc = cu.clamp(min=0)
        g_u = fx.gap.gather(1, cuc[:, None, :])[:, 0, :]                            # [R, e] gap(u(e), e)
        e = (cu >= 0) & fx.m.gather(1, cuc) & (g_u <= float(nearest_m)) & fx.valid & ~fx.m
        return e, torch.where(e, cu, torch.full_like(cu, -1))
    gu = torch.where(at, fx.gap, torch.full_like(fx.gap, OR.INF))                   # [R, u, e]
    q = at & fx.m[:, :, None] if tight else at & (fx.m[:, :, None] | (gu > gu.amin(2, keepdim=True)))
    gq = torch.where(q, fx.gap, torch.full_like(fx.gap, OR.INF))
    e = q.any(1) & fx.valid & ~fx.m
    return e, torch.where(e, gq.argmin(1), torch.full_like(fx.slot, -1))


def come_own(fx, free=False, reach_m=None):
    """[R, G] a standing enemy comes at my unit g within the unit script's counter reach (scripts.CHARGE_M + its run x
    LEAD_S, edge to edge): the one its own 'counter' meets. free: only enemies out of melee (their m off - mt 0: the
    game sets 'moving' for 3-10 % of a fighting unit's seconds, review_attack_v22 G); reach_m: the reach grows to this
    edge gap, m, where the counter's is shorter (review_attack_v23 A.2; None: the counter's)."""
    cm = OR.comes(fx).gather(1, fx.g_row[:, :, None].expand(-1, -1, fx.K))                # [R, G, e]
    reach = SC.CHARGE_M + fx.run * SC.LEAD_S
    if reach_m is not None:
        reach = reach.clamp(min=float(reach_m))
    foe = fx.enemy & ~fx.r
    if free:
        foe = foe & ~fx.m
    return (cm & foe[:, None, :] & (fx.g_gap <= reach[:, None, :])).any(2)


def through_tag(fx, lateral_m=None):
    """[R, G, K] the tag through_own of an attack label (review_attack_v23 A.1 by the game probe behind,
    game/probe/evidence/behind_game.json): the straight way from g to k crosses a standing unit a of mine
    (through_own) and g's offset across a's facing from a's centre is under lateral_m (config orders.through_tag_m):
    straight behind - a don't-care label; the staggered place (15 m aside) and beyond - a full one."""
    m = float(OR.c_orders()["through_tag_m"]) if lateral_m is None else float(lateral_m)
    hit = through_own(fx, per_unit=True)                                           # [R, G, K, A]
    s0, f0 = fx.s.gather(1, fx.g_row), fx.f.gather(1, fx.g_row)                    # [R, G]
    th = torch.deg2rad(fx.b)[:, None, :]                                           # [R, 1, A]
    off = (s0[:, :, None] - fx.s[:, None, :]) * torch.cos(th) - (f0[:, :, None] - fx.f[:, None, :]) * torch.sin(th)
    return (hit & (off.abs() < m)[:, :, None, :]).any(3)


def through_own(fx, eps=1e-3, per_unit=False):
    """[R, G, K] the straight way from my unit g's centre to row k's centre crosses a standing unit of mine (not g; in
    melee or not; not routing) before it enters k's rectangle: the segment meets that unit's rectangle (the level's
    place, facing, front x depth - orders.Facts) at a parameter below the one where it enters k's (an anvil whose box
    overlaps k's does not count from the side), and g's centre is not inside it (review_attack_v23 A.1). per_unit:
    [R, G, K, A] by the crossed unit's row a."""
    R, G, K = fx.R, fx.G, fx.K
    s0, f0 = fx.s.gather(1, fx.g_row), fx.f.gather(1, fx.g_row)                     # [R, G]
    ds, df = fx.s[:, None, :] - s0[:, :, None], fx.f[:, None, :] - f0[:, :, None]    # [R, G, K] the way to k

    def enter(cs, cf, b, fr, dp, a0s, a0f, das, daf):
        """(t_in, t_out) of the segment a0 + t da against the rectangles (broadcast)."""
        th = torch.deg2rad(b)
        c, sn = torch.cos(th), torch.sin(th)
        ps, pf = a0s - cs, a0f - cf
        lo, hi = None, None
        for ax_s, ax_f, h in ((c, -sn, fr / 2), (sn, c, dp / 2)):          # across (front), along the facing (depth)
            p = ps * ax_s + pf * ax_f
            d = das * ax_s + daf * ax_f
            small = d.abs() < 1e-9
            dd = torch.where(small, torch.ones_like(d), d)
            t1, t2 = (-h - p) / dd, (h - p) / dd
            a = torch.where(small, torch.where(p.abs() <= h, torch.full_like(p, -OR.INF), torch.full_like(p, OR.INF)),
                            torch.minimum(t1, t2))
            z = torch.where(small, torch.where(p.abs() <= h, torch.full_like(p, OR.INF), torch.full_like(p, -OR.INF)),
                            torch.maximum(t1, t2))
            lo = a if lo is None else torch.maximum(lo, a)
            hi = z if hi is None else torch.minimum(hi, z)
        return lo, hi
    # the way's entry into k's own rectangle
    te, _ = enter(fx.s[:, None, :], fx.f[:, None, :], fx.b[:, None, :], fx.front[:, None, :], fx.depth[:, None, :],
                  s0[:, :, None], f0[:, :, None], ds, df)
    te = te.clamp(0.0, 1.0)                                                        # [R, G, K]
    # each unit a of mine against each way (g, k): [R, G, K, A]
    X = lambda t: t[:, None, None, :]                                              # noqa: E731
    lo, hi = enter(X(fx.s), X(fx.f), X(fx.b), X(fx.front), X(fx.depth), s0[:, :, None, None], f0[:, :, None, None],
                   ds[..., None], df[..., None])
    hit = (lo <= hi) & (hi >= 0.0) & (lo <= 1.0)
    inside = (lo < 0.0) & (hi > 0.0)                                               # g's centre inside a
    standing = fx.mine & ~fx.r
    self_g = torch.zeros((R, G, K), dtype=torch.bool, device=fx.s.device)
    self_g.scatter_(2, fx.g_row[..., None], True)                                  # [R, G, A] a is g itself
    ok_a = X(standing) & ~self_g[:, :, None, :]
    cross = hit & ~inside & ok_a & (lo.clamp(min=0.0) < te[..., None] - eps) & fx.mask[:, None, :, None]
    return cross if per_unit else cross.any(3)


CELL_M = (35.0, 60.0, 100.0, 150.0)       # (cell: e's edge distance from my nearest standing unit, the bins' edges)
CELL_CATS = ("pinned", "at_attacker", "at_melee", "at_other", "nobody_standing", "nobody_moving")


def cell(fx, tgt):
    """[R, G] a measure of each unit's target tgt (the battle's slot; -1 none -> -1): CELL_CATS index x 5 + the
    distance bin (CELL_M; 4 beyond). The category: pinned (pinned()); else the nearest standing unit of mine e comes
    at (coming_at) - the attacker itself, a unit in melee, another unit; else nobody - standing (speed under
    scripts.APPROACH_MS) or moving elsewhere."""
    if not bool((tgt >= 0).any()):
        return torch.full_like(tgt, -1)
    k = fx.row_of_slot(tgt)
    kc = k.clamp(min=0)
    mine_s = fx.mine & ~fx.r
    gap_me = torch.where(mine_s[:, None, :], fx.gap, torch.full_like(fx.gap, OR.INF)).amin(2)   # [R, e]
    dbin = torch.bucketize(gap_me, torch.tensor(CELL_M, device=gap_me.device), right=True)
    _, cu = coming_at(fx)
    cuc = cu.clamp(min=0)
    cat = torch.where(cu >= 0, torch.where(fx.m.gather(1, cuc), 2, 3), torch.where(fx.speed < SC.APPROACH_MS, 4, 5))
    cat = torch.where(pinned(fx), 0, cat)                                                     # [R, e]
    g = lambda t: t.gather(1, kc)                                                             # noqa: E731
    c = torch.where(~g(pinned(fx)) & (g(cu) >= 0) & (g(cu) == fx.g_row), 1, g(cat))
    return torch.where(k >= 0, c * 5 + g(dbin), torch.full_like(k, -1))


def _out(v, fr, skill=None, tgt=None, side=None):
    o = v.order
    return {"skill": o["skill"].clone() if skill is None else skill, "target": o["tgt"].clone() if tgt is None else tgt,
            "side": o["side"].clone() if side is None else side, **fr}


def _nearest(score, ok):
    """([R] row, [R] any): the row of the least score [R, K] where ok."""
    s = torch.where(ok, score, torch.full_like(score, OR.INF))
    return s.argmin(1), ok.any(1)


class Keep:
    name = "K"

    def __call__(self, v):
        return _out(v, v.frames())


class Teacher:
    name = "T"

    def __init__(self, melee_row=True, recall=False, dumb=None, counter=False, wait2=False, near=True, speed=True,
                 sign=False, second_m=None, first=None, default=None, restrict=None, tight=False, nearest=False,
                 back=False, co=False, wait_mt=False, touch=None, come_free=False, come_reach=None, no_through=False):
        # dumb: None (T), "reach" (D), "d35" (D35); counter: my units under 'hold' get 'counter' (TC). The four rules
        # where T differs from A1 (the ablation; T's own rule first): wait2 - e pinned at this tick and the one before
        # (A1's memory: by the Tacticians' row and the battle's slot); near False - free(i) without 'no standing enemy
        # within STICK_M'; speed False - pinned without the speed rule; sign - the nearest free unit by the sign of its
        # offset across e's facing line (A1's), not by the side class (axis / left / right).
        # second_m: cause (b) 'take the second one' on (second(): its interceptor's reach, centre to centre, m); first:
        # with both causes - None the nearest target of either, "pin" a pinned target first, "second" a second enemy
        # first; tight - cause (b)'s trigger 'u in melee' only (second()); default "config": my units left under
        # 'hold' without a target get the level's default skill (config orders.default_skill; counter=True is the same with 'counter' fixed); restrict (D only): "coming" - only an
        # enemy that comes at one of my units (DH), "nobody" - only one that comes at none (DP); nearest - cause (b)'s
        # trigger of TIu (second(nearest_m=second_m)); back - a unit whose attack ended (attack, no target) gets the
        # default skill too, as one left under 'hold' (config orders.back_default); co - cause (a) only for a unit no
        # enemy comes at within its counter's reach (come_own: it meets its own; config orders.pin_come_own);
        # wait_mt - the two-tick wait read off the rows' ticks in melee (fx.mt >= 2), not the player's memory. The
        # labeller's options (TEACH reads them from config orders.teach; every other player keeps the defaults): touch -
        # pinned()'s edge gap, m (None: scripts.TOUCH_M); come_free / come_reach - come_own()'s free / reach_m;
        # no_through - a unit is not free for a target when its straight way to it crosses a standing unit of mine
        # (through_own()): not eligible for that target, nor counted as the nearest of its side for it
        self.melee_row, self.recall, self.dumb, self.counter = melee_row, recall, dumb, counter
        self.wait2, self.near, self.speed, self.sign = wait2, near, speed, sign
        self.second_m, self.first, self.restrict, self.tight = second_m, first, restrict, tight
        self.nearest, self.back, self.co, self.wait_mt = nearest, back, co, wait_mt
        self.touch, self.come_free, self.come_reach, self.no_through = touch, come_free, come_reach, no_through
        self.prev_pin = None
        self.idle = SC.COUNTER if counter else None
        if default == "config":
            d = OR.default_skill()
            self.idle = None if d == SC.HOLD else d
        if self.idle is not None:
            self.allow = (SC.HOLD, SC.ATTACK, self.idle)
        self.last_tags = None
        self.shut = None

    def _shut(self, v):
        """([r, G] my units closed to orders, [r, K] enemy rows closed as targets) from self.shut (module doc)."""
        fx = v.fx
        if self.shut is None:
            return torch.zeros_like(fx.able), torch.zeros_like(fx.valid)
        su, se = self.shut["units"], self.shut["targets"]
        S = su.shape[1]
        u = (fx.my >= 0) & (fx.my < S) & su.gather(1, fx.my.clamp(0, S - 1))
        e = (fx.slot >= 0) & (fx.slot < S) & se.gather(1, fx.slot.clamp(0, S - 1)) & fx.mask
        return u, e

    def _pinned(self, v):
        fx = v.fx
        pin = pinned(fx, self.speed, self.touch)
        if not self.wait2:
            return pin
        if self.wait_mt:
            return pin & (fx.mt >= 2)
        N = int(fx.slot.max()) + 1 if fx.slot.numel() else 1
        n = int(v.idx.max()) + 1
        if self.prev_pin is None or self.prev_pin.shape[0] < n or self.prev_pin.shape[1] < N:
            t = torch.zeros((max(n, 1), max(N, 64)), dtype=torch.bool, device=d_dev(fx))
            if self.prev_pin is not None:
                t[:self.prev_pin.shape[0], :self.prev_pin.shape[1]] = self.prev_pin
            self.prev_pin = t
        now_s = torch.zeros((fx.R, self.prev_pin.shape[1]), dtype=torch.bool, device=d_dev(fx))
        now_s.scatter_(1, fx.slot.clamp(min=0), pin & (fx.slot >= 0))
        before = self.prev_pin[v.idx].gather(1, fx.slot.clamp(min=0)) & (fx.slot >= 0)
        self.prev_pin[v.idx] = now_s
        return pin & before

    def _free(self, fx):
        if self.near:
            return fx.free
        idle = (fx.order["skill"] == SC.HOLD) | (fx.order["skill"] == SC.COUNTER)
        return fx.able & ~fx.g_m & (idle | (fx.attack & ~fx.t_valid))

    def _side(self, fx):
        """[R, G, K] the side my units are grouped by for 'the nearest free unit of its side'."""
        if not self.sign:
            return fx.g_side
        th = torch.deg2rad(fx.b)[:, None, :]
        gs, gf = fx.s.gather(1, fx.g_row), fx.f.gather(1, fx.g_row)
        off = (gs[:, :, None] - fx.s[:, None, :]) * torch.cos(th) - (gf[:, :, None] - fx.f[:, None, :]) * torch.sin(th)
        return torch.where(off >= 0, 1, -1)

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        G = fx.G
        reach = float(OR.c_orders()["reach_m"])
        pin = self._pinned(v)
        free = self._free(fx)
        w = OR.Walk(fx)
        skill, tgt, side = v.order["skill"].clone(), v.order["tgt"].clone(), v.order["side"].clone()
        melee = v.melee if self.melee_row else torch.zeros_like(v.melee)
        shut_u, shut_e = self._shut(v)
        elig = fx.able & ~melee & (free | v.must) & ~shut_u            # may be given an order in this walk
        if self.recall:
            k = fx.t_row.clamp(min=0)
            gap_t = fx.g_gap.gather(2, k[..., None])[..., 0]
            others = fx.mine[:, None, :] & ~fx.r[:, None, :] & (fx.gap.gather(1, k[..., None].expand(-1, -1, fx.K))
                                                              <= SC.STICK_M)       # [R, G, a]
            mine_g = torch.zeros_like(others)
            mine_g.scatter_(2, fx.g_row[..., None], True)
            lone = ~(others & ~mine_g).any(2)
            rec = fx.striking & ~fx.g_m & (gap_t > RECALL_M) & lone
            self.n_recall = getattr(self, "n_recall", 0) + int(rec.sum())
        sec_e = sec_u = free_b = None
        if self.second_m is not None:
            sec_e, sec_u = second(fx, self.tight, float(self.second_m) if self.nearest else None)
            free_b = free & ~come_own(fx, self.come_free, self.come_reach)
        come_u = coming_at(fx)[1] if self.restrict is not None else None
        elig_a = elig & ~come_own(fx, self.come_free, self.come_reach) if self.co else elig   # (cause (a)'s own eligible)
        thr = through_own(fx) if self.no_through else None               # [R, G, K] (cause (a) only)
        cause = torch.zeros_like(skill)
        u_of = torch.full_like(tgt, -1)
        for g in range(G):
            a = fx.able[:, g] & ~melee[:, g]
            if not bool(a.any()):
                continue
            if self.recall:
                w.release(g, rec[:, g])
                skill[:, g] = torch.where(rec[:, g], torch.full_like(skill[:, g], SC.HOLD), skill[:, g])
                tgt[:, g] = torch.where(rec[:, g], torch.full_like(tgt[:, g], -1), tgt[:, g])
            go = a & ~shut_u[:, g] & (v.must[:, g] | free[:, g] | (self.recall and rec[:, g]))
            op = w.open(g) & ~shut_e
            cand_b = None
            if self.dumb is None:
                sd = self._side(fx)                                                  # [R, G, K]
                same = sd == sd[:, g:g + 1, :]
                d = fx.g_dist + torch.arange(G, device=d_dev(fx))[None, :, None] * 1e-4      # (ties by slot)
                ea = elig & elig_a
                eak = ea[:, :, None] if thr is None else ea[:, :, None] & ~thr                  # [R, G, 1 | K]
                best = torch.where(same & eak, d, torch.full_like(d, OR.INF)).amin(1)
                cand = pin & op & (fx.g_dist[:, g] <= reach) & (d[:, g] <= best) & eak[:, g]
                if sec_e is not None:
                    # cause (b): an unheld second enemy (no unit of mine holds an attack on it - one interceptor an
                    # enemy), g the nearest interceptor to it (free, no enemy coming at itself) within second_m
                    eb = elig & free_b
                    best_b = torch.where(eb[:, :, None], d, torch.full_like(d, OR.INF)).amin(1)
                    cand_b = (sec_e & op & (w.count == 0) & (fx.g_dist[:, g] <= float(self.second_m))
                              & (d[:, g] <= best_b) & eb[:, g:g + 1])
            elif self.dumb == "reach":
                cand = op & (fx.g_dist[:, g] <= reach)
            else:
                cand = op & (fx.g_gap[:, g] <= D35_M)
            if self.restrict == "coming":
                cand = cand & (come_u >= 0)
            elif self.restrict == "nobody":
                cand = cand & (come_u < 0)
            if cand_b is None:
                k, has = _nearest(fx.g_dist[:, g], cand)
                is_b = torch.zeros_like(has)
            else:
                ka, ha = _nearest(fx.g_dist[:, g], cand)
                kb, hb = _nearest(fx.g_dist[:, g], cand_b)
                if self.first == "pin":
                    is_b = hb & ~ha
                elif self.first == "second":
                    is_b = hb
                else:
                    k2, _ = _nearest(fx.g_dist[:, g], cand | cand_b)
                    is_b = hb & cand_b.gather(1, k2[:, None])[:, 0]
                k = torch.where(is_b, kb, ka)
                has = ha | hb
            att = go & has
            w.give(g, k, att)
            elig[:, g] = elig[:, g] & ~att
            skill[:, g] = torch.where(att, torch.full_like(skill[:, g], SC.ATTACK), skill[:, g])
            tgt[:, g] = torch.where(att, fx.slot.gather(1, k[:, None])[:, 0], tgt[:, g])
            side[:, g] = torch.where(att, w.side[:, g], side[:, g])
            c_g = torch.where(is_b, 2, 1 if self.dumb is None else 3)
            cause[:, g] = torch.where(att, c_g, cause[:, g])
            if sec_u is not None:
                u_of[:, g] = torch.where(att & is_b, fx.slot_of_row(sec_u.gather(1, k[:, None]))[:, 0], u_of[:, g])
            hold = go & v.must[:, g] & ~has                                        # forced, no candidate: hold
            skill[:, g] = torch.where(hold, torch.full_like(skill[:, g], SC.HOLD), skill[:, g])
            tgt[:, g] = torch.where(hold, torch.full_like(tgt[:, g], -1), tgt[:, g])
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        self.last_tags = {"cause": cause, "u": u_of, "cell": cell(fx, tgt)}
        return _out(v, fr, skill, tgt, side)


def d_dev(fx):
    return fx.s.device


class Attack1:
    """A1 through the level (module doc); its memory by the Tacticians' row: the enemies touched at the last tick (by
    the battle's slot) and the sign of each of its tasks (by my slot index)."""
    name = "A1"

    def __init__(self):
        self.touched, self.sign = None, None

    def _mem(self, v, N):
        n = int(v.idx.max()) + 1
        dev = d_dev(v.fx)
        if self.touched is None or self.touched.shape[0] < n or self.touched.shape[1] < N:
            t = torch.zeros((max(n, 1), max(N, 1)), dtype=torch.bool, device=dev)
            sg = torch.zeros((max(n, 1), 64), dtype=torch.long, device=dev)
            if self.touched is not None:
                t[:self.touched.shape[0], :self.touched.shape[1]] = self.touched
                sg[:self.sign.shape[0]] = self.sign
            self.touched, self.sign = t, sg

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        R, G = fx.R, fx.G
        dev = d_dev(fx)
        reach = float(OR.c_orders()["reach_m"])
        hold = fx.mine & ~fx.r & fx.m
        foe = fx.enemy & ~fx.r & ~fx.lord                                           # A1's foe (no speed rule)
        touch = foe & fx.m & (hold[:, :, None] & (fx.gap <= SC.TOUCH_M)).any(1)      # [R, K]
        N = int(fx.slot.max()) + 1 if fx.slot.numel() else 1
        self._mem(v, N)
        now_s = torch.zeros((R, N), dtype=torch.bool, device=dev)
        now_s.scatter_(1, fx.slot.clamp(min=0), touch & (fx.slot >= 0))
        ready_s = now_s & self.touched[v.idx, :N]
        self.touched[v.idx, :N] = now_s
        sign_mem = self.sign[v.idx, :G]
        skill, tgt, side = v.order["skill"].clone(), v.order["tgt"].clone(), v.order["side"].clone()
        task = (skill == SC.ATTACK) & (tgt >= 0)
        # tasks end: the target gone (no standing seen row) or the unit routing - hold in its frame
        k = fx.t_row.clamp(min=0)
        t_ok = (fx.t_row >= 0) & foe.gather(1, k)
        end = task & (fx.my >= 0) & (~t_ok | ~fx.able)
        skill = torch.where(end, torch.full_like(skill, SC.HOLD), skill)
        tgt = torch.where(end, torch.full_like(tgt, -1), tgt)
        task = task & ~end
        free = fx.able & ~fx.g_m & ~task
        w = OR.Walk(fx, skill=skill.clone(), t_row=torch.where(task, fx.t_row, torch.full_like(tgt, -1)),
                    side=side.clone())
        ar = torch.arange(R, device=dev)
        tie = torch.arange(G, device=dev)[None] * 1e-4
        gs, gf = fx.s.gather(1, fx.g_row), fx.f.gather(1, fx.g_row)
        for e in range(N):
            ke = fx.row_of_slot(torch.full((R, 1), e, device=dev, dtype=torch.long))[:, 0]
            ready = ready_s[:, e] & (ke >= 0)
            if not bool(ready.any()):
                continue
            kc = ke.clamp(min=0)
            th = torch.deg2rad(fx.b.gather(1, kc[:, None]))                                  # [R, 1]
            off = (gs - fx.s.gather(1, kc[:, None])) * torch.cos(th) - (gf - fx.f.gather(1, kc[:, None])) * torch.sin(th)
            sign = torch.where(off >= 0, 1, -1)
            dist = fx.g_dist.gather(2, kc[:, None, None].expand(R, G, 1))[..., 0]          # [R, G]
            for sg in (1, -1):
                taken = (task & (tgt == e) & (sign_mem == sg)).any(1)
                cand = free & (sign == sg) & (ready & ~taken)[:, None]
                d = torch.where(cand, dist + tie, torch.full_like(dist, OR.INF))
                g = d.argmin(1)
                ok = cand.any(1) & (dist[ar, g] <= reach)
                for gg in g[ok].unique().tolist():
                    sel = ok & (g == gg) & w.open(gg).gather(1, kc[:, None])[:, 0]
                    if not bool(sel.any()):
                        continue
                    w.give(gg, kc, sel)
                    skill[:, gg] = torch.where(sel, torch.full_like(skill[:, gg], SC.ATTACK), skill[:, gg])
                    tgt[:, gg] = torch.where(sel, torch.full_like(tgt[:, gg], e), tgt[:, gg])
                    side[:, gg] = torch.where(sel, w.side[:, gg], side[:, gg])
                    free[:, gg] = free[:, gg] & ~sel
                    task[:, gg] = task[:, gg] | sel
                    sign_mem[:, gg] = torch.where(sel, torch.full_like(sign_mem[:, gg], sg), sign_mem[:, gg])
        self.sign[v.idx, :G] = sign_mem
        return _out(v, fr, skill, tgt, side)


class Counter:
    name = "P4"
    allow = (SC.HOLD, SC.ATTACK, SC.COUNTER)

    def __call__(self, v):
        fr = v.frames()
        skill = v.order["skill"].clone()
        tgt = v.order["tgt"].clone()
        side = v.order["side"].clone()
        skill = OR.fill_default(v.fx, skill, tgt, SC.COUNTER, command=v.command, side=side)
        return _out(v, fr, skill, tgt, side)


class NetPlayer:
    """The network as a player of lower.Tacticians(player=) (design_attack_v23 section 6 item 5): training, exams and the
    game run one path. net - a heads.TacticNet2; greedy - the pointer's argmax, else sampled. needs_input: the level
    builds inputs.build for it (View.inp, View.command). A unit the pointer gives row k gets 'attack k' (its side
    the one it stands on); every other order stays in force; then orders.fill_default with the level's default (config
    orders.default_skill, orders.back_default) - as TEACH. allow = (hold, attack, the default): else orders.masks
    rejects the fill. last_tags {cause 1 when the chosen target is pinned and waited by the labeller's facts (pinned()
    at orders.teach.touch_m, fx.mt >= 2), else 3; u -1; cell} [r, G] - watch.PinWatch's measures by cause.
    A network with a side head (heads.TacticNet3, drill T0-2): out['approach'] [r, G] - the head's side of each attack
    it gives (0 front elsewhere; read by orders.masks only for a new attack: an order in force keeps its own, a keep keeps
    target, approach and age), the side where the approach is a flank (as SideTeacher); last_tags + approach."""
    name = "N"
    needs_input = True

    def __init__(self, net, greedy=True):
        self.net, self.greedy = net, greedy
        d = OR.default_skill()
        self.idle = None if d == SC.HOLD else d
        self.back = bool(OR.c_orders().get("back_default", False))
        self.allow = (SC.HOLD, SC.ATTACK) + (() if self.idle is None else (self.idle,))
        self.touch = teach_opts()["touch"]
        self.last_tags = None
        self.last = None

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        fast_infer = (getattr(self.net, "kind", "") == "tactic_v4" and not self.net.training
                      and not torch.is_grad_enabled())
        with torch.no_grad():
            if fast_infer:
                o = self.net.act(v, greedy=self.greedy, return_aux=False)
            else:
                o = self.net.act(v, greedy=self.greedy)
        k = o["k"]
        att = k >= 0
        kc = k.clamp(min=0)
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(k), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kc[..., None])[..., 0], v.order["side"])
        exp_hold = o.get("explicit_hold")
        if exp_hold is not None:
            eh = exp_hold & ~att
            skill = torch.where(eh, torch.full_like(skill, SC.HOLD), skill)
            tgt = torch.where(eh, torch.full_like(tgt, -1), tgt)
            side = torch.where(eh, torch.full_like(side, -1), side)
        # Skip legacy fill_default only when TacticNet4 explicitly handles action selection cleanly? No: fill_default with DISABLE_ASSAULT_FILL=True only runs counter/cdl_brace when configured; if exp_hold, keep explicit HOLD unless idle!
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        if fast_infer:
            self.last_tags = None
        else:
            cause = pinned(fx, touch=self.touch) & (fx.mt >= 2)
            cause = torch.where(att, torch.where(cause.gather(1, kc), 1, 3), 0)
            self.last_tags = {"cause": cause, "u": torch.full_like(tgt, -1), "cell": cell(fx, tgt)}
        self.last = o
        res = _out(v, fr, skill, tgt, side)
        if "pos_action" in o:
            res["pos_action"] = o["pos_action"]
            res["pos_logits"] = o["pos_logits"]
        if "action" in o:
            res["action"] = o["action"]
        if "approach" not in o:
            return res
        ap = torch.where(att, o["approach"], torch.zeros_like(o["approach"]))
        side = torch.where(ap > OR.FRONT, ap, side)
        if self.last_tags is not None:
            self.last_tags["approach"] = ap
        res["side"] = side
        res["approach"] = ap
        return res


PLAYERS = {"K": Keep, "T": Teacher, "D": lambda: Teacher(dumb="reach"), "D35": lambda: Teacher(dumb="d35"),
           "A1": Attack1, "P4": Counter, "T_recall": lambda: Teacher(recall=True),
           "T_nohyg": lambda: Teacher(melee_row=False), "TC": lambda: Teacher(counter=True), "C": Counter,
           "T_wait2": lambda: Teacher(wait2=True), "T_nonear": lambda: Teacher(near=False),
           "T_nospeed": lambda: Teacher(speed=False), "T_sign": lambda: Teacher(sign=True),
           "T_a1rules": lambda: Teacher(wait2=True, near=False, speed=False, sign=True),
           "TCw": lambda: Teacher(counter=True, wait2=True),
           "TIn60": lambda: Teacher(default="config", wait2=True, second_m=60.0),
           "TIn100": lambda: Teacher(default="config", wait2=True, second_m=100.0),
           "TIn150": lambda: Teacher(default="config", wait2=True, second_m=150.0),
           "TIp": lambda: Teacher(default="config", wait2=True, second_m=150.0, first="pin"),
           "TIi": lambda: Teacher(default="config", wait2=True, second_m=150.0, first="second"),
           "TI": lambda: Teacher(default="config", wait2=True, second_m=_second_m(), tight=True),
           "TIt60": lambda: Teacher(default="config", wait2=True, second_m=60.0, tight=True),
           "TIt100": lambda: Teacher(default="config", wait2=True, second_m=100.0, tight=True),
           "TIt150": lambda: Teacher(default="config", wait2=True, second_m=150.0, tight=True),
           "DH": lambda: Teacher(dumb="reach", restrict="coming", default="config"),
           "DP": lambda: Teacher(dumb="reach", restrict="nobody", default="config")}


def _second_m():
    return float(OR.c_orders()["second_m"])


# stage 1e (tmp/tactic_slice/review_attack_v22.md A.1-A.6): the bases and their options as named players - a base, then
# '_back' (back to the default after an attack ends), '_co' (cause (a) only for a unit nothing comes at), 'm' at the end
# (the two-tick wait read off fx.mt); TIu - cause (b) only when the nearest unit of mine e comes at is the one in melee,
# within second_m; Dc - D over the default skill
_BASES = {"TCw": dict(default="config", wait2=True),
          "TI": dict(default="config", wait2=True, second="tight"),
          "TIu": dict(default="config", wait2=True, second="nearest"),
          "Dc": dict(default="config", dumb="reach")}


def _variant(base, back=False, co=False, mt=False, **opts):
    o = dict(_BASES[base])
    sec = o.pop("second", None)
    if sec is not None:
        o.update(second_m=_second_m(), tight=True, nearest=sec == "nearest")
    return Teacher(**o, back=back, co=co, wait_mt=mt, **opts)


for _b in _BASES:
    for _bk in (False, True):
        for _co in (False, True):
            for _m in (False, True):
                _n = _b + ("_back" if _bk else "") + ("_co" if _co else "") + ("m" if _m else "")
                if _n not in PLAYERS:
                    PLAYERS[_n] = (lambda b=_b, bk=_bk, co=_co, m=_m: _variant(b, bk, co, m))


def teach_opts():
    """The labeller's options of TEACH from config orders.teach (Teacher's touch, come_free, come_reach, no_through)."""
    t = OR.c_orders()["teach"]
    reach = t.get("come_reach_m")
    return {"touch": t.get("touch_m"), "come_free": bool(t.get("come_own_free", False)),
            "come_reach": None if reach is None else float(reach), "no_through": bool(t.get("no_through", False))}


def _teach():
    """TEACH: the first drill's teacher as the config sets it - orders.teach {base, mt, the labeller's options:
    teach_opts}, orders.back_default, orders.pin_come_own."""
    c = OR.c_orders()
    t = c["teach"]
    return _variant(t["base"], bool(c.get("back_default", False)), bool(c.get("pin_come_own", False)), bool(t["mt"]),
                    **teach_opts())


PLAYERS["TEACH"] = _teach


def choose_sides(fx, order, out, touch=None):
    """[R, G] the approach (orders.APPROACHES) of each NEW attack order in out (skill attack, a target, another order
    than the one in force), in slot order (drill T0-2's teacher, tmp/drill2/design_merged.md decision 3; the numbers
    config orders.side): the target pinned (pinned() at touch) AND frontally (cols.frontal: the anvil's centre within
    frontal_deg of its facing), then among its flanks LEFT / RIGHT that are open (cols.lateral: no other non-routing
    enemy in the band), whose way is clear (cols.ways: the way g -> P >= clear_enemy_m from other enemies, >= clear_own_m
    from my other units), whose extra path <= extra_cap_m, held by no striker (orders.Walk: the orders in force and the
    walk's earlier ones) and on which no new striker of an EARLIER slot of this walk on the same target stands
    (orders.side_of; prior reservations only - a later slot never vetoes) - the least extra path; a tie within TIE_M -
    the side g stands on (its offset across the target's facing, > 0 right) when it is TIE_M or more off the target's
    axis, else LEFT; open - the lateral clearance capped at band_lat_m (the column's value) reaches the cap; none - FRONT. Every other order: FRONT (never read: the masks keep an order in force's own). No memory."""
    from net.tactic import cols as CL
    c = CL.c_side()
    R, G, K = fx.R, fx.G, fx.K
    ap = torch.zeros((R, G), dtype=torch.long, device=fx.s.device)
    new = fx.able & (out["skill"] == SC.ATTACK) & (out["target"] >= 0) & (
        (out["target"] != order["tgt"]) | (order["skill"] != SC.ATTACK))
    if not bool(new.any()):
        return ap
    k = fx.row_of_slot(out["target"])                                              # [R, G]
    w0 = CL.ways(fx)
    # (open: the lateral clearance as the network's column reads it - capped at band_lat_m, a blocker at the cap or
    # beyond is no blocker: cols.side_rows' 1)
    opn = CL.lateral(fx) >= float(c["band_lat_m"])                                 # [R, K, 2]
    feas = (opn[:, None] & (w0["seg_enemy"] >= float(c["clear_enemy_m"])) & (w0["seg_own"] >= float(c["clear_own_m"]))
            & (w0["extra"] <= float(c["extra_cap_m"])))                             # [R, G, K, 2]
    front_ok = pinned(fx, touch=touch) & CL.frontal(fx, SC.TOUCH_M if touch is None else touch)   # [R, K]
    th = torch.deg2rad(fx.b)
    gs, gf = fx.s.gather(1, fx.g_row), fx.f.gather(1, fx.g_row)
    off = (gs[:, :, None] - fx.s[:, None, :]) * torch.cos(th)[:, None, :] - (gf[:, :, None] - fx.f[:, None, :]) * torch.sin(th)[:, None, :]
    w = OR.Walk(fx)
    kc = k.clamp(min=0)
    gside = fx.g_side.gather(2, kc[..., None])[..., 0]                             # [R, G] the side each stands on
    for g in range(G):
        on = new[:, g] & (k[:, g] >= 0)
        if not bool(on.any()):
            continue
        kg = kc[:, g]
        f2 = feas[:, g].gather(1, kg[:, None, None].expand(-1, 1, 2))[:, 0]           # [R, 2]
        # (prior reservations only: the new strikers of EARLIER slots of this walk - what the head of slot g is shown)
        others = new & (k == k[:, g:g + 1]) & (torch.arange(G, device=fx.s.device)[None] < g)
        ok = torch.stack([f2[:, i] & w.flank_free(kg, torch.full_like(kg, s))
                          & ~(others & (gside == s)).any(1) for i, s in enumerate((OR.LEFT, OR.RIGHT))], 1)
        ex = torch.where(ok, w0["extra"][:, g].gather(1, kg[:, None, None].expand(-1, 1, 2))[:, 0],
                         torch.full_like(f2, OR.INF, dtype=torch.float32))
        og = off[:, g].gather(1, kg[:, None])[:, 0]
        # a tie: the side g stands on when it stands TIE_M or more off the target's axis, else LEFT (no roundoff)
        by_off = torch.where(og.abs() >= TIE_M, torch.where(og > 0, OR.RIGHT, OR.LEFT), torch.full_like(kg, OR.LEFT))
        tie = (ex[:, 0] - ex[:, 1]).abs() < TIE_M
        pick = torch.where(tie, by_off, torch.where(ex[:, 0] <= ex[:, 1], OR.LEFT, OR.RIGHT))
        has = on & ok.any(1) & front_ok.gather(1, kg[:, None])[:, 0]
        ap[:, g] = torch.where(has, pick, torch.zeros_like(pick))
        w.give(g, kg, on, approach=ap[:, g])
    return ap


TIE_M = 1.0      # (choose_sides: two flanks whose extra paths differ by less than this, m, are a tie)


class SideTeacher:
    """TEACH2 - drill T0-2's teacher 'side of the strike' (tmp/drill2/design_merged.md): its base (TEACH, the first
    drill's teacher) unchanged for who strikes whom and for the keeps; each new attack order it gives gets its approach
    by choose_sides (out['approach']; masks keep an order in force's own - the side never changes it). last_tags: the
    base's + approach [r, G]. shut goes to the base."""
    name = "TEACH2"

    def __init__(self, base):
        self.base = base
        if hasattr(base, "allow"):
            self.allow = base.allow
        self.touch = getattr(base, "touch", None)
        self.last_tags = None

    def __getattr__(self, name):
        # every other attribute is the base's (the labeller's come_free, come_reach, no_through, ...: tags.tick and
        # learn read them off the teacher - the same dropped-label mask as TEACH's)
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    @property
    def shut(self):
        return self.base.shut

    @shut.setter
    def shut(self, v):
        self.base.shut = v

    def __call__(self, v):
        out = self.base(v)
        ap = choose_sides(v.fx, v.order, out, self.touch)
        out["approach"] = ap
        out["side"] = torch.where(ap > OR.FRONT, ap, out["side"])
        self.last_tags = {**(self.base.last_tags or {}), "approach": ap}
        return out


PLAYERS["TEACH2"] = lambda: SideTeacher(_teach())
HYGIENE_OFF = ("T_nohyg",)


def player(name):
    p = PLAYERS[name]()
    p.name = name
    return p
