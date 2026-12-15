"""The tactic level's one side wrapper (tmp/tactic_slice/design_attack_v23.md section 6 item 6): the simulator's
stage0/battle.TacticSide (its adapter to the simulator's state) and the bridge's companion run the level through it the
same way - one group = my units but the lord, the lord's raw row hidden (not alive: no group, no tile; he holds), the
zone from the spec or tactic/zfit.zone_for, a single lower.Tacticians.apply and shape at the first tick, then every
decide_s (5 s) Tacticians.tick(raw, card, bounds, now) under a player of tactic/pin.py (TEACH, C, pin.NetPlayer, ...).

    Side(player, hygiene=True, device, lord_player=None, lord_labeller=None)   lord_player: our lord commanded by the
              level too (tactic/lordtac.py; the first hidden row of each battle is his): the tick keeps his raw row
              unhidden and hands it down (lower.Tacticians lord_raw), pass 1 still gets the raw with him hidden; None -
              the level as before
    start(x, z, b, mine, hide, zones=None)   [B, N]: the slots' places and facings at the start, in the raw state's frame
              (the simulator's battle frame; the game's map coordinates), mine - my units but the lord, hide - the rows
              hidden from the level (my lord); zones [B] the spec's {cx, cz, heading, line, rows, cols, worst} or None
              (zfit.zone_for on the slot order, the course the first unit's facing; config orders.zone_fit off or no
              zone found - a line 1 x n on the units' middle)
    tick(raw, card, bounds, now, sim=None)   the level's tick (raw [B, N, len(raw.RAW)], card [B, N, 69] passport.table,
              bounds - a flat battle's half size (None: none), now - the battle's second; sim the simulator's state, a
              tagger's - None on the bridge)
    of_raw(raw, card, own=1)  (x, z, b, mine, hide) of a raw state at the battle's start: my units the alive rows of side
              own, the lord by the passport's caste (the card's column of rows' LORD_COL) - the companion's start
After tick: tac (lower.Tacticians: orders_of(), areas(), view, counts()), worst [B] (the zone's worst first move, m).

Group mode (Side(group=True); stage0.json lord_script 'group'): the groups from THE builder groups.stage0 - the infantry
one group exactly as before, our lord (hide) a group of one ANCHORED to it, both rows of one Tacticians (G 2) under the
SAME player and order store; no lord player, no lord store. The infantry's rows tick on the raw with the lord hidden
(their inputs as before), then the lord's row on the raw with him alive (the infantry his own other units). His group's
parcel by code every tick (parcel()), the default of the level above until an operative commands it:
    zone      his post (the executor's post rule, net/unit/lord.T2._post / lord_script._post - posts(x, z, heading, ok)
              given by the caller after each executor second) - before one, where he stands, the anchor's heading
    mask      empty until the anchor group's first melee contact (a member's m on a tick); from then on the anchor's
              opponents: every seen, alive, not routing enemy within scripts.CHARGE_M edge gap of a standing member
              (fighting it or facing it at a charge's reach), never the enemy lord - with config stage0.json
              lord_group.enemy_lord on also the enemy lord on the same leash (CHARGE_M of a standing member), not
              while our lord's hp < lord_script.STEP_OUT_HP; empty while he steps out (busy). The mask is the one
              place of his legality: the pointer's keys (orders.Facts bind), the order's end (ended_off_mask); the
              side channel's lordtac (CANCEL, legal) never runs in this mode. Empty: the level can
              only keep him
    verb      hold (as the infantry's: T0-1 never saw another command)
lord_cmd() [B] his target in the common store (-1 none), lord_drop(mask, code) the executor's drop cleared there.
His row's player is his group's own (group_player, else group_copy(player): its own driver state and recorder - a
tags.Record's labels and hook rows carry View.grp 1 - the same network weights) and draws from its own random stream.
The caller each executor second, before his decision: second(raw, card) - the contact latched, a command off legal()
dropped ('off_mask'); at a tick, before it: posts() of this second's post (the executor's peek_post).
"""
import contextlib
import types

import torch

from net.tactic import cfg
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import rows as RW

LORD_CARD = int(RW.ROW[OR.LORD_COL][1:])       # (the passport card's column of the caste 'lord': rows' p36)
GROUP_SEED = 0x10D                             # (group mode: the lord's group's own random stream starts here)
DROPS = ("gone", "step_out", "off_mask")       # (group mode: the lord's command drops - executor's, second()'s)


def of_raw(raw, card, own=1):
    """(module doc)."""
    I = TR.I
    alive = raw[..., I["alive"]] > 0
    ours = (raw[..., I["side"]].round().long() == int(own))
    lord = card[..., LORD_CARD] > 0.5
    return raw[..., I["x"]], raw[..., I["z"]], raw[..., I["b"]], ours & alive & ~lord, ours & lord


def split_ranged(mine, card):
    """(infantry [B, N], ranged [B, N]) splitting mine by missile_infantry passport caste (p39)."""
    from net.tactic import shootgrp as SG
    ranged = mine & SG.is_missile_infantry(card)
    return mine & ~ranged, ranged


def zone_of(places, course, spec_zone=None):
    """{cx, cz, heading, line, rows, cols, worst} of one battle's group (module doc: start)."""
    import math
    from net.tactic import zfit
    from net.tactic import zone as ZN
    fit = bool(cfg()["orders"]["zone_fit"])
    if spec_zone is not None and fit:
        return spec_zone
    zn = zfit.zone_for(places, course) if (fit and places) else None
    if zn is None:
        n = max(len(places), 1)
        mx = sum(p[0] for p in places) / n if places else 0.0
        mz = sum(p[1] for p in places) / n if places else 0.0
        rows, cols = 1, min(n, ZN.MAX_TILES)
        cx, cz = mx, mz
        if places:
            tile = float(cfg()["tile_m"])
            fr = float(cfg()["orders"]["frame_m"])
            sf = [zfit.local(mx, mz, course, p[0], p[1]) for p in places]
            s_lo, s_hi = min(s for s, _ in sf), max(s for s, _ in sf)
            f_lo, f_hi = min(f for _, f in sf), max(f for _, f in sf)
            cs, cf = 0.5 * (s_lo + s_hi), 0.5 * (f_lo + f_hi)
            cx, cz = zfit.world(mx, mz, course, cs, cf)
            need_w = (s_hi - s_lo) + fr
            need_d = (f_hi - f_lo) + fr
            min_t = min(n, ZN.MAX_TILES)
            cands = [
                (r * c, max(r, c), r, c)
                for r in range(1, ZN.MAX_TILES + 1)
                for c in range(1, ZN.MAX_TILES + 1)
                if min_t <= r * c <= ZN.MAX_TILES
                and c * tile >= need_w - 1e-6
                and r * tile >= need_d - 1e-6
            ]
            if cands:
                _, _, rows, cols = min(cands)
            else:
                all_g = [
                    (max(0.0, need_w - c * tile) + max(0.0, need_d - r * tile), r * c, r, c)
                    for r in range(1, ZN.MAX_TILES + 1)
                    for c in range(1, ZN.MAX_TILES + 1)
                    if min_t <= r * c <= ZN.MAX_TILES
                ]
                if all_g:
                    _, _, rows, cols = min(all_g)
        zn = {"cx": cx, "cz": cz, "heading": course, "line": rows == 1, "rows": rows, "cols": cols, "worst": float("nan")}
    return zn


def _inner(p):
    """The players a wrapper holds (tags.Record main / lab, a forwarding wrapper's _drv, imitate.Disturb t,
    pin.SideTeacher base)."""
    d = getattr(p, "__dict__", {})
    return [d[k] for k in ("main", "lab", "_drv", "t", "base") if k in d and d[k] is not None]


def _refuse_side_channel(p, depth=0):
    """(the side channel's network - TacticNet4 / its LordHead, kind tactic_v4 - is not for the group's row)"""
    try:
        net = getattr(p, "net", None)
    except Exception:                                                     # noqa: BLE001 (a forwarding wrapper)
        net = None
    if type(net).__name__ == "TacticNet4" or hasattr(net, "lord_head") or hasattr(net, "lord"):
        raise ValueError("group mode: a tactic_v4 / LordHead network is the side channel's - the lord's group row runs "
                         "the infantry's own pointer (TacticNet2 / 3)")
    if depth < 4:
        for q in _inner(p):
            _refuse_side_channel(q, depth + 1)


def _shared(p, memo, depth=0):
    """memo for copy.deepcopy: every torch module the player holds kept as is (the same network weights)."""
    if isinstance(p, torch.nn.Module):
        memo[id(p)] = p
        return
    if depth > 4:
        return
    for v in getattr(p, "__dict__", {}).values():
        if isinstance(v, torch.nn.Module):
            memo[id(v)] = v
        elif hasattr(v, "__dict__") and not isinstance(v, (type, types.FunctionType, types.MethodType)):
            _shared(v, memo, depth + 1)


def group_copy(p):
    """A player for another group of the same level: its own driver state (memories keyed by the battle - pin.Teacher
    prev_pin, Attack1's, a recorder's counts and labels), the same network weights. tags.Record -> a new Record around
    copies of its driver and labeller with the same hook (the buffer gets the group's rows, View.grp names them); a
    forwarding wrapper (its _drv) -> a copy of what it wraps; a player with group_copy() -> its own; else a deep copy
    sharing the torch modules."""
    import copy
    from net.tactic import tags as TG
    if isinstance(p, TG.Record):
        r = TG.Record(group_copy(p.main), group_copy(p.lab), keep_raw=p.keep_raw, hook=p.hook)
        r.needs_input = p.needs_input
        return r
    d = getattr(p, "__dict__", {})
    if "_drv" in d:
        return group_copy(d["_drv"])
    if hasattr(type(p), "group_copy"):
        return p.group_copy()
    memo = {}
    _shared(p, memo)
    return copy.deepcopy(p, memo)


class Side:
    """(module doc)"""

    def __init__(self, player, hygiene=True, device="cpu", group=False, group_player=None, ranged_group=False,
                 escort_group=False, shooter_reeval=False, shooter_calm=False, contextual_open=False,
                 ctx_reeval_s=10.0, lord_rescue_open=False, pos_reposition_open=False):
        self.player, self.hygiene, self.device = player, hygiene, device
        self.group = bool(group)
        self.ranged_group = bool(ranged_group)
        self.escort_group = bool(escort_group)
        self.shooter_reeval = bool(shooter_reeval)
        self.shooter_calm = bool(shooter_calm)
        self.contextual_open = bool(contextual_open)
        self.ctx_reeval_s = float(ctx_reeval_s)
        self.lord_rescue_open = bool(lord_rescue_open)
        self.pos_reposition_open = bool(pos_reposition_open)
        self._sh_los_blk = {}
        self.escort = None
        self.escort_order = None
        self.escort_face = None
        self._escort_state = None
        # (group mode: the lord's group's own player - its own driver state and recorder, the same network weights;
        # None: group_copy(player). With ranged_group, group_player may be a 2-tuple (lord_player, ranged_player).
        # Its sampling draws from its own random stream: _own_rng / _own_rng_ranged)
        if isinstance(group_player, tuple) and len(group_player) == 2:
            lord_p, ranged_p = group_player
        else:
            lord_p, ranged_p = group_player, None
        self.gplayer = None
        self.rplayer = None
        self.g_rng = None
        self.r_rng = None
        if self.group:
            _refuse_side_channel(player)
            self.gplayer = group_copy(player) if lord_p is None else lord_p
            _refuse_side_channel(self.gplayer)
        if self.ranged_group:
            _refuse_side_channel(player)
            self.rplayer = group_copy(player) if ranged_p is None else ranged_p
            _refuse_side_channel(self.rplayer)
        # (group mode: the enemy lord inside his group's mask and the post leash - config stage0.json lord_group)
        from net.stage0 import cfg as scfg
        lg = scfg().get("lord_group") or {}
        self.enemy_lord = bool(lg.get("enemy_lord", False))
        self.post_leash_m = float(lg.get("post_leash_m", 0.0))
        self.tac = None

    def start(self, x, z, b, mine, hide, zones=None, ranged=None, escort=None, escort_order=None):
        from net.operative import groups as GR
        from net.operative import lower as LW
        from net.tactic import decide as DC
        B, N = mine.shape
        dev = self.device
        if self.ranged_group and ranged is not None:
            self.ranged = ranged.to(dev)
            if self.escort_group and escort is not None and bool(escort.any()):
                self.escort = (escort & mine & ~ranged).to(dev)
                self.escort_order = escort_order
                self.mine = (mine & ~ranged & ~self.escort).to(dev)
            else:
                self.escort = None
                self.escort_order = None
                self.mine = (mine & ~ranged).to(dev)
        else:
            self.ranged = None
            self.escort = None
            self.escort_order = None
            self.mine = mine.to(dev)
        self.escort_face = None
        self._escort_state = None
        self.hide = hide.to(dev)
        g = GR.stage0(self.mine, self.hide if self.group else None, DC.VERBS.index("hold"),
                      ranged=self.ranged if self.ranged_group else None,
                      escort=self.escort if (self.escort_group and self.escort is not None) else None)
        G = g.G
        self.tac = LW.Tacticians(B, N, G, dev, player=self.player, hygiene=self.hygiene)
        # (group mode: the players' View.idx is the battle - the infantry's memories keyed as with one group; View.row
        # the level's row, View.grp the group)
        self.tac.by_battle = self.group or self.ranged_group
        rows, cols = [], []
        self.worst = []
        x, z, b = x.cpu(), z.cpu(), b.cpu()
        for k in range(B):
            sl = self.mine[k].nonzero()[:, 0].tolist()
            pl = [(float(x[k, i]), float(z[k, i])) for i in sl]
            course = float(b[k, sl[0]]) if sl else 0.0
            zn = zone_of(pl, course, None if zones is None else zones[k])
            g.cx[k, 0], g.cz[k, 0], g.heading[k, 0], g.line[k, 0] = zn["cx"], zn["cz"], zn["heading"], bool(zn["line"])
            rows.append(zn["rows"])
            cols.append(zn["cols"])
            self.worst.append(zn["worst"])
        rows, cols = torch.tensor(rows), torch.tensor(cols)
        if self.group:
            # (the lord's group: one tile; his zone where he stands, the anchor's heading, until his first post)
            ls = self.lord_slot()
            has = ls >= 0
            k = torch.arange(B, device=dev)
            g.cx[:, 1] = torch.where(has, x.to(dev)[k, ls.clamp(min=0)], g.cx[:, 0])
            g.cz[:, 1] = torch.where(has, z.to(dev)[k, ls.clamp(min=0)], g.cz[:, 0])
            g.heading[:, 1] = g.heading[:, 0]
            g.line[:, 1] = True
            self.contact = torch.zeros(B, dtype=torch.bool, device=dev)
            self.busy = torch.zeros(B, dtype=torch.bool, device=dev)
            self.post = None
            # (every chunk carries every drop count: the aggregation over chunks reads each name in each)
            for n in DROPS:
                self.tac.lcnt["lord_drop_" + n] = torch.zeros(B, device=dev)
        if self.ranged_group and G >= 3:
            r_rows, r_cols = [], []
            for k in range(B):
                r_sl = self.ranged[k].nonzero()[:, 0].tolist() if self.ranged is not None else []
                if r_sl:
                    r_pl = [(float(x[k, i]), float(z[k, i])) for i in r_sl]
                    r_course = float(b[k, r_sl[0]])
                    r_zn = zone_of(r_pl, r_course, None)
                    g.cx[k, 2], g.cz[k, 2], g.heading[k, 2], g.line[k, 2] = (
                        r_zn["cx"], r_zn["cz"], r_zn["heading"], bool(r_zn["line"]))
                    r_rows.append(r_zn["rows"])
                    r_cols.append(r_zn["cols"])
                else:
                    g.cx[k, 2], g.cz[k, 2], g.heading[k, 2], g.line[k, 2] = g.cx[k, 0], g.cz[k, 0], g.heading[k, 0], True
                    r_rows.append(1)
                    r_cols.append(1)
            ones = torch.ones_like(rows)
            if G == 4:
                e_rows, e_cols = [], []
                for k in range(B):
                    e_sl = self.escort[k].nonzero()[:, 0].tolist() if self.escort is not None else []
                    g.cx[k, 3], g.cz[k, 3], g.heading[k, 3], g.line[k, 3] = (
                        g.cx[k, 2], g.cz[k, 2], g.heading[k, 2], True)
                    e_rows.append(1)
                    e_cols.append(max(len(e_sl), 1))
                rows = torch.stack([rows, ones, torch.tensor(r_rows), torch.tensor(e_rows)], 1).reshape(-1)
                cols = torch.stack([cols, ones, torch.tensor(r_cols), torch.tensor(e_cols)], 1).reshape(-1)
            else:
                rows = torch.stack([rows, ones, torch.tensor(r_rows)], 1).reshape(-1)
                cols = torch.stack([cols, ones, torch.tensor(r_cols)], 1).reshape(-1)
            self.tac.ranged_row = self._rows(2)
        elif self.group:
            rows = torch.stack([rows, torch.ones_like(rows)], 1).reshape(-1)
            cols = torch.stack([cols, torch.ones_like(cols)], 1).reshape(-1)
        self.groups0 = g
        self.shape0 = (rows, cols)
        self.applied = False
        return self

    # -- group mode (module doc)
    def lord_slot(self):
        """[B] each battle's lord slot (the hidden row; -1 none)."""
        B = self.hide.shape[0]
        return torch.where(self.hide.any(1), self.hide.float().argmax(1).long(),
                           torch.full((B,), -1, dtype=torch.long, device=self.hide.device))

    def _rows(self, g):
        """[R] bool: the level's rows of group g."""
        return self.tac.gi == g

    def lord_cmd(self):
        """[B] the lord's target in the common order store (his group's row at his slot; -1 none)."""
        B, G = self.tac.B, self.tac.G
        ls = self.lord_slot()
        tg = self.tac.tgt.view(B, G, -1)[:, 1]
        on = (self.tac.mine & self.tac.active[:, None]).view(B, G, -1)[:, 1]
        k = torch.arange(B, device=ls.device)
        v = tg[k, ls.clamp(min=0)]
        return torch.where((ls >= 0) & on[k, ls.clamp(min=0)], v, torch.full_like(v, -1))

    def lord_drop(self, mask, code=None):
        """The executor dropped his command where mask [B]: cleared in the common store on the same second."""
        B, G = self.tac.B, self.tac.G
        ls = self.lord_slot()
        m = mask.to(ls.device) & (ls >= 0) & (self.lord_cmd() >= 0)
        if not bool(m.any()):
            return
        row = torch.arange(B, device=ls.device) * G + 1
        r, c = row[m], ls[m]
        self.tac.tgt[r, c] = -1
        self.tac.skill[r, c] = 0
        name = "lord_drop" + ("" if code is None else "_" + str(code))
        self.tac._lcount(name, torch.arange(B, device=ls.device), m)

    def posts(self, x, z, heading, ok):
        """The executor's post of this second [B] (ok: he has one) - his group's zone at the next tick."""
        self.post = (x, z, heading, ok)

    def legal(self, raw, card):
        """[B, N] the lord's legal targets on this raw (module doc 'mask') - the one predicate of the parcel (every
        tick) and of second() (every executor second); latches the anchor's contact (a standing member's m on). raw:
        the tactic raw or the unit level's (its first columns are the same: tactic/raw.RAW = view.RAW + MORE)."""
        from net.unit import scripts as SC
        from sim import geometry
        I = TR.I
        dev = self.device
        B, G = self.tac.B, self.tac.G
        c = lambda k: raw[..., I[k]].float()                                              # noqa: E731
        alive = c("alive") > 0
        stand = alive & ~(c("r") > 0) & ~(c("s") > 0)
        side = raw[..., I["side"]].round().long()
        anchor = self.tac.mine.view(B, G, -1)[:, 0] & alive                              # (the anchor's members)
        self.contact = self.contact | (anchor & stand & (c("m") > 0)).any(1)
        ls = self.lord_slot()
        k = torch.arange(B, device=dev)
        own = torch.where(ls >= 0, side[k, ls.clamp(min=0)], torch.ones_like(ls))
        # (a foe: seen, alive, neither routing nor shattered - the executor's own target rule, lord._take_cmd)
        foe = (side != own[:, None]) & (side > 0) & (c("vis") > 0) & stand
        gap = geometry.rect_gap(c("x"), c("z"), c("b"), c("front"), c("depth"))          # [B, i, j]
        near = torch.where((anchor & stand)[:, :, None], gap, torch.full_like(gap, float("inf"))).amin(1)  # [B, j]
        elord = foe & (card[..., LORD_CARD] > 0.5)        # (the enemy lord by the passport's caste, as of_raw)
        mask = foe & (near <= float(SC.CHARGE_M)) & ~elord
        if self.enemy_lord:
            # (the switch: the enemy group's lord a legal target too - on the same leash as every other target,
            # scripts.CHARGE_M from a standing member of the anchor; never while our lord's health is under the
            # step-out's bridge/companion/lord_script.STEP_OUT_HP)
            from bridge.companion import lord_script as LS
            hp_ok = (ls >= 0) & (c("hp")[k, ls.clamp(min=0)] >= float(LS.STEP_OUT_HP))
            mask = mask | (elord & (near <= float(SC.CHARGE_M)) & hp_ok[:, None])
        if self.post_leash_m > 0:
            # (post leash: target must be within post_leash_m of his current post - or his own place before a post -
            # prevents running 180+ m after a strayed infantry unit across the map)
            rx = c("x")[k, ls.clamp(min=0)]
            rz = c("z")[k, ls.clamp(min=0)]
            if self.post is not None:
                px, pz, _, ok = self.post
                ok_d = ok.to(dev)
                rx = torch.where(ok_d, px.to(dev).float(), rx)
                rz = torch.where(ok_d, pz.to(dev).float(), rz)
            d_post = torch.sqrt((c("x") - rx[:, None]) ** 2 + (c("z") - rz[:, None]) ** 2)
            mask = mask & (d_post <= self.post_leash_m)
        # (the anchor dead or routing to the last unit: no other line group at stage 0 - he holds his place: an empty
        # mask, his zone kept; the executor's 'alone' branch holds him)
        self.anchor_ok = (anchor & stand).any(1)
        return mask & self.contact[:, None] & ~self.busy[:, None] & self.anchor_ok[:, None]

    def second(self, raw, card):
        """Every executor second, before his decision: the contact latched (a contact wholly between two ticks opens
        the parcel at the next one) and his command in force checked against legal() on this second's raw - a target
        that left it (the leash, shattered, ...) is dropped from the common store now ('off_mask'), not at the next
        tick."""
        m = self.legal(raw, card)
        cmd = self.lord_cmd()
        k = torch.arange(cmd.shape[0], device=cmd.device)
        off = (cmd >= 0) & ~m[k, cmd.clamp(min=0)]
        self.lord_drop(off, "off_mask")

    def parcel(self, raw, card):
        """The lord's group's parcel by code (module doc) -> Groups with only group 1 changed."""
        I = TR.I
        dev = self.device
        g = self.groups0.clone()
        B, G = self.tac.B, self.tac.G
        mask = self.legal(raw, card)
        alive = raw[..., I["alive"]] > 0
        ls = self.lord_slot()
        k = torch.arange(B, device=dev)
        g.target[:, 1] = mask
        cx, cz, h = self.tac.cx.view(B, G)[:, 1], self.tac.cz.view(B, G)[:, 1], self.tac.heading.view(B, G)[:, 0]
        if self.post is not None:
            px, pz, ph, ok = (t.to(dev) for t in self.post)
            cx = torch.where(ok, px.to(cx.dtype), cx)
            cz = torch.where(ok, pz.to(cz.dtype), cz)
            h = torch.where(ok, ph.to(h.dtype), h)
        g.cx[:, 1], g.cz[:, 1], g.heading[:, 1] = cx, cz, h
        g.on[:, 1] = g.on[:, 1] & (ls >= 0) & alive[k, ls.clamp(min=0)]
        self.mask = mask
        return g

    def hidden(self, raw):
        """raw with the hidden rows not alive (module doc)."""
        r = raw.clone()
        a = TR.I["alive"]
        r[..., a] = torch.where(self.hide, torch.zeros_like(r[..., a]), r[..., a])
        return r

    def _seed_deploy_frames(self, raw):
        """Seed tac.fr (s, f, hw, hd) & tac.fr_on=True for every standing unit in G0 and G2
        directly from each unit's actual deployed world position (x, z) projected into its
        group zone's (cx, cz, heading) axes, clamped inside [-hz+hw, hz-hw] x [-dz+hd, dz-hd].
        Ensures frame_walk preserves Strategist deployment formations & 18m corridors cleanly
        at t=0 startup and across all rigid operative zone moves (moved=True)."""
        import math
        I = TR.I
        tac = self.tac
        tile = float(cfg()["tile_m"])
        half_fr = 0.5 * float(cfg()["orders"]["frame_m"])
        B, G = tac.B, tac.G
        grp_list = [0]
        if self.ranged_group and G >= 3:
            grp_list.append(2)
        for b in range(B):
            S_b = raw[b]
            alive = (S_b[:, I["alive"]] > 0) & ~(S_b[:, I["r"]] > 0)
            for gi in grp_list:
                r = b * G + gi
                if not bool(tac.active[r].item()):
                    continue
                sl = (tac.mine[r] & alive).nonzero()[:, 0].tolist()
                if not sl:
                    continue
                cx = float(tac.cx[r].item())
                cz = float(tac.cz[r].item())
                h = float(tac.heading[r].item()) * TR.DEG
                c, sn = math.cos(h), math.sin(h)
                hz = float(tac.cols[r].item()) * tile * 0.5
                dz = float(tac.rows[r].item()) * tile * 0.5
                hw = min(half_fr, max(hz - 1e-3, 1.0))
                hd = min(half_fr, max(dz - 1e-3, 1.0))
                lim_s = max(0.0, hz - hw)
                lim_f = max(0.0, dz - hd)
                for i in sl:
                    dx = float(S_b[i, I["x"]].item()) - cx
                    dz_u = float(S_b[i, I["z"]].item()) - cz
                    s_loc = dx * c - dz_u * sn
                    f_loc = dx * sn + dz_u * c
                    tac.fr["s"][r, i] = max(-lim_s, min(lim_s, s_loc))
                    tac.fr["f"][r, i] = max(-lim_f, min(lim_f, f_loc))
                    tac.fr["hw"][r, i] = hw
                    tac.fr["hd"][r, i] = hd
                    tac.fr_on[r, i] = True

    def tick(self, raw, card, bounds=None, now=None, sim=None):
        if self.group or self.ranged_group:
            return self._tick_group(raw, card, bounds, now, sim)
        raw_full = raw
        raw = self.hidden(raw)
        if not self.applied:
            self.applied = True
            on = self.groups0.on
            self.tac.apply(self.groups0, on, torch.zeros_like(on), raw)
            self.tac.shape(*self.shape0)
            self._seed_deploy_frames(raw)
        lr_open = bool(getattr(self, "lord_rescue_open", False))
        pos_open = bool(getattr(self, "pos_reposition_open", False))
        self.tac.step_hist(raw_full if (lr_open or pos_open) else raw, self.tac.clock if now is None else float(now))
        self.tac._lord_rescue_open = lr_open
        self.tac._own_lord_raw = raw_full if lr_open else None
        self.tac._pos_reposition_open = pos_open
        self.tac._pos_full_raw = raw_full if pos_open else None
        try:
            self.tac.tick(raw, card, bounds, now=now, sim=sim)
        finally:
            self.tac._lord_rescue_open = False
            self.tac._own_lord_raw = None
            self.tac._pos_reposition_open = False
            self.tac._pos_full_raw = None
        return self.tac

    def _tick_group(self, raw, card, bounds, now, sim):
        """Group mode's tick (module doc): infantry (grp 0) on hidden raw, lord (grp 1) on full raw, shooters (grp 2)
        with per-shooter legality mask under self.rplayer."""
        hid = self.hidden(raw)
        lr_open = bool(getattr(self, "lord_rescue_open", False))
        pos_open = bool(getattr(self, "pos_reposition_open", False))
        # Preserve exact legacy G2 visibility (`full_raw` reveals own lord ONLY when `self.group=True`!);
        # `step_hist`, `_own_lord_raw` & `_pos_full_raw` read unhidden `raw` separately when active.
        full_raw = raw if self.group else hid
        hist_raw = raw if (self.group or lr_open or pos_open) else hid
        if not self.applied:
            self.applied = True
            on = self.groups0.on
            self.tac.apply(self.groups0, on, torch.zeros_like(on), full_raw)
            self.tac.shape(*self.shape0)
            self._seed_deploy_frames(full_raw)
            if self.group:
                self.tac.lord_ok = self._rows(1) & self.enemy_lord
            if self.ranged_group:
                self.tac.ranged_row = self._rows(2)
        g = None
        if self.group:
            g = self.parcel(raw, card)
            task = torch.zeros_like(g.on)
            task[:, 1] = True
            self.tac.apply(g, task, task.clone(), raw)                            # (moved: his tiles and order stay)
        now = self.tac.clock if now is None else float(now)                  # (one second for all passes)
        self.tac.step_hist(hist_raw, now)
        self.tac._lord_rescue_open = lr_open
        self.tac._own_lord_raw = raw if lr_open else None
        self.tac._pos_reposition_open = pos_open
        self.tac._pos_full_raw = raw if pos_open else None
        try:
            self.tac.tick(hid, card, bounds, now=now, sim=sim, rows=self._rows(0))
        finally:
            self.tac._lord_rescue_open = False
            self.tac._own_lord_raw = None
            self.tac._pos_reposition_open = False
            self.tac._pos_full_raw = None
        if self.group:
            # his row: his group's own player (self.gplayer: its own driver state and recorder, the same network) - the
            # infantry's player, its records, labels, memories and random stream never see his row
            self.tac.view_lord = None
            self.tac.player = self.gplayer
            try:
                with self._own_rng():
                    self.tac.tick(raw, card, bounds, now=now, sim=sim, rows=self._rows(1))
            finally:
                self.tac.player = self.player
        if self.ranged_group and self.ranged is not None and bool(self.ranged.any()):
            from net.tactic import shootgrp as SG
            # Always include own Lord (self.hide) and Escort (self.escort) in own_all for FF / LOS protection
            own_all = self.mine | self.ranged | self.hide
            if self.escort is not None:
                own_all = own_all | self.escort
            ctx_open = bool(getattr(self, "contextual_open", False))
            # Decouple physical safety masks (a)/(b) + large-unit LOS from shooter_reeval toggle!
            cap_safety = self.shooter_reeval or ctx_open
            u_leg, g_mask = SG.legal_ranged(
                full_raw, card, self.ranged, own_all,
                cap_expendable=cap_safety, contextual_open=ctx_open,
            )
            if self.shooter_calm:
                if not hasattr(self, "_sh_los_blk") or self._sh_los_blk is None:
                    self._sh_los_blk = {}
                u_leg = SG.apply_los_hysteresis(
                    u_leg, full_raw, card, self.tac, self.ranged, own_all, now, self._sh_los_blk,
                    cap_expendable=cap_safety, contextual_open=ctx_open,
                )
                g_mask = u_leg.any(1)
            g2 = g.clone() if g is not None else self.groups0.clone()
            alive = full_raw[..., TR.I["alive"]] > 0
            B, G = self.tac.B, self.tac.G
            g2.cx[:, 2] = self.tac.cx.view(B, G)[:, 2]
            g2.cz[:, 2] = self.tac.cz.view(B, G)[:, 2]
            g2.heading[:, 2] = self.tac.heading.view(B, G)[:, 2]
            g2.target[:, 2] = g_mask
            g2.on[:, 2] = g2.on[:, 2] & (self.ranged & alive).any(1)
            task2 = torch.zeros_like(g2.on)
            task2[:, 2] = True
            self.tac.apply(g2, task2, task2.clone(), full_raw)
            saved_prev = {} if (self.shooter_calm or ctx_open) else None
            if self.shooter_reeval:
                SG.unlock_shooter_reeval(
                    self.tac, full_raw, card, self.ranged, u_leg, now,
                    calm=self.shooter_calm, out_saved=saved_prev,
                    contextual_open=ctx_open, ctx_reeval_s=float(getattr(self, "ctx_reeval_s", 10.0)),
                )
            if saved_prev:
                ptgt = torch.full_like(self.tac.tgt, -1)
                page = torch.zeros_like(self.tac.born)
                for (bi, si), (_, tg, _, bn) in saved_prev.items():
                    r2 = bi * G + 2
                    ptgt[r2, si] = int(tg)
                    page[r2, si] = max(0.0, now - float(bn))
                self.tac._ctx_prev_tgt = ptgt
                self.tac._ctx_prev_age = page
            else:
                self.tac._ctx_prev_tgt = None
                self.tac._ctx_prev_age = None
            self.tac._ctx_open = ctx_open
            self.tac._pos_reposition_open = pos_open
            self.tac._pos_full_raw = raw if pos_open else None
            self.tac.view_ranged = None
            self.tac.player = self.rplayer
            try:
                with self._own_rng_ranged():
                    self.tac.tick(full_raw, card, bounds, now=now, sim=sim, rows=self._rows(2), unit_legal=u_leg)
            finally:
                self.tac.player = self.player
                self.tac._ctx_prev_tgt = None
                self.tac._ctx_prev_age = None
                self.tac._ctx_open = False
                self.tac._pos_reposition_open = False
                self.tac._pos_full_raw = None
            if (self.shooter_calm or ctx_open) and saved_prev:
                # Never drop to HOLD for 1 tick during re-evaluation when previous target is still legal!
                # Reset `born = now` when shooter confirms KEEP so re-evaluation runs cleanly every `ctx_reeval_s`
                # (10-15s) instead of thrashing every 5s tick!
                # Skip restoring attack target if shooter just initiated or is in active MOVE_FRAME reposition transit!
                for (bi, si), (sk, tg, sd, bn) in saved_prev.items():
                    r2 = bi * G + 2
                    if float(self.tac.reposition_until[r2, si].item()) > now:
                        continue
                    cur_tg = int(self.tac.tgt[r2, si].item())
                    if cur_tg < 0 and tg >= 0 and bool(u_leg[bi, si, tg].item()):
                        self.tac.skill[r2, si] = sk
                        self.tac.tgt[r2, si] = tg
                        self.tac.side[r2, si] = sd
                        self.tac.born[r2, si] = now
                    elif cur_tg == tg and int(self.tac.skill[r2, si].item()) == sk:
                        self.tac.born[r2, si] = now
        if self.escort_group and self.escort is not None and bool(self.escort.any()):
            from net.tactic import escort as ESC
            ESC.tick_escort(self, full_raw, card, now=now)
        return self.tac

    @contextlib.contextmanager
    def _own_rng(self):
        """The lord's group's pass draws from its own torch random stream (a sampled pointer, a sampled null): the
        global stream - the infantry's, the battle's - is left as it was before the pass."""
        dev = torch.device(self.device)
        devs = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devs):
            if self.g_rng is None:
                torch.default_generator.manual_seed(GROUP_SEED)
                if devs:
                    torch.cuda.manual_seed(GROUP_SEED)
            else:
                torch.set_rng_state(self.g_rng[0])
                if devs:
                    torch.cuda.set_rng_state(self.g_rng[1], dev)
            yield
            self.g_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(dev) if devs else None)

    @contextlib.contextmanager
    def _own_rng_ranged(self):
        """The shooters' group's pass draws from its own torch random stream (GROUP_SEED + 2)."""
        dev = torch.device(self.device)
        devs = [dev] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devs):
            if self.r_rng is None:
                torch.default_generator.manual_seed(GROUP_SEED + 2)
                if devs:
                    torch.cuda.manual_seed(GROUP_SEED + 2)
            else:
                torch.set_rng_state(self.r_rng[0])
                if devs:
                    torch.cuda.set_rng_state(self.r_rng[1], dev)
            yield
            self.r_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(dev) if devs else None)
