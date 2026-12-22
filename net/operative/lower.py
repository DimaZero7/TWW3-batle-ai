"""The levels under the operative (plan.md "Нижний уровень"): the tacticians of all groups and the frozen unit network.

    Tacticians   R = B x G rows, row b x G + g the group g of battle b (tactic/parcel.Parcel per row; an off row has no
                 slots). Every decide_s (5 s): the tiles kept between decisions (a unit that falls out takes away the
                 tile nearest its last place, a rallied one brings it back - tactic/env.TileKeeper's rule, kept per
                 slot so a row can start anew alone), then the frames: the tactician's formula (tactic/teacher.drive,
                 the default) or a TacticNet (the run4 network: the end-to-end run). A new parcel: the tactician
                 starts anew (new tiles, no frames); a move of the same members and form: the same tiles (holes too)
                 on the new centre and turn, the frames in the zone's axes go with it. With a player (tactic/pin.py, in
                 the formula's place) the level carries orders in force - skill, main target, side, the order's second
                 - beside the frames, under the code's masks (tactic/orders.py); a fresh parcel resets them too.
                 With a lord player (tactic/lordtac.py; lord_start(slot) names each battle's lord) the level also
                 commands our lord: his order store per battle [B] (l_skill, l_tgt, l_born; l_gate - drill 3 sets it,
                 config orders.lord.gate 'contact': on only from our group's first melee; l_busy - the executor steps
                 out), View.lord = lordtac.facts after the CANCEL hygiene, the player's request under lordtac.masks,
                 the counts lord_*; lord_drop(mask, code) - the executor's drops mirrored on the same tick. Off (no
                 lord player): the infantry's path is bit for bit as before.
                 An anchored group (groups.Groups.anchor >= 0: our lord as a group of one, tactic/side.Side group mode)
                 is an ordinary row under the same player and the same order store; its parcel's target mask binds:
                 only enemies in the mask are valid for it (orders.Facts bind; an empty mask - it can only keep), and
                 its order on a target that left the mask ends (ended_off_mask). tick(rows=) ticks a subset of rows (the
                 caller's raw for them); a tick of anchored rows only keeps its View as view_lord, its counts as
                 'grp_<name>' (counts())
    Units       the unit network's second (as tactic/env.play): the frames -> the units' areas (a shooter's fire
                 sector forward along the zone), the order with the stage by code, the latency, the leash
"""
import math

import torch

from net.operative import cfg
from sim import orders as O
from net.tactic import cfg as tcfg
from net.tactic import decide as DC
from net.tactic import inputs as TIN
from net.tactic import parcel as PC
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from net.tactic import teacher as TC
from net.tactic import uzone as U
from net.tactic import zone as ZN
from net.operative.groups import grid
from net.common import cadence
from net.unit import decode as Dc
from net.unit import net as Nt
from net.unit import scripts as SC
from net.unit import ckpt as UT
from net.unit import view as V

UNIT_CFG = {"cell_m": 8.0, "bounds": None}
FR_KEYS = ("s", "f", "hw", "hd")


def _resolve_order_followups(skill, tgt, order, S, now, chase_enabled):
    """Compute (born, chase, hunt_lock, hunt_tgt) updates for a chosen (skill, tgt) decision."""
    changed_ord = (skill != order["skill"]) | (tgt != order["tgt"])
    born = torch.where(changed_ord, torch.full_like(order["born"], now), order["born"])
    if chase_enabled:
        is_att_now = (skill == 2) & (tgt >= 0)
        tc_now = tgt.clamp(min=0)
        tgt_rout_now = (S[..., TR.I["r"]].gather(1, tc_now) > 0) & ~(S[..., TR.I["s"]].gather(1, tc_now) > 0)
        chase_new = torch.where(changed_ord, is_att_now & tgt_rout_now, order["chase"] & is_att_now)
    else:
        chase_new = torch.zeros_like(order["chase"])
    hunt_new = torch.where(
        changed_ord,
        torch.zeros_like(order["hunt"]),
        order["hunt"] & (skill == 2) & (tgt >= 0) & (tgt == order["hunt_tgt"]),
    )
    hunt_tgt_new = torch.where(hunt_new, order["hunt_tgt"], torch.full_like(order["hunt_tgt"], -1))
    return born, chase_new, hunt_new, hunt_tgt_new


class Tacticians:
    def __init__(self, B, N, G, device, net=None, greedy=False, player=None, hygiene=True):
        R = B * G
        self.B, self.N, self.G, self.R = B, N, G, R
        self.dev = device
        self.net, self.greedy = net, greedy
        # player: a callable in the place of teacher.drive - the level's output for a tick (tactic/orders.py module doc:
        # K, T, A1, D, ... of tactic/pin.py); with it the level carries orders in force (skill, main target, side, the
        # order's battle second) beside the frames, its masks (orders.masks; hygiene: no new order to a unit in melee) and
        # the counts of what they did (self.cnt [R]); Units.write then takes skill and target from here. None: as before
        self.player, self.hygiene = player, hygiene
        self.skill = torch.zeros((R, N), dtype=torch.long, device=device)          # (unit/scripts.SKILLS; 0 hold)
        self.tgt = torch.full((R, N), -1, dtype=torch.long, device=device)
        self.side = torch.full((R, N), -1, dtype=torch.long, device=device)       # (orders.SIDES; -1 none)
        self.approach = torch.zeros((R, N), dtype=torch.long, device=device)      # (orders.APPROACHES; 0 front)
        self.born = torch.zeros((R, N), device=device)
        self.pace = torch.full((R, N), Nt.PACE_ANY, dtype=torch.long, device=device)
        self.chase = torch.zeros((R, N), dtype=torch.bool, device=device)         # (TP-1 chase-off flag [B*G, N])
        self.chase_cd_until = torch.full((R, N), -1e9, device=device)             # (TP-1 per-target-slot cooldown)
        self.hunt_lock = torch.zeros((R, N), dtype=torch.bool, device=device)     # (O2 HUNT_RANGED 320m shooter leash)
        self.hunt_tgt = torch.full((R, N), -1, dtype=torch.long, device=device)   # (O2 HUNT_RANGED bound target slot)
        # mt: ticks in melee of every unit (by the battle's slot) as this row's level saw it - consecutive ticks up to this
        # one with a row and its m on (no row or m off: 0); 0 before the first tick, reset by a fresh parcel
        self.mt = torch.zeros((R, N), dtype=torch.long, device=device)
        self.clock = 0.0
        self.cnt = {}
        self.view = None                       # (the last tick's orders.View and the new orders: the drill's measures)
        z = lambda dt=torch.float32: torch.zeros(R, dtype=dt, device=device)          # noqa: E731
        self.bi = torch.arange(B, device=device).repeat_interleave(G)
        self.gi = torch.arange(G, device=device).repeat(B)
        self.active = z(torch.bool)
        self.mine = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.dead_pending = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.target = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.seed = torch.full((R,), -1, dtype=torch.long, device=device)        # the target's seed slot (-1 none)
        self.cx, self.cz, self.heading = z(), z(), z()
        self.line = z(torch.bool)
        self.rows, self.cols = z(torch.long) + 1, z(torch.long) + 1
        self.tmask = torch.zeros((R, ZN.MAX_TILES), dtype=torch.bool, device=device)
        self.order = torch.zeros((R, len(DC.VERBS) + len(DC.PACES)), device=device)
        self.fr = {k: torch.zeros((R, N), device=device) for k in FR_KEYS}
        self.fr_on = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.out = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.last = torch.zeros((R, N, 2), device=device)
        self.tile = torch.zeros((R, N), dtype=torch.long, device=device)
        self._fell_t = 0.0
        self.ticks = 0
        self.lcnt = {}
        self.anchor = torch.full((R,), -1, dtype=torch.long, device=device)
        self.view_lord = None
        self.view_ranged = None
        self.lord_ok = torch.zeros(R, dtype=torch.bool, device=device)   # (an anchored row may target the enemy lord)
        self.ranged_row = torch.zeros(R, dtype=torch.bool, device=device)
        self.lm_breakout = torch.zeros(R, dtype=torch.bool, device=device)  # (Fix A: stalled-LM destroy breakout >110m)
        self.by_battle = False                 # (View.idx by battle: tactic/side.Side group mode sets it)
        # 10s (2-tick) observable (hp, mp) history ring buffer per battle [B, 2, N] (100% sim == bridge parity!)
        self.hist_t = None
        self.hist_hp = torch.zeros((B, 2, N), device=device)
        self.hist_mp = torch.zeros((B, 2, N), device=device)
        self.hist_ok = torch.zeros((B, 2, N), dtype=torch.bool, device=device)
        self._cur_hist_t = None
        self._cur_dhp = torch.zeros((B, N), device=device)
        self._cur_dmp = torch.zeros((B, N), device=device)
        self._ctx_prev_tgt = None
        self._ctx_prev_age = None
        self._ctx_open = False
        self._lord_rescue_open = False
        self._own_lord_raw = None
        # Wave 3 (MOVE_FRAME) world-anchored tactical repositioning state [R, N] (100% sim == bridge parity!)
        self.reposition_on = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.reposition_x = torch.zeros((R, N), device=device)
        self.reposition_z = torch.zeros((R, N), device=device)
        self.reposition_until = torch.full((R, N), -1e9, device=device)
        self.reposition_cd_until = torch.full((R, N), -1e9, device=device)
        self.in_transit = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.did_reposition = torch.zeros((R, N), dtype=torch.bool, device=device)
        self.last_t4_action = torch.full((R, N), -1, dtype=torch.long, device=device)
        self._pos_reposition_open = False
        self._pos_full_raw = None
        self._pos_nav = None

    @property
    def fell(self):
        v = getattr(self, "_fell_t", 0.0)
        return float(v.item()) if torch.is_tensor(v) else float(v)

    @fell.setter
    def fell(self, value):
        self._fell_t = value.detach().to(torch.float64) if torch.is_tensor(value) else float(value)

    def step_hist(self, raw, now):
        """Update 10s (2 tactic ticks) observable (hp, mp) delta ONCE per unique tactic tick `now`.
        Uses ONLY observable fields (`alive`, `vis`, `side`, `hp`, `mp`) — 100% sim == bridge parity."""
        now_f = float(now)
        if self._cur_hist_t is not None and abs(now_f - self._cur_hist_t) <= 1e-3:
            return
        I = TR.I
        hp_now = raw[..., I["hp"]].float()
        mp_now = raw[..., I["mp"]].float()
        alive = raw[..., I["alive"]] > 0
        side = raw[..., I["side"]].round().long()
        vis = raw[..., I["vis"]] > 0
        own_m = self.mine.view(self.B, self.G, self.N).any(1)
        own_side = torch.where(own_m, side, torch.zeros_like(side)).amax(1, keepdim=True)
        ok_now = alive & (((side == own_side) & (own_side > 0)) | vis)
        use1 = self.hist_ok[:, 1] & ok_now
        use0 = (~use1) & self.hist_ok[:, 0] & ok_now
        dhp = torch.where(
            use1, hp_now - self.hist_hp[:, 1],
            torch.where(use0, hp_now - self.hist_hp[:, 0], torch.zeros_like(hp_now)),
        )
        dmp = torch.where(
            use1, mp_now - self.hist_mp[:, 1],
            torch.where(use0, mp_now - self.hist_mp[:, 0], torch.zeros_like(mp_now)),
        )
        self._cur_dhp = dhp.clamp(-1.0, 1.0)
        self._cur_dmp = dmp.clamp(-1.0, 1.0)
        self._cur_hist_t = now_f
        if self.hist_t is None or now_f > self.hist_t + 1e-3:
            self.hist_hp[:, 1] = self.hist_hp[:, 0]
            self.hist_mp[:, 1] = self.hist_mp[:, 0]
            self.hist_ok[:, 1] = self.hist_ok[:, 0]
            self.hist_hp[:, 0] = torch.where(ok_now, hp_now, torch.zeros_like(hp_now))
            self.hist_mp[:, 0] = torch.where(ok_now, mp_now, torch.zeros_like(mp_now))
            self.hist_ok[:, 0] = ok_now
            self.hist_t = now_f

    def _lcount(self, name, bi, v):
        if name not in self.lcnt:
            self.lcnt[name] = torch.zeros(self.B, device=self.dev)
        self.lcnt[name].index_add_(0, bi, v.float())

    def parcel(self, idx=None):
        idx = torch.arange(self.R, device=self.dev) if idx is None else idx
        h = self.heading[idx] * TR.DEG
        return PC.Parcel(self.bi[idx], self.mine[idx], self.target[idx], self.cx[idx], self.cz[idx], torch.sin(h),
                         torch.cos(h), self.line[idx], self.gi[idx])

    def audit_active(self, raw, field=None, *, own_side=None, pre_widen_parcel=None, is_t0=False, near_rule=True, battle_mask=None):
        """Read-only diagnostic audit of active tactician rows (optionally filtered by `~done_eff` `battle_mask`)."""
        act_m = self.active if battle_mask is None else (self.active & battle_mask.to(self.dev).bool()[self.bi])
        act_idx = act_m.nonzero()[:, 0]
        res = PC.audit(
            raw,
            self.parcel(act_idx),
            field=field,
            groups_of_battle=True,
            near_rule=near_rule,
            own_side=own_side,
            pre_widen_parcel=pre_widen_parcel,
            is_t0=is_t0,
        )
        if battle_mask is not None and res.get("orphans"):
            bm = battle_mask.to(torch.bool).tolist()
            filt = {bi_k: v for bi_k, v in res["orphans"].items() if 0 <= int(bi_k) < len(bm) and bm[int(bi_k)]}
            if len(filt) != len(res["orphans"]):
                res["orphans"] = filt
                res["n_orphans"] = sum(len(v) for v in filt.values())
                res["n_structural_errors"] = (
                    int(res["n_structural_rows"])
                    + int(res["n_orphans"])
                    + int(res["n_dead_in_mine"])
                    + int(res["n_widen_errors"])
                )
                res["total_defects"] = int(res["n_parcel_error_rows"]) + int(res["n_orphans"])
                res["ok"] = (res["total_defects"] == 0 and int(res["n_dead_in_mine"]) == 0 and int(res["n_widen_errors"]) == 0)
        return res

    def tiles(self, idx):
        return ZN.Tiles(self.cx[idx], self.cz[idx], self.heading[idx], self.rows[idx], self.cols[idx], self.tmask[idx])

    def apply(self, groups, task, moved, raw):
        """The operative's decision: groups (groups.Groups after), task [B, G] (a new parcel), moved [B, G] (the same
        tiles may stay). Returns the parcels sent (tactic Parcel of the rows with a task)."""
        groups = groups.padded(self.G)                # (fewer groups than places: the strategist's 6)
        task = torch.cat([task, torch.zeros((task.shape[0], self.G - task.shape[1]), dtype=torch.bool,
                                            device=task.device)], 1)
        moved = torch.cat([moved, torch.zeros((moved.shape[0], self.G - moved.shape[1]), dtype=torch.bool,
                                              device=moved.device)], 1)
        alive = (raw[..., TR.I["alive"]] > 0)
        t = task.reshape(-1)
        mv = moved.reshape(-1) & t
        fresh = t & ~mv
        mem = groups.members().reshape(self.R, self.N) & alive[self.bi]
        self.active = groups.on.reshape(-1)
        keep_tiles_row = (~fresh)[:, None] & self.active[:, None]
        lost_alive = keep_tiles_row & self.mine & (~alive[self.bi] | (t[:, None] & ~mem)) & (~self.out)
        self.mine = torch.where(t[:, None], mem, self.mine & self.active[:, None] & alive[self.bi])
        self.target = torch.where(t[:, None], groups.target.reshape(self.R, self.N), self.target)
        self.seed = torch.where(t, groups.seed.reshape(-1), self.seed)
        self.anchor = torch.where(t, groups.anchor.reshape(-1), self.anchor)
        old_cx, old_cz = self.cx.clone(), self.cz.clone()
        for k in ("cx", "cz", "heading"):
            setattr(self, k, torch.where(t, getattr(groups, k).reshape(-1), getattr(self, k)))
        zone_jumped = mv & (((self.cx - old_cx) ** 2 + (self.cz - old_cz) ** 2) > 25.0)
        reset_rep = fresh | zone_jumped
        self.line = torch.where(t, groups.line.reshape(-1), self.line)
        rows, cols = grid(groups.n0.reshape(-1), groups.line.reshape(-1))
        self.rows = torch.where(fresh, rows, self.rows)
        self.cols = torch.where(fresh, cols, self.cols)
        full = torch.arange(ZN.MAX_TILES, device=self.dev)[None] < (rows * cols)[:, None]
        self.tmask = torch.where(fresh[:, None], full, self.tmask)
        o = DC.order_vec(self.R, "hold", "any", self.dev)
        vb = groups.verb.reshape(-1)
        pc = groups.pace.reshape(-1)
        o = torch.zeros_like(o)
        o[torch.arange(self.R, device=self.dev), vb] = 1.0
        o[torch.arange(self.R, device=self.dev), len(DC.VERBS) + pc] = 1.0
        self.order = torch.where(t[:, None], o, self.order)
        self.lm_breakout = torch.where(t, torch.zeros_like(self.lm_breakout), self.lm_breakout)
        self.fr_on = self.fr_on & ~fresh[:, None]
        self.out = self.out & ~fresh[:, None]
        self.dead_pending = torch.where(fresh[:, None], torch.zeros_like(self.dead_pending), self.dead_pending | lost_alive)
        # (the orders in force start anew with the frames; a move of the same members keeps them)
        self.skill = torch.where(fresh[:, None], torch.zeros_like(self.skill), self.skill)
        self.tgt = torch.where(fresh[:, None], torch.full_like(self.tgt, -1), self.tgt)
        self.side = torch.where(fresh[:, None], torch.full_like(self.side, -1), self.side)
        self.approach = torch.where(fresh[:, None], torch.zeros_like(self.approach), self.approach)
        self.born = torch.where(fresh[:, None], torch.zeros_like(self.born), self.born)
        self.pace = torch.where(fresh[:, None], torch.full_like(self.pace, Nt.PACE_ANY), self.pace)
        self.chase = self.chase & ~fresh[:, None]
        self.chase_cd_until = torch.where(fresh[:, None], torch.full_like(self.chase_cd_until, -1e9), self.chase_cd_until)
        self.hunt_lock = self.hunt_lock & ~fresh[:, None]
        self.hunt_tgt = torch.where(fresh[:, None], torch.full_like(self.hunt_tgt, -1), self.hunt_tgt)
        self.mt = torch.where(fresh[:, None], torch.zeros_like(self.mt), self.mt)
        self.reposition_on = self.reposition_on & ~reset_rep[:, None]
        self.reposition_until = torch.where(reset_rep[:, None], torch.full_like(self.reposition_until, -1e9), self.reposition_until)
        self.reposition_cd_until = torch.where(reset_rep[:, None], torch.full_like(self.reposition_cd_until, -1e9), self.reposition_cd_until)
        self.in_transit = self.in_transit & ~reset_rep[:, None]
        self.did_reposition = self.did_reposition & ~reset_rep[:, None]
        self.last_t4_action = torch.where(fresh[:, None], torch.full_like(self.last_t4_action, -1), self.last_t4_action)
        self.pace = torch.where(
            reset_rep[:, None] & (self.pace == Nt.PACE_FAST),
            torch.full_like(self.pace, Nt.PACE_ANY),
            self.pace,
        )
        idx = t.nonzero()[:, 0]
        return self.parcel(idx), idx

    def shape(self, rows, cols):
        """Override the zone's grid of every row ([R] long: tactic/zfit.zone_for's) after apply - a fresh grid."""
        self.rows, self.cols = rows.to(self.dev).long(), cols.to(self.dev).long()
        self.tmask = torch.arange(ZN.MAX_TILES, device=self.dev)[None] < (self.rows * self.cols)[:, None]

    def _keep(self, raw, idx):
        """The tiles between decisions of the rows idx (module doc); writes tmask back."""
        I = TR.I
        tiles = self.tiles(idx)
        S = raw[self.bi[idx]]
        cur_mine = self.mine[idx]
        pending = self.dead_pending[idx]
        mine = cur_mine | pending
        able = (S[..., I["alive"]] > 0) & ~(S[..., I["r"]] > 0) & cur_mine
        x, z = S[..., I["x"]], S[..., I["z"]]
        last = self.last[idx]
        last = torch.where(able[..., None], torch.stack([x, z], -1), last)
        out = self.out[idx]
        tile = self.tile[idx]
        new_all = mine & ~able & ~out
        back_all = cur_mine & able & out
        # Drops compete for tiles in slot order. Fetch all event flags together.
        events = torch.stack((new_all.any(0), back_all.any(0)), 1).tolist()
        for j, (has_new, has_back) in enumerate(events):
            if has_new:
                new = new_all[:, j]
                before = tiles.mask
                tiles.drop(new, last[:, j, 0], last[:, j, 1])
                gone = before & ~tiles.mask
                tile[:, j] = torch.where(new, gone.float().argmax(1), tile[:, j])
                out[:, j] = out[:, j] | new
            if has_back:
                back = back_all[:, j]
                restore = torch.where(back, tile[:, j], 0)[:, None]
                tiles.mask = tiles.mask.scatter(1, restore, tiles.mask.gather(1, restore) | back[:, None])
                out[:, j] = out[:, j] & ~back
        self.dead_pending[idx] = False
        self.last[idx], self.out[idx], self.tile[idx] = last, out, tile
        self.tmask[idx] = tiles.mask
        return tiles

    def tick(self, raw, card, bounds=None, now=None, sim=None, rows=None, unit_legal=None, done_eff=None):
        """The tacticians' decision (every 5 s): the frames of the active rows (per slot); with a player also the orders
        (now: the battle's second; None - this level's own clock, decide_s a tick). raw, card and bounds go on the
        player's View; for a player with needs_input also inputs.build with them and the areas of the frames in force.
        rows [R] bool: only these rows tick (module doc; None - all). unit_legal [B|r, N, N] bool: per-slot legality
        for ranged rows. done_eff [B] bool: optional effective done mask (stalled/term_paid/sim.done) to skip."""
        now = self.clock if now is None else float(now)
        self.clock = now + float(tcfg()["decide_s"])
        self._pos_rollback = None
        on_pre = self.active & self.mine.any(1)
        if rows is not None:
            on_pre = on_pre & rows.to(self.dev)
        on = on_pre
        if done_eff is not None and done_eff.ndim == 1 and done_eff.shape[0] == self.B:
            on = on & ~done_eff.to(self.dev).bool()[self.bi]
        if sim is not None:
            done_b = getattr(sim, "done", None)
            if done_b is not None and done_b.ndim == 1 and done_b.shape[0] == self.B:
                on = on & ~done_b.to(self.dev).bool()[self.bi]
        idx = on.nonzero()[:, 0]
        if idx.numel() == 0:
            return
        if self.player is not None:
            ul_sub = unit_legal
            ul_pre = False
            if unit_legal is not None:
                if unit_legal.shape[0] == self.B and self.B != self.R:
                    ul_sub = unit_legal
                    ul_pre = False
                elif unit_legal.shape[0] == self.R:
                    ul_sub = unit_legal[idx.to(unit_legal.device)]
                    ul_pre = True
                elif unit_legal.shape[0] == int(on_pre.sum().item()):
                    ul_sub = unit_legal[on[on_pre].to(unit_legal.device)]
                    ul_pre = True
            return self._tick_player(raw, card, idx, now, bounds, sim,
                                     unit_legal=ul_sub, unit_legal_preindexed=ul_pre)
        tiles = self._keep(raw, idx)
        p = self.parcel(idx)
        my = DC.my_slots(p)                                                   # [r, Gm]
        r = idx.shape[0]
        k = torch.arange(r, device=self.dev)[:, None]
        s0 = my.clamp(min=0)
        prev = {n: self.fr[n][idx][k, s0] for n in FR_KEYS}
        prev["on"] = self.fr_on[idx][k, s0] & (my >= 0)
        has_prev = bool(prev["on"].any())
        K = min(int(tcfg()["rows"]), self.N)
        if self.net is None:
            rr = RW.build(raw, card, p, tiles, rows=K)
            ctx = DC.ctx_of(rr, p, tiles, prev if has_prev else None)
            out = TC.drive(ctx.mine_raw, ctx.able, tiles)
        else:
            areas = U.world(prev, tiles) if has_prev else None
            inp = TIN.build(raw, card, p, tiles, areas, bounds=self._bounds_of(bounds, idx), rows=K)
            out, _, ctx = self.net(inp, self.order[idx], p, tiles, prev=prev if has_prev else None, greedy=self.greedy)
        self._fell_t = getattr(self, "_fell_t", 0.0) + out["fell"].detach().to(torch.float64).sum()
        self.ticks += r
        new = out["frames"]
        on = new["on"] & (my >= 0)
        for n in FR_KEYS:
            v = torch.where(on, new[n], prev[n])
            cur = self.fr[n][idx]
            cur[k.expand_as(s0)[my >= 0], s0[my >= 0]] = v[my >= 0]
            self.fr[n][idx] = cur
        cur = self.fr_on[idx]
        cur[k.expand_as(s0)[my >= 0], s0[my >= 0]] = (on | prev["on"])[my >= 0]
        self.fr_on[idx] = cur

    def _bounds_of(self, bounds, idx):
        """The battles' bounds for the rows idx: a per-battle tensor [B] gathered by the rows' battles (fewer rows than
        battles: some groups off); a number or None as given."""
        if torch.is_tensor(bounds) and bounds.dim() == 1 and bounds.numel() == self.B and bounds.numel() > 1:
            return bounds.to(self.dev)[self.bi[idx]]
        return bounds

    def _count(self, name, idx, v):
        """self.cnt[name] [R] += v [r] (summed over its last axis when 2-D)."""
        if name not in self.cnt:
            self.cnt[name] = torch.zeros(self.R, device=self.dev)
        v = v.float()
        self.cnt[name][idx] += v.sum(1) if v.dim() > 1 else v

    def _tick_player(self, raw, card, idx, now, bounds=None, sim=None, unit_legal=None,
                     unit_legal_preindexed: bool = False):
        """A tick with a player (module doc of tactic/orders.py): the causes and the exempt, the player's output, the
        code's masks, then the frames and the orders written back per slot. The View carries the rows' raw, card and
        bounds as given (a recorder's; None where the caller has none)."""
        from net.tactic import orders as OR
        tiles = self._keep(raw, idx)
        p = self.parcel(idx)
        my = DC.my_slots(p)                                                   # [r, Gm]
        r = idx.shape[0]
        k = torch.arange(r, device=self.dev)[:, None]
        s0 = my.clamp(min=0)
        on_my = my >= 0
        prev = {n: self.fr[n][idx][k, s0] for n in FR_KEYS}
        prev["on"] = self.fr_on[idx][k, s0] & on_my
        has_prev = bool(prev["on"].any())
        K = min(int(tcfg()["rows"]), self.N)
        inp = None
        is_v4_player = getattr(getattr(self.player, "net", None), "kind", "") == "tactic_v4"
        if getattr(self.player, "needs_input", False) and not is_v4_player:
            # a player reading the level's whole input (pin.NetPlayer): inputs.build with the battle's bounds and the
            # personal areas of the frames in force, as the net path above; its rows are rows.build's (the same call)
            areas = U.world(prev, tiles) if has_prev else None
            inp = TIN.build(raw, card, p, tiles, areas, bounds=self._bounds_of(bounds, idx), rows=K)
            rr = inp
        else:
            rr = RW.build(raw, card, p, tiles, rows=K)
        ctx = DC.ctx_of(rr, p, tiles, prev if has_prev else None)
        order = {"skill": self.skill[idx][k, s0], "tgt": torch.where(on_my, self.tgt[idx][k, s0], -1),
                 "side": torch.where(on_my, self.side[idx][k, s0], -1), "born": self.born[idx][k, s0],
                 "approach": torch.where(on_my, self.approach[idx][k, s0], 0),
                 "chase": torch.where(on_my, self.chase[idx][k, s0], torch.zeros_like(on_my)),
                 "hunt": torch.where(on_my, self.hunt_lock[idx][k, s0], torch.zeros_like(on_my)),
                 "hunt_tgt": torch.where(on_my, self.hunt_tgt[idx][k, s0], torch.full_like(s0, -1))}
        # the orders that end by themselves (taking an order away is no new order: before the masks, in melee too):
        # the target routs or dies -> no target (an attack without one stands where it is: unit/scripts.py);
        # my striker routs or dies -> its order goes (config tactic.json orders.end_on_rout, cap_all)
        oc = tcfg()["orders"]
        from net.tactic import chase as _CH
        chase_enabled = _CH.chase_on()
        S = raw[self.bi[idx]]                                                  # [r, N, RAW]
        # Many parcels share the same battle. Compute the full matrix once.
        from sim import geometry
        gaps = None

        def battle_gaps(source):
            nonlocal gaps
            if gaps is not None and source is raw:
                return gaps
            cached_g = TR.get_cached_rect_gap(source)
            if cached_g is not None and cached_g.shape[0] == self.B:
                result = cached_g[self.bi[idx]]
                if source is raw:
                    gaps = result
                return result
            battles, rows = torch.unique(self.bi[idx], return_inverse=True)
            data = source[battles]
            result = geometry.rect_gap(*(data[..., TR.I[key]] for key in ("x", "z", "b", "front", "depth")))[rows]
            if source is raw:
                gaps = result
            return result
        att = on_my & (order["skill"] == 2) & (order["tgt"] >= 0)
        if bool(oc.get("end_on_rout", True)):
            tc = order["tgt"].clamp(min=0)
            r_t = S[..., TR.I["r"]].gather(1, tc) > 0
            alive_t = S[..., TR.I["alive"]].gather(1, tc) > 0
            if chase_enabled:
                s_t = S[..., TR.I["s"]].gather(1, tc) > 0
                vis_t = S[..., TR.I["vis"]].gather(1, tc) > 0
                is_ch = order["chase"]
                gone = (r_t & ~is_ch) | s_t | ~alive_t | (is_ch & ~vis_t)
                end = att & gone
                order["tgt"] = torch.where(end, torch.full_like(order["tgt"], -1), order["tgt"])
                order["chase"] = order["chase"] & ~end
                order["hunt"] = order["hunt"] & ~end
                # Target rallied while being chased: clear chase flag & re-check normal standing legality!
                rallied = att & ~end & is_ch & ~r_t
                if bool(rallied.any()):
                    order["chase"] = order["chase"] & ~rallied
                    if card is not None:
                        from net.tactic import side as _TS_RL
                        c_rl = card[self.bi[idx]]
                        tgt_is_lord = c_rl[..., _TS_RL.LORD_CARD].gather(1, tc) > 0.5
                        lord_illegal = (
                            rallied & tgt_is_lord
                            & ~self.ranged_row[idx][:, None]
                            & ~((self.anchor[idx] >= 0) & self.lord_ok[idx])[:, None]
                        )
                        order["skill"] = torch.where(lord_illegal, torch.zeros_like(order["skill"]), order["skill"])
                        order["tgt"] = torch.where(lord_illegal, torch.full_like(order["tgt"], -1), order["tgt"])
                        order["hunt"] = order["hunt"] & ~lord_illegal
                self._count("ended_on_rout", idx, end)
            else:
                gone = r_t | ~alive_t
                end = att & gone
                order["tgt"] = torch.where(end, torch.full_like(order["tgt"], -1), order["tgt"])
                order["hunt"] = order["hunt"] & ~end
                self._count("ended_on_rout", idx, end)
        # Clear HUNT_RANGED lock once hunter enters melee, routs, stops attacking, or target is no longer standing ranged.
        # If hunter was intercepted in melee BEFORE reaching its hunted shooter (>35m away), also drop the stale
        # distant ATTACK(shooter) order so it fights its interceptor cleanly instead of disengage-suiciding!
        if bool(order["hunt"].any()):
            me_h = S.gather(1, s0[..., None].expand(-1, -1, S.shape[-1]))
            tc_h = order["tgt"].clamp(min=0)
            tgt_rng_h = S[..., TR.I["range"]].gather(1, tc_h) > 0.0
            tgt_stand_h = (
                (S[..., TR.I["alive"]].gather(1, tc_h) > 0)
                & ~(S[..., TR.I["r"]].gather(1, tc_h) > 0)
                & ~(S[..., TR.I["s"]].gather(1, tc_h) > 0)
                & (S[..., TR.I["vis"]].gather(1, tc_h) > 0)
            )
            me_in_m_h = me_h[..., TR.I["m"]] > 0
            dx_h = me_h[..., TR.I["x"]] - S[..., TR.I["x"]].gather(1, tc_h)
            dz_h = me_h[..., TR.I["z"]] - S[..., TR.I["z"]].gather(1, tc_h)
            d_ht_h = torch.sqrt(dx_h * dx_h + dz_h * dz_h)
            intercepted_h = (
                on_my & order["hunt"] & (order["skill"] == 2) & (order["tgt"] >= 0)
                & (order["tgt"] == order["hunt_tgt"]) & me_in_m_h & (d_ht_h > 35.0)
            )
            order["skill"] = torch.where(intercepted_h, torch.zeros_like(order["skill"]), order["skill"])
            order["tgt"] = torch.where(intercepted_h, torch.full_like(order["tgt"], -1), order["tgt"])
            me_free_h = (
                (me_h[..., TR.I["alive"]] > 0)
                & ~(me_h[..., TR.I["r"]] > 0)
                & ~me_in_m_h
            )
            order["hunt"] = (
                on_my & order["hunt"] & (order["skill"] == 2) & (order["tgt"] >= 0)
                & (order["tgt"] == order["hunt_tgt"])
                & me_free_h & tgt_rng_h & tgt_stand_h
            )
        inf_leash_ok = None
        if bool(oc.get("attack_leash", True)):
            att_l = on_my & (order["skill"] == 2) & (order["tgt"] >= 0)
            leash_end = torch.zeros_like(att_l)
            has_non_ranged = bool((on_my & ~self.ranged_row[idx][:, None]).any())
            if has_non_ranged:
                from net.tactic import side as _TS
                me_l = S.gather(1, s0[..., None].expand(-1, -1, S.shape[-1]))
                own_run = me_l[..., TR.I["run"]]
                is_ranged_u = (me_l[..., TR.I["range"]] > 0) | self.ranged_row[idx][:, None]
                is_fast_u = own_run >= 6.5
                is_lord_u = (self.anchor[idx] >= 0)[:, None].expand_as(on_my)
                if card is not None:
                    c_r = card[self.bi[idx]]
                    is_lord_u = is_lord_u | (c_r[..., _TS.LORD_CARD].gather(1, s0) > 0.5)
                    is_fast_u = (
                        is_fast_u
                        | (c_r[..., 40].gather(1, s0) > 0.5)
                        | (c_r[..., 41].gather(1, s0) > 0.5)
                        | (c_r[..., 43].gather(1, s0) > 0.5)
                    )
                is_inf_u = ~is_fast_u & ~is_ranged_u & ~is_lord_u
                me_free = ~(me_l[..., TR.I["m"]] > 0)
                if bool((on_my & is_inf_u & me_free).any()):
                    gap_mat = battle_gaps(raw)
                    is_destroy_row = self.order[idx, DC.VERBS.index("destroy")] > 0.5  # [r]
                    is_breakout_row = is_destroy_row & self.lm_breakout[idx]           # [r]
                    des_leash_m = float(getattr(self, "_hybrid_destroy_leash_m", None) or 110.0)
                    hold_leash_m = float(getattr(self, "_hybrid_hold_leash_m", None) or 60.0)
                    max_leash_d = torch.where(
                        is_breakout_row,
                        torch.full_like(is_destroy_row, 400.0, dtype=gap_mat.dtype),
                        torch.where(
                            is_destroy_row,
                            torch.full_like(is_destroy_row, des_leash_m, dtype=gap_mat.dtype),
                            torch.full_like(is_destroy_row, hold_leash_m, dtype=gap_mat.dtype),
                        ),
                    )                                                                  # [r]
                    # Unified leash mask over all battle slots N for each free melee infantry unit g: [r, Gm, N].
                    # One mask governs leash_end (actual target slot), fx.inf_leash_ok (Walk.open), and _assault_fill!
                    tg_n_free = ~(S[..., TR.I["m"]] > 0)                                     # [r, N]
                    tg_n_run = S[..., TR.I["run"]]                                           # [r, N]
                    all_n = torch.arange(self.N, device=self.dev)[None, None, :]
                    edge_d_gn = gap_mat[k[:, :, None], s0[:, :, None], all_n]                # [r, Gm, N]
                    max_leash_gn = max_leash_d[:, None, None].expand_as(edge_d_gn)           # [r, Gm, N]
                    if bool(order["hunt"].any()):
                        en_rng_h_n = S[..., TR.I["range"]] > 0.0                             # [r, N]
                        hunt_tgt_gn = (
                            order["hunt"][:, :, None]
                            & (all_n == order["tgt"][:, :, None])
                            & en_rng_h_n[:, None, :]
                        )
                        max_leash_gn = torch.where(
                            hunt_tgt_gn,
                            torch.clamp(max_leash_gn, min=320.0),
                            max_leash_gn,
                        )
                    too_far_gn = edge_d_gn > max_leash_gn                                    # [r, Gm, N]
                    too_fast_gn = (
                        (tg_n_run[:, None, :] > 1.45 * own_run[:, :, None].clamp(min=0.1))
                        & (edge_d_gn > 35.0)
                    )                                                                        # [r, Gm, N]
                    leashed_gn = (
                        on_my[:, :, None]
                        & is_inf_u[:, :, None]
                        & me_free[:, :, None]
                        & tg_n_free[:, None, :]
                        & (too_far_gn | too_fast_gn)
                    )                                                                        # [r, Gm, N]
                    # Endgame fallback (verb == 'destroy' ONLY; verb == 'hold' stays 100% bit-exact legacy):
                    # While any visible standing non-lord slow melee enemy exists for unit g, standard leash
                    # stays in force (infantry never chases fast wolves or >110m enemies while melee remains).
                    # Once NO slow melee enemy remains (e.g. only Skaven slingers/runners left), lift too_fast
                    # and too_far on remaining foot enemies (or all remaining valid enemies if only cavalry/wolves
                    # remain) so destroy-verb infantry finishes the endgame cleanly instead of freezing in HOLD.
                    if bool(is_destroy_row.any()):
                        en_side = S[..., TR.I["side"]]                                       # [r, N]
                        my_side = torch.where(
                            self.mine[idx], en_side, torch.zeros_like(en_side)
                        ).amax(1)                                                            # [r]
                        en_valid_n = (
                            (S[..., TR.I["alive"]] > 0)
                            & (en_side > 0)
                            & (en_side != my_side[:, None])
                            & ~(S[..., TR.I["r"]] > 0)
                            & ~(S[..., TR.I["s"]] > 0)
                            & (S[..., TR.I["vis"]] > 0)
                        )                                                                    # [r, N]
                        en_is_ranged_n = S[..., TR.I["range"]] > 0                           # [r, N]
                        en_superfast_n = tg_n_run >= 6.5                                     # [r, N]
                        if card is not None:
                            en_valid_n = en_valid_n & ~(c_r[..., _TS.LORD_CARD] > 0.5)
                            en_is_ranged_n = (
                                en_is_ranged_n
                                | (c_r[..., 28] > 0.5)
                                | (c_r[..., 39] > 0.5)
                                | (c_r[..., 41] > 0.5)
                                | (c_r[..., 47] > 0.5)
                            )
                            en_superfast_n = (
                                en_superfast_n
                                | (c_r[..., 40] > 0.5)
                                | (c_r[..., 41] > 0.5)
                                | (c_r[..., 43] > 0.5)
                            )
                        en_slow_for_g = tg_n_run[:, None, :] <= 1.45 * own_run[:, :, None].clamp(min=0.1)
                        has_slow_melee = (
                            en_valid_n[:, None, :] & ~en_is_ranged_n[:, None, :] & en_slow_for_g
                        ).any(dim=2)                                                         # [r, Gm]
                        en_foot_valid = en_valid_n & ~en_superfast_n                         # [r, N]
                        has_foot_en = en_foot_valid.any(dim=1)                               # [r]
                        endgame_pool = torch.where(has_foot_en[:, None], en_foot_valid, en_valid_n)
                        lift_endgame = (
                            is_destroy_row[:, None, None]
                            & ~has_slow_melee[:, :, None]
                            & endgame_pool[:, None, :]
                        )                                                                    # [r, Gm, N]
                        leashed_gn = leashed_gn & ~lift_endgame

                    inf_leash_ok_n = ~leashed_gn                                             # [r, Gm, N]
                    if bool(att_l.any()):
                        tc_l = order["tgt"].clamp(min=0)
                        # Active TP-1 chase orders are exempt from normal 60m/1.45x attack_leash (they use chase leash below!)
                        leash_end = att_l & ~order["chase"] & ~inf_leash_ok_n.gather(2, tc_l[..., None])[..., 0]
                        if bool(leash_end.any()):
                            order["skill"] = torch.where(leash_end, torch.zeros_like(order["skill"]), order["skill"])
                            order["tgt"] = torch.where(leash_end, torch.full_like(order["tgt"], -1), order["tgt"])
                            order["hunt"] = order["hunt"] & ~leash_end
                    # Project unified mask onto rr["slot"] for Walk.open(g) and _assault_fill!
                    rr_sl_l = rr["slot"].clamp(min=0)                                        # [r, K]
                    inf_leash_ok = torch.where(
                        rr["slot"][:, None, :] >= 0,
                        inf_leash_ok_n.gather(2, rr_sl_l[:, None, :].expand(-1, s0.shape[1], -1)),
                        torch.ones((r, s0.shape[1], rr_sl_l.shape[1]), dtype=torch.bool, device=self.dev),
                    )
            self._count("ended_leash", idx, leash_end)
        # Dedicated TP-1 chase leash (exact sim/battle.py:1462 rally_free_m centre-to-centre metric) + per-target cooldown!
        chase_leash_ok = None
        if chase_enabled:
            ch_cfg = _CH.chase_cfg()
            ch_leash_m = float(ch_cfg.get("leash_m", 95.0))
            ch_max_age_s = float(ch_cfg.get("max_age_s", 120.0))
            ch_cd_s = float(ch_cfg.get("cooldown_s", 20.0))
            gx = S[..., TR.I["x"]].gather(1, s0)                                             # [r, Gm]
            gz = S[..., TR.I["z"]].gather(1, s0)                                             # [r, Gm]
            dist_gn = torch.sqrt(
                (gx[:, :, None] - S[..., TR.I["x"]][:, None, :]) ** 2
                + (gz[:, :, None] - S[..., TR.I["z"]][:, None, :]) ** 2
            )                                                                                # [r, Gm, N]
            ch_att = on_my & (order["skill"] == 2) & (order["tgt"] >= 0) & order["chase"]
            tc_ch = order["tgt"].clamp(min=0)
            ch_dist = dist_gn.gather(2, tc_ch[..., None])[..., 0]
            ch_age = (now - order["born"]).clamp(min=0.0)
            ch_drop = ch_att & ((ch_dist > ch_leash_m) | (ch_age > ch_max_age_s))
            cooldown = self.chase_cd_until[idx]
            dropped = torch.zeros_like(cooldown, dtype=torch.long).scatter_add_(1, tc_ch, ch_drop.long())
            self.chase_cd_until[idx] = torch.where(dropped > 0, now + ch_cd_s, cooldown)
            order["skill"] = order["skill"].masked_fill(ch_drop, 0)
            order["tgt"] = order["tgt"].masked_fill(ch_drop, -1)
            order["chase"] = order["chase"] & ~ch_drop
            self._count("ended_chase_leash", idx, ch_drop)
            cd_ok_n = (now >= self.chase_cd_until[idx])                                      # [r, N]
            ch_ok_n = (dist_gn <= ch_leash_m) & cd_ok_n[:, None, :]                          # [r, Gm, N]
            rr_sl_c = rr["slot"].clamp(min=0)                                                # [r, K]
            chase_leash_ok = torch.where(
                rr["slot"][:, None, :] >= 0,
                ch_ok_n.gather(2, rr_sl_c[:, None, :].expand(-1, s0.shape[1], -1)),
                torch.zeros((r, s0.shape[1], rr_sl_c.shape[1]), dtype=torch.bool, device=self.dev),
            )
        if bool(oc.get("cap_all", True)):
            me = S.gather(1, s0[..., None].expand(-1, -1, S.shape[-1]))
            out_me = on_my & ((me[..., TR.I["r"]] > 0) | (me[..., TR.I["alive"]] <= 0)) & (order["skill"] == 2)
            order["skill"] = torch.where(out_me, torch.zeros_like(order["skill"]), order["skill"])
            order["tgt"] = torch.where(out_me, torch.full_like(order["tgt"], -1), order["tgt"])
            order["chase"] = order["chase"] & ~out_me
            order["hunt"] = order["hunt"] & ~out_me
            self._count("striker_routed", idx, out_me & (order["tgt"] >= -1))
        bind = self.anchor[idx] >= 0
        if bool(bind.any()):
            # an anchored group's parcel binds its targets (module doc): an order on a target outside the mask ends
            tc = order["tgt"].clamp(min=0)
            off = on_my & bind[:, None] & (order["tgt"] >= 0) & ~self.target[idx].gather(1, tc)
            order["tgt"] = torch.where(off, torch.full_like(order["tgt"], -1), order["tgt"])
            order["chase"] = order["chase"] & ~off
            order["hunt"] = order["hunt"] & ~off
            self._count("ended_off_mask", idx, off)
        else:
            bind = None
        lord_ok = self.lord_ok[idx] if bool(self.lord_ok[idx].any()) else None
        ranged = self.ranged_row[idx]
        has_ranged = bool(ranged.any())
        ul_rgk = None
        unit_ranged = None
        screen_open_f = bool(getattr(self, "_shooter_screen_open", False))
        if unit_legal is not None:
            if card is not None:
                is_sh_g = on_my & SG.is_missile_infantry(card[self.bi[idx]]).gather(1, s0)
            else:
                is_sh_g = torch.zeros_like(on_my)
            unit_ranged = ranged[:, None] | (on_my & is_sh_g)
            if bool(unit_ranged.any()):
                ul = unit_legal.to(self.dev)
                direct_ul = (not unit_legal_preindexed) and (ul.shape[0] == self.B)
                tc = order["tgt"].clamp(min=0)
                if direct_ul:
                    bi_r = self.bi[idx]
                    bad_ul = on_my & unit_ranged & (order["tgt"] >= 0) & ~ul[bi_r[:, None], s0, tc]
                else:
                    bad_ul = on_my & unit_ranged & (order["tgt"] >= 0) & ~ul[k, s0, tc]
                order["tgt"] = torch.where(bad_ul, torch.full_like(order["tgt"], -1), order["tgt"])
                if screen_open_f:
                    order["skill"] = torch.where(
                        bad_ul & (order["skill"] == SC.ATTACK),
                        torch.full_like(order["skill"], SC.HOLD),
                        order["skill"],
                    )
                order["chase"] = order["chase"] & ~bad_ul
                self._count("ended_unit_illegal", idx, bad_ul)
                rr_sl = rr["slot"].clamp(min=0)
                if direct_ul:
                    ul_rgk = (ul[bi_r[:, None, None], s0[:, :, None], rr_sl[:, None, :]]
                              & (rr["slot"][:, None, :] >= 0) & on_my[:, :, None])
                else:
                    ul_rgk = (ul[k[:, :, None], s0[:, :, None], rr_sl[:, None, :]]
                              & (rr["slot"][:, None, :] >= 0) & on_my[:, :, None])
            else:
                unit_ranged = None
        chase_slot_valid = None
        if chase_enabled:
            ch_post = on_my & (order["skill"] == 2) & (order["tgt"] >= 0) & order["chase"]
            tc_p = order["tgt"].clamp(min=0)
            chase_slot_valid = (
                ch_post
                & (S[..., TR.I["alive"]].gather(1, tc_p) > 0)
                & (S[..., TR.I["vis"]].gather(1, tc_p) > 0)
                & (S[..., TR.I["r"]].gather(1, tc_p) > 0)
                & ~(S[..., TR.I["s"]].gather(1, tc_p) > 0)
            )
        # Wave 2 (Lord Rescue): compute observable own-Lord state & distances BEFORE `OR.Facts(...)` so
        # `valid`, `t_valid`, `striking`, and `free` stay 100% consistent across multi-tick closed-loop & WH3!
        bi_idx = self.bi[idx]
        sl_c = rr["slot"].clamp(min=0)
        lr_open_f = bool(getattr(self, "_lord_rescue_open", False))
        own_lord_obs = None
        own_lord_gap_k = None
        own_lord_dist_k = None
        g0_lord_ok_k = None
        own_lord_raw = getattr(self, "_own_lord_raw", None)
        if lr_open_f and own_lord_raw is not None and card is not None and not (is_v4_player and screen_open_f):
            I_r = TR.I
            S_full = own_lord_raw[bi_idx]                                            # [r, N, RAW]
            cd_r = card[bi_idx]                                                      # [r, N, 69]
            side_f = S_full[..., I_r["side"]].round().long()
            own_side_r = torch.where(self.mine[idx], side_f, torch.zeros_like(side_f)).amax(1, keepdim=True)
            is_own_lord_n = (
                (side_f == own_side_r) & (own_side_r > 0)
                & (cd_r[..., OR.LORD_COL - RW.RI["p0"]] > 0.5)
                & (S_full[..., I_r["alive"]] > 0)
                & ~(S_full[..., I_r["r"]] > 0)
                & ~(S_full[..., I_r["s"]] > 0)
            )
            has_l = is_own_lord_n.any(1)                                             # [r]
            ls_r = is_own_lord_n.float().argmax(1).long()                            # [r]
            ri_v = torch.arange(r, device=self.dev)
            lx = S_full[ri_v, ls_r, I_r["x"]].float()
            lz = S_full[ri_v, ls_r, I_r["z"]].float()
            lhp = S_full[ri_v, ls_r, I_r["hp"]].float().clamp(0.0, 1.0)
            lmp = S_full[ri_v, ls_r, I_r["mp"]].float().clamp(0.0, 1.0)
            lm = (S_full[ri_v, ls_r, I_r["m"]] > 0).float()
            ldhp = self._cur_dhp[bi_idx][ri_v, ls_r].clamp(-1.0, 1.0)
            ldmp = self._cur_dmp[bi_idx][ri_v, ls_r].clamp(-1.0, 1.0)
            gap_full = battle_gaps(own_lord_raw)
            gap_l_n = gap_full[ri_v, ls_r]                                           # [r, N]
            dist_l_n = torch.sqrt(
                (S_full[..., I_r["x"]].float() - lx[:, None]) ** 2
                + (S_full[..., I_r["z"]].float() - lz[:, None]) ** 2
            )                                                                        # [r, N]
            foe_stand_f = (
                (side_f != own_side_r) & (side_f > 0)
                & (S_full[..., I_r["alive"]] > 0) & (S_full[..., I_r["vis"]] > 0)
                & ~(S_full[..., I_r["r"]] > 0) & ~(S_full[..., I_r["s"]] > 0)
            )
            eng_l = (foe_stand_f & (gap_l_n <= 4.0)).any(1).float()
            hl_f = has_l.float()
            own_lord_obs = torch.stack([
                hl_f,
                lhp * hl_f,
                lmp * hl_f,
                (ldhp * 2.0).clamp(-1.0, 1.0) * hl_f,
                (ldmp * 2.0).clamp(-1.0, 1.0) * hl_f,
                torch.maximum(lm, eng_l) * hl_f,
                lm * hl_f,
                eng_l * hl_f,
            ], dim=-1)                                                               # [r, 8]
            big_g = torch.full((r, rr["slot"].shape[1]), 1e6, dtype=torch.float32, device=self.dev)
            own_lord_gap_k = torch.where(rr["mask"] & has_l[:, None], gap_l_n.gather(1, sl_c), big_g)
            own_lord_dist_k = torch.where(rr["mask"] & has_l[:, None], dist_l_n.gather(1, sl_c), big_g)
            is_unb = torch.ones(r, dtype=torch.bool, device=self.dev) if bind is None else ~bind
            g0_lord_ok_k = (is_unb & ~ranged & has_l)[:, None] & (own_lord_gap_k <= 45.0)
        if screen_open_f:
            # Symmetrically lift legacy `~self.lord` exclusion for unbound non-ranged groups so the neural
            # policy itself decides when infantry should intercept an enemy Lord (independent of own-Lord status!).
            is_unb_s = torch.ones(r, dtype=torch.bool, device=self.dev) if bind is None else ~bind
            scr_lord_ok = (is_unb_s & ~ranged)[:, None].expand(r, rr["slot"].shape[1])
            g0_lord_ok_k = scr_lord_ok if g0_lord_ok_k is None else (g0_lord_ok_k | scr_lord_ok)
        fx = OR.Facts(rr, ctx, order, bind=bind, lord_ok=lord_ok,
                      ranged=ranged if has_ranged else None, unit_legal=ul_rgk,
                      unit_ranged=unit_ranged,
                      inf_leash_ok=inf_leash_ok, chase_leash_ok=chase_leash_ok,
                      chase_slot_valid=chase_slot_valid, g0_lord_ok_k=g0_lord_ok_k)
        # Attach observable shooter-screening / rescue static features BEFORE `_slice_fx` (1:1 sim == WH3 bridge!)
        fx.shooter_screen_open = screen_open_f
        if screen_open_f and card is not None and not is_v4_player:
            from net.tactic import heads as _TH
            S_scr = raw[bi_idx] if raw.shape[0] == self.B else raw
            cd_scr = card[bi_idx] if card.shape[0] == self.B else card
            side_scr = S_scr[..., TR.I["side"]].round().long()
            own_side_scr = torch.where(self.mine[idx], side_scr, torch.zeros_like(side_scr)).amax(1, keepdim=True)
            s_stat, s_cbase, s_has = _TH.build_shooter_screen_static(
                S_scr, cd_scr, own_side_scr, ctx.my, rr["slot"], rr["mask"],
            )
            fx.screen_static = s_stat
            fx.screen_crisis_base = s_cbase
            fx.screen_has_sh = s_has
        else:
            fx.screen_static = None
            fx.screen_crisis_base = None
            fx.screen_has_sh = None
        # ticks in melee (self.mt): this tick counts; the rows read it as fx.mt [r, K]
        seen_m = torch.zeros((r, self.N + 1), dtype=torch.bool, device=self.dev)     # (column N: the empty rows)
        on_m = rr["mask"] & (rr["rows"][..., RW.RI["m"]] > 0.5)
        seen_m.scatter_(1, torch.where(rr["slot"] >= 0, rr["slot"], self.N), on_m)
        seen_m = seen_m[:, :self.N]
        mt = torch.where(seen_m, self.mt[idx] + 1, torch.zeros_like(self.mt[idx]))
        self.mt[idx] = mt
        fx.mt = torch.where(rr["mask"], mt.gather(1, rr["slot"].clamp(min=0)), torch.zeros_like(rr["slot"]))
        # Attach 10s observable HP/MP trends + own-Lord rescue features
        fx.ctx_dhp = torch.where(rr["mask"], self._cur_dhp[bi_idx].gather(1, sl_c), torch.zeros_like(fx.s))
        fx.ctx_dmp = torch.where(rr["mask"], self._cur_dmp[bi_idx].gather(1, sl_c), torch.zeros_like(fx.s))
        fx.lord_rescue_open = lr_open_f
        fx.own_lord_obs = own_lord_obs
        fx.own_lord_gap_k = own_lord_gap_k
        fx.own_lord_dist_k = own_lord_dist_k
        if self._ctx_prev_tgt is not None:
            fx.ctx_prev_tgt = torch.where(on_my, self._ctx_prev_tgt[idx][k, s0], torch.full_like(s0, -1))
            fx.ctx_prev_age = torch.where(on_my, self._ctx_prev_age[idx][k, s0], torch.zeros_like(s0, dtype=torch.float32))
        else:
            fx.ctx_prev_tgt = torch.full_like(s0, -1)
            fx.ctx_prev_age = torch.zeros_like(s0, dtype=torch.float32)
        fx.ctx_open = bool(self._ctx_open)
        # Wave 3 (MOVE_FRAME) tactical repositioning transit check + observable feature build
        rep_on_g = on_my & self.reposition_on[idx][k, s0]
        rep_until_g = torch.where(on_my, self.reposition_until[idx][k, s0], torch.full_like(s0, -1e9, dtype=torch.float32))
        rep_cd_g = torch.where(on_my, self.reposition_cd_until[idx][k, s0], torch.full_like(s0, -1e9, dtype=torch.float32))
        ux_g = S[k, s0, TR.I["x"]].float()
        uz_g = S[k, s0, TR.I["z"]].float()
        rx_g = self.reposition_x[idx][k, s0]
        rz_g = self.reposition_z[idx][k, s0]
        dist_rep_g = torch.sqrt((ux_g - rx_g) ** 2 + (uz_g - rz_g) ** 2)
        # Early-expire transit lock as soon as unit arrives within <= 12m OR enters melee; clear anchor if unit routs/dies
        # (prevents stale second shield anchor if a routed shield unit later rallies!).
        rep_on_g = rep_on_g & fx.able
        arrived_or_melee = rep_on_g & (now < rep_until_g) & ((dist_rep_g <= 12.0) | fx.g_m)
        rep_until_g = torch.where(arrived_or_melee, torch.full_like(rep_until_g, now - 1e-3), rep_until_g)
        rep_until_g = torch.where(fx.able, rep_until_g, torch.full_like(rep_until_g, -1e9))
        in_transit_g = rep_on_g & (now < rep_until_g) & (dist_rep_g > 12.0) & ~fx.g_m & fx.able
        # Decoupled ranged out-of-range predicates (gated on `dist_to_fr > 75.0m` so TacticNet4 keeps 100% of
        # its normal single-step 45-50m pre-contact positioning inside/near the Operative group frame):
        #   1) `oor_no_melee_threat`: shooter with ammo stranded >75m from its Operative group frame with NO visible
        #      standing enemy within firing range AND NO visible standing enemy melee within 65m -> suppress
        #      further retreat/flank re-triggers until it returns within <=75m or a threat enters range.
        #   2) `stale_rep_release`: finished reposition anchor on such a shooter releases back to its normal
        #      Operative group frame (`U.world(prev, tiles)`) when that frame is strictly closer (>10m) and safe
        #      (no visible standing enemy melee within 55m).
        oor_no_melee_threat = torch.zeros_like(rep_on_g)
        stale_rep_release = torch.zeros_like(rep_on_g)
        cand_oor_base = (
            on_my & fx.able & ~fx.g_m & ~in_transit_g & prev["on"]
            & (S[k, s0, TR.I["range"]].float() > 0.0)
            & (S[k, s0, TR.I["ammo"]].float() > 0.0)
        )
        if has_prev and bool(cand_oor_base.any()):
            fr_w = U.world(prev, tiles)
            fr_x_g = fr_w["x"].float()
            fr_z_g = fr_w["z"].float()
            dist_to_fr = torch.sqrt((ux_g - fr_x_g) ** 2 + (uz_g - fr_z_g) ** 2)
            cand_oor = cand_oor_base & (dist_to_fr > 75.0)
            if bool(cand_oor.any()):
                u_rng_g = S[k, s0, TR.I["range"]].float()
                ex_n = S[..., TR.I["x"]].float()[:, None, :]
                ez_n = S[..., TR.I["z"]].float()[:, None, :]
                side_s = S[..., TR.I["side"]].round().long()
                own_side_s = torch.where(self.mine[idx], side_s, torch.zeros_like(side_s)).amax(1, keepdim=True)
                en_vis_stand = (
                    (side_s != own_side_s) & (own_side_s > 0) & (side_s > 0)
                    & (S[..., TR.I["alive"]] > 0) & (S[..., TR.I["vis"]] > 0)
                    & ~(S[..., TR.I["r"]] > 0) & ~(S[..., TR.I["s"]] > 0)
                )
                if card is not None:
                    c_rep = card[bi_idx]
                    en_is_rng_s = (
                        (c_rep[..., SG.CAST_MISSILE_COL].float() > 0.5)
                        | (c_rep[..., 41].float() > 0.5)  # missile_cavalry
                        | (c_rep[..., SG.WARMACHINE_COL].float() > 0.5)
                        | ((c_rep[..., 28].float() > 0.5) & (S[..., TR.I["range"]].float() > 45.0))
                    )
                else:
                    en_is_rng_s = S[..., TR.I["range"]].float() > 10.0
                en_mel_vis = en_vis_stand & ~en_is_rng_s
                inf_d = torch.full((r, ux_g.shape[1], S.shape[1]), 1e9, dtype=torch.float32, device=self.dev)
                d_cur_en_all = torch.sqrt((ex_n - ux_g[:, :, None]) ** 2 + (ez_n - uz_g[:, :, None]) ** 2)
                d_cur_en = torch.where(en_vis_stand[:, None, :], d_cur_en_all, inf_d).amin(dim=-1)
                d_cur_mel = torch.where(en_mel_vis[:, None, :], d_cur_en_all, inf_d).amin(dim=-1)
                has_vis_en_r = en_vis_stand.any(dim=1)[:, None]
                oor_no_melee_threat = (
                    cand_oor
                    & has_vis_en_r
                    & (d_cur_en > u_rng_g)
                    & (d_cur_mel > 65.0)
                )
                if bool((rep_on_g & oor_no_melee_threat).any()):
                    d_anc_en = torch.where(
                        en_vis_stand[:, None, :],
                        torch.sqrt((ex_n - rx_g[:, :, None]) ** 2 + (ez_n - rz_g[:, :, None]) ** 2),
                        inf_d,
                    ).amin(dim=-1)
                    d_fr_en_all = torch.sqrt((ex_n - fr_x_g[:, :, None]) ** 2 + (ez_n - fr_z_g[:, :, None]) ** 2)
                    d_fr_en = torch.where(en_vis_stand[:, None, :], d_fr_en_all, inf_d).amin(dim=-1)
                    d_fr_mel = torch.where(en_mel_vis[:, None, :], d_fr_en_all, inf_d).amin(dim=-1)
                    stale_rep_release = (
                        rep_on_g
                        & oor_no_melee_threat
                        & (d_anc_en > u_rng_g)
                        & ((d_fr_en + 10.0) < torch.minimum(d_cur_en, d_anc_en))
                        & (d_fr_mel > 55.0)
                    )
                    rep_on_g = rep_on_g & ~stale_rep_release
                    rep_until_g = torch.where(stale_rep_release, torch.full_like(rep_until_g, -1e9), rep_until_g)
        cd_active_g = on_my & (now < rep_cd_g)
        cd_active_eff = cd_active_g | oor_no_melee_threat
        pos_open_f = bool(getattr(self, "_pos_reposition_open", False))
        fx.pos_reposition_open = pos_open_f
        fx.pos_feats = None
        fx.pos_legal = None
        fx.pos_cand_xy = None
        nav_r = None
        already_adv_b = None
        if pos_open_f and card is not None:
            S_pos_src = getattr(self, "_pos_full_raw", None)
            S_pos = S_pos_src[bi_idx] if S_pos_src is not None else S
            stand_pos = (S_pos[..., TR.I["alive"]] > 0) & ~(S_pos[..., TR.I["r"]] > 0) & ~(S_pos[..., TR.I["s"]] > 0)
            sh_u_mask = SG.is_missile_infantry(card)[bi_idx]
            rep_all = (self.reposition_on & self.mine & (~self.ranged_row)[:, None]).view(self.B, self.G, self.N)
            rep_any_b = rep_all[bi_idx].any(dim=1) & (~sh_u_mask)
            already_adv_b = (rep_any_b & stand_pos).any(dim=1)
            nav_all = getattr(self, "_pos_nav", None)
            if nav_all is not None:
                if len(nav_all) >= self.B and len({id(nv) for nv in nav_all[:self.B]}) == 1:
                    nav_r = [nav_all[0]] * r
                else:
                    nav_r = [nav_all[int(b_i)] if int(b_i) < len(nav_all) else None for b_i in bi_idx.tolist()]
            if not is_v4_player:
                from net.tactic import heads as _HD
                w_pos = OR.Walk(fx)
                has_open_tgt = torch.stack([w_pos.open(gg).any(dim=-1) for gg in range(fx.G)], dim=1)
                uh_pos = getattr(self, "_pos_unit_height", None)
                pf_pos, pl_pos, pxy_pos = _HD.pos_reposition_feats(
                    S_pos, card[bi_idx], rr["rows"], fx.g_row, my, fx.able, fx.g_m, fx.striking,
                    self.heading[idx], bounds, self._cur_dhp[bi_idx],
                    in_transit_g, cd_active_eff, already_adv_b, has_open_tgt,
                    mask=rr["mask"], nav_list=nav_r,
                    unit_height=uh_pos[bi_idx] if uh_pos is not None else None,
                )
                fx.pos_feats = pf_pos
                fx.pos_legal = pl_pos
                fx.pos_cand_xy = pxy_pos
        cause = U.Seq(tiles, my.shape[1]).causes(ctx.prev, ctx.able)
        hole = not bool(tcfg()["orders"]["hole_fits"])
        must = cause["first"] | cause["zone"] | (cause["hole"] if hole else torch.zeros_like(cause["hole"]))
        melee = fx.g_m
        if bind is not None:
            # (an anchored LORD row: 'in melee' is the executor's engaged - its m, or a standing enemy within
            # scripts.TOUCH_M of it edge to edge (net/unit/lord.engaged_of): the level never stores an attack the
            # executor would defer. Exclude ranged rows: shooters check ~fx.g_m / legal_ranged, never lord.engaged_of!)
            bind_lord = bind & ~self.ranged_row[idx]
            if bool(bind_lord.any()):
                shat = rr["rows"][..., RW.RI["s"]] > 0.5
                foe = fx.enemy & ~fx.r & ~shat                                     # [r, K]
                eng = ((fx.g_gap <= SC.TOUCH_M) & foe[:, None, :]).any(2) & fx.able # [r, G]
                melee = torch.where(bind_lord[:, None], melee | eng, melee)
        exempt = fx.striking | (melee if self.hygiene else torch.zeros_like(melee))
        must = must & ~exempt
        # (View.idx: the level's rows; by_battle (tactic/side.Side group mode, each group ticked apart) - the rows'
        # battles, so the infantry's players and readers key as with one group a battle; View.row the rows, View.grp
        # their groups)
        view = OR.View(rr, ctx, tiles, fx, order, must, exempt, melee, cause, now,
                       self.bi[idx] if self.by_battle else idx, self.hygiene, raw=S,
                       card=None if card is None else card[self.bi[idx]], bounds=bounds, sim=sim, inp=inp,
                       command=self.order[idx], parcel=p)
        view.row = idx
        if self.by_battle:
            view.grp = self.gi[idx]
        if is_v4_player:
            if getattr(self, "_intent_vec", None) is not None:
                view.intent_vec = self._intent_vec[idx]
            view.rel_h = getattr(self, "_rel_h", None)
            view.rel_edge = getattr(self, "_rel_edge", None)
            view.card75 = getattr(self, "_card75", None)
            view.unit_h = getattr(self, "_unit_h", None)
            view.veg_m = getattr(self, "_veg_m", None)
            view.rel_raw = getattr(self, "_rel_raw", raw)
            view.rel_bi = bi_idx
        if nav_r is None:
            nav_all = getattr(self, "_pos_nav", None)
            if nav_all is not None:
                if len(nav_all) >= self.B and len({id(nv) for nv in nav_all[:self.B]}) == 1:
                    nav_r = [nav_all[0]] * r
                else:
                    nav_r = [nav_all[int(b_i)] if int(b_i) < len(nav_all) else None for b_i in bi_idx.tolist()]
        view.nav_list = nav_r
        view.in_transit = in_transit_g
        view.cd_active = cd_active_eff
        view.already_adv = already_adv_b
        out = self.player(view)
        skill, tgt, side, change, cnt, approach = OR.masks(view, out, getattr(self.player, "allow", (0, 2)),
                                                           with_approach=True)
        # Wave 3 (MOVE_FRAME) application: new reposition action (1..4) or active transit sprint overrides skill -> HOLD,
        # tgt -> -1, pace -> PACE_FAST, and pins world anchor `(reposition_x, reposition_z)` cleanly across 5s ticks!
        pace_prev = torch.where(on_my, self.pace[idx][k, s0], torch.full_like(s0, Nt.PACE_ANY))
        pos_act = out.get("pos_action")
        do_pos = torch.zeros_like(on_my)
        pre_skill = skill.clone()
        pre_tgt = tgt.clone()
        pre_side = side.clone()
        pre_approach = approach.clone()
        pre_change = change.clone()
        pre_new_att = pre_change & (pre_skill == 2) & (pre_tgt >= 0) & ((pre_tgt != order["tgt"]) | (order["skill"] != 2))
        if pos_act is not None and fx.pos_cand_xy is not None:
            pa = pos_act.to(self.dev).long()
            pa_leg = fx.pos_legal.gather(2, pa.clamp(0, fx.pos_legal.shape[2] - 1)[..., None])[..., 0]
            # Never override an active melee ATTACK order (e.g. Wave 2 Lord Rescue!) with G0 shield advance (act 4);
            # G2 shooters (actions 1..3) ARE allowed to interrupt shooting to retreat from a collapsing screen.
            melee_atk_guard = (pa == 4) & (skill == 2) & (tgt >= 0)
            do_pos = (pa > 0) & pa_leg & (~melee_atk_guard) & on_my & fx.able & ~fx.g_m & ~in_transit_g & ~oor_no_melee_threat
            if bool(do_pos.any()):
                sel_rb = (k.expand_as(s0)[on_my], s0[on_my])
                rb_has = torch.zeros((self.R, self.N), dtype=torch.bool, device=self.dev)
                cur_h = rb_has[idx]
                cur_h[sel_rb] = do_pos[on_my]
                rb_has[idx] = cur_h
                view_slot = (
                    "view_ranged" if bool(ranged.all())
                    else ("view_lord" if (bind is not None and bool(bind.all())) else "view")
                )
                born_pre, chase_pre, hunt_pre, hunt_tgt_pre = _resolve_order_followups(
                    skill, tgt, order, S, now, chase_enabled,
                )
                pace_pre = torch.where(
                    in_transit_g,
                    torch.full_like(pace_prev, Nt.PACE_FAST),
                    torch.where((rep_on_g | stale_rep_release) & (pace_prev == Nt.PACE_FAST), torch.full_like(pace_prev, Nt.PACE_ANY), pace_prev),
                )
                rb = {
                    "has": rb_has, "idx": idx, "k": k, "s0": s0, "on_my": on_my, "view_slot": view_slot,
                    "pre_skill": pre_skill, "pre_tgt": pre_tgt, "pre_side": pre_side,
                    "pre_approach": pre_approach, "pre_chase": chase_pre,
                    "pre_change": pre_change, "pre_new_att": pre_new_att,
                }
                for name, v in (
                    ("skill", skill), ("tgt", tgt), ("side", side), ("approach", approach),
                    ("pace", pace_pre), ("born", born_pre), ("chase", chase_pre),
                    ("hunt_lock", hunt_pre), ("hunt_tgt", hunt_tgt_pre),
                    ("reposition_on", rep_on_g), ("reposition_x", rx_g), ("reposition_z", rz_g),
                    ("reposition_until", rep_until_g), ("reposition_cd_until", rep_cd_g),
                    ("in_transit", in_transit_g), ("did_reposition", in_transit_g),
                ):
                    buf = getattr(self, name).clone()
                    cur_b = buf[idx]
                    cur_b[sel_rb] = v[on_my]
                    buf[idx] = cur_b
                    rb[name] = buf
                self._pos_rollback = rb

                pa_c = pa.clamp(0, fx.pos_cand_xy.shape[2] - 1)
                tx_sel = fx.pos_cand_xy[..., 0].gather(2, pa_c[..., None])[..., 0]
                tz_sel = fx.pos_cand_xy[..., 1].gather(2, pa_c[..., None])[..., 0]
                rep_on_g = rep_on_g | do_pos
                rx_g = torch.where(do_pos, tx_sel, rx_g)
                rz_g = torch.where(do_pos, tz_sel, rz_g)
                rep_until_g = torch.where(do_pos, torch.full_like(rep_until_g, now + 15.0), rep_until_g)
                rep_cd_g = torch.where(do_pos, torch.full_like(rep_cd_g, now + 25.0), rep_cd_g)
        moving_pos = do_pos | in_transit_g
        in_transit_post = (rep_on_g & (now < rep_until_g) & fx.able & ~fx.g_m & (do_pos | in_transit_g))
        did_rep_post = moving_pos
        t4_act_g = out["action"].to(self.dev).long() if torch.is_tensor(out.get("action")) else torch.full_like(skill, -1)
        skill = torch.where(moving_pos, torch.zeros_like(skill), skill)
        tgt = torch.where(moving_pos, torch.full_like(tgt, -1), tgt)
        side = torch.where(moving_pos, torch.full_like(side, -1), side)
        approach = torch.where(moving_pos, torch.zeros_like(approach), approach)
        change = change | do_pos
        pace_new = torch.where(
            moving_pos,
            torch.full_like(pace_prev, Nt.PACE_FAST),
            torch.where((rep_on_g | stale_rep_release) & (pace_prev == Nt.PACE_FAST), torch.full_like(pace_prev, Nt.PACE_ANY), pace_prev),
        )
        self._fell_t = getattr(self, "_fell_t", 0.0) + out["fell"].detach().to(torch.float64).sum()
        self.ticks += r
        bi = self.bi[idx]
        for name, v in cnt.items():
            self._count(name, idx, v)
        for c in ("first", "hole", "zone"):
            self._count("forced_" + c, idx, cause[c] & must & out["forced"])
        self._count("hole_kept", idx, cause["hole"] & ~must)
        self._count("let_go", idx, out.get("let_go", torch.zeros_like(must)))
        self._count("changes", idx, change)
        new_att = change & (skill == 2) & (tgt >= 0) & ((tgt != order["tgt"]) | (order["skill"] != 2))
        self._count("attack_orders", idx, new_att)
        if self._pos_rollback is not None:
            self._pos_rollback["post_change"] = change
            self._pos_rollback["post_new_att"] = new_att
        # the frames (as the formula's path) and the orders, per slot
        new = out["frames"]
        on = new["on"] & on_my
        sel = (k.expand_as(s0)[on_my], s0[on_my])
        for n in FR_KEYS:
            v = torch.where(on, new[n], prev[n])
            cur = self.fr[n][idx]
            cur[sel] = v[on_my]
            self.fr[n][idx] = cur
        drop = out.get("drop", torch.zeros_like(on)) & on_my
        cur = self.fr_on[idx]
        cur[sel] = ((on | prev["on"]) & ~drop)[on_my]
        self.fr_on[idx] = cur
        born, chase_new, hunt_new, hunt_tgt_new = _resolve_order_followups(
            skill, tgt, order, S, now, chase_enabled,
        )
        for name, v in (("skill", skill), ("tgt", tgt), ("side", side), ("born", born), ("approach", approach),
                        ("pace", pace_new), ("chase", chase_new), ("hunt_lock", hunt_new), ("hunt_tgt", hunt_tgt_new),
                        ("reposition_on", rep_on_g), ("reposition_x", rx_g), ("reposition_z", rz_g),
                        ("reposition_until", rep_until_g), ("reposition_cd_until", rep_cd_g),
                        ("in_transit", in_transit_post), ("did_reposition", did_rep_post),
                        ("last_t4_action", t4_act_g)):
            cur = getattr(self, name)[idx]
            cur[sel] = v[on_my]
            getattr(self, name)[idx] = cur
        rec = {"view": view, "skill": skill, "tgt": tgt, "side": side, "change": change, "new_attack": new_att, "bi": bi,
               "my": my, "approach": approach, "chase": chase_new, "pos_action": pos_act,
               "did_reposition": did_rep_post, "in_transit": in_transit_post, "action": out.get("action")}
        if bool(ranged.all()):
            self.view_ranged = rec            # (a tick of ranged rows only: infantry and lord views stay untouched)
        elif bind is not None and bool(bind.all()):
            self.view_lord = rec              # (a tick of anchored rows only: the infantry's view stays the last one)
        else:
            self.view = rec

    def rollback_pos(self, drop_mask: torch.Tensor) -> None:
        """Roll back losing arbitrated `pos_action` slots along with `changes`/`attack_orders` counters and `view`."""
        rb = getattr(self, "_pos_rollback", None)
        rb_m = (drop_mask & rb["has"]) if isinstance(rb, dict) and "has" in rb else torch.zeros_like(drop_mask)
        if bool(rb_m.any()):
            for nm in (
                "skill", "tgt", "side", "approach", "pace", "born",
                "chase", "hunt_lock", "hunt_tgt",
                "reposition_on", "reposition_x", "reposition_z",
                "reposition_until", "reposition_cd_until",
                "in_transit", "did_reposition",
            ):
                t_arr = getattr(self, nm)
                t_arr[:] = torch.where(rb_m, rb[nm], t_arr)
            if "idx" in rb:
                idx_rb, k_rb, s0_rb, on_rb = rb["idx"], rb["k"], rb["s0"], rb["on_my"]
                rb_g = torch.zeros_like(on_rb)
                sel_rb = (k_rb.expand_as(s0_rb)[on_rb], s0_rb[on_rb])
                rb_g[on_rb] = rb_m[idx_rb][sel_rb]
                if "changes" in self.cnt and "post_change" in rb:
                    d_chg = (rb["post_change"] & rb_g).float().sum(1) - (rb["pre_change"] & rb_g).float().sum(1)
                    self.cnt["changes"][idx_rb] = (self.cnt["changes"][idx_rb] - d_chg).clamp(min=0.0)
                if "attack_orders" in self.cnt and "post_new_att" in rb:
                    d_att = (rb["post_new_att"] & rb_g).float().sum(1) - (rb["pre_new_att"] & rb_g).float().sum(1)
                    self.cnt["attack_orders"][idx_rb] = (self.cnt["attack_orders"][idx_rb] - d_att).clamp(min=0.0)
                rec = getattr(self, rb.get("view_slot", "view"), None)
                if isinstance(rec, dict):
                    for r_k, rb_k in (
                        ("skill", "pre_skill"), ("tgt", "pre_tgt"), ("side", "pre_side"),
                        ("approach", "pre_approach"), ("chase", "pre_chase"),
                        ("change", "pre_change"), ("new_attack", "pre_new_att"),
                    ):
                        if r_k in rec and rb_k in rb:
                            rec[r_k] = torch.where(rb_g, rb[rb_k], rec[r_k])
                    if torch.is_tensor(rec.get("pos_action")):
                        rec["pos_action"] = torch.where(rb_g, torch.zeros_like(rec["pos_action"]), rec["pos_action"])
                    if torch.is_tensor(rec.get("did_reposition")):
                        rec["did_reposition"] = torch.where(rb_g, torch.zeros_like(rec["did_reposition"]), rec["did_reposition"])
                    if torch.is_tensor(rec.get("in_transit")):
                        rec["in_transit"] = torch.where(rb_g, torch.zeros_like(rec["in_transit"]), rec["in_transit"])
        rem = drop_mask & ~rb_m
        self.reposition_on[:] = torch.where(rem, torch.zeros_like(self.reposition_on), self.reposition_on)
        self.reposition_until[:] = torch.where(rem, torch.full_like(self.reposition_until, -1e9), self.reposition_until)
        self.in_transit[:] = self.in_transit & ~rem
        self.did_reposition[:] = self.did_reposition & ~rem
        self.pace[:] = torch.where(
            rem & (self.pace == Nt.PACE_FAST),
            torch.full_like(self.pace, Nt.PACE_ANY),
            self.pace,
        )

    def counts(self):
        """{name: [B]} the level's counts (self.cnt) summed over each battle's rows; the lord's (lcnt, per battle)."""
        anc = (self.anchor >= 0).float()
        out = {}
        for n, v in self.cnt.items():
            out[n] = (v * (1 - anc)).view(self.B, self.G).sum(1)
            if bool((anc > 0).any()):
                out["grp_" + n] = (v * anc).view(self.B, self.G).sum(1)
        out.update(self.lcnt)
        return out

    def orders_of(self):
        """{skill, tgt, born, approach} [B, N] each unit's order in force (the row of its group; skill 0, tgt -1, approach
        0 when none)."""
        mem = (self.mine & self.active[:, None]).view(self.B, self.G, self.N)
        any_m = mem.any(1)
        g = mem.float().argmax(1)[:, None]
        out = {}
        for name, none in (("skill", 0), ("tgt", -1), ("born", 0.0), ("approach", 0), ("pace", Nt.PACE_ANY),
                           ("chase", False)):
            v = getattr(self, name).view(self.B, self.G, self.N).gather(1, g)[:, 0]
            out[name] = torch.where(any_m, v, torch.full_like(v, none))
        out["on"] = any_m
        return out

    def areas(self):
        """{x, z, b, front, depth, sb} [R, N] the frames in the world and on [R, N] (active rows, the members)."""
        tiles = ZN.Tiles(self.cx, self.cz, self.heading, self.rows, self.cols, self.tmask)
        w = U.world({**self.fr, "on": self.fr_on}, tiles)
        rep_m = self.reposition_on & self.mine & self.active[:, None]
        w["x"] = torch.where(rep_m, self.reposition_x, w["x"])
        w["z"] = torch.where(rep_m, self.reposition_z, w["z"])
        w["front"] = torch.where(rep_m, torch.full_like(w["front"], 32.0), w["front"])
        w["depth"] = torch.where(rep_m, torch.full_like(w["depth"], 32.0), w["depth"])
        w["on"] = (self.fr_on | self.reposition_on) & self.mine & self.active[:, None]
        w["sb"] = self.heading[:, None].expand_as(w["x"])
        return w


class Units:
    """The frozen unit network's second for my units (as tactic/env.play)."""

    def __init__(self, setup, unit_net, unit_greedy=False, targets=False, still=False, aim=False, gate=False, own=None):
        st, P, dev = setup.st, setup.P, setup.device
        B, N = st.B, st.N
        # unit_net: the network, or the unit's script (net/unit/scripts.py: intend(raw, order, own) - its orders in the
        # network's place, none of the rules below; order: the skill self.skill, the frame, the main target self.prio,
        # the pace); gate: the orders to the game re-issued only when they change (net/common/reissue.py; self.gate)
        self.setup, self.net, self.greedy = setup, unit_net, unit_greedy
        if own is not None:
            self.own_side = int(own)
        elif getattr(setup, "own_side", None) is not None:
            self.own_side = int(setup.own_side)
        elif "side" in st.u:
            sides = st.u["side"][setup.own]
            self.own_side = int(sides[0].item()) if sides.numel() > 0 else 1
        else:
            self.own_side = 1
        from net.common import reissue
        self.gate = reissue.Gate(B, N, dev) if gate else None
        # the group's target to its units (07.11, sim/evidence/diag_m1/night.md): each unit's main target - the order's
        # has_target and the 'my_target' flag of that enemy's row (drill U8: the unit attacks it while allowed) - the
        # target unit of its group nearest to it; off: no target named (as before)
        self.targets = targets
        self.prio = torch.full((B, N), -1, dtype=torch.long, device=dev)
        # 'stand still in the frame' (07.11, the user's 'no fuss'; sim/evidence/diag_m1/night.md): a move of a unit already in
        # its area to a point in that area is a stand (turning to the move's facing) - a quiet battle walked 200-250 m
        # a unit in 120 s inside frames that never moved (the unit network's 'where' wanders over its cells)
        self.still = still
        # 'a shooter shoots its target' (08.11, sim/evidence/diag_m1/night.md 18): the game's shooter firing at will never
        # turns to its target (sim/config/sim.json missile.stand_fire_why: only an attack order turns it), so a gun that
        # walked to its place facing the walk stood loaded 240 s with its target behind it (the bridge base: a mortar
        # 0 shots of 88). A ranged unit standing in its area out of melee, a main target (prio) within its range ->
        # ATTACK on it (it turns and fires there); without a main target, the target it took itself out of its arc ->
        # ATTACK on that. A withdraw or a move out of the area of the unit network stays.
        self.aim = aim
        self.spacing = P.sim["formation"]["spacing_m"]
        self.leash = Dc.Leash(B, N, dev)
        self.wlim = Dc.width_limits(st, P)
        self.cad = cadence.Cadence()
        self.ubuf = torch.zeros((V.T + 1, B, N, len(V.RAW)), device=dev)
        self.in_force = O.hold(B, N, dev)
        self.intended = O.hold(B, N, dev)
        self.intended.kind[:] = O.KEEP                # (no order given yet: the script's 'last' at the first second)
        own = setup.own
        u = st.u
        # before the first frames: a box of 48 m where each unit stands (hold in place)
        self.area = {"x": u["x"].clone(), "z": u["z"].clone(), "b": u["b"].clone(),
                     "front": torch.full((B, N), 48.0, device=dev), "depth": torch.full((B, N), 48.0, device=dev),
                     "sb": u["b"].clone(), "sw": torch.zeros((B, N), device=dev), "on": own.clone()}
        self.arrived = torch.zeros((B, N), dtype=torch.bool, device=dev)
        self.pace = torch.full((B, N), Nt.PACE_ANY, dtype=torch.long, device=dev)
        self.skill = torch.zeros((B, N), dtype=torch.long, device=dev)     # (scripts.SKILLS; 0 hold)
        # (drill T0-2: the attack order's approach - tactic/orders.APPROACHES, 0 front - and its battle second)
        self.approach = torch.zeros((B, N), dtype=torch.long, device=dev)
        self.chase = torch.zeros((B, N), dtype=torch.bool, device=dev)
        self.born = torch.zeros((B, N), device=dev)
        # (drill T0-2: the flank walk's time guard and length, set at the order's first second - scripts.walk_limit)
        self.walk_s = torch.full((B, N), float("inf"), device=dev)
        self.walk_d = torch.zeros((B, N), device=dev)
        # (drill T0-2: the target's facing at a flank order's birth - scripts.birth - and the second of the unit's last
        # MOVE sent to the game - scripts.sent_move)
        self.face0 = torch.full((B, N), float("nan"), device=dev)
        self.move_t = torch.full((B, N), -float("inf"), device=dev)
        self.fresh = torch.zeros((B, N), dtype=torch.bool, device=dev)
        self._fresh_pending = False
        self.bi, self.ii = own.nonzero(as_tuple=True)
        self.n = 0

    def write(self, tac):
        """The tacticians' frames -> the units' areas (only the units with a frame; the others keep theirs)."""
        w = tac.areas()
        sector = float(tcfg()["sector_deg"])
        B, N = self.setup.st.B, self.setup.st.N
        G = tac.G
        on = w["on"].view(B, G, N)
        any_on = on.any(1)
        gsel = on.float().argmax(1)                                           # [B, N] the row of each unit's frame
        moved = torch.zeros((B, N), dtype=torch.bool, device=self.setup.device)
        dx_m = w["x"].view(B, G, N).gather(1, gsel[:, None])[:, 0] - self.area["x"]
        dz_m = w["z"].view(B, G, N).gather(1, gsel[:, None])[:, 0] - self.area["z"]
        moved = any_on & ((dx_m * dx_m + dz_m * dz_m) > (15.0 * 15.0))
        for key in ("x", "z", "b", "front", "depth", "sb"):
            v = w[key].view(B, G, N).gather(1, gsel[:, None])[:, 0]
            self.area[key] = torch.where(any_on, v, self.area[key])
        self.area["sw"] = torch.where(any_on & self.setup.shooter, torch.full_like(self.area["sw"], sector),
                                      self.area["sw"])
        self.arrived = self.arrived & ~moved
        if getattr(tac, "player", None) is not None:
            # the level carries orders: the skill and the main target it chose (not the group's nearest target)
            o = tac.orders_of()
            self.skill = torch.where(o["on"], o["skill"], self.skill)
            self.prio = torch.where(o["on"], o["tgt"], self.prio)
            self._fresh_pending = True
            self.fresh = self.fresh | (o["on"] & ((o["born"] != self.born) | (o["approach"] != self.approach)))
            self.approach = torch.where(o["on"], o["approach"], self.approach)
            self.born = torch.where(o["on"], o["born"], self.born)
            if "chase" in o:
                self.chase = torch.where(o["on"], o["chase"], torch.zeros_like(self.chase))
            if "pace" in o:
                self.pace = torch.where(o["on"], o["pace"], self.pace)
        elif self.targets:
            self.prio = self.prio_of(tac)

    def prio_of(self, tac):
        """[B, N] each own unit's main target: the alive, seen unit of its group's target nearest to it (-1 none)."""
        st = self.setup.st
        u = st.u
        B, N = st.B, st.N
        G = tac.G
        mem = (tac.mine & tac.active[:, None]).view(B, G, N)                  # [B, G, N] my units of each group
        tgt = tac.target.view(B, G, N) & tac.active.view(B, G)[..., None]
        ok = (u["men"] > 0) & ~u["gone"] & u["vis"].bool() & ~u["r"]
        tgt = tgt & ok[:, None, :]
        d = (u["x"][:, :, None] - u["x"][:, None, :]) ** 2 + (u["z"][:, :, None] - u["z"][:, None, :]) ** 2   # [B, i, j]
        # the unit's group's target (each unit in one group at most)
        unit_t = torch.einsum("bgn,bgm->bnm", mem.float(), tgt.float()) > 0                                # [B, i, j]
        dd = torch.where(unit_t, d, torch.full_like(d, float("inf")))
        best = dd.argmin(2)
        best = torch.where(torch.isfinite(dd.min(2).values), best, torch.full_like(best, -1))
        # the group's seed first while it stands and is seen (the operative named it: a focus - human_rules 2.6)
        seed = tac.seed.view(B, G)
        s_ok = (seed >= 0) & ok.gather(1, seed.clamp(min=0)) & tac.active.view(B, G)
        unit_seed = torch.einsum("bgn,bg->bn", mem.float(), torch.where(s_ok, seed + 1, torch.zeros_like(seed)).float())
        us = unit_seed.round().long() - 1                                                                   # [B, N]
        return torch.where(us >= 0, us, best)

    def stand_still(self, o, st, inside):
        """A MOVE inside the unit's own area to a point inside it -> HOLD with the move's facing (module: still)."""
        ar = {k: self.area[k] for k in ("x", "z", "b", "front", "depth")}
        to_in = Dc.signed_dist(o.x, o.z, ar) >= 0
        quiet = (o.kind == O.MOVE) & inside & to_in & self.setup.own
        if not bool(quiet.any()):
            return o
        kind = torch.where(quiet, torch.full_like(o.kind, O.HOLD), o.kind)
        return O.Orders(kind, o.x, o.z, o.target, o.run & ~quiet, o.ability, o.cast_target, o.face, o.width)

    def stay_rule(self, o, st, inside):
        """The rule 'shooters, guns and the lord stay in their area' (08.11, the bridge's game battles: a catapult 138 of
        138 s out of its area under 91 attack orders on a far target, 100 s in melee, 0 shots; sim/evidence/diag_m1/night.md 29)
        on the intended orders o, for my units out of melee and not routing:
        * a shooter's ATTACK on a target beyond its range: out of its area - a MOVE to the area's centre (at the order's
          pace), in it - a HOLD (the unit network's attack walks it at the target);
        * a gun (an artillery unit: guns of its own) goes only to its area and stands: out of it any MOVE / ATTACK is a
          MOVE to the area's centre, in it a MOVE out of it or an ATTACK beyond range is a HOLD;
        * the lord without a main target (the army's formula names one only when the enemy's front wavers): an ATTACK
          on an enemy farther than lord_guard_m - in his area a HOLD, out of it a MOVE to the area's centre.
        A WITHDRAW stays (the unit network's step back from melee)."""
        u = st.u
        own = self.setup.own
        ar = {k: self.area[k] for k in ("x", "z", "b", "front", "depth")}
        free = own & (u["men"] > 0) & ~u["r"] & (u["contact_s"] <= 0)
        tc = o.target.clamp(min=0)
        d = torch.sqrt((u["x"].gather(1, tc) - u["x"]) ** 2 + (u["z"].gather(1, tc) - u["z"]) ** 2)
        att = (o.kind == O.ATTACK) & (o.target >= 0)
        out_pt = (o.kind == O.MOVE) & (Dc.signed_dist(o.x, o.z, ar) < 0)
        ranged = u["range"] > 0
        gun = ranged & (u["eng0"] > 0) if "eng0" in u else torch.zeros_like(ranged)
        far = att & (d > u["range"])
        guard = float(cfg().get("lord_guard_m") or 0.0)
        lord = u["lord"] & ~ranged & (self.prio < 0) & (guard > 0)        # (lord_guard_m 0: the lord's part off)
        direct = ranged & u["direct"].bool() & ~gun if "direct" in u and cfg().get("direct_line", True)             else torch.zeros_like(ranged)
        # (08.11, the bridge's games: a direct-fire sniper ordered to attack a target in range walked through our line
        # to an open line of fire, into melee - out of its area it only goes to the area)
        to_area = free & ~inside & ((ranged & far) | (direct & att) | (gun & (att | (o.kind == O.MOVE)))
                                    | (lord & att & (d > guard)))
        stand = free & inside & ~to_area & ((ranged & far) | (gun & out_pt) | (lord & att & (d > guard)))
        if not bool((to_area | stand).any()):
            return o
        kind = torch.where(to_area, torch.full_like(o.kind, O.MOVE), torch.where(stand, torch.full_like(o.kind, O.HOLD),
                                                                                  o.kind))
        x = torch.where(to_area, self.area["x"], torch.where(stand, u["x"], o.x))
        z = torch.where(to_area, self.area["z"], torch.where(stand, u["z"], o.z))
        tg = torch.where(to_area | stand, torch.full_like(o.target, -1), o.target)
        self.n_stay = getattr(self, "n_stay", 0) + int((to_area | stand).sum())
        return O.Orders(kind, x, z, tg, o.run & ~stand, o.ability, o.cast_target, o.face, o.width)

    def aim_rule(self, o, st, inside):
        """The rule 'a shooter shoots its target' (module: aim) on the intended orders o."""
        u = st.u
        own = self.setup.own
        ar = {k: self.area[k] for k in ("x", "z", "b", "front", "depth")}
        stays = ((o.kind == O.HOLD) | (o.kind == O.KEEP) | (o.kind == O.ATTACK)
                 | ((o.kind == O.MOVE) & (Dc.signed_dist(o.x, o.z, ar) >= 0)))
        ok_u = own & inside & (u["range"] > 0) & (u["men"] > 0) & ~u["r"] & (u["contact_s"] <= 0) & stays
        if not bool(ok_u.any()):
            return o
        # (a target in melee is not ordered: our shooters hit their own there - can_damage_allies; fire at will decides)
        alive = (u["men"] > 0) & ~u["gone"] & u["vis"].bool() & ~u["r"] & (u["contact_s"] <= 0)

        def dist_to(t):
            tc = t.clamp(min=0)
            return torch.sqrt((u["x"].gather(1, tc) - u["x"]) ** 2 + (u["z"].gather(1, tc) - u["z"]) ** 2)
        p = self.prio if self.targets else torch.full_like(self.prio, -1)
        p_ok = (p >= 0) & alive.gather(1, p.clamp(min=0)) & (dist_to(p) <= u["range"])
        a = u["aim_tgt"]
        tc = a.clamp(min=0)
        brg = torch.rad2deg(torch.atan2(u["x"].gather(1, tc) - u["x"], u["z"].gather(1, tc) - u["z"]))
        off = (torch.remainder(brg - u["b"] + 180.0, 360.0) - 180.0).abs()
        a_ok = (a >= 0) & alive.gather(1, tc) & (off > u["arc"]) & (dist_to(a) <= u["range"])
        p_ok = p_ok & ~self.bad_fast(st, p)
        a_ok = a_ok & ~self.bad_fast(st, a)
        t = torch.where(p_ok, p, torch.where(a_ok, a, torch.full_like(a, -1)))
        go = ok_u & (t >= 0)
        # a direct-fire shooter: only with its line of fire open (no own unit in the band to the target as wide as its
        # front), else it stands - an attack order makes the game walk it to an open line, through our line (08.11)
        direct = (u["direct"].bool() & (u["eng0"] <= 0)) if "direct" in u and cfg().get("direct_line", True)             else torch.zeros_like(go)
        own_att = own & inside & (u["range"] > 0) & direct & (u["contact_s"] <= 0) & (o.kind == O.ATTACK) & (o.target >= 0)
        tt = torch.where(go, t, torch.where(own_att, o.target, torch.full_like(t, -1)))
        chk = (go | own_att) & direct
        closed = self.line_closed(st, tt) & chk
        go = go & ~closed
        stand = own_att & closed & ~go
        if not bool((go | stand).any()):
            return o
        kind = torch.where(go, torch.full_like(o.kind, O.ATTACK), torch.where(stand, torch.full_like(o.kind, O.HOLD),
                                                                               o.kind))
        x = torch.where(stand, u["x"], o.x)
        z = torch.where(stand, u["z"], o.z)
        tg = torch.where(go, t, torch.where(stand, torch.full_like(o.target, -1), o.target))
        return O.Orders(kind, x, z, tg, o.run & ~go & ~stand, o.ability, o.cast_target, o.face, o.width)

    def sticky_rule(self, o, st, inside):
        """The rule 'a shooter keeps its target' (08.11, the game's probe: every new order resets a shooter's aim - 3-8.5 s
        to the first shot; the chain changed the long rifles' order 17 times in 43 s and they never fired; plan.md
        'Н-прямой-огонь'): for my ranged units out of melee, not routing -
        * a target in force (its attack order's, else the one it fires at) alive, seen and in range, and no enemy melee
          unit within back_m: an attack on another target, a hold or the same attack again is no new order (KEEP);
        * an attack of a shooter is at a walk (the run flag does not change a standing shooter's order).
        A move out of its area and a withdraw stay."""
        u = st.u
        own = self.setup.own
        ranged = own & (u["range"] > 0) & (u["men"] > 0) & ~u["r"] & (u["contact_s"] <= 0)
        if not bool(ranged.any()):
            return o
        att_in = (u["order_kind"] == O.ATTACK) & (u["order_target"] >= 0)
        t0 = torch.where(att_in, u["order_target"], u["aim_tgt"])
        tc = t0.clamp(min=0)
        seen = (u["men"] > 0) & ~u["gone"] & u["vis"].bool() & ~u["r"]
        d0 = torch.sqrt((u["x"].gather(1, tc) - u["x"]) ** 2 + (u["z"].gather(1, tc) - u["z"]) ** 2)
        valid = (t0 >= 0) & seen.gather(1, tc) & (d0 <= u["range"]) & ~self.bad_fast(st, t0)
        back = float(cfg()["teacher"]["army"].get("back_m") or 70.0)
        dx = u["x"][:, None, :] - u["x"][:, :, None]
        dz = u["z"][:, None, :] - u["z"][:, :, None]
        foe = (u["side"][:, :, None] != u["side"][:, None, :]) & (u["side"][:, None, :] > 0) & seen[:, None, :]             & (u["range"] <= 0)[:, None, :]
        near = (foe & (dx * dx + dz * dz <= back * back)).any(2)
        quiet = (o.kind == O.HOLD) | (o.kind == O.KEEP) | (o.kind == O.ATTACK)
        keep = ranged & valid & ~near & quiet & (att_in | (o.kind != O.ATTACK) | (o.target != t0))
        keep = keep & ~(((o.kind == O.HOLD) | (o.kind == O.KEEP)) & ~att_in)   # (holding and firing at will: as it is)
        same = ranged & att_in & (o.kind == O.ATTACK) & (o.target == u["order_target"])
        keep = keep | same
        kind = torch.where(keep, torch.full_like(o.kind, O.KEEP), o.kind)
        run = torch.where(ranged & (kind == O.ATTACK), torch.zeros_like(o.run), o.run)
        self.n_keep = getattr(self, "n_keep", 0) + int(keep.sum())
        return O.Orders(kind, o.x, o.z, o.target, run, o.ability, o.cast_target, o.face, o.width)

    def bad_fast(self, st, t):
        """[B, N] bool: t (-1: none -> False) is a fast unit (run >= fast_run_ms) that crosses or leaves the shooter -
        moving over fast_move_ms at more than fast_side_deg off the way to the shooter - or stands out of the shooter's
        fire arc (08.11, the probe losmove, plan.md 'Н-прямой-огонь' 3: a shooter ordered to attack cavalry or giant
        rats going sideways turns and walks after it, not shooting)."""
        u = st.u
        c = cfg()
        tc = t.clamp(min=0)
        fast = u["run"].gather(1, tc) >= float(c.get("fast_run_ms", 6.0))
        vx, vz = u["vx"].gather(1, tc), u["vz"].gather(1, tc)
        sp = torch.sqrt(vx * vx + vz * vz)
        wx, wz = u["x"] - u["x"].gather(1, tc), u["z"] - u["z"].gather(1, tc)            # from the target to me
        wn = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
        cosv = (vx * wx + vz * wz) / (sp.clamp(min=1e-6) * wn)
        side = (sp > float(c.get("fast_move_ms", 1.0))) & (cosv < math.cos(math.radians(float(c.get("fast_side_deg", 45.0)))))
        brg = torch.rad2deg(torch.atan2(-wx, -wz))
        off = (torch.remainder(brg - u["b"] + 180.0, 360.0) - 180.0).abs() > u["arc"]
        return (t >= 0) & fast & (side | off)

    def fast_rule(self, o, st):
        """No attack of my shooter on a bad fast target (bad_fast): such an order (and one in force that the next is
        KEEP) is a HOLD - the shooter fires at will at what is in its arc."""
        u = st.u
        own = self.setup.own & (u["range"] > 0) & (u["men"] > 0) & ~u["r"]
        new_bad = own & (o.kind == O.ATTACK) & self.bad_fast(st, o.target)
        old_bad = own & (o.kind == O.KEEP) & (u["order_kind"] == O.ATTACK) & self.bad_fast(st, u["order_target"])
        bad = new_bad | old_bad
        if not bool(bad.any()):
            return o
        self.n_fast = getattr(self, "n_fast", 0) + int(bad.sum())
        return O.Orders(torch.where(bad, torch.full_like(o.kind, O.HOLD), o.kind), torch.where(bad, u["x"], o.x),
                        torch.where(bad, u["z"], o.z), torch.where(bad, torch.full_like(o.target, -1), o.target),
                        o.run & ~bad, o.ability, o.cast_target, o.face, o.width)

    def line_closed(self, st, t):
        """[B, N] bool: an own unit stands across the line from each unit to its target t (-1: none -> False): its centre
        between 10 m past the shooter and 10 m short of the target, its front covering the line's middle."""
        from sim import geometry
        u = st.u
        front, _ = geometry.dims(u, self.spacing)
        tc = t.clamp(min=0)
        vx, vz = u["x"].gather(1, tc) - u["x"], u["z"].gather(1, tc) - u["z"]
        L = torch.sqrt(vx * vx + vz * vz).clamp(min=1e-6)
        ex, ez = vx / L, vz / L
        dx = u["x"][:, None, :] - u["x"][:, :, None]                       # [b, i, j] from shooter i to unit j
        dz = u["z"][:, None, :] - u["z"][:, :, None]
        along = dx * ex[:, :, None] + dz * ez[:, :, None]
        across = (dx * ez[:, :, None] - dz * ex[:, :, None]).abs()
        side = u["side"]
        mine = (side[:, :, None] == side[:, None, :]) & (u["men"] > 0)[:, None, :] & ~u["r"][:, None, :]
        eye = torch.eye(st.N, dtype=torch.bool, device=u["x"].device)[None]
        # (a friend whose front covers the line's middle: the simulator's line of fire - missile.friend_lines, 3 rays
        # from the shooter's front, clear when 2 are - is closed then; the band of both fronts closed it too often:
        # the snipers' fire fell to 0.5x on M1 / M3)
        band = (along > 10.0) & (along < L[:, :, None] - 10.0) & (across < front[:, None, :] / 2)
        return (band & mine & ~eye).any(2) & (t >= 0)

    def second(self, st, own=None):
        """The units' decision of this second -> intended orders; returns them (the latency: cadence)."""
        P = self.setup.P
        own_s = int(own) if own is not None else int(getattr(self, "own_side", 1))
        raw_u = V.raw(st, self.spacing, leash=self.leash.on, missile=P.sim["missile"], own=own_s)
        self.ubuf = torch.cat([self.ubuf[1:], raw_u[None]])
        u = st.u
        own = self.setup.own
        ar = {k: self.area[k] for k in ("x", "z", "b", "front", "depth")}
        inside = Dc.signed_dist(u["x"], u["z"], ar) >= 0
        self.arrived = self.arrived | (inside & own)
        B, N = st.B, st.N
        bi, ii = self.bi, self.ii
        live = ~st.done[bi] & UT.viewer_ok(st, bi, ii)
        bl, il = bi[live], ii[live]
        intended = O.hold(B, N, st.device)
        intended.kind[:] = O.KEEP
        mine = torch.zeros((B, N), dtype=torch.bool, device=st.device)
        mine[bl, il] = True
        script = hasattr(self.net, "intend")
        now = st.t.float().reshape(-1, 1)
        if script:
            # the unit's script reads the input's columns only (view.RAW, as the bridge gives them)
            intended = self.net.intend(raw_u, self.script_order(raw_u, ar, now), mine)
            self.n += int(bl.numel())
        elif bl.numel():
            idx = torch.full_like(bl, V.T)
            prio = self.prio if self.targets else None
            v = UT.views(self.ubuf, idx, bl, il, self.setup.card, self.area, UNIT_CFG, wlim=self.wlim, prio=prio)
            ord_u = Nt.order_of(raw_u[bl, il], {k: a[bl, il] for k, a in self.area.items() if k != "on"},
                                self.pace[bl, il], self.arrived[bl, il],
                                has_target=None if prio is None else v["prio"] >= 0)
            act = Nt.sample(self.net(v, ord_u, v["cell_m"]), greedy=self.greedy)
            intended = Dc.to_orders(act, v, raw_u, v["cell_m"], B, N, wlim=self.wlim)
            if self.still:
                intended = self.stand_still(intended, st, inside)
            if self.aim:
                intended = self.stay_rule(intended, st, inside)
                intended = self.aim_rule(intended, st, inside)
                intended = self.fast_rule(intended, st)
                intended = self.sticky_rule(intended, st, inside)
                intended = self.fast_rule(intended, st)
            self.n += int(bl.numel())
        new_mask = None
        if self.gate is not None:
            from net.common import reissue as _RI
            new_mask = _RI.differs(intended, self.gate.last, self.gate.move_m, self.gate.face_deg, self.gate.width_m)
        if script:
            self.note_sent(intended, mine, now, new_mask=new_mask)
        if self.gate is not None:
            intended = self.gate.apply(intended, mine, new_mask=new_mask)
        self.intended = intended
        return self.cad.delays(P.dt, B, st.device, getattr(self, "gen", None))

    def script_order(self, raw_u, ar, now):
        """The unit script's order {skill, area, target, pace, last, approach, age, walk_s, face0, move_s} at battle
        second now ([B, 1] or [B, N]) on the unit level's raw - the simulator's and the bridge's (bridge/companion/
        tactic_chain.py) one code. A new flank order (fresh, drill T0-2) gets here its walk guard (scripts.walk_limit) and
        the target's facing at its birth (scripts.birth)."""
        from net.unit import scripts as SC
        # Only write() can set fresh. No CUDA read or flank work between tactic ticks.
        if getattr(self, "_fresh_pending", True):
            fl = self.fresh & (self.approach > 0)
            if fl.is_cuda or bool(fl.any()):
                lim, d = SC.walk_limit(raw_u, self.prio, self.approach)
                self.walk_s = torch.where(fl, lim, self.walk_s)
                self.walk_d = torch.where(fl, d, self.walk_d)
                self.face0 = torch.where(fl, SC.birth(raw_u, self.prio), self.face0)
            self.fresh = torch.zeros_like(self.fresh)
            self._fresh_pending = False
        return {"skill": self.skill, "area": ar, "target": self.prio, "pace": self.pace,
                "last": self.intended,           # (its own order in force: the last one given)
                "arrived": self.arrived,         # (True once unit has reached its current frame; reset on frame move)
                "approach": self.approach, "chase": self.chase, "age": now - self.born, "walk_s": self.walk_s,
                "face0": self.face0, "move_s": now - self.move_t}

    def note_sent(self, intended, live, now, new_mask=None):
        """Before the gate: the second of each live unit's new MOVE to the game (scripts.sent_move) -> self.move_t."""
        from net.unit import scripts as SC
        new = SC.sent_move(intended, self.gate, new_mask=new_mask) & live
        self.move_t = torch.where(new, torch.zeros_like(self.move_t) + now, self.move_t)

    def orders(self, st, j, lands, script):
        now_in = lands <= j
        mine = O.Orders(*(torch.where(now_in[:, None], getattr(self.intended, f), getattr(self.in_force, f))
                          for f in O.FIELDS))
        O.press_on_landing(mine, self.intended, lands, j)      # (a press reaches physics once: its landing step)
        if not hasattr(self.net, "intend"):          # (the unit's script: its skills say where it goes - no leash)
            mine = self.leash.apply(st, mine, self.area, self.setup.own)
        return O.merge(script(st), mine, self.setup.own)

    def end_second(self):
        self.in_force = self.intended
