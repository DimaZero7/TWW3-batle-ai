"""Deterministic Full-Stack Branching & Cloning Engine (Step 2 infrastructure).

Captures BOTH `sim.state.State.clone()` AND complete Python/Tensor controller state:
  - `TS.Side` (`mine`, `hide`, `ranged`, `escort`, `escort_order`, `escort_face`, `_escort_state`,
    `groups0`, `shape0`, `applied`, `worst`, `g_rng`, `r_rng`, `contact`, `busy`, `post`)
  - `LW.Tacticians` (all `[B*G, ...]` tensors: frames, orders in force, tiles, `mt`, `cnt`, `lcnt`, clock)
  - `LW.Units` (`ubuf`, `area`, `arrived`, `skill`, `prio`, `pace`, `born`, `approach`, `fresh`,
    `walk_s`, `walk_d`, `face0`, `move_t`, `intended`, `in_force`, `leash`, `gate`, `wlim`)
  - `LN.Level` (`order`, `moved`, `lord_pt`, `lord_held`, `contact`, `geo`, `att`, `blocked`, `nav`,
    plus any dynamic `_o4_*` / `_o1_*` per-battle histories/timers)
  - Deterministic RNG:
      * Physics RNG in `sim/` hashes on `u[BATTLE_ID]` (`u["row"]`) -> preserved per branch (or shifted
        by `battle_id_offsets` for independent-seed noise pairs).
      * Order landing latency (`cadence.GAME`) hashes on `(u["row"][:, 0], decision_idx, salt=31337)`
        instead of `torch.rand(B)` -> permuting branches in a batch produces BIT-IDENTICAL results!
"""
from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

try:
    torch._inductor.config.max_fusion_size = 16
except Exception:
    pass

from net.common import cadence
from net.common import reissue
from net.matchup import duel as DU
from net.operative import groups as GR
from net.operative import lines as LN
from net.operative import lower as LW
from net.operative import nav as NAV
from net.operative import opside as OPS
from net.tactic import cfg as tcfg
from net.tactic import escort as ESC
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.tactic import side as TS
from net.unit import decode as Dc
from net.unit import scripts as SC
from sim import battle as sim_battle
from sim import morale as sim_morale
from sim import orders as O
from sim import scenario
from sim import scripts as opponents
from sim import state as S
from sim import terrain


def hashed_cadence_delays(
    cad: cadence.Cadence,
    dt: float,
    battle_ids: torch.Tensor,
    decision_idx: int,
) -> torch.Tensor:
    """[B] long: order landing step hashed strictly on (battle_id, decision_idx), independent of batch order."""
    B = battle_ids.shape[0]
    dev = battle_ids.device
    whole, frac = cad.delay(dt)
    if frac == 0.0:
        return torch.full((B,), whole, dtype=torch.long, device=dev)
    k = torch.full((B,), int(decision_idx), dtype=torch.long, device=dev)
    late = sim_morale.hash_uniform(B, 1, k, dev, salt=31337, ids=battle_ids[:, None].long())[:, 0] < frac
    return whole + late.long()


def _slice_orders(o: O.Orders, idx: torch.Tensor) -> O.Orders:
    return O.Orders(*(getattr(o, f)[idx].clone() for f in O.FIELDS))


def _slice_groups(g: GR.Groups, idx: torch.Tensor) -> GR.Groups:
    out = GR.Groups.__new__(GR.Groups)
    for k, v in g.__dict__.items():
        if torch.is_tensor(v):
            setattr(out, k, v[idx.to(v.device)].clone())
        else:
            setattr(out, k, copy.deepcopy(v))
    return out


def _slice_rg_tensor(t: torch.Tensor, B_src: int, G: int, idx: torch.Tensor) -> torch.Tensor:
    B_dst = idx.shape[0]
    rest = t.shape[1:]
    return t.view(B_src, G, *rest)[idx.to(t.device)].reshape(B_dst * G, *rest).clone()


def _deep_clone_value(v: Any) -> Any:
    """Deep-clone nested Python containers AND torch.Tensors (never sharing storage or nn.Modules)."""
    if isinstance(v, torch.nn.Module):
        return v
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, dict):
        return {kk: _deep_clone_value(vv) for kk, vv in v.items()}
    if isinstance(v, list):
        return [_deep_clone_value(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_deep_clone_value(x) for x in v)
    if isinstance(v, set):
        return {_deep_clone_value(x) for x in v}
    if hasattr(v, "clone") and callable(v.clone):
        return v.clone()
    return copy.deepcopy(v)


def _clone_player_state(player: Any, idx_list: Sequence[int], B_src: Optional[int] = None) -> Any:
    """Clone a tactic player preserving shared nn.Modules while deep-cloning tensor fields and remapping per-battle dicts."""
    if player is None:
        return None
    if isinstance(player, PN.NetPlayer):
        return PN.NetPlayer(player.net, greedy=player.greedy)
    # Shallow copy container + deep-clone tensors & remap per-battle dicts/lists/tensors
    p_new = copy.copy(player)
    for k, v in list(getattr(player, "__dict__", {}).items()):
        if isinstance(v, torch.nn.Module):
            continue
        if torch.is_tensor(v):
            if B_src is not None and v.dim() >= 1 and v.shape[0] == B_src:
                idx_t = torch.tensor(list(idx_list), dtype=torch.long, device=v.device)
                setattr(p_new, k, v[idx_t].clone())
            else:
                setattr(p_new, k, v.clone())
        elif isinstance(v, dict) and v and all(isinstance(kk, int) for kk in v.keys()):
            setattr(p_new, k, {nb: _deep_clone_value(v[ob]) for nb, ob in enumerate(idx_list) if ob in v})
        elif isinstance(v, list) and B_src is not None and len(v) == B_src:
            setattr(p_new, k, [_deep_clone_value(v[ob]) for ob in idx_list])
        elif isinstance(v, (list, dict, set, tuple)):
            setattr(p_new, k, _deep_clone_value(v))
    return p_new


def _slice_state(
    st: S.State,
    idx_list: Sequence[int],
    battle_id_offsets: Optional[Sequence[int]] = None,
) -> S.State:
    dev = st.device
    idx = torch.tensor(idx_list, dtype=torch.long, device=dev)
    # index_select already owns independent, contiguous storage (also for repeated CRN rows).
    u_new = {k: v.index_select(0, idx) for k, v in st.u.items()}
    if battle_id_offsets is not None:
        off = torch.tensor(battle_id_offsets, dtype=torch.int64, device=dev)[:, None]
        u_new[S.BATTLE_ID] = u_new[S.BATTLE_ID] + off
    out = S.State(
        u=u_new,
        t=st.t[idx].clone(),
        attacker=st.attacker[idx].clone(),
        done=st.done[idx].clone(),
        winner=st.winner[idx].clone(),
        lord_dead_s=st.lord_dead_s[idx].clone(),
        bounds=st.bounds,
        keys=[list(st.keys[i]) for i in idx_list],
        cfg=copy.deepcopy(st.cfg),
    )
    # States without a passport lookup classify at first step, like clone().
    if hasattr(st, "_active_slots"):
        sim_battle._classify_mechanics(out, st._active_slots)
    # Preserve dynamic velocity-reference caches attached by net/unit/view.py (st._vref*)!
    for attr, vref in list(vars(st).items()):
        if attr.startswith("_vref") and isinstance(vref, dict):
            setattr(out, attr, {k: v[idx].clone() if torch.is_tensor(v) else copy.deepcopy(v) for k, v in vref.items()})
    return out


class StackController:
    """Full-stack side-1 controller (Tactic + Escort + Shooters + Unit Script + Gate + Operative Level).

    Designed for fast GPU batched rollouts AND exact snapshot/branching with bit-for-bit determinism.
    """

    def __init__(
        self,
        st: S.State,
        card: torch.Tensor,
        P: Any,
        tac_player: Any,
        *,
        att: Optional[Sequence[int]] = None,
        map_names: Optional[Sequence[Optional[str]]] = None,
        ranged_group: bool = True,
        escort_group: bool = True,
        shooter_reeval: bool = True,
        shooter_calm: bool = True,
        contextual_open: bool = False,
        ctx_reeval_s: float = 10.0,
        lord_group: bool = False,
        lord_rescue_open: bool = False,
        pos_reposition_open: bool = False,
        lord_buttons: bool = True,
        visible: bool = True,
        cad: Optional[cadence.Cadence] = None,
        tactic_every: Optional[int] = None,
    ):
        B, N = st.B, st.N
        dev = st.device
        self.P = P
        self.device = dev
        self.bounds = P.map_half
        self.t_every = int(tactic_every or tcfg()["decide_s"])
        self.cad = cad if cad is not None else cadence.GAME
        self.map_names = list(map_names) if map_names is not None else [None] * B
        self.seer = TR.Seer(P)
        self.setup = DU._SideSetup(st, P, dev, 1, card)
        self.lord_group = bool(lord_group)
        self.lord_rescue_open = bool(lord_rescue_open)
        self.pos_reposition_open = bool(pos_reposition_open)

        u = st.u
        mine_all = (u["side"] == 1) & ~u["lord"] & (u["men"] > 0)
        hide = (u["side"] == 1) & u["lord"] & (u["men"] > 0)
        ranged = (mine_all & SG.is_missile_infantry(card)) if ranged_group else None
        rg = bool(ranged is not None and ranged.any())

        escort_mask, escort_order = None, None
        eg = False
        if rg and escort_group:
            en_side = (u["side"] == 2) & (u["men"] > 0)
            h0 = torch.zeros(B, device=dev)
            for b in range(B):
                r_sl = ranged[b].nonzero()[:, 0].tolist()
                if r_sl:
                    h0[b] = u["b"][b, r_sl[0]]
            escort_mask, escort_order = ESC.select_escort_mask(
                mine_all, ranged, en_side, card, x=u["x"], z=u["z"], heading=h0
            )
            eg = bool(escort_mask.any())

        lg = bool(lord_group and hide.any())
        self.wrap = TS.Side(
            tac_player,
            hygiene=True,
            device=dev,
            group=lg,
            ranged_group=rg,
            escort_group=eg,
            shooter_reeval=shooter_reeval,
            shooter_calm=shooter_calm,
            contextual_open=contextual_open,
            ctx_reeval_s=ctx_reeval_s,
            lord_rescue_open=lord_rescue_open,
            pos_reposition_open=pos_reposition_open,
        ).start(
            u["x"], u["z"], u["b"], mine_all, hide,
            ranged=ranged if rg else None,
            escort=escort_mask if eg else None,
            escort_order=escort_order if eg else None,
        )
        self.tac = self.wrap.tac
        self.hide = hide
        self.has_lord = hide.any(1)
        self.lexe = None
        self.l_int = None
        self.l_force = None
        self.l_ab = None
        if lg:
            from net.unit import lord as LD
            li = hide.float().argmax(1)
            keys = [st.keys[b][int(li[b])] if bool(self.has_lord[b]) else None for b in range(B)]
            some = next((k for k in keys if k is not None), None)
            if some is not None:
                keys = [some if k is None else k for k in keys]
                rank = torch.arange(N, dtype=torch.float64, device=dev)[None, :].expand(B, N)
                self.lexe = LD.T2(li, keys, rank, dev, buttons=lord_buttons, mode="group")
                self.l_int = O.hold(B, N, dev)
                self.l_int.kind[:] = O.KEEP
                self.l_force = self.l_int.clone()
                self.l_ab = torch.full((B,), -1, dtype=torch.long, device=dev)
        self._blast_shooters = None
        self._blast_seer = None
        if rg and ranged is not None and bool(ranged.any()):
            br = SG.blast_allies_radius(card)
            if bool((ranged & (br > 0.0)).any()):
                self._blast_shooters = ranged
                self._blast_seer = TR.Seer(P)

        self.units = LW.Units(
            self.setup,
            SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=shooter_calm),
            unit_greedy=False,
            targets=False,
            still=True,
            aim=True,
            gate=True,
        )
        # Keep units.cad zero-latency so units.second() never touches global torch.rand;
        # StackController computes hashed permutation-invariant lands via self.cad!
        self.units.cad = cadence.Cadence(self.cad.decide_s, 0.0)

        att_list = list(att) if att is not None else [int(st.attacker[b].item() == 1) for b in range(B)]
        blocked = [OPS.blocked_of(m) if m and m != "flat" else None for m in self.map_names]
        navs = [NAV.load_nav_map(m) if m and m != "flat" else None for m in self.map_names]
        self.level = LN.Level(B, att_list, blocked=blocked, visible=visible, nav=navs)
        self.tac._pos_nav = self.level.nav

        self.sec = 0
        self.decision_idx = 0
        self.lands: Optional[torch.Tensor] = None
        self.lord_new: List[Any] = [None] * B
        self.moved_t = torch.zeros(B, dtype=torch.bool, device=dev)
        self.axes_b: Dict[int, Any] = {}
        self.extra_state: List[Dict[str, Any]] = [{} for _ in range(B)]
        self.o1_trackers: Optional[List[Any]] = None
        self._ticked_sec: int = -1
        self._ticked_raw: Optional[torch.Tensor] = None

    def tick_tactic(self, st: S.State, raw: torch.Tensor) -> None:
        if self.wrap.applied:
            for b in range(self.level.B):
                self.level.sync_lm_verb(self.wrap, raw, self.setup.card, b, sec=float(self.sec))
        if self.lexe is not None:
            from net.unit import lord as LD
            from net.unit import view as V
            P = self.setup.P
            ru = V.raw(st, self.units.spacing, leash=self.units.leash.on, missile=P.sim["missile"], own=self.units.own_side)
            r_, tg_, on_, cd_ = LD.lord_inputs_sim(st, P, ru)
            px, pz, h, ok = self.lexe.peek_post(
                r_, tg_, on_, cd_, st.t.float(), ~st.done & self.has_lord,
                cmd=self.wrap.lord_cmd(), members=self.wrap.mine,
            )
            self.wrap.posts(px, pz, h, ok)
        self.wrap.tick(raw, self.setup.card, self.bounds, now=float(self.sec), sim=st)
        self.units.write(self.tac)
        if getattr(self.wrap, "escort_group", False) and getattr(self.wrap, "escort", None) is not None:
            ESC.apply_escort_facing(self.wrap, self.units)

    def _lord_second(self, st: S.State) -> None:
        from net.unit import lord as LD
        raw_u, tgt, a_on, a_cd = LD.lord_inputs_sim(st, self.setup.P, self.units.ubuf[-1])
        self.wrap.second(raw_u, self.setup.card)
        cmd = self.wrap.lord_cmd()
        live = ~st.done & self.has_lord
        d = self.lexe.decide(
            raw_u, tgt, a_on, a_cd, self.units.intended.kind, st.t.float(), live,
            cmd=cmd, members=self.wrap.mine,
        )
        for code in (LD.DROP_GONE, LD.DROP_STEP):
            self.wrap.lord_drop(self.lexe.drop == code, LD.DROP_NAMES[code])
        self.wrap.busy = self.lexe.busy.clone()
        self.wrap.posts(self.lexe.lpx, self.lexe.lpz, self.lexe.h, self.lexe.has_lpost & self.lexe.has_h)
        lm, f = self.hide, self.l_force
        new = lm & (d["kind"] != O.KEEP)[:, None]
        col = lambda v: v[:, None].expand_as(lm)
        self.l_int = O.Orders(
            kind=torch.where(new, col(d["kind"]), f.kind),
            x=torch.where(new, col(d["x"]).to(f.x.dtype), f.x),
            z=torch.where(new, col(d["z"]).to(f.z.dtype), f.z),
            target=torch.where(new, col(d["target"]), f.target),
            run=torch.where(new, col(d["run"]), f.run),
            face=torch.where(new, col(d["face"]).to(f.face.dtype), f.face),
        )
        self.l_ab = d["press"]

    def second(self, st: S.State) -> None:
        self.units.second(st)
        self.lands = hashed_cadence_delays(self.cad, self.P.dt, st.u[S.BATTLE_ID][:, 0], self.decision_idx)
        self.decision_idx += 1
        if self.lexe is not None:
            self._lord_second(st)

    def orders(self, st: S.State, j: int) -> O.Orders:
        o = self.units.orders(st, j, self.lands, lambda _s: O.hold(st.B, st.N, st.device))
        if self.lexe is not None:
            land = (self.lands <= j)[:, None]
            mine = O.Orders(*(torch.where(land, getattr(self.l_int, k), getattr(self.l_force, k)) for k in O.FIELDS))
            mine.ability = torch.where(
                (self.lands == j)[:, None] & self.hide,
                self.l_ab[:, None].expand_as(self.hide),
                torch.full_like(mine.ability, -1),
            )
            o = O.merge(o, mine, self.hide)
        elif not bool(self.moved_t.any()):
            o = O.merge(o, O.hold(st.B, st.N, st.device), self.hide)
        else:
            hide_m = self.hide & self.moved_t[:, None]
            o = O.merge(o, O.hold(st.B, st.N, st.device), self.hide & ~self.moved_t[:, None])
            o.kind = torch.where(hide_m, torch.full_like(o.kind, O.KEEP), o.kind)
            if j == 0 and any(p is not None for p in self.lord_new):
                m = torch.zeros_like(self.hide)
                hold = torch.zeros_like(self.hide)
                x, z, f = o.x.clone(), o.z.clone(), o.face.clone()
                for b, q in enumerate(self.lord_new):
                    if q is None:
                        continue
                    m[b] = self.hide[b]
                    self.lord_new[b] = None
                    if q[0] == "hold":
                        hold[b] = self.hide[b]
                        continue
                    p = q[1:]
                    x[b] = torch.where(self.hide[b], torch.full_like(x[b], p[0]), x[b])
                    z[b] = torch.where(self.hide[b], torch.full_like(z[b], p[1]), z[b])
                    f[b] = torch.where(self.hide[b], torch.full_like(f[b], p[2]), f[b])
                o.kind = torch.where(m & ~hold, torch.full_like(o.kind, O.MOVE),
                                     torch.where(m & hold, torch.full_like(o.kind, O.HOLD), o.kind))
                o.target = torch.where(m, torch.full_like(o.target, -1), o.target)
                o.run = torch.where(m, torch.ones_like(o.run), o.run)
                o.x, o.z, o.face = x, z, f
        if getattr(self, "_blast_shooters", None) is not None:
            raw = self._blast_seer.raw(st)
            own_all = self.wrap.mine | self._blast_shooters | self.hide
            if getattr(self.wrap, "escort", None) is not None:
                own_all = own_all | self.wrap.escort
            o = SG.apply_blast_stop(o, raw, self.setup.card, self._blast_shooters, own_all, tac=self.tac)
        return o

    def end_second(self) -> None:
        self.units.end_second()
        if self.lexe is not None:
            self.l_force = self.l_int.clone()
        self.sec += 1


class BranchSnapshot:
    """Immutable full-state snapshot of `(State, StackController)` supporting arbitrary gather/clone/permute."""

    def __init__(self, st: S.State, ctrl: StackController):
        self.B = st.B
        self.st = _slice_state(st, list(range(st.B)))
        self.ctrl = self._gather_controller(ctrl, self.st, list(range(st.B)))

    @classmethod
    def capture(cls, st: S.State, ctrl: StackController) -> "BranchSnapshot":
        return cls(st, ctrl)

    def clone(self) -> Tuple[S.State, StackController]:
        return self.gather(list(range(self.B)))

    def gather(
        self,
        indices: Sequence[int],
        battle_id_offsets: Optional[Sequence[int]] = None,
    ) -> Tuple[S.State, StackController]:
        """Instantiate an independent `(State, StackController)` of size `len(indices)` in ANY order."""
        idx_list = [int(i) for i in indices]
        st_new = _slice_state(self.st, idx_list, battle_id_offsets=battle_id_offsets)
        ctrl_new = self._gather_controller(self.ctrl, st_new, idx_list)
        return st_new, ctrl_new

    @staticmethod
    def _gather_controller(src: StackController, st_new: S.State, idx_list: Sequence[int]) -> StackController:
        B_src = src.setup.st.B
        B_dst = len(idx_list)
        dev = st_new.device
        idx = torch.tensor(idx_list, dtype=torch.long, device=dev)

        dst = StackController.__new__(StackController)
        dst.P = src.P
        dst.device = dev
        dst.bounds = src.bounds
        dst.t_every = src.t_every
        dst.cad = src.cad
        dst.map_names = [src.map_names[i] for i in idx_list]
        dst.seer = TR.Seer(src.P)
        dst.seer.prev = None if src.seer.prev is None else src.seer.prev[idx].clone()
        dst.setup = DU._SideSetup(st_new, src.P, dev, 1, src.setup.card[idx].clone())
        dst.lord_group = bool(getattr(src, "lord_group", False))
        dst.lord_rescue_open = bool(getattr(src, "lord_rescue_open", False))
        dst.pos_reposition_open = bool(getattr(src, "pos_reposition_open", False))

        # --- TS.Side ---
        w_src = src.wrap
        w = TS.Side.__new__(TS.Side)
        w.player = _clone_player_state(w_src.player, idx_list, B_src=B_src)
        w.hygiene = w_src.hygiene
        w.device = dev
        w.group = w_src.group
        w.ranged_group = w_src.ranged_group
        w.escort_group = w_src.escort_group
        w.shooter_reeval = w_src.shooter_reeval
        w.shooter_calm = getattr(w_src, "shooter_calm", False)
        w.contextual_open = getattr(w_src, "contextual_open", False)
        w.ctx_reeval_s = float(getattr(w_src, "ctx_reeval_s", 10.0))
        w.lord_rescue_open = bool(getattr(w_src, "lord_rescue_open", False))
        w.pos_reposition_open = bool(getattr(w_src, "pos_reposition_open", False))
        src_los = getattr(w_src, "_sh_los_blk", None)
        if src_los is not None and hasattr(src_los, "items"):
            w._sh_los_blk = {
                (nb, si): tuple(val)
                for nb, ob in enumerate(idx_list)
                for (kb, si), val in src_los.items()
                if kb == ob
            }
        else:
            w._sh_los_blk = {}
        w.enemy_lord = w_src.enemy_lord
        w.post_leash_m = w_src.post_leash_m
        w.gplayer = _clone_player_state(w_src.gplayer, idx_list, B_src=B_src)
        w.rplayer = _clone_player_state(w_src.rplayer, idx_list, B_src=B_src)
        w.g_rng = None if w_src.g_rng is None else tuple(t.clone() if torch.is_tensor(t) else t for t in w_src.g_rng)
        w.r_rng = None if w_src.r_rng is None else tuple(t.clone() if torch.is_tensor(t) else t for t in w_src.r_rng)

        w.mine = w_src.mine[idx].clone()
        w.hide = w_src.hide[idx].clone()
        w.ranged = None if w_src.ranged is None else w_src.ranged[idx].clone()
        w.escort = None if w_src.escort is None else w_src.escort[idx].clone()
        w.escort_order = (
            None if w_src.escort_order is None else {
                nb: list(w_src.escort_order[ob]) for nb, ob in enumerate(idx_list) if ob in w_src.escort_order
            }
        )
        w.escort_face = None if w_src.escort_face is None else w_src.escort_face[idx].clone()
        w._escort_state = (
            None if w_src._escort_state is None else {
                nb: copy.deepcopy(w_src._escort_state[ob])
                for nb, ob in enumerate(idx_list) if ob in w_src._escort_state
            }
        )
        w.groups0 = _slice_groups(w_src.groups0, idx)
        G = w_src.tac.G
        r0, c0 = w_src.shape0
        w.shape0 = (_slice_rg_tensor(r0, B_src, G, idx), _slice_rg_tensor(c0, B_src, G, idx))
        w.applied = w_src.applied
        w.worst = [w_src.worst[i] for i in idx_list]
        if hasattr(w_src, "contact"):
            w.contact = w_src.contact[idx].clone()
        if hasattr(w_src, "busy"):
            w.busy = w_src.busy[idx].clone()
        if hasattr(w_src, "post"):
            w.post = None if w_src.post is None else tuple(t[idx].clone() for t in w_src.post)

        # --- LW.Tacticians ---
        t_src = w_src.tac
        t = LW.Tacticians.__new__(LW.Tacticians)
        t.B, t.N, t.G, t.R = B_dst, t_src.N, G, B_dst * G
        t.dev = dev
        t.net, t.greedy = t_src.net, t_src.greedy
        t.player, t.hygiene = w.player, t_src.hygiene
        t.clock = t_src.clock
        t.fell = t_src.fell
        t.ticks = t_src.ticks
        t.by_battle = t_src.by_battle
        t.view = None
        t.view_lord = None
        t.view_ranged = None
        t.bi = torch.arange(B_dst, device=dev).repeat_interleave(G)
        t.gi = torch.arange(G, device=dev).repeat(B_dst)
        for name in (
            "skill", "tgt", "side", "approach", "born", "pace", "mt", "active", "mine", "dead_pending", "target",
            "seed", "cx", "cz", "heading", "line", "rows", "cols", "tmask", "order",
            "fr_on", "out", "last", "tile", "anchor", "lord_ok", "ranged_row", "lm_breakout",
            "chase", "chase_cd_until", "hunt_lock", "hunt_tgt",
            "reposition_on", "reposition_x", "reposition_z", "reposition_until", "reposition_cd_until",
            "in_transit", "did_reposition", "last_t4_action",
        ):
            setattr(t, name, _slice_rg_tensor(getattr(t_src, name), B_src, G, idx))
        t.fr = {k: _slice_rg_tensor(v, B_src, G, idx) for k, v in t_src.fr.items()}
        t.cnt = {k: _slice_rg_tensor(v, B_src, G, idx) for k, v in t_src.cnt.items()}
        t.lcnt = {k: v[idx].clone() for k, v in t_src.lcnt.items()}
        t.hist_t = getattr(t_src, "hist_t", None)
        t.hist_hp = t_src.hist_hp[idx].clone()
        t.hist_mp = t_src.hist_mp[idx].clone()
        t.hist_ok = t_src.hist_ok[idx].clone()
        t._cur_hist_t = getattr(t_src, "_cur_hist_t", None)
        t._cur_dhp = t_src._cur_dhp[idx].clone()
        t._cur_dmp = t_src._cur_dmp[idx].clone()
        t._ctx_prev_tgt = None
        t._ctx_prev_age = None
        t._ctx_open = False
        t._lord_rescue_open = bool(getattr(t_src, "_lord_rescue_open", False))
        t._own_lord_raw = None
        t._pos_reposition_open = bool(getattr(t_src, "_pos_reposition_open", False))
        t._pos_full_raw = None
        src_pnav = getattr(t_src, "_pos_nav", None)
        t._pos_nav = None if src_pnav is None else [src_pnav[i] if i < len(src_pnav) else None for i in idx_list]
        w.tac = t
        dst.wrap = w
        dst.tac = t
        dst.hide = src.hide[idx].clone()
        dst.has_lord = getattr(src, "has_lord", src.hide.any(1))[idx].clone()
        if getattr(src, "lexe", None) is not None:
            lx_src = src.lexe
            lx = lx_src.__class__.__new__(lx_src.__class__)
            for k, v in lx_src.__dict__.items():
                if k == "B":
                    setattr(lx, k, B_dst)
                elif k == "dev":
                    setattr(lx, k, dev)
                elif k == "ai":
                    setattr(lx, k, v.clone())
                elif torch.is_tensor(v):
                    if v.dim() >= 1 and v.shape[0] == B_src:
                        setattr(lx, k, v[idx.to(v.device)].clone())
                    else:
                        setattr(lx, k, v.clone())
                else:
                    setattr(lx, k, copy.deepcopy(v))
            dst.lexe = lx
            dst.l_int = _slice_orders(src.l_int, idx)
            dst.l_force = _slice_orders(src.l_force, idx)
            dst.l_ab = src.l_ab[idx].clone()
        else:
            dst.lexe = None
            dst.l_int = None
            dst.l_force = None
            dst.l_ab = None
        src_bs = getattr(src, "_blast_shooters", None)
        if src_bs is not None:
            dst._blast_shooters = src_bs[idx].clone()
            dst._blast_seer = TR.Seer(src.P)
            bs_prev = getattr(getattr(src, "_blast_seer", None), "prev", None)
            dst._blast_seer.prev = None if bs_prev is None else bs_prev[idx].clone()
        else:
            dst._blast_shooters = None
            dst._blast_seer = None

        # --- LW.Units ---
        u_src = src.units
        u = LW.Units.__new__(LW.Units)
        u.setup = dst.setup
        u.own_side = u_src.own_side
        u.net = u_src.net
        u.greedy = u_src.greedy
        u.targets = u_src.targets
        u.still = u_src.still
        u.aim = u_src.aim
        u.spacing = u_src.spacing
        u.cad = u_src.cad
        u.n = u_src.n
        u._fresh_pending = getattr(u_src, "_fresh_pending", True)
        u.wlim = tuple(v[idx].clone() for v in u_src.wlim)
        u.ubuf = u_src.ubuf[:, idx].clone()
        u.in_force = _slice_orders(u_src.in_force, idx)
        u.intended = _slice_orders(u_src.intended, idx)
        u.area = {k: v[idx].clone() for k, v in u_src.area.items()}
        for name in (
            "prio", "arrived", "pace", "skill", "approach", "chase", "born",
            "walk_s", "walk_d", "face0", "move_t", "fresh",
        ):
            setattr(u, name, getattr(u_src, name)[idx].clone())
        u.leash = Dc.Leash(B_dst, st_new.N, dev)
        u.leash.on = u_src.leash.on[idx].clone()
        if u_src.gate is not None:
            g = reissue.Gate.__new__(reissue.Gate)
            g.move_m, g.face_deg, g.width_m = u_src.gate.move_m, u_src.gate.face_deg, u_src.gate.width_m
            g.last = _slice_orders(u_src.gate.last, idx)
            g.prev = _slice_orders(u_src.gate.prev, idx)
            g.sent = u_src.gate.sent[idx].clone()
            g.raw = u_src.gate.raw[idx].clone()
            g.live_s = u_src.gate.live_s[idx].clone()
            u.gate = g
        else:
            u.gate = None
        u.bi, u.ii = dst.setup.own.nonzero(as_tuple=True)
        dst.units = u

        # --- LN.Level ---
        l_src = src.level
        lv = LN.Level.__new__(LN.Level)
        lv.B = B_dst
        lv.visible = l_src.visible
        lv.c = copy.deepcopy(l_src.c)
        lv.att = [l_src.att[i] for i in idx_list]
        # Read-only terrain grids: share reference safely to avoid duplicating multi-MB arrays per branch
        lv.blocked = [l_src.blocked[i] for i in idx_list]
        lv.nav = [l_src.nav[i] for i in idx_list]
        lv.order = [copy.deepcopy(l_src.order[i]) for i in idx_list]
        lv.moved = [bool(l_src.moved[i]) for i in idx_list]
        lv.lord_pt = [copy.deepcopy(l_src.lord_pt[i]) for i in idx_list]
        lv.lord_held = [bool(l_src.lord_held[i]) for i in idx_list]
        lv.contact = [bool(l_src.contact[i]) for i in idx_list]

        geo_s = l_src.geo
        geo = OPS.OpScript("D", B=B_dst)
        geo.c = copy.deepcopy(geo_s.c)
        geo.next_t = geo_s.next_t
        geo.phase = [geo_s.phase[i] for i in idx_list]
        geo.goal = [None if geo_s.goal[i] is None else geo_s.goal[i].clone() for i in idx_list]
        geo.ref = [geo_s.ref[i] for i in idx_list]
        geo.E = [copy.deepcopy(geo_s.E[i]) for i in idx_list]
        geo.resel = [bool(geo_s.resel[i]) for i in idx_list]
        geo.came = [bool(geo_s.came[i]) for i in idx_list]
        geo.marched = [bool(geo_s.marched[i]) for i in idx_list]
        geo.lord_pt = [copy.deepcopy(geo_s.lord_pt[i]) for i in idx_list]
        geo.flags = [copy.deepcopy(geo_s.flags[i]) for i in idx_list]
        geo._last_g2_follow_t = [
            geo_s._last_g2_follow_t[i] if i < len(getattr(geo_s, "_last_g2_follow_t", ())) else None
            for i in idx_list
        ]
        geo._g2_start_h = [
            geo_s._g2_start_h[i] if i < len(getattr(geo_s, "_g2_start_h", ())) else None
            for i in idx_list
        ]
        geo.notes = []
        lv.geo = geo

        # Copy any dynamic per-battle attributes attached to Level (e.g. _o4_* or _o1_*)
        for attr_k, attr_v in l_src.__dict__.items():
            if attr_k in lv.__dict__:
                continue
            if isinstance(attr_v, list) and len(attr_v) == B_src:
                setattr(lv, attr_k, [_deep_clone_value(attr_v[i]) for i in idx_list])
            elif isinstance(attr_v, dict) and attr_v and all(isinstance(kk, int) for kk in attr_v.keys()):
                setattr(lv, attr_k, {nb: _deep_clone_value(attr_v[ob]) for nb, ob in enumerate(idx_list) if ob in attr_v})
            elif torch.is_tensor(attr_v):
                if attr_v.dim() >= 1 and attr_v.shape[0] == B_src:
                    setattr(lv, attr_k, attr_v[idx.to(attr_v.device)].clone())
                else:
                    setattr(lv, attr_k, attr_v.clone())
            else:
                setattr(lv, attr_k, _deep_clone_value(attr_v))
        dst.level = lv

        dst.sec = src.sec
        dst.decision_idx = src.decision_idx
        dst.lands = None if src.lands is None else src.lands[idx].clone()
        dst.lord_new = [copy.deepcopy(src.lord_new[i]) for i in idx_list]
        dst.moved_t = src.moved_t[idx].clone()
        dst.axes_b = {nb: copy.deepcopy(src.axes_b[ob]) for nb, ob in enumerate(idx_list) if ob in src.axes_b}
        dst.extra_state = [_deep_clone_value(src.extra_state[i]) for i in idx_list]
        src_trks = getattr(src, "o1_trackers", None)
        dst.o1_trackers = None if src_trks is None else [_deep_clone_value(src_trks[i]) for i in idx_list]
        dst._ticked_sec = int(getattr(src, "_ticked_sec", -1))
        src_tr = getattr(src, "_ticked_raw", None)
        dst._ticked_raw = None if src_tr is None else src_tr[idx.to(src_tr.device)].clone()
        return dst


def trade_score(
    st: S.State,
    st0: Optional[S.State] = None,
    *,
    root_score: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Opus Step 2 branch/battle score per battle [B]:
    `s = Δtrade_gold + 0.5 * Δstanding_strength` (normalized by each side's starting gold).
    If `st0` (or precomputed `root_score`) is provided, returns `s(st) - s(st0)` (incremental change from fork)."""
    u = st.u
    cost = u["cost"].float()
    side = u["side"]
    alive = (u["men"] > 0) & ~u["gone"]
    hp_alive = u["hp"].clamp(0.0, 1.0) * alive.float()
    hp_stand = hp_alive * (~u["r"]).float()

    g1 = (cost * (side == 1).float()).sum(1).clamp(min=1e-6)
    g2 = (cost * (side == 2).float()).sum(1).clamp(min=1e-6)

    own_lost = (cost * (1.0 - hp_alive) * (side == 1).float()).sum(1) / g1
    en_lost = (cost * (1.0 - hp_alive) * (side == 2).float()).sum(1) / g2
    own_str = (cost * hp_stand * (side == 1).float()).sum(1) / g1
    en_str = (cost * hp_stand * (side == 2).float()).sum(1) / g2
    s = (en_lost - own_lost) + 0.5 * (own_str - en_str)
    if root_score is not None:
        return s - root_score
    if st0 is not None:
        return s - trade_score(st0)
    return s


def side_standing_strength(st: S.State) -> Tuple[torch.Tensor, torch.Tensor]:
    """(own_str [B], en_str [B]) in raw unit gold of alive, non-routing units."""
    u = st.u
    cost = u["cost"].float()
    alive_stand = ((u["men"] > 0) & ~u["gone"] & ~u["r"]).float() * u["hp"].clamp(0.0, 1.0)
    s1 = (cost * alive_stand * (u["side"] == 1).float()).sum(1)
    s2 = (cost * alive_stand * (u["side"] == 2).float()).sum(1)
    return s1, s2


@torch.no_grad()
def step_second(
    st: S.State,
    ctrl: StackController,
    enemy_fn: Callable[[S.State], O.Orders],
    sim_step: Callable[..., Any],
    *,
    op_cb: Optional[Callable[[S.State, StackController, torch.Tensor, int], None]] = None,
    early_stop_ratio: float = 0.0,
    early_stop_min_s: int = 60,
) -> None:
    """Advance `(st, ctrl)` by exactly 1 battle-second (2 physics steps of 0.5 s)."""
    P = ctrl.P
    steps = round(1.0 / P.dt)
    sec = ctrl.sec
    if getattr(ctrl, "_ticked_sec", -1) == sec and getattr(ctrl, "_ticked_raw", None) is not None:
        raw = ctrl._ticked_raw
    else:
        raw = ctrl.seer.raw(st)
        if sec % ctrl.t_every == 0:
            ctrl.tick_tactic(st, raw)
        elif getattr(ctrl.wrap, "escort_group", False) and getattr(ctrl.wrap, "escort", None) is not None and ctrl.wrap.applied:
            # 1s fast-threat reaction for G3 escort (100% parity with bridge/companion/tactic_chain.py!)
            ESC.tick_escort(ctrl.wrap, raw, ctrl.setup.card, now=float(sec))
            ctrl.units.write(ctrl.tac)
            ESC.apply_escort_facing(ctrl.wrap, ctrl.units)
        ctrl._ticked_sec = sec
        ctrl._ticked_raw = raw
    if op_cb is not None:
        op_cb(st, ctrl, raw, sec)
    ctrl._ticked_raw = None
    ctrl.second(st)

    side = st.u["side"]
    for j in range(steps):
        o1 = ctrl.orders(st, j)
        o2 = enemy_fn(st)
        orders = O.merge(o1, o2, side == 2)
        sim_step(st, orders, P)
        u = st.u
        out = u["r"] | (u["men"] <= 0) | u["gone"] | (side <= 0)
        gone1 = (out | (side != 1)).all(1)
        gone2 = (out | (side != 2)).all(1)
        done_now = gone1 | gone2
        if early_stop_ratio > 0.0 and sec >= early_stop_min_s:
            s1, s2 = side_standing_strength(st)
            done_now = done_now | (s1 > early_stop_ratio * s2.clamp(min=1e-6)) | (s2 > early_stop_ratio * s1.clamp(min=1e-6))
        st.done = st.done | done_now
    ctrl.end_second()


@torch.no_grad()
def rollout_seconds(
    st: S.State,
    ctrl: StackController,
    enemy_fn: Callable[[S.State], O.Orders],
    n_seconds: int,
    *,
    compile: Any = None,
    op_cb: Optional[Callable[[S.State, StackController, torch.Tensor, int], None]] = None,
    watch_cb: Optional[Callable[[int, S.State, StackController], None]] = None,
    early_stop_ratio: float = 0.0,
) -> int:
    """Run up to `n_seconds` of battle time, stopping early once `st.done.all()`. Returns seconds stepped."""
    sim_step = sim_battle.stepper(st.device, compile=compile)
    ran = 0
    for _ in range(int(n_seconds)):
        if bool(st.done.all()):
            break
        step_second(st, ctrl, enemy_fn, sim_step, op_cb=op_cb, early_stop_ratio=early_stop_ratio)
        ran += 1
        if watch_cb is not None:
            watch_cb(ctrl.sec, st, ctrl)
    return ran


def controller_signature(st: S.State, ctrl: StackController, b: int) -> Dict[str, Any]:
    """Extract deterministic tick signature (HP, positions, intended/gate orders, tactic orders, level order)."""
    u = st.u
    return {
        "sec": ctrl.sec,
        "hp": u["hp"][b].detach().cpu().clone(),
        "x": u["x"][b].detach().cpu().clone(),
        "z": u["z"][b].detach().cpu().clone(),
        "intended_kind": ctrl.units.intended.kind[b].detach().cpu().clone(),
        "intended_target": ctrl.units.intended.target[b].detach().cpu().clone(),
        "intended_x": ctrl.units.intended.x[b].detach().cpu().clone(),
        "intended_z": ctrl.units.intended.z[b].detach().cpu().clone(),
        "gate_kind": ctrl.units.gate.last.kind[b].detach().cpu().clone(),
        "tac_skill": ctrl.tac.orders_of()["skill"][b].detach().cpu().clone(),
        "tac_tgt": ctrl.tac.orders_of()["tgt"][b].detach().cpu().clone(),
        "level_order": copy.deepcopy(ctrl.level.order[b]),
    }


def _resolve_enemy_script(name: str) -> Callable[[S.State], O.Orders]:
    from net.common.sparring import EXTRA_SCRIPTS
    if name in EXTRA_SCRIPTS:
        return EXTRA_SCRIPTS[name]
    return getattr(opponents, name)


class _LazySliceDict:
    """Read-only lazy view over `st.u`: uses zero-copy slice view when contiguous or `index_select` otherwise.
    Writes via `__setitem__` go strictly to the local cache and never mutate the underlying `st.u`."""
    __slots__ = ("_src", "_idx", "_sl", "_cache")

    def __init__(self, src: Dict[str, Any], idx: torch.Tensor, sl: Optional[slice] = None):
        self._src = src
        self._idx = idx
        self._sl = sl
        self._cache: Dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        cache = self._cache
        if key in cache:
            return cache[key]
        val = self._src[key]
        if self._sl is not None:
            v = val[self._sl]
        elif torch.is_tensor(val):
            v = val.index_select(0, self._idx)
        else:
            v = val[self._idx]
        cache[key] = v
        return v

    def __setitem__(self, key: str, val: Any) -> None:
        self._cache[key] = val

    def __contains__(self, key: object) -> bool:
        return key in self._cache or key in self._src

    def get(self, key: str, default: Any = None) -> Any:
        cache = self._cache
        if key in cache:
            return cache[key]
        if key in self._src:
            val = self._src[key]
            if self._sl is not None:
                v = val[self._sl]
            elif torch.is_tensor(val):
                v = val.index_select(0, self._idx)
            else:
                v = val[self._idx]
            cache[key] = v
            return v
        return default

    def __iter__(self):
        if not self._cache:
            return iter(self._src)
        src = self._src
        keys = list(src.keys())
        for k in self._cache:
            if k not in src:
                keys.append(k)
        return iter(keys)

    def keys(self):
        return list(self)

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]

    def __len__(self) -> int:
        if not self._cache:
            return len(self._src)
        src = self._src
        return len(src) + sum(1 for k in self._cache if k not in src)

    def copy(self) -> Dict[str, Any]:
        return {k: self[k] for k in self}


def _supports_sides(fn: Callable[..., Any]) -> bool:
    if getattr(fn, "_supports_sides", False):
        return True
    try:
        return "sides" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _slice_state_readonly(
    st: S.State,
    idx: torch.Tensor,
    idx_list: Sequence[int],
    *,
    sl: Optional[slice] = None,
) -> S.State:
    """Lightweight read-only slice of `st` for pure-functional enemy scripts (lazy `u` view, no `.clone()`, no `deepcopy(cfg)`)."""
    if sl is not None:
        t = st.t[sl]
        attacker = st.attacker[sl]
        done = st.done[sl]
        winner = st.winner[sl]
        lord_dead_s = st.lord_dead_s[sl]
        keys = st.keys[sl]
    else:
        t = st.t.index_select(0, idx)
        attacker = st.attacker.index_select(0, idx)
        done = st.done.index_select(0, idx)
        winner = st.winner.index_select(0, idx)
        lord_dead_s = st.lord_dead_s.index_select(0, idx)
        keys = [st.keys[i] for i in idx_list]
    return S.State(
        u=_LazySliceDict(st.u, idx, sl),
        t=t,
        attacker=attacker,
        done=done,
        winner=winner,
        lord_dead_s=lord_dead_s,
        bounds=st.bounds,
        keys=keys,
        cfg=st.cfg,
    )


def _pad_state_rows(st: S.State, b_pad: int) -> S.State:
    """Pad `st` along dim 0 to `b_pad` by repeating row 0 (strictly per-battle pure-functional scripts only)."""
    B = int(st.B)
    if b_pad <= B:
        return st
    pad_n = b_pad - B
    idx = torch.cat([torch.arange(B, dtype=torch.long, device=st.device),
                     torch.zeros(pad_n, dtype=torch.long, device=st.device)])
    idx_l = list(range(B)) + [0] * pad_n
    return _slice_state_readonly(st, idx, idx_l, sl=None)


_ENEMY_BUCKETS = (16, 24, 32, 48, 96)
_AI_FAMILY = frozenset(("ai_train", "ai_defend_hold", "flank_hunter"))


def _enemy_bucket(b: int) -> int:
    for bk in _ENEMY_BUCKETS:
        if b <= bk:
            return bk
    return b


def make_enemy_fn(names: Sequence[str], *, sides: Tuple[int, ...] = (2,)) -> Callable[[S.State], O.Orders]:
    """Mixed per-battle enemy script callable (supports sim.scripts + net.common.sparring.EXTRA_SCRIPTS).
    Fuses `ai_train`, `ai_defend_hold`, and `flank_hunter` into a SINGLE `ai_like` pass (+ masked `flank_hunter_overlay`),
    caches per-device index/parameter tensors, and uses fixed batch buckets on CUDA (0 recompile_limit)."""
    names_t = tuple(names)
    unique = list(dict.fromkeys(names_t))
    if len(unique) == 1:
        fn = _resolve_enemy_script(unique[0])
        if _supports_sides(fn):
            def single(st: S.State) -> O.Orders:
                return fn(st, sides=sides)
            return single
        return fn

    groups = []
    for nm in unique:
        idx_l = [i for i, x in enumerate(names_t) if x == nm]
        sl = slice(idx_l[0], idx_l[-1] + 1) if idx_l == list(range(idx_l[0], idx_l[-1] + 1)) else None
        fn = _resolve_enemy_script(nm)
        groups.append((nm, fn, _supports_sides(fn), idx_l, sl))
    field_names = tuple(O.FIELDS)
    dev_cache: Dict[Any, Tuple[Tuple[Any, ...], ...]] = {}

    ai_present = [nm for nm in unique if nm in _AI_FAMILY]
    use_ai_fuse = len(ai_present) >= 2
    has_fh = "flank_hunter" in unique
    has_hu = "human_train" in unique
    other_names = [nm for nm in unique if not (use_ai_fuse and nm in _AI_FAMILY) and not (use_ai_fuse and nm == "human_train")]
    fuse_cache: Dict[Any, Any] = {}
    other_groups = [g for g in groups if g[0] in other_names]

    def _get_fuse_pack(dev: torch.device, B: int, b_pad: int):
        from net.common.sparring import AI_DEFEND_HOLD
        at = opponents.AI_TRAIN
        dh = AI_DEFEND_HOLD
        key = (dev, b_pad, at, dh)
        pack = fuse_cache.get(key)
        if pack is not None:
            return pack
        pad_n = b_pad - B
        with torch.inference_mode(False):
            cm_l = [dh.counter_m if nm == "ai_defend_hold" else at.counter_m for nm in names_t] + [at.counter_m] * pad_n
            jm_l = [dh.join_m if nm == "ai_defend_hold" else at.join_m for nm in names_t] + [at.join_m] * pad_n
            aac_l = [dh.advance_after_contact if nm == "ai_defend_hold" else at.advance_after_contact for nm in names_t] + [at.advance_after_contact] * pad_n
            ai_l = [nm in _AI_FAMILY for nm in names_t] + [False] * pad_n
            fh_l = [nm == "flank_hunter" for nm in names_t] + [False] * pad_n
            hu_l = [nm == "human_train" for nm in names_t] + [False] * pad_n
            cm_t = torch.tensor(cm_l, dtype=torch.float32, device=dev)[:, None]
            jm_t = torch.tensor(jm_l, dtype=torch.float32, device=dev)[:, None]
            aac_t = torch.tensor(aac_l, dtype=torch.bool, device=dev)[:, None]
            ai_m = torch.tensor(ai_l, dtype=torch.bool, device=dev)
            fh_m = torch.tensor(fh_l, dtype=torch.bool, device=dev)
            hu_m = torch.tensor(hu_l, dtype=torch.bool, device=dev)
            pad_idx = None
            pad_idx_l = None
            if pad_n > 0:
                pad_idx = torch.cat([torch.arange(B, dtype=torch.long, device=dev),
                                     torch.zeros(pad_n, dtype=torch.long, device=dev)])
                pad_idx_l = list(range(B)) + [0] * pad_n
            og = tuple(
                (fn, has_sides, idx_l, sl, torch.tensor(idx_l, dtype=torch.long, device=dev))
                for _nm, fn, has_sides, idx_l, sl in other_groups
            )
            fh_grp = next((g for g in groups if g[0] == "flank_hunter"), None)
            fh_t = None
            if fh_grp is not None:
                fh_t = (fh_grp[3], fh_grp[4], torch.tensor(fh_grp[3], dtype=torch.long, device=dev))
            hu_grp = next((g for g in groups if g[0] == "human_train"), None)
            hu_t = None
            if hu_grp is not None:
                hu_t = (hu_grp[1], hu_grp[2], hu_grp[3], hu_grp[4],
                        torch.tensor(hu_grp[3], dtype=torch.long, device=dev))
        pack = (cm_t, jm_t, aac_t, ai_m, fh_m, hu_m, pad_idx, pad_idx_l, og, fh_t, hu_t)
        fuse_cache[key] = pack
        return pack

    def _slice_orders(o: O.Orders, B: int) -> O.Orders:
        if o.kind.shape[0] == B:
            return o
        return O.Orders(*(getattr(o, f)[:B] for f in field_names))

    def mixed(st: S.State) -> O.Orders:
        B = int(st.B)
        if B != len(names_t):
            raise ValueError(f"make_enemy_fn batch size mismatch: st.B={st.B} != len(names)={len(names_t)}")

        dev = st.device
        # Fast fused path when >= 2 of {ai_train, ai_defend_hold, flank_hunter} share the batch and BATTLE_ID exists
        # (so row hashes are invariant to batch position).
        if use_ai_fuse and S.BATTLE_ID in st.u:
            from net.common.sparring import flank_hunter_overlay
            is_cuda = (dev.type == "cuda")
            b_pad = _enemy_bucket(B) if is_cuda else B
            cm_t, jm_t, aac_t, ai_m, fh_m, hu_m, pad_idx, pad_idx_l, og, fh_t, hu_t = _get_fuse_pack(dev, B, b_pad)
            st_run = _slice_state_readonly(st, pad_idx, pad_idx_l, sl=None) if pad_idx is not None else st
            ai_out = opponents.ai_like(
                st_run, opponents.AI_TRAIN, sides=sides,
                counter_m=cm_t, join_m=jm_t, advance_after_contact=aac_t,
            )
            if has_fh:
                if is_cuda:
                    ai_out = flank_hunter_overlay(st_run, ai_out, sides=sides, mask=fh_m)
                else:
                    fh_idx_l, fh_sl, fh_idx_t = fh_t
                    fh_st = _slice_state_readonly(st, fh_idx_t, fh_idx_l, sl=fh_sl)
                    if fh_sl is not None:
                        fh_base = O.Orders(*(getattr(ai_out, f)[fh_sl] for f in field_names))
                        fh_o = flank_hunter_overlay(fh_st, fh_base, sides=sides)
                        for fld in field_names:
                            getattr(ai_out, fld)[fh_sl].copy_(getattr(fh_o, fld))
                    else:
                        fh_base = O.Orders(*(getattr(ai_out, f).index_select(0, fh_idx_t) for f in field_names))
                        fh_o = flank_hunter_overlay(fh_st, fh_base, sides=sides)
                        for fld in field_names:
                            getattr(ai_out, fld).index_copy_(0, fh_idx_t, getattr(fh_o, fld))
            out = _slice_orders(ai_out, B)

            if has_hu:
                if is_cuda:
                    # On CUDA run full bucketed batch + torch.where (0 index_select, 0 index_copy_, 0 recompile_limit)
                    hu_out = _slice_orders(opponents.human_train(st_run, sides=sides), B)
                    out = O.merge(out, hu_out, hu_m[:B, None])
                else:
                    fn, has_sides, idx_l, sl, idx_t = hu_t
                    sub_st = _slice_state_readonly(st, idx_t, idx_l, sl=sl)
                    sub_o = fn(sub_st, sides=sides) if has_sides else fn(sub_st)
                    if sl is not None:
                        for fld in field_names:
                            src = getattr(sub_o, fld)
                            if src is not None:
                                getattr(out, fld)[sl].copy_(src)
                    else:
                        for fld in field_names:
                            src = getattr(sub_o, fld)
                            if src is not None:
                                getattr(out, fld).index_copy_(0, idx_t, src)

            if og:
                for fn, has_sides, idx_l, sl, idx_t in og:
                    sub_st = _slice_state_readonly(st, idx_t, idx_l, sl=sl)
                    sub_o = fn(sub_st, sides=sides) if has_sides else fn(sub_st)
                    if sl is not None:
                        for fld in field_names:
                            src = getattr(sub_o, fld)
                            if src is not None:
                                getattr(out, fld)[sl].copy_(src)
                    else:
                        for fld in field_names:
                            src = getattr(sub_o, fld)
                            if src is not None:
                                getattr(out, fld).index_copy_(0, idx_t, src)
            return out

        compiled_groups = dev_cache.get(dev)
        if compiled_groups is None:
            with torch.inference_mode(False):
                compiled_groups = tuple(
                    (fn, has_sides, idx_l, sl, torch.tensor(idx_l, dtype=torch.long, device=dev))
                    for _nm, fn, has_sides, idx_l, sl in groups
                )
            dev_cache[dev] = compiled_groups

        out = O.hold(B, st.N, dev)
        for fn, has_sides, idx_l, sl, idx_t in compiled_groups:
            sub_st = _slice_state_readonly(st, idx_t, idx_l, sl=sl)
            sub_o = fn(sub_st, sides=sides) if has_sides else fn(sub_st)
            if sl is not None:
                for fld in field_names:
                    src = getattr(sub_o, fld)
                    if src is not None:
                        getattr(out, fld)[sl].copy_(src)
            else:
                for fld in field_names:
                    src = getattr(sub_o, fld)
                    if src is not None:
                        getattr(out, fld).index_copy_(0, idx_t, src)
        return out

    return mixed


def build_showcase_batch(
    B: int,
    per_side: int = 20,
    map_name: str = "ksl_plains_01",
    P: Any = None,
    device: str = "cpu",
    attacker: int = 1,
    battle_id_base: int = 1000,
) -> Tuple[S.State, torch.Tensor, List[str]]:
    """Build a batch of `B` clean 20v20 or 12v12 battles on a captured or flat map using real deployment zones."""
    from sim.params import load as load_params
    P = P or load_params()
    arena = json.loads(Path("tmp/showcase_20v20_arena.json").read_text(encoding="utf-8"))
    if map_name and map_name != "flat":
        meta = json.loads((Path("sim/maps") / map_name / "meta.json").read_text(encoding="utf-8"))
        zs = meta.get("game_deployment_zones")
        if zs:
            oz = {"x": float(zs[0]["x"]), "z": float(zs[0]["z"]), "b": float(zs[0]["bearing_deg"])}
            ez = {"x": float(zs[1]["x"]), "z": float(zs[1]["z"]), "b": float(zs[1]["bearing_deg"])}
        else:
            oz = {"x": -184.0, "z": 0.0, "b": 90.0}
            ez = {"x": 184.0, "z": 0.0, "b": 270.0}
    else:
        oz = {"x": -184.0, "z": 0.0, "b": 90.0}
        ez = {"x": 184.0, "z": 0.0, "b": 270.0}

    def _side_units(side_key: str, zbox: Dict[str, float]) -> List[Dict[str, Any]]:
        raw_u = arena["sides"][side_key]["units"]
        # Keep lord + proportional mix up to per_side
        if per_side < len(raw_u):
            lord = [u for u in raw_u if u.get("general")]
            rest = [u for u in raw_u if not u.get("general")]
            # Balanced subsample across melee & ranged
            step = len(rest) / max(per_side - len(lord), 1)
            picked = lord + [rest[int(i * step)] for i in range(per_side - len(lord))]
        else:
            picked = list(raw_u[:per_side])
        rad = math.radians(zbox["b"])
        ca, sa = math.cos(rad), math.sin(rad)
        out = []
        for idx_u, u in enumerate(picked):
            # Compact non-overlapping 2-row placement inside deployment zone
            if u.get("general"):
                lat, fwd = 0.0, -55.0
            else:
                k = idx_u - 1
                row = k // max(min(6, per_side // 2), 1)
                col = k % max(min(6, per_side // 2), 1)
                cols_r = max(min(6, per_side // 2), 1)
                lat = (col - (cols_r - 1) / 2.0) * 42.0
                fwd = 20.0 - row * 38.0
            x = zbox["x"] + lat * ca + fwd * sa
            z = zbox["z"] - lat * sa + fwd * ca
            out.append({
                "key": u["key"],
                "x": x,
                "z": z,
                "b": zbox["b"],
                "width": float(u["width"]),
                "general": bool(u.get("general", False)),
            })
        return out

    u1 = _side_units("own", oz)
    u2 = _side_units("enemy", ez)
    fac1 = arena["sides"]["own"]["faction"]
    fac2 = arena["sides"]["enemy"]["faction"]
    armies = [
        {
            "attacker": int(attacker),
            "sides": {
                1: {"faction": fac1, "units": copy.deepcopy(u1), "ai": False, "skirmish": False},
                2: {"faction": fac2, "units": copy.deepcopy(u2), "ai": True, "skirmish": True},
            },
        }
        for _ in range(B)
    ]
    st = scenario.build(armies, P, device=device, per_side=per_side)
    st.u[S.BATTLE_ID] = (torch.arange(B, device=device, dtype=torch.int64) + int(battle_id_base))[:, None].expand(B, st.N).clone()
    maps = [map_name] * B
    if map_name and map_name != "flat":
        terrain.set_map(st, DU.map_id(map_name))
    from net.unit import ckpt as UT
    card = UT.cards(st, device).float()
    return st, card, maps
