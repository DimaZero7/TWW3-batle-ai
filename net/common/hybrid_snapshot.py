"""Bit-Exact Hybrid Stack Snapshot & Counterfactual Branching Engine (`HybridRollout`).

Supports BOTH Tactic-level (5s) and Operative-level (15s) counterfactual branching on top of the
exact modern Hybrid v7 stack (`OperativeNet` + `HybridTacticEngine` + `LW.Units` + `reissue.Gate` +
`TR.Seer` + `FR.Axes` + `GR.Groups` + `sim.state.State`).

Key invariants:
  - `gather(idx_list, battle_id_offsets=None)` selects independent tensor rows, including shooter LOS
    history, and remaps the navigation references `tac._pos_nav[bi]`.
  - With `battle_id_offsets=None`, cloning battle `b` into branch `0..K-1` preserves `st.u[S.BATTLE_ID]`
    (Common Random Numbers / CRN): physics RNG and enemy script RNG (`ai_train` / `human_train` / `nearest`)
    stay BIT-IDENTICAL across branches until an action diverges!
  - Verified by `verify_clone_parity()` (`max_diff == 0.0` between unbranched rollout and cloned branch 0).
"""
from __future__ import annotations

import contextlib
import copy
import weakref
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from net.common import branch_rollout as BR
from net.common import intent as INT
from net.common import reissue
from net.common import remaining_value as RV
from net.common import vision_v2 as V2
from net.operative import cfg as ocfg
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import net as ONN
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import orders as OR
from net.tactic import parcel as PC
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.unit import decode as Dc
from net.unit import scripts as SC
from net.unit import view as V
from sim import battle as sim_battle
from sim import orders as O
from sim import state as S


def _slice_axes(axes: FR.Axes, idx: torch.Tensor) -> FR.Axes:
    return FR.Axes(
        axes.cx[idx].clone(),
        axes.cz[idx].clone(),
        axes.heading[idx].clone(),
        {k: v[idx].clone() for k, v in axes.field.items()},
    )


def _slice_tacticians(t_src: LW.Tacticians, idx: torch.Tensor, idx_list: Sequence[int], player: Any) -> LW.Tacticians:
    B_src, G = int(t_src.B), int(t_src.G)
    B_dst = len(idx_list)
    dev = t_src.dev
    t = LW.Tacticians.__new__(LW.Tacticians)
    t.B, t.N, t.G, t.R = B_dst, int(t_src.N), G, B_dst * G
    t.dev = dev
    t.net, t.greedy = t_src.net, t_src.greedy
    t.player, t.hygiene = player, t_src.hygiene
    t.clock = float(t_src.clock)
    t.fell = float(t_src.fell)
    t.ticks = int(t_src.ticks)
    t.by_battle = bool(t_src.by_battle)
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
        setattr(t, name, BR._slice_rg_tensor(getattr(t_src, name), B_src, G, idx))

    t.fr = {k: BR._slice_rg_tensor(v, B_src, G, idx) for k, v in t_src.fr.items()}
    t.cnt = {k: BR._slice_rg_tensor(v, B_src, G, idx) for k, v in t_src.cnt.items()}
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
    t._lord_rescue_open = False
    t._own_lord_raw = None
    t._pos_reposition_open = False
    t._pos_full_raw = None
    src_pnav = getattr(t_src, "_pos_nav", None)
    t._pos_nav = None if src_pnav is None else [src_pnav[i] if i < len(src_pnav) else None for i in idx_list]
    return t


def _slice_orders_full(o: O.Orders, idx: torch.Tensor) -> O.Orders:
    return O.Orders(*(O._field(o, f)[idx].clone() for f in O.FIELDS))


def _clone_unit_script(u_net: Any) -> Any:
    if isinstance(u_net, SC.Unit):
        return SC.Unit(
            turn=u_net.turn, taken=u_net.taken,
            idle_face_infantry=bool(getattr(u_net, "idle_face_infantry", True)),
            no_shooter_stack=bool(getattr(u_net, "no_shooter_stack", True)),
            shooter_calm=bool(getattr(u_net, "shooter_calm", True)),
            wave1_retreat_safe=bool(getattr(u_net, "wave1_retreat_safe", False)),
        )
    return u_net


def _slice_units(u_src: LW.Units, st_new: S.State, card_new: torch.Tensor, P: Any, idx: torch.Tensor, own_side: int) -> LW.Units:
    dev = st_new.device
    B_dst, N = st_new.B, st_new.N
    own_mask = st_new.u["side"] == int(own_side)
    setup_new = SimpleNamespace(
        st=st_new, P=P, device=dev, own=own_mask, own_side=int(own_side),
        shooter=(st_new.u["range"] > 0) & own_mask, card=card_new,
    )
    u = LW.Units.__new__(LW.Units)
    u.setup = setup_new
    u.own_side = int(own_side)
    u.net = _clone_unit_script(u_src.net)
    u.greedy = u_src.greedy
    u.targets = u_src.targets
    u.still = u_src.still
    u.aim = u_src.aim
    u.spacing = u_src.spacing
    u.cad = u_src.cad
    u.n = int(u_src.n)
    u._fresh_pending = getattr(u_src, "_fresh_pending", True)
    u.wlim = tuple(v[idx].clone() for v in u_src.wlim)
    u.ubuf = u_src.ubuf[:, idx].clone()
    u.in_force = _slice_orders_full(u_src.in_force, idx)
    u.intended = _slice_orders_full(u_src.intended, idx)
    u.area = {k: v[idx].clone() for k, v in u_src.area.items()}
    for name in (
        "prio", "arrived", "pace", "skill", "approach", "chase", "born",
        "walk_s", "walk_d", "face0", "move_t", "fresh",
    ):
        setattr(u, name, getattr(u_src, name)[idx].clone())
    u.leash = Dc.Leash(B_dst, N, dev)
    u.leash.on = u_src.leash.on[idx].clone()
    if u_src.gate is not None:
        g = reissue.Gate.__new__(reissue.Gate)
        g.move_m, g.face_deg, g.width_m = u_src.gate.move_m, u_src.gate.face_deg, u_src.gate.width_m
        g.last = _slice_orders_full(u_src.gate.last, idx)
        g.prev = _slice_orders_full(u_src.gate.prev, idx)
        g.sent = u_src.gate.sent[idx].clone()
        g.raw = u_src.gate.raw[idx].clone()
        g.live_s = u_src.gate.live_s[idx].clone()
        u.gate = g
    else:
        u.gate = None
    u.bi, u.ii = own_mask.nonzero(as_tuple=True)
    return u


def _slice_engine(
    e_src: HR.HybridTacticEngine,
    idx: torch.Tensor,
    idx_list: Sequence[int],
    tac_net: Any,
    is_op_v2: bool,
    player_factory: Optional[Callable[[Any], Any]] = None,
    greedy: bool = True,
) -> HR.HybridTacticEngine:
    dst = HR.HybridTacticEngine.__new__(HR.HybridTacticEngine)
    dst.B = len(idx_list)
    dst.stage3_intent = e_src.stage3_intent
    dst.N = int(e_src.N)
    dst.G = int(e_src.G)
    dst.device = e_src.device
    dst.own_side_val = int(e_src.own_side_val)
    dst.tac_net = tac_net
    dst._is_tactic_v4 = getattr(tac_net, "kind", "") == "tactic_v4"
    dst.is_v2 = is_op_v2 or dst._is_tactic_v4
    dst.rel_backbone = getattr(e_src, "rel_backbone", None)
    dst.tactic_rel_backbone = getattr(e_src, "tactic_rel_backbone", None)
    dst.card75 = None if getattr(e_src, "card75", None) is None else e_src.card75.index_select(0, idx)
    dst.veg_m = None if getattr(e_src, "veg_m", None) is None else e_src.veg_m.index_select(0, idx)
    dst.reload_s = None if getattr(e_src, "reload_s", None) is None else e_src.reload_s.index_select(0, idx)
    dst.invalidate_backbone()
    dst.player = player_factory(tac_net) if player_factory is not None else PN.NetPlayer(tac_net, greedy=greedy)
    dst.tac = _slice_tacticians(e_src.tac, idx, idx_list, dst.player)
    dst._op_intent_static = None
    if dst.stage3_intent and hasattr(e_src, "intents"):
        dst.intents = [dict(e_src.intents[i]) for i in idx_list]
        dst.uid_slots = [dict(e_src.uid_slots[i]) for i in idx_list]
        dst._encode_intents()
    dst.lr_open = bool(e_src.lr_open)
    dst.pos_open = bool(e_src.pos_open)
    dst.ctx_open = bool(e_src.ctx_open)
    dst.screen_open = bool(getattr(e_src, "screen_open", False))
    dst.widen_shooter_lord_targets = bool(getattr(e_src, "widen_shooter_lord_targets", True))

    dst.unit_height = None if e_src.unit_height is None else e_src.unit_height.index_select(0, idx)
    # Card flags summarize a whole batch. A subset can lose its last direct or blast shooter.
    dst._card_ref, dst._card_ver = None, -1
    dst._has_sh_card = dst._has_blast_card = dst._has_direct_sh_card = dst._has_single_card = False
    dst._has_min_range_cached = None
    dst._min_rng_ref, dst._min_rng_ver = None, -1
    dst._blast_r_card = None
    dst.audit_errors = 0
    dst.contract_errors = 0
    dst.keep_drift_episodes = 0
    dst.audit_issues = []

    # No truthiness check or items() on LosBlkState: both synchronize the GPU.
    src = e_src._sh_los_blk
    if isinstance(src, dict):
        src = SG.LosBlkState.from_dict(src, e_src.B, e_src.N, e_src.device)
    if src is None:
        dst._sh_los_blk = SG.LosBlkState(dst.B, dst.N, dst.device)
    else:
        blk = SG.LosBlkState.__new__(SG.LosBlkState)
        blk.B, blk.N = dst.B, dst.N
        blk.tgt = src.tgt.index_select(0, idx)
        blk.t0 = src.t0.index_select(0, idx)
        dst._sh_los_blk = blk
    return dst


class CampaignTracker(RV.CampaignTracker):
    """Stage 3 opt-in. The rollout owns the stall clock, including on CRN forks."""

    def __init__(self, rollout, *, disable_stall_termination: bool = False, **kwargs):
        super().__init__(rollout, **kwargs)
        B = int(rollout.B)
        dev = rollout.device
        self.trade = torch.zeros(B, dtype=torch.float32, device=dev)
        self.stall = torch.zeros(B, dtype=torch.bool, device=dev)
        self.timeout = torch.zeros(B, dtype=torch.bool, device=dev)
        self.term_sec = torch.full((B,), -1, dtype=torch.long, device=dev)
        if disable_stall_termination:
            rollout.disable_stall_termination = True

    def update(self, rollout, *, timeout_on_horizon: bool = False) -> None:
        prev_frozen = self.frozen
        super().update(rollout, timeout_on_horizon=timeout_on_horizon)
        just_now = self.frozen & (~prev_frozen)
        st = rollout.st
        if hasattr(rollout, "cached_done_and_trade"):
            fin_end, _, _, cur_trade = rollout.cached_done_and_trade()
        else:
            fin_end, _, _ = OP_T._battle_done_and_winner(st)
            cur_trade = rollout.trade_score() if hasattr(rollout, "trade_score") else BR.trade_score(st, rollout.st_root)
        done_end = fin_end | rollout.stalled
        at_limit = st.done | timeout_on_horizon
        is_st_e = rollout.stalled & ~fin_end
        is_to_e = at_limit & ~rollout.term_paid & ~done_end
        final_trade = torch.where(rollout.term_paid, rollout.term_trade, cur_trade)
        final_stall = torch.where(rollout.term_paid, rollout.term_stall, is_st_e)
        self.trade = torch.where(just_now, final_trade, self.trade)
        self.stall = torch.where(just_now, final_stall, self.stall)
        self.timeout = torch.where(just_now, is_to_e, self.timeout)
        r_term_sec = getattr(rollout, "term_sec", None)
        cur_sec = torch.full_like(self.term_sec, int(getattr(rollout, "sec", 0)))
        final_sec = (
            torch.where(rollout.term_paid & (r_term_sec >= 0), r_term_sec, cur_sec)
            if r_term_sec is not None else cur_sec
        )
        self.term_sec = torch.where(just_now, final_sec, self.term_sec)

    def gather(self, idx_list):
        # The base gather constructs a base instance explicitly.
        dst = type(self).__new__(type(self))
        vars(dst).update(vars(super().gather(idx_list)))
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=self.r0.device)
        for key in ("trade", "stall", "timeout", "term_sec"):
            if hasattr(self, key):
                setattr(dst, key, getattr(self, key)[idx].clone())
        return dst


def compact_live(roll, tracker):
    """Return (rollout, tracker, original rows) for a greedy continuation.

    Call after tracker.update(). Keep the full tracker and scatter_live() at
    the end. For successive compactions compose row indices and scatter the
    current results before dropping more rows. Empty indices signal completion.
    """
    live = (~tracker.frozen).nonzero(as_tuple=True)[0]
    if live.numel() == 0:
        return roll, tracker, live
    # Poisson draws use the shared generator, independent of BATTLE_ID.
    if live.numel() * 2 > roll.B or (roll.P.sim.get("noise") or {}).get("blows"):
        return roll, tracker, torch.arange(roll.B, device=live.device)
    if not (roll.greedy_op and roll.greedy_tac):
        raise ValueError("Compaction requires greedy policies to preserve sampling order")
    rows = live.tolist()
    return roll.gather(rows), tracker.gather(rows), live


def scatter_live(full, part, indices):
    """Restore terminal results in original battle order without touching dropped rows."""
    if full is not part and indices.numel():
        for key in ("frozen", "outcome", "u_term", "trade", "stall", "timeout", "term_sec"):
            if hasattr(full, key) and hasattr(part, key):
                getattr(full, key).index_copy_(0, indices, getattr(part, key))
    return full


def _to_fp32(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.float() if obj.dtype == torch.bfloat16 else obj
    if isinstance(obj, dict):
        return {k: _to_fp32(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_fp32(v) for v in obj)
    if isinstance(obj, list):
        return [_to_fp32(v) for v in obj]
    return obj


@contextlib.contextmanager
def bf16_modules(enabled: bool, device: Any, *modules: Any):
    """Wrap ONLY the given neural module `.forward()` calls in CUDA BF16 autocast; cast outputs back to FP32.

    Physics (`sim.battle.step()`), `lower.py`, geometry, and losses remain strictly FP32.
    """
    if not enabled or torch.device(device).type != "cuda":
        yield
        return
    seen = set()
    saved = []
    try:
        for mod in modules:
            if mod is None or id(mod) in seen:
                continue
            seen.add(id(mod))
            orig = mod.forward
            had_attr = "forward" in mod.__dict__

            def _make_wrapped(fn):
                def _wrapped(*args, **kwargs):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = fn(*args, **kwargs)
                    return _to_fp32(out)
                return _wrapped

            mod.forward = _make_wrapped(orig)
            saved.append((mod, orig, had_attr))
        yield
    finally:
        for mod, orig, had_attr in saved:
            if had_attr:
                mod.forward = orig
            else:
                mod.__dict__.pop("forward", None)


class HybridRollout:
    """Mutable full-stack hybrid battle state that steps 1s at a time and clones/gathers bit-identically."""

    def __init__(
        self,
        batch_spec: Dict[str, Any],
        op_net: Any,
        tac_net: Any,
        P: Any,
        device: str | torch.device,
        *,
        greedy_op: bool = True,
        greedy_tac: bool = True,
        player_factory: Optional[Callable[[Any], Any]] = None,
        check_parcels: bool = False,
        stage3_intent: bool = False,
        disable_stall_termination: bool = False,
        stall_s: int = 105,
        stall_min_dmg: float = 0.0,
        widen_shooter_lord_targets: Optional[bool] = None,
        rel_backbone: Optional[Any] = None,
        rel_mix: float = 0.0,
        wave1_retreat_safe: Optional[bool] = None,
        tactic_rel_backbone: Optional[Any] = None,
        disable_assault_fill: Optional[bool] = None,
        bf16_nets: bool = False,
        poll_every: int = 1,
    ):
        self.disable_stall_termination = bool(disable_stall_termination)
        self.stall_s = int(stall_s)
        self.stall_min_dmg = float(stall_min_dmg)
        self.bf16_nets = bool(bf16_nets)
        self.poll_every = max(1, int(poll_every))
        self.P = P
        self.device = device
        self.op_net = op_net
        self.tac_net = tac_net
        self._is_op_v2 = getattr(op_net, "kind", "") == "operative_v2"
        self._is_tac_v4 = getattr(tac_net, "kind", "") == "tactic_v4"
        tac_daf = getattr(tac_net, "disable_assault_fill", None)
        self.disable_assault_fill = (
            (self._is_tac_v4 if tac_daf is None else bool(tac_daf))
            if disable_assault_fill is None
            else bool(disable_assault_fill)
        )
        self.rel_backbone = rel_backbone
        self.tactic_rel_backbone = tactic_rel_backbone
        self.rel_mix = float(rel_mix)
        widen_eff = not (self._is_op_v2 or self._is_tac_v4)
        if widen_shooter_lord_targets is not None:
            widen_eff = bool(widen_shooter_lord_targets)
        self.greedy_op = bool(greedy_op)
        self.greedy_tac = bool(greedy_tac)
        self.player_factory = player_factory
        self.check_parcels = bool(check_parcels)
        self.parcels = self.parcel_errors = self.audit_errors = 0
        self.contract_errors = self.keep_drift_episodes = 0
        self.audit_issues: List[Dict[str, Any]] = []

        self.st: S.State = batch_spec["st"]
        sim_battle.prepare(self.st, P)
        self.plans: Optional[List[Any]] = batch_spec.get("plans")
        self.uid_to_slot = None
        if stage3_intent:
            from net.strategist.realizer import Deployment, apply_deployments
            if self.plans is None or len(self.plans) != self.st.B:
                raise ValueError("Stage 3 requires a plan per battle")
            mappings = batch_spec.get("uid_to_slot")
            if isinstance(mappings, dict) and self.st.B == 1:
                mappings = [mappings]
            if mappings is not None and len(mappings) != self.st.B:
                raise ValueError("Expected one uid_to_slot mapping per battle")
            if mappings is not None:
                self.uid_to_slot = [dict(slots) for slots in mappings]
            apply_deployments(self.st, [
                (b, plan, None if self.uid_to_slot is None else self.uid_to_slot[b])
                for b, plan in enumerate(self.plans) if isinstance(plan, Deployment)
            ])
        self.st_root: S.State = BR._slice_state(self.st, list(range(self.st.B)))
        self._root_trade_cache: torch.Tensor = BR.trade_score(self.st_root)
        self.card: torch.Tensor = batch_spec["card"]
        self.destroy: torch.Tensor = batch_spec["destroy"].clone()
        self.mission_destroy: torch.Tensor = self.destroy.clone()
        self.en_scripts: List[str] = list(batch_spec["enemy_scripts"])
        self.nav_list: List[Any] = list(batch_spec["nav_list"])

        self.B, self.N = int(self.st.B), int(self.st.N)
        c = ocfg()
        self.G = int(c["groups"])
        self.K = OEN.rows_of(self.N)
        self.op_every = int(c["decide_s"])
        self.tac_every = int(c.get("tactic_decide_s", 5))
        self.steps = round(1.0 / P.dt)

        self.side_t = torch.ones(self.B, dtype=torch.long, device=device)
        self.cmd_t = HR.command_vec(self.destroy, device)
        self.seer = TR.Seer(P)
        self.own_mask = self.st.u["side"] == 1
        self.en_mask = self.st.u["side"] == 2

        pext = V2.passport_75_from_state(self.st, device=device) if hasattr(self.st, "keys") else None
        self.card75 = pext["card75"] if pext is not None else V2.resolve_card75(self.card)
        self.unit_h = pext["unit_h"] if pext is not None else self.st.u.get("height")
        self.veg_m = pext["veg_m"] if pext is not None else torch.zeros((self.B, self.N), dtype=torch.float32, device=device)
        self.reload_s = pext["reload_s"] if pext is not None else torch.zeros((self.B, self.N), dtype=torch.float32, device=device)
        self.has_miss = self.card75[..., 28] > 0.5
        self.history = V2.HistoryRing1s(self.B, self.N, device=device)
        self._history_sec = -1
        self.last_done_eff = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.skip_op_once: bool = False

        self.engine = HR.HybridTacticEngine(
            self.B, self.N, self.G, device, tac_net,
            is_op_v2=self._is_op_v2, stage3_intent=stage3_intent,
            greedy=greedy_tac, nav_list=self.nav_list, own_side=1,
            widen_shooter_lord_targets=widen_eff,
            rel_backbone=rel_backbone,
            tactic_rel_backbone=tactic_rel_backbone,
            card75=self.card75,
            unit_height=None,
            veg_m=self.veg_m,
            reload_s=self.reload_s,
        )
        if player_factory is not None:
            pl = player_factory(tac_net)
            self.engine.player = pl
            self.engine.tac.player = pl

        setup_u = SimpleNamespace(
            st=self.st, P=P, device=device, own=self.own_mask, own_side=1,
            shooter=(self.st.u["range"] > 0) & self.own_mask, card=self.card,
        )
        w1_ret = self._is_tac_v4 if wave1_retreat_safe is None else bool(wave1_retreat_safe)
        unit_script = SC.Unit(
            idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True,
            wave1_retreat_safe=w1_ret,
        )
        self.units = LW.Units(setup_u, unit_script, False, targets=False, still=True, aim=True, own=1)
        self.units.gate = reissue.Gate(self.B, self.N, device)
        _ar0 = self.units.area
        _ar0["x"] = self.st.u["x"].clone()
        _ar0["z"] = self.st.u["z"].clone()
        _ar0["b"] = self.st.u["b"].clone()
        _ar0["front"] = torch.full((self.B, self.N), 40.0, device=device)
        _ar0["depth"] = torch.full((self.B, self.N), 40.0, device=device)
        _ar0["on"] = self.own_mask.clone()

        if any(s == "selfplay" for s in self.en_scripts):
            raise ValueError("HybridRollout does not support 'selfplay' enemy script; use explicit opponent script")
        self.en_fn = BR.make_enemy_fn(list(self.en_scripts))
        self.axes: Optional[FR.Axes] = None
        self.groups: GR.Groups = GR.Groups.empty(self.B, self.N, self.G, device)
        self.sec: int = 0
        self.op_step_idx: int = 0

        self.had_contact = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.last_hp = OP_T._army_hp_sum(self.st)
        self.hp0 = self.last_hp.clamp_min(1e-6)
        self.last_dmg_sec = torch.zeros(self.B, device=device)
        self.stalled = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.lord_lost_paid = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_paid = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_win = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_loss = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_stall = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_trade = torch.zeros(self.B, device=device)
        self.term_lord_up = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.term_lord_hp = torch.zeros(self.B, device=device)
        self.term_sec = torch.full((self.B,), -1, dtype=torch.long, device=device)
        self._cached_outcome = None
        self._snap_cache: Dict[str, Any] = {}
        self._can_escalate: bool = bool(((self.st.attacker == 1) & (~self.destroy)).any())
        self._esc_state_sig = self._esc_sig()

    def gather(
        self,
        idx_list: Sequence[int],
        *,
        battle_id_offsets: Optional[Sequence[int]] = None,
        tac_net: Optional[Any] = None,
        op_net: Optional[ONN.OperativeNet] = None,
        player_factory: Optional[Callable[[Any], Any]] = None,
        greedy_tac: Optional[bool] = None,
        greedy_op: Optional[bool] = None,
    ) -> "HybridRollout":
        """Clone/select battles `idx_list` into a fresh independent `HybridRollout` (bit-exact with original)."""
        dev = self.device
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=dev)
        B_dst = len(idx_list)

        dst = HybridRollout.__new__(HybridRollout)
        dst.P = self.P
        dst.disable_stall_termination = self.disable_stall_termination
        dst.stall_s = int(getattr(self, "stall_s", 105))
        dst.stall_min_dmg = float(getattr(self, "stall_min_dmg", 0.0))
        dst.bf16_nets = bool(getattr(self, "bf16_nets", False))
        dst.poll_every = int(getattr(self, "poll_every", 1))
        dst.device = dev
        dst.op_net = self.op_net if op_net is None else op_net
        dst.tac_net = self.tac_net if tac_net is None else tac_net
        dst._is_op_v2 = getattr(dst.op_net, "kind", "") == "operative_v2"
        dst._is_tac_v4 = getattr(dst.tac_net, "kind", "") == "tactic_v4"
        dst.disable_assault_fill = bool(getattr(self, "disable_assault_fill", dst._is_tac_v4))
        dst.rel_backbone = self.rel_backbone
        dst.tactic_rel_backbone = getattr(self, "tactic_rel_backbone", None)
        dst.rel_mix = float(self.rel_mix)
        dst.skip_op_once = bool(getattr(self, "skip_op_once", False))
        dst.player_factory = self.player_factory if player_factory is None else player_factory
        dst.greedy_op = self.greedy_op if greedy_op is None else bool(greedy_op)
        dst.greedy_tac = self.greedy_tac if greedy_tac is None else bool(greedy_tac)
        dst.check_parcels = self.check_parcels
        # Audit counts cover this continuation only. Gathering must not recount the prefix.
        dst.parcels = dst.parcel_errors = dst.audit_errors = 0
        dst.contract_errors = dst.keep_drift_episodes = 0
        dst.audit_issues = []

        dst.st = BR._slice_state(self.st, idx_list, battle_id_offsets=battle_id_offsets)
        dst.st_root = BR._slice_state(self.st_root, idx_list, battle_id_offsets=battle_id_offsets)
        src_rtc = getattr(self, "_root_trade_cache", None)
        dst._root_trade_cache = (
            BR.trade_score(dst.st_root) if src_rtc is None else src_rtc[idx.to(src_rtc.device)].clone()
        )
        dst.card = self.card[idx].clone()
        dst.card75 = self.card75[idx].clone()
        dst.unit_h = None if self.unit_h is None else self.unit_h[idx].clone()
        dst.veg_m = self.veg_m[idx].clone()
        dst.reload_s = self.reload_s[idx].clone()
        dst.has_miss = self.has_miss[idx].clone()
        dst.history = self.history.gather(idx_list)
        dst._history_sec = self._history_sec
        dst.last_done_eff = self.last_done_eff[idx].clone()
        dst.destroy = self.destroy[idx].clone()
        dst.mission_destroy = self.mission_destroy[idx].clone()
        dst.en_scripts = [self.en_scripts[i] for i in idx_list]
        dst.nav_list = [self.nav_list[i] for i in idx_list]
        dst.uid_to_slot = None if self.uid_to_slot is None else [dict(self.uid_to_slot[i]) for i in idx_list]
        dst.plans = None if self.plans is None else [copy.deepcopy(self.plans[i]) for i in idx_list]

        dst.B, dst.N = B_dst, self.N
        dst.G, dst.K = self.G, self.K
        dst.op_every, dst.tac_every, dst.steps = self.op_every, self.tac_every, self.steps

        dst.side_t = torch.ones(B_dst, dtype=torch.long, device=dev)
        dst.cmd_t = self.cmd_t[idx].clone()
        dst.seer = TR.Seer(self.P)
        dst.seer.prev = None if self.seer.prev is None else self.seer.prev[idx].clone()
        if hasattr(self, "last_raw"):
            dst.last_raw = dst.seer.prev if self.last_raw is self.seer.prev else self.last_raw[idx].clone()
        dst.own_mask = dst.st.u["side"] == 1
        dst.en_mask = dst.st.u["side"] == 2

        dst.engine = _slice_engine(
            self.engine, idx, idx_list, dst.tac_net,
            is_op_v2=dst._is_op_v2, player_factory=dst.player_factory, greedy=dst.greedy_tac,
        )
        dst.units = _slice_units(self.units, dst.st, dst.card, self.P, idx, own_side=1)
        if any(s == "selfplay" for s in dst.en_scripts):
            raise ValueError("HybridRollout.gather does not support 'selfplay' enemy script")
        dst.en_fn = BR.make_enemy_fn(list(dst.en_scripts))
        dst.axes = None if self.axes is None else _slice_axes(self.axes, idx)
        dst.groups = BR._slice_groups(self.groups, idx)
        dst.sec = int(self.sec)
        dst.op_step_idx = int(self.op_step_idx)

        for name in (
            "had_contact", "last_hp", "hp0", "last_dmg_sec", "stalled", "lord_lost_paid",
            "term_paid", "term_win", "term_loss", "term_stall", "term_trade", "term_lord_up", "term_lord_hp", "term_sec",
        ):
            setattr(dst, name, getattr(self, name)[idx].clone())
        dst._cached_outcome = None
        dst._snap_cache = {}
        dst._can_escalate = bool(((dst.st.attacker == 1) & (~dst.destroy)).any())
        dst._esc_state_sig = dst._esc_sig()
        return dst

    def _current_ox_oz(self):
        return HR.movement_destinations(self.units.intended, self.own_mask)

    def push_history_once(self, raw_t: torch.Tensor) -> None:
        """A snapshot can observe this second before step_second, including on a gathered fork."""
        if self._history_sec == self.sec:
            return
        i = TR.I
        observed = (raw_t[..., i["alive"]] > 0) & (
            (raw_t[..., i["side"]].round().long() == 1) | (raw_t[..., i["vis"]] > 0)
        )
        self.history.push(
            raw_t[..., i["ammo"]], raw_t[..., i["hp"]], raw_t[..., i["mp"]],
            raw_t[..., i["fire"]] > 0.5, observed, t_sec=float(self.sec),
        )
        self._history_sec = self.sec

    def _net_autocast(self):
        if getattr(self, "bf16_nets", False) and torch.device(self.device).type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _build_op_input(self, raw_t: torch.Tensor, sec: int, hist5: Optional[torch.Tensor] = None,
                        *, groups: Optional[GR.Groups] = None, destinations=None) -> Dict[str, torch.Tensor]:
        cur_groups = self.groups if groups is None else groups
        inp = OIN.build(
            raw_t, self.card, self.side_t, self.axes, cur_groups, self.cmd_t,
            bounds=self.st.bounds, K=self.K, card_layers=not self._is_op_v2,
            v2_only=self._is_op_v2 and self.rel_backbone is not None,
        )
        if self.rel_backbone is not None:
            from net.common import rel_backbone_v2 as _RB2
            if isinstance(self.rel_backbone, _RB2.RelEntityBackboneV2):
                ox, oz = destinations if destinations is not None else self._current_ox_oz()
                h5 = self.history.features(self.reload_s, self.has_miss) if hist5 is None else hist5
                with self._net_autocast():
                    bb_out = self.engine.compute_backbone(raw_t, self.card, self.axes, self.st.bounds, now=float(sec), ox=ox, oz=oz, hist5=h5, sim=self.st)
                inp["rel_h"] = _to_fp32(bb_out["h"])
            else:
                with self._net_autocast():
                    bb_out = self.rel_backbone(raw_t, self.card, self.side_t, axes=self.axes, bounds=self.st.bounds)
                inp["rel_h"] = _to_fp32(bb_out["h"])
            inp["rel_mix"] = float(1.0 if self._is_op_v2 else self.rel_mix)
        if self.engine.stage3_intent:
            op_int = self.engine.op_intent_features(cur_groups, self.axes, sec, raw=raw_t)
            if op_int is not None:
                inp["op_intent"] = op_int
        return inp

    def apply_op(self, new: GR.Groups, task: torch.Tensor, moved: torch.Tensor, raw: torch.Tensor, *, done_eff: Optional[torch.Tensor] = None, stage3_action=None):
        """Commit one decoded decision. The caller masks task by the battles still in play."""
        self.op_step_idx += 1
        new.age = torch.where(new.on, new.age + self.op_every, new.age)
        parcels, idx = self.engine.apply_operative(
            new, task, moved, raw, card=self.card, prev_groups=self.groups, bounds=self.st.bounds,
            is_first=(self.op_step_idx == 1), stage3_action=stage3_action,
        )
        if self.check_parcels and idx.numel():
            errs = PC.check(raw, parcels, OEN.field_dict(self.axes, None))
            self.parcels += len(errs)
            bad = sum(bool(e) for e in errs)
            if bad and self.engine.stage3_intent:
                for row, errors in enumerate(errs):
                    if errors:
                        bi, gid = int(parcels.bi[row]), int(parcels.group[row])
                        atomic = int(stage3_action["atomic"][bi]) if stage3_action is not None else None
                        print(f"Stage 3 parcel sec={self.sec} battle={bi} group={gid} atomic={atomic} "
                              f"members={parcels.mine[row].nonzero().flatten().tolist()} errors={errors}", flush=True)
            self.parcel_errors += bad
        if self.check_parcels:
            d_eff = self.last_done_eff if done_eff is None else done_eff
            self.engine.record_audit(raw, OEN.field_dict(self.axes, None), is_t0=False, live_mask=~d_eff)
            self.audit_errors = int(self.engine.audit_errors)
            self.contract_errors = int(getattr(self.engine, "contract_errors", 0))
            self.keep_drift_episodes = int(getattr(self.engine, "keep_drift_episodes", 0))
            self.audit_issues = list(self.engine.audit_issues)
        self.groups = new
        return parcels, idx

    @torch.no_grad()
    def ensure_initial_deployment(self, raw, done_eff):
        """Install the strategist once, without consuming an operative decision."""
        if self.axes is None:
            self.axes = FR.Axes.of(raw, self.side_t, self.st.bounds)
            if self.engine.stage3_intent:
                self.groups = self.engine.seed_intents(
                    raw, self.plans, uid_to_slot=self.uid_to_slot,
                    field=self.axes.field, card=self.card, destroy=self.destroy,
                )
            else:
                self.groups = HR.strategist_to_groups(
                    raw, self.card, self.G, 1, self.destroy, plan_dicts=self.plans,
                    is_v2=self.engine.is_v2,
                )
            self.engine.apply_operative(
                self.groups, self.groups.on.clone(), torch.zeros_like(self.groups.on), raw, card=self.card,
            )
            if self.check_parcels:
                self.engine.record_audit(raw, OEN.field_dict(self.axes, None), is_t0=True, live_mask=~done_eff)
                self.audit_errors = int(self.engine.audit_errors)
                self.contract_errors = int(getattr(self.engine, "contract_errors", 0))
                self.keep_drift_episodes = int(getattr(self.engine, "keep_drift_episodes", 0))
                self.audit_issues = list(self.engine.audit_issues)

    def trade_score(self, st: Optional[S.State] = None) -> torch.Tensor:
        """Incremental trade score relative to `self.st_root` using the cached root baseline."""
        cur = self.st if st is None else st
        rtc = getattr(self, "_root_trade_cache", None)
        if rtc is None:
            rtc = BR.trade_score(self.st_root)
            self._root_trade_cache = rtc
        return BR.trade_score(cur, root_score=rtc)

    def _outcome_cache_key(self):
        st = self.st
        u = st.u
        rtc = getattr(self, "_root_trade_cache", None)
        tensors = (u["side"], u["r"], u["men"], u["gone"], u["hp"], u["cost"])
        if rtc is not None:
            tensors = tensors + (rtc,)
        if any(t.is_inference() for t in tensors):
            return None
        try:
            vers = tuple(int(t._version) for t in tensors)
            refs = (weakref.ref(st),) + tuple(weakref.ref(t) for t in tensors)
        except (RuntimeError, TypeError):
            return None
        return (int(self.sec), rtc is not None, vers, refs, (st,) + tensors)

    def _outcome_cache_matches(self, ent, cur_key) -> bool:
        if ent is None or cur_key is None:
            return False
        saved_sec, saved_has_rtc, saved_vers, saved_refs = ent[0]
        cur_sec, cur_has_rtc, cur_vers, _, cur_objs = cur_key
        if saved_sec != cur_sec or saved_has_rtc != cur_has_rtc or saved_vers != cur_vers:
            return False
        if len(saved_refs) != len(cur_objs):
            return False
        return all(r() is obj for r, obj in zip(saved_refs, cur_objs))

    def cached_done_and_trade(self):
        """Cached `(finished, win, loss, trade)` verified by weakref object identity + tensor versions."""
        key = self._outcome_cache_key()
        ent = getattr(self, "_cached_outcome", None)
        if self._outcome_cache_matches(ent, key):
            return ent[1], ent[2], ent[3], ent[4]
        fin, win, loss = OP_T._battle_done_and_winner(self.st)
        cur_trade = self.trade_score()
        post_key = self._outcome_cache_key()
        if post_key is not None:
            self._cached_outcome = (post_key[:4], fin, win, loss, cur_trade)
        else:
            self._cached_outcome = None
        return fin, win, loss, cur_trade

    def _esc_sig(self):
        att = self.st.attacker
        des = self.destroy
        if torch.is_inference(att) or torch.is_inference(des):
            return None
        try:
            return (id(att), int(att._version), id(des), int(des._version))
        except RuntimeError:
            return None

    def escalate_attacker(self, raw_t: torch.Tensor, sec: int, *, live_mask: Optional[torch.Tensor] = None) -> bool:
        """Apply attacker hold -> destroy escalation (1:1 with HybridChain and step_second)."""
        if int(sec) < 45:
            return False
        sig = self._esc_sig()
        if sig is not None and getattr(self, "_esc_state_sig", None) == sig and not getattr(self, "_can_escalate", True):
            return False
        self.destroy, esc_now = HR.maybe_escalate_attacker(
            self.st.attacker, raw_t, self.destroy, sec, own_side=1, live_mask=live_mask,
        )
        if esc_now:
            self.cmd_t = HR.command_vec(self.destroy, self.device)
        has_cand = bool(((self.st.attacker == 1) & (~self.destroy)).any())
        self._can_escalate = has_cand
        self._esc_state_sig = self._esc_sig()
        return esc_now

    @torch.no_grad()
    def step_second(
        self,
        sim_step: Callable[..., Any],
        *,
        stall_s: Optional[int] = None,
        stall_min_dmg: Optional[float] = None,
        op_override: Optional[Callable[["HybridRollout", torch.Tensor, torch.Tensor], bool]] = None,
        post_tactic_hook: Optional[Callable[["HybridRollout", torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        """Advance the entire batch by exactly 1 battle-second (returns `done_eff [B]`).

        - `op_override(rollout, raw_t, done_eff) -> bool`: if provided and returns True on an operative tick,
          replaces the default `op_net` call (used for Operative counterfactual branching / hold windows).
        - `post_tactic_hook(rollout, raw_t)`: called right AFTER `engine.tick_tactic(...)` and BEFORE
          `units.write(engine.tac)` on a tactic tick (used for Tactic counterfactual interventions!).
        """
        sec = self.sec
        eff_stall_s = int(getattr(self, "stall_s", 105)) if stall_s is None else int(stall_s)
        eff_stall_min_dmg = float(getattr(self, "stall_min_dmg", 0.0)) if stall_min_dmg is None else float(stall_min_dmg)
        fin_now, win_now, loss_now, cur_trade = self.cached_done_and_trade()
        if not self.disable_stall_termination and eff_stall_s > 0 and sec % self.tac_every == 0 and sec > 0:
            cur_hp = OP_T._army_hp_sum(self.st)
            if eff_stall_min_dmg > 0.0:
                hp0 = getattr(self, "hp0", cur_hp).clamp_min(1e-6)
                dmg_thresh = torch.maximum(torch.full_like(hp0, 0.004), hp0 * eff_stall_min_dmg)
            else:
                dmg_thresh = 0.004
            dmg_ok = (self.last_hp - cur_hp) >= dmg_thresh
            self.last_hp = torch.where(dmg_ok, cur_hp, self.last_hp)
            self.last_dmg_sec = torch.where(dmg_ok, torch.full_like(self.last_dmg_sec, float(sec)), self.last_dmg_sec)
            if sec >= max(180, eff_stall_s):
                st_lim = torch.where(
                    self.last_dmg_sec > 0.5,
                    torch.full_like(self.last_dmg_sec, float(eff_stall_s)),
                    torch.full_like(self.last_dmg_sec, float(max(180, eff_stall_s))),
                )
                self.stalled = self.stalled | (~fin_now & ~self.st.done & ((float(sec) - self.last_dmg_sec) >= st_lim))

        done_eff = self.term_paid | fin_now | self.stalled
        just_fin = done_eff & ~self.term_paid
        # Keep physical timeouts unpaid for RV.rollout_outcome_kind.
        done_eff = done_eff | self.st.done
        self.last_done_eff = done_eff
        is_st_j = self.stalled & ~fin_now
        is_att_b = self.st.attacker == 1
        u_j = self.st.u
        is_lord_j = (self.card[..., OP_T.TS.LORD_CARD] > 0.5) & self.own_mask
        lord_up_j = (is_lord_j & (u_j["men"] > 0) & ~u_j["gone"] & ~u_j["r"]).any(dim=1)
        lord_hp_j = (u_j["hp"].clamp(0.0, 1.0) * is_lord_j.float() * ((u_j["men"] > 0) & ~u_j["gone"]).float()).sum(dim=1)
        self.term_win = torch.where(just_fin, win_now | (is_st_j & ~is_att_b), self.term_win)
        self.term_loss = torch.where(just_fin, loss_now | (is_st_j & is_att_b), self.term_loss)
        self.term_stall = torch.where(just_fin, is_st_j, self.term_stall)
        self.term_trade = torch.where(just_fin, cur_trade, self.term_trade)
        self.term_lord_up = torch.where(just_fin, lord_up_j, self.term_lord_up)
        self.term_lord_hp = torch.where(just_fin, lord_hp_j, self.term_lord_hp)
        self.term_sec = torch.where(just_fin, torch.full_like(self.term_sec, int(sec)), self.term_sec)
        self.term_paid = self.term_paid | just_fin

        base_poll = max(1, int(getattr(self, "poll_every", 1)))
        poll_every = base_poll if self.disable_stall_termination else min(base_poll, int(self.tac_every))
        should_poll = (
            poll_every <= 1
            or sec % poll_every == 0
            or sec % self.tac_every == 0
            or sec % self.op_every == 0
        )
        if should_poll and bool(done_eff.all()):
            self.sec = sec + 1
            k_post = self._outcome_cache_key()
            if k_post is not None:
                self._cached_outcome = (k_post[:4], fin_now, win_now, loss_now, cur_trade)
            else:
                self._cached_outcome = None
            return done_eff

        raw_t = self.seer.raw(self.st)
        self.last_raw = raw_t
        self.push_history_once(raw_t)
        self.ensure_initial_deployment(raw_t, done_eff)

        own_m = (raw_t[..., TR.I["side"]].round().long() == 1) & (raw_t[..., TR.I["alive"]] > 0) & (raw_t[..., TR.I["m"]] > 0)
        self.had_contact = self.had_contact | own_m.any(dim=1)

        from net.common import rel_backbone_v2 as _RB2
        need_v2_feats = isinstance(self.rel_backbone, _RB2.RelEntityBackboneV2) or isinstance(getattr(self, "tactic_rel_backbone", None), _RB2.RelEntityBackboneV2)
        destinations = None
        hist5_cur = None
        if (sec % self.tac_every == 0 or sec % self.op_every == 0) and (need_v2_feats or self._is_tac_v4 or self._is_op_v2):
            hist5_cur = self.history.features(self.reload_s, self.has_miss)

        if sec % self.op_every == 0:
            if getattr(self, "skip_op_once", False):
                self.skip_op_once = False
            else:
                self.escalate_attacker(raw_t, sec, live_mask=~done_eff)
                self.groups.drop_dead(raw_t)
                handled = False if op_override is None else bool(op_override(self, raw_t, done_eff))
                if not handled:
                    if need_v2_feats:
                        destinations = self._current_ox_oz()
                    inp = self._build_op_input(raw_t, sec, hist5=hist5_cur, destinations=destinations)
                    ctx = ONN.ctx_of(inp, raw_t, self.axes, self.groups)
                    g_ord = HR.cyclic_g_order(
                        self.op_step_idx, self.G,
                        active_mask=self.groups.on if self._is_op_v2 else None,
                    )
                    with self._net_autocast():
                        o, _ = self.op_net(
                            inp, ctx, greedy=self.greedy_op, verbs_open=HR.HYBRID_VERBS_OPEN,
                            max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord,
                            **({
                                "stage3_intent": True,
                                "return_aux": False,
                                "coord_has_adapter": INT.effective_coord_has_adapter(self.op_net, self.tac_net),
                            } if self.engine.stage3_intent and self._is_op_v2 else {}),
                        )
                    o = _to_fp32(o)
                    live = ~done_eff & ctx.own.any(1)
                    self.apply_op(o["new"], o["task"] & live[:, None], o["moved"], raw_t, done_eff=done_eff,
                                  stage3_action=o.get("stage3"))

        if sec % self.tac_every == 0:
            ox_c, oz_c = (destinations or self._current_ox_oz()) if (need_v2_feats or self._is_tac_v4) else (None, None)
            old_daf = bool(OR.DISABLE_ASSAULT_FILL)
            OR.DISABLE_ASSAULT_FILL = bool(self.disable_assault_fill)
            try:
                with bf16_modules(
                    getattr(self, "bf16_nets", False),
                    self.device,
                    self.tac_net,
                    self.rel_backbone,
                    self.tactic_rel_backbone,
                    getattr(self.engine, "tactic_rel_backbone", None),
                ):
                    self.engine.tick_tactic(
                        raw_t, self.card, self.st.bounds, now=float(sec), sim=self.st,
                        axes=self.axes, ox=ox_c, oz=oz_c, hist5=hist5_cur, done_eff=done_eff,
                    )
            finally:
                OR.DISABLE_ASSAULT_FILL = old_daf
            if post_tactic_hook is not None:
                post_tactic_hook(self, raw_t)
            self.units.write(self.engine.tac)

        # 1-second unit script step (exact parity with play_tactic_batch & WH3 bridge!)
        raw_u = raw_t[..., :TR.BASE]
        ar = {k: self.units.area[k] for k in ("x", "z", "b", "front", "depth")}
        inside = Dc.signed_dist(raw_u[..., V.I["x"]], raw_u[..., V.I["z"]], ar) >= 0
        self.units.arrived = self.units.arrived | (inside & self.own_mask)
        live_u = self.own_mask & (raw_u[..., V.I["alive"]] > 0) & ~(raw_u[..., V.I["r"]] > 0)
        now_t = torch.full_like(self.units.born, float(sec))
        ord_u = self.units.script_order(raw_u, ar, now_t)
        intended = self.units.net.intend(raw_u, ord_u, live_u)
        intended = HR.snap_passable_orders(
            intended, raw_u, live_u, ar, self.engine.tac._pos_nav,
            cache=getattr(self, "_snap_cache", None),
        )
        self.units.note_sent(intended, live_u, now_t)
        out_o = self.units.gate.apply(intended, live_u)
        out_o = self.engine.apply_blast_safety(out_o, raw_t, self.card)
        self.units.intended = out_o

        en_o = self.en_fn(self.st)
        o_step = O.merge(out_o, en_o, self.en_mask)
        if o_step.hold_fire is None:
            hf_z = getattr(self, "_hf_zero", None)
            if hf_z is None or hf_z.shape != o_step.kind.shape or hf_z.device != o_step.kind.device:
                hf_z = torch.zeros_like(o_step.kind, dtype=torch.bool)
                self._hf_zero = hf_z
            o_step = O.Orders(
                o_step.kind, o_step.x, o_step.z, o_step.target, o_step.run, o_step.ability, o_step.cast_target,
                o_step.face, o_step.width, hold_fire=hf_z,
            )
        for s_i in range(self.steps):
            sim_step(self.st, o_step, self.P)
            if s_i + 1 < self.steps:
                o_step = O.Orders(
                    torch.where(self.own_mask, torch.full_like(o_step.kind, O.KEEP), o_step.kind),
                    o_step.x, o_step.z, o_step.target, o_step.run, o_step.ability, o_step.cast_target,
                    o_step.face, o_step.width, hold_fire=o_step.hold_fire,
                )
        self.sec = sec + 1
        self._cached_outcome = None
        return done_eff

    def finalize_outcome(self, *, win_bonus: float = 1.5, stall_pen: float = 0.85, timeout_on_horizon: bool = True, fair_timeout: bool = False) -> Dict[str, torch.Tensor]:
        """Return per-battle frozen outcome `(trade, win, loss, stall, total_return, lord_up)` at end of rollout."""
        fin_end, win_end, loss_end, cur_trade = self.cached_done_and_trade()
        is_att_b = self.st.attacker == 1
        done_end = fin_end | self.stalled
        at_limit = self.st.done | timeout_on_horizon
        timeout_end = at_limit & ~self.term_paid & ~done_end
        is_st_e = self.stalled & ~fin_end
        is_to_e = timeout_end & ~done_end
        if fair_timeout:
            to_win = torch.zeros_like(is_to_e)
            to_loss = torch.zeros_like(is_to_e)
        else:
            to_win = is_to_e & (~is_att_b)
            to_loss = is_to_e & is_att_b

        final_win = torch.where(self.term_paid, self.term_win, win_end | to_win | (is_st_e & ~is_att_b))
        final_loss = torch.where(self.term_paid, self.term_loss, loss_end | to_loss | (is_st_e & is_att_b))
        final_stall = torch.where(self.term_paid, self.term_stall, is_st_e)
        final_trade = torch.where(self.term_paid, self.term_trade, cur_trade)

        # Terminal bonus matching Total War rules (`OP_T._terminal_bonus`: attacker loses on stall, defender 0 on stall)
        if fair_timeout:
            bon = OP_T._terminal_bonus(final_win & ~(final_stall & ~is_att_b), final_loss & ~(final_stall & is_att_b),
                                       final_stall, torch.zeros_like(is_to_e), is_att_b, float(win_bonus), float(stall_pen))
            bon = torch.where(is_to_e, torch.full_like(bon, -0.5), bon)
        else:
            bon = OP_T._terminal_bonus(final_win & ~to_win & ~(final_stall & ~is_att_b),
                                       final_loss & ~to_loss & ~(final_stall & is_att_b),
                                       final_stall, is_to_e, is_att_b, float(win_bonus), float(stall_pen))

        # Frozen standing own lord status at first terminal (prevents batch neighbor contamination!)
        u = self.st.u
        is_lord_u = (self.card[..., OP_T.TS.LORD_CARD] > 0.5) & self.own_mask
        has_lord = is_lord_u.any(dim=1)
        lord_up_now = (is_lord_u & (u["men"] > 0) & ~u["gone"] & ~u["r"]).any(dim=1)
        lord_up = torch.where(self.term_paid, self.term_lord_up, lord_up_now)
        lord_hp_now = (u["hp"].clamp(0.0, 1.0) * is_lord_u.float() * ((u["men"] > 0) & ~u["gone"]).float()).sum(dim=1)
        lord_hp = torch.where(self.term_paid, self.term_lord_hp, lord_hp_now)

        return {
            "trade": final_trade,
            "win": final_win,
            "loss": final_loss,
            "stall": final_stall,
            "timeout": is_to_e,
            "done": self.term_paid | fin_end | self.stalled | is_to_e,
            "bonus": bon,
            "has_lord": has_lord,
            "lord_up": lord_up,
            "lord_hp": lord_hp,
        }


def _parity_fields(r: HybridRollout, issued: Sequence[O.Orders], full: bool):
    """Fields with a leading battle dimension. Include the actual commands delivered to physics."""
    t, u = r.engine.tac, r.units
    fields = {k: v for k, v in vars(r).items() if torch.is_tensor(v) and k != "_hf_zero"}
    fields.update({f"groups.{k}": v for k, v in vars(r.groups).items()})
    for k in ("t", "attacker", "done", "winner", "lord_dead_s"):
        fields[f"st.{k}"] = getattr(r.st, k)
    keys = r.st.u if full else ("x", "z", "b", "hp", "mp", "men", "order_kind", "order_target")
    for k in keys:
        fields[f"st.u.{k}"] = r.st.u[k]
    if full:
        fields.update({f"st._vref.{k}": v for k, v in getattr(r.st, "_vref", {}).items()})
        if r.axes is not None:
            fields.update({f"axes.{k}": getattr(r.axes, k) for k in ("cx", "cz", "heading")})
            fields.update({f"field.{k}": v for k, v in r.axes.field.items()})
    fields["prev"] = r.seer.prev
    fields["unit_height"] = r.engine.unit_height
    fields["los.tgt"] = r.engine._sh_los_blk.tgt
    fields["los.t0"] = r.engine._sh_los_blk.t0
    for k in ("hist_hp", "hist_mp", "hist_ok", "_cur_dhp", "_cur_dmp"):
        fields[f"tac.{k}"] = getattr(t, k)
    if getattr(r, "history", None) is not None:
        hr = r.history
        for k in ("buf_a", "buf_hp", "buf_mp", "buf_fire", "buf_valid", "buf_step_ok"):
            fields[f"history.{k}"] = getattr(hr, k).transpose(0, 1)
        fields["history.steps"] = hr.steps
        fields["history.buf_t_missing"] = hr.buf_t.transpose(0, 1).isnan()
        fields["history.buf_t"] = hr.buf_t.transpose(0, 1).masked_fill(fields["history.buf_t_missing"], 0.0)
        fields["history.last_t_missing"] = hr.last_t.isnan()
        fields["history.last_t"] = hr.last_t.masked_fill(fields["history.last_t_missing"], 0.0)
    for k in ("skill", "tgt", "side", "approach", "born", "pace", "mt", "active", "mine", "target",
              "seed", "cx", "cz", "heading", "line", "order", "tile", "fr_on", "reposition_on",
              "hunt_lock", "hunt_tgt", "chase", "chase_cd_until", "reposition_x", "reposition_z",
              "reposition_until", "reposition_cd_until", "in_transit", "did_reposition", "last_t4_action",
              "rows", "cols", "tmask", "last", "out"):
        v = getattr(t, k)
        fields[f"tac.{k}"] = v.reshape(r.B, r.G, *v.shape[1:])
    for k, v in t.fr.items():
        fields[f"fr.{k}"] = v.reshape(r.B, r.G, r.N)
    for k in ("sent", "raw", "live_s"):
        fields[f"gate.{k}"] = getattr(u.gate, k)
    for k in ("skill", "prio", "arrived", "pace", "born", "approach", "chase", "fresh", "move_t", "walk_s", "walk_d"):
        fields[f"units.{k}"] = getattr(u, k)
    # face0 uses NaN as its uninitialized sentinel. Compare the mask and every initialized angle.
    fields["units.face0_missing"] = u.face0.isnan()
    fields["units.face0"] = u.face0.masked_fill(fields["units.face0_missing"], 0)
    fields.update({f"area.{k}": v for k, v in u.area.items()})
    orders = {"gate.last": u.gate.last, "gate.prev": u.gate.prev, "intended": u.intended, "in_force": u.in_force}
    orders.update({f"sim[{i}]": o for i, o in enumerate(issued)})
    for label, order in orders.items():
        for k in O.FIELDS:
            fields[f"{label}.{k}"] = getattr(order, k)
    if full:
        fields.update({f"outcome.{k}": v for k, v in r.finalize_outcome(fair_timeout=True).items()})
    return fields


def _assert_exact(expected, actual, idx, label):
    if expected.keys() != actual.keys():
        raise AssertionError(f"{label}: different fields {expected.keys() ^ actual.keys()}")
    checks = {}
    for k, x in expected.items():
        y = actual[k]
        if x is None or y is None:
            if x is not y:
                raise AssertionError(f"{label}: {k} missing on one side")
            continue
        if idx is not None:
            x = x.index_select(0, idx)
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError(f"{label}: {k} shape or dtype differs")
        checks[k] = (x == y).all()
    # One device synchronization on success. Report the first failing key and exact difference.
    for k, ok in zip(checks, torch.stack(list(checks.values())).tolist()):
        if not ok:
            x, y = expected[k], actual[k]
            if idx is not None:
                x = x.index_select(0, idx)
            mismatch = x != y
            diff = (x[mismatch].double() - y[mismatch].double()).abs().max().item()
            raise AssertionError(f"{label}: {k} max_diff={diff} mismatches={int(mismatch.sum())}")


@torch.no_grad()
def verify_clone_parity(
    op_net: Any,
    tac_net: Any,
    P: Any,
    device: str | torch.device,
    *,
    strat_pool: Optional[List[Dict[str, Any]]] = None,
    batch_spec: Optional[Dict[str, Any]] = None,
    report: Optional[Dict[str, Any]] = None,
    snap_sec: int = 90,
    after_sec: int = 60,
    rel_backbone: Optional[Any] = None,
    rel_mix: float = 0.0,
) -> float:
    """Fail on any mismatch in ordinary greedy, permuted/duplicated greedy, or explicit action replay."""
    spec = batch_spec if batch_spec is not None else OP_T.build_stage4_batch(
        4, 20, "brt_hills_01", P, device, seed=91234, destroy_prob=-1.0,
        enemy_scripts_pool=("ai_train", "human_train", "nearest"),
        strat_pool=strat_pool, pad_per_side=20,
    )
    B = spec["st"].B
    if B < 2 or snap_sec < 0 or after_sec < 1:
        raise ValueError("clone parity requires at least two battles and a positive continuation")
    own = spec["st"].u["side"] == 1
    shooters = SG.is_missile_infantry(spec["card"]) & own
    mixed = shooters.any(1) & (own & ~shooters & ~spec["st"].u["lord"]).any(1)
    if not bool(mixed.any()):
        raise AssertionError("clone parity requires missile infantry and other troops in the same army")

    # Warm up the unbranched reference with duplicate rows too. All three continuations have the
    # same batch shape & active row counts, so the model selects the same numerical kernels.
    base = list(range(B)) + [0, B - 1]
    rows = torch.tensor(base, device=device)
    warm = dict(spec, st=BR._slice_state(spec["st"], base), card=spec["card"][rows], destroy=spec["destroy"][rows])
    for k in ("enemy_scripts", "nav_list", "plans"):
        if spec.get(k) is not None:
            warm[k] = [spec[k][i] for i in base]
    sim_step = sim_battle.stepper(device, compile=False)
    r_orig = HybridRollout(
        warm, op_net, tac_net, P, device, check_parcels=True,
        rel_backbone=rel_backbone, rel_mix=rel_mix,
    )
    for _ in range(snap_sec):
        r_orig.step_second(sim_step)

    # Exercise nonempty LOS history, hold_fire, explicit unit heights and frozen terminal rows in a
    # separate fixture. A short real prefix might contain no blocked shot, blast stop, or terminal.
    fixture = r_orig.gather([0, B - 1])
    if fixture.engine.unit_height is not None:
        raise AssertionError("unexpected explicit height in the sim path")
    fixture.engine.unit_height = fixture.st.u["height"].clone()
    fixture.engine._sh_los_blk.tgt[0, 0] = 1
    fixture.engine._sh_los_blk.t0[0, 0] = 3.125
    fixture.units.intended.hold_fire = fixture.own_mask.clone()
    fixture.st.u["gone"][0] |= fixture.en_mask[0]
    fixture.st.u["gone"][1] |= fixture.own_mask[1]
    fixture.step_second(sim_step)
    if not bool(fixture.term_paid.all()):
        raise AssertionError("terminal fixture did not finish")
    branch = fixture.gather([1, 0, 1])
    _assert_exact(_parity_fields(fixture, (), True), _parity_fields(branch, (), True),
                  torch.tensor([1, 0, 1], device=device), "terminal/height/LOS")
    if branch.engine._card_ref is not None or branch.engine._card_ver != -1 or branch.engine._blast_r_card is not None:
        raise AssertionError("card cache not invalidated")
    branch.engine._sh_los_blk.t0[1, 0] = -1
    if fixture.engine._sh_los_blk.t0[0, 0].item() != 3.125:
        raise AssertionError("LOS storage shared with source")

    idx_list = base[::-1]
    idx = torch.tensor(idx_list, device=device)
    r_clone = r_orig.gather(idx_list)
    r_replay = r_orig.gather(idx_list)
    _assert_exact(_parity_fields(r_orig, (), True), _parity_fields(r_clone, (), True), idx, "at fork")
    replay_ticks = orders_checked = 0
    source_act, recorded = {}, {}

    def remember(buffer):
        def capture_act(*args, **kwargs):
            o, enc = op_net(*args, **kwargs)
            buffer.update(o["act"])
            return o, enc
        return capture_act

    def replay(r, raw, done):
        nonlocal replay_ticks
        inp = r._build_op_input(raw, r.sec)
        ctx = ONN.ctx_of(inp, raw, r.axes, r.groups)
        g_ord = HR.cyclic_g_order(r.op_step_idx, r.G, active_mask=r.groups.on if r._is_op_v2 else None)
        o, _ = op_net(inp, ctx, act=recorded, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                      max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord)
        _assert_exact(recorded, o["act"], None, f"choose(act) at {r.sec}s")
        live = ~done & ctx.own.any(1)
        r.apply_op(o["new"], o["task"] & live[:, None], o["moved"], raw, done_eff=done)
        replay_ticks += 1
        return True

    def advance(r, override, full):
        issued = []

        def capture(st, orders, params):
            issued.append(orders.clone())
            return sim_step(st, orders, params)

        r.step_second(capture, op_override=override)
        return _parity_fields(r, issued, full), len(issued)

    r_orig.op_net = remember(source_act)
    r_clone.op_net = remember(recorded)
    for j in range(after_sec):
        source_act.clear()
        recorded.clear()
        full = j == after_sec - 1
        reference, count = advance(r_orig, None, full)
        greedy, _ = advance(r_clone, None, full)
        if source_act or recorded:
            _assert_exact(source_act, recorded, idx, f"greedy action at {r_orig.sec}s")
        _assert_exact(reference, greedy, idx, f"greedy at {r_orig.sec}s")
        forced, _ = advance(r_replay, replay, full)
        _assert_exact(greedy, forced, None, f"override at {r_orig.sec}s")
        clocks = {(r.op_step_idx, r.engine.tac.hist_t, r.engine.tac._cur_hist_t, r.engine.tac.clock)
                  for r in (r_orig, r_clone, r_replay)}
        if len(clocks) != 1:
            raise AssertionError(f"controller clock drift: {clocks}")
        orders_checked += count * r_orig.B * r_orig.N
    if not replay_ticks or not orders_checked:
        raise AssertionError("no live operative tick or no simulator orders in the continuation")
    if not (r_clone.parcels == r_replay.parcels and r_clone.parcel_errors == r_replay.parcel_errors):
        raise AssertionError("parcel audit mismatch")
    parcels = r_orig.parcels + r_clone.parcels + r_replay.parcels
    errors = r_orig.parcel_errors + r_clone.parcel_errors + r_replay.parcel_errors
    c_errs = (
        int(getattr(r_orig, "contract_errors", 0))
        + int(getattr(r_clone, "contract_errors", 0))
        + int(getattr(r_replay, "contract_errors", 0))
    )
    k_drift = (
        int(getattr(r_orig, "keep_drift_episodes", 0))
        + int(getattr(r_clone, "keep_drift_episodes", 0))
        + int(getattr(r_replay, "keep_drift_episodes", 0))
    )
    if report is not None:
        report.update(max_diff=0.0, n_shooters=int(shooters.sum()), mixed_rows=int(mixed.sum()),
                      orders_checked=orders_checked, replay_ticks=replay_ticks, parcels=parcels,
                      parcel_errors=errors, contract_errors=c_errs, keep_drift_episodes=k_drift,
                      snap_sec=snap_sec, after_sec=after_sec, clone_rows=idx_list)
    if errors:
        raise AssertionError(f"{errors} illegal operative parcels out of {parcels}")
    return 0.0
