"""The chain 'tactic_v2 only' in the game (companion --chain --chain-tactic <a tactic_v2 checkpoint>,
bridge/docs/launch/watch.md "Цепочка «только тактик»"): the trained tactic level commands our side through the one side wrapper
tactic/side.Side with the network as its player (tactic/pin.NetPlayer, greedy - the exams' player), the unit level by the
unit's script (net/unit/scripts.Unit, no unit network), the strategist and the operative 'default' (no network: one
group for the whole army but the lord, no re-parcel). The same path as the simulator's stage0/battle.TacticSide.

Every state document (one a battle second):

    second 0   side.of_raw on the seer's raw (my units the alive rows of side 1, the lord by the passport's caste or by
               the name '<side>_lord'), Side.start: one group, its zone by formation (tactic/zfit), the lord's row hidden
    every 5 s  Side.tick(raw, card, bounds, now = the battle second) -> lower.Units.write: each unit's frame, skill and
               main target from the level (GameUnits, the unit level's raw)
    every 1 s  the unit's script on the unit level's raw (its skill, frame, main target, pace any, its own last order -
               the gate's output, and drill T0-2's approach, age = the second - the order's birth, and the flank walk's
               time guard walk_s, the target's facing at its birth and the last MOVE's second - lower.Units.script_order
               / note_sent, one code), no leash; the order gate reissue.Gate (a
               changed order only); the lord: hold once, then keep (the simulator's merge of hold over the hidden lord);
               with the state's lords = 'park' (bridge.build --park-lords) the lord gets no order at all (marked out,
               no op MOVE): the game's script holds him in a corner; with BAI_LORD_SCRIPT=T (the lord line's lane
               instrument, off by default) the lord's line and his `ability` lines come from lord_script.LordScript
               (the levels' input unchanged: he stays hidden from them) in the mode BAI_LORD_MODE (t2 - unset -,
               post, tactic); tactic: the level commands him too (tactic/side.Side with a lord player,
               BAI_LORD_PLAYER - tactic/lordtac.PLAYERS, unset LT; pass 1 still gets his row hidden), the level's
               lord store's target is the script's command, the script's drops go back into the store on the same
               second; the script's line is the last writer of the lord's order (after the operative's MOVE);
               group: our lord a group of one anchored to the infantry (tactic/side.Side group mode - the simulator's
               TacticSide 'group'): his row under the same network and order store, its target the script's command,
               the script's drops cleared there, its post his group's zone, its pair from the anchor's members
A tactic_v3 checkpoint (heads.TacticNet3, drill T0-2 'side of the strike') runs the same chain: the network's approach
goes through the level's masks into the unit's order; the record adds own() of 19, the S2 row columns, the side head's
columns and the approach.

bounds: P.map_half (the drill's flat battle), the chain's clock: the document's t rounded to the second (bridge/
companion/chain.py). Per tick the log gets the second, the engine step (tick_ms), the head-free units, each new attack
(unit -> target by the game's name) and the orders in force; the first dump_ticks ticks also the level's input (the
185-number rows, D2's columns, own, the pair numbers, the masks) and the document (game/battle/tactic_read.py).
"""
import os
import time

import torch

from bridge.companion import exchange
from bridge.companion import tactic_input as TI
from bridge.companion import unit_input as UI
from bridge.companion.chain import GameUnits
from net.common import reissue
from net.operative import opside as OPS       # (plan `holder`: the scripted operative, BAI_OP_SCRIPT)
from net.tactic import cfg as tcfg
from net.tactic import raw as TR
from net.tactic import side as TS
from net.unit import decode as Dc
from net.unit import view as V
from sim import orders as O

KIND = "tactic_v2"
KINDS = ("tactic_v2", "tactic_v3")
DUMP_TICKS = 12          # the level's input dumped for the first 12 ticks (60 s: the approach and the first contact)


def tick_record(tac):
    """{own, mt, cols, pair, slot, head, open, skill, tgt, side, my, new, rows, mask; own3, s2, sx, approach} of the
    level's last tick (lower.Tacticians.view): own() of the orders in force, ticks in melee, D2's columns, the walk's
    pair numbers and open masks, the head-free mask, the outputs (tgt a unit index), my slots (unit indexes), the new
    attacks, the input rows and their mask; drill T0-2's own() of 19, the S2 row columns, the side head's columns
    (heads.side_feats) and the approach after the masks. The simulator's side and the companion read it alike (the
    contract case)."""
    from net.tactic import cols as CL
    from net.tactic import heads as HD
    from net.tactic import orders as OR
    v = tac.view
    if v is None:
        return None
    view = v["view"]
    fx = view.fx
    given = torch.where(v["new_attack"], fx.row_of_slot(v["tgt"]), torch.full_like(v["tgt"], -1))
    x = HD.net_inputs(view)
    wi = HD.walk_inputs(fx, given)
    rec = {"own": OR.own(view.order, view.ctx.prev, fx, view.now), "mt": fx.mt, "cols": x["cols"],
           "pair": wi["pair"], "slot": fx.slot, "head": HD.head_free(fx), "open": wi["open"], "skill": v["skill"],
           "tgt": v["tgt"], "side": v["side"], "my": v["my"], "new": v["new_attack"],
           "own3": OR.own(view.order, view.ctx.prev, fx, view.now, approach=True), "s2": CL.side_rows(fx),
           "sx": HD.side_feats(fx), "approach": v.get("approach", torch.zeros_like(v["skill"]))}
    inp = getattr(view, "inp", None)
    if isinstance(inp, dict) and "rows" in inp:
        rec["rows"], rec["mask"] = inp["rows"], inp["mask"]
    return rec


def _frame0(units, own):
    """The unit level's frames before the first tick: each unit's slot of the rows where it stands (stage0/battle.UnitSide:
    config stage0 general enemy_row_m x enemy_rank_m)."""
    from net.stage0 import battle as SB
    from net.stage0 import cfg as scfg
    g = scfg()["general"]
    u = units.setup.st.u
    B, N = own.shape
    dev = own.device
    units.area = {"x": u["x"].clone(), "z": u["z"].clone(), "b": u["b"].clone(),
                  "front": torch.full((B, N), float(g[SB.FRAME_ROW[0]]), device=dev),
                  "depth": torch.full((B, N), float(g[SB.FRAME_ROW[1]]), device=dev),
                  "sb": u["b"].clone(), "sw": torch.zeros((B, N), device=dev), "on": own.clone()}


def group_mirror(side, ls):
    """Mode group, after the lord script's decision: its drop cleared in the common store (tactic/side.Side.lord_drop),
    his step-out (busy: his group's mask empty), its post his group's zone at the next tick (Side.posts)."""
    dev = side.tac.tgt.device
    one = torch.ones(1, dtype=torch.bool, device=dev)
    if ls.drop is not None:
        side.lord_drop(one, ls.drop)
    side.busy = torch.tensor([ls.step is not None or bool(ls.out)], device=dev)
    if ls.last_post is not None and ls.heading is not None:
        f = lambda v: torch.tensor([float(v)], device=dev)                       # noqa: E731
        side.posts(f(ls.last_post[0]), f(ls.last_post[1]), f(ls.heading), one)


class TacticChain:
    """Our side in the game under the trained tactic level (module doc). net: a heads.TacticNet2 (ckpt.restore of a
    tactic_v2 checkpoint); bounds 'map_half' (default) - the simulator's P.map_half, or a float / None."""
    MODE = "chain"             # the answer's 'mode chain' (exchange.orders_text): the bridge's chain rules

    def __init__(self, net, greedy=True, params=None, device="cpu", map_root=UI.MAPS, allow_flat=True, own=1,
                 hygiene=True, bounds="map_half", dump_ticks=DUMP_TICKS, tick_ms=None,
                 op_net=None, op_kind=None, op_task="hold", plans=None):
        assert own == 1, "the chain commands side 1"
        self.seer = TI.TacticSeer(map_root, device, own, params, allow_flat)
        self.P = self.seer.P
        self.bounds = self.P.map_half if bounds == "map_half" else bounds
        self.net, self.greedy, self.device, self.own, self.hygiene = net, greedy, device, own, hygiene
        self.t_every = int(tcfg()["decide_s"])
        self.dump_ticks = int(dump_ticks)
        # the engine's step the launcher asked for (BAI_TICK_MS: launch.ps1 -TickMs; None - the engine's own)
        env = tick_ms if tick_ms is not None else os.environ.get("BAI_TICK_MS")
        self.tick_ms = int(env) if env not in (None, "") else None
        self.op_arm, self.op = OPS.parse(os.environ.get("BAI_OP_SCRIPT")), None     # (off: None - no hook runs)
        self.op_net, self.op_kind, self.op_task = op_net, op_kind, op_task
        self.plans = plans if plans is not None else {}
        self.op_level, self.op_axes, self.op_next_s, self.op_notes = None, None, None, []
        self.op_last_enemy_move_s = 0.0
        self.last_seen, self.forest_mem = {}, {}
        self.forest_mem_hits, self.forest_mem_events = 0, 0
        # the lord line's lane instrument (lord_script.py; BAI_LORD_SCRIPT=T, watch.ps1 -LordScript T): our lord by fixed
        # rules; unset or empty - off, and lord_script is never imported
        arm = os.environ.get("BAI_LORD_SCRIPT") or None
        if arm not in (None, "T"):
            raise ValueError(f"BAI_LORD_SCRIPT={arm!r}: 'T' or unset")
        self.lord_arm, self.lord_script = arm, None
        from bridge.companion import lord_script as LS
        self.lord_mode = os.environ.get("BAI_LORD_MODE") or "t2"
        if self.lord_mode not in LS.MODES:
            raise ValueError(f"BAI_LORD_MODE={self.lord_mode!r}: one of {LS.MODES} or unset")
        if self.lord_mode != "t2" and arm is None:
            raise ValueError("BAI_LORD_MODE without BAI_LORD_SCRIPT=T")
        self.batch, self.parked = None, False
        self.times, self.extra = {}, None

    # -- a new battle
    def start(self, doc, r):
        from net.tactic import pin as PN
        from net.unit import scripts as SC
        dev = self.device
        self.batch = doc["batch"]
        self.names = [u["n"] for u in doc["units"]]
        self.keys = [u.get("key") or "" for u in doc["units"]]
        self.card = self.seer.card
        x, z, b, mine, hide = TS.of_raw(r, self.card, self.own)
        side = r[..., TR.I["side"]].round().long() == self.own
        by_name = torch.tensor([[n.endswith("_lord") for n in self.names]], device=r.device) & side
        hide = hide | by_name
        mine = mine & ~hide
        grp = self.lord_arm is not None and self.lord_mode == "group"
        from net.stage0 import cfg as scfg
        from net.tactic import escort as ESC
        from net.tactic import shootgrp as SG
        ranged = mine & SG.is_missile_infantry(self.card)
        env_rg = os.environ.get("BAI_RANGED_GROUP")
        rg_on = bool(scfg().get("ranged_group", False)) if env_rg in (None, "") else (env_rg != "0")
        rg = bool(ranged.any()) and rg_on
        env_eg = os.environ.get("BAI_ESCORT_GROUP")
        eg_on = True if env_eg in (None, "") else (env_eg != "0")
        escort_mask, esc_order = None, None
        eg = False
        if rg and eg_on:
            en_side = (r[..., TR.I["side"]].round().long() != self.own) & (r[..., TR.I["side"]] > 0) & (r[..., TR.I["alive"]] > 0)
            plan_b = self.plans.get(self.batch) if isinstance(self.plans, dict) else None
            plan_esc = plan_b.get("escort") if isinstance(plan_b, dict) else None
            r_sl0 = ranged[0].nonzero()[:, 0].tolist()
            h0 = torch.tensor([float(b[0, r_sl0[0]]) if r_sl0 else 0.0], device=r.device)
            escort_mask, esc_order = ESC.select_escort_mask(
                mine, ranged, en_side, self.card, names=self.names, plan_escort=plan_esc, x=x, z=z, heading=h0
            )
            eg = bool(escort_mask.any())
        self.side = TS.Side(PN.NetPlayer(self.net, greedy=self.greedy), self.hygiene, dev,
                            group=grp, ranged_group=rg, escort_group=eg).start(
                                x, z, b, mine, hide, ranged=ranged if rg else None,
                                escort=escort_mask if eg else None, escort_order=esc_order if eg else None)
        inf_m = (mine & ~ranged & ~escort_mask) if (rg and eg) else ((mine & ~ranged) if rg else mine)
        self.members = [n for i, n in enumerate(self.names) if bool(inf_m[0, i])]
        N = r.shape[1]
        self.units = GameUnits(r[..., :TR.BASE], self.keys, self.card, self.P, SC.Unit(idle_face_infantry=True),
                               targets=False, still=True, aim=True, lords=hide)
        self.units.gate = reissue.Gate(1, N, dev)
        _frame0(self.units, self.units.setup.own)
        self.hide, self.lord_held = hide, torch.zeros_like(hide)
        self.last_seen, self.forest_mem = {}, {}
        self.forest_mem_hits, self.forest_mem_events = 0, 0
        # (bridge.build --park-lords: the lords held by the game's script; 'park_enemy' - only the enemy's, ours in play)
        self.parked = doc.get("lords") == "park"
        self.next_tac = None
        self.n_ticks = 0
        men = float((r[..., TR.I["men"]] * (r[..., TR.I["alive"]] > 0)).sum())
        esc_names = [self.names[i] for i in esc_order[0]] if (eg and esc_order and 0 in esc_order) else []
        self.start_info = {"men": round(men), "mine": [n for i, n in enumerate(self.names) if bool(mine[0, i])],
                           "lord": [n for i, n in enumerate(self.names) if bool(hide[0, i])],
                           "escort": esc_names, "tick_ms": self.tick_ms}
        self.op = None if (self.op_arm is None or self.op_net is not None) else OPS.OpScript(
            self.op_arm, self.names, blocked=OPS.blocked_of(doc.get("map")))
        if self.op is not None:
            self.start_info["op"] = "holder:" + self.op_arm
        self.op_level, self.op_axes, self.op_next_s, self.op_notes = None, None, None, []
        self.op_last_enemy_move_s = 0.0
        if self.op_net is not None:
            from net.operative import lines as LN
            att = 1 if self.op_task == "destroy" else 0
            self.op_level = LN.Level(1, [att], blocked=[OPS.blocked_of(doc.get("map"))], visible=True)
            self.op_next_s = int(self.op_level.c["start_s"])
            self.start_info["op"] = f"{self.op_kind}:task={self.op_task}"
        if doc.get("lords"):
            self.start_info["lords"] = doc.get("lords")
        self.lord_script = None
        if self.lord_arm is not None:
            # (lane T: our lord in play by the script; both lords parked contradicts it - refused loudly)
            if self.parked:
                raise ValueError("BAI_LORD_SCRIPT with both lords parked (bridge.build --park-lords): our lord is the "
                                 "script's - build with --park-lords enemy or none")
            from bridge.companion import lord_script as LS
            self.lord_script = LS.LordScript(self.names, self.keys, [int(u["side"]) for u in doc["units"]],
                                             self.own, self.lord_arm, mode=self.lord_mode)
            self.start_info["lord_script"] = {"arm": self.lord_arm, "lord": self.lord_script.lord,
                                              "press": self.lord_script.press, "mode": self.lord_mode}

    FOREST_MEM_S = 25.0
    FOREST_FACE_M = 160.0

    def _update_forest_memory(self, r, sec):
        """Honest observer-side last-seen memory for enemies entering forest (vis: 1 -> 0).
        NEVER reads live hidden (x, z), NEVER sets vis=1, and expires cleanly after 25 s."""
        I = TR.I
        S = r[0]
        sec = float(sec)
        N = S.shape[0]
        for i in range(N):
            sd = int(round(float(S[i, I["side"]].item())))
            if sd <= 0 or sd == self.own:
                continue
            vis = float(S[i, I["vis"]].item()) > 0.0
            alive = float(S[i, I["alive"]].item()) > 0.0
            routing = float(S[i, I["r"]].item()) > 0.0
            if vis:
                self.forest_mem.pop(i, None)
                if alive and not routing:
                    self.last_seen[i] = (float(S[i, I["x"]].item()), float(S[i, I["z"]].item()), sec)
                else:
                    self.last_seen.pop(i, None)
            else:
                # Never inspect live hidden coordinates: only freeze the last VISIBLE (x, z, t_seen)!
                if i in self.last_seen and i not in self.forest_mem:
                    self.forest_mem[i] = self.last_seen[i]
                    self.forest_mem_events += 1
                if i in self.forest_mem:
                    dt = sec - self.forest_mem[i][2]
                    if max(0.0, 1.0 - dt / self.FOREST_MEM_S) <= 0.0:
                        self.forest_mem.pop(i, None)
                        self.last_seen.pop(i, None)

    def _forest_face(self, r, sec):
        """[1, N] float bearing (deg, -1.0 when none) toward nearest active last-seen forest-entry point
        within 160 m for eligible flank infantry & G3 escort units."""
        import math
        N = r.shape[1]
        ff = torch.full((1, N), -1.0, dtype=torch.float32, device=r.device)
        if not self.forest_mem:
            return ff
        I = TR.I
        S = r[0]
        sec = float(sec)
        pts = [(fx, fz, t0) for (fx, fz, t0) in self.forest_mem.values()
               if max(0.0, 1.0 - (sec - t0) / self.FOREST_MEM_S) > 0.0]
        if not pts:
            return ff
        # Eligible flankers: G3 escort units + outermost left/right G0 infantry units (up to 2 per wing)
        elig = set()
        if getattr(self.side, "escort", None) is not None:
            elig.update(self.side.escort[0].nonzero()[:, 0].tolist())
        inf_sl = [i for i in self.side.mine[0].nonzero()[:, 0].tolist()
                  if float(S[i, I["alive"]].item()) > 0.0 and not (float(S[i, I["r"]].item()) > 0.0)]
        if inf_sl:
            tac = self.side.tac
            if tac is not None and bool(tac.fr_on[0].any()):
                inf_sl.sort(key=lambda i: float(tac.fr["s"][0, i].item()))
            else:
                inf_sl.sort(key=lambda i: float(S[i, I["x"]].item()))
            elig.update(inf_sl[:2])
            elig.update(inf_sl[-2:])
        hit_any = False
        for i in elig:
            if float(S[i, I["alive"]].item()) <= 0.0 or float(S[i, I["r"]].item()) > 0.0 or float(S[i, I["m"]].item()) > 0.0:
                continue
            ux, uz = float(S[i, I["x"]].item()), float(S[i, I["z"]].item())
            best_d, best_p = self.FOREST_FACE_M + 1.0, None
            for fx, fz, _ in pts:
                d = math.hypot(fx - ux, fz - uz)
                if d < best_d:
                    best_d, best_p = d, (fx, fz)
            if best_p is not None and best_d <= self.FOREST_FACE_M:
                ff[0, i] = math.degrees(math.atan2(best_p[0] - ux, best_p[1] - uz)) % 360.0
                hit_any = True
        if hit_any:
            self.forest_mem_hits += 1
        return ff

    def script_second(self, raw_u, sec=0.0, forest_face=None):
        """lower.Units.second's script branch on the unit level's raw [1, N, RAW] at battle second sec -> (the gated
        orders, inside)."""
        I = V.I
        u = self.units
        own = u.setup.own
        ar = {k: u.area[k] for k in ("x", "z", "b", "front", "depth")}
        inside = Dc.signed_dist(raw_u[..., I["x"]], raw_u[..., I["z"]], ar) >= 0
        u.arrived = u.arrived | (inside & own)
        live = own & (raw_u[..., I["alive"]] > 0) & ~(raw_u[..., I["r"]] > 0)
        # (lower.Units.second's script order and MOVE clock - one code: Units.script_order / note_sent)
        now = torch.full_like(u.born, float(sec))
        ord_u = u.script_order(raw_u, ar, now)
        if forest_face is not None:
            ord_u["forest_face"] = forest_face
        intended = u.net.intend(raw_u, ord_u, live)
        u.note_sent(intended, live, now)
        intended = u.gate.apply(intended, live)
        u.intended = intended
        return intended, inside

    @torch.no_grad()
    def _step_op_net(self, r, sec):
        """Trained operative O0-1 / O0-2 / O0-3 / O0-4 step (every 15 s from start_s=30 s, exact parity with O4Side):
        runs lines.Level.facts + enrich_facts_o{2,3,4} + observe_o{1,2,3,4} -> op_net argmax -> applies LS / LM / LR
        to self.side (and self.units), returning optional lord MOVE dict when not in lord group mode."""
        if self.op_level is None or self.op_next_s is None or sec < self.op_next_s:
            return {}
        t_op = time.perf_counter()
        c = self.op_level.c
        while self.op_next_s <= sec:
            self.op_next_s += int(c["decide_s"])
        f = self.op_level.facts(self.side, r, self.card, 0, sec)
        if f is None:
            self.times["op_ms"] = (time.perf_counter() - t_op) * 1000
            self.op_notes.append({"sec": float(sec), "kind": self.op_kind, "ptr": None, "reason": "unseen"})
            return {}
        from net.operative import heads as HD
        from net.operative import o2_assault as O2
        from net.operative import o3_standoff as O3
        from net.operative import o4_outranged as O4
        if self.op_axes is None:
            self.op_axes = HD.axes_of(r, self.bounds)
        order = self.op_level.order[0]
        if self.op_kind == O4.KIND_O4:
            f_en = O4.enrich_facts_o4(self.op_level, self.side, r, self.card, 0, f)
            obs = O4.observe_o4(r, self.card, f_en, order, sec, self.op_axes)
            cands = O4.CANDIDATES_O4
        elif self.op_kind == O3.KIND_O3:
            f_en = O3.enrich_facts_o3(self.op_level, self.side, r, self.card, 0, f)
            obs = O3.observe_o3(r, self.card, f_en, order, sec, self.op_axes)
            cands = O3.CANDIDATES_O3
        elif self.op_kind == O2.KIND_O2:
            f_en = O2.enrich_facts_o2(self.op_level, self.side, r, self.card, 0, f)
            obs = O2.observe_o2(r, self.card, f_en, order, sec, self.op_axes)
            cands = O2.CANDIDATES_O2
        else:
            f_en = f
            obs = HD.observe(r, self.card, f_en, order, sec, self.op_axes)
            cands = HD.CANDIDATES
        lg = self.op_net(HD.stack([obs]))[0]
        k = int(lg.argmax().item())
        ptr = None if k == 0 else cands[k]
        # Endgame ranged-only breakout: when main melee is won (had_contact, ranged-dominated or outranged with <=2
        # enemy melee left, <=1 own G0 melee) and surviving enemy shooters/artillery sit outside our return fire,
        # commit cleanly to LM whenever LM is legal (not lm_same & not lm_locked_o4), and do not melee-mask LM!
        endgame_ok = (
            self.op_kind == O4.KIND_O4
            and bool(f_en.get("endgame_ranged_only", False))
            and int(f_en.get("own_melee_count", 99)) <= 1
            and int(f_en.get("enemy_melee_count", 99)) <= 2
        )
        comes_ms = float(c.get("comes_ms", 1.2))
        if (
            endgame_ok
            and ptr in (None, "LR", "LS")
            and not bool(f_en.get("comer", False))
            and float(f_en.get("e_close_max", 0.0)) < comes_ms
            and bool(obs["legal"][O4.CANDIDATES_O4.index("LM")].item())
        ):
            ptr = "LM"
        # Never retreat backwards into a map corner on post-contact LR while outranged: switch to LM forward instead!
        had_contact_pre = bool(getattr(self.op_level, "had_contact", [False])[0])
        if ptr == "LR" and had_contact_pre and "lr" in f_en and "fc" in f_en:
            import math as _math
            _fc = f_en["fc"]
            _ec = _fc["Ec"]
            _c0 = _fc["C"]
            _lr = f_en["lr"]
            _d_now = _math.hypot(float(_c0[0]) - float(_ec[0]), float(_c0[1]) - float(_ec[1]))
            _d_lr = _math.hypot(float(_lr[0]) - float(_ec[0]), float(_lr[1]) - float(_ec[1]))
            if _d_lr > _d_now + 15.0:
                if (
                    self.op_kind == O4.KIND_O4
                    and bool(obs["legal"][O4.CANDIDATES_O4.index("LM")].item())
                    and not bool(f_en.get("comer", False))
                ):
                    ptr = "LM"
                else:
                    ptr = None
        allow_endgame_lm = (ptr == "LM") and endgame_ok
        masked = (ptr is not None) and bool(f_en["melee"]) and (not allow_endgame_lm)
        if masked:
            ptr = None
        # Confirm enemy has been continuously stationary (>= 25 s without closing >= 1.0 m/s) before opening LR/LS
        # from deploy when defending, so we don't march downhill off high ground on a brief AI redeploy pause!
        cur_ord_pre = self.op_level.order[0]
        had_contact = bool(getattr(self.op_level, "had_contact", [False])[0])
        defer_opening = False
        if (
            ptr in ("LR", "LS")
            and self.op_task != "destroy"
            and not had_contact
            and cur_ord_pre is not None
            and cur_ord_pre.get("ptr") == "deploy"
            and (float(sec) - float(self.op_last_enemy_move_s)) < 25.0
        ):
            ptr = None
            defer_opening = True
        if ptr is not None:
            self.op_level.apply(self.side, r, 0, ptr, f_en, self.units, sec)
        # Combined-arms LM shooter escort: advance Group 2 shooters behind infantry (including during melee!)
        ranged_followed = False
        cur_ord = self.op_level.order[0]
        if cur_ord is not None and cur_ord.get("ptr") == "LM":
            self.op_level.geo.blocked = self.op_level.blocked[0]
            ranged_followed = self.op_level.geo.follow_ranged_on_lm(
                self.side, r, self.card, 0, self.units,
                own_rng=float(f_en.get("own_max_range", 0.0)),
                visible=self.op_level.visible,
            )
        lord = {}
        if not (self.lord_script is not None and self.lord_mode == "group"):
            lp = self.op_level.lord(self.side, r, 0, f_en)
            if lp is not None and lp[0] == "move":
                lord[0] = (lp[1], lp[2], lp[3])
        op_ms = (time.perf_counter() - t_op) * 1000
        self.times["op_ms"] = op_ms
        cur = self.op_level.order[0]
        d_bat = f_en.get("d_battery", float("inf"))
        self.op_notes.append({
            "sec": float(sec), "kind": self.op_kind, "ptr": ptr or "KEEP", "masked": masked,
            "defer_open": defer_opening, "ranged_follow": ranged_followed,
            "gap": round(float(f_en["gap"]), 1), "e_close_max": round(float(f_en["e_close_max"]), 2),
            "own_rs": round(float(f_en.get("own_ranged_share", 0.0)), 3),
            "enemy_rs": round(float(f_en.get("enemy_ranged_share_all", f_en.get("enemy_ranged_share", 0.0))), 3),
            "enemy_rs_all": round(float(f_en.get("enemy_ranged_share_all", f_en.get("enemy_ranged_share", 0.0))), 3),
            "own_m_n": int(f_en.get("own_melee_count", 0)),
            "en_m_n": int(f_en.get("enemy_melee_count", 0)),
            "own_rng": round(float(f_en.get("own_max_range", 0.0)), 1),
            "en_rng": round(float(f_en.get("enemy_max_range", 0.0)), 1),
            "d_battery": None if (d_bat is None or d_bat == float("inf")) else round(float(d_bat), 1),
            "outranged": bool(O4.is_outranged(f_en)),
            "endgame_ro": bool(f_en.get("endgame_ranged_only", False)),
            "d_zone_lm": round(float(f_en.get("d_zone_lm", 0.0)), 1),
            "zone": [round(float(v), 1) for v in cur["zone"]],
            "op_ms": round(op_ms, 2),
        })
        return lord

    @torch.no_grad()
    def step(self, r, sec):
        """One second on the raw state r [1, N, RAW] at battle second sec -> (the orders to the game, the script's gated
        orders, the tick's record or None)."""
        from net.tactic import escort as ESC
        t2 = time.perf_counter()
        # Honest observer-side forest memory update BEFORE any row hiding
        self._update_forest_memory(r, sec)
        # Latch main-line (G0) melee contact and track enemy approach motion on every 1s step
        if self.op_level is not None:
            if not hasattr(self.op_level, "had_contact"):
                self.op_level.had_contact = [False]
            S0 = r[0]
            g0_st = self.side.mine[0] & (S0[:, TR.I["alive"]] > 0) & ~(S0[:, TR.I["r"]] > 0)
            if bool((g0_st & (S0[:, TR.I["m"]] > 0)).any()):
                self.op_level.had_contact[0] = True
                self.op_last_enemy_move_s = float(sec)
            elif bool(g0_st.any()):
                en_vis = (
                    (S0[:, TR.I["side"]].round().long() != self.own)
                    & (S0[:, TR.I["side"]] > 0)
                    & (S0[:, TR.I["alive"]] > 0)
                    & ~(S0[:, TR.I["r"]] > 0)
                    & (S0[:, TR.I["vis"]] > 0)
                )
                if bool(en_vis.any()):
                    cx0 = S0[g0_st, TR.I["x"]].mean()
                    cz0 = S0[g0_st, TR.I["z"]].mean()
                    tx = cx0 - S0[en_vis, TR.I["x"]]
                    tz = cz0 - S0[en_vis, TR.I["z"]]
                    tn = torch.sqrt(tx * tx + tz * tz).clamp(min=1e-6)
                    closing = (S0[en_vis, TR.I["vx"]] * tx + S0[en_vis, TR.I["vz"]] * tz) / tn
                    if float(closing.max().item()) >= 1.0:
                        self.op_last_enemy_move_s = float(sec)
        rec = None
        if self.next_tac is None:
            self.next_tac = sec
        if sec >= self.next_tac:
            tac = self.side.tick(r, self.card, self.bounds, now=float(sec))
            self.units.write(tac)
            ESC.apply_escort_facing(self.side, self.units)
            rec = tick_record(tac)
            self.n_ticks += 1
            while self.next_tac <= sec:
                self.next_tac += self.t_every
        elif self.side.escort_group and self.side.escort is not None and self.side.applied:
            # 1s fast-threat reaction for G3 escort (reissue.Gate prevents order spam)
            ESC.tick_escort(self.side, r, self.card, now=float(sec))
            self.units.write(self.side.tac)
            ESC.apply_escort_facing(self.side, self.units)
        t3 = time.perf_counter()
        self.times["tac_ms"] = (t3 - t2) * 1000
        if self.op_net is not None:
            lord = self._step_op_net(r, float(sec))
        else:
            lord = self.op.step(self.side, r, self.card, float(sec), self.units) if self.op is not None else {}
        t4 = time.perf_counter()
        raw_u = r[..., :TR.BASE].clone()
        raw_u[..., V.I["leash"]] = 0.0                  # (no leash under the script)
        ff = self._forest_face(r, sec)
        intended, inside = self.script_second(raw_u, float(sec), forest_face=ff)
        # the lord: hold once, then keep (the simulator merges a hold over the hidden lord every step)
        first = self.hide & ~self.lord_held
        out = O.merge(intended, O.hold(1, r.shape[1], r.device), first)
        later = self.hide & self.lord_held
        out.kind = torch.where(later, torch.full_like(out.kind, O.KEEP), out.kind)
        self.lord_held = self.lord_held | self.hide
        if lord and not self.parked:                    # (plan `holder` / op_net: the lord's MOVE behind the moved zone)
            out = OPS.OpScript.lord_orders(out, self.hide, lord)
        if self.side.ranged_group and self.side.ranged is not None and bool(self.side.ranged.any()):
            from net.tactic import shootgrp as SG
            own_all = self.side.mine | self.side.ranged | self.hide
            if getattr(self.side, "escort", None) is not None:
                own_all = own_all | self.side.escort
            out = SG.apply_blast_stop(out, r, self.card, self.side.ranged, own_all, tac=self.side.tac)
        self.inside, self.sec, self.raw_u = inside, sec, raw_u
        self.times["unit_ms"] = (time.perf_counter() - t4) * 1000
        return out, intended, rec

    @torch.no_grad()
    def decide(self, doc):
        """-> (orders list, think ms, abilities []) for one state document (loop.Seat's decide)."""
        t0 = time.perf_counter()
        self.times = {}
        r = self.seer.raw(doc)
        new = doc["batch"] != self.batch
        if new:
            self.start(doc, r)
        self.times["raw_ms"] = (time.perf_counter() - t0) * 1000
        sec = int(round(float(doc.get("t", 0)) / 1000.0))
        grp = self.lord_script is not None and self.lord_mode == "group"
        if grp and (self.next_tac is None or sec >= self.next_tac):
            # (mode group: his group's zone at this tick - the post of this second, the script's state kept)
            cmd, eng = self._lord_command(r)
            post, h = self.lord_script.peek_post(doc, cmd=cmd, engaged=eng, members=self.members)
            if post is not None and h is not None:
                f = lambda v: torch.tensor([float(v)], device=r.device)                   # noqa: E731
                self.side.posts(f(post[0]), f(post[1]), f(h), torch.ones(1, dtype=torch.bool, device=r.device))
        o, _, rec = self.step(r, sec)
        col = lambda f: getattr(o, f)[0].cpu().numpy()        # noqa: E731
        side = [int(u["side"]) for u in doc["units"]]
        hf = None if o.hold_fire is None else o.hold_fire[0].cpu().numpy()
        out = exchange.orders_list(self.names, side, col("kind"), col("x"), col("z"), col("target"), col("run"),
                                   own=self.own, face=col("face"), width=col("width"), hold_fire=hf)
        I = V.I
        ctrl = {n for i, n in enumerate(self.names)
                if side[i] == self.own and float(self.raw_u[0, i, I["alive"]]) > 0
                and not float(self.raw_u[0, i, I["r"]]) > 0 and not (self.parked and bool(self.hide[0, i]))}
        uses = []
        if self.lord_script is not None:
            # (lord_script.py) the lord's line replaced by the script's (after the Gate); its button as an `ability`
            # line; what the reply does not carry (a lord marked out) is not cached as sent (commit)
            if self.lord_mode == "group":
                self.side.second(r, self.card)     # (the contact latched, the command checked: Side.second)
            cmd, eng = self._lord_command(r)
            lo, uses = self.lord_script.decide(doc, [x for x in out if x["unit"] in ctrl], cmd=cmd, engaged=eng,
                                               members=self.members if self.lord_mode == "group" else None)
            self._lord_mirror()
            out = [dict(lo) if x["unit"] == self.lord_script.lord else x for x in out]
            delivered = self.lord_script.lord in ctrl
            self.lord_script.commit(delivered)
            if not delivered:
                uses = []
        for x in out:
            if x["unit"] not in ctrl:
                x["out"] = True
        self.extra = self._extra(doc, rec, new)
        if self.lord_script is not None:
            self.extra["lord"] = self.lord_script.note
        return out, (time.perf_counter() - t0) * 1000, uses

    def _lord_command(self, r):
        """Mode group: (the level's lord target by name or None, net/unit/lord.engaged_of on this raw) - else (None,
        None)."""
        if self.lord_mode != "group":
            return None, None
        from net.unit import lord as LD
        li = torch.tensor([self.names.index(self.lord_script.lord)], device=r.device)
        eng = bool(LD.engaged_of(r[..., :TR.BASE], li, self.own)[0])
        t = int(self.side.lord_cmd()[0])
        return (self.names[t] if 0 <= t < len(self.names) else None), eng

    def _lord_mirror(self):
        """Mode group: mirror the script's drop, busy flag and post into Side."""
        if self.lord_mode == "group":
            group_mirror(self.side, self.lord_script)

    # -- the log
    def _name(self, i):
        i = int(i)
        return self.names[i] if 0 <= i < len(self.names) else None

    def _extra(self, doc, rec, new):
        row = {"sec": self.sec, "tick_ms": self.tick_ms, "ms": {k: round(v, 2) for k, v in self.times.items()}}
        if new:
            row["start"] = self.start_info
        if self.forest_mem or self.forest_mem_hits:
            row["forest_mem"] = {"active": len(self.forest_mem), "hits": self.forest_mem_hits,
                                 "events": self.forest_mem_events}
        if getattr(self, "op_notes", None):
            row["op"], self.op_notes = self.op_notes, []
        elif getattr(self, "op", None) is not None and self.op.notes:
            row["op"] = self.op.pop_notes()
        if self.n_ticks <= self.dump_ticks:
            row["doc"] = doc               # (every second's: the replay's velocities need the documents between ticks)
        if rec is None:
            return row
        my = rec["my"][0].tolist()
        head = rec["head"][0].tolist()
        o = self.side.tac.orders_of()
        own = self.units.setup.own[0]
        tac = {"tick": self.n_ticks - 1,
               "head_free": [self._name(i) for i, h in zip(my, head) if h and i >= 0],
               "attacks": [[self._name(i), self._name(t)] for i, t, n in
                           zip(my, rec["tgt"][0].tolist(), rec["new"][0].tolist()) if n and i >= 0],
               "in_force": {self.names[i]: [int(o["skill"][0, i]), self._name(o["tgt"][0, i])]
                            for i in range(len(self.names)) if bool(o["on"][0, i]) and bool(own[i])}}
        row["tactic"] = tac
        if self.n_ticks <= self.dump_ticks:
            row["dump"] = {k: v[0].tolist() if v.dtype != torch.bool else v[0].int().tolist()
                           for k, v in rec.items()}
        return row

    def log_extra(self):
        return self.extra

    @staticmethod
    def describe_extra(row):
        """The console line of a decision's tactic fields (loop.answer)."""
        ms = row["ms"]
        op_part = f" op {ms['op_ms']:.0f}" if "op_ms" in ms else ""
        line = (f"  tactic sec {row['sec']}: raw {ms.get('raw_ms', 0):.0f}{op_part} tac {ms.get('tac_ms', 0):.0f} "
                f"unit {ms.get('unit_ms', 0):.0f} ms, tick_ms {row['tick_ms'] or 'engine'}")
        t = row.get("tactic")
        if t is not None:
            line += (f" | tick {t['tick']} head-free {len(t['head_free'])}, attacks "
                     + (", ".join(f"{a} -> {b}" for a, b in t["attacks"]) or "none"))
        ops = row.get("op")
        if ops:
            last = ops[-1]
            if "ptr" in last:
                line += f" | op {last['kind']} -> {last['ptr']} (gap {last.get('gap', '?')}m)"
        return line
