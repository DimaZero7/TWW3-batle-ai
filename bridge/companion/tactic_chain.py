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
DOC_EVERY_S = 5          # after dump_ticks, continue dumping compact state doc every 5 s (exact 15s/30s B1/O1 deltas)
DOC_MAX_S = 600          # cap full-battle periodic doc dumps at 600 s to keep companion.jsonl compact


def tick_record(tac):
    """{own, mt, cols, pair, slot, head, open, skill, tgt, side, my, new, rows, mask; own3, s2, sx, approach} of the
    level's last tick (lower.Tacticians.view): own() of the orders in force, ticks in melee, D2's columns, the walk's
    pair numbers and open masks, the head-free mask, the outputs (tgt a unit index), my slots (unit indexes), the new
    attacks, the input rows and their mask; drill T0-2's own() of 19, the S2 row columns, the side head's columns
    (heads.side_feats) and the approach after the masks. The simulator's side and the companion read it alike (the
    contract case)."""
    from net.tactic import chase as CH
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
    w0 = OR.Walk(fx)
    rec = {"own": OR.own(view.order, view.ctx.prev, fx, view.now), "mt": fx.mt, "cols": x["cols"],
           "pair": wi["pair"], "slot": fx.slot, "head": HD.head_free(fx),
           "head_legacy": HD.head_free_legacy(fx), "head_chase": HD.head_free_chase(fx),
           "open": wi["open"], "open_chase": torch.stack([w0.open_chase(g) for g in range(fx.G)], 1),
           "skill": v["skill"], "tgt": v["tgt"], "side": v["side"], "my": v["my"], "new": v["new_attack"],
           "chase": v.get("chase", torch.zeros_like(v["skill"], dtype=torch.bool)),
           "edge_k": CH.edge_distance_of_view(view),
           "sv": CH.strategic_value_from_rows(view.rr["rows"], mask=fx.mask),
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
        self.battle_plan, self._plan_opening_ptr = None, None
        self.o1_tracker, self.o1_crest_xy, self.o1_last_m, self.o1_last_m_t = None, None, 0, 0.0
        self._last_doc = None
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
        plan_b = self.plans.get(self.batch) if isinstance(self.plans, dict) else None
        self.battle_plan = plan_b if (isinstance(plan_b, dict) and "doctrine" in plan_b) else None
        if rg and eg_on:
            en_side = (r[..., TR.I["side"]].round().long() != self.own) & (r[..., TR.I["side"]] > 0) & (r[..., TR.I["alive"]] > 0)
            plan_esc = plan_b.get("escort") if isinstance(plan_b, dict) else None
            r_sl0 = ranged[0].nonzero()[:, 0].tolist()
            h0 = torch.tensor([float(b[0, r_sl0[0]]) if r_sl0 else 0.0], device=r.device)
            escort_mask, esc_order = ESC.select_escort_mask(
                mine, ranged, en_side, self.card, names=self.names, plan_escort=plan_esc, x=x, z=z, heading=h0
            )
            eg = bool(escort_mask.any())
        env_ctx = os.environ.get("BAI_CONTEXTUAL_OPEN")
        ctx_open = bool(getattr(self.net, "contextual_open", False)) if env_ctx in (None, "") else (env_ctx != "0")
        env_lr = os.environ.get("BAI_LORD_RESCUE_OPEN")
        lr_open = bool(getattr(self.net, "lord_rescue_open", False)) if env_lr in (None, "") else (env_lr != "0")
        env_pos = os.environ.get("BAI_POS_REPOSITION_OPEN")
        pos_open = bool(getattr(self.net, "pos_reposition_open", False)) if env_pos in (None, "") else (env_pos != "0")
        self.side = TS.Side(PN.NetPlayer(self.net, greedy=self.greedy), self.hygiene, dev,
                            group=grp, ranged_group=rg, escort_group=eg, shooter_reeval=True, shooter_calm=True,
                            contextual_open=ctx_open, lord_rescue_open=lr_open, pos_reposition_open=pos_open).start(
                                x, z, b, mine, hide, ranged=ranged if rg else None,
                                escort=escort_mask if eg else None, escort_order=esc_order if eg else None)
        inf_m = (mine & ~ranged & ~escort_mask) if (rg and eg) else ((mine & ~ranged) if rg else mine)
        self.members = [n for i, n in enumerate(self.names) if bool(inf_m[0, i])]
        N = r.shape[1]
        self.units = GameUnits(r[..., :TR.BASE], self.keys, self.card, self.P,
                               SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True),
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
        self._plan_opening_ptr = None
        self._unseen_search_t = -1e9
        if self.battle_plan is not None:
            self.start_info["battle_plan"] = self.battle_plan
        if self.op_net is not None:
            from net.operative import lines as LN
            from net.operative import nav as NAV
            from net.operative import o1_branch as O1B
            att = 1 if self.op_task == "destroy" else 0
            nav_map = NAV.load_nav_map(doc.get("map"))
            self.op_level = LN.Level(1, [att], blocked=[OPS.blocked_of(doc.get("map"))], visible=True, nav=[nav_map])
            self.side.tac._pos_nav = self.op_level.nav
            init_ptr = (self.battle_plan or {}).get("initial_op_ptr", "KEEP")
            if self.op_kind == O1B.KIND_O1_BRANCH:
                self.o1_tracker = O1B.O1Tracker()
                self.o1_last_m = 0
                self.o1_last_m_t = 0.0
                cxy_bp = (self.battle_plan or {}).get("crest_xy")
                if isinstance(cxy_bp, (list, tuple)) and len(cxy_bp) >= 2:
                    self.o1_crest_xy = (float(cxy_bp[0]), float(cxy_bp[1]))
                else:
                    oz_doc = doc.get("zones", {}).get("own") if isinstance(doc.get("zones"), dict) else None
                    own_xy = (
                        (float(x[0, mine[0]].mean().item()), float(z[0, mine[0]].mean().item()))
                        if bool(mine[0].any().item()) else None
                    )
                    self.o1_crest_xy = O1B.find_best_crest_xy(
                        doc.get("map"), own_zone=oz_doc, n_units=max(len(self.members), 1), own_xy=own_xy
                    )
                self.op_next_s = 0 if init_ptr in ("LR", "LS", "LM") else 10
                self._plan_opening_ptr = str(init_ptr) if init_ptr in ("LR", "LS", "LM") else None
                self.start_info["crest_xy"] = list(self.o1_crest_xy) if self.o1_crest_xy is not None else None
            elif init_ptr in ("LR", "LS", "LM"):
                # BattlePlan t=0 coherence: execute opening phase immediately at t=0..5s (0s AFK!)
                self.op_next_s = 0
                self._plan_opening_ptr = str(init_ptr)
            else:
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
    def _step_op_o1(self, r, sec):
        """Step 2 O1 compact 82-dim Operative (`operative_o1_branch_v1`):
        O1 network makes ALL maneuver decisions directly with ZERO `outranged_override` or script overrides!
        Only pure physical safety hygiene applies: melee lock, map-bounds clamp (inside opside._apply),
        and no-backwards-drag on forward maneuvers (ADVANCE_MIDRANGE / ASSAULT_FRONT / PRESS_BATTERY)."""
        import math as _math
        from net.operative import o1_branch as O1B
        from net.operative import o4_outranged as O4
        from net.strategist import deploy as SDP
        from net.common import battle_plan as BP

        t_op = time.perf_counter()
        plan_doctrine = (self.battle_plan or {}).get("doctrine") or "HOLD_CREST"
        crest_xy = self.o1_crest_xy
        opening_pending = self._plan_opening_ptr is not None and sec <= 10.0
        f = self.op_level.facts(self.side, r, self.card, 0, sec)
        if f is None:
            if opening_pending and sec < 10.0:
                self.op_next_s = int(sec) + 1
            else:
                self._plan_opening_ptr = None
                while self.op_next_s <= sec:
                    self.op_next_s += 10
            # Attacker unseen-enemy anti-stall (v9): when we are attacking (task=='destroy') and all
            # defending enemies are hidden behind terrain/LoS (f is None), advance cohesively toward
            # the opposing deployment side every 30s until an enemy becomes visible (defenders KEEP).
            unseen_exec = "KEEP"
            unseen_reason = "unseen"
            if (
                self.op_task == "destroy"
                and float(sec) >= 10.0
                and (float(sec) - float(getattr(self, "_unseen_search_t", -1e9))) >= 30.0
                and self.side.tac is not None
            ):
                from net.tactic import decide as _DC
                from net.strategist import s1_branch as _S1B
                tac = self.side.tac
                I = TR.I
                S0 = r[0]
                ok0 = (S0[:, I["alive"]] > 0) & ~(S0[:, I["r"]] > 0) & ~(S0[:, I["s"]] > 0)
                g0_ok = tac.mine[0] & ok0
                if bool(g0_ok.any().item()):
                    gx = float(S0[g0_ok, I["x"]].float().mean().item())
                    gz = float(S0[g0_ok, I["z"]].float().mean().item())
                    nav_m = self.op_level.nav[0] if hasattr(self.op_level, "nav") else None
                    # Aim toward opposing map zone center (or along current G0 heading if flat/unknown)
                    tx_goal, tz_goal = None, None
                    mp_doc = (self._last_doc or {}).get("map") if isinstance(self._last_doc, dict) else None
                    if mp_doc and mp_doc != "flat":
                        try:
                            from net.operative import nav as _NAV
                            fld = _NAV._find_map_folder(str(mp_doc))
                            if fld is not None:
                                za, zb = _S1B.map_zones(fld.name)
                                da = _math.hypot(gx - float(za["x"]), gz - float(za["z"]))
                                db = _math.hypot(gx - float(zb["x"]), gz - float(zb["z"]))
                                opp = zb if da < db else za
                                tx_goal, tz_goal = float(opp["x"]), float(opp["z"])
                        except Exception:
                            tx_goal = None
                    if tx_goal is not None:
                        dx_s, dz_s = tx_goal - gx, tz_goal - gz
                        dist_s = _math.hypot(dx_s, dz_s)
                        if dist_s > 1e-3:
                            ux_s, uz_s = dx_s / dist_s, dz_s / dist_s
                            step_m = min(140.0, max(60.0, dist_s))
                            search_h = _math.degrees(_math.atan2(ux_s, uz_s)) % 360.0
                        else:
                            search_h = float(tac.heading[0].item()) % 360.0
                            ux_s, uz_s = _math.sin(_math.radians(search_h)), _math.cos(_math.radians(search_h))
                            step_m = 100.0
                    else:
                        search_h = float(tac.heading[0].item()) % 360.0
                        ux_s, uz_s = _math.sin(_math.radians(search_h)), _math.cos(_math.radians(search_h))
                        step_m = 120.0
                    tx = gx + ux_s * step_m
                    tz = gz + uz_s * step_m
                    if nav_m is not None:
                        tx, tz = nav_m.clamp_xy(tx, tz, margin=60.0)
                    geo = self.op_level.geo
                    geo.blocked = self.op_level.blocked[0]
                    geo.nav = nav_m
                    geo._apply(
                        self.side, r, 0, (tx, tz, search_h), self.units, None,
                        verb=_DC.VERBS.index("hold"),
                        allow_ranged_retire=False,
                        preserve_g2_world_slots=False,
                    )
                    self._unseen_search_t = float(sec)
                    unseen_exec = "LM"
                    unseen_reason = "unseen_attacker_advance"
            self.times["op_ms"] = (time.perf_counter() - t_op) * 1000
            self.op_notes.append({
                "sec": float(sec), "kind": self.op_kind, "net_ptr": "KEEP", "exec_ptr": unseen_exec, "ptr": unseen_exec,
                "o1_maneuver": "ASSAULT_FRONT" if unseen_exec == "LM" else "KEEP",
                "o1_net_maneuver": "KEEP", "plan_doctrine": plan_doctrine,
                "crest_xy": list(crest_xy) if crest_xy is not None else None,
                "reason": unseen_reason, "outr_override": False,
            })
            return {}
        while self.op_next_s <= sec:
            self.op_next_s += 10

        had_contact = bool(getattr(self.op_level, "had_contact", [False])[0]) or (
            self.o1_tracker is not None and self.o1_tracker.contact_start_sec is not None
        )
        nav_map = self.op_level.nav[0] if hasattr(self.op_level, "nav") else None
        if self._last_doc is not None:
            vec, facts = O1B.extract_o1_from_live_doc(
                self._last_doc,
                self.P.units,
                sec=float(sec),
                doctrine=plan_doctrine,
                maneuver_age=max(0.0, float(sec) - float(self.o1_last_m_t)),
                had_contact=had_contact,
                crest_xy=crest_xy,
                nav_map=nav_map,
                tracker=self.o1_tracker,
            )
        else:
            # Fallback if step() is invoked directly without decide()
            I = TR.I
            S0 = r[0]
            syn_units = []
            for i in range(S0.shape[0]):
                sd = int(round(float(S0[i, I["side"]].item())))
                if sd not in (1, 2):
                    continue
                syn_units.append({
                    "n": self.names[i], "side": sd, "key": self.keys[i],
                    "x": float(S0[i, I["x"]].item()), "z": float(S0[i, I["z"]].item()),
                    "vx": float(S0[i, I["vx"]].item()), "vz": float(S0[i, I["vz"]].item()),
                    "men": float(S0[i, I["men"]].item()) * 100.0 if float(S0[i, I["alive"]].item()) > 0 else 0.0,
                    "hp": float(S0[i, I["hp"]].item()), "mp": float(S0[i, I["mp"]].item()),
                    "r": float(S0[i, I["r"]].item()) > 0, "m": float(S0[i, I["m"]].item()) > 0,
                    "fire": float(S0[i, I["fire"]].item()) > 0, "v": float(S0[i, I["vis"]].item()) > 0,
                    "a": float(S0[i, I["ammo"]].item()) * max(O1B._passport_total_ammo(self.P.units.get(self.keys[i]) or {}), 1.0),
                })
            vec, facts = O1B.extract_o1_from_live_doc(
                {"t": sec * 1000.0, "units": syn_units},
                self.P.units,
                sec=float(sec),
                doctrine=plan_doctrine,
                maneuver_age=max(0.0, float(sec) - float(self.o1_last_m_t)),
                had_contact=had_contact,
                crest_xy=crest_xy,
                nav_map=nav_map,
                tracker=self.o1_tracker,
            )

        facts["g0_melee"] = bool(f["melee"])
        g0_stand_live = f["fc"]["mem"]
        facts["g0_standing_n"] = int(g0_stand_live.sum().item())
        facts["has_free_flanker"] = bool(facts.get("has_free_flanker", True)) and O1B.has_free_flankers_on_side(self.side, r, 0)
        tac_lv = getattr(self.side, "tac", None)
        hl_lv = getattr(tac_lv, "hunt_lock", None) if tac_lv is not None else None
        if hl_lv is not None:
            I_lv = TR.I
            g0_free_lv = g0_stand_live & ~(r[0, :, I_lv["m"]] > 0)
            facts["hunt_active_n"] = int((hl_lv[0] & g0_free_lv & (tac_lv.skill[0] == 2) & (tac_lv.tgt[0] >= 0)).sum().item())
        else:
            facts["hunt_active_n"] = 0
        n_act = int(getattr(self.op_net, "n_actions", O1B.N_MANEUVERS))
        in_dim = int(getattr(self.op_net, "in_dim", O1B.O1_DIM))
        cur_ord_pre = self.op_level.order[0] if self.op_level.order else None
        active_ptr_pre = cur_ord_pre.get("ptr") if isinstance(cur_ord_pre, dict) else None
        O1B.update_g0_arrived_idle(facts, self.side.tac, 0, active_ptr_pre)
        leg = O1B.mask_o1_actions(facts, tracker=self.o1_tracker, sec=float(sec))[:n_act]
        xt = torch.tensor(vec[:in_dim][None], dtype=torch.float32, device=self.device)
        lt = torch.tensor([leg], dtype=torch.bool, device=self.device)
        act = int(self.op_net(xt, lt)[0].argmax().item())
        net_man = O1B.MANEUVERS[act]

        _man_to_ptr = {
            "KEEP": "KEEP",
            "HOLD_CREST": "LS",
            "ADVANCE_MIDRANGE": "LR",
            "ASSAULT_FRONT": "LM",
            "STOP_BRACE": "L0",
            "PRESS_BATTERY": "LR",
            "RETIRE_REVERSE": "LS",
            "ROLL_UP_FLANK": "ROLL_UP_FLANK",
            "HUNT_RANGED": "HUNT_RANGED",
        }
        net_ptr = _man_to_ptr[net_man]
        exec_man = net_man
        op_reason = "o1_net"

        # BattlePlan t=0 opening phase (from Strategist S1/S2 plan; NEVER overrides O1/O2 after t=10s!)
        f4 = O4.enrich_facts_o4(self.op_level, self.side, r, self.card, 0, f)
        g = self.op_level.geo
        g.blocked = self.op_level.blocked[0]
        g.nav = nav_map
        fc = f4["fc"]

        cur_ord_o1 = self.op_level.order[0] if self.op_level.order else None
        active_ptr_o1 = cur_ord_o1.get("ptr") if isinstance(cur_ord_o1, dict) else None
        if O1B.should_break_attacker_lr_stall(
            self.o1_tracker,
            facts,
            att=int(self.op_level.att[0]),
            active_ptr=active_ptr_o1,
            chosen_act=act,
            leg=leg,
            sec=float(sec),
            opening_pending=opening_pending,
        ):
            exec_man = "ASSAULT_FRONT"
            op_reason = "lr_stall_lm"

        ptr = None if exec_man == "KEEP" else _man_to_ptr[exec_man]
        if opening_pending:
            init_ptr = self._plan_opening_ptr
            self._plan_opening_ptr = None
            if init_ptr == "LR":
                exec_man = "ADVANCE_MIDRANGE"
                ptr = "LR"
                op_reason = f"battle_plan:{plan_doctrine}"
            elif init_ptr == "LS":
                # Keep opening LS mapped properly to RETIRE_REVERSE (LS), NEVER turn it into ASSAULT_FRONT/LM!
                exec_man = "RETIRE_REVERSE"
                ptr = "LS"
                op_reason = f"battle_plan:{plan_doctrine}"
            elif init_ptr == "LM":
                exec_man = "ASSAULT_FRONT"
                ptr = "LM"
                op_reason = f"battle_plan:{plan_doctrine}"

        # Pure physical safety hygiene ONLY: melee lock for army zone shifts (ROLL_UP_FLANK & HUNT_RANGED use ONLY unengaged flankers!)
        masked = (ptr is not None) and (exec_man not in ("ROLL_UP_FLANK", "HUNT_RANGED")) and bool(f["melee"])
        if masked:
            ptr = None
            exec_man = "KEEP"
            op_reason = "melee_masked"

        if exec_man == "ROLL_UP_FLANK" and ptr is not None:
            ok_ru = O1B.apply_roll_up_flank(self.side, r, self.card, 0, facts, self.units, sec, nav_map=nav_map)
            if ok_ru:
                self.o1_last_m = O1B.MANEUVERS.index("ROLL_UP_FLANK")
                self.o1_last_m_t = float(sec)
                if self.o1_tracker is not None:
                    self.o1_tracker.note_maneuver(7, float(sec))
            else:
                ptr = None
                exec_man = "KEEP"
                op_reason = "no_free_flankers"
        elif exec_man == "HUNT_RANGED" and ptr is not None:
            ok_hr = O1B.apply_hunt_ranged(self.side, r, self.card, 0, facts, self.units, sec, nav_map=nav_map)
            if ok_hr:
                self.o1_last_m = O1B.MANEUVERS.index("HUNT_RANGED")
                self.o1_last_m_t = float(sec)
                if self.o1_tracker is not None:
                    self.o1_tracker.note_maneuver(8, float(sec))
            else:
                ptr = None
                exec_man = "KEEP"
                op_reason = "no_hunt_pair"
        elif ptr is not None:
            # Compute target zone matching o1_branch.apply_o1_maneuver bit-for-bit
            z_target = None
            if exec_man == "ADVANCE_MIDRANGE":
                own_rng = float(facts.get("own_eff_rng", 145.0)) or 145.0
                gap_m = O1B.advance_midrange_gap_m(own_rng)
                z_target = g._line(self.side, fc, 0, gap_m, mode="LR", own_rng=own_rng)
                f4["lr"] = z_target
            elif exec_man == "ASSAULT_FRONT":
                f4.pop("lm", None)
                z_target = g._line(self.side, fc, 0, 0.0, mode="LM")
                f4["lm"] = z_target
            elif exec_man == "PRESS_BATTERY":
                bpos = facts.get("battery_pos")
                if bpos is None:
                    ptr = None
                    exec_man = "KEEP"
                    op_reason = "no_battery"
                else:
                    fc_bat = O1B._battery_fc(fc, bpos)
                    own_rng = float(facts.get("own_eff_rng", 0.0))
                    z_target = g._line(self.side, fc_bat, 0, 30.0, mode="LR", own_rng=own_rng)
                    f4["lr"] = z_target
            elif exec_man == "HOLD_CREST":
                if crest_xy is None:
                    ptr = None
                    exec_man = "KEEP"
                    op_reason = "no_crest"
                else:
                    z_target = O1B._safe_ls_zone(crest_xy, facts, back_m=0.0, nav_map=nav_map)
                    f4["ls"] = z_target
            elif exec_man == "RETIRE_REVERSE":
                if crest_xy is None:
                    ptr = None
                    exec_man = "KEEP"
                    op_reason = "no_crest"
                else:
                    z_target = O1B._safe_ls_zone(crest_xy, facts, back_m=BP.REVERSE_SLOPE_BACK_M, nav_map=nav_map)
                    f4["ls"] = z_target

            # Physical safety: shared sim+live no-backwards-drag on forward maneuvers
            cur_zone_o1 = (
                (float(self.side.tac.cx[0].item()), float(self.side.tac.cz[0].item()))
                if active_ptr_o1 in ("LM", "LR")
                else None
            )
            if ptr is not None and O1B.should_cancel_backwards(exec_man, z_target, fc, facts, cur_zone=cur_zone_o1):
                ptr = None
                exec_man = "KEEP"
                op_reason = "backwards_cancel"

            if ptr is not None:
                self.op_level.apply(self.side, r, 0, ptr, f4, self.units, sec, card=self.card)
                self.o1_last_m = O1B.MANEUVERS.index(exec_man)
                self.o1_last_m_t = float(sec)
                if self.o1_tracker is not None:
                    self.o1_tracker.note_maneuver(self.o1_last_m, float(sec))
                    if self.o1_last_m in O1B.STALL_HOLD_MANEUVERS and int(self.op_level.att[0]) == 1:
                        self.o1_tracker.seed_lr_stall(float(sec), facts)
        self.op_level.sync_lm_verb(self.side, r, self.card, 0, f=f4, sec=float(sec))

        ranged_followed = O1B.step_o1_ranged_follow(
            self.op_level, self.side, r, self.card, 0, self.units, facts, exec_man=exec_man, sec=float(sec),
        )

        lord = {}
        if not (self.lord_script is not None and self.lord_mode == "group"):
            lp = self.op_level.lord(self.side, r, 0, f4)
            if lp is not None and lp[0] == "move":
                lord[0] = (lp[1], lp[2], lp[3])

        op_ms = (time.perf_counter() - t_op) * 1000
        self.times["op_ms"] = op_ms
        cur = self.op_level.order[0]
        self.op_notes.append({
            "sec": float(sec), "kind": self.op_kind,
            "net_ptr": net_ptr, "exec_ptr": ptr or "KEEP", "ptr": ptr or "KEEP",
            "o1_maneuver": exec_man, "o1_net_maneuver": net_man,
            "plan_doctrine": plan_doctrine,
            "crest_xy": [round(float(crest_xy[0]), 1), round(float(crest_xy[1]), 1)] if crest_xy is not None else None,
            "reason": op_reason, "masked": masked,
            "outr_override": False, "ranged_follow": ranged_followed,
            "gap": round(float(facts["front_gap"]), 1),
            "outranged": bool(facts["outranged"]),
            "has_battery": bool(facts["has_battery"]),
            "zone": [round(float(v), 1) for v in cur["zone"]],
            "op_ms": round(op_ms, 2),
        })
        return lord

    @torch.no_grad()
    def _step_op_net(self, r, sec):
        """Trained operative O0-1 / O0-2 / O0-3 / O0-4 / O1-branch step."""
        if self.op_level is None or self.op_next_s is None or sec < self.op_next_s:
            return {}
        if self.op_kind == "operative_o1_branch_v1":
            return self._step_op_o1(r, sec)
        t_op = time.perf_counter()
        c = self.op_level.c
        plan_doctrine = (self.battle_plan or {}).get("doctrine")
        opening_pending = self._plan_opening_ptr is not None and sec <= 10.0
        f = self.op_level.facts(self.side, r, self.card, 0, sec)
        if f is None:
            if opening_pending and sec < 10.0:
                # Retry next second while waiting for initial enemy visibility during t=0..10s opening
                self.op_next_s = int(sec) + 1
            else:
                self._plan_opening_ptr = None
                while self.op_next_s <= sec:
                    self.op_next_s += int(c["decide_s"])
            self.times["op_ms"] = (time.perf_counter() - t_op) * 1000
            self.op_notes.append({
                "sec": float(sec), "kind": self.op_kind, "net_ptr": "KEEP", "exec_ptr": "KEEP",
                "ptr": None, "reason": "unseen", "plan_doctrine": plan_doctrine,
            })
            return {}
        while self.op_next_s <= sec:
            self.op_next_s += int(c["decide_s"])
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
        net_ptr = None if k == 0 else cands[k]
        ptr = net_ptr
        op_reason = "net"

        # BattlePlan t=0 opening phase: execute Strategist's opening doctrine immediately at t=0..5s (0s AFK!)
        if opening_pending:
            init_ptr = self._plan_opening_ptr
            self._plan_opening_ptr = None
            if init_ptr in cands and (init_ptr != "LR" or float(f_en.get("own_max_range", 0.0)) >= O3.LR_MIN_RANGE_M):
                ptr = init_ptr
                op_reason = f"battle_plan:{plan_doctrine}"

        # General O0-4 outranged counter-advance alignment (skipped if BattlePlan opening already fired this tick)
        outr_override_used = False
        if self.op_kind == O4.KIND_O4 and not op_reason.startswith("battle_plan:"):
            ov = O4.outranged_override(f_en, order, c, legal=obs["legal"].tolist())
            if ov is not None and (ptr is None or (ptr == "LR" and ov == "LM")):
                ptr = ov
                outr_override_used = True
                op_reason = "outranged_override"
        # Endgame ranged-only breakout: when main melee is won (had_contact, ranged-dominated or outranged with <=2
        # enemy melee left, <=1 own G0 melee) and surviving enemy shooters/artillery sit outside our return fire,
        # commit cleanly to LM whenever LM is legal (not lm_same & not lm_locked_o4), and do not melee-mask LM!
        endgame_ok = (
            self.op_kind == O4.KIND_O4
            and bool(f_en.get("endgame_ranged_only", False))
            and int(f_en.get("own_melee_count", 99)) <= 1
            and int(f_en.get("enemy_melee_count", 99)) <= 2
        )
        if (
            endgame_ok
            and ptr in (None, "LR", "LS")
            and not bool(f_en.get("comer", False))
            and not O4.enemy_genuinely_closing(f_en, c)
            and bool(obs["legal"][O4.CANDIDATES_O4.index("LM")].item())
        ):
            ptr = "LM"
            op_reason = "endgame_breakout"
        # Never retreat backwards away from the enemy on LR or non-endgame LM (pre-contact or post-contact!):
        # if the computed zone would move our line farther from Ec than we already stand (e.g. blocked cliff step-back),
        # cancel the backwards zone shift (never turn our shooters 180 deg around mid-battle!).
        had_contact_pre = bool(getattr(self.op_level, "had_contact", [False])[0])
        if ptr in ("LR", "LM") and not (endgame_ok and ptr == "LM") and "fc" in f_en:
            import math as _math
            _fc = f_en["fc"]
            _ec = _fc["Ec"]
            _c0 = _fc["C"]
            _d_now = _math.hypot(float(_c0[0]) - float(_ec[0]), float(_c0[1]) - float(_ec[1]))
            _zkey = "lr" if ptr == "LR" else "lm"
            if _zkey in f_en:
                _zt = f_en[_zkey]
                _d_zt = _math.hypot(float(_zt[0]) - float(_ec[0]), float(_zt[1]) - float(_ec[1]))
                if _d_zt > _d_now + 10.0:
                    if (
                        ptr == "LR"
                        and had_contact_pre
                        and self.op_kind == O4.KIND_O4
                        and bool(obs["legal"][O4.CANDIDATES_O4.index("LM")].item())
                        and not bool(f_en.get("comer", False))
                        and "lm" in f_en
                        and _math.hypot(float(f_en["lm"][0]) - float(_ec[0]), float(f_en["lm"][1]) - float(_ec[1])) <= _d_now + 10.0
                    ):
                        ptr = "LM"
                        op_reason = "backwards_lr_to_lm"
                    else:
                        ptr = None
                        op_reason = "backwards_cancel"
        allow_endgame_lm = (ptr == "LM") and endgame_ok
        masked = (ptr is not None) and bool(f_en["melee"]) and (not allow_endgame_lm)
        if masked:
            ptr = None
            op_reason = "melee_masked"
        if ptr is not None:
            self.op_level.apply(self.side, r, 0, ptr, f_en, self.units, sec, card=self.card)
        self.op_level.sync_lm_verb(self.side, r, self.card, 0, f=f_en, sec=float(sec))
        # Combined-arms cohesive shooter escort: advance Group 2 behind advancing/fighting infantry on LM/LR!
        ranged_followed = False
        cur_ord = self.op_level.order[0]
        if cur_ord is not None and cur_ord.get("ptr") in ("LM", "LR"):
            self.op_level.geo.blocked = self.op_level.blocked[0]
            self.op_level.geo.nav = self.op_level.nav[0] if hasattr(self.op_level, "nav") else None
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
            "sec": float(sec), "kind": self.op_kind,
            "net_ptr": net_ptr or "KEEP", "exec_ptr": ptr or "KEEP", "ptr": ptr or "KEEP",
            "reason": op_reason, "plan_doctrine": plan_doctrine,
            "masked": masked,
            "outr_override": outr_override_used, "ranged_follow": ranged_followed,
            "gap": round(float(f_en["gap"]), 1), "e_close_max": round(float(f_en["e_close_max"]), 2),
            "e_close_main": round(float(f_en.get("e_close_main", 0.0)), 2),
            "unanswered_fire": bool(f_en.get("unanswered_fire_pressure", False)),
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
        # Latch main-line (G0) melee contact on every 1s step
        if self.op_level is not None:
            if not hasattr(self.op_level, "had_contact"):
                self.op_level.had_contact = [False]
            S0 = r[0]
            g0_st = self.side.mine[0] & (S0[:, TR.I["alive"]] > 0) & ~(S0[:, TR.I["r"]] > 0)
            if bool((g0_st & (S0[:, TR.I["m"]] > 0)).any()):
                self.op_level.had_contact[0] = True
        rec = None
        if self.next_tac is None:
            self.next_tac = sec
        if sec >= self.next_tac:
            if self.op_level is not None and self.side.applied:
                self.op_level.sync_lm_verb(self.side, r, self.card, 0, sec=float(sec))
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
        self._last_doc = doc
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

    def _vision_groups(self, moved=False):
        """Snapshot of active Side groups in game/vision/record.py schema so game.vision prints GROUPS cleanly."""
        from net.tactic import decide as DC
        tac = self.side.tac
        if tac is None:
            return []
        gs = []
        for gi in range(tac.G):
            if not bool(tac.active[gi].item()):
                continue
            u_idx = tac.mine[gi].nonzero()[:, 0].tolist()
            if not u_idx:
                continue
            v_idx = int(tac.order[gi, :len(DC.VERBS)].argmax().item())
            verb = DC.VERBS[v_idx] if 0 <= v_idx < len(DC.VERBS) else "hold"
            gs.append({
                "g": int(gi),
                "units": [self.names[i] for i in u_idx],
                "verb": verb,
                "pace": "any",
                "cx": round(float(tac.cx[gi].item()), 1),
                "cz": round(float(tac.cz[gi].item()), 1),
                "heading": round(float(tac.heading[gi].item()), 1),
                "task": 1,
                "moved": int(moved and gi in (0, 2)),
                "reformed": 0,
            })
        return gs

    def _extra(self, doc, rec, new):
        row = {"sec": self.sec, "tick_ms": self.tick_ms, "ms": {k: round(v, 2) for k, v in self.times.items()}}
        if new:
            row["start"] = self.start_info
        if self.forest_mem or self.forest_mem_hits:
            row["forest_mem"] = {"active": len(self.forest_mem), "hits": self.forest_mem_hits,
                                 "events": self.forest_mem_events}
        op_fired = False
        if getattr(self, "op_notes", None):
            row["op"], self.op_notes = self.op_notes, []
            op_fired = any(n.get("exec_ptr", n.get("ptr")) not in (None, "KEEP") for n in row["op"])
        elif getattr(self, "op", None) is not None and self.op.notes:
            row["op"] = self.op.pop_notes()
            op_fired = any(n.get("zone") is not None for n in row["op"])
        # Emit game.vision GROUPS + inside telemetry on battle start & every operative step
        if new or "op" in row:
            vgs = self._vision_groups(moved=op_fired)
            if vgs:
                row["operative"] = vgs
        own = self.units.setup.own[0]
        row["inside"] = {self.names[i]: bool(self.inside[0, i].item())
                         for i in range(len(self.names)) if bool(own[i].item())}
        if self.n_ticks <= self.dump_ticks or (
            self.dump_ticks > 0 and self.sec <= DOC_MAX_S and self.sec % DOC_EVERY_S == 0
        ):
            row["doc"] = doc               # (every 1s in dump_ticks; every DOC_EVERY_S s up to DOC_MAX_S for full-battle B1/O1)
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
                np_s = last.get("net_ptr", last["ptr"])
                ep_s = last.get("exec_ptr", last["ptr"])
                rs_s = last.get("reason", "")
                line += f" | op {last['kind']} net={np_s} exec={ep_s} ({rs_s}, gap {last.get('gap', '?')}m)"
        return line
