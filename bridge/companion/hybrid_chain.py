"""WH3 Companion Bridge for Hybrid-Op-v1 (`OperativeNet operative_v1` + `s4_rl_p3 tactic_v2/v3` + `SC.Unit`).

Uses the exact same `HybridTacticEngine`, `OIN.build`, `ONN.ctx_of`, `cyclic_g_order`, `HYBRID_MAX_CHANGES`,
and `SC.Unit + reissue.Gate` as the simulator (`net/operative/train_hybrid_ppo.py`), guaranteeing 1:1 parity.
Starts cleanly from empty `Groups` on t=0 (accepts `s2_positional_v2` BattlePlan task & deployment positions
without ever calling legacy `groups_of_plan`), letting `OperativeNet` freely organize the whole army into
live dynamic groups (up to G=40)!
"""
from __future__ import annotations

import math
import os
import time
import warnings
from typing import Any, Dict, List, Optional

import torch

from bridge.companion import exchange
from bridge.companion import tactic_input as TI
from bridge.companion import unit_input as UI
from bridge.companion.chain import GameUnits
from bridge.companion.tactic_chain import DOC_EVERY_S, DOC_MAX_S, DUMP_TICKS, _frame0
from net.common import reissue
from net.common import vision_v2 as V2
from net.operative import cfg as ocfg
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import nav as NAV
from net.operative import net as ONN
from net.tactic import cfg as tcfg
from net.tactic import decide as DC
from net.tactic import orders as OR
from net.tactic import parcel as PC
from net.tactic import raw as TR
from net.tactic import side as TS
from net.unit import decode as Dc
from net.unit import scripts as SC
from net.unit import view as V
from sim import orders as O


class HybridChain:
    """Our side in WH3 under the Hybrid Multi-Group Chain (`OperativeNet -> s4_rl_p3 -> SC.Unit`)."""

    MODE = "chain"

    def __init__(
        self,
        op_net,
        tac_net,
        *,
        op_greedy: bool = False,
        tac_greedy: bool = True,
        plans: Optional[Dict[str, Any]] = None,
        task: str = "hold",
        params=None,
        device: str = "cpu",
        map_root=UI.MAPS,
        allow_flat: bool = True,
        own: int = 1,
        check: bool = True,
        stage3_intent: bool = False,
        max_changes: int = HR.HYBRID_MAX_CHANGES,
        rel_backbone=None,
        rel_mix: float = 0.0,
        widen_shooter_lord_targets: bool = True,
        dump_ticks: int = DUMP_TICKS,
        wave1_retreat_safe: Optional[bool] = None,
        tactic_rel_backbone=None,
        disable_assault_fill: Optional[bool] = None,
    ):
        assert own == 1, "HybridChain commands side 1"
        lord_script_env = os.environ.get("BAI_LORD_SCRIPT")
        if lord_script_env:
            warnings.warn(
                f"HybridChain ignores BAI_LORD_SCRIPT={lord_script_env!r}: LordScript is not wired into HybridChain.",
                RuntimeWarning,
                stacklevel=2,
            )
            print(
                f"[HYBRID_CHAIN][WARN] BAI_LORD_SCRIPT={lord_script_env!r} is set but ignored by HybridChain",
                flush=True,
            )
        self.seer = TI.TacticSeer(map_root, device, own, params, allow_flat)
        self.P = self.seer.P
        self.bounds = self.P.map_half
        self.op_net = op_net
        self.tac_net = tac_net
        self._is_op_v2 = getattr(op_net, "kind", "") == "operative_v2"
        self._is_tac_v4 = getattr(tac_net, "kind", "") == "tactic_v4"
        tac_w1 = getattr(tac_net, "wave1_retreat_safe", None)
        tac_daf = getattr(tac_net, "disable_assault_fill", None)
        self.wave1_retreat_safe = (self._is_tac_v4 if tac_w1 is None else bool(tac_w1)) if wave1_retreat_safe is None else bool(wave1_retreat_safe)
        self.disable_assault_fill = (self._is_tac_v4 if tac_daf is None else bool(tac_daf)) if disable_assault_fill is None else bool(disable_assault_fill)
        self.rel_backbone = rel_backbone
        self.tactic_rel_backbone = tactic_rel_backbone
        self.rel_mix = float(1.0 if self._is_op_v2 else rel_mix)
        self.widen_shooter_lord_targets = bool(widen_shooter_lord_targets)
        self.dump_ticks = int(dump_ticks)
        self.op_greedy = bool(op_greedy)
        self.tac_greedy = bool(tac_greedy)
        self.plans = plans if plans is not None else {}
        self.task = str(task)
        self.device = device
        self.own = int(own)
        self.check = bool(check)
        self.stage3_intent = stage3_intent
        self.max_changes = max_changes
        self.every = int(ocfg()["decide_s"])
        self.t_every = int(tcfg()["decide_s"])
        self.G = int(ocfg()["groups"])
        self.batch = None
        self.parked = False
        self.lords = None
        self.times: Dict[str, float] = {}
        self.stats: Dict[str, Any] = {}
        self.last_extra: Optional[Dict[str, Any]] = None

    def start(self, doc: Dict[str, Any], r: torch.Tensor):
        dev = self.device
        self.batch = doc["batch"]
        self.names = [u["n"] for u in doc["units"]]
        self.keys = [u.get("key") or "" for u in doc["units"]]
        self.card = self.seer.card
        N = r.shape[1]
        self.side = torch.full((1,), self.own, dtype=torch.long, device=dev)
        self.axes = FR.Axes.of(r, self.side, self.bounds)
        from net.common import battle_plan as BP
        self.attacker = int(doc.get("attacker", 2))
        plan_b = self.plans.get(self.batch) if isinstance(self.plans, dict) else None
        verb_task = self.task
        if isinstance(plan_b, dict):
            if plan_b.get("task") in ("hold", "destroy"):
                verb_task = str(plan_b["task"])
            elif plan_b.get("verb") in ("hold", "destroy"):
                verb_task = str(plan_b["verb"])
        if verb_task not in ("hold", "destroy"):
            own_u = [u for u in doc["units"] if int(u.get("side", 0)) == self.own]
            en_u = [u for u in doc["units"] if int(u.get("side", 0)) != self.own and int(u.get("side", 0)) > 0]
            verb_task = BP.resolve_auto_task(self.attacker, own_u, en_u, self.P.units)
        self.verb = verb_task
        self.destroy = torch.tensor([verb_task == "destroy"], dtype=torch.bool, device=dev)
        self.order = HR.command_vec(self.destroy, dev)
        self.K = OEN.rows_of(N)
        self.op_step_idx = 0
        self.last_trend = None

        map_name = doc.get("map")
        nav_map = NAV.load_nav_map(map_name)
        self.nav_map = nav_map
        _h_arr = getattr(nav_map, "_h_arr", None) if nav_map is not None else None
        if _h_arr is not None:
            print(
                f"[HYBRID_CHAIN] map={map_name!r} nav_heights=OK grid={tuple(_h_arr.shape)} step={getattr(nav_map, '_hst', None)}",
                flush=True,
            )
        else:
            print(f"[HYBRID_CHAIN] map={map_name!r} nav_heights=NONE (flat or missing heights.npz)", flush=True)
        pext = V2.build_passport_ext(self.keys, device=dev)
        self.card75 = pext["card75"][None]
        self.unit_h = pext["unit_h"][None]
        self.veg_m = pext["veg_m"][None]
        self.reload_s = pext["reload_s"][None]
        self.has_miss = self.card75[..., 28] > 0.5
        self.history = V2.HistoryRing1s(1, N, device=dev)

        unit_h = self.unit_h if (self.rel_backbone is not None or self._is_tac_v4) else torch.tensor(
            [[float(self.P.static(k)["height"]) if k else 1.8 for k in self.keys]],
            dtype=torch.float32,
            device=dev,
        )
        self.engine = HR.HybridTacticEngine(
            1, N, self.G, dev, self.tac_net, greedy=self.tac_greedy, nav_list=[nav_map], unit_height=unit_h,
            is_op_v2=self._is_op_v2, stage3_intent=self.stage3_intent,
            widen_shooter_lord_targets=self.widen_shooter_lord_targets,
            rel_backbone=self.rel_backbone,
            tactic_rel_backbone=self.tactic_rel_backbone,
            card75=self.card75,
            veg_m=self.veg_m,
            reload_s=self.reload_s,
        )
        if self.stage3_intent:
            self.groups = self.engine.seed_intents(
                r, [plan_b], names=self.names, field=self.axes.field,
                card=self.card, destroy=self.destroy,
            )
        else:
            self.groups = HR.strategist_to_groups(
                r, self.card, self.G, self.own, self.destroy, plan_dicts=[plan_b],
                is_v2=self._is_op_v2 or self._is_tac_v4,
            )
        # Apply Strategist's initial groups to Tacticians so any group OperativeNet chooses to KEEP is immediately active!
        self.engine.apply_operative(
            self.groups, self.groups.on.clone(), torch.zeros_like(self.groups.on), r, card=self.card,
        )
        if self.check:
            self.engine.record_audit(r, OEN.field_dict(self.axes, None), is_t0=True)
        side_n = r[..., TR.I["side"]].round().long() == self.own
        by_name = torch.tensor([[n.endswith("_lord") for n in self.names]], device=dev) & side_n
        lords = (side_n & (self.card[..., TS.LORD_CARD] > 0.5)) | by_name
        self.lords = lords
        self.parked = (doc.get("lords") == "park")

        self.units = GameUnits(
            r[..., :TR.BASE], self.keys, self.card, self.P,
            SC.Unit(
                idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True,
                wave1_retreat_safe=self.wave1_retreat_safe,
            ),
            targets=False, still=True, aim=True, lords=lords,
        )
        self.units.gate = reissue.Gate(1, N, dev)
        _frame0(self.units, self.units.setup.own)

        self.next_op: Optional[float] = 0. if self.stage3_intent else None
        self.next_tac: Optional[float] = 0. if self.stage3_intent else None
        self.audit_errors: int = int(self.engine.audit_errors)
        self.audit_issues: List[Dict[str, Any]] = list(self.engine.audit_issues)
        self.stats = {
            "parcels": 0, "parcel_errors": 0, "errors": [],
            "audit_errors": self.audit_errors, "audit_issues": list(self.audit_issues),
            "op_decisions": 0, "op_reforms": 0.0, "op_moves": 0.0,
            "tactic_ticks": 0, "unit_seconds": 0,
        }

    def _describe_groups(self, g: GR.Groups, task: torch.Tensor, moved: torch.Tensor, reformed: torch.Tensor) -> List[Dict[str, Any]]:
        out = []
        for k in range(g.G):
            if not bool(g.on[0, k]):
                continue
            vi = int(g.verb[0, k])
            verb_name = DC.VERBS[vi] if 0 <= vi < len(DC.VERBS) else str(vi)
            out.append({
                "g": k,
                "units": [n for i, n in enumerate(self.names) if int(g.member[0, i]) == k],
                "target": [n for i, n in enumerate(self.names) if bool(g.target[0, k, i])],
                "cx": round(float(g.cx[0, k]), 1),
                "cz": round(float(g.cz[0, k]), 1),
                "heading": round(float(g.heading[0, k]), 1),
                "line": bool(g.line[0, k]),
                "verb": verb_name,
                "verb_id": vi,
                "task": bool(task[0, k]),
                "moved": bool(moved[0, k]),
                "reformed": bool(reformed[0, k]),
            })
        return out

    @torch.no_grad()
    def decide(self, doc: Dict[str, Any]):
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        r = self.seer.raw(doc)
        raw_ms = (time.perf_counter() - t0) * 1000.0
        if doc["batch"] != self.batch:
            self.start(doc, r)

        # Check missing history fields before NaN replacement.
        raw_rows = {u["n"]: u for u in doc["units"]}
        N_u = len(self.names)
        raw_miss = torch.zeros((1, N_u), dtype=torch.bool, device=self.device)
        ox_vals, oz_vals = HR.movement_destinations(self.units.intended, self.units.setup.own)
        for i_u, nm_u in enumerate(self.names):
            ur = raw_rows.get(nm_u) or {}
            for fld in ("a", "hp", "mp"):
                fv = ur.get(fld)
                if not isinstance(fv, (int, float)) or isinstance(fv, bool) or not math.isfinite(float(fv)):
                    raw_miss[0, i_u] = True
                    break

        t_sec = float(doc.get("t", 0.0)) / 1000.0
        I_r = TR.I
        obs_hist = (r[..., I_r["alive"]] > 0) & (
            (r[..., I_r["side"]].round().long() == self.own) | (r[..., I_r["vis"]] > 0)
        )
        self.history.push(
            r[..., I_r["ammo"]],
            r[..., I_r["hp"]],
            r[..., I_r["mp"]],
            r[..., I_r["fire"]] > 0.5,
            obs_hist,
            t_sec=t_sec,
            raw_missing_mask=raw_miss,
        )
        from net.common import rel_backbone_v2 as _RB2
        need_v2 = isinstance(self.rel_backbone, _RB2.RelEntityBackboneV2) or isinstance(getattr(self, "tactic_rel_backbone", None), _RB2.RelEntityBackboneV2)

        sec = int(t_sec) if self.stage3_intent else round(t_sec)
        if self.next_op is None:
            self.next_op = float(sec)
        if self.next_tac is None:
            self.next_tac = float(sec)
        op_due = sec >= self.next_op
        due = op_due or sec >= self.next_tac
        hist5_cur = None
        if due and (need_v2 or self._is_tac_v4 or self._is_op_v2):
            hist5_cur = self.history.features(self.reload_s, self.has_miss)
        op_desc = None
        op_ms = 0.0
        if op_due:
            t0 = time.perf_counter()
            # Live autonomy: if we are the battle attacker and started in `hold` (e.g. ranged poke),
            # automatically switch to `destroy` if enemy refuses to advance and stays undamaged past 45s!
            if self.verb == "hold" and getattr(self, "attacker", 2) == 1 and sec >= 45:
                I = TR.I
                s_n = r[0, :, I["side"]].round().long()
                st_n = (r[0, :, I["alive"]] > 0) & ~(r[0, :, I["r"]] > 0)
                own_st = st_n & (s_n == self.own)
                en_st = st_n & (s_n != self.own) & (s_n > 0) & (r[0, :, I["vis"]] > 0)
                in_melee = bool((own_st & (r[0, :, I["m"]] > 0)).any().item())
                if (not in_melee) and bool(own_st.any()) and bool(en_st.any()):
                    en_hp = float(r[0, en_st, I["hp"]].clamp(0.0, 1.0).mean().item())
                    dx = r[0, own_st, I["x"]][:, None] - r[0, en_st, I["x"]][None, :]
                    dz = r[0, own_st, I["z"]][:, None] - r[0, en_st, I["z"]][None, :]
                    min_gap = float(torch.sqrt(dx * dx + dz * dz).min().item())
                    if min_gap > 170.0 and en_hp > 0.96:
                        self.verb = "destroy"
                        self.destroy = torch.tensor([True], dtype=torch.bool, device=self.device)
                        self.order = HR.command_vec(self.destroy, self.device)
            self.groups.drop_dead(r)
            inp = OIN.build(
                r, self.card, self.side, self.axes, self.groups, self.order,
                bounds=self.bounds, K=self.K, card_layers=not self._is_op_v2, v2_only=self._is_op_v2,
            )
            if self.rel_backbone is not None:
                if isinstance(self.rel_backbone, _RB2.RelEntityBackboneV2):
                    bb_out = self.engine.compute_backbone(
                        r, self.card, self.axes, self.bounds, now=float(sec),
                        ox=ox_vals, oz=oz_vals, hist5=hist5_cur,
                    )
                    inp["rel_h"] = bb_out["h"]
                else:
                    inp["rel_h"] = self.rel_backbone(r, self.card, self.side, axes=self.axes, bounds=self.bounds)["h"]
                inp["rel_mix"] = float(self.rel_mix)
            if self.stage3_intent and self._is_op_v2:
                op_int = self.engine.op_intent_features(self.groups, self.axes, sec)
                if op_int is not None:
                    inp["op_intent"] = op_int
            ctx = ONN.ctx_of(inp, r, self.axes, self.groups)
            g_ord = HR.cyclic_g_order(
                self.op_step_idx, self.G,
                active_mask=self.groups.on if self._is_op_v2 else None,
            )
            o, _ = self.op_net(
                inp, ctx, greedy=self.op_greedy,
                verbs_open=HR.HYBRID_VERBS_OPEN,
                max_changes=self.max_changes,
                g_order=g_ord,
                **({"stage3_intent": True} if self.stage3_intent and self._is_op_v2 else {}),
                **({"return_aux": False} if isinstance(self.op_net, ONN.OperativeNet) or self._is_op_v2 else {}),
            )
            if "trend" in o:
                self.last_trend = o["trend"][0].detach().cpu().tolist()
                self.stats["last_trend"] = self.last_trend
            self.op_step_idx += 1
            live = ctx.own.any(1)
            new = o["new"]
            new.age = torch.where(new.on, new.age + self.every, new.age)
            task = o["task"] & live[:, None]
            parcels, idx = self.engine.apply_operative(
                new, task, o["moved"], r,
                card=self.card, prev_groups=self.groups, bounds=self.bounds, stage3_action=o.get("stage3"),
                is_first=(self.op_step_idx == 1),
            )
            if self.check and idx.numel():
                errs = PC.check(r, parcels, OEN.field_dict(self.axes, None))
                self.stats["parcels"] += len(errs)
                bad = [e for e in errs if e]
                self.stats["parcel_errors"] += len(bad)
                if bad and len(self.stats["errors"]) < 5:
                    self.stats["errors"].append(bad[0])
            if self.check:
                self.engine.record_audit(r, OEN.field_dict(self.axes, None), is_t0=False)
                self.audit_errors = int(self.engine.audit_errors)
                self.audit_issues = list(self.engine.audit_issues)
                self.stats["audit_errors"] = self.audit_errors
                self.stats["audit_issues"] = self.audit_issues
            self.groups = new
            self.stats["op_decisions"] += int(live.sum())
            self.stats["op_reforms"] += float((o["reformed"] & live[:, None]).sum())
            self.stats["op_moves"] += float((task & o["moved"]).sum())
            op_desc = self._describe_groups(new, task, o["moved"], o["reformed"])
            while self.next_op <= sec:
                self.next_op += float(self.every)
            op_ms = (time.perf_counter() - t0) * 1000.0

        tac_ms = 0.0
        tac_dump = None
        if sec >= self.next_tac:
            t0 = time.perf_counter()
            prev_view = self.engine.tac.view
            prev_view_ranged = self.engine.tac.view_ranged
            prev_view_lord = getattr(self.engine.tac, "view_lord", None)
            old_daf = bool(OR.DISABLE_ASSAULT_FILL)
            OR.DISABLE_ASSAULT_FILL = bool(self.disable_assault_fill)
            try:
                self.engine.tick_tactic(
                    r, self.card, self.bounds, now=float(sec),
                    axes=self.axes, ox=ox_vals, oz=oz_vals, hist5=hist5_cur,
                )
            finally:
                OR.DISABLE_ASSAULT_FILL = old_daf
            self.units.write(self.engine.tac)
            self.stats["tactic_ticks"] += 1
            while self.next_tac <= sec:
                self.next_tac += float(self.t_every)
            if self.stats["tactic_ticks"] <= self.dump_ticks:
                cur_view = self.engine.tac.view
                cur_view_ranged = self.engine.tac.view_ranged
                cur_view_lord = getattr(self.engine.tac, "view_lord", None)
                if cur_view is not prev_view:
                    v_rec = cur_view
                elif cur_view_ranged is not prev_view_ranged:
                    v_rec = cur_view_ranged
                elif cur_view_lord is not prev_view_lord:
                    v_rec = cur_view_lord
                else:
                    v_rec = None
                v_obj = v_rec.get("view") if isinstance(v_rec, dict) else None
                rr = getattr(v_obj, "rr", None)
                if not (isinstance(rr, dict) and "rows" in rr):
                    rr = getattr(v_obj, "inp", None)
                if isinstance(rr, dict) and "rows" in rr:
                    tac_dump = {"rows": rr["rows"].detach().cpu().tolist()}
                    if rr.get("mask") is not None:
                        tac_dump["mask"] = rr["mask"].detach().cpu().bool().tolist()
            tac_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        raw_u = r[..., :TR.BASE].clone()
        raw_u[..., V.I["leash"]] = 0.0
        u = self.units
        slot_idx = {n: i for i, n in enumerate(self.names)}
        aim_t = torch.tensor(
            [[slot_idx.get(u_row.get("t"), -1) if u_row.get("t") else -1 for u_row in doc["units"]]],
            dtype=torch.long,
            device=self.device,
        )
        u.refresh(raw_u, aim_tgt=aim_t)
        own = u.setup.own
        ar = {k: u.area[k] for k in ("x", "z", "b", "front", "depth")}
        inside = Dc.signed_dist(raw_u[..., V.I["x"]], raw_u[..., V.I["z"]], ar) >= 0
        u.arrived = u.arrived | (inside & own)
        live_u = own & (raw_u[..., V.I["alive"]] > 0) & ~(raw_u[..., V.I["r"]] > 0)
        now_t = torch.full_like(u.born, float(sec))
        ord_u = u.script_order(raw_u, ar, now_t)
        intended = u.net.intend(raw_u, ord_u, live_u)
        intended = HR.snap_passable_orders(intended, raw_u, live_u, ar, self.engine.tac._pos_nav)
        u.note_sent(intended, live_u, now_t)
        out = u.gate.apply(intended, live_u)
        out = self.engine.apply_blast_safety(out, r, self.card)
        u.intended = out
        given = own & (out.kind != O.KEEP)
        u.order_kind = torch.where(given, out.kind, u.order_kind)
        u.order_target = torch.where(given, out.target, u.order_target)
        u.setup.st.u["order_kind"], u.setup.st.u["order_target"] = u.order_kind, u.order_target
        col = lambda f: getattr(out, f)[0].cpu().numpy()  # noqa: E731
        side_l = [int(u_row["side"]) for u_row in doc["units"]]
        hf = None if out.hold_fire is None else out.hold_fire[0].cpu().numpy()
        orders = exchange.orders_list(
            self.names, side_l, col("kind"), col("x"), col("z"), col("target"), col("run"),
            own=self.own, face=col("face"), width=col("width"), hold_fire=hf,
        )
        I = V.I
        shattered = [bool(u_row.get("s")) for u_row in doc["units"]]
        ctrl = {
            n for i, n in enumerate(self.names)
            if side_l[i] == self.own
            and float(raw_u[0, i, I["alive"]]) > 0
            and not float(raw_u[0, i, I["r"]]) > 0
            and not shattered[i]
            and not (self.parked and self.lords is not None and bool(self.lords[0, i]))
        }
        for x in orders:
            if x["unit"] not in ctrl:
                x["out"] = True
        self.stats["unit_seconds"] += 1
        unit_ms = (time.perf_counter() - t0) * 1000.0

        think_ms = (time.perf_counter() - t_all) * 1000.0
        self.times = {
            "raw_ms": round(raw_ms, 2),
            "op_ms": round(op_ms, 2),
            "tac_ms": round(tac_ms, 2),
            "unit_ms": round(unit_ms, 2),
        }
        own0 = self.units.setup.own[0]
        a_u = self.units.area
        areas_map = {
            n: [round(float(a_u[k][0, i]), 1) for k in ("x", "z", "b", "front", "depth")]
            for i, n in enumerate(self.names) if bool(own0[i])
        }
        ins_map = {n: bool(inside[0, i]) for i, n in enumerate(self.names) if bool(own0[i])}
        extra: Dict[str, Any] = {
            "sec": int(sec),
            "ms": self.times,
            "areas": areas_map,
            "inside": ins_map,
            "operative": op_desc,
            "n_groups": int(self.groups.on[0].sum().item()),
        }
        if self.stats["tactic_ticks"] <= self.dump_ticks or (
            self.dump_ticks > 0 and sec <= DOC_MAX_S and sec % DOC_EVERY_S == 0
        ):
            extra["doc"] = doc
        if tac_dump is not None:
            extra["dump"] = tac_dump
        self.last_extra = extra
        return orders, think_ms, []

    def log_extra(self):
        return self.last_extra
