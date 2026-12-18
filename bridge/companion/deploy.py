"""The strategist's deployment in the game (bridge/lua/apps/bridge/deploy_adapter.lua, bridge/docs/apps/bridge.md):
the deployment document -> the strategist's input (strategist_input.StrategistSeer, one to one with the simulator's) ->
its choice (its network, greedy, or its formula: strategist/teacher.play_formula) -> every own unit's place by the same
code the simulator places with (strategist/deploy.places: x, z, the engine's facing, the width) -> the plan file. The point
sent is the formation's centre + half its depth ahead (teleport_point: the game stands the centre that far behind it).

Before the plan is written the places are checked as in the simulator (strategist/deploy.errors on a simulator state built
with my units there: a unit in no group, a formation not wholly inside my zone, two overlapping; plus a group with no open
cell): the count goes into the record and the log line, the plan is written anyway (the game logs its own check of the
places it reads back). The operative's starting command (verb, pace) is in the record only: no operative in the game yet.

    Strategist(who='formula' | <checkpoint>, task='hold' | 'destroy').decide(doc) -> (plan text, record)
    plan_text(batch, places, think_ms); teleport_point(x, z, b, depth, men0)
"""
import time

import torch

from bridge.companion import strategist_input as SI
from bridge.companion import unit_input as UI
from sim import scenario
from net.strategist import battle as BT
from net.strategist import deploy as DP
from net.strategist import teacher as TC
from net.tactic import decide as DC
from net.tactic import raw as TR

DOC = "tww3_bai_nn_deploy.json"       # bridge/lua/apps/bridge/deploy_adapter.lua DOC_FILE, PLAN_FILE
PLAN = "tww3_bai_nn_plan.txt"
FORMAT = "tww3_bai_nn_plan 1"         # bridge/lua/apps/bridge/services.lua PLAN_FORMAT
TASKS = ("hold", "destroy", "auto")


def plan_text(batch, places, think_ms=None):
    """places: [(name, x, z, b, width, cx, cz)] - x, z the point sent to teleport_to_location, cx, cz the formation's
    centre the simulator has (the game checks the place it reads against the centre)."""
    lines = [FORMAT, f"batch {batch}"]
    if think_ms is not None:
        lines.append(f"think_ms {think_ms:.1f}")
    for name, x, z, b, w, cx, cz in places:
        lines.append(f"place {name} {x:.2f} {z:.2f} {b:.4f} {w:.2f} {cx:.2f} {cz:.2f}")
    lines.append("end")
    return "\n".join(lines) + "\n"


def teleport_point(x, z, b, depth, men0):
    """The point to send teleport_to_location for a formation centred at (x, z) facing b, depth deep (m): half the depth
    ahead along the facing - the game stands the formation's centre about half its depth behind the point it is sent
    (07.11.2026, run 20261107-014403: spearmen 3.2-4.8 m back at a simulator half depth of 4.8, archers 4.0-4.1 at
    5.25). A unit of one (a lord) has no ranks: the point is its centre (0.0 m there). Floats or tensors."""
    depth, men0 = torch.as_tensor(float(depth) if not torch.is_tensor(depth) else depth), torch.as_tensor(men0)
    half = torch.where(men0 > 1, depth / 2, torch.zeros_like(depth))
    a = torch.deg2rad(torch.as_tensor(float(b) if not torch.is_tensor(b) else b))
    return torch.as_tensor(x) + half * torch.sin(a), torch.as_tensor(z) + half * torch.cos(a)


def state_with(laid, places, params, device="cpu"):
    """(st, own [1, N'], index [N] the document's unit -> its slot): a simulator state of the laid-out document with my
    units at places {name: (x, z, b, width)} - deploy.errors' geometry."""
    fac = laid.get("factions") or {}
    units = laid["units"]
    sides = {1: [], 2: []}
    for u in units:
        s = int(u["side"])
        p = places.get(u["n"]) if s == 1 else None
        row = {"key": u.get("key") or "", "x": u["x"], "z": u["z"], "b": u["b"]}
        if p is not None:
            row.update(x=p[0], z=p[1], b=p[2], width=p[3])
        sides[s].append(row)
    H = max(len(sides[1]), len(sides[2]), 1)
    st = scenario.build([{"attacker": int(laid.get("attacker", 2)),
                          "sides": {1: {"faction": fac.get("own"), "units": sides[1]},
                                    2: {"faction": fac.get("enemy"), "units": sides[2]}}}], params, device=device,
                        per_side=H)
    index, k = [], {1: 0, 2: 0}
    for u in units:
        s = int(u["side"])
        index.append((s - 1) * H + k[s])
        k[s] += 1
    return st, st.u["side"] == 1, index


class Strategist:
    """The deployment's decision of one battle (module doc). who: 'default' (net/config/strategist.json default - the
    simulator's chain takes the same), 'formula' or a strategist checkpoint (net.strategist.ckpt.restore); task: the battle's task
    from above (no strategist above yet: the companion's --strategist-task)."""

    def __init__(self, who="default", task="hold", device="cpu", params=None, map_root=UI.MAPS, allow_flat=True):
        assert task in TASKS, task
        if who == "default":
            from net.strategist import default
            who = default()
        self.seer = SI.StrategistSeer(map_root, device, params, allow_flat)
        self.P, self.device, self.task, self.who = self.seer.P, device, task, who
        self.net = None
        self.plans = {}          # {batch: the plan the chain starts from} (chain.groups_of_plan; companion --chain)
        if who != "formula":
            from bridge.config import resolve as _path
            from net.strategist import ckpt as SC
            self.net, _, _ = SC.restore(str(_path(who)), device)
            self.net.eval()

    @torch.no_grad()
    def choose(self, inp, ctx, net):
        return TC.play_formula(inp, ctx) if net is None else net(inp, ctx, greedy=True)

    def places_of(self, doc, laid, inp, out):
        """({name: (x, z, b, width)}, deployment errors, groups [{units, cx, cz, heading, line}])."""
        raw = self.seer.raw
        names = [u["n"] for u in laid["units"]]
        N = len(names)
        I = TR.I
        own = raw[..., I["side"]] == 1
        shooter = (raw[..., I["range"]] > 0) & own
        width0 = torch.tensor([[float(u.get("ow") or 0.0) for u in laid["units"]]], device=self.device)
        plan = out["plan"]
        mem = BT.slots_of(plan, inp, N)
        pl = DP.places(mem, shooter, plan["cx"], plan["cz"], plan["heading"], plan["line"], width0, DP.slot_of(plan))
        places = {names[i]: (float(pl["x"][0, i]), float(pl["z"][0, i]), float(pl["b"][0, i]), float(pl["width"][0, i]))
                  for i in range(N) if bool(own[0, i]) and bool(pl["on"][0, i])}
        self.chain_plan = {"group": {names[i]: int(pl["group"][0, i]) for i in range(N) if bool(own[0, i])},
                           **{k: plan[k][0].tolist() for k in ("on", "cx", "cz", "heading", "line", "n")},
                           "verb": DC.VERBS[int(plan["verb"][0])], "pace": DC.PACES[int(plan["pace"][0])]}
        st, own_st, index = state_with(laid, places, self.P, self.device)
        member = torch.full(own_st.shape, -1, dtype=torch.long, device=self.device)
        for i in range(N):
            if bool(own[0, i]):
                member[0, index[i]] = pl["group"][0, i]
        spacing = self.P.sim["formation"]["spacing_m"]
        zone = SI.zone_of(doc["zones"]["own"], self.device)
        errors = int(DP.errors(st, own_st, member, zone, spacing).sum()) + int(plan["no_cell"].sum())
        # the points sent: each formation's centre + half its depth ahead (teleport_point; the depth: geometry.dims,
        # the simulator's formation of that width and men)
        from sim import geometry
        _, depth = geometry.dims(st.u, spacing)
        sent = {}
        for i in range(N):
            if names[i] in places:
                k = index[i]
                x, z, b, _ = places[names[i]]
                px, pz = teleport_point(x, z, b, depth[0, k], st.u["men0"][0, k])
                sent[names[i]] = (float(px), float(pz))
        self.sent = sent
        groups = []
        for g in range(mem.shape[1]):
            if bool(plan["on"][0, g]):
                groups.append({"units": [names[i] for i in range(N) if bool(mem[0, g, i])],
                               "cx": round(float(plan["cx"][0, g]), 1), "cz": round(float(plan["cz"][0, g]), 1),
                               "heading": round(float(plan["heading"][0, g]), 2), "line": bool(plan["line"][0, g])})
        return places, errors, groups

    def decide(self, doc):
        t0 = time.perf_counter()
        command = DC.order_vec(1, self.task, "any", self.device)
        inp, ctx, laid = self.seer.input(doc, command)
        out = self.choose(inp, ctx, self.net)
        places, errors, groups = self.places_of(doc, laid, inp, out)
        self.plans[doc["batch"]] = self.chain_plan      # the groups the chain's operative starts from (strategist/battle)
        think_ms = (time.perf_counter() - t0) * 1000
        rows = [(n, *self.sent[n], p[2], p[3], p[0], p[1]) for n, p in places.items()]
        record = {"batch": doc["batch"], "who": "formula" if self.net is None else str(self.who), "task": self.task,
                  "think_ms": round(think_ms, 1), "errors": errors, "groups": groups,
                  "verb": DC.VERBS[int(out["plan"]["verb"][0])], "pace": DC.PACES[int(out["plan"]["pace"][0])],
                  "places": {n: [round(p[0], 2), round(p[1], 2), round(p[2], 4), round(p[3], 2)]
                             for n, p in places.items()},
                  "sent": {n: [round(v, 2) for v in xz] for n, xz in self.sent.items()},
                  "own": sum(1 for u in doc["units"] if int(u["side"]) == 1),
                  "enemy": sum(1 for u in doc["units"] if int(u["side"]) == 2)}
        if self.net is not None:
            # the formula on the same input: what the teacher would have done (the log only)
            sent = self.sent
            f_places, f_errors, f_groups = self.places_of(doc, laid, inp, self.choose(inp, ctx, None))
            self.sent = sent
            record["formula"] = {"errors": f_errors, "groups": f_groups}
        return plan_text(doc["batch"], rows, think_ms), record


class LinePlace:
    """The place switch (companion --strategist <a .json>; drill S0-1's crest8 check, tmp/drill_s1/design_merged.md
    section 6 (b)): no strategist - my infantry on the line the file gives, by the simulator's rule (net/strategist/
    crest.places: the stage's rows, row_m apart, left to right in slot order own_u1, own_u2, ...), the lord lord_back_m
    behind their middle (net/stage0/battle._lord_place's rule; the file's own lord_back_m only with BAI_LORD_SCRIPT=T), each at the
    simulator's default frontage (laid_out).
    The file: {"line": {"x", "z", "b"}, "n": my infantry count (asserted), ...} in the map's world metres (the finder's,
    = the battle file's after its shift). The plan and the record as Strategist.decide's; the check (deploy.errors: a
    formation not wholly in my zone, two overlapping) counted in the record, the plan written anyway."""

    def __init__(self, path, device="cpu", params=None):
        import json
        from pathlib import Path
        from sim.params import load
        self.path = str(path)
        self.spec = json.loads(Path(path).read_text(encoding="utf-8"))
        self.P = params or load()
        self.device, self.task, self.who = device, "hold", f"line:{Path(path).name}"
        self.plans = {}

    def places_of(self, doc):
        from net.strategist import crest as CR
        laid = laid_out_doc(doc, self.P, self.device)
        own = [u for u in laid["units"] if int(u["side"]) == 1]
        lords = [u for u in own if u["n"].endswith("_lord")]
        inf = sorted([u for u in own if not u["n"].endswith("_lord")], key=lambda u: _slot_no(u["n"]))
        line = self.spec["line"]
        n = int(self.spec.get("n", len(inf)))
        assert n == len(inf), f"the line file is for {n} units, the battle has {len(inf)} of mine (no lord)"
        pts = CR.places({"x": float(line["x"]), "z": float(line["z"]), "b": float(line["b"])}, n)
        places = {u["n"]: (x, z, b, float(u["ow"])) for u, (x, z, b) in zip(inf, pts)}
        # (the lord: crest.lord_place - lord_back_m behind the line, kept inside my zone's rear; the simulator's rule too)
        # (the file's lord_back_m: that far instead - only under the lord line's lane T, BAI_LORD_SCRIPT=T; with T off
        # the file's key is ignored and LinePlace is as before for every caller)
        import os
        back = self.spec.get("lord_back_m") if os.environ.get("BAI_LORD_SCRIPT") == "T" else None
        self.lord_back = back
        lx, lz, lb = CR.lord_place(pts, float(line["b"]), doc["zones"]["own"], None if back is None else float(back))
        for u in lords:
            places[u["n"]] = (lx, lz, lb, float(u["ow"]))
        # (refused, not logged: a unit's footprint on blocked ground - crest.layout_ok on the line file's map)
        mp = self.spec.get("map")
        if mp and not CR.layout_ok(CR.ground(mp), pts):
            raise ValueError(f"{self.who}: a unit of the line stands on blocked ground of {mp} - the plan is refused")
        if mp and back is not None and lords and not CR.layout_ok(CR.ground(mp), [(lx, lz, lb)]):
            raise ValueError(f"{self.who}: the lord's point ({lx:.1f}, {lz:.1f}) is on blocked ground of {mp} - refused")
        return laid, places

    def decide(self, doc):
        from sim import geometry
        t0 = time.perf_counter()
        laid, places = self.places_of(doc)
        st, own_st, index = state_with(laid, places, self.P, self.device)
        names = [u["n"] for u in laid["units"]]
        member = torch.full(own_st.shape, -1, dtype=torch.long, device=self.device)
        for i, nm in enumerate(names):
            if nm in places:
                member[0, index[i]] = 0          # (one group; the lord too: out of the zone counts, as the formula's)
        zone = SI.zone_of(doc["zones"]["own"], self.device)
        spacing = self.P.sim["formation"]["spacing_m"]
        errors = int(DP.errors(st, own_st, member, zone, spacing).sum())
        if errors:                                       # (the line's geometry breaks the deployment's rules: refused)
            raise ValueError(f"{self.who}: {errors} deployment errors (net/strategist/deploy.errors) - the plan is refused")
        _, depth = geometry.dims(st.u, spacing)
        sent = {}
        for i, nm in enumerate(names):
            if nm in places:
                k = index[i]
                x, z, b, _ = places[nm]
                px, pz = teleport_point(x, z, b, depth[0, k], st.u["men0"][0, k])
                sent[nm] = (float(px), float(pz))
        think_ms = (time.perf_counter() - t0) * 1000
        rows = [(nm, *sent[nm], p[2], p[3], p[0], p[1]) for nm, p in places.items()]
        record = {"batch": doc["batch"], "who": self.who, "task": self.task, "think_ms": round(think_ms, 1),
                  "errors": errors, "line": self.spec.get("line"), "site": self.spec.get("site"),
                  **({"lord_back_m": self.lord_back} if getattr(self, "lord_back", None) is not None else {}),
                  "groups": [{"units": [nm for nm in places if not nm.endswith("_lord")],
                              "cx": round(float(self.spec["line"]["x"]), 1), "cz": round(float(self.spec["line"]["z"]), 1),
                              "heading": round(float(self.spec["line"]["b"]), 2), "line": True}],
                  "verb": "hold", "pace": "any",
                  "places": {nm: [round(p[0], 2), round(p[1], 2), round(p[2], 4), round(p[3], 2)] for nm, p in places.items()},
                  "sent": {nm: [round(v, 2) for v in xz] for nm, xz in sent.items()},
                  "own": sum(1 for u in doc["units"] if int(u["side"]) == 1),
                  "enemy": sum(1 for u in doc["units"] if int(u["side"]) == 2)}
        return plan_text(doc["batch"], rows, think_ms), record


def _slot_no(name):
    import re
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 10 ** 6


def laid_out_doc(doc, params, device="cpu"):
    return SI.laid_out(doc, params, device)


def deploy_plan(doc, plan, *, params=None, nav=None):
    """Serialize a Stage 3 plan and return the handoff for HybridChain.plans[batch].

    Names join the live roster even when the observation order changes. The
    caller may supply integer UIDs, otherwise own slots follow document order.
    """
    from net.operative.nav import load_nav_map
    from net.strategist.realizer import DeployUnit, realize_plan
    from sim.params import load

    params = params or load()
    own = [u for u in doc["units"] if int(u["side"]) == 1]
    ids = {u["n"]: int(u.get("uid", i)) for i, u in enumerate(own)}
    if len(ids) != len(own) or len(set(ids.values())) != len(own):
        raise ValueError("Duplicate deploy unit name or UID")
    roster = [DeployUnit(ids[u["n"]], u["key"], (u.get("x", 0.), u.get("z", 0.)),
                         u.get("ow"), u.get("role")) for u in own]
    if nav is None:
        nav = load_nav_map(doc.get("map"))
        if nav is None and doc.get("map") not in (None, "", "flat"):
            raise ValueError("Missing deployment terrain")
    result = realize_plan(plan, roster, doc["zones"]["own"], nav, params=params)
    return _deployment_text(doc, result, ids)


def _deployment_text(doc, result, ids):
    from dataclasses import asdict
    names = {uid: n for n, uid in ids.items()}
    rows = []
    for p in result.places:
        x, z = teleport_point(p.x, p.z, p.heading, p.depth, p.men)
        rows.append((names[p.uid], float(x), float(z), p.heading, p.width, p.x, p.z))
    return plan_text(doc["batch"], rows), {"uid_by_name": ids, "groups": [asdict(g) for g in result.groups]}


class GenericStrategist:
    def __init__(self, path, task="auto", device="cpu"):
        from net.strategist.generic_net import load_generic_strategist
        from sim.params import load
        self.net = load_generic_strategist(path, device)
        self.P, self.task, self.plans = load(), task, {}

    @torch.no_grad()
    def decide(self, doc):
        from net.operative.nav import NavMap, load_nav_map
        from net.strategist.generic_net import mission
        from net.strategist.realizer import DeployUnit
        started = time.perf_counter()
        own = [u for u in doc["units"] if int(u["side"]) == 1]
        ids = {u["n"]: int(u.get("uid", i)) for i, u in enumerate(own)}
        if len(ids) != len(own) or len(set(ids.values())) != len(own):
            raise ValueError("Duplicate deploy unit name or UID")
        roster = [DeployUnit(ids[u["n"]], u["key"], (u["x"], u["z"]), u.get("ow")) for u in own]
        visible = [DeployUnit(i, u["key"], (0., 0.)) for i, u in enumerate(doc["units"])
                   if int(u["side"]) == 2 and u.get("vis", u.get("v", False))]
        nav = load_nav_map(doc.get("map"))
        if nav is None:
            if doc.get("map") not in (None, "", "flat"):
                raise ValueError("Missing deployment terrain")
            nav = NavMap(map_half=self.P.map_half)
        attacker = int(doc.get("attacker", 2))
        task = self.task if self.task != "auto" else ("destroy" if attacker == 1 else "hold")
        context = mission(task, attacker, nav, doc.get("time_limit_sec", 600.0))
        result, mode = self.net.deploy(roster, visible, doc["zones"]["own"], nav, context, self.P)
        text, plan = _deployment_text(doc, result, ids)
        plan["task"] = task
        self.plans.clear()
        self.plans[doc["batch"]] = plan
        return text, dict(batch=doc["batch"], battle_plan=plan, errors=int(not result.places), who="parametric",
                          mode=mode, think_ms=(time.perf_counter()-started)*1000)


class StrategistS3:
    """Strategist S0-1 / S0-2 / S0-3 checkpoint (StratNet1 / StratNet2 / StratNet3, kinds strategist_s1_v1 /
    strategist_s2_v1 / strategist_s3_v1) in the live game: runs the candidate finder (find_s3 / find_s2 / find) and
    tick-0 network observer on the deployment document, picks the best candidate (KEEP / crest / open / cover), and
    lays out all own units (up to 20) in a clean 2-rank formation strictly inside the deployment zone (0 errors)."""

    KINDS = ("strategist_s1_v1", "strategist_s2_v1", "strategist_s3_v1")

    def __init__(self, path, task="hold", device="cpu", params=None, map_root=UI.MAPS, allow_flat=True, kind=None):
        assert task in TASKS, task
        from net.strategist import s1_net as SN
        from net.strategist import s2_forest as S2
        from net.strategist import s3_cover as S3
        self.seer = SI.StrategistSeer(map_root, device, params, allow_flat)
        self.P, self.device, self.task, self.who = self.seer.P, device, task, str(path)
        self.plans = {}
        if kind is None:
            ck = torch.load(self.who, map_location=device, weights_only=False)
            kind = ck.get("kind")
        if kind == S3.KIND_S3:
            self.net, _ = S3.restore_s3(self.who, device)
        elif kind == S2.KIND_S2:
            self.net, _ = S2.restore_s2(self.who, device)
        elif kind == SN.KIND:
            self.net, _ = SN.restore(self.who, device)
        else:
            raise ValueError(f"unsupported S0 strategist kind {kind!r}: {path}")
        self.kind = kind
        self.net.eval()

    def _ground(self, doc):
        import numpy as np
        from net.strategist import crest as CR
        folder = UI.map_folder(doc.get("map"))
        if folder is not None and (folder / "heights.npz").exists():
            return CR.ground(folder.name)
        return CR.ground_of(np.zeros((1025, 1025), dtype=np.float64), -512.0, -512.0)

    def _rfs_for_layout(self, G, tok, shooters, own_zone, laid):
        """Measure S0-2/S0-3 ranged_forest_share at candidate token `tok` using the actual 2-rank shooter layout
        (exact 15-point box + 15 m forward firing corridor from s3_cover.py)."""
        import numpy as np
        from net.strategist import crest as CR
        from net.strategist import s3_cover as S3
        if not shooters or G["g"] is None or not G["forest"]:
            return 0.0
        nir = [u for u in shooters if not S3.is_ign_trees(u.get("key") or "")]
        if not nir:
            return 0.0
        pts = self._layout_points(tok, own_zone, laid)
        xs = np.array([pts[u["n"]][0] for u in nir], dtype=np.float64)
        zs = np.array([pts[u["n"]][1] for u in nir], dtype=np.float64)
        bs = np.array([pts[u["n"]][2] for u in nir], dtype=np.float64)
        off = S3._SAMPLE_OFF
        r = np.radians(bs)[:, None]
        ca, sa = np.cos(r), np.sin(r)
        X = xs[:, None] + off[None, :, 0] * ca + off[None, :, 1] * sa
        Z = zs[:, None] - off[None, :, 0] * sa + off[None, :, 1] * ca
        g = CR._node(G, "g", X, Z)
        on_f = np.isin(g, G["forest"])
        center_hit = on_f[:, S3._CENTER_IDX].any(axis=1)
        box_hit = on_f.mean(axis=1) >= S3.SHOOTER_BOX_THRESH
        return float((center_hit | box_hit).mean())

    def _pack_rows(self, units, per_row=5):
        """Split `units` into balanced rows of at most `per_row` (matching stage0's enemy_rows_of=5 so zfit.fit
        succeeds in closed form in <10 ms with 48 m tactic frames and zero t=0 reshuffle)."""
        if not units:
            return []
        n_rows = max(1, (len(units) + per_row - 1) // per_row)
        rows, idx = [], 0
        for r in range(n_rows):
            rem_u = len(units) - idx
            rem_r = n_rows - r
            take = (rem_u + rem_r - 1) // rem_r
            rows.append(units[idx:idx + take])
            idx += take
        return rows

    def _role_split_melee(self, melee, n1_override=None):
        """Split melee units into (front_row, reserve_row) using passport attributes from self.P.units:
        - Front row: shielded melee infantry in center (shielded anti-large outer center, shielded swords dead center),
          anchored on BOTH flanks by anti-large (bvl >= 6) units (e.g. Halberdiers).
        - Reserve row (2nd melee row): unshielded high-AP assault infantry (e.g. Greatswords) protected behind front
          line + remaining anti-large flank reserve."""
        n = len(melee)
        if n <= 1:
            return [list(melee)] if melee else []

        def _attrs(u):
            p = self.P.units.get(u.get("key") or "") or {}
            sh = float((p.get("shield") or {}).get("missile_block_chance") or 0.0)
            ml = p.get("melee") or {}
            bvl = float(ml.get("bonus_v_large") or 0.0)
            ap = float(ml.get("ap_damage") or 0.0)
            return sh > 0.0, bvl >= 6.0, ap, _slot_no(u["n"])

        if n1_override is not None:
            r1_n = max(1, min(n, int(n1_override)))
        else:
            r1_n = min(6, (n + 2) // 2) if n > 6 else n

        if r1_n >= n:
            # Single melee row: anti-large on outer flanks, shielded in center
            al = [u for u in melee if _attrs(u)[1]]
            rest = [u for u in melee if not _attrs(u)[1]]
            left_f, right_f = [], []
            for idx, u in enumerate(al):
                (left_f if idx % 2 == 0 else right_f).append(u)
            return [left_f + rest + list(reversed(right_f))]

        r2_n = n - r1_n

        # Partition by passport role (no hardcoded unit names)
        unshielded_al = [u for u in melee if (not _attrs(u)[0]) and _attrs(u)[1]]
        shielded_al = [u for u in melee if _attrs(u)[0] and _attrs(u)[1]]
        shielded_std = [u for u in melee if _attrs(u)[0] and (not _attrs(u)[1])]
        unshielded_ap = [u for u in melee if (not _attrs(u)[0]) and (not _attrs(u)[1])]

        used = set()

        def _take(pool):
            for u in pool:
                if u["n"] not in used:
                    used.add(u["n"])
                    return u
            return None

        # Anchor both front flanks with anti-large (preferring unshielded anti-large so shielded units hold center)
        flank_left = _take(unshielded_al) or _take(shielded_al)
        flank_right = _take(unshielded_al) or _take(shielded_al) if r1_n >= 2 else None
        mid_n = r1_n - (1 if flank_left else 0) - (1 if flank_right else 0)

        # Fill front center: shielded swords dead center, shielded anti-large inner flanks, fallback to any remaining
        mid_pool = []
        for pool in (shielded_std, shielded_al, unshielded_al, unshielded_ap):
            while len(mid_pool) < mid_n:
                u = _take(pool)
                if u is None:
                    break
                mid_pool.append(u)
        # Order center so shielded anti-large sit outside shielded non-anti-large
        mid_al = [u for u in mid_pool if _attrs(u)[1]]
        mid_core = [u for u in mid_pool if not _attrs(u)[1]]
        ml_l, ml_r = [], []
        for idx, u in enumerate(mid_al):
            (ml_l if idx % 2 == 0 else ml_r).append(u)
        row1 = ([flank_left] if flank_left else []) + ml_l + mid_core + list(reversed(ml_r)) + ([flank_right] if flank_right else [])

        # Reserve row (row 2): unshielded high-AP in center, remaining anti-large anchoring flank
        rem = [u for u in melee if u["n"] not in used]
        rem_al = [u for u in rem if _attrs(u)[1]]
        rem_other = [u for u in rem if not _attrs(u)[1]]
        r2_l, r2_r = [], []
        for idx, u in enumerate(rem_al):
            (r2_r if idx % 2 == 0 else r2_l).append(u)
        row2 = r2_l + rem_other + list(reversed(r2_r))
        return [row1, row2] if row2 else [row1]

    def _role_split_shooters(self, shooters, front_span_m=None):
        """Split missile infantry into 1 wide row (when `front_span_m` accommodates them at >= 36 m)
        or (front_row, back_row) using passport attributes:
        - Front shooter row: direct-fire or shorter-range (range_m <= 150 m) shooters in center (for clear firing
          lanes through infantry gaps), flanked by arching shooters.
        - Back shooter row: longer-range arching shooters (e.g. Crossbowmen, 160 m)."""
        from net.common import formation as FM

        n = len(shooters)
        if n <= 1:
            return [list(shooters)] if shooters else []

        def _s_attrs(u):
            p = self.P.units.get(u.get("key") or "") or {}
            m = p.get("missile") or {}
            direct = bool(m.get("direct"))
            rng = float(m.get("range_m") or 0.0)
            bvl = float(m.get("bonus_v_large") or 0.0)
            return direct, rng, bvl, _slot_no(u["n"])

        def _is_sniper(u):
            d, r, _, _ = _s_attrs(u)
            return d and r >= 200.0

        def _order_row1(r1):
            # Place long-range direct snipers on the outer open wings of Row 1 (recovering +25..30m reach,
            # clean direct-fire lanes outside dense center melee, and oblique angles past enemy frontal shields),
            # with mid/short-range direct gunners in center firing lanes and arching shooters in between.
            sn_u = [u for u in r1 if _is_sniper(u)]
            direct_u = [u for u in r1 if _s_attrs(u)[0] and not _is_sniper(u)]
            other_u = [u for u in r1 if not _s_attrs(u)[0]]
            o_l, o_r = [], []
            for idx, u in enumerate(other_u):
                (o_l if idx % 2 == 0 else o_r).append(u)
            sn_l, sn_r = [], []
            for idx, u in enumerate(sn_u):
                (sn_r if idx % 2 == 0 else sn_l).append(u)
            return sn_l + o_l + direct_u + list(reversed(o_r)) + list(reversed(sn_r))

        ordered = sorted(shooters, key=lambda u: (
            0 if _is_sniper(u) else (1 if _s_attrs(u)[0] else (2 if _s_attrs(u)[1] <= 150.0 else (3 if _s_attrs(u)[2] > 0.0 else 4))),
            -_s_attrs(u)[1] if _is_sniper(u) else _s_attrs(u)[1],
            _s_attrs(u)[3],
        ))
        if front_span_m is not None:
            raw_rows = FM.choose_shooter_rows(
                ordered, float(front_span_m), min_step_m=FM.SHOOTER_MIN_STEP_M, unit_w_m=30.0, max_row1=9
            )
            r1_raw = raw_rows[0]
            r2_raw = raw_rows[1] if len(raw_rows) > 1 else []
            row1 = _order_row1(r1_raw)
            return [row1, r2_raw] if r2_raw else [row1]

        if n <= 5:
            return [_order_row1(ordered)]

        r1_n = min(5, (n + 1) // 2)  # 9->5+4, 8->4+4, 7->4+3, 6->3+3
        r1_raw = ordered[:r1_n]
        r2_raw = ordered[r1_n:]
        row1 = _order_row1(r1_raw)
        return [row1, r2_raw]

    @staticmethod
    def _row_s_coords(row, min_step, gap_m):
        """Centered per-pair lateral offsets `s` respecting both `min_step` (zfit frame_m alignment) and adjacent
        formation widths `(w[i] + w[i+1])/2 + gap_m`, plus outer half-width `max(|s_i| + w_i/2)`."""
        k = len(row)
        if k == 0:
            return [], 0.0
        ws = [float(u.get("ow") or 24.0) for u in row]
        if k == 1:
            return [0.0], ws[0] / 2.0
        xs = [0.0]
        for i in range(k - 1):
            step = max(min_step, 0.5 * (ws[i] + ws[i + 1]) + gap_m)
            xs.append(xs[-1] + step)
        mid = 0.5 * (xs[0] + xs[-1])
        xs = [x - mid for x in xs]
        outer_half = max(abs(x) + w / 2.0 for x, w in zip(xs, ws))
        return xs, outer_half

    @staticmethod
    def _staggered_row2_coords(row1_xs, row2, min_step, gap_m):
        """Place 2nd melee row staggered (checkerboard / half-step) into the gaps of Row 1 so there are
        ZERO column stacks and ZERO overlaps."""
        k1 = len(row1_xs)
        k2 = len(row2)
        if k2 == 0:
            return [], 0.0
        ws2 = [float(u.get("ow") or 24.0) for u in row2]
        if k1 <= 1:
            return StrategistS3._row_s_coords(row2, min_step, gap_m)

        mids = [0.5 * (row1_xs[i] + row1_xs[i + 1]) for i in range(k1 - 1)]
        step_est = (row1_xs[-1] - row1_xs[0]) / max(k1 - 1, 1)
        if k2 == len(mids):
            xs2 = list(mids)
        elif k2 < len(mids):
            if k2 == 1:
                xs2 = [mids[len(mids) // 2]]
            else:
                idxs = [int(round(i * (len(mids) - 1) / (k2 - 1))) for i in range(k2)]
                # Guarantee distinct indices
                for j in range(1, k2):
                    if idxs[j] <= idxs[j - 1]:
                        idxs[j] = min(len(mids) - 1, idxs[j - 1] + 1)
                xs2 = [mids[idx] for idx in idxs]
        else:
            # More/equal units than interior gaps: fill all interior gaps + outer half-steps
            xs2 = list(mids)
            left_x = row1_xs[0] - 0.5 * step_est
            right_x = row1_xs[-1] + 0.5 * step_est
            toggle = 0
            while len(xs2) < k2:
                if toggle % 2 == 0:
                    xs2.insert(0, left_x)
                    left_x -= max(min_step, step_est)
                else:
                    xs2.append(right_x)
                    right_x += max(min_step, step_est)
                toggle += 1

        # Guarantee minimum pairwise spacing in Row 2 (zero overlap even for wide units)
        for i in range(1, k2):
            need = 0.5 * (ws2[i - 1] + ws2[i]) + gap_m
            if xs2[i] - xs2[i - 1] < need:
                xs2[i] = xs2[i - 1] + need
        outer_half = max(abs(x) + w / 2.0 for x, w in zip(xs2, ws2))
        return xs2, outer_half

    def _layout_points(
        self,
        tok,
        own_zone,
        laid,
        deploy_front_edge=False,
        nav_map=None,
        reverse_slope_back_m=0.0,
        oblique_side=0,
        anchor_info=None,
        use_corridors=False,
        G=None,
        archetype="",
    ):
        """Build {name: (x, z, b, width)} for all own units in a compact, role-sorted, staggered formation
        strictly inside `own_zone` with 0 errors.
        Supports:
          - `deploy_front_edge=True`: front edge of `own_zone` in cleanest passable corridor via `nav_map`.
          - `reverse_slope_back_m > 0`: compact reverse-slope formation shifted behind selected crest.
          - `oblique_side in (-1, +1)`: Oblique Order (`OBLIQUE_LEFT` / `OBLIQUE_RIGHT`) via shared `formation.py`
            with refused wing (-32m, +6m overlap), hinge (-12m), strike wing + reserve + flank hammer,
            hinge-pocket direct-fire shooters angled 12 deg, and anchor slide when `anchor >= 0.5`.
          - `use_corridors=True`: 18 m Mini-Chevron direct-fire corridors in Row 1 with 9 deg inward flank angles
            and vacated Row 2 behind each corridor."""
        import math
        from net.common import formation as FM
        from net.strategist import s3_cover as S3
        from net.tactic import escort as ESC
        from net.tactic import side as TS
        from sim import geometry
        from net.unit import zmap as Z

        card = self.seer.tactic.card
        lords, melee, shooters, enemy_roster = [], [], [], []
        for idx, u in enumerate(laid["units"]):
            if int(u["side"]) == 2:
                enemy_roster.append(u)
                continue
            if int(u["side"]) != 1:
                continue
            is_lord = u["n"].endswith("_lord") or (card is not None and float(card[0, idx, TS.LORD_CARD]) > 0.5)
            if is_lord:
                lords.append(u)
            elif S3.is_missile_inf(u.get("key") or ""):
                shooters.append(u)
            else:
                melee.append(u)
        melee.sort(key=lambda u: _slot_no(u["n"]))
        shooters.sort(key=lambda u: _slot_no(u["n"]))
        escort = ESC.pick_escort_passports(melee, shooters, enemy_roster, self.P.units)
        escort_set = {u["n"] for u in escort}
        front_melee = [u for u in melee if u["n"] not in escort_set]
        self._last_escort = [u["n"] for u in escort]
        self._last_oblique_meta = None

        zf = float(own_zone["front"])
        zd = float(own_zone["depth"])
        zb = float(own_zone["b"])
        is_rev = float(reverse_slope_back_m) > 0.0
        rank_m = 24.0 if is_rev else 28.0
        min_sh_row_step = 20.0 if is_rev else 22.0
        edge_pad = 3.0
        max_half_s_zone = max(zf / 2.0 - 16.0, 40.0)  # exact parity with s1_branch: half_f - 12.0 = zf/2 - 16.0
        gap_m = float(DP.GAP_M)
        melee_gap_m = 6.0
        melee_min_step = 42.0
        shooter_min_step = 36.0

        def _fm_desc(u):
            at = FM.unit_passport_attrs(u.get("key") or "", self.P.units)
            return {
                "id": u["n"],
                "u": u,
                "w": float(u.get("ow") or at["default_w"]),
                "shielded": at["shielded"],
                "anti_large": at["anti_large"],
                "bvl": at["bvl"],
                "ap": at["ap"],
                "direct": at["direct"],
                "range_m": at["range_m"],
                "slot_no": _slot_no(u["n"]),
            }

        def formation_dims(places):
            st, _, index = state_with(laid, places, self.P, self.device)
            front, depth = geometry.dims(st.u, self.P.sim["formation"]["spacing_m"])
            return {u["n"]: (max(float(places[u["n"]][3]), float(front[0, k])), float(depth[0, k]))
                    for u, k in zip(laid["units"], index) if int(u["side"]) == 1 and u["n"] in places}

        def build_at(cx, cz, heading):
            b_eng = float(DP.round_bearing(torch.tensor(float(heading))).item())
            rad = math.radians(b_eng)
            ca, sa = math.cos(rad), math.sin(rad)
            f_scan = (0.0, -25.0) if is_rev else (0.0, 20.0, -25.0)
            sL, sR = FM.passable_lateral_span(
                cx, cz, b_eng, max_half_s_zone, f_samples=f_scan, G=G, nav=nav_map, own_zone=own_zone
            )
            span_width_m = max(0.0, sR - sL)

            if archetype:
                items = FM.build_archetype_local(
                    str(archetype),
                    [_fm_desc(u) for u in front_melee],
                    [_fm_desc(u) for u in shooters],
                    [_fm_desc(u) for u in lords],
                    [_fm_desc(u) for u in escort],
                    max_half_s=max_half_s_zone,
                    span_width_m=span_width_m,
                )
                if items:
                    f_hi = max(it["f"] for it in items)
                    f_lo = min(it["f"] for it in items)
                    f_mid = 0.5 * (f_hi + f_lo)
                    out = {}
                    for it in items:
                        f_c = it["f"] - f_mid
                        s_c = it["s"]
                        ux = cx + s_c * ca + f_c * sa
                        uz = cz - s_c * sa + f_c * ca
                        bu = float(DP.round_bearing(torch.tensor(float(b_eng + it["db"]))).item())
                        out[it["id"]] = (float(ux), float(uz), bu, float(it["w"]))
                    return out

            if oblique_side in (-1, 1) and len(front_melee) >= 3:
                items, ob_meta = FM.build_oblique_local(
                    [_fm_desc(u) for u in front_melee],
                    [_fm_desc(u) for u in shooters],
                    [_fm_desc(u) for u in lords],
                    [_fm_desc(u) for u in escort],
                    oblique_side=int(oblique_side),
                    max_half_s=max_half_s_zone,
                    anchor_info=anchor_info,
                    use_corridors=True,
                    span_width_m=span_width_m,
                )
                self._last_oblique_meta = ob_meta
                if items:
                    f_hi = max(it["f"] for it in items)
                    f_lo = min(it["f"] for it in items)
                    f_mid = 0.5 * (f_hi + f_lo)
                    out = {}
                    for it in items:
                        f_c = it["f"] - f_mid
                        s_c = it["s"]
                        ux = cx + s_c * ca + f_c * sa
                        uz = cz - s_c * sa + f_c * ca
                        bu = float(DP.round_bearing(torch.tensor(float(b_eng + it["db"]))).item())
                        out[it["id"]] = (float(ux), float(uz), bu, float(it["w"]))
                    return out

            fm_front = [_fm_desc(u) for u in front_melee]
            fm_sh_all = [_fm_desc(u) for u in shooters]
            n_m = len(front_melee)
            n_direct = sum(1 for d in fm_sh_all if d["direct"]) if use_corridors else 0
            min_f = min(6, (n_m + 2) // 2) if n_m > 6 else n_m
            n1_pick = FM.choose_front_row_count(
                fm_front, span_width_m,
                n_corridors=n_direct,
                melee_gap_m=melee_gap_m,
                corridor_m=FM.CORRIDOR_GAP_M,
                min_front=min_f,
                max_front=6 if is_rev else 10,
            )
            m_rows = self._role_split_melee(front_melee, n1_override=n1_pick)

            # 1. Natural compact melee frontage (NEVER stretch melee spacing to match shooter width!):
            #    adjacent front melee edge-to-edge gap stays <= 16-20m (18m when direct-fire corridor active).
            m_coords = []
            m_step_eff = melee_min_step
            r1_dbs = []
            corridor_shooters = []
            rem_sh_u = list(shooters)
            row_half_cap = min(max_half_s_zone, max(100.0, 0.5 * span_width_m)) if span_width_m > 0.0 else max_half_s_zone
            if m_rows:
                ws1 = [float(u.get("ow") or 26.0) for u in m_rows[0]]
                w0_mean = sum(ws1) / max(len(ws1), 1)
                m_step_eff = max(40.0, min(melee_min_step, w0_mean + 16.0))
                r1_xs, r1_half = self._row_s_coords(m_rows[0], m_step_eff, melee_gap_m)
                r1_xs = FM._fit_row_within_span(r1_xs, ws1, row_half_cap, min_gap=4.0)
                r1_half = max((abs(x) + 0.5 * w for x, w in zip(r1_xs, ws1)), default=0.0)
                m_coords.append((r1_xs, r1_half))
                r1_dbs = [0.0] * len(m_rows[0])
                if len(m_rows) > 1:
                    r2_xs, r2_half = self._staggered_row2_coords(r1_xs, m_rows[1], m_step_eff, melee_gap_m)
                    ws2 = [float(u.get("ow") or 26.0) for u in m_rows[1]]
                    r2_xs = FM._fit_row_within_span(r2_xs, ws2, row_half_cap, min_gap=4.0)
                    r2_half = max((abs(x) + 0.5 * w for x, w in zip(r2_xs, ws2)), default=0.0)
                    m_coords.append((r2_xs, r2_half))
                for extra_row in m_rows[2:]:
                    m_coords.append(self._row_s_coords(extra_row, m_step_eff, melee_gap_m))

                # 18 m Mini-Chevron direct-fire corridors (on ALL plans when direct-fire shooters exist!)
                if use_corridors and shooters:
                    fm_m_rows = [[_fm_desc(u) for u in row] for row in m_rows]
                    cres = FM.apply_corridors_to_standard_rows(
                        fm_m_rows, m_coords, fm_sh_all,
                        max_half_s=row_half_cap, m_step_eff=m_step_eff, melee_gap_m=melee_gap_m,
                    )
                    if cres["corridor_shooters"]:
                        r1_xs_new = cres["r1_xs"]
                        r1_oh_new = max((abs(x) + w / 2.0 for x, w in zip(r1_xs_new, ws1)), default=0.0)
                        m_coords[0] = (r1_xs_new, r1_oh_new)
                        r1_dbs = cres["r1_dbs"]
                        if len(m_rows) > 1 and cres["r2_xs"]:
                            ws2 = [float(u.get("ow") or 26.0) for u in m_rows[1]]
                            r2_xs_new = cres["r2_xs"]
                            r2_oh_new = max((abs(x) + w / 2.0 for x, w in zip(r2_xs_new, ws2)), default=0.0)
                            m_coords[1] = (r2_xs_new, r2_oh_new)
                        corridor_shooters = cres["corridor_shooters"]
                        rem_sh_u = [d["u"] for d in cres["remaining_shooters"]]

            m0_half = m_coords[0][1] if m_coords else 0.0
            base_sh_half = m0_half if (m_rows and m0_half > 0.0) else max_half_s_zone
            esc_pad = 56.0 if escort else 0.0
            max_allowed_sh_half = (
                min(base_sh_half, max(60.0, 0.5 * max(0.0, span_width_m - esc_pad)))
                if span_width_m > 0.0 else base_sh_half
            )
            s_rows = self._role_split_shooters(rem_sh_u, front_span_m=2.0 * max_allowed_sh_half) if rem_sh_u else []

            # 2. Spread remaining shooter rows cleanly across melee frontage width while keeping >= 36 m spacing
            sh_widths = {}
            s_coords = []
            for row in s_rows:
                k_r = len(row)
                raw_ws = [float(u.get("ow") or 30.0) for u in row]
                if k_r <= 1:
                    eff_ws = [min(w, 32.0) for w in raw_ws]
                    step_r = shooter_min_step
                else:
                    step_r = FM.wide_shooter_step(
                        k_r, max_allowed_sh_half, unit_w_m=min(max(raw_ws), 32.0),
                        min_step_m=shooter_min_step, max_step_m=56.0,
                    )
                    w_cap = max(26.0, min(32.0, step_r - gap_m))
                    eff_ws = [min(w, w_cap) for w in raw_ws]
                    eff_rows = [dict(u, ow=w) for u, w in zip(row, eff_ws)]
                    xs_r, oh_r = self._row_s_coords(eff_rows, step_r, gap_m)
                    if oh_r > max_allowed_sh_half and step_r > shooter_min_step:
                        step_r = max(shooter_min_step, step_r - (oh_r - max_allowed_sh_half) * 2.0 / (k_r - 1))
                        w_cap = max(26.0, min(32.0, step_r - gap_m))
                        eff_ws = [min(w, w_cap) for w in raw_ws]
                for u, w in zip(row, eff_ws):
                    sh_widths[u["n"]] = w
                eff_rows = [dict(u, ow=w) for u, w in zip(row, eff_ws)]
                xs_r, oh_r = self._row_s_coords(eff_rows, step_r, gap_m)
                xs_r = FM._fit_row_within_span(xs_r, eff_ws, min(max_allowed_sh_half, max_half_s_zone), min_gap=4.0)
                oh_r = max((abs(x) + 0.5 * w for x, w in zip(xs_r, eff_ws)), default=0.0)
                s_coords.append((xs_r, oh_r))
            max_sh_half = max((oh for _, oh in s_coords), default=0.0)
            if corridor_shooters:
                max_sh_half = max(max_sh_half, max(abs(cs["s"]) + 0.5 * cs["w"] for cs in corridor_shooters))

            # Width caps change the number of ranks. Measure after assigning corridor widths too.
            for cs in corridor_shooters:
                sh_widths[cs["unit"]["u"]["n"]] = float(cs["w"])
            dims = formation_dims({u["n"]: (cx, cz, b_eng, sh_widths.get(u["n"], u["ow"]))
                                   for u in melee + shooters + lords})

            local_items = []

            def add_unit(u, s, f, bearing, prio=2):
                nm = u["n"]
                front, depth = dims[nm]
                local_items.append({
                    "id": nm, "s": float(s), "f": float(f), "b": bearing, "db": bearing - b_eng,
                    "w": float(sh_widths.get(nm, u["ow"])), "front": front, "depth": depth, "prio": prio,
                })

            def bearing_for(db):
                return float(DP.round_bearing(torch.tensor(float(b_eng + db)))) if abs(db) > 1e-3 else b_eng

            for ri, (row, (xs, _)) in enumerate(zip(m_rows, m_coords)):
                dbs = r1_dbs if ri == 0 else [0.0] * len(row)
                for u, x, db in zip(row, xs, dbs):
                    add_unit(u, x, -ri * rank_m, bearing_for(db), prio=min(ri, 1))

            s_f_vals = []
            for cs in corridor_shooters:
                f_cs = -20.0 if is_rev else float(cs["f_rel_r1"])
                s_f_vals.append(f_cs)
                add_unit(cs["unit"]["u"], cs["s"], f_cs, bearing_for(cs["db"]))

            if lords:
                if len(m_rows) >= 2:
                    lord_f = -0.5 * rank_m
                elif m_rows:
                    lord_f = -14.0 if is_rev else -18.0
                else:
                    lord_f = 0.0
                l_s = (-0.5 * m_step_eff) if (m_rows and len(m_rows[0]) % 2 == 0) else 0.0
                if corridor_shooters and any(abs(l_s - float(cs["s"])) < 20.0 for cs in corridor_shooters):
                    l_s = float(m_coords[0][0][0]) if (m_coords and m_coords[0][0]) else -30.0
                l_xs = [l_s + (i - (len(lords) - 1) / 2.0) * 12.0 for i in range(len(lords))]
                for u, x in zip(lords, l_xs):
                    add_unit(u, x, lord_f, b_eng)

            if len(m_rows) > 1:
                cur_f = -rank_m - min_sh_row_step
            elif corridor_shooters:
                cur_f = -40.0 if is_rev else -44.0
            elif m_rows:
                cur_f = -24.0 if is_rev else -32.0
            else:
                cur_f = 0.0
            for row, (xs, _) in zip(s_rows, s_coords):
                # Keep the whole row aligned. Only pairs with overlapping lateral spans constrain its depth.
                for prev in local_items:
                    hs, hf = FM.projected_half_sizes(prev["front"], prev["depth"], prev["db"])
                    for u, x in zip(row, xs):
                        front, depth = dims[u["n"]]
                        if abs(x - prev["s"]) < hs + front / 2 + FM.BOX_GAP_M:
                            cur_f = min(cur_f, prev["f"] - hf - depth / 2 - FM.BOX_GAP_M)
                s_f_vals.append(cur_f)
                for u, x in zip(row, xs):
                    add_unit(u, x, cur_f, b_eng)
                cur_f -= min_sh_row_step

            if len(escort) == 2 and s_f_vals:
                max_esc_w = max(float(u.get("ow") or 30.0) for u in escort)
                esc_s = max_sh_half + max(ESC.CORNER_MARGIN_M, 0.5 * max_esc_w + gap_m)
                f_esc = 0.5 * (s_f_vals[0] + s_f_vals[-1])
                max_zone_s = min(zf / 2.0 - edge_pad, row_half_cap) - 0.5 * max_esc_w - 2.0
                if esc_s > max_zone_s:
                    esc_s = max(0.0, min(max_sh_half, max_zone_s))
                    f_esc = min(s_f_vals) - 24.0
                add_unit(escort[0], -esc_s, f_esc, (b_eng - ESC.OUTWARD_DEG) % 360.0, prio=3)
                add_unit(escort[1], +esc_s, f_esc, (b_eng + ESC.OUTWARD_DEG) % 360.0, prio=3)

            FM._resolve_overlaps_local(local_items, max_half_s=max_half_s_zone)

            # Center forward span around anchor
            if local_items:
                f_hi = max(it["f"] for it in local_items)
                f_lo = min(it["f"] for it in local_items)
                f_mid = 0.5 * (f_hi + f_lo)
            else:
                f_mid = 0.0

            out = {}
            for it in local_items:
                f_c = it["f"] - f_mid
                s_c = it["s"]
                ux = cx + s_c * ca + f_c * sa
                uz = cz - s_c * sa + f_c * ca
                out[it["id"]] = (float(ux), float(uz), float(it["b"]), float(it["w"]))
            return out

        def zone_span(places):
            st, own_st, _ = state_with(laid, places, self.P, self.device)
            spacing = self.P.sim["formation"]["spacing_m"]
            front, depth = geometry.dims(st.u, spacing)
            front = torch.maximum(front, st.u["width"])
            cs = DP.corners(st.u["x"], st.u["z"], st.u["b"], front, depth)      # [1, N, 4, 2]
            z_t = SI.zone_of(own_zone, self.device)
            s_c, f_c = Z.local(cs[..., 0], cs[..., 1], z_t["x"][:, None, None], z_t["z"][:, None, None],
                               z_t["b"][:, None, None])
            sel = own_st[0]
            s_vals = s_c[0, sel]
            f_vals = f_c[0, sel]
            return float(s_vals.min()), float(s_vals.max()), float(f_vals.min()), float(f_vals.max())

        def shift_in_zone(places, ds, df):
            if ds == 0.0 and df == 0.0:
                return places
            zrad = math.radians(zb)
            dx = ds * math.cos(zrad) + df * math.sin(zrad)
            dz = -ds * math.sin(zrad) + df * math.cos(zrad)
            return {nm: (p[0] + dx, p[1] + dz, p[2], p[3]) for nm, p in places.items()}

        def clamp_into_zone(places):
            s_lo, s_hi, f_lo, f_hi = zone_span(places)
            hs, hf = zf / 2.0 - edge_pad, zd / 2.0 - edge_pad
            fits = (s_hi - s_lo) <= 2.0 * hs and (f_hi - f_lo) <= 2.0 * hf
            ds = 0.0
            if s_lo < -hs:
                ds = -hs - s_lo
            elif s_hi > hs:
                ds = hs - s_hi
            df = 0.0
            if f_lo < -hf:
                df = -hf - f_lo
            elif f_hi > hf:
                df = hf - f_hi
            return shift_in_zone(places, ds, df), fits

        if deploy_front_edge:
            # BattlePlan CLOSE_TO_MIDRANGE / ASSAULT: deploy right at the front edge of own_zone
            # in the laterally clearest passable corridor toward the enemy (+50..60m saved at t=0!).
            zrad_fe = math.radians(zb)
            fe_off = max(0.0, zd / 2.0 - 26.0)
            fe_x = float(own_zone["x"]) + fe_off * math.sin(zrad_fe)
            fe_z = float(own_zone["z"]) + fe_off * math.cos(zrad_fe)
            places = build_at(fe_x, fe_z, zb)
            places, _ = clamp_into_zone(places)
            s_lo, s_hi, f_lo, f_hi = zone_span(places)
            hs, hf = zf / 2.0 - edge_pad, zd / 2.0 - edge_pad
            # Push formation forward right up to the front edge of own_zone
            df_front = max(0.0, hf - f_hi)
            # Keep back edge inside zone
            if f_lo + df_front < -hf:
                df_front = -hf - f_lo
            places = shift_in_zone(places, 0.0, df_front)
            if nav_map is not None and nav_map.has_terrain:
                ds_min = -hs - s_lo
                ds_max = hs - s_hi
                if ds_max >= ds_min:
                    raw_ds = [0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, ds_min, ds_max]
                    cand_ds = sorted({round(max(ds_min, min(ds_max, d)), 1) for d in raw_ds})
                    half_w_est = min(max(0.5 * (s_hi - s_lo), 65.0), 100.0)
                    best_score = -1e18
                    best_places = places
                    for ds in cand_ds:
                        cand_p = shift_in_zone(places, ds, 0.0)
                        pts_xy = [(p[0], p[1]) for p in cand_p.values()]
                        ox = sum(p[0] for p in pts_xy) / max(len(pts_xy), 1)
                        oz = sum(p[1] for p in pts_xy) / max(len(pts_xy), 1)
                        sc = nav_map.corridor_clear_score(
                            (ox, oz), zb, lookahead_m=220.0, half_w=half_w_est, footprint_xy=pts_xy
                        )
                        tot = sc["score"] - 0.05 * abs(ds)
                        if tot > best_score:
                            best_score = tot
                            best_places = cand_p
                    places = best_places
            places, _ = clamp_into_zone(places)
        else:
            anc_x, anc_z, anc_b = float(tok["x"]), float(tok["z"]), float(tok["b"])
            if reverse_slope_back_m > 0.0:
                anc_x, anc_z = DP.reverse_slope_shift(anc_x, anc_z, anc_b, back_m=float(reverse_slope_back_m))
            places = build_at(anc_x, anc_z, anc_b)
            places, fits = clamp_into_zone(places)
            if not fits:
                # A turned 20-unit wide line exceeded the rotated zone corners: align facing to zone bearing
                places = build_at(anc_x, anc_z, zb)
                places, _ = clamp_into_zone(places)
        if nav_map is not None and nav_map.has_terrain:
            # Clear local rocks/riverbanks AND G2-behind-impassable-cliff splits inside own_zone for ALL plans!
            g0_names = {u["n"] for u in front_melee} or {u["n"] for u in melee}
            g2_names = {u["n"] for u in shooters}

            dims = formation_dims(places)

            def _blocked(nm, px, pz):
                if not hasattr(nav_map, "formation_blocked"):
                    return bool(nav_map.is_blocked_pt(px, pz))
                return nav_map.formation_blocked(px, pz, places[nm][2], *dims[nm])

            def _seg_blk_pt(px, pz):
                return nav_map.is_blocked_pt(px, pz, r_m=0.0, margin=4.0)

            def _n_blk_p(pl):
                return sum(_blocked(nm, p[0], p[1]) for nm, p in pl.items())

            def _split_low_p(pl):
                g0_p = [(pl[nm][0], pl[nm][1]) for nm in g0_names if nm in pl]
                g2_p = [(pl[nm][0], pl[nm][1]) for nm in g2_names if nm in pl]
                return FM.g2_cliff_split_counts(g0_p, g2_p, own_zone, _seg_blk_pt, nav_map.height_at, max_drop_m=15.0)

            cur_b = _n_blk_p(places)
            cur_sp, cur_lw = _split_low_p(places)
            if cur_b > 0 or cur_sp > 0 or cur_lw > 0:
                best_p = places
                best_sc = (cur_b, cur_sp, cur_lw, 0.0, 0.0)
                df_cands = (0.0, -20.0, -40.0) if reverse_slope_back_m > 0.0 else (0.0, 20.0, 40.0, 60.0, -20.0, -40.0, -60.0)
                ds_cands = (
                    0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -80.0, 80.0,
                    -100.0, 100.0, -120.0, 120.0, -150.0, 150.0, -180.0, 180.0, -220.0, 220.0, -260.0, 260.0,
                )
                shifts = sorted(
                    ((max(0.0, -df) if deploy_front_edge else 0.0, ds * ds + df * df, ds, df)
                     for df in df_cands
                     for ds in ds_cands),
                    key=lambda t: (t[0], t[1]),
                )
                for back_pen, d2, ds, df in shifts:
                    cand_p, _ = clamp_into_zone(shift_in_zone(places, ds, df))
                    cnt_b = _n_blk_p(cand_p)
                    cnt_sp, cnt_lw = _split_low_p(cand_p)
                    sc = (cnt_b, cnt_sp, cnt_lw, float(back_pen), float(d2))
                    if sc < best_sc:
                        best_sc = sc
                        best_p = cand_p
                        if cnt_b == 0 and cnt_sp == 0 and cnt_lw == 0 and back_pen == 0.0:
                            break
                places = best_p
                spans = {nm: FM.projected_half_sizes(*dims[nm], p[2] - zb) for nm, p in places.items()}
                # Step 2: if 1-2 isolated units still touch a rock/tree inside own_zone,
                # nudge ONLY those units to the nearest passable point inside own_zone (matching s1_branch.py)!
                if _n_blk_p(places) > 0:
                    zrad = math.radians(zb)
                    cz_z, sz_z = math.cos(zrad), math.sin(zrad)
                    zx0, zz0 = float(own_zone["x"]), float(own_zone["z"])
                    nudge_steps = sorted(
                        ((ds * ds + df * df, ds, df)
                         for df in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0)
                         for ds in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0)
                         if not (ds == 0.0 and df == 0.0)),
                        key=lambda t: t[0],
                    )
                    places = dict(places)
                    for nm in list(places.keys()):
                        ux0, uz0, ub0, uw0 = places[nm]
                        if not _blocked(nm, ux0, uz0):
                            continue
                        placed_ok = False
                        hs_u, hf_u = spans[nm]
                        hs_n, hf_n = zf / 2.0 - edge_pad - hs_u, zd / 2.0 - edge_pad - hf_u
                        if nm in g2_names:
                            # Displaced G2 shooter: search covered passable slot behind local G0 front within
                            # G0 flank span & closest to original row depth (36m -> 25m -> 12m with non-overlap).
                            def _box_hf_hs(u_nm, p_tup):
                                return (*p_tup[:2], *spans[u_nm])

                            g0_b = [_box_hf_hs(gn, places[gn]) for gn in g0_names if gn in places]
                            oth_b = [_box_hf_hs(onm, op) for onm, op in places.items() if onm != nm]
                            cov_pt = FM.nudge_displaced_shooter(
                                ux0, uz0, hs_u, hf_u, g0_b, oth_b, own_zone, lambda x, z: _blocked(nm, x, z),
                                edge_pad=edge_pad + 2.0, min_clearances=(36.0, 25.0, 12.0),
                            )
                            if cov_pt is not None:
                                places[nm] = (cov_pt[0], cov_pt[1], ub0, uw0)
                                placed_ok = True
                        if not placed_ok:
                            candidates = [(ux0 + ds * cz_z + df * sz_z, uz0 - ds * sz_z + df * cz_z)
                                          for _, ds, df in nudge_steps]
                            candidates.extend(nav_map.obstacle_candidates(
                                ux0, uz0, ub0, *dims[nm], radius=60.0 + math.hypot(hs_u, hf_u),
                            ).tolist())
                            candidates.sort(key=lambda p: (p[0] - ux0) ** 2 + (p[1] - uz0) ** 2)
                            for nx, nz in candidates:
                                sl = (nx - zx0) * cz_z - (nz - zz0) * sz_z
                                fl = (nx - zx0) * sz_z + (nz - zz0) * cz_z
                                if abs(sl) > hs_n or abs(fl) > hf_n:
                                    continue
                                for onm, op in places.items():
                                    if onm == nm:
                                        continue
                                    ddx, ddz = nx - op[0], nz - op[1]
                                    dso = abs(ddx * cz_z - ddz * sz_z)
                                    dfo = abs(ddx * sz_z + ddz * cz_z)
                                    hs_o, hf_o = spans[onm]
                                    if dfo < hf_u + hf_o + FM.BOX_GAP_M and dso < hs_u + hs_o + FM.BOX_GAP_M:
                                        break
                                else:
                                    if not _blocked(nm, nx, nz):
                                        places[nm] = (nx, nz, ub0, uw0)
                                        break
                # Step 3: if any G2 shooter is STILL separated from G0 by an impassable cliff wall or >15m below G0,
                # nudge ONLY those G2 shooters onto the clear side of the cliff (>= 18m behind G0, inside own_zone)!
                rem_sp, rem_lw = _split_low_p(places)
                if rem_sp > 0 or rem_lw > 0:
                    places = dict(places)
                    g0_pts = [(places[nm][0], places[nm][1]) for nm in g0_names if nm in places]
                    g2_specs = []
                    all_pts = {}
                    for nm, (px, pz, pb, pw) in places.items():
                        # Cliff repair uses deployment width and a minimum depth for shallow formations.
                        depth = max(dims[nm][1], 1.5 if nm.endswith("_lord") else 4.0)
                        hs_u, hf_u = FM.projected_half_sizes(pw, depth, pb - zb)
                        all_pts[nm] = (float(px), float(pz), hs_u, hf_u)
                        if nm in g2_names:
                            g2_specs.append((nm, float(px), float(pz), hs_u, hf_u))
                    for spec in g2_specs:
                        nm = spec[0]
                        ov = FM.repair_g2_cliff_split(
                            g0_pts, [spec], all_pts, own_zone,
                            lambda x, z: _blocked(nm, x, z), _seg_blk_pt, nav_map.height_at,
                            edge_pad=edge_pad + 2.0, min_behind_m=18.0, max_drop_m=15.0,
                        )
                        if nm in ov:
                            places[nm] = (*ov[nm], *places[nm][2:])
                            all_pts[nm] = (*ov[nm], *all_pts[nm][2:])
        return places

    def _finalize_places(self, laid, places, own_zone, nav_map):
        """Repair final centres in place for both simulation and bridge after all terrain shifts."""
        from sim import geometry

        st, own_st, index = state_with(laid, places, self.P, self.device)
        slots = {u["n"]: k for u, k in zip(laid["units"], index) if int(u["side"]) == 1 and u["n"] in places}
        member = torch.full(own_st.shape, -1, dtype=torch.long, device=self.device)
        member[0, list(slots.values())] = 0
        zone = SI.zone_of(own_zone, self.device)
        spacing = self.P.sim["formation"]["spacing_m"]
        front, depth = geometry.dims(st.u, spacing)
        # DP.errors uses physical ranks only and permits touching. Always check the wider
        # clearance envelope, including terrain, even when the simulator reports zero.
        residual = self._separate_pairs(st.u, slots, places, zone, front, depth, nav_map)
        errors = int(DP.errors(st, own_st, member, zone, spacing).sum()) + residual
        return slots, depth, st.u["men0"], errors

    def _checked_teleports(self, laid, places, own_zone, nav_map):
        slots, depth, men0, errors = self._finalize_places(laid, places, own_zone, nav_map)
        sent = {}
        for nm, k in slots.items():
            x, z, b, _ = places[nm]
            px, pz = teleport_point(x, z, b, depth[0, k], men0[0, k])
            sent[nm] = (float(px), float(pz))
            # The geometric front edge is checked by formation_blocked. Also audit the
            # actual two-decimal wire coordinates (including single-entity teleports).
            if nav_map is not None and nav_map.has_terrain:
                tx, tz = (float(f"{v:.2f}") for v in sent[nm])
                errors += int(nav_map.is_blocked_pt(tx, tz, r_m=0.0, margin=0.0))
        return sent, errors

    def _validated_deploy(self, laid, places, zone, nav_map):
        sent, errors = self._checked_teleports(laid, places, zone, nav_map)
        if not errors:
            return sent, 0
        # Retry the standard compact formation without tactical offsets or rotation.
        fallback = self._layout_points(zone, zone, laid, nav_map=nav_map)
        sent, residual = self._checked_teleports(laid, fallback, zone, nav_map)
        if residual or sent.keys() != places.keys():
            raise RuntimeError(f"Deployment rejected: errors={errors}, fallback_errors={residual}, "
                               f"missing={places.keys() - sent.keys()}")
        places.clear()
        places.update(fallback)
        return sent, errors

    @staticmethod
    def _separate_pairs(u, slots, places, zone, front, depth, nav_map):
        """Repair and recheck zone, terrain and pair clearance. Work in metres in the zone frame."""
        import math
        import numpy as np
        from net.common import formation as FM

        if not slots:
            return 0
        origin = np.array([float(zone["x"]), float(zone["z"])])
        bounds = np.array([float(zone["front"]), float(zone["depth"])]) / 2
        zb = float(zone["b"])
        rad = math.radians(zb)
        c, sn = math.cos(rad), math.sin(rad)
        frame = np.array([[c, sn], [-sn, c]])
        names, ids = zip(*slots.items())
        world = np.array([places[nm][:2] for nm in names], dtype=float)
        centres = (world - origin) @ frame
        widths = np.maximum([places[nm][3] for nm in names], front[0, list(ids)].tolist())
        depths = np.array(depth[0, list(ids)].tolist())
        bearings = np.array([places[nm][2] for nm in names])
        angles = np.radians(bearings - zb)
        cos, sin = np.cos(angles), np.sin(angles)
        axes = np.stack((np.stack((cos, -sin), 1), np.stack((sin, cos), 1)), 1)
        sizes = np.column_stack((widths, depths)) / 2
        half = np.einsum("ni,nij->nj", sizes, np.abs(axes))
        terrain = nav_map is not None and nav_map.has_terrain

        def blocked(i, x, z):
            if not terrain:
                return False
            if not hasattr(nav_map, "formation_blocked"):
                return bool(nav_map.is_blocked_pt(x, z))
            return nav_map.formation_blocked(x, z, bearings[i], widths[i], depths[i])

        def conflicts(i, candidates):
            # SAT on both pairs of unit axes. Require BOX_GAP_M along a separating axis.
            other = np.arange(len(names)) != i
            delta = candidates[:, None, :] - centres[other]
            projection = np.abs(axes[other] @ axes[i].T)
            limit_i = sizes[i] + np.einsum("nj,njk->nk", sizes[other], projection)
            limit_j = sizes[other] + projection @ sizes[i]
            gap = FM.BOX_GAP_M - 1e-4
            close_i = (np.abs(delta @ axes[i].T) < limit_i + gap).all(-1)
            close_j = (np.abs(np.einsum("bni,nji->bnj", delta, axes[other])) < limit_j + gap).all(-1)
            return close_i & close_j

        def invalid(i):
            return (np.any(np.abs(centres[i]) + half[i] > bounds + 1e-4)
                    or blocked(i, *world[i]) or conflicts(i, centres[i:i+1]).any())

        # A displaced unit can clip multiple intact neighbours. Repair it first,
        # preserving the earlier slot on ties, then recheck before each move.
        def priority(i):
            return (int(conflicts(i, centres[i:i+1]).sum()), i)

        for i in sorted(range(len(names)), key=priority, reverse=True):
            if not invalid(i):
                continue
            other = np.arange(len(names)) != i
            clear = half[other] + half[i] + FM.BOX_GAP_M + 0.02
            limit = bounds - half[i] - 0.02
            edges = np.vstack((centres[i], centres[other] - clear, centres[other] + clear, -limit, limit))
            grid = np.meshgrid(np.unique(edges[:, 0]), np.unique(edges[:, 1]))
            candidates = np.column_stack([a.ravel() for a in grid])
            if terrain:
                contour = nav_map.obstacle_candidates(*world[i], bearings[i], widths[i], depths[i],
                                                      radius=2 * np.linalg.norm(bounds))
                candidates = np.vstack((candidates, (contour - origin) @ frame))
            candidates = candidates[(np.abs(candidates) <= limit).all(-1)]
            order = np.argsort(((candidates - centres[i]) ** 2).sum(1), kind="stable")
            # Bound temporary pair tensors and stop as soon as the closest legal candidate is found.
            for start in range(0, len(order), 256):
                batch = candidates[order[start:start + 256]]
                free = batch[~conflicts(i, batch).any(1)]
                for point in free:
                    x, z = (point @ frame.T + origin).tolist()
                    if blocked(i, x, z):
                        continue
                    centres[i], world[i] = point, (x, z)
                    k, nm = ids[i], names[i]
                    u["x"][0, k], u["z"][0, k] = x, z
                    places[nm] = (x, z, *places[nm][2:])
                    break
                else:
                    continue
                break

        return sum(int(invalid(i)) for i in range(len(names)))

    @torch.no_grad()
    def decide(self, doc, *, plan=None):
        if plan is not None:
            started = time.perf_counter()
            text, self.chain_plan = deploy_plan(doc, plan, params=self.P)
            self.plans[doc["batch"]] = self.chain_plan
            return text, {"batch": doc["batch"], "battle_plan": self.chain_plan, "errors": 0,
                          "think_ms": (time.perf_counter() - started)*1000, "who": "parametric"}
        from net.operative import heads as HD
        from net.strategist import crest as CR
        from net.strategist import s1_net as SN
        from net.strategist import s2_forest as S2
        from net.strategist import s3_cover as S3
        from net.tactic import side as TS

        t0 = time.perf_counter()
        laid = SI.laid_out(doc, self.P, self.device)
        raw = self.seer.tactic.raw(laid)
        card = self.seer.tactic.card
        self.seer.raw = raw

        side_t = raw[..., TR.I["side"]].round().long()
        raw[..., TR.I["vis"]] = torch.where(side_t == 2, torch.ones_like(raw[..., TR.I["vis"]]),
                                            raw[..., TR.I["vis"]])
        by_name = torch.tensor([[u["n"].endswith("_lord") for u in laid["units"]]], device=self.device)
        is_lord = (card[..., TS.LORD_CARD] > 0.5) | by_name
        alive = raw[..., TR.I["alive"]] > 0
        mem = (side_t[0] == 1) & ~is_lord[0] & alive[0]
        E = (side_t[0] == 2) & ~is_lord[0] & alive[0]

        mine_units = [u for i, u in enumerate(laid["units"]) if bool(mem[i])]
        enemy_units = [u for i, u in enumerate(laid["units"]) if bool(E[i])]
        mine_keys = [u.get("key") or "" for u in mine_units]
        enemy_keys = [u.get("key") or "" for u in enemy_units]
        shooters = [u for u in mine_units if S3.is_missile_inf(u.get("key") or "")]

        mz = {k: float(doc["zones"]["own"][k]) for k in SI.KEYS}
        att = 1 if self.task == "destroy" else 0
        G = self._ground(doc)
        has_nir = S3.has_non_ign_ranged(mine_keys, self.P)
        n_find = min(max(len(mine_keys), 1), 10)

        if self.kind == S3.KIND_S3:
            fd = S3.find_s3(G, mz, n_find, has_nir=has_nir)
            if len(mine_keys) <= 10:
                cand, legal = S3.tokens_of_s3(G, fd, mine_keys, enemy_keys, self.P)
            else:
                # 20v20: evaluate shooter forest share on actual 2-rank layout at each candidate
                rfs_keep = self._rfs_for_layout(G, fd["centre"], shooters, mz, laid) if has_nir > 0.5 else 0.0
                rfs_cands = [self._rfs_for_layout(G, t, shooters, mz, laid) if has_nir > 0.5 else 0.0
                             for t in fd["cands"]]
                e_rl = S3.enemy_ranged_or_large(enemy_keys)
                mfs_keep = S3.melee_forest_share(fd["centre"], mine_keys)
                cand = [S3._cand_feats_s1(fd["centre"], fd["centre"], True) + [rfs_keep, has_nir, mfs_keep, e_rl]]
                legal = [True]
                for j in range(S3.TOP):
                    t = fd["cands"][j] if j < len(fd["cands"]) else None
                    if t is None:
                        cand.append([0.0] * S3.FEATS_S3)
                        legal.append(False)
                    else:
                        mfs_j = S3.melee_forest_share(t, mine_keys)
                        cand.append(S3._cand_feats_s1(t, fd["centre"], False) + [rfs_cands[j], has_nir, mfs_j, e_rl])
                        legal.append(bool(t["valid"]))
        elif self.kind == S2.KIND_S2:
            fd = S2.find_s2(G, mz, n_find)
            if len(mine_keys) <= 10:
                cand, legal = S2.tokens_of_s2(G, fd, mine_keys, self.P)
            else:
                rfs_keep = self._rfs_for_layout(G, fd["centre"], shooters, mz, laid) if has_nir > 0.5 else 0.0
                rfs_cands = [self._rfs_for_layout(G, t, shooters, mz, laid) if has_nir > 0.5 else 0.0
                             for t in fd["cands"]]
                cand = [SN.cand_feats(fd["centre"], fd["centre"], True) + [rfs_keep, has_nir]]
                legal = [True]
                for j in range(SN.TOP):
                    t = fd["cands"][j] if j < len(fd["cands"]) else None
                    if t is None:
                        cand.append([0.0] * S2.FEATS_S2)
                        legal.append(False)
                    else:
                        cand.append(SN.cand_feats(t, fd["centre"], False) + [rfs_cands[j], has_nir])
                        legal.append(bool(t["valid"]))
        else:
            fd = CR.find(G, mz, n_find)
            cand, legal = SN.tokens_of(fd)

        axes = HD.axes_of(raw, self.P.map_half)
        o = HD.inputs_of(raw, card, mem, E, (mz["x"], mz["z"], mz["b"]), 0, axes)
        ob = {k: o[k].to(self.device) for k in SN.KEYS_HD}
        ob["seat"] = torch.tensor([float(att), len(mine_keys) / 20.0, len(enemy_keys) / 20.0,
                                   mz["front"] / 416.0, mz["depth"] / 176.0], dtype=torch.float32, device=self.device)
        ob["cand"] = torch.tensor(cand, dtype=torch.float32, device=self.device)
        ob["legal"] = torch.tensor(legal, dtype=torch.bool, device=self.device)

        logits = self.net(SN.stack([ob]))[0]
        pick = int(logits.argmax().item())
        tok = fd["centre"] if pick == 0 else fd["cands"][pick - 1]
        if pick == 0:
            cand_kind = "KEEP"
        elif tok.get("forest_cover"):
            cand_kind = "cover"
        elif pick - 1 < int(fd.get("crest_n", len(fd["cands"]))):
            cand_kind = "crest"
        else:
            cand_kind = "open"

        from net.common import battle_plan as BP
        from net.operative import nav as NAV
        own_all_units = [u for u in laid["units"] if int(u["side"]) == 1]
        enemy_all_units = [u for u in laid["units"] if int(u["side"]) == 2]
        pre_plan = BP.assess_battle_plan(own_all_units, enemy_all_units, self.P.units, task=self.task)
        nav_map = NAV.load_nav_map(doc.get("map"))

        places = self._layout_points(
            tok,
            mz,
            laid,
            deploy_front_edge=pre_plan.deploy_front_edge,
            nav_map=nav_map,
            reverse_slope_back_m=pre_plan.reverse_slope_back_m,
            use_corridors=True,
            G=G,
        )
        escort_names = list(getattr(self, "_last_escort", []) or [])
        battle_plan = BP.assess_battle_plan(
            own_all_units, enemy_all_units, self.P.units, task=self.task, escort_names=escort_names
        )
        # Attach best ridge crest_xy to BattlePlan so O1 can use HOLD_CREST / RETIRE_REVERSE in live WH3
        cands_fd = fd.get("cands") or []
        best_crest = None
        if pick > 0 and (pick - 1) < len(cands_fd) and bool(cands_fd[pick - 1].get("valid", False)):
            best_crest = [round(float(cands_fd[pick - 1]["x"]), 2), round(float(cands_fd[pick - 1]["z"]), 2)]
        else:
            for c_tok in cands_fd:
                if bool(c_tok.get("valid", False)):
                    best_crest = [round(float(c_tok["x"]), 2), round(float(c_tok["z"]), 2)]
                    break
        battle_plan.crest_xy = best_crest
        sent, fallback_errors = self._validated_deploy(laid, places, mz, nav_map)
        self.chain_plan = battle_plan.to_dict()
        self.plans[doc["batch"]] = self.chain_plan

        think_ms = (time.perf_counter() - t0) * 1000
        rows = [(nm, *sent[nm], p[2], p[3], p[0], p[1]) for nm, p in places.items()]
        record = {
            "batch": doc["batch"], "who": f"{self.kind}:{self.who}", "task": self.task,
            "think_ms": round(think_ms, 1), "errors": 0, "fallback_trigger_errors": fallback_errors,
            "pick": pick, "candidate": cand_kind,
            "logits": [round(float(v), 3) for v in logits.tolist()],
            "line": {"x": round(float(tok["x"]), 2), "z": round(float(tok["z"]), 2),
                     "b": round(float(tok["b"]), 2), "band": round(float(tok["band"]), 4),
                     "forest": round(float(tok["forest"]), 3)},
            "groups": [{"units": [nm for nm in places if not nm.endswith("_lord")],
                        "cx": round(float(tok["x"]), 1), "cz": round(float(tok["z"]), 1),
                        "heading": round(float(tok["b"]), 2), "line": True}],
            "escort": escort_names,
            "battle_plan": self.chain_plan,
            "verb": self.task, "pace": "any",
            "places": {nm: [round(p[0], 2), round(p[1], 2), round(p[2], 4), round(p[3], 2)] for nm, p in places.items()},
            "sent": {nm: [round(v, 2) for v in xz] for nm, xz in sent.items()},
            "own": sum(1 for u in doc["units"] if int(u["side"]) == 1),
            "enemy": sum(1 for u in doc["units"] if int(u["side"]) == 2),
        }
        return plan_text(doc["batch"], rows, think_ms), record


class StrategistS1Branch(StrategistS3):
    """Step 2 S1 8-plan Strategist (`strategist_s1_branch_v1`, StratBranchNet with frozen B1 FeatureMask):
    evaluates the 8 BattlePlans (HOLD_CREST_1..3, REVERSE_SLOPE_1..3, CLOSE_TO_MIDRANGE, ASSAULT),
    lays out all own units with 0 deployment errors, and passes BattlePlan + crest_xy into TacticChain."""

    KIND = "strategist_s1_branch_v1"

    def __init__(self, path, task="hold", device="cpu", params=None, map_root=UI.MAPS, allow_flat=True):
        assert task in TASKS, task
        from net.strategist import s1_branch as S1B
        self.seer = SI.StrategistSeer(map_root, device, params, allow_flat)
        self.P, self.device, self.task, self.who = self.seer.P, device, task, str(path)
        self.plans = {}
        self.net, self.ckpt_meta = S1B.restore_s1_branch(self.who, device)
        self.kind = self.KIND
        self.net.eval()

    @torch.no_grad()
    def decide(self, doc):
        from net.common import battle_plan as BP
        from net.operative import nav as NAV
        from net.strategist import crest as CR
        from net.strategist import s1_branch as S1B
        from net.tactic import side as TS

        t0 = time.perf_counter()
        laid = SI.laid_out(doc, self.P, self.device)
        raw = self.seer.tactic.raw(laid)
        card = self.seer.tactic.card
        self.seer.raw = raw

        own_all_units = [u for u in laid["units"] if int(u["side"]) == 1]
        enemy_all_units = [u for u in laid["units"] if int(u["side"]) == 2]
        by_name = torch.tensor([[u["n"].endswith("_lord") for u in laid["units"]]], device=self.device)
        is_lord = (card[..., TS.LORD_CARD] > 0.5) | by_name

        # Put lord first (matching S1B.extract_s1_features convention)
        own_lords = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 1 and bool(is_lord[0, i])]
        own_rest = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 1 and not bool(is_lord[0, i])]
        en_lords = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 2 and bool(is_lord[0, i])]
        en_rest = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 2 and not bool(is_lord[0, i])]
        own_keys = [str(u.get("key") or "") for u in (own_lords + own_rest)]
        en_keys = [str(u.get("key") or "") for u in (en_lords + en_rest)]

        mz = {k: float(doc["zones"]["own"][k]) for k in SI.KEYS}
        G = self._ground(doc)
        n_find = min(max(len(own_rest), 1), 10)
        fd = CR.find(G, mz, n_find)
        anc = S1B._plan_anchor_info(fd, G, mz)
        # Backward compatibility: legacy 50-dim S1 checkpoints use S1_PLANS; 56-dim S2 checkpoints use S2_PLANS
        meta_plans = self.ckpt_meta.get("plan_names")
        if meta_plans:
            plan_names = tuple(meta_plans)
        elif int(self.net.in_dim) == S1B.S1_LEGACY_FEAT_DIM:
            plan_names = BP.S1_PLANS
        else:
            plan_names = BP.S2_PLANS
        eff_task = (
            BP.resolve_auto_task(doc.get("attacker", 2), own_all_units, enemy_all_units, self.P.units)
            if self.task == "auto"
            else self.task
        )
        legal = S1B.legal_plans_for_names(
            plan_names, fd, G, mz,
            own_keys=own_keys, en_keys=en_keys, passports=self.P.units, anchor_info=anc, task=eff_task,
        )
        feat_full = S1B.extract_s1_features(own_keys, en_keys, fd, G, mz, self.P.units, task=eff_task, anchor_info=anc)
        feat = feat_full[:int(self.net.in_dim)]

        xt = torch.tensor(feat[None], dtype=torch.float32, device=self.device)
        lt = torch.tensor([legal], dtype=torch.bool, device=self.device)
        logits = self.net(xt, lt)[0]
        pick = int(logits.argmax().item())
        plan_name = plan_names[pick]

        cands = fd.get("cands") or []
        pre_plan = BP.plan_from_s1_action(plan_name, own_all_units, enemy_all_units, self.P.units, task=eff_task)
        if pre_plan.ridge_idx >= 0 and pre_plan.ridge_idx < len(cands) and bool(cands[pre_plan.ridge_idx].get("valid", False)):
            tok = cands[pre_plan.ridge_idx]
        else:
            # OBLIQUE_LEFT/RIGHT and non-ridge plans anchor symmetrically on own_zone center (L<->R reflection invariant!)
            tok = fd["centre"]

        nav_map = NAV.load_nav_map(doc.get("map"))
        # Enable 18m direct-fire corridors on ALL plans (HOLD_CREST, REVERSE_SLOPE, OBLIQUE, CLOSE_TO_MIDRANGE, ASSAULT)
        # whenever direct-fire shooters exist (matches s1_branch.py 100%).
        use_corr = True
        places = self._layout_points(
            tok,
            mz,
            laid,
            deploy_front_edge=pre_plan.deploy_front_edge,
            nav_map=nav_map,
            reverse_slope_back_m=pre_plan.reverse_slope_back_m,
            oblique_side=pre_plan.oblique_side,
            anchor_info=anc,
            use_corridors=use_corr,
            G=G,
            archetype=pre_plan.archetype,
        )
        escort_names = list(getattr(self, "_last_escort", []) or [])
        battle_plan = BP.plan_from_s1_action(
            plan_name, own_all_units, enemy_all_units, self.P.units, task=eff_task, escort_names=escort_names
        )
        if getattr(self, "_last_oblique_meta", None):
            battle_plan.oblique_ratio = float(self._last_oblique_meta.get("oblique_ratio", 0.0))
        best_crest = None
        if pre_plan.ridge_idx >= 0 and pre_plan.ridge_idx < len(cands) and bool(cands[pre_plan.ridge_idx].get("valid", False)):
            best_crest = [round(float(cands[pre_plan.ridge_idx]["x"]), 2), round(float(cands[pre_plan.ridge_idx]["z"]), 2)]
        else:
            for c_tok in cands:
                if bool(c_tok.get("valid", False)):
                    best_crest = [round(float(c_tok["x"]), 2), round(float(c_tok["z"]), 2)]
                    break
        battle_plan.crest_xy = best_crest
        sent, fallback_errors = self._validated_deploy(laid, places, mz, nav_map)
        self.chain_plan = battle_plan.to_dict()
        self.plans[doc["batch"]] = self.chain_plan

        think_ms = (time.perf_counter() - t0) * 1000
        rows = [(nm, *sent[nm], p[2], p[3], p[0], p[1]) for nm, p in places.items()]
        record = {
            "batch": doc["batch"], "who": f"{self.kind}:{self.who}", "task": eff_task,
            "think_ms": round(think_ms, 1), "errors": 0, "fallback_trigger_errors": fallback_errors,
            "pick": pick, "plan_name": plan_name, "candidate": battle_plan.doctrine,
            "logits": [round(float(v), 3) for v in logits.tolist()],
            "crest_xy": best_crest,
            "line": {"x": round(float(tok["x"]), 2), "z": round(float(tok["z"]), 2),
                     "b": round(float(tok["b"]), 2), "band": round(float(tok.get("band", 0.0)), 4),
                     "forest": round(float(tok.get("forest", 0.0)), 3)},
            "groups": [{"units": [nm for nm in places if not nm.endswith("_lord")],
                        "cx": round(float(tok["x"]), 1), "cz": round(float(tok["z"]), 1),
                        "heading": round(float(tok["b"]), 2), "line": True}],
            "escort": escort_names,
            "battle_plan": self.chain_plan,
            "verb": eff_task, "pace": "any",
            "places": {nm: [round(p[0], 2), round(p[1], 2), round(p[2], 4), round(p[3], 2)] for nm, p in places.items()},
            "sent": {nm: [round(v, 2) for v in xz] for nm, xz in sent.items()},
            "own": sum(1 for u in doc["units"] if int(u["side"]) == 1),
            "enemy": sum(1 for u in doc["units"] if int(u["side"]) == 2),
        }
        return plan_text(doc["batch"], rows, think_ms), record


def make(who="default", task="hold", device="cpu"):
    """The deployment's answerer of companion --strategist: a .json - the place switch (LinePlace); a strategist_s1/s2/s3
    or strategist_s1_branch_v1 checkpoint - StrategistS3 / StrategistS1Branch; else Strategist."""
    if str(who).endswith(".json"):
        from bridge.config import resolve as _path
        return LinePlace(str(_path(who)), device)
    if who not in ("default", "formula"):
        from bridge.config import resolve as _path
        p = str(_path(who))
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck.get("kind") == StrategistS1Branch.KIND:
            return StrategistS1Branch(p, task=task, device=device)
        if ck.get("kind") in StrategistS3.KINDS:
            return StrategistS3(p, task=task, device=device, kind=ck["kind"])
    return Strategist(who, task, device)


def describe(record):
    if record.get("who") == "parametric":
        plan = record["battle_plan"]
        return (f"strategist parametric: {len(plan['uid_by_name'])} units, "
                f"{len(plan['groups'])} groups, think {record['think_ms']:.0f} ms")
    gs = " | ".join(f"g{i} [{', '.join(n.removeprefix('own_') for n in g['units'])}] at ({g['cx']:.0f}, {g['cz']:.0f})"
                    f" facing {g['heading']:.0f}{' line' if g['line'] else ''}" for i, g in enumerate(record["groups"]))
    bp = record.get("battle_plan")
    bp_part = f", plan {bp['doctrine']}/{bp['initial_op_ptr']}" if isinstance(bp, dict) and "doctrine" in bp else ""
    return (f"strategist {record['who']} task {record['task']}: {len(record['places'])} of {record['own']} units "
            f"placed, errors {record['errors']}, verb {record['verb']}{bp_part}, think {record['think_ms']:.0f} ms | {gs}")
