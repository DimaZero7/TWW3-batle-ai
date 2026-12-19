"""Cross-runtime deployment, strategic handoff and FP32 inference contracts."""
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bridge.companion import deploy
from bridge.companion.hybrid_chain import HybridChain
from contract import test_tactic_bridge_parity_torch as TP
from net.common import vision_v2 as vision
from net.common.hybrid_snapshot import HybridRollout
from net.common.intent import IntentState, MissionContext, encode_intent_features, serialize_intents
from net.common.rel_backbone_v2 import RelEntityBackboneV2
from net.operative import frame, hybrid_runner as HR, inputs, net, net_v2
from net.operative.nav import NavMap, load_nav_map
from net.strategist.realizer import DeployUnit, GroupSpec, ParametricPlan, inside, realize_plan
from net.tactic import ckpt, net_v4 as t4, raw as TR
from net.unit.ckpt import cards
from sim import battle, geometry, missile, scenario, terrain

SPEAR = "wh_main_emp_inf_spearmen_0"
GUN = "wh_main_emp_inf_handgunners"
MAPS = ("ksl_plains_01", "brt_hills_01", "emp_forest_01", "badlands_wastelands_01", "kho_wastes_01")
ZONE = dict(x=0., z=-240., b=9., front=720., depth=300.)


def test_deploy_wire_and_direct_los():
    roster = [DeployUnit(i, SPEAR, (i*30., -240.), 30.) for i in range(12)]
    plan = ParametricPlan(tuple(GroupSpec(g, (.5, .5), 17.+g, 120., 40., "CONTROL",
                                          tuple(range(g, 12, 3)), normalized=True) for g in range(3)))
    for name in MAPS:
        nav = load_nav_map(name)
        assert nav is not None
        result = realize_plan(plan, roster, ZONE, nav)
        doc = dict(batch="s3", map=name, zones={"own": ZONE},
                   units=[dict(n=str(u.uid), uid=u.uid, key=u.key, side=1, x=u.start[0], z=u.start[1],
                               ow=u.width) for u in reversed(roster)])
        text, sent = deploy.deploy_plan(doc, plan)
        assert tuple(IntentState(**g) for g in sent["groups"]) == result.groups
        wire = [line.split() for line in text.splitlines() if line.startswith("place ")]
        assert sorted(int(row[1]) for row in wire) == list(range(12))
        assert sorted(p.uid for p in result.places) == list(range(12))
        places = {p.uid: p for p in result.places}
        decoded = []
        for _, uid, tx, tz, heading, width, cx, cz in wire:
            p = places[int(uid)]
            angle = math.radians(float(heading))
            x = float(tx) - p.depth/2*math.sin(angle)
            z = float(tz) - p.depth/2*math.cos(angle)
            assert math.hypot(x-p.x, z-p.z) <= .01
            assert (float(cx), float(cz), float(heading), float(width)) == pytest.approx(
                (p.x, p.z, p.heading, p.width), abs=.01)
            decoded.append(replace(p, x=x, z=z, heading=float(heading)))
        for layout in (decoded, result.places):
            for p in layout:
                assert inside(ZONE, p)
                assert not nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth)
            gaps = geometry.rect_gap(*(torch.tensor([[getattr(p, k) for p in layout]])
                                       for k in ("x", "z", "heading", "front", "depth")))[0]
            assert gaps.fill_diagonal_(torch.inf).min() >= 2.

    # A friendly screen and a narrow ridge. Query the simulator independently
    # before and after the repair, including the flat, screen-only case.
    guns = [DeployUnit(0, GUN, (0., 0.), 24.), DeployUnit(1, SPEAR, (0., 14.), 36.)]
    plan = ParametricPlan(tuple(GroupSpec(u.uid, u.start, 0., 50., 20., "PRESSURE", (u.uid,))
                                for u in guns), (0., 100.), SPEAR)
    ridge = np.zeros((301, 301), np.float32)
    ridge[185:196, 141:160] = 15.
    for heights in (None, (ridge, -150., -150., 1.)):
        nav = NavMap(heights=heights)
        result = realize_plan(plan, guns, dict(x=0., z=0., b=0., front=400., depth=300.), nav)
        assert result.los_repaired == (0,)
        st = scenario.build([dict(sides={
            1: dict(units=[dict(key=u.key, x=u.start[0], z=u.start[1], b=0., width=u.width) for u in guns]),
            2: dict(units=[dict(key=SPEAR, x=0., z=100., b=180.)])})], TP.P)
        if heights:
            other = NavMap(heights=(ridge.copy(), -150., -150., 1.))
            realize_plan(plan, guns, dict(x=0., z=0., b=0., front=400., depth=300.), other)
            assert other._los_map == nav._los_map
            terrain.set_map(st, nav._los_map)
        for before in (True, False):
            if not before:
                result.apply(st, {0: 0, 1: 1})
            pw = geometry.pairwise(st.u, TP.P.sim["formation"]["spacing_m"], rect=True)
            pw["dh"] = terrain.pair_dh(st.u)
            aim = torch.tensor([[2, -1, -1, -1]])
            assert bool(missile.friend_rays(st.u, pw, aim, TP.P)[0, 0]) == before
            assert bool(terrain.ground_closed(st.u, pw, aim, TP.P)[0, 0]) == (before and heights is not None)


def test_direct_los_ridge_across_entire_zone():
    zone = dict(x=0., z=0., b=0., front=90., depth=40.)
    units = [DeployUnit(17, GUN, (-22., 0.), 24.), DeployUnit(31, SPEAR, (20., 0.), 36.)]
    plan = ParametricPlan(tuple(GroupSpec(i, u.start, 0., 50., 20., "PRESSURE", (u.uid,))
                                for i, u in enumerate(units)), (0., 100.), SPEAR)
    ridge = np.zeros((301, 301), np.float32)
    ridge[185:216, :] = 50.  # z=35..65, beyond the zone and before the target
    nav = NavMap(heights=(ridge, -150., -150., 1.))
    result = realize_plan(plan, units, zone, nav)

    assert result.direct_los_unresolved == (17,)
    assert result.los_repaired == ()
    assert result.places == realize_plan(plan, units, zone, NavMap()).places
    assert sorted(p.uid for p in result.places) == [17, 31]
    for p in result.places:
        assert inside(zone, p)
        assert not nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth)
    gaps = geometry.rect_gap(*(torch.tensor([[getattr(p, k) for p in result.places]])
                               for k in ("x", "z", "heading", "front", "depth")))[0]
    assert gaps[0, 1] >= 2.


def test_permuted_deployment_slots_and_group_capacity():
    ids = [105, 119, 101, 114, 100, 103, 106, 104, 109, 110, 108]
    slots = {uid: slot for slot, uid in enumerate(ids)}
    roster = [DeployUnit(uid, SPEAR, (-30.*slot, -200.), 30., "inf") for uid, slot in slots.items()]
    plan = ParametricPlan((GroupSpec(0, (0., -240.), 0., 350., 30., "CONTROL", role_filter="inf"),))
    deployed = realize_plan(plan, roster, ZONE)
    assert [len(g.members) for g in deployed.groups] == [10, 1]
    st = scenario.build([dict(sides={
        1: dict(units=[dict(key=SPEAR, x=u.start[0], z=u.start[1], b=0., width=30.) for u in roster]),
        2: dict(units=[dict(key=SPEAR, x=0., z=100., b=180.)])})], TP.P)
    spec = dict(st=st, card=cards(st, "cpu").float(), destroy=torch.tensor([True]),
                enemy_scripts=["nearest"], nav_list=[None], plans=[deployed], uid_to_slot=[slots])
    roll = HybridRollout(spec, net_v2.OperativeNet2().eval(), t4.TacticNet4().eval(), TP.P, "cpu",
                         rel_backbone=RelEntityBackboneV2().eval(), stage3_intent=True, check_parcels=False)
    roll.ensure_initial_deployment(TR.Seer(TP.P).raw(st), torch.tensor([False]))
    for p in deployed.places:
        slot = slots[p.uid]
        assert float(st.u["x"][0, slot]) == pytest.approx(p.x, abs=1e-4)
        assert int(roll.groups.member[0, slot]) == p.gid
    assert roll.engine.intents[0][0].goal[3:] == (350., 30.)
    assert roll.engine.intents[0][1].goal[3:] == (350., 30.)


def test_lua_sector_at_map_edge(monkeypatch):
    from net.strategist.deploy import round_bearing

    def dims(u, spacing):
        return torch.full_like(u["x"], 36.), torch.full_like(u["x"], 10.)

    monkeypatch.setattr(geometry, "dims", dims)
    plan = ParametricPlan((GroupSpec(0, (0., 506.8), 0., 36., 10., "CONTROL", (17,)),))
    zone = dict(x=0., z=462., b=0., front=100., depth=100.)
    p, = realize_plan(plan, [DeployUnit(17, SPEAR, (0., 0.), 36.)], zone, NavMap(map_half=512.)).places
    lua = float(round_bearing(torch.tensor(p.heading)))
    assert lua == p.heading == 2.8125
    a = math.radians(lua)
    assert p.z + 18*abs(math.sin(a)) + 5*abs(math.cos(a)) < 512.


@pytest.mark.parametrize("with_intent", [False, True])
def test_ppo_forward_hook_on_tactic_tick(with_intent):
    from net.tactic.train_tactic_v4 import _ppo_forward_hook

    st = scenario.build([TP.skirmish(generals=True)], TP.P)
    tac = t4.TacticNet4().eval()
    records = []
    tac.forward = _ppo_forward_hook(tac.forward, [], records)
    plans = {"parity": (
        IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "PRESSURE", -1, 0., "WALK"),
        IntentState(1, (1, 2, 4), (25., -60., 5., 160., 160.), "SUPPORT", -1, 0., "WALK"),
    )}
    chain = HybridChain(net_v2.OperativeNet2().eval(), tac, params=TP.P, op_greedy=True,
                        rel_backbone=RelEntityBackboneV2().eval(), check=False,
                        stage3_intent=with_intent, plans=plans if with_intent else {}, dump_ticks=0)
    chain.decide(TP.doc_of_sim(st, 0, 0))
    assert records
    for record in records:
        assert ("intent_vec" in record["inp"]) == with_intent
        if with_intent:
            assert not record["inp"]["intent_vec"].requires_grad


def test_intent_handoff_and_keep():
    a = IntentState(0, (3, 0), (0., -60., 0., 160., 80.), "PRESSURE", 1, 45., "RUN")
    b = IntentState(1, (4, 1, 2), (25., -60., 5., 160., 160.), "SUPPORT", -1, 72., "WALK")
    ctx = MissionContext("field", "attacker", 0., None, (-512., 512., -512., 512.))
    assert len(fields(a)) == 7 and a.members == (0, 3)
    assert serialize_intents([a, b], ctx) == serialize_intents([b, replace(a, members=(3, 0))], ctx)
    expected = encode_intent_features([a, b])
    assert torch.equal(expected, encode_intent_features([replace(b, members=(0, 3, 2)), replace(a, members=(1, 4))]))
    st = scenario.build([TP.skirmish(generals=True)], TP.P)
    raw = TR.Seer(TP.P).raw(st)
    raw[:, 5:, TR.I["vis"]] = 0.
    bb = RelEntityBackboneV2().eval()
    op, tac = net_v2.OperativeNet2().eval(), t4.TacticNet4().eval()
    chain = HybridChain(op, tac, params=TP.P, op_greedy=True, rel_backbone=bb, check=False,
                        stage3_intent=True, plans={"parity": (a, b)}, dump_ticks=0)
    calls = []
    bb.register_forward_hook(lambda *_: calls.append(1))
    with torch.inference_mode():
        chain.decide(TP.doc_of_sim(st, 0, 0))
        assert chain.op_step_idx == 0 and chain.next_op == 15
        engine = chain.engine
        assert torch.equal(engine.tac._intent_vec[:2], expected)
        assert engine.tac.view["view"].intent_vec.shape[0] == 2
        assert not torch.is_inference(chain.card)
        cached_radius = engine._blast_r_card
        for x in (100., -400.):
            raw[:, 5:, TR.I["x"]] = x
            groups = engine.seed_intents(raw, [(a, b)])
            assert torch.equal(engine.tac._intent_vec[:2], expected)
            keep = torch.zeros_like(groups.on)
            engine.apply_operative(groups, keep, keep, raw, prev_groups=groups)
            assert engine.intents[0] == {0: a, 1: b}
        chain.decide(TP.doc_of_sim(st, 0, 1000))
        assert len(calls) == 1
        assert cached_radius is engine._blast_r_card
        chain.decide(TP.doc_of_sim(st, 0, 15000))
        assert chain.op_step_idx == 1 and len(calls) == 2

        early = HybridChain(op, tac, params=TP.P, op_greedy=True, rel_backbone=bb, check=False,
                            stage3_intent=True, plans={"parity": (a, b)}, dump_ticks=0)
        early.decide(TP.doc_of_sim(st, 0, 0))
        early.decide(TP.doc_of_sim(st, 0, 14501))
        assert early.op_step_idx == 0
        early.decide(TP.doc_of_sim(st, 0, 15000))
        assert early.op_step_idx == 1

    spec = dict(st=st, card=cards(st, "cpu").float(), destroy=torch.tensor([True]),
                enemy_scripts=["nearest"], nav_list=[None], plans=[(a, b)])
    rollout = HybridRollout(spec, op, tac, TP.P, "cpu", rel_backbone=bb, stage3_intent=True)
    rollout.step_second(battle.stepper("cpu", compile=False))
    assert rollout.op_step_idx == 0 and rollout.engine.intents[0] == {0: a, 1: b}
    fork = rollout.gather([0])
    assert torch.equal(fork.engine.tac._intent_vec, rollout.engine.tac._intent_vec)
    assert fork.engine.intents[0] is not rollout.engine.intents[0]


def _tactic_input(model):
    return dict(h_full=torch.randn(2, 5, model.d_model), e_full=torch.randn(2, 5, 5, model.d_edge),
                g_slot=torch.zeros(2, 1, dtype=torch.long), cand_slot=torch.arange(1, 5).expand(2, 4),
                legal=torch.ones(2, 1, 4, dtype=torch.bool), verb_pace=torch.zeros(2, 1, 7), greedy=True,
                pos_data=dict(cand_feats=torch.randn(2, 1, 5, t4.POS_CAND_FEAT_DIM),
                              pos_legal=torch.ones(2, 1, 5, dtype=torch.bool)))


def test_zero_adapter_and_legacy_load(tmp_path):
    torch.manual_seed(301)
    model = t4.TacticNet4()
    legacy = {k: v for k, v in model.state_dict().items() if not k.startswith("intent_adapter.")}
    path = tmp_path / "legacy.pt"
    torch.save(dict(net=legacy, kind=ckpt.KIND4, d_walk=7, d_order=4, d_held=2), path)
    folder = Path(__file__).resolve().parents[1] / "weights/stage2_v2"
    vec = encode_intent_features([IntentState(i, (i,), (1., 2., 3., 40., 20.), "CONTROL", -1, 10., "RUN")
                                  for i in range(2)])
    for p in [path, folder / "tactic_v4_kd_v3.pt", folder / "tactic_v4_wh3.pt"]:
        if p.is_file():
            net4, _, _ = ckpt.restore(p)
            args = _tactic_input(net4)
            base, adapted = net4(**args), net4(**args, intent_vec=vec)
            for key in ("action_logits", "ptr_logits", "side_logits", "pos_logits"):
                assert torch.equal(base[key], adapted[key])
    adapter = net4.intent_adapter
    opt = torch.optim.SGD(adapter.parameters(), lr=.01)
    for step in (0, 1):
        opt.zero_grad()
        out = net4(**args, intent_vec=vec)
        out["action_logits"][..., 0].sum().backward()
        assert adapter.W2.weight.grad.norm() > 0
        # The first backward is necessarily gated by W2=0.
        assert bool(adapter.W1.weight.grad.norm() > 0) == bool(step)
        opt.step()


def test_cpu_fast_path_and_autograd():
    torch.manual_seed(309)
    nav = load_nav_map(MAPS[0])
    x, z = (torch.linspace(-520, 520, 4096), torch.linspace(400, -400, 4096))
    for r in (0., 4., 6., 4.):
        assert torch.equal(nav.blocked_mask_torch(x, z, r), torch.from_numpy(nav.blocked_mask(x.numpy(), z.numpy(), r)))
    st = scenario.build([TP.skirmish(generals=True)], TP.P)
    raw, card = TR.Seer(TP.P).raw(st), cards(st, "cpu").float()
    c75 = vision.passport_75_from_state(st, device="cpu")["card75"]
    side = torch.ones(1, dtype=torch.long)
    cache = {}
    with torch.inference_mode():
        fire = vision.observable_fire_geometry(raw, c75, side, nav_list=[nav], cache=cache, now=0)[0]
        assert fire is vision.observable_fire_geometry(raw, c75, side, nav_list=[nav], cache=cache, now=0)[0]
        rays = [vision.observable_fire_geometry(raw, c75, side, nav_list=[nav], rays=(r,))[0]
                for r in (-.5, 0., .5)]
        torch.testing.assert_close(fire, torch.stack(rays).mean(0), atol=1e-5, rtol=0)
    axes = frame.Axes.of(raw, side, st.bounds)
    bb = RelEntityBackboneV2().eval()
    engine = HR.HybridTacticEngine(1, st.N, int(net.cfg()["groups"]), "cpu", t4.TacticNet4().eval(),
                                   rel_backbone=bb, card75=c75)
    obs = raw.clone()
    with torch.no_grad():
        cached = engine.compute_backbone(obs, card, axes, st.bounds, now=0)
        assert cached is engine.compute_backbone(obs, card, axes, st.bounds, now=0)
        obs[..., TR.I["x"]] += 1
        assert cached is not engine.compute_backbone(obs, card, axes, st.bounds, now=0)
    with torch.enable_grad():
        assert engine.compute_backbone(obs, card, axes, st.bounds, now=0)["h"].requires_grad
    destroy = torch.tensor([True])
    groups = HR.strategist_to_groups(raw, card, int(net.cfg()["groups"]), 1, destroy, is_v2=True)
    args = raw, card, side, axes, groups, HR.command_vec(destroy, "cpu")
    full = inputs.build(*args, bounds=st.bounds, K=st.N, card_layers=False)
    op = net_v2.OperativeNet2().eval()
    full["rel_h"] = torch.randn(1, st.N, op.d_model)
    context = net.ctx_of(full, raw, axes, groups)
    groups.age[groups.on] = 15.
    budget = dict(max_changes=2, g_order=HR.cyclic_g_order(1, groups.G, groups.on))
    base, _ = op(full, context, greedy=True, collect_kl=True, **budget)
    tac = t4.TacticNet4().eval()
    kwargs = _tactic_input(tac)
    ref = tac(**kwargs)
    with torch.inference_mode():
        for _ in range(2):
            fast = inputs.build(*args, bounds=st.bounds, K=st.N, card_layers=False, v2_only=True)
            for key in ("map", "cover"):
                torch.testing.assert_close(fast[key], full[key], atol=1e-5, rtol=0)
        fast["rel_h"] = full["rel_h"]
        fast_ctx = net.ctx_of(fast, raw, axes, groups)
        result, _ = op(fast, fast_ctx, greedy=True, return_aux=False, collect_kl=True, **budget)
        live, _ = op(fast, fast_ctx, greedy=True, return_aux=False, **budget)
        assert all(torch.equal(value, live["act"][k]) for k, value in base["act"].items())
        assert len(base["kl_steps"]) == len(result["kl_steps"]) > 0
        for (name, logits, mask), (key, other, used) in zip(base["kl_steps"], result["kl_steps"]):
            assert name == key and torch.equal(mask, used)
            torch.testing.assert_close(logits, other, atol=1e-5, rtol=0)
        out = tac(**kwargs, return_aux=False)
        for key in ("action_logits", "ptr_logits", "pos_logits", "side_logits"):
            torch.testing.assert_close(out[key], ref[key], atol=1e-5, rtol=0)
        for expected, actual in ((base, result), (ref, out)):
            assert all(torch.equal(value, actual["act"][k]) for k, value in expected["act"].items())
    op.train()
    tac.train()
    with torch.no_grad():
        for call in (lambda aux: op(full, context, greedy=True, return_aux=aux)[0],
                     lambda aux: tac(**kwargs, return_aux=aux)):
            torch.manual_seed(309)
            actual_lp = call(False)["lp"]
            torch.manual_seed(309)
            torch.testing.assert_close(actual_lp, call(True)["lp"])
    loss = op(full, context, greedy=True, return_aux=False)[0]["lp"].sum()
    loss = loss + tac(**kwargs, return_aux=False)["lp"].sum()
    loss.backward()
    for model in (op, tac):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())
