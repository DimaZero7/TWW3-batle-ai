"""Learned debut, conditional O2 actions and the actual sim/WH3 handoff."""
from collections import OrderedDict
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bridge.companion import deploy
from bridge.companion.hybrid_chain import HybridChain
from contract import test_tactic_bridge_parity_torch as parity
from net.common.hybrid_snapshot import HybridRollout
from net.common.intent import IntentState, encode_intent_features
from net.common.rel_backbone_v2 import RelEntityBackboneV2
from net.operative import ckpt, hybrid_runner as HR, net, net_v2
from net.operative.nav import NavMap, load_nav_map
from net.strategist import generic_net as GN, realizer
from net.strategist.realizer import DeployUnit, inside
from net.tactic.net_v4 import TacticNet4
from net.unit.ckpt import cards
from sim import battle, scenario, terrain

ZONE = dict(x=0., z=-220., b=0., front=540., depth=216.)


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        yield
    torch.set_num_threads(threads)


def roster():
    return [DeployUnit(i, parity.EMP[1], (i*28., -220.), 28.) for i in range(8)]


def test_synthetic_los_slots(monkeypatch):
    monkeypatch.setattr(realizer, "_LOS_MAP_IDS", OrderedDict())
    monkeypatch.setattr(terrain, "_MAPS", [])
    monkeypatch.setattr(terrain, "_DEV", {})
    monkeypatch.setattr(terrain, "FRAMES", {})
    permanent = terrain.register(np.ones((2, 2)), 0., 0., 1.)
    for i in range(80):
        grid = np.full((2, 2), i, np.float32)
        mid = realizer._los_map_id(grid, 0., 0., 1.)
        assert mid != permanent and np.array_equal(terrain._MAPS[mid][0], grid)
        assert realizer._los_map_id(grid.copy(), 0., 0., 1.) == mid
    assert len(realizer._LOS_MAP_IDS) == 64 and len(terrain._MAPS) == len(terrain.FRAMES) == 65


def test_generic_fallback(monkeypatch):
    own, nav = roster(), NavMap()
    attempts = 0

    def reject_modes(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts <= GN.MODES:
            raise ValueError("Infeasible mode")
        return realizer.realize_plan(*args, **kwargs)

    monkeypatch.setattr(GN, "realize_plan", reject_modes)
    plan, mode = GN.GenericStrategistNet().propose(own, [], ZONE, nav, GN.mission("destroy", 1, nav))
    assert mode == -1 and len(plan.places) == len(own)
    assert all(inside(ZONE, p) for p in plan.places)


def test_generic_debut(tmp_path):
    model = GN.GenericStrategistNet()
    own = roster()
    visible = [DeployUnit(99, parity.SKV[1], (0., 0.))]
    nav = NavMap()
    args = GN.observation(own, visible, ZONE, nav, GN.mission("destroy", 1, nav))
    units, mine, enemy, grid, meta = GN.batch_inputs([args], "cpu")
    assert grid.shape == (1, 12, 24, 24)
    units = torch.cat((units, torch.randn(1, 2, 79)), 1)
    mine, enemy = [torch.nn.functional.pad(x, (0, 2)) for x in (mine, enemy)]
    logits, params = model(units, mine, enemy, grid, meta)
    assert logits.shape == (1, 3) and params.shape[2] == 4
    perm = torch.randperm(units.shape[1])
    hidden = units.clone()
    hidden[:, -2:] = float("nan")
    actual = model(hidden[:, perm], mine[:, perm], enemy[:, perm], grid, meta)
    assert torch.equal(actual[0], logits) and torch.equal(actual[1], params)
    (logits.square().mean()+params.square().mean()).backward()
    for module in (model.army, model.cnn, model.modes, model.params):
        assert all(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())

    path = tmp_path/"generic.pt"
    GN.save_generic_strategist(path, model, {"step": 3})
    seat = deploy.GenericStrategist(path)
    for name in ("ksl_plains_01", "brt_hills_01"):
        nav = load_nav_map(name)
        result, _ = model.deploy(own, visible, ZONE, nav, GN.mission("destroy", 1, nav))
        assert sorted(p.uid for p in result.places) == list(range(len(own)))
        for p in result.places:
            assert inside(ZONE, p) and not nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth)
        rows = [dict(n=str(u.uid), uid=u.uid, key=u.key, side=1, x=u.start[0], z=u.start[1],
                     ow=u.width) for u in reversed(own)]
        rows += [dict(key=visible[0].key, side=2, v=True), dict(key="hidden", side=2, v=False)]
        wire, _ = seat.decide(dict(units=rows, zones={"own": ZONE}, batch=name, map=name, attacker=1))
        assert wire.count("place ") == len(own)
        groups = tuple(IntentState(**g) for g in seat.plans[name]["groups"])
        assert len(groups) == len(result.groups)
        for actual, expected in zip(groups, result.groups):
            for field in ("gid", "members", "effect", "sync_to", "pace"):
                assert getattr(actual, field) == getattr(expected, field)
            assert actual.goal == pytest.approx(expected.goal, abs=1e-4)
            assert actual.t_effect == pytest.approx(expected.t_effect, abs=1e-4)


def intents():
    return (IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "PRESSURE", 1, 45., "RUN"),
            IntentState(1, (1, 2, 4), (25., -60., 5., 160., 160.), "SUPPORT", -1, 72., "WALK"))


def rollout(op, tac, st, plan, slots=None):
    spec = dict(st=st, card=cards(st, "cpu").float(), destroy=torch.tensor([True]),
                enemy_scripts=["nearest"], nav_list=[None], plans=[plan], uid_to_slot=slots)
    return HybridRollout(spec, op, tac, parity.P, "cpu", rel_backbone=RelEntityBackboneV2().eval(),
                         stage3_intent=True, check_parcels=True)


def test_legacy_and_atomic_replay(tmp_path):
    op = net_v2.OperativeNet2().eval()
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    roll = rollout(op, TacticNet4().eval(), st, intents())
    raw = roll.seer.peek(st)
    roll.ensure_initial_deployment(raw, roll.last_done_eff)
    roll.groups.age[roll.groups.on] = 15
    with torch.no_grad():
        inp = roll._build_op_input(raw, 15)
    ctx = net.ctx_of(inp, raw, roll.axes, roll.groups)
    kwargs = dict(greedy=True, max_changes=4, collect_kl=True)
    original, enc = op(inp, ctx, **kwargs)
    legacy = {k: v for k, v in op.state_dict().items() if not k.startswith("stage3.")}
    path = tmp_path/"legacy.pt"
    torch.save(dict(net=legacy, kind=ckpt.KIND_V2), path)
    upgraded = ckpt.restore(path)[0].eval()
    for model in (op, upgraded):
        assert model.stage3.kind.bias.tolist() == [2., 0., 0., 0.]
    after, _ = upgraded(inp, ctx, stage3_intent=False, **kwargs)
    assert len(original["kl_steps"]) == len(after["kl_steps"]) > 0
    for (_, logits, _), (_, restored, _) in zip(original["kl_steps"], after["kl_steps"]):
        assert torch.equal(logits, restored)
    folder = Path(__file__).resolve().parents[1]/"weights/stage2_v2"
    for name in ("operative_v2_dpo_v2_it06.pt", "operative_v2_dpov2_it06_wh3.pt"):
        if (folder/name).is_file():
            assert not ckpt.restore(folder/name)[0].stage3.kind.weight.count_nonzero()

    with torch.inference_mode():
        timings = []
        for _ in range(50):
            start = perf_counter()
            op.stage3(enc)
            timings.append((perf_counter()-start)*1000)
        assert median(timings) < 2
    for kind in (1, 2, 3):
        with torch.no_grad():
            op.stage3.kind.bias.zero_()
            op.stage3.kind.bias[kind] = 3
        out, _ = op(inp, ctx, stage3_intent=True, **kwargs)
        assert out["stage3"]["atomic"].item() == kind
        new, committed = HR.apply_atomic_reform(out["new"], roll.engine.intents, out["stage3"],
                                               uid_to_slot=roll.engine.uid_slots, previous=roll.groups,
                                               task=out["task"])
        assert int(new.on.sum()) == 2+int(kind == 1)
        assert int((new.member != roll.groups.member).sum()) == (2 if kind == 3 else 1)
        assert sorted(i for group in committed[0].values() for i in group.members) == list(range(5))
        for gid, group in committed[0].items():
            assert 0 < len(group.members) <= 10
            assert all(int(new.member[0, i]) == gid for i in group.members)
        replay, _ = op(inp, ctx, act=out["act"], stage3_action=out["stage3"],
                       stage3_intent=True, strict_given=True, **kwargs)
        assert not replay["masked_given"].any()
        assert torch.equal(out["lp"], replay["lp"])
        assert replay["trend"].shape == (1, 6)
        (-replay["lp"].mean()+replay["trend"].sum()).backward()
    for layer in (op.stage3.kind, op.stage3.groups, op.stage3.units, op.stage3.coord, op.stage3.trend[-1]):
        assert layer.weight.grad.norm() > 0


@torch.no_grad()
def test_crn_bank_replays_exactly():
    from net.operative import train_operative_s3 as trainer

    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    op = net_v2.OperativeNet2().eval()
    root = rollout(op, TacticNet4().eval(), st, intents())
    root.step_second(battle.stepper("cpu", compile=False))
    fork = root.gather([0]*6)
    fork.groups.age[fork.groups.on] = 15
    raw = fork.seer.peek(fork.st)
    fork.push_history_once(raw)
    inp = fork._build_op_input(raw, 15)
    ctx = net.ctx_of(inp, raw, fork.axes, fork.groups)
    order = HR.cyclic_g_order(0, fork.G, fork.groups.on)
    for iteration, pair in enumerate(([1, 3], [2, 1], [2, 3])):
        out = trainer.proposals(fork, inp, ctx, order, 6, iteration)
        assert out["stage3"]["atomic"].tolist() == [0, 0, 0, 0, *pair]
        assert out["task"].sum(1).tolist() == [0, 1, 1, 2, 2, 2]
    replay = trainer.replay(op, dict(inputs=inp, ctx=ctx, order=order, act=out["act"], stage3=out["stage3"]))
    torch.testing.assert_close(replay["lp"], out["lp"])
    fork.apply_op(out["new"], out["task"], out["moved"], raw, stage3_action=out["stage3"])
    assert fork.engine.intents[0] == root.engine.intents[0]
    assert any(g.sync_to >= 0 for g in fork.engine.intents[3].values())
    assert fork.parcel_errors == fork.contract_errors == 0


def test_parent_filter_and_policy_gate():
    from net.operative import train_operative_s3 as trainer

    args = SimpleNamespace(min_u_spread=.05, fail_on_dead_early_forks=True)
    u = torch.tensor([[0., .05], [0., .049], [float("nan"), .1], [0., .2]])
    distinct = torch.tensor([True, True, True, False])
    assert trainer.shared.informative(u, distinct, args, 15).tolist() == [True, False, False, False]
    with pytest.raises(RuntimeError, match="No informative"):
        trainer.shared.informative(u[1:], distinct[1:], args, 15)
    ties = torch.tensor([[1., 1., 0.], [0., 0., .01]])
    assert trainer.adapter_objective(None, [{}], ties) == (0., 0.)
    param = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.AdamW([param])
    assert not trainer.shared.gated_step(opt, lambda: (param*0, param.square(), param*0), .015)
    assert not opt.state and param.item() == 1.


@pytest.fixture
def adapter_tick():
    from net.operative import train_operative_s3 as trainer

    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    tac = TacticNet4().eval().requires_grad_(False)
    tac.intent_adapter.requires_grad_(True)
    roll = rollout(net_v2.OperativeNet2().eval(), tac, st, intents())
    rt = SimpleNamespace(tac=tac, step=battle.stepper("cpu", compile=False))
    with torch.no_grad():
        records = trainer.capture_adapter_tick(rt, roll, trainer.v2.RV.CampaignTracker(roll), 600)
    assert records
    return trainer, tac, records


def test_adapter_replay_self_kl(adapter_tick):
    trainer, tac, records = adapter_tick
    replay = trainer.v2.TV4_TR
    active = 0
    for record in records:
        out = replay._replay_tactic4(tac, record)
        valid = out["actor_valid_mask"]
        active += int(valid.sum())
        assert replay._compute_tactic4_kl(out, record["old_logits"], valid).item() < 1e-6
    assert active > 0


def test_adapter_sync_time_counterfactual(adapter_tick):
    trainer, tac, records = adapter_tick
    assert all(trainer.counterfactual_delta(tac, r) == 0 for r in records)
    opt = torch.optim.AdamW(tac.intent_adapter.parameters(), lr=1e-3)
    loss = -sum(trainer.v2.TV4_TR._replay_tactic4(tac, r)["lp_group"].sum() for r in records)
    loss.backward()
    opt.step()
    assert max(trainer.counterfactual_delta(tac, r) for r in records) > 0


def test_live_boundary():
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    op, tac = net_v2.OperativeNet2().eval(), TacticNet4().eval()
    with torch.no_grad():
        op.stage3.kind.bias[1] = 5
    chain = HybridChain(op, tac, params=parity.P, op_greedy=True, rel_backbone=RelEntityBackboneV2().eval(),
                        plans={"parity": intents()}, stage3_intent=True, check=False, dump_ticks=0)
    consumed = []
    tac.intent_adapter.register_forward_pre_hook(lambda module, args: consumed.append(args[0].clone()))
    for t in (0, 5000, 10000, 14501):
        chain.decide(parity.doc_of_sim(st, 0, t))
    assert chain.stats["tactic_ticks"] == 3 and chain.op_step_idx == 0
    assert chain.engine.intents[0] == {g.gid: g for g in intents()}
    for expected in encode_intent_features(intents()):
        assert any(torch.equal(row, expected) for tick in consumed for row in tick)
    consumed.clear()
    chain.decide(parity.doc_of_sim(st, 0, 15000))
    assert chain.op_step_idx == 1 and chain.stats["tactic_ticks"] == 4
    assert len(chain.last_trend) == 6
    fresh = chain.engine.intents[0]
    assert len(fresh) == 3
    split = encode_intent_features([fresh[2]])[0]
    assert any(torch.equal(row, split) for tick in consumed for row in tick)


def test_30s_debut():
    own = roster()
    nav = NavMap()
    plan, _ = GN.GenericStrategistNet().deploy(own, [], ZONE, nav, GN.mission("destroy", 1, nav))
    army = parity.skirmish(gap=440., generals=True)
    army["sides"][1]["units"] = [dict(key=u.key, x=u.start[0], z=u.start[1], width=u.width, b=0.)
                                for u in own]
    st = scenario.build([army], parity.P)
    tac = TacticNet4().eval()
    calls = []
    tac.intent_adapter.register_forward_hook(lambda *_: calls.append(1))
    roll = rollout(net_v2.OperativeNet2().eval(), tac, st, plan, {u.uid: u.uid for u in own})
    step = battle.stepper("cpu", compile=False)
    for sec in range(30):
        roll.step_second(step)
        assert roll.op_step_idx == int(sec >= 15)
    states = roll.engine.intents[0]
    assert len(calls) >= 6 and roll.parcel_errors == roll.contract_errors == 0
    assert sorted(i for g in states.values() for i in g.members) == list(range(len(own)))
    assert torch.equal(roll.engine.tac._intent_vec[sorted(states)], encode_intent_features(states.values()))
