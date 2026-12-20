"""Learned debut, conditional O2 actions and the actual sim/WH3 handoff."""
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
    monkeypatch.setattr(terrain, "_MAPS", [])
    monkeypatch.setattr(terrain, "_DEV", {})
    monkeypatch.setattr(terrain, "FRAMES", {})
    terrain.register(np.ones((2, 2)), 0., 0., 1.)
    for i in range(80):
        grid = np.full((2, 2), i, np.float32)
        mid = realizer._los_map_id(grid, 0., 0., 1.)
        assert isinstance(mid, terrain.LocalHeights) and np.array_equal(mid.grid.numpy(), grid)
        assert realizer._los_map_id(grid.copy(), 0., 0., 1.) == mid
    assert len(terrain._MAPS) == len(terrain.FRAMES) == 1 and not terrain._DEV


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
    for module in (model.army, model.cnn, model.modes, model.heads):
        assert all(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())

    path = tmp_path/"generic.pt"
    GN.save_generic_strategist(path, model, {"step": 3})
    seat = deploy.GenericStrategist(path)
    assert seat.net.meta["arch_version"] == "v3"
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
        expected_wire, _ = deploy._deployment_text({"batch": name}, result, {str(u.uid): u.uid for u in own})
        assert wire == expected_wire
        groups = tuple(IntentState(**g) for g in seat.plans[name]["groups"])
        assert len(groups) == len(result.groups)
        for actual, expected in zip(groups, result.groups):
            for field in ("gid", "members", "effect", "sync_to", "pace"):
                assert getattr(actual, field) == getattr(expected, field)
            assert actual.goal == pytest.approx(expected.goal, abs=1e-4)
            assert actual.t_effect == pytest.approx(expected.t_effect, abs=1e-4)


def test_structured_geometry_and_masked_replay():
    own = roster()
    zone = dict(ZONE, front=960.)
    info = GN.roster_info(own, parity.P)
    assert GN.GEOM*GN.GROUPS == 24
    values = torch.zeros(GN.GROUPS, sum(GN.SIZES))
    spec, trace = GN.draw_plan(values, info, zone)
    assert len(spec.groups) == 1
    group = spec.groups[0]
    assert group.width < 300 and group.sync_to == -1
    assert GN.decode_plan(values, own[::-1], zone, parity.P) == spec
    for scale in (-100., 100.):
        values[:, :GN.GEOM] = scale
        for g in GN.decode_plan(values, own, zone, parity.P).groups:
            w, d = GN.footprint(g.members, info[2])
            assert .84999 <= g.width/w <= 2.20001 and .84999 <= g.depth/d <= 2.20001
            assert abs(g.theta-zone["b"]) <= 45 and 0 <= g.t_effect <= 180
            assert all(0 <= x <= 1 for x in g.anchor)
    nav = NavMap()
    model = GN.GenericStrategistNet()
    inputs = GN.batch_inputs([GN.observation(own, [], zone, nav, GN.mission("hold", 1, nav))], "cpu")
    output = model(*inputs)
    _, sample = GN.draw_plan(output[1][0, 0], info, zone, sample=True)
    ids = torch.zeros(2, dtype=torch.long)
    score, kl = GN.action_stats(output, tuple(x.detach() for x in output), ids, ids,
                                GN.stack_traces([trace, sample], "cpu"))
    torch.testing.assert_close(kl, torch.zeros_like(kl))
    assert torch.isfinite(score).all()
    score.sum().backward()
    assert model.heads["geom"].weight.grad.norm() > 0


def test_rejected_parent_excluded_from_action_stats():
    from net.strategist import train_generic_strat as shared

    distinct_plans = torch.tensor([False, True])
    modes = torch.tensor([0, -1, 1, 1])
    u = torch.tensor([[0., 1.], [1., 0.]])
    mask = shared.informative(u, distinct_plans, SimpleNamespace(min_u_spread=.05), 0)
    logits = torch.zeros(2, GN.MODES, requires_grad=True)
    heads = torch.zeros(2, GN.MODES, GN.GROUPS, sum(GN.SIZES), requires_grad=True)
    info = GN.roster_info(roster(), parity.P)
    traces = [GN.draw_plan(heads[1, 1], info, ZONE, sample=True)[1] for _ in range(4)]
    actions = shared.informative_actions(mask, 2, modes, GN.stack_traces(traces, "cpu"))
    ref = logits.detach(), heads.detach()
    lp0, _ = GN.action_stats(ref, ref, *actions)
    lp, kl = GN.action_stats((logits, heads), ref, *actions)
    loss = shared.preference((lp-lp0).view_as(u[mask]), u[mask], torch.tensor([True]))
    (loss + .1*kl.mean()).backward()
    assert torch.isfinite(heads.grad).all() and torch.isfinite(logits.grad).all()
    assert not heads.grad[0].any() and not logits.grad[0].any()
    assert heads.grad[1, 1].norm() > 0


def test_bc_group_matching_and_loss_drop():
    from net.strategist import warmstart_generic_strat as bc

    nav = NavMap()
    own = roster()[:4]+[DeployUnit(9, parity.EMP[4], (120., -220.), 25.)]
    scene = (own, [], ZONE, nav, GN.mission("destroy", 1, nav))
    inputs = GN.batch_inputs([GN.observation(*scene)], "cpu")
    labels = bc.targets([bc.teacher(scene, parity.P)], "cpu")
    model = GN.GenericStrategistNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    logits, heads = model(*inputs)
    before = bc.bc_loss((logits, heads), *labels)
    perm = torch.tensor([2, 0, 3, 1])
    other = heads[:, :, perm].clone()
    other[..., -GN.GROUPS:] = other[..., -GN.GROUPS:][..., perm]
    torch.testing.assert_close(before, bc.bc_loss((logits, other), *labels))
    before.backward()
    opt.step()
    assert bc.bc_loss(model(*inputs), *labels) < before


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
        assert model.stage3.kind.bias.tolist() == [.5, 0., 0., 0.]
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


@torch.no_grad()
def test_stage3_move_after_split_at_field_edge():
    from net.tactic import raw as TR

    army = parity.skirmish(generals=True)
    units = army["sides"][1]["units"]
    units.extend(dict(units[1], x=x) for x in (-120., -90., 90., 120.))
    plan = (IntentState(0, tuple(range(9)), (0., -60., 0., 240., 240.), "CONTROL", -1, 0., "WALK"),)
    op = net_v2.OperativeNet2().eval()
    root = rollout(op, TacticNet4().eval(), scenario.build([army], parity.P), plan)
    root.ensure_initial_deployment(root.seer.peek(root.st), root.last_done_eff)
    roll = root.gather([0, 0])
    raw = roll.seer.peek(roll.st)
    roll.groups.age[roll.groups.on] = roll.op_every

    def decide(sec, atomic, act=None):
        roll.sec = sec
        inp = roll._build_op_input(raw, sec)
        ctx = net.ctx_of(inp, raw, roll.axes, roll.groups)
        out, _ = op(inp, ctx, act=act, greedy=not atomic, stage3_intent=True, max_changes=4,
                    stage3_action=dict(atomic=torch.full((2,), atomic)))
        return roll.apply_op(out["new"], out["task"], out["moved"], raw, stage3_action=out["stage3"])

    decide(15, 1)
    assert roll.groups.counts()[:, 0].tolist() == [8, 8]
    assert roll.parcel_errors == roll.contract_errors == 0

    # A routing group's centroid is clamped at the edge (line) or corner (square).
    # The next MOVE aims along the edge or requests a 45-degree square.
    mine = roll.groups.member == 0
    edge = roll.axes.field["front"][0] / 2
    raw[..., TR.I["r"]][mine] = 1
    raw[..., TR.I["x"]][mine] = edge + 1
    raw[..., TR.I["z"]][mine] = 0
    raw[1, mine[1], TR.I["z"]] = edge + 1
    act = dict.fromkeys(net.HEADS)
    act["keep"] = torch.zeros_like(roll.groups.on, dtype=torch.long)
    act["keep"][:, 0] = net.GR.MOVE
    act["form"] = torch.zeros_like(act["keep"])
    act["form"][0, 0] = net.LINE
    act["target"] = torch.full_like(act["keep"], roll.K)  # no enemy
    act["turn"] = torch.zeros_like(act["keep"])
    act["turn"][1, 0] = 2
    act["cell"] = torch.full_like(act["keep"], 31)
    parcels, _ = decide(60, 0, act)
    assert parcels.group.tolist() == [0, 0]
    assert parcels.line.tolist() == [True, False]
    assert roll.parcel_errors == roll.contract_errors == 0


@pytest.mark.parametrize("winner", [0, 1, 2, 3])
def test_four_epoch_terminal_reform_unlock(winner):
    import copy
    from net.operative import train_operative_s3 as trainer

    op = net_v2.OperativeNet2().eval()
    legacy, extra = set(op.legacy_parameters()), set(op.stage3_parameters())
    assert not legacy & extra and legacy | extra == set(op.parameters())
    assert extra == set(op.stage3.parameters())
    args = SimpleNamespace(K=6, train_t4_adapter=False, lr=3e-5, s3_lr_mult=10., kl_cap=.015,
                           s3_kl_cap=.15, replay_epochs=4)
    opt = trainer.optimizer(op, None, args)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([3e-5, 3e-4])
    for p in legacy:
        p.requires_grad_(False)
    ref = copy.deepcopy(op).requires_grad_(False)
    with torch.no_grad():
        st = scenario.build([parity.skirmish(generals=True)], parity.P)
        root = rollout(op, TacticNet4().eval(), st, intents())
        root.ensure_initial_deployment(root.seer.peek(st), root.last_done_eff)
        fork = root.gather([0]*args.K)
        fork.groups.age[fork.groups.on] = 15
        raw = fork.seer.peek(fork.st)
        fork.push_history_once(raw)
        inp = fork._build_op_input(raw, 15)
        ctx = net.ctx_of(inp, raw, fork.axes, fork.groups)
        order = HR.cyclic_g_order(0, fork.G, fork.groups.on)
        out = trainer.proposals(fork, inp, ctx, order, args.K, int(winner == 2))
        u = torch.zeros(1, args.K)
        u[0, out["stage3"]["atomic"].tolist().index(winner)] = 1.
        bank = dict(inputs=inp, ctx=ctx, order=order, act=out["act"], stage3=out["stage3"],
                    behavior_lp=out["lp"], utility=u, mask=torch.tensor([True]), destroy=root.destroy,
                    trend=torch.zeros(1, 6), records=[])

    @torch.no_grad()
    def greedy():
        result, _ = op(inp, ctx, greedy=True, stage3_intent=True, max_changes=4, g_order=order)
        return result["stage3"]["atomic"].tolist()

    assert greedy() == [0]*args.K
    rt = SimpleNamespace(op=op, tac=None, args=args)
    assert trainer.replay_epochs(rt, opt, ref, [bank]) == 4
    assert greedy() == [winner]*args.K
    assert all(torch.equal(a, b) for a, b in zip(op.legacy_parameters(), ref.legacy_parameters()))
    state = op.state_dict()
    summary = torch.randn(3, 128)
    expected = torch.nn.functional.linear(summary, state["stage3.kind.weight"], state["stage3.kind.bias"])
    torch.testing.assert_close(op.stage3.kind(summary), expected)
    ref.load_state_dict(state)
    torch.testing.assert_close(ref.stage3.kind(summary), expected)


@torch.no_grad()
def test_rotate_flank_train_preserves_physics_and_crn():
    import random
    from net.common import sparring
    from net.strategist import train_generic_strat as shared
    from sim.state import BATTLE_ID

    flank = dict(army=parity.skirmish(generals=True), map="ksl_plains_01",
                 plan={"task": "destroy"}, enemy_script="flank_hunter")

    def build(enabled):
        rt = shared.Runtime.__new__(shared.Runtime)
        rt.args = SimpleNamespace(device="cpu", rotate_flank_train=enabled)
        rt.P, rt.rng, rt.bid, rt.flank_counts = parity.P, random.Random(1), shared.v2._CRN_TRAIN_BID, [0]*3
        first = rt._batch_spec([flank])
        val = rt._batch_spec([flank], val_bid=rt.bid-6)
        assert sparring.TRAIN_FLANK_ID not in val["st"].u
        assert sparring.flank_mode(first["st"].u).tolist() == [1]
        batch = rt._batch_spec([flank, dict(flank, enemy_script=None), flank, flank])
        return rt, batch

    legacy, old = build(False)
    rt, spec = build(True)
    again, repeat = build(True)
    assert old["enemy_scripts"] == spec["enemy_scripts"] == repeat["enemy_scripts"]
    assert spec["enemy_scripts"][1] == "human_train"
    assert legacy.rng.getstate() == rt.rng.getstate() == again.rng.getstate()
    u = spec["st"].u
    assert sparring.TRAIN_FLANK_ID not in old["st"].u
    assert torch.equal(u[BATTLE_ID], old["st"].u[BATTLE_ID])
    assert u[BATTLE_ID][:, 0].tolist() == [950003, 950006, 950009, 950012]
    assert torch.equal(u[sparring.TRAIN_FLANK_ID], repeat["st"].u[sparring.TRAIN_FLANK_ID])
    assert sparring.flank_mode(u).tolist() == [2, 1, 0, 1]
    assert rt.flank_counts == [1, 2, 1]
    spec["plans"] = [intents()]*4
    roll = HybridRollout(spec, net_v2.OperativeNet2().eval(), TacticNet4().eval(), parity.P, "cpu",
                         stage3_intent=True, rel_backbone=RelEntityBackboneV2().eval())
    roll.ensure_initial_deployment(roll.seer.peek(roll.st), roll.last_done_eff)
    idx = [2, 2, 0, 0, 1, 1]
    fork = roll.gather(idx)
    assert torch.equal(fork.st.u[BATTLE_ID], u[BATTLE_ID][idx])
    assert sparring.flank_mode(fork.st.u).tolist() == [0, 0, 2, 2, 1, 1]


def test_dual_kl_gate_and_validation_schedule():
    from net.strategist import train_generic_strat as shared

    old, new = (torch.nn.Parameter(torch.zeros(())) for _ in range(2))
    opt = torch.optim.AdamW([dict(params=[old], lr=.2), dict(params=[new], lr=.3)])

    def objective():
        return -old-new, 0., torch.stack((old.square(), new.square()))

    assert shared.gated_step(opt, objective, (.015, .15), kl_weight=0.)
    assert old.item() == pytest.approx(.1) and new.item() == pytest.approx(.3)
    args = shared.parser().parse_args(["--device", "cpu", "--op-ckpt", "op", "--tac-ckpt", "tac",
                                       "--out-dir", "unused", "--iters", "5"])
    assert (args.n_train, args.batch_size*args.K, args.replay_epochs, args.val_every) == (96, 48, 4, 2)
    assert not args.rotate_flank_train
    assert not args.auto_mission and args.kl_mode == "max" and args.val_maps == 1
    steps, checks = [], []

    def update(i):
        steps.append(i)
        return 4 if i != 5 else 0

    rt = SimpleNamespace(args=args, flags=dict(disable_assault_fill=False),
                         validate=lambda: checks.append(len(steps)) or 1.)
    shared.train(rt, update, lambda *args: None)
    assert checks == [0, 2, 4, 5]
    args.rotate_flank_train = True
    rt.flank_counts = [1, 2, 1]
    saved = {}
    shared.train(rt, update, lambda name, row: saved.update({name: row}))
    assert all(row["rotate_flank_train"] and row["flank_train_counts"] == [1, 2, 1]
               for row in (saved["best"], saved["last"]))


def test_coord_initialization_and_inherited_order_counts():
    from net.operative import train_operative_s3 as trainer

    rt = SimpleNamespace(op=net_v2.OperativeNet2(), legacy_op_source=False)
    coord = rt.op.stage3.coord
    trainer.init_coord_inherit(rt, 0.)
    with pytest.raises(ValueError, match="legacy Stage 2"):
        trainer.init_coord_inherit(rt, .5)
    rt.legacy_op_source = True
    trainer.init_coord_inherit(rt, .5)
    assert coord.bias.requires_grad and not coord.weight.count_nonzero()
    for part in coord.bias.split((5, trainer.v2.GR.GMAX+2, 14, 3)):
        assert part[0] == .5 and not part[1:].count_nonzero()
    with pytest.raises(ValueError, match="overwrite"):
        trainer.init_coord_inherit(rt, .5)

    # The first explicit order inherits the same WALK, no sync, and 60 s lead.
    # The second changes all four fields. The third battle has already ended.
    parent = SimpleNamespace(pace="WALK", sync_to=-1, t_effect=60.)
    roll = SimpleNamespace(last_done_eff=torch.tensor([False, False, True]),
                           destroy=torch.tensor([False, True, True]),
                           engine=SimpleNamespace(intents=[{0: parent}]*3))
    def first_group(value):
        return torch.tensor([[v, 0] for v in value])

    zeros = first_group([0, 0, 0])
    on = torch.ones_like(zeros, dtype=torch.bool)
    out = dict(task=first_group([1, 1, 1]).bool(), act=dict(verb=zeros, pace=zeros),
               new=SimpleNamespace(on=on, verb=first_group([0, 1, 0]), pace=first_group([1, 2, 0])),
               stage3=dict(effect=first_group([0, 1, 0]), sync=first_group([1, 3, 0]),
                           lead=first_group([5, 6, 0]), speed=first_group([1, 2, 0])))
    hold, destroy = trainer.coord_counts(roll, out, on[:, 0])
    # Last two counters: resolved IntentState speed, raw T4 pace one-hot.
    assert hold == [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]  # any -> slow, WALK -> WALK
    assert destroy == [1, 0, 0, 0, 0, 1, 1, 1, 1, 1]  # any -> fast, WALK -> RUN


def test_val_drop_streak_counts_checks_and_saves_last_before_stop():
    from net.strategist import train_generic_strat as shared

    args = shared.parser().parse_args(["--device", "cpu", "--op-ckpt", "op", "--tac-ckpt", "tac",
                                       "--out-dir", "unused", "--iters", "14", "--val-drop-patience", "3"])
    scores = iter((0., -.1, -.2, -.09, -.12, -.11, -.1))
    rt = SimpleNamespace(args=args, flags=dict(disable_assault_fill=False), validate=lambda: next(scores))
    saved = []
    with pytest.raises(RuntimeError, match="EARLY_STOP: val_macro"):
        shared.train(rt, lambda _: 1, lambda name, row: saved.append((name, row["iteration"])))
    assert saved == [("best", 0)] + [("last", i) for i in range(1, 13)]


def test_trend_to_summary_zero_init_compat_and_grad(tmp_path):
    op = net_v2.OperativeNet2().eval()
    assert not op.stage3.trend_to_summary.weight.count_nonzero()
    assert not op.stage3.trend_to_summary.bias.count_nonzero()
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    roll = rollout(op, TacticNet4().eval(), st, intents())
    raw = roll.seer.peek(st)
    roll.ensure_initial_deployment(raw, roll.last_done_eff)
    roll.groups.age[roll.groups.on] = 15
    with torch.no_grad():
        inp = roll._build_op_input(raw, 15)
    ctx = net.ctx_of(inp, raw, roll.axes, roll.groups)
    kwargs = dict(greedy=True, max_changes=4, collect_kl=True, stage3_intent=True)

    # Older Stage 3 checkpoint missing trend_to_summary loads with exact 0-init parity.
    old_sd = {k: v for k, v in op.state_dict().items() if not k.startswith("stage3.trend_to_summary.")}
    path = tmp_path / "old_stage3.pt"
    torch.save(dict(net=old_sd, kind=ckpt.KIND_V2, stage="stage3"), path)
    restored, _, ck = ckpt.restore(path)
    restored.eval()
    assert ck["padded"] and len(ck["padded_keys"]) == 2
    with torch.no_grad():
        base, _ = op(inp, ctx, **kwargs)
        after, _ = restored(inp, ctx, **kwargs)
    assert len(base["kl_steps"]) == len(after["kl_steps"]) > 0
    for (n1, l1, _), (n2, l2, _) in zip(base["kl_steps"], after["kl_steps"]):
        assert n1 == n2 and torch.equal(l1, l2)

    # Policy gradient reaches trend_to_summary without leaking into trend (stop-grad).
    # Fresh OperativeNet2 initializes keep.weight and stage3.kind.weight to 0; seed them
    # like a trained Stage 2/3 checkpoint to verify gradient flow through both head paths.
    with torch.no_grad():
        op.stage3.trend[-1].bias[2:4] = torch.tensor([0.5, -0.25])
        torch.nn.init.normal_(op.heads.keep.weight, std=0.05)
        torch.nn.init.normal_(op.stage3.kind.weight, std=0.05)
        before_shifted, _ = op(inp, ctx, **kwargs)
    op.zero_grad(set_to_none=True)
    out, _ = op(inp, ctx, **kwargs)
    (-out["lp"].mean()).backward()
    assert op.stage3.trend_to_summary.weight.grad.norm() > 0
    assert op.stage3.trend_to_summary.bias.grad.norm() > 0
    assert op.stage3.trend[-1].weight.grad is None and op.stage3.trend[-1].bias.grad is None

    # Non-zero trend_to_summary shifts decision-head logits on both ONN and Stage3 heads.
    with torch.no_grad():
        op.stage3.trend_to_summary.weight.fill_(0.05)
        shifted, _ = op(inp, ctx, **kwargs)
    changed_heads = {a[0] for a, b in zip(before_shifted["kl_steps"], shifted["kl_steps"])
                     if not torch.equal(a[1], b[1])}
    assert "keep" in changed_heads and "atomic" in changed_heads


@torch.no_grad()
def test_reform_unfreezes_untouched_groups_move_and_replay():
    army = parity.skirmish(generals=True)
    # 3 groups: G0 (lord+infantry, can split), G1 (untouched), G2 (untouched).
    plan = (
        IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "PRESSURE", -1, 0., "WALK"),
        IntentState(1, (1, 2), (25., -60., 5., 160., 80.), "CONTROL", -1, 0., "WALK"),
        IntentState(2, (4,), (-25., -60., 0., 160., 80.), "SUPPORT", -1, 0., "WALK"),
    )
    op = net_v2.OperativeNet2().eval()
    st = scenario.build([army], parity.P)
    roll = rollout(op, TacticNet4().eval(), st, plan)
    raw = roll.seer.peek(st)
    roll.ensure_initial_deployment(raw, roll.last_done_eff)
    roll.groups.age[roll.groups.on] = 15
    inp = roll._build_op_input(raw, 15)
    ctx = net.ctx_of(inp, raw, roll.axes, roll.groups)
    # Force SPLIT from G0 -> empty G3 while requesting MOVE on untouched G1 and G2.
    act = dict.fromkeys(net.HEADS)
    keep = torch.zeros_like(roll.groups.on, dtype=torch.long)
    keep[0, 1] = net.GR.MOVE
    keep[0, 2] = net.GR.MOVE
    act["keep"] = keep
    s3_act = dict(atomic=torch.tensor([1]), src=torch.tensor([0]), dst=torch.tensor([3]))
    out, _ = op(inp, ctx, act=act, stage3_action=s3_act, stage3_intent=True,
                greedy=True, max_changes=4, collect_kl=True)
    assert out["stage3"]["atomic"].item() == 1
    assert out["task"][0, 0].item() and out["task"][0, 3].item()
    assert out["task"][0, 1].item() and out["task"][0, 2].item()
    assert not out["reformed"][0, 1].item() and not out["reformed"][0, 2].item()
    assert out["used_ch"].item() == 3  # 1 (SPLIT) + 2 (MOVE on G1, G2)
    # Strict replay must reproduce exact log-prob and budget count with zero masked_given flags.
    replay, _ = op(inp, ctx, act=out["act"], stage3_action=out["stage3"], stage3_intent=True,
                   greedy=True, strict_given=True, max_changes=4, collect_kl=True)
    assert not replay["masked_given"].any()
    assert torch.equal(out["used_ch"], replay["used_ch"])
    torch.testing.assert_close(out["lp"], replay["lp"])
    # Tight budget (max_changes=2): SPLIT charges 1 so at most 1 untouched group may MOVE.
    capped, _ = op(inp, ctx, act=act, stage3_action=s3_act, stage3_intent=True,
                   greedy=True, max_changes=2, collect_kl=True)
    assert (capped["used_ch"] <= 2).all() and capped["used_ch"].item() == 2
    assert int(capped["task"][0, 1].item()) + int(capped["task"][0, 2].item()) == 1
    capped_rep, _ = op(inp, ctx, act=capped["act"], stage3_action=capped["stage3"], stage3_intent=True,
                       greedy=True, strict_given=True, max_changes=2, collect_kl=True)
    assert not capped_rep["masked_given"].any()
    assert torch.equal(capped["used_ch"], capped_rep["used_ch"])
    torch.testing.assert_close(capped["lp"], capped_rep["lp"])
    roll.apply_op(out["new"], out["task"], out["moved"], raw, stage3_action=out["stage3"])
    assert roll.parcel_errors == roll.contract_errors == 0


def test_stage3_explicit_empty_target_on_hold_preserved():
    from net.tactic import decide as DC

    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    plan = (
        IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "CONTROL", -1, 0., "WALK"),
        IntentState(1, (1, 2, 4), (25., -60., 5., 160., 160.), "CONTROL", -1, 0., "WALK"),
    )
    roll = rollout(op, tac, st, plan)
    raw = roll.seer.peek(st)
    roll.ensure_initial_deployment(raw, roll.last_done_eff)
    # Explicit target=none (seed=-1, empty target) on hold for lord/shooter group G0.
    empty_g = roll.groups.clone()
    empty_g.verb[0, 0] = DC.VERBS.index("hold")
    empty_g.seed[0, 0] = -1
    empty_g.target[0, 0].zero_()
    task = torch.zeros_like(empty_g.on)
    task[0, 0] = True
    roll.engine.apply_operative(
        empty_g, task, torch.zeros_like(task), raw, card=roll.card, prev_groups=roll.groups,
    )
    row0 = (roll.engine.tac.active & (roll.engine.tac.gi == 0)).nonzero(as_tuple=False).view(-1)
    assert row0.numel() == 1
    assert not bool(roll.engine.tac.target[row0].any())


def test_auto_mission_and_kl_mode_mean():
    from net.operative import train_operative_s3 as trainer
    from net.strategist import train_generic_strat as shared

    args = shared.parser().parse_args(["--device", "cpu", "--op-ckpt", "op", "--tac-ckpt", "tac",
                                       "--out-dir", "unused", "--auto-mission", "--kl-mode", "mean",
                                       "--n-val", "32", "--val-maps", "2"])
    assert args.auto_mission and args.kl_mode == "mean" and args.n_val == 32 and args.val_maps == 2
    assert len(shared.spr.SPR_TRAIN_MAPS[-args.val_maps:]) == 2

    # Check active-head mean KL vs max KL (inactive head with used=False must be excluded from mean).
    p_ref = torch.tensor([[2., 0.]])
    p_sharp = torch.tensor([[0., 2.]])
    p_small = torch.tensor([[1.8, 0.2]])
    cur = [("keep", p_sharp, torch.tensor([True])),
           ("verb", p_small, torch.tensor([True])),
           ("atomic", p_sharp, torch.tensor([True])),
           ("second", p_sharp, torch.tensor([False]))]
    ref = [("keep", p_ref, torch.tensor([True])),
           ("verb", p_ref, torch.tensor([True])),
           ("atomic", p_ref, torch.tensor([True])),
           ("second", p_ref, torch.tensor([False]))]
    mask = torch.tensor([True])
    kl_max = trainer.head_kl(cur, ref, ref, mask, kl_mode="max")
    kl_mean = trainer.head_kl(cur, ref, ref, mask, kl_mode="mean")
    # For legacy heads (keep sharp, verb small): mean < max.
    assert 0. < kl_mean[0].item() < kl_max[0].item()
    # For stage3 heads (atomic active, second inactive): mean excludes inactive zero head so mean == max.
    torch.testing.assert_close(kl_mean[1], kl_max[1])


def test_stage3_grounded_verbs_targets_and_daf_restore():
    import copy
    from net.operative import train_operative_s3 as trainer
    from net.tactic import decide as DC, orders as OR

    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    plan = (
        IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "PRESSURE", -1, 0., "RUN"),
        IntentState(1, (1, 2, 4), (25., -60., 5., 160., 160.), "SUPPORT", -1, 0., "WALK"),
    )
    roll = rollout(op, tac, st, plan)
    roll.disable_assault_fill = True
    raw = roll.seer.peek(st)
    roll.ensure_initial_deployment(raw, roll.last_done_eff)
    # Both PRESSURE and SUPPORT on destroy=True map to grounded verbs and pace="any".
    assert roll.groups.verb[0, 0].item() == DC.VERBS.index("destroy")
    assert roll.groups.verb[0, 1].item() == DC.VERBS.index("destroy")
    assert (roll.groups.pace[0, :2] == DC.PACES.index("any")).all()
    assert (roll.groups.seed[0, :2] >= 0).all()
    assert roll.groups.target[0, :2].any(dim=1).all()
    # SUPPORT on destroy=False maps to "hold" (never untrained "tie").
    hold_g = roll.engine.seed_intents(raw, [plan], card=roll.card, destroy=torch.tensor([False]))
    assert hold_g.verb[0, 1].item() == DC.VERBS.index("hold")
    assert (hold_g.pace[0, :2] == DC.PACES.index("any")).all()
    # Global OR.DISABLE_ASSAULT_FILL must be restored after HybridRollout.step_second.
    prev_daf = bool(OR.DISABLE_ASSAULT_FILL)
    OR.DISABLE_ASSAULT_FILL = False
    try:
        roll.step_second(battle.stepper("cpu", compile=False))
        assert bool(OR.DISABLE_ASSAULT_FILL) is False
    finally:
        OR.DISABLE_ASSAULT_FILL = prev_daf

    # _Decision.coordinate masks out "tie", "avoid", "slow", "fast" even with huge logits.
    with torch.no_grad():
        op.stage3.coord.bias.zero_()
        # effect[3:] = tie/avoid; speed[1:] = slow/fast
        op.stage3.coord.bias[3:5] = 10.
        op.stage3.coord.bias[-2:] = 10.
        roll.groups.age[roll.groups.on] = 15
        inp = roll._build_op_input(roll.seer.peek(roll.st), 15)
        ctx = net.ctx_of(inp, roll.seer.peek(roll.st), roll.axes, roll.groups)
        act = dict.fromkeys(net.HEADS)
        keep = torch.zeros_like(roll.groups.on, dtype=torch.long)
        keep[0, 0] = net.GR.MOVE
        act["keep"] = keep
        out, _ = op(inp, ctx, act=act, greedy=True, stage3_intent=True, max_changes=4)
        assert out["stage3"]["effect"][0, 0].item() in (0, 1, 2)
        assert out["stage3"]["speed"][0, 0].item() == 0
        assert out["new"].verb[0, 0].item() in (DC.VERBS.index("hold"), DC.VERBS.index("destroy"))
        assert out["new"].pace[0, 0].item() == DC.PACES.index("any")

    # Per-iteration trust-region KL must not deadlock when frozen iter-0 legacy drift > kl_cap.
    with torch.no_grad():
        op_live = net_v2.OperativeNet2().eval()
        op_legacy = copy.deepcopy(op_live).eval()
        # Shift legacy keep bias far past kl_cap=0.015 so old iter-0 hard gate would deadlock.
        op_legacy.heads.keep.bias[net.GR.MOVE] += 2.0
        fork = roll.gather([0] * 6)
        raw_f = fork.seer.peek(fork.st)
        inp_f = fork._build_op_input(raw_f, 15)
        ctx_f = net.ctx_of(inp_f, raw_f, fork.axes, fork.groups)
        order = HR.cyclic_g_order(0, fork.G, fork.groups.on)
        prop = trainer.proposals(fork, inp_f, ctx_f, order, 6, 0)
        assert (prop["stage3"]["speed"] == 0).all()
        u = torch.tensor([[0., 1., 0., 0., 0., 0.]])
        bank = dict(inputs=inp_f, ctx=ctx_f, order=order, act=prop["act"], stage3=prop["stage3"],
                    behavior_lp=prop["lp"], utility=u, mask=torch.tensor([True]),
                    destroy=torch.tensor([True]), trend=torch.zeros(1, 6), records=[])
    args = SimpleNamespace(K=6, train_t4_adapter=False, lr=3e-5, s3_lr_mult=10.,
                           kl_cap=.015, s3_kl_cap=.15, replay_epochs=1,
                           kl_mode="max", atomic_ce_weight=0., anchor_kl_coef=.05)
    opt = trainer.optimizer(op_live, None, args)
    rt = SimpleNamespace(op=op_live, tac=None, args=args)
    assert trainer.replay_epochs(rt, opt, op_legacy, [bank]) == 1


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


def test_adapter_filters_overrides_and_tied_parents(adapter_tick):
    trainer, tac, records = adapter_tick
    record = next(r for r in records if not r["exec_override_mask"].all())
    selected = list(trainer.winning_records([record], torch.tensor([[1., 0.]]), torch.tensor([True])))
    assert selected
    loss, kl = trainer.adapter_objective(tac, selected, torch.tensor([[1., 0.]]))
    assert torch.isfinite(loss) and kl < 1e-6
    assert not list(trainer.winning_records([record], torch.ones(1, 2), torch.tensor([True])))
    record["exec_override_mask"].fill_(True)
    assert not list(trainer.winning_records([record], torch.tensor([[1., 0.]]), torch.tensor([True])))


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


@torch.no_grad()
def test_stage3_realized_reform_to_physical_timeout():
    from net.common import hybrid_snapshot as HS
    from net.strategist import train_generic_strat as train

    army = parity.skirmish(gap=440., generals=True)
    own = [DeployUnit(i, u["key"], (u["x"], u["z"]), u.get("width"))
           for i, u in enumerate(army["sides"][1]["units"])]
    nav = NavMap(heights=(np.zeros((129, 129), np.float32), -512., -512., 8.))
    model = GN.GenericStrategistNet().eval()
    maps = tuple(map(id, terrain._MAPS))
    devices = {k: id(v) for k, v in terrain._DEV.items()}
    plan, _ = model.deploy(own, [], ZONE, nav, GN.mission("destroy", 1, nav), params=parity.P)
    assert isinstance(nav._los_map, terrain.LocalHeights)
    assert tuple(map(id, terrain._MAPS)) == maps
    assert {k: id(v) for k, v in terrain._DEV.items()} == devices

    op = net_v2.OperativeNet2().eval()
    op.stage3.kind.bias[1:] = 3.  # Prefer any legal reform over NONE.
    st = scenario.build([army], parity.P)
    roll = rollout(op, TacticNet4().eval(), st, plan, {u.uid: u.uid for u in own})
    tracker = train.campaign_tracker(roll)
    assert isinstance(tracker, HS.CampaignTracker) and roll.disable_stall_termination
    rt = train.Runtime.__new__(train.Runtime)
    rt.args = SimpleNamespace(no_compile=True)
    rt.step = battle.stepper("cpu", compile=False)
    actions = []

    def record(module, inputs, output):
        actions.append(output[0]["stage3"]["atomic"].item())

    with op.register_forward_hook(record):
        rt.advance(roll, tracker, roll.op_every + 1, terminal=False)
    assert len(actions) == 1 and actions[0] in (1, 2, 3)
    assert not tracker.frozen.any()

    # Start the last physical second with the training horizon still open.
    roll.st.t.fill_(parity.P.limit_s - .5)
    scores = rt.advance(roll, tracker, roll.sec + 5)
    assert roll.st.done.all() and tracker.frozen.all() and not roll.stalled.any()
    assert tracker.outcome.item() == int(train.v2.RV.CR.OutcomeKind.TIMEOUT_ATT)
    assert torch.isfinite(scores).all()


@torch.no_grad()
def test_campaign_tracker_nosync_matches_reference():
    from net.common import campaign_reward as CR, remaining_value as RV

    # Build a synthetic batch of 6 battles covering every terminal outcome + ongoing.
    B, N = 6, 4
    def _mk_state():
        return SimpleNamespace(
            B=B,
            device=torch.device("cpu"),
            attacker=torch.tensor([1, 2, 1, 2, 1, 1], dtype=torch.long),
            done=torch.tensor([False, False, False, False, True, False], dtype=torch.bool),
            u={
                "men": torch.tensor([
                    [100., 80., 0., 0.],     # b0: rout win (all enemy gone/dead)
                    [0., 0., 100., 60.],     # b1: rout loss
                    [50., 50., 50., 50.],    # b2: stall att
                    [50., 50., 50., 50.],    # b3: stall def
                    [60., 40., 70., 30.],    # b4: timeout att
                    [40., 40., 40., 40.],    # b5: ongoing
                ]),
                "men0": torch.full((B, N), 100.),
                "hp": torch.tensor([
                    [1.0, 0.8, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.6],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.6, 0.4, 0.7, 0.3],
                    [0.4, 0.4, 0.4, 0.4],
                ]),
                "cost": torch.full((B, N), 500.),
                "side": torch.tensor([[1, 1, 2, 2]] * B, dtype=torch.long),
                "gone": torch.zeros((B, N), dtype=torch.bool),
                "r": torch.zeros((B, N), dtype=torch.bool),
            },
        )

    st = _mk_state()
    st_root = _mk_state()
    st_root.u["men"].fill_(100.)
    st_root.u["hp"].fill_(1.0)
    st_root.done.fill_(False)
    roll = SimpleNamespace(
        st=st,
        st_root=st_root,
        B=B,
        device=torch.device("cpu"),
        term_paid=torch.tensor([False, False, False, False, False, False]),
        term_win=torch.zeros(B, dtype=torch.bool),
        term_loss=torch.zeros(B, dtype=torch.bool),
        term_stall=torch.zeros(B, dtype=torch.bool),
        stalled=torch.tensor([False, False, True, True, False, False]),
    )
    trk = RV.CampaignTracker(roll, own_side=1)
    # Ongoing step (none finished yet) keeps everything unfrozen and zero.
    oc_all = RV.rollout_outcome_kind(roll, timeout_on_horizon=False, own_side=1)
    expected = CR.state_terminal_utility(
        st, oc_all, r0=trk.r0, is_attacker=(st.attacker == 1), allow_non_terminal=True, own_side=1,
    )["U"].float()
    trk.update(roll, timeout_on_horizon=False)
    assert trk.frozen.tolist() == [True, True, True, True, True, False]
    assert torch.equal(trk.u_term, expected)
    assert torch.equal(trk.outcome, oc_all)

    # Mutate HP on already-frozen battles; second update must NOT overwrite frozen utilities.
    saved_u = trk.u_term.clone()
    st.u["hp"][:5] = 0.0
    trk.update(roll, timeout_on_horizon=True)
    assert trk.frozen.all()
    assert torch.equal(trk.u_term[:5], saved_u[:5])
    assert trk.outcome[5].item() == int(CR.OutcomeKind.TIMEOUT_ATT)


@torch.no_grad()
def test_bucketed_fixed_stepper_and_compact_live_parity():
    from net.common import parallel_rollout as PR
    from net.strategist import train_generic_strat as train

    assert PR.default_buckets(48) == (12, 24, 48)
    raw_step = battle.stepper("cpu", compile=False)
    seen_b = []

    def spy_step(st, orders, params):
        seen_b.append(int(st.B))
        return raw_step(st, orders, params)

    b_step = PR.fixed_stepper(spy_step, 48, buckets=[12, 16, 24, 48])
    assert b_step.buckets == (12, 16, 24, 48)
    assert b_step.select_bucket(16) == 16
    assert b_step.select_bucket(15) == 16
    assert b_step.select_bucket(24) == 24
    assert b_step.select_bucket(25) == 48
    assert b_step.select_bucket(1) == 12
    assert not train._should_compact(48, 25, b_step)
    assert train._should_compact(48, 24, b_step)
    assert not train._should_compact(24, 13, b_step)
    assert train._should_compact(24, 12, b_step)
    assert not train._should_compact(12, 6, b_step)

    # Verify bucketed stepper pads and bucketed compact_live matches uncompacted rollout bit-exactly.
    n_battles = 4
    armies = [parity.skirmish(gap=440., generals=True) for _ in range(n_battles)]
    plans, maps = [], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        strat = GN.GenericStrategistNet().eval()
        for idx in range(n_battles):
            own = [DeployUnit(i, u["key"], (u["x"], u["z"]), u.get("width"))
                   for i, u in enumerate(armies[idx]["sides"][1]["units"])]
            nav = NavMap()
            plan, _ = strat.deploy(own, [], ZONE, nav, GN.mission("destroy", 1, nav), params=parity.P)
            plans.append(plan)
            maps.append({u.uid: u.uid for u in own})
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    bb = RelEntityBackboneV2().eval()

    def _mk_roll():
        st = scenario.build(armies, parity.P)
        spec = dict(
            st=st,
            card=cards(st, "cpu").float(),
            destroy=torch.ones(n_battles, dtype=torch.bool),
            enemy_scripts=["nearest"] * n_battles,
            nav_list=[NavMap() for _ in range(n_battles)],
            plans=[p.groups for p in plans],
            uid_to_slot=maps,
        )
        from net.common import hybrid_snapshot as HS
        return HS.HybridRollout(spec, op, tac, parity.P, "cpu", stage3_intent=True,
                                rel_backbone=bb, rel_mix=1., check_parcels=True)

    r_ref = _mk_roll()
    r_bkt = _mk_roll()
    t_ref = train.campaign_tracker(r_ref)
    t_bkt = train.campaign_tracker(r_bkt)

    # First advance 2s so forced termination lands on a non-5s tick (t=2).
    for _ in range(2):
        r_ref.step_second(raw_step)
        t_ref.update(r_ref)
        r_bkt.step_second(raw_step)
        t_bkt.update(r_bkt)
    r_ref.st.u["gone"][0] |= r_ref.en_mask[0]
    r_ref.st.u["gone"][1] |= r_ref.own_mask[1]
    r_bkt.st.u["gone"][0] |= r_bkt.en_mask[0]
    r_bkt.st.u["gone"][1] |= r_bkt.own_mask[1]

    small_step = PR.fixed_stepper(spy_step, 4, buckets=[2, 4])
    rt_bkt = train.Runtime.__new__(train.Runtime)
    rt_bkt.args = SimpleNamespace(no_compile=False)
    rt_bkt.step = small_step

    # Reference runs uncompacted via raw step_second loop
    while r_ref.sec < 20:
        r_ref.step_second(raw_step)
        t_ref.update(r_ref, timeout_on_horizon=r_ref.sec == 20)
    u_bkt = rt_bkt.advance(r_bkt, t_bkt, 20)
    assert torch.equal(u_bkt, t_ref.u_term)
    assert torch.equal(t_bkt.outcome, t_ref.outcome)
    assert torch.equal(t_bkt.frozen, t_ref.frozen)
    assert 2 in seen_b and 4 in seen_b
    # Validate() with n_val=32 across 2 maps gets 2 chunks of 16 -> bucket 16 (not 48)
    assert b_step.select_bucket(16) == 16


@torch.no_grad()
def test_vectorized_parcel_find_orphans_and_audit():
    from net.tactic import parcel as PC, raw as TR

    B, N = 3, 6
    raw = torch.zeros((B, N, len(TR.RAW)), dtype=torch.float32)
    raw[..., TR.I["alive"]] = 1.0
    raw[..., TR.I["side"]] = torch.tensor([
        [1, 1, 1, 2, 2, 0],
        [1, 1, 0, 2, 2, 0],
        [2, 2, 2, 1, 1, 0],
    ], dtype=torch.float32)
    raw[0, 1, TR.I["alive"]] = 0.0  # dead slot in battle 0
    raw[..., TR.I["x"]] = torch.arange(N, dtype=torch.float32)[None] * 10.0
    raw[..., TR.I["front"]] = 10.0
    raw[..., TR.I["depth"]] = 10.0
    raw[..., TR.I["vis"]] = 1.0

    # Battle 0: mine=[0,1] (slot 1 dead -> dead_in_mine; slot 2 alive side 1 -> orphan)
    # Battle 1: mine=[0,1] (complete, no orphans)
    # Battle 2: own_side=0 (no parcel row & inferred own_side=0 -> skipped when own_side=None)
    p = PC.Parcel(
        bi=torch.tensor([0, 1], dtype=torch.long),
        mine=torch.tensor([
            [True, True, False, False, False, False],
            [True, True, False, False, False, False],
        ]),
        target=torch.tensor([
            [False, False, False, True, False, False],
            [False, False, False, True, False, False],
        ]),
        cx=torch.tensor([10.0, 10.0]),
        cz=torch.tensor([0.0, 0.0]),
        sin=torch.tensor([0.0, 0.0]),
        cos=torch.tensor([1.0, 1.0]),
        line=torch.tensor([True, True]),
        group=torch.tensor([0, 0], dtype=torch.long),
    )
    assert PC.find_orphans(raw, p, own_side=None) == {0: [2]}
    assert PC.find_orphans(raw, p, own_side=1) == {0: [2], 2: [3, 4]}
    assert PC.find_orphans(raw, p, own_side=torch.tensor([1, 1, 0])) == {0: [2]}

    # Pre-widen parcel had compact single target; widened parcel adds far disconnected enemy (slot 4 at x=1000).
    raw[1, 4, TR.I["x"]] = 1000.0
    p_wide = PC.Parcel(
        bi=p.bi.clone(),
        mine=p.mine.clone(),
        target=torch.tensor([
            [False, False, False, True, False, False],
            [False, False, False, True, True, False],
        ]),
        cx=p.cx.clone(), cz=p.cz.clone(), sin=p.sin.clone(), cos=p.cos.clone(),
        line=p.line.clone(), group=p.group.clone(),
    )
    rep = PC.audit(raw, p_wide, near_rule=False, pre_widen_parcel=p)
    assert not rep["ok"]
    assert rep["orphans"] == {0: [2]}
    assert rep["dead_in_mine"] == {0: [1]}
    assert rep["n_widen_errors"] == 1
    assert rep["widen_errors"][0]["row"] == 1 and rep["widen_errors"][0]["bi"] == 1


@torch.no_grad()
def test_fixed_stepper_refreshes_padded_after_meta_changes(monkeypatch):
    from net.common import parallel_rollout as PR
    from sim import ground, orders as O

    monkeypatch.setattr(terrain, "_MAPS", [])
    monkeypatch.setattr(terrain, "_DEV", {})
    monkeypatch.setattr(terrain, "FRAMES", {})
    monkeypatch.setattr(ground, "_LAYERS", {})
    monkeypatch.setattr(ground, "_DEV", {})
    monkeypatch.setattr(ground, "_LAYERS_VERSION", 0)
    # Build a height grid with a noticeable slope so terrain height/rotation changes physics.
    h_grid = np.linspace(0.0, 20.0, 65, dtype=np.float32)[:, None] * np.ones((1, 65), dtype=np.float32)
    mid = terrain.register(h_grid, -512.0, -512.0, 16.0)

    armies = [parity.skirmish(gap=120., generals=True), parity.skirmish(gap=120., generals=True)]
    st_ref = scenario.build(armies, parity.P)
    st_pad = scenario.build(armies, parity.P)
    battle.prepare(st_ref, parity.P)
    battle.prepare(st_pad, parity.P)

    raw_step = battle.stepper("cpu", compile=False)
    seen_padded = []

    def spy_step(st, orders, params):
        seen_padded.append(st)
        return raw_step(st, orders, params)

    padded_step = PR.fixed_stepper(spy_step, 4)
    ords = O.hold(2, st_ref.N, device="cpu")

    # Step 0 primes cached padded state on fixed_stepper.
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    p0 = seen_padded[-1]

    # Step 1 (no meta changes) must reuse cached padded state without rebuilding.
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    assert seen_padded[-1] is p0

    # 1) Mutate terrain/place via set_map() mid-rollout (updates terr, tpx/tpz/tpr, _tcos/_tsin, pops has_trees).
    place = (torch.tensor([10.0, -25.0]), torch.tensor([15.0, 30.0]), torch.tensor([35.0, 120.0]))
    terrain.set_map(st_ref, mid, place=place)
    terrain.set_map(st_pad, mid, place=place)
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    p1 = seen_padded[-1]
    assert p1 is not p0, "fixed_stepper did not rebuild padded after set_map()"
    for k in ("terr", "tpx", "tpz", "tpr", "_tcos", "_tsin"):
        assert k in st_pad.u and k in st_ref.u
        assert torch.equal(st_pad.u[k], st_ref.u[k]), f"mismatch on {k} after set_map"

    # 1b) Register tree layers AFTER priming padded_step; padded must refresh has_trees=True and match raw_step.
    trunks = {
        "x": np.array([0.0], np.float32),
        "z": np.array([0.0], np.float32),
        "r": np.array([1.0], np.float32),
        "y": np.array([10.0], np.float32),
        "h": np.array([12.0], np.float32),
    }
    ground.register_layers(mid, trunks=trunks)
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    p_trees = seen_padded[-1]
    assert p_trees is not p1, "fixed_stepper did not rebuild padded after ground.register_layers()"
    assert bool(st_ref.has_trees) and bool(st_pad.has_trees)
    assert getattr(st_pad, "_trees_ver", None) == ground._LAYERS_VERSION
    for k in st_ref.u:
        assert torch.equal(st_pad.u[k], st_ref.u[k]), f"mismatch on {k} after register_layers"

    # 2) Edit ability/meta state and call invalidate_mechanic_flags(); verify padded refreshes & matches unpadded.
    for st in (st_ref, st_pad):
        st.u["vx_fx"][0, 0] = -1
        st.has_abilities = torch.tensor(False)
        st.invalidate_mechanic_flags()
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    p2 = seen_padded[-1]
    assert p2 is not p_trees, "fixed_stepper did not rebuild padded after invalidate_mechanic_flags()"
    for flag in ("has_abilities", "has_active_vortices", "has_trees"):
        a, b = getattr(st_pad, flag, None), getattr(st_ref, flag, None)
        if torch.is_tensor(a) and torch.is_tensor(b):
            assert torch.equal(a, b), f"mismatch on flag {flag}"
        else:
            assert a == b, f"mismatch on flag {flag}"
    for k in st_ref.u:
        assert torch.equal(st_pad.u[k], st_ref.u[k]), f"mismatch on {k} after invalidate_mechanic_flags"
    for attr in ("t", "attacker", "done", "winner", "lord_dead_s"):
        assert torch.equal(getattr(st_pad, attr), getattr(st_ref, attr))

    # 3) Explicit _meta_version bump alone must also force a rebuild.
    st_pad._meta_version = int(getattr(st_pad, "_meta_version", 0)) + 1
    raw_step(st_ref, ords, parity.P)
    padded_step(st_pad, ords, parity.P)
    assert seen_padded[-1] is not p2, "fixed_stepper did not rebuild padded after _meta_version bump"
