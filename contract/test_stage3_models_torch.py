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
    steps, checks = [], []

    def update(i):
        steps.append(i)
        return 4 if i != 5 else 0

    rt = SimpleNamespace(args=args, flags=dict(disable_assault_fill=False),
                         validate=lambda: checks.append(len(steps)) or 1.)
    shared.train(rt, update, lambda *args: None)
    assert checks == [0, 2, 4, 5]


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
