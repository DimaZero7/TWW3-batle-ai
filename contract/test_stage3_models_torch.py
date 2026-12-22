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
    assert logits.shape == (1, 3) and params.shape[2] == GN.GROUPS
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
    assert GN.GEOM*GN.GROUPS == 36
    values = torch.zeros(GN.GROUPS, sum(GN.SIZES))
    spec, trace = GN.draw_plan(values, info, zone)
    assert len(spec.groups) == 2
    assert [len(g.members) for g in spec.groups] == [5, 3]
    assert all(g.width < 300 and g.sync_to == -1 for g in spec.groups)
    # Legacy 4-group shape keeps old cap behavior (all 8 units fit in 1 group).
    legacy_spec, _ = GN.draw_plan(torch.zeros(4, sum(GN.sizes_for(4))), info, zone)
    assert len(legacy_spec.groups) == 1 and len(legacy_spec.groups[0].members) == 8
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
    perm = torch.tensor([2, 0, 5, 3, 1, 4])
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
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([3e-5, 3e-4, 9e-5])
    assert [g["budget_idx"] for g in opt.param_groups] == [0, 1, "both"]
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
    def greedy_and_logits():
        result, _ = op(inp, ctx, greedy=True, collect_kl=True, stage3_intent=True, max_changes=4, g_order=order)
        atomic_lg = next(x for name, x, _ in result["kl_steps"] if name == "atomic")[0].clone()
        return result["stage3"]["atomic"].tolist(), atomic_lg

    kinds0, logits0 = greedy_and_logits()
    assert kinds0 == [0]*args.K
    rt = SimpleNamespace(op=op, tac=None, args=args)
    assert trainer.replay_epochs(rt, opt, ref, [bank]) == 4
    kinds4, logits4 = greedy_and_logits()
    if winner > 0:
        # With unit gain (gain=1.0), 4 Adam steps at 3e-4 smoothly raise winner-vs-NONE margin without jump-hacks.
        assert (logits4[winner] - logits4[0]) > (logits0[winner] - logits0[0]) + 0.15
        # Verify full greedy unlock within a larger budget (16 epochs) while respecting KL caps.
        args.replay_epochs = 12
        assert trainer.replay_epochs(rt, opt, ref, [bank]) == 12
        kinds16, _ = greedy_and_logits()
        assert kinds16 == [winner]*args.K
    else:
        assert kinds4 == [0]*args.K
        assert all((logits4[0] - logits4[k]) >= (logits0[0] - logits0[k]) for k in (1, 2, 3))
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
    assert restored._coord_has_adapter is False
    with torch.no_grad():
        base, _ = op(inp, ctx, coord_has_adapter=False, **kwargs)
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
    assert chain.stats["tactic_ticks"] == 3 and chain.op_step_idx == 1
    assert len(chain.last_trend) == 6
    fresh = chain.engine.intents[0]
    assert len(fresh) == 3
    split = encode_intent_features([fresh[2]])[0]
    assert any(torch.equal(row, split) for tick in consumed for row in tick)
    chain.decide(parity.doc_of_sim(st, 0, 15000))
    assert chain.op_step_idx == 2 and chain.stats["tactic_ticks"] == 4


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
        assert roll.op_step_idx == 1 + int(sec >= 15)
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
    assert len(actions) == 2 and all(a in (1, 2, 3) for a in actions)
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
    # Wave E1: deep policy-only tail compaction continues down to floor 4, never below.
    assert train._should_compact(12, 6, b_step)
    assert not train._should_compact(12, 3, b_step)
    assert not train._should_compact(4, 2, b_step)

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


def test_campaign_reward_is_attacker_skips_stall_sync(monkeypatch):
    from net.common import campaign_reward as CR

    armies = [parity.skirmish(generals=True) for _ in range(4)]
    st = scenario.build(armies, parity.P)
    men_mult = torch.ones_like(st.u["men0"], dtype=torch.float32)
    is_s1 = st.u["side"] == 1
    is_s2 = st.u["side"] == 2
    men_mult[0] = torch.where(is_s1[0], 0.8, torch.where(is_s2[0], 0.1, 0.0))
    men_mult[1] = torch.where(is_s1[1], 0.1, torch.where(is_s2[1], 0.85, 0.0))
    men_mult[2] = torch.where(st.u["side"][2] > 0, 0.9, 0.0)
    men_mult[3] = torch.where(st.u["side"][3] > 0, 0.55, 0.0)
    st.u["men"] = (st.u["men0"].float() * men_mult).to(st.u["men"].dtype)
    outcome = torch.tensor([
        int(CR.OutcomeKind.ROUT_WIN),
        int(CR.OutcomeKind.ROUT_LOSS),
        int(CR.OutcomeKind.STALL),
        int(CR.OutcomeKind.TIMEOUT_ATT),
    ], dtype=torch.long)
    is_att = torch.tensor([True, False, True, True], dtype=torch.bool)

    ref = CR.compute_terminal_utility_np(
        st.u["men"].numpy(), st.u["men0"].numpy(), st.u["hp"].numpy(),
        st.u["cost"].numpy(), st.u["side"].numpy(), outcome.numpy(),
        is_attacker=is_att.numpy(), allow_non_terminal=True,
    )

    real_item = torch.Tensor.item
    item_calls = 0

    def spy_item(self):
        nonlocal item_calls
        item_calls += 1
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "item", spy_item)
    out = CR.state_terminal_utility(st, outcome, is_attacker=is_att, allow_non_terminal=True)
    assert item_calls == 0, f"Unexpected .item() sync calls: {item_calls}"
    assert np.allclose(out["u_base"].numpy(), ref["u_base"], atol=1e-5)
    assert np.allclose(out["u_total"].numpy(), ref["u_total"], atol=1e-5)

    with pytest.raises(ValueError, match="OutcomeKind.STALL requires"):
        CR.state_terminal_utility(st, outcome, is_attacker=None, allow_non_terminal=True)


def test_snap_passable_gpu_exact_parity():
    from net.unit import view as V
    from sim import orders as O

    # Open/flat map: zero-change identity
    flat_nv = NavMap(blocked=None, heights=(np.zeros((16, 16), np.float32), -256.0, -256.0, 32.0), map_half=256.0)
    B, N = 2, 6
    kind = torch.tensor([[O.MOVE, O.WITHDRAW, O.HOLD, O.ATTACK, O.MOVE, O.MOVE],
                         [O.MOVE, O.MOVE, O.WITHDRAW, O.HOLD, O.MOVE, O.MOVE]], dtype=torch.long)
    xs = torch.tensor([[10.0, -20.0, 30.0, 40.0, 0.0, 260.0],
                       [5.0, -50.0, 15.0, 0.0, -10.0, 20.0]], dtype=torch.float32)
    zs = torch.tensor([[0.0, 10.0, -10.0, 20.0, -15.0, 0.0],
                       [0.0, 5.0, 20.0, 0.0, 10.0, -30.0]], dtype=torch.float32)
    ords_flat = O.Orders(kind, xs.clone(), zs.clone(), torch.full((B, N), -1, dtype=torch.long), torch.zeros((B, N), dtype=torch.bool))
    raw_u = torch.zeros((B, N, max(V.I["x"], V.I["z"]) + 2), dtype=torch.float32)
    raw_u[..., V.I["x"]] = xs - 5.0
    raw_u[..., V.I["z"]] = zs + 5.0
    live_u = torch.ones((B, N), dtype=torch.bool)
    ar = {
        "x": xs.clone(),
        "z": zs.clone(),
        "b": torch.zeros((B, N), dtype=torch.float32),
        "front": torch.full((B, N), 40.0, dtype=torch.float32),
        "depth": torch.full((B, N), 24.0, dtype=torch.float32),
    }
    res_flat = HR.snap_passable_orders(ords_flat, raw_u, live_u, ar, [flat_nv, flat_nv])
    assert torch.equal(res_flat.x[:, :5], xs[:, :5])
    assert res_flat.x[0, 5].item() == pytest.approx(240.0)

    # Obstacle map with rock wall + corner wall + completely blocked island
    grid = np.zeros((128, 128), dtype=np.uint8)
    grid[58:70, 56:72] = 1   # central obstacle block around x=[-32..32], z=[-24..24] (step=4, x0=z0=-256)
    grid[10:25, 10:25] = 1   # secondary obstacle
    grid[0:5, 0:5] = 1
    obs_nv = NavMap(blocked=(grid, -256.0, -256.0, 4.0), map_half=256.0)

    xs_o = torch.tensor([[0.0, -20.0, 12.0, -200.0, 80.0, 0.0],
                         [100.0, 2.5, 250.0, -180.0, 0.0, -35.0]], dtype=torch.float32)
    zs_o = torch.tensor([[0.0, 0.0, 10.0, -190.0, 80.0, -10.0],
                         [100.0, -3.5, 250.0, -185.0, 15.0, 10.0]], dtype=torch.float32)
    raw_o = torch.zeros((B, N, max(V.I["x"], V.I["z"]) + 2), dtype=torch.float32)
    raw_o[..., V.I["x"]] = torch.tensor([[-80.0, 50.0, 10.0, -120.0, 0.0, 0.0],
                                         [50.0, 30.0, 0.0, -220.0, 60.0, -90.0]])
    raw_o[..., V.I["z"]] = torch.tensor([[0.0, 40.0, -50.0, -150.0, 0.0, -60.0],
                                         [50.0, 20.0, 0.0, -120.0, 30.0, -20.0]])
    # Mix area_check active (dist <= 2.0) and inactive (dist > 2.0)
    ar_o = {
        "x": xs_o.clone() + torch.tensor([[0.0, 50.0, 0.5, 0.0, 0.0, 10.0],
                                          [0.0, 0.2, 0.0, 30.0, 0.0, 0.0]]),
        "z": zs_o.clone(),
        "b": torch.tensor([[0.0, 30.0, 45.0, 15.0, 0.0, 0.0],
                           [0.0, 90.0, 0.0, 0.0, 120.0, 0.0]]),
        "front": torch.full((B, N), 56.0),
        "depth": torch.full((B, N), 36.0),
    }
    ords_obs = O.Orders(kind, xs_o.clone(), zs_o.clone(), torch.full((B, N), -1, dtype=torch.long), torch.zeros((B, N), dtype=torch.bool))
    mv_mask = live_u & ((kind == O.MOVE) | (kind == O.WITHDRAW))
    xs_q = torch.round(xs_o.to(torch.float64) * 10.0) / 10.0
    zs_q = torch.round(zs_o.to(torch.float64) * 10.0) / 10.0
    blk = mv_mask & (
        obs_nv.is_blocked_pt_torch(xs_o, zs_o, r_m=6.0, margin=16.0)
        | obs_nv.is_blocked_pt_torch(xs_q, zs_q, r_m=6.0, margin=16.0)
    )
    assert bool(blk.any()), "Obstacle test must include blocked MOVE/WITHDRAW points"

    gpu_x, gpu_z = HR._snap_passable_gpu(
        obs_nv, xs_o, zs_o, raw_o[..., V.I["x"]], raw_o[..., V.I["z"]],
        ar_o["x"], ar_o["z"], ar_o["b"], ar_o["front"], ar_o["depth"], blk,
        r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0,
    )
    # Compare against independent reference CPU NavMap.nearest_passable loop
    import math as _math
    ref_x, ref_z = xs_o.clone(), zs_o.clone()
    for b in range(B):
        for i in range(N):
            if not bool(blk[b, i]):
                continue
            tx, tz = float(xs_o[b, i]), float(zs_o[b, i])
            ux, uz = float(raw_o[b, i, V.I["x"]]), float(raw_o[b, i, V.I["z"]])
            ax, az = float(ar_o["x"][b, i]), float(ar_o["z"][b, i])
            angle, front, depth = float(ar_o["b"][b, i]), float(ar_o["front"][b, i]), float(ar_o["depth"][b, i])
            area_fn = None
            if _math.hypot(tx - ax, tz - az) <= 2.0:
                ab = _math.radians(angle)
                hf, hd = 0.5 * front, 0.5 * depth
                ca, sa = _math.cos(ab), _math.sin(ab)

                def _in_ar(px, pz, _ax=ax, _az=az, _ca=ca, _sa=sa, _hf=hf, _hd=hd):
                    dx, dz = px - _ax, pz - _az
                    return abs(dx * _ca - dz * _sa) <= _hf and abs(dx * _sa + dz * _ca) <= _hd

                area_fn = _in_ar
            pt = obs_nv.nearest_passable(
                tx, tz, r_m=6.0, max_r=64.0, step_m=4.0, margin=16.0,
                toward_xy=(ux, uz), area_check=area_fn, quantize_decimals=1,
            )
            if pt is not None:
                ref_x[b, i] = float(pt[0])
                ref_z[b, i] = float(pt[1])
    assert torch.equal(gpu_x, ref_x), f"x mismatch:\n{gpu_x}\nvs\n{ref_x}"
    assert torch.equal(gpu_z, ref_z), f"z mismatch:\n{gpu_z}\nvs\n{ref_z}"
    # Every repaired MOVE/WITHDRAW point must be passable (when a point exists within max_r)
    repaired_blk = blk & obs_nv.is_blocked_pt_torch(gpu_x, gpu_z, r_m=6.0, margin=16.0)
    for b in range(B):
        for i in range(N):
            if bool(blk[b, i]) and obs_nv.nearest_passable(
                float(xs_o[b, i]), float(zs_o[b, i]), r_m=6.0, max_r=64.0, step_m=4.0, margin=16.0,
                toward_xy=(float(raw_o[b, i, V.I["x"]]), float(raw_o[b, i, V.I["z"]])), quantize_decimals=1,
            ) is not None:
                assert not bool(repaired_blk[b, i]), f"Repaired point ({b}, {i}) still blocked"

    # Astra P1-3 & P1-4 counterexamples:
    # (a) FP64 half-mm rounding boundary at goal=(0, 0.1875), toward=(28, -29)
    ce_grid = np.zeros((32, 32), dtype=np.uint8)
    ce_grid[15:17, 15:17] = 1
    ce_nv = NavMap(blocked=(ce_grid, -64.0, -64.0, 4.0), map_half=64.0)
    ce_x = torch.tensor([[0.0]], dtype=torch.float32)
    ce_z = torch.tensor([[0.1875]], dtype=torch.float32)
    ce_ux = torch.tensor([[28.0]], dtype=torch.float32)
    ce_uz = torch.tensor([[-29.0]], dtype=torch.float32)
    ce_ar_x = torch.tensor([[100.0]], dtype=torch.float32)
    ce_ar_z = torch.tensor([[100.0]], dtype=torch.float32)
    ce_zero = torch.zeros((1, 1), dtype=torch.float32)
    ce_blk = torch.ones((1, 1), dtype=torch.bool)
    ce_gx, ce_gz = HR._snap_passable_gpu(
        ce_nv, ce_x, ce_z, ce_ux, ce_uz, ce_ar_x, ce_ar_z, ce_zero, ce_zero, ce_zero, ce_blk,
        r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0,
    )
    ce_ref = ce_nv.nearest_passable(0.0, 0.1875, r_m=6.0, max_r=64.0, step_m=4.0, margin=16.0,
                                    toward_xy=(28.0, -29.0), quantize_decimals=1)
    assert (float(ce_gx[0, 0]), float(ce_gz[0, 0])) == pytest.approx(ce_ref, abs=1e-6)

    # (b) Large-map d_ref > 2097.151m overflow case: map_half=1020, goal=(940,940), unit=(-940,-940) (~2658m)
    lg_grid = np.zeros((256, 256), dtype=np.uint8)
    lg_grid[242:248, 242:248] = 1
    lg_nv = NavMap(blocked=(lg_grid, -1020.0, -1020.0, 8.0), map_half=1020.0)
    lg_x = torch.tensor([[940.0]], dtype=torch.float32)
    lg_z = torch.tensor([[940.0]], dtype=torch.float32)
    lg_ux = torch.tensor([[-940.0]], dtype=torch.float32)
    lg_uz = torch.tensor([[-940.0]], dtype=torch.float32)
    lg_ar_x = torch.tensor([[0.0]], dtype=torch.float32)
    lg_ar_z = torch.tensor([[0.0]], dtype=torch.float32)
    lg_gx, lg_gz = HR._snap_passable_gpu(
        lg_nv, lg_x, lg_z, lg_ux, lg_uz, lg_ar_x, lg_ar_z, ce_zero, ce_zero, ce_zero, ce_blk,
        r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0,
    )
    lg_ref = lg_nv.nearest_passable(940.0, 940.0, r_m=6.0, max_r=64.0, step_m=4.0, margin=16.0,
                                    toward_xy=(-940.0, -940.0), quantize_decimals=1)
    assert lg_ref is not None
    assert (float(lg_gx[0, 0]), float(lg_gz[0, 0])) == pytest.approx(lg_ref, abs=1e-6)


def test_mixed_enemy_fn_bit_exact_multitick():
    from net.common import branch_rollout as BR
    from sim import orders as O

    armies = [parity.skirmish(generals=True) for _ in range(4)]
    step_fn = battle.stepper("cpu", compile=False)
    for names in (
        ["ai_train", "ai_train", "flank_hunter", "flank_hunter"],
        ["ai_train", "flank_hunter", "ai_defend_hold", "human_train"],
    ):
        st_mix = scenario.build(armies, parity.P)
        st_ref = st_mix.clone()
        mixed_fn = BR.make_enemy_fn(names, sides=(2,))
        singles = [BR.make_enemy_fn([nm], sides=(2,)) for nm in names]
        for tick in range(5):
            o_mix = mixed_fn(st_mix)
            for b, fn in enumerate(singles):
                st_b = BR._slice_state(st_ref, [b])
                o_b = fn(st_b)
                for fld in O.FIELDS:
                    assert torch.equal(getattr(o_mix, fld)[b:b + 1], getattr(o_b, fld)), (
                        f"Mismatch names={names} tick={tick} b={b} fld={fld}"
                    )
            step_fn(st_mix, o_mix, parity.P)
            step_fn(st_ref, o_mix, parity.P)


def test_strat_fifo_buffer_banks_replay_and_flags(monkeypatch):
    import os
    from collections import deque
    from net.operative import train_operative_s3 as s3
    from net.strategist import train_generic_strat as tgs

    # Parser defaults and no conflict with Operative S3
    args_s = tgs.parser().parse_args(["--op-ckpt", "op.pt", "--tac-ckpt", "tac.pt", "--out-dir", "out"])
    assert args_s.buffer_banks == 1
    assert args_s.cuda_graph is False

    args_s3 = tgs.parser()
    args_s3.set_defaults(buffer_banks=3)
    parsed_s3 = args_s3.parse_args(["--op-ckpt", "op.pt", "--tac-ckpt", "tac.pt", "--out-dir", "out"])
    assert parsed_s3.buffer_banks == 3
    assert callable(s3.main)

    # FX cache env default on CUDA compile path (avoid mutating immutable C type torch.device)
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    monkeypatch.setattr(tgs.torch, "device", lambda _d: SimpleNamespace(type="cuda"))
    monkeypatch.setattr(tgs.torch, "set_float32_matmul_precision", lambda _p: None)
    tgs.configure_torch_runtime("cuda", no_compile=False)
    assert os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "1"
    monkeypatch.undo()

    # Rolling 3-bank FIFO replay accepts steps cleanly and evicts on cap/drift
    own, nav = roster(), NavMap()
    visible = [DeployUnit(99, parity.SKV[1], (0., 0.))]
    row = GN.observation(own, visible, ZONE, nav, GN.mission("destroy", 1, nav))
    inputs = GN.batch_inputs([row, row], "cpu")
    info = GN.roster_info(own, parity.P)
    strat = GN.GenericStrategistNet()
    anchor = GN.GenericStrategistNet()
    anchor.load_state_dict(strat.state_dict())
    anchor.eval().requires_grad_(False)
    opt = torch.optim.AdamW(strat.parameters(), lr=1e-4)
    rt = SimpleNamespace(
        args=SimpleNamespace(device="cpu", bf16_nets=False, anchor_kl_coef=0.05, kl_cap=0.05, replay_epochs=2),
        strat=strat,
    )
    banks = deque(maxlen=3)
    total_accepted = 0
    with torch.no_grad():
        logits, means = strat(*inputs)
    for it in range(4):
        samples = [GN.draw_plan(means[0, 0], info, ZONE, sample=True)[1] for _ in range(4)]
        stacked = GN.stack_traces(samples, "cpu")
        parent = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        modes = torch.zeros(4, dtype=torch.long)
        u = torch.tensor([[1.0, -1.0], [-0.5, 0.5]]) + 0.05 * it
        destroy = torch.tensor([True, False])
        banks.append(dict(inputs=inputs, parent=parent, modes=modes, samples=stacked, u=u, destroy=destroy))
        assert len(banks) <= 3
        total_accepted += tgs.replay_strat_banks(rt, opt, anchor, banks)
    assert total_accepted > 0
    assert 1 <= len(banks) <= 3
    assert all(torch.isfinite(p).all() for p in strat.parameters())

    # Explicitly verify FIFO retains all 3 banks when drift stays well below 2 * kl_cap
    strat_small = GN.GenericStrategistNet()
    anchor_small = GN.GenericStrategistNet()
    anchor_small.load_state_dict(strat_small.state_dict())
    anchor_small.eval().requires_grad_(False)
    opt_small = torch.optim.AdamW(strat_small.parameters(), lr=1e-6)
    rt_small = SimpleNamespace(
        args=SimpleNamespace(device="cpu", bf16_nets=False, anchor_kl_coef=0.05, kl_cap=0.5, replay_epochs=1),
        strat=strat_small,
    )
    banks_3 = deque(maxlen=3)
    with torch.no_grad():
        _, means_s = strat_small(*inputs)
    for it in range(4):
        samples = [GN.draw_plan(means_s[0, 0], info, ZONE, sample=True)[1] for _ in range(4)]
        stacked = GN.stack_traces(samples, "cpu")
        parent = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        modes = torch.zeros(4, dtype=torch.long)
        u = torch.tensor([[1.0, -1.0], [-0.5, 0.5]]) + 0.05 * it
        destroy = torch.tensor([True, False])
        banks_3.append(dict(inputs=inputs, parent=parent, modes=modes, samples=stacked, u=u, destroy=destroy))
        tgs.replay_strat_banks(rt_small, opt_small, anchor_small, banks_3)
    assert len(banks_3) == 3

    # Explicitly verify drift eviction drops stale banks when drift > 2 * kl_cap
    rt_small.args.kl_cap = 1e-6
    with torch.no_grad():
        for p in strat_small.parameters():
            p.add_(0.25)
    assert tgs.replay_strat_banks(rt_small, opt_small, anchor_small, banks_3) == 0
    assert len(banks_3) == 0


def test_warmstart_v5_six_group_teacher_and_side_role():
    from net.common.vision_v2 import build_passport_ext
    from net.strategist import warmstart_generic_strat as bc
    from net.tactic import shootgrp as SG

    # Mixed 16-unit army: 10 melee + 3 arching shooters + 2 direct shooters + 1 lord.
    own = (
        [DeployUnit(i, parity.EMP[1], (-180. + i * 35., -240.), 28.) for i in range(10)]
        + [DeployUnit(10 + i, "wh_main_emp_inf_crossbowmen", (-60. + i * 45., -280.), 26.) for i in range(3)]
        + [DeployUnit(13 + i, parity.EMP[3], (100. + i * 40., -260.), 25.) for i in range(2)]
        + [DeployUnit(15, parity.EMP[0], (0., -260.), 10.)]
    )
    zone = dict(x=0., z=-220., b=0., front=900., depth=320.)
    nav = NavMap()
    # Explicitly pass mission_type="hold" with side_role="attacker" to catch the old bug.
    ctx = GN.mission("hold", 1, nav)
    mode, target = bc.teacher((own, [], zone, nav, ctx), parity.P)
    assert mode != 0

    roster_u, roles, _ = GN.roster_info(own, parity.P)
    assert sorted(roles.tolist()) == [0]*10 + [1]*3 + [3] + [4]*2
    teams = {g: [] for g in range(GN.GROUPS)}
    for unit, role, gid in zip(roster_u, roles.tolist(), target["assign"].tolist()):
        teams[gid].append((unit, role))

    # Melee stays in (0, 1, 2) with <= 5 units per group (soft_cap=5, zero monoliths).
    for gid in (0, 1, 2):
        assert len(teams[gid]) <= 5
        assert all(r in (0, 2) for _, r in teams[gid])
    assert sum(len(teams[gid]) for gid in (0, 1, 2)) == 10

    # Strict pure_ranged separation and isolated lord.
    assert len(teams[3]) == 3 and all(r == 1 for _, r in teams[3])
    assert len(teams[4]) == 2 and all(r == 4 for _, r in teams[4])
    assert len(teams[5]) == 1 and teams[5][0][1] == 3
    for gid in (3, 4):
        c75 = build_passport_ext([u.key for u, _ in teams[gid]])["card75"][None]
        assert bool(SG.is_missile_infantry(c75).all())

    # Exact reachability: oracle preference logits cause greedy draw_plan to reproduce teacher assignment.
    pref = {
        0: (0, 1, 2, 5, 3, 4),
        1: (3, 4, 0, 1, 2, 5),
        2: (1, 2, 0, 5, 3, 4),
        3: (5, 0, 1, 2, 3, 4),
        4: (4, 3, 0, 1, 2, 5),
    }
    oracle = torch.zeros(GN.GROUPS, sum(GN.SIZES))
    for r, order in pref.items():
        for rank, gid in enumerate(order):
            oracle[gid, GN.GEOM + r] = float(GN.GROUPS - rank)
    _, oracle_trace = GN.draw_plan(oracle, GN.roster_info(own, parity.P), zone, sample=False)
    assert torch.equal(oracle_trace["assign"], target["assign"])
    assert torch.equal(oracle_trace["allowed"], target["allowed"])

    # Full 20-unit WH3 army (15 melee + 2 arching + 2 direct + 1 lord) -> 5+5+5+2+2+1, zero melee spill.
    own20 = (
        [DeployUnit(i, parity.EMP[1], (-250. + i * 32., -240.), 28.) for i in range(15)]
        + [DeployUnit(15 + i, "wh_main_emp_inf_crossbowmen", (-40. + i * 50., -280.), 26.) for i in range(2)]
        + [DeployUnit(17 + i, parity.EMP[3], (110. + i * 40., -260.), 25.) for i in range(2)]
        + [DeployUnit(19, parity.EMP[0], (0., -260.), 10.)]
    )
    _, tgt20 = bc.teacher((own20, [], zone, nav, ctx), parity.P)
    counts20 = [(tgt20["assign"] == g).sum().item() for g in range(GN.GROUPS)]
    assert counts20 == [5, 5, 5, 2, 2, 1]
    _, oracle20 = GN.draw_plan(oracle, GN.roster_info(own20, parity.P), zone, sample=False)
    assert torch.equal(oracle20["assign"], tgt20["assign"])

    # Shooters and lord ALWAYS get SUPPORT + WALK even when attacking; active melee get PRESSURE + RUN.
    support_idx = GN.EFFECTS.index("SUPPORT")
    pressure_idx = GN.EFFECTS.index("PRESSURE")
    walk_idx = GN.PACES.index("WALK")
    run_idx = GN.PACES.index("RUN")
    for gid in (0, 1, 2):
        if teams[gid]:
            assert int(target["effect"][gid]) == pressure_idx
            assert int(target["pace"][gid]) == run_idx
    for gid in (3, 4, 5):
        assert int(target["effect"][gid]) == support_idx
        assert int(target["pace"][gid]) == walk_idx

    # Verify bc_loss permutation invariance on the 6-group target.
    scene = (own, [], zone, nav, ctx)
    inputs = GN.batch_inputs([GN.observation(*scene)], "cpu")
    labels = bc.targets([(mode, target)], "cpu")
    model = GN.GenericStrategistNet()
    logits, heads = model(*inputs)
    loss_a = bc.bc_loss((logits, heads), *labels)
    perm = torch.tensor([4, 2, 5, 0, 3, 1])
    other = heads[:, :, perm].clone()
    other[..., -GN.GROUPS:] = other[..., -GN.GROUPS:][..., perm]
    torch.testing.assert_close(loss_a, bc.bc_loss((logits, other), *labels))


def test_generic_strategist_loads_v5_and_legacy_4group(tmp_path):
    own, nav = roster(), NavMap()
    visible = [DeployUnit(99, parity.SKV[1], (0., 0.))]
    ctx = GN.mission("destroy", 1, nav)
    inputs = GN.batch_inputs([GN.observation(own, visible, ZONE, nav, ctx)], "cpu")
    info = GN.roster_info(own, parity.P)

    # New 6-group checkpoint roundtrip.
    m6 = GN.GenericStrategistNet()
    assert m6.n_groups == 6
    p6 = tmp_path / "strat_v5.pt"
    GN.save_generic_strategist(p6, m6, {"step": 1})
    l6 = GN.load_generic_strategist(p6)
    assert l6.n_groups == 6 and l6.meta["n_groups"] == 6
    out6 = l6(*inputs)
    assert out6[1].shape[2] == 6
    plan6, _ = l6.propose(own, visible, ZONE, nav, ctx, params=parity.P)
    assert len(plan6.places) == len(own)
    _, tr6 = GN.draw_plan(out6[1][0, 0], info, ZONE)
    ids = torch.zeros(1, dtype=torch.long)
    s6, kl6 = GN.action_stats(out6, tuple(x.detach() for x in out6), ids, ids, GN.stack_traces([tr6], "cpu"))
    assert torch.isfinite(s6).all() and torch.allclose(kl6, torch.zeros_like(kl6))

    # Legacy 4-group checkpoint without n_groups key in dict or meta.
    m4 = GN.GenericStrategistNet(n_groups=4)
    p4 = tmp_path / "strat_v4_legacy.pt"
    torch.save(dict(kind="generic_strategist", arch_version="v3", net=m4.state_dict(),
                    meta=dict(step=5, arch_version="v3")), p4)
    l4 = GN.load_generic_strategist(p4)
    assert l4.n_groups == 4 and l4.meta["n_groups"] == 4
    out4 = l4(*inputs)
    assert out4[1].shape[2] == 4
    plan4, _ = l4.propose(own, visible, ZONE, nav, ctx, params=parity.P)
    assert len(plan4.places) == len(own)
    _, tr4 = GN.draw_plan(out4[1][0, 0], info, ZONE)
    s4, kl4 = GN.action_stats(out4, tuple(x.detach() for x in out4), ids, ids, GN.stack_traces([tr4], "cpu"))
    assert torch.isfinite(s4).all() and torch.allclose(kl4, torch.zeros_like(kl4))


@torch.no_grad()
@pytest.mark.parametrize("attacker", [1, 2])
def test_stage3_sim_and_bridge_t0_first_b_and_attacker_escalation(attacker):
    st = scenario.build([parity.skirmish(gap=440., generals=True)], parity.P)
    st.attacker.fill_(attacker)
    op_sim = net_v2.OperativeNet2().eval()
    op_br = net_v2.OperativeNet2().eval()
    op_br.load_state_dict(op_sim.state_dict())
    tac_sim, tac_br = TacticNet4().eval(), TacticNet4().eval()
    tac_br.load_state_dict(tac_sim.state_dict())
    bb_sim, bb_br = RelEntityBackboneV2().eval(), RelEntityBackboneV2().eval()
    bb_br.load_state_dict(bb_sim.state_dict())

    seen_sim, seen_br = [], []

    def spy(store):
        def hook(_mod, _args, _kwargs):
            ctx = _args[1]
            on = ctx.groups.on
            ages = ctx.groups.age[on].tolist()
            first_b = (not bool(on.any())) or (not bool((on & (ctx.groups.age > 0.5)).any()))
            store.append((ages, first_b))
        return hook

    # Start both in hold while gap > 170m and enemy hp == 1.0.
    spec = dict(st=st, card=cards(st, "cpu").float(), destroy=torch.tensor([False]),
                enemy_scripts=["nearest"], nav_list=[None], plans=[intents()])
    roll = HybridRollout(spec, op_sim, tac_sim, parity.P, "cpu", rel_backbone=bb_sim,
                         stage3_intent=True, check_parcels=True)
    chain = HybridChain(op_br, tac_br, params=parity.P, op_greedy=True, rel_backbone=bb_br,
                        plans={"parity": intents()}, task="hold", stage3_intent=True, check=False, dump_ticks=0)
    op_sim.register_forward_pre_hook(spy(seen_sim), with_kwargs=True)
    op_br.register_forward_pre_hook(spy(seen_br), with_kwargs=True)

    # At t=0: both run O2 immediately with age==0 -> first_b=True!
    step = battle.stepper("cpu", compile=False)
    roll.step_second(step)
    doc0 = parity.doc_of_sim(st, 0, 0)
    doc0["attacker"] = attacker
    chain.decide(doc0)
    assert roll.op_step_idx == 1 and chain.op_step_idx == 1
    assert seen_sim[0][1] is True and all(a == 0.0 for a in seen_sim[0][0])
    assert seen_br[0][1] is True and all(a == 0.0 for a in seen_br[0][0])

    # At t=45s with untouched enemy far away (>170m): attacker escalates, defender stays hold.
    roll.sec = 45
    roll.step_second(step)
    doc45 = parity.doc_of_sim(st, 0, 45000)
    doc45["attacker"] = attacker
    chain.decide(doc45)
    expected = (attacker == 1)
    assert bool(roll.destroy.item()) is expected
    assert bool(roll.mission_destroy.item()) is False
    assert bool(roll.gather([0]).mission_destroy.item()) is False
    assert bool(chain.destroy.item()) is expected
    assert chain.verb == ("destroy" if expected else "hold")
    assert chain.next_op == 60.0

    # Late first doc (t=1000ms) still fires O2 immediately with next_op anchored to 0.
    late_chain = HybridChain(op_br, tac_br, params=parity.P, op_greedy=True, rel_backbone=bb_br,
                             plans={"parity": intents()}, task="hold", stage3_intent=True, check=False, dump_ticks=0)
    doc_late = parity.doc_of_sim(st, 0, 1000)
    doc_late["attacker"] = attacker
    late_chain.decide(doc_late)
    assert late_chain.op_step_idx == 1 and late_chain.next_op == 15.0


def _make_v6_roster(n_own: int, zone: dict) -> list[DeployUnit]:
    """Build a varied observable roster of size n_own inside zone."""
    keys = (
        parity.EMP[0],                 # lord: wh_main_emp_cha_general_0
        parity.EMP[1],                 # melee anti: wh_main_emp_inf_spearmen_0
        parity.EMP[2],                 # melee line: wh_dlc04_emp_inf_flagellants_0
        "wh_main_emp_inf_crossbowmen", # arching shooter
        parity.EMP[3],                 # direct shooter: wh3_dlc25_emp_inf_nuln_ironsides
        parity.EMP[4],                 # fast cavalry: wh_main_emp_cav_demigryph_knights_0
    )
    out = []
    cols = max(1, min(10, int(np.ceil(np.sqrt(n_own * 2.0)))))
    rows = max(1, int(np.ceil(n_own / cols)))
    a = np.radians(float(zone["b"]))
    ca, sa = float(np.cos(a)), float(np.sin(a))
    for i in range(n_own):
        key = keys[0] if i == 0 else keys[1 + (i % (len(keys) - 1))]
        r, c = divmod(i, cols)
        u = 0.1 + 0.8 * ((c + 0.5) / cols)
        v = 0.2 + 0.6 * ((r + 0.5) / rows)
        lat = (u - 0.5) * float(zone["front"])
        fwd = (v - 0.5) * float(zone["depth"])
        x = float(zone["x"]) + lat * ca + fwd * sa
        z = float(zone["z"]) - lat * sa + fwd * ca
        out.append(DeployUnit(i, key, (x, z), 24.0))
    return out


def test_v6_max_groups_and_masks():
    expected = {1: 1, 2: 1, 4: 2, 12: 6, 20: 10, 40: 20, 80: 40}
    for n, want in expected.items():
        got = GN.max_groups_for(n)
        assert got == want, f"n={n}: expected {want}, got {got}"
        assert got * 10 >= n
        assert 1 <= got <= min(40, n)
    assert GN.max_groups_for(0) == 0

    model = GN.GenericStrategistNetV6().eval()
    nav = NavMap(map_half=512.0)
    zone = dict(x=0., z=-320., b=0., front=960., depth=360.)
    for n in (1, 2, 12, 20, 40, 80):
        own = _make_v6_roster(n, zone)
        inputs = GN.batch_inputs([GN.observation(own, [], zone, nav, GN.mission("destroy", 1, nav))], "cpu")
        with torch.no_grad():
            dec = model(*inputs, greedy=True)
        assert dec["forced"][0, 0].item() is True
        assert int(dec["assign"][0, 0].item()) == 0
        g_act = int(dec["active"][0].sum().item())
        assert 1 <= g_act <= GN.max_groups_for(n)
        # Check group size cap <= 10 and no self-links.
        counts = torch.bincount(dec["assign"][0, :n], minlength=g_act)
        assert int(counts.max().item()) <= 10
        assert (dec["links"][0, :, 0]).all()
        for g in range(g_act):
            assert dec["links"][0, g, g + 1].item() is False

    # Verify NEW is strictly forbidden when g_cur == max_groups (can_new == False).
    own_12 = _make_v6_roster(12, zone)
    inputs_12 = GN.batch_inputs([GN.observation(own_12, [], zone, nav, GN.mission("destroy", 1, nav))], "cpu")
    with torch.no_grad():
        with torch.random.fork_rng(devices=[]):
            # Force new_group_head bias huge so it opens groups until hard max_groups=6.
            model.new_group_head[-1].bias.fill_(100.0)
            dec_12 = model(*inputs_12, greedy=True)
            model.new_group_head[-1].bias.zero_()
    assert int(dec_12["active"][0].sum().item()) == GN.max_groups_for(12)
    assert not bool(dec_12["can_new"][0, -1].item())


def test_v6_canonical_permutation_zero_enemy_and_flip_sides():
    from net.strategist.features import canonical_roster_order

    model = GN.GenericStrategistNetV6().eval()
    nav = NavMap(map_half=512.0)
    zone = dict(x=0., z=-220., b=0., front=540., depth=216.)
    own = _make_v6_roster(12, zone)
    # Canonical order invariant to arbitrary roster permutation.
    canon_a = canonical_roster_order(own, zone, parity.P)
    canon_b = canonical_roster_order(list(reversed(own)), zone, parity.P)
    assert [u.uid for u in canon_a] == [u.uid for u in canon_b]

    # flip_sides: rotate zone & unit positions by 180 deg around origin -> identical canonical order.
    zone_flip = dict(x=-zone["x"], z=-zone["z"], b=zone["b"] + 180.0, front=zone["front"], depth=zone["depth"])
    own_flip = [DeployUnit(u.uid, u.key, (-u.start[0], -u.start[1]), u.width) for u in own]
    canon_flip = canonical_roster_order(own_flip, zone_flip, parity.P)
    assert [u.uid for u in canon_flip] == [u.uid for u in canon_a]

    # Astra P0.1 counterexample 1: front=400, x=0.18, b=0° vs 180°.
    z1 = dict(x=0., z=0., b=0., front=400., depth=200.)
    z1_flip = dict(x=0., z=0., b=180., front=400., depth=200.)
    o1 = [DeployUnit(0, parity.EMP[1], (0.18, 0.), 24.), DeployUnit(1, parity.EMP[1], (0.20, 0.), 24.)]
    o1_flip = [DeployUnit(0, parity.EMP[1], (-0.18, 0.), 24.), DeployUnit(1, parity.EMP[1], (-0.20, 0.), 24.)]
    obs1 = GN.observation(o1, [], z1, nav, GN.mission("destroy", 1, nav))
    obs1_f = GN.observation(o1_flip, [], z1_flip, nav, GN.mission("destroy", 1, nav))
    c1 = [u.uid for u in canonical_roster_order(o1, z1, parity.P)]
    c1_f = [u.uid for u in canonical_roster_order(o1_flip, z1_flip, parity.P)]
    e1 = [o1[i].uid for i in GN.canonical_own_order_from_obs(obs1[0], obs1[1], obs1[3], obs1[4])[0][0].tolist()]
    e1_f = [o1_flip[i].uid for i in GN.canonical_own_order_from_obs(obs1_f[0], obs1_f[1], obs1_f[3], obs1_f[4])[0][0].tolist()]
    assert c1 == c1_f == e1 == e1_f

    # Astra P0.1 counterexample 2: rotated zone b=30°, FP32 grid inversion near round4 boundary.
    z2 = dict(x=0., z=-220., b=30., front=416., depth=216.)
    z2_flip = dict(x=0., z=220., b=210., front=416., depth=216.)
    o2 = [DeployUnit(0, parity.EMP[1], (-149.9, -163.1), 24.), DeployUnit(1, parity.EMP[1], (-134.2, -135.9), 24.)]
    o2_flip = [DeployUnit(0, parity.EMP[1], (149.9, 163.1), 24.), DeployUnit(1, parity.EMP[1], (134.2, 135.9), 24.)]
    obs2 = GN.observation(o2, [], z2, nav, GN.mission("destroy", 1, nav))
    obs2_f = GN.observation(o2_flip, [], z2_flip, nav, GN.mission("destroy", 1, nav))
    c2 = [u.uid for u in canonical_roster_order(o2, z2, parity.P)]
    c2_f = [u.uid for u in canonical_roster_order(o2_flip, z2_flip, parity.P)]
    e2 = [o2[i].uid for i in GN.canonical_own_order_from_obs(obs2[0], obs2[1], obs2[3], obs2[4])[0][0].tolist()]
    e2_f = [o2_flip[i].uid for i in GN.canonical_own_order_from_obs(obs2_f[0], obs2_f[1], obs2_f[3], obs2_f[4])[0][0].tolist()]
    assert c2 == c2_f == e2 == e2_f

    # Astra Round-2 P1 counterexample: non-axial flip_sides b=30° vs 210° with FP64 zone_uv + explicit own_order.
    from net.strategist.features import zone_uv
    z3 = dict(x=0., z=-220., b=30., front=416., depth=216.)
    z3_flip = dict(x=0., z=220., b=210., front=416., depth=216.)
    o3 = [DeployUnit(0, parity.EMP[1], (-165.3, -147.3), 24.), DeployUnit(1, parity.EMP[1], (-149.6, -120.1), 24.)]
    o3_flip = [DeployUnit(0, parity.EMP[1], (165.3, 147.3), 24.), DeployUnit(1, parity.EMP[1], (149.6, 120.1), 24.)]
    for u, uf in zip(o3, o3_flip):
        assert zone_uv(*u.start, z3) == zone_uv(*uf.start, z3_flip)
    c3 = [u.uid for u in canonical_roster_order(o3, z3, parity.P)]
    c3_f = [u.uid for u in canonical_roster_order(o3_flip, z3_flip, parity.P)]
    assert c3 == c3_f
    inp3 = GN.batch_inputs([GN.observation(o3, [], z3, nav, GN.mission("destroy", 1, nav))], "cpu")
    inp3_f = GN.batch_inputs([GN.observation(o3_flip, [], z3_flip, nav, GN.mission("destroy", 1, nav))], "cpu")
    ord3 = torch.tensor([[o3.index(u) for u in canonical_roster_order(o3, z3, parity.P)]], dtype=torch.long)
    ord3_f = torch.tensor([[o3_flip.index(u) for u in canonical_roster_order(o3_flip, z3_flip, parity.P)]], dtype=torch.long)
    with torch.no_grad():
        enc3 = model.encode(*inp3, own_order=ord3)
        enc3_f = model.encode(*inp3_f, own_order=ord3_f)
    assert [o3[i].uid for i in enc3["own_src_idx"][0].tolist()] == [o3_flip[i].uid for i in enc3_f["own_src_idx"][0].tolist()] == c3

    # Verify encoder recovers exact same canonical order as canonical_roster_order under flip_sides.
    inp_a = GN.batch_inputs([GN.observation(own, [], zone, nav, GN.mission("destroy", 1, nav))], "cpu")
    inp_f = GN.batch_inputs([GN.observation(own_flip, [], zone_flip, nav, GN.mission("destroy", 1, nav))], "cpu")
    with torch.no_grad():
        enc_a = model.encode(*inp_a)
        enc_f = model.encode(*inp_f)
    uids_enc_a = [own[i].uid for i in enc_a["own_src_idx"][0].tolist()]
    uids_enc_f = [own_flip[i].uid for i in enc_f["own_src_idx"][0].tolist()]
    assert uids_enc_a == [u.uid for u in canon_a]
    assert uids_enc_f == [u.uid for u in canon_a]

    # N_en == 0 produces finite output with zero NaNs.
    with torch.no_grad():
        dec_zero = model(*inp_a, greedy=True)
    for k in ("mode_logits", "geom", "effect", "pace", "sync"):
        assert torch.isfinite(dec_zero[k]).all(), f"Non-finite {k} with N_en=0"

    # Bitwise permutation invariance across padded unit tensor (with NaNs in padding).
    units, mine, enemy, grid, meta = GN.batch_inputs(
        [GN.observation(own, [DeployUnit(99, parity.SKV[1], (0., 0.))], zone, nav, GN.mission("destroy", 1, nav))],
        "cpu",
    )
    units_pad = torch.cat((units, torch.full((1, 3, 79), float("nan"))), dim=1)
    mine_pad = torch.nn.functional.pad(mine, (0, 3))
    enemy_pad = torch.nn.functional.pad(enemy, (0, 3))
    with torch.no_grad():
        out_ref = model(units_pad, mine_pad, enemy_pad, grid, meta, greedy=True)
        perm = torch.randperm(units_pad.shape[1])
        out_perm = model(units_pad[:, perm], mine_pad[:, perm], enemy_pad[:, perm], grid, meta, greedy=True)
    assert torch.equal(out_ref["mode_logits"], out_perm["mode_logits"])
    assert torch.equal(out_ref["assign"], out_perm["assign"])
    assert torch.equal(out_ref["geom"], out_perm["geom"])
    assert torch.equal(out_ref["effect"], out_perm["effect"])
    assert torch.equal(out_ref["pace"], out_perm["pace"])
    assert torch.equal(out_ref["sync"], out_perm["sync"])


def test_v6_collect_replay_parity_mixed_batch_and_grads():
    model = GN.GenericStrategistNetV6()
    nav = NavMap(map_half=960.0)
    zone = dict(x=0., z=-320., b=0., front=1400., depth=420.)

    # Real end-to-end plan_batch(k=6) parity with mixed (U_b, G_b) and real sampling.
    sizes = (4, 12, 20)
    rows, scenes = [], []
    for n_own in sizes:
        own = _make_v6_roster(n_own, zone)
        obs = GN.observation(own, [DeployUnit(999, parity.SKV[1], (0., 0.))], zone, nav, GN.mission("destroy", 1, nav))
        rows.append(obs)
        scenes.append((own, zone, nav, parity.P))

    inputs = GN.batch_inputs(rows, "cpu")
    # Encourage diverse group counts across sampled k=6 branches.
    with torch.no_grad():
        model.new_group_head[-1].bias.zero_()
    out = model.plan_batch(inputs, scenes, k=6)
    valid_idx = [i for i, m in enumerate(out["modes"]) if m >= 0]
    assert len(valid_idx) >= 12
    parent = torch.tensor([out["parent_ids"][i] for i in valid_idx], dtype=torch.long)
    modes = torch.tensor([out["modes"][i] for i in valid_idx], dtype=torch.long)
    stacked = GN.stack_traces([out["traces"][i] for i in valid_idx], "cpu")
    collect_lps = torch.tensor([out["collect_lps"][i] for i in valid_idx], dtype=torch.float32)

    cur_eval = model.evaluate_traces(inputs, parent, modes, stacked)
    ref_eval = {k: v.detach() for k, v in cur_eval.items()}
    lp_replay, kl = GN.action_stats(cur_eval, ref_eval, modes, stacked)
    torch.testing.assert_close(lp_replay, collect_lps, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-6, rtol=0.)

    # Gradients flow finitely and non-zero into z_new, k_assign, sync_to, geom.
    loss = -lp_replay.mean()
    loss.backward()
    for name, p in (
        ("new_group_head", model.new_group_head[-1].weight),
        ("k_assign", model.k_assign.weight),
        ("q_sync", model.q_sync.weight),
        ("k_sync", model.k_sync.weight),
        ("head_geom", model.head_geom.weight),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, f"Bad grad for {name}"

    # P1.6: non-trivial UIDs [105, 119, 101] map to slot indices [0, 1, 2], NOT {uid: uid}.
    nt_own = [
        DeployUnit(105, parity.EMP[0], (-40., -220.), 16.),
        DeployUnit(119, parity.EMP[1], (0., -220.), 24.),
        DeployUnit(101, parity.EMP[3], (40., -220.), 24.),
    ]
    nt_zone = dict(x=0., z=-220., b=0., front=540., depth=216.)
    nt_inp = GN.batch_inputs([GN.observation(nt_own, [], nt_zone, nav, GN.mission("destroy", 1, nav))], "cpu")
    nt_out = model.eval().plan_batch(nt_inp, [(nt_own, nt_zone, nav, parity.P)], k=1)
    assert nt_out["slots"][0] == {105: 0, 119: 1, 101: 2}


def test_v6_review_fixes_realizer_stage2_and_teacher():
    from net.strategist import warmstart_generic_strat as bc

    nav = NavMap(map_half=512.0)
    zone = dict(x=0., z=-220., b=0., front=540., depth=216.)

    # P0.2: physical layout order follows spec.members, NOT UID-sorted IntentState.members.
    u_a = DeployUnit(10, parity.EMP[1], (-20., -220.), 10.)
    u_b = DeployUnit(20, parity.EMP[1], (20., -220.), 16.)
    plan_1 = realizer.ParametricPlan((realizer.GroupSpec(0, (0.5, 0.5), 0., 40., 20., "CONTROL", (10, 20), normalized=True),))
    dep_1 = realizer.realize_plan(plan_1, [u_a, u_b], zone, nav, params=parity.P, strict_groups=True)
    # Swap UIDs so 10 <-> 20 while keeping identical physical spec order (first=10m, second=16m).
    u_a2 = DeployUnit(99, parity.EMP[1], (-20., -220.), 10.)
    u_b2 = DeployUnit(5, parity.EMP[1], (20., -220.), 16.)
    plan_2 = realizer.ParametricPlan((realizer.GroupSpec(0, (0.5, 0.5), 0., 40., 20., "CONTROL", (99, 5), normalized=True),))
    dep_2 = realizer.realize_plan(plan_2, [u_a2, u_b2], zone, nav, params=parity.P, strict_groups=True)
    p1 = {p.uid: (p.x, p.z, p.heading, p.width) for p in dep_1.places}
    p2 = {p.uid: (p.x, p.z, p.heading, p.width) for p in dep_2.places}
    assert p1[10] == p2[99] and p1[20] == p2[5]

    # P1.1: Astra bounding-circle counterexample in _candidate_offsets.
    small_zone = dict(x=1.75, z=1.75, b=0., front=5.7, depth=5.7)
    q = realizer.Placement(0, 0, 0., 0., 2.8125, 2., 2., 2., 1)
    p = realizer.Placement(1, 0, 1.5, 1.5, 2.8125, 2., 2., 2., 1)
    cand = realizer._wire_position(p, 2., 2.)
    assert realizer.inside(small_zone, cand)
    assert realizer._separated(cand, q)
    offsets = list(realizer._candidate_offsets([p], 4., small_zone, {0: q}))
    assert (2.0, 2.0) in offsets

    # P1.2: Stage 2 direct z_mode_d conditioning changes outputs on 1-unit groups.
    model = GN.GenericStrategistNetV6().eval()
    own_1 = [DeployUnit(0, parity.EMP[0], (0., -220.), 16.)]
    inp_att = GN.batch_inputs([GN.observation(own_1, [], zone, nav, GN.mission("destroy", 1, nav))], "cpu")
    inp_def = GN.batch_inputs([GN.observation(own_1, [], zone, nav, GN.mission("hold", 2, nav))], "cpu")
    with torch.no_grad():
        enc_att = model.encode(*inp_att)
        enc_def = model.encode(*inp_def)
        assign_1 = torch.zeros((1, 1), dtype=torch.long)
        act_1 = torch.ones((1, 1), dtype=torch.bool)
        d_m0 = model._run_decoder(enc_att, torch.tensor([0]), teacher_assign=assign_1, teacher_active=act_1)
        d_m1 = model._run_decoder(enc_att, torch.tensor([1]), teacher_assign=assign_1, teacher_active=act_1)
        d_def = model._run_decoder(enc_def, torch.tensor([0]), teacher_assign=assign_1, teacher_active=act_1)
    for k in ("geom", "effect", "pace"):
        assert not torch.allclose(d_m0[k], d_m1[k]), f"Stage 2 {k} ignored mode on 1-unit group"
        assert not torch.allclose(d_m0[k], d_def[k]), f"Stage 2 {k} ignored attacker/defender on 1-unit group"

    # P1.3: Astra's 3 attacker compositions have PRESSURE combat group and pure shooters.
    compositions = [
        [parity.EMP[0], parity.EMP[1], parity.EMP[1], parity.EMP[1], parity.EMP[3]],
        [parity.EMP[0], parity.EMP[1], parity.EMP[3], parity.EMP[3], parity.EMP[3]],
        [parity.EMP[0], parity.EMP[1], parity.EMP[4], parity.EMP[3], "wh_main_emp_inf_crossbowmen"],
    ]
    shooter_keys = {parity.EMP[3], "wh_main_emp_inf_crossbowmen"}
    for keys in compositions:
        own_c = [DeployUnit(i, k, (-60. + i * 30., -220.), 24.) for i, k in enumerate(keys)]
        scene_c = (own_c, [DeployUnit(99, parity.SKV[1], (0., 0.))], zone, nav, GN.mission("destroy", 1, nav))
        _mode_c, tr_c = bc.teacher_v6(scene_c, parity.P)
        g_effects = [GN.EFFECTS[int(e)] for e in tr_c["effect"].tolist()]
        assert "PRESSURE" in g_effects, f"Missing PRESSURE combat group for {keys}: {g_effects}"
        # Every shooter group must remain pure (no melee/lord/cav mixed in).
        g_members: dict[int, list[str]] = {}
        for t_idx in range(len(own_c)):
            src = int(tr_c["order"][t_idx].item())
            gid = int(tr_c["assign"][t_idx].item())
            g_members.setdefault(gid, []).append(own_c[src].key)
        for gid, m_keys in g_members.items():
            if any(k in shooter_keys for k in m_keys):
                assert all(k in shooter_keys for k in m_keys), f"Shooters mixed with non-shooters: {m_keys}"


def test_v6_save_load_and_v3_legacy_compat(tmp_path):
    nav = load_nav_map("ksl_plains_01")
    zone = dict(x=0., z=-220., b=0., front=540., depth=216.)
    own = _make_v6_roster(8, zone)
    visible = [DeployUnit(99, parity.SKV[1], (0., 0.))]
    rows = [dict(n=str(u.uid), uid=u.uid, key=u.key, side=1, x=u.start[0], z=u.start[1], ow=u.width) for u in own]
    rows += [dict(key=visible[0].key, side=2, v=True)]
    doc = dict(units=rows, zones={"own": zone}, batch="compat", map="ksl_plains_01", attacker=1)

    # V6 roundtrip through save/load & deploy.GenericStrategist.
    v6 = GN.GenericStrategistNetV6().eval()
    p_v6 = tmp_path / "strat_v6.pt"
    GN.save_generic_strategist(p_v6, v6, {"step": 5})
    seat_v6 = deploy.GenericStrategist(p_v6)
    assert seat_v6.net.arch_version == "v6" and seat_v6.net.meta["arch_version"] == "v6"
    wire_v6, rec_v6 = seat_v6.decide(doc)
    assert wire_v6.count("place ") == len(own) and rec_v6["errors"] == 0

    # V3 legacy roundtrip compatibility.
    v3 = GN.GenericStrategistNet().eval()
    p_v3 = tmp_path / "strat_v3.pt"
    GN.save_generic_strategist(p_v3, v3, {"step": 2})
    seat_v3 = deploy.GenericStrategist(p_v3)
    assert seat_v3.net.arch_version == "v3" and seat_v3.net.meta["arch_version"] == "v3"
    wire_v3, rec_v3 = seat_v3.decide(doc)
    assert wire_v3.count("place ") == len(own) and rec_v3["errors"] == 0

    # Unknown arch_version must raise ValueError.
    p_bad = tmp_path / "strat_bad.pt"
    torch.save(dict(kind="generic_strategist", arch_version="v99", net={}, meta={}), p_bad)
    with pytest.raises(ValueError, match="Unknown generic strategist arch_version"):
        GN.load_generic_strategist(p_bad)

    # realizer forbids self-link and strict_groups forbids oversized group.
    with pytest.raises(ValueError, match="synchronize with itself"):
        realizer.realize_plan(
            realizer.ParametricPlan((realizer.GroupSpec(0, (0.5, 0.5), 0., 80., 40., "CONTROL", (0,), normalized=True, sync_to=0),)),
            own[:1], zone, nav, params=parity.P,
        )
    own_11 = _make_v6_roster(11, zone)
    with pytest.raises(ValueError, match="max_group capacity"):
        realizer.realize_plan(
            realizer.ParametricPlan((realizer.GroupSpec(0, (0.5, 0.5), 0., 280., 80., "CONTROL", tuple(range(11)), normalized=True),)),
            own_11, dict(zone, front=1200., depth=400.), nav, params=parity.P, strict_groups=True,
        )


def test_v6_scalability_stress_20_40_80():
    from net.operative.hybrid_runner import HybridTacticEngine

    model = GN.GenericStrategistNetV6().eval()
    nav = NavMap(map_half=1020.0)
    # Force model to emit many groups (up to hard_cap=40 on N=80).
    with torch.no_grad():
        model.new_group_head[-1].bias.fill_(8.0)

    for n_own, front, depth in ((20, 960., 360.), (40, 1400., 500.), (80, 1900., 760.)):
        zone = dict(x=0., z=-500., b=0., front=front, depth=depth)
        own = _make_v6_roster(n_own, zone)
        enemy = _make_v6_roster(n_own, dict(x=0., z=500., b=180., front=front, depth=depth))
        t0 = perf_counter()
        result, mode = model.deploy(own, enemy, zone, nav, GN.mission("destroy", 1, nav), parity.P)
        dt_ms = (perf_counter() - t0) * 1000.0
        assert len(result.places) == n_own
        assert 1 <= len(result.groups) <= GN.max_groups_for(n_own)
        for p in result.places:
            assert inside(zone, p)
        # Verify 0 pairwise overlaps.
        places = result.places
        for i in range(len(places)):
            for j in range(i + 1, len(places)):
                assert realizer._separated(places[i], places[j]), f"Overlap in N={n_own}: {i} vs {j}"
        print(f"v6_stress n_own={n_own} groups={len(result.groups)} mode={mode} cpu_ms={dt_ms:.1f}", flush=True)

        if n_own == 80:
            # Verify HybridTacticEngine.seed_intents supports 80v80 with up to G=40 groups!
            place_by_uid = {p.uid: p for p in places}
            army = dict(
                attacker=1,
                sides={
                    1: {"units": [dict(key=u.key, x=place_by_uid[u.uid].x, z=place_by_uid[u.uid].z,
                                       b=place_by_uid[u.uid].heading, width=place_by_uid[u.uid].width)
                                  for u in own]},
                    2: {"units": [dict(key=u.key, x=u.start[0], z=u.start[1], b=180., width=24.)
                                  for u in enemy]},
                },
            )
            st = scenario.build([army], parity.P, per_side=80)
            tac = TacticNet4().eval()
            eng = HybridTacticEngine(1, st.N, 40, "cpu", tac, stage3_intent=True)
            from net.tactic import raw as TR
            raw = TR.Seer(parity.P).peek(st)
            seeded = eng.seed_intents(raw, [result.groups], uid_to_slot=[{u.uid: u.uid for u in own}])
            assert int(seeded.on.sum().item()) == len(result.groups)
            assert int((seeded.member >= 0).sum().item()) == 80


def test_v6_bc_smoke_and_mixed_replay_banks():
    from net.strategist import train_generic_strat as shared, warmstart_generic_strat as bc

    nav = NavMap(map_half=960.0)
    zone = dict(x=0., z=-320., b=0., front=1400., depth=420.)
    scenes = [
        (_make_v6_roster(n, zone), [DeployUnit(999, parity.SKV[1], (0., 0.))], zone, nav, GN.mission(task, att, nav))
        for n, task, att in ((4, "hold", 2), (12, "destroy", 1), (20, "hold", 2), (40, "destroy", 1))
    ]
    inputs = GN.batch_inputs([GN.observation(*s) for s in scenes], "cpu")
    labels = bc.targets_v6([bc.teacher_v6(s, parity.P) for s in scenes], "cpu")
    modes, target = labels

    model = GN.GenericStrategistNetV6()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss0 = float(bc.bc_loss_v6(model, inputs, modes, target).detach())
    for _ in range(10):
        loss = bc.bc_loss_v6(model, inputs, modes, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    loss10 = float(bc.bc_loss_v6(model, inputs, modes, target).detach())
    assert loss10 < loss0, f"BC loss did not drop: {loss0:.4f} -> {loss10:.4f}"
    metrics = bc.evaluate(model.eval(), scenes, parity.P)
    assert metrics["valid_rate"] == 1.0

    # Smoke-test replay_strat_banks across mixed banks with different (U_max, G_max).
    import copy
    model.train()
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    rt = SimpleNamespace(
        strat=model,
        args=SimpleNamespace(kl_cap=0.5, anchor_kl_coef=0.1, replay_epochs=1),
    )
    opt_rl = torch.optim.AdamW(model.parameters(), lr=1e-4)
    banks = []
    for sub in ((0, 1), (2, 3)):
        sub_scenes = [scenes[i] for i in sub]
        sub_inp = GN.batch_inputs([GN.observation(*s) for s in sub_scenes], "cpu")
        sub_out = model.plan_batch(sub_inp, [(s[0], s[2], s[3], parity.P) for s in sub_scenes], k=2)
        banks.append(dict(
            inputs=sub_inp,
            parent=torch.tensor(sub_out["parent_ids"], dtype=torch.long),
            modes=torch.tensor(sub_out["modes"], dtype=torch.long),
            samples=GN.stack_traces(sub_out["traces"], "cpu"),
            u=torch.tensor([[0.2, 0.8], [0.7, 0.3]]),
            destroy=torch.tensor([False, True]),
        ))
    accepted = shared.replay_strat_banks(rt, opt_rl, anchor, banks)
    assert accepted >= 1


@torch.no_grad()
def test_anti_afk_relative_threshold_and_compat():
    from net.common import campaign_reward as CR, hybrid_snapshot as HS, remaining_value as RV
    from net.strategist import train_generic_strat as shared

    def _make_roll(attackers, *, stall_s=150, stall_min_dmg=0.005, disable_stall_termination=False, poll_every=5):
        armies = []
        for att in attackers:
            army = parity.skirmish(generals=True)
            army["attacker"] = att
            armies.append(army)
        st = scenario.build(armies, parity.P)
        plan = intents()
        spec = dict(
            st=st,
            card=cards(st, "cpu").float(),
            destroy=torch.zeros(len(attackers), dtype=torch.bool),
            enemy_scripts=["ai_train"] * len(attackers),
            nav_list=[None] * len(attackers),
            plans=[plan for _ in attackers],
        )
        return HS.HybridRollout(
            spec,
            net_v2.OperativeNet2().eval(),
            TacticNet4().eval(),
            parity.P,
            "cpu",
            rel_backbone=RelEntityBackboneV2().eval(),
            stage3_intent=True,
            disable_stall_termination=disable_stall_termination,
            stall_s=stall_s,
            stall_min_dmg=stall_min_dmg,
            poll_every=poll_every,
        )

    def _noop_sim(st, orders, params):
        st.t.add_(params.dt)

    # 1) Micro-damage below 0.5% of combined HP (hp0=2.0 -> thresh=0.010) triggers stall at sec=180
    #    Attacker gets loss + STALL_ATT (U=-1.5); defender gets win + STALL_DEF (U=0.0).
    roll = _make_roll([1, 2], stall_s=150, stall_min_dmg=0.005)
    assert torch.allclose(roll.hp0, torch.full((2,), 2.0))
    assert roll.stall_s == 150 and roll.stall_min_dmg == 0.005
    trk = HS.CampaignTracker(roll, disable_stall_termination=False)
    # total dmg = 0.008 across all side-1 units: >= legacy 0.004, < relative 0.010 (0.5% of 2.0)
    roll.st.u["hp"] = torch.where(roll.own_mask, torch.full_like(roll.st.u["hp"], 0.992), roll.st.u["hp"])
    roll.sec = 180
    roll.st.t.fill_(180.0)
    roll.step_second(_noop_sim)
    trk.update(roll)
    assert roll.stalled.tolist() == [True, True]
    assert roll.term_stall.tolist() == [True, True]
    assert roll.term_loss.tolist() == [True, False]
    assert roll.term_win.tolist() == [False, True]
    assert roll.term_sec.tolist() == [180, 180]
    assert trk.term_sec.tolist() == [180, 180]
    assert trk.outcome.tolist() == [int(CR.OutcomeKind.STALL_ATT), int(CR.OutcomeKind.STALL_DEF)]
    assert torch.allclose(trk.u_term, torch.tensor([-1.5, 0.0]))
    out = roll.finalize_outcome(win_bonus=1.5, stall_pen=0.85)
    assert out["win"].tolist() == [False, True]
    assert out["loss"].tolist() == [True, False]
    assert out["stall"].tolist() == [True, True]
    # Defender bonus stays 0.0 (no kiting reward), attacker penalized -max(0.85, 0.75*1.5)=-1.125.
    assert torch.allclose(out["bonus"], torch.tensor([-1.125, 0.0]))

    # 2) Live attrition >= 0.5% of combined HP per stall_s resets the clock well past 900s.
    roll_live = _make_roll([1, 2], stall_s=150, stall_min_dmg=0.005)
    roll_live.sec = 5
    while roll_live.sec <= 920:
        if roll_live.sec % 100 == 0:
            # 0.012 drop on side 1 (>= 0.010 = 0.5% of hp0=2.0) every 100s (< stall_s=150)
            roll_live.st.u["hp"] = torch.where(
                roll_live.own_mask,
                (roll_live.st.u["hp"] - 0.012).clamp_min(0.1),
                roll_live.st.u["hp"],
            )
        if roll_live.sec % 5 == 0:
            roll_live.step_second(_noop_sim)
        else:
            roll_live.sec += 1
    assert roll_live.sec > 900
    assert not bool(roll_live.st.done.any())
    assert not bool(roll_live.stalled.any())
    assert float(roll_live.last_dmg_sec.min()) >= 900.0

    # 2b) Cumulative sub-threshold attrition: 3 x 0.004 = 0.012 >= 0.010 resets the anti-AFK clock.
    roll_cum = _make_roll([1], stall_s=150, stall_min_dmg=0.005)
    for t_chk in (60, 120, 180):
        roll_cum.st.u["hp"] = torch.where(
            roll_cum.own_mask,
            (roll_cum.st.u["hp"] - 0.004).clamp_min(0.1),
            roll_cum.st.u["hp"],
        )
        roll_cum.sec = t_chk
        roll_cum.st.t.fill_(float(t_chk))
        roll_cum.step_second(_noop_sim)
    assert not bool(roll_cum.stalled.any())
    assert float(roll_cum.last_dmg_sec[0]) == 180.0

    # 3) gather() preserves anti-AFK state and parameters; CampaignTracker.gather/scatter preserve term_sec.
    clone = roll.gather([1, 0])
    assert clone.stall_s == 150 and clone.stall_min_dmg == 0.005
    assert torch.equal(clone.hp0, roll.hp0[[1, 0]])
    assert torch.equal(clone.last_hp, roll.last_hp[[1, 0]])
    assert torch.equal(clone.last_dmg_sec, roll.last_dmg_sec[[1, 0]])
    assert torch.equal(clone.stalled, roll.stalled[[1, 0]])
    assert torch.equal(clone.term_sec, roll.term_sec[[1, 0]])
    clone.hp0[0] = 99.0
    assert float(roll.hp0[1]) != 99.0
    trk_sub = trk.gather([1])
    assert trk_sub.term_sec.tolist() == [180]
    trk_full = trk.gather([0, 1])
    trk_full.term_sec.fill_(-1)
    trk_sub.term_sec.fill_(321)
    HS.scatter_live(trk_full, trk_sub, torch.tensor([1], dtype=torch.long))
    assert trk_full.term_sec.tolist() == [-1, 321]

    # 4) Backward compatibility: --stall-s 0 disables stall termination (legacy default).
    kw_off = shared.stall_kwargs(SimpleNamespace(stall_s=0, stall_min_dmg=0.005))
    assert kw_off == dict(disable_stall_termination=True, stall_s=105, stall_min_dmg=0.0)
    kw_on = shared.stall_kwargs(SimpleNamespace(stall_s=150, stall_min_dmg=0.005))
    assert kw_on == dict(disable_stall_termination=False, stall_s=150, stall_min_dmg=0.005)
    roll_off = _make_roll([1, 2], **kw_off)
    roll_off.sec = 180
    roll_off.st.t.fill_(180.0)
    roll_off.step_second(_noop_sim)
    assert not bool(roll_off.stalled.any())
    # Default campaign_tracker(roll) keeps disable_stall_termination=True for legacy callers.
    assert shared.campaign_tracker(roll_off) is not None and roll_off.disable_stall_termination
    # Legacy default stall_min_dmg=0.0 keeps exact 0.004 threshold (0.008 resets clock).
    roll_leg = _make_roll([1], stall_s=105, stall_min_dmg=0.0)
    roll_leg.st.u["hp"] = torch.where(roll_leg.own_mask, torch.full_like(roll_leg.st.u["hp"], 0.992), roll_leg.st.u["hp"])
    roll_leg.sec = 180
    roll_leg.st.t.fill_(180.0)
    roll_leg.step_second(_noop_sim)
    assert not bool(roll_leg.stalled.any()) and float(roll_leg.last_dmg_sec[0]) == 180.0
    # Rollout with stall enabled and poll_every=5 still polls every tac_every (5s), not 1s.
    assert roll.poll_every == 5 and roll.tac_every == 5
    # Verify rollout_outcome_kind agrees with defender win flag on stall.
    oc_check = RV.rollout_outcome_kind(roll, timeout_on_horizon=False, own_side=1)
    assert oc_check.tolist() == [int(CR.OutcomeKind.STALL_ATT), int(CR.OutcomeKind.STALL_DEF)]
    # Verify eval_ood_128_s3.py scores defender stall as STALL_DEF (U=0.0), not ROUT_WIN.
    import importlib.util
    ev_path = Path(__file__).resolve().parents[1] / "tmp" / "stage3_eval_fixed" / "eval_ood_128_s3.py"
    if ev_path.is_file():
        spec_ev = importlib.util.spec_from_file_location("eval_ood_128_s3_check", ev_path)
        mod_ev = importlib.util.module_from_spec(spec_ev)
        spec_ev.loader.exec_module(mod_ev)
        r0 = mod_ev.starting_gold_ratio(roll.st_root)
        ev_u = mod_ev.snapshot_campaign_u(roll, r0)
        assert torch.allclose(ev_u, torch.tensor([-1.5, 0.0]))
