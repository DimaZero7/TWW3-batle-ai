"""Exact systems contracts. No checkpoints, CUDA or external manifests required."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from net.common import hybrid_snapshot as HS
from net.common import remaining_value as RV
from net.common.intent import IntentState
from net.common.rel_backbone_v2 import RelEntityBackboneV2
from net.operative import hybrid_runner as HR, inputs
from net.operative.nav import NavMap
from net.operative.net_v2 import OperativeNet2
from net.strategist import realizer as R
from net.tactic.net_v4 import TacticNet4
from net.unit import zmap
from net.unit.ckpt import cards
from sim import abilities, battle, detour, orders, scenario, terrain, vortex
from sim.params import load

SPEAR = "wh_main_emp_inf_spearmen_0"
GUN = "wh_main_emp_inf_handgunners"
MAP = Path(__file__).resolve().parents[1] / "sim/maps/ksl_plains_01/heights.npz"


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(48)
            yield
    finally:
        torch.set_num_threads(threads)


def state(p, count=2):
    def line(z, b):
        return dict(units=[dict(key=SPEAR, x=x, z=z, b=b, general=i == 0)
                           for i, x in enumerate((-25., 25.))])
    return scenario.build([dict(sides={1: line(-80., 0.), 2: line(80., 180.)})] * count, p, per_side=3)


def rollout(**kwargs):
    p = load()
    st = state(p, 4)
    st.attacker[1:3] = 2
    plan = (IntentState(0, (0, 1), (0., -60., 0., 160., 80.), "PRESSURE", -1, 45., "RUN"),)
    spec = dict(st=st, card=cards(st, "cpu").float(), destroy=st.attacker == 1,
                enemy_scripts=["nearest"] * st.B, nav_list=[None] * st.B, plans=[plan] * st.B)
    return HS.HybridRollout(spec, OperativeNet2().eval(), TacticNet4().eval(), p, "cpu",
                            stage3_intent=True, rel_backbone=RelEntityBackboneV2().eval(), rel_mix=1., **kwargs)


def assert_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_empty_mechanics_and_schema(monkeypatch):
    p = load()
    fast = state(p)
    terrain.set_map(fast, terrain.load_npz(MAP))
    fast.u["resist_physical"].fill_(.95)
    fast.done[1] = True
    keys = tuple(fast.u)
    assert set(detour.ESC_STATE).issubset(keys)
    ref = fast.clone()
    ref.has_abilities = ref.has_active_vortices = True
    order = orders.hold(fast.B, fast.N)
    for _ in range(3):
        battle.step(ref, order, p)

    def unexpected(*args, **kwargs):
        pytest.fail("Empty mechanic dispatched")

    monkeypatch.setattr(abilities, "apply", unexpected)
    monkeypatch.setattr(vortex, "strike", unexpected)
    for _ in range(3):
        battle.step(fast, order, p)
        assert tuple(fast.u) == keys
    for name in keys:
        assert_bits(fast.u[name], ref.u[name])
    for name in ("t", "done", "winner", "lord_dead_s"):
        assert_bits(getattr(fast, name), getattr(ref, name))
    fork = HS.BR._slice_state(fast, [1, 0, 0])
    assert tuple(fork.u) == keys and not fork.has_abilities and not fork.has_active_vortices


def test_inflight_records_prevent_skip():
    p = load()
    st = state(p)
    st.u["snap_s"][0, 0] = 1.
    st.u["vx_q2"][1, 0] = 1.
    battle.prepare(st, p)
    assert st.has_abilities and st.has_active_vortices


@pytest.mark.parametrize("field", ["ab0_on", "snap_s", "vx_q2", "vk_p"])
def test_mutated_mechanics_gather_clone(field):
    p = load()
    st = state(p)
    order = orders.hold(st.B, st.N)
    battle.step(st, order, p)
    assert not st.has_abilities and not st.has_active_vortices
    if field == "ab0_on":
        st.u["ab0"][0, 0] = next(i for i, key in enumerate(abilities.keys(p))
                                 if not (p.abilities[key]["passive"] or p.abilities[key].get("auto")))
    st.u[field][0, 0] = 0.75
    # Even a raw tensor edit before invalidation must survive a fork.
    fork = HS.BR._slice_state(st, [0, 1])
    st.invalidate_mechanic_flags()
    gathered = HS.BR._slice_state(st, [0, 1])
    ref = st.clone()
    for current in (st, fork, gathered, ref):
        battle.step(current, order, p)
        assert current.u[field][0, 0] != 0.75
    for name in ref.u:
        assert_bits(fork.u[name], ref.u[name])
        assert_bits(gathered.u[name], ref.u[name])
        assert_bits(st.u[name], ref.u[name])


def test_los_and_registry():
    mid = terrain.load_npz(MAP)
    terrain._device(torch.device("cpu"))
    maps, devices = tuple(terrain._MAPS), dict(terrain._DEV)

    def unchanged():
        assert len(terrain._MAPS) == len(maps)
        assert all(a is b for a, b in zip(terrain._MAPS, maps))
        assert terrain._DEV.keys() == devices.keys()
        assert all(terrain._DEV[k] is v for k, v in devices.items())

    assert terrain.load_npz(MAP.resolve()) == mid
    units = [R.DeployUnit(0, GUN, (0., 0.), 24.), R.DeployUnit(1, SPEAR, (0., 14.), 36.)]
    plan = R.ParametricPlan(tuple(R.GroupSpec(u.uid, u.start, 0., 50., 20., "PRESSURE", (u.uid,))
                                  for u in units), (0., 100.), SPEAR)
    grid = np.zeros((301, 301), np.float32)
    grid[185:196, 141:160] = 15.
    for heights in (grid, grid.copy(), grid * 2):
        nav = NavMap(heights=(heights, -150., -150., 1.))
        probe = R._los_map_id(*nav.heights)
        assert np.array_equal(probe.grid.numpy(), heights)
        unchanged()
        dep = R.realize_plan(plan, units, dict(x=0., z=0., b=0., front=400., depth=300.), nav)
        assert dep.los_repaired == (0,)
        unchanged()


def test_honest_timer_and_legacy():
    legacy = rollout()
    honest = legacy.gather(range(4))
    old = RV.CampaignTracker(legacy)
    legacy.st.done[0] = True
    new = HS.CampaignTracker(honest, disable_stall_termination=True)
    for r, tracker in ((legacy, old), (honest, new)):
        r.sec = 180
        r.st.t.fill_(180.)
        r.step_second(battle.step)
        tracker.update(r)
    assert legacy.stalled.tolist() == [False, True, True, True] and old.frozen.all()
    assert legacy.finalize_outcome(timeout_on_horizon=False)["timeout"][0]
    assert not honest.stalled.any() and not new.frozen.any()
    assert honest.gather([1]).disable_stall_termination
    honest.st.t.fill_(honest.P.limit_s - 1.)
    honest.step_second(battle.step)
    new.update(honest)
    assert honest.st.done.all() and new.frozen.all()
    assert new.outcome.tolist() == [int(RV.CR.OutcomeKind.TIMEOUT_ATT if a == 1 else RV.CR.OutcomeKind.TIMEOUT_DEF)
                                    for a in honest.st.attacker.tolist()]


@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("timeout", [False, True])
def test_independent_horizon(disable, timeout):
    r = rollout(disable_stall_termination=disable)
    tracker = HS.CampaignTracker(r)
    r.st.done[0] = True
    tracker.update(r, timeout_on_horizon=timeout)
    expected = [True, timeout, timeout, timeout]
    assert tracker.frozen.tolist() == expected
    assert r.finalize_outcome(timeout_on_horizon=timeout)["timeout"].tolist() == expected


def test_compact_noise_preserves_rng(monkeypatch):
    r = rollout()
    monkeypatch.setitem(r.P.sim["noise"], "blows", True)
    tracker = HS.CampaignTracker(r)
    r.st.done[::2] = True
    tracker.update(r)
    assert tracker.frozen.tolist() == [True, False, True, False]
    ref = r.st.clone()
    rng = torch.get_rng_state()
    kept, same, indices = HS.compact_live(r, tracker)
    assert kept is r and same is tracker and indices.tolist() == list(range(r.B))
    order = orders.hold(r.B, r.N)
    battle.step(kept.st, order, r.P)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    battle.step(ref, order, r.P)
    assert_bits(after, torch.get_rng_state())
    for name in ref.u:
        assert_bits(kept.st.u[name], ref.u[name])


def test_compact_custom_player():
    class Custom(HS.PN.NetPlayer):
        pass

    r = rollout(player_factory=lambda net: Custom(net, greedy=True))
    tracker = HS.CampaignTracker(r)
    tracker.frozen[::2] = True
    short, _, _ = HS.compact_live(r, tracker)
    assert short.B == 2 and isinstance(short.engine.player, Custom)
    assert short.engine.player is short.engine.tac.player
    assert short.engine.player is not r.engine.player


def test_compact_utility_and_order():
    full = rollout()
    gold = HS.CampaignTracker(full, disable_stall_termination=True)
    full.step_second(battle.step)
    full.st.done[::2] = True
    full.st.t[1::2] = full.P.limit_s - 1.
    gold.update(full)
    result = gold.gather(range(full.B))
    short, partial, indices = HS.compact_live(full, result)
    assert indices.tolist() == [1, 3] and short.B == 2
    for r, t in ((full, gold), (short, partial)):
        r.step_second(battle.step)
        t.update(r)
    HS.scatter_live(result, partial, indices)
    assert result.frozen.all()
    for key in ("outcome", "u_term", "frozen"):
        assert_bits(getattr(gold, key), getattr(result, key))
    for k in full.st.u:
        assert_bits(full.st.u[k][indices], short.st.u[k])
    assert not HS.compact_live(full, gold)[2].numel()


def test_restore_melee_priority_and_rotation():
    mask = torch.tensor([[False, True, False, True], [False] * 4, [True] * 4])
    assert HR.cyclic_g_order(3, 4, mask).tolist() == [[3, 1, 0, 2], [3, 0, 1, 2], [3, 0, 1, 2]]
    B, N, G = 5, 7, 4

    def draw(lo, hi):
        return torch.randint(lo, hi, (B * G, N))

    t = SimpleNamespace(bi=torch.arange(B).repeat_interleave(G), active=torch.rand(B * G) > .3,
                        skill=draw(0, 3), tgt=draw(-1, N), side=draw(-1, 3), approach=draw(0, 4))
    want, target, side, ap = draw(0, 2).bool(), draw(-1, N), draw(-1, 3), draw(0, 4)
    count, held = {}, set()
    ok, sd, aa = torch.zeros_like(want), side.clone(), ap.clone()
    for current in (True, False):
        sel = t.active[:, None] & (t.skill == HR.SC.ATTACK) if current else want
        for r, n in sel.nonzero().tolist():
            j = int((t.tgt if current else target)[r, n])
            key = int(t.bi[r]), j
            if j < 0 or (not current and count.get(key, 0) >= 3):
                continue
            count[key] = count.get(key, 0) + 1
            s, a = (t.side, t.approach) if current else (sd, aa)
            flank = int(a[r, n] if a[r, n] > 0 else s[r, n])
            if not current:
                ok[r, n] = True
                if (key, flank) in held:
                    for col in (sd, aa):
                        if 1 <= col[r, n] <= 2:
                            col[r, n] = 0
            if flank in (1, 2):
                held.add((key, flank))
    for actual, expected in zip(HR._restore_melee(t, want, target, side, ap, B, N, 3), (ok, sd, aa)):
        assert_bits(actual, expected)


def test_zmap_packed_shapes(monkeypatch):
    monkeypatch.setattr(zmap, "_COMPILED", [zmap._share_block])
    monkeypatch.setattr(zmap, "_FINISHED", [zmap._finish])
    for b, k, c in ((1, 1, 7), (3, 4, 16), (2, 1, 30)):
        v = torch.rand(b, k, 5)
        edge = torch.arange(c + 1).float().expand(b, 1, -1) - c / 2
        args = (*v.unbind(2), edge, -edge, torch.ones(b, 1))
        assert_bits(zmap._bucket_share(*args), zmap._share(*args))
        m = torch.rand(b, 9, c, c)[:, 1:8]
        assert_bits(zmap._finish_blocks(m), zmap._finish(m))


@torch.no_grad()
@pytest.mark.parametrize("v2", [False, True])
def test_fused_map_dispatch(monkeypatch, v2):
    class Selected(Exception):
        pass

    def stop(*args):
        raise Selected

    monkeypatch.setattr(inputs, "_map_units", stop if v2 else lambda *args: pytest.fail("O1 fused"))
    monkeypatch.setattr(inputs.W, "densities", lambda *args: None)
    monkeypatch.setattr(inputs.W, "covers", stop if not v2 else lambda *args: pytest.fail("V2 unfused"))
    zero = torch.zeros(1)
    axes = SimpleNamespace(cx=zero, cz=zero, heading=zero)
    with pytest.raises(Selected):
        inputs.build_map(torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool),
                         torch.zeros(1, 1, dtype=torch.long), axes, None, None, v2_only=v2)


@pytest.mark.parametrize("compiled", [False, True])
def test_empty_detour_aliases(compiled):
    p = load()
    u = state(p).u
    detour.add_state(u)
    detour.add_escape_state(u)
    cfg = detour.cfg_of(p)
    need = torch.zeros_like(u["r"])
    before = dict(u)
    detour.plan(u, need, u["x"], u["z"], u["x"], cfg, compiled=compiled)
    detour._escape_on(u, detour.escape_of(cfg), p, u["x"], u["z"], need, p.dt, compiled=compiled)
    for k in detour.STATE:
        assert (u[k] is not before[k]) == compiled
        assert_bits(u[k], before[k])
    # Wave E1: _escape_on is unconditionally pure-tensor out-of-place (zero host sync).
    for k in ("es_x", "es_z"):
        assert u[k] is not before[k]
        assert_bits(u[k], before[k])


def test_detour_ray_padding_and_layout():
    grid = torch.rand(17 * 23)
    for n in (1, 17, 128):
        rays = torch.rand(n, 5).T * 20 - 5
        origin = torch.tensor([-2., -4., 1.])
        samples = detour._samples(31, grid.device, grid.dtype)
        expected = detour._margin(grid, *origin.tolist(), 17, 23, *rays.unbind(), samples)
        padded = torch.nn.functional.pad(rays.contiguous(), (0, 128 - n))
        actual = detour._ray_block(grid, origin, 17, 23, padded, samples)
        assert_bits(actual[:n], expected)


def test_abilities_bits_compilable_exact():
    # Must not be wrapped by torch.compiler.disable anymore.
    assert not getattr(abilities.bits, "_torchdynamo_disable", False)
    assert getattr(abilities.bits, "__name__", "") == "bits"
    for n in (0, 1, 7, 8, 9, 13, 31, 32, 61, 62):
        if n == 0:
            flags = torch.zeros((3, 4, 0), dtype=torch.bool)
            out = abilities.bits(flags)
            assert out.dtype == torch.int64 and out.shape == (3, 4) and (out == 0).all()
            continue
        cases = [
            torch.zeros((2, 3, n), dtype=torch.bool),
            torch.ones((2, 3, n), dtype=torch.bool),
            torch.rand((4, 5, n)) > 0.5,
        ]
        # Single-bit sweep including highest bit positions.
        eye = torch.eye(n, dtype=torch.bool)
        cases.append(eye)
        for flags in cases:
            expected = (flags.long() << torch.arange(n, device=flags.device)).sum(-1)
            actual = abilities.bits(flags)
            assert_bits(actual, expected)


def test_terrain_to_map_cached_trig_exact():
    B, N = 5, 4
    angles = torch.tensor([0.0, 17.5, 90.0, -133.25, 312.7], dtype=torch.float32)
    tpx = torch.tensor([0.0, 15.25, -42.5, 101.0, -7.75], dtype=torch.float32)
    tpz = torch.tensor([0.0, -23.0, 88.125, -5.5, 33.0], dtype=torch.float32)
    u_uncached = {
        "tpx": tpx[:, None].expand(B, N).contiguous(),
        "tpz": tpz[:, None].expand(B, N).contiguous(),
        "tpr": angles[:, None].expand(B, N).contiguous(),
    }
    a = angles * (np.pi / 180.0)
    u_cached = dict(
        u_uncached,
        _tcos=torch.cos(a)[:, None].expand(B, N).contiguous(),
        _tsin=torch.sin(a)[:, None].expand(B, N).contiguous(),
    )
    for shape in ((B, N), (B, N, 12)):
        x = torch.randn(shape) * 150.0
        z = torch.randn(shape) * 150.0
        rx0, rz0 = terrain.to_map(u_uncached, x, z)
        rx1, rz1 = terrain.to_map(u_cached, x, z)
        assert_bits(rx1, rx0)
        assert_bits(rz1, rz0)


def _make_wooded_map(with_trees=True):
    grid = np.zeros((101, 101), np.float32)
    ys, xs = np.mgrid[0:101, 0:101]
    grid[:] = 0.02 * (xs - 50.0) + 0.015 * (ys - 50.0)
    mid = terrain.register(grid, -100.0, -100.0, 2.0)
    gcodes = np.zeros((101, 101), np.uint8)
    gcodes[35:65, 35:65] = 1
    names = ["grass", "forest"]
    if with_trees:
        tx = np.linspace(-20.0, 20.0, 25, dtype=np.float32)
        tz = np.linspace(-15.0, 15.0, 25, dtype=np.float32)
        gx, gz = np.meshgrid(tx, tz)
        trunks = {
            "x": gx.reshape(-1),
            "z": gz.reshape(-1),
            "y": np.zeros(gx.size, np.float32),
            "r": np.full(gx.size, 0.7, np.float32),
            "h": np.full(gx.size, 12.0, np.float32),
        }
    else:
        trunks = None
    from sim import ground
    ground.register_layers(mid, ground=gcodes, names=names, trunks=trunks)
    return mid


def test_ground_fused_trunk_keep_exact():
    from sim import geometry, ground
    p = load()
    mid = _make_wooded_map(with_trees=True)
    ARCH = "wh_main_emp_inf_crossbowmen"
    def line(z, b):
        return dict(units=[dict(key=ARCH, x=x, z=z, b=b, general=i == 0)
                           for i, x in enumerate((-10., 10.))])
    st = scenario.build([dict(sides={1: line(-45., 0.), 2: line(45., 180.)})] * 2, p, per_side=2)
    terrain.set_map(st, mid, place=(torch.tensor([0.0, 5.0]), torch.tensor([0.0, -3.0]), torch.tensor([0.0, 27.0])))
    pw = geometry.pairwise(st.u, p.sim["formation"]["spacing_m"],
                           rect=bool(p.sim["contact"].get("rect_gap")),
                           melee_depth=geometry.melee_depth(p.sim))
    target = torch.tensor([[2, 3, 0, 1], [3, -1, 1, 0]], dtype=torch.long)
    lob_none = None
    lob_mix = torch.tensor([[False, True, False, False], [True, False, True, False]], dtype=torch.bool)

    def ref_trunk_keep(u, pw_, tg, lb, pr, rays=(-0.5, 0.0, 0.5)):
        sums, has = ground._trunk_rays(u, pw_, tg, lb, pr, rays)
        keep = sum(torch.exp(-x) for x in sums) / len(rays)
        q = ground.trunk_lob(u, pw_, tg, lb, pr, rays)
        if q is not None:
            up = torch.ones_like(lb) if lb is not None else torch.ones_like(tg, dtype=torch.bool)
            s_lob, _ = ground._trunk_rays(u, pw_, tg, up, pr, rays)
            keep_lob = sum(torch.exp(-x) for x in s_lob) / len(rays)
            keep = q * keep_lob + (1 - q) * keep
        return torch.where(has[:, None] & (tg >= 0), keep, torch.ones_like(keep))

    for lb in (lob_none, lob_mix):
        assert_bits(ground.trunk_keep(st.u, pw, target, lb, p), ref_trunk_keep(st.u, pw, target, lb, p))
    # Also verify fused s0/s1/s2 in trunk_speed matches individual _at calls.
    nf, nd = (int(v) for v in p.sim["terrain"]["ground"]["points"])
    px, pz = ground.points(st.u, pw["front"], pw["depth"], nf, nd)
    s0, s1, s2 = ground._at_many(st.u, ("s0", "s1", "s2"), px, pz)
    assert_bits(s0, ground._at(st.u, "s0", px, pz))
    assert_bits(s1, ground._at(st.u, "s1", px, pz))
    assert_bits(s2, ground._at(st.u, "s2", px, pz))


def _attack_orders(B, N, target):
    ord_ = orders.hold(B, N)
    ord_.kind = torch.where(target >= 0, torch.full_like(target, orders.ATTACK), torch.full_like(target, orders.HOLD))
    ord_.target = target
    ord_.run = target >= 0
    return ord_


def test_waveA_battle_gating_parity(monkeypatch):
    from sim import artillery, ground, magic, missile
    p = load()
    mid_flat = _make_wooded_map(with_trees=False)
    mid_tree = _make_wooded_map(with_trees=True)
    ARCH = "wh_main_emp_inf_crossbowmen"

    def line(z, b, key=SPEAR):
        return dict(units=[dict(key=key, x=x, z=z, b=b, general=i == 0)
                           for i, x in enumerate((-20., 20.))])

    # 1) Treeless map, pure melee + arcing shooters: artillery, magic, trees, direct all False.
    fast = scenario.build([dict(sides={1: line(-60., 0., ARCH), 2: line(60., 180., SPEAR)})] * 2, p, per_side=3)
    terrain.set_map(fast, mid_flat, place=(torch.tensor([0.0, 4.0]), torch.tensor([0.0, -6.0]), torch.tensor([0.0, 31.5])))
    ref = fast.clone()
    # Force all new flags True on ref so the full un-gated paths execute.
    for flag in battle._MECH_FLAGS:
        setattr(ref, flag, True)
    order = _attack_orders(fast.B, fast.N, torch.tensor([[3, 4, -1, 0, 1, -1]] * 2, dtype=torch.long))
    battle.prepare(fast, p)
    assert not fast.has_artillery and not fast.has_magic and not fast.has_trees and not fast.has_direct

    for _ in range(5):
        battle.step(ref, order, p)

    def boom(*args, **kwargs):
        pytest.fail("Gated empty mechanic dispatched")

    monkeypatch.setattr(artillery, "land", boom)
    monkeypatch.setattr(artillery, "launch", boom)
    monkeypatch.setattr(artillery, "aim_holed", boom)
    monkeypatch.setattr(magic, "steer", boom)
    monkeypatch.setattr(magic, "bombard", boom)
    monkeypatch.setattr(ground, "trunk_keep", boom)
    monkeypatch.setattr(ground, "trunk_lob", boom)
    monkeypatch.setattr(ground, "trunk_speed", boom)
    monkeypatch.setattr(missile, "_lines", boom)

    for _ in range(5):
        battle.step(fast, order, p)

    for name in ref.u:
        assert_bits(fast.u[name], ref.u[name])
    for name in ("t", "done", "winner", "lord_dead_s"):
        assert_bits(getattr(fast, name), getattr(ref, name))

    # 2) Wooded map with direct shooters: has_trees=True, has_direct=True; multi-step bit-exact parity.
    monkeypatch.undo()
    wood = scenario.build([dict(sides={1: line(-40., 0., GUN), 2: line(40., 180., ARCH)})] * 2, p, per_side=3)
    terrain.set_map(wood, mid_tree, place=(torch.tensor([0.0, -3.0]), torch.tensor([0.0, 2.0]), torch.tensor([0.0, -18.0])))
    wood_ref = wood.clone()
    for flag in battle._MECH_FLAGS:
        setattr(wood_ref, flag, True)
    battle.prepare(wood, p)
    assert wood.has_trees and wood.has_direct and not wood.has_artillery and not wood.has_magic
    ord_w = _attack_orders(wood.B, wood.N, torch.tensor([[3, 4, -1, 0, 1, -1]] * 2, dtype=torch.long))
    # Verify ground.shares is deduplicated inside battle.step (1 call before stealth.update).
    from sim import stealth
    orig_shares = ground.shares
    shares_calls = [0]
    def counted_shares(*args, **kwargs):
        shares_calls[0] += 1
        return orig_shares(*args, **kwargs)
    orig_stealth = stealth.update
    battle_shares_before_stealth = []
    def spy_stealth(*args, **kwargs):
        battle_shares_before_stealth.append(shares_calls[0])
        return orig_stealth(*args, **kwargs)
    monkeypatch.setattr(ground, "shares", counted_shares)
    monkeypatch.setattr(stealth, "update", spy_stealth)
    for _ in range(6):
        shares_calls[0] = 0
        battle.step(wood, ord_w, p)
        assert battle_shares_before_stealth[-1] == 1
        battle.step(wood_ref, ord_w, p)
    for name in wood_ref.u:
        assert_bits(wood.u[name], wood_ref.u[name])

    # 3) Switching map invalidates has_trees and bumps _meta_version; register_layers refreshes prepared State;
    #    mutating artillery/magic + invalidate_mechanic_flags refreshes flags and bumps _meta_version.
    monkeypatch.undo()
    mv0 = getattr(wood, "_meta_version", 0)
    terrain.set_map(wood, mid_flat)
    assert getattr(wood, "_meta_version", 0) == mv0 + 1
    battle.prepare(wood, p)
    assert not wood.has_trees
    mv1 = getattr(wood, "_meta_version", 0)
    tx = np.linspace(-20.0, 20.0, 10, dtype=np.float32)
    tz = np.linspace(-15.0, 15.0, 10, dtype=np.float32)
    gx, gz = np.meshgrid(tx, tz)
    trunks = {
        "x": gx.reshape(-1),
        "z": gz.reshape(-1),
        "y": np.zeros(gx.size, np.float32),
        "r": np.full(gx.size, 0.7, np.float32),
        "h": np.full(gx.size, 12.0, np.float32),
    }
    ground.register_layers(mid_flat, trunks=trunks)
    battle.prepare(wood, p)
    assert wood.has_trees and getattr(wood, "_meta_version", 0) == mv1 + 1
    mv2 = getattr(wood, "_meta_version", 0)
    wood.u["sh_s"][0, 0] = 1.0
    wood.u["bm0_s"][0, 0] = 0.5
    wood.invalidate_mechanic_flags()
    assert getattr(wood, "_meta_version", 0) == mv2 + 1
    battle.prepare(wood, p)
    assert wood.has_artillery and wood.has_magic
    fork = HS.BR._slice_state(wood, [0, 1])
    assert fork.has_artillery and fork.has_magic and fork.has_trees and fork.has_direct


def test_waveA_contact_fx_residual_dot_parity():
    from sim import direct
    p = load()
    rows = direct.contact_rows(p)
    assert rows, "expected at least one direct contact effect (Poisoned Wind)"
    slot_j, _ = rows[0]

    def line(z, b):
        return dict(units=[dict(key=SPEAR, x=0.0, z=z, b=b, general=True)])

    fast = scenario.build([dict(sides={1: line(-80., 0.), 2: line(80., 180.)})] * 2, p, per_side=2)
    # Poisoned Wind: duration_s=12.0, every_s=4.0; start at full duration and run 5.0 s (10 steps) to cross tick at 4.0 s.
    fast.u[f"cfx{slot_j}_s"][0, 0] = 12.0
    fast.u[f"cdd{slot_j}_by"][0, 0] = 2
    hp0 = float(fast.u["hp"][0, 0])
    ref = fast.clone()
    for flag in battle._MECH_FLAGS:
        setattr(ref, flag, True)
    battle.prepare(fast, p)
    assert not fast.has_artillery and fast.has_contact_fx
    order = orders.hold(fast.B, fast.N)
    for _ in range(10):
        battle.step(fast, order, p)
        battle.step(ref, order, p)
    assert float(fast.u["cdd_sum"][0, 0]) > 0.0
    assert hp0 - float(fast.u["hp"][0, 0]) > 0.0
    for name in ref.u:
        assert_bits(fast.u[name], ref.u[name])


def _make_obstacle_map(blocked=None, slope=0.05):
    grid = np.zeros((101, 101), np.float32)
    ys, xs = np.mgrid[0:101, 0:101]
    grid[:] = slope * (xs - 50.0) + (slope * 0.6) * (ys - 50.0)
    mid = terrain.register(grid, -100.0, -100.0, 2.0)
    from sim import ground
    if blocked is not None:
        ground.register_layers(mid, blocked=blocked)
    return mid


def test_waveB_has_passable_gating_parity(monkeypatch):
    from sim import ground
    p = load()
    mid_none = _make_obstacle_map(blocked=None)
    mid_zero = _make_obstacle_map(blocked=np.zeros((101, 101), np.int8))
    wall = np.zeros((101, 101), np.int8)
    wall[45:55, 35:65] = 1
    mid_wall = _make_obstacle_map(blocked=wall)

    def line(z, b):
        return dict(units=[dict(key=SPEAR, x=x, z=z, b=b, general=i == 0)
                           for i, x in enumerate((-15., 15.))])

    for mid in (mid_none, mid_zero):
        fast = scenario.build([dict(sides={1: line(-40., 0.), 2: line(40., 180.)})] * 2, p, per_side=2)
        terrain.set_map(fast, mid)
        ref = fast.clone()
        battle.prepare(fast, p)
        assert not fast.has_passable
        for flag in battle._MECH_FLAGS:
            setattr(ref, flag, True)
        ref._trees_ver = ground._LAYERS_VERSION
        ref._passable_ver = ground._LAYERS_VERSION
        ord_ = orders.hold(fast.B, fast.N)
        ord_.kind[:, 0] = orders.MOVE
        ord_.x[:, 0] = 0.0
        ord_.z[:, 0] = 30.0
        ord_.run[:, 0] = True
        for _ in range(4):
            battle.step(ref, ord_, p)

        def fail_steer(*args, **kwargs):
            pytest.fail("detour.steer dispatched on obstacle-free map")

        monkeypatch.setattr(detour, "steer", fail_steer)
        for _ in range(4):
            battle.step(fast, ord_, p)
        monkeypatch.undo()
        for name in ref.u:
            assert_bits(fast.u[name], ref.u[name])

    # Version tracking: set_map and register_layers refresh has_passable and bump _meta_version.
    st = scenario.build([dict(sides={1: line(-40., 0.), 2: line(40., 180.)})] * 2, p, per_side=2)
    terrain.set_map(st, mid_none)
    battle.prepare(st, p)
    assert not st.has_passable
    mv0 = getattr(st, "_meta_version", 0)
    terrain.set_map(st, mid_wall)
    assert getattr(st, "_meta_version", 0) == mv0 + 1
    battle.prepare(st, p)
    assert st.has_passable
    # Updating layer on mid_none from zero -> wall refreshes prepared State and bumps _meta_version.
    st2 = scenario.build([dict(sides={1: line(-40., 0.), 2: line(40., 180.)})] * 2, p, per_side=2)
    terrain.set_map(st2, mid_zero)
    battle.prepare(st2, p)
    assert not st2.has_passable
    mv1 = getattr(st2, "_meta_version", 0)
    ground.register_layers(mid_zero, blocked=wall)
    battle.prepare(st2, p)
    assert st2.has_passable and getattr(st2, "_meta_version", 0) == mv1 + 1


def test_waveB_detour_obstacle_multistep_parity(monkeypatch):
    p = load()
    wall = np.zeros((101, 101), np.int8)
    # Thick wall across x in [-40, 40], z in [-6, 6] forcing detour around it.
    wall[47:54, 30:71] = 1
    mid_wall = _make_obstacle_map(blocked=wall, slope=0.0)

    def line(z, b):
        return dict(units=[dict(key=SPEAR, x=0.0, z=z, b=b, general=True)])

    fast = scenario.build([dict(sides={1: line(-40., 0.), 2: line(70., 180.)})] * 2, p, per_side=2)
    terrain.set_map(fast, mid_wall)
    ref = fast.clone()
    battle.prepare(fast, p)
    assert fast.has_passable

    ord_ = orders.hold(fast.B, fast.N)
    ord_.kind[:, 0] = orders.MOVE
    ord_.x[:, 0] = 0.0
    ord_.z[:, 0] = 40.0
    ord_.run[:, 0] = True

    orig_steer = detour.steer
    orig_plan = detour.plan
    orig_esc = detour._escape_on
    orig_due = detour.due_flags
    eager_calls = []
    seen_due = []

    def track_plan(*args, **kwargs):
        eager_calls.append("plan")
        return orig_plan(*args, **kwargs)

    def track_esc(*args, **kwargs):
        eager_calls.append("escape")
        return orig_esc(*args, **kwargs)

    def track_due(*args, **kwargs):
        res = orig_due(*args, **kwargs)
        seen_due.append(res)
        return res

    def ref_steer(u, params, gx, gz, follow, front, dt, clock=None, bounds=None, **kwargs):
        return orig_steer(u, params, gx, gz, follow, front, dt, clock, bounds, plan_due=None, escape_due=None)

    saw_substep_unbroken = False
    saw_escape_due = False
    for step_i in range(10):
        # At step 4 (t = 2.0), place a refusal marker from t = 1.5 so step 4 exercises escape_due=True.
        if step_i == 4:
            fast.u["es_rt"][0, 0] = float(fast.t[0]) - p.dt
            ref.u["es_rt"][0, 0] = float(ref.t[0]) - p.dt

        # Run fast step with eager-call tracking.
        eager_calls.clear()
        seen_due.clear()
        monkeypatch.setattr(detour, "plan", track_plan)
        monkeypatch.setattr(detour, "_escape_on", track_esc)
        monkeypatch.setattr(detour, "due_flags", track_due)
        monkeypatch.setattr(detour, "steer", orig_steer)
        battle.step(fast, ord_, p)
        assert len(seen_due) == 1
        assert not hasattr(fast, "_detour_plan_due") and not hasattr(fast, "_detour_escape_due")
        p_due, e_due = seen_due[0]
        if step_i % 2 == 1:
            assert p_due is False
            if not e_due:
                assert eager_calls == [], f"Unexpected eager calls on 0.5s substep {step_i}: {eager_calls}"
                saw_substep_unbroken = True
        if step_i == 4:
            assert e_due is True
            assert "escape" in eager_calls
            saw_escape_due = True

        # Run ref step forcing legacy plan_due=None, escape_due=None.
        monkeypatch.setattr(detour, "plan", orig_plan)
        monkeypatch.setattr(detour, "_escape_on", orig_esc)
        monkeypatch.setattr(detour, "due_flags", orig_due)
        monkeypatch.setattr(detour, "steer", ref_steer)
        battle.step(ref, ord_, p)

        for name in ref.u:
            assert_bits(fast.u[name], ref.u[name])

    assert saw_substep_unbroken
    assert saw_escape_due
    assert (fast.u["pa_c"][:, 0] > 0).all()

    # Active escape / path state on a zero-obstacle map keeps has_passable=True and advances/clears cleanly.
    mid_zero = _make_obstacle_map(blocked=np.zeros((101, 101), np.int8), slope=0.0)
    st_esc = scenario.build([dict(sides={1: line(-40., 0.), 2: line(70., 180.)})] * 2, p, per_side=2)
    terrain.set_map(st_esc, mid_zero)
    st_esc.u["es_on"][0, 0] = True
    st_esc.u["es_x"][0, 0] = 5.0
    st_esc.u["es_z"][0, 0] = -35.0
    st_esc.u["es_t"][0, 0] = 0.0
    battle.prepare(st_esc, p)
    assert st_esc.has_passable
    battle.step(st_esc, ord_, p)
    assert float(st_esc.u["es_t"][0, 0]) > 0.0


def test_waveB_melee_factor_vectorized_exact(monkeypatch):
    from sim import geometry
    p = load()
    mid = _make_obstacle_map(blocked=None, slope=0.12)

    def line(z, b):
        return dict(units=[dict(key=SPEAR, x=x, z=z, b=b, general=i == 0)
                           for i, x in enumerate((-8., 0., 8.))])

    st = scenario.build([dict(sides={1: line(-2., 15.), 2: line(2., 190.)})] * 3, p, per_side=3)
    terrain.set_map(st, mid, place=(torch.tensor([0.0, 5.5, -7.0]),
                                    torch.tensor([0.0, -4.0, 6.25]),
                                    torch.tensor([0.0, 29.0, -43.5])))
    pw = geometry.pairwise(st.u, p.sim["formation"]["spacing_m"],
                           rect=bool(p.sim["contact"].get("rect_gap")),
                           melee_depth=geometry.melee_depth(p.sim))

    def ref_melee_factor(u, pw_, params):
        tc = params.sim["terrain"]
        k = float(params.battle.get("melee_height_damage_modifier_max_coefficient", 0.3))
        dmax = float(params.battle.get("melee_height_damage_modifier_max_difference", 1.0))
        n = int(tc.get("pairs", 5))
        gap = float(tc["pair_gap_m"])
        b = u["b"] * np.pi / 180
        sb, cb = torch.sin(b), torch.cos(b)
        front_i, depth_i = pw_["front"][:, :, None], pw_["depth"][:, :, None]
        s, c = torch.sin(pw_["rel_i"]), torch.cos(pw_["rel_i"])
        tf = s.abs() * depth_i <= c.abs() * front_i
        sgn_f = torch.where(c >= 0, 1.0, -1.0)
        sgn_s = torch.where(s >= 0, 1.0, -1.0)
        nx = torch.where(tf, sb[:, :, None] * sgn_f, cb[:, :, None] * sgn_s)
        nz = torch.where(tf, cb[:, :, None] * sgn_f, -sb[:, :, None] * sgn_s)
        lx, lz = -nz, nx
        edge = torch.where(tf, depth_i, front_i) / 2
        half = torch.where(tf, front_i, depth_i) / 2
        rx = u["x"][:, None, :] - u["x"][:, :, None]
        rz = u["z"][:, None, :] - u["z"][:, :, None]
        off = rx * lx + rz * lz
        bj = b[:, None, :]
        ext = (pw_["front"][:, None, :] / 2 * (torch.cos(bj) * lx - torch.sin(bj) * lz).abs()
               + pw_["depth"][:, None, :] / 2 * (torch.sin(bj) * lx + torch.cos(bj) * lz).abs())
        lo = torch.maximum(-half, off - ext)
        hi = torch.minimum(half, off + ext)
        hi = torch.maximum(hi, lo)
        xi, zi = u["x"][:, :, None], u["z"][:, :, None]
        acc = torch.zeros_like(off)
        for q in range(n):
            a = lo + (hi - lo) * (q + 0.5) / n
            px, pz = xi + lx * a + nx * edge, zi + lz * a + nz * edge
            h_s = terrain.height(u, px - nx * gap / 2, pz - nz * gap / 2)
            h_d = terrain.height(u, px + nx * gap / 2, pz + nz * gap / 2)
            acc = acc + (1 - (k * (h_d - h_s) / dmax).clamp(-k, k))
        return acc / n

    expected = ref_melee_factor(st.u, pw, p)
    orig_height = terrain.height
    calls = [0]

    def counted_height(*args, **kwargs):
        calls[0] += 1
        return orig_height(*args, **kwargs)

    monkeypatch.setattr(terrain, "height", counted_height)
    actual = terrain.melee_factor(st.u, pw, p)
    assert calls[0] == 1
    assert_bits(actual, expected)
    # Non-trivial sloped differences actually exercised.
    assert (actual != 1.0).any()

    # Flat battle (no height map) returns exact ones without calling height().
    calls[0] = 0
    flat_u = {k: v for k, v in st.u.items() if k != "terr"}
    flat_out = terrain.melee_factor(flat_u, pw, p)
    assert calls[0] == 0
    assert_bits(flat_out, torch.ones_like(pw["rel_i"]))


def test_waveB_stepper_cuda_graph_fallback_and_safety(monkeypatch):
    from sim import core_trace
    p = load()
    adv_cpu = battle.stepper("cpu", cuda_graph=True)
    assert adv_cpu is battle.step
    adv_eager = battle.stepper("cpu", compile=False, cuda_graph=True)
    assert adv_eager is battle.step

    st = state(p, 2)
    ref = st.clone()
    ord_ = orders.hold(st.B, st.N)
    for _ in range(3):
        adv_cpu(st, ord_, p)
        battle.step(ref, ord_, p)
    for name in ref.u:
        assert_bits(st.u[name], ref.u[name])

    # Unit-test graph-safe predicate with simulated CUDA device.
    class FakeCuda:
        type = "cuda"

    def make_fake(**flags):
        s = SimpleNamespace(
            device=FakeCuda(),
            u={"pa_n": torch.zeros(1)},
            has_artillery=False,
            has_magic=False,
            has_abilities=False,
            has_active_vortices=False,
            has_passable=False,
            _detour_plan_due=False,
            _detour_escape_due=False,
        )
        for k, v in flags.items():
            setattr(s, k, v)
        return s

    assert battle._is_cuda_graph_safe(make_fake(), p)
    assert battle._is_cuda_graph_safe(make_fake(has_abilities=True), p)
    assert battle._is_cuda_graph_safe(make_fake(has_passable=True, _detour_plan_due=False, _detour_escape_due=False), p)
    assert battle._is_cuda_graph_safe(
        make_fake(has_abilities=True, has_passable=True, _detour_plan_due=False, _detour_escape_due=False), p)
    # Wave D2-A: vortices are graph-safe when effects.RECEIVED is None; artillery is graph-safe only when both due flags are False.
    assert battle._is_cuda_graph_safe(make_fake(has_active_vortices=True), p)
    assert battle._is_cuda_graph_safe(
        make_fake(has_artillery=True, _art_holes_due=False, _art_fire_due=False), p)
    assert not battle._is_cuda_graph_safe(make_fake(has_artillery=True), p)
    assert not battle._is_cuda_graph_safe(
        make_fake(has_artillery=True, _art_holes_due=True, _art_fire_due=False), p)
    assert not battle._is_cuda_graph_safe(
        make_fake(has_artillery=True, _art_holes_due=False, _art_fire_due=True), p)
    assert not battle._is_cuda_graph_safe(make_fake(has_magic=True), p)
    assert not battle._is_cuda_graph_safe(make_fake(has_passable=True, _detour_plan_due=True), p)
    # Wave E1: _escape_on is pure tensor & CG-safe; _detour_plan_due remains non-CG.
    assert battle._is_cuda_graph_safe(make_fake(has_passable=True, _detour_escape_due=True), p)
    assert not battle._is_cuda_graph_safe(make_fake(has_passable=True, _detour_plan_due=None), p)
    assert not battle._is_cuda_graph_safe(make_fake(device=torch.device("cpu")), p)
    monkeypatch.setattr(core_trace, "HOOK", object())
    assert not battle._is_cuda_graph_safe(make_fake(), p)
    monkeypatch.setattr(core_trace, "HOOK", None)
    monkeypatch.setattr(abilities, "RECEIVED", torch.zeros(1))
    assert not battle._is_cuda_graph_safe(make_fake(), p)
    assert not battle._is_cuda_graph_safe(make_fake(has_abilities=True), p)
    monkeypatch.setattr(abilities, "RECEIVED", None)

    # Key invalidation reacts to _meta_version, bounds, dt, flags, params mutation, stream id, and ext caches.
    battle.prepare(st, p)
    k0 = battle._cuda_graph_key(st, ord_, p, p.dt)
    st._meta_version = getattr(st, "_meta_version", 0) + 1
    assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    st._meta_version -= 1
    assert battle._cuda_graph_key(st, ord_, p, p.dt) == k0
    assert battle._cuda_graph_key(st, ord_, p, p.dt * 2) != k0
    old_bounds = st.bounds
    st.bounds = old_bounds + 10.0
    assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    st.bounds = old_bounds
    st.has_passable = not st.has_passable
    assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    st.has_passable = not st.has_passable
    # P1-5: mutating params.sim in-place invalidates key even with same id(params).
    orig_fmax = p.sim["terrain"]["passable"]["detour"]["fmax_m"]
    p.sim["terrain"]["passable"]["detour"]["fmax_m"] = orig_fmax + 1.0
    assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    p.sim["terrain"]["passable"]["detour"]["fmax_m"] = orig_fmax
    # P1-7: changing detour._STACK or abilities._TABLE_DEV invalidates key.
    with monkeypatch.context() as mp:
        mp.setitem(detour._STACK, ("__probe__",), object())
        assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    with monkeypatch.context() as mp:
        mp.setitem(abilities._TABLE_DEV, ("__probe__",), object())
        assert battle._cuda_graph_key(st, ord_, p, p.dt) != k0
    # abilities.table() caches tensor on same (params, device), refreshes on mutation, and A->B->A keys stay distinct
    # even when both A and B are already cached in abilities._TABLE_DEV.
    t_ab0 = abilities.table(p, "cpu")
    t_ab1 = abilities.table(p, "cpu")
    assert t_ab0 is t_ab1
    first_ab = abilities.keys(p)[0]
    orig_rng = p.abilities[first_ab]["range_m"]
    p.abilities[first_ab]["range_m"] = orig_rng + 1.0
    try:
        t_ab2 = abilities.table(p, "cpu")
        assert t_ab2 is not t_ab0
        k_ab_b = battle._cuda_graph_key(st, ord_, p, p.dt)
    finally:
        p.abilities[first_ab]["range_m"] = orig_rng
    t_ab3 = abilities.table(p, "cpu")
    assert t_ab3 is t_ab0
    # Both A and B are now in abilities._TABLE_DEV: _params_graph_sig keeps A and B distinct.
    k_ab_a1 = battle._cuda_graph_key(st, ord_, p, p.dt)
    assert k_ab_a1 != k_ab_b
    p.abilities[first_ab]["range_m"] = orig_rng + 1.0
    try:
        assert battle._cuda_graph_key(st, ord_, p, p.dt) == k_ab_b
    finally:
        p.abilities[first_ab]["range_m"] = orig_rng
    k_ab_a2 = battle._cuda_graph_key(st, ord_, p, p.dt)
    assert k_ab_a2 == k_ab_a1 and k_ab_a2 != k_ab_b
    # cache_size_limit raised to avoid Dynamo recompile_limit (8) overflow.
    from sim import compiled as sim_compiled
    sim_compiled.eager_numerics()
    assert torch._dynamo.config.cache_size_limit >= 64
    # P1-6: stream id is included in key on CUDA devices.
    fake_st = make_fake()
    fake_st.B = st.B
    fake_st.N = st.N
    fake_st.t = st.t
    fake_st.attacker = st.attacker
    fake_st.done = st.done
    fake_st.winner = st.winner
    fake_st.lord_dead_s = st.lord_dead_s
    fake_st.bounds = st.bounds
    fake_st.keys = st.keys
    fake_st.cfg = st.cfg
    stream_val = [11]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=stream_val[0]))
    ks1 = battle._cuda_graph_key(fake_st, ord_, p, p.dt)
    stream_val[0] = 22
    ks2 = battle._cuda_graph_key(fake_st, ord_, p, p.dt)
    assert ks1 != ks2
    # P1-8: step() consumes precomputed _detour_*_due without re-calling due_flags() and clears them.
    st_pre = scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=0., z=-40., b=0., general=True)]),
                                         2: dict(units=[dict(key=SPEAR, x=0., z=70., b=180., general=True)])})] * 2,
                            p, per_side=2)
    wall = np.zeros((101, 101), np.int8)
    wall[47:54, 30:71] = 1
    terrain.set_map(st_pre, _make_obstacle_map(blocked=wall, slope=0.0))
    battle.prepare(st_pre, p)
    st_pre._detour_plan_due = False
    st_pre._detour_escape_due = False
    with monkeypatch.context() as mp:
        mp.setattr(detour, "due_flags", lambda *a, **kw: pytest.fail("due_flags re-called with precomputed flags"))
        battle.step(st_pre, orders.hold(st_pre.B, st_pre.N), p)
    assert not hasattr(st_pre, "_detour_plan_due") and not hasattr(st_pre, "_detour_escape_due")
    # P1-8: RuntimeError during CUDA Graph capture marks key bad, updates cg_stats, and falls back to compiled inner.
    battle._CUDA_GRAPHS.clear()
    battle._CUDA_GRAPH_BAD.clear()
    stream_val[0] = 33
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: (_ for _ in ()).throw(RuntimeError("capture failed")))
    fallback_calls = []
    def fake_inner(s, o, pr, dt_):
        fallback_calls.append(1)
        return s
    stats = {"replays": 0, "captures": 0, "fallbacks": 0, "errors": 0}
    battle._run_cuda_graph(fake_inner, fake_st, ord_, p, p.dt, cg_stats=stats)
    assert len(fallback_calls) == 1
    assert stats == {"replays": 0, "captures": 0, "fallbacks": 1, "errors": 1}
    bad_key = battle._cuda_graph_key(fake_st, ord_, p, p.dt)
    assert bad_key in battle._CUDA_GRAPH_BAD
    battle._run_cuda_graph(fake_inner, fake_st, ord_, p, p.dt, cg_stats=stats)
    assert len(fallback_calls) == 2
    assert stats == {"replays": 0, "captures": 0, "fallbacks": 2, "errors": 1}

    # Verify detour.steer keeps pa_* / es_x,es_z aliasing consistent across (plan_due, escape_due) breaks
    # and battle.step keeps done battles bit-exact.
    st_al = scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=0., z=-40., b=0., general=True)]),
                                        2: dict(units=[dict(key=SPEAR, x=0., z=70., b=180., general=True)])})] * 2,
                           p, per_side=2)
    terrain.set_map(st_al, _make_obstacle_map(blocked=wall, slope=0.0))
    battle.prepare(st_al, p)
    st_al.done[1] = True
    done_ref = {k: v[1].clone() for k, v in st_al.u.items()}
    ord_al = orders.hold(st_al.B, st_al.N)
    ord_al.kind[:, 0] = orders.MOVE
    ord_al.x[:, 0] = 0.0
    ord_al.z[:, 0] = 40.0
    ord_al.run[:, 0] = True
    for _ in range(3):
        battle.step(st_al, ord_al, p)
    for name, ref_t in done_ref.items():
        assert_bits(st_al.u[name][1], ref_t)
    has_esc = detour.escape_of(detour.cfg_of(p)) is not None
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        follow_al = torch.zeros_like(st_al.u["r"])
        follow_al[0, 0] = True
        front_al = torch.full_like(st_al.u["x"], 10.0)
        gx_al = torch.zeros_like(st_al.u["x"])
        gz_al = torch.full_like(st_al.u["z"], 40.0)
        # Wave E1: _escape_on is pure tensor (no graph break); only plan_due=True breaks the graph.
        for pd, ed in ((True, False), (True, True)):
            u_al = {k: v.clone() for k, v in st_al.u.items()}
            before_al = dict(u_al)
            detour.steer(u_al, p, gx_al, gz_al, follow_al, front_al, p.dt, st_al.t, st_al.bounds,
                         plan_due=pd, escape_due=ed)
            for k in detour.STATE:
                assert u_al[k] is not before_al[k], f"{k} aliased for plan_due={pd}, escape_due={ed}"
            if has_esc:
                for k in ("es_x", "es_z"):
                    assert u_al[k] is not before_al[k], f"{k} aliased for plan_due={pd}, escape_due={ed}"
        for ed in (False, True):
            u_nb = {k: v.clone() for k, v in st_al.u.items()}
            before_nb = dict(u_nb)
            detour.steer(u_nb, p, gx_al, gz_al, follow_al, front_al, p.dt, st_al.t, st_al.bounds,
                         plan_due=False, escape_due=ed)
            for k in ("pa_c", "pa_m", "pa_r", "pa_x", "pa_z", "pa_gx", "pa_gz", "pa_nf", "pa_sx", "pa_sz"):
                assert u_nb[k] is before_nb[k]

    # Verify stepper(cuda_graph=True) attaches cg_stats and tracks captures, replays, and fallbacks.
    import contextlib
    battle._CUDA_GRAPHS.clear()
    battle._CUDA_GRAPH_BAD.clear()
    monkeypatch.setattr(battle, "_COMPILED", {})
    monkeypatch.setattr(sim_compiled, "compiled", lambda fn, dynamic=False: (lambda s, o, pr, dt_: s))
    monkeypatch.setattr(battle, "_prepare_compiled_caches", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=77, wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None))
    monkeypatch.setattr(torch.cuda, "graph", lambda g, stream=None: contextlib.nullcontext())
    adv_cg = battle.stepper("cuda", compile=True, cuda_graph=True)
    assert adv_cg.cg_stats == {"replays": 0, "captures": 0, "fallbacks": 0, "errors": 0}
    fake_st.has_abilities = True
    fake_st._detour_plan_due = False
    fake_st._detour_escape_due = False
    adv_cg(fake_st, ord_, p, p.dt)
    assert adv_cg.cg_stats == {"replays": 1, "captures": 1, "fallbacks": 0, "errors": 0}
    fake_st._detour_plan_due = False
    fake_st._detour_escape_due = False
    adv_cg(fake_st, ord_, p, p.dt)
    assert adv_cg.cg_stats == {"replays": 2, "captures": 1, "fallbacks": 0, "errors": 0}
    fake_st.has_magic = True
    adv_cg(fake_st, ord_, p, p.dt)
    assert adv_cg.cg_stats == {"replays": 2, "captures": 1, "fallbacks": 1, "errors": 0}
