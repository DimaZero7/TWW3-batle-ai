"""Speed Wave D2-A regression tests: CG unlock (vortex/artillery), fast detour due, foreach_copy + packed CG outputs."""
import contextlib
import inspect
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sim import artillery, battle, detour, effects, orders, scenario, terrain, vortex
from sim.params import load

SPEAR = "wh_main_emp_inf_spearmen_0"
MORTAR = "wh_main_emp_art_mortar"
WARPFIRE = "wh2_main_skv_inf_warpfire_thrower"
GLOBADIERS = "wh2_main_skv_inf_poison_wind_globadiers"
PUSBAGS = "wh3_dlc29_skv_inf_pusbags"


def _assert_bits(a, b, msg=""):
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"{msg}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    if a.dtype == torch.bool:
        assert torch.equal(a, b), f"{msg}: bool mismatch"
    elif a.is_floating_point():
        va = a.view(torch.int32) if a.dtype == torch.float32 else a.view(torch.int64)
        vb = b.view(torch.int32) if b.dtype == torch.float32 else b.view(torch.int64)
        assert torch.equal(va, vb), f"{msg}: float bits differ (max abs={(a - b).abs().max().item()})"
    else:
        assert torch.equal(a, b), f"{msg}: int mismatch"


def _assert_state_bits(st_a, st_b, msg=""):
    assert tuple(st_a.u) == tuple(st_b.u), f"{msg}: u keys differ"
    for k in st_b.u:
        _assert_bits(st_a.u[k], st_b.u[k], f"{msg} u[{k}]")
    for name in ("t", "attacker", "done", "winner", "lord_dead_s"):
        _assert_bits(getattr(st_a, name), getattr(st_b, name), f"{msg} {name}")


def _build_pair(u1_list, u2_list, p, per_side=2):
    return scenario.build(
        [dict(sides={1: dict(units=u1_list), 2: dict(units=u2_list)})],
        p, per_side=per_side,
    )


def test_artillery_bursts_has_no_bool_sync():
    src = inspect.getsource(artillery.bursts)
    assert "bool(" not in src, "artillery.bursts must not contain bool(...) host syncs"


def test_artillery_due_skip_parity_real_units(monkeypatch):
    """Bitwise parity across idle, flying, landing, holed, burst-stream, windowed-rd, and vortex steps."""
    p = load()
    cases = [
        ("mortar", MORTAR, 0.0, -180.0, 0.0, 100.0, 48),
        ("warpfire", WARPFIRE, 0.0, -30.0, 0.0, 30.0, 20),
        ("globadiers", GLOBADIERS, 0.0, -45.0, 0.0, 45.0, 24),
        ("pusbags_and_warpfire", PUSBAGS, 0.0, -15.0, 0.0, 15.0, 16),
    ]
    orig_land = artillery.land
    orig_aim_holed = artillery.aim_holed

    for label, key, x1, z1, x2, z2, n_steps in cases:
        u1 = [dict(key=key, x=x1, z=z1, b=0.0, general=True)]
        if label == "pusbags_and_warpfire":
            u1.append(dict(key=WARPFIRE, x=15.0, z=-35.0, b=0.0))
        u2 = [dict(key=SPEAR, x=x2, z=z2, b=180.0, general=True)]
        st_fast = _build_pair(u1, u2, p, per_side=2)
        st_ref = st_fast.clone()
        battle.prepare(st_fast, p)
        battle.prepare(st_ref, p)
        assert st_fast.has_artillery is True
        if label == "pusbags_and_warpfire":
            assert st_fast.has_active_vortices is True

        ord_ = orders.hold(st_fast.B, st_fast.N)
        ord_.kind[:, 0] = orders.ATTACK
        ord_.target[:, 0] = 2
        if label == "pusbags_and_warpfire":
            ord_.kind[:, 1] = orders.ATTACK
            ord_.target[:, 1] = 2

        skipped_steps = 0
        fired_steps = 0
        saw_holed = False

        for i in range(n_steps):
            h_t, f_t = artillery.due_tensors(st_fast.u, st_fast.t, p, p.dt, ~st_fast.done)
            h_due, f_due = bool(h_t.item()), bool(f_t.item())
            if h_due:
                saw_holed = True
            if f_due:
                fired_steps += 1
            else:
                skipped_steps += 1

            def _guard_land(*args, **kwargs):
                if not f_due:
                    pytest.fail(f"{label} step {i}: artillery.land called when fire_due=False")
                return orig_land(*args, **kwargs)

            def _guard_aim_holed(*args, **kwargs):
                if not h_due and not f_due:
                    pytest.fail(f"{label} step {i}: artillery.aim_holed called when holes_due=False & fire_due=False")
                return orig_aim_holed(*args, **kwargs)

            monkeypatch.setattr(artillery, "land", _guard_land)
            monkeypatch.setattr(artillery, "aim_holed", _guard_aim_holed)
            st_fast._art_holes_due, st_fast._art_fire_due = h_due, f_due
            battle.step(st_fast, ord_, p)

            # Reference: force unoptimized eager path (holes_due=True, fire_due=True)
            monkeypatch.setattr(artillery, "land", orig_land)
            monkeypatch.setattr(artillery, "aim_holed", orig_aim_holed)
            st_ref._art_holes_due, st_ref._art_fire_due = True, True
            battle.step(st_ref, ord_, p)

            _assert_state_bits(st_fast, st_ref, f"{label} step {i}")

        assert skipped_steps > 0, f"{label}: expected some skipped artillery steps"
        assert fired_steps > 0, f"{label}: expected some artillery landing steps"
        if label == "mortar":
            assert saw_holed, "mortar case must actually exercise hole_m > 0"


def test_artillery_due_tensors_edge_cases():
    p = load()
    st = _build_pair(
        [dict(key=MORTAR, x=0.0, z=-180.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=0.0, z=100.0, b=180.0, general=True)],
        p, per_side=2,
    )
    battle.prepare(st, p)
    # 1. Idle -> both False
    h, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert not bool(h.item()) and not bool(f.item())

    # 2. Shell in flight (sh_s = 3.0 > dt), shooter still reloading (unready = 0.99) -> fire_due=False
    st.u["sh_s"][0, 0] = 3.0
    st.u["unready"][0, 0] = 0.99
    h, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert not bool(h.item()) and not bool(f.item())

    # 3. Same shell in flight, shooter nearly reloaded (unready = 0.0) -> fire_due=True (could fire again early)
    st.u["unready"][0, 0] = 0.0
    _, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert bool(f.item())

    # 4. Out of ammo while shell in flight far away -> fire_due=False
    st.u["a"][0, 0] = 0.0
    _, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert not bool(f.item())

    # 5. Shell about to land (sh_s = 0.5 == dt) even with no ammo -> fire_due=True
    st.u["sh_s"][0, 0] = float(p.dt)
    _, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert bool(f.item())

    # 6. Done battle with landing shell -> masked out by live=~st.done
    st.done[0] = True
    h, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert not bool(h.item()) and not bool(f.item())

    # 7. Holed unit on live battle -> holes_due=True
    st.done[0] = False
    st.u["sh_s"][0, 0] = -1.0
    st.u["hole_m"][0, 2] = 100.0
    h, f = artillery.due_tensors(st.u, st.t, p, p.dt, ~st.done)
    assert bool(h.item()) and not bool(f.item())

    # 8. Bursting rd unit with shell in flight far away -> fire_due=True
    st_w = _build_pair(
        [dict(key=WARPFIRE, x=0.0, z=-30.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=0.0, z=30.0, b=180.0, general=True)],
        p, per_side=2,
    )
    battle.prepare(st_w, p)
    st_w.u["sh_s"][0, 0] = 2.0
    st_w.u["unready"][0, 0] = 0.99
    st_w.u["bst_s"][0, 0] = 0.5
    _, f = artillery.due_tensors(st_w.u, st_w.t, p, p.dt, ~st_w.done)
    assert bool(f.item())

    # 9. P1-2: negative rl_add must not overestimate min reload (rl_add=-2, reload=6, reload_db=8, unready=0.25 -> min_rel=2.0 -> loaded_ub=1.0)
    st_neg = _build_pair(
        [dict(key=MORTAR, x=0.0, z=-180.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=0.0, z=100.0, b=180.0, general=True)],
        p, per_side=2,
    )
    battle.prepare(st_neg, p)
    st_neg.u["sh_s"][0, 0] = 3.0
    st_neg.u["reload"][0, 0] = 6.0
    st_neg.u["reload_db"][0, 0] = 8.0
    st_neg.u["rl_add"][0, 0] = -2.0
    st_neg.u["unready"][0, 0] = 0.25
    _, f = artillery.due_tensors(st_neg.u, st_neg.t, p, 0.5, ~st_neg.done)
    assert bool(f.item()), "P1-2: negative rl_add must keep fire_due=True"


def test_is_cuda_graph_safe_vortex_and_artillery(monkeypatch):
    p = load()
    base = dict(
        device=torch.device("cuda"),
        has_magic=False,
        has_passable=False,
        u={},
    )
    # Vortex active is now allowed.
    st_vx = SimpleNamespace(**base, has_artillery=False, has_active_vortices=True)
    assert battle._is_cuda_graph_safe(st_vx, p) is True

    # Artillery + vortex allowed ONLY when both holes_due and fire_due are False.
    st_art_ok = SimpleNamespace(
        **base, has_artillery=True, has_active_vortices=True,
        _art_holes_due=False, _art_fire_due=False,
    )
    assert battle._is_cuda_graph_safe(st_art_ok, p) is True

    # Blocked when holes_due=True or fire_due=True or unset.
    st_h = SimpleNamespace(**base, has_artillery=True, has_active_vortices=False,
                           _art_holes_due=True, _art_fire_due=False)
    st_f = SimpleNamespace(**base, has_artillery=True, has_active_vortices=False,
                           _art_holes_due=False, _art_fire_due=True)
    st_unset = SimpleNamespace(**base, has_artillery=True, has_active_vortices=False)
    assert battle._is_cuda_graph_safe(st_h, p) is False
    assert battle._is_cuda_graph_safe(st_f, p) is False
    assert battle._is_cuda_graph_safe(st_unset, p) is False

    # Blocked when effects.RECEIVED hook is active.
    monkeypatch.setattr(effects, "RECEIVED", [])
    assert battle._is_cuda_graph_safe(st_art_ok, p) is False
    monkeypatch.setattr(effects, "RECEIVED", None)
    assert battle._is_cuda_graph_safe(st_art_ok, p) is True


def test_detour_due_skips_plan_need_sup_on_odd_substeps(monkeypatch):
    """Odd 0.5s substeps skip _plan_need_sup completely; parity holds on P0 ksl_river_01 case too."""
    p = load()
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    st_fast = _build_pair(
        [dict(key=SPEAR, x=-150.0, z=-120.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=-150.0, z=120.0, b=180.0, general=True)],
        p, per_side=2,
    )
    terrain.set_map(st_fast, mid)
    st_ref = st_fast.clone()
    battle.prepare(st_fast, p)
    battle.prepare(st_ref, p)

    ord_mv = orders.hold(st_fast.B, st_fast.N)
    ord_mv.kind[:, 0] = orders.MOVE
    ord_mv.x[:, 0] = -150.0
    ord_mv.z[:, 0] = 96.6
    ord_mv.run[:, 0] = True

    ord_atk = orders.hold(st_fast.B, st_fast.N)
    ord_atk.kind[:, 0] = orders.ATTACK
    ord_atk.target[:, 0] = 2
    ord_atk.run[:, 0] = True
    ord_atk.kind[:, 2] = orders.HOLD
    ord_atk.width[:, 2] = 8.0

    orig_sup = detour._plan_need_sup
    sup_calls = []

    def _track_sup(*args, **kwargs):
        sup_calls.append(len(sup_calls))
        return orig_sup(*args, **kwargs)

    monkeypatch.setattr(detour, "_plan_need_sup", _track_sup)

    for i in range(10):
        o = ord_mv if i < 2 else ord_atk
        n_before = len(sup_calls)
        pd, ed = detour.due_flags(st_fast.u, st_fast.t, p, p.dt, ~st_fast.done,
                                  orders=o, has_magic=getattr(st_fast, "has_magic", True))
        if i % 2 == 1:
            assert len(sup_calls) == n_before, f"odd step {i}: _plan_need_sup must be skipped"
            assert pd is False
        elif i == 2:
            assert pd is True
        st_fast._detour_plan_due, st_fast._detour_escape_due = pd, ed
        battle.step(st_fast, o, p)

        # Reference without orders (never narrows)
        st_ref._detour_plan_due, st_ref._detour_escape_due = detour.due_flags(
            st_ref.u, st_ref.t, p, p.dt, ~st_ref.done)
        battle.step(st_ref, o, p)
        _assert_state_bits(st_fast, st_ref, f"detour ksl_river_01 step {i}")


def test_sync_due_flags_single_batched_sync_odd_step(monkeypatch):
    """Combined detour + artillery due check issues a single torch.stack().tolist() on odd 0.5s substeps."""
    p = load()
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    st = _build_pair(
        [dict(key=WARPFIRE, x=0.0, z=-100.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=0.0, z=100.0, b=180.0, general=True)],
        p, per_side=2,
    )
    terrain.set_map(st, mid)
    battle.prepare(st, p)
    st.t.fill_(0.5)  # odd 0.5s substep
    o = orders.hold(st.B, st.N)

    tolist_calls = []
    item_calls = []
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def _track_tolist(self, *args, **kwargs):
        tolist_calls.append(tuple(self.shape))
        return orig_tolist(self, *args, **kwargs)

    def _track_item(self, *args, **kwargs):
        item_calls.append(tuple(self.shape))
        return orig_item(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "tolist", _track_tolist)
    monkeypatch.setattr(torch.Tensor, "item", _track_item)
    monkeypatch.setattr(detour, "_plan_need_sup", lambda *a, **kw: pytest.fail("_plan_need_sup on odd step"))

    battle._sync_due_flags(st, p, p.dt, ord_=o)
    assert len(tolist_calls) == 1 and len(item_calls) == 0, (
        f"Expected 1 batched sync, got tolist={tolist_calls}, item={item_calls}"
    )
    assert st._detour_plan_due is False
    assert st._art_holes_due is False
    assert st._art_fire_due is False


def test_run_cuda_graph_foreach_packed_zero_aliasing(monkeypatch):
    """_run_cuda_graph uses _foreach_copy_ + packed contiguous output clones with zero aliasing across steps."""
    p = load()
    st = _build_pair(
        [dict(key=SPEAR, x=0.0, z=-40.0, b=0.0, general=True)],
        [dict(key=SPEAR, x=0.0, z=70.0, b=180.0, general=True)],
        p, per_side=2,
    )
    battle.prepare(st, p)
    ord_ = orders.hold(st.B, st.N)

    battle._CUDA_GRAPHS.clear()
    battle._CUDA_GRAPH_BAD.clear()

    recorded = {}

    class FakeGraph:
        def replay(self):
            fn = recorded["fn"]
            fn()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=77, wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)

    @contextlib.contextmanager
    def _fake_graph(g, stream=None):
        before_fn = recorded.get("cap")
        yield before_fn

    monkeypatch.setattr(torch.cuda, "graph", _fake_graph)

    def mock_inner(s, o, pr, dt_):
        # Multi-dtype dirty outputs: float32 (x, z), int64 (order_kind), bool (r)
        s.u["x"] = s.u["x"] + 1.5
        s.u["z"] = s.u["z"] - 0.5
        s.u["order_kind"] = s.u["order_kind"] + 1
        s.u["r"] = ~s.u["r"]
        s.t = s.t + float(dt_)
        return s

    # Wrap _run_cuda_graph replay by recording the captured closure inside fake graph context.
    orig_foreach = torch._foreach_copy_
    foreach_calls = []

    def _track_foreach(dsts, srcs):
        foreach_calls.append((dsts[0].dtype, len(dsts)))
        return orig_foreach(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", _track_foreach)

    @contextlib.contextmanager
    def _capturing_graph(g, stream=None):
        yield
    monkeypatch.setattr(torch.cuda, "graph", _capturing_graph)

    # First call: capture + replay (with fake replay executing mock_inner + pack copy)
    st_ref = st.clone()
    stats = {"replays": 0, "captures": 0, "fallbacks": 0, "errors": 0}
    recorded["fn"] = lambda: None
    battle._run_cuda_graph(mock_inner, st, ord_, p, p.dt, cg_stats=stats)
    assert stats["captures"] == 1 and stats["replays"] == 1

    entry = next(iter(battle._CUDA_GRAPHS.values()))
    assert set(entry["dirty_keys"]) == {"x", "z", "order_kind", "r"}

    # Make FakeGraph.replay() execute the real captured body + packed copy into out_pack_bufs.
    def _replay_body():
        st_tmp = SimpleNamespace(
            u=dict(entry["in_u"]),
            t=entry["in_meta"][0], attacker=entry["in_meta"][1],
            done=entry["in_meta"][2], winner=entry["in_meta"][3],
            lord_dead_s=entry["in_meta"][4],
        )
        mock_inner(st_tmp, entry["ord_buf"], p, p.dt)
        meta_now = (st_tmp.t, st_tmp.attacker, st_tmp.done, st_tmp.winner, st_tmp.lord_dead_s)
        for dtype, slist in entry["out_pack_slices"].items():
            srcs = [st_tmp.u[k_] if kind == "u" else meta_now[k_] for (kind, k_), _, _, _ in slist]
            orig_foreach(entry["out_pack_dsts"][dtype], srcs)

    recorded["fn"] = _replay_body

    # Step 1 snapshot
    foreach_calls.clear()
    battle._run_cuda_graph(mock_inner, st, ord_, p, p.dt, cg_stats=stats)
    snap1 = {k: st.u[k] for k in ("x", "z", "order_kind", "r")}
    snap1_vals = {k: v.clone() for k, v in snap1.items()}
    snap1_t = st.t
    snap1_t_val = snap1_t.clone()
    assert len(foreach_calls) <= 4, f"Expected <=4 fused _foreach_copy_ calls on replay, got {foreach_calls}"

    # Verify disjoint byte ranges across dirty keys sharing a packed buffer.
    assert snap1["x"].data_ptr() != snap1["z"].data_ptr()
    assert snap1["x"].is_contiguous() and snap1["z"].is_contiguous()

    # Step 2 (mutating snap1 outputs must NOT affect step 2 outputs, and step 2 must NOT overwrite snap1!)
    battle._run_cuda_graph(mock_inner, st, ord_, p, p.dt, cg_stats=stats)
    snap2 = {k: st.u[k] for k in ("x", "z", "order_kind", "r")}
    for k in ("x", "z", "order_kind", "r"):
        assert snap1[k].data_ptr() != snap2[k].data_ptr(), f"Step 1 & 2 aliased for {k}"
        _assert_bits(snap1[k], snap1_vals[k], f"Step 1 {k} mutated by step 2")
    assert snap1_t.data_ptr() != st.t.data_ptr()
    _assert_bits(snap1_t, snap1_t_val, "Step 1 t mutated by step 2")

    # Mutate step 1 in-place and confirm step 2 is unaffected.
    snap1["x"].fill_(9999.0)
    assert not torch.equal(snap1["x"], snap2["x"])

    # Exact bitwise parity vs direct mock_inner across 3 steps total (1 capture + 2 replays).
    for _ in range(3):
        mock_inner(st_ref, ord_, p, p.dt)
    for k in ("x", "z", "order_kind", "r"):
        _assert_bits(st.u[k], st_ref.u[k], f"final {k}")
    _assert_bits(st.t, st_ref.t, "final t")


def test_effects_table_cache_mutation_clear_and_freeze():
    p = load()
    effects._TABLE_DEV.clear()
    effects._TABLE_PARAMS_CACHE.clear()
    battle._EFFECTS_SIG_CACHE.clear()

    t0 = effects.table(p, "cpu")
    t1 = effects.table(p, "cpu")
    assert t1 is t0
    s0 = battle._effects_graph_sig(p)

    # Mutate a nested value inside params.effects (A -> B -> A)
    ef_dict = p.effects["effects"]
    vx_key = next(k for k, v in ef_dict.items() if isinstance(v, dict) and v.get("vortex"))
    orig_d = ef_dict[vx_key]["vortex"]["damage"]
    ef_dict[vx_key]["vortex"]["damage"] = orig_d + 3.0
    try:
        tb = effects.table(p, "cpu")
        assert tb is not t0 and not torch.equal(tb, t0)
        assert battle._effects_graph_sig(p) != s0
    finally:
        ef_dict[vx_key]["vortex"]["damage"] = orig_d

    t2 = effects.table(p, "cpu")
    assert t2 is t0
    assert battle._effects_graph_sig(p) == s0

    # External _TABLE_DEV.clear() must invalidate cache
    effects._TABLE_DEV.clear()
    t3 = effects.table(p, "cpu")
    assert t3 is not t0 and torch.equal(t3, t0)

    # Frozen fast-path returns the frozen tensor even after _TABLE_DEV.clear()
    battle.freeze_params_cache(p, device="cpu")
    try:
        tf0 = effects.table(p, "cpu")
        effects._TABLE_DEV.clear()
        tf1 = effects.table(p, "cpu")
        assert tf1 is tf0
    finally:
        p._frozen_graph_sig = None
        p._frozen_effects_sig = None
        p._frozen_abilities = False
        p._frozen_abilities_tables = None
        p._frozen_effects = False
        p._frozen_effects_tables = None


def test_noise_blows_disables_cg_and_preserves_rng(monkeypatch):
    """P0-1 + P1-1: noise.blows=True disables CUDA Graph and keeps land() active even for done battles."""
    p = load()
    monkeypatch.setitem(p.sim["noise"], "blows", True)

    # _is_cuda_graph_safe must return False with noise.blows=True.
    fake_st = SimpleNamespace(
        device=torch.device("cuda"), has_magic=False, has_artillery=False,
        has_active_vortices=False, has_passable=False, u={},
    )
    assert battle._is_cuda_graph_safe(fake_st, p) is False

    # 2 battles: battle 0 done with mortar shell landing (sh_s=0.47 <= dt), battle 1 live in melee.
    st_fast = scenario.build([
        dict(sides={
            1: dict(units=[dict(key=MORTAR, x=0.0, z=-180.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=0.0, z=100.0, b=180.0, general=True)]),
        }),
        dict(sides={
            1: dict(units=[dict(key=SPEAR, x=0.0, z=-3.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=0.0, z=3.0, b=180.0, general=True)]),
        }),
    ], p, per_side=2)
    battle.prepare(st_fast, p)
    st_fast.done[0] = True
    st_fast.u["sh_s"][0, 0] = 0.47
    st_fast.u["sh_n"][0, 0] = 4.0
    st_fast.u["sh_x"][0, 0] = 0.0
    st_fast.u["sh_z"][0, 0] = 100.0
    st_fast.u["sh_wx"][0, 0] = 0.0
    st_fast.u["sh_wz"][0, 0] = 1.0
    st_fast.u["sh_d"][0, 0] = 280.0
    st_fast.u["sh_el"][0, 0] = 0.87
    st_fast.u["sh_r"][0, 0] = 20.0
    st_fast.u["sh_t"][0, 0] = 2.0
    st_ref = st_fast.clone()

    _, f_due = artillery.due_tensors(st_fast.u, st_fast.t, p, p.dt, ~st_fast.done)
    assert bool(f_due.item()) is True

    ord_ = orders.hold(st_fast.B, st_fast.N)
    ord_.kind[1, 0] = orders.ATTACK
    ord_.target[1, 0] = 2
    ord_.kind[1, 2] = orders.ATTACK
    ord_.target[1, 2] = 0

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        battle.step(st_fast, ord_, p)
        rng_fast = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        st_ref._art_holes_due, st_ref._art_fire_due = True, True
        battle.step(st_ref, ord_, p)
        rng_ref = torch.get_rng_state()

    _assert_bits(rng_fast, rng_ref, "noise.blows RNG state")
    _assert_state_bits(st_fast, st_ref, "noise.blows state")


def test_effects_contiguous_predicate_slices_and_dtype_cache():
    """P1-3 + P2: effects.apply()/refresh_on() use contiguous slices (no Python-list index), and table() keys on default dtype."""
    for fn in (effects.apply, effects.refresh_on):
        src = inspect.getsource(fn)
        assert "T[:E, [" not in src, f"{fn.__name__} must not index CUDA tensor with Python list"
    p = load()
    T = effects.table(p, "cpu")
    E = len(effects.order(p))
    for name, start in (("need", effects._NEED_S), ("off", effects._OFF_S),
                        ("fire", effects._FIRE_S), ("rcg", effects._RCG_S)):
        expected = T[:E, [effects.COL[f"{name}_{pr}"] for pr in effects.PREDICATES]]
        actual = T[:E, start : start + effects._NP]
        assert torch.equal(actual, expected), f"{name} slice mismatch"

    effects._TABLE_DEV.clear()
    effects._TABLE_PARAMS_CACHE.clear()
    orig_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        t32 = effects.table(p, "cpu")
        assert t32.dtype == torch.float32
        torch.set_default_dtype(torch.float64)
        t64 = effects.table(p, "cpu")
        assert t64.dtype == torch.float64 and t64 is not t32
    finally:
        torch.set_default_dtype(orig_dt)
