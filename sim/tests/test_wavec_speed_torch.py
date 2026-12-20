"""Speed Wave C regression tests: bitwise parity + speedup verification for all 5 CPU bottlenecks."""
import contextlib
import copy
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sim import abilities, battle, detour, ground, orders, scenario, terrain
from sim.params import load


def _assert_bits(a, b, msg=""):
    assert a.shape == b.shape and a.dtype == b.dtype, f"{msg}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    if a.dtype == torch.bool:
        assert torch.equal(a, b), f"{msg}: bool mismatch"
    elif a.is_floating_point():
        va = a.view(torch.int32) if a.dtype == torch.float32 else a.view(torch.int64)
        vb = b.view(torch.int32) if b.dtype == torch.float32 else b.view(torch.int64)
        assert torch.equal(va, vb), f"{msg}: float bits differ (max abs={(a - b).abs().max().item()})"
    else:
        assert torch.equal(a, b), f"{msg}: int mismatch"


def test_params_sig_and_abilities_table_cache_mutation_and_speed():
    p = load()
    battle._PARAMS_SIG_CACHE.clear()
    abilities._TABLE_PARAMS_CACHE.clear()
    abilities._TABLE_DEV.clear()

    def ref_sig(params):
        raw = json.dumps(params.sim, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ab_raw = json.dumps(getattr(params, "abilities", None), sort_keys=True, separators=(",", ":"),
                            default=str).encode("utf-8")
        return (float(params.dt), float(params.limit_s), float(getattr(params, "map_half", 0.0)),
                hashlib.blake2b(raw, digest_size=16).digest(),
                hashlib.blake2b(ab_raw, digest_size=16).digest())

    # Exact digest parity
    s_a0 = battle._params_graph_sig(p)
    assert s_a0 == ref_sig(p)
    s_a1 = battle._params_graph_sig(p)
    assert s_a1 == s_a0

    # Nested params.sim mutation (A -> B -> A)
    orig_fmax = p.sim["terrain"]["passable"]["detour"]["fmax_m"]
    p.sim["terrain"]["passable"]["detour"]["fmax_m"] = orig_fmax + 2.5
    try:
        s_b = battle._params_graph_sig(p)
        assert s_b != s_a0
        assert s_b == ref_sig(p)
    finally:
        p.sim["terrain"]["passable"]["detour"]["fmax_m"] = orig_fmax
    s_a2 = battle._params_graph_sig(p)
    assert s_a2 == s_a0

    # Scalar params field mutation
    orig_step_s = p.sim["step_s"]
    p.sim["step_s"] = orig_step_s["value"] * 2.0 if isinstance(orig_step_s, dict) else float(orig_step_s) * 2.0
    try:
        assert battle._params_graph_sig(p) != s_a0
    finally:
        p.sim["step_s"] = orig_step_s
    assert battle._params_graph_sig(p) == s_a0

    # abilities.table() parity, A -> B -> A, and external _TABLE_DEV.clear()
    t_a0 = abilities.table(p, "cpu")
    t_a1 = abilities.table(p, "cpu")
    assert t_a0 is t_a1
    first_ab = abilities.keys(p)[0]
    orig_rng = p.abilities[first_ab]["range_m"]
    p.abilities[first_ab]["range_m"] = orig_rng + 3.0
    try:
        t_b = abilities.table(p, "cpu")
        assert t_b is not t_a0
        assert not torch.equal(t_b, t_a0)
        s_ab_b = battle._params_graph_sig(p)
        assert s_ab_b != s_a0
    finally:
        p.abilities[first_ab]["range_m"] = orig_rng
    t_a2 = abilities.table(p, "cpu")
    assert t_a2 is t_a0
    assert battle._params_graph_sig(p) == s_a0

    # Clearing _TABLE_DEV must invalidate the cached tensor lookup
    abilities._TABLE_DEV.clear()
    t_a3 = abilities.table(p, "cpu")
    assert t_a3 is not t_a0
    assert torch.equal(t_a3, t_a0)

    # Speed sanity vs uncached json.dumps
    t0 = time.perf_counter()
    for _ in range(50):
        ref_sig(p)
    t_ref = (time.perf_counter() - t0) / 50.0
    t0 = time.perf_counter()
    for _ in range(500):
        battle._params_graph_sig(p)
    t_fast = (time.perf_counter() - t0) / 500.0
    assert t_fast < t_ref / 5.0, f"_params_graph_sig speedup too small: ref={t_ref*1e3:.3f}ms fast={t_fast*1e3:.3f}ms"


def test_strict_eq_type_and_signed_zero():
    p = load()
    battle._PARAMS_SIG_CACHE.clear()
    abilities._TABLE_PARAMS_CACHE.clear()
    abilities._TABLE_DEV.clear()

    # Probe key distinguishing 1 vs True vs 1.0 and +0.0 vs -0.0 in _params_graph_sig
    p.sim["__wc_probe__"] = 1
    try:
        s_int = battle._params_graph_sig(p)
        p.sim["__wc_probe__"] = True
        assert battle._params_graph_sig(p) != s_int
        p.sim["__wc_probe__"] = 1.0
        s_flt = battle._params_graph_sig(p)
        assert s_flt != s_int
        p.sim["__wc_probe__"] = 0.0
        s_pz = battle._params_graph_sig(p)
        p.sim["__wc_probe__"] = -0.0
        s_nz = battle._params_graph_sig(p)
        assert s_nz != s_pz
        p.sim["__wc_probe__"] = float("nan")
        s_nan0 = battle._params_graph_sig(p)
        p.sim["__wc_probe__"] = float("nan")
        assert battle._params_graph_sig(p) == s_nan0
    finally:
        p.sim.pop("__wc_probe__", None)

    assert battle._strict_eq(1, True) is False
    assert battle._strict_eq(1, 1.0) is False
    assert battle._strict_eq(0.0, -0.0) is False
    assert battle._strict_eq(float("nan"), float("nan")) is True
    assert abilities._strict_eq(1, True) is False
    assert abilities._strict_eq(0.0, -0.0) is False
    assert abilities._strict_eq(float("nan"), float("nan")) is True
    # P1-3: dict float keys +0.0 vs -0.0 and dict key reordering
    assert abilities._strict_eq({0.0: "a"}, {-0.0: "a"}) is False
    assert abilities._strict_eq({1: "a"}, {True: "a"}) is False
    assert abilities._strict_eq({"a": 1, "b": 2}, {"b": 2, "a": 1}) is True
    d_ord = {"a": 1, "b": 2}
    d_re = {"b": 2, "a": 1}
    g_ord = abilities._build_strict_guard(d_ord)
    assert abilities._matches_strict_guard(d_re, d_ord, g_ord) is True
    d_fk = {0.0: "a"}
    g_fk = abilities._build_strict_guard(d_fk)
    assert abilities._matches_strict_guard({-0.0: "a"}, d_fk, g_fk) is False
    p.sim["__wc_dict_probe__"] = {0.0: "x"}
    try:
        s_fk_p = battle._params_graph_sig(p)
        p.sim["__wc_dict_probe__"] = {-0.0: "x"}
        assert battle._params_graph_sig(p) != s_fk_p
        p.sim["__wc_dict_probe__"] = {"a": 1, "b": 2}
        s_do0 = battle._params_graph_sig(p)
        p.sim["__wc_dict_probe__"] = {"b": 2, "a": 1}
        assert battle._params_graph_sig(p) == s_do0
    finally:
        p.sim.pop("__wc_dict_probe__", None)

    # abilities.table() weakref cache must not retain cleared tensors
    t0 = abilities.table(p, "cpu")
    abilities._TABLE_DEV.clear()
    t1 = abilities.table(p, "cpu")
    assert t1 is not t0 and torch.equal(t1, t0)

    # Probe 1 -> True / +0.0 -> -0.0 inside params.sim["abilities"]
    orig_sa = p.sim["abilities"]
    n_base = len(abilities._TABLE_PARAMS_CACHE[(id(p), "cpu")][1])
    orig_sa["__wc_ab_probe__"] = 1
    try:
        ta = abilities.table(p, "cpu")
        assert len(abilities._TABLE_PARAMS_CACHE[(id(p), "cpu")][1]) == n_base + 1
        orig_sa["__wc_ab_probe__"] = True
        abilities.table(p, "cpu")
        assert len(abilities._TABLE_PARAMS_CACHE[(id(p), "cpu")][1]) == n_base + 2
        orig_sa["__wc_ab_probe__"] = 0.0
        abilities.table(p, "cpu")
        assert len(abilities._TABLE_PARAMS_CACHE[(id(p), "cpu")][1]) == n_base + 3
        orig_sa["__wc_ab_probe__"] = -0.0
        abilities.table(p, "cpu")
        assert len(abilities._TABLE_PARAMS_CACHE[(id(p), "cpu")][1]) == n_base + 4
        assert ta is not None
    finally:
        orig_sa.pop("__wc_ab_probe__", None)


def test_cuda_graph_static_ptrs_skip_and_invalidation(monkeypatch):
    p = load()
    SPEAR = "wh_main_emp_inf_spearmen_0"
    def mk_state(x0):
        return scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=x0, z=-40., b=0., general=True)]),
                                           2: dict(units=[dict(key=SPEAR, x=0., z=70., b=180., general=True)])})],
                              p, per_side=2)

    st1 = mk_state(0.0)
    st2 = mk_state(15.0)
    battle.prepare(st1, p)
    battle.prepare(st2, p)
    ord_ = orders.hold(st1.B, st1.N)
    # Mark only "x" as dirty; all other keys are clean (static relative to this mock step).
    orig_copy = torch.Tensor.copy_
    copied_ptrs = []

    def track_copy(self, src, *args, **kwargs):
        copied_ptrs.append((self.data_ptr(), src.data_ptr()))
        return orig_copy(self, src, *args, **kwargs)

    battle._CUDA_GRAPHS.clear()
    battle._CUDA_GRAPH_BAD.clear()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=91, wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None))
    monkeypatch.setattr(torch.cuda, "graph", lambda g, stream=None: contextlib.nullcontext())

    def mock_inner(s, o, pr, dt_):
        s.u["x"] = s.u["x"] + 1.0
        s.t = s.t + float(dt_)
        return s

    stats = {"replays": 0, "captures": 0, "fallbacks": 0, "errors": 0}
    st1_orig_side = st1.u["side"]
    st1_orig_men0 = st1.u["men0"]
    # Call 1: captures and populates static_ptrs
    battle._run_cuda_graph(mock_inner, st1, ord_, p, p.dt, cg_stats=stats)
    assert st1.u["side"] is st1_orig_side
    assert st1.u["men0"] is st1_orig_men0
    assert stats["captures"] == 1 and stats["replays"] == 1

    entry = next(iter(battle._CUDA_GRAPHS.values()))
    assert "static_ptrs" in entry
    assert "x" in entry["dirty_keys"]
    assert "side" in entry["clean_keys"]

    # Call 2: same State, no in-place mutations -> clean keys skipped!
    copied_ptrs.clear()
    monkeypatch.setattr(torch.Tensor, "copy_", track_copy)
    battle._run_cuda_graph(mock_inner, st1, ord_, p, p.dt, cg_stats=stats)
    n_call2 = len(copied_ptrs)
    in_side_ptr = entry["in_u"]["side"].data_ptr()
    assert all(dst != in_side_ptr for dst, _ in copied_ptrs)
    assert st1.u["side"] is st1_orig_side

    # Call 3: different State (st2) -> clean keys copied fresh!
    copied_ptrs.clear()
    battle._run_cuda_graph(mock_inner, st2, ord_, p, p.dt, cg_stats=stats)
    assert any(dst == in_side_ptr and src == st2.u["side"].data_ptr() for dst, src in copied_ptrs)
    assert len(copied_ptrs) > n_call2

    # Call 4: in-place mutation of a clean key in st2 -> _version changes -> re-copied!
    copied_ptrs.clear()
    st2.u["men0"].add_(0.0)
    battle._run_cuda_graph(mock_inner, st2, ord_, p, p.dt, cg_stats=stats)
    in_men0_ptr = entry["in_u"]["men0"].data_ptr()
    assert any(dst == in_men0_ptr for dst, _ in copied_ptrs)
    assert all(dst != in_side_ptr for dst, _ in copied_ptrs)

    # Call 5 (P1-1): inference_mode tensor must not crash on ._version, always copies, not stored in static_ptrs.
    st_inf = mk_state(5.0)
    battle.prepare(st_inf, p)
    with torch.inference_mode():
        st_inf.u["men0"] = torch.full_like(st_inf.u["men0"], 77.0)
    assert torch.is_inference(st_inf.u["men0"])
    copied_ptrs.clear()
    battle._run_cuda_graph(mock_inner, st_inf, ord_, p, p.dt, cg_stats=stats)
    assert any(dst == in_men0_ptr for dst, _ in copied_ptrs)
    assert "men0" not in entry["static_ptrs"]
    copied_ptrs.clear()
    battle._run_cuda_graph(mock_inner, st_inf, ord_, p, p.dt, cg_stats=stats)
    assert any(dst == in_men0_ptr for dst, _ in copied_ptrs)

    # P1-1: _is_cuda_graph_safe must reject inference_mode while allowing no_grad.
    fake_cuda = SimpleNamespace(
        device=torch.device("cuda"), has_artillery=False, has_magic=False,
        has_active_vortices=False, has_passable=False, u={},
    )
    with torch.no_grad():
        assert battle._is_cuda_graph_safe(fake_cuda, p) is True
    with torch.inference_mode():
        assert battle._is_cuda_graph_safe(fake_cuda, p) is False


def test_detour_need_gate_real_passable_map_parity():
    from net.common import parallel_rollout
    import inspect
    src = inspect.getsource(parallel_rollout.make_pool if hasattr(parallel_rollout, "make_pool") else parallel_rollout)
    assert '"has_passable"' in src and '"_passable_ver"' in src

    p = load()
    SPEAR = "wh_main_emp_inf_spearmen_0"
    # Pick a real passable map with blocked nodes
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    st_fast = scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=0., z=-120., b=0., general=True)]),
                                          2: dict(units=[dict(key=SPEAR, x=0., z=120., b=180., general=True)])})],
                             p, per_side=2)
    terrain.set_map(st_fast, mid)
    st_ref = st_fast.clone()
    battle.prepare(st_fast, p)
    battle.prepare(st_ref, p)

    ord_move = orders.hold(st_fast.B, st_fast.N)
    ord_move.kind[:, 0] = orders.MOVE
    ord_move.x[:, 0] = 0.0
    ord_move.z[:, 0] = 120.0
    ord_move.run[:, 0] = True

    ord_hold = orders.hold(st_fast.B, st_fast.N)

    plan_due_flags = []
    # Run 20 steps (10s): first 10 steps MOVE across/around real terrain, next 10 steps HOLD.
    for i in range(20):
        o = ord_move if i < 10 else ord_hold
        pd, ed = detour.due_flags(st_fast.u, st_fast.t, p, p.dt, ~st_fast.done,
                                  orders=o, has_magic=getattr(st_fast, "has_magic", True))
        plan_due_flags.append(pd)
        st_fast._detour_plan_due, st_fast._detour_escape_due = pd, ed
        battle.step(st_fast, o, p)
        # Reference: baseline due_flags WITHOUT orders (P1-5)
        st_ref._detour_plan_due, st_ref._detour_escape_due = detour.due_flags(
            st_ref.u, st_ref.t, p, p.dt, ~st_ref.done)
        battle.step(st_ref, o, p)
        for k in st_ref.u:
            _assert_bits(st_fast.u[k], st_ref.u[k], f"step {i} key {k}")
        _assert_bits(st_fast.t, st_ref.t, f"step {i} t")
        _assert_bits(st_fast.done, st_ref.done, f"step {i} done")

    # Whole-second steps (i even) should mostly NOT need replanning once route/hold is established.
    whole_sec_false = sum(1 for i, pd in enumerate(plan_due_flags) if i % 2 == 0 and not pd)
    assert whole_sec_false >= 6, f"Expected >=6 whole-second skips, got {whole_sec_false}: {plan_due_flags}"


def test_detour_p0_reform_target_shift_parity():
    """P0-1 regression: ksl_river_01, 2x spearmen at (-150,-120)/(-150,120), 2 MOVE steps to (-150,96.6),
    then at t=1.0 ATTACK target + target HOLD width=8 (reform.advance shifts target center z: 120 -> 120.8)."""
    p = load()
    SPEAR = "wh_main_emp_inf_spearmen_0"
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    st_fast = scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=-150., z=-120., b=0., general=True)]),
                                          2: dict(units=[dict(key=SPEAR, x=-150., z=120., b=180., general=True)])})],
                             p, per_side=2)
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

    for i in range(6):
        o = ord_mv if i < 2 else ord_atk
        pd, ed = detour.due_flags(st_fast.u, st_fast.t, p, p.dt, ~st_fast.done,
                                  orders=o, has_magic=getattr(st_fast, "has_magic", True))
        if i == 2:
            assert pd is True, "P0-1: must not skip plan() when ATTACK target starts width reform"
        st_fast._detour_plan_due, st_fast._detour_escape_due = pd, ed
        battle.step(st_fast, o, p)
        st_ref._detour_plan_due, st_ref._detour_escape_due = detour.due_flags(
            st_ref.u, st_ref.t, p, p.dt, ~st_ref.done)
        battle.step(st_ref, o, p)
        for k in st_ref.u:
            _assert_bits(st_fast.u[k], st_ref.u[k], f"P0-1 step {i} key {k}")
        _assert_bits(st_fast.t, st_ref.t, f"P0-1 step {i} t")
        _assert_bits(st_fast.done, st_ref.done, f"P0-1 step {i} done")

    # P0-1 extra: ATTACK on dead/hidden slot with width=8 becomes HOLD with width=8 in battle.step()
    st_f2 = scenario.build([dict(sides={1: dict(units=[dict(key=SPEAR, x=-150., z=-120., b=0., general=True)]),
                                        2: dict(units=[dict(key=SPEAR, x=-150., z=120., b=180., general=True)])})],
                           p, per_side=2)
    terrain.set_map(st_f2, mid)
    st_r2 = st_f2.clone()
    battle.prepare(st_f2, p)
    battle.prepare(st_r2, p)
    ord_dead_w = orders.hold(st_f2.B, st_f2.N)
    ord_dead_w.kind[:, 0] = orders.ATTACK
    ord_dead_w.target[:, 0] = 2
    ord_dead_w.run[:, 0] = True
    ord_dead_w.kind[:, 2] = orders.ATTACK
    ord_dead_w.target[:, 2] = 1  # empty/dead slot -> step() converts to HOLD + width=8
    ord_dead_w.width[:, 2] = 8.0
    for i in range(6):
        o = ord_mv if i < 2 else ord_dead_w
        pd, ed = detour.due_flags(st_f2.u, st_f2.t, p, p.dt, ~st_f2.done,
                                  orders=o, has_magic=getattr(st_f2, "has_magic", True))
        if i == 2:
            assert pd is True, "P0-1: must not skip plan() when target ATTACK(dead)+width converts to HOLD reform"
        st_f2._detour_plan_due, st_f2._detour_escape_due = pd, ed
        battle.step(st_f2, o, p)
        st_r2._detour_plan_due, st_r2._detour_escape_due = detour.due_flags(
            st_r2.u, st_r2.t, p, p.dt, ~st_r2.done)
        battle.step(st_r2, o, p)
        for k in st_r2.u:
            _assert_bits(st_f2.u[k], st_r2.u[k], f"P0-1 dead-atk step {i} key {k}")
        _assert_bits(st_f2.t, st_r2.t, f"P0-1 dead-atk step {i} t")
        _assert_bits(st_f2.done, st_r2.done, f"P0-1 dead-atk step {i} done")


def test_tactic_v4_k0_and_shootgrp_empty_guard():
    from net.tactic import net_v4, shootgrp as SG
    from net.operative import lower as LW

    # P2: Tacticians.fell uses float64 accumulator and tolerates missing _fell_t
    tac = LW.Tacticians(1, 4, 2, torch.device("cpu"))
    assert tac.fell == 0.0
    del tac._fell_t
    assert tac.fell == 0.0
    tac._fell_t = torch.tensor(float(1 << 24))
    tac._fell_t = tac._fell_t.to(torch.float64) + torch.tensor(1.0, dtype=torch.float64)
    assert tac.fell == float((1 << 24) + 1)

    # P2: apply_blast_stop safe on empty unit dim or tac.G == 0
    o0 = orders.hold(1, 0)
    assert SG.apply_blast_stop(o0, torch.zeros((1, 0, 1)), torch.zeros((1, 0, 1)),
                               torch.zeros((1, 0), dtype=torch.bool),
                               torch.zeros((1, 0), dtype=torch.bool)) is o0
    tac0 = LW.Tacticians(1, 4, 0, torch.device("cpu"))
    o1 = orders.hold(1, 4)
    assert SG.apply_blast_stop(o1, torch.zeros((1, 4, 1)), torch.zeros((1, 4, 1)),
                               torch.zeros((1, 4), dtype=torch.bool),
                               torch.zeros((1, 4), dtype=torch.bool), tac=tac0) is o1

    # P1-2: net_v4.py guards release/give by `if K > 0:`
    import inspect
    src_v4 = inspect.getsource(net_v4.TacticNet4)
    assert "if K > 0:" in src_v4 and "w.give(" in src_v4


def test_snap_passable_orders_compact_parity(monkeypatch):
    from net.operative import hybrid_runner as HR, nav as op_nav
    from net.unit import view as V

    nav = op_nav.load_nav_map("ksl_river_01")
    if nav is None or not nav.has_terrain or nav._b_arr is None or not (nav._b_arr > 0).any():
        pytest.skip("ksl_river_01 has no passable blocked cells")
    b_mask = nav._b_arr > 0
    edge = b_mask & (
        ~np.roll(b_mask, 1, axis=0) | ~np.roll(b_mask, -1, axis=0)
        | ~np.roll(b_mask, 1, axis=1) | ~np.roll(b_mask, -1, axis=1)
    )
    pts = np.argwhere(edge) if edge.any() else np.argwhere(b_mask)
    chosen = None
    for iz_c, ix_c in pts:
        cx_c = float(nav._bx0 + (ix_c + 0.5) * nav._bst)
        cz_c = float(nav._bz0 + (iz_c + 0.5) * nav._bst)
        if abs(cx_c) < 350.0 and abs(cz_c) < 350.0:
            chosen = (cx_c, cz_c)
            break
    if chosen is None:
        iz, ix = pts[len(pts) // 2]
        chosen = (float(nav._bx0 + (ix + 0.5) * nav._bst), float(nav._bz0 + (iz + 0.5) * nav._bst))
    bx, bz = chosen

    B, N = 2, 4
    raw_u = torch.zeros((B, N, len(V.I)), dtype=torch.float32)
    raw_u[..., V.I["x"]] = 0.0
    raw_u[..., V.I["z"]] = 0.0
    ar = {
        "x": torch.zeros((B, N)),
        "z": torch.zeros((B, N)),
        "b": torch.zeros((B, N)),
        "front": torch.full((B, N), 20.0),
        "depth": torch.full((B, N), 10.0),
    }
    live_u = torch.ones((B, N), dtype=torch.bool)

    # Case 1: all unblocked -> returns intended immediately without calling _snap_passable_gpu
    calls = []
    orig_gpu = HR._snap_passable_gpu

    def track_gpu(*args, **kwargs):
        calls.append(args[1].numel())
        return orig_gpu(*args, **kwargs)

    monkeypatch.setattr(HR, "_snap_passable_gpu", track_gpu)
    ord_ok = orders.hold(B, N)
    ord_ok.kind[:, 0] = orders.MOVE
    ord_ok.x[:, 0] = 0.0
    ord_ok.z[:, 0] = 0.0
    out_ok = HR.snap_passable_orders(ord_ok, raw_u, live_u, ar, [nav, nav])
    assert out_ok is ord_ok
    assert calls == []

    # Case 2: 1 blocked unit among 8 -> _snap_passable_gpu runs ONLY on 1 element and matches full-tensor call bit-for-bit
    ord_mix = orders.hold(B, N)
    ord_mix.kind[:, 0] = orders.MOVE
    ord_mix.x[:, 0] = 0.0
    ord_mix.z[:, 0] = 0.0
    ord_mix.kind[1, 2] = orders.MOVE
    ord_mix.x[1, 2] = bx
    ord_mix.z[1, 2] = bz
    out_compact = HR.snap_passable_orders(ord_mix, raw_u, live_u, ar, [nav, nav])
    assert calls == [1], f"Expected compact call with 1 element, got {calls}"

    blk_full = torch.zeros((B, N), dtype=torch.bool)
    blk_full[1, 2] = True
    ref_x, ref_z = orig_gpu(
        nav, ord_mix.x, ord_mix.z, raw_u[..., V.I["x"]], raw_u[..., V.I["z"]],
        ar["x"], ar["z"], ar["b"], ar["front"], ar["depth"], blk_full,
        r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0,
    )
    _assert_bits(out_compact.x, ref_x, "snap x")
    _assert_bits(out_compact.z, ref_z, "snap z")
    # Verify projected target matches nearest_passable / is passable at the exact snap radius.
    assert not bool(nav.is_blocked_pt_torch(
        out_compact.x[1, 2:3], out_compact.z[1, 2:3], r_m=6.0, margin=16.0).any())
