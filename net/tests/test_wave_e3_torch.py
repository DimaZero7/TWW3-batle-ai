"""CPU parity & Dynamo recompile-guard tests for Wave E3."""
from __future__ import annotations

import copy
import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.strategist import train_generic_strat as shared
from sim import artillery, battle, detour, orders, scenario, terrain
from sim.params import load


SPEAR = "wh_main_emp_inf_spearmen_0"
MORTAR = "wh_main_emp_art_mortar"
WARPFIRE = "wh2_main_skv_inf_warpfire_thrower"


def _assert_bits(a: torch.Tensor, b: torch.Tensor, msg: str = "") -> None:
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


def _assert_state_bits(st_a, st_b, msg: str = "") -> None:
    assert set(st_a.u.keys()) == set(st_b.u.keys()), f"{msg}: u keys differ"
    for k in sorted(st_b.u.keys()):
        _assert_bits(st_a.u[k], st_b.u[k], f"{msg} u[{k}]")
    for name in ("t", "attacker", "done", "winner", "lord_dead_s"):
        _assert_bits(getattr(st_a, name), getattr(st_b, name), f"{msg} {name}")


def _make_mixed_e3_state(p):
    """Mixed batch: mortar + warpfire + passable-map movement + an already-done frozen battle."""
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    specs = [
        # Battle 0: mortar shooting across river (art_fire_due transitions False -> True -> False)
        dict(sides={
            1: dict(units=[dict(key=MORTAR, x=0.0, z=-180.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=0.0, z=100.0, b=180.0, general=True)]),
        }),
        # Battle 1: warpfire + spearman maneuvering around passable obstacle
        dict(sides={
            1: dict(units=[dict(key=WARPFIRE, x=-150.0, z=-120.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=-150.0, z=120.0, b=180.0, general=True)]),
        }),
        # Battle 2: already finished (done=True) — must remain strictly frozen bit-for-bit!
        dict(sides={
            1: dict(units=[dict(key=SPEAR, x=20.0, z=-40.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=20.0, z=40.0, b=180.0, general=True)]),
        }),
    ]
    st = scenario.build(specs, p, per_side=2)
    terrain.set_map(st, mid)
    battle.prepare(st, p)
    st.done[2] = True
    return st


def test_configure_torch_runtime_sets_compile_threads_and_disables_duck_shape(monkeypatch):
    import torch._inductor.config as inductor_cfg
    import torch.fx.experimental._config as fx_exp_cfg

    orig_ct = inductor_cfg.compile_threads
    orig_ds = fx_exp_cfg.use_duck_shape
    orig_mfs = inductor_cfg.max_fusion_size
    orig_cache = inductor_cfg.fx_graph_cache
    try:
        # 1. Default without env var -> 4 and use_duck_shape=False
        monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
        monkeypatch.setattr(shared, "torch", SimpleNamespace(
            set_num_threads=lambda n: None,
            set_float32_matmul_precision=lambda m: None,
            device=lambda d: SimpleNamespace(type="cuda"),
        ))
        fx_exp_cfg.use_duck_shape = True
        inductor_cfg.compile_threads = 8
        shared.configure_torch_runtime("cuda", no_compile=False)
        assert inductor_cfg.compile_threads == 4
        assert fx_exp_cfg.use_duck_shape is False

        # 2. Respects explicit TORCHINDUCTOR_COMPILE_THREADS env var
        monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "2")
        inductor_cfg.compile_threads = 8
        fx_exp_cfg.use_duck_shape = True
        shared.configure_torch_runtime("cuda", no_compile=False)
        assert inductor_cfg.compile_threads == 2
        assert fx_exp_cfg.use_duck_shape is False
    finally:
        inductor_cfg.compile_threads = orig_ct
        fx_exp_cfg.use_duck_shape = orig_ds
        inductor_cfg.max_fusion_size = orig_mfs
        inductor_cfg.fx_graph_cache = orig_cache


def test_e3_dispatch_bit_exact_parity_across_all_due_combos():
    """Bit-exact 0.0 parity of Wave E3 non-CG dispatch path vs cg_mode inline path across all 16 due combos,
    a real landing mortar shell, _MECH_FLAGS flips, flat battles (no terr/pa_n), and frozen done=True."""
    import itertools

    p = copy.deepcopy(load())
    st_disp = _make_mixed_e3_state(p)
    # Arm a real mortar shell set to land on combo step (sh_s <= dt) so land() does NOT exit early on line 802.
    st_disp.u["sh_s"][0, 0] = float(p.dt)
    st_disp.u["sh_n"][0, 0] = 4.0
    st_disp.u["sh_x"][0, 0] = 0.0
    st_disp.u["sh_z"][0, 0] = 100.0
    st_disp.u["sh_wx"][0, 0] = 0.0
    st_disp.u["sh_wz"][0, 0] = 1.0
    st_disp.u["sh_d"][0, 0] = 280.0
    st_disp.u["sh_el"][0, 0] = 0.87
    st_disp.u["sh_r"][0, 0] = 20.0
    st_disp.u["sh_t"][0, 0] = 2.0
    st_cg = st_disp.clone()
    battle.prepare(st_cg, p)
    frozen_snap = {k: v[2].clone() for k, v in st_disp.u.items()}
    frozen_t = st_disp.t[2].clone()

    ord_ = orders.hold(st_disp.B, st_disp.N)
    ord_.kind[0, 0] = orders.ATTACK
    ord_.target[0, 0] = 2
    ord_.kind[1, 0] = orders.MOVE
    ord_.x[1, 0] = -150.0
    ord_.z[1, 0] = 96.6
    ord_.run[1, 0] = True

    combos = list(itertools.product((False, True), repeat=4))
    assert len(combos) == 16
    saw_landing_damage = False
    hp_init_tgt = float(st_disp.u["hp"][0, 2].item())
    for i, (pd, ed, hd, fd) in enumerate(combos):
        st_disp._detour_plan_due = pd
        st_disp._detour_escape_due = ed
        st_disp._art_holes_due = hd
        st_disp._art_fire_due = fd
        vars(st_disp).pop("_cg_mode", None)
        battle._step_body(st_disp, ord_, p, p.dt)

        st_cg._detour_plan_due = pd
        st_cg._detour_escape_due = ed
        st_cg._art_holes_due = hd
        st_cg._art_fire_due = fd
        st_cg._cg_mode = True
        battle._step_body(st_cg, ord_, p, p.dt)

        if float(st_disp.u["hp"][0, 2].item()) < hp_init_tgt:
            saw_landing_damage = True
        _assert_state_bits(st_disp, st_cg, f"combo {i} {(pd, ed, hd, fd)}")
        for k, ref_v in frozen_snap.items():
            _assert_bits(st_disp.u[k][2], ref_v, f"combo {i} frozen u[{k}]")
        _assert_bits(st_disp.t[2], frozen_t, f"combo {i} frozen t")
        assert bool(st_disp.done[2]) is True
    assert saw_landing_damage, "expected mortar shell to actually land and deal damage"

    # Flat battle (no terr / pa_n) with canonical flags forced True must have zero KeyError and 0.0 parity.
    st_flat = scenario.build([
        dict(sides={
            1: dict(units=[dict(key=SPEAR, x=0.0, z=-20.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=SPEAR, x=0.0, z=20.0, b=180.0, general=True)]),
        }),
    ], p, per_side=2)
    battle.prepare(st_flat, p)
    assert "terr" not in st_flat.u and "pa_n" not in st_flat.u
    st_flat_cg = st_flat.clone()
    battle.prepare(st_flat_cg, p)
    ord_f = orders.hold(st_flat.B, st_flat.N)
    ord_f.kind[:, 0] = orders.ATTACK
    ord_f.target[:, 0] = 2
    vars(st_flat).pop("_cg_mode", None)
    st_flat_cg._cg_mode = True
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        battle._step_body(st_flat, ord_f, p, p.dt)
    battle._step_body(st_flat_cg, ord_f, p, p.dt)
    _assert_state_bits(st_flat, st_flat_cg, "flat battle no terr/pa_n")

    # Flipping st.has_artillery / st.has_contact_fx / st.has_trees / st.has_passable False -> 0.0 parity (canon_mech=True).
    st_no_mech = st_flat.clone()
    battle.prepare(st_no_mech, p)
    st_no_mech_cg = st_no_mech.clone()
    battle.prepare(st_no_mech_cg, p)
    for flag in ("has_artillery", "has_contact_fx", "has_trees", "has_passable", "has_active_vortices", "has_abilities", "has_direct"):
        setattr(st_no_mech, flag, False)
        setattr(st_no_mech_cg, flag, False)
    vars(st_no_mech).pop("_cg_mode", None)
    st_no_mech_cg._cg_mode = True
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        battle._step_body(st_no_mech, ord_f, p, p.dt)
    battle._step_body(st_no_mech_cg, ord_f, p, p.dt)
    _assert_state_bits(st_no_mech, st_no_mech_cg, "all _MECH_FLAGS False parity")


def test_e3_steer_and_art_dispatch_keep_non_aliased_keys():
    """Verify steer_dispatch and _art_land_dispatch return fresh non-aliased tensors regardless of due flags."""
    p = copy.deepcopy(load())
    st = _make_mixed_e3_state(p)
    detour.add_escape_state(st.u)
    follow = torch.zeros_like(st.u["r"])
    follow[1, 0] = True
    front = torch.full_like(st.u["x"], 10.0)
    gx = torch.full_like(st.u["x"], -150.0)
    gz = torch.full_like(st.u["z"], 96.6)

    for pd, ed in ((False, False), (True, False), (False, True), (True, True)):
        u = {k: v.clone() for k, v in st.u.items()}
        before = dict(u)
        st._detour_plan_due, st._detour_escape_due = pd, ed
        detour.steer_dispatch(st, u, p, gx, gz, follow, front, p.dt, st.t, st.bounds)
        for k in (*detour.STATE, "es_x", "es_z"):
            assert u[k] is not before[k], f"steer_dispatch left {k} aliased for {(pd, ed)}"
            if pd is False and ed is False and k in ("es_x", "es_z", "pa_c", "pa_m", "pa_r", "pa_x", "pa_z", "pa_gx", "pa_gz", "pa_nf", "pa_sx", "pa_sz"):
                _assert_bits(u[k], before[k], f"steer_dispatch value {k}")

    art_firing = torch.zeros_like(st.u["r"])
    for fd, hd in ((False, False), (False, True), (True, False), (True, True)):
        u = {k: v.clone() for k, v in st.u.items()}
        before = dict(u)
        st._art_fire_due, st._art_holes_due = fd, hd
        out = battle._art_land_dispatch(st, u, p, p.dt, front, front, art_firing, False)
        assert len(out) == 7
        for k in battle._ART_ALIAS_KEYS:
            if k in before:
                assert u[k] is not before[k], f"_art_land_dispatch left {k} aliased for {(fd, hd)}"


def test_e3_zero_step_body_recompiles_across_due_combos():
    """With Dynamo backend='eager' (no C++ needed on CPU), switching all 16 (art_fire_due, art_holes_due,
    plan_due, escape_due) combos AND flipping all 7 Stage 3 _MECH_FLAGS at fixed B must trigger 0 recompilations
    of _step_body, steer, or resume graphs."""
    import itertools
    import logging
    import torch.fx.experimental._config as fx_exp_cfg

    p = copy.deepcopy(load())
    st = _make_mixed_e3_state(p)
    battle.prepare(st, p)
    battle._prepare_compiled_caches(st, p, p.dt)
    ord_ = orders.hold(st.B, st.N)
    ord_.kind[0, 0] = orders.ATTACK
    ord_.target[0, 0] = 2
    ord_.kind[1, 0] = orders.MOVE
    ord_.x[1, 0] = -150.0
    ord_.z[1, 0] = 96.6
    ord_.run[1, 0] = True

    orig_ds = fx_exp_cfg.use_duck_shape
    recompiles = []
    rec_logger = logging.getLogger("torch._dynamo.guards.__recompiles")
    try:
        fx_exp_cfg.use_duck_shape = False
        torch.compiler.reset()
        compiled_step = torch.compile(battle._step_body, backend="eager")

        class _Cap(logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                if "Recompiling function" in msg and ("_step_body" in msg or "steer" in msg):
                    recompiles.append(msg)

        cap = _Cap()
        orig_level = rec_logger.level
        rec_logger.addHandler(cap)
        rec_logger.setLevel(logging.DEBUG)
        try:
            st_ref = st.clone()
            battle.prepare(st_ref, p)
            combos = list(itertools.product((False, True), repeat=4))
            for idx, (fd, hd, pd, ed) in enumerate(combos):
                st._art_fire_due = fd
                st._art_holes_due = hd
                st._detour_plan_due = pd
                st._detour_escape_due = ed
                vars(st).pop("_cg_mode", None)
                compiled_step(st, ord_, p, p.dt)

                st_ref._art_fire_due = fd
                st_ref._art_holes_due = hd
                st_ref._detour_plan_due = pd
                st_ref._detour_escape_due = ed
                vars(st_ref).pop("_cg_mode", None)
                battle._step_body(st_ref, ord_, p, p.dt)
                _assert_state_bits(st, st_ref, f"compiled eager step {idx} {(fd, hd, pd, ed)}")

            # Now flip ALL 7 Stage 3 _MECH_FLAGS True -> False -> True at the same B (matching compaction):
            # Clear Battle 0's active artillery/art_s before setting has_artillery=False (as real prepare() guarantees).
            for s_ in (st, st_ref):
                for k_ in ("eng0", "sh_left", "hole_m", "lie_p"):
                    if k_ in s_.u:
                        s_.u[k_].zero_()
                if "rd" in s_.u:
                    s_.u["rd"].zero_()
                if "sh_s" in s_.u:
                    s_.u["sh_s"].fill_(-1.0)
                for k_ in ("art_s", "artd_s"):
                    if k_ in s_.u:
                        s_.u[k_].fill_(1e6)
            mech_flags = ("has_artillery", "has_contact_fx", "has_trees", "has_passable",
                          "has_active_vortices", "has_abilities", "has_direct")
            for flag in mech_flags:
                if flag == "has_passable":
                    # Real prepare() only sets has_passable=False when no battle sits on a passable map.
                    for s_ in (st, st_ref):
                        if "terr" in s_.u:
                            s_.u["terr"].fill_(-1)
                        for k_ in ("pa_c", "pa_n", "es_on", "es_hold"):
                            if k_ in s_.u:
                                s_.u[k_].zero_()
                        if "es_rt" in s_.u:
                            s_.u["es_rt"].fill_(-1e9)
                setattr(st, flag, False)
                setattr(st_ref, flag, False)
                compiled_step(st, ord_, p, p.dt)
                battle._step_body(st_ref, ord_, p, p.dt)
                _assert_state_bits(st, st_ref, f"mech flag False: {flag}")
            for flag in mech_flags:
                setattr(st, flag, True)
                setattr(st_ref, flag, True)
            compiled_step(st, ord_, p, p.dt)
            battle._step_body(st_ref, ord_, p, p.dt)
            _assert_state_bits(st, st_ref, "mech flags restored True")
        finally:
            rec_logger.removeHandler(cap)
            rec_logger.setLevel(orig_level)
    finally:
        fx_exp_cfg.use_duck_shape = orig_ds
        torch.compiler.reset()

    assert recompiles == [], "Unexpected Dynamo recompilations across due & _MECH_FLAGS combos:\n" + "\n".join(recompiles)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_e3_cuda_stepper_parity_and_zero_recompiles():
    """Verify public battle.stepper('cuda', compile=True, cuda_graph=False) vs battle.step on CUDA."""
    import logging

    p = copy.deepcopy(load())
    st_cpu = _make_mixed_e3_state(p)
    from sim import state as _S
    st_c = _S.State(
        {k: v.to("cuda") for k, v in st_cpu.u.items()},
        st_cpu.t.to("cuda"), st_cpu.attacker.to("cuda"), st_cpu.done.to("cuda"),
        st_cpu.winner.to("cuda"), st_cpu.lord_dead_s.to("cuda"),
        st_cpu.bounds, [list(r) for r in st_cpu.keys], copy.deepcopy(st_cpu.cfg),
    )
    st_e = st_c.clone()
    battle.prepare(st_c, p)
    battle.prepare(st_e, p)
    ord_ = orders.hold(st_c.B, st_c.N, device="cuda")
    ord_.kind[0, 0] = orders.ATTACK
    ord_.target[0, 0] = 2
    ord_.kind[1, 0] = orders.MOVE
    ord_.x[1, 0] = -150.0
    ord_.z[1, 0] = 96.6
    ord_.run[1, 0] = True

    c_step = battle.stepper("cuda", compile=True, cuda_graph=False)
    # Warmup step compiles canonical graph once.
    c_step(st_c, ord_, p)
    battle.step(st_e, ord_, p)

    recompiles = []
    rec_logger = logging.getLogger("torch._dynamo.guards.__recompiles")

    class _Cap(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "Recompiling function" in msg and ("_step_body" in msg or "steer" in msg):
                recompiles.append(msg)

    cap = _Cap()
    orig_level = rec_logger.level
    rec_logger.addHandler(cap)
    rec_logger.setLevel(logging.DEBUG)
    max_abs = 0.0
    try:
        mech_flags = ("has_artillery", "has_contact_fx", "has_trees", "has_passable",
                      "has_active_vortices", "has_abilities", "has_direct")
        for i in range(16):
            if i == 8:
                for s_ in (st_c, st_e):
                    for k_ in ("eng0", "sh_left", "hole_m", "lie_p"):
                        if k_ in s_.u:
                            s_.u[k_].zero_()
                    if "rd" in s_.u:
                        s_.u["rd"].zero_()
                    if "sh_s" in s_.u:
                        s_.u["sh_s"].fill_(-1.0)
                    for k_ in ("art_s", "artd_s"):
                        if k_ in s_.u:
                            s_.u[k_].fill_(1e6)
                    if "terr" in s_.u:
                        s_.u["terr"].fill_(-1)
                    for k_ in ("pa_c", "pa_n", "es_on", "es_hold"):
                        if k_ in s_.u:
                            s_.u[k_].zero_()
                    if "es_rt" in s_.u:
                        s_.u["es_rt"].fill_(-1e9)
                for fl in mech_flags:
                    setattr(st_c, fl, False)
                    setattr(st_e, fl, False)
            c_step(st_c, ord_, p)
            battle.step(st_e, ord_, p)
            for k in sorted(st_e.u):
                a, b = st_c.u[k], st_e.u[k]
                if a.is_floating_point():
                    d = float((a - b).abs().max().item())
                    max_abs = max(max_abs, d)
                    assert d <= 5e-5, f"step {i} u[{k}] max_abs={d}"
                else:
                    assert torch.equal(a, b), f"step {i} u[{k}] int/bool mismatch"
    finally:
        rec_logger.removeHandler(cap)
        rec_logger.setLevel(orig_level)

    print(f"CUDA_E3_MAX_ABS_DIFF={max_abs:.3e} RECOMPILES={len(recompiles)}", flush=True)
    assert recompiles == [], "\n".join(recompiles)
