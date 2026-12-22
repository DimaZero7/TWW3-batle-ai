"""CPU parity & behavioral tests for Wave E1 (RAM cap, virtual B, deep tail compaction, pure-tensor detour escape)."""
from __future__ import annotations

import copy
import inspect
import math
import os
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.common import hybrid_snapshot as HS
from net.common import parallel_rollout as PR
from net.common import train_spr_v2 as spr
from net.matchup import duel as DU
from net.operative import train_operative_s3 as s3
from net.operative import train_operative_v2 as v2
from net.strategist import train_generic_strat as shared
from net.tactic import train_tactic_v4 as TV4_TR
from sim import battle, detour, ground, orders, scenario, state as S, terrain
from sim.params import load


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


def _assert_state_bits(st_a: S.State, st_b: S.State, msg: str = "") -> None:
    assert set(st_a.u.keys()) == set(st_b.u.keys()), f"{msg}: u keys differ"
    for k in sorted(st_b.u.keys()):
        _assert_bits(st_a.u[k], st_b.u[k], f"{msg} u[{k}]")
    for name in ("t", "attacker", "done", "winner", "lord_dead_s"):
        _assert_bits(getattr(st_a, name), getattr(st_b, name), f"{msg} {name}")


def _reference_escape_on(u, ec, params, gx, gz, follow, dt, clock=None, bounds=None, *, on_pass=None):
    """Exact pre-E1 eager reference of detour._escape_on with the `if bool(new.any()):` branch."""
    cfg = detour.cfg_of(params)
    x, z = u["x"], u["z"]
    elig, routers, bounds, had_h, on, hold = detour._escape_prelude(
        u, ec, params, gx, gz, follow, dt, clock, bounds, on_pass=on_pass)
    if clock is not None:
        ref = (u["es_rt"] - (clock[:, None] - float(dt))).abs() < 0.25 * float(dt)
    else:
        ref = u["es_rt"] > -1e8
        u["es_rt"] = torch.full_like(u["es_rt"], -1e9)
    on = on & ~ref
    new = ref & elig & ~hold
    if bool(new.any()):
        ask = new & follow
        better = u["es_best"] < u["es_ref"] - float(ec["improve_m"])
        u["es_ref"] = torch.where(ask & better, u["es_best"], u["es_ref"])
        u["es_n"] = torch.where(ask, torch.where(better, torch.zeros_like(u["es_n"]), u["es_n"] + 1), u["es_n"])
        stop = ask & (u["es_n"] >= float(ec["fruitless_n"]))
        u["es_hold"] = u["es_hold"] | stop
        hold = hold | stop
        new = new & ~stop
        H, S_, m = int(ec["heads"]), int(ec["sub"]), float(ec["m"])
        ang = torch.arange(H, device=x.device, dtype=x.dtype) * (2 * math.pi / H)
        ux, uz = torch.sin(ang), torch.cos(ang)
        t = torch.arange(1, S_ + 1, device=x.device, dtype=x.dtype) * (m / S_)
        sx = x[:, :, None, None] + ux[None, None, :, None] * t[None, None, None, :]
        sz = z[:, :, None, None] + uz[None, None, :, None] * t[None, None, None, :]
        rt = routers[:, :, None, None].expand_as(sx)
        free = ~ground.blocked(u, sx, sz) & detour._in_field(u, sx, sz, float(ec["margin_m"]), rt, bounds)
        ok = free.all(3) & new[:, :, None]
        ex, ez = sx[..., -1], sz[..., -1]
        wx, wz = (gx - x)[:, :, None], (gz - z)[:, :, None]
        wn = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
        along = (ux[None, None, :] * wx + uz[None, None, :] * wz) / wn
        clr = detour.clear_here(u, ex, ez, cfg).clamp(max=float(ec["clear_cap_m"]))
        keep = ux[None, None, :] * u["es_dx"][:, :, None] + uz[None, None, :] * u["es_dz"][:, :, None]
        score = torch.where(ok, along + float(ec["clear_w"]) * clr + float(ec["keep_w"]) * keep,
                            torch.full_like(along, -1e9))
        k = score.argmax(2, keepdim=True)
        got = ok.any(2)
        u["es_x"] = torch.where(got, ex.gather(2, k).squeeze(2), u["es_x"])
        u["es_z"] = torch.where(got, ez.gather(2, k).squeeze(2), u["es_z"])
        u["es_t"] = torch.where(got, torch.zeros_like(u["es_t"]), u["es_t"])
        start = got & ~had_h
        u["es_dx"] = torch.where(start, ux[k.squeeze(2)], u["es_dx"])
        u["es_dz"] = torch.where(start, uz[k.squeeze(2)], u["es_dz"])
        u["es_ht"] = torch.where(start, torch.zeros_like(u["es_ht"]), u["es_ht"])
        on = torch.where(new, got, on)
    return detour._escape_finish(u, elig, on, hold, dt)


def test_compile_threads_default_is_2(monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    src = inspect.getsource(shared.configure_torch_runtime)
    assert 'setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")' in src


def test_resolve_compile_buckets_caps_joint_at_32_96():
    # joint_val_train=True with val=32 and val=64 both cap strictly at [32, 96], stepper_b=96.
    b32, s32 = shared._resolve_compile_buckets(
        96, {32}, joint_val_train=True, n_val_chunks=1, mixed_val=True,
    )
    assert b32 == [32, 96] and s32 == 96

    b64, s64 = shared._resolve_compile_buckets(
        96, {64}, joint_val_train=True, n_val_chunks=1, mixed_val=True,
    )
    assert b64 == [32, 96] and s64 == 96

    # Smaller compile_b stays <= 2 physical buckets, never compile_b + val_b.
    b_small, s_small = shared._resolve_compile_buckets(
        48, {16}, joint_val_train=True, n_val_chunks=1, mixed_val=True,
    )
    assert b_small == [16, 48] and s_small == 48


def test_should_compact_deep_policy_tail_and_virtual_b():
    step = SimpleNamespace(
        buckets=(32, 96),
        select_bucket=lambda b: 32 if b <= 32 else (96 if b <= 96 else (_ for _ in ()).throw(ValueError(b))),
    )
    # Virtual B=128 > max(buckets)=96 must never crash select_bucket.
    assert shared._should_compact(128, 65, step) is False
    assert shared._should_compact(128, 64, step) is True
    assert shared._should_compact(160, 80, step) is True
    # Standard bucket 96 -> 32
    assert shared._should_compact(96, 48, step) is False
    assert shared._should_compact(96, 32, step) is True
    # Deep policy tail compaction 32 -> 16 -> 8 -> 4, never below 4.
    assert shared._should_compact(32, 17, step) is False
    assert shared._should_compact(32, 16, step) is True
    assert shared._should_compact(16, 9, step) is False
    assert shared._should_compact(16, 8, step) is True
    assert shared._should_compact(8, 5, step) is False
    assert shared._should_compact(8, 4, step) is True
    assert shared._should_compact(4, 2, step) is False
    assert shared._should_compact(4, 1, step) is False
    assert shared._should_compact(32, 3, step) is False


def _make_mixed_map_state(total_b: int, p):
    spear = "wh_main_emp_inf_spearmen_0"
    mortar = "wh_main_emp_art_mortar"
    m0 = terrain.load_npz("sim/maps/ksl_plains_01/heights.npz")
    m1 = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    specs = []
    for i in range(total_b):
        has_art = (i % 5 == 0)
        u1 = [dict(key=mortar if has_art else spear, x=-10.0 + (i % 7), z=-120.0, b=0.0, general=True)]
        u2 = [dict(key=spear, x=5.0 - (i % 5), z=110.0, b=180.0, general=True)]
        specs.append(dict(sides={1: dict(units=u1), 2: dict(units=u2)}))
    st = scenario.build(specs, p, per_side=2)
    terrain.set_map(st, m0, battles=list(range(0, total_b, 2)))
    terrain.set_map(st, m1, battles=list(range(1, total_b, 2)))
    battle.prepare(st, p)
    return st


@pytest.mark.parametrize("total_b,expected_calls", [
    (128, [96, 32]),
    (160, [96, 96]),
])
def test_fixed_stepper_virtual_b_bit_exact_mixed_maps(total_b, expected_calls):
    p = copy.deepcopy(load())
    st_virt = _make_mixed_map_state(total_b, p)
    st_ref = st_virt.clone()

    seen_bs = []

    def spy_step(st, ord_, params):
        seen_bs.append(st.B)
        return battle.step(st, ord_, params)

    vstep = PR.fixed_stepper(spy_step, 96, buckets=(32, 96))

    ord_ = orders.hold(total_b, st_virt.N)
    ord_.kind[:, 0] = orders.ATTACK
    ord_.target[:, 0] = 2
    ord_.kind[:, 2] = orders.MOVE
    ord_.x[:, 2] = -20.0
    ord_.z[:, 2] = 60.0

    for step_i in range(6):
        seen_bs.clear()
        vstep(st_virt, ord_, p)
        assert seen_bs == expected_calls, f"step {step_i}: expected physical buckets {expected_calls}, got {seen_bs}"
        battle.step(st_ref, ord_, p)
        _assert_state_bits(st_virt, st_ref, f"virtual B={total_b} step {step_i}")
        # Verify external mutation on `st` propagates into cached virtual slices on next step.
        if step_i == 2:
            st_virt.u["hp"][:, 0] *= 0.9
            st_ref.u["hp"][:, 0] *= 0.9

    # Calling reset() releases virtual caches cleanly and subsequent steps remain bit-exact.
    vstep.reset()
    seen_bs.clear()
    vstep(st_virt, ord_, p)
    assert seen_bs == expected_calls
    battle.step(st_ref, ord_, p)
    _assert_state_bits(st_virt, st_ref, f"virtual B={total_b} after reset")


def test_parallel_rollout_stepper_forwards_cuda_graph(monkeypatch):
    seen = {}

    def fake_battle_stepper(device, compile=None, cuda_graph=False):
        seen["device"] = device
        seen["compile"] = compile
        seen["cuda_graph"] = cuda_graph
        return lambda st, o, p: st

    monkeypatch.setattr(battle, "stepper", fake_battle_stepper)
    monkeypatch.setattr(PR, "_worker_steppers", None)
    # On CPU (use=False), battle.stepper is called cleanly with compile=False.
    fn = PR.stepper("cpu", False, 96, buckets=(32, 96), cuda_graph=True)
    assert callable(fn)
    assert seen["compile"] is False
    # On CUDA path (no_compile=False, device="cuda"), cuda_graph=True is forwarded cleanly.
    seen.clear()
    monkeypatch.setattr(PR, "torch", SimpleNamespace(device=lambda d: SimpleNamespace(type="cuda")))
    fn_cg = PR.stepper("cuda", False, 96, buckets=(32, 96), cuda_graph=True)
    assert callable(fn_cg)
    assert seen["compile"] is True
    assert seen["cuda_graph"] is True
    assert "cuda_graph" in inspect.signature(PR.stepper).parameters


def test_deep_policy_tail_compaction_exact_parity():
    def run_case(*, allow_deep: bool):
        b = 32
        n = 4
        u = {
            "side": torch.tensor([[1, 1, 2, 2]] * b, dtype=torch.long),
            "cost": torch.tensor([[100.0, 200.0, 150.0, 150.0]] * b, dtype=torch.float32),
            "men": torch.tensor([[100.0, 100.0, 100.0, 100.0]] * b, dtype=torch.float32),
            "men0": torch.tensor([[100.0, 100.0, 100.0, 100.0]] * b, dtype=torch.float32),
            "hp": torch.ones((b, n), dtype=torch.float32),
            "gone": torch.zeros((b, n), dtype=torch.bool),
            "r": torch.zeros((b, n), dtype=torch.bool),
        }
        for i in range(b):
            u["cost"][i, 0] = 100.0 + i
        st = S.State(
            u, torch.zeros(b), torch.ones(b, dtype=torch.long),
            torch.zeros(b, dtype=torch.bool), torch.zeros(b, dtype=torch.long),
            torch.full((b,), -1.0), 500.0, [[] for _ in range(b)], {},
        )
        st_root = S.State({k: v.clone() for k, v in u.items()}, st.t.clone(), st.attacker.clone(),
                          st.done.clone(), st.winner.clone(), st.lord_dead_s.clone(),
                          st.bounds, [[] for _ in range(b)], {})

        def make_roll(cur_st, cur_root, cur_term, cur_stall, cur_sec):
            roll = SimpleNamespace(
                B=cur_st.B, N=n, device="cpu", st=cur_st, st_root=cur_root, P=SimpleNamespace(sim={}),
                greedy_op=True, greedy_tac=True, en_scripts=["ai_train"] * cur_st.B,
                sec=cur_sec, poll_every=1, disable_stall_termination=False,
                parcel_errors=0, contract_errors=0,
                stalled=cur_stall,
                term_paid=cur_term["paid"], term_win=cur_term["win"],
                term_loss=cur_term["loss"], term_stall=cur_term["stall"],
                term_trade=cur_term["trade"],
                _root_trade_cache=cur_term["rtc"],
            )
            roll.trade_score = lambda cur=None: v2.BR.trade_score(
                roll.st if cur is None else cur, root_score=roll._root_trade_cache)

            def _gather(idx_list):
                idx = torch.tensor(list(idx_list), dtype=torch.long)
                ns = v2.BR._slice_state(roll.st, idx_list)
                nr = v2.BR._slice_state(roll.st_root, idx_list)
                nt = {
                    "paid": roll.term_paid[idx].clone(),
                    "win": roll.term_win[idx].clone(),
                    "loss": roll.term_loss[idx].clone(),
                    "stall": roll.term_stall[idx].clone(),
                    "trade": roll.term_trade[idx].clone(),
                    "rtc": roll._root_trade_cache[idx].clone(),
                }
                return make_roll(ns, nr, nt, roll.stalled[idx].clone(), roll.sec)

            def _finalize(*, timeout_on_horizon=True, **_):
                fin_end, _, _ = v2.OP_T._battle_done_and_winner(roll.st)
                cur_trade = roll.trade_score()
                done_end = fin_end | roll.stalled
                at_limit = roll.st.done | timeout_on_horizon
                return {
                    "trade": torch.where(roll.term_paid, roll.term_trade, cur_trade),
                    "stall": torch.where(roll.term_paid, roll.term_stall, roll.stalled & ~fin_end),
                    "timeout": at_limit & ~roll.term_paid & ~done_end,
                }

            def _step_second(step_fn):
                fin_now, win_now, loss_now = v2.OP_T._battle_done_and_winner(roll.st)
                done_eff = roll.term_paid | fin_now | roll.stalled
                just_fin = done_eff & ~roll.term_paid
                cur_trade = roll.trade_score()
                roll.term_win = torch.where(just_fin, win_now, roll.term_win)
                roll.term_loss = torch.where(just_fin, loss_now, roll.term_loss)
                roll.term_stall = torch.where(just_fin, roll.stalled & ~fin_now, roll.term_stall)
                roll.term_trade = torch.where(just_fin, cur_trade, roll.term_trade)
                roll.term_paid = roll.term_paid | just_fin
                step_fn(roll)
                roll.sec += 1

            roll.gather = _gather
            roll.finalize_outcome = _finalize
            roll.step_second = _step_second
            return roll

        term0 = {
            "paid": torch.zeros(b, dtype=torch.bool),
            "win": torch.zeros(b, dtype=torch.bool),
            "loss": torch.zeros(b, dtype=torch.bool),
            "stall": torch.zeros(b, dtype=torch.bool),
            "trade": torch.zeros(b, dtype=torch.float32),
            "rtc": v2.BR.trade_score(st_root),
        }
        roll = make_roll(st, st_root, term0, torch.zeros(b, dtype=torch.bool), 0)
        trk = HS.CampaignTracker(roll, disable_stall_termination=False)
        sizes_seen = []

        def step_fn(r):
            sizes_seen.append(r.B)
            s = r.sec + 1
            for i in range(r.B):
                if r.term_paid[i] or r.st.done[i]:
                    continue
                tag = int(round(float(r.st.u["cost"][i, 0]))) - 100
                r.st.u["hp"][i, 2] = max(0.05, float(r.st.u["hp"][i, 2]) - 0.005)
                # Kill battles in stages so live goes 32 -> 16 -> 8 -> 4 -> 2!
                if (tag >= 16 and s == 10) or (tag >= 8 and s == 25) or (tag >= 4 and s == 40) or (tag >= 2 and s == 55):
                    r.st.u["gone"][i, 2:] = True
                    r.st.done[i] = True

        step_fn.buckets = (32, 96)
        step_fn.select_bucket = lambda x: 32 if x <= 32 else 96

        rt = object.__new__(shared.Runtime)
        rt.step = step_fn
        # observe=lambda... disables compaction cleanly for the uncompacted reference run.
        obs = None if allow_deep else (lambda r, t: None)
        u_term = rt.advance(roll, trk, 75, terminal=True, observe=obs)
        return u_term, trk.frozen, sizes_seen

    u_ref, fr_ref, sizes_ref = run_case(allow_deep=False)
    u_cmp, fr_cmp, sizes_cmp = run_case(allow_deep=True)
    assert bool(fr_ref.all()) and bool(fr_cmp.all())
    assert set(sizes_ref) == {32}
    # Must compact strictly 32 -> 16 -> 8 -> 4 and NEVER below 4.
    assert set(sizes_cmp) == {32, 16, 8, 4}, f"unexpected compacted sizes: {sorted(set(sizes_cmp))}"
    _assert_bits(u_cmp, u_ref, "deep tail compaction u_term")


def test_detour_escape_on_pure_tensor_and_cg_safe():
    # Verify no @_eager decorator and no bool(new.any()) host sync.
    src = inspect.getsource(detour._escape_on)
    assert "bool(new.any())" not in src
    assert "@_eager" not in src

    p = load()
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    ec = detour.escape_of(detour.cfg_of(p))
    assert ec is not None

    # CG safety: detour_escape_due=True must NOT block CUDA Graph, detour_plan_due=True MUST still block.
    fake_st = SimpleNamespace(
        device=torch.device("cuda"),
        has_magic=False,
        has_artillery=False,
        has_active_vortices=False,
        has_passable=True,
        _detour_plan_due=False,
        _detour_escape_due=True,
        u={"pa_n": torch.zeros((1, 1))},
    )
    assert battle._is_cuda_graph_safe(fake_st, p) is True
    fake_st._detour_plan_due = True
    assert battle._is_cuda_graph_safe(fake_st, p) is False

    # Build a real passable-map state for bit-exact parity of _escape_on vs pre-E1 eager reference.
    spear = "wh_main_emp_inf_spearmen_0"
    st = scenario.build([
        dict(sides={
            1: dict(units=[dict(key=spear, x=-150.0, z=-120.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=spear, x=-150.0, z=120.0, b=180.0, general=True)]),
        }),
        dict(sides={
            1: dict(units=[dict(key=spear, x=0.0, z=-50.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=spear, x=0.0, z=50.0, b=180.0, general=True)]),
        }),
    ], p, per_side=2)
    terrain.set_map(st, mid)
    battle.prepare(st, p)
    detour.add_escape_state(st.u)

    def _clone_u(u):
        return {k: v.clone() for k, v in u.items()}

    gx = torch.full_like(st.u["x"], -150.0)
    gz = torch.full_like(st.u["z"], 120.0)
    follow = torch.zeros_like(st.u["x"], dtype=torch.bool)
    follow[:, 0] = True
    clock = torch.tensor([1.0, 1.0], dtype=st.u["x"].dtype)

    # Case A: new is all-False (es_rt = -1e9) -> exact 0.0 bit-for-bit parity, zero .item() / .tolist() syncs.
    u_a = _clone_u(st.u)
    u_b = _clone_u(st.u)
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    with patch.object(torch.Tensor, "item", lambda self: (_ for _ in ()).throw(AssertionError("host sync"))), \
         patch.object(torch.Tensor, "tolist", lambda self: (_ for _ in ()).throw(AssertionError("host sync"))):
        on_a, hold_a = detour._escape_on(u_a, ec, p, gx, gz, follow, p.dt, clock, st.bounds)
    on_b, hold_b = _reference_escape_on(u_b, ec, p, gx, gz, follow, p.dt, clock, st.bounds)
    _assert_bits(on_a, on_b, "escape all-false on")
    _assert_bits(hold_a, hold_b, "escape all-false hold")
    for k in u_b:
        _assert_bits(u_a[k], u_b[k], f"escape all-false u[{k}]")

    # Case B: unit triggers escape AND repeated fruitless escapes hit fruitless_n -> es_hold=True.
    u_a = _clone_u(st.u)
    u_b = _clone_u(st.u)
    saw_on = False
    saw_hold = False
    for step_i in range(int(ec["fruitless_n"]) + 3):
        clk = torch.full((2,), 1.0 + step_i * float(p.dt), dtype=u_a["x"].dtype)
        # Refuse previous step on unit 0 of battle 0 continuously without improving distance.
        u_a["es_rt"][0, 0] = clk[0] - float(p.dt)
        u_b["es_rt"][0, 0] = clk[0] - float(p.dt)
        on_a, hold_a = detour._escape_on(u_a, ec, p, gx, gz, follow, p.dt, clk, st.bounds)
        on_b, hold_b = _reference_escape_on(u_b, ec, p, gx, gz, follow, p.dt, clk, st.bounds)
        saw_on = saw_on or bool(on_a[0, 0])
        saw_hold = saw_hold or bool(hold_a[0, 0])
        _assert_bits(on_a, on_b, f"escape step {step_i} on")
        _assert_bits(hold_a, hold_b, f"escape step {step_i} hold")
        for k in u_b:
            _assert_bits(u_a[k], u_b[k], f"escape step {step_i} u[{k}]")
    assert saw_on, "expected unit to trigger escape"
    assert saw_hold, "expected fruitless escapes to trigger es_hold"


def test_replay_epochs_drops_start_keeps_legacy_and_collect_o2():
    # Minimal mock verifying bank["start"] is popped while legacy & collect_o2 remain.
    bank = {
        "mask": torch.tensor([True]),
        "inputs": {},
        "ctx": None,
        "order": None,
        "act": {},
        "stage3": {"atomic": torch.tensor([0])},
        "utility": torch.tensor([[0.0, 1.0]]),
        "destroy": torch.tensor([True]),
        "trend": torch.zeros((1, 6)),
        "behavior_lp": torch.zeros(2),
        "behavior_atomic_lp": torch.zeros((2, 4)),
        "records": [],
    }
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    dummy_model = SimpleNamespace(parameters=lambda: iter([dummy_param]))
    rt = SimpleNamespace(
        args=SimpleNamespace(
            kl_mode="max", atomic_ce_weight=0.0, bf16_nets=False, coord_has_adapter=True,
            kl_cap=0.1, s3_kl_cap=0.15, replay_epochs=1, device="cpu", min_u_spread=0.0,
            anchor_kl_coef=0.0, s3_anchor_kl_coef=0.0,
        ),
        op=dummy_model,
        tac=dummy_model,
    )
    fake_kl = [("atomic", torch.zeros((2, 4)), torch.ones(2, dtype=torch.bool))]

    def fake_replay(model, b, **kw):
        return {"kl_steps": fake_kl, "trend": torch.zeros((2, 6))}

    with patch.object(s3, "replay", side_effect=fake_replay), \
         patch.object(shared, "gated_step", return_value=True):
        acc = s3.replay_epochs(rt, None, dummy_model, [bank])
    assert acc == 1
    assert "start" not in bank
    assert "legacy" in bank
    assert "collect_o2" in bank


def test_attach_val_parcel_audit_filters_train_rows():
    checked_bis = []
    audited_masks = []
    fake_parcel = s3.v2.HS.PC.Parcel(
        bi=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        mine=torch.ones((4, 2), dtype=torch.bool),
        target=torch.zeros((4, 2), dtype=torch.bool),
        cx=torch.zeros(4),
        cz=torch.zeros(4),
        sin=torch.zeros(4),
        cos=torch.ones(4),
        line=torch.ones(4, dtype=torch.bool),
        group=torch.arange(4, dtype=torch.long),
    )

    class _FakeEngine:
        stage3_intent = True
        audit_errors = 0
        contract_errors = 0
        keep_drift_episodes = 0
        audit_issues = []

        def record_audit(self, raw, field, *, is_t0, live_mask):
            audited_masks.append((is_t0, live_mask.tolist()))

    def _fake_ensure(raw, done_eff):
        roll.axes = object()

    class _FakeRoll:
        pass

    roll = _FakeRoll()
    roll.axes = None
    roll.sec = 15
    roll.last_done_eff = torch.tensor([False, False, False, True])
    roll.parcels = 0
    roll.parcel_errors = 0
    roll.audit_errors = 0
    roll.contract_errors = 0
    roll.keep_drift_episodes = 0
    roll.audit_issues = []
    roll.engine = _FakeEngine()
    roll.apply_op = lambda *a, **kw: (fake_parcel, torch.tensor([0, 1, 2, 3]))
    roll.ensure_initial_deployment = _fake_ensure
    val_mask = torch.tensor([False, False, True, True])
    s3._attach_val_parcel_audit(roll, val_mask)

    with patch.object(s3.v2.HS.PC, "check", side_effect=lambda raw, p, f: (checked_bis.append(p.bi.tolist()), [[] for _ in range(p.bi.numel())])[1]), \
         patch.object(s3.v2.HS.OEN, "field_dict", return_value={}):
        roll.ensure_initial_deployment(None, torch.zeros(4, dtype=torch.bool))
        roll.apply_op(None, None, None, None)

    assert checked_bis == [[2, 3]], f"expected only val rows [2, 3] checked, got {checked_bis}"
    assert audited_masks == [
        (True, [False, False, True, True]),
        (False, [False, False, True, False]),
    ]


def test_p1_1_frame_table_retained_in_cg_ext_refs_and_prematerialized():
    import weakref

    p = load()
    mid = terrain.load_npz("sim/maps/ksl_river_01/heights.npz")
    spear = "wh_main_emp_inf_spearmen_0"
    st = scenario.build([
        dict(sides={
            1: dict(units=[dict(key=spear, x=-150.0, z=-120.0, b=0.0, general=True)]),
            2: dict(units=[dict(key=spear, x=-150.0, z=120.0, b=180.0, general=True)]),
        }),
    ], p, per_side=2)
    terrain.set_map(st, mid)
    battle._prepare_compiled_caches(st, p, p.dt)
    ft = detour._frame_table(st.device, st.u["x"].dtype, float(st.bounds))
    ft_ref = weakref.ref(ft)
    sig_before = battle._ext_cache_sig()
    assert any(
        isinstance(part, tuple) and any(isinstance(e, tuple) and len(e) == 2 and e[1] == id(ft) for e in part)
        for part in sig_before
    )

    # Simulate _run_cuda_graph ext_refs snapshot keeping evicted table alive after bounds change.
    ext_refs = (dict(detour._FRAME_TAB),)
    detour._frame_table(st.device, st.u["x"].dtype, float(st.bounds) + 50.0)
    sig_after = battle._ext_cache_sig()
    assert sig_after != sig_before
    del ft
    assert ft_ref() is not None
    assert ext_refs[0][next(iter(ext_refs[0]))] is ft_ref()


@pytest.mark.parametrize("sub_b", [16, 8, 4])
def test_p1_2_padded_single_bucket_detects_external_replacement(sub_b):
    p = copy.deepcopy(load())
    st = _make_mixed_map_state(sub_b, p)
    step = PR.fixed_stepper(battle.step, 32, buckets=(32,))
    ord_ = orders.hold(sub_b, st.N)

    # Step 1 populates padded buffer and publishes views on `st`.
    step(st, ord_, p)
    # Externally replace `st.u["hp"]` and `st.done` with new tensors (distinct identity).
    new_hp = torch.full_like(st.u["hp"], 0.25)
    new_done = torch.ones_like(st.done)
    st.u["hp"] = new_hp
    st.done = new_done
    # Step 2 must see the replaced tensors (done=True skips HP changes, hp stays exact 0.25).
    step(st, ord_, p)
    assert float(st.u["hp"][0, 0].item()) == 0.25
    assert bool(st.done.all())


def test_p1_4_virtual_b_works_under_inference_mode():
    p = copy.deepcopy(load())
    with torch.inference_mode():
        st_virt = _make_mixed_map_state(128, p)
        st_ref = st_virt.clone()
        vstep = PR.fixed_stepper(battle.step, 96, buckets=(32, 96))
        ord_ = orders.hold(128, st_virt.N)
        for _ in range(3):
            vstep(st_virt, ord_, p)
            battle.step(st_ref, ord_, p)
        _assert_state_bits(st_virt, st_ref, "virtual B=128 inference_mode")


def test_p2_1_to_p2_4_virtual_stepper_guards():
    p = copy.deepcopy(load())
    # P2-2: exception in second slice clears virtual cache so retry does not double-advance slice 0.
    st_err = _make_mixed_map_state(128, p)
    ord_err = orders.hold(128, st_err.N)
    calls = {"n": 0, "fail": True}

    def flaky_step(sub, o, pr):
        calls["n"] += 1
        if calls["fail"] and calls["n"] == 2:
            raise RuntimeError("slice1 boom")
        return battle.step(sub, o, pr)

    vstep_err = PR.fixed_stepper(flaky_step, 96, buckets=(32, 96))
    with pytest.raises(RuntimeError, match="slice1 boom"):
        vstep_err(st_err, ord_err, p)
    # Retry with fail=False must start both slices from t=0 -> after 1 step all t == dt.
    calls["fail"] = False
    vstep_err(st_err, ord_err, p)
    assert torch.allclose(st_err.t, torch.full_like(st_err.t, float(p.dt)))

    # P2-3: changing bounds triggers clean rebuild (no crash/stale slice).
    st_err.bounds = float(st_err.bounds) + 10.0
    vstep_err(st_err, ord_err, p)
    assert torch.allclose(st_err.t, torch.full_like(st_err.t, 2.0 * float(p.dt)))

    # P2-1: _meta_version propagates back when ground._LAYERS_VERSION updates.
    orig_lv = ground._LAYERS_VERSION
    mv_before = getattr(st_err, "_meta_version", 0)
    try:
        ground._LAYERS_VERSION = orig_lv + 1
        vstep_err(st_err, ord_err, p)
        assert getattr(st_err, "_meta_version", 0) > mv_before
    finally:
        ground._LAYERS_VERSION = orig_lv

    # P2-4: noise.blows=True bypasses virtual splitting (single batch call).
    p_noise = copy.deepcopy(p)
    p_noise.sim["noise"]["blows"] = True
    seen_bs = []

    def spy_noise(sub, o, pr):
        seen_bs.append(sub.B)
        return battle.step(sub, o, pr)

    vstep_noise = PR.fixed_stepper(spy_noise, 96, buckets=(32, 96))
    st_noise = _make_mixed_map_state(128, p_noise)
    vstep_noise(st_noise, orders.hold(128, st_noise.N), p_noise)
    assert seen_bs == [128]


def test_p2_5_p2_6_val_audit_no_ref_cycle_and_filters_pre_widen():
    import weakref

    seen_pre_bis = []
    pre_widen = s3.v2.HS.PC.Parcel(
        bi=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        mine=torch.ones((4, 2), dtype=torch.bool),
        target=torch.zeros((4, 2), dtype=torch.bool),
        cx=torch.zeros(4),
        cz=torch.zeros(4),
        sin=torch.zeros(4),
        cos=torch.ones(4),
        line=torch.ones(4, dtype=torch.bool),
        group=torch.arange(4, dtype=torch.long),
    )

    class _FakeRoll:
        axes = object()
        sec = 15
        last_done_eff = torch.zeros(4, dtype=torch.bool)
        parcels = 0
        parcel_errors = 0
        audit_errors = 0
        contract_errors = 0
        keep_drift_episodes = 0
        audit_issues = []

        def __init__(self, eng):
            self.engine = eng

        def apply_op(self, *a, **kw):
            return pre_widen, torch.tensor([0, 1, 2, 3])

        def ensure_initial_deployment(self, raw, done_eff):
            return None

    class _FakeEngine:
        stage3_intent = True
        audit_errors = 0
        contract_errors = 0
        keep_drift_episodes = 0
        audit_issues = []
        _last_pre_widen_parcels = pre_widen

        def record_audit(self, raw, field, *, is_t0, live_mask):
            pw = self._last_pre_widen_parcels
            seen_pre_bis.append(None if pw is None else pw.bi.tolist())

    eng = _FakeEngine()
    roll = _FakeRoll(eng)
    ref = weakref.ref(roll)
    val_mask = torch.tensor([False, False, True, True])
    s3._attach_val_parcel_audit(roll, val_mask)

    with patch.object(s3.v2.HS.PC, "check", side_effect=lambda raw, p, f: [[] for _ in range(p.bi.numel())]), \
         patch.object(s3.v2.HS.OEN, "field_dict", return_value={}):
        roll.apply_op(None, None, None, None)

    assert seen_pre_bis == [[2, 3]]
    assert eng._last_pre_widen_parcels is pre_widen
    # Immediate release without gc.collect() proves zero reference cycle.
    del roll
    assert ref() is None


