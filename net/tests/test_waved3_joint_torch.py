"""CPU parity & integration tests for Speed Wave D3 (joint val+train batching & BB2 compile)."""
from __future__ import annotations

import argparse
import copy
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.common import hybrid_snapshot as HS
from net.common import rel_backbone_v2 as RB2
from net.common import sparring
from net.common import train_spr_v2 as spr
from net.matchup import duel as DU
from net.operative import ckpt as OC
from net.operative import net_v2 as ONN2
from net.operative import train_operative_s3 as s3
from net.operative import train_operative_v2 as v2
from net.strategist import generic_net as GN
from net.strategist import train_generic_strat as shared
from net.tactic import ckpt as TK
from net.tactic import net_v4 as TV4
from net.tactic import train_tactic_v4 as TV4_TR
from sim import battle
from sim import compiled as sim_compiled
from sim import state as S


def _make_entries(map_names, n_per_map, seed=55000, *, enemy_scripts=None):
    gen = spr.SGEN.ScenarioGenerator(train_maps=tuple(map_names), load_terrain=True)
    entries = []
    cur = seed
    for m in map_names:
        for i in range(n_per_map):
            cur += 1
            att = 1 + (i % 2)
            ent = gen.sample_scenario(
                cur, mode="equal_1x", split="train", attacker=att, map_name=m,
                enemy_formation=spr.SGEN.ENEMY_FORMATIONS[(i // 2) % len(spr.SGEN.ENEMY_FORMATIONS)],
                ood=False,
            )
            ent["plan"] = {"task": "destroy" if att == 1 else "hold"}
            if enemy_scripts is not None:
                ent["enemy_script"] = enemy_scripts[len(entries) % len(enemy_scripts)]
            entries.append(ent)
    return entries


def _make_dummy_models(seed=123):
    torch.manual_seed(seed)
    bb = RB2.RelEntityBackboneV2().eval().requires_grad_(False)
    op = ONN2.OperativeNet2().eval().requires_grad_(False)
    op._coord_has_adapter = True
    tac = TV4.TacticNet4().eval().requires_grad_(False)
    tac.disable_assault_fill = True
    tac.wave1_retreat_safe = True
    strat = GN.GenericStrategistNet().eval().requires_grad_(False)
    return bb, op, tac, strat


def _make_runtime(entries_tr, entries_val, bb, op, tac, strat, P, *, max_sec=210, K=6, rotate_flank=True,
                  fail_dead=False, val_bid=910_000, buckets=None):
    batch_b = len(entries_tr)
    val_b = len(entries_val)
    args = argparse.Namespace(
        device="cpu",
        max_sec=max_sec,
        smoke=True,
        branch_max_sec=None,
        min_u_spread=0.0,
        fail_on_dead_early_forks=fail_dead,
        iters=4,
        batch_size=batch_b,
        K=K,
        val_every=2,
        val_drop_patience=0,
        val_drop_margin=0.1,
        rotate_flank_train=rotate_flank,
        train_t4_adapter=False,
        coord_has_adapter=True,
        sample_inherit_speed=False,
        bf16_nets=False,
        check_parcels_train=False,
        val_mixed_maps=True,
        joint_val_train=True,
        no_compile=True,
    )
    rt = s3.OperativeRuntime.__new__(s3.OperativeRuntime)
    rt.args = args
    rt.rng = random.Random(20261221)
    rt.P = P
    rt.op = op
    rt.bb = bb
    rt.tac = tac
    rt.strat = strat
    rt.flags = dict(disable_assault_fill=True, wave1_retreat_safe=True)
    rt.train = iter([list(entries_tr)])
    rt.val = [(list(entries_val), val_bid, "mixed")]
    if buckets is None:
        buckets = sorted({batch_b * K, max(1, (batch_b * K) // 2), val_b, max(1, val_b // 2), batch_b * K + val_b})
    rt.step = v2.PR.stepper("cpu", True, batch_b * K + val_b, buckets=buckets)
    rt.bid = v2._CRN_TRAIN_BID
    rt.flank_counts = [0, 0, 0]
    rt.val_counts = None
    rt.val_coord = None
    return rt


def _make_active_models(seed=123):
    """Initialize models whose greedy decisions emit reforms, moves, and non-zero coord residuals."""
    bb, op, tac, strat = _make_dummy_models(seed=seed)
    with torch.no_grad():
        # Bias keep head away from KEEP so greedy op_net issues active task orders on val rows.
        for name, mod in op.heads.named_modules():
            if isinstance(mod, torch.nn.Linear) and "keep" in name and mod.out_features == 3:
                mod.bias.copy_(torch.tensor([-5.0, 5.0, -5.0]))
        # Bias atomic kind toward SPLIT/SWAP so val_counts has non-zero reform counts.
        op.stage3.kind.bias.copy_(torch.tensor([-5.0, 5.0, 1.0, 1.0]))
        # Non-zero coord biases so val_coord has non-zero changed_frac and zero_frac < 1.
        b_eff, b_sync, b_lead, b_spd = op.stage3.coord.bias.split((5, v2.GR.GMAX + 2, 14, 3))
        b_eff[1] = 4.0
        b_sync[1] = 4.0
        b_lead[2] = 4.0
    return bb, op, tac, strat


def _make_runtime_pair(entries_tr, entries_val, *, max_sec=45, K=6, rotate_flank=True, fail_dead=False, active=False):
    P = copy.deepcopy(v2.load_params())
    for name in spr.SPR_TRAIN_MAPS[:2]:
        DU.map_id(name)
    bb, op, tac, strat = _make_active_models() if active else _make_dummy_models()
    rt_sep = _make_runtime(
        entries_tr, entries_val, bb, op, tac, strat, P,
        max_sec=max_sec, K=K, rotate_flank=rotate_flank, fail_dead=fail_dead,
    )
    rt_jnt = _make_runtime(
        entries_tr, entries_val, bb, op, tac, strat, P,
        max_sec=max_sec, K=K, rotate_flank=rotate_flank, fail_dead=fail_dead,
    )
    return rt_sep, rt_jnt


def test_cli_joint_val_train_flags():
    p = shared.parser()
    assert p.parse_args(["--op-ckpt", "a", "--tac-ckpt", "b", "--out-dir", "c"]).joint_val_train is True
    assert p.parse_args(["--op-ckpt", "a", "--tac-ckpt", "b", "--out-dir", "c", "--no-joint-val-train"]).joint_val_train is False
    assert p.parse_args(["--op-ckpt", "a", "--tac-ckpt", "b", "--out-dir", "c", "--joint-val-train"]).joint_val_train is True


def test_concat_specs_handles_flank_id_and_mech_flags():
    P = copy.deepcopy(v2.load_params())
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    for m in maps:
        DU.map_id(m)
    entries_a = _make_entries([maps[0]], 2, seed=56000, enemy_scripts=("flank_hunter",))
    entries_b = _make_entries([maps[1]], 2, seed=56100, enemy_scripts=("flank_hunter",))
    spec_a = TV4_TR._build_batch_spec_from_entries(entries_a, P, "cpu", rng=random.Random(1), bid_base=810_000)
    spec_b = TV4_TR._build_batch_spec_from_entries(entries_b, P, "cpu", rng=random.Random(2), bid_base=910_000)

    # Rotate TRAIN_FLANK_ID only on spec_a.
    bids_a = spec_a["st"].u[S.BATTLE_ID]
    spec_a["st"].u[sparring.TRAIN_FLANK_ID] = bids_a + 1
    expected_val_modes = sparring.flank_mode(spec_b["st"].u).clone()
    expected_tr_modes = sparring.flank_mode(spec_a["st"].u).clone()

    for f in battle._MECH_FLAGS:
        setattr(spec_a["st"], f, f == "has_trees")
        setattr(spec_b["st"], f, f == "has_magic")
    spec_a["st"]._trees_ver = spec_b["st"]._trees_ver = 7
    spec_a["st"]._passable_ver = spec_b["st"]._passable_ver = 9
    spec_a["uid_to_slot"] = [{0: 0}, {1: 1}]
    spec_b["uid_to_slot"] = [{2: 2}, {3: 3}]

    cat = shared.concat_specs(spec_a, spec_b)
    # Must NOT mutate spec_b!
    assert sparring.TRAIN_FLANK_ID not in spec_b["st"].u
    assert cat["st"].B == 4
    assert cat["map_name"] == "mixed"
    modes = sparring.flank_mode(cat["st"].u)
    assert torch.equal(modes[:2], expected_tr_modes)
    assert torch.equal(modes[2:], expected_val_modes)
    assert cat["st"].has_trees is True
    assert cat["st"].has_magic is True
    assert cat["st"].has_artillery is False
    assert cat["st"]._trees_ver == 7
    assert cat["st"]._passable_ver == 9
    assert cat["uid_to_slot"] == [{0: 0}, {1: 1}, {2: 2}, {3: 3}]

    # Mismatched N raises ValueError cleanly.
    spec_bad = copy.copy(spec_b)
    st_bad = spec_b["st"].clone()
    st_bad.u["side"] = st_bad.u["side"][:, :20]
    spec_bad["st"] = st_bad
    with pytest.raises(ValueError, match="mismatched N"):
        shared.concat_specs(spec_a, spec_bad)


def test_joint_validate_and_collect_exact_parity_cpu(monkeypatch):
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=57000, enemy_scripts=("flank_hunter", "ai_train"))
    entries_val = _make_entries([maps[1]], 2, seed=57100, enemy_scripts=("flank_hunter", "ai_defend_hold"))

    # Use active models + max_sec=45 so sec=15 (Phase B) and sec=30 (Phase C) emit reforms & coord orders.
    rt_sep, rt_jnt = _make_runtime_pair(entries_tr, entries_val, max_sec=45, K=6, rotate_flank=True, active=True)

    # Inject deterministic per-row HP drift at t=25s (using BATTLE_ID + branch order index)
    # so terminal utilities and trend targets are non-zero and distinct across branches.
    def make_drift_step():
        def drift_step(st, orders, P_):
            battle.step(st, orders, P_, P_.dt)
            if abs(float(st.t[0].item()) - 25.0) < 0.01:
                # Strictly row-independent perturbation keyed by BATTLE_ID (independent of st.B & row offset).
                bid0 = st.u[S.BATTLE_ID][:, 0]
                scale = (0.5 + 0.03 * (bid0 % 16).float())[:, None]
                st.u["hp"][:, 20:] = st.u["hp"][:, 20:] * scale
                st.u["men"][:, 20:] = st.u["men"][:, 20:] * scale
        return drift_step

    rt_sep.step = make_drift_step()
    rt_jnt.step = make_drift_step()

    sep_captured = {}
    orig_finish_sep = rt_sep._finish_val_metrics

    def cap_sep(u, destroy):
        sep_captured["counts"] = rt_sep.val_counts.clone()
        sep_captured["coord"] = rt_sep.val_coord.clone()
        return orig_finish_sep(u, destroy)

    rt_sep._finish_val_metrics = cap_sep

    jnt_captured = {}
    orig_finish_jnt = rt_jnt._finish_val_metrics

    def cap_jnt(u, destroy):
        jnt_captured["counts"] = rt_jnt.val_counts.clone()
        jnt_captured["coord"] = rt_jnt.val_coord.clone()
        return orig_finish_jnt(u, destroy)

    rt_jnt._finish_val_metrics = cap_jnt

    # Always return a bank so utility/trend/mask/destroy/lp parity is strictly verified.
    monkeypatch.setattr(shared, "informative", lambda u, d, args, sec: torch.ones(len(u), dtype=torch.bool, device=u.device))

    # Standalone: collect(iter=0, fork=15) then validate().
    torch.manual_seed(999)
    bank_sep = s3.collect(rt_sep, 15, iteration=0)
    val_sep = rt_sep.validate()

    # Joint: validate(iter=0) + collect(iter=1, fork=15).
    torch.manual_seed(999)
    res_jnt = s3.joint_validate_and_collect(rt_jnt, next_iteration=1, forks=(15,))
    assert res_jnt is not None
    val_jnt, bank_jnt = res_jnt

    assert rt_jnt.val_counts is None and rt_jnt.val_coord is None
    assert len(rt_jnt.op._forward_hooks) == 0
    assert val_jnt == pytest.approx(val_sep, abs=1e-6)
    assert int(sep_captured["counts"].sum()) > 0
    assert int(sep_captured["counts"][1:].sum()) > 0, "Expected active REFORM counts on val"
    assert int(sep_captured["coord"][:, 0].sum()) > 0, "Expected active coord orders on val"
    assert torch.equal(jnt_captured["counts"], sep_captured["counts"])
    assert torch.equal(jnt_captured["coord"], sep_captured["coord"])
    assert rt_jnt.bid == rt_sep.bid
    assert rt_jnt.flank_counts == rt_sep.flank_counts

    assert bank_sep is not None and bank_jnt is not None
    assert torch.equal(bank_jnt["mask"], bank_sep["mask"])
    assert torch.equal(bank_jnt["destroy"], bank_sep["destroy"])
    assert torch.allclose(bank_jnt["utility"], bank_sep["utility"], atol=1e-6)
    # Confirm utility owns compact train-only storage (does not pin full_u).
    assert bank_jnt["utility"].untyped_storage().nbytes() == (
        bank_jnt["utility"].numel() * bank_jnt["utility"].element_size()
    )
    assert torch.allclose(bank_jnt["trend"], bank_sep["trend"], atol=1e-6)
    assert torch.allclose(bank_jnt["behavior_lp"], bank_sep["behavior_lp"], atol=1e-6)
    assert torch.allclose(bank_jnt["behavior_atomic_lp"], bank_sep["behavior_atomic_lp"], atol=1e-6)
    # Confirm drift actually produced non-trivial train utilities.
    assert float((bank_jnt["utility"].amax(1) - bank_jnt["utility"].amin(1)).max()) > 0.0

    # Confirm flank_mode on val rows did NOT leak TRAIN_FLANK_ID from train rows.
    spec_tr_chk = rt_sep._batch_spec(entries_tr, val_bid=None)
    spec_val_chk = rt_sep._batch_spec(entries_val, val_bid=910_000)
    cat_chk = shared.concat_specs(spec_tr_chk, spec_val_chk)
    assert torch.equal(
        sparring.flank_mode(cat_chk["st"].u)[len(entries_tr):],
        sparring.flank_mode(spec_val_chk["st"].u),
    )


def test_joint_phase_c2_compaction_and_trends(monkeypatch):
    """Exercise Phase A -> Phase B -> Phase C1 (observe=Trends) -> Phase C2 (compact_live) in one call."""
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=57500, enemy_scripts=("ai_train",))
    entries_val = _make_entries([maps[1]], 4, seed=57600, enemy_scripts=("ai_defend_hold",))
    rt_sep, rt_jnt = _make_runtime_pair(entries_tr, entries_val, max_sec=220, K=6, rotate_flank=False, active=True)

    # Fast-forward physics clock while keeping exact tensor semantics so 220s runs in milliseconds.
    def fast_step_jnt(st, orders, P_):
        st.t.add_(P_.dt)
        t_val = float(st.t[0].item())
        if abs(t_val - 209.5) < 0.01 and st.B == 16:
            # Finish 10 of 12 train rows + 2 of 4 val rows -> compact 16 -> 4!
            st.u["men"][[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 14], 20:] = 0.0

    def fast_step_sep(st, orders, P_):
        st.t.add_(P_.dt)
        t_val = float(st.t[0].item())
        if abs(t_val - 209.5) < 0.01:
            if st.B == 12:
                st.u["men"][:10, 20:] = 0.0
            elif st.B == 4:
                st.u["men"][[0, 2], 20:] = 0.0

    rt_sep.step = fast_step_sep
    rt_jnt.step = fast_step_jnt
    monkeypatch.setattr(shared, "informative", lambda u, d, args, sec: torch.ones(len(u), dtype=torch.bool, device=u.device))

    compact_calls = []
    orig_compact = HS.compact_live

    def spy_compact(roll, tracker):
        res = orig_compact(roll, tracker)
        compact_calls.append((roll.B, res[0].B, res[2].tolist()))
        return res

    sep_cap, jnt_cap = {}, {}
    orig_fin_sep = rt_sep._finish_val_metrics
    orig_fin_jnt = rt_jnt._finish_val_metrics
    rt_sep._finish_val_metrics = lambda u, d: (sep_cap.update(c=rt_sep.val_counts.clone(), k=rt_sep.val_coord.clone()) or orig_fin_sep(u, d))
    rt_jnt._finish_val_metrics = lambda u, d: (jnt_cap.update(c=rt_jnt.val_counts.clone(), k=rt_jnt.val_coord.clone()) or orig_fin_jnt(u, d))

    torch.manual_seed(42)
    bank_sep = s3.collect(rt_sep, 15, iteration=0)
    val_sep = rt_sep.validate()

    compact_calls.clear()
    torch.manual_seed(42)
    with patch.object(HS, "compact_live", side_effect=spy_compact):
        val_jnt, bank_jnt = s3.joint_validate_and_collect(rt_jnt, next_iteration=1, forks=(15,))

    assert compact_calls, "Expected Phase C2 compaction to fire after trend_end=195"
    assert val_jnt == pytest.approx(val_sep, abs=1e-6)
    assert torch.equal(jnt_cap["c"], sep_cap["c"])
    assert torch.equal(jnt_cap["k"], sep_cap["k"])
    assert torch.allclose(bank_jnt["utility"], bank_sep["utility"], atol=1e-6)
    assert torch.allclose(bank_jnt["trend"], bank_sep["trend"], atol=1e-6)


def test_joint_compaction_keeps_val_mask_aligned():
    """Force early termination of mixed train+val rows so compact_live fires multiple times."""
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=58000, enemy_scripts=("ai_train",))
    entries_val = _make_entries([maps[1]], 4, seed=58100, enemy_scripts=("ai_defend_hold",))

    # Bucket sizes encourage compaction at 15s intervals once half the batch finishes.
    buckets = [1, 2, 4, 8, 12, 16]
    P = copy.deepcopy(v2.load_params())
    for name in maps:
        DU.map_id(name)
    bb, op, tac, strat = _make_active_models(seed=321)
    rt_sep = _make_runtime(entries_tr, entries_val, bb, op, tac, strat, P, max_sec=120, K=6, buckets=buckets)
    rt_jnt = _make_runtime(entries_tr, entries_val, bb, op, tac, strat, P, max_sec=120, K=6, buckets=buckets)

    sep_cap, jnt_cap = {}, {}
    orig_fin_sep = rt_sep._finish_val_metrics
    orig_fin_jnt = rt_jnt._finish_val_metrics
    rt_sep._finish_val_metrics = lambda u, d: (sep_cap.update(c=rt_sep.val_counts.clone(), k=rt_sep.val_coord.clone()) or orig_fin_sep(u, d))
    rt_jnt._finish_val_metrics = lambda u, d: (jnt_cap.update(c=rt_jnt.val_counts.clone(), k=rt_jnt.val_coord.clone()) or orig_fin_jnt(u, d))

    # Run clean deterministic check via OperativeRuntime.advance directly on a real joint rollout with val_mask.
    spec_tr = rt_jnt._batch_spec(entries_tr, val_bid=None)
    spec_val = rt_jnt._batch_spec(entries_val, val_bid=910_000)
    rt_jnt._plan_spec(entries_tr, spec_tr, k=1)
    rt_jnt._plan_spec(entries_val, spec_val, k=1)
    spec_joint = shared.concat_specs(spec_tr, spec_val)

    roll_s = s3._build_rollout(rt_sep, spec_val, check_parcels=True)
    roll_j = s3._build_rollout(rt_jnt, spec_joint, check_parcels=True)

    compact_calls = []
    orig_compact = HS.compact_live

    def spy_compact(roll, tracker):
        res = orig_compact(roll, tracker)
        compact_calls.append((roll.B, res[0].B, res[2].tolist()))
        return res

    def step_and_kill_sep(st, o, P_):
        battle.step(st, o, P_, P_.dt)
        if abs(float(st.t[0]) - 29.5) < 0.01 and st.B == 4:
            # Kill val rows 0 and 2 at sec=30.
            st.u["men"][[0, 2], 20:] = 0.0

    def step_and_kill_jnt(st, o, P_):
        battle.step(st, o, P_, P_.dt)
        if abs(float(st.t[0]) - 29.5) < 0.01 and st.B == 6:
            # Kill train rows 0, 1 AND val rows 2, 4 (orig val 0 and 2).
            st.u["men"][[0, 1, 2, 4], 20:] = 0.0

    rt_sep.val_counts = torch.zeros(4, dtype=torch.long)
    rt_sep.val_coord = torch.zeros((2, 10), dtype=torch.long)
    rt_sep.step = step_and_kill_sep
    u_s = rt_sep.advance(roll_s, shared.campaign_tracker(roll_s), 75, terminal=True)
    macro_s = rt_sep._finish_val_metrics(u_s, roll_s.destroy)

    rt_jnt.val_counts = torch.zeros(4, dtype=torch.long)
    rt_jnt.val_coord = torch.zeros((2, 10), dtype=torch.long)
    rt_jnt.step = step_and_kill_jnt
    vmask = torch.tensor([False, False, True, True, True, True])
    with patch.object(HS, "compact_live", side_effect=spy_compact):
        u_j = rt_jnt.advance(roll_j, shared.campaign_tracker(roll_j), 75, terminal=True, val_mask=vmask)
    macro_j = rt_jnt._finish_val_metrics(u_j[2:], roll_j.destroy[2:])

    assert compact_calls, "Expected compact_live to fire on joint rollout"
    assert macro_j == pytest.approx(macro_s, abs=1e-6)
    assert torch.equal(jnt_cap["c"], sep_cap["c"])
    assert torch.equal(jnt_cap["k"], sep_cap["k"])


def test_joint_fallback_when_train_forks_unbalanced():
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=59000, enemy_scripts=("ai_train",))
    # Force BOTH train entries to same task so forks are unbalanced.
    for e in entries_tr:
        e["plan"] = {"task": "destroy"}
    entries_val = _make_entries([maps[1]], 2, seed=59100, enemy_scripts=("ai_defend_hold",))

    rt_sep, rt_jnt = _make_runtime_pair(entries_tr, entries_val, max_sec=60, K=6, fail_dead=False)
    val_sep = rt_sep.validate()
    res_jnt = s3.joint_validate_and_collect(rt_jnt, next_iteration=1, forks=(15,))
    assert res_jnt is not None
    val_jnt, bank_jnt = res_jnt
    assert bank_jnt is None
    assert val_jnt == pytest.approx(val_sep, abs=1e-6)
    assert rt_jnt.val_counts is None and rt_jnt.val_coord is None


def test_early_stop_aborts_before_running_prefetched_next_iter():
    calls = []
    args = argparse.Namespace(
        device="cpu", iters=6, val_every=2, val_drop_patience=1, val_drop_margin=0.1,
        rotate_flank_train=False,
    )
    rt = SimpleNamespace(
        args=args,
        flags={"disable_assault_fill": True},
        validate=lambda: (calls.append("val") or (1.0 if len(calls) == 1 else 0.5)),
    )

    def update(iteration, prefetched_bank=shared._UNSET):
        calls.append(("update", iteration, prefetched_bank))
        return 1

    def joint(next_it):
        calls.append(("joint", next_it))
        return 0.5, f"bank_{next_it}"

    saved = []
    with pytest.raises(RuntimeError, match="EARLY_STOP"):
        shared.train(rt, update, lambda n, m: saved.append((n, m["iteration"])), joint_val_and_next=joint)

    # Must NOT execute update(3, prefetched_bank="bank_3") after val_drop_patience triggers at iter=2!
    assert calls == [
        "val",
        ("update", 1, shared._UNSET),
        ("update", 2, shared._UNSET),
        ("joint", 3),
    ]
    assert saved == [("best", 0), ("last", 1), ("last", 2)]


def test_prefetched_none_does_not_recollect():
    calls = []
    args = argparse.Namespace(
        device="cpu", iters=4, val_every=2, val_drop_patience=0, val_drop_margin=0.1,
        rotate_flank_train=False,
    )
    rt = SimpleNamespace(
        args=args,
        flags={"disable_assault_fill": True},
        validate=lambda: 1.0,
    )

    def update(iteration, prefetched_bank=shared._UNSET):
        calls.append((iteration, prefetched_bank))
        return 1

    def joint(next_it):
        return 1.0, None

    shared.train(rt, update, lambda n, m: None, joint_val_and_next=joint)
    assert calls == [
        (1, shared._UNSET),
        (2, shared._UNSET),
        (3, None),
        (4, shared._UNSET),
    ]


def test_can_joint_val_train_guards():
    def mk(**over):
        d = dict(
            joint_val_train=True, iters=16, train_t4_adapter=False,
            val_mixed_maps=True, smoke=False, branch_max_sec=None, max_sec=900,
        )
        d.update(over)
        return SimpleNamespace(args=argparse.Namespace(**d), val=[([], 1, "m")], P=SimpleNamespace(sim={}))

    assert s3.can_joint_val_train(mk(), 3) is True
    assert s3.can_joint_val_train(mk(joint_val_train=False), 3) is False
    assert s3.can_joint_val_train(mk(), 17) is False
    rt_multi = mk()
    rt_multi.val = [([], 1, "a"), ([], 2, "b")]
    assert s3.can_joint_val_train(rt_multi, 3) is False
    assert s3.can_joint_val_train(mk(train_t4_adapter=True), 3) is False
    rt_noise = mk()
    rt_noise.P = SimpleNamespace(sim={"noise": {"blows": True}})
    assert s3.can_joint_val_train(rt_noise, 3) is False
    assert s3.can_joint_val_train(mk(val_mixed_maps=False), 3) is False
    assert s3.can_joint_val_train(mk(smoke=True, branch_max_sec=120, max_sec=900), 3) is False


def test_bb2_compile_preserves_state_dict_and_bundle_keys(tmp_path):
    bb, op, tac, _ = _make_dummy_models(seed=77)
    keys_before = list(bb.state_dict().keys())

    # On CPU / no_compile / requires_grad -> returns False cleanly.
    assert RB2.maybe_compile_forward_tensors(bb, device="cpu", no_compile=False) is False
    assert RB2.maybe_compile_forward_tensors(bb, device="cuda", no_compile=True) is False
    bb_grad = RB2.RelEntityBackboneV2().requires_grad_(True)
    assert RB2.maybe_compile_forward_tensors(bb_grad, device="cuda", no_compile=False) is False

    node = torch.randn(2, 6, bb.d_node)
    edge = torch.randn(2, 6, 6, bb.d_edge)
    mask = torch.ones(2, 6, dtype=torch.bool)
    out_eager = bb.forward_tensors(node, edge, mask)

    seen_dynamic = []

    def fake_compiled(fn, dynamic=False):
        seen_dynamic.append(dynamic)
        return lambda *a, **kw: fn(*a, **kw)

    old_force = sim_compiled.FORCE_EAGER
    try:
        sim_compiled.FORCE_EAGER = False
        with patch.object(sim_compiled, "compiled", side_effect=fake_compiled):
            assert RB2.maybe_compile_forward_tensors(bb, device="cuda", no_compile=False) is True
            assert RB2.maybe_compile_forward_tensors(bb, device="cuda", no_compile=False) is True
    finally:
        sim_compiled.FORCE_EAGER = old_force

    assert seen_dynamic == [True]
    assert list(bb.state_dict().keys()) == keys_before
    out_compiled = bb.forward_tensors(node, edge, mask)
    assert torch.equal(out_compiled, out_eager)

    op_path = tmp_path / "op.pt"
    tac_path = tmp_path / "tac.pt"
    OC.save_v2_bundle(op_path, op, rel_backbone=bb, stage="stage3")
    TK.save_v4(tac_path, tac, rel_backbone=bb)
    ck_op = torch.load(op_path, map_location="cpu", weights_only=False)
    ck_tac = torch.load(tac_path, map_location="cpu", weights_only=False)
    assert list(ck_op["rel_backbone"].keys()) == keys_before
    assert list(ck_tac["rel_backbone"].keys()) == keys_before


def test_compile_buckets_capped_to_three():
    # Wave E1/E3.1: joint_val_train runs virtual B=128 (96+32) over physical [32, 96] buckets inside GPU L2.
    buckets_jnt, stepper_jnt = shared._resolve_compile_buckets(
        96, {32}, joint_val_train=True, n_val_chunks=1, mixed_val=True,
    )
    assert buckets_jnt == [32, 96]
    assert stepper_jnt == 96

    buckets_sep, stepper_sep = shared._resolve_compile_buckets(
        96, {32}, joint_val_train=False, n_val_chunks=1, mixed_val=True,
    )
    assert buckets_sep == [32, 96]
    assert stepper_sep == 96

    buckets_multi, stepper_multi = shared._resolve_compile_buckets(
        96, {32}, joint_val_train=True, n_val_chunks=2, mixed_val=True,
    )
    assert buckets_multi == [32, 96]
    assert stepper_multi == 96

    # Tiny smoke val sizes fall back to default_buckets.
    buckets_tiny, stepper_tiny = shared._resolve_compile_buckets(
        96, {8}, joint_val_train=True, n_val_chunks=2, mixed_val=False,
    )
    assert buckets_tiny == [8, 24, 48, 96]
    assert stepper_tiny == 96

    # Verify _should_compact handles virtual B=128 and deep policy-only tail compaction [16, 8, 4].
    step = SimpleNamespace(
        buckets=tuple(buckets_jnt),
        select_bucket=lambda b: next(x for x in buckets_jnt if x >= b),
    )
    assert shared._should_compact(128, 65, step) is False
    assert shared._should_compact(128, 64, step) is True
    assert shared._should_compact(96, 48, step) is False
    assert shared._should_compact(96, 32, step) is True
    assert shared._should_compact(32, 16, step) is True
    assert shared._should_compact(16, 8, step) is True
    assert shared._should_compact(8, 4, step) is True
    assert shared._should_compact(4, 2, step) is False


def test_deferred_collect_error_saves_current_iter_and_raises_on_next():
    calls = []
    saved = []
    args = argparse.Namespace(
        device="cpu", iters=6, val_every=2, val_drop_patience=0, val_drop_margin=0.1,
        rotate_flank_train=False,
    )
    rt = SimpleNamespace(args=args, flags={"disable_assault_fill": True}, validate=lambda: 1.0)

    def update(iteration, prefetched_bank=shared._UNSET):
        calls.append(("update", iteration, prefetched_bank))
        return 1

    def joint(next_it):
        calls.append(("joint", next_it))
        return 1.5, shared._DeferredCollectError(RuntimeError(f"boom_iter_{next_it}"))

    with pytest.raises(RuntimeError, match="boom_iter_3"):
        shared.train(rt, update, lambda n, m: saved.append((n, m["iteration"], m.get("val_macro"))), joint_val_and_next=joint)

    # Current iteration 2 MUST log/save best & last BEFORE iter 3 raises the deferred error!
    assert calls == [
        ("update", 1, shared._UNSET),
        ("update", 2, shared._UNSET),
        ("joint", 3),
    ]
    assert saved == [
        ("best", 0, 1.0),
        ("last", 1, None),
        ("best", 2, 1.5),
        ("last", 2, 1.5),
    ]


def test_joint_unbalanced_fail_fast_returns_deferred_error():
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=59500, enemy_scripts=("ai_train",))
    for e in entries_tr:
        e["plan"] = {"task": "destroy"}
    entries_val = _make_entries([maps[1]], 2, seed=59600, enemy_scripts=("ai_defend_hold",))

    rt_sep, rt_jnt = _make_runtime_pair(entries_tr, entries_val, max_sec=60, K=6, fail_dead=True)
    val_sep = rt_sep.validate()
    val_jnt, bank_jnt = s3.joint_validate_and_collect(rt_jnt, next_iteration=1, forks=(15,))
    assert val_jnt == pytest.approx(val_sep, abs=1e-6)
    assert isinstance(bank_jnt, shared._DeferredCollectError)
    assert "No balanced live forks at 15" in str(bank_jnt.exc)
    assert rt_jnt.val_counts is None and rt_jnt.val_coord is None


def test_empty_three_skips_prefetch_and_runs_plain_validate():
    calls = []
    saved = []
    args = argparse.Namespace(
        device="cpu", iters=6, val_every=4, val_drop_patience=0, val_drop_margin=0.1,
        rotate_flank_train=False,
    )
    rt = SimpleNamespace(
        args=args,
        flags={"disable_assault_fill": True},
        validate=lambda: (calls.append("val") or 1.0),
    )

    def update(iteration, prefetched_bank=shared._UNSET):
        calls.append(("update", iteration))
        return 1 if iteration == 1 else 0  # iterations 2, 3, 4 -> empty=3!

    def joint(next_it):
        calls.append(("joint", next_it))
        return 2.0, "should_not_run"

    with pytest.raises(RuntimeError, match="three consecutive zero-update iterations"):
        shared.train(rt, update, lambda n, m: saved.append((n, m["iteration"])), joint_val_and_next=joint)

    assert calls == [
        "val",
        ("update", 1),
        ("update", 2),
        ("update", 3),
        ("update", 4),
        "val",
    ]
    assert saved == [("best", 0), ("last", 1), ("last", 2), ("last", 3), ("last", 4)]


def test_joint_proposals_runtime_error_defers_after_val_and_save(monkeypatch):
    maps = list(spr.SPR_TRAIN_MAPS[:2])
    entries_tr = _make_entries([maps[0]], 2, seed=59700, enemy_scripts=("ai_train",))
    entries_val = _make_entries([maps[1]], 2, seed=59800, enemy_scripts=("ai_defend_hold",))

    rt_sep, rt_jnt = _make_runtime_pair(entries_tr, entries_val, max_sec=45, K=6, active=True)
    rt_jnt.args.iters = 4
    rt_jnt.args.val_every = 2
    rt_jnt.args.val_drop_patience = 0
    rt_jnt.args.val_drop_margin = 0.1
    val_sep = rt_sep.validate()

    def boom(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(s3, "proposals", boom)
    calls = []
    saved = []

    def update(iteration, prefetched_bank=shared._UNSET):
        calls.append(("update", iteration))
        return 1

    def joint(next_it):
        calls.append(("joint", next_it))
        return s3.joint_validate_and_collect(rt_jnt, next_it, forks=(15,))

    def save(name, meta):
        saved.append((name, meta["iteration"], meta.get("val_macro")))

    with pytest.raises(RuntimeError, match="boom"):
        shared.train(rt_jnt, update, save, joint_val_and_next=joint)

    assert calls == [("update", 1), ("update", 2), ("joint", 3)]
    assert rt_jnt.val_counts is None and rt_jnt.val_coord is None
    assert len(rt_jnt.op._forward_hooks) == 0
    # Iter 2 val_macro and last.pt MUST be saved BEFORE iter 3 raises "boom".
    last_2 = [row for row in saved if row[0] == "last" and row[1] == 2]
    assert len(last_2) == 1
    assert last_2[0][2] == pytest.approx(val_sep, abs=1e-6)
