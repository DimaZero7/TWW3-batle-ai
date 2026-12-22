"""Stage 3 v5 Operative convergence fixes: unit tests on real OperativeNet2."""
import copy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from contract import test_tactic_bridge_parity_torch as parity
from net.common.hybrid_snapshot import HybridRollout
from net.common.intent import IntentState
from net.common.rel_backbone_v2 import RelEntityBackboneV2
from net.operative import groups as GR, hybrid_runner as HR, net, net_v2, train_operative_s3 as s3
from net.tactic.net_v4 import TacticNet4
from net.unit.ckpt import cards
from sim import battle, scenario


def _make_fork_bank(op, *, coord_has_adapter=True, iteration=0):
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    plan = (
        IntentState(0, (0, 3), (0., -60., 0., 160., 80.), "PRESSURE", 1, 45., "RUN"),
        IntentState(1, (1, 2, 4), (25., -60., 5., 160., 160.), "SUPPORT", -1, 72., "WALK"),
    )
    spec = dict(
        st=st,
        card=cards(st, "cpu").float(),
        destroy=torch.tensor([True]),
        enemy_scripts=["nearest"],
        nav_list=[None],
        plans=[plan],
        uid_to_slot=None,
    )
    roll = HybridRollout(
        spec, op, TacticNet4().eval(), parity.P, "cpu",
        rel_backbone=RelEntityBackboneV2().eval(), stage3_intent=True, check_parcels=False,
    )
    roll.step_second(battle.stepper("cpu", compile=False))
    fork = roll.gather([0] * 6)
    fork.groups.age[fork.groups.on] = 15
    raw = fork.seer.peek(fork.st)
    fork.push_history_once(raw)
    with torch.no_grad():
        inp = fork._build_op_input(raw, 15)
        ctx = net.ctx_of(inp, raw, fork.axes, fork.groups)
        order = HR.cyclic_g_order(0, fork.G, fork.groups.on)
        prop = s3.proposals(fork, inp, ctx, order, 6, iteration, coord_has_adapter=coord_has_adapter)
        ref_out = s3.replay(
            op,
            dict(inputs=inp, ctx=ctx, order=order, act=prop["act"], stage3=prop["stage3"]),
            coord_has_adapter=coord_has_adapter,
        )
    bank = dict(
        inputs=inp,
        ctx=ctx,
        order=order,
        act=prop["act"],
        stage3=prop["stage3"],
        behavior_lp=prop["lp"].detach(),
        behavior_atomic_lp=s3._atomic_lp_table(prop).detach(),
        collect_o2=ref_out["kl_steps"],
        start=ref_out["kl_steps"],
        legacy=ref_out["kl_steps"],
        utility=torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]]),
        mask=torch.tensor([True]),
        destroy=torch.tensor([True]),
        trend=torch.zeros(1, 6),
        records=[],
    )
    return fork, prop, bank


def test_bank_policy_no_simpson_paradox_and_rewards_true_winner():
    torch.manual_seed(42)
    op = net_v2.OperativeNet2().eval()
    _, prop, bank = _make_fork_bank(op, coord_has_adapter=False, iteration=0)
    # Branch layout for iteration=0: [NONE, NONE, NONE, NONE, SPLIT(1), SWAP(3)].
    kinds = bank["stage3"]["atomic"].tolist()
    assert kinds[:4] == [0, 0, 0, 0]
    k4, k5 = kinds[4], kinds[5]
    assert k4 > 0 and k5 > 0 and k4 != k5

    # (1) KEEP loses to MOVE, both REFORMs merely tie MOVE -> zero false gradient on REFORM.
    bank_tie = dict(bank, utility=torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]]))
    op.zero_grad(set_to_none=True)
    out = s3.replay(op, bank_tie, coord_has_adapter=False)
    loss = s3.bank_policy(out, bank_tie)
    loss.backward()
    bias_grad = op.stage3.kind.bias.grad
    weight_grad = op.stage3.kind.weight.grad
    assert bias_grad is not None and weight_grad is not None
    assert float(bias_grad.abs().max()) <= 1e-6
    assert float(weight_grad.abs().max()) <= 1e-6
    # Verify actual probabilities do not shift toward REFORM under gradient descent.
    assert float((-bias_grad[k4]).item()) <= 1e-6
    assert float((-bias_grad[k5]).item()) <= 1e-6

    # (2) Branch 4 (k4) loses to MOVE while branch 5 (k5) ties MOVE -> zero collateral boost to k5.
    bank_partial = dict(bank, utility=torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.4, 0.5]]))
    op.zero_grad(set_to_none=True)
    out_p = s3.replay(op, bank_partial, coord_has_adapter=False)
    s3.bank_policy(out_p, bank_partial).backward()
    grad_p = op.stage3.kind.bias.grad
    assert grad_p[k4].item() > 0.0   # descent decreases losing reform
    assert grad_p[0].item() < 0.0    # descent increases winning NONE
    assert abs(grad_p[k5].item()) <= 1e-6  # tied reform gets no collateral push

    # (3) Branch 4 (k4) strictly beats MOVE and KEEP -> strictly rewards k4, penalizes NONE.
    bank_win = dict(bank, utility=torch.tensor([[0.0, 0.5, 0.5, 0.5, 1.0, 0.5]]))
    op.zero_grad(set_to_none=True)
    out_w = s3.replay(op, bank_win, coord_has_adapter=False)
    s3.bank_policy(out_w, bank_win).backward()
    grad_w = op.stage3.kind.bias.grad
    assert grad_w[k4].item() < 0.0   # descent strictly increases P(atomic=k4)
    assert grad_w[0].item() > 0.0    # descent strictly decreases P(atomic=NONE)
    assert abs(grad_w[k5].item()) <= 1e-6

    # Verify one SGD step on stage3.kind.bias increases P(k4) and lowers P(NONE).
    with torch.no_grad():
        p_before = op.stage3.kind.bias.softmax(-1).clone()
        op.stage3.kind.bias.sub_(0.1 * grad_w)
        p_after = op.stage3.kind.bias.softmax(-1)
    assert p_after[k4] > p_before[k4]
    assert p_after[0] < p_before[0]

    # Confirm behavior_lp matches exact proposal log-prob (unified scale doesn't break replay parity).
    torch.testing.assert_close(prop["lp"], out_w["lp"].detach())


def test_coord_has_adapter_false_and_init_inherit():
    torch.manual_seed(7)
    op = net_v2.OperativeNet2().eval()
    rt = SimpleNamespace(op=op, legacy_op_source=True)
    s3.init_coord_inherit(rt, 2.5)
    effect_b, sync_b, lead_b, speed_b = op.stage3.coord.bias.split((5, GR.GMAX + 2, 14, 3))
    assert effect_b[0].item() == pytest.approx(2.5)
    assert sync_b[0].item() == pytest.approx(2.5)
    assert lead_b[0].item() == pytest.approx(2.5)
    assert speed_b[0].item() == pytest.approx(2.5)

    _, prop, bank = _make_fork_bank(op, coord_has_adapter=False, iteration=0)
    assert (prop["stage3"]["sync"] == 0).all()
    assert (prop["stage3"]["lead"] == 0).all()
    assert (prop["stage3"]["speed"] == 0).all()

    bank["utility"] = torch.tensor([[0.0, 0.2, 0.8, 0.4, 1.0, 0.3]])
    op.zero_grad(set_to_none=True)
    out = s3.replay(op, bank, coord_has_adapter=False)
    torch.testing.assert_close(out["lp"].detach(), prop["lp"])
    step_names = {name for name, _, _ in out["kl_steps"]}
    assert "sync" not in step_names
    assert "lead" not in step_names
    assert "speed" not in step_names
    assert "effect" in step_names

    # P(effect = inherit) > 0.85 at initialization with coord_init_inherit=2.5.
    eff_scores, eff_use = next((lg, u) for name, lg, u in out["kl_steps"] if name == "effect")
    eff_probs = eff_scores[eff_use].softmax(-1)
    assert eff_probs.numel() > 0
    assert (eff_probs[:, 0] > 0.85).all()

    # Zero gradient on dead sync/lead slices; nonzero gradient on live effect slice.
    loss = s3.bank_policy(out, bank)
    loss.backward()
    w_slices = op.stage3.coord.weight.grad.split((5, GR.GMAX + 2, 14, 3), dim=0)
    b_slices = op.stage3.coord.bias.grad.split((5, GR.GMAX + 2, 14, 3), dim=0)
    assert float(w_slices[0].abs().max()) > 0.0
    assert float(b_slices[0].abs().max()) > 0.0
    assert float(w_slices[1].abs().max()) == 0.0  # sync
    assert float(b_slices[1].abs().max()) == 0.0  # sync
    assert float(w_slices[2].abs().max()) == 0.0  # lead
    assert float(b_slices[2].abs().max()) == 0.0  # lead
    assert float(w_slices[3].abs().max()) == 0.0  # speed
    assert float(b_slices[3].abs().max()) == 0.0  # speed


def test_s3_anchor_kl_coef_and_atomic_gain_and_defaults(monkeypatch):
    assert net_v2.AtomicKind.gain == 1.0
    layer = net_v2.AtomicKind(8, 4)
    sd = layer.state_dict()
    reloaded = net_v2.AtomicKind(8, 4)
    reloaded.load_state_dict(sd)
    x = torch.randn(3, 8)
    torch.testing.assert_close(layer(x), reloaded(x))

    # Inspect default CLI values via main()'s parser by capturing parse_args.
    captured_defaults = {}
    orig_parse = s3.shared.parser

    def spy_parser():
        p = orig_parse()
        orig_pa = p.parse_args

        def pa(argv=None):
            a = orig_pa(argv)
            captured_defaults["args"] = a
            raise SystemExit(0)

        p.parse_args = pa
        return p

    monkeypatch.setattr(s3.shared, "parser", spy_parser)
    with pytest.raises(SystemExit):
        s3.main(["--strat-ckpt", "s.pt", "--op-ckpt", "o.pt", "--tac-ckpt", "t.pt", "--out-dir", "out"])
    a = captured_defaults["args"]
    assert a.coord_init_inherit is None
    assert s3.resolve_coord_init_inherit(a.coord_init_inherit, legacy_op_source=True) == pytest.approx(2.5)
    assert s3.resolve_coord_init_inherit(a.coord_init_inherit, legacy_op_source=False) == pytest.approx(0.0)
    assert a.s3_anchor_kl_coef == pytest.approx(0.02)
    assert a.freeze_legacy_iters == 2

    # Resuming a Stage 3 checkpoint with default None must not fail; explicit >0 still fails.
    s3_rt = SimpleNamespace(op=net_v2.OperativeNet2(), legacy_op_source=False)
    s3.init_coord_inherit(s3_rt, s3.resolve_coord_init_inherit(a.coord_init_inherit, s3_rt.legacy_op_source))
    with pytest.raises(ValueError, match="legacy Stage 2"):
        s3.init_coord_inherit(s3_rt, 2.5)

    # Verify s3_anchor_kl_coef > 0 adds a strictly positive penalty when S3 heads drift from iter-0.
    torch.manual_seed(11)
    op = net_v2.OperativeNet2().eval()
    ref = copy.deepcopy(op).eval().requires_grad_(False)
    with torch.no_grad():
        op.stage3.kind.bias[1] += 1.0
        op.stage3.coord.bias[1] += 0.8
    _, _, bank = _make_fork_bank(ref, coord_has_adapter=False, iteration=0)
    bank["utility"] = torch.tensor([[0.0, 0.2, 0.8, 0.4, 1.0, 0.3]])
    del bank["start"], bank["collect_o2"], bank["legacy"]

    aux_values = {}

    def run_once(coef):
        args = SimpleNamespace(
            K=6, train_t4_adapter=False, coord_has_adapter=False,
            lr=3e-5, s3_lr_mult=10., kl_cap=.015, s3_kl_cap=.15,
            replay_epochs=1, kl_mode="mean", atomic_ce_weight=0.,
            anchor_kl_coef=0., s3_anchor_kl_coef=coef, min_u_spread=.05,
            bf16_nets=False,
        )
        opt = s3.optimizer(op, None, args)
        rt = SimpleNamespace(op=op, tac=None, args=args)

        def fake_gated_step(_opt, obj, _cap, kl_weight=1.5):
            _, aux, _ = obj()
            aux_values[coef] = float(aux.detach())
            return True

        monkeypatch.setattr(s3.shared, "gated_step", fake_gated_step)
        s3.replay_epochs(rt, opt, ref, [dict(bank)])

    run_once(0.0)
    run_once(0.05)
    assert aux_values[0.05] > aux_values[0.0]


def test_head_kl_mean_ignores_degenerate_single_choice_speed():
    neg = net_v2.ONN.NEG
    effect_cur = torch.tensor([[0.2, 1.5, 0.0, neg, neg]])
    effect_ref = torch.tensor([[2.0, 0.0, 0.0, neg, neg]])
    speed_cur = torch.tensor([[0.5, neg, neg]])
    speed_ref = torch.tensor([[0.5, neg, neg]])
    mask = torch.tensor([True])
    used = torch.tensor([True])

    kl_with_speed = s3.head_kl(
        [("effect", effect_cur, used), ("speed", speed_cur, used)],
        [("effect", effect_ref, used), ("speed", speed_ref, used)],
        [("effect", effect_ref, used), ("speed", speed_ref, used)],
        mask,
        kl_mode="mean",
    )
    kl_only_effect = s3.head_kl(
        [("effect", effect_cur, used)],
        [("effect", effect_ref, used)],
        [("effect", effect_ref, used)],
        mask,
        kl_mode="mean",
    )
    assert kl_only_effect[1].item() > 0.0
    torch.testing.assert_close(kl_with_speed[1], kl_only_effect[1])


def test_coord_has_adapter_instance_flag_overrides_nonzero_sync_lead():
    torch.manual_seed(13)
    op = net_v2.OperativeNet2().eval()
    with torch.no_grad():
        _, sync_w, lead_w, _ = op.stage3.coord.weight.split((5, GR.GMAX + 2, 14, 3), dim=0)
        _, sync_b, lead_b, _ = op.stage3.coord.bias.split((5, GR.GMAX + 2, 14, 3), dim=0)
        sync_w.normal_(0.0, 0.5)
        sync_b.fill_(5.0)
        sync_b[0] = -5.0
        lead_w.normal_(0.0, 0.5)
        lead_b.fill_(5.0)
        lead_b[0] = -5.0
    op._coord_has_adapter = False
    _, _, bank = _make_fork_bank(op, coord_has_adapter=False, iteration=0)
    with torch.no_grad():
        # Call forward WITHOUT explicit coord_has_adapter (as advance()/validate() do).
        out, _ = op(bank["inputs"], bank["ctx"], greedy=True, collect_kl=True, stage3_intent=True, g_order=bank["order"])
    assert (out["stage3"]["sync"] == 0).all()
    assert (out["stage3"]["lead"] == 0).all()
    assert (out["stage3"]["speed"] == 0).all()
    names = {name for name, _, _ in out["kl_steps"]}
    assert not (names & {"sync", "lead", "speed"})


def test_replay_epochs_three_banks_real_gated_step_and_kl_rejection():
    torch.manual_seed(19)
    op = net_v2.OperativeNet2().eval()
    op._coord_has_adapter = False
    ref = copy.deepcopy(op).eval().requires_grad_(False)
    ref._coord_has_adapter = False
    banks = []
    for it in range(3):
        _, _, bank = _make_fork_bank(ref, coord_has_adapter=False, iteration=it)
        bank["utility"] = torch.tensor([[0.0, 0.4, 0.5, 0.4, 1.0, 0.3]])
        del bank["start"], bank["collect_o2"], bank["legacy"]
        banks.append(bank)
    args = SimpleNamespace(
        K=6, train_t4_adapter=False, coord_has_adapter=False,
        lr=3e-5, s3_lr_mult=10., kl_cap=.015, s3_kl_cap=.15,
        replay_epochs=2, kl_mode="mean", atomic_ce_weight=0.,
        anchor_kl_coef=0.05, s3_anchor_kl_coef=0.02, min_u_spread=.05,
        bf16_nets=False,
    )
    opt = s3.optimizer(op, None, args)
    rt = SimpleNamespace(op=op, tac=None, args=args)
    accepted = s3.replay_epochs(rt, opt, ref, banks)
    assert accepted >= 1

    # Tiny s3_kl_cap must reject updates (rollback leaves stage3 weights unchanged).
    before = {k: v.detach().clone() for k, v in op.stage3.state_dict().items()}
    tiny_args = SimpleNamespace(**dict(vars(args), s3_kl_cap=1e-12, replay_epochs=1))
    tiny_rt = SimpleNamespace(op=op, tac=None, args=tiny_args)
    assert s3.replay_epochs(tiny_rt, opt, ref, [dict(banks[0])]) == 0
    for k, v in op.stage3.state_dict().items():
        torch.testing.assert_close(v, before[k])


def test_bank_policy_bf16_autocast_zero_atomic_leak():
    torch.manual_seed(23)
    op = net_v2.OperativeNet2().eval()
    op._coord_has_adapter = False
    _, prop, bank = _make_fork_bank(op, coord_has_adapter=False, iteration=0)
    bank_tie = dict(bank, utility=torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]]))
    op.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, _ = op(
            bank_tie["inputs"], bank_tie["ctx"],
            act=bank_tie["act"], stage3_action=bank_tie["stage3"],
            greedy=True, stage3_intent=True, strict_given=True, collect_kl=True,
            verbs_open=s3.v2.HR.HYBRID_VERBS_OPEN, max_changes=s3.v2.HR.HYBRID_MAX_CHANGES,
            g_order=bank_tie["order"],
        )
        loss = s3.bank_policy(out, bank_tie)
    loss.backward()
    assert op.stage3.kind.bias.grad is not None
    assert float(op.stage3.kind.bias.grad.abs().max()) <= 1e-6
    assert float(op.stage3.kind.weight.grad.abs().max()) <= 1e-6


def test_op_intent_rotation_invariance_masking_and_validation():
    from net.common.intent import D_OP_INTENT, EFFECTS, encode_op_intent_features
    from net.operative import frame as FR

    G = 6
    groups = GR.Groups.empty(2, 6, G, "cpu")
    groups.on[0, 0] = True
    groups.on[0, 1] = True
    groups.on[0, 2] = True  # active, no intent entry
    groups.on[0, 3] = False # inactive, has intent entry -> must stay strictly 0
    groups.cx[0, :4] = torch.tensor([10.0, 74.0, -20.0, 999.0])
    groups.cz[0, :4] = torch.tensor([-50.0, -10.0, 15.0, -999.0])
    groups.cx[0, 3] = float("nan")  # inactive NaN must stay strictly 0.0

    groups.on[1, 0] = True
    groups.on[1, 1] = False
    groups.cx[1, 0], groups.cz[1, 0] = 0.0, 0.0

    intents = [
        {
            0: IntentState(0, (0,), (10.0 + 128.0, -50.0 + 64.0, 0.0, 80.0, 40.0), "PRESSURE", 1, 90.0, "RUN"),
            1: IntentState(1, (1,), (74.0, -10.0, 0.0, 80.0, 40.0), "CONTROL", 1, 0.0, "WALK"),  # self sync_to
            3: IntentState(3, (3,), (1.0, 2.0, 0.0, 80.0, 40.0), "SUPPORT", 0, 10.0, "RUN"),     # inactive group
        },
        {
            0: IntentState(0, (2,), (0.0, 25.0, 0.0, 80.0, 40.0), "DISENGAGE", 1, 300.0, "WALK"),  # inactive partner
        },
    ]
    axes = FR.Axes(
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([35.0, 120.0]),
        {"on": torch.tensor([False, False])},
    )
    f0 = encode_op_intent_features(intents, groups, axes, sec=30.0)
    assert f0.shape == (2, G, D_OP_INTENT)
    assert f0.dtype == torch.float32
    assert torch.isfinite(f0).all()

    # Exact feature semantics check.
    assert f0[0, 0, EFFECTS.index("PRESSURE")].item() == 1.0
    assert f0[0, 0, 4].item() == 1.0  # RUN
    assert f0[0, 0, 5].item() == pytest.approx((90.0 - 30.0) / 180.0)
    assert f0[0, 0, 6].item() == 1.0  # valid active partner 1
    assert f0[0, 0, 11].item() == 1.0

    # Self sync_to, inactive partner, absent intent, and inactive group with NaN coords.
    assert f0[0, 1, 6:9].abs().max().item() == 0.0
    assert f0[0, 1, 11].item() == 1.0
    assert f0[0, 2].abs().max().item() == 0.0
    assert f0[0, 3].abs().max().item() == 0.0
    assert f0[1, 0, 6:9].abs().max().item() == 0.0
    assert f0[1, 0, 5].item() == pytest.approx(1.0)  # clamped +1.0
    assert f0[1, 0, 11].item() == 1.0

    # 180° rotation + origin shift invariance.
    groups_r = GR.Groups.empty(2, 6, G, "cpu")
    groups_r.on.copy_(groups.on)
    groups_r.cx.copy_(-groups.cx + 123.0)
    groups_r.cz.copy_(-groups.cz - 456.0)
    intents_r = [
        {
            gid: IntentState(
                g.gid, g.members,
                (-g.goal[0] + 123.0, -g.goal[1] - 456.0, (g.goal[2] + 180.0) % 360.0, g.goal[3], g.goal[4]),
                g.effect, g.sync_to, g.t_effect, g.pace,
            )
            for gid, g in st_b.items()
        }
        for st_b in intents
    ]
    axes_r = FR.Axes(
        torch.tensor([123.0, 123.0]),
        torch.tensor([-456.0, -456.0]),
        (axes.heading + 180.0) % 360.0,
        {"on": torch.tensor([False, False])},
    )
    f180 = encode_op_intent_features(intents_r, groups_r, axes_r, sec=30.0)
    assert float((f0 - f180).abs().max()) < 1e-7

    # Exact bit-equality (0.0) on cardinal axes (0 vs 180 and 90 vs 270).
    axes_card = FR.Axes(
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, 90.0]),
        {"on": torch.tensor([False, False])},
    )
    axes_card_r = FR.Axes(
        torch.tensor([123.0, 123.0]),
        torch.tensor([-456.0, -456.0]),
        torch.tensor([180.0, 270.0]),
        {"on": torch.tensor([False, False])},
    )
    fc0 = encode_op_intent_features(intents, groups, axes_card, sec=30.0)
    fc180 = encode_op_intent_features(intents_r, groups_r, axes_card_r, sec=30.0)
    assert float((fc0 - fc180).abs().max()) == 0.0

    with pytest.raises(ValueError, match="len\\(intents\\)"):
        encode_op_intent_features(intents[:1], groups, axes, sec=30.0)


def test_stage3_final_wiring_backward_compat_zero_diff(tmp_path):
    from pathlib import Path
    from net.operative import ckpt as OC

    torch.manual_seed(31)
    op_ref = net_v2.OperativeNet2().eval()
    _, _, bank = _make_fork_bank(op_ref, coord_has_adapter=False, iteration=0)
    assert "op_intent" in bank["inputs"]
    inp_with = dict(bank["inputs"])
    inp_without = {k: v for k, v in inp_with.items() if k != "op_intent"}

    new_keys = (
        "stage3.trend_risk_to_summary.weight",
        "stage3.trend_risk_to_summary.bias",
        "stage3.intent_to_tokens.weight",
        "stage3.intent_to_tokens.bias",
    )

    def assert_zero_diff(model, label):
        with torch.no_grad():
            o_with, _ = model(
                inp_with, bank["ctx"], greedy=True, collect_kl=True, stage3_intent=True, g_order=bank["order"],
            )
            o_without, _ = model(
                inp_without, bank["ctx"], greedy=True, collect_kl=True, stage3_intent=True, g_order=bank["order"],
            )
        assert float((o_with["trend"] - o_without["trend"]).abs().max()) == 0.0, label
        assert float((o_with["lp"] - o_without["lp"]).abs().max()) == 0.0, label
        for (n1, s1, _), (n2, s2, _) in zip(o_with["kl_steps"], o_without["kl_steps"], strict=True):
            assert n1 == n2
            assert float((s1 - s2).abs().max()) == 0.0, f"{label}:{n1}"
        for k in o_with["act"]:
            assert torch.equal(o_with["act"][k], o_without["act"][k]), f"{label}:act.{k}"
        for k in o_with["stage3"]:
            assert torch.equal(o_with["stage3"][k], o_without["stage3"][k]), f"{label}:stage3.{k}"

    # (1) Synthetic Stage 3 checkpoint missing the 4 new keys (via OC.restore).
    sd_s3_old = {k: v for k, v in op_ref.state_dict().items() if k not in new_keys}
    p_s3_old = tmp_path / "op_s3_old.pt"
    torch.save({"kind": OC.KIND_V2, "groups": 40, "d_model": 128, "with_v_rem": True, "net": sd_s3_old}, p_s3_old)
    op_s3_old, _, ck_s3_old = OC.restore(str(p_s3_old), "cpu")
    op_s3_old.eval()
    assert ck_s3_old["padded"] is True
    assert len(ck_s3_old["padded_keys"]) == 4
    assert_zero_diff(op_s3_old, "synthetic_s3_old")

    # (2) Legacy Stage 2 checkpoint missing all stage3.* keys.
    sd_s2 = {k: v for k, v in op_ref.state_dict().items() if not k.startswith("stage3.")}
    p_s2 = tmp_path / "op_s2.pt"
    torch.save({"kind": OC.KIND_V2, "groups": 40, "d_model": 128, "with_v_rem": True, "net": sd_s2}, p_s2)
    op_s2, _, _ = OC.restore(str(p_s2), "cpu")
    op_s2.eval()
    assert_zero_diff(op_s2, "legacy_s2")

    # (3) Real v8_op_best.pt if present in worktree.
    v8_path = Path(__file__).resolve().parents[2] / "tmp" / "s3v8" / "ckpt" / "v8_op_best.pt"
    if v8_path.is_file():
        op_v8, _, ck_v8 = OC.restore(str(v8_path), "cpu")
        op_v8.eval()
        assert ck_v8["padded"] is True
        for k in new_keys:
            assert float(op_v8.state_dict()[k].abs().max()) == 0.0
        assert_zero_diff(op_v8, "v8_op_best")


def test_stage3_final_wiring_nonzero_effect_and_gradients_fp32_bf16():
    torch.manual_seed(41)
    op = net_v2.OperativeNet2().eval()
    op._coord_has_adapter = False
    _, _, bank = _make_fork_bank(op, coord_has_adapter=False, iteration=0)
    bank["utility"] = torch.tensor([[0.0, 0.2, 0.9, 0.4, 1.0, 0.3]])

    # Baseline with 0-init.
    with torch.no_grad():
        base_out = s3.replay(op, bank, coord_has_adapter=False)
        op.stage3.intent_to_tokens.weight.normal_(0.0, 0.2)
        op.stage3.intent_to_tokens.bias.normal_(0.0, 0.05)
        op.stage3.trend_risk_to_summary.weight.normal_(0.0, 0.5)
        op.stage3.trend_risk_to_summary.bias.normal_(0.0, 0.05)
        op.stage3.trend[-1].bias[4] = 1.5
        op.stage3.trend[-1].bias[1] = -0.8
        mod_out = s3.replay(op, bank, coord_has_adapter=False)

    def max_kl_step_diff(a, b):
        return max(float((s1 - s2).abs().max()) for (_, s1, _), (_, s2, _) in zip(a["kl_steps"], b["kl_steps"], strict=True))

    assert max_kl_step_diff(base_out, mod_out) > 1e-3

    # Verify intent_to_tokens and trend_risk_to_summary each individually change outputs.
    inp_no_int = {k: v for k, v in bank["inputs"].items() if k != "op_intent"}
    with torch.no_grad():
        no_int_out = s3.replay(op, dict(bank, inputs=inp_no_int), coord_has_adapter=False)
    assert max_kl_step_diff(mod_out, no_int_out) > 1e-3

    saved_risk = (op.stage3.trend_risk_to_summary.weight.detach().clone(), op.stage3.trend_risk_to_summary.bias.detach().clone())
    with torch.no_grad():
        op.stage3.trend_risk_to_summary.weight.zero_()
        op.stage3.trend_risk_to_summary.bias.zero_()
        no_risk_out = s3.replay(op, bank, coord_has_adapter=False)
        op.stage3.trend_risk_to_summary.weight.copy_(saved_risk[0])
        op.stage3.trend_risk_to_summary.bias.copy_(saved_risk[1])
    assert max_kl_step_diff(mod_out, no_risk_out) > 1e-3

    # Replay gradients in fp32 and CPU bf16 autocast.
    for use_bf16 in (False, True):
        op.zero_grad(set_to_none=True)
        ctx_mgr = torch.autocast("cpu", dtype=torch.bfloat16) if use_bf16 else torch.enable_grad()
        with ctx_mgr:
            out = s3.replay(op, bank, coord_has_adapter=False)
            loss = s3.bank_policy(out, bank)
        loss.backward()
        for name, param in (
            ("intent_w", op.stage3.intent_to_tokens.weight),
            ("intent_b", op.stage3.intent_to_tokens.bias),
            ("risk_w", op.stage3.trend_risk_to_summary.weight),
            ("risk_b", op.stage3.trend_risk_to_summary.bias),
        ):
            assert param.grad is not None, f"{name} bf16={use_bf16}"
            assert torch.isfinite(param.grad).all(), f"{name} bf16={use_bf16}"
            assert float(param.grad.abs().max()) > 0.0, f"{name} bf16={use_bf16}"


def test_op_intent_sim_bridge_bit_parity():
    from bridge.companion import hybrid_chain as HC

    torch.manual_seed(53)
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    bb = RelEntityBackboneV2().eval()
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    card = cards(st, "cpu").float()
    doc = parity.doc_of_sim(st, 0, 0, own=1)
    doc["t"] = 0
    plan = (
        IntentState(0, (0, 3), (0.0, -60.0, 0.0, 160.0, 80.0), "PRESSURE", 1, 45.0, "RUN"),
        IntentState(1, (1, 2, 4), (25.0, -60.0, 5.0, 160.0, 160.0), "SUPPORT", 0, 72.0, "WALK"),
    )
    spec = dict(
        st=st, card=card, destroy=torch.tensor([True]), enemy_scripts=["nearest"],
        nav_list=[None], plans=[plan], uid_to_slot=None,
    )
    roll = HybridRollout(
        spec, op, tac, parity.P, "cpu", rel_backbone=bb, stage3_intent=True, check_parcels=False,
    )
    raw = roll.seer.peek(roll.st)
    roll.push_history_once(raw)
    roll.ensure_initial_deployment(raw, torch.tensor([False]))
    sim_inp = roll._build_op_input(raw, 0)
    assert "op_intent" in sim_inp

    captured = {}

    def _capture_pre(_mod, args, _kwargs):
        captured["op_intent"] = args[0]["op_intent"].detach().clone()

    uid_by_name = {u["n"]: idx for idx, u in enumerate(doc["units"]) if u["side"] == 1}
    hc = HC.HybridChain(
        op, tac, op_greedy=True, tac_greedy=True, own=1, task="destroy", device="cpu",
        rel_backbone=bb, tactic_rel_backbone=bb, stage3_intent=True, check=False,
        plans={doc["batch"]: {
            "task": "destroy",
            "uid_by_name": uid_by_name,
            "groups": [
                dict(
                    gid=g.gid, members=list(g.members), goal=list(g.goal),
                    effect=g.effect, sync_to=g.sync_to, t_effect=g.t_effect, pace=g.pace,
                )
                for g in plan
            ],
        }},
    )
    hook = op.register_forward_pre_hook(_capture_pre, with_kwargs=True)
    try:
        hc.decide(doc)
    finally:
        hook.remove()
    assert "op_intent" in captured
    assert torch.equal(sim_inp["op_intent"], captured["op_intent"])


def test_stage3_coupled_param_groups_backoff_stopgrad_and_has_intent_mask():
    from pathlib import Path
    from net.operative import ckpt as OC

    torch.manual_seed(61)
    v8_path = Path(__file__).resolve().parents[2] / "tmp" / "s3v8" / "ckpt" / "v8_op_best.pt"
    if v8_path.is_file():
        op, _, _ = OC.restore(str(v8_path), "cpu")
        op.eval()
    else:
        op = net_v2.OperativeNet2().eval()
    op._coord_has_adapter = False
    ref = copy.deepcopy(op).eval().requires_grad_(False)
    ref._coord_has_adapter = False

    # Disjoint partition check across legacy / head_extra / coupled param groups.
    all_ids = {id(p) for p in op.parameters()}
    leg = list(op.legacy_parameters())
    hed = list(op.stage3_head_parameters())
    cpl = list(op.stage3_coupled_parameters())
    assert len(leg) + len(hed) + len(cpl) == len(all_ids)
    assert {id(p) for p in leg} | {id(p) for p in hed} | {id(p) for p in cpl} == all_ids
    assert {id(p) for p in hed} | {id(p) for p in cpl} == {id(p) for p in op.stage3_parameters()}

    # (1) First replay_epochs gated_step from 0-init succeeds and updates intent_to_tokens & trend_risk_to_summary.
    _, _, bank = _make_fork_bank(ref, coord_has_adapter=False, iteration=0)
    bank["utility"] = torch.tensor([[0.0, 0.2, 0.9, 0.4, 1.0, 0.3]])
    bank["trend"] = torch.tensor([[0.2, -0.3, 0.1, -0.1, 1.0, 0.0]])
    del bank["start"], bank["collect_o2"], bank["legacy"]
    for p in op.legacy_parameters():
        p.requires_grad_(False)
    args = SimpleNamespace(
        K=6, train_t4_adapter=False, coord_has_adapter=False,
        lr=3e-5, s3_lr_mult=10., kl_cap=.015, s3_kl_cap=.15,
        replay_epochs=1, kl_mode="mean", atomic_ce_weight=0.,
        anchor_kl_coef=0.05, s3_anchor_kl_coef=0.02, min_u_spread=.05,
        bf16_nets=False,
    )
    opt = s3.optimizer(op, None, args)
    assert [g["budget_idx"] for g in opt.param_groups] == [0, 1, "both"]
    assert opt.param_groups[2]["lr"] == pytest.approx(args.lr * 3.0)
    before_int_w = op.stage3.intent_to_tokens.weight.detach().clone()
    before_risk_w = op.stage3.trend_risk_to_summary.weight.detach().clone()
    before_risk_b = op.stage3.trend_risk_to_summary.bias.detach().clone()
    rt = SimpleNamespace(op=op, tac=None, args=args)
    assert s3.replay_epochs(rt, opt, ref, [dict(bank)]) == 1
    assert op.stage3.intent_to_tokens.weight.grad is not None
    assert torch.isfinite(op.stage3.intent_to_tokens.weight.grad).all()
    assert float(op.stage3.intent_to_tokens.weight.grad.abs().max()) > 0.0
    assert op.stage3.trend_risk_to_summary.bias.grad is not None
    assert torch.isfinite(op.stage3.trend_risk_to_summary.bias.grad).all()
    assert float(op.stage3.trend_risk_to_summary.bias.grad.abs().max()) > 0.0
    assert float((op.stage3.intent_to_tokens.weight.detach() - before_int_w).abs().max()) > 0.0
    assert float((op.stage3.trend_risk_to_summary.bias.detach() - before_risk_b).abs().max()) > 0.0

    # (2) Stop-grad check: policy loss through trend_risk_to_summary/trend_to_summary gives ZERO grad to trend.*.
    op.zero_grad(set_to_none=True)
    with torch.no_grad():
        if float(op.stage3.trend_risk_to_summary.weight.abs().max()) == 0.0:
            op.stage3.trend_risk_to_summary.weight.copy_(before_risk_w + 0.01)
    out_sg = s3.replay(op, bank, coord_has_adapter=False)
    s3.bank_policy(out_sg, bank).backward()
    for name, param in op.stage3.trend.named_parameters():
        assert param.grad is None or float(param.grad.abs().max()) == 0.0, f"trend leak: {name}"

    # (3) Coupled backoff: when ONLY budgets[0] > caps[0] and legacy is frozen, coupled shrinks while head_extra does not.
    op2 = net_v2.OperativeNet2().eval()
    for p in op2.legacy_parameters():
        p.requires_grad_(False)
    opt2 = s3.optimizer(op2, None, args)
    init_head = op2.stage3.kind.bias.detach().clone()
    init_cpl = {n: p.detach().clone() for n, p in op2.stage3.named_parameters() if n.startswith(op2._STAGE3_COUPLED_PREFIXES)}
    calls = {"n": 0}

    def fake_obj():
        calls["n"] += 1
        pol = (
            op2.stage3.kind.bias.sum()
            + op2.stage3.trend_to_summary.bias.sum()
            + op2.stage3.trend_risk_to_summary.bias.sum()
            + op2.stage3.intent_to_tokens.bias.sum()
        )
        aux = pol.new_zeros(())
        # call 1: pre-step; call 2: trial 0 (only legacy KL violated); call 3: trial 1 (accepted).
        if calls["n"] == 2:
            kl = torch.tensor([0.05, 0.01])
        else:
            kl = torch.tensor([0.01, 0.01])
        return pol, aux, kl

    assert s3.shared.gated_step(opt2, fake_obj, (0.015, 0.15), kl_weight=0.0) is True
    # Full AdamW step magnitude for a constant unit gradient at step 1 is lr.
    head_delta = float((op2.stage3.kind.bias.detach() - init_head).abs().max())
    assert head_delta == pytest.approx(args.lr * args.s3_lr_mult, rel=0.05)
    for n, p in op2.stage3.named_parameters():
        if n in ("trend_to_summary.bias", "trend_risk_to_summary.bias", "intent_to_tokens.bias"):
            cpl_delta = float((p.detach() - init_cpl[n]).abs().max())
            assert cpl_delta == pytest.approx(0.5 * args.lr * min(args.s3_lr_mult, 3.0), rel=0.05), n

    # (4) Active group with has_intent == 0 produces exact 0.0 tok_intent even with non-zero bias.
    op3 = net_v2.OperativeNet2().eval()
    with torch.no_grad():
        op3.stage3.intent_to_tokens.weight.normal_(0.0, 0.5)
        op3.stage3.intent_to_tokens.bias.fill_(3.0)
    captured_tok = []
    enc_tok = []

    def _hook_s3(_mod, args_h, _kw):
        captured_tok.append(args_h[0]["tokens"].detach().clone())

    def _hook_enc(_mod, _args_e, out_e):
        enc_tok.append(out_e["tokens"].detach().clone())

    inp_zero = dict(bank["inputs"])
    op_int_z = inp_zero["op_intent"].clone()
    op_int_z[..., :11] = 1.5
    op_int_z[..., 11] = 0.0
    inp_zero["op_intent"] = op_int_z
    h1 = op3.enc.register_forward_hook(_hook_enc)
    h2 = op3.stage3.register_forward_pre_hook(_hook_s3, with_kwargs=True)
    try:
        with torch.no_grad():
            op3(inp_zero, bank["ctx"], greedy=True, stage3_intent=True, g_order=bank["order"])
    finally:
        h1.remove()
        h2.remove()
    assert float((captured_tok[0] - enc_tok[0]).abs().max()) == 0.0


def test_late_forks_cli_parsing_and_single_task_bank(monkeypatch):
    # (1) parse_forks defaults, custom list filtering, and invalid inputs.
    assert s3.parse_forks(None, 900) == [15, 30, 60, 90, 150]
    assert s3.parse_forks(None, 100) == [15, 30, 60, 90]
    assert s3.parse_forks("30, 90, 180, 300, 450, 600", 500) == [30, 90, 180, 300, 450]
    for bad, max_s in (
        ("", 900),
        ("30,,90", 900),
        ("0,30", 900),
        ("-15,60", 900),
        ("+30,60", 900),
        ("1_5,60", 900),
        ("181,300", 900),
        ("30.5,60", 900),
        ("abc", 900),
        ("600,900", 500),
    ):
        with pytest.raises(ValueError):
            s3.parse_forks(bad, max_s)
    # Valid multiple of op_every=15 passes; non-multiple fails even if >= max_sec.
    assert s3.parse_forks("30,600", 900) == [30, 600]
    with pytest.raises(ValueError, match="op_every"):
        s3.parse_forks("30,601", 500)

    # (2) Verify --forks CLI flag parses through main().
    captured_args = {}
    orig_parse = s3.shared.parser

    def spy_parser():
        p = orig_parse()
        orig_pa = p.parse_args

        def pa(argv=None):
            a = orig_pa(argv)
            captured_args["forks"] = a.forks
            raise SystemExit(0)

        p.parse_args = pa
        return p

    monkeypatch.setattr(s3.shared, "parser", spy_parser)
    with pytest.raises(SystemExit):
        s3.main([
            "--strat-ckpt", "s.pt", "--op-ckpt", "o.pt", "--tac-ckpt", "t.pt", "--out-dir", "out",
            "--forks", "30,90,180,300,450,600", "--max-sec", "900",
        ])
    assert captured_args["forks"] == "30,90,180,300,450,600"

    # (3) Late-fork single-task banks (only destroy, or only hold) produce finite loss & grads.
    torch.manual_seed(71)
    op = net_v2.OperativeNet2().eval()
    op._coord_has_adapter = False
    ref = copy.deepcopy(op).eval().requires_grad_(False)
    ref._coord_has_adapter = False
    _, _, base_bank = _make_fork_bank(ref, coord_has_adapter=False, iteration=0)
    for only_destroy in (True, False):
        op_t = copy.deepcopy(ref).requires_grad_(True)
        op_t._coord_has_adapter = False
        bank = dict(
            base_bank,
            utility=torch.tensor([[0.0, 0.3, 0.8, 0.4, 1.0, 0.2]]),
            destroy=torch.tensor([only_destroy]),
            trend=torch.tensor([[0.1, -0.2, 0.05, -0.05, float(only_destroy), 0.0]]),
        )
        del bank["start"], bank["collect_o2"], bank["legacy"]
        out = s3.replay(op_t, bank, coord_has_adapter=False)
        pref = s3.shared.preference(torch.zeros(1, 6), bank["utility"], bank["destroy"])
        assert torch.isfinite(pref)
        pol = s3.bank_policy(out, bank, atomic_ce_weight=0.1)
        assert torch.isfinite(pol)
        args = SimpleNamespace(
            K=6, train_t4_adapter=False, coord_has_adapter=False,
            lr=3e-5, s3_lr_mult=10., kl_cap=.015, s3_kl_cap=.15,
            replay_epochs=1, kl_mode="mean", atomic_ce_weight=0.1,
            anchor_kl_coef=0.05, s3_anchor_kl_coef=0.02, min_u_spread=.05,
            bf16_nets=False,
        )
        opt = s3.optimizer(op_t, None, args)
        rt = SimpleNamespace(op=op_t, tac=None, args=args)
        assert s3.replay_epochs(rt, opt, ref, [bank]) == 1
        assert all(torch.isfinite(p).all() for p in op_t.parameters())

        # informative() allows a late single-task fork (sec=450) with zero errors.
        inf_args = SimpleNamespace(min_u_spread=0.05, fail_on_dead_early_forks=True)
        mask = s3.shared.informative(bank["utility"], torch.tensor([True]), inf_args, sec=450)
        assert bool(mask.all())

    # (4) Returning None from update() (skipped empty late fork) must not increment dry/empty abort counter.
    seq = [None, None, None, 1, None, None, None, None, 1]
    flags = {"disable_assault_fill": False}
    fake_rt = SimpleNamespace(
        args=SimpleNamespace(iters=len(seq), val_every=100, val_drop_patience=0, val_drop_margin=0.0, device="cpu"),
        flags=flags,
        validate=lambda: 0.0,
    )
    s3.shared.train(fake_rt, lambda it: seq[it - 1], lambda _n, _m: None)

    # Genuine zero-update streak still aborts at 3.
    fake_rt2 = SimpleNamespace(
        args=SimpleNamespace(iters=3, val_every=100, val_drop_patience=0, val_drop_margin=0.0, device="cpu"),
        flags=flags,
        validate=lambda: 0.0,
    )
    with pytest.raises(RuntimeError, match="three consecutive zero-update"):
        s3.shared.train(fake_rt2, lambda _it: 0, lambda _n, _m: None)

    # Six consecutive skipped empty late forks also trigger safety abort.
    fake_rt3 = SimpleNamespace(
        args=SimpleNamespace(iters=6, val_every=100, val_drop_patience=0, val_drop_margin=0.0, device="cpu"),
        flags=flags,
        validate=lambda: 0.0,
    )
    with pytest.raises(RuntimeError, match="six consecutive skipped"):
        s3.shared.train(fake_rt3, lambda _it: None, lambda _n, _m: None)
