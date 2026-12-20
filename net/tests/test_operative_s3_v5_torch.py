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
