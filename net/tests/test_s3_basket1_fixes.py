"""Focused behavioral unit & parity tests for Basket 1 Stage 3 bug fixes and health canary."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from contract import test_tactic_bridge_parity_torch as parity
from net.common import health_canary as HC_CANARY
from net.common import intent as INT
from net.common.hybrid_snapshot import HybridRollout
from net.common.intent import IntentState, D_OP_INTENT, encode_op_intent_features, group_live_centroids
from net.common.rel_backbone_v2 import RelEntityBackboneV2
from net.operative import ckpt as OC
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import net_v2
from net.operative import train_operative_s3 as s3
from net.tactic import decide as DC
from net.tactic import net_v4 as TV4
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic.net_v4 import TacticNet4
from net.unit import scripts as SC
from net.unit.ckpt import cards
from sim import battle as sim_battle, scenario


def _make_mock_facts(
    *,
    ranged=None,
    unit_legal=None,
    unit_ranged=None,
    lord_enemy=False,
    count_init=None,
    order_skill=None,
    order_tgt=None,
):
    R, G, K = 1, 2, 4
    d_row = len(RW.ROW)
    x = torch.zeros((R, K, d_row), dtype=torch.float32)
    RI = RW.RI
    pos_m = float(OR.cfg()["pos_m"])
    size_m = float(OR.cfg()["size_m"])
    coords = ((0.0, 0.0), (10.0, 0.0), (0.0, 80.0), (20.0, 80.0))
    for k, (sx, fz) in enumerate(coords):
        x[0, k, RI["right"]] = sx / pos_m
        x[0, k, RI["forward"]] = fz / pos_m
        x[0, k, RI["front_cos"]] = 1.0
        x[0, k, RI["front"]] = 10.0 / size_m
        x[0, k, RI["depth"]] = 10.0 / size_m
    if lord_enemy:
        x[0, 3, OR.LORD_COL] = 1.0

    who = torch.tensor([[RW.OWN_GROUP, RW.OWN_GROUP, RW.ENEMY_TARGET, RW.ENEMY_TARGET]], dtype=torch.long)
    mask = torch.ones((R, K), dtype=torch.bool)
    slot = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    rr = dict(rows=x, who=who, mask=mask, slot=slot)
    ctx = SimpleNamespace(
        my=torch.tensor([[0, 1]], dtype=torch.long),
        able=torch.ones((R, G), dtype=torch.bool),
        rows=torch.tensor([[0, 1]], dtype=torch.long),
    )
    order = dict(
        skill=torch.tensor([[SC.HOLD, SC.HOLD]], dtype=torch.long) if order_skill is None else order_skill,
        tgt=torch.tensor([[-1, -1]], dtype=torch.long) if order_tgt is None else order_tgt,
        side=torch.zeros((R, G), dtype=torch.long),
        chase=torch.zeros((R, G), dtype=torch.bool),
        born=torch.zeros((R, G), dtype=torch.float32),
    )
    fx = OR.Facts(rr, ctx, order, ranged=ranged, unit_legal=unit_legal, unit_ranged=unit_ranged)
    w = OR.Walk(fx)
    if count_init is not None:
        w.count[0] = torch.tensor(count_init, dtype=torch.float32)
    return fx, w


def test_task1_mixed_group_shooter_unit_legal_and_parity():
    ul = torch.zeros((1, 2, 4), dtype=torch.bool)
    ul[0, 0, 3] = True  # shooter g0 may only shoot enemy lord row 3

    # Mixed group: ranged=None, unit_ranged=[True, False], melee cap full
    fx_mix, w_mix = _make_mock_facts(
        ranged=None, unit_legal=ul, unit_ranged=torch.tensor([[True, False]]),
        lord_enemy=True, count_init=[2.0, 2.0, 2.0, 2.0],
    )
    assert w_mix.open_standing(0)[0].tolist() == [False, False, False, True]
    assert w_mix.open_standing(1)[0].tolist() == [False, False, False, False]

    # Pre-existing attack order: shooter g0 targeting illegal enemy 2 -> t_valid=False; legal lord 3 -> t_valid=True;
    # melee g1 targeting standing non-lord enemy 2 -> t_valid=True (ignores all-False unit_legal!).
    fx_bad, _ = _make_mock_facts(
        ranged=None, unit_legal=ul, unit_ranged=torch.tensor([[True, False]]),
        lord_enemy=True,
        order_skill=torch.tensor([[SC.ATTACK, SC.ATTACK]]),
        order_tgt=torch.tensor([[2, 2]]),
    )
    assert fx_bad.t_valid[0].tolist() == [False, True]

    fx_ok, _ = _make_mock_facts(
        ranged=None, unit_legal=ul, unit_ranged=torch.tensor([[True, False]]),
        lord_enemy=True,
        order_skill=torch.tensor([[SC.ATTACK, SC.ATTACK]]),
        order_tgt=torch.tensor([[3, 3]]),
    )
    assert fx_ok.t_valid[0].tolist() == [True, False]

    # Pure melee parity
    _, w_pm_old = _make_mock_facts(ranged=None, unit_legal=None, unit_ranged=None, lord_enemy=True)
    _, w_pm_new = _make_mock_facts(ranged=None, unit_legal=ul, unit_ranged=torch.tensor([[False, False]]), lord_enemy=True)
    for g in (0, 1):
        assert torch.equal(w_pm_old.open_standing(g), w_pm_new.open_standing(g))

    # Pure ranged parity (including padding slot mask behavior!)
    ul_pad = torch.zeros((1, 2, 4), dtype=torch.bool)
    ul_pad[0, 0, 2] = True
    _, w_pr_old = _make_mock_facts(ranged=torch.tensor([True]), unit_legal=ul_pad, unit_ranged=None, lord_enemy=True)
    _, w_pr_new = _make_mock_facts(
        ranged=torch.tensor([True]), unit_legal=ul_pad, unit_ranged=torch.tensor([[True, True]]), lord_enemy=True,
    )
    for g in (0, 1):
        assert torch.equal(w_pr_old.open_standing(g), w_pr_new.open_standing(g))


def test_task1_real_t4_mixed_shooter_respects_unit_legal_before_guard():
    """Real TacticNet4 forward pass on a mixed group picks ONLY unit_legal target for shooter g0."""
    torch.manual_seed(11)
    tac = TacticNet4().eval()
    ul = torch.zeros((1, 2, 4), dtype=torch.bool)
    ul[0, 0, 3] = True  # shooter g0 can ONLY shoot row 3
    fx, _ = _make_mock_facts(
        ranged=None, unit_legal=ul, unit_ranged=torch.tensor([[True, False]]), lord_enemy=True,
    )
    B, G, K = 1, 2, 4
    h_full = torch.randn(B, K, tac.d_model)
    e_pairs = torch.zeros(B, G, K, tac.d_edge)
    g_slot = torch.tensor([[0, 1]])
    cand_slot = torch.tensor([[0, 1, 2, 3]])
    vp = torch.zeros(B, G, 7)
    pos_data = dict(
        pos_legal=torch.tensor([[[True, False, False, False, False], [True, False, False, False, False]]]),
        cand_feats=torch.zeros(B, G, 5, TV4.POS_CAND_FEAT_DIM),
    )
    # Force ACT_ATTACK for both slots so pointer legality is exercised directly.
    with torch.no_grad():
        out = tac.forward(
            h_full, e_pairs, g_slot, cand_slot, None, vp, pos_data,
            edges_selected=True,
            is_ranged_g=torch.tensor([[True, False]]),
            g_able=torch.ones(B, G, dtype=torch.bool),
            given={"action": torch.tensor([[TV4.ACT_ATTACK, TV4.ACT_ATTACK]])},
            fx=fx, greedy=True,
        )
    assert out["legal"][0, 0].tolist() == [False, False, False, True]
    assert out["legal"][0, 1].tolist() == [False, False, True, False]
    assert int(out["act"]["target"][0, 0].item()) == 3
    assert int(out["act"]["target"][0, 1].item()) == 2


def test_task2_coord_has_adapter_save_restore_unwrap_and_enforcement(tmp_path):
    torch.manual_seed(7)
    op = net_v2.OperativeNet2().eval()
    bb = RelEntityBackboneV2().eval()
    tac_zero = TacticNet4().eval()
    with torch.no_grad():
        tac_zero.intent_adapter.W2.weight.zero_()

    # Explicit False & True round-trip
    op._coord_has_adapter = False
    p_false = tmp_path / "op_false.pt"
    OC.save_v2_bundle(p_false, op, rel_backbone=bb, stage="stage3", write_sha256=False)
    assert OC.restore_bundle(p_false, "cpu")["net"]._coord_has_adapter is False

    op._coord_has_adapter = True
    p_true = tmp_path / "op_true.pt"
    OC.save_v2_bundle(p_true, op, rel_backbone=bb, stage="stage3", write_sha256=False)
    assert OC.restore_bundle(p_true, "cpu")["net"]._coord_has_adapter is True

    # Inferred from stage3.coord.weight[5:-3] when key absent
    ck_raw = torch.load(p_false, map_location="cpu", weights_only=False)
    ck_raw.pop("coord_has_adapter", None)
    ck_raw["net"]["stage3.coord.weight"].zero_()
    p_inf_f = tmp_path / "op_inf_false.pt"
    torch.save(ck_raw, p_inf_f)
    assert OC.restore_bundle(p_inf_f, "cpu")["net"]._coord_has_adapter is False

    ck_raw2 = copy.deepcopy(ck_raw)
    ck_raw2["net"]["stage3.coord.weight"][5, 0] = 0.05
    p_inf_t = tmp_path / "op_inf_true.pt"
    torch.save(ck_raw2, p_inf_t)
    assert OC.restore_bundle(p_inf_t, "cpu")["net"]._coord_has_adapter is True

    # Legacy non-stage3 defaults to False
    ck_leg = copy.deepcopy(ck_raw)
    ck_leg["net"] = {k: v for k, v in ck_leg["net"].items() if not k.startswith("stage3.")}
    p_leg = tmp_path / "op_legacy.pt"
    torch.save(ck_leg, p_leg)
    assert OC.restore_bundle(p_leg, "cpu")["net"]._coord_has_adapter is False

    # _orig_mod unwrapping (P2-2)
    tac_nz = TacticNet4().eval()
    with torch.no_grad():
        tac_nz.intent_adapter.W2.weight.fill_(0.01)
    op._coord_has_adapter = True
    assert INT.effective_coord_has_adapter(SimpleNamespace(_orig_mod=op), SimpleNamespace(_orig_mod=tac_nz)) is True
    assert INT.effective_coord_has_adapter(SimpleNamespace(_orig_mod=op), SimpleNamespace(_orig_mod=tac_zero)) is False
    op._coord_has_adapter = False
    assert INT.effective_coord_has_adapter(SimpleNamespace(_orig_mod=op), SimpleNamespace(_orig_mod=tac_nz)) is False

    # HybridRollout and HybridChain enforce False when W2 == 0 even if op._coord_has_adapter == True
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    card = cards(st, "cpu").float()
    plan = (
        IntentState(0, (0, 3), (0.0, -60.0, 0.0, 160.0, 80.0), "PRESSURE", 1, 45.0, "RUN"),
        IntentState(1, (1, 2, 4), (25.0, -60.0, 5.0, 160.0, 160.0), "SUPPORT", 0, 72.0, "WALK"),
    )
    spec = dict(st=st, card=card, destroy=torch.tensor([True]), enemy_scripts=["nearest"], nav_list=[None], plans=[plan], uid_to_slot=None)
    op._coord_has_adapter = True
    seen_flags = []
    orig_fwd = op.forward

    def _wrap_fwd(*args, **kwargs):
        seen_flags.append(kwargs.get("coord_has_adapter"))
        return orig_fwd(*args, **kwargs)

    op.forward = _wrap_fwd
    try:
        roll = HybridRollout(spec, op, tac_zero, parity.P, "cpu", rel_backbone=bb, stage3_intent=True, check_parcels=False)
        roll.step_second(sim_battle.step)
        assert seen_flags == [False]

        from bridge.companion import hybrid_chain as HC
        doc = parity.doc_of_sim(st, 0, 0, own=1)
        doc["t"] = 0
        uid_by_name = {u["n"]: idx for idx, u in enumerate(doc["units"]) if u["side"] == 1}
        hc = HC.HybridChain(
            op, tac_zero, op_greedy=True, tac_greedy=True, own=1, task="destroy", device="cpu",
            rel_backbone=bb, tactic_rel_backbone=bb, stage3_intent=True, check=False,
            plans={doc["batch"]: {
                "task": "destroy", "uid_by_name": uid_by_name,
                "groups": [
                    dict(gid=g.gid, members=list(g.members), goal=list(g.goal),
                         effect=g.effect, sync_to=g.sync_to, t_effect=g.t_effect, pace=g.pace)
                    for g in plan
                ],
            }},
        )
        hc.decide(doc)
        assert seen_flags == [False, False]
    finally:
        op.forward = orig_fwd


def test_task3_escalation_skip_op_once_and_live_mask_and_nan():
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    card = cards(st, "cpu").float()
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    bb = RelEntityBackboneV2().eval()
    plan = (IntentState(0, (0, 3), (0.0, -60.0, 0.0, 160.0, 80.0), "CONTROL", -1, 0.0, "WALK"),)
    spec = dict(st=st, card=card, destroy=torch.tensor([False]), enemy_scripts=["nearest"], nav_list=[None], plans=[plan], uid_to_slot=None)
    roll = HybridRollout(spec, op, tac, parity.P, "cpu", rel_backbone=bb, stage3_intent=True, check_parcels=False)
    raw = roll.seer.peek(roll.st).clone()
    I = TR.I
    s_n = raw[..., I["side"]].round().long()
    own = s_n == 1
    raw[..., I["x"]] = torch.where(own, torch.zeros_like(raw[..., I["x"]]), torch.full_like(raw[..., I["x"]], 300.0))
    raw[..., I["z"]] = 0.0
    raw[..., I["hp"]] = 1.0
    raw[..., I["m"]] = 0.0
    raw[..., I["vis"]] = 1.0
    raw[..., I["alive"]] = 1.0
    raw[..., I["r"]] = 0.0
    # Inject NaN into a dead unit (P2-5) -> must NOT poison escalation!
    dead_raw = raw.clone()
    dead_raw[0, 0, I["alive"]] = 0.0
    dead_raw[0, 0, I["hp"]] = float("nan")
    dead_raw[0, 0, I["x"]] = float("nan")

    # Finished battle masked by live_mask=False never escalates (P2-4)
    roll.st.attacker = torch.tensor([1])
    assert roll.escalate_attacker(dead_raw, 60, live_mask=torch.tensor([False])) is False
    assert bool(roll.destroy[0].item()) is False

    # Defender never escalates
    roll.st.attacker = torch.tensor([2])
    assert roll.escalate_attacker(dead_raw, 60, live_mask=torch.tensor([True])) is False

    # Attacker escalates at sec >= 45 despite dead NaN unit
    roll.st.attacker = torch.tensor([1])
    assert roll.escalate_attacker(dead_raw, 30, live_mask=torch.tensor([True])) is False
    assert roll.escalate_attacker(dead_raw, 60, live_mask=torch.tensor([True])) is True
    assert bool(roll.destroy[0].item()) is True
    assert float(roll.cmd_t[0, DC.VERBS.index("destroy")].item()) == 1.0

    # Bank captures coord_has_adapter explicitly (P1-2)
    bank = s3._finalize_bank(
        dict(act={}, stage3={"atomic": torch.zeros(6, dtype=torch.long)}, lp=torch.zeros(6), kl_steps=[]),
        {"a": torch.zeros(6, 2)},
        SimpleNamespace(own=torch.ones(6, 1, dtype=torch.bool)),
        torch.zeros(6, 1, dtype=torch.long),
        torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]]),
        torch.tensor([True]),
        torch.tensor([True]),
        torch.zeros(1, 6),
        SimpleNamespace(min_u_spread=0.0, K=6),
        60, 1,
        coord_has_adapter=False,
    )
    assert bank is not None and bank["coord_has_adapter"] is False


def test_task4_nan_guard_arbitrary_angle_flip_and_bridge_parity():
    G, N = 4, 4
    groups = GR.Groups.empty(1, N, G, device="cpu")
    groups.on[0, 0] = True
    groups.on[0, 1] = True
    groups.member[0, 0] = 0
    groups.member[0, 1] = 0
    groups.cx[0, 0], groups.cz[0, 0] = 100.0, 200.0
    groups.cx[0, 1], groups.cz[0, 1] = 50.0, -30.0

    raw = torch.zeros((1, N, len(TR.RAW)), dtype=torch.float32)
    raw[0, 0, TR.I["alive"]] = 1.0
    raw[0, 0, TR.I["x"]] = 140.0
    raw[0, 0, TR.I["z"]] = 260.0
    raw[0, 1, TR.I["alive"]] = 1.0
    raw[0, 1, TR.I["x"]] = 160.0
    raw[0, 1, TR.I["z"]] = 280.0
    # P1-1: dead unit with NaN coords must NEVER poison group 0 or group 1!
    raw[0, 2, TR.I["alive"]] = 0.0
    raw[0, 2, TR.I["x"]] = float("nan")
    raw[0, 2, TR.I["z"]] = float("nan")
    groups.member[0, 2] = 1

    ucx, ucz = group_live_centroids(raw, groups.members(), groups.cx, groups.cz)
    assert torch.isfinite(ucx).all() and torch.isfinite(ucz).all()
    assert float(ucx[0, 0]) == 150.0 and float(ucz[0, 0]) == 270.0
    assert float(ucx[0, 1]) == 50.0 and float(ucz[0, 1]) == -30.0

    intents = [{
        0: IntentState(0, (0, 1), (100.0, 200.0, 0.0, 80.0, 40.0), "PRESSURE", -1, 60.0, "WALK"),
        1: IntentState(1, (2,), (50.0, -30.0, 0.0, 80.0, 40.0), "CONTROL", -1, 60.0, "WALK"),
    }]
    # P2-6: exact bit-for-bit 180-deg flip invariance on BOTH cardinal AND arbitrary non-cardinal angles!
    field = torch.tensor([[0.0, 0.0, 1000.0, 1000.0]])
    for angle in (0.0, 37.25, 90.0, 123.7):
        axes_a = FR.Axes(torch.zeros(1), torch.zeros(1), torch.tensor([angle], dtype=torch.float64), field)
        axes_b = FR.Axes(torch.zeros(1), torch.zeros(1), torch.tensor([angle + 180.0], dtype=torch.float64), field)
        fa = encode_op_intent_features(intents, groups, axes_a, sec=30.0, unit_cx=ucx, unit_cz=ucz)
        groups_r = groups.clone()
        groups_r.cx = -groups.cx
        groups_r.cz = -groups.cz
        raw_r = raw.clone()
        raw_r[..., TR.I["x"]] = -raw[..., TR.I["x"]]
        raw_r[..., TR.I["z"]] = -raw[..., TR.I["z"]]
        ucx_r, ucz_r = group_live_centroids(raw_r, groups_r.members(), groups_r.cx, groups_r.cz)
        intents_r = [{
            0: IntentState(0, (0, 1), (-100.0, -200.0, angle + 180.0, 80.0, 40.0), "PRESSURE", -1, 60.0, "WALK"),
            1: IntentState(1, (2,), (-50.0, 30.0, angle + 180.0, 80.0, 40.0), "CONTROL", -1, 60.0, "WALK"),
        }]
        fb = encode_op_intent_features(intents_r, groups_r, axes_b, sec=30.0, unit_cx=ucx_r, unit_cz=ucz_r)
        assert float((fa - fb).abs().max()) == 0.0
        assert abs(float(fa[0, 0, 9])) > 1e-3 and abs(float(fa[0, 0, 10])) > 1e-3
        assert float(fa[0, 1, 9]) == 0.0 and float(fa[0, 1, 10]) == 0.0

    # Sim == WH3 bridge bit-parity with nonzero cols 9 & 10
    from bridge.companion import hybrid_chain as HC
    torch.manual_seed(99)
    op = net_v2.OperativeNet2().eval()
    tac = TacticNet4().eval()
    bb = RelEntityBackboneV2().eval()
    st = scenario.build([parity.skirmish(generals=True)], parity.P)
    card = cards(st, "cpu").float()
    plan = (
        IntentState(0, (0, 3), (0.0, -60.0, 0.0, 160.0, 80.0), "PRESSURE", 1, 45.0, "RUN"),
        IntentState(1, (1, 2, 4), (25.0, -60.0, 5.0, 160.0, 160.0), "SUPPORT", 0, 72.0, "WALK"),
    )
    st.u["x"] = st.u["x"] + 35.0
    st.u["z"] = st.u["z"] - 42.0
    doc = parity.doc_of_sim(st, 0, 0, own=1)
    doc["t"] = 0
    spec = dict(st=st, card=card, destroy=torch.tensor([True]), enemy_scripts=["nearest"], nav_list=[None], plans=[plan], uid_to_slot=None)
    roll = HybridRollout(spec, op, tac, parity.P, "cpu", rel_backbone=bb, stage3_intent=True, check_parcels=False)
    raw_s = roll.seer.peek(roll.st)
    roll.push_history_once(raw_s)
    roll.ensure_initial_deployment(raw_s, torch.tensor([False]))
    raw_shifted = raw_s.clone()
    raw_shifted[..., TR.I["x"]] = raw_s[..., TR.I["x"]] + 25.0
    raw_shifted[..., TR.I["z"]] = raw_s[..., TR.I["z"]] - 18.0
    doc_shifted = copy.deepcopy(doc)
    for u in doc_shifted["units"]:
        u["x"] = float(u["x"]) + 25.0
        u["z"] = float(u["z"]) - 18.0
    uid_by_name = {u["n"]: idx for idx, u in enumerate(doc["units"]) if u["side"] == 1}
    captured = {}

    def _cap(_m, args, _kw):
        captured["op_intent"] = args[0]["op_intent"].detach().clone()

    hc = HC.HybridChain(
        op, tac, op_greedy=True, tac_greedy=True, own=1, task="destroy", device="cpu",
        rel_backbone=bb, tactic_rel_backbone=bb, stage3_intent=True, check=False,
        plans={doc["batch"]: {
            "task": "destroy", "uid_by_name": uid_by_name,
            "groups": [
                dict(gid=g.gid, members=list(g.members), goal=list(g.goal),
                     effect=g.effect, sync_to=g.sync_to, t_effect=g.t_effect, pace=g.pace)
                for g in plan
            ],
        }},
    )
    hc.decide(doc)
    sim_inp_15 = roll._build_op_input(raw_shifted, 15)
    hc.groups = roll.groups.clone()
    doc_shifted["t"] = 15000
    hook = op.register_forward_pre_hook(_cap, with_kwargs=True)
    try:
        hc.decide(doc_shifted)
    finally:
        hook.remove()
    assert "op_intent" in captured
    assert float(sim_inp_15["op_intent"][0, 0, 9].abs()) > 1e-3
    assert float(sim_inp_15["op_intent"][0, 0, 10].abs()) > 1e-3
    assert torch.equal(sim_inp_15["op_intent"], captured["op_intent"])


def test_task5_health_canary_safety_fp64_and_pure_wd(tmp_path):
    # P1-5: refuse overwriting checkpoint or .sha256 sidecar
    fake_ckpt = tmp_path / "op.pt"
    fake_ckpt.write_bytes(b"weights")
    fake_sha = tmp_path / "op.pt.sha256"
    fake_sha.write_text("abc  op.pt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        HC_CANARY._check_out_safe(fake_ckpt, (fake_ckpt,))
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        HC_CANARY._check_out_safe(fake_sha, (fake_ckpt,))

    # P2-9: FP64 variance precision on [0.5, 0.5001]
    cs = HC_CANARY._ColStats()
    cs.update(torch.tensor([[0.5], [0.5001]], dtype=torch.float32))
    s = cs.summary()
    assert abs(s["std"][0] - 5e-5) < 1e-6

    # P2-10: +1% weight growth is NOT pure_wd; 0.999x shrink IS pure_wd
    p_ref = tmp_path / "ref.pt"
    p_cur = tmp_path / "cur.pt"
    w_a = torch.randn(8, 16)
    w_b = torch.randn(8, 16)
    w_z = torch.zeros(4, 16)
    torch.save({"net": {"wd.weight": w_a, "grow.weight": w_b, "zero.weight": w_z}}, p_ref)
    torch.save({"net": {"wd.weight": w_a * 0.999, "grow.weight": w_b * 1.01, "zero.weight": w_z}}, p_cur)
    wd = HC_CANARY._compare_op_checkpoints(p_cur, p_ref)
    assert "zero.weight" in wd["dead_zero_layers"]
    assert "wd.weight" in wd["pure_wd_layers"]
    assert "grow.weight" not in wd["pure_wd_layers"]

    # P1-4: _PlayerProxy reads orig_player.last["act"] & ["k"] (NOT converted NetPlayer output)
    ul = torch.zeros((1, 2, 4), dtype=torch.bool)
    ul[0, 0, 3] = True  # only enemy 3 is legal for shooter g0
    fx = SimpleNamespace(
        unit_ranged=torch.tensor([[True, False]]),
        unit_legal=ul,
        ranged=None,
        able=torch.tensor([[True, True]]),
    )
    view = SimpleNamespace(fx=fx)

    class _FakeNetPlayer:
        def __init__(self):
            self.last = None

        def __call__(self, _v):
            # Raw T4 output stored on `.last` has illegal shooter pick k=2 (g0) + legal melee pick k=2 (g1).
            self.last = {
                "act": {"action": torch.tensor([[TV4.ACT_ATTACK, TV4.ACT_ATTACK]])},
                "k": torch.tensor([[2, 2]]),
            }
            # Returned converted order dict deliberately omits `act` and `k` (matches real NetPlayer).
            return {"skill": torch.tensor([[SC.ATTACK, SC.ATTACK]]), "tgt": torch.tensor([[2, 2]])}

    seen = []
    proxy = HC_CANARY._PlayerProxy(
        _FakeNetPlayer(),
        lambda v, ro: seen.append(HC_CANARY._eval_mixed_shooter_pick(v, ro)),
    )
    ret = proxy(view)
    assert "act" not in ret and "k" not in ret
    assert seen == [(1, 1, 0)]  # 1 mixed-shooter attack pick, 1 invalid pre-mask!
