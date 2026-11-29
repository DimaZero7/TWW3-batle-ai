"""Wave 1 + Complete Targeted Stage unit tests covering Strategist S0-3, Operative O0-2/O0-3, and Tactic Stage 4:
- Torch-free tests run on host CPU (.venv without PyTorch): teacher rules, passport thresholds,
  parent teacher-conflict == 0.0, scene/twin generation & balance across all drills.
- Torch tests (skipped cleanly when torch is absent, executed inside CPU container) verify exact
  zero_diff == 0.0 for StratNet3/OpNet2/OpNet3/TacticNet2 and orders.fill_default cdl brace.
"""
import pytest

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import train_o2 as TRO2
from net.operative import train_o3 as TRO3
from net.strategist import s3_cover as S3C
from net.strategist import s3_scenes as S3S
from net.strategist import train_s3 as TR3
from net.tactic import exam_stage4 as E4
from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4


def test_strategist_s3_rules_and_scenes():
    cf1 = TR3.verify_teacher_conflict_s1(n=16)
    assert cf1["conflict_rate"] == 0.0
    sp = S3S.set_specs(20, 620_000_000, "S")
    assert len(sp) == 20
    causes = [s for s in sp if s["s3"]["cause"]]
    twins = [s for s in sp if not s["s3"]["cause"]]
    assert len(causes) == 10 and len(twins) == 10
    assert {s["s3"]["kind"] for s in twins} == set(S3S.TWIN_KINDS)
    for s in causes:
        assert S3C.label_s3(s) > 0
    for s in twins:
        assert S3C.label_s3(s) == 0


def test_operative_o2_o3_rules_conflict_and_scenes():
    tbl2 = O2.table_o2()
    assert len(tbl2) >= 18
    cf2 = TRO2.verify_teacher_conflict_o1()
    assert cf2["conflict_rate"] == 0.0
    sp2 = SO2.set_specs(24, 720_000_000, "S", include_ls=True)
    assert len(sp2) == 24
    twins2 = [s for s in sp2 if not s["o2"]["cause"]]
    assert {s["o2"]["kind"] for s in twins2} == set(SO2.TWIN_KINDS)
    assert all(s["o2"]["teacher"] is None for s in twins2)

    tbl3 = O3.table_o3()
    assert len(tbl3) >= 15
    cf3 = TRO3.verify_teacher_conflict_o1_o2()
    assert cf3["conflict_rate"] == 0.0
    sp3 = SO3.set_specs(20, 770_000_000, "S")
    assert len(sp3) == 20
    # Strict range disjointness: train <= 145 m, held==range_m >= 160 m
    sp3_tr = SO3.set_specs(20, 750_000_000, "train")
    sp3_h = SO3.held_specs(n=40, seed0=780_000_000)
    assert max(O3.own_eff_range_keys(s["mine"]) for s in sp3_tr) <= 145.0
    assert min(O3.own_eff_range_keys(s["mine"]) for s in sp3_h if s["held"] == "range_m") >= 160.0


def test_tactic_stage4_rules_and_scenes():
    res = S4.verify_rules_numpy()
    assert res["passed"] is True
    sp = S4S.set_specs(36, 810_000_000, split="S4")
    assert len(sp) == 36
    assert {s["s4"]["drill"] for s in sp} == set(S4S.DRILLS)
    assert sum(1 for s in sp if s["s4"]["cause"]) == 18
    assert sum(1 for s in sp if not s["s4"]["cause"]) == 18


def test_torch_zero_diff_and_cdl_brace():
    torch = pytest.importorskip("torch")
    from net.tactic import heads as HD

    # 1. Verify TacticNet2 0-col / 10-col / 12-col backward-compatible load_state_dict pad
    net_old = HD.TacticNet2(card=False).eval()
    sd_0 = {k: v for k, v in net_old.state_dict().items() if "subtype" not in k and "l1_front" not in k}
    net_new = HD.TacticNet2(card=False).eval()
    net_new.load_state_dict(sd_0, strict=True)
    assert float(net_new.enc.subtype.weight.abs().max().item()) == 0.0
    assert float(net_new.enc.subtype.bias.abs().max().item()) == 0.0
    assert float(net_new.ptr.l1_front.weight.abs().max().item()) == 0.0

    # 2. Verify cdl brace companion (both verb='hold' and verb='destroy')
    br = E4._verify_cdl_brace_torch()
    assert br["passed"] is True

    # 3. Verify StratNet3 zero-diff init from fresh StratNet2
    from net.strategist import s2_forest as S2F
    s2 = S2F.StratNet2(card=False).eval()
    s3 = S3C.StratNet3(card=False).load_from_s2(s2).eval()
    assert float(s3.s1.weight[:, -2:].abs().max().item()) == 0.0
    assert float(s3.c2.weight.abs().max().item()) == 0.0

    # 4. Verify OpNet2 & OpNet3 zero-diff init from fresh OpNet1
    from net.operative import heads as OHD
    o1 = OHD.OpNet1(card=False, pick=True).eval()
    o2 = O2.OpNet2(card=False).load_from_o1(o1).eval()
    o3 = O3.OpNet3(card=False).load_from_o2(o2).eval()
    assert float(o2.mission.weight[:, 2:].abs().max().item()) == 0.0
    assert float(o2.s1.weight[:, -1:].abs().max().item()) == 0.0
    assert float(o2.pick.weight[2:].abs().max().item()) == 0.0
    assert float(o2.lm2.weight.abs().max().item()) == 0.0
    assert float(o3.lr2.weight.abs().max().item()) == 0.0
    assert float(o3.pick.weight[3:].abs().max().item()) == 0.0
