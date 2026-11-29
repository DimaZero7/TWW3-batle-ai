"""Wave 1 unit tests covering all 3 tracks (Strategist S0-3, Operative O0-2, Tactic Stage 4 Wave 1):
- Torch-free tests run on host CPU (.venv without PyTorch): teacher rules, passport thresholds,
  parent teacher-conflict == 0.0, scene/twin generation & balance across all 7 drills.
- Torch tests (skipped cleanly when torch is absent, executed inside container) verify exact
  zero_diff == 0.0 for StratNet3/OpNet2/TacticNet2 subtype bypass and orders.fill_default cdl brace.
"""
import pytest

from net.operative import o2_assault as O2
from net.operative import scenes_o2 as SO2
from net.operative import train_o2 as TRO2
from net.strategist import s3_cover as S3C
from net.strategist import s3_scenes as S3S
from net.strategist import train_s3 as TR3
from net.tactic import exam_stage4 as E4
from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4


def test_strategist_s3_rules_and_scenes():
    # S0-1 conflict == 0.0
    cf1 = TR3.verify_teacher_conflict_s1(n=16)
    assert cf1["conflict_rate"] == 0.0
    # Scene generation: balanced cause + all 4 paired quiet twins
    sp = S3S.set_specs(16, 620_000_000, "S")
    assert len(sp) == 16
    causes = [s for s in sp if s["s3"]["cause"]]
    twins = [s for s in sp if not s["s3"]["cause"]]
    assert len(causes) == 8 and len(twins) == 8
    assert {s["s3"]["kind"] for s in twins} == set(S3S.TWIN_KINDS)
    for s in causes:
        assert S3C.label_s3(s) > 0
    for s in twins:
        assert S3C.label_s3(s) == 0


def test_operative_o2_rules_conflict_and_scenes():
    tbl = O2.table_o2()
    assert len(tbl) == 18
    cf = TRO2.verify_teacher_conflict_o1()
    assert cf["conflict_rate"] == 0.0
    sp = SO2.set_specs(24, 720_000_000, "S", include_ls=True)
    assert len(sp) == 24
    twins = [s for s in sp if not s["o2"]["cause"]]
    assert {s["o2"]["kind"] for s in twins} == set(SO2.TWIN_KINDS)
    assert all(s["o2"]["teacher"] is None for s in twins)


def test_tactic_stage4_rules_conflict_and_scenes():
    res = S4.verify_rules_numpy()
    assert res["passed"] is True
    cf = E4._conflict_audit_numpy()
    assert cf["t01_roster_large_count"] == 0
    assert cf["TS12_TS5_TS7_conflict"] == 0.0
    assert cf["TS34_TS5_TS7_conflict"] == 0.0
    sp = S4S.set_specs(24, 810_000_000, split="S4")
    assert len(sp) == 24
    assert {s["s4"]["drill"] for s in sp} == set(S4S.DRILLS)
    assert sum(1 for s in sp if s["s4"]["cause"]) == 12
    assert sum(1 for s in sp if not s["s4"]["cause"]) == 12


def test_torch_zero_diff_and_cdl_brace():
    torch = pytest.importorskip("torch")
    from net.tactic import heads as HD

    # 1. Verify TacticNet2 zero-init subtype bypass & backward-compatible load_state_dict pad
    net_old = HD.TacticNet2(card=False).eval()
    sd_old = {k: v for k, v in net_old.state_dict().items() if "subtype" not in k}
    net_new = HD.TacticNet2(card=False).eval()
    net_new.load_state_dict(sd_old, strict=True)
    assert float(net_new.enc.subtype.weight.abs().max().item()) == 0.0
    assert float(net_new.enc.subtype.bias.abs().max().item()) == 0.0

    # 2. Verify cdl brace companion
    br = E4._verify_cdl_brace_torch()
    assert br["passed"] is True

    # 3. Verify StratNet3 zero-diff init from fresh StratNet2
    from net.strategist import s2_forest as S2F
    s2 = S2F.StratNet2(card=False).eval()
    s3 = S3C.StratNet3(card=False).load_from_s2(s2).eval()
    assert float(s3.s1.weight[:, -2:].abs().max().item()) == 0.0
    assert float(s3.c2.weight.abs().max().item()) == 0.0

    # 4. Verify OpNet2 zero-diff init from fresh OpNet1
    from net.operative import heads as OHD
    o1 = OHD.OpNet1(card=False, pick=True).eval()
    o2 = O2.OpNet2(card=False).load_from_o1(o1).eval()
    assert float(o2.mission.weight[:, 2:].abs().max().item()) == 0.0
    assert float(o2.s1.weight[:, -1:].abs().max().item()) == 0.0
    assert float(o2.pick.weight[2:].abs().max().item()) == 0.0
    assert float(o2.lm2.weight.abs().max().item()) == 0.0
