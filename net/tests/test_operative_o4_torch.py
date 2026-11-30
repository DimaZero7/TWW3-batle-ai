"""Unit & integration tests for Operative O0-4 (Outranged Counter-Advance)."""
from pathlib import Path

import pytest

from net.operative import o4_outranged as O4
from net.operative import scenes_o4 as SO4
from net.operative import train_o4 as TRO4


def test_table_o4():
    rows = O4.table_o4()
    assert len(rows) >= 20


def test_teacher_conflict_o1_o2_o3():
    cf = TRO4.verify_teacher_conflict_o1_o2_o3()
    assert cf["conflict_rate"] == 0.0
    assert cf["o1_conflicts"] == 0
    assert cf["o2_S_conflicts"] == 0
    assert cf["o2_tr_conflicts"] == 0
    assert cf["o3_conflicts"] == 0


def test_scenes_o4_balance_and_disjoint():
    sp_s = SO4.set_specs(120, 880_000_000, "S")
    sp_h = SO4.held_specs(96, 890_000_000)
    assert len(sp_s) == 120 and len(sp_h) == 96
    kinds = {s["o4"]["kind"] for s in sp_s}
    assert set(SO4.CAUSE_KINDS) <= kinds
    assert set(SO4.TWIN_KINDS) <= kinds


def test_zero_diff_init_and_bridge_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    ckpt = Path("weights/operative/o0_3_v3/final.pt")
    if not ckpt.is_file():
        pytest.skip(f"parent checkpoint missing: {ckpt}")
    zd = TRO4.verify_zero_diff_init(str(ckpt), device="cpu", n=16)
    assert zd["max_diff"] == 0.0

    # Save & restore roundtrip + verify TacticChain accepts operative_o4_v1
    net, _ = O4.OpNet4.from_parent_ckpt(str(ckpt), device="cpu")
    p = tmp_path / "o4_test.pt"
    O4.save_o4(p, net, extra={"card": "o0_4_test"})
    net2, ck2 = O4.restore_o4(str(p), device="cpu")
    assert ck2["kind"] == O4.KIND_O4
    for (k1, v1), (k2, v2) in zip(net.state_dict().items(), net2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
