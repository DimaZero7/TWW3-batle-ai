"""Hybrid stack parity (`sim == bridge`) and interface invariants:
  - HybridChain & HybridTacticEngine (Q06.1, Q06.3, Q06.4)
  - StratBranchNet, repair_g2_cliff_split, deploy.py Step 3 depth index (Q06.4, Q09.3)
  - End-to-end stop_fire / O.FIELDS / reissue.Gate / apply_blast_stop (Q05.1a, Q05.4)
  - Basket C PyTorch regression shield invariants C-a .. C-e (Q12.2)
Needs torch (CPU container).
"""
from __future__ import annotations

import copy
import json
import math
import os
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from bridge.companion import deploy as DEP  # noqa: E402
from bridge.companion import exchange  # noqa: E402
from bridge.companion import hybrid_chain as HC  # noqa: E402
from bridge.companion import tactic_input as TI  # noqa: E402
from contract import test_tactic_bridge_parity_torch as TP  # noqa: E402
from net.common import battle_plan as BP  # noqa: E402
from net.common import formation as FM  # noqa: E402
from net.common import hybrid_snapshot as HS  # noqa: E402
from net.common import rel_backbone as RB  # noqa: E402
from net.common import reissue  # noqa: E402
from net.common import sim_live_mask as SLM  # noqa: E402
from net.matchup import duel as DU  # noqa: E402
from net.operative import frame as FR  # noqa: E402
from net.operative import hybrid_runner as HR  # noqa: E402
from net.operative import inputs as OIN  # noqa: E402
from net.operative import nav as NAV  # noqa: E402
from net.operative import net as ONN  # noqa: E402
from net.stage0 import battle as BA  # noqa: E402
from net.strategist import crest as CR  # noqa: E402
from net.strategist import s1_branch as S1B  # noqa: E402
from net.tactic import decide as DC  # noqa: E402
from net.tactic import heads as TH  # noqa: E402
from net.tactic import raw as TR  # noqa: E402
from net.tactic import shootgrp as SG  # noqa: E402
from net.unit import ckpt as UT  # noqa: E402
from net.unit import scripts as SC  # noqa: E402
from net.unit import view as V  # noqa: E402
from sim import battle as SB  # noqa: E402
from sim import geometry as GEO  # noqa: E402
from sim import maps as arena_map  # noqa: E402
from sim import missile as SM  # noqa: E402
from sim import orders as O  # noqa: E402
from sim import scenario  # noqa: E402

P = TP.P


def _fresh_hybrid_nets(seed: int = 17):
    torch.manual_seed(seed)
    op_net = ONN.OperativeNet(card=False).eval()
    tac_net = TH.TacticNet3(card=False).eval()
    rel_bb = RB.RelEntityBackbone().eval()
    return op_net, tac_net, rel_bb


def _make_live_doc(
    *,
    batch: str = "hc_parity",
    move: int = 1,
    t_ms: int = 0,
    lords: str | None = None,
    shift_own_x: float = 0.0,
    rout_inf1: bool = False,
    dead_inf2: bool = False,
):
    own_units = [
        {
            "n": "own_lord", "side": 1, "key": "wh_main_emp_cha_general_0",
            "x": 0.0 + shift_own_x, "z": -65.0, "b": 0.0, "men": 1.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 1.4,
            "fx": [], "tr": False, "hid": False,
        },
        {
            "n": "own_inf1", "side": 1, "key": "wh_main_emp_inf_spearmen_0",
            "x": -12.0 + shift_own_x, "z": -50.0, "b": 0.0, "men": 120.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": bool(rout_inf1), "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 35.0,
            "fx": [], "tr": False, "hid": False,
        },
        {
            "n": "own_inf2", "side": 1, "key": "wh_main_emp_inf_spearmen_0",
            "x": 12.0 + shift_own_x, "z": -50.0, "b": 0.0, "men": 0.0 if dead_inf2 else 120.0,
            "hp": 0.0 if dead_inf2 else 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 35.0,
            "fx": [], "tr": False, "hid": False,
        },
        {
            "n": "own_sh1", "side": 1, "key": "wh_main_emp_inf_handgunners",
            "x": 0.0 + shift_own_x, "z": -85.0, "b": 0.0, "men": 90.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 1980.0, "fat": "threshold_fresh", "v": True, "ow": 25.0,
            "fx": [], "tr": False, "hid": False,
        },
    ]
    enemy_units = [
        {
            "n": "enemy_lord", "side": 2, "key": "wh2_main_skv_cha_warlord_0",
            "x": 0.0, "z": 65.0, "b": 180.0, "men": 1.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 1.4,
            "fx": [], "tr": False, "hid": False,
        },
        {
            "n": "enemy_inf1", "side": 2, "key": "wh2_main_skv_inf_clanrat_spearmen_0",
            "x": -12.0, "z": 50.0, "b": 180.0, "men": 120.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 35.0,
            "fx": [], "tr": False, "hid": False,
        },
        {
            "n": "enemy_inf2", "side": 2, "key": "wh2_main_skv_inf_clanrat_spearmen_0",
            "x": 12.0, "z": 50.0, "b": 180.0, "men": 120.0, "hp": 1.0, "mp": 1.0, "ms": 2.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "fire": False, "a": 0.0, "fat": "threshold_fresh", "v": True, "ow": 35.0,
            "fx": [], "tr": False, "hid": False,
        },
    ]
    doc = {
        "batch": batch,
        "move": move,
        "t": t_ms,
        "attacker": 2,
        "map": "flat",
        "units": own_units + enemy_units,
        "abilities_used": {},
        "abilities_count": {},
    }
    if lords is not None:
        doc["lords"] = lords
    return doc


def _build_warpfire_scene(spec: dict):
    st, card = DU.build(BA.NAME, BA.scene_battles([spec]), "cpu", P, BA.PER_SIDE, maps=["flat"])
    seer = TR.Seer(P)
    return st, card, seer, BA.PER_SIDE


# ---------------------------------------------------------------------------
# 1. HybridTacticEngine + HybridChain parity & Q06.1 / Q06.3 contracts
# ---------------------------------------------------------------------------

def test_hybrid_tactic_engine_and_group_combat_sim_bridge_parity():
    """HybridTacticEngine + OIN.build['group_combat'] match 1:1 between sim raw and bridge doc_of_sim."""
    op_net, tac_net, _ = _fresh_hybrid_nets(21)
    st = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    raw_sim = TR.Seer(P).raw(st)[:1]
    doc = TP.doc_of_sim(st, 0, 0, own=1)
    b_seer = TI.TacticSeer(allow_flat=True, params=P, own=1)
    raw_br = b_seer.raw(doc)
    card_sim = UT.cards(st, "cpu")[:1].float()
    card_br = b_seer.card
    sd = torch.ones(1, dtype=torch.long)
    G = 40
    destroy = torch.tensor([True], dtype=torch.bool)
    cmd = HR.command_vec(destroy, "cpu")

    g_sim = HR.strategist_to_groups(raw_sim, card_sim, G, 1, destroy)
    g_br = HR.strategist_to_groups(raw_br, card_br, G, 1, destroy)
    ax_s = FR.Axes.of(raw_sim, sd, st.bounds)
    ax_b = FR.Axes.of(raw_br, sd, st.bounds)
    inp_s = OIN.build(raw_sim, card_sim, sd, ax_s, g_sim, cmd, bounds=st.bounds)
    inp_b = OIN.build(raw_br, card_br, sd, ax_b, g_br, cmd, bounds=st.bounds)
    assert "group_combat" in inp_s and "group_combat" in inp_b
    assert torch.allclose(inp_s["group_combat"], inp_b["group_combat"], atol=2e-3)

    eng_s = HR.HybridTacticEngine(1, raw_sim.shape[1], G, "cpu", tac_net, greedy=True)
    eng_b = HR.HybridTacticEngine(1, raw_br.shape[1], G, "cpu", tac_net, greedy=True)
    with torch.no_grad():
        eng_s.apply_operative(g_sim, g_sim.on.clone(), torch.zeros_like(g_sim.on), raw_sim, card=card_sim)
        eng_b.apply_operative(g_br, g_br.on.clone(), torch.zeros_like(g_br.on), raw_br, card=card_br)
        eng_s.tick_tactic(raw_sim, card_sim, st.bounds, now=0.0)
        eng_b.tick_tactic(raw_br, card_br, st.bounds, now=0.0)
    assert torch.equal(eng_s.tac.skill, eng_b.tac.skill)
    assert torch.equal(eng_s.tac.tgt, eng_b.tac.tgt)
    assert torch.allclose(eng_s.tac.cx, eng_b.tac.cx, atol=1e-2)
    assert torch.allclose(eng_s.tac.cz, eng_b.tac.cz, atol=1e-2)


def test_operative_restore_bundle_loop_trainer_parity(tmp_path, monkeypatch):
    """Q01.2: OC.restore_bundle matches bridge loop.load_chain 1:1 for both champion (rel_bb+widen=False)
    and legacy (rel_bb=None+widen=True) checkpoints, preserving OC.restore backward compatibility."""
    from bridge.companion import loop as bridge_loop
    from net.operative import ckpt as OC
    from net.operative import train_hybrid_ppo as OP_T
    from net.tactic import ckpt as TC
    from net.tactic import decide as DC

    op_net, tac_net, rel_bb = _fresh_hybrid_nets(29)
    if not DC.CARD_CKPT.exists():
        tmp_c8 = tmp_path / "card8.pt"
        torch.save(
            {
                "analysis": op_net.enc.analysis.state_dict(),
                "squeeze": op_net.enc.squeeze.state_dict(),
            },
            tmp_c8,
        )
        monkeypatch.setattr(DC, "CARD_CKPT", tmp_c8)
    tac_p = tmp_path / "tac_v3.pt"
    TC.save_v3(tac_p, tac_net, None, [])

    # 1) Champion-style checkpoint: rel_backbone present, rel_mix=0.0, widen_shooter_lord_targets=False
    champ_p = tmp_path / "op_champ.pt"
    critic = ONN.OperativeCritic()
    OP_T.save_hybrid_ckpt(
        champ_p, op_net, critic, {}, 1, {"phase": "test"},
        rel_backbone=rel_bb, rel_mix=0.0, widen_shooter_lord_targets=False,
    )
    bun_c = OC.restore_bundle(str(champ_p), "cpu")
    net_old, crit_old, ck_old = OC.restore(str(champ_p), "cpu")
    assert bun_c["rel_backbone"] is not None
    assert not any(p.requires_grad for p in bun_c["rel_backbone"].parameters())
    assert bun_c["rel_mix"] == 0.0
    assert bun_c["widen_shooter_lord_targets"] is False
    for k, v in net_old.state_dict().items():
        assert torch.equal(v, bun_c["net"].state_dict()[k])
    for k, v in crit_old.state_dict().items():
        assert torch.equal(v, bun_c["critic"].state_dict()[k])
    assert ck_old["kind"] == OC.KIND

    hc_c, _ = bridge_loop.load_chain(op=str(champ_p), tactic=str(tac_p), greedy=True, task="destroy", device="cpu")
    assert hc_c.rel_backbone is not None and hc_c.rel_mix == 0.0 and hc_c.widen_shooter_lord_targets is False
    for k, v in bun_c["rel_backbone"].state_dict().items():
        assert torch.equal(v, hc_c.rel_backbone.state_dict()[k])

    # 2) Legacy checkpoint without rel_backbone / widen_shooter_lord_targets: rel_bb=None, rel_mix=0.0, widen=True
    leg_p = tmp_path / "op_legacy.pt"
    torch.save({"kind": OC.KIND, "groups": 40, "net": op_net.state_dict(), "critic": critic.state_dict(), "opt": {}, "updates": 1}, leg_p)
    bun_l = OC.restore_bundle(str(leg_p), "cpu")
    assert bun_l["rel_backbone"] is None and bun_l["rel_mix"] == 0.0 and bun_l["widen_shooter_lord_targets"] is True
    hc_l, _ = bridge_loop.load_chain(op=str(leg_p), tactic=str(tac_p), greedy=True, task="destroy", device="cpu")
    assert hc_l.rel_backbone is None and hc_l.rel_mix == 0.0 and hc_l.widen_shooter_lord_targets is True


def test_hybrid_chain_hygiene_and_sim_live_mask_contract(tmp_path, monkeypatch):
    """Q06.1 (6/6) + Q06.3: HybridChain out=True, lords=park, lag-free clocks, log_extra -> sim_live_mask,
    BAI_LORD_SCRIPT warning (without wiring LordScript), units.setup.st.u sync, and sim_live_gate NaN check."""
    op_net, tac_net, rel_bb = _fresh_hybrid_nets(23)

    # 1) BAI_LORD_SCRIPT emits RuntimeWarning without wiring LordScript
    monkeypatch.setenv("BAI_LORD_SCRIPT", "T")
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        hc_warn = HC.HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, params=P, rel_backbone=rel_bb)
    assert any("BAI_LORD_SCRIPT" in str(w.message) for w in wrec)
    assert getattr(hc_warn, "lord_script", None) is None
    monkeypatch.delenv("BAI_LORD_SCRIPT", raising=False)

    # 2) Routing / dead units get out=True and are omitted from orders_text
    hc = HC.HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, params=P, rel_backbone=rel_bb)
    doc_rd = _make_live_doc(batch="hc_out", move=1, t_ms=0, rout_inf1=True, dead_inf2=True)
    ords_rd, _, uses_rd = hc.decide(doc_rd)
    assert uses_rd == []
    ord_map = {o["unit"]: o for o in ords_rd}
    assert ord_map["own_inf1"].get("out") is True
    assert ord_map["own_inf2"].get("out") is True
    assert "out" not in ord_map["own_sh1"]
    txt_rd = exchange.orders_text("hc_out", 1, ords_rd, mode=hc.MODE)
    assert "unit own_inf1 " not in txt_rd and "unit own_inf2 " not in txt_rd and "unit own_sh1 " in txt_rd

    # 3) doc["lords"] == "park" marks own_lord out=True and omits it from orders_text
    hc_park = HC.HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, params=P, task="destroy")
    doc_park = _make_live_doc(batch="hc_park", move=1, t_ms=0, lords="park")
    ords_park, _, _ = hc_park.decide(doc_park)
    lord_ord = next(o for o in ords_park if o["unit"] == "own_lord")
    assert hc_park.parked is True and lord_ord.get("out") is True
    assert "unit own_lord " not in exchange.orders_text("hc_park", 1, ords_park, mode=hc_park.MODE)

    # 4) Clock drift fixed on lag t_ms = [0, 5000, 10000, 16000, 20000, 25000, 30000, 31000]
    hc_clk = HC.HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, params=P)
    clk_log = {}
    for mv, t_ms in enumerate((0, 5000, 10000, 16000, 20000, 25000, 30000, 31000), start=1):
        hc_clk.decide(_make_live_doc(batch="hc_clk", move=mv, t_ms=t_ms))
        ex = hc_clk.log_extra()
        clk_log[t_ms] = (ex["operative"] is not None, float(hc_clk.next_op), float(hc_clk.next_tac))
    assert clk_log[16000] == (True, 30.0, 20.0), clk_log[16000]
    assert clk_log[30000][0] is True and clk_log[30000][1] == 45.0
    assert clk_log[31000][0] is False

    # 5) log_extra() emits readable verb strings + areas + doc + dump -> readable by sim_live_mask
    ex0 = hc.log_extra()
    assert ex0 is not None
    assert "areas" in ex0 and "doc" in ex0 and "dump" in ex0
    assert ex0["operative"] and all(g["verb"] in DC.VERBS and isinstance(g["verb_id"], int) for g in ex0["operative"])
    log_dir = tmp_path / "run_hc"
    log_dir.mkdir()
    with (log_dir / "companion.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"batch": "hc_out", "move": 1, "t": 0, "chain": ex0}) + "\n")
    docs_loaded = SLM.load_live_companion_docs(log_dir)
    rows_loaded = SLM.extract_live_tactic_rows(log_dir)
    assert "run_hc" in docs_loaded and "run_hc" in rows_loaded and rows_loaded["run_hc"].shape[0] > 0

    # Q06.3: 3D dump [3, 4, 10] retains all 12 rows (no arr[0] truncation) & sim_live_gate fails all-NaN logits
    d3 = tmp_path / "run_3d"
    d3.mkdir()
    arr_3d = np.arange(3 * 4 * 10, dtype=np.float32).reshape(3, 4, 10)
    with (d3 / "companion.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "batch": "b3d", "move": 1, "t": 0,
            "chain": {"sec": 0, "doc": doc_rd, "dump": {"rows": arr_3d.tolist(), "mask": np.ones((3, 4), dtype=bool).tolist()}},
        }) + "\n")
    ext3 = SLM.extract_live_tactic_rows(d3)["run_3d"]
    assert ext3.shape == (12, 10) and np.array_equal(ext3, arr_3d.reshape(12, 10))

    rng = np.random.default_rng(7)
    sim_r = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float32)
    live_r = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float32)
    gate_nan = SLM.sim_live_gate(lambda x: np.full((x.shape[0], 4), np.nan, dtype=np.float32), sim_r, live_r, np.ones(8, dtype=bool), sim_r.mean(0))
    assert gate_nan["passed"] is False and any("nonfinite_logits" in f for f in gate_nan["failures"])
    W = rng.normal(0.0, 1.0, size=(8, 4)).astype(np.float32)
    gate_ok = SLM.sim_live_gate(lambda x: x @ W, sim_r, live_r, np.ones(8, dtype=bool), sim_r.mean(0))
    assert gate_ok["passed"] is True

    # 6) units.setup.st.u syncs with live coords on each step
    hc_u = HC.HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, params=P)
    hc_u.decide(_make_live_doc(batch="hc_stu", move=1, t_ms=0, shift_own_x=0.0))
    x0 = hc_u.units.setup.st.u["x"].clone()
    hc_u.decide(_make_live_doc(batch="hc_stu", move=2, t_ms=5000, shift_own_x=75.0))
    assert abs(float((hc_u.units.setup.st.u["x"] - x0).abs().max().item()) - 75.0) < 1e-4


# ---------------------------------------------------------------------------
# 2. StratBranchNet, repair_g2_cliff_split, and deploy.py Step 3 index parity
# ---------------------------------------------------------------------------

def test_strat_branch_net_and_repair_g2_cliff_split_parity(tmp_path):
    """StratBranchNet features/legality/logits/plan/places match 1:1 between sim GRPO path and bridge StrategistS1Branch;
    repair_g2_cliff_split relocates split G2 shooters cleanly and leaves clear shooters untouched."""
    if not (arena_map.MAPS / "ksl_plains_01" / "meta.json").exists():
        pytest.skip("sim/maps/ksl_plains_01 not present")
    from net.strategist import train_hybrid_strat_grpo as SG_TR
    from bridge.companion import strategist_input as SI

    torch.manual_seed(29)
    net = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=len(BP.S3_PLANS)).eval()
    ckpt_p = tmp_path / "s1_test.pt"
    S1B.save_s1_branch(ckpt_p, net, extra={"plan_names": list(BP.S3_PLANS)})
    strat = DEP.StrategistS1Branch(ckpt_p, task="hold", device="cpu")

    oz, ez = S1B.map_zones("ksl_plains_01")
    own_keys = ["wh_main_emp_cha_general_0"] + ["wh_main_emp_inf_swordsmen"] * 6 + ["wh_main_emp_inf_crossbowmen"] * 4
    en_keys = ["wh2_main_skv_cha_warlord_0"] + ["wh2_main_skv_inf_clanrats_1"] * 10
    oz_pts = SI.row_places(SI.zone_of(oz, "cpu"), len(own_keys), "cpu")
    ez_pts = SI.row_places(SI.zone_of(ez, "cpu"), len(en_keys), "cpu")
    doc = {
        "batch": "s1b_parity", "map": "ksl_plains_01", "attacker": 2,
        "factions": {"own": "wh_main_emp_empire", "enemy": "wh2_main_skv_skaven"},
        "zones": {"own": dict(oz), "enemy": dict(ez)},
        "units": [
            {
                "n": "own_lord" if i == 0 else f"own_u_{i:02d}", "key": k, "side": 1,
                "x": float(x), "z": float(z), "b": float(oz["b"]),
                "ow": float(P.static(k, "wh_main_emp_empire")["width"]),
                "men": int(P.units[k].get("men", 1 if i == 0 else 120)),
            }
            for i, (k, (x, z)) in enumerate(zip(own_keys, oz_pts))
        ] + [
            {
                "n": "enemy_lord" if i == 0 else f"enemy_u_{i:02d}", "key": k, "side": 2,
                "x": float(x), "z": float(z), "b": float(ez["b"]),
                "ow": float(P.static(k, "wh2_main_skv_skaven")["width"]),
                "men": int(P.units[k].get("men", 1 if i == 0 else 120)),
            }
            for i, (k, (x, z)) in enumerate(zip(en_keys, ez_pts))
        ],
    }

    # Path 1 (bridge): StrategistS1Branch.decide(doc)
    _, br_rec = strat.decide(doc)
    br_places = br_rec["places"]
    # Path 2 (sim/training): _extract_start_context + StratBranchNet + _deploy_for_action
    ctx = SG_TR._extract_start_context(strat, doc)
    assert ctx["feat"].shape == (S1B.S1_FEAT_DIM,) and np.isfinite(ctx["feat"]).all() and any(ctx["legal"])
    with torch.no_grad():
        xt = torch.tensor(ctx["feat"][None], dtype=torch.float32)
        lt = torch.tensor([ctx["legal"]], dtype=torch.bool)
        logits_sim = strat.net(xt, lt)[0]
        logits_ref = net(xt, lt)[0]
    assert float((logits_sim - logits_ref).abs().max().item()) == 0.0
    for a, b in zip(logits_sim.tolist(), br_rec["logits"]):
        assert abs(float(a) - float(b)) < 1e-2
    pick_sim = int(logits_sim.argmax().item())
    assert ctx["legal"][pick_sim] is True
    assert ctx["plan_names"][pick_sim] == br_rec["plan_name"]
    sim_start = {
        "doc": doc,
        "own_fac": "wh_main_emp_empire",
        "en_fac": "wh2_main_skv_skaven",
        "attacker": 2,
        "u1": [{"key": k, "x": float(x), "z": float(z), "b": float(oz["b"]), "width": float(P.static(k, "wh_main_emp_empire")["width"])}
               for k, (x, z) in zip(own_keys, oz_pts)],
        "u2": [{"key": k, "x": float(x), "z": float(z), "b": float(ez["b"]), "width": float(P.static(k, "wh2_main_skv_skaven")["width"])}
               for k, (x, z) in zip(en_keys, ez_pts)],
    }
    sim_start["u1"][0]["general"] = True
    sim_start["u2"][0]["general"] = True
    sim_army, sim_bp = SG_TR._deploy_for_action(strat, sim_start, ctx, pick_sim, NAV.load_nav_map("ksl_plains_01"))
    assert sim_bp["plan_name"] == br_rec["plan_name"]
    sim_u1 = sim_army["sides"][1]["units"]
    assert len(sim_u1) == len(br_places)
    for j, u_s in enumerate(sim_u1):
        nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
        assert abs(float(u_s["x"]) - float(br_places[nm][0])) < 0.02
        assert abs(float(u_s["z"]) - float(br_places[nm][1])) < 0.02
        assert abs(float(u_s["b"]) - float(br_places[nm][2])) < 0.01
        assert abs(float(u_s["width"]) - float(br_places[nm][3])) < 0.02

    # repair_g2_cliff_split invariant: split G2 shooter behind cliff moved to clear side >=18m behind G0; clear G2 untouched
    own_zone = {"x": 0.0, "z": 0.0, "b": 0.0, "front": 200.0, "depth": 160.0}
    g0_pts = [(-20.0, 20.0), (20.0, 20.0)]
    g2_specs = [("g2_bad", -15.0, -30.0, 14.0, 5.0), ("g2_ok", 15.0, -25.0, 14.0, 5.0)]
    all_pts = {
        "g0_0": (-20.0, 20.0, 14.0, 5.0),
        "g0_1": (20.0, 20.0, 14.0, 5.0),
        "g2_bad": (-15.0, -30.0, 14.0, 5.0),
        "g2_ok": (15.0, -25.0, 14.0, 5.0),
    }
    # Impassable cliff band on x < 0, z in [-15, 5]; x >= 0 is completely clear
    is_blk = lambda x, z: (x < -2.0) and (-35.0 <= z <= -25.0)  # noqa: E731
    seg_blk = lambda x, z: (x < -2.0) and (-15.0 <= z <= 5.0)   # noqa: E731
    height_at = lambda x, z: 0.0                                 # noqa: E731
    ov = FM.repair_g2_cliff_split(g0_pts, g2_specs, all_pts, own_zone, is_blk, seg_blk, height_at, min_behind_m=18.0)
    assert "g2_bad" in ov and "g2_ok" not in ov
    nx, nz = ov["g2_bad"]
    assert not is_blk(nx, nz) and nz <= 20.0 - 18.0 + 1e-3


def test_deploy_step3_depth_index_parity(tmp_path):
    """Q09.3 parity: StrategistS3._layout_points Step 3 resolves dep_d[0, index_d[idx_u]] across
    interleaved vs own_first 6v10 rosters (no 0.0m depth from shifted enemy slots)."""
    from bridge.companion import strategist_input as SI

    torch.manual_seed(31)
    ckpt_p = tmp_path / "s1_step3.pt"
    S1B.save_s1_branch(ckpt_p, S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=len(BP.S3_PLANS)).eval())
    strat = DEP.StrategistS1Branch(ckpt_p, task="hold", device="cpu")

    oz, ez = S1B.map_zones("brt_hills_01")
    own_keys = [
        "wh_main_emp_cha_general_0",
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_halberdiers",
        "wh_main_emp_inf_greatswords",
        "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_crossbowmen",
    ]
    en_keys = ["wh2_main_skv_cha_warlord_0"] + ["wh2_main_skv_inf_clanrats_1"] * 9
    oz_pts = SI.row_places(SI.zone_of(oz, "cpu"), len(own_keys), "cpu")
    ez_pts = SI.row_places(SI.zone_of(ez, "cpu"), len(en_keys), "cpu")
    own_r = [
        {
            "n": "own_lord" if i == 0 else f"own_u_{i:02d}", "key": k, "side": 1,
            "x": float(x), "z": float(z), "b": float(oz["b"]),
            "ow": float(P.static(k, "wh_main_emp_empire")["width"]),
            "men": int(P.units[k].get("men", 1 if i == 0 else 120)),
        }
        for i, (k, (x, z)) in enumerate(zip(own_keys, oz_pts))
    ]
    en_r = [
        {
            "n": "enemy_lord" if i == 0 else f"enemy_u_{i:02d}", "key": k, "side": 2,
            "x": float(x), "z": float(z), "b": float(ez["b"]),
            "ow": float(P.static(k, "wh2_main_skv_skaven")["width"]),
            "men": int(P.units[k].get("men", 1 if i == 0 else 120)),
        }
        for i, (k, (x, z)) in enumerate(zip(en_keys, ez_pts))
    ]

    class _CliffNav:
        has_terrain = True
        def is_blocked_pt(self, px, pz, r_m=0.0, margin=0.0):
            x = float(px)
            return (-133.0 <= x <= -125.0) or (x <= -148.0)
        def height_at(self, px, pz):
            return 225.0
        def corridor_clear_score(self, *a, **kw):
            return {"score": 0.0}

    sp_d = P.sim["formation"]["spacing_m"]
    zb = float(oz["b"])
    captured_by_mode = {}
    for mode, units_m in (("interleaved", own_r[:3] + en_r[:3] + own_r[3:] + en_r[3:]), ("own_first", own_r + en_r)):
        doc = {
            "batch": f"step3_{mode}", "map": "brt_hills_01", "attacker": 2,
            "factions": {"own": "wh_main_emp_empire", "enemy": "wh2_main_skv_skaven"},
            "zones": {"own": dict(oz), "enemy": dict(ez)}, "units": units_m,
        }
        laid = SI.laid_out(doc, P, "cpu")
        captured = {}
        orig_rep = FM.repair_g2_cliff_split

        def _spy(g0_pts, g2_specs, all_pts, *a, **kw):
            captured["all_pts"] = dict(all_pts)
            return orig_rep(g0_pts, g2_specs, all_pts, *a, **kw)

        FM.repair_g2_cliff_split = _spy
        try:
            places = strat._layout_points(
                {"x": float(oz["x"]), "z": float(oz["z"]), "b": zb},
                {k: float(oz[k]) for k in SI.KEYS},
                laid, deploy_front_edge=True, nav_map=_CliffNav(),
            )
        finally:
            FM.repair_g2_cliff_split = orig_rep
        assert captured, f"Step 3 did not execute for {mode}"
        captured_by_mode[mode] = captured["all_pts"]

        st_d, _, index_d = DEP.state_with(laid, places, P, "cpu")
        _, dep_d = GEO.dims(st_d.u, sp_d)
        for idx_u, u_d in enumerate(laid["units"]):
            if int(u_d["side"]) != 1:
                continue
            nm = u_d["n"]
            true_d = float(dep_d[0, index_d[idx_u]].item())
            if not nm.endswith("_lord"):
                assert true_d > 4.0, (mode, nm, idx_u, index_d[idx_u], true_d)
            _, _, pb, pw = places[nm]
            db = math.radians(float(pb) - zb)
            d_half = 0.5 * max(true_d, 1.5 if nm.endswith("_lord") else 4.0)
            exp_hf = 0.5 * float(pw) * abs(math.sin(db)) + d_half * abs(math.cos(db))
            assert abs(float(captured["all_pts"][nm][3]) - exp_hf) < 1e-5

    for nm, tup in captured_by_mode["own_first"].items():
        for a, b in zip(tup, captured_by_mode["interleaved"][nm]):
            assert abs(float(a) - float(b)) < 1e-5


# ---------------------------------------------------------------------------
# 3. End-to-end stop_fire / O.FIELDS / Gate / apply_blast_stop (Q05.1a + Q05.4)
# ---------------------------------------------------------------------------

def test_stop_fire_o_fields_gate_and_blast_bypass_closed():
    """Q05.1a + Q05.4: O.FIELDS & reissue.Gate preserve/diff hold_fire (without touching run),
    hybrid_snapshot._slice_orders_full works cleanly, and all 3 apply_blast_stop bypasses deal 0.0 HP FF."""
    assert "hold_fire" in O.FIELDS
    gate = reissue.Gate(1, 2, "cpu")
    live = torch.tensor([[True, True]])

    o1 = O.hold(1, 2, "cpu")
    o1.hold_fire = torch.tensor([[True, False]])
    out1 = gate.apply(o1, live)
    assert torch.equal(out1.hold_fire, torch.tensor([[True, False]]))
    assert torch.equal(gate.last.hold_fire, torch.tensor([[True, False]]))

    # Flipping hold_fire triggers differs=True and updates gate
    o2 = O.hold(1, 2, "cpu")
    o2.hold_fire = torch.tensor([[False, True]])
    assert torch.equal(reissue.differs(o2, o1), torch.tensor([[True, True]]))
    out2 = gate.apply(o2, live)
    assert torch.equal(out2.hold_fire, torch.tensor([[False, True]]))
    assert torch.equal(reissue.differs(o2.clone(), out2), torch.tensor([[False, False]]))

    # Q05.1b deferred to Stage 2: pure walk<->run flip must not bypass Shield-C reissue gate before retraining
    att_w = O.hold(1, 2, "cpu")
    att_w.kind[0, 0] = O.ATTACK
    att_w.target[0, 0] = 1
    att_r = att_w.clone()
    att_r.run[0, 0] = True
    assert not bool(reissue.differs(att_r, att_w)[0, 0])

    mv_w = O.hold(1, 2, "cpu")
    mv_w.kind[0, 0] = O.MOVE
    mv_w.x[0, 0], mv_w.z[0, 0] = 10.0, 20.0
    mv_r = mv_w.clone()
    mv_r.run[0, 0] = True
    assert not bool(reissue.differs(mv_r, mv_w)[0, 0])

    hold_w = O.hold(1, 2, "cpu")
    hold_r = hold_w.clone()
    hold_r.run[0, 0] = True
    assert not bool(reissue.differs(hold_r, hold_w)[0, 0])

    # Compatibility with hybrid_snapshot._slice_orders_full
    sliced = HS._slice_orders_full(out2, torch.tensor([0]))
    assert torch.equal(sliced.hold_fire, out2.hold_fire)

    # Round-trip through exchange orders_list -> orders_text -> parse_orders
    ol = exchange.orders_list(
        ["own_wf", "en_1"], [1, 2],
        out1.kind[0].numpy(), out1.x[0].numpy(), out1.z[0].numpy(), out1.target[0].numpy(), out1.run[0].numpy(),
        own=1, face=out1.face[0].numpy(), width=out1.width[0].numpy(), hold_fire=out1.hold_fire[0].numpy(),
    )
    parsed = exchange.parse_orders(exchange.orders_text("b_sf", 1, ol, mode="chain"))
    assert parsed is not None and parsed["orders"]["own_wf"].get("stop_fire") is True

    # Q05.4 (1): ATTACK safe OOR A while blocked stationary + unsafe B in range -> 0.0 HP FF
    spec_oor = {
        "map": "flat", "fac": {1: "skv", 2: "emp"},
        "factions": {1: "wh2_main_skv_skaven", 2: "wh_main_emp_empire"},
        "mine": ["wh2_main_skv_inf_warpfire_thrower", "wh2_main_skv_inf_stormvermin_0"],
        "theirs": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_swordsmen"],
        "places_mine": [(0.0, 0.0, 0.0), (0.0, 60.0, 180.0)],
        "places_theirs": [(0.0, 95.0, 180.0), (0.0, 45.0, 180.0)],
        "lords": {1: (0.0, -200.0, 0.0), 2: (0.0, 300.0, 180.0)},
        "worn": {"mine": [None, None], "theirs": [None, None]},
    }
    st, card, seer, H = _build_warpfire_scene(spec_oor)
    u = st.u
    wf, sv, enA, enB = 1, 2, H + 1, H + 2
    _, d0 = GEO.dims(u, P.sim["formation"]["spacing_m"])
    u["x"][0, sv] = float(u["x"][0, enB])
    u["z"][0, sv] = float(u["z"][0, enB]) + 0.5 * (float(d0[0, enB]) + float(d0[0, sv])) + 0.5
    u["b"][0, sv] = 180.0
    for idx in (enA, enB):
        u["damage"][0, idx] = u["ap_damage"][0, idx] = u["run"][0, idx] = u["walk"][0, idx] = 0.0
    u["walk"][0, wf] = u["run"][0, wf] = 0.0
    shooters = torch.zeros((1, st.N), dtype=torch.bool); shooters[0, wf] = True
    own_all = (u["side"] == 1) & (u["men"] > 0)
    hp0 = float(u["hp_abs"][0, sv])
    for _ in range(24):
        o = O.hold(1, st.N, "cpu"); o.kind[0, wf] = O.ATTACK; o.target[0, wf] = enA
        o2 = SG.apply_blast_stop(o, seer.raw(st), card, shooters, own_all)
        assert int(o2.kind[0, wf]) == O.ATTACK and bool(o2.hold_fire[0, wf]) is True
        SB.step(st, o2, P)
    assert hp0 - float(u["hp_abs"][0, sv]) == 0.0

    # Q05.4 (2): clear_shot obstructed A must NOT reroute blast-FF ATTACK onto UNSAFE B (ally within 2m),
    #            but MUST reroute onto SAFE B (ally far away)!
    spec_cs = {
        "map": "flat", "fac": {1: "skv", 2: "emp"},
        "factions": {1: "wh2_main_skv_skaven", 2: "wh_main_emp_empire"},
        "mine": ["wh2_main_skv_inf_warpfire_thrower", "wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_stormvermin_0"],
        "theirs": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_swordsmen"],
        "places_mine": [(0.0, 0.0, 0.0), (-10.0, 16.0, 0.0), (28.0, 76.0, 180.0)],
        "places_theirs": [(-18.0, 65.0, 180.0), (28.0, 62.0, 180.0)],
        "lords": {1: (0.0, -200.0, 0.0), 2: (0.0, 300.0, 180.0)},
        "worn": {"mine": [None, None, None], "theirs": [None, None]},
    }
    st, card, seer, H = _build_warpfire_scene(spec_cs)
    u = st.u
    wf, sv1, sv2, enA, enB = 1, 2, 3, H + 1, H + 2
    u["width"][0, sv1] = 24.0
    _, d0 = GEO.dims(u, P.sim["formation"]["spacing_m"])
    u["x"][0, sv1], u["z"][0, sv1], u["height"][0, sv1] = -10.0, 0.5 * (float(d0[0, wf]) + float(d0[0, sv1])) + 0.5, 2.6
    u["x"][0, sv2], u["z"][0, sv2], u["b"][0, sv2] = float(u["x"][0, enB]), float(u["z"][0, enB]) + 0.5 * (float(d0[0, enB]) + float(d0[0, sv2])) + 2.0, 180.0
    for idx in (enA, enB):
        u["damage"][0, idx] = u["ap_damage"][0, idx] = u["run"][0, idx] = u["walk"][0, idx] = 0.0
    pw = GEO.pairwise(u, P.sim["formation"]["spacing_m"], rect=True)
    can = torch.zeros((1, st.N), dtype=torch.bool); can[0, wf] = True
    tg = torch.full((1, st.N), -1, dtype=torch.long); tg[0, wf] = enA
    info = {}
    tg_out, _ = SM.clear_shot(u, pw, tg, can, tg, can, P, info=info)
    assert int(tg_out[0, wf]) == -1 and bool(info["held"][0, wf]) is True
    shooters = torch.zeros((1, st.N), dtype=torch.bool); shooters[0, wf] = True
    own_all = (u["side"] == 1) & (u["men"] > 0)
    hp0 = float(u["hp_abs"][0, sv2])
    for _ in range(24):
        o = O.hold(1, st.N, "cpu"); o.kind[0, wf] = O.ATTACK; o.target[0, wf] = enA
        SB.step(st, SG.apply_blast_stop(o, seer.raw(st), card, shooters, own_all), P)
    assert hp0 - float(u["hp_abs"][0, sv2]) == 0.0

    # Negative control for P0.2: obstructed A, SAFE B (sv2 far away at (-80, -80)) -> reroutes to B and fires!
    st_safe, card_safe, seer_safe, H_s = _build_warpfire_scene(spec_cs)
    u_s = st_safe.u
    wf_s, sv1_s, sv2_s, enA_s, enB_s = 1, 2, 3, H_s + 1, H_s + 2
    u_s["width"][0, sv1_s] = 24.0
    _, d0_s = GEO.dims(u_s, P.sim["formation"]["spacing_m"])
    u_s["x"][0, sv1_s], u_s["z"][0, sv1_s], u_s["height"][0, sv1_s] = -10.0, 0.5 * (float(d0_s[0, wf_s]) + float(d0_s[0, sv1_s])) + 0.5, 2.6
    u_s["x"][0, sv2_s], u_s["z"][0, sv2_s] = -80.0, -80.0
    for idx in (enA_s, enB_s):
        u_s["damage"][0, idx] = u_s["ap_damage"][0, idx] = u_s["run"][0, idx] = u_s["walk"][0, idx] = 0.0
    pw_s = GEO.pairwise(u_s, P.sim["formation"]["spacing_m"], rect=True)
    can_s = torch.zeros((1, st_safe.N), dtype=torch.bool); can_s[0, wf_s] = True
    tg_s = torch.full((1, st_safe.N), -1, dtype=torch.long); tg_s[0, wf_s] = enA_s
    info_s = {}
    tg_out_s, _ = SM.clear_shot(u_s, pw_s, tg_s, can_s, tg_s, can_s, P, info=info_s)
    assert int(tg_out_s[0, wf_s]) == enB_s and not bool(info_s["held"][0, wf_s])
    sh_s = torch.zeros((1, st_safe.N), dtype=torch.bool); sh_s[0, wf_s] = True
    own_s = (u_s["side"] == 1) & (u_s["men"] > 0)
    hp_enB0 = float(u_s["hp_abs"][0, enB_s])
    a_wf0 = float(u_s["a"][0, wf_s])
    for _ in range(24):
        o = O.hold(1, st_safe.N, "cpu"); o.kind[0, wf_s] = O.ATTACK; o.target[0, wf_s] = enA_s
        SB.step(st_safe, SG.apply_blast_stop(o, seer_safe.raw(st_safe), card_safe, sh_s, own_s), P)
    assert float(u_s["a"][0, wf_s]) < a_wf0 and float(u_s["hp_abs"][0, enB_s]) < hp_enB0

    # Q05.4 (3): routing enemy B near ally under HOLD -> apply_blast_stop holds fire -> 0.0 HP FF
    spec_rt = {
        "map": "flat", "fac": {1: "skv", 2: "emp"},
        "factions": {1: "wh2_main_skv_skaven", 2: "wh_main_emp_empire"},
        "mine": ["wh2_main_skv_inf_warpfire_thrower", "wh2_main_skv_inf_stormvermin_0"],
        "theirs": ["wh_main_emp_inf_swordsmen"],
        "places_mine": [(0.0, 0.0, 0.0), (0.0, 60.0, 180.0)],
        "places_theirs": [(0.0, 45.0, 180.0)],
        "lords": {1: (0.0, -200.0, 0.0), 2: (0.0, 300.0, 180.0)},
        "worn": {"mine": [None, None], "theirs": [None]},
    }
    st, card, seer, H = _build_warpfire_scene(spec_rt)
    u = st.u
    wf, sv, enB = 1, 2, H + 1
    _, d0 = GEO.dims(u, P.sim["formation"]["spacing_m"])
    bx, bz = float(u["x"][0, enB]), float(u["z"][0, enB])
    u["x"][0, sv], u["z"][0, sv], u["b"][0, sv] = bx, bz + 0.5 * (float(d0[0, enB]) + float(d0[0, sv])) + 0.5, 180.0
    u["damage"][0, enB] = u["ap_damage"][0, enB] = u["run"][0, enB] = u["walk"][0, enB] = 0.0
    shooters = torch.zeros((1, st.N), dtype=torch.bool); shooters[0, wf] = True
    own_all = (u["side"] == 1) & (u["men"] > 0)
    hp0 = float(u["hp_abs"][0, sv])
    for _ in range(24):
        u["r"][0, enB] = True; u["x"][0, enB] = bx; u["z"][0, enB] = bz
        o2 = SG.apply_blast_stop(O.hold(1, st.N, "cpu"), seer.raw(st), card, shooters, own_all)
        assert bool(o2.hold_fire[0, wf]) is True
        SB.step(st, o2, P)
    assert hp0 - float(u["hp_abs"][0, sv]) == 0.0


# ---------------------------------------------------------------------------
# 4. Basket C PyTorch Regression Shield (Q12.2 invariants C-a .. C-e)
# ---------------------------------------------------------------------------

def test_basket_c_shield_a_apply_blast_stop():
    """C-a: ally at 2m blocks blast 30/30 (0 HP ally loss, 0 ammo spent); ally at 18m does NOT block (0/30)."""
    def run_gap(edge_gap_m: float):
        arm = [{
            "attacker": 2,
            "sides": {
                1: {"faction": "wh2_main_skv_skaven", "units": [
                    {"key": "wh2_main_skv_cha_warlord_0", "x": -120.0, "z": 0.0, "b": 90.0, "width": 10.0, "general": True},
                    {"key": "wh2_main_skv_inf_warpfire_thrower", "x": 0.0, "z": 0.0, "b": 0.0, "width": 35.0},
                    {"key": "wh_main_emp_inf_swordsmen", "x": 0.0, "z": 35.0, "b": 0.0, "width": 28.0},
                ]},
                2: {"faction": "wh_main_emp_empire", "units": [
                    {"key": "wh_main_emp_cha_general_0", "x": 0.0, "z": 180.0, "b": 180.0, "width": 10.0, "general": True},
                    {"key": "wh_main_emp_inf_swordsmen", "x": 0.0, "z": 50.0, "b": 180.0, "width": 28.0},
                ]},
            },
        }]
        st = scenario.build(arm, P, device="cpu", per_side=3)
        u = st.u
        wf, ally, en = 1, 2, 4
        front, _ = GEO.dims(u, P.sim["formation"]["spacing_m"])
        x_ally = 0.5 * (float(front[0, ally]) + float(front[0, en])) + edge_gap_m
        u["x"][0, ally], u["z"][0, ally], u["b"][0, ally] = x_ally, 50.0, 0.0
        u["damage"][0, en] = u["ap_damage"][0, en] = 0.0
        u["vis"][0, :] = True
        card = UT.cards(st, "cpu").float()
        sh_m = torch.zeros((1, st.N), dtype=torch.bool); sh_m[0, wf] = True
        own_m = (u["side"] == 1) & (u["men"] > 0)
        seer = TR.Seer(P)
        hp_a0, hp_e0, a0 = float(u["hp_abs"][0, ally]), float(u["hp_abs"][0, en]), float(u["a"][0, wf])
        hf_steps = 0
        for _ in range(30):
            o = O.hold(1, st.N, "cpu"); o.kind[0, wf] = O.ATTACK; o.target[0, wf] = en
            o = SG.apply_blast_stop(o, seer.raw(st), card, sh_m, own_m)
            if bool(o.hold_fire[0, wf]):
                hf_steps += 1
            u["x"][0, ally], u["z"][0, ally] = x_ally, 50.0
            u["x"][0, en], u["z"][0, en] = 0.0, 50.0
            SB.step(st, o, P)
        return hf_steps, hp_a0 - float(u["hp_abs"][0, ally]), hp_e0 - float(u["hp_abs"][0, en]), a0 - float(u["a"][0, wf])

    hf_d, loss_a_d, _, ammo_d = run_gap(2.0)
    assert hf_d == 30 and loss_a_d == 0.0 and ammo_d == 0.0
    hf_s, loss_a_s, loss_e_s, ammo_s = run_gap(18.0)
    assert hf_s == 0 and loss_a_s == 0.0 and abs(ammo_s - 128.0) <= 1.0 and loss_e_s > 0.0


def test_basket_c_shield_b_snap_passable_orders():
    """C-b: snap_passable_orders moves a blocked point (12.0m) into passable terrain and leaves a valid point untouched."""
    if not (arena_map.MAPS / "ksl_plains_01" / "meta.json").exists():
        pytest.skip("sim/maps/ksl_plains_01 not present")
    nv = NAV.load_nav_map("ksl_plains_01")
    blocked_xy = (-6.0, -280.0)
    assert nv.is_blocked_pt(blocked_xy[0], blocked_xy[1], r_m=6.0, margin=16.0)
    valid_xy = None
    for dx in range(-80, 81, 4):
        for dz in range(-80, 81, 4):
            cx, cz = blocked_xy[0] + dx, blocked_xy[1] + dz
            if not nv.is_blocked_pt(cx, cz, r_m=6.0, margin=16.0):
                valid_xy = (cx, cz)
                break
        if valid_xy is not None:
            break
    assert valid_xy is not None

    raw_sn = torch.zeros((1, 2, len(V.RAW)))
    raw_sn[0, 0, V.I["x"]], raw_sn[0, 0, V.I["z"]] = valid_xy[0], valid_xy[1]
    raw_sn[0, 1, V.I["x"]], raw_sn[0, 1, V.I["z"]] = valid_xy[0] + 10.0, valid_xy[1]
    ar_sn = {
        "x": torch.tensor([[valid_xy[0], valid_xy[0] + 10.0]]),
        "z": torch.tensor([[valid_xy[1], valid_xy[1]]]),
        "b": torch.zeros((1, 2)), "front": torch.full((1, 2), 40.0), "depth": torch.full((1, 2), 40.0),
    }
    int_sn = O.hold(1, 2, "cpu")
    int_sn.kind[0, 0] = O.MOVE; int_sn.x[0, 0], int_sn.z[0, 0] = blocked_xy
    int_sn.kind[0, 1] = O.MOVE; int_sn.x[0, 1], int_sn.z[0, 1] = valid_xy
    out = HR.snap_passable_orders(int_sn, raw_sn, torch.tensor([[True, True]]), ar_sn, [nv])
    sx0, sz0 = float(out.x[0, 0]), float(out.z[0, 0])
    assert abs(math.hypot(sx0 - blocked_xy[0], sz0 - blocked_xy[1]) - 12.0) <= 0.2
    assert not nv.is_blocked_pt(sx0, sz0, r_m=6.0, margin=16.0)
    assert math.hypot(float(out.x[0, 1]) - valid_xy[0], float(out.z[0, 1]) - valid_xy[1]) == 0.0


def test_basket_c_shield_c_reissue_gate_anti_jitter():
    """C-c: 60s sub-threshold jitter emits 1 order; 10m shift triggers a 2nd order."""
    gate = reissue.Gate(1, 1, "cpu")
    live = torch.tensor([[True]])
    for sec in range(60):
        o = O.hold(1, 1, "cpu")
        o.kind[0, 0] = O.MOVE; o.run[0, 0] = True
        if sec == 0:
            o.x[0, 0], o.z[0, 0], o.face[0, 0] = 100.0, 0.0, 90.0
        else:
            ang = sec * 0.7
            o.x[0, 0], o.z[0, 0], o.face[0, 0] = 100.0 + 2.2 * math.cos(ang), 1.8 * math.sin(ang), 90.0 + 5.0 * math.sin(ang)
        gate.apply(o, live, seconds=1.0)
    assert float(gate.sent[0, 0]) == 1.0 and float(gate.per_minute()[0]) <= 1.0
    o_sh = O.hold(1, 1, "cpu")
    o_sh.kind[0, 0] = O.MOVE; o_sh.x[0, 0], o_sh.z[0, 0], o_sh.face[0, 0], o_sh.run[0, 0] = 110.0, 0.0, 90.0, True
    out = gate.apply(o_sh, live, seconds=1.0)
    assert float(gate.sent[0, 0]) == 2.0 and abs(float(out.x[0, 0]) - 110.0) < 1e-4


def test_basket_c_shield_d_melee_still_and_strike():
    """C-d: Facts.strike holds target 5/5 in contact, switches beyond STICK_M; melee_still forces HOLD(face=-1)."""
    raw_ms = torch.zeros((1, 3, len(V.RAW)))
    for ui, sd, xm, zm in ((0, 1, 0.0, 0.0), (1, 2, 0.0, 11.5), (2, 2, 0.0, 10.2)):
        raw_ms[0, ui, V.I["side"]] = sd
        raw_ms[0, ui, V.I["alive"]] = 1.0
        raw_ms[0, ui, V.I["vis"]] = 1.0
        raw_ms[0, ui, V.I["m"]] = 1.0
        raw_ms[0, ui, V.I["front"]] = 20.0
        raw_ms[0, ui, V.I["depth"]] = 10.0
        raw_ms[0, ui, V.I["x"]] = xm
        raw_ms[0, ui, V.I["z"]] = zm
    us = SC.Unit()
    last_ms = O.hold(1, 3, "cpu"); last_ms.kind[0, 0] = O.ATTACK; last_ms.target[0, 0] = 1
    ord_ms = {
        "skill": torch.tensor([[SC.HOLD, 0, 0]]),
        "area": {
            "x": torch.tensor([[0.0, 0.0, 0.0]]), "z": torch.tensor([[0.0, 11.5, 10.2]]),
            "b": torch.zeros((1, 3)), "front": torch.full((1, 3), 48.0), "depth": torch.full((1, 3), 48.0),
        },
        "target": torch.full((1, 3), -1, dtype=torch.long),
        "pace": torch.zeros((1, 3), dtype=torch.long),
        "last": last_ms,
    }
    own_ms = torch.tensor([[True, False, False]])
    targets_5s = []
    for t in range(5):
        raw_ms[0, 1, V.I["z"]] = 11.5 + 1.0 * (t % 2)
        raw_ms[0, 2, V.I["z"]] = 10.1 + 0.3 * ((t + 1) % 2)
        o = us.intend(raw_ms, ord_ms, own_ms)
        targets_5s.append(int(o.target[0, 0]))
        ord_ms["last"] = o.clone()
    assert targets_5s == [1, 1, 1, 1, 1]

    raw_far = raw_ms.clone(); raw_far[0, 1, V.I["z"]] = 22.0
    assert int(us.intend(raw_far, ord_ms, own_ms).target[0, 0]) == 2

    raw_still = raw_ms.clone(); raw_still[0, 1, V.I["z"]] = 22.0; raw_still[0, 2, V.I["z"]] = 25.0
    ord_still = copy.deepcopy(ord_ms)
    last_mv = O.hold(1, 3, "cpu"); last_mv.kind[:] = O.MOVE
    ord_still["last"] = last_mv
    ord_still["area"]["z"][0, 0] = 30.0
    o_still = us.intend(raw_still, ord_still, own_ms)
    assert int(o_still.kind[0, 0]) == O.HOLD and float(o_still.face[0, 0]) < 0.0


def test_basket_c_shield_e_cadence_15_5_1():
    """C-e: HybridRollout invokes Operative/Tactic/Unit strictly at 15s / 5s / 1s cadence over 60s (4 / 12 / 60)."""
    op_net, tac_net, rel_bb = _fresh_hybrid_nets(31)
    st = scenario.build([TP.skirmish(gap=180.0, generals=True)], P)
    card = UT.cards(st, "cpu").float()
    spec = {
        "st": st, "card": card,
        "destroy": torch.tensor([True], dtype=torch.bool),
        "enemy_scripts": ["nearest"], "nav_list": [None], "plans": [None],
    }
    roll = HS.HybridRollout(spec, op_net, tac_net, P, "cpu", greedy_op=True, greedy_tac=True, rel_backbone=rel_bb)
    op_secs, tac_secs, unit_secs = [], [], []
    orig_op, orig_tac, orig_u = op_net.forward, roll.engine.tick_tactic, roll.units.net.intend
    try:
        op_net.forward = lambda *a, **kw: (op_secs.append(int(roll.sec)), orig_op(*a, **kw))[1]
        roll.engine.tick_tactic = lambda *a, **kw: (tac_secs.append(int(roll.sec)), orig_tac(*a, **kw))[1]
        roll.units.net.intend = lambda *a, **kw: (unit_secs.append(int(roll.sec)), orig_u(*a, **kw))[1]
        for _ in range(60):
            roll.step_second(SB.step)
    finally:
        op_net.forward, roll.engine.tick_tactic, roll.units.net.intend = orig_op, orig_tac, orig_u
    assert op_secs == [0, 15, 30, 45]
    assert tac_secs == list(range(0, 60, 5))
    assert unit_secs == list(range(60))


def test_q07_tactician_memory_and_group_slots():
    """Q07.1..Q07.5: stationary MOVE preserves memory, KEEP prunes dead shooters in tac.mine,
    drop_shd rolls back HOLD/tgt/PACE_FAST, shooter_tac_rows returns -1, and choose leaves 0 orphans."""
    from net.operative import cfg as ocfg
    from net.operative import env as OEN
    from net.operative import groups as GR
    from net.operative import lower as LW
    from net.operative import step as SP
    from net.unit import net as Nt

    op_net, tac_net, rel_bb = _fresh_hybrid_nets(37)
    G = int(ocfg()["groups"])

    # Q07.4: shooter_tac_rows / _shooter_tac_row return -1 for unowned slot without aliasing g=2
    tac4 = LW.Tacticians(2, 6, G, "cpu")
    tac4.active[2] = True; tac4.mine[2, 0:2] = True
    tac4.active[G + 7] = True; tac4.mine[G + 7, 3] = True
    r2 = SG.shooter_tac_rows(tac4, 2, 6)
    assert int(r2[0, 4].item()) == -1 and SG._shooter_tac_row(tac4, 0, 4) == -1
    assert int(r2[1, 3].item()) == G + 7 and SG._shooter_tac_row(tac4, 1, 3) == G + 7

    # Q07.2: KEEP clears dead unit from tac.mine so pure shooter row keeps ranged_row=True
    st2 = scenario.build([TP.skirmish(gap=140.0, generals=False)], P)
    card2 = UT.cards(st2, "cpu").float()
    raw2 = TR.Seer(P).raw(st2)
    B2, N2 = st2.B, st2.N
    g2 = GR.Groups.empty(B2, N2, G, "cpu")
    own2 = ((raw2[0, :, TR.I["side"]].round().long() == 1) & (raw2[0, :, TR.I["alive"]] > 0)).nonzero()[:, 0]
    g2.on[0, 0] = True; g2.member[0, own2] = 0; g2.n0[0, 0] = int(own2.numel())
    g2.target[0, 0, raw2[0, :, TR.I["side"]].round().long() == 2] = True
    eng2 = HR.HybridTacticEngine(B2, N2, G, "cpu", tac_net, greedy=True, own_side=1)
    eng2.apply_operative(g2, g2.on.clone(), torch.zeros_like(g2.on), raw2, card=card2)
    dead_sl = int(own2[-1].item())
    st2.u["men"][0, dead_sl] = 0; st2.u["hp"][0, dead_sl] = 0.0
    raw2d = TR.Seer(P).raw(st2)
    g2.drop_dead(raw2d)
    eng2.apply_operative(g2, torch.zeros((B2, G), dtype=torch.bool), torch.zeros((B2, G), dtype=torch.bool), raw2d, card=card2)
    assert bool(eng2.tac.mine[0, dead_sl].item()) is False

    # Q07.1 + Q07.5: stationary MOVE keeps tiles/memory (moved=True) & spread > 600m leaves 0 orphans
    st5 = scenario.build([TP.skirmish(gap=200.0, generals=True)], P)
    card5 = UT.cards(st5, "cpu").float()
    raw5 = TR.Seer(P).raw(st5)
    B5, N5 = st5.B, st5.N
    K5 = OEN.rows_of(N5)
    axes5 = FR.Axes.of(raw5, torch.ones(B5, dtype=torch.long), st5.bounds)
    cmd5 = HR.command_vec(torch.tensor([False]), "cpu")
    g5 = GR.Groups.empty(B5, N5, G, "cpu")
    own5 = ((raw5[0, :, TR.I["side"]].round().long() == 1) & (raw5[0, :, TR.I["alive"]] > 0)).nonzero()[:, 0]
    for g_k in range(G - 1):
        sl_u = int(own5[g_k % own5.numel()].item())
        g5.on[0, g_k] = True
        g5.cx[0, g_k] = float(raw5[0, sl_u, TR.I["x"]].item())
        g5.cz[0, g_k] = float(raw5[0, sl_u, TR.I["z"]].item())
        g5.n0[0, g_k] = 1
        g5.target[0, g_k, raw5[0, :, TR.I["side"]].round().long() == 2] = True
    for idx_k, sl_u in enumerate(own5[:-2].tolist()):
        g5.member[0, sl_u] = idx_k
    raw5[0, own5[-1], TR.I["x"]] = 450.0; raw5[0, own5[-1], TR.I["z"]] = 450.0
    raw5[0, own5[-2], TR.I["x"]] = -450.0; raw5[0, own5[-2], TR.I["z"]] = -450.0
    inp5 = OIN.build(raw5, card5, torch.ones(B5, dtype=torch.long), axes5, g5, cmd5, bounds=st5.bounds, K=K5)
    ctx5 = ONN.ctx_of(inp5, raw5, axes5, g5)
    o0_5, _ = op_net(inp5, ctx5, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN)
    act_k5 = {k: None for k in o0_5["act"]}
    act_k5["keep"] = o0_5["act"]["keep"].clone()
    act_k5["keep"][0, :G - 1] = GR.KEEP
    o5, _ = op_net(inp5, ctx5, act=act_k5, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN)
    own_alive5 = (raw5[0, :, TR.I["side"]].round().long() == 1) & (raw5[0, :, TR.I["alive"]] > 0)
    assert int((own_alive5 & (o5["new"].member[0] < 0)).sum().item()) == 0
    # Stationary MOVE (exact cell + exact heading + same form) keeps moved=True & Tacticians memory intact (Q07.1 / P2.6)
    from net.operative import target as TG
    S5 = int(ONN.cfg()["sectors"])
    en5_mask = g5.target[0, 0]
    cx_cells5, cz_cells5 = SP.cells(axes5)
    c_ex5 = int(SP.cell_of(axes5, g5.cx[:, 0], g5.cz[:, 0])[0].item())
    qx_ex5, qz_ex5 = float(cx_cells5[0, c_ex5].item()), float(cz_cells5[0, c_ex5].item())
    if (float(g5.cx[0, 0].item()) - qx_ex5) ** 2 + (float(g5.cz[0, 0].item()) - qz_ex5) ** 2 < 4.0:
        g5.cx[0, 0] = float(g5.cx[0, 0].item()) + 2.5
    c_ex5 = int(SP.cell_of(axes5, g5.cx[:, 0], g5.cz[:, 0])[0].item())
    assert (float(g5.cx[0, 0].item()) - float(cx_cells5[0, c_ex5].item())) ** 2 + (float(g5.cz[0, 0].item()) - float(cz_cells5[0, c_ex5].item())) ** 2 > 1.0
    base5 = float(TG.base_heading(raw5, torch.zeros(1, dtype=torch.long), en5_mask[None], g5.cx[:, 0], g5.cz[:, 0], axes5.heading)[0].item())
    g5.heading[0, 0] = base5 % 360.0
    inp5_ex = OIN.build(raw5, card5, torch.ones(B5, dtype=torch.long), axes5, g5, cmd5, bounds=st5.bounds, K=K5)
    ctx5_ex = ONN.ctx_of(inp5_ex, raw5, axes5, g5)
    act_ex = {k: v.clone() for k, v in o0_5["act"].items()}
    act_ex["keep"][0, :] = GR.KEEP
    act_ex["keep"][0, 0] = GR.MOVE
    act_ex["form"][0, 0] = ONN.LINE if bool(g5.line[0, 0].item()) else ONN.SQUARE
    act_ex["cell"][0, 0] = c_ex5
    act_ex["turn"][0, 0] = 0
    o_ex, _ = op_net(inp5_ex, ctx5_ex, act=act_ex, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN)
    assert bool(o_ex["task"][0, 0].item()) and bool(o_ex["moved"][0, 0].item())
    assert abs(float(o_ex["new"].cx[0, 0].item()) - float(g5.cx[0, 0].item())) <= 1e-4
    assert abs(float(o_ex["new"].cz[0, 0].item()) - float(g5.cz[0, 0].item())) <= 1e-4
    assert abs(((float(o_ex["new"].heading[0, 0].item()) - float(g5.heading[0, 0].item()) + 180.0) % 360.0) - 180.0) <= 1e-3
    assert S5 >= 1
    tac_ex = LW.Tacticians(B5, N5, G, "cpu")
    tac_ex.active[0] = True
    tac_ex.mine[0] = g5.members()[0, 0]
    tac_ex.cx[0], tac_ex.cz[0], tac_ex.heading[0] = g5.cx[0, 0], g5.cz[0, 0], g5.heading[0, 0]
    tac_ex.line[0] = g5.line[0, 0]
    tac_ex.skill[0, 0], tac_ex.tgt[0, 0], tac_ex.born[0, 0] = SC.ATTACK, 5, 25.0
    tac_ex.fr_on[0, 0], tac_ex.reposition_on[0, 0] = True, True
    tac_ex.apply(o_ex["new"], o_ex["task"], o_ex["moved"], raw5)
    assert int(tac_ex.skill[0, 0].item()) == SC.ATTACK and int(tac_ex.tgt[0, 0].item()) == 5
    assert float(tac_ex.born[0, 0].item()) == 25.0 and bool(tac_ex.fr_on[0, 0].item()) and bool(tac_ex.reposition_on[0, 0].item())

    # Q07.3 + P2.2: real drop_shd -> rollback_pos clears PACE_FAST, unit buffers, counters & view
    import copy
    spec3 = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_inf_swordsmen", "x": -100.0, "z": -30.0, "b": 90.0, "width": 28.0},
                {"key": "wh_main_emp_inf_spearmen_1", "x": -100.0, "z": 30.0, "b": 90.0, "width": 28.0},
                {"key": "wh_main_emp_inf_crossbowmen", "x": -100.0, "z": 0.0, "b": 90.0, "width": 32.0},
            ]},
            2: {"faction": "wh3_dlc25_emp_inf_hochland_long_rifles" if False else "wh_main_emp_empire", "units": [
                {"key": "wh3_dlc25_emp_inf_hochland_long_rifles", "x": 120.0, "z": 0.0, "b": 270.0, "width": 24.0},
                {"key": "wh_main_emp_inf_swordsmen", "x": 150.0, "z": -30.0, "b": 270.0, "width": 28.0},
                {"key": "wh_main_emp_inf_swordsmen", "x": 150.0, "z": 30.0, "b": 270.0, "width": 28.0},
            ]},
        },
    }
    st3 = scenario.build([spec3], P, device="cpu", per_side=3)
    raw3 = TR.Seer(P).raw(st3)
    card3 = UT.cards(st3, "cpu").float()
    g3 = GR.Groups.empty(1, st3.N, G, "cpu")
    for gi, sl, zz in ((0, 0, -30.0), (1, 1, 30.0), (2, 2, 0.0)):
        g3.on[0, gi] = True; g3.member[0, sl] = gi
        g3.cx[0, gi], g3.cz[0, gi], g3.heading[0, gi] = -100.0, zz, 90.0
        g3.line[0, gi] = True; g3.n0[0, gi] = 1
        g3.verb[0, gi] = DC.VERBS.index("hold"); g3.pace[0, gi] = DC.PACES.index("any")
        g3.target[0, gi, 3:6] = True

    def _mk_pos(force_g1_zero: bool):
        tn = copy.deepcopy(tac_net)
        with torch.no_grad():
            tn.ptr.pos_mlp_out.bias.zero_()
            tn.ptr.pos_mlp_out.bias[4] = 50.0
        eng = HR.HybridTacticEngine(1, st3.N, G, "cpu", tn, greedy=True, own_side=1, widen_shooter_lord_targets=False)
        eng.apply_operative(g3, g3.on.clone(), torch.zeros_like(g3.on), raw3, card=card3)
        orig_p = eng.player

        def _wp(v):
            res = orig_p(v)
            if force_g1_zero:
                rl = v.row.tolist()
                if 1 in rl:
                    res["pos_action"][rl.index(1), :] = 0
            return res

        _wp.needs_input = True
        _wp.allow = orig_p.allow
        eng.player = _wp
        eng.tac.player = _wp
        return eng

    eng_both = _mk_pos(False)
    eng_ctrl = _mk_pos(True)
    eng_both.tick_tactic(raw3, card3, st3.bounds, now=10.0, sim=st3)
    eng_ctrl.tick_tactic(raw3, card3, st3.bounds, now=10.0, sim=st3)
    assert bool(eng_both.tac.reposition_on[0, 0].item()) is True and int(eng_both.tac.pace[0, 0].item()) == Nt.PACE_FAST
    assert bool(eng_both.tac.reposition_on[1, 1].item()) is False and int(eng_both.tac.pace[1, 1].item()) == int(eng_ctrl.tac.pace[1, 1].item())
    assert float(eng_both.tac.cnt["changes"][1].item()) == float(eng_ctrl.tac.cnt["changes"][1].item())
    assert int(eng_both.tac.view["pos_action"][1, 0].item()) == 0


def test_q03_3d_pick_guards_masked_given_action():
    """P1.2 / Q03.3d: _pick strict replay keeps given (masked_given=True), inference strict=False repairs cleanly."""
    lg = torch.tensor([[1.0, ONN.NEG, 2.5, float("-inf")]])
    assert int(ONN._pick(lg, torch.tensor([1]), True).item()) == 1
    assert int(ONN._pick(lg, torch.tensor([3]), True).item()) == 3
    assert int(ONN._pick(lg, torch.tensor([1]), True, strict=False).item()) == 2
    assert int(ONN._pick(lg, torch.tensor([3]), True, strict=False).item()) == 2
    assert int(ONN._pick(lg, torch.tensor([0]), True, strict=False).item()) == 0

    from net.operative import env as OEN
    from net.operative import groups as GR
    op_net, _, _ = _fresh_hybrid_nets(19)
    st = scenario.build([TP.skirmish(gap=180.0, generals=True)], P)
    card = UT.cards(st, "cpu").float()
    raw = TR.Seer(P).raw(st)
    axes = FR.Axes.of(raw, torch.ones(st.B, dtype=torch.long), st.bounds)
    cmd = HR.command_vec(torch.tensor([False]), "cpu")
    g = HR.strategist_to_groups(raw, card, int(ONN.cfg()["groups"]), 1, torch.tensor([False]))
    inp = OIN.build(raw, card, torch.ones(st.B, dtype=torch.long), axes, g, cmd, bounds=st.bounds, K=OEN.rows_of(st.N))
    ctx = ONN.ctx_of(inp, raw, axes, g)
    o0, _ = op_net(inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN)
    act_bad = {k: v.clone() for k, v in o0["act"].items()}
    act_bad["keep"][0, :] = GR.KEEP
    act_bad["keep"][0, 0] = GR.MOVE
    # Slot 0 is own side (never ctx.enemy), so target=0 is strictly masked on MOVE -> triggers masked_given!
    act_bad["target"][0, 0] = 0
    o_strict, _ = op_net(inp, ctx, act=act_bad, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, strict_given=True)
    assert bool(o_strict["masked_given"][0].item()) is True
    assert float(o_strict["lp"][0].item()) < -1e6


def test_q11_morale_clone_and_remaining_value():
    """Q11.3a (s => r), Q11.3e (State.clone preserves _vref), Q11.3h (freeze lord_hp & remaining_value own_side=2)."""
    from net.common import campaign_reward as CR
    from net.common import remaining_value as RV
    from sim import orders as O

    # 1. Q11.3a: shattered unit whose ter_s expires MUST keep r == True (s => r)
    st_m = scenario.build([TP.skirmish(gap=300.0, generals=False)], P)
    st_m.u["s"][0, 0] = True
    st_m.u["r"][0, 0] = True
    st_m.u["rout_count"][0, 0] = 3.0
    st_m.u["ter_s"][0, 0] = P.dt
    SB.step(st_m, O.hold(st_m.B, st_m.N), P)
    assert bool(st_m.u["s"][0, 0].item()) is True and bool(st_m.u["r"][0, 0].item()) is True

    # 2. Q11.3e: State.clone() preserves _vref so view.shift_velocity matches exact
    st_c = scenario.build([TP.skirmish(gap=200.0, generals=False)], P)
    sp = P.sim["formation"]["spacing_m"]
    V.raw(st_c, sp, missile=P.sim["missile"])
    st_c.t.fill_(1.0)
    st_c.u["x"][0, 0] += 4.0
    st_c.u["mv"][0, 0] = True
    st_c2 = st_c.clone()
    assert hasattr(st_c2, "_vref")
    r1 = V.raw(st_c, sp, missile=P.sim["missile"])
    r2 = V.raw(st_c2, sp, missile=P.sim["missile"])
    assert float((r1 - r2).abs().max().item()) == 0.0 and abs(float(r2[0, 0, V.I["vx"]].item()) - 4.0) <= 1e-4

    # 3. Q11.3h: finalize_outcome freezes lord_hp at term_paid & remaining_value works for own_side=2
    op_net, tac_net, _ = _fresh_hybrid_nets(31)
    st_h = scenario.build([TP.skirmish(gap=300.0, generals=True)], P)
    spec_h = {
        "st": st_h, "card": UT.cards(st_h, "cpu").float(),
        "destroy": torch.tensor([True]), "enemy_scripts": ["hold_shoot"],
        "nav_list": [None], "plans": None,
    }
    roll_h = HS.HybridRollout(spec_h, op_net, tac_net, P, "cpu", widen_shooter_lord_targets=False)
    sim_step = SB.stepper("cpu", compile=False)
    roll_h.step_second(sim_step)
    roll_h.stalled[0] = True
    roll_h.step_second(sim_step)
    out0 = roll_h.finalize_outcome(fair_timeout=True)
    own_lord = ((st_h.u["side"][0] == 1) & st_h.u["lord"][0]).nonzero()[0, 0].item()
    roll_h.st.u["hp"][0, own_lord] = 0.25
    out1 = roll_h.finalize_outcome(fair_timeout=True)
    assert abs(float(out0["lord_hp"][0].item()) - float(out1["lord_hp"][0].item())) <= 1e-6

    st_rv = scenario.build([TP.skirmish(gap=300.0, generals=True)], P)
    spec_rv = {
        "st": st_rv, "card": UT.cards(st_rv, "cpu").float(),
        "destroy": torch.tensor([True]), "enemy_scripts": ["hold_shoot"],
        "nav_list": [None], "plans": None,
    }
    roll_rv = HS.HybridRollout(spec_rv, op_net, tac_net, P, "cpu", widen_shooter_lord_targets=False)
    trk_s2 = RV.CampaignTracker(roll_rv, own_side=2)
    roll_rv.st.u["r"][0, roll_rv.st.u["side"][0] == 1] = True
    assert int(RV.rollout_outcome_kind(roll_rv, own_side=2)[0].item()) == int(CR.OutcomeKind.ROUT_WIN)
    trk_s2.update(roll_rv)
    assert int(trk_s2.outcome[0].item()) == int(CR.OutcomeKind.ROUT_WIN) and float(trk_s2.u_term[0].item()) > 1.0

    # P2-6: physical timeout (st.done=True with own_up & en_up both True) maps to TIMEOUT_ATT / TIMEOUT_DEF
    st_to = scenario.build([TP.skirmish(gap=300.0, generals=True)], P)
    st_to.done[0] = True
    roll_to = HS.HybridRollout({
        "st": st_to, "card": UT.cards(st_to, "cpu").float(),
        "destroy": torch.tensor([True]), "enemy_scripts": ["hold_shoot"],
        "nav_list": [None], "plans": None,
    }, op_net, tac_net, P, "cpu", widen_shooter_lord_targets=False)
    exp_s1 = int(CR.OutcomeKind.TIMEOUT_ATT) if int(st_to.attacker[0].item()) == 1 else int(CR.OutcomeKind.TIMEOUT_DEF)
    exp_s2 = int(CR.OutcomeKind.TIMEOUT_DEF) if int(st_to.attacker[0].item()) == 1 else int(CR.OutcomeKind.TIMEOUT_ATT)
    assert int(RV.rollout_outcome_kind(roll_to, own_side=1)[0].item()) == exp_s1
    assert int(RV.rollout_outcome_kind(roll_to, own_side=2)[0].item()) == exp_s2

    # 4. P1-1 Side-2 Units.second parity: own hidden stalk unit on side 2 keeps vx/vz/f
    from net.operative import lower as LW
    sp2 = TP.skirmish(gap=200.0, generals=False)
    sp2["sides"][2]["units"][0]["key"] = "wh2_main_skv_inf_gutter_runners_0"
    sp2["sides"][2]["faction"] = "wh2_main_skv_skaven"
    st_s2 = scenario.build([sp2], P)
    s2_idx = (st_s2.u["side"][0] == 2).nonzero()[0, 0].item()
    st_s2.u["hid"][0, s2_idx] = True
    st_s2.u["vis"][0, s2_idx] = False
    st_s2.u["mv"][0, s2_idx] = True
    setup_s2 = DU._SideSetup(st_s2, P, "cpu", 2, UT.cards(st_s2, "cpu").float())
    units_s2 = LW.Units(setup_s2, SC.Unit(), targets=False, still=True, aim=True)
    assert units_s2.own_side == 2
    units_s2.second(st_s2)
    st_s2.t.fill_(1.0)
    st_s2.u["x"][0, s2_idx] += 4.5
    st_s2.u["z"][0, s2_idx] -= 2.0
    units_s2.second(st_s2)
    last_s2 = units_s2.ubuf[-1, 0, s2_idx]
    assert abs(float(last_s2[V.I["vx"]].item()) - 4.5) <= 1e-4
    assert abs(float(last_s2[V.I["vz"]].item()) + 2.0) <= 1e-4
    assert float(last_s2[V.I["f"]].item()) > 0.5
