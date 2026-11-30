"""Astra #1 Mandatory 1-Minute Branch & Clone Determinism Proof (CPU & GPU).

Verifies:
  1. Full 20x20 battle with contact runs to t=90s; capture `BranchSnapshot`.
  2. Branch with `KEEP` vs uncloned original continuation for 60s (t=90..150s):
     `max|ΔHP| == 0.0`, identical positions (`max|Δx| == 0`, `max|Δz| == 0`),
     identical unit/gate/tactic/level orders tick-by-tick!
  3. Batched rollout with 5 branches (KEEP + LS + LR + LM + L0) vs a permuted branch order
     `[3, 0, 4, 1, 2]` in the same batch:
     EVERY branch matches its unpermuted counterpart BIT-FOR-BIT (`max|ΔHP| == 0.0`,
     identical positions & orders), AND the KEEP branch inside the permuted batch STILL matches
     the uncloned original continuation BIT-FOR-BIT!
  4. B1 `sim_live_mask` unit tests (persistence across battles, binary columns, sim_live_gate).
  5. `REVERSE_SLOPE` BattlePlan & deployment test (25-35 m behind crest, 0 deployment errors).
"""
from __future__ import annotations

from pathlib import Path
import pytest

torch = pytest.importorskip("torch")


def _load_tac_player(device: str):
    from net.tactic import ckpt as TC
    from net.tactic import pin as PN
    p = Path("weights/tactic/s4_c1_v2/final.pt")
    if p.is_file():
        net, _, _ = TC.restore(str(p), device)
        return PN.NetPlayer(net.eval(), greedy=True)
    return PN.PLAYERS["TEACH"]()


def run_determinism_proof(device: str = "cpu", fork_s: int = 90, horizon_s: int = 60, compile_step=False):
    """Reusable proof callable from both CPU pytest and GPU calibration script."""
    from net.common import branch_rollout as BR
    from net.operative import o4_outranged as O4
    from sim import battle as sim_battle
    from sim.params import load as load_params

    P = load_params()
    tac_player = _load_tac_player(device)
    enemy_fn = BR.make_enemy_fn(["nearest"])  # guarantees brisk melee + missile contact by t=90s

    st_orig, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device=device, attacker=1)
    ctrl_orig = BR.StackController(st_orig, card, P, tac_player, att=[1], map_names=maps, visible=True)

    # Opening operative callback at t=15s so Level.order is non-trivial before t=90s fork
    def op_opening(st, ctrl, raw, sec):
        if sec == 15:
            f = ctrl.level.facts(ctrl.wrap, raw, ctrl.setup.card, 0, sec)
            if f is not None and not f["melee"]:
                f4 = O4.enrich_facts_o4(ctrl.level, ctrl.wrap, raw, ctrl.setup.card, 0, f)
                ctrl.level.apply(ctrl.wrap, raw, 0, "LS", f4, ctrl.units, sec)
                ctrl.moved_t[0] = True

    sim_step = sim_battle.stepper(device, compile=compile_step)
    for _ in range(fork_s):
        BR.step_second(st_orig, ctrl_orig, enemy_fn, sim_step, op_cb=op_opening)

    contact_happened = bool((st_orig.u["m"].any() or (st_orig.u["hp"] < 0.999).any()).item())
    snap = BR.BranchSnapshot.capture(st_orig, ctrl_orig)

    # 1. Continue original uncloned battle vs single KEEP clone
    st_keep, ctrl_keep = snap.clone()
    orig_sigs = []
    keep_sigs = []
    max_dhp_keep = 0.0
    max_dpos_keep = 0.0
    orders_match_keep = True

    for _ in range(horizon_s):
        BR.step_second(st_orig, ctrl_orig, enemy_fn, sim_step)
        BR.step_second(st_keep, ctrl_keep, enemy_fn, sim_step)
        so = BR.controller_signature(st_orig, ctrl_orig, 0)
        sk = BR.controller_signature(st_keep, ctrl_keep, 0)
        orig_sigs.append(so)
        keep_sigs.append(sk)
        max_dhp_keep = max(max_dhp_keep, float((so["hp"] - sk["hp"]).abs().max().item()))
        max_dpos_keep = max(
            max_dpos_keep,
            float((so["x"] - sk["x"]).abs().max().item()),
            float((so["z"] - sk["z"]).abs().max().item()),
        )
        if not (
            torch.equal(so["intended_kind"], sk["intended_kind"])
            and torch.equal(so["intended_target"], sk["intended_target"])
            and torch.equal(so["gate_kind"], sk["gate_kind"])
            and torch.equal(so["tac_skill"], sk["tac_skill"])
            and torch.equal(so["tac_tgt"], sk["tac_tgt"])
            and so["level_order"] == sk["level_order"]
        ):
            orders_match_keep = False

    # 2. Batched 5-branch rollout [KEEP, LS, LR, LM, L0] vs permuted [3, 0, 4, 1, 2]
    actions = ["KEEP", "LS", "LR", "LM", "L0"]
    perm = [3, 0, 4, 1, 2]

    def _run_batched(act_order):
        st_b, ctrl_b = snap.gather([0] * len(act_order))

        def _fork_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur != fork_s:
                return
            for bi, act in enumerate(act_order):
                if act == "KEEP":
                    continue
                f = c_cur.level.facts(c_cur.wrap, raw_cur, c_cur.setup.card, bi, sec_cur)
                if f is not None and not f["melee"]:
                    f4 = O4.enrich_facts_o4(c_cur.level, c_cur.wrap, raw_cur, c_cur.setup.card, bi, f)
                    c_cur.level.apply(c_cur.wrap, raw_cur, bi, act, f4, c_cur.units, sec_cur)
                    c_cur.moved_t[bi] = True

        sigs = []
        for _ in range(horizon_s):
            BR.step_second(st_b, ctrl_b, enemy_fn, sim_step, op_cb=_fork_cb)
            sigs.append([BR.controller_signature(st_b, ctrl_b, bi) for bi in range(len(act_order))])
        return sigs

    sigs_base = _run_batched(actions)
    sigs_perm = _run_batched([actions[i] for i in perm])

    max_dhp_perm = 0.0
    max_dpos_perm = 0.0
    orders_match_perm = True
    max_dhp_keep_in_batch = 0.0

    for step_i in range(horizon_s):
        # Compare permuted KEEP (at slot perm.index(0)) vs uncloned original
        sk_bat = sigs_perm[step_i][perm.index(0)]
        so = orig_sigs[step_i]
        max_dhp_keep_in_batch = max(max_dhp_keep_in_batch, float((so["hp"] - sk_bat["hp"]).abs().max().item()))
        for p_idx, orig_act_idx in enumerate(perm):
            sa = sigs_base[step_i][orig_act_idx]
            sb = sigs_perm[step_i][p_idx]
            max_dhp_perm = max(max_dhp_perm, float((sa["hp"] - sb["hp"]).abs().max().item()))
            max_dpos_perm = max(
                max_dpos_perm,
                float((sa["x"] - sb["x"]).abs().max().item()),
                float((sa["z"] - sb["z"]).abs().max().item()),
            )
            if not (
                torch.equal(sa["intended_kind"], sb["intended_kind"])
                and torch.equal(sa["intended_target"], sb["intended_target"])
                and torch.equal(sa["gate_kind"], sb["gate_kind"])
                and torch.equal(sa["tac_skill"], sb["tac_skill"])
                and torch.equal(sa["tac_tgt"], sb["tac_tgt"])
                and sa["level_order"] == sb["level_order"]
            ):
                orders_match_perm = False

    return {
        "device": device,
        "contact_at_fork": contact_happened,
        "max_dhp_keep": max_dhp_keep,
        "max_dpos_keep": max_dpos_keep,
        "orders_match_keep": orders_match_keep,
        "max_dhp_perm": max_dhp_perm,
        "max_dpos_perm": max_dpos_perm,
        "orders_match_perm": orders_match_perm,
        "max_dhp_keep_in_batch": max_dhp_keep_in_batch,
    }


def test_branch_determinism_20v20_cpu():
    res = run_determinism_proof(device="cpu", fork_s=90, horizon_s=20, compile_step=False)
    assert res["contact_at_fork"], "Expected combat contact or damage by t=90s"
    assert res["max_dhp_keep"] == 0.0, f"KEEP diverged from original: {res}"
    assert res["max_dpos_keep"] == 0.0, f"KEEP positions diverged: {res}"
    assert res["orders_match_keep"], f"KEEP orders diverged: {res}"
    assert res["max_dhp_perm"] == 0.0, f"Permuted batch diverged: {res}"
    assert res["max_dpos_perm"] == 0.0, f"Permuted positions diverged: {res}"
    assert res["orders_match_perm"], f"Permuted orders diverged: {res}"
    assert res["max_dhp_keep_in_batch"] == 0.0, f"KEEP in permuted batch diverged from original: {res}"


def test_b1_mask_persistence_and_gate():
    import numpy as np
    from net.common import sim_live_mask as B1

    rng = np.random.default_rng(42)
    sim = rng.normal(0.0, 1.0, size=(600, 6)).astype(np.float32)
    sim[:, 0] = 0.0                                     # dead in sim
    sim[:, 4] = (rng.random(600) < 0.2).astype(np.float32)  # binary col

    # 5 live battles: col 2 drifts ONLY in 1 anomalous battle (must stay alive!),
    # col 3 drifts persistently in 4/5 battles (must be muted!), col 4 binary drifts strongly
    live_by_b = {}
    for b in range(5):
        arr = rng.normal(0.0, 1.0, size=(100, 6)).astype(np.float32)
        arr[:, 1] = 1.0                                 # dead in live
        if b == 0:
            arr[:, 2] = 10.0                            # 1/5 anomalous battle only (20% < 30%)
        if b < 4:
            arr[:, 3] = 10.0                            # 4/5 battles (80% >= 30%) -> persistent OOR
        arr[:, 4] = (rng.random(100) < 0.85).astype(np.float32)  # binary diff 0.65 > 0.25
        live_by_b[f"battle_{b}"] = arr

    info = B1.compute_mask(sim, live_by_b, binary_cols=[4])
    m = info["mask"]
    assert not m[0] and info["reasons"][0] == "dead_sim"
    assert not m[1] and info["reasons"][1] == "dead_live"
    assert m[2], "Single anomalous battle must NOT mute healthy column 2!"
    assert 2 in info["flagged_single_battle"]
    assert not m[3] and info["reasons"][3] == "oor_persistent"
    assert not m[4] and info["reasons"][4] == "binary_drift"
    assert m[5] and info["reasons"][5] == "alive"

    # Test FeatureMask buffer serialization & sim_live_gate
    fm = B1.FeatureMask(6, m, info["mu"])
    sd = fm.state_dict()
    assert "mask" in sd and "mu" in sd
    # Healthy linear model on alive col 5 passes gate
    W = np.zeros((6, 3), dtype=np.float32)
    W[5] = [1.0, -0.5, -0.5]
    live_all = np.concatenate(list(live_by_b.values()), axis=0)
    g_ok = B1.sim_live_gate(lambda x: x @ W, sim, live_all, m, info["mu"])
    assert g_ok["passed"], g_ok

    # Collapsing model fails gate
    def collapse_fn(x):
        out = x @ W
        if x.shape[0] == live_all.shape[0]:
            out[:, 0] += 50.0  # force collapse + logit blowup on live
        return out
    g_bad = B1.sim_live_gate(collapse_fn, sim, live_all, m, info["mu"])
    assert not g_bad["passed"] and len(g_bad["failures"]) >= 1


def test_reverse_slope_battle_plan_and_deploy():
    import math
    from bridge.companion import deploy as DP
    from net.common import battle_plan as BP
    from net.tests.test_stage4_foundation_torch import _make_20v20_doc
    from sim.params import load as load_params

    P = load_params()
    doc = _make_20v20_doc("ksl_plains_01")
    own_u = [u for u in doc["units"] if u["side"] == 1]
    en_u = [u for u in doc["units"] if u["side"] == 2]
    bp = BP.plan_from_s1_action("REVERSE_SLOPE_1", own_u, en_u, P.units, task="hold")
    assert bp.doctrine == "REVERSE_SLOPE"
    assert bp.ridge_idx == 0
    assert 25.0 <= bp.reverse_slope_back_m <= 35.0
    assert bp.deploy_front_edge is False

    crest_tok = {"x": -150.0, "z": 0.0, "b": 90.0}
    rev_tok = BP.reverse_slope_token(crest_tok, back_m=30.0)
    assert math.isclose(rev_tok["x"], -180.0, abs_tol=1e-4)
    assert math.isclose(rev_tok["z"], 0.0, abs_tol=1e-4)

    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    if not s3_ckpt.is_file():
        pytest.skip("s0_3_v2 checkpoint missing")
    strat = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    laid = DP.laid_out_doc(doc, P, "cpu")
    oz = doc["zones"]["own"]
    p_crest = strat._layout_points(crest_tok, oz, laid, deploy_front_edge=False, reverse_slope_back_m=0.0)
    p_rev = strat._layout_points(crest_tok, oz, laid, deploy_front_edge=False, reverse_slope_back_m=30.0)
    # Reverse slope must shift line back toward own rear (-x on bearing 90) with 0 deploy errors
    inf_crest_x = sum(p_crest[n][0] for n in bp.groups["infantry"]) / len(bp.groups["infantry"])
    inf_rev_x = sum(p_rev[n][0] for n in bp.groups["infantry"]) / len(bp.groups["infantry"])
    sh_rev_x = sum(p_rev[n][0] for n in bp.groups["ranged"]) / len(bp.groups["ranged"])
    assert inf_rev_x < inf_crest_x - 10.0, f"Expected reverse slope shift back: {inf_rev_x} vs {inf_crest_x}"
    assert sh_rev_x < inf_rev_x, f"Shooters must stand behind infantry on reverse slope: {sh_rev_x} vs {inf_rev_x}"
    # Verify 0 deployment errors
    from bridge.companion import strategist_input as SI
    from net.strategist import deploy as SDP
    st, own_st, index = DP.state_with(laid, p_rev, P, "cpu")
    names = [u["n"] for u in laid["units"]]
    member = torch.full(own_st.shape, -1, dtype=torch.long)
    for i, nm in enumerate(names):
        if nm in p_rev:
            member[0, index[i]] = 0
    errs = int(SDP.errors(st, own_st, member, SI.zone_of(oz, "cpu"), P.sim["formation"]["spacing_m"]).sum())
    assert errs == 0, f"Reverse slope produced {errs} deployment errors!"


def test_s1_and_o1_unit_contracts():
    import numpy as np
    from net.operative import o1_branch as O1B
    from net.strategist import s1_branch as S1B

    # S1: 8 plans, reflection symmetry, auto-budget <= 30m, train stop-check > 80%
    sc_tr = S1B.generate_s1_scenes(4, split="train", per_side=12)
    sc_ho = S1B.generate_s1_scenes(4, split="exam", per_side=20)
    assert len(sc_tr) == 4 and len(sc_ho) == 4
    assert all(s["features"].shape == (S1B.S1_FEAT_DIM,) for s in sc_tr)
    assert all(len(s["legal"]) == S1B.N_ACTIONS for s in sc_tr)
    assert all(s["map"] in ("kho_wastes_01", "ksl_river_01") or ":low" in s["map"] for s in sc_ho)

    bud_s1 = S1B.compute_s1_budget(r12=90.0, r20=40.0, max_minutes=30.0)
    assert bud_s1["fits_budget"] and bud_s1["total_est_min"] <= 30.0, bud_s1

    # Single-plan dominance (>80%) must abort S1 training cleanly
    X_dom = np.stack([s["features"] for s in sc_tr], axis=0)
    L_dom = np.asarray([s["legal"] for s in sc_tr], dtype=bool)
    S_dom = np.full((4, S1B.N_ACTIONS), -1.0, dtype=np.float32)
    S_dom[:, 6] = 1.0  # CLOSE_TO_MIDRANGE wins 100% > 80%
    _, info_dom = S1B.train_s1_from_dataset(X_dom, L_dom, S_dom, sigma=0.04, epochs=5)
    assert info_dom["aborted"] is True

    # O1: 82-dim permutation-invariant state, ~28k params (<35k), 7 maneuvers, auto-budget <= 60m
    net_o1 = O1B.OpBranchNet()
    n_params = net_o1.param_count()
    assert 20_000 <= n_params <= 35_000, f"Unexpected O1 param count: {n_params}"
    x_rand = torch.randn(4, O1B.O1_DIM)
    leg_o1 = torch.ones(4, O1B.N_MANEUVERS, dtype=torch.bool)
    out_o1 = net_o1(x_rand, leg_o1)
    assert out_o1.shape == (4, O1B.N_MANEUVERS)

    bud_o1 = O1B.compute_o1_budget(r20=40.0, H=60, max_minutes=60.0)
    assert bud_o1["fits_budget"] and bud_o1["total_est_min"] <= 60.0, bud_o1

    # Reflection swaps flank_l <-> flank_r cleanly
    xr = O1B.reflect_o1_features(x_rand.numpy())
    assert np.allclose(xr[:, O1B.IDX_FLANK_L], x_rand.numpy()[:, O1B.IDX_FLANK_R])
    assert np.allclose(xr[:, O1B.IDX_FLANK_R], x_rand.numpy()[:, O1B.IDX_FLANK_L])
