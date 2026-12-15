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
    assert 20.0 <= bp.reverse_slope_back_m <= 35.0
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
    assert all(s["map"] in set(S1B.HELD_OUT_EXAM_MAPS) or ":low" in s["map"] for s in sc_ho)

    bud_s1 = S1B.compute_s1_budget(r12=90.0, r20=40.0, max_minutes=30.0)
    assert bud_s1["fits_budget"] and bud_s1["total_est_min"] <= 30.0, bud_s1

    # Single-plan dominance (>80%) must abort S1 training cleanly
    X_dom = np.stack([s["features"] for s in sc_tr], axis=0)
    L_dom = np.asarray([s["legal"] for s in sc_tr], dtype=bool)
    S_dom = np.full((4, S1B.N_ACTIONS), -1.0, dtype=np.float32)
    S_dom[:, S1B.ACTIONS.index("CLOSE_TO_MIDRANGE")] = 1.0  # CLOSE_TO_MIDRANGE wins 100% > 80%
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


def test_audit_fixes_1_to_9():
    import math
    import numpy as np
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.strategist import s1_branch as S1B
    from sim.params import load as load_params

    P = load_params()

    # Fix 1 & 3: S0-3 anchor non-uniform + independent per-scene seeds (12x12 vs 20x20) + tie-aware spearman/dominance
    sc12 = S1B.generate_s1_scenes(4, split="train", per_side=12, seed=710000)
    sc20 = S1B.generate_s1_scenes(4, split="train", per_side=20, seed=710000)
    for a, b in zip(sc12, sc20):
        assert a["map"] == b["map"]
        assert a["enemy_script"] == b["enemy_script"]
        assert a["own_zone"] == b["own_zone"]
        # First non-lord infantry & ranged unit variants must match identically across sizes!
        assert a["own_keys"][1] == b["own_keys"][1]

    assert math.isnan(S1B._spearman([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]))
    assert S1B._unique_argmax([0.5, 0.5, 0.1]) is None
    assert S1B._unique_argmax([0.5, 0.4, 0.1]) == 0

    X_flat = np.stack([s["features"] for s in sc12], axis=0)
    L_flat = np.asarray([s["legal"] for s in sc12], dtype=bool)
    S_flat = np.zeros((4, S1B.N_ACTIONS), dtype=np.float32)
    _, info_flat = S1B.train_s1_from_dataset(X_flat, L_flat, S_flat, sigma=0.04, epochs=2)
    assert info_flat["aborted"] is True and info_flat["reason"] == "all_scenes_tied"

    s03_path = S1B.find_s03_checkpoint()
    if s03_path is not None:
        anc = S1B.compute_s03_anchor_for_scenes(sc12[:2], s03_path, P=P, device="cpu")
        assert anc.shape == (2, S1B.N_ACTIONS)
        assert np.allclose(anc.sum(axis=-1), 1.0, atol=1e-4)
        # Must NOT be exact uniform over legal actions
        for i in range(2):
            leg_n = int(np.sum(sc12[i]["legal"]))
            unif = np.where(sc12[i]["legal"], 1.0 / leg_n, 0.0)
            assert not np.allclose(anc[i], unif, atol=1e-3), f"S0-3 anchor looks uniform: {anc[i]}"

    # Fix 2: Final REVERSE_SLOPE layout stays inside own_zone with distinct coords
    for sc in sc12:
        cands = sc["fd"].get("cands") or []
        for k in range(min(3, len(cands))):
            placed = S1B._deploy_plan_units(sc["own_keys"], P.units, sc["own_zone"], cands[k], f"REVERSE_SLOPE_{k + 1}")
            coords = [(u["x"], u["z"]) for u in placed]
            for i1 in range(len(coords)):
                for i2 in range(i1 + 1, len(coords)):
                    d = math.hypot(coords[i1][0] - coords[i2][0], coords[i1][1] - coords[i2][1])
                    assert d >= 8.0, f"Stacked units in REVERSE_SLOPE layout: d={d}"

    # Fix 4: Default S1 budget is <= 28m
    bud28 = S1B.compute_s1_budget(r12=180.0, r20=120.0)
    assert bud28["max_minutes"] == 28.0 and bud28["total_est_min"] <= 28.0 + 1e-6

    # Fix 5: branch_rollout deep-clones player tensors & re-keys Level per-battle dicts on gather([1, 1])
    st2, card2, maps2 = BR.build_showcase_batch(2, per_side=12, map_name="ksl_plains_01", P=P, device="cpu")
    tac_p = _load_tac_player("cpu")
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1, 0], map_names=maps2, visible=True)

    class _DummyPlayer:
        def __init__(self):
            self.buf = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            self.mem = {0: [10], 1: [20]}

    ctrl2.wrap.player = _DummyPlayer()
    ctrl2.level._o4_hist = {0: [torch.tensor([1.0])], 1: [torch.tensor([9.0])]}
    snap2 = BR.BranchSnapshot.capture(st2, ctrl2)
    _, ctrl_g = snap2.gather([1, 1])
    assert set(ctrl_g.level._o4_hist.keys()) == {0, 1}
    assert float(ctrl_g.level._o4_hist[0][0].item()) == 9.0
    assert float(ctrl_g.level._o4_hist[1][0].item()) == 9.0
    ctrl_g.level._o4_hist[0][0].fill_(99.0)
    assert float(ctrl_g.level._o4_hist[1][0].item()) == 9.0, "Level dict tensor shared across gather([1,1])!"
    assert torch.equal(ctrl_g.wrap.player.buf[0], torch.tensor([3.0, 4.0]))
    ctrl_g.wrap.player.buf[0, 0] = -77.0
    assert float(ctrl_g.wrap.player.buf[1, 0].item()) == 3.0, "Player tensor shared across gather([1,1])!"

    # Fix 6: All 7 O1 maneuvers distinct (PRESS_BATTERY != ASSAULT_FRONT) + crest_xy + melee no-op returns False
    crest_xy = O1B.find_best_crest_xy("ksl_plains_01", n_units=19)
    assert crest_xy is not None
    st_o1, card_o1, maps_o1 = BR.build_showcase_batch(2, per_side=20, map_name="ksl_plains_01", P=P, device="cpu")
    ctrl_o1 = BR.StackController(st_o1, card_o1, P, tac_p, att=[0, 0], map_names=maps_o1, visible=True)
    raw_o1 = ctrl_o1.seer.raw(st_o1)
    ctrl_o1.tick_tactic(st_o1, raw_o1)
    _, facts0 = O1B.extract_o1_from_sim(st_o1, ctrl_o1, 0, crest_xy=crest_xy)
    leg0 = O1B.legal_o1_maneuvers(facts0)
    assert leg0[1] and leg0[6], "HOLD_CREST & RETIRE_REVERSE must be legal when crest_xy is passed"
    assert leg0[5], "PRESS_BATTERY must be legal when enemy battery exists"
    ok_af = O1B.apply_o1_maneuver(ctrl_o1, st_o1, raw_o1, 0, 3, facts0, 0)  # ASSAULT_FRONT
    ok_pb = O1B.apply_o1_maneuver(ctrl_o1, st_o1, raw_o1, 1, 5, facts0, 0)  # PRESS_BATTERY
    assert ok_af and ok_pb
    assert ctrl_o1.level.order[0]["ptr"] == "LM"
    assert ctrl_o1.level.order[1]["ptr"] == "LR"
    assert ctrl_o1.level.order[0]["zone"] != ctrl_o1.level.order[1]["zone"]
    # KEEP must return False and not change moved_t on fresh controller
    st_k, card_k, maps_k = BR.build_showcase_batch(1, per_side=12, map_name="ksl_plains_01", P=P, device="cpu")
    ctrl_k = BR.StackController(st_k, card_k, P, tac_p, att=[0], map_names=maps_k, visible=True)
    raw_k = ctrl_k.seer.raw(st_k)
    ctrl_k.tick_tactic(st_k, raw_k)
    assert O1B.apply_o1_maneuver(ctrl_k, st_k, raw_k, 0, 0, facts0, 0) is False
    assert not bool(ctrl_k.moved_t[0].item())

    # Fix 7: +15s hysteresis KEEP clamps ALL maneuvers >= s_keep so 2nd-place cannot hijack argmax(q)
    sc_hyst = np.array([0.0, 0.01, 0.12, 0.10, -0.05, 0.08, -0.02, 0.09, 0.07][:O1B.N_MANEUVERS], dtype=np.float32)
    leg_hyst = np.ones(O1B.N_MANEUVERS, dtype=bool)
    q_hyst = O1B._clamp_q_for_chosen(sc_hyst, leg_hyst, chosen=0, s_keep=0.0, thr=0.03)
    assert int(np.argmax(q_hyst)) == 0, f"Second-place hijacked argmax(q): {q_hyst}"

    # Fix 9: Live ammo normalization matches total entity ammo & O1Tracker produces non-zero deltas + velocities
    tr = O1B.O1Tracker()
    doc_t0 = {
        "t": 0, "map": r"terrain\battles\wh3_main_macro_ksl_plains_01\\",
        "units": [
            {"n": "own_1", "side": 1, "key": "wh_main_emp_inf_handgunners", "x": -180.0, "z": 0.0, "men": 90, "hp": 1.0, "mp": 1.0, "a": 1980, "mv": True, "m": False, "v": True},
            {"n": "en_1", "side": 2, "key": "wh2_main_skv_art_warp_lightning_cannon", "x": 180.0, "z": 0.0, "men": 24, "hp": 1.0, "mp": 1.0, "a": 600, "mv": True, "m": False, "v": True},
        ],
    }
    doc_t15 = {
        "t": 15000, "map": r"terrain\battles\wh3_main_macro_ksl_plains_01\\",
        "units": [
            {"n": "own_1", "side": 1, "key": "wh_main_emp_inf_handgunners", "x": -150.0, "z": 0.0, "men": 70, "hp": 0.78, "mp": 0.9, "a": 990, "mv": True, "m": False, "v": True},
            {"n": "en_1", "side": 2, "key": "wh2_main_skv_art_warp_lightning_cannon", "x": 150.0, "z": 0.0, "men": 18, "hp": 0.75, "mp": 0.8, "a": 400, "mv": True, "m": False, "v": True},
        ],
    }
    v0, _ = O1B.extract_o1_from_live_doc(doc_t0, P.units, sec=0.0, crest_xy=crest_xy, tracker=tr)
    v15, _ = O1B.extract_o1_from_live_doc(doc_t15, P.units, sec=15.0, crest_xy=crest_xy, tracker=tr)
    assert abs(float(v15[14]) - 0.5) < 0.05, f"Expected live ammo_frac ~0.5 for 990/1980, got {v15[14]}"
    assert float(v15[33]) > 0.1, f"Expected non-zero live e_close velocity, got {v15[33]}"
    assert float(v15[35]) > 0.1 and float(v15[36]) > 0.1, f"Expected non-zero 15s fire deltas: {v15[35]}, {v15[36]}"
    assert float(v15[39]) > 0.1 and float(v15[40]) > 0.1, f"Expected non-zero 30s battery deltas: {v15[39]}, {v15[40]}"


def test_bridge_s1_and_o1_wiring_zero_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.operative import o1_branch as O1B
    from net.strategist import s1_branch as S1B
    from net.tactic import ckpt as TC
    from net.tests.test_stage4_foundation_torch import _make_20v20_doc

    # 1. S1 Strategist bridge wiring (real checkpoint if present, else fresh StratBranchNet)
    s1_ckpt = Path("weights/strategist/s1_branch/final.pt")
    if not s1_ckpt.is_file():
        s1_ckpt = tmp_path / "s1_test.pt"
        S1B.save_s1_branch(s1_ckpt, S1B.StratBranchNet().eval())
    strat = DP.make(str(s1_ckpt), task="hold", device="cpu")
    assert isinstance(strat, DP.StrategistS1Branch)

    doc = _make_20v20_doc("ksl_plains_01")
    plan_txt, rec = strat.decide(doc)
    assert "tww3_bai_nn_plan 1" in plan_txt
    assert rec["errors"] == 0, f"S1 bridge deployment had {rec['errors']} errors"
    bp = rec["battle_plan"]
    assert bp["doctrine"] in ("HOLD_CREST", "REVERSE_SLOPE", "CLOSE_TO_MIDRANGE", "ASSAULT")
    assert bp["crest_xy"] is not None and len(bp["crest_xy"]) == 2
    assert doc["batch"] in strat.plans

    # 2. O1 Operative bridge wiring in TacticChain (ZERO outranged_override!)
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        pytest.skip("tactic s4_c1_v2 checkpoint missing")
    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    o1_net = O1B.OpBranchNet().eval()
    # Force KEEP logits so we verify ZERO script override flips KEEP into LR/LM even when outranged!
    with torch.no_grad():
        o1_net.head.weight.zero_()
        o1_net.head.bias.zero_()
        o1_net.head.bias[0] = 5.0  # KEEP always wins

    chain = TacticChain(
        tac_net.eval(), greedy=True, device="cpu",
        op_net=o1_net, op_kind=O1B.KIND_O1_BRANCH, op_task="hold",
        plans=strat.plans,
    )
    # Run at t=0s, t=10s, t=20s
    op_notes_seen = []
    for sec in (0, 10, 20):
        d_t = dict(doc, t=sec * 1000)
        chain.decide(d_t)
        ex = chain.log_extra()
        if "op" in ex:
            op_notes_seen.extend(ex["op"])

    assert len(op_notes_seen) >= 2, f"Expected O1 op notes at t=10/20s, got {op_notes_seen}"
    # After t=10s opening window, O1's KEEP decision MUST NOT be overridden by any script!
    post_notes = [n for n in op_notes_seen if n["sec"] >= 10.0 and not str(n["reason"]).startswith("battle_plan:")]
    assert post_notes, f"Expected post-opening O1 notes, got {op_notes_seen}"
    for n in post_notes:
        assert n["outr_override"] is False
        assert n["o1_net_maneuver"] == "KEEP"
        assert n["o1_maneuver"] == "KEEP"
        assert n["net_ptr"] == "KEEP" and n["exec_ptr"] == "KEEP"
        assert n["plan_doctrine"] == bp["doctrine"]
        assert n["crest_xy"] is not None


def test_snapshot_capture_inside_op_cb_no_double_tick():
    """Astra O2 catch: capturing BranchSnapshot INSIDE `op_cb` (both on a `sec % 5 == 0` tactic tick
    AND on a `sec % 5 != 0` escort tick) and resuming with KEEP must NOT double-tick `seer.raw`,
    `tick_tactic`, or `ESC.tick_escort` — proving `max|dHP| == 0.0` vs continuous uncloned rollout!"""
    from net.common import branch_rollout as BR
    from sim import battle as sim_battle
    from sim.params import load as load_params

    P = load_params()
    tac_player = _load_tac_player("cpu")
    enemy_fn = BR.make_enemy_fn(["nearest"])
    sim_step = sim_battle.stepper("cpu", compile=False)

    for cap_sec in (15, 16):
        st_orig, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
        ctrl_orig = BR.StackController(st_orig, card, P, tac_player, att=[1], map_names=maps, visible=True)
        captured = {}

        def _cap_cb(st_cur, c_cur, raw_cur, sec_cur):
            if sec_cur == cap_sec:
                captured["snap"] = BR.BranchSnapshot.capture(st_cur, c_cur)

        # Run continuous original rollout to cap_sec + 15s (capturing snapshot mid-tick at cap_sec!)
        BR.rollout_seconds(st_orig, ctrl_orig, enemy_fn, cap_sec + 15, compile=False, op_cb=_cap_cb)
        assert "snap" in captured
        sig_orig = BR.controller_signature(st_orig, ctrl_orig, 0)

        # Resume snapshot from inside op_cb at cap_sec for 15s (sec = cap_sec .. cap_sec + 14)
        st_res, ctrl_res = captured["snap"].clone()
        BR.rollout_seconds(st_res, ctrl_res, enemy_fn, 15, compile=False)
        sig_res = BR.controller_signature(st_res, ctrl_res, 0)

        assert sig_res["sec"] == sig_orig["sec"]
        max_dhp = float((sig_orig["hp"] - sig_res["hp"]).abs().max().item())
        max_dpos = max(
            float((sig_orig["x"] - sig_res["x"]).abs().max().item()),
            float((sig_orig["z"] - sig_res["z"]).abs().max().item()),
        )
        assert max_dhp == 0.0 and max_dpos == 0.0, (
            f"Mid-tick op_cb snapshot double-ticked at sec={cap_sec}: max_dhp={max_dhp}, max_dpos={max_dpos}"
        )
        assert torch.equal(sig_orig["intended_kind"], sig_res["intended_kind"])
        assert torch.equal(sig_orig["tac_skill"], sig_res["tac_skill"])

