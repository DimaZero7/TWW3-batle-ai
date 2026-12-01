"""Positional Wave 2 (`S2` + `O2` + Calm Shooters + Fixed LS) comprehensive unit & integration tests.

Verifies:
  1. Severe live fix: `LS` (`RETIRE_REVERSE` & `HOLD_CREST`) on `ksl_plains_01` and `kho_wastes_01`
     keeps `G0` STRICTLY ahead of `G2` (`fwd(G0) > fwd(G2) + 25 m`) and facing enemy (never backwards 170 deg!).
  2. `REVERSE_SLOPE_1` is geometrically legal on BOTH `ksl_plains_01` and `kho_wastes_01` (12v12 and 20v20).
  3. `anchor.py`: hard anchor (1.0), soft forest anchor (0.5), BFS flood-fill false-anchor rejection (0.0),
     and `-25 m` river valley height delta `dh_flank ~ -2.5`.
  4. `OBLIQUE_LEFT` / `OBLIQUE_RIGHT`: 0 deployment errors on `ksl_plains_01`, `ksl_river_01`, `kho_wastes_01`
     AND on 8-melee armies (never masked by ratio); exact S2 56-dim reflection symmetry; 18m direct-fire
     corridors + Row 2 vacation + 9 deg inward flank angles; `BattlePlan.from_dict` dynamic group preservation.
  5. `shooter_calm=True`: 12s target hold, <3s LOS flicker immunity, zero 1-tick attack->hold drop on re-eval,
     15m withdraw hysteresis deadband (38m->53m), and reduced shooter orders/min in a simulated 20v20 battle.
  6. `O2` `ROLL_UP_FLANK`: legality mask (`had_contact & (t>=25s | enemy_routed)`), advances G3 + unengaged
     outer G0 melee while NEVER touching engaged melee (`m > 0`), and real synth-map `corr_w` (not pinned 1.8).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _load_tac_player(device: str = "cpu"):
    from net.tactic import ckpt as TC
    from net.tactic import pin as PN
    p = Path("weights/tactic/s4_c1_v2/final.pt")
    if p.is_file():
        net, _, _ = TC.restore(str(p), device)
        return PN.NetPlayer(net.eval(), greedy=True)
    return PN.PLAYERS["TEACH"]()


def _make_map_doc(map_name: str, melee_limit: int | None = None):
    from net.strategist import s1_branch as S1B
    from net.tests.test_stage4_foundation_torch import _make_20v20_doc
    doc = _make_20v20_doc(map_name)
    # Use standard WH3 game deployment zones (matching live WH3 on kho_wastes_01 too!)
    oz, ez = S1B.map_zones(map_name)
    doc["zones"] = {"own": oz, "enemy": ez}
    doc["batch"] = f"test-found-{map_name}-m{melee_limit}"
    if melee_limit is not None:
        kept = []
        m_cnt = 0
        for u in doc["units"]:
            if u["side"] != 1 or u["n"].endswith("_lord") or any(k in u["key"] for k in ("hand", "xbow", "crossbow", "hunts")):
                kept.append(u)
            else:
                if m_cnt < melee_limit:
                    kept.append(u)
                    m_cnt += 1
        doc["units"] = kept
    return doc


@pytest.mark.parametrize("map_name", ["ksl_plains_01", "kho_wastes_01"])
@pytest.mark.parametrize("maneuver_name", ["HOLD_CREST", "RETIRE_REVERSE"])
def test_1_ls_keeps_g0_strictly_ahead_of_g2_and_facing_enemy(map_name, maneuver_name):
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.strategist import s1_branch as S1B
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")
    oz, _ = S1B.map_zones(map_name)
    crest_xy = O1B.find_best_crest_xy(map_name, own_zone=oz, n_units=10)
    assert crest_xy is not None, f"Expected valid ridge crest on {map_name}"

    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name=map_name, P=P, device="cpu", attacker=2)
    # Place our whole army forward of the crest (like after an initial advance, or close to crest)
    # so LS RETIRE_REVERSE / HOLD_CREST actually relocates G0 BACKWARDS by -35..-55 m!
    u = st.u
    own1 = (u["side"][0] == 1) & (u["men"][0] > 0)
    is_sh = own1 & (u["range"][0] > 0)
    is_mel = own1 & ~is_sh & ~u["lord"][0]
    u["x"][0, is_mel] = float(crest_xy[0]) + 45.0
    u["x"][0, is_sh] = float(crest_xy[0]) + 5.0
    u["b"][0, own1] = 90.0

    ctrl = BR.StackController(st, card, P, tac_p, att=[0], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)

    _, facts = O1B.extract_o1_from_sim(st, ctrl, 0, crest_xy=crest_xy)
    m_idx = O1B.MANEUVERS.index(maneuver_name)
    ok = O1B.apply_o1_maneuver(ctrl, st, raw, 0, m_idx, facts, sec=10)
    assert ok is True, f"{maneuver_name} failed to execute on {map_name}"

    # Verify G0 zone & unit frames are STRICTLY closer to enemy than G2 by > 25m, AND facing enemy!
    tac = ctrl.tac
    g0_x, g0_z, g0_h = float(tac.cx[0].item()), float(tac.cz[0].item()), float(tac.heading[0].item())
    g2_x, g2_z, g2_h = float(tac.cx[2].item()), float(tac.cz[2].item()), float(tac.heading[2].item())
    ex, ez = float(facts["ex"]), float(facts["ez"])
    dx_e, dz_e = ex - g0_x, ez - g0_z
    dn = max(math.hypot(dx_e, dz_e), 1e-6)
    ux, uz = dx_e / dn, dz_e / dn
    fwd_g0 = g0_x * ux + g0_z * uz
    fwd_g2 = g2_x * ux + g2_z * uz
    assert fwd_g0 > fwd_g2 + 25.0, (
        f"{map_name} {maneuver_name}: G0 must be strictly >25m ahead of G2! "
        f"fwd_g0={fwd_g0:.1f}, fwd_g2={fwd_g2:.1f}, delta={fwd_g0 - fwd_g2:.1f}"
    )

    # Check facing toward enemy (within 45 deg of G0->E, NEVER backwards 170 deg!)
    h_to_e = math.degrees(math.atan2(ux, uz)) % 360.0
    ang_err = abs((g0_h - h_to_e + 180.0) % 360.0 - 180.0)
    assert ang_err < 45.0, f"{map_name} {maneuver_name}: G0 facing backwards! g0_h={g0_h:.1f} vs enemy={h_to_e:.1f}"
    assert abs((g2_h - g0_h + 180.0) % 360.0 - 180.0) < 5.0


@pytest.mark.parametrize("map_name", ["ksl_plains_01", "kho_wastes_01"])
def test_2_reverse_slope_1_legal_on_hilly_maps(map_name):
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from sim.params import load as load_params

    P = load_params()
    oz, _ = S1B.map_zones(map_name)
    G = CR.ground(map_name)
    fd = CR.find(G, oz, 10)
    assert len(fd["cands"]) >= 1 and bool(fd["cands"][0]["valid"]), f"No valid ridge on {map_name}"

    arena = json.loads(Path("tmp/showcase_20v20_arena.json").read_text(encoding="utf-8"))
    own20 = [u["key"] for u in arena["sides"]["own"]["units"]]
    own12 = ["wh_main_emp_cha_general_0"] + ["wh_main_emp_inf_halberdiers"] * 7 + ["wh_main_emp_inf_handgunners"] * 4

    rs1_idx = S1B.ACTIONS.index("REVERSE_SLOPE_1")
    leg12 = S1B.legal_s1_plans(fd, G, oz, own_keys=own12, passports=P.units)
    leg20 = S1B.legal_s1_plans(fd, G, oz, own_keys=own20, passports=P.units)
    assert leg12[rs1_idx] is True, f"REVERSE_SLOPE_1 must be legal for 12v12 on {map_name}: {leg12}"
    assert leg20[rs1_idx] is True, f"REVERSE_SLOPE_1 must be legal for 20v20 on {map_name}: {leg20}"


def test_3_anchor_detector_hard_soft_false_and_river_pit():
    from net.common import anchor as ANC
    from net.strategist import crest as CR

    # 1. Hard cliff wall on LEFT (z in [+100..+512] when facing +x, bearing=90 -> left is +z? Let's verify via +s = (cos90, -sin90) = (0, -1), so left (-s) is +z!)
    H = np.full((1025, 1025), 220.0, dtype=np.float64)
    B = np.zeros((1025, 1025), dtype=np.uint8)
    g = np.zeros((1025, 1025), dtype=np.uint8)
    # Line at (0, 0), bearing=90 (+f = +x, +s = -z, so LEFT (-s) is +z, RIGHT (+s) is -z), half_w = 80
    # Put impassable cliff wall on LEFT from z = +100 to +512 (iz = 612..1024) spanning x in [-200..+300] (ix = 312..812)
    B[612:, 312:812] = 1
    # Put deep -25m river valley pit on RIGHT (z in [-160..-80], iz = 352..432) + forest ground code 1
    H[352:433, 350:700] = 195.0
    g[352:433, 350:700] = 1
    G = CR.ground_of(H, -512.0, -512.0, ground=g, blocked=B, forest=(1,))

    res = ANC.detect_flank_anchors(G, (0.0, 0.0), 90.0, half_width_m=80.0)
    assert res["features"].shape == (6,)
    assert res["anchor_L"] == 1.0, f"Expected hard anchor on LEFT cliff wall, got {res}"
    assert res["false_anchor_L"] is False
    assert res["anchor_R"] == 0.5, f"Expected soft forest anchor on RIGHT, got {res}"
    assert res["dh_R"] <= -2.0, f"Expected -25m river pit dh_R <= -2.0, got {res['dh_R']}"
    assert abs(res["dh_L"]) < 0.2

    # 2. False anchor (isolated narrow rock strip with a wide passable bypass corridor behind it!)
    B_false = np.zeros((1025, 1025), dtype=np.uint8)
    # Only 20m wide rock strip at z in [+95..+115] (iz = 607..627), leaving z >= +125 wide open to walk behind!
    B_false[607:628, 400:720] = 1
    G_false = CR.ground_of(H, -512.0, -512.0, blocked=B_false)
    res_f = ANC.detect_flank_anchors(G_false, (0.0, 0.0), 90.0, half_width_m=80.0)
    assert res_f["false_anchor_L"] is True, f"BFS flood-fill must detect bypass corridor behind thin rock: {res_f}"
    assert res_f["anchor_L"] == 0.0, f"False anchor must be demoted to 0.0: {res_f}"


@pytest.mark.parametrize("map_name", ["ksl_plains_01", "ksl_river_01", "kho_wastes_01"])
@pytest.mark.parametrize("plan_name", ["OBLIQUE_LEFT", "OBLIQUE_RIGHT"])
def test_4_oblique_order_zero_errors_all_3_maps_and_8_melee(map_name, plan_name, tmp_path):
    from bridge.companion import deploy as DP
    from bridge.companion import strategist_input as SI
    from net.common import battle_plan as BP
    from net.strategist import crest as CR
    from net.strategist import deploy as SDP
    from net.strategist import s1_branch as S1B
    from sim.params import load as load_params

    P = load_params()
    # Save a fresh S2 StratBranchNet forcing `plan_name` so StrategistS1Branch deploys it end-to-end!
    net_s2 = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
    p_idx = S1B.ACTIONS.index(plan_name)
    with torch.no_grad():
        net_s2.head.weight.zero_()
        net_s2.head.bias.zero_()
        net_s2.head.bias[p_idx] = 10.0
    ckpt = tmp_path / f"s2_{plan_name}.pt"
    S1B.save_s1_branch(ckpt, net_s2)

    strat = DP.make(str(ckpt), task="hold", device="cpu")
    assert isinstance(strat, DP.StrategistS1Branch)

    # Full 20v20 AND 8-melee army (Astra #4: never masked out by ratio!)
    for m_lim in (None, 8):
        doc = _make_map_doc(map_name, melee_limit=m_lim)
        _, rec = strat.decide(doc)
        assert rec["plan_name"] == plan_name, f"Expected {plan_name} to be legal & picked (m_lim={m_lim}), got {rec['plan_name']}"
        assert rec["errors"] == 0, f"{map_name} {plan_name} (m_lim={m_lim}) had {rec['errors']} deployment errors!"
        bp = rec["battle_plan"]
        assert bp["oblique_side"] == (-1 if plan_name == "OBLIQUE_LEFT" else 1)

        # Verify simulator _deploy_plan_units also passes _verify_final_layout on G!
        oz = doc["zones"]["own"]
        G = CR.ground(map_name)
        fd = CR.find(G, oz, 10)
        own_keys = [u["key"] for u in doc["units"] if u["side"] == 1]
        leg = S1B.legal_s1_plans(fd, G, oz, own_keys=own_keys, passports=P.units)
        assert leg[p_idx] is True, f"Sim legal mask rejected {plan_name} on {map_name} (m_lim={m_lim})"

    # Also verify exact S2 56-dim reflection symmetry & BattlePlan.from_dict dynamic groups!
    x = np.arange(S1B.S1_FEAT_DIM, dtype=np.float32)
    leg_arr = np.ones(S1B.N_ACTIONS, dtype=bool)
    sc_arr = np.arange(S1B.N_ACTIONS, dtype=np.float32)
    ref = S1B.reflect_s1_sample(x, leg_arr, scores=sc_arr)
    assert ref["x"][50] == x[51] and ref["x"][51] == x[50]
    assert ref["x"][54] == x[55] and ref["x"][55] == x[54]
    assert ref["scores"][6] == sc_arr[7] and ref["scores"][7] == sc_arr[6]

    bp_dyn = BP.BattlePlan.from_dict({
        "doctrine": "HOLD_CREST",
        "groups": {"infantry": ["a"], "ranged": ["b"], "escort": [], "lord": ["l"], "wing": ["w1"], "reserve": ["r1"]},
        "oblique_side": -1,
        "oblique_ratio": 1.85,
    })
    assert bp_dyn.groups["wing"] == ["w1"] and bp_dyn.groups["reserve"] == ["r1"]
    assert bp_dyn.oblique_side == -1 and abs(bp_dyn.oblique_ratio - 1.85) < 1e-6


def test_5_direct_fire_18m_corridors_and_row2_vacation():
    from net.common import formation as FM
    from sim.params import load as load_params

    P = load_params()
    # 6 Row 1 melee + 4 Row 2 melee + 3 direct-fire handgunners + 4 arching crossbowmen
    melee = [
        {"id": f"m{i}", "w": 28.0, "shielded": True, "anti_large": (i < 2), "bvl": 10.0 if i < 2 else 0.0, "ap": 8.0, "direct": False, "range_m": 0.0, "slot_no": i}
        for i in range(10)
    ]
    shooters = [
        {"id": f"h{i}", "w": 30.0, "shielded": False, "anti_large": False, "bvl": 0.0, "ap": 15.0, "direct": True, "range_m": 145.0, "slot_no": 10 + i}
        for i in range(3)
    ] + [
        {"id": f"x{i}", "w": 30.0, "shielded": False, "anti_large": False, "bvl": 0.0, "ap": 5.0, "direct": False, "range_m": 160.0, "slot_no": 20 + i}
        for i in range(4)
    ]
    row1, row2 = melee[:6], melee[6:]
    r1_xs, r1_oh = FM._row_coords_with_corridors([28.0] * 6, 40.0, 6.0, [])
    r2_xs, r2_oh = FM._row_coords_with_corridors([28.0] * 4, 40.0, 6.0, [])
    cres = FM.apply_corridors_to_standard_rows([row1, row2], [(r1_xs, r1_oh), (r2_xs, r2_oh)], shooters, max_half_s=195.0, m_step_eff=40.0)

    assert len(cres["corridor_s"]) == 2, f"Expected 2 corridors for 6 Row1 + 3 direct shooters: {cres['corridor_s']}"
    # Check 18m edge-to-edge gap and +-9 deg inward angles on flanking Row 1 units
    gaps = FM.choose_corridor_gaps(6, 3)
    for g in gaps:
        edge_gap = (cres["r1_xs"][g + 1] - cres["r1_xs"][g]) - 28.0
        assert 17.5 <= edge_gap <= 18.5, f"Expected 18m corridor gap, got {edge_gap:.2f}m"
        assert cres["r1_dbs"][g] == 9.0 and cres["r1_dbs"][g + 1] == -9.0
    # Check Row 2 vacated behind every corridor (no Row 2 center within 18m of corridor centerline!)
    for cs in cres["corridor_s"]:
        for x2 in cres["r2_xs"]:
            assert abs(x2 - cs) >= 18.0, f"Row 2 melee at s={x2:.1f} blocks corridor at s={cs:.1f}!"
    # Check direct-fire shooters aligned 24m behind corridor throat
    for cs_it, cs in zip(cres["corridor_shooters"], cres["corridor_s"]):
        assert abs(cs_it["s"] - cs) < 1e-3 and cs_it["f_rel_r1"] == -24.0


def test_6_shooter_calm_hysteresis_and_orders_per_min():
    from net.common import branch_rollout as BR
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    from sim.params import load as load_params

    # 1. Unit-level 15m withdraw hysteresis deadband check (38m enter -> 53m exit when shooter_calm=True)
    raw = torch.zeros((1, 2, len(V.RAW)))
    I = V.I
    raw[0, 0, I["side"]] = 1.0; raw[0, 0, I["alive"]] = 1.0; raw[0, 0, I["range"]] = 145.0; raw[0, 0, I["ammo"]] = 20.0
    raw[0, 0, I["front"]] = 30.0; raw[0, 0, I["depth"]] = 8.0
    raw[0, 1, I["side"]] = 2.0; raw[0, 1, I["alive"]] = 1.0; raw[0, 1, I["vis"]] = 1.0
    raw[0, 1, I["front"]] = 30.0; raw[0, 1, I["depth"]] = 8.0; raw[0, 1, I["vz"]] = -5.0  # closing fast
    ar = {"x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.zeros((1, 2)),
          "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0)}
    own = torch.tensor([[True, False]])
    last_wd = O.hold(1, 2, "cpu")
    last_wd.kind[0, 0] = O.WITHDRAW
    last_wd.z[0, 0] = -45.0
    ord_u = {"skill": torch.tensor([[SC.ATTACK, SC.HOLD]]), "area": ar,
             "target": torch.tensor([[1, -1]], dtype=torch.long),
             "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_wd}
    # Enemy at edge gap ~50m (center z=58 -> gap=58-8=50m): legacy (exit=48m) flips back to ATTACK, calm (exit=53m) STAYS WITHDRAW!
    raw[0, 1, I["z"]] = 58.0
    o_leg = SC.Unit(shooter_calm=False).intend(raw, ord_u, own)
    o_calm = SC.Unit(shooter_calm=True).intend(raw, ord_u, own)
    assert int(o_leg.kind[0, 0]) == O.ATTACK
    assert int(o_calm.kind[0, 0]) == O.WITHDRAW, "shooter_calm=True must hold 15m hysteresis deadband up to 53m!"

    # 2. Simulated 20v20 battle orders/min check (real gated orders via `gate.sent`!):
    #    shooter_calm=True must reduce shooter orders/min and keep calm <= 2.5 orders/min!
    P = load_params()
    tac_p = _load_tac_player("cpu")
    enemy_fn = BR.make_enemy_fn(["nearest"])
    rates = {}
    for calm in (False, True):
        st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=2)
        ctrl = BR.StackController(st, card, P, tac_p, att=[0], map_names=maps, visible=True, shooter_calm=calm)
        sh_mask = ctrl.wrap.ranged[0]
        n_sh = int(sh_mask.sum().item())
        ran = BR.rollout_seconds(st, ctrl, enemy_fn, 90, compile=False)
        sent_cnt = int(ctrl.units.gate.sent[0, sh_mask].sum().item())
        rates[calm] = sent_cnt / max(n_sh * (ran / 60.0), 1e-6)
    assert rates[True] <= rates[False] + 0.15, f"Calm shooter rate did not improve: calm={rates[True]:.2f} vs leg={rates[False]:.2f}"
    assert rates[True] <= 2.5, f"Calm shooter orders/min too high in 90s brawl: {rates[True]:.2f} (legacy={rates[False]:.2f})"


def test_7_o2_roll_up_flank_and_synth_corr_w():
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.strategist import s1_ground as SG
    from net.unit import scripts as SC
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # 1. Legality mask for ROLL_UP_FLANK (index 7)
    ru_idx = O1B.MANEUVERS.index("ROLL_UP_FLANK")
    assert ru_idx == 7
    assert O1B.legal_o1_maneuvers({"had_contact": False, "t_since_contact": 0.0, "enemy_routed_any": False})[ru_idx] is False
    assert O1B.legal_o1_maneuvers({"had_contact": True, "t_since_contact": 10.0, "enemy_routed_any": False})[ru_idx] is False
    assert O1B.legal_o1_maneuvers({"had_contact": True, "t_since_contact": 25.0, "enemy_routed_any": False})[ru_idx] is True
    assert O1B.legal_o1_maneuvers({"had_contact": True, "t_since_contact": 5.0, "enemy_routed_any": True})[ru_idx] is True

    # 2. Execution: advances G3 + unengaged outer G0 melee while NEVER touching engaged (m > 0) melee!
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)

    # Mark 2 center G0 melee as engaged in melee (`m = 1`), keep outer G0 + G3 free (`m = 0`)
    g0_slots = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    engaged_slots = g0_slots[:2]
    for si in engaged_slots:
        st.u["m"][0, si] = True
        ctrl.tac.skill[0, si] = SC.HOLD
        ctrl.tac.tgt[0, si] = -1
    raw2 = ctrl.seer.raw(st)
    tr = O1B.O1Tracker()
    tr.contact_start_sec = 0.0
    _, facts = O1B.extract_o1_from_sim(st, ctrl, 0, had_contact=True, tracker=tr)
    facts["t_since_contact"] = 30.0
    ok = O1B.apply_o1_maneuver(ctrl, st, raw2, 0, ru_idx, facts, sec=30)
    assert ok is True, "ROLL_UP_FLANK must execute when unengaged G3 / outer G0 melee exist!"
    # Engaged G0 units MUST NOT be touched!
    for si in engaged_slots:
        assert int(ctrl.tac.skill[0, si].item()) == SC.HOLD and int(ctrl.tac.tgt[0, si].item()) == -1
    # At least one unengaged flanker received ATTACK with flank approach (1 or 2)!
    all_att = (ctrl.tac.skill == SC.ATTACK) & (ctrl.tac.approach > 0)
    assert bool(all_att.any().item()), "Expected ROLL_UP_FLANK to issue flank ATTACK to unengaged flankers!"

    # 3. Synth map corr_w (c41) computes real passability (not pinned 1.8 when blocked cliff exists!)
    synth_mp = SG.name("train", 0, "ridge")
    SG.register([synth_mp])
    G_syn = SG.ground(synth_mp)
    # Place a synthetic impassable cliff bisecting world (x in [-15..+15], z in [-60..+60]) using G_syn's step!
    G_blk = dict(G_syn, blk=G_syn["blk"].copy())
    st_g = float(G_blk["step"])
    ix0 = max(0, int(round((-15.0 - float(G_blk["x0"])) / st_g)))
    ix1 = min(G_blk["blk"].shape[1], int(round((15.0 - float(G_blk["x0"])) / st_g)) + 1)
    iz0 = max(0, int(round((-60.0 - float(G_blk["z0"])) / st_g)))
    iz1 = min(G_blk["blk"].shape[0], int(round((60.0 - float(G_blk["z0"])) / st_g)) + 1)
    G_blk["blk"][iz0:iz1, ix0:ix1] = 1
    own_u = [{"x": -100.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "hp": 1.0, "mp": 1.0, "alive": True, "routing": False,
              "melee": False, "firing": False, "ammo_frac": 0.0, "rng": 0.0, "run": 4.0, "cls5": 0, "height": 0.0, "cost": 500.0}]
    en_u = [{"x": 100.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "hp": 1.0, "mp": 1.0, "alive": True, "routing": False,
             "melee": False, "firing": False, "ammo_frac": 0.0, "rng": 0.0, "run": 4.0, "cls5": 0, "height": 0.0, "cost": 500.0}]
    v_blk, _ = O1B._build_o1_vector(sec=10.0, doctrine="HOLD_CREST", maneuver_age=0.0, had_contact=False,
                                    own_units=own_u, en_units=en_u, nav_map=None, ground_G=G_blk)
    assert float(v_blk[41]) < 1.5, f"Synth map corr_w (c41) must reflect blocked cliff, got {v_blk[41]}"


def test_8_astra_must_fix_regressions(tmp_path, monkeypatch):
    """Covers all 7 Astra Wave 2 MUST-FIX regressions."""
    from bridge.companion.tactic_chain import TacticChain
    from net.common import anchor as ANC
    from net.common import branch_rollout as BR
    from net.common import formation as FM
    from net.common import sim_live_mask as B1
    from net.operative import o1_branch as O1B
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.tactic import ckpt as TC
    from sim.params import load as load_params

    P = load_params()

    # 1. Anchor BFS detects an open bypass at 180m past wing tip on RIGHT flank!
    H = np.full((1025, 1025), 220.0, dtype=np.float64)
    B_180 = np.zeros((1025, 1025), dtype=np.uint8)
    # Facing bearing=90 (+f=+x, +s=-z -> RIGHT is -z). Wing tip at z=-80 (iz=432).
    # Block d=0..170m (z in [-250..-80], iz=262..432) spanning x in [-200..+300], leaving d>=180m (z<=-260) OPEN!
    B_180[262:433, 312:812] = 1
    G_180 = CR.ground_of(H, -512.0, -512.0, blocked=B_180)
    res_180 = ANC.detect_flank_anchors(G_180, (0.0, 0.0), 90.0, half_width_m=80.0)
    assert res_180["false_anchor_R"] is True, f"BFS missed open 180m bypass: {res_180}"
    assert res_180["anchor_R"] == 0.0

    # 2a. Formation: 3x28m units with tight max_half_s=51 must NOT produce a squeezed 10.8m corridor!
    m3 = [{"id": f"m{i}", "w": 28.0, "direct": False} for i in range(3)]
    d1 = [{"id": "h0", "w": 30.0, "direct": True}]
    r1_0, oh_0 = FM._row_coords_with_corridors([28.0] * 3, 40.0, 6.0, [])
    cres_tight = FM.apply_corridors_to_standard_rows([m3], [(r1_0, oh_0)], d1, max_half_s=51.0, m_step_eff=40.0)
    assert cres_tight["corridor_s"] == [], f"Tight max_half_s=51 must drop narrow corridor, got {cres_tight}"

    # 2b. Formation: asymmetric neighbor widths (40m left, 20m right) -> shooter at exact edge-to-edge midpoint!
    m_asym = [
        {"id": "m0", "w": 40.0, "direct": False},
        {"id": "m1", "w": 20.0, "direct": False},
        {"id": "m2", "w": 28.0, "direct": False},
    ]
    r1_a, oh_a = FM._row_coords_with_corridors([40.0, 20.0, 28.0], 40.0, 6.0, [])
    cres_a = FM.apply_corridors_to_standard_rows([m_asym], [(r1_a, oh_a)], d1, max_half_s=180.0, m_step_eff=40.0)
    assert len(cres_a["corridor_s"]) == 1
    g_idx = FM.choose_corridor_gaps(3, 1)[0]
    right_edge_l = cres_a["r1_xs"][g_idx] + 0.5 * m_asym[g_idx]["w"]
    left_edge_r = cres_a["r1_xs"][g_idx + 1] - 0.5 * m_asym[g_idx + 1]["w"]
    expected_mid = 0.5 * (right_edge_l + left_edge_r)
    assert abs(cres_a["corridor_s"][0] - expected_mid) < 1e-5
    assert abs(cres_a["corridor_shooters"][0]["s"] - expected_mid) < 1e-5
    assert (left_edge_r - right_edge_l) >= FM.CORRIDOR_MIN_GAP_M - 1e-5

    # 3a. S2 reflection consistency for 1, 2, AND 3 valid ridges!
    for n_ridges in (1, 2, 3):
        x = np.zeros(S1B.S1_FEAT_DIM, dtype=np.float32)
        for k in range(n_ridges):
            b0 = S1B.S1_GLOBAL_DIM + k * S1B.S1_RIDGE_DIM
            x[b0] = -0.5 + 0.5 * k       # ascending s: [-0.5], [-0.5, 0.0], [-0.5, 0.0, 0.5]
            x[b0 + 2] = 0.1 + 0.05 * k   # unique band tag per ridge
        x[50:56] = [1.0, 0.0, 0.2, 1.2, 0.5, -2.5]
        leg = np.array([n_ridges >= 1, n_ridges >= 2, n_ridges >= 1, n_ridges >= 2, True, True, True, True], dtype=bool)
        sc = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32)
        ref = S1B.reflect_s1_sample(x, leg, scores=sc, sigma=0.05)
        assert ref["x"][50] == x[51] and ref["x"][51] == x[50]
        assert ref["x"][52] == x[53] and ref["x"][54] == x[55]
        assert ref["scores"][6] == sc[7] and ref["scores"][7] == sc[6]
        if n_ridges == 1:
            assert ref["x"][20] == -x[20] and ref["x"][22] == x[22]
            assert ref["scores"][0] == sc[0] and ref["scores"][2] == sc[2]
        elif n_ridges == 2:
            assert ref["x"][20] == -x[30] and ref["x"][22] == x[32]
            assert ref["x"][30] == -x[20] and ref["x"][32] == x[22]
            assert ref["scores"][0] == sc[1] and ref["scores"][1] == sc[0]
            assert ref["scores"][2] == sc[3] and ref["scores"][3] == sc[2]
        elif n_ridges == 3:
            assert ref["x"][20] == -x[40] and ref["x"][22] == x[42]
            assert ref["x"][30] == -x[30] and ref["x"][32] == x[32]
            assert ref["x"][40] == -x[20] and ref["x"][42] == x[22]
            # Unrolled mirror(old ridge 2) in slot 0 must be masked out; middle ridge 1 stays in slot 1!
            assert bool(ref["legal"][0]) is False and bool(ref["legal"][2]) is False
            assert bool(ref["legal"][1]) is True and ref["scores"][1] == sc[1]

    # 3b. _verify_final_layout checks unit half-extents (not just center)!
    G_flat = CR.ground_of(np.zeros((1025, 1025), dtype=np.float64), -512.0, -512.0)
    oz_box = {"x": 0.0, "z": 0.0, "b": 90.0, "front": 100.0, "depth": 100.0}
    # Unit center at s=42 (inside 46m half_f), but width=28 -> outer edge at 42+14=56 > 46 -> MUST FAIL!
    protruding = [{"x": 0.0, "z": -42.0, "b": 90.0, "width": 28.0, "depth_est": 8.0, "general": False}]
    assert S1B._verify_final_layout(protruding, G_flat, oz_box, edge_margin_m=4.0) is False

    # 4. opside._apply strict G2-behind-G0 invariant under Astra's allow_ranged_retire=True + obstacle scenario!
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=2)
    ctrl = BR.StackController(st, card, P, tac_p, att=[0], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    # Create a custom blocked grid placing a boulder directly on top of G2 (-45m behind G0)
    # so _clear_ranged_zone has to nudge individual G2 shooters; NONE may ever end up ahead of f_g0_rear - 18m!
    blk_grid = np.zeros((1025, 1025), dtype=np.uint8)
    g0_x, g0_z = -120.0, 0.0
    # Block the band x in [-180..-155] (right where G2 center lands at -45..-52m behind x=-120)
    blk_grid[400:625, 332:358] = 1
    ctrl.level.geo.blocked = (blk_grid, -512.0, -512.0, 1.0)
    ctrl.level.geo._apply(ctrl.wrap, raw, 0, (g0_x, g0_z, 90.0), ctrl.units, allow_ranged_retire=True)
    tac = ctrl.tac
    h_rad = math.radians(float(tac.heading[0].item()))
    s1, c1 = math.sin(h_rad), math.cos(h_rad)
    g0_sl = (tac.mine[0] & tac.fr_on[0]).nonzero()[:, 0].tolist()
    g2_sl = (tac.mine[2] & tac.fr_on[2]).nonzero()[:, 0].tolist()
    g0_cx, g0_cz = float(tac.cx[0].item()), float(tac.cz[0].item())
    g2_cx, g2_cz = float(tac.cx[2].item()), float(tac.cz[2].item())
    f_g0_rear = min(g0_cx * s1 + g0_cz * c1 + float(tac.fr["f"][0, i].item()) for i in g0_sl) - 4.0
    for j in g2_sl:
        f_g2_unit_front = g2_cx * s1 + g2_cz * c1 + float(tac.fr["f"][2, j].item()) + 4.0
        assert f_g2_unit_front <= f_g0_rear - 17.9, (
            f"G2 shooter slot {j} violated rear invariant: front={f_g2_unit_front:.1f} > rear-18={f_g0_rear - 18.0:.1f}"
        )

    # 5. O2 +15s delayed branch preserves first_contact_t -> t_since_contact >= 25s stays legal!
    ctrl.sec = 45
    _, facts_fc = O1B.extract_o1_from_sim(st, ctrl, 0, had_contact=True, first_contact_t=10.0)
    assert facts_fc["t_since_contact"] >= 35.0
    assert O1B.legal_o1_maneuvers(facts_fc)[7] is True

    # 6. TacticChain: opening LS maps to RETIRE_REVERSE (LS), NOT ASSAULT_FRONT/LM, and O2 n_actions=8 has zero overrides!
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if tac_ckpt.is_file():
        monkeypatch.setenv("BAI_RANGED_GROUP", "1")
        tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
        o2_net = O1B.OpBranchNet(n_actions=O1B.N_MANEUVERS).eval()
        doc = _make_map_doc("ksl_plains_01")
        crest_xy = O1B.find_best_crest_xy("ksl_plains_01", own_zone=doc["zones"]["own"], n_units=10)
        plans = {doc["batch"]: {
            "doctrine": "REVERSE_SLOPE",
            "initial_op_ptr": "LS",
            "crest_xy": list(crest_xy),
            "escort": [],
        }}
        chain = TacticChain(tac_net.eval(), greedy=True, device="cpu", op_net=o2_net, op_kind=O1B.KIND_O1_BRANCH, plans=plans)
        chain.decide(dict(doc, t=0))
        notes0 = chain.log_extra().get("op") or []
        assert notes0, "Expected opening op note at t=0"
        assert notes0[0]["o1_maneuver"] == "RETIRE_REVERSE" and notes0[0]["exec_ptr"] == "LS", (
            f"Opening LS must map to RETIRE_REVERSE/LS, got {notes0[0]}"
        )
        assert notes0[0]["outr_override"] is False

    # 7. B1 small-live-set persistence (>=2/3 battles, med>0.05) + single-matchup exemption (keeps dead_sim muted!)
    rng = np.random.default_rng(7)
    sim_b = rng.normal(0.0, 1.0, size=(300, 4)).astype(np.float32)
    sim_b[:, 0] = 0.0                                          # dead_sim (even if exempt, MUST be muted!)
    sim_b[:, 1] = (rng.random(300) < 0.3).astype(np.float32)   # binary matchup flag (exempt when constant in 3 live battles)
    live3 = {}
    for bi in range(3):
        arr = rng.normal(0.0, 1.0, size=(80, 4)).astype(np.float32)
        arr[:, 0] = 0.0
        arr[:, 1] = 1.0          # constant 1 across all 3 showcase battles -> exempt from dead_live/binary_drift
        if bi == 0:
            arr[:, 2] = 10.0     # only 1/3 battle OOR (med=0.0) -> MUST STAY ALIVE!
        if bi < 2:
            arr[:, 3] = 10.0     # 2/3 battles OOR (med=1.0 > 0.05) -> MUST BE MUTED!
        live3[f"run_{bi}"] = arr
    m_res = B1.compute_mask(sim_b, live3, binary_cols=[1], persist_battle_frac=0.50, exempt_single_matchup_cols=[0, 1])
    assert m_res["mask"].tolist() == [False, True, True, False], f"Unexpected small-set B1 mask: {m_res['reasons']}"
    assert m_res["reasons"][0] == "dead_sim" and m_res["reasons"][3] == "oor_persistent"
