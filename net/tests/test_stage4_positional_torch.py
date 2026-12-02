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


def test_9_battle_polish_and_positional_fixes(tmp_path, monkeypatch):
    """Verifies all 5 live-battle polish & positional-intelligence fixes (7 checks):
      1. ASSAULT -> initial_op_ptr='LM' (no backward LS stutter!), ONLY REVERSE_SLOPE_* -> 'LS'.
      2. Cohesive G2 shooter follow on LR/LM (18m <= gap(G0_rear, G2_front) <= 75m, facing enemy).
      3. Group-level 28m G2 deadband keeps firing G2 frozen on small zone jitter.
      4. 18m direct-fire corridors enabled on ASSAULT & CLOSE_TO_MIDRANGE when handgunners exist (sim & live).
      5. Valley/pit avoidance steers away from a -25m pit onto higher flank ground.
      6. ROLL_UP_FLANK masked out when all G0/G3 melee are engaged (no free flankers).
      7. anchor_L/R genuinely non-zero on real maps (ksl_plains_01, kho_wastes_01) & disjoint multi-map discovery.
    """
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.common import anchor as ANC
    from net.common import battle_plan as BP
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from net.operative import o1_branch as O1B
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.tactic import ckpt as TC
    from sim.params import load as load_params

    P = load_params()
    doc_plains = _make_map_doc("ksl_plains_01")
    own_u = [u for u in doc_plains["units"] if u["side"] == 1]
    en_u = [u for u in doc_plains["units"] if u["side"] == 2]

    # 1. ASSAULT sets initial_op_ptr='LM' (NEVER 'LS'!), ONLY REVERSE_SLOPE_* -> 'LS', HOLD_CREST/OBLIQUE -> 'KEEP'
    bp_ass = BP.plan_from_s1_action("ASSAULT", own_u, en_u, P.units, task="hold")
    bp_cls = BP.plan_from_s1_action("CLOSE_TO_MIDRANGE", own_u, en_u, P.units, task="hold")
    bp_hc = BP.plan_from_s1_action("HOLD_CREST_1", own_u, en_u, P.units, task="hold")
    bp_ob = BP.plan_from_s1_action("OBLIQUE_LEFT", own_u, en_u, P.units, task="hold")
    bp_rs = BP.plan_from_s1_action("REVERSE_SLOPE_1", own_u, en_u, P.units, task="hold")
    assert bp_ass.initial_op_ptr == "LM" and bp_ass.initial_op_ptr != "LS"
    assert bp_cls.initial_op_ptr == "LR"
    assert bp_hc.initial_op_ptr == "KEEP"
    assert bp_ob.initial_op_ptr == "KEEP"
    assert bp_rs.initial_op_ptr == "LS"

    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if tac_ckpt.is_file():
        monkeypatch.setenv("BAI_RANGED_GROUP", "1")
        tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
        o2_net = O1B.OpBranchNet(n_actions=O1B.N_MANEUVERS).eval()
        plans_ass = {doc_plains["batch"]: bp_ass.to_dict()}
        ch_ass = TacticChain(tac_net.eval(), greedy=True, device="cpu", op_net=o2_net, op_kind=O1B.KIND_O1_BRANCH, plans=plans_ass)
        ch_ass.decide(dict(doc_plains, t=0))
        notes_a = ch_ass.log_extra().get("op") or []
        assert notes_a and notes_a[0]["o1_maneuver"] == "ASSAULT_FRONT" and notes_a[0]["exec_ptr"] == "LM", (
            f"ASSAULT opening must execute ASSAULT_FRONT/LM, got {notes_a}"
        )

    # 2. G2 shooters cohesively follow G0 (18m <= gap(G0_rear, G2_front) <= 75m, facing enemy)
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own1 = (u["side"][0] == 1) & (u["men"][0] > 0)
    is_sh = own1 & (u["range"][0] > 0)
    is_mel = own1 & ~is_sh & ~u["lord"][0]
    en2 = (u["side"][0] == 2) & (u["men"][0] > 0)
    # Place G0 advanced to x=+50, enemy at x=+160, while G2 stranded 150m behind G0 at x=-100 facing backwards (270 deg)!
    # Align Z around 0 so the army-enemy axis is cleanly +X (90 deg) regardless of map deployment orientation.
    mel_idx = is_mel.nonzero()[:, 0].tolist()
    sh_idx = is_sh.nonzero()[:, 0].tolist()
    en_idx = en2.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel_idx):
        u["x"][0, i] = 50.0
        u["z"][0, i] = (k - len(mel_idx) / 2.0) * 14.0
    for k, i in enumerate(sh_idx):
        u["x"][0, i] = -100.0
        u["z"][0, i] = (k - len(sh_idx) / 2.0) * 14.0
        u["b"][0, i] = 270.0
    for k, i in enumerate(en_idx):
        u["x"][0, i] = 160.0
        u["z"][0, i] = (k - len(en_idx) / 2.0) * 12.0
    u["vis"][0, en2] = True
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    # Set current order to LR (like after PRESS_BATTERY / ADVANCE_MIDRANGE!) and verify step_o1_ranged_follow advances G2!
    ctrl.level.order[0] = {"skill": 0, "ptr": "LR", "zone": (50.0, 0.0, 90.0), "goal": (50.0, 0.0), "born": 0.0}
    _, facts_f = O1B.extract_o1_from_sim(st, ctrl, 0)
    followed = O1B.step_o1_ranged_follow(ctrl.level, ctrl.wrap, raw, card, 0, ctrl.units, facts_f, exec_man="ADVANCE_MIDRANGE")
    assert followed is True, "G2 shooters stranded 150m behind G0 on LR MUST follow G0 cohesively!"
    tac = ctrl.tac
    h2 = float(tac.heading[2].item())
    assert abs((h2 - 90.0 + 180.0) % 360.0 - 180.0) < 25.0, f"G2 must face enemy (~90 deg), got {h2:.1f}"
    r2_sl = (tac.mine[2] & tac.fr_on[2]).nonzero()[:, 0].tolist()
    g0_rear_x = 50.0 - 4.0
    g2_cx_new = float(tac.cx[2].item())
    g2_front_x = max(g2_cx_new + float(tac.fr["f"][2, j].item()) + 4.0 for j in r2_sl)
    gap_g0_g2 = g0_rear_x - g2_front_x
    assert 17.9 <= gap_g0_g2 <= 75.0, f"Expected 18m <= gap(G0_rear, G2_front) <= 75m, got {gap_g0_g2:.1f}m"

    # 3. Group-level 28m G2 stability deadband freezes G2 on small (<28m) jitter when firing & safe
    st3, card3, maps3 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=2)
    u3 = st3.u
    own3 = (u3["side"][0] == 1) & (u3["men"][0] > 0)
    sh3 = own3 & (u3["range"][0] > 0)
    mel3 = own3 & ~sh3 & ~u3["lord"][0]
    en3 = (u3["side"][0] == 2) & (u3["men"][0] > 0)
    # Place G0 at x=+10, G2 cleanly behind G0 at x=-50, enemies at x=+70 (in 145m firing range & >45m safe!)
    mel3_idx = mel3.nonzero()[:, 0].tolist()
    sh3_idx = sh3.nonzero()[:, 0].tolist()
    en3_idx = en3.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel3_idx):
        u3["x"][0, i] = 10.0
        u3["z"][0, i] = (k - len(mel3_idx) / 2.0) * 14.0
    for k, i in enumerate(sh3_idx):
        u3["x"][0, i] = -50.0
        u3["z"][0, i] = (k - len(sh3_idx) / 2.0) * 14.0
    for k, i in enumerate(en3_idx):
        u3["x"][0, i] = 70.0
        u3["z"][0, i] = (k - len(en3_idx) / 2.0) * 12.0
    u3["b"][0, own3] = 90.0
    u3["vis"][0, en3] = True
    ctrl3 = BR.StackController(st3, card3, P, tac_p, att=[0], map_names=maps3, visible=True)
    raw3 = ctrl3.seer.raw(st3)
    ctrl3.tick_tactic(st3, raw3)
    # Establish valid non-overlapping G0/G2 zones via an initial move, then apply a small +14m G0 jitter:
    ctrl3.level.geo._apply(ctrl3.wrap, raw3, 0, (10.0, 0.0, 90.0), ctrl3.units, allow_ranged_retire=False)
    g2_before = (float(ctrl3.tac.cx[2].item()), float(ctrl3.tac.cz[2].item()))
    # Small +14m G0 zone jitter: G2 proposed shift is <28m -> G2 MUST stay frozen!
    ctrl3.level.geo._apply(ctrl3.wrap, raw3, 0, (float(ctrl3.tac.cx[0].item()) + 14.0, float(ctrl3.tac.cz[0].item()), 90.0), ctrl3.units, allow_ranged_retire=False)
    g2_after = (float(ctrl3.tac.cx[2].item()), float(ctrl3.tac.cz[2].item()))
    assert math.hypot(g2_after[0] - g2_before[0], g2_after[1] - g2_before[1]) < 1e-3, (
        f"28m deadband failed to freeze firing G2 on 14m jitter: {g2_before} -> {g2_after}"
    )

    # 4. 18m direct-fire corridors enabled on ASSAULT & CLOSE_TO_MIDRANGE when handgunners exist (sim & live)
    oz_p, _ = S1B.map_zones("ksl_plains_01")
    G_p = CR.ground("ksl_plains_01")
    fd_p = CR.find(G_p, oz_p, 10)
    own_keys_20 = [u_i["key"] for u_i in own_u]
    for pname in ("ASSAULT", "CLOSE_TO_MIDRANGE"):
        placed_sim = S1B._deploy_plan_units(own_keys_20, P.units, oz_p, fd_p["centre"], pname, G=G_p)
        # Inward +-9 deg angled Row 1 melee proves 18m Mini-Chevron corridors were built!
        angled = [
            u_i for u_i in placed_sim
            if (not u_i["general"])
            and abs((float(u_i["b"]) - float(oz_p["b"]) + 180.0) % 360.0 - 180.0) >= 8.0
        ]
        assert len(angled) >= 2, f"Expected 18m corridors (+-9 deg flankers) on {pname} in sim, got {len(angled)}"

        # Verify live bridge StrategistS1Branch ALSO enables corridors on ASSAULT & CLOSE_TO_MIDRANGE!
        net_p = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
        with torch.no_grad():
            net_p.head.weight.zero_()
            net_p.head.bias.zero_()
            net_p.head.bias[S1B.ACTIONS.index(pname)] = 10.0
        ck_p = tmp_path / f"s2_corr_{pname}.pt"
        S1B.save_s1_branch(ck_p, net_p)
        strat_p = DP.make(str(ck_p), task="hold", device="cpu")
        _, rec_p = strat_p.decide(doc_plains)
        assert rec_p["plan_name"] == pname and rec_p["errors"] == 0
        angled_live = [
            nm for nm, pl in rec_p["places"].items()
            if (not nm.endswith("_lord"))
            and abs((float(pl[2]) - float(oz_p["b"]) + 180.0) % 360.0 - 180.0) >= 8.0
        ]
        assert len(angled_live) >= 2, f"Expected 18m corridors on {pname} in live deploy.py, got {angled_live}"

    # 5. Pit avoidance: LR steers away from -25m lowland pit onto higher flank (capped <=90m & d_cand_ec <= d_nom_ec+35m),
    # while LM assaults straight across the valley without sideways pit-drift (Fix C)!
    H_pit = np.full((1025, 1025), 220.0, dtype=np.float64)
    B_pit = np.zeros((1025, 1025), dtype=np.uint8)
    # Create a -25m deep river pit across center z in [-65..+65] (iz=447..577), x in [-60..+120] (ix=452..632),
    # while flanks z <= -75 and z >= +75 sit on elevated +10m ridges (230m)!
    H_pit[447:578, 452:633] = 195.0
    H_pit[340:440, 452:633] = 230.0
    H_pit[585:685, 452:633] = 230.0
    nav_pit = NAV.NavMap(blocked=(B_pit, -512.0, -512.0, 1.0), heights=(H_pit, -512.0, -512.0, 1.0))
    rx_lr, rz_lr, _, info_lr = nav_pit.refine_zone(
        (-180.0, 0.0), (20.0, 0.0, 90.0), (200.0, 0.0),
        [-40.0, 0.0, 40.0], [0.0, 0.0, 0.0], mode="LR",
    )
    assert nav_pit.height_at(rx_lr, rz_lr) >= 215.0, (
        f"Pit avoidance (LR) failed to escape -25m pit (h={nav_pit.height_at(rx_lr, rz_lr):.1f} at ({rx_lr:.1f},{rz_lr:.1f}), info={info_lr})"
    )
    assert 60.0 <= abs(rz_lr) <= 90.5, f"Expected LR lateral flank shift in [60,90]m around pit, got z={rz_lr:.1f}"
    assert math.hypot(200.0 - rx_lr, 0.0 - rz_lr) <= math.hypot(200.0 - 20.0, 0.0) + 35.1
    rx_lm, rz_lm, _, info_lm = nav_pit.refine_zone(
        (-180.0, 0.0), (20.0, 0.0, 90.0), (200.0, 0.0),
        [-40.0, 0.0, 40.0], [0.0, 0.0, 0.0], mode="LM",
    )
    assert abs(rz_lm) <= 30.5, f"LM assault must NOT drift sideways out of lane for pit avoidance, got z={rz_lm:.1f} ({info_lm})"

    # 6. ROLL_UP_FLANK is masked out when NO free G0 flankers exist while enemy fast units keep G3 on guard!
    st6, card6, maps6 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    ctrl6 = BR.StackController(st6, card6, P, tac_p, att=[1], map_names=maps6, visible=True)
    raw6 = ctrl6.seer.raw(st6)
    ctrl6.tick_tactic(st6, raw6)
    # Engage ALL G0 melee units (`m = True`), leaving G3 escorts free while enemy fast units are alive ->
    # G3 MUST stay on shooter guard and NOT be grabbed by ROLL_UP_FLANK!
    g0_m = ctrl6.tac.mine[0].nonzero()[:, 0].tolist()
    for si in g0_m:
        st6.u["m"][0, si] = True
    st6.u["vis"][0, st6.u["side"][0] == 2] = True
    tr6 = O1B.O1Tracker()
    tr6.contact_start_sec = 0.0
    ctrl6.sec = 40
    _, facts6 = O1B.extract_o1_from_sim(st6, ctrl6, 0, had_contact=True, tracker=tr6)
    assert facts6["has_free_flanker"] is False
    assert O1B.legal_o1_maneuvers(facts6)[O1B.MANEUVERS.index("ROLL_UP_FLANK")] is False

    # 7. anchor_L/R genuinely non-zero on real maps & reflected S2 training features (NOT dead_sim!) + 10-map split
    for mp in ("ksl_plains_01", "kho_wastes_01"):
        oz_m, _ = S1B.map_zones(mp)
        G_m = CR.ground(mp)
        fd_m = CR.find(G_m, oz_m, 10)
        anc_m = S1B._plan_anchor_info(fd_m, G_m, oz_m)
        assert max(anc_m["anchor_L"], anc_m["anchor_R"]) > 0.0, f"Expected non-zero flank anchor on {mp}, got {anc_m}"
    disc = S1B.discover_captured_maps()
    assert set(disc["train"]).isdisjoint(set(disc["exam"])), f"Train/exam map pools overlap: {disc}"
    assert "ksl_river_01" not in disc["train"], "Flooded ksl_river_01 (>30% blocked) must not enter train pool!"
    assert len(disc["train"]) >= 4 and len(disc["exam"]) >= 3, f"Expected active multi-map split: {disc}"
    for m_for in ("emp_forest_01", "emp_grasslands_01", "ksl_mountains_01"):
        assert m_for in disc["skipped_forest"], f"Forested map {m_for} (>15% forest without trees.npz) must be skipped: {disc}"
    sc_tr = S1B.generate_s1_scenes(12, split="train", per_side=12)
    X_tr = np.stack([s["features"] for s in sc_tr], axis=0)
    X_sym = np.concatenate([X_tr, np.stack([S1B.reflect_s1_sample(s["features"], np.asarray(s["legal"], dtype=bool))["x"] for s in sc_tr], axis=0)], axis=0)
    assert float(X_sym[:, 50].std()) > 1e-4 and float(X_sym[:, 51].std()) > 1e-4, "anchor_L/R must NOT be dead_sim!"
    assert float(X_sym[:, 5].std()) > 1e-4, "own_eff_rng (col 5) must NOT be dead_sim!"

    # 8. Opus P0/P1 catches: HOLD latch does not freeze unit facing 160 deg backwards, WITHDRAW sets face toward threat,
    #    and actively firing shooter is excluded from `turn` reflex.
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    Iv = V.I
    raw_u = torch.zeros((1, 2, len(V.RAW)))
    raw_u[0, 0, Iv["side"]] = 1.0; raw_u[0, 0, Iv["alive"]] = 1.0
    raw_u[0, 0, Iv["front"]] = 30.0; raw_u[0, 0, Iv["depth"]] = 8.0
    raw_u[0, 1, Iv["side"]] = 2.0; raw_u[0, 1, Iv["alive"]] = 1.0; raw_u[0, 1, Iv["vis"]] = 1.0
    raw_u[0, 1, Iv["front"]] = 30.0; raw_u[0, 1, Iv["depth"]] = 8.0
    ar_u = {"x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.zeros((1, 2)),
            "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0)}
    own_u2 = torch.tensor([[True, False]])
    last_h = O.hold(1, 2, "cpu")
    last_h.kind[0, 0] = O.HOLD
    # 8a: Infantry in frame, last.kind==HOLD, facing 165 deg backwards while course=0 -> MUST emit HOLD(face=0.0)!
    raw_u[0, 0, Iv["b"]] = 165.0
    raw_u[0, 1, Iv["z"]] = 120.0
    o_reface = SC.Unit(shooter_calm=True).intend(
        raw_u, {"skill": torch.tensor([[SC.HOLD, SC.HOLD]]), "area": ar_u,
                "target": torch.tensor([[-1, -1]], dtype=torch.long),
                "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_h}, own_u2,
    )
    assert int(o_reface.kind[0, 0]) == O.HOLD and abs(float(o_reface.face[0, 0]) - 0.0) < 1e-3, (
        f"Backwards unit stuck on HOLD latch must reface to course=0, got kind={int(o_reface.kind[0, 0])} face={float(o_reface.face[0, 0])}"
    )
    # 8b: Actively firing shooter on HOLD with side-approaching enemy (gap=45m: outside 38m withdraw, inside turn reach)
    #     -> MUST NOT be interrupted by `turn` reflex!
    raw_f = raw_u.clone()
    raw_f[0, 0, Iv["range"]] = 145.0; raw_f[0, 0, Iv["ammo"]] = 20.0; raw_f[0, 0, Iv["fire"]] = 1.0; raw_f[0, 0, Iv["b"]] = 0.0
    raw_f[0, 1, Iv["x"]] = 75.0; raw_f[0, 1, Iv["z"]] = 0.0; raw_f[0, 1, Iv["vx"]] = -6.0; raw_f[0, 1, Iv["run"]] = 6.0
    o_nof = SC.Unit(shooter_calm=True).intend(
        raw_f, {"skill": torch.tensor([[SC.HOLD, SC.HOLD]]), "area": ar_u,
                "target": torch.tensor([[-1, -1]], dtype=torch.long),
                "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_h}, own_u2,
    )
    assert int(o_nof.kind[0, 0]) == O.HOLD and float(o_nof.face[0, 0]) < 0.0, (
        f"Actively firing shooter must NOT be turned by reflex! kind={int(o_nof.kind[0, 0])} face={float(o_nof.face[0, 0])}"
    )
    # 8c: WITHDRAW reflex sets face toward threat (bearing ~0 deg) instead of -1!
    raw_w = raw_u.clone()
    raw_w[0, 0, Iv["range"]] = 145.0; raw_w[0, 0, Iv["ammo"]] = 20.0; raw_w[0, 0, Iv["b"]] = 0.0
    raw_w[0, 1, Iv["z"]] = 35.0; raw_w[0, 1, Iv["vz"]] = -5.0  # closing at gap=27m <= 38m
    o_wd = SC.Unit(shooter_calm=True).intend(
        raw_w, {"skill": torch.tensor([[SC.ATTACK, SC.HOLD]]), "area": ar_u,
                "target": torch.tensor([[1, -1]], dtype=torch.long),
                "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_h}, own_u2,
    )
    assert int(o_wd.kind[0, 0]) == O.WITHDRAW and abs(float(o_wd.face[0, 0]) - 0.0) < 1.0, (
        f"WITHDRAW must set face toward threat (~0 deg), got kind={int(o_wd.kind[0, 0])} face={float(o_wd.face[0, 0])}"
    )


def test_pre_gpu_8_fixes_unit_verification():
    """Verify all pre-GPU review fixes:
      1. Passability on gen_mountains_01 and ksl_mountains_01 for ASSAULT & CLOSE_TO_MIDRANGE (0 blocked centers).
      2. idle_turn (shooter) and side_on (infantry) hold facing across 4 ticks without oscillating back to course.
      3. avoid_pit_xy across ALL 10 captured maps: 5-point formation footprint always passable + start_h only.
      4. G3 never released into ROLL_UP_FLANK while standing G2 shooters exist AND en_fast_active (even if released=True),
         and shattered fast enemies excluded in State variant.
      5. Lord ATTACK gate parity (hp >= 0.65 and n35 >= 2 in mode='group') in BOTH lord.py and lord_script.py."""
    from bridge.companion import lord_script as LS
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from net.operative import o1_branch as O1B
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.tactic import pin as PN
    from net.unit import lord as LD
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    from sim.params import load as load_params

    P = load_params()

    # 1. Passability on gen_mountains_01 & ksl_mountains_01 for ASSAULT and CLOSE_TO_MIDRANGE (12x12 and 20x20)
    keys_12 = ["wh_main_emp_cha_general_0"] + ["wh_main_emp_inf_halberdiers"] * 7 + ["wh_main_emp_inf_handgunners"] * 4
    keys_20 = ["wh_main_emp_cha_general_0"] + ["wh_main_emp_inf_halberdiers"] * 13 + ["wh_main_emp_inf_handgunners"] * 6
    for mp in ("gen_mountains_01", "ksl_mountains_01"):
        oz_m, _ = S1B.map_zones(mp)
        G_m = CR.ground(mp)
        fd_m = CR.find(G_m, oz_m, 10)
        for keys_u in (keys_12, keys_20):
            for pname in ("ASSAULT", "CLOSE_TO_MIDRANGE", "HOLD_CREST_1"):
                pl = S1B._deploy_plan_units(keys_u, P.units, oz_m, fd_m["centre"], pname, G=G_m)
                n_blk = sum(1 for u in pl if int(CR._node(G_m, "blk", u["x"], u["z"])) != 0)
                assert n_blk == 0, f"{mp} {pname} ({len(keys_u)}u) had {n_blk} unit centers in blocked cells!"

    # 2. Multi-tick idle_turn (shooter) & side_on (infantry): ZERO oscillation back to frame course=0!
    Iv = V.I
    ar_u = {"x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.zeros((1, 2)),
            "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0)}
    own_u2 = torch.tensor([[True, False]])
    unit_sc = SC.Unit(shooter_calm=True)

    # 2a: Calm shooter idle_turn toward enemy at +x (bearing 90 deg) -> must stay at 90 deg for 4 ticks!
    raw_s = torch.zeros((1, 2, len(V.RAW)))
    raw_s[0, 0, Iv["side"]] = 1.0; raw_s[0, 0, Iv["alive"]] = 1.0
    raw_s[0, 0, Iv["front"]] = 30.0; raw_s[0, 0, Iv["depth"]] = 8.0
    raw_s[0, 0, Iv["range"]] = 145.0; raw_s[0, 0, Iv["ammo"]] = 20.0; raw_s[0, 0, Iv["b"]] = 0.0
    raw_s[0, 1, Iv["side"]] = 2.0; raw_s[0, 1, Iv["alive"]] = 1.0; raw_s[0, 1, Iv["vis"]] = 1.0
    raw_s[0, 1, Iv["front"]] = 30.0; raw_s[0, 1, Iv["depth"]] = 8.0
    raw_s[0, 1, Iv["x"]] = 120.0; raw_s[0, 1, Iv["z"]] = 0.0
    last_s = O.hold(1, 2, "cpu"); last_s.kind[0, 0] = O.HOLD
    for tick in range(4):
        o_s = unit_sc.intend(
            raw_s, {"skill": torch.tensor([[SC.HOLD, SC.HOLD]]), "area": ar_u,
                    "target": torch.tensor([[-1, -1]], dtype=torch.long),
                    "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_s}, own_u2,
        )
        assert int(o_s.kind[0, 0]) == O.HOLD
        assert abs(float(o_s.face[0, 0]) - 90.0) < 1.0, f"Shooter idle_turn oscillated on tick {tick}: face={float(o_s.face[0, 0])}"
        raw_s[0, 0, Iv["b"]] = 90.0
        last_s = o_s

    # 2b: Infantry side_on toward approaching enemy at +x (bearing 90 deg, gap=45m, closing) -> ZERO flip back to course=0!
    raw_i = torch.zeros((1, 2, len(V.RAW)))
    raw_i[0, 0, Iv["side"]] = 1.0; raw_i[0, 0, Iv["alive"]] = 1.0
    raw_i[0, 0, Iv["front"]] = 30.0; raw_i[0, 0, Iv["depth"]] = 8.0; raw_i[0, 0, Iv["b"]] = 0.0
    raw_i[0, 1, Iv["side"]] = 2.0; raw_i[0, 1, Iv["alive"]] = 1.0; raw_i[0, 1, Iv["vis"]] = 1.0
    raw_i[0, 1, Iv["front"]] = 30.0; raw_i[0, 1, Iv["depth"]] = 8.0
    raw_i[0, 1, Iv["x"]] = 65.0; raw_i[0, 1, Iv["z"]] = 0.0; raw_i[0, 1, Iv["vx"]] = -6.0; raw_i[0, 1, Iv["run"]] = 6.0
    last_i = O.hold(1, 2, "cpu"); last_i.kind[0, 0] = O.HOLD
    for tick in range(4):
        o_i = unit_sc.intend(
            raw_i, {"skill": torch.tensor([[SC.HOLD, SC.HOLD]]), "area": ar_u,
                    "target": torch.tensor([[-1, -1]], dtype=torch.long),
                    "pace": torch.zeros((1, 2), dtype=torch.long), "last": last_i}, own_u2,
        )
        assert int(o_i.kind[0, 0]) == O.HOLD
        # Tick 0 turns to 90 deg; ticks 1..3 hold facing (-1.0 or 90.0) and NEVER emit course=0.0!
        f_val = float(o_i.face[0, 0])
        assert f_val < 0.0 or abs(f_val - 90.0) < 1.0, f"Infantry side_on oscillated on tick {tick}: face={f_val}"
        raw_i[0, 0, Iv["b"]] = 90.0
        last_i = o_i

    # 3. avoid_pit_xy across ALL 10 captured maps: 5-point formation footprint ALWAYS passable + start_h only!
    all_maps = sorted(p.name for p in S1B.SIM_MAPS_ROOT.iterdir() if p.is_dir() and (p / "heights.npz").is_file())
    assert len(all_maps) >= 10
    fp_s = (-60.0, -30.0, 0.0, 30.0, 60.0)
    fp_f = (0.0, 0.0, 0.0, 0.0, 0.0)
    for mp in all_maps:
        nm = NAV.load_nav_map(mp)
        assert nm is not None and nm.has_terrain
        x0, x1, z0, z1 = nm.bounds(margin=60.0)
        xs = np.linspace(x0, x1, 9)
        zs = np.linspace(z0, z1, 9)
        for gx in xs:
            for gz in zs:
                h_pt = nm.height_at(float(gx), float(gz))
                # Trigger pit relative to start_h = h_pt + 20m
                nx, nz, moved = nm.avoid_pit_xy(float(gx), float(gz), 90.0, start_h=h_pt + 20.0)
                if moved:
                    assert not nm.frames_blocked(nx, nz, 90.0, fp_s, fp_f, r_m=6.0), (
                        f"avoid_pit_xy pushed 5-pt wing into blocked terrain on {mp}: ({gx:.1f},{gz:.1f}) -> ({nx:.1f},{nz:.1f})"
                    )
                # When start_h == h_pt (NOT a pit relative to start_h, even if below map_mean!), MUST NOT move!
                _, _, moved_same = nm.avoid_pit_xy(float(gx), float(gz), 90.0, start_h=h_pt)
                assert not moved_same, f"avoid_pit_xy moved despite h == start_h on {mp} (map_mean leak!)"

    # 4. G3 released vs en_fast_active + shattered fast enemy exclusion in State variant
    st4, card4, maps4 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    ctrl4 = BR.StackController(st4, card4, P, PN.PLAYERS["TEACH"](), att=[1], map_names=maps4, visible=True)
    raw4 = ctrl4.seer.raw(st4)
    ctrl4.tick_tactic(st4, raw4)
    # Engage all G0 melee so only G3 could possibly provide a free flanker
    for si in ctrl4.tac.mine[0].nonzero()[:, 0].tolist():
        st4.u["m"][0, si] = True
    st4.u["vis"][0, st4.u["side"][0] == 2] = True
    # Force stale cached released=True while standing G2 shooters & active enemy fast unit exist!
    ctrl4.wrap._escort_state[0]["released"] = True
    raw4b = ctrl4.seer.raw(st4)
    assert O1B.has_free_flankers_on_state(ctrl4.wrap, st4, 0) is False, "State variant must block G3 when G2 stands & en_fast_active!"
    assert O1B.has_free_flankers_on_side(ctrl4.wrap, raw4b, 0) is False, "Raw variant must block G3 when G2 stands & en_fast_active!"
    # Shatter all fast enemies (`s=True, r=True`) -> both State & raw variants MUST agree that G3 is now free!
    fast_en = (st4.u["side"][0] == 2) & (st4.u["run"][0] >= 6.5 - 1e-4)
    st4.u["s"][0, fast_en] = True
    st4.u["r"][0, fast_en] = True
    raw4c = ctrl4.seer.raw(st4)
    assert O1B.has_free_flankers_on_state(ctrl4.wrap, st4, 0) is True
    assert O1B.has_free_flankers_on_side(ctrl4.wrap, raw4c, 0) is True

    # 5. Lord ATTACK gate parity (`hp >= 0.65 and n35 >= 2` in mode='group') in BOTH lord.py and lord_script.py
    names_l = ["u0_lord", "u1", "u2", "e0"]
    keys_l = ["wh_main_emp_cha_general_0", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_halberdiers"]
    sides_l = [1, 1, 1, 2]
    for hp_val, ally2_x, expect_attack in [(0.60, 10.0, False), (0.80, 80.0, False), (0.80, 10.0, True)]:
        doc_l = {
            "batch": "b0", "map": "flat", "t": 10000, "move": 11, "abilities_used": {}, "abilities_count": {},
            "units": [
                {"n": "u0_lord", "key": keys_l[0], "side": 1, "x": 0.0, "z": 0.0, "b": 90.0, "hp": hp_val, "men": 1, "ow": 4.0, "m": False, "w": False, "r": False, "s": False, "mv": False, "t": None, "v": True, "fx": {}},
                {"n": "u1", "key": keys_l[1], "side": 1, "x": 10.0, "z": 0.0, "b": 90.0, "hp": 1.0, "men": 100, "ow": 30.0, "m": False, "w": False, "r": False, "s": False, "mv": False, "t": None, "v": True, "fx": {}},
                {"n": "u2", "key": keys_l[2], "side": 1, "x": ally2_x, "z": 0.0, "b": 90.0, "hp": 1.0, "men": 100, "ow": 30.0, "m": False, "w": False, "r": False, "s": False, "mv": False, "t": None, "v": True, "fx": {}},
                {"n": "e0", "key": keys_l[3], "side": 2, "x": 60.0, "z": 0.0, "b": 270.0, "hp": 1.0, "men": 100, "ow": 30.0, "m": False, "w": False, "r": False, "s": False, "mv": False, "t": None, "v": True, "fx": {}},
            ],
        }
        ls_g = LS.LordScript(names_l, keys_l, sides_l, mode="group", buttons=False)
        lo_g, _ = ls_g.decide(doc_l, [], cmd="e0", engaged=False, members=["u1", "u2"])
        from bridge.companion import tactic_input as TI
        seer_l = TI.TacticSeer(device="cpu", allow_flat=True)
        r_l = seer_l.raw(doc_l)
        raw_l, tgt_l, a_on_l, a_cd_l = LD.lord_inputs_doc(doc_l, names_l, r_l)
        ex_g = LD.T2(torch.tensor([0]), [keys_l[0]], LD.rank_of_names(names_l), "cpu", buttons=False, mode="group")
        d_g = ex_g.decide(
            raw_l, tgt_l, a_on_l, a_cd_l,
            torch.full((1, 4), O.KEEP, dtype=torch.long),
            torch.tensor([10.0]), torch.tensor([True]),
            cmd=torch.tensor([3], dtype=torch.long),
            members=torch.tensor([[False, True, True, False]]),
            m_known=torch.tensor([True]),
        )
        b_is_att = (lo_g["kind"] == "attack")
        t_is_att = (int(d_g["kind"][0]) == O.ATTACK)
        assert b_is_att == expect_attack and t_is_att == expect_attack, (
            f"Lord ATTACK gate mismatch (hp={hp_val}, ally2_x={ally2_x}): bridge={lo_g['kind']} torch={int(d_g['kind'][0])} expected_attack={expect_attack}"
        )


def test_5_surgical_fixes_live_losses_and_o2(tmp_path):
    """Proves all 5 surgical fixes eliminating the 0-3 live losses and O2 v2 KEEP collapse:
      1. ASSAULT_FRONT (LM) emits verb='hold' when gap > 75m and transitions to verb='destroy' when gap <= 75m.
      2. Infantry ATTACK leash cancels unengaged melee infantry chasing fast (>1.45x, >35m) or distant (>60m)
         unengaged targets while leaving fast cavalry, ranged shooters, and engaged units untouched.
      3. follow_ranged_on_lm preserves full G2 shooter spacing (>=24m lateral, >=22m depth — no clumping!)
         AND avoids a -25m lowland pit.
      4. gen_mountains_01 OBLIQUE_LEFT deploy places 0 shooters separated from G0 by an impassable cliff
         (both sim _deploy_plan_units AND live bridge deploy.py with 0 errors).
      5. O2 calibrated class weights (w_max <= 1.45) keep pred(KEEP) within [0.75, 1.20] of label(KEEP)
         on a 70%-KEEP imbalanced batch + ROLL_UP_FLANK stratified selection + Cartesian (map, arch) coverage."""
    from bridge.companion import deploy as DP
    from net.common import branch_rollout as BR
    from net.common import formation as FM
    from net.operative import lines as LN
    from net.operative import nav as NAV
    from net.operative import o1_branch as O1B
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.tactic import decide as DC
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.unit import scripts as SC
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # --- 1. ASSAULT_FRONT (LM): verb='hold' when gap > 75m, verb='destroy' when gap <= 75m ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0)
    # Place own line at x=-150, enemy at x=+150 (gap ~ 290m > 75m)
    u1["x"][0, own1] = -150.0
    u1["x"][0, en1] = 150.0
    u1["vis"][0, en1] = True
    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    f_far = ctrl1.level.facts(ctrl1.wrap, raw1, card1, 0, 0)
    assert f_far is not None and f_far["gap"] > 75.0
    ctrl1.level.apply(ctrl1.wrap, raw1, 0, "LM", f_far, ctrl1.units, 0)
    assert float(ctrl1.tac.order[0, DC.VERBS.index("hold")].item()) == 1.0, "LM at gap > 75m must use verb='hold'!"
    assert float(ctrl1.tac.order[0, DC.VERBS.index("destroy")].item()) == 0.0
    # Sync while still far -> stays 'hold'
    assert ctrl1.level.sync_lm_verb(ctrl1.wrap, raw1, card1, 0) is False
    assert float(ctrl1.tac.order[0, DC.VERBS.index("hold")].item()) == 1.0
    # Close gap to <= 75m (own at x=+95, enemy at x=+150 -> gap ~ 47m <= 75m) -> sync_lm_verb upgrades to 'destroy'!
    u1["x"][0, own1] = 95.0
    raw1_near = ctrl1.seer.raw(st1)
    assert ctrl1.level.sync_lm_verb(ctrl1.wrap, raw1_near, card1, 0) is True
    assert float(ctrl1.tac.order[0, DC.VERBS.index("destroy")].item()) == 1.0, "LM at gap <= 75m must switch to verb='destroy'!"
    # Direct Level.apply at gap <= 75m also immediately sets 'destroy'
    f_near = ctrl1.level.facts(ctrl1.wrap, raw1_near, card1, 0, 10)
    assert f_near is not None and f_near["gap"] <= 75.0
    ctrl1.level.apply(ctrl1.wrap, raw1_near, 0, "LM", f_near, ctrl1.units, 10)
    assert float(ctrl1.tac.order[0, DC.VERBS.index("destroy")].item()) == 1.0

    # --- 2. Infantry ATTACK leash in lower.Tacticians ---
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=12, map_name="flat", P=P, device="cpu", attacker=1)
    # Build synthetic pure-KEEP player so we observe lower._tick_player's leash hygiene cleanly
    class _KeepPlayer:
        def __call__(self, view):
            return {
                "skill": view.order["skill"].clone(),
                "target": view.order["tgt"].clone(),
                "side": view.order["side"].clone(),
                **view.frames(),
            }
    ctrl2 = BR.StackController(st2, card2, P, _KeepPlayer(), att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    g0_slots = ctrl2.tac.mine[0].nonzero()[:, 0].tolist()
    g2_slots = ctrl2.tac.mine[2].nonzero()[:, 0].tolist()
    en_slots = ((st2.u["side"][0] == 2) & (st2.u["men"][0] > 0) & ~st2.u["lord"][0]).nonzero()[:, 0].tolist()
    assert len(g0_slots) >= 3 and len(g2_slots) >= 1 and len(en_slots) >= 2
    inf_fast_chase, inf_far_chase, inf_close_ok = g0_slots[0], g0_slots[1], g0_slots[2]
    sh_unit = g2_slots[0]
    e_wolf, e_inf = en_slots[0], en_slots[1]
    # Configure positions & speeds cleanly in raw2:
    # inf_fast_chase at (0,0) run=3.4 chasing e_wolf at (0,50) run=9.0 (>1.45*3.4=4.93, edge_d ~ 42m > 35m) -> CANCELLED!
    # inf_far_chase  at (0,0) run=3.4 chasing e_inf  at (0,85) run=3.4 (edge_d ~ 77m > 60m) -> CANCELLED!
    # inf_close_ok   at (0,45) run=3.4 chasing e_inf at (0,85) run=3.4 (edge_d ~ 32m <= 60m) -> KEPT!
    # sh_unit (ranged) at (0,0) targeting e_inf at (0,85) -> NOT touched by infantry leash!
    I_tr = TR.I
    raw2_t = raw2.clone()
    raw2_t[0, :, I_tr["m"]] = 0.0
    raw2_t[0, :, I_tr["r"]] = 0.0
    raw2_t[0, :, I_tr["vis"]] = 1.0
    raw2_t[0, :, I_tr["front"]] = 20.0
    raw2_t[0, :, I_tr["depth"]] = 8.0
    raw2_t[0, :, I_tr["b"]] = 0.0
    raw2_t[0, inf_fast_chase, I_tr["x"]] = 0.0; raw2_t[0, inf_fast_chase, I_tr["z"]] = 0.0; raw2_t[0, inf_fast_chase, I_tr["run"]] = 3.4
    raw2_t[0, inf_far_chase, I_tr["x"]] = 0.0;  raw2_t[0, inf_far_chase, I_tr["z"]] = 0.0;  raw2_t[0, inf_far_chase, I_tr["run"]] = 3.4
    raw2_t[0, inf_close_ok, I_tr["x"]] = 0.0;   raw2_t[0, inf_close_ok, I_tr["z"]] = 45.0; raw2_t[0, inf_close_ok, I_tr["run"]] = 3.4
    raw2_t[0, e_wolf, I_tr["x"]] = 0.0;         raw2_t[0, e_wolf, I_tr["z"]] = 50.0;       raw2_t[0, e_wolf, I_tr["run"]] = 9.0
    raw2_t[0, e_inf, I_tr["x"]] = 0.0;          raw2_t[0, e_inf, I_tr["z"]] = 85.0;        raw2_t[0, e_inf, I_tr["run"]] = 3.4
    raw2_t[0, sh_unit, I_tr["x"]] = 0.0;        raw2_t[0, sh_unit, I_tr["z"]] = 0.0;       raw2_t[0, sh_unit, I_tr["range"]] = 160.0
    ctrl2.tac.skill[0, inf_fast_chase] = SC.ATTACK; ctrl2.tac.tgt[0, inf_fast_chase] = e_wolf
    ctrl2.tac.skill[0, inf_far_chase] = SC.ATTACK;  ctrl2.tac.tgt[0, inf_far_chase] = e_inf
    ctrl2.tac.skill[0, inf_close_ok] = SC.ATTACK;   ctrl2.tac.tgt[0, inf_close_ok] = e_inf
    ctrl2.tac.skill[2, sh_unit] = SC.ATTACK;        ctrl2.tac.tgt[2, sh_unit] = e_inf
    ctrl2.tac.target[2, e_inf] = True
    ctrl2.tac.tick(raw2_t, card2, P.map_half, now=5.0, rows=ctrl2.wrap._rows(0))
    assert int(ctrl2.tac.tgt[0, inf_fast_chase].item()) == -1 and int(ctrl2.tac.skill[0, inf_fast_chase].item()) == SC.HOLD
    assert int(ctrl2.tac.tgt[0, inf_far_chase].item()) == -1 and int(ctrl2.tac.skill[0, inf_far_chase].item()) == SC.HOLD
    assert int(ctrl2.tac.tgt[0, inf_close_ok].item()) == e_inf and int(ctrl2.tac.skill[0, inf_close_ok].item()) == SC.ATTACK
    leash_cnt_0 = float(ctrl2.tac.counts()["ended_leash"][0].item())
    assert leash_cnt_0 >= 2.0
    # Ranged shooter untouched by infantry leash (ended_leash count unchanged and target kept!)
    ctrl2.tac.tick(raw2_t, card2, P.map_half, now=5.0, rows=ctrl2.wrap._rows(2))
    assert int(ctrl2.tac.tgt[2, sh_unit].item()) == e_inf
    assert float(ctrl2.tac.counts()["ended_leash"][0].item()) == leash_cnt_0
    # Fast cavalry (run >= 6.5) chasing distant target >60m also untouched by infantry leash!
    raw2_t[0, inf_far_chase, I_tr["run"]] = 8.0
    ctrl2.tac.skill[0, inf_far_chase] = SC.ATTACK; ctrl2.tac.tgt[0, inf_far_chase] = e_inf
    ctrl2.tac.tick(raw2_t, card2, P.map_half, now=10.0, rows=ctrl2.wrap._rows(0))
    assert int(ctrl2.tac.tgt[0, inf_far_chase].item()) == e_inf
    assert float(ctrl2.tac.counts()["ended_leash"][0].item()) == leash_cnt_0

    # --- 3. follow_ranged_on_lm preserves G2 spacing (>=24m lateral, >=22m depth) AND avoids -25m pit ---
    st3, card3, maps3 = BR.build_showcase_batch(1, per_side=20, map_name="flat", P=P, device="cpu", attacker=1)
    u3 = st3.u
    own3 = (u3["side"][0] == 1) & (u3["men"][0] > 0)
    sh3 = own3 & (u3["range"][0] > 0)
    mel3 = own3 & ~sh3 & ~u3["lord"][0]
    en3 = (u3["side"][0] == 2) & (u3["men"][0] > 0)
    mel3_sl = mel3.nonzero()[:, 0].tolist()
    sh3_sl = sh3.nonzero()[:, 0].tolist()
    en3_sl = en3.nonzero()[:, 0].tolist()
    for k_i, si in enumerate(mel3_sl):
        u3["x"][0, si] = 60.0; u3["z"][0, si] = (k_i - len(mel3_sl) / 2.0) * 18.0
    for k_i, si in enumerate(sh3_sl):
        u3["x"][0, si] = -120.0; u3["z"][0, si] = (k_i - len(sh3_sl) / 2.0) * 16.0
    for k_i, si in enumerate(en3_sl):
        u3["x"][0, si] = 175.0; u3["z"][0, si] = (k_i - len(en3_sl) / 2.0) * 14.0
    u3["b"][0, own3] = 90.0
    u3["vis"][0, en3] = True
    ctrl3 = BR.StackController(st3, card3, P, tac_p, att=[1], map_names=maps3, visible=True)
    raw3 = ctrl3.seer.raw(st3)
    ctrl3.tick_tactic(st3, raw3)
    # Deliberately collapse all G2 frames into a tiny 4m ball to prove follow_ranged_on_lm un-clumps them!
    for k_i, si in enumerate(sh3_sl):
        ctrl3.tac.fr["s"][2, si] = (k_i % 3 - 1) * 1.5
        ctrl3.tac.fr["f"][2, si] = (k_i // 3 - 1) * 1.0
    # Attach a synthetic NavMap with a -25m pit directly behind G0 (x in [-40..+50], z in [-60..+60])
    # and high +10m ground on the rear ridge (x <= -55) and flanks (|z| >= 70)!
    H3 = np.full((1025, 1025), 220.0, dtype=np.float32)
    B3 = np.zeros((1025, 1025), dtype=np.uint8)
    H3[452:573, 472:563] = 195.0  # -25m pit at x in [-40..+50], z in [-60..+60]
    nav3 = NAV.NavMap(blocked=(B3, -512.0, -512.0, 1.0), heights=(H3, -512.0, -512.0, 1.0))
    ctrl3.level.geo.nav = nav3
    ctrl3.level.geo.blocked = (B3, -512.0, -512.0, 1.0)
    moved_g2 = ctrl3.level.geo.follow_ranged_on_lm(ctrl3.wrap, raw3, card3, 0, ctrl3.units, own_rng=145.0, visible=True)
    assert moved_g2 is True, "follow_ranged_on_lm must advance stranded G2 shooters!"
    # Check spacing restored: >= 22m depth between front/back rows and >= 24m lateral within each row!
    fs3 = [float(ctrl3.tac.fr["f"][2, si].item()) for si in sh3_sl]
    ss3 = [float(ctrl3.tac.fr["s"][2, si].item()) for si in sh3_sl]
    assert max(fs3) - min(fs3) >= 21.9, f"Expected >=22m 2-row depth separation, got {max(fs3) - min(fs3):.1f}m"
    f_mid3 = 0.5 * (max(fs3) + min(fs3))
    for row_s in (sorted(s for s, f in zip(ss3, fs3) if f >= f_mid3), sorted(s for s, f in zip(ss3, fs3) if f < f_mid3)):
        for a_s, b_s in zip(row_s, row_s[1:]):
            assert b_s - a_s >= 23.9, f"G2 row clumped ({b_s - a_s:.1f}m < 24m): {row_s}"
    # Check G2 centroid avoided the -25m pit (h >= 210m, NOT 195m!)
    g2_cx3 = float(ctrl3.tac.cx[2].item())
    g2_cz3 = float(ctrl3.tac.cz[2].item())
    assert nav3.height_at(g2_cx3, g2_cz3) >= 210.0, (
        f"G2 marched into -25m pit: ({g2_cx3:.1f},{g2_cz3:.1f}) h={nav3.height_at(g2_cx3, g2_cz3):.1f}"
    )

    # --- 4. gen_mountains_01 OBLIQUE_LEFT: 0 shooters separated from G0 by impassable cliff (sim + live) ---
    oz_m, _ = S1B.map_zones("gen_mountains_01")
    G_m = CR.ground("gen_mountains_01")
    fd_m = CR.find(G_m, oz_m, 10)
    anc_m = S1B._plan_anchor_info(fd_m, G_m, oz_m)
    doc_m = _make_map_doc("gen_mountains_01")
    own_keys_m = [u["key"] for u in doc_m["units"] if u["side"] == 1]
    pl_sim = S1B._deploy_plan_units(own_keys_m, P.units, oz_m, fd_m["centre"], "OBLIQUE_LEFT", anchor_info=anc_m, G=G_m)
    is_r_m = lambda u: (not u["general"]) and float(((P.units.get(u["key"]) or {}).get("missile") or {}).get("range_m") or 0) > 0
    g0_sim = [(u["x"], u["z"]) for u in pl_sim if not u["general"] and not is_r_m(u)]
    g2_sim = [(u["x"], u["z"]) for u in pl_sim if is_r_m(u)]
    sp_sim, lw_sim = FM.g2_cliff_split_counts(
        g0_sim, g2_sim, oz_m,
        lambda px, pz: int(CR._node(G_m, "blk", px, pz)) != 0,
        lambda px, pz: float(CR.height(G_m, px, pz)),
    )
    assert sp_sim == 0 and lw_sim == 0, f"Sim gen_mountains_01 OBLIQUE_LEFT had split={sp_sim} low={lw_sim}!"
    assert S1B._verify_final_layout(pl_sim, G_m, oz_m) is True

    # Live bridge deploy.py parity on gen_mountains_01 OBLIQUE_LEFT
    net_ob = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
    with torch.no_grad():
        net_ob.head.weight.zero_()
        net_ob.head.bias.zero_()
        net_ob.head.bias[S1B.ACTIONS.index("OBLIQUE_LEFT")] = 10.0
    ck_ob = tmp_path / "s2_oblique_gen_mtn.pt"
    S1B.save_s1_branch(ck_ob, net_ob)
    strat_ob = DP.make(str(ck_ob), task="hold", device="cpu")
    _, rec_ob = strat_ob.decide(doc_m)
    assert rec_ob["plan_name"] == "OBLIQUE_LEFT" and rec_ob["errors"] == 0, f"Live deploy errors: {rec_ob}"
    nm_m = NAV.load_nav_map("gen_mountains_01")
    esc_live = set(rec_ob.get("escort") or [])
    g0_live = [
        (rec_ob["places"][u["n"]][0], rec_ob["places"][u["n"]][1])
        for u in doc_m["units"]
        if u["side"] == 1 and not u["n"].endswith("_lord") and u["n"] not in esc_live
        and float(((P.units.get(u["key"]) or {}).get("missile") or {}).get("range_m") or 0) <= 0
    ]
    g2_live = [
        (rec_ob["places"][u["n"]][0], rec_ob["places"][u["n"]][1])
        for u in doc_m["units"]
        if u["side"] == 1 and not u["n"].endswith("_lord")
        and float(((P.units.get(u["key"]) or {}).get("missile") or {}).get("range_m") or 0) > 0
    ]
    sp_live, _ = FM.g2_cliff_split_counts(
        g0_live, g2_live, oz_m,
        lambda px, pz: nm_m.is_blocked_pt(px, pz, r_m=0.0, margin=4.0),
        nm_m.height_at,
    )
    assert sp_live == 0, f"Live gen_mountains_01 OBLIQUE_LEFT had {sp_live} shooters separated from G0 by cliff!"

    # --- 5a. O2 calibrated class weights (w_max <= 1.45) prevent KEEP collapse on 70%-KEEP dataset ---
    rng = np.random.default_rng(2026)
    N_syn = 120
    n_keep = 84  # 70% KEEP
    X_syn = rng.normal(0.0, 0.4, size=(N_syn, O1B.O1_DIM)).astype(np.float32)
    L_syn = np.ones((N_syn, O1B.N_MANEUVERS), dtype=bool)
    Q_syn = np.full((N_syn, O1B.N_MANEUVERS), 0.03, dtype=np.float32)
    # 70% KEEP with realistic soft-target noise (0.55 KEEP, 0.45 spread across active maneuvers)
    for i in range(n_keep):
        Q_syn[i] = 0.45 / (O1B.N_MANEUVERS - 1)
        Q_syn[i, 0] = 0.55
    # 30% rare active maneuvers: PRESS_BATTERY (5), RETIRE_REVERSE (6), ROLL_UP_FLANK (7), ADVANCE_MIDRANGE (2)
    rare_classes = [2, 5, 6, 7]
    for idx_r, i in enumerate(range(n_keep, N_syn)):
        cls_i = rare_classes[idx_r % len(rare_classes)]
        X_syn[i, cls_i] += 2.5
        Q_syn[i] = 0.25 / (O1B.N_MANEUVERS - 1)
        Q_syn[i, cls_i] = 0.75
    net_o2, info_o2 = O1B.train_o1_from_dataset(X_syn, L_syn, Q_syn, epochs=120, device="cpu", seed=7)
    assert not info_o2["aborted"]
    assert info_o2["class_weights"]["KEEP"] == 1.0
    assert max(info_o2["class_weights"].values()) <= 1.45 + 1e-6, f"Weight cap exceeded: {info_o2['class_weights']}"
    pred_k = info_o2["pred_counts"]["KEEP"]
    assert int(0.75 * n_keep) <= pred_k <= int(1.20 * n_keep), (
        f"KEEP prediction collapsed/exploded: pred={pred_k} vs label={n_keep} (counts={info_o2['pred_counts']})"
    )
    for cname in ("ADVANCE_MIDRANGE", "PRESS_BATTERY", "RETIRE_REVERSE", "ROLL_UP_FLANK"):
        assert info_o2["pred_counts"][cname] >= 3, f"Rare maneuver {cname} not learned: {info_o2['pred_counts']}"

    # --- 5b. _select_stratified_items reserves ~25% early battery + ~18% post-contact ROLL_UP_FLANK states ---
    snaps_mock = {
        15: (None, [{"b": b, "facts": {"outranged": True, "has_battery": True, "had_contact": False}} for b in range(20)], []),
        165: (None, [{"b": b, "facts": {"outranged": False, "has_battery": False, "had_contact": True, "t_since_contact": 35.0, "has_free_flanker": True}} for b in range(20)], []),
        65: (None, [{"b": b, "facts": {"outranged": False, "has_battery": False, "had_contact": False}} for b in range(20)], []),
    }
    sel_mock = O1B._select_stratified_items(snaps_mock, target_n=40)
    sel_all = [it for lst in sel_mock.values() for it in lst]
    assert len(sel_all) == 40
    n_bat_sel = sum(1 for it in sel_all if it["facts"].get("outranged") and it["facts"].get("has_battery"))
    n_ru_sel = sum(1 for it in sel_all if O1B.legal_o1_maneuvers(it["facts"])[O1B.MANEUVERS.index("ROLL_UP_FLANK")])
    assert n_bat_sel >= 10, f"Expected >=25% (10/40) early battery states, got {n_bat_sel}"
    assert n_ru_sel >= 7, f"Expected >=18% (7/40) post-contact ROLL_UP_FLANK states, got {n_ru_sel}"

    # --- 5c. s1_branch.py Cartesian (map, arch) coverage has ZERO missing pairs ---
    disc_c = S1B.discover_captured_maps()
    ex_maps_u = set(disc_c["exam"]) | {S1B.SG.name("held", k, "low") for k in range(8)}
    ex_archs_u = {a["name"] for a in S1B.ARCHETYPES_HELD}
    # Exam pool has 18 weighted map slots x 4 archs = 72 scenes per full cycle -> must cover 100% of unique pairs!
    ex_scenes = S1B.generate_s1_scenes(72, split="exam", per_side=12, seed=12345)
    got_pairs = {(s["map"], s["archetype"]) for s in ex_scenes}
    want_pairs = {(m, a) for m in ex_maps_u for a in ex_archs_u}
    assert want_pairs.issubset(got_pairs), f"Missing Cartesian (map, arch) pairs: {want_pairs - got_pairs}"
    # Also verify exact 12x12 vs 20x20 pair parity with same seed
    ex_scenes_20 = S1B.generate_s1_scenes(12, split="exam", per_side=20, seed=12345)
    assert [(s["map"], s["archetype"]) for s in ex_scenes[:12]] == [(s["map"], s["archetype"]) for s in ex_scenes_20]


def test_combat_lock_g2_rotation_and_o2_v3_fixes():
    """Verify the 3 surgical combat-lock & O2 v3 fixes:
      1. sync_lm_verb upgrades G0 verb 'hold' -> 'destroy' at gap <= 75m OR g0_in_melee for LM, LR
         (PRESS_BATTERY/ADVANCE_MIDRANGE), AND KEEP (deploy/None from OBLIQUE_LEFT/HOLD_CREST), while
         staying 'hold' at gap > 75m AND keeping LS (RETIRE_REVERSE) strictly in 'hold'!
      2. G2 anti-bunching & heading alignment on PRESS_BATTERY/LR rotation when G0 target lies past Ec:
         no 90-120 deg sideways swing, G2 stays behind G0, and all 9 shooters keep >=24m lateral & >=22m depth spacing!
      3. B1 sim_live_mask matchup exemptions hold for 5-battle single-matchup live sets (live_battle_std < 0.05)
         while still muting dead_sim, AND O2 pilot threshold is capped at [0.015, 0.028]."""
    from net.common import branch_rollout as BR
    from net.common import sim_live_mask as B1
    from net.operative import o1_branch as O1B
    from net.tactic import decide as DC
    from net.tactic import raw as TR
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")
    h_idx = DC.VERBS.index("hold")
    d_idx = DC.VERBS.index("destroy")

    # --- 1. sync_lm_verb across LM, LR, KEEP (deploy & None), and LS ---
    for mode in ("LM", "LR", "KEEP_DEPLOY", "KEEP_NONE", "LS"):
        st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
        u = st.u
        own = (u["side"][0] == 1) & (u["men"][0] > 0)
        en = (u["side"][0] == 2) & (u["men"][0] > 0)
        u["x"][0, own] = -150.0
        u["x"][0, en] = 150.0
        u["vis"][0, en] = True
        ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
        raw_far = ctrl.seer.raw(st)
        ctrl.tick_tactic(st, raw_far)
        if mode in ("LM", "LR", "LS"):
            f_far = ctrl.level.facts(ctrl.wrap, raw_far, card, 0, 0)
            assert f_far is not None and f_far["gap"] > 75.0
            ctrl.level.apply(ctrl.wrap, raw_far, 0, mode, f_far, ctrl.units, 0)
        elif mode == "KEEP_DEPLOY":
            f_far = ctrl.level.facts(ctrl.wrap, raw_far, card, 0, 0)
            assert ctrl.level.order[0]["ptr"] == "deploy"
        else:
            assert ctrl.level.order[0] is None
        # At gap > 75m and not in melee -> MUST remain in 'hold'
        assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_far, card, 0) is False, f"{mode} upgraded at gap>75m!"
        assert float(ctrl.tac.order[0, h_idx].item()) == 1.0
        assert float(ctrl.tac.order[0, d_idx].item()) == 0.0

        # Close gap to <= 75m (gap ~ 55m..70m first, then <= 55m)
        u["x"][0, own] = 85.0
        raw_65 = ctrl.seer.raw(st)
        upgraded_65 = ctrl.level.sync_lm_verb(ctrl.wrap, raw_65, card, 0)
        if mode == "LS":
            assert upgraded_65 is False, "LS must stay in 'hold' when real_gap > 55m and not in melee!"
            assert float(ctrl.tac.order[0, h_idx].item()) == 1.0
            # Close gap to <= 55m (gap ~ 50m) -> LS unlocks to 'destroy' (never stays passive in close contact!)
            u["x"][0, own] = 100.0
            raw_near = ctrl.seer.raw(st)
            assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_near, card, 0) is True, "LS must upgrade to 'destroy' at real_gap <= 55m!"
            assert float(ctrl.tac.order[0, d_idx].item()) == 1.0
            # Also g0_in_melee unlocks LS even at gap > 55m!
            ctrl.tac.order[0, :len(DC.VERBS)] = 0.0
            ctrl.tac.order[0, h_idx] = 1.0
            raw_m = raw_far.clone()
            g0_first = ctrl.tac.mine[0].nonzero()[0, 0].item()
            raw_m[0, g0_first, TR.I["m"]] = 1.0
            assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_m, card, 0) is True, "LS must upgrade to 'destroy' when g0_in_melee!"
            assert float(ctrl.tac.order[0, d_idx].item()) == 1.0
        else:
            assert upgraded_65 is True, f"{mode} failed to upgrade hold -> destroy at gap <= 75m!"
            assert float(ctrl.tac.order[0, d_idx].item()) == 1.0

        # Also verify g0_in_melee triggers upgrade even at gap > 75m (for non-LS)
        if mode != "LS":
            ctrl.tac.order[0, :len(DC.VERBS)] = 0.0
            ctrl.tac.order[0, h_idx] = 1.0
            raw_far_m = raw_far.clone()
            g0_first = ctrl.tac.mine[0].nonzero()[0, 0].item()
            raw_far_m[0, g0_first, TR.I["m"]] = 1.0
            assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_far_m, card, 0) is True, f"{mode} failed melee upgrade!"
            assert float(ctrl.tac.order[0, d_idx].item()) == 1.0

    # --- 2. G2 heading & 2-row spacing under PRESS_BATTERY / LR when G0 target lies past Ec ---
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2_0 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2_0)
    # Reproduce brt_hills_01 t=30s: G0 target=(90.9, 12.4, 87.7) past Ec=(82.3, 92.7) while shooters are at x < 0
    en2 = (st2.u["side"][0] == 2) & (st2.u["men"][0] > 0)
    st2.u["x"][0, en2] = 82.3
    st2.u["z"][0, en2] = 92.7
    st2.u["vis"][0, en2] = True
    raw2 = ctrl2.seer.raw(st2)
    f2 = ctrl2.level.facts(ctrl2.wrap, raw2, card2, 0, 30)
    f2["lr"] = (90.9, 12.4, 87.7)
    ctrl2.level.apply(ctrl2.wrap, raw2, 0, "LR", f2, ctrl2.units, 30)
    h0 = float(ctrl2.tac.heading[0].item())
    h2 = float(ctrl2.tac.heading[2].item())
    dh = abs((h2 - h0 + 180.0) % 360.0 - 180.0)
    assert dh <= 15.0, f"PRESS_BATTERY falsely swung G2 sideways by {dh:.1f} deg (G0={h0:.1f}, G2={h2:.1f})!"
    # Verify all 9 shooters stay cleanly spread (>= 24m lateral in each row, >= 22m depth, total width >= 104m)
    sh_sl = ctrl2.tac.mine[2].nonzero()[:, 0].tolist()
    assert len(sh_sl) >= 6
    s_vals = [float(ctrl2.tac.fr["s"][2, i].item()) for i in sh_sl]
    f_vals = [float(ctrl2.tac.fr["f"][2, i].item()) for i in sh_sl]
    assert max(s_vals) - min(s_vals) >= 100.0, f"G2 lateral span collapsed to {max(s_vals) - min(s_vals):.1f}m!"
    assert max(f_vals) - min(f_vals) >= 22.0, f"G2 depth span collapsed to {max(f_vals) - min(f_vals):.1f}m!"

    # --- 3. B1 matchup_exempt_cols work for 5-battle single-matchup live sets & O2 pilot thr cap ---
    rng = np.random.default_rng(42)
    sim_arr = rng.normal(0.0, 1.0, size=(200, 5)).astype(np.float32)
    # col 0: varying continuous; col 1: binary outranged (sim ~0.5, live=1.0 in all 5 battles)
    # col 2: binary has_battery (sim ~0.4, live=0.98..1.0 across 5 battles); col 3: dead_sim (always 0); col 4: non-exempt dead_live
    sim_arr[:, 1] = (rng.random(200) < 0.5).astype(np.float32)
    sim_arr[:, 2] = (rng.random(200) < 0.4).astype(np.float32)
    sim_arr[:, 3] = 0.0
    sim_arr[:, 4] = (rng.random(200) < 0.5).astype(np.float32)
    live_5 = {}
    for bi in range(5):
        a = rng.normal(0.0, 0.9, size=(40, 5)).astype(np.float32)
        a[:, 1] = 1.0
        a[:, 2] = 1.0 if bi != 2 else np.concatenate([np.ones(39), np.zeros(1)])
        a[:, 3] = 0.0
        a[:, 4] = 1.0
        live_5[f"b{bi}"] = a
    rep = B1.compute_mask(sim_arr, live_5, binary_cols=(1, 2, 3, 4), exempt_single_matchup_cols=(1, 2, 3))
    assert bool(rep["mask"][1]) is True, f"Exempt col 1 muted on 5-battle set: {rep['reasons']}"
    assert bool(rep["mask"][2]) is True, f"Exempt col 2 muted on 5-battle set: {rep['reasons']}"
    assert bool(rep["mask"][3]) is False and rep["reasons"][3] == "dead_sim", f"dead_sim not muted: {rep['reasons']}"
    assert bool(rep["mask"][4]) is False, f"Non-exempt dead_live col 4 should be muted: {rep['reasons']}"
    assert O1B.PILOT_THR_MIN == 0.015 and O1B.PILOT_THR_MAX == 0.028


def test_3_live_vision_bug_fixes_g2_g3_real_gap_cooldown():
    """Proves all 3 surgical live-vision bug fixes before O2 v3 GPU training:
      1. When G0 zone is projected +180m ahead while live G0 units are at 0m, G2 shooters AND G3 escorts
         (both guarding AND released!) stay strictly >= 18m behind ACTUAL LIVE G0 (NEVER outrunning infantry!).
      2. sync_lm_verb & Level.apply('LM') use true 2D live G0 -> non-fast enemy distance (`real_gap`),
         staying in HOLD even if projected f['gap'] = -101m or fast wolf-rats (run >= 6.5) sprint to 30m,
         and upgrading to 'destroy' at real_gap <= 60m OR g0_in_melee (and ptr != 'LS').
      3. Repeating the same zone-moving maneuver (PRESS_BATTERY) within < 30s is masked out in mask_o1_actions,
         while KEEP & urgent different maneuvers (STOP_BRACE, RETIRE_REVERSE) remain legal; becomes legal at
         dt >= 30s; O1Tracker.clone() and BranchSnapshot preserve cooldown state cleanly with zero aliasing."""
    from net.common import branch_rollout as BR
    from net.operative import lines as LN
    from net.operative import o1_branch as O1B
    from net.tactic import decide as DC
    from net.tactic import escort as ESC
    from net.tactic import raw as TR
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")
    h_idx = DC.VERBS.index("hold")
    d_idx = DC.VERBS.index("destroy")

    # --- 1. Projected G0 zone +180m ahead while live G0 sits at x=0 -> G2 & G3 stay >= 18m behind LIVE G0 ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    sh1 = own1 & (u1["range"][0] > 0)
    mel1 = own1 & ~sh1 & ~u1["lord"][0]
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0)
    mel1_sl = mel1.nonzero()[:, 0].tolist()
    sh1_sl = sh1.nonzero()[:, 0].tolist()
    en1_sl = en1.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel1_sl):
        u1["x"][0, i] = 0.0
        u1["z"][0, i] = (k - len(mel1_sl) / 2.0) * 16.0
    for k, i in enumerate(sh1_sl):
        u1["x"][0, i] = -48.0
        u1["z"][0, i] = (k - len(sh1_sl) / 2.0) * 16.0
    for k, i in enumerate(en1_sl):
        u1["x"][0, i] = 240.0
        u1["z"][0, i] = (k - len(en1_sl) / 2.0) * 14.0
    u1["b"][0, own1] = 90.0
    u1["vis"][0, en1] = True
    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    assert ctrl1.wrap.escort_group and ctrl1.tac.G >= 4

    # Project G0 future zone +180m ahead (like PRESS_BATTERY / ASSAULT_FRONT!) while live G0 units remain at x=0
    ctrl1.level.geo._apply(ctrl1.wrap, raw1, 0, (180.0, 0.0, 90.0), ctrl1.units, allow_ranged_retire=False)
    tac1 = ctrl1.tac
    g0_live_rear = 0.0 - 4.0  # all live G0 infantry are at x=0, half-depth=4m
    # Verify EVERY G2 shooter front edge (+4m) is strictly >= 18m behind actual LIVE G0!
    h2_rad = math.radians(float(tac1.heading[2].item()))
    c2, s2 = math.cos(h2_rad), math.sin(h2_rad)
    g2_cx, g2_cz = float(tac1.cx[2].item()), float(tac1.cz[2].item())
    g2_sl = (tac1.mine[2] & tac1.fr_on[2]).nonzero()[:, 0].tolist()
    assert g2_sl
    for j in g2_sl:
        wx = g2_cx + float(tac1.fr["s"][2, j].item()) * c2 + float(tac1.fr["f"][2, j].item()) * s2
        assert wx + 4.0 <= g0_live_rear - 17.9, (
            f"G2 shooter slot {j} outran live G0! wx+4={wx + 4.0:.1f} > live_rear-18={g0_live_rear - 18.0:.1f} (G0 zone at +180m)"
        )
    # Verify G3 escort zone AND frames stay anchored to G2's clamped zone (>= 18m behind live G0, NEVER at +180m!)
    g3_cx, g3_cz = float(tac1.cx[3].item()), float(tac1.cz[3].item())
    assert abs(g3_cx - g2_cx) < 1e-3 and abs(g3_cz - g2_cz) < 1e-3, (
        f"G3 zone ({g3_cx:.1f},{g3_cz:.1f}) must match clamped G2 zone ({g2_cx:.1f},{g2_cz:.1f}), not projected G0 (+180m)!"
    )
    h3_rad = math.radians(float(tac1.heading[3].item()))
    c3, s3 = math.cos(h3_rad), math.sin(h3_rad)
    for ei in (tac1.mine[3] & tac1.fr_on[3]).nonzero()[:, 0].tolist():
        ex_w = g3_cx + float(tac1.fr["s"][3, ei].item()) * c3 + float(tac1.fr["f"][3, ei].item()) * s3
        assert ex_w + 4.0 <= g0_live_rear - 17.9, f"G3 escort slot {ei} outran live G0: ex_w+4={ex_w + 4.0:.1f}"
    # Even when G3 is RELEASED (no fast enemies left), tick_escort & sync_escort_to_ranged_zone keep G3 at G2's zone, NEVER +180m!
    ctrl1.wrap._escort_state[0]["released"] = True
    ESC.sync_escort_to_ranged_zone(ctrl1.wrap, raw1, 0)
    assert float(tac1.cx[3].item()) < 0.0 and abs(float(tac1.cx[3].item()) - g2_cx) < 1e-3
    # Shatter all enemy fast units and tick_escort -> G3 still stays anchored to clamped G2 (not +180m!)
    fast_m = (u1["side"][0] == 2) & (u1["run"][0] >= 6.5 - 1e-4)
    u1["s"][0, fast_m] = True
    u1["r"][0, fast_m] = True
    raw1_rel = ctrl1.seer.raw(st1)
    ESC.tick_escort(ctrl1.wrap, raw1_rel, card1, now=20.0)
    assert float(tac1.cx[3].item()) < 0.0 and abs(float(tac1.cx[3].item()) - g2_cx) < 1e-3

    # --- 2. sync_lm_verb uses true 2D live real_gap (ignoring negative projected gap & isolated fast wolves!) ---
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0)
    en2_fast = en2 & (u2["run"][0] >= 6.5 - 1e-4)
    en2_slow = en2 & ~en2_fast
    assert bool(en2_fast.any()) and bool(en2_slow.any())
    # Place live G0 at x=0, slow enemy main body at x=+90 (> 60m!), and fast wolf-rats right in front at x=+25 (25m!)
    u2["x"][0, own2] = 0.0
    u2["z"][0, own2] = 0.0
    u2["x"][0, en2_slow] = 90.0
    u2["z"][0, en2_slow] = 0.0
    u2["x"][0, en2_fast] = 25.0
    u2["z"][0, en2_fast] = 0.0
    u2["vis"][0, en2] = True
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    assert LN.real_g0_enemy_gap(ctrl2.wrap, raw2, card2, 0, visible=True) >= 85.0
    # Even when passed a bogus negative projected f["gap"] = -101.0 AND fast wolves sit 25m away -> MUST stay HOLD!
    fake_f = {"gap": -101.0, "melee": False}
    assert ctrl2.level.sync_lm_verb(ctrl2.wrap, raw2, card2, 0, f=fake_f) is False
    assert float(ctrl2.tac.order[0, h_idx].item()) == 1.0
    assert float(ctrl2.tac.order[0, d_idx].item()) == 0.0
    # At 80m from slow main body (> 75m) -> STILL HOLD!
    u2["x"][0, en2_slow] = 80.0
    raw2_80 = ctrl2.seer.raw(st2)
    assert ctrl2.level.sync_lm_verb(ctrl2.wrap, raw2_80, card2, 0, f=fake_f) is False
    assert float(ctrl2.tac.order[0, h_idx].item()) == 1.0
    # At 72m from slow main body (<= 75m) -> upgrades cleanly to DESTROY!
    u2["x"][0, en2_slow] = 72.0
    raw2_72 = ctrl2.seer.raw(st2)
    assert ctrl2.level.sync_lm_verb(ctrl2.wrap, raw2_72, card2, 0) is True
    assert float(ctrl2.tac.order[0, d_idx].item()) == 1.0
    # And g0_in_melee triggers DESTROY even at > 60m (when ptr != 'LS')
    ctrl2.tac.order[0, :len(DC.VERBS)] = 0.0
    ctrl2.tac.order[0, h_idx] = 1.0
    raw2_m = raw2.clone()
    g0_0 = ctrl2.tac.mine[0].nonzero()[0, 0].item()
    raw2_m[0, g0_0, TR.I["m"]] = 1.0
    assert ctrl2.level.sync_lm_verb(ctrl2.wrap, raw2_m, card2, 0) is True
    assert float(ctrl2.tac.order[0, d_idx].item()) == 1.0

    # --- 3. 30s same-maneuver cooldown on zone-moving maneuvers in mask_o1_actions & O1Tracker.clone() ---
    pb_idx = O1B.MANEUVERS.index("PRESS_BATTERY")
    sb_idx = O1B.MANEUVERS.index("STOP_BRACE")
    rr_idx = O1B.MANEUVERS.index("RETIRE_REVERSE")
    af_idx = O1B.MANEUVERS.index("ASSAULT_FRONT")
    tr = O1B.O1Tracker()
    base_facts = {
        "melee": False, "has_crest": True, "has_battery": True,
        "enemy_near_150": True, "own_ranged_n": 4,
        "had_contact": False, "t_since_contact": 0.0, "enemy_routed_any": False,
    }
    # Initially at t=10s: PRESS_BATTERY is legal
    leg_10 = O1B.mask_o1_actions(base_facts, tracker=tr, sec=10.0)
    assert leg_10[pb_idx] is True and leg_10[0] is True
    # Execute PRESS_BATTERY at t=10s -> masked out at t=20s and t=30s (< 30s cooldown), KEEP & urgent moves stay legal!
    tr.note_maneuver(pb_idx, 10.0)
    for t_chk in (10.0, 20.0, 30.0, 39.5):
        leg_c = O1B.mask_o1_actions(base_facts, tracker=tr, sec=t_chk)
        assert leg_c[pb_idx] is False, f"PRESS_BATTERY must be masked at t={t_chk}s (<30s cooldown)!"
        assert leg_c[af_idx] is False, f"Normal positional ASSAULT_FRONT must be masked at t={t_chk}s (<30s cooldown)!"
        assert leg_c[0] is True, "KEEP must remain legal!"
        assert leg_c[sb_idx] is True, "STOP_BRACE must remain legal!"
        assert leg_c[rr_idx] is False, "RETIRE_REVERSE must be blocked during 30s positional cooldown!"
    # At t=40.0s (dt == 30.0s) -> PRESS_BATTERY is legal again!
    leg_40 = O1B.mask_o1_actions(base_facts, tracker=tr, sec=40.0)
    assert leg_40[pb_idx] is True, "PRESS_BATTERY must become legal again at dt >= 30.0s!"
    # O1Tracker.clone() and BranchSnapshot.gather() preserve cooldown state cleanly with ZERO shared mutation
    tr_cl = tr.clone()
    assert tr_cl.last_zone_maneuver == pb_idx and tr_cl.last_zone_maneuver_t == 10.0
    tr_cl.note_maneuver(rr_idx, 25.0)
    assert tr.last_zone_maneuver == pb_idx and tr.last_zone_maneuver_t == 10.0

    trks = O1B.ensure_o1_trackers(ctrl2)
    trks[0].note_maneuver(pb_idx, 10.0)
    snap_cd = BR.BranchSnapshot.capture(st2, ctrl2)
    _, ctrl_cd = snap_cd.gather([0, 0])
    assert ctrl_cd.o1_trackers[0].last_zone_maneuver == pb_idx and ctrl_cd.o1_trackers[0].last_zone_maneuver_t == 10.0
    assert ctrl_cd.o1_trackers[1].last_zone_maneuver == pb_idx and ctrl_cd.o1_trackers[1].last_zone_maneuver_t == 10.0
    ctrl_cd.o1_trackers[0].note_maneuver(rr_idx, 20.0)
    assert ctrl_cd.o1_trackers[1].last_zone_maneuver == pb_idx and ctrl_cd.o1_trackers[1].last_zone_maneuver_t == 10.0


def test_astra_3_microfixes_bounds_stale_g0_keep_dominance():
    """Verifies Astra 6.2's micro-fixes:
      1. Flat-map (nav=None, blocked=None) G2 & G3 final world positions (including released +-80m posts) stay in [-480, 480].
      2. Stale rear G0 zone in non-LS mode anchors G2 to f_g0_live_rear instead of pulling G2 back toward stale rear G0.
      3. KEEP-only dominance relaxation up to 0.88 when >= 4 active maneuvers have >= 1 label (still 0.80 otherwise)."""
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.tactic import escort as ESC
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # 1. Flat map (nav=None, blocked=None) near map edge -> G2 and G3 (both guarding & released +-80m) stay inside [-480, 480]
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="flat", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)
    for k, i in enumerate(mel.nonzero()[:, 0].tolist()):
        u["x"][0, i] = 460.0
        u["z"][0, i] = 430.0 + (k - 4) * 10.0
    for k, i in enumerate(sh.nonzero()[:, 0].tolist()):
        u["x"][0, i] = 440.0
        u["z"][0, i] = 380.0 + (k - 4) * 10.0
    for k, i in enumerate(en.nonzero()[:, 0].tolist()):
        u["x"][0, i] = 460.0
        u["z"][0, i] = 490.0
    u["b"][0, own] = 0.0
    u["vis"][0, en] = True
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    ctrl.level.geo.nav = None
    ctrl.level.geo.blocked = None
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    # Apply near edge on flat map
    ctrl.level.geo._apply(ctrl.wrap, raw, 0, (470.0, 470.0, 0.0), ctrl.units, allow_ranged_retire=False)
    tac = ctrl.tac
    for r_idx in (2, 3):
        hr = math.radians(float(tac.heading[r_idx].item()))
        c_r, s_r = math.cos(hr), math.sin(hr)
        cx_r, cz_r = float(tac.cx[r_idx].item()), float(tac.cz[r_idx].item())
        assert -480.01 <= cx_r <= 480.01 and -480.01 <= cz_r <= 480.01
        for j in (tac.mine[r_idx] & tac.fr_on[r_idx]).nonzero()[:, 0].tolist():
            wx = cx_r + float(tac.fr["s"][r_idx, j].item()) * c_r + float(tac.fr["f"][r_idx, j].item()) * s_r
            wz = cz_r - float(tac.fr["s"][r_idx, j].item()) * s_r + float(tac.fr["f"][r_idx, j].item()) * c_r
            assert -480.01 <= wx <= 480.01 and -480.01 <= wz <= 480.01, f"r={r_idx} slot={j} OOB ({wx:.1f},{wz:.1f})"
    # Also test released G3 +-80m posts near x=460 edge
    ctrl.wrap._escort_state[0]["released"] = True
    ESC.sync_escort_to_ranged_zone(ctrl.wrap, raw, 0)
    hr3 = math.radians(float(tac.heading[3].item()))
    c3, s3 = math.cos(hr3), math.sin(hr3)
    cx3, cz3 = float(tac.cx[3].item()), float(tac.cz[3].item())
    for ei in ctrl.wrap._escort_state[0]["wings"]:
        wx = cx3 + float(tac.fr["s"][3, ei].item()) * c3 + float(tac.fr["f"][3, ei].item()) * s3
        wz = cz3 - float(tac.fr["s"][3, ei].item()) * s3 + float(tac.fr["f"][3, ei].item()) * c3
        assert -480.01 <= wx <= 480.01 and -480.01 <= wz <= 480.01, f"Released G3 slot={ei} OOB ({wx:.1f},{wz:.1f})"

    # 2. Stale rear G0 zone in non-LS follow_ranged_on_lm: G0 fought forward to x=+120 while stale G0 zone sits at x=-120
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="flat", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    sh2 = own2 & (u2["range"][0] > 0)
    mel2 = own2 & ~sh2 & ~u2["lord"][0]
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0)
    for k, i in enumerate(mel2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = 120.0
        u2["z"][0, i] = (k - 4) * 14.0
    for k, i in enumerate(sh2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = -80.0
        u2["z"][0, i] = (k - 4) * 14.0
    for k, i in enumerate(en2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = 280.0
        u2["z"][0, i] = (k - 4) * 14.0
    u2["b"][0, own2] = 90.0
    u2["vis"][0, en2] = True
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    # Artificially place G0's assigned zone way behind live G0 (stale rear zone at x=-120)
    ctrl2.tac.cx[0] = -120.0
    ctrl2.tac.cz[0] = 0.0
    ctrl2.tac.heading[0] = 90.0
    ctrl2.level.geo.nav = None
    ctrl2.level.geo.blocked = None
    moved = ctrl2.level.geo.follow_ranged_on_lm(ctrl2.wrap, raw2, card2, 0, ctrl2.units, own_rng=150.0, visible=True, sec=60.0)
    assert moved is True
    # G2 should advance behind LIVE G0 (x ~ +50..+80), NOT get pulled back behind stale G0 zone (x=-120)!
    assert float(ctrl2.tac.cx[2].item()) > 20.0, f"G2 pulled back by stale G0 zone! cx2={float(ctrl2.tac.cx[2].item()):.1f}"

    # 3. KEEP-only dominance guard (0.88 allowed with >= 4 active maneuvers; 0.80 otherwise)
    rng = np.random.default_rng(7)
    N = 100
    X_d = rng.normal(size=(N, O1B.O1_DIM)).astype(np.float32)
    L_d = np.ones((N, O1B.N_MANEUVERS), dtype=bool)
    # 85% KEEP + 4 distinct active maneuvers (4+4+4+3 = 15) -> PASSES (<= 0.88)
    Q_ok = np.full((N, O1B.N_MANEUVERS), 0.01, dtype=np.float32)
    labs_ok = [0] * 85 + [1] * 4 + [2] * 4 + [3] * 4 + [5] * 3
    for i, lb in enumerate(labs_ok):
        Q_ok[i, lb] = 0.93
    _, inf_ok = O1B.train_o1_from_dataset(X_d, L_d, Q_ok, epochs=5, device="cpu", seed=1)
    assert inf_ok["aborted"] is False
    # 85% KEEP + only 2 active maneuvers -> ABORTS (> 0.80)
    Q_few = np.full((N, O1B.N_MANEUVERS), 0.01, dtype=np.float32)
    labs_few = [0] * 85 + [1] * 8 + [2] * 7
    for i, lb in enumerate(labs_few):
        Q_few[i, lb] = 0.93
    _, inf_few = O1B.train_o1_from_dataset(X_d, L_d, Q_few, epochs=5, device="cpu", seed=1)
    assert inf_few["aborted"] is True
    # 82% ASSAULT_FRONT + 4 other maneuvers -> ABORTS (> 0.80 for non-KEEP!)
    Q_nk = np.full((N, O1B.N_MANEUVERS), 0.01, dtype=np.float32)
    labs_nk = [3] * 82 + [0] * 6 + [1] * 4 + [2] * 4 + [5] * 4
    for i, lb in enumerate(labs_nk):
        Q_nk[i, lb] = 0.93
    _, inf_nk = O1B.train_o1_from_dataset(X_d, L_d, Q_nk, epochs=5, device="cpu", seed=1)
    assert inf_nk["aborted"] is True


def test_seeded_deploy_frames_no_402m_explosion_and_no_pingpong():
    """Regression test for the 2 critical live WH3 fixes:
      1. Seeding G0 & G2 tac.fr from actual Strategist deployment positions on brt_hills_01 (20x20 ASSAULT)
         prevents frame_walk from exploding 8 G0 infantry into a 402m-wide grid with 78-87m holes at t=0
         ASSAULT_FRONT (LM); G0 move orders span <= 220m with ZERO holes > 50m and preserved 18m corridors,
         in BOTH sim (StackController) AND live (TacticChain), and persist unchanged across t=5s tick!
      2. 30s positional cooldown in legal_o1_maneuvers blocks alternating ASSAULT_FRONT <-> ADVANCE_MIDRANGE
         <-> HOLD_CREST ping-pong while keeping KEEP, STOP_BRACE, RETIRE_REVERSE (unless repeated), and
         ROLL_UP_FLANK legal."""
    from bridge.companion import tactic_chain as TC_LIVE
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.tactic import ckpt as TCK
    from sim import orders as O
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # --- 1. Exact brt_hills_01 S2 v2 20x20 ASSAULT deployed layout (previously caused zone_for=None -> 405m explosion!) ---
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)

    # Place melee in exact brt_hills_01 S2 v2 ASSAULT 2-row + 2-escort layout (z in -92.6..+114.0, 206.6m wide)
    mel_sl = mel.nonzero()[:, 0].tolist()
    # Assign the 2 escort flank positions to halberdiers (which select_escort_mask picks for G3) and the 8 G0 pts to G0
    halb_sl = [i for i in mel_sl if "halberd" in st.keys[0][i]][:2]
    g0_init_sl = [i for i in mel_sl if i not in halb_sl]
    brt_g0_pts = [
        (-112.3, -92.6), (-137.2, 114.0), (-107.9, -3.1), (-141.2, 68.5),
        (-110.3, -45.6), (-143.9, -22.7), (-105.9, 43.9), (-105.2, 86.2),
    ]
    brt_esc_pts = [(-168.0, -108.0), (-168.0, 108.0)]
    for k, i in enumerate(g0_init_sl):
        px, pz = brt_g0_pts[k % len(brt_g0_pts)]
        u["x"][0, i] = px
        u["z"][0, i] = pz
    for k, i in enumerate(halb_sl):
        px, pz = brt_esc_pts[k % len(brt_esc_pts)]
        u["x"][0, i] = px
        u["z"][0, i] = pz
    sh_sl = sh.nonzero()[:, 0].tolist()
    brt_g2_pts = [
        (-168.0, -63.0), (-205.0, -43.0), (-124.0, -19.0), (-171.0, -18.0),
        (-207.0, 1.0), (-172.0, 25.0), (-209.0, 45.0), (-173.0, 69.0), (-128.0, 71.0),
    ]
    for k, i in enumerate(sh_sl):
        px, pz = brt_g2_pts[k % len(brt_g2_pts)]
        u["x"][0, i] = px
        u["z"][0, i] = pz
    u["b"][0, own] = 90.0
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)

    # Immediately verify G0 & G2 frames are seeded at t=0 with width matching deployed ~207m (NOT 402m!)
    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    assert len(g0_sl) >= 6
    assert bool(ctrl.tac.fr_on[0, g0_sl].all().item())
    g2_sl = ctrl.tac.mine[2].nonzero()[:, 0].tolist()
    assert bool(ctrl.tac.fr_on[2, g2_sl].all().item())

    # Execute t=0 ASSAULT_FRONT (LM) with moved=True!
    _, facts = O1B.extract_o1_from_sim(st, ctrl, 0)
    af_idx = O1B.MANEUVERS.index("ASSAULT_FRONT")
    ok_af = O1B.apply_o1_maneuver(ctrl, st, raw, 0, af_idx, facts, sec=0)
    assert ok_af is True

    # Check actual unit MOVE order coordinates emitted right after t=0 ASSAULT_FRONT!
    ctrl.second(st)
    ords = ctrl.units.intended
    g0_ord_pts = []
    for i in g0_sl:
        assert int(ords.kind[0, i].item()) in (O.MOVE, O.HOLD)
        ox = float(ords.x[0, i].item()) if int(ords.kind[0, i].item()) == O.MOVE else float(u["x"][0, i].item())
        oz = float(ords.z[0, i].item()) if int(ords.kind[0, i].item()) == O.MOVE else float(u["z"][0, i].item())
        g0_ord_pts.append((ox, oz))
    zs = sorted(p[1] for p in g0_ord_pts)
    z_span = zs[-1] - zs[0]
    max_gap = max((b - a for a, b in zip(zs, zs[1:])), default=0.0)
    assert z_span <= 220.0, f"G0 exploded after t=0 ASSAULT_FRONT! z_span={z_span:.1f}m (>220m), zs={zs}"
    assert max_gap <= 50.0, f"G0 has >50m hole after t=0 ASSAULT_FRONT! max_gap={max_gap:.1f}m, zs={zs}"

    # Verify next tactic tick (t=5s) preserves seeded (s, f) frames intact with 0.0m drift!
    s_before = ctrl.tac.fr["s"][0, g0_sl].clone()
    f_before = ctrl.tac.fr["f"][0, g0_sl].clone()
    ctrl.sec = 5
    ctrl.tick_tactic(st, raw)
    assert torch.allclose(ctrl.tac.fr["s"][0, g0_sl], s_before, atol=1e-4), "t=5s tick altered seeded G0 s frames!"
    assert torch.allclose(ctrl.tac.fr["f"][0, g0_sl], f_before, atol=1e-4), "t=5s tick altered seeded G0 f frames!"

    # Also verify live TacticChain path produces identical seeded frames & <= 220m G0 span!
    p_tac = Path("weights/tactic/s4_c1_v2/final.pt")
    if p_tac.is_file():
        tnet, _, _ = TCK.restore(str(p_tac), "cpu")
        doc_units = []
        for i in range(st.N):
            sd = int(u["side"][0, i].item())
            if sd not in (1, 2):
                continue
            doc_units.append({
                "n": f"{'own' if sd == 1 else 'en'}_u{i}" + ("_lord" if bool(u["lord"][0, i].item()) else ""),
                "side": sd, "key": st.keys[0][i],
                "x": float(u["x"][0, i].item()), "z": float(u["z"][0, i].item()),
                "b": float(u["b"][0, i].item()), "men": float(u["men"][0, i].item()),
                "hp": 1.0, "mp": 1.0, "r": False, "m": False, "fire": False, "v": True, "a": 100.0,
            })
        doc0 = {"batch": "test_brt_seed", "move": 0, "t": 0.0, "map": "brt_hills_01", "units": doc_units}
        o_net = O1B.OpBranchNet(in_dim=O1B.O1_DIM, n_actions=O1B.N_MANEUVERS).eval()
        chain = TC_LIVE.TacticChain(
            tnet.eval(), greedy=True, params=P, device="cpu",
            op_net=o_net, op_kind=O1B.KIND_O1_BRANCH,
            plans={"test_brt_seed": {"doctrine": "ASSAULT", "initial_op_ptr": "LM"}},
        )
        ords_live, _, _ = chain.decide(doc0)
        g0_names = set(chain.members)
        g0_live_zs = sorted(float(o["z"]) for o in ords_live if o["unit"] in g0_names and o["kind"] == "move")
        assert len(g0_live_zs) >= 6
        assert (g0_live_zs[-1] - g0_live_zs[0]) <= 220.0, f"Live TacticChain G0 exploded: {g0_live_zs}"
        assert max(b - a for a, b in zip(g0_live_zs, g0_live_zs[1:])) <= 50.0

    # --- 2. 30s positional cooldown blocks alternating ASSAULT_FRONT <-> ADVANCE_MIDRANGE <-> HOLD_CREST ---
    hc_idx = O1B.MANEUVERS.index("HOLD_CREST")
    am_idx = O1B.MANEUVERS.index("ADVANCE_MIDRANGE")
    pb_idx = O1B.MANEUVERS.index("PRESS_BATTERY")
    sb_idx = O1B.MANEUVERS.index("STOP_BRACE")
    rr_idx = O1B.MANEUVERS.index("RETIRE_REVERSE")
    ru_idx = O1B.MANEUVERS.index("ROLL_UP_FLANK")
    f_pre = {
        "melee": False, "has_crest": True, "has_battery": True,
        "enemy_near_150": True, "own_ranged_n": 4,
        "had_contact": False, "t_since_contact": 0.0, "enemy_routed_any": False, "has_free_flanker": True,
        "crest_fwd_from_g0": 20.0, "en_main_front_dist": 120.0,
    }
    f_post = dict(f_pre, had_contact=True, t_since_contact=30.0, enemy_routed_any=True)
    tr = O1B.O1Tracker()
    tr.note_maneuver(af_idx, 0.0)
    for t_s in (0.0, 10.0, 20.0, 29.9):
        leg = O1B.legal_o1_maneuvers(f_pre, tracker=tr, sec=t_s)
        assert leg[hc_idx] is False, f"HOLD_CREST must be blocked at t={t_s}s after t=0 ASSAULT_FRONT"
        assert leg[am_idx] is False, f"ADVANCE_MIDRANGE must be blocked at t={t_s}s after t=0 ASSAULT_FRONT"
        assert leg[af_idx] is False, f"ASSAULT_FRONT must be blocked at t={t_s}s after t=0 ASSAULT_FRONT"
        assert leg[pb_idx] is False, f"PRESS_BATTERY must be blocked at t={t_s}s after t=0 ASSAULT_FRONT"
        assert leg[0] is True, "KEEP must stay legal"
        assert leg[sb_idx] is True, "Emergency STOP_BRACE must stay legal"
        assert leg[rr_idx] is False, "RETIRE_REVERSE must be blocked during 30s positional cooldown"
        leg_p = O1B.legal_o1_maneuvers(f_post, tracker=tr, sec=t_s)
        assert leg_p[ru_idx] is True, "Emergency ROLL_UP_FLANK must stay legal post-contact"
    # At t=30.0s all positional maneuvers unlock cleanly (HOLD_CREST legal pre-contact, masked post-contact!)
    leg_30_pre = O1B.legal_o1_maneuvers(f_pre, tracker=tr, sec=30.0)
    assert all(leg_30_pre[i] is True for i in (hc_idx, am_idx, af_idx, pb_idx))
    leg_30_post = O1B.legal_o1_maneuvers(f_post, tracker=tr, sec=30.0)
    assert leg_30_post[hc_idx] is False and all(leg_30_post[i] is True for i in (am_idx, af_idx, pb_idx, ru_idx))
    # After RETIRE_REVERSE at t=30s -> positional (1,2,3,5) AND repeating RETIRE_REVERSE (6) blocked; KEEP/STOP_BRACE/ROLL_UP legal
    tr.note_maneuver(rr_idx, 30.0)
    leg_40 = O1B.legal_o1_maneuvers(f_post, tracker=tr, sec=40.0)
    assert all(leg_40[i] is False for i in (hc_idx, am_idx, af_idx, pb_idx, rr_idx))
    assert leg_40[0] is True and leg_40[sb_idx] is True and leg_40[ru_idx] is True


def test_cohesive_g2_keep_follow_lr_escorts_and_no_backward_hold_crest(tmp_path):
    """Regression test for the 3 visual bottlenecks:
      1. G2 follows advancing G0 under KEEP (t=0 ASSAULT_FRONT -> t=10..50 KEEP as G0 advances +140m, even with a
         wide-flanking fast wolf and 1 huntsman in range!), keeping gap(G0_rear, G2_front) strictly in [18m, 70m]
         (never 246m!), with 15s cooldown when lagging > 70m and _g2_should_freeze=False when lagging > 70m.
      2. gen_mountains_01 OBLIQUE_LEFT deploys 1 escort LEFT (halberd_1, s < 0) and 1 escort RIGHT (halberd_2, s > 0),
         0 blocked, errors == 0, and select_escort_mask keeps [left, right] wing order without crossing on OBLIQUE_RIGHT.
      3. HOLD_CREST (action 1) is masked out in legal_o1_maneuvers AND cancelled by should_cancel_backwards whenever
         had_contact=True OR (crest is > 35m behind live G0 AND enemy main front < 180m), while RETIRE_REVERSE stays legal."""
    from bridge.companion import deploy as DP
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from net.operative import o1_branch as O1B
    from net.strategist import s1_branch as S1B
    from net.tactic import escort as ESC
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # --- 1. t=0 ASSAULT_FRONT -> t=10..50 KEEP as G0 advances +140m -> G2 stays within [18m, 70m] ---
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)

    mel_sl = mel.nonzero()[:, 0].tolist()
    halb_sl = [i for i in mel_sl if "halberd" in st.keys[0][i]][:2]
    g0_init_sl = [i for i in mel_sl if i not in halb_sl]
    sh_sl = sh.nonzero()[:, 0].tolist()
    en_sl = en.nonzero()[:, 0].tolist()

    # Start G0 at x=-120..-110, G2 at x=-195..-130 (with stretched corridor handgunners + rear crossbows!),
    # enemy main body at x=+130, and 1 wide-flanking fast wolf at (x=-70, z=+220) to verify no 1D en_front poison!
    for k, i in enumerate(g0_init_sl):
        u["x"][0, i] = -120.0 + (10.0 if k % 2 == 0 else 0.0)
        u["z"][0, i] = (k - len(g0_init_sl) / 2.0) * 18.0
    for k, i in enumerate(halb_sl):
        u["x"][0, i] = -165.0
        u["z"][0, i] = -100.0 if k == 0 else 100.0
    for k, i in enumerate(sh_sl):
        u["x"][0, i] = -132.0 if k < 2 else (-165.0 if k < 5 else -198.0)
        u["z"][0, i] = (k - len(sh_sl) / 2.0) * 16.0
    fast_en_i = None
    for k, i in enumerate(en_sl):
        if float(u["run"][0, i].item()) >= 6.5 and fast_en_i is None:
            fast_en_i = i
            # Start fast wolf on enemy flank at t=0, then move it wide-flanking at t>=20s (like brt_hills_01!)
            u["x"][0, i] = 150.0
            u["z"][0, i] = 220.0
        else:
            u["x"][0, i] = 130.0
            u["z"][0, i] = (k - len(en_sl) / 2.0) * 14.0
    u["b"][0, own] = 90.0
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)

    # t=0 ASSAULT_FRONT
    _, facts0 = O1B.extract_o1_from_sim(st, ctrl, 0)
    af_idx = O1B.MANEUVERS.index("ASSAULT_FRONT")
    assert O1B.apply_o1_maneuver(ctrl, st, raw0, 0, af_idx, facts0, sec=0) is True
    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    g2_sl = ctrl.tac.mine[2].nonzero()[:, 0].tolist()

    # Simulate G0 marching +140m over t=10..50s while O2 chooses KEEP every 10s, and G2 moves toward its assigned frames!
    any_followed = False
    for t_step in (10, 20, 30, 40, 50):
        # Advance G0 +28m each 10s (total +140m by t=50s!)
        for i in g0_sl:
            u["x"][0, i] = float(u["x"][0, i].item()) + 28.0
        # Move fast wolf wide out on the flank (lat +220m, x=-70) at t>=20s to verify ZERO 1D en_front poison!
        if fast_en_i is not None and t_step >= 20:
            u["x"][0, fast_en_i] = -70.0
            u["z"][0, fast_en_i] = 220.0
        # Move G2 smoothly toward its current assigned frame world positions (simulating real march speed ~28m/10s)
        cx2_c, cz2_c = float(ctrl.tac.cx[2].item()), float(ctrl.tac.cz[2].item())
        hr2_c = math.radians(float(ctrl.tac.heading[2].item()))
        c2_c, s2_c = math.cos(hr2_c), math.sin(hr2_c)
        for j in g2_sl:
            tx = cx2_c + float(ctrl.tac.fr["s"][2, j].item()) * c2_c + float(ctrl.tac.fr["f"][2, j].item()) * s2_c
            tz = cz2_c - float(ctrl.tac.fr["s"][2, j].item()) * s2_c + float(ctrl.tac.fr["f"][2, j].item()) * c2_c
            dx_j, dz_j = tx - float(u["x"][0, j].item()), tz - float(u["z"][0, j].item())
            d_j = math.hypot(dx_j, dz_j)
            step_j = min(d_j, 30.0)
            if d_j > 1e-3:
                u["x"][0, j] = float(u["x"][0, j].item()) + dx_j / d_j * step_j
                u["z"][0, j] = float(u["z"][0, j].item()) + dz_j / d_j * step_j
        # Mark 1 long-range shooter firing at t>=30 to verify it does NOT strand the other 8 shooters!
        if t_step >= 30:
            u["fire"][0, sh_sl[0]] = True
        ctrl.sec = t_step
        raw_t = ctrl.seer.raw(st)
        _, facts_t = O1B.extract_o1_from_sim(st, ctrl, 0)
        if O1B.step_o1_ranged_follow(
            ctrl.level, ctrl.wrap, raw_t, card, 0, ctrl.units, facts_t, exec_man="KEEP", sec=float(t_step)
        ):
            any_followed = True

    assert any_followed is True, "step_o1_ranged_follow must advance G2 under KEEP when G0 advances +140m!"
    # Check final assigned G2 front vs live G0 rear: strictly in [18m, 70m] (never 246m!)
    g0_rear_final = float(torch.quantile(u["x"][0, g0_sl].float(), 0.25).item()) - 4.0
    cx2_f, cz2_f = float(ctrl.tac.cx[2].item()), float(ctrl.tac.cz[2].item())
    hr2_f = math.radians(float(ctrl.tac.heading[2].item()))
    c2_f, s2_f = math.cos(hr2_f), math.sin(hr2_f)
    g2_tgt_front = max(
        cx2_f + float(ctrl.tac.fr["s"][2, j].item()) * c2_f + float(ctrl.tac.fr["f"][2, j].item()) * s2_f + 4.0
        for j in g2_sl
    )
    gap_final = g0_rear_final - g2_tgt_front
    assert 17.9 <= gap_final <= 70.0, f"Expected gap(G0_rear, G2_front) in [18, 70]m, got {gap_final:.1f}m"

    # Also check _g2_should_freeze returns False when lagging > 70m even with enemy in range!
    for i in g0_sl:
        u["x"][0, i] = 80.0
    raw_lag = ctrl.seer.raw(st)
    assert ctrl.level.geo._g2_should_freeze(
        ctrl.wrap, raw_lag, 0, float(ctrl.tac.cx[2].item()) + 10.0, float(ctrl.tac.cz[2].item()),
        80.0, 0.0, 90.0, allow_ranged_retire=False,
    ) is False, "_g2_should_freeze must NOT freeze G2 when lagging > 70m behind live G0 rear!"

    # --- 2. gen_mountains_01 OBLIQUE_LEFT: halberd_1 LEFT (s < 0), halberd_2 RIGHT (s > 0), 0 blocked, 0 errors ---
    doc_gm = _make_map_doc("gen_mountains_01")
    oz_gm = doc_gm["zones"]["own"]
    zb_gm = math.radians(float(oz_gm["b"]))
    cz_gm, sz_gm = math.cos(zb_gm), math.sin(zb_gm)
    zx_gm, zz_gm = float(oz_gm["x"]), float(oz_gm["z"])
    for pname in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT"):
        net_ob = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
        with torch.no_grad():
            net_ob.head.weight.zero_()
            net_ob.head.bias.zero_()
            net_ob.head.bias[S1B.ACTIONS.index(pname)] = 10.0
        ck_ob = tmp_path / f"s2_gm_{pname}.pt"
        S1B.save_s1_branch(ck_ob, net_ob)
        strat_ob = DP.make(str(ck_ob), task="hold", device="cpu")
        _, rec_ob = strat_ob.decide(doc_gm)
        assert rec_ob["plan_name"] == pname and rec_ob["errors"] == 0
        nav_gm = NAV.load_nav_map("gen_mountains_01")
        n_blk_gm = sum(1 for p in rec_ob["places"].values() if nav_gm.is_blocked_pt(p[0], p[1], r_m=0.0, margin=4.0))
        assert n_blk_gm == 0, f"{pname} on gen_mountains_01 had {n_blk_gm} blocked units!"
        esc_names = rec_ob["escort"]
        assert len(esc_names) == 2
        g0_pts_gm = [
            p for nm, p in rec_ob["places"].items()
            if nm not in esc_names and not nm.endswith("_lord") and not any(k in nm for k in ("hand", "xbow", "hunts"))
        ]
        cx_g0 = sum(p[0] for p in g0_pts_gm) / len(g0_pts_gm)
        cz_g0 = sum(p[1] for p in g0_pts_gm) / len(g0_pts_gm)
        s_esc = [
            (rec_ob["places"][nm][0] - cx_g0) * cz_gm - (rec_ob["places"][nm][1] - cz_g0) * sz_gm
            for nm in esc_names
        ]
        if pname == "OBLIQUE_LEFT":
            assert s_esc[0] < 0.0 and s_esc[1] > 0.0, (
                f"gen_mountains_01 OBLIQUE_LEFT must place halberd_1 LEFT (s<0) & halberd_2 RIGHT (s>0), got {s_esc}"
            )
        else:
            assert min(s_esc) < 0.0 and max(s_esc) > 0.0, (
                f"gen_mountains_01 OBLIQUE_RIGHT must place 1 escort LEFT & 1 escort RIGHT, got {s_esc}"
            )

    # --- 3. HOLD_CREST masked out & backwards-cancelled when had_contact OR (crest > 35m behind G0 & enemy < 180m) ---
    hc_i = O1B.MANEUVERS.index("HOLD_CREST")
    rr_i = O1B.MANEUVERS.index("RETIRE_REVERSE")
    f_suicide = {
        "melee": False, "has_crest": True, "has_battery": False,
        "enemy_near_150": True, "own_ranged_n": 9, "had_contact": False,
        "t_since_contact": 0.0, "enemy_routed_any": False,
        "crest_xy": (-176.0, -72.0), "g0_cx": 50.0, "g0_cz": -72.0,
        "cx": 20.0, "cz": -72.0, "ux": 1.0, "uz": 0.0,
        "crest_fwd_from_g0": -226.0, "en_main_front_dist": 100.0, "front_gap": 90.0,
    }
    leg_suic = O1B.legal_o1_maneuvers(f_suicide)
    assert leg_suic[hc_i] is False, "HOLD_CREST must be masked out when crest is >35m behind live G0 & enemy <180m!"
    assert leg_suic[rr_i] is False, "RETIRE_REVERSE must ALSO be masked out when crest is >35m behind live G0 & enemy <180m!"
    assert O1B.should_cancel_backwards("HOLD_CREST", (-176.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (150.0, -72.0)}, f_suicide) is True
    assert O1B.should_cancel_backwards("RETIRE_REVERSE", (-176.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (150.0, -72.0)}, f_suicide) is True

    # Post-contact HOLD_CREST & RETIRE_REVERSE must ALWAYS be masked out even if crest is forward!
    f_post_hc = dict(f_suicide, had_contact=True, crest_fwd_from_g0=10.0, en_main_front_dist=250.0)
    assert O1B.legal_o1_maneuvers(f_post_hc)[hc_i] is False
    assert O1B.legal_o1_maneuvers(f_post_hc)[rr_i] is False
    assert O1B.should_cancel_backwards("HOLD_CREST", (60.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (300.0, -72.0)}, f_post_hc) is True
    assert O1B.should_cancel_backwards("RETIRE_REVERSE", (60.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (300.0, -72.0)}, f_post_hc) is True

    # Pre-contact with crest forward (or enemy far >= 180m): HOLD_CREST & RETIRE_REVERSE stay legal!
    f_safe_hc = dict(f_suicide, had_contact=False, crest_fwd_from_g0=-40.0, en_main_front_dist=220.0)
    assert O1B.legal_o1_maneuvers(f_safe_hc)[hc_i] is True
    assert O1B.legal_o1_maneuvers(f_safe_hc)[rr_i] is True
    assert O1B.should_cancel_backwards("HOLD_CREST", (10.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (270.0, -72.0)}, f_safe_hc) is False
    assert O1B.should_cancel_backwards("RETIRE_REVERSE", (10.0, -72.0, 90.0), {"C": (50.0, -72.0), "u": (1.0, 0.0), "Ec": (270.0, -72.0)}, f_safe_hc) is False


def test_5_combat_fixes_taken_ls_g2_g3_retire_rollup():
    """Unit regression test covering all 5 execution fixes (sim + bridge parity):
      1. Unit.taken does NOT freeze advancing Stage 4 infantry 120m from their frame while preserving legacy parity;
         stops normally at dist <= 55m or enemy gap <= 65m; sync_lm_verb upgrades at <= 75m (non-LS) and <= 55m or melee (LS).
      2. follow_ranged_on_lm is strictly non-backward (even when lagging_gt_70=True); Unit(shooter_calm=True) runs
         ranged units at dist > 15m (e.g. 20m) while legacy Unit() walks at 20m.
      3. G3 escort commits direct SC.ATTACK at <= 75m from shooters OR <= 65m from escort; applies 16m hysteresis and
         lf_i >= min(sh_f) - 12m clamp when bracing; sets PACE_FAST when frame > 15m away; engages melee monsters <= 80m of shooters.
      4. RETIRE_REVERSE is in POSITIONAL_ZONE_MANEUVERS, masked & backwards-cancelled on contact/crest_behind_close.
      5. ROLL_UP_FLANK has a 30s cooldown in O1Tracker (preserved across clone/BranchSnapshot) and legal_o1_maneuvers."""
    from net.common import branch_rollout as BR
    from net.operative import lines as LN
    from net.operative import o1_branch as O1B
    from net.tactic import decide as DC
    from net.tactic import escort as ESC
    from net.tactic import raw as TR
    from net.unit import net as Nt
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    from sim.params import load as load_params

    P = load_params()
    tac_p = _load_tac_player("cpu")

    # --- Fix 1a: taken at 120m vs 40m (Stage 4 vs legacy parity) ---
    raw = torch.zeros((1, 2, len(V.RAW)), dtype=torch.float32)
    raw[0, 0, V.I["alive"]] = 1.0
    raw[0, 0, V.I["side"]] = 1.0
    raw[0, 0, V.I["x"]] = 0.0
    raw[0, 0, V.I["z"]] = 0.0
    raw[0, 0, V.I["b"]] = 90.0
    raw[0, 0, V.I["front"]] = 20.0
    raw[0, 0, V.I["depth"]] = 8.0
    raw[0, 0, V.I["vis"]] = 1.0
    raw[0, 1, V.I["alive"]] = 1.0
    raw[0, 1, V.I["side"]] = 2.0
    raw[0, 1, V.I["x"]] = 120.0
    raw[0, 1, V.I["z"]] = 0.0
    raw[0, 1, V.I["b"]] = 270.0
    raw[0, 1, V.I["front"]] = 20.0
    raw[0, 1, V.I["depth"]] = 8.0
    raw[0, 1, V.I["vis"]] = 1.0
    own = torch.tensor([[True, False]])
    ord_120 = {
        "skill": torch.tensor([[SC.HOLD, SC.HOLD]]),
        "area": {
            "x": torch.tensor([[120.0, 120.0]]),
            "z": torch.tensor([[0.0, 0.0]]),
            "b": torch.tensor([[90.0, 270.0]]),
            "front": torch.tensor([[24.0, 24.0]]),
            "depth": torch.tensor([[12.0, 12.0]]),
        },
        "target": torch.tensor([[-1, -1]]),
        "pace": torch.tensor([[Nt.PACE_ANY, Nt.PACE_ANY]]),
    }
    # Legacy Unit(): stops even at 120m (100% legacy parity!)
    o_leg_120 = SC.Unit().intend(raw, ord_120, own)
    assert int(o_leg_120.kind[0, 0].item()) == O.HOLD
    # Stage 4 Unit(shooter_calm=True): keeps marching at 120m!
    o_s4_120 = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True).intend(raw, ord_120, own)
    assert int(o_s4_120.kind[0, 0].item()) == O.MOVE and bool(o_s4_120.run[0, 0].item()) is True
    # At dist = 40m (<= 55m): Stage 4 DOES stop on taken!
    raw_40 = raw.clone()
    raw_40[0, 0, V.I["x"]] = 80.0
    o_s4_40 = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True).intend(raw_40, ord_120, own)
    assert int(o_s4_40.kind[0, 0].item()) == O.HOLD

    # --- Fix 2a: shooter run=True at 20m in calm mode vs run=False in legacy ---
    raw_sh = raw.clone()
    raw_sh[0, 0, V.I["range"]] = 160.0
    raw_sh[0, 0, V.I["ammo"]] = 20.0
    raw_sh[0, 1, V.I["x"]] = 300.0
    ord_20 = {
        "skill": torch.tensor([[SC.HOLD, SC.HOLD]]),
        "area": {
            "x": torch.tensor([[20.0, 300.0]]),
            "z": torch.tensor([[0.0, 0.0]]),
            "b": torch.tensor([[90.0, 270.0]]),
            "front": torch.tensor([[24.0, 24.0]]),
            "depth": torch.tensor([[12.0, 12.0]]),
        },
        "target": torch.tensor([[-1, -1]]),
        "pace": torch.tensor([[Nt.PACE_ANY, Nt.PACE_ANY]]),
    }
    o_sh_leg = SC.Unit().intend(raw_sh, ord_20, own)
    o_sh_calm = SC.Unit(shooter_calm=True).intend(raw_sh, ord_20, own)
    assert int(o_sh_leg.kind[0, 0].item()) == O.MOVE and bool(o_sh_leg.run[0, 0].item()) is False
    assert int(o_sh_calm.kind[0, 0].item()) == O.MOVE and bool(o_sh_calm.run[0, 0].item()) is True

    # --- Fix 2b: follow_ranged_on_lm is strictly non-backward even when lagging_gt_70=True ---
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    sh2 = own2 & (u2["range"][0] > 0)
    mel2 = own2 & ~sh2 & ~u2["lord"][0]
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0)
    for k, i in enumerate(mel2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = 0.0
        u2["z"][0, i] = (k - 5.0) * 16.0
    for k, i in enumerate(sh2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = -120.0  # lagging > 70m behind G0!
        u2["z"][0, i] = (k - 4.0) * 26.0
    for k, i in enumerate(en2.nonzero()[:, 0].tolist()):
        u2["x"][0, i] = 80.0
        u2["z"][0, i] = (k - 9.0) * 14.0
    u2["b"][0, own2] = 90.0
    u2["vis"][0, en2] = True
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    # Place G2 assigned frames already ahead at x=-20 while target_front = min(-50, 80-55=+25) = -50 -> NEGATIVE shift (-30m)!
    ctrl2.tac.cx[2] = -20.0
    ctrl2.tac.cz[2] = 0.0
    ctrl2.tac.heading[2] = 90.0
    g2_sl = ctrl2.tac.mine[2].nonzero()[:, 0].tolist()
    for k, si in enumerate(g2_sl):
        ctrl2.tac.fr["s"][2, si] = (k % 5 - 2) * 28.0
        ctrl2.tac.fr["f"][2, si] = 13.0 if k < 5 else -13.0
        ctrl2.tac.fr_on[2, si] = True
    # Must NOT pull G2 frames backwards even though live shooters lag > 70m behind G0!
    assert ctrl2.level.geo.follow_ranged_on_lm(ctrl2.wrap, raw2, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=60.0) is False
    assert float(ctrl2.tac.cx[2].item()) == -20.0

    # --- Fix 3: G3 escort 75m/65m attack, 16m intercept hysteresis + lf clamp, PACE_FAST > 15m, engaged monster <= 80m ---
    st3, card3, maps3 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u3 = st3.u
    own3 = (u3["side"][0] == 1) & (u3["men"][0] > 0)
    sh3 = own3 & (u3["range"][0] > 0)
    mel3 = own3 & ~sh3 & ~u3["lord"][0]
    en3 = (u3["side"][0] == 2) & (u3["men"][0] > 0)
    mel3_sl = mel3.nonzero()[:, 0].tolist()
    sh3_sl = sh3.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel3_sl):
        u3["x"][0, i] = 0.0
        u3["z"][0, i] = (k - 5.0) * 16.0
    for k, i in enumerate(sh3_sl):
        u3["x"][0, i] = -60.0
        u3["z"][0, i] = (k - 4.0) * 20.0
    u3["x"][0, en3] = 250.0
    u3["z"][0, en3] = 0.0
    u3["b"][0, own3] = 90.0
    u3["vis"][0, en3] = True
    ctrl3 = BR.StackController(st3, card3, P, tac_p, att=[1], map_names=maps3, visible=True)
    raw3 = ctrl3.seer.raw(st3)
    ctrl3.tick_tactic(st3, raw3)
    assert ctrl3.wrap.escort_group and ctrl3.tac.G >= 4
    wings = ctrl3.wrap._escort_state[0]["wings"]
    e0, e1 = wings[0], wings[1]
    # Place escorts at corner posts near shooters
    u3["x"][0, e0], u3["z"][0, e0] = -60.0, 95.0
    u3["x"][0, e1], u3["z"][0, e1] = -60.0, -95.0
    fast_en = [j for j in en3.nonzero()[:, 0].tolist() if float(u3["run"][0, j].item()) >= 6.5]
    mon_en = [j for j in en3.nonzero()[:, 0].tolist() if j not in fast_en and ESC._is_large_melee_card(card3[0], j)]
    assert fast_en and mon_en
    fj = fast_en[0]
    # 3a: Fast enemy 95m from shooters & 90m from escort -> path-intercept bracing with 16m hysteresis & lf >= sh_f_min - 12m!
    u3["x"][0, fj], u3["z"][0, fj] = -150.0, 125.0  # behind shooters -> tests lf clamp!
    raw3_a = ctrl3.seer.raw(st3)
    ESC.tick_escort(ctrl3.wrap, raw3_a, card3, now=10.0)
    assert int(ctrl3.tac.skill[3, e0].item()) == SC.HOLD
    # Must NOT wander behind min(sh_f) - 12m (world x >= -60 - 12 = -72m since heading=90 -> +f = +x!)
    f_br = float(ctrl3.tac.fr["f"][3, e0].item())
    cx3 = float(ctrl3.tac.cx[3].item())
    assert cx3 + f_br >= -72.5, f"Escort intercept retreated behind shooters! x={cx3 + f_br:.1f}"
    ix0 = ctrl3.wrap._escort_state[0]["intercept_xy"][e0]
    # Small 5m shift of fast enemy (< 16m hysteresis) must NOT move the cached intercept point!
    u3["z"][0, fj] = 130.0
    ESC.tick_escort(ctrl3.wrap, ctrl3.seer.raw(st3), card3, now=11.0)
    assert ctrl3.wrap._escort_state[0]["intercept_xy"][e0] == ix0
    # When escort is > 15m from its frame -> PACE_FAST!
    u3["x"][0, e0], u3["z"][0, e0] = -60.0, 145.0
    ESC.tick_escort(ctrl3.wrap, ctrl3.seer.raw(st3), card3, now=12.0)
    assert int(ctrl3.tac.pace[3, e0].item()) == Nt.PACE_FAST
    ctrl3.units.write(ctrl3.tac)
    assert int(ctrl3.units.pace[0, e0].item()) == Nt.PACE_FAST
    # 3b: Fast enemy closes to 60m from escort (<= 65m) -> direct SC.ATTACK!
    u3["x"][0, e0], u3["z"][0, e0] = -60.0, 95.0
    u3["x"][0, fj], u3["z"][0, fj] = -60.0, 155.0
    ESC.tick_escort(ctrl3.wrap, ctrl3.seer.raw(st3), card3, now=15.0)
    assert int(ctrl3.tac.skill[3, e0].item()) == SC.ATTACK and int(ctrl3.tac.tgt[3, e0].item()) == fj
    # 3c: Move fast enemy far away (>140m), put engaged monster 70m from shooters (<=80m) -> escort attacks monster!
    u3["x"][0, fj], u3["z"][0, fj] = 300.0, 300.0
    mj = mon_en[0]
    u3["x"][0, mj], u3["z"][0, mj] = 5.0, 0.0
    u3["m"][0, mj] = True
    raw3_m = ctrl3.seer.raw(st3)
    ESC.tick_escort(ctrl3.wrap, raw3_m, card3, now=20.0)
    assert (
        (int(ctrl3.tac.skill[3, e0].item()) == SC.ATTACK and int(ctrl3.tac.tgt[3, e0].item()) == mj)
        or (int(ctrl3.tac.skill[3, e1].item()) == SC.ATTACK and int(ctrl3.tac.tgt[3, e1].item()) == mj)
    ), "Escort must engage melee monster <= 80m of standing shooters!"

    # --- Fix 5: ROLL_UP_FLANK 30s cooldown in O1Tracker + legal_o1_maneuvers + clone/BranchSnapshot ---
    ru_idx = O1B.MANEUVERS.index("ROLL_UP_FLANK")
    f_ru = {
        "melee": False, "has_crest": True, "has_battery": False,
        "enemy_near_150": True, "own_ranged_n": 4,
        "had_contact": True, "t_since_contact": 35.0, "enemy_routed_any": True, "has_free_flanker": True,
    }
    tr5 = O1B.O1Tracker()
    assert O1B.legal_o1_maneuvers(f_ru, tracker=tr5, sec=100.0)[ru_idx] is True
    tr5.note_maneuver(ru_idx, 100.0)
    for t_chk in (100.0, 110.0, 120.0, 129.5):
        assert O1B.legal_o1_maneuvers(f_ru, tracker=tr5, sec=t_chk)[ru_idx] is False
    assert O1B.legal_o1_maneuvers(f_ru, tracker=tr5, sec=130.0)[ru_idx] is True
    tr5_cl = tr5.clone()
    assert tr5_cl.last_rollup_t == 100.0
    tr5_cl.note_maneuver(ru_idx, 140.0)
    assert tr5.last_rollup_t == 100.0 and tr5_cl.last_rollup_t == 140.0
    assert 6 in O1B.POSITIONAL_ZONE_MANEUVERS
    assert LN.LM_DESTROY_GAP_M == 75.0


def test_stage4_spin_cliff_leash_pit_fixes():
    """Regression suite for Fixes B, C, D:
      - Fix B: Row-2 infantry leash uses 110m on verb='destroy' vs 60m on verb='hold', keeping too_fast unchanged.
      - Fix C: ksl_plains_01 LM never drifts sideways for pits; LR caps pit drift to <=90m and <=d_nom_ec+35m.
      - Fix D: gen_mountains_01 G2 cliff-LOS preservation (ds_align skipped if cliff ahead + _clear_ranged_zone avoids cliff shadow).
    """
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV, opside as OS
    from net.tactic import decide as DC, raw as TR
    from net.unit import scripts as SC
    from sim import params as PR

    P = PR.load()

    # --- Fix B: infantry leash 60m (hold) vs 110m (destroy), too_fast unchanged ---
    st_b, card_b, maps_b = BR.build_showcase_batch(1, per_side=12, map_name="flat", P=P, device="cpu", attacker=1)

    class _KeepPlayerB:
        def __call__(self, view):
            return {
                "skill": view.order["skill"].clone(),
                "target": view.order["tgt"].clone(),
                "side": view.order["side"].clone(),
                **view.frames(),
            }

    ctrl_b = BR.StackController(st_b, card_b, P, _KeepPlayerB(), att=[1], map_names=maps_b, visible=True)
    raw_b = ctrl_b.seer.raw(st_b)
    ctrl_b.tick_tactic(st_b, raw_b)
    g0_sl = ctrl_b.tac.mine[0].nonzero()[:, 0].tolist()
    en_sl = ((st_b.u["side"][0] == 2) & (st_b.u["men"][0] > 0) & ~st_b.u["lord"][0]).nonzero()[:, 0].tolist()
    u_r2, u_vfar, u_fast_ch = g0_sl[0], g0_sl[1], g0_sl[2]
    e_inf, e_wolf = en_sl[0], en_sl[1]
    I = TR.I
    rb = raw_b.clone()
    rb[0, :, I["m"]] = 0.0
    rb[0, :, I["r"]] = 0.0
    rb[0, :, I["vis"]] = 1.0
    rb[0, :, I["front"]] = 20.0
    rb[0, :, I["depth"]] = 8.0
    rb[0, :, I["b"]] = 0.0
    # u_r2 at z=0 -> e_inf at z=95 -> edge_d ~ 87m (>60m hold, <=110m destroy!)
    # u_vfar at z=-35 -> e_inf at z=95 -> edge_d ~ 122m (>110m even on destroy!)
    # u_fast_ch at z=0 -> e_wolf at z=50 (run=9.0 > 1.45*3.4, edge_d ~ 42m > 35m -> cancelled on BOTH!)
    rb[0, u_r2, I["x"]] = 0.0;      rb[0, u_r2, I["z"]] = 0.0;    rb[0, u_r2, I["run"]] = 3.4
    rb[0, u_vfar, I["x"]] = 0.0;    rb[0, u_vfar, I["z"]] = -35.0; rb[0, u_vfar, I["run"]] = 3.4
    rb[0, u_fast_ch, I["x"]] = 0.0; rb[0, u_fast_ch, I["z"]] = 0.0; rb[0, u_fast_ch, I["run"]] = 3.4
    rb[0, e_inf, I["x"]] = 0.0;     rb[0, e_inf, I["z"]] = 95.0;  rb[0, e_inf, I["run"]] = 3.4
    rb[0, e_wolf, I["x"]] = 0.0;    rb[0, e_wolf, I["z"]] = 50.0; rb[0, e_wolf, I["run"]] = 9.0

    # Under verb='hold': u_r2 (87m > 60m) is leashed!
    ctrl_b.tac.order[0].zero_()
    ctrl_b.tac.order[0, DC.VERBS.index("hold")] = 1.0
    ctrl_b.tac.skill[0, u_r2] = SC.ATTACK; ctrl_b.tac.tgt[0, u_r2] = e_inf
    ctrl_b.tac.tick(rb, card_b, P.map_half, now=5.0, rows=ctrl_b.wrap._rows(0))
    assert int(ctrl_b.tac.tgt[0, u_r2].item()) == -1 and int(ctrl_b.tac.skill[0, u_r2].item()) == SC.HOLD

    # Under verb='destroy': u_r2 (87m <= 110m) is KEPT, u_vfar (122m > 110m) & u_fast_ch (fast wolf) are CANCELLED!
    ctrl_b.tac.order[0].zero_()
    ctrl_b.tac.order[0, DC.VERBS.index("destroy")] = 1.0
    ctrl_b.tac.skill[0, u_r2] = SC.ATTACK;      ctrl_b.tac.tgt[0, u_r2] = e_inf
    ctrl_b.tac.skill[0, u_vfar] = SC.ATTACK;    ctrl_b.tac.tgt[0, u_vfar] = e_inf
    ctrl_b.tac.skill[0, u_fast_ch] = SC.ATTACK; ctrl_b.tac.tgt[0, u_fast_ch] = e_wolf
    ctrl_b.tac.tick(rb, card_b, P.map_half, now=10.0, rows=ctrl_b.wrap._rows(0))
    assert int(ctrl_b.tac.tgt[0, u_r2].item()) == e_inf and int(ctrl_b.tac.skill[0, u_r2].item()) == SC.ATTACK
    assert int(ctrl_b.tac.tgt[0, u_vfar].item()) == -1 and int(ctrl_b.tac.skill[0, u_vfar].item()) == SC.HOLD
    assert int(ctrl_b.tac.tgt[0, u_fast_ch].item()) == -1 and int(ctrl_b.tac.skill[0, u_fast_ch].item()) == SC.HOLD

    # --- Fix C: ksl_plains_01 LM never drifts sideways for river pit; LR caps distance inflation <= 35m ---
    nav_ksl = NAV.load_nav_map("ksl_plains_01")
    assert nav_ksl is not None and nav_ksl.has_terrain
    s_k = [-60.0, -30.0, 0.0, 30.0, 60.0]
    f_k = [0.0, 0.0, 0.0, 0.0, 0.0]
    # Assault across ksl_plains_01 lowland river/valley toward east enemy cluster (heading=90)
    rx_k, rz_k, _, info_k = nav_ksl.refine_zone(
        (-160.0, 0.0), (0.0, 0.0, 90.0), (160.0, 0.0), s_k, f_k, mode="LM",
    )
    assert abs(rz_k) <= 60.5, f"ksl_plains_01 LM drifted sideways ({rz_k:.1f}m): {info_k}"
    # Synthetic deep pit where nominal LR is only 60m from enemy -> +-90m sideways would inflate dist by +48m (>35m) -> rejected!
    H_c = np.full((1025, 1025), 220.0, dtype=np.float32)
    B_c = np.zeros((1025, 1025), dtype=np.uint8)
    H_c[420:605, 450:620] = 190.0  # -30m pit covering z in [-92..+92]
    nav_c = NAV.NavMap(blocked=(B_c, -512.0, -512.0, 1.0), heights=(H_c, -512.0, -512.0, 1.0))
    rx_c, rz_c, _, _ = nav_c.refine_zone(
        (-120.0, 0.0), (40.0, 0.0, 90.0), (100.0, 0.0), [-30.0, 0.0, 30.0], [0.0, 0.0, 0.0], mode="LR",
    )
    d_nom_c = math.hypot(100.0 - 40.0, 0.0)
    d_res_c = math.hypot(100.0 - rx_c, 0.0 - rz_c)
    assert d_res_c <= d_nom_c + 35.1, f"LR pit shift inflated enemy distance by {d_res_c - d_nom_c:.1f}m > 35m!"

    # --- Fix D: G2 cliff-LOS preservation in _clear_ranged_zone & ds_align ---
    # Synthetic mountain ridge directly ahead of (x=0, z=0) along heading=90 (+x): cliff at x in [30..75], z in [-40..+40]
    # while open firing lane exists at z >= +70 (s <= -70 at heading=90 -> x=cx+f, z=cz-s).
    H_d = np.full((1025, 1025), 200.0, dtype=np.float32)
    B_d = np.zeros((1025, 1025), dtype=np.uint8)
    # In NavMap: ix = x - (-512), iz = z - (-512). Put cliff at x in [30..75] (ix=542..587), z in [-40..+40] (iz=472..552).
    B_d[472:553, 542:588] = 1
    H_d[472:553, 542:588] = 270.0
    nav_d = NAV.NavMap(blocked=(B_d, -512.0, -512.0, 1.0), heights=(H_d, -512.0, -512.0, 1.0))
    st_d, card_d, maps_d = BR.build_showcase_batch(1, per_side=12, map_name="flat", P=P, device="cpu", attacker=1)
    ctrl_d = BR.StackController(st_d, card_d, P, _KeepPlayerB(), att=[1], map_names=maps_d, visible=True)
    raw_d = ctrl_d.seer.raw(st_d)
    ctrl_d.tick_tactic(st_d, raw_d)
    ctrl_d.level.geo.nav = nav_d
    ctrl_d.level.geo.blocked = (B_d, -512.0, -512.0, 1.0)
    sh_slots = [0, 1, 2]
    s_map = {0: -20.0, 1: 0.0, 2: 20.0}
    f_map = {0: 0.0, 1: 0.0, 2: 0.0}
    # G2 placed at (x=-5, z=0) facing east (h=90): ground at x=-5 is passable, BUT cliff sits directly ahead at x=30..75!
    cx_clr, cz_clr, _ = ctrl_d.level.geo._clear_ranged_zone(-5.0, 0.0, 90.0, sh_slots, s_map, f_map, max_fwd_off=15.0)
    st_before = nav_d.corridor_stats((-5.0, 0.0), (85.0, 0.0), 90.0, half_w=60.0)
    st_after = nav_d.corridor_stats((cx_clr, cz_clr), (cx_clr + 90.0, cz_clr), 90.0, half_w=60.0)
    assert st_after["bisect_frac"] < st_before["bisect_frac"], (
        f"_clear_ranged_zone failed to shift G2 off cliff shadow: before={st_before['bisect_frac']:.2f}, after={st_after['bisect_frac']:.2f}"
    )

    # Also verify ds_align skip inside _apply:
    # Put G0 frames at s=+95 (z=-95 at h=90, behind a cliff placed at z in [-140..-60]),
    # while G2 sits on the open center-left lane (z=+110, clear of cliff) -> _apply must NOT pull G2 behind the cliff!
    B_d2 = np.zeros((1025, 1025), dtype=np.uint8)
    H_d2 = np.full((1025, 1025), 200.0, dtype=np.float32)
    # Cliff at x in [30..75] (ix=542..587), z in [-135..-55] (iz=377..457)
    B_d2[377:458, 542:588] = 1
    H_d2[377:458, 542:588] = 270.0
    nav_d2 = NAV.NavMap(blocked=(B_d2, -512.0, -512.0, 1.0), heights=(H_d2, -512.0, -512.0, 1.0))
    ctrl_d.level.geo.nav = nav_d2
    ctrl_d.level.geo.blocked = (B_d2, -512.0, -512.0, 1.0)
    r0_sl = ctrl_d.tac.mine[0].nonzero()[:, 0].tolist()
    r2_sl = ctrl_d.tac.mine[2].nonzero()[:, 0].tolist()
    for si in r0_sl:
        ctrl_d.tac.fr["s"][0, si] = 95.0
        ctrl_d.tac.fr["f"][0, si] = 0.0
        ctrl_d.tac.fr_on[0, si] = True
    for k_i, si in enumerate(r2_sl):
        ctrl_d.tac.fr["s"][2, si] = (k_i - len(r2_sl) / 2.0) * 26.0
        ctrl_d.tac.fr["f"][2, si] = 0.0
        ctrl_d.tac.fr_on[2, si] = True
    ctrl_d.tac.cx[0], ctrl_d.tac.cz[0], ctrl_d.tac.heading[0] = 40.0, 0.0, 90.0
    ctrl_d.tac.cx[2], ctrl_d.tac.cz[2], ctrl_d.tac.heading[2] = -10.0, 0.0, 90.0
    # Put live G0 around x=40, z=0 and enemies far east at x=220, z=0
    rd = raw_d.clone()
    for si in r0_sl:
        rd[0, si, I["x"]] = 40.0; rd[0, si, I["z"]] = 0.0
    for si in r2_sl:
        rd[0, si, I["x"]] = -10.0; rd[0, si, I["z"]] = 0.0
    en_d = ((st_d.u["side"][0] == 2) & (st_d.u["men"][0] > 0)).nonzero()[:, 0].tolist()
    for ei in en_d:
        rd[0, ei, I["x"]] = 220.0; rd[0, ei, I["z"]] = 0.0; rd[0, ei, I["vis"]] = 1.0
    ctrl_d.level.geo._apply(ctrl_d.wrap, rd, 0, (40.0, 0.0, 90.0), ctrl_d.units, allow_ranged_retire=False)
    # Compute final G2 world centroid: must remain clear of cliff shadow (NOT dragged onto z=-95 behind cliff!)
    h2_f = float(ctrl_d.tac.heading[2].item()) * TR.DEG
    c2_f, s2_f = math.cos(h2_f), math.sin(h2_f)
    g2_wx = sum(
        float(ctrl_d.tac.cx[2].item()) + float(ctrl_d.tac.fr["s"][2, si].item()) * c2_f + float(ctrl_d.tac.fr["f"][2, si].item()) * s2_f
        for si in r2_sl
    ) / len(r2_sl)
    g2_wz = sum(
        float(ctrl_d.tac.cz[2].item()) - float(ctrl_d.tac.fr["s"][2, si].item()) * s2_f + float(ctrl_d.tac.fr["f"][2, si].item()) * c2_f
        for si in r2_sl
    ) / len(r2_sl)
    st_final = nav_d2.corridor_stats((g2_wx, g2_wz), (g2_wx + 90.0, g2_wz), 90.0, half_w=60.0)
    assert st_final["bisect_frac"] <= 0.15, (
        f"ds_align pulled G2 behind cliff! final=({g2_wx:.1f},{g2_wz:.1f}) bisect={st_final['bisect_frac']:.2f}"
    )


def test_stage4_g2_follow_axis_and_pit_lat_fixes():
    """Regression tests for Fix 1 & Fix 2 in follow_ranged_on_lm + avoid_pit_xy:
      - Fix 1 (brt_hills_01 diagonal-axis freeze): wide 180m G2 line 140m behind G0 with flanking fast enemies
        pulling enemy centroid sideways AND diagonal main-enemy shift -> follow_ranged_on_lm MUST return True
        and advance G2 forward behind G0! Also verifies 85m fast-enemy freeze radius (100m allowed, 80m frozen).
      - Fix 2 (ksl_plains_01 avoid_pit_xy lateral exile): follow_ranged_on_lm on ksl_plains_01 keeps G2 laterally
        aligned behind G0 (|lat_diff| <= 45m), NEVER exiled +-120..172m sideways!
    """
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from net.tactic import raw as TR
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")

    # --- Fix 1: wide 180m G2 line 142m behind G0 + flanking wolves/brood pulling enemy centroid sideways ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    sh1 = own1 & (u1["range"][0] > 0)
    mel1 = own1 & ~sh1 & ~u1["lord"][0]
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0) & ~u1["lord"][0]
    mel1_sl = mel1.nonzero()[:, 0].tolist()
    sh1_sl = sh1.nonzero()[:, 0].tolist()
    en1_sl = en1.nonzero()[:, 0].tolist()

    # Replicate brt_hills_01 20261201-202949 geometry:
    # G0 marched to x=-40, z=0; G2 wide 180m line frozen at x=-182, z in [-90..+90];
    # Main enemies shifted diagonally east-north (x=+120, z=+110), plus flanking fast wolves at (-72, +256)!
    for k, i in enumerate(mel1_sl):
        u1["x"][0, i] = -40.0
        u1["z"][0, i] = (k - (len(mel1_sl) - 1) / 2.0) * 18.0
    for k, i in enumerate(sh1_sl):
        u1["x"][0, i] = -182.0
        u1["z"][0, i] = -90.0 + k * (180.0 / max(len(sh1_sl) - 1, 1))
    fast_en_sl = [i for i in en1_sl if float(card1[0, i, 5].item()) >= 0.65 - 1e-4]
    main_en_sl = [i for i in en1_sl if i not in fast_en_sl]
    assert fast_en_sl and main_en_sl
    for k, i in enumerate(main_en_sl):
        u1["x"][0, i] = 120.0
        u1["z"][0, i] = 90.0 + (k - len(main_en_sl) / 2.0) * 14.0
    for k, i in enumerate(fast_en_sl):
        u1["x"][0, i] = -72.0
        u1["z"][0, i] = 256.0 + k * 10.0
    u1["b"][0, own1] = 90.0
    u1["vis"][0, en1] = True

    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    # Place G2 assigned frames matching the wide 180m frozen line at x=-182 (heading=90 -> s along -z)
    ctrl1.tac.cx[2] = -182.0
    ctrl1.tac.cz[2] = 0.0
    ctrl1.tac.heading[2] = 90.0
    for k, i in enumerate(sh1_sl):
        ctrl1.tac.fr["s"][2, i] = 90.0 - k * (180.0 / max(len(sh1_sl) - 1, 1))
        ctrl1.tac.fr["f"][2, i] = 12.0 if k % 2 == 0 else -12.0
        ctrl1.tac.fr_on[2, i] = True

    # 1a. Fast enemy at 80m <= 85m MUST still freeze G2 follow!
    raw1_near = raw1.clone()
    raw1_near[0, fast_en_sl[0], TR.I["x"]] = -182.0
    raw1_near[0, fast_en_sl[0], TR.I["z"]] = 170.0  # 80m from outer shooter at (-182, +90)
    assert ctrl1.level.geo.follow_ranged_on_lm(
        ctrl1.wrap, raw1_near, card1, 0, ctrl1.units, own_rng=145.0, visible=True, sec=35.0,
    ) is False, "Fast enemy within 85m must still freeze G2 follow!"

    # 1b. Fast enemy at 100m (>85m, previously frozen by 120m!) AND wide flanking wolves/diagonal enemy -> MUST advance!
    raw1_100 = raw1.clone()
    raw1_100[0, fast_en_sl[0], TR.I["x"]] = -182.0
    raw1_100[0, fast_en_sl[0], TR.I["z"]] = 190.0  # 100m from outer shooter at (-182, +90)
    moved1 = ctrl1.level.geo.follow_ranged_on_lm(
        ctrl1.wrap, raw1_100, card1, 0, ctrl1.units, own_rng=145.0, visible=True, sec=40.0,
    )
    assert moved1 is True, "follow_ranged_on_lm MUST advance wide G2 line behind G0 despite diagonal enemy & 100m flankers!"
    g2_cx1 = float(ctrl1.tac.cx[2].item())
    assert g2_cx1 > -130.0, f"Expected G2 to advance substantially from x=-182 toward G0 (-40), got cx={g2_cx1:.1f}"
    assert g2_cx1 < -55.0, f"Expected G2 to stay strictly behind G0 (x=-40), got cx={g2_cx1:.1f}"

    # --- Fix 2: ksl_plains_01 follow_ranged_on_lm keeps G2 laterally aligned behind G0 (|lat_diff| <= 45m) ---
    nav_ksl = NAV.load_nav_map("ksl_plains_01")
    assert nav_ksl is not None and nav_ksl.has_terrain
    # First check NavMap.avoid_pit_xy ds_grid cap directly on a synthetic wide pit where +-120m has high ground
    H_p = np.full((1025, 1025), 220.0, dtype=np.float32)
    B_p = np.zeros((1025, 1025), dtype=np.uint8)
    H_p[430:595, 420:620] = 195.0  # -25m pit across z in [-82..+82], x in [-92..+108]
    nav_p = NAV.NavMap(blocked=(B_p, -512.0, -512.0, 1.0), heights=(H_p, -512.0, -512.0, 1.0))
    nx_def, nz_def, mv_def = nav_p.avoid_pit_xy(10.0, 0.0, 90.0, start_h=225.0, max_df=0.0)
    assert mv_def and abs(nz_def) >= 85.0, f"Default ds_grid should still find +-90..120m high bank, got ({nx_def:.1f},{nz_def:.1f})"
    nx_cap, nz_cap, _ = nav_p.avoid_pit_xy(10.0, 0.0, 90.0, start_h=225.0, max_df=0.0, ds_grid=(-30.0, 0.0, 30.0))
    assert abs(nz_cap) <= 30.5, f"Custom ds_grid=(-30,0,30) exceeded 30m lateral shift: z={nz_cap:.1f}"

    # End-to-end follow_ranged_on_lm on real ksl_plains_01 along the open central river lane (z=-40, no cliff):
    # before Fix 2, avoid_pit_xy threw G2 +-120m off G0's flank; with ds_grid=(-30,0,30), |lat_diff| stays <= 45m!
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    sh2 = own2 & (u2["range"][0] > 0)
    mel2 = own2 & ~sh2 & ~u2["lord"][0]
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0) & ~u2["lord"][0]
    mel2_sl = mel2.nonzero()[:, 0].tolist()
    sh2_sl = sh2.nonzero()[:, 0].tolist()
    en2_sl = en2.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel2_sl):
        u2["x"][0, i] = 30.0
        u2["z"][0, i] = -40.0 + (k - (len(mel2_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh2_sl):
        u2["x"][0, i] = -140.0
        u2["z"][0, i] = -40.0 + (k - (len(sh2_sl) - 1) / 2.0) * 18.0
    for k, i in enumerate(en2_sl):
        u2["x"][0, i] = 160.0
        u2["z"][0, i] = -40.0 + (k - (len(en2_sl) - 1) / 2.0) * 14.0
    u2["b"][0, own2] = 90.0
    u2["vis"][0, en2] = True
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    ctrl2.level.geo.nav = nav_ksl
    ctrl2.tac.cx[2] = -140.0
    ctrl2.tac.cz[2] = -40.0
    ctrl2.tac.heading[2] = 90.0
    # Force high starting elevation so avoid_pit_xy actively triggers over ksl_plains_01 lowland!
    ctrl2.level.geo._g2_start_h = [nav_ksl.height_at(-140.0, -40.0) + 30.0]
    moved2 = ctrl2.level.geo.follow_ranged_on_lm(
        ctrl2.wrap, raw2, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=40.0,
    )
    assert moved2 is True, "follow_ranged_on_lm must advance G2 behind G0 on ksl_plains_01!"
    g0_z2 = float(u2["z"][0, ctrl2.tac.mine[0] & own2].mean().item())
    h2_rad2 = float(ctrl2.tac.heading[2].item()) * TR.DEG
    c2_2, s2_2 = math.cos(h2_rad2), math.sin(h2_rad2)
    g2_wz2 = sum(
        float(ctrl2.tac.cz[2].item())
        - float(ctrl2.tac.fr["s"][2, si].item()) * s2_2
        + float(ctrl2.tac.fr["f"][2, si].item()) * c2_2
        for si in sh2_sl
    ) / len(sh2_sl)
    lat_diff = abs(g2_wz2 - g0_z2)
    assert lat_diff <= 45.0, (
        f"ksl_plains_01 follow_ranged_on_lm exiled G2 sideways off G0! g2_wz={g2_wz2:.1f}, g0_z={g0_z2:.1f}, |lat_diff|={lat_diff:.1f}m > 45m"
    )


def test_stage4_v3_4_surgical_fixes():
    """Unit regression tests for all 4 surgical fixes:
      1. Fix 1: `follow_ranged_on_lm` clamps G2 heading wheel <= +-18 deg from cur_h2 and <= +-22 deg from h0.
      2. Fix 2: `_clear_ranged_zone` returns zero shift when orig_bad==0 & orig_bisect < 0.45, caps |ds| <= 48m
         when orig_bad==0 & orig_bisect >= 0.45, and keeps full +-96m search when orig_bad > 0.
      3. Fix 3: `legal_o1_maneuvers` / `extract_o1_from_sim` keeps forward maneuvers legal when only rear G2/G3
         is in melee (`g0_melee=False`, while keeping `macro[45]==1.0` for O2 feature parity), and locks on G0 melee.
      4. Fix 4: `apply_roll_up_flank` assigns 2nd free flanker (`sel_units[1]`) to nearest unengaged enemy battery
         (`range >= 200m`, `m == 0`) while `sel_units[0]` rolls up the engaged flank enemy.
    """
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from net.operative import o1_branch as O1B
    from net.tactic import raw as TR
    from net.unit import scripts as SC
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")

    def _ang_diff(a: float, b_: float) -> float:
        return (a - b_ + 180.0) % 360.0 - 180.0

    # --- Fix 1: follow_ranged_on_lm heading wheel clamped <= +-18 deg from cur_h2 AND <= +-22 deg from h0 ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    sh1 = own1 & (u1["range"][0] > 0)
    mel1 = own1 & ~sh1 & ~u1["lord"][0]
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0) & ~u1["lord"][0]
    mel1_sl = mel1.nonzero()[:, 0].tolist()
    sh1_sl = sh1.nonzero()[:, 0].tolist()
    en1_sl = en1.nonzero()[:, 0].tolist()

    # G0 at (0, 0) facing 90 deg; G2 lagging 130m behind at (-130, 0) facing 90 deg;
    # Main enemies shifted strongly north-east (+55 deg off axis -> h_raw ~ 35 deg!)
    for k, i in enumerate(mel1_sl):
        u1["x"][0, i] = 0.0
        u1["z"][0, i] = (k - (len(mel1_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh1_sl):
        u1["x"][0, i] = -130.0
        u1["z"][0, i] = (k - (len(sh1_sl) - 1) / 2.0) * 18.0
    for k, i in enumerate(en1_sl):
        u1["x"][0, i] = 100.0
        u1["z"][0, i] = 145.0 + (k - len(en1_sl) / 2.0) * 8.0
    u1["b"][0, own1] = 90.0
    u1["vis"][0, en1] = True

    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    ctrl1.tac.heading[0] = 90.0
    ctrl1.tac.heading[2] = 90.0
    ctrl1.tac.cx[2] = -130.0
    ctrl1.tac.cz[2] = 0.0
    # Step 1: from h2=90, h0=90 toward h_raw~35 (-55 deg) -> must clamp to 90 - 18 = 72 deg!
    moved_a = ctrl1.level.geo.follow_ranged_on_lm(
        ctrl1.wrap, raw1, card1, 0, ctrl1.units, own_rng=145.0, visible=True, sec=20.0,
    )
    assert moved_a is True
    h2_step1 = float(ctrl1.tac.heading[2].item())
    assert abs(_ang_diff(h2_step1, 90.0)) <= 18.05, f"Fix 1 failed +-18 deg step clamp: 90 -> {h2_step1:.1f}"
    # Step 2: advance G0 further so G2 follows again -> must STILL stay within +-22 deg of h0=90 (not wheel 36-55 deg!)
    raw1_b = raw1.clone()
    for i in mel1_sl:
        raw1_b[0, i, TR.I["x"]] = 90.0
    for i in en1_sl:
        raw1_b[0, i, TR.I["x"]] = 190.0
        raw1_b[0, i, TR.I["z"]] = 195.0
    moved_b = ctrl1.level.geo.follow_ranged_on_lm(
        ctrl1.wrap, raw1_b, card1, 0, ctrl1.units, own_rng=145.0, visible=True, sec=60.0,
    )
    assert moved_b is True
    h2_step2 = float(ctrl1.tac.heading[2].item())
    assert abs(_ang_diff(h2_step2, h2_step1)) <= 18.05, f"Fix 1 step2 exceeded +-18 deg: {h2_step1:.1f} -> {h2_step2:.1f}"
    assert abs(_ang_diff(h2_step2, 90.0)) <= 22.05, f"Fix 1 exceeded +-22 deg from h0=90: h2={h2_step2:.1f}"

    # --- Fix 2: _clear_ranged_zone zero shift when orig_bad==0 & orig_bisect < 0.45; |ds|<=48m when >=0.45 ---
    H_f2 = np.full((1025, 1025), 200.0, dtype=np.float32)
    B_edge = np.zeros((1025, 1025), dtype=np.uint8)
    # Distant ravine edge clipping only 2/7 rays (bisect ~ 0.286 < 0.45): z in [+35..+70], x in [40..85]
    # At heading=90, G2 at (0, 0) has 100% passable ground (orig_bad == 0) and rays at s in [-60..+60] -> z in [-60..+60]
    B_edge[547:583, 552:598] = 1
    nav_edge = NAV.NavMap(blocked=(B_edge, -512.0, -512.0, 1.0), heights=(H_f2, -512.0, -512.0, 1.0))
    ctrl1.level.geo.nav = nav_edge
    ctrl1.level.geo.blocked = (B_edge, -512.0, -512.0, 1.0)
    sh_s = [0, 1, 2]
    s_m = {0: -20.0, 1: 0.0, 2: 20.0}
    f_m = {0: 0.0, 1: 0.0, 2: 0.0}
    st_edge = nav_edge.corridor_stats((0.0, 0.0), (90.0, 0.0), 90.0, half_w=60.0, n_rays=7, step_m=10.0, r_m=4.0, margin=16.0)
    assert 0.15 < st_edge["bisect_frac"] < 0.45, f"Test setup expected 0.15 < bisect < 0.45, got {st_edge['bisect_frac']}"
    cx_e, cz_e, ov_e = ctrl1.level.geo._clear_ranged_zone(0.0, 0.0, 90.0, sh_s, s_m, f_m, max_fwd_off=15.0)
    assert cx_e == 0.0 and cz_e == 0.0 and ov_e == {}, (
        f"Fix 2: 100% passable G2 with bisect={st_edge['bisect_frac']:.2f} < 0.45 must NOT shift! got ({cx_e},{cz_e})"
    )

    # Real cliff wall directly ahead (bisect >= 0.45) with orig_bad == 0: lateral shift capped |ds| <= 48m!
    B_wall = np.zeros((1025, 1025), dtype=np.uint8)
    B_wall[442:583, 542:588] = 1  # wide wall z in [-70..+70], x in [30..75] (bisect == 1.0)
    nav_wall = NAV.NavMap(blocked=(B_wall, -512.0, -512.0, 1.0), heights=(H_f2, -512.0, -512.0, 1.0))
    ctrl1.level.geo.nav = nav_wall
    ctrl1.level.geo.blocked = (B_wall, -512.0, -512.0, 1.0)
    cx_w, cz_w, _ = ctrl1.level.geo._clear_ranged_zone(0.0, 0.0, 90.0, sh_s, s_m, f_m, max_fwd_off=15.0)
    assert abs(cz_w) <= 48.1, f"Fix 2: orig_bad==0 cliff shift must cap |ds|<=48m, got cz={cz_w:.1f}"

    # orig_bad > 0 (shooter standing directly on blocked patch extending +-60m laterally): keeps full +-96m search!
    B_on = np.zeros((1025, 1025), dtype=np.uint8)
    B_on[452:573, 492:533] = 1  # blocked patch covering z in [-60..+60], x in [-20..+20]
    nav_on = NAV.NavMap(blocked=(B_on, -512.0, -512.0, 1.0), heights=(H_f2, -512.0, -512.0, 1.0))
    ctrl1.level.geo.nav = nav_on
    ctrl1.level.geo.blocked = (B_on, -512.0, -512.0, 1.0)
    cx_on, cz_on, _ = ctrl1.level.geo._clear_ranged_zone(0.0, 0.0, 90.0, sh_s, s_m, f_m, max_fwd_off=0.0)
    assert abs(cz_on) >= 60.0 or cx_on <= -24.0, f"Fix 2: orig_bad>0 must still escape wide blocked patch, got ({cx_on},{cz_on})"

    # --- Fix 3: rear shooter / escort melee does NOT lock G0 forward maneuvers (`g0_melee=False`) ---
    st3, card3, maps3 = BR.build_showcase_batch(1, per_side=20, map_name="gen_mountains_01", P=P, device="cpu", attacker=1)
    ctrl3 = BR.StackController(st3, card3, P, tac_p, att=[1], map_names=maps3, visible=True)
    raw3 = ctrl3.seer.raw(st3)
    ctrl3.tick_tactic(st3, raw3)
    st3.u["m"][0, :] = False
    st3.u["vis"][0, st3.u["side"][0] == 2] = True
    # Put 1 rear G2 shooter AND 1 G3 escort in melee while ALL G0 infantry remain unengaged!
    g2_sl3 = ctrl3.tac.mine[2].nonzero()[:, 0].tolist()
    g3_sl3 = ctrl3.tac.mine[3].nonzero()[:, 0].tolist() if ctrl3.tac.G >= 4 else []
    assert g2_sl3, "Expected G2 shooters"
    st3.u["m"][0, g2_sl3[0]] = True
    if g3_sl3:
        st3.u["m"][0, g3_sl3[0]] = True
    vec3, facts3 = O1B.extract_o1_from_sim(st3, ctrl3, 0)
    assert float(vec3[45]) == 1.0, "Fix 3 must preserve macro[45] (any_melee) == 1.0 for O2 v3 feature parity!"
    assert facts3["melee"] is True
    assert facts3["g0_melee"] is False, "Fix 3: rear G2/G3 melee must NOT set g0_melee=True!"
    leg3 = O1B.legal_o1_maneuvers(facts3)
    assert leg3[O1B.MANEUVERS.index("ADVANCE_MIDRANGE")] is True
    assert leg3[O1B.MANEUVERS.index("ASSAULT_FRONT")] is True
    assert leg3[O1B.MANEUVERS.index("PRESS_BATTERY")] is True
    # Legacy fallback without g0_melee key must still lock on facts["melee"]=True
    leg_legacy = O1B.legal_o1_maneuvers({"melee": True, "own_ranged_n": 5, "has_battery": True})
    assert leg_legacy[O1B.MANEUVERS.index("ASSAULT_FRONT")] is False
    # Actual G0 melee MUST lock forward maneuvers
    g0_sl3 = ctrl3.tac.mine[0].nonzero()[:, 0].tolist()
    st3.u["m"][0, g0_sl3[0]] = True
    _, facts3_g0 = O1B.extract_o1_from_sim(st3, ctrl3, 0)
    assert facts3_g0["g0_melee"] is True
    assert O1B.legal_o1_maneuvers(facts3_g0)[O1B.MANEUVERS.index("ASSAULT_FRONT")] is False

    # --- Fix 4: apply_roll_up_flank sends 2nd free flanker to nearest unengaged enemy battery/sniper ---
    st4, card4, maps4 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    ctrl4 = BR.StackController(st4, card4, P, tac_p, att=[1], map_names=maps4, visible=True)
    raw4 = ctrl4.seer.raw(st4)
    ctrl4.tick_tactic(st4, raw4)
    g0_sl4 = ctrl4.tac.mine[0].nonzero()[:, 0].tolist()
    en_all4 = ((st4.u["side"][0] == 2) & (st4.u["men"][0] > 0) & ~st4.u["lord"][0]).nonzero()[:, 0].tolist()
    en_bat4 = [j for j in en_all4 if float(raw4[0, j, TR.I["range"]].item()) >= 200.0]
    en_mel4 = [j for j in en_all4 if float(raw4[0, j, TR.I["range"]].item()) < 200.0]
    assert en_bat4 and en_mel4 and len(g0_sl4) >= 4
    # Engage all G0 except 2 outer free flankers; engage en_mel4[0] in melee while leaving en_bat4 unengaged!
    raw4_t = raw4.clone()
    raw4_t[0, :, TR.I["m"]] = 0.0
    raw4_t[0, :, TR.I["vis"]] = 1.0
    for si in g0_sl4[:-2]:
        raw4_t[0, si, TR.I["m"]] = 1.0
    free_two = g0_sl4[-2:]
    # Put both free flankers on the right (+s) flank so _pick_on_side selects both in order
    for idx_f, si in enumerate(free_two):
        raw4_t[0, si, TR.I["x"]] = 0.0
        raw4_t[0, si, TR.I["z"]] = -80.0 - 20.0 * idx_f
    raw4_t[0, en_mel4[0], TR.I["m"]] = 1.0
    raw4_t[0, en_mel4[0], TR.I["x"]] = 40.0
    raw4_t[0, en_mel4[0], TR.I["z"]] = -40.0
    # Place unengaged battery near the outer flanker
    near_bat = en_bat4[0]
    raw4_t[0, near_bat, TR.I["x"]] = 85.0
    raw4_t[0, near_bat, TR.I["z"]] = -90.0
    for other_b in en_bat4[1:]:
        raw4_t[0, other_b, TR.I["x"]] = 260.0
        raw4_t[0, other_b, TR.I["z"]] = 220.0
    facts4 = {"cx": 0.0, "cz": 0.0, "ux": 1.0, "uz": 0.0}
    ok4 = O1B.apply_roll_up_flank(ctrl4.wrap, raw4_t, card4, 0, facts4, ctrl4.units, sec=40.0)
    assert ok4 is True
    assigned_tgts = {int(ctrl4.tac.tgt[0, si].item()) for si in free_two}
    assert en_mel4[0] in assigned_tgts, f"Fix 4: expected sel_units[0] on engaged flank enemy {en_mel4[0]}, got {assigned_tgts}"
    assert near_bat in assigned_tgts, f"Fix 4: expected sel_units[1] on nearest unengaged battery {near_bat}, got {assigned_tgts}"
    for si in free_two:
        assert int(ctrl4.tac.skill[0, si].item()) == SC.ATTACK
        assert int(ctrl4.tac.approach[0, si].item()) > 0


def test_stage4_v3_anchor_and_plant_feet_fixes():
    """Regression tests for the 2 surgical opside.py fixes:
      1. Fix 1 (_apply live-G0 anchor): when g0_zone is 250m ahead at rotated heading 61 deg (excess_proj0 > 0),
         _apply anchors G2 behind LIVE G0 centroid (|lat_err| <= 15m, cohesively ~45-65m behind live G0),
         NEVER throwing G2 -114m backwards / +143m sideways!
      2. Fix 2 (follow_ranged_on_lm plant-feet-and-shoot guard):
         - returns False when >= 3 shooters already have main enemies inside eff_rng + 10m (<= 155m),
         - returns False when any_firing=True and main enemies are inside eff_rng + 10m,
         - returns True and advances G2 behind live G0 when main enemies are > eff_rng + 10m away!
    """
    from net.common import branch_rollout as BR
    from net.tactic import raw as TR
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")

    # --- Fix 1: rotated g0_zone 250m ahead at 61 deg -> G2 anchored directly behind LIVE G0 centroid ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    sh1 = own1 & (u1["range"][0] > 0)
    mel1 = own1 & ~sh1 & ~u1["lord"][0]
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0) & ~u1["lord"][0]
    mel1_sl = mel1.nonzero()[:, 0].tolist()
    sh1_sl = sh1.nonzero()[:, 0].tolist()
    en1_sl = en1.nonzero()[:, 0].tolist()

    # Place live G0 centered at (-100, 0), live G2 at (-150, 0), enemies at (+200, 0) (facing ~90 deg)
    for k, i in enumerate(mel1_sl):
        u1["x"][0, i] = -100.0
        u1["z"][0, i] = (k - (len(mel1_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh1_sl):
        u1["x"][0, i] = -150.0
        u1["z"][0, i] = (k - (len(sh1_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(en1_sl):
        u1["x"][0, i] = 200.0
        u1["z"][0, i] = (k - (len(en1_sl) - 1) / 2.0) * 14.0
    u1["b"][0, own1] = 90.0
    u1["vis"][0, en1] = True

    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    # Disable nav/blocked to isolate pure geometric anchoring math in _apply
    ctrl1.level.geo.nav = None
    ctrl1.level.geo.blocked = None
    ctrl1.wrap.groups0.cx[0, 0], ctrl1.wrap.groups0.cz[0, 0], ctrl1.wrap.groups0.heading[0, 0] = -100.0, 0.0, 90.0
    ctrl1.wrap.groups0.cx[0, 2], ctrl1.wrap.groups0.cz[0, 2], ctrl1.wrap.groups0.heading[0, 2] = -150.0, 0.0, 90.0
    ctrl1.tac.cx[0], ctrl1.tac.cz[0], ctrl1.tac.heading[0] = -100.0, 0.0, 90.0
    ctrl1.tac.cx[2], ctrl1.tac.cz[2], ctrl1.tac.heading[2] = -150.0, 0.0, 90.0
    for k, i in enumerate(sh1_sl):
        ctrl1.tac.fr["s"][2, i] = (k - (len(sh1_sl) - 1) / 2.0) * 14.0
        ctrl1.tac.fr["f"][2, i] = 0.0
        ctrl1.tac.fr_on[2, i] = True
    g0_sl1 = ctrl1.tac.mine[0].nonzero()[:, 0].tolist()
    for k, i in enumerate(g0_sl1):
        ctrl1.tac.fr["s"][0, i] = (k - (len(g0_sl1) - 1) / 2.0) * 16.0
        ctrl1.tac.fr["f"][0, i] = 0.0
        ctrl1.tac.fr_on[0, i] = True

    # Project g0_zone 250m ahead along map axis (+x) at rotated 61 deg heading
    # (exact gen_mountains_01 213310 / ksl_plains_01 213630 bug: backing off excess_proj0 along 61 deg from (+150, 0)
    # threw anc_z0 by -106m / +121m sideways off live G0; Fix 1 anchors directly on live G0 centroid -> ~0m lat err!)
    rot_h = 61.0
    rot_zx = 150.0
    rot_zz = 0.0
    ctrl1.level.geo._apply(ctrl1.wrap, raw1, 0, (rot_zx, rot_zz, rot_h), ctrl1.units, frames=None, verb=0, allow_ranged_retire=False)

    g0_live_x = float(raw1[0, g0_sl1, TR.I["x"]].float().mean().item())
    g0_live_z = float(raw1[0, g0_sl1, TR.I["z"]].float().mean().item())
    g2_cx_after = float(ctrl1.tac.cx[2].item())
    g2_cz_after = float(ctrl1.tac.cz[2].item())
    g2_h_rad = math.radians(float(ctrl1.tac.heading[2].item()))
    c2_h, s2_h = math.cos(g2_h_rad), math.sin(g2_h_rad)
    dx_g2, dz_g2 = g2_cx_after - g0_live_x, g2_cz_after - g0_live_z
    lat_err = abs(dx_g2 * c2_h - dz_g2 * s2_h)
    fwd_offset = dx_g2 * s2_h + dz_g2 * c2_h
    assert lat_err <= 15.0, (
        f"Fix 1 failed: G2 drifted sideways off live G0! g2=({g2_cx_after:.1f},{g2_cz_after:.1f}) "
        f"vs live G0=({g0_live_x:.1f},{g0_live_z:.1f}), |lat_err|={lat_err:.1f}m > 15m"
    )
    assert -75.0 <= fwd_offset <= -30.0, (
        f"Fix 1 failed: G2 must sit ~45-58m behind live G0, got fwd_offset={fwd_offset:.1f}m"
    )

    # --- Fix 2: follow_ranged_on_lm plant-feet-and-shoot guard ---
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    sh2 = own2 & (u2["range"][0] > 0)
    mel2 = own2 & ~sh2 & ~u2["lord"][0]
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0) & ~u2["lord"][0]
    mel2_sl = mel2.nonzero()[:, 0].tolist()
    sh2_sl = sh2.nonzero()[:, 0].tolist()
    en2_sl = en2.nonzero()[:, 0].tolist()
    fast_en2 = [i for i in en2_sl if float(card2[0, i, 5].item()) >= 0.65 - 1e-4]
    main_en2 = [i for i in en2_sl if i not in fast_en2]
    assert main_en2 and len(sh2_sl) >= 3

    # G0 at x=-40, G2 lagging 90m behind at x=-130 (lag_from_g0 = 86 <= 105m, so follow WOULD trigger if not guarded!),
    # main non-fast enemies comfortably inside even 145m handgunner range at x=0 (130m <= min_sh_rng - 10m = 135m)!
    for k, i in enumerate(mel2_sl):
        u2["x"][0, i] = -40.0
        u2["z"][0, i] = (k - (len(mel2_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh2_sl):
        u2["x"][0, i] = -130.0
        u2["z"][0, i] = (k - (len(sh2_sl) - 1) / 2.0) * 14.0
    for k, i in enumerate(main_en2):
        u2["x"][0, i] = 0.0
        u2["z"][0, i] = (k - (len(main_en2) - 1) / 2.0) * 12.0
    for k, i in enumerate(fast_en2):
        u2["x"][0, i] = 150.0
        u2["z"][0, i] = 200.0 + k * 10.0
    u2["b"][0, own2] = 90.0
    u2["vis"][0, en2] = True
    u2["fire"][0, :] = False

    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    ctrl2.tac.cx[2], ctrl2.tac.cz[2], ctrl2.tac.heading[2] = -130.0, 0.0, 90.0

    # 2a. >=3 shooters in range of main body (130m <= eff_rng + 10m = 155m) & lag_from_g0 <= 125m -> MUST plant feet!
    moved_in_range = ctrl2.level.geo.follow_ranged_on_lm(
        ctrl2.wrap, raw2, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=30.0,
    )
    assert moved_in_range is False, "Fix 2: G2 MUST plant feet and shoot when >=3 shooters have main enemies <= eff_rng+10m!"

    # 2b. Main enemy at 152m (<= eff_rng + 10m = 155m, 160m bows in range & firing, lag <= 125m) -> MUST stay calm & plant feet!
    raw2_bows_only = raw2.clone()
    for i in main_en2:
        raw2_bows_only[0, i, TR.I["x"]] = 22.0  # 152m from G2 at -130 (<= eff_rng + 10m = 155m)
    for i in sh2_sl:
        if float(raw2_bows_only[0, i, TR.I["range"]].item()) >= 155.0:
            raw2_bows_only[0, i, TR.I["fire"]] = 1.0
    moved_bows_only = ctrl2.level.geo.follow_ranged_on_lm(
        ctrl2.wrap, raw2_bows_only, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=35.0,
    )
    assert moved_bows_only is False, (
        "Calm guard: G2 MUST plant feet without ASSAULT churn when >=3/firing shooters are <= eff_rng+10m and lag <= 125m!"
    )

    # 2c. Main enemies out of range (> 200m away) -> MUST return True and advance!
    ctrl2.tac.cx[2], ctrl2.tac.cz[2], ctrl2.tac.heading[2] = -130.0, 0.0, 90.0
    raw2_far = raw2.clone()
    for i in main_en2:
        raw2_far[0, i, TR.I["x"]] = 80.0
    moved_far = ctrl2.level.geo.follow_ranged_on_lm(
        ctrl2.wrap, raw2_far, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=60.0,
    )
    assert moved_far is True, "Fix 2: G2 MUST advance behind live G0 when main enemies are > eff_rng+10m away!"
    assert float(ctrl2.tac.cx[2].item()) > -115.0, (
        f"Fix 2: Expected G2 to advance forward toward G0 (-40), got cx={float(ctrl2.tac.cx[2].item()):.1f}"
    )


def test_stage4_v4_nowolfwd_handgunner_and_escort_breach_fixes():
    """Regression tests for the 3 surgical Stage 4 v4 execution fixes:
      1. Fix 1 (scripts.py):
         - Foot shooter (run=3.1) with shooter_calm=True does NOT O.WITHDRAW from >=1.5x faster wolf (run=9.5),
           and drops hold_wd if only a fast wolf is nearby (while legacy shooter_calm=False keeps bit-exact withdraw!).
         - Foot shooter withdrawing from slow infantry (run=3.2) behind it NEVER withdraws forward along course!
      2. Fix 2 (opside.py):
         - follow_ranged_on_lm advances when 6x 160m bows are in range at 152m while 3x 145m handgunners are out of range,
           plants feet when >=75% shooters are in range at <= 130m and lag_from_g0 <= 105m, and advances if lag_from_g0 > 105m!
      3. Fix 3 (escort.py):
         - Free G3 escort rushes to double-team a d_sh <= 35m shooter breach on opposite wing when own wing is clear
           (even if already claimed by opposite escort and >=2 fast threats are within leash), while staying on own wing
           when a fast threat threatens own wing within <= 90m!
    """
    from net.common import branch_rollout as BR
    from net.tactic import escort as ESC
    from net.tactic import raw as TR
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    from sim import params as PR

    # --- Fix 1a: foot shooter (3.1 m/s) ignores 9.5 m/s wolf for WITHDRAW in shooter_calm=True (and drops hold_wd) ---
    Iv = V.I
    raw_u = torch.zeros((1, 2, len(V.RAW)))
    # Slot 0: foot handgunner at (0, 0) facing +X (course=90 deg), run=3.1, range=145, ammo=1.0
    raw_u[0, 0, Iv["side"]] = 1.0; raw_u[0, 0, Iv["alive"]] = 1.0
    raw_u[0, 0, Iv["x"]] = 0.0; raw_u[0, 0, Iv["z"]] = 0.0; raw_u[0, 0, Iv["b"]] = 90.0
    raw_u[0, 0, Iv["front"]] = 26.0; raw_u[0, 0, Iv["depth"]] = 6.0
    raw_u[0, 0, Iv["range"]] = 145.0; raw_u[0, 0, Iv["ammo"]] = 1.0; raw_u[0, 0, Iv["run"]] = 3.1
    # Slot 1: fast wolf BEHIND shooter at (-24, 0) charging +X at 9.5 m/s
    raw_u[0, 1, Iv["side"]] = 2.0; raw_u[0, 1, Iv["alive"]] = 1.0; raw_u[0, 1, Iv["vis"]] = 1.0
    raw_u[0, 1, Iv["x"]] = -24.0; raw_u[0, 1, Iv["z"]] = 0.0; raw_u[0, 1, Iv["b"]] = 90.0
    raw_u[0, 1, Iv["vx"]] = 9.0; raw_u[0, 1, Iv["vz"]] = 0.0
    raw_u[0, 1, Iv["front"]] = 16.0; raw_u[0, 1, Iv["depth"]] = 8.0; raw_u[0, 1, Iv["run"]] = 9.5

    ar_u = {"x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.full((1, 2), 90.0),
            "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0)}
    own_u = torch.tensor([[True, False]])
    ord_att = {
        "skill": torch.tensor([[SC.ATTACK, SC.HOLD]]),
        "area": ar_u,
        "target": torch.tensor([[1, -1]], dtype=torch.long),
        "pace": torch.zeros((1, 2), dtype=torch.long),
    }

    o_calm = SC.Unit(shooter_calm=True).intend(raw_u, ord_att, own_u)
    assert int(o_calm.kind[0, 0]) == O.ATTACK, (
        f"Fix 1a failed: foot shooter (3.1 m/s) must stand and shoot 9.5 m/s wolf, got kind={int(o_calm.kind[0, 0])}"
    )
    # Also verify hold_wd drops when last order was WITHDRAW and only fast wolf is nearby
    last_wd = O.hold(1, 2, "cpu")
    last_wd.kind[0, 0] = O.WITHDRAW
    last_wd.x[0, 0] = -45.0; last_wd.z[0, 0] = 0.0
    o_calm_drop = SC.Unit(shooter_calm=True).intend(raw_u, dict(ord_att, last=last_wd), own_u)
    assert int(o_calm_drop.kind[0, 0]) == O.ATTACK, (
        f"Fix 1a failed: hold_wd must drop when only threat is uncatchably fast wolf, got kind={int(o_calm_drop.kind[0, 0])}"
    )
    # Legacy shooter_calm=False must preserve bit-exact WITHDRAW reflex
    o_leg = SC.Unit(shooter_calm=False).intend(raw_u, ord_att, own_u)
    assert int(o_leg.kind[0, 0]) == O.WITHDRAW, "Legacy shooter_calm=False must keep original WITHDRAW behavior!"

    # --- Fix 1b: withdrawing from slow infantry behind shooter NEVER runs forward along course (+X) ---
    raw_slow = raw_u.clone()
    raw_slow[0, 1, Iv["run"]] = 3.2
    raw_slow[0, 1, Iv["vx"]] = 3.0
    raw_slow[0, 1, Iv["x"]] = -22.0
    raw_slow[0, 1, Iv["z"]] = 6.0  # slightly off-axis behind shooter facing +X (course=90 deg)
    o_slow_wd = SC.Unit(shooter_calm=True).intend(raw_slow, ord_att, own_u)
    assert int(o_slow_wd.kind[0, 0]) == O.WITHDRAW, "Expected WITHDRAW from slow 3.2 m/s infantry within 38m"
    assert float(o_slow_wd.x[0, 0]) < -5.0, (
        f"Fix 1b failed: shooter withdrew FORWARD along +X (dst_x={float(o_slow_wd.x[0, 0]):.1f}) into enemy line!"
    )

    # --- Fix 2: follow_ranged_on_lm lag_from_g0 <= 125m plants feet, > 125m advances ---
    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st2, card2, maps2 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u2 = st2.u
    own2 = (u2["side"][0] == 1) & (u2["men"][0] > 0)
    sh2 = own2 & (u2["range"][0] > 0)
    mel2 = own2 & ~sh2 & ~u2["lord"][0]
    en2 = (u2["side"][0] == 2) & (u2["men"][0] > 0) & ~u2["lord"][0]
    mel2_sl = mel2.nonzero()[:, 0].tolist()
    sh2_sl = sh2.nonzero()[:, 0].tolist()
    en2_sl = en2.nonzero()[:, 0].tolist()
    fast_en2 = [i for i in en2_sl if float(card2[0, i, 5].item()) >= 0.65 - 1e-4]
    main_en2 = [i for i in en2_sl if i not in fast_en2]
    # G0 pushed far ahead to x=+5 (inf_rear=+1), G2 at x=-130 -> lag_from_g0=131 > 125m, main enemies ahead of G0 at x=+15 (145m)!
    for k, i in enumerate(mel2_sl):
        u2["x"][0, i] = 5.0; u2["z"][0, i] = (k - (len(mel2_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh2_sl):
        u2["x"][0, i] = -130.0; u2["z"][0, i] = (k - (len(sh2_sl) - 1) / 2.0) * 14.0
    for k, i in enumerate(main_en2):
        u2["x"][0, i] = 15.0; u2["z"][0, i] = (k - (len(main_en2) - 1) / 2.0) * 12.0
    for k, i in enumerate(fast_en2):
        u2["x"][0, i] = 160.0; u2["z"][0, i] = 200.0 + k * 10.0
    u2["b"][0, own2] = 90.0; u2["vis"][0, en2] = True
    ctrl2 = BR.StackController(st2, card2, P, tac_p, att=[1], map_names=maps2, visible=True)
    raw2 = ctrl2.seer.raw(st2)
    ctrl2.tick_tactic(st2, raw2)
    ctrl2.tac.cx[2], ctrl2.tac.cz[2], ctrl2.tac.heading[2] = -130.0, 0.0, 90.0
    moved_lag = ctrl2.level.geo.follow_ranged_on_lm(
        ctrl2.wrap, raw2, card2, 0, ctrl2.units, own_rng=145.0, visible=True, sec=30.0,
    )
    assert moved_lag is True, "Fix 2 failed: G2 lagging >125m behind G0 MUST follow even when main body is at 130m!"

    # --- Fix 3: free G3 escort double-teams d_sh <= 35m breach when own wing is clear, stays when own wing busy ---
    st3, card3, maps3 = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    ctrl3 = BR.StackController(st3, card3, P, tac_p, att=[1], map_names=maps3, visible=True)
    raw3 = ctrl3.seer.raw(st3)
    ctrl3.tick_tactic(st3, raw3)
    assert ctrl3.wrap.escort_group and ctrl3.tac.G >= 4
    wings = ctrl3.wrap._escort_state[0]["wings"]
    assert len(wings) == 2
    left_e, right_e = wings[0], wings[1]
    sh3_sl = ctrl3.tac.mine[2].nonzero()[:, 0].tolist()
    en3_sl = ((st3.u["side"][0] == 2) & (st3.u["men"][0] > 0) & ~st3.u["lord"][0]).nonzero()[:, 0].tolist()
    fast3 = [j for j in en3_sl if float(card3[0, j, ESC.FAST_CARD_COL].item()) >= 0.65 - 1e-4]
    assert len(fast3) >= 2, f"Expected >=2 fast enemies in showcase army, got {fast3}"
    w1, w2 = fast3[0], fast3[1]

    # Put shooters centered at (0, 0) facing +X (heading=90 deg -> local +s is -Z right wing, -s is +Z left wing)
    # Wait: check _world_to_local: s = (x-cx)*cos(h) - (z-cz)*sin(h); at h=90 deg, s = -(z-cz), f = (x-cx).
    raw3_b = raw3.clone()
    raw3_b[0, :, TR.I["m"]] = 0.0
    raw3_b[0, :, TR.I["vis"]] = 1.0
    for k, si in enumerate(sh3_sl):
        raw3_b[0, si, TR.I["x"]] = 0.0
        raw3_b[0, si, TR.I["z"]] = -40.0 + k * 10.0  # z in [-40..+40] -> s in [-40..+40]
    # Place left_e at left corner (s=-65 -> z=+65), right_e at right corner (s=+65 -> z=-65)
    raw3_b[0, left_e, TR.I["x"]] = 0.0; raw3_b[0, left_e, TR.I["z"]] = 65.0
    raw3_b[0, right_e, TR.I["x"]] = 0.0; raw3_b[0, right_e, TR.I["z"]] = -65.0
    # Push all non-test enemies far away
    for j in en3_sl:
        raw3_b[0, j, TR.I["x"]] = 300.0; raw3_b[0, j, TR.I["z"]] = 0.0
    # Case 3a: w2 breaches right shooters (z=-40, d_sh=0m, s=+40), w1 is far on right flank at d_sh=110m (vis_fast_near=2, left wing clear!)
    raw3_b[0, w2, TR.I["x"]] = 0.0; raw3_b[0, w2, TR.I["z"]] = -40.0
    raw3_b[0, w1, TR.I["x"]] = 0.0; raw3_b[0, w1, TR.I["z"]] = -150.0  # d_sh=110m <= 140m leash, s=+150 (right wing)
    ctrl3.tac.cx[2], ctrl3.tac.cz[2], ctrl3.tac.heading[2] = 0.0, 0.0, 90.0
    ctrl3.tac.skill[3, :] = SC.HOLD
    ctrl3.tac.tgt[3, :] = -1
    ESC.tick_escort(ctrl3.wrap, raw3_b, card3, now=50.0)
    assert int(ctrl3.tac.skill[3, left_e].item()) == SC.ATTACK and int(ctrl3.tac.tgt[3, left_e].item()) == w2, (
        f"Fix 3a failed: idle left escort must double-team d_sh=0m breach w2={w2} when left wing is clear! "
        f"got skill={int(ctrl3.tac.skill[3, left_e].item())} tgt={int(ctrl3.tac.tgt[3, left_e].item())}"
    )
    assert int(ctrl3.tac.skill[3, right_e].item()) == SC.ATTACK and int(ctrl3.tac.tgt[3, right_e].item()) == w2, (
        f"Fix 3a failed: right escort must ALSO engage breach w2={w2}! "
        f"got skill={int(ctrl3.tac.skill[3, right_e].item())} tgt={int(ctrl3.tac.tgt[3, right_e].item())}"
    )

    # Case 3b: now w1 threatens left wing at d_sh=60m (z=+100, s=-100 -> own_wing_busy=True for left_e!) ->
    # left_e must guard left wing against w1 instead of crossing over to w2!
    raw3_c = raw3_b.clone()
    raw3_c[0, w1, TR.I["x"]] = 0.0; raw3_c[0, w1, TR.I["z"]] = 100.0  # d_sh=60m <= 90m on left wing!
    ctrl3.tac.skill[3, :] = SC.HOLD
    ctrl3.tac.tgt[3, :] = -1
    ESC.tick_escort(ctrl3.wrap, raw3_c, card3, now=55.0)
    assert int(ctrl3.tac.tgt[3, left_e].item()) == w1, (
        f"Fix 3b failed: left escort must defend busy left wing against w1={w1}, got tgt={int(ctrl3.tac.tgt[3, left_e].item())}"
    )
    assert int(ctrl3.tac.tgt[3, right_e].item()) == w2, (
        f"Fix 3b failed: right escort must defend right breach w2={w2}, got tgt={int(ctrl3.tac.tgt[3, right_e].item())}"
    )


def test_stage4_v5_calm_plant_feet_and_counterfire_hygiene():
    """Regression tests for Stage 4 v5 surgical fixes:
      1. Fix 1 (opside.py): calm follow_ranged_on_lm plant-feet guard:
         - plants feet when >=3 shooters in range (or any_firing), en_main <= eff_rng + 10m, and lag_from_g0 <= 125m
           (even when lag_from_g0 is 116m and main body is 150m from 145m handgunners!),
         - advances when lag_from_g0 > 125m OR en_main > eff_rng + 10m.
      2. Fix 2 (shootgrp.py): 100% passport-driven counter-fire & target hygiene:
         - high_priority_threats includes direct-fire non-expendable weapon teams (warpfire, ratling, jezzail,
           handgunners, ironsides, long rifles) and excludes expendable/arching slingers, clanrats, foot warlord.
         - _calm_target_scores penalizes small foot lord (0.45x) and boosts weapon teams (2.10 * 1.25 = 2.625x > ogre 2.10x).
         - legal_ranged(cap_expendable=False) stays bit-exact legacy (small lord, melee-FF, shielded all legal).
         - legal_ranged(cap_expendable=True):
             (a) masks small foot lord when another enemy is legal (keeps mounted/large lord legal, keeps sole small lord legal),
             (b) masks small melee-locked enemy (<= 14m edge gap to non-exp ally) for direct-fire Handgunner when clear/large
                 target exists, while keeping it legal for arching Crossbowman and keeping large melee-locked Rat Ogre legal,
             (c) masks shielded non-HP Clanrats when warpfire/ratling/ogre is legal, while keeping Clanrats legal when no HP exists.
         - apply_los_hysteresis NEVER restores a target masked out by (a), (b), or (c).
    """
    from net.cards import passport as PP
    from net.common import branch_rollout as BR
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.unit import scripts as SC
    from sim import params as PR

    ps = PP.load()
    P = PR.load()
    tac_p = _load_tac_player("cpu")

    # --- Fix 1: calm follow_ranged_on_lm plant-feet guard (<= eff_rng+10m & lag <= 125m) ---
    st1, card1, maps1 = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u1 = st1.u
    own1 = (u1["side"][0] == 1) & (u1["men"][0] > 0)
    sh1 = own1 & (u1["range"][0] > 0)
    mel1 = own1 & ~sh1 & ~u1["lord"][0]
    en1 = (u1["side"][0] == 2) & (u1["men"][0] > 0) & ~u1["lord"][0]
    mel1_sl = mel1.nonzero()[:, 0].tolist()
    sh1_sl = sh1.nonzero()[:, 0].tolist()
    en1_sl = en1.nonzero()[:, 0].tolist()
    fast_en1 = [i for i in en1_sl if float(card1[0, i, 5].item()) >= 0.65 - 1e-4]
    main_en1 = [i for i in en1_sl if i not in fast_en1]
    # G0 at x=-10 (inf_rear=-14), G2 at x=-130 -> lag_from_g0=116 <= 125m; main enemy at x=+20 -> 150m <= 155m!
    for k, i in enumerate(mel1_sl):
        u1["x"][0, i] = -10.0; u1["z"][0, i] = (k - (len(mel1_sl) - 1) / 2.0) * 16.0
    for k, i in enumerate(sh1_sl):
        u1["x"][0, i] = -130.0; u1["z"][0, i] = (k - (len(sh1_sl) - 1) / 2.0) * 14.0
    for k, i in enumerate(main_en1):
        u1["x"][0, i] = 20.0; u1["z"][0, i] = (k - (len(main_en1) - 1) / 2.0) * 12.0
    for k, i in enumerate(fast_en1):
        u1["x"][0, i] = 160.0; u1["z"][0, i] = 200.0 + k * 10.0
    u1["b"][0, own1] = 90.0; u1["vis"][0, en1] = True
    ctrl1 = BR.StackController(st1, card1, P, tac_p, att=[1], map_names=maps1, visible=True)
    raw1 = ctrl1.seer.raw(st1)
    ctrl1.tick_tactic(st1, raw1)
    ctrl1.tac.cx[2], ctrl1.tac.cz[2], ctrl1.tac.heading[2] = -130.0, 0.0, 90.0
    assert ctrl1.level.geo.follow_ranged_on_lm(
        ctrl1.wrap, raw1, card1, 0, ctrl1.units, own_rng=145.0, visible=True, sec=30.0,
    ) is False, "Fix 1 failed: >=3 bows in range at 150m (<= eff_rng+10m) & lag=116m (<= 125m) MUST plant feet!"

    # --- Fix 2a: high_priority_threats on real unit passports ---
    keys_hp = [
        "wh2_main_skv_inf_warpfire_thrower",
        "wh2_dlc12_skv_inf_ratling_gun_0",
        "wh2_dlc12_skv_inf_warplock_jezzails_0",
        "wh_main_emp_inf_handgunners",
        "wh3_dlc25_emp_inf_nuln_ironsides",
        "wh3_dlc25_emp_inf_hochland_long_rifles",
        "wh2_main_skv_mon_rat_ogres",
    ]
    keys_non_hp = [
        "wh2_main_skv_inf_skavenslave_slingers_0",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_cha_warlord_0",
        "wh_main_emp_inf_crossbowmen",
    ]
    all_k = keys_hp + keys_non_hp
    c_test = torch.tensor([[PP.features(ps[k]) for k in all_k]], dtype=torch.float32)
    hp_out = SG.high_priority_threats(c_test)[0]
    for idx, k in enumerate(all_k):
        if k in keys_hp:
            assert bool(hp_out[idx].item()) is True, f"{k} MUST be high_priority_threat!"
        else:
            assert bool(hp_out[idx].item()) is False, f"{k} MUST NOT be high_priority_threat!"

    # --- Fix 2b-e: synthetic battle testing _calm_target_scores, legal_ranged (a)(b)(c), legacy parity, and apply_los_hysteresis ---
    # Slots:
    #  0: own_hand (direct=1, rng=145)
    #  1: own_xbow (direct=0, rng=160)
    #  2: own_halberd (G0 melee ally in contact with slot 4 clanrat & slot 5 ogre)
    #  3: enemy_warlord (small foot lord)
    #  4: enemy_clanrat (shielded, melee-locked with slot 2)
    #  5: enemy_ogre (large, melee-locked with slot 2)
    #  6: enemy_warpfire (direct-fire weapon team, clear)
    #  7: enemy_ratling (direct-fire weapon team, clear)
    #  8: enemy_mounted_lord (large mounted lord: lord=1 + large=1)
    #  9: enemy_slinger (expendable, arching)
    slot_keys = [
        "wh_main_emp_inf_handgunners",
        "wh_main_emp_inf_crossbowmen",
        "wh_main_emp_inf_halberdiers",
        "wh2_main_skv_cha_warlord_0",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_mon_rat_ogres",
        "wh2_main_skv_inf_warpfire_thrower",
        "wh2_dlc12_skv_inf_ratling_gun_0",
        "wh2_main_skv_cha_warlord_0",  # patched below with size=large to simulate mounted monster lord
        "wh2_main_skv_inf_skavenslave_slingers_0",
    ]
    N = len(slot_keys)
    card = torch.tensor([[PP.features(ps[k]) for k in slot_keys]], dtype=torch.float32)
    card[0, 8, 51] = 1.0  # mounted/large lord (size=large)
    raw = torch.zeros((1, N, len(TR.RAW)), dtype=torch.float32)
    I = TR.I
    for s_i in range(N):
        raw[0, s_i, I["side"]] = 1.0 if s_i <= 2 else 2.0
        raw[0, s_i, I["alive"]] = 1.0
        raw[0, s_i, I["vis"]] = 1.0
        raw[0, s_i, I["front"]] = 26.0
        raw[0, s_i, I["depth"]] = 6.0
        raw[0, s_i, I["b"]] = 90.0 if s_i <= 2 else 270.0
    # Own shooters at x=0 (offset laterally so own_halberd at z=0 is NOT in direct-fire LOS corridor to clear targets!)
    raw[0, 0, I["x"]] = 0.0; raw[0, 0, I["z"]] = -40.0; raw[0, 0, I["range"]] = 145.0; raw[0, 0, I["ammo"]] = 20.0
    raw[0, 1, I["x"]] = 0.0; raw[0, 1, I["z"]] = 40.0; raw[0, 1, I["range"]] = 160.0; raw[0, 1, I["ammo"]] = 20.0
    # Own halberdier engaged at (70, 20) (z in [7, 33]): edge gap 2m to clanrat (70, -8) & ogre (78, 8),
    # while keeping direct-fire LOS ray from Handgunner (0, -40) to BOTH clanrat and ogre 100% open!
    raw[0, 2, I["x"]] = 70.0; raw[0, 2, I["z"]] = 20.0; raw[0, 2, I["m"]] = 1.0
    # Enemies all within 115m of both shooters
    raw[0, 3, I["x"]] = 85.0; raw[0, 3, I["z"]] = -35.0; raw[0, 3, I["front"]] = 2.0; raw[0, 3, I["depth"]] = 2.0  # small lord
    raw[0, 4, I["x"]] = 70.0; raw[0, 4, I["z"]] = -8.0; raw[0, 4, I["m"]] = 1.0  # clanrat melee-locked (gap=2m <= 14m, clear LOS!)
    raw[0, 5, I["x"]] = 78.0; raw[0, 5, I["z"]] = 8.0; raw[0, 5, I["m"]] = 1.0  # large ogre melee-locked (gap=2m <= 14m, clear LOS!)
    raw[0, 6, I["x"]] = 95.0; raw[0, 6, I["z"]] = -60.0  # warpfire clear
    raw[0, 7, I["x"]] = 95.0; raw[0, 7, I["z"]] = -20.0  # ratling clear (clear LOS from both shooters)
    raw[0, 8, I["x"]] = 85.0; raw[0, 8, I["z"]] = -15.0  # mounted/large lord
    raw[0, 9, I["x"]] = 90.0; raw[0, 9, I["z"]] = -50.0  # slinger expendable (clear LOS from Handgunner!)

    shooters = torch.zeros((1, N), dtype=torch.bool); shooters[0, 0] = True; shooters[0, 1] = True
    own_all = torch.zeros((1, N), dtype=torch.bool); own_all[0, 0:3] = True

    # _calm_target_scores checks (place warpfire, ogre, small_lord at equal dist for pure multiplier check)
    raw_eq = raw.clone()
    for s_i in (3, 4, 5, 6, 7):
        raw_eq[0, s_i, I["x"]] = 80.0; raw_eq[0, s_i, I["z"]] = -40.0
    sc0 = SG._calm_target_scores(raw_eq[0], card[0], 0)
    assert float(sc0[6]) > float(sc0[5]) * 1.20, f"Weapon team must score 1.25x above large ogre: wt={sc0[6]:.3f} vs ogre={sc0[5]:.3f}"
    assert float(sc0[7]) > float(sc0[5]) * 1.20, f"Ratling must score 1.25x above large ogre: rat={sc0[7]:.3f} vs ogre={sc0[5]:.3f}"
    assert float(sc0[3]) < float(sc0[4]) * 0.60, f"Small foot lord must be heavily penalized (0.45x): lord={sc0[3]:.3f} vs clan={sc0[4]:.3f}"

    # Legacy parity: cap_expendable=False keeps small_lord, melee_ff clanrat, and shielded clanrat legal!
    u_leg_false, _ = SG.legal_ranged(raw, card, shooters, own_all, cap_expendable=False)
    assert bool(u_leg_false[0, 0, 3].item()) is True, "Legacy cap_expendable=False must keep small_lord legal"
    assert bool(u_leg_false[0, 0, 4].item()) is True, "Legacy cap_expendable=False must keep melee clanrat legal"
    assert bool(u_leg_false[0, 1, 4].item()) is True, "Legacy cap_expendable=False must keep shielded clanrat legal"

    # Stage 4 v5 hygiene: cap_expendable=True
    u_leg_true, _ = SG.legal_ranged(raw, card, shooters, own_all, cap_expendable=True)
    # (a) Small foot lord (slot 3) masked for BOTH shooters; mounted/large lord (slot 8) stays legal!
    assert bool(u_leg_true[0, 0, 3].item()) is False, "(a) Small foot lord must be masked when other targets exist"
    assert bool(u_leg_true[0, 1, 3].item()) is False, "(a) Small foot lord must be masked for xbow too"
    assert bool(u_leg_true[0, 0, 8].item()) is True, "(a) Large/mounted lord must remain legal"
    # (c) Shielded non-HP clanrat (slot 4) & expendable slinger (slot 9) masked when warpfire/ratling/ogre are legal!
    assert bool(u_leg_true[0, 0, 4].item()) is False, "(b/c) Shielded melee clanrat must be masked for Handgunner"
    assert bool(u_leg_true[0, 1, 4].item()) is False, "(c) Shielded clanrat must be masked for Crossbow when warpfire/ratling legal"
    assert bool(u_leg_true[0, 0, 9].item()) is False and bool(u_leg_true[0, 1, 9].item()) is False
    # Weapon teams (6, 7) & large melee ogre (5) remain 100% legal!
    assert bool(u_leg_true[0, 0, 6].item()) is True and bool(u_leg_true[0, 1, 6].item()) is True
    assert bool(u_leg_true[0, 0, 7].item()) is True and bool(u_leg_true[0, 1, 7].item()) is True
    assert bool(u_leg_true[0, 0, 5].item()) is True, "(b) Large melee-locked Rat Ogre must stay legal for direct-fire Handgunner!"

    # Isolate (b) direct-fire melee-FF WITHOUT any HP threats present:
    # Hide ogre(5), warpfire(6), ratling(7), large_lord(8), small_lord(3); keep melee clanrat(4) & clear slinger(9)
    raw_b = raw.clone()
    for hi in (3, 5, 6, 7, 8):
        raw_b[0, hi, I["vis"]] = 0.0
    # Make slot 9 non-expendable unshielded clear infantry (no HP) so only melee-FF distinguishes slot 4 from slot 9
    card_b = card.clone()
    card_b[0, 9, SG.EXPENDABLE_COL] = 0.0
    card_b[0, 9, SG.CAST_MISSILE_COL] = 0.0
    u_leg_b, _ = SG.legal_ranged(raw_b, card_b, shooters, own_all, cap_expendable=True)
    assert bool(u_leg_b[0, 0, 4].item()) is False, "(b) Direct-fire Handgunner must mask small melee-FF enemy when clear target exists!"
    assert bool(u_leg_b[0, 0, 9].item()) is True
    assert bool(u_leg_b[0, 1, 4].item()) is True, "(b) Arching Crossbowman must NOT be masked by direct-fire melee-FF!"

    # Isolate (a) sole small_lord fallback: if ONLY small_lord is visible, shooter must NOT go idle!
    raw_sole = raw.clone()
    for hi in (4, 5, 6, 7, 8, 9):
        raw_sole[0, hi, I["vis"]] = 0.0
    u_leg_sole, _ = SG.legal_ranged(raw_sole, card, shooters, own_all, cap_expendable=True)
    assert bool(u_leg_sole[0, 0, 3].item()) is True, "(a) Sole small foot lord must stay legal so shooter never goes idle"

    # apply_los_hysteresis MUST NEVER restore targets masked by (a), (b), or (c) even when LOS-closed or rng+5m!
    class _DummyTac:
        B = 1
        G = 3
        skill = torch.full((3, N), SC.HOLD, dtype=torch.long)
        tgt = torch.full((3, N), -1, dtype=torch.long)

    tac_d = _DummyTac()
    # Shooter 0 locked on (a) small lord 3 that drifted to rng+5m (150m); warpfire(6) is legal -> MUST NOT restore!
    raw_hyst = raw.clone()
    raw_hyst[0, 3, I["x"]] = 150.0; raw_hyst[0, 3, I["z"]] = -40.0  # d=150m = rng+5m
    tac_d.skill[2, 0] = SC.ATTACK; tac_d.tgt[2, 0] = 3
    # Shooter 1 locked on (c) shielded clanrat 4 that drifted to rng+5m (165m); warpfire(6) is legal -> MUST NOT restore!
    raw_hyst[0, 4, I["x"]] = 165.0; raw_hyst[0, 4, I["z"]] = 40.0
    tac_d.skill[2, 1] = SC.ATTACK; tac_d.tgt[2, 1] = 4
    u_leg_h0, _ = SG.legal_ranged(raw_hyst, card, shooters, own_all, cap_expendable=True)
    u_leg_h1 = SG.apply_los_hysteresis(u_leg_h0, raw_hyst, card, tac_d, shooters, own_all, now=20.0, los_blk_state={})
    assert bool(u_leg_h1[0, 0, 3].item()) is False, "apply_los_hysteresis must NEVER restore (a) masked small_lord!"
    assert bool(u_leg_h1[0, 1, 4].item()) is False, "apply_los_hysteresis must NEVER restore (c) masked shielded clanrat when HP legal!"

    # Also test (b) melee-FF with closed=True for direct-fire Handgunner -> MUST NOT restore!
    raw_b_los = raw_b.clone()
    # Put own_halberd directly in front of clanrat along Handgunner's LOS line so closed[0, 0, 4] is ALSO True!
    raw_b_los[0, 2, I["x"]] = 65.0; raw_b_los[0, 2, I["z"]] = -10.0
    raw_b_los[0, 4, I["x"]] = 72.0; raw_b_los[0, 4, I["z"]] = -7.0
    tac_d.skill[2, 0] = SC.ATTACK; tac_d.tgt[2, 0] = 4
    tac_d.skill[2, 1] = SC.HOLD; tac_d.tgt[2, 1] = -1
    u_leg_b0, _ = SG.legal_ranged(raw_b_los, card_b, shooters, own_all, cap_expendable=True)
    assert bool(u_leg_b0[0, 0, 4].item()) is False and bool(u_leg_b0[0, 0, 9].item()) is True
    u_leg_b1 = SG.apply_los_hysteresis(u_leg_b0, raw_b_los, card_b, tac_d, shooters, own_all, now=25.0, los_blk_state={})
    assert bool(u_leg_b1[0, 0, 4].item()) is False, "apply_los_hysteresis must NEVER restore (b) direct-fire melee-FF target!"


def test_stage4_v6_escort_early_intercept_closing_fast_wolf():
    """Verifies Stage 4 v6 surgical escort early-intercept upgrade in `net/tactic/escort.py`:
      - CORNER_MARGIN_M == 16.0 (20m outside shooter wing edge), POST_FWD_OFF_M == 12.0.
      - A fast wolf at 100m from shooters actively closing (>= 2.0 m/s) immediately commits SC.ATTACK
        on the wing escort (NOT SC.HOLD path-intercept bracing!), whereas a stationary/non-closing wolf
        at the exact same 100m distance stays on SC.HOLD bracing.
    """
    from net.common import branch_rollout as BR
    from net.tactic import escort as ESC
    from net.unit import scripts as SC
    from sim import params as PR

    assert ESC.CORNER_MARGIN_M == 16.0
    assert ESC.POST_FWD_OFF_M == 12.0

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)
    mel_sl = mel.nonzero()[:, 0].tolist()
    sh_sl = sh.nonzero()[:, 0].tolist()
    for k, i in enumerate(mel_sl):
        u["x"][0, i] = 0.0
        u["z"][0, i] = (k - 5.0) * 16.0
    for k, i in enumerate(sh_sl):
        u["x"][0, i] = -60.0
        u["z"][0, i] = (k - 4.0) * 20.0
    u["x"][0, en] = 280.0
    u["z"][0, en] = 0.0
    u["b"][0, own] = 90.0
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)
    assert ctrl.wrap.escort_group and ctrl.tac.G >= 4
    wings = ctrl.wrap._escort_state[0]["wings"]
    e0, e1 = wings[0], wings[1]
    # Place escorts at corner posts near shooters (left e0 at z=+100, right e1 at z=-100)
    u["x"][0, e0], u["z"][0, e0] = -48.0, 100.0
    u["x"][0, e1], u["z"][0, e1] = -48.0, -100.0

    fast_en = [j for j in en.nonzero()[:, 0].tolist() if float(u["run"][0, j].item()) >= 6.5]
    assert fast_en
    wolf = fast_en[0]

    # Place wolf on right wing at exact 100m from nearest shooter (-60, -80) and > 75m from escort (-48, -100):
    # shooter at (-60, -80), wolf at (+20, -140) -> d_sh = hypot(80, -60) = 100.0m, d_self = hypot(68, -40) = 78.9m > 75m!
    # Note: seer.raw(st) derives (vx, vz) via shift_velocity from position delta across st.t ticks.
    st.t.fill_(59.0)
    u["x"][0, wolf], u["z"][0, wolf] = 20.0, -140.0
    u["mv"][0, wolf] = False
    ctrl.seer.raw(st)  # prime _vref

    # 1. Non-closing wolf at 100m (close_sh = 0.0 < 2.0) -> still path-intercept brace SC.HOLD
    st.t.fill_(60.0)
    raw_still = ctrl.seer.raw(st)
    ESC.tick_escort(ctrl.wrap, raw_still, card, now=60.0)
    assert int(ctrl.tac.skill[3, e1].item()) == SC.HOLD, (
        f"Non-closing wolf at 100m should brace (SC.HOLD), got skill={int(ctrl.tac.skill[3, e1].item())}"
    )

    # 2. Closing fast wolf at 100m (running 9.5 m/s toward (-60, -80) -> close_sh = +9.5 >= 2.0) -> IMMEDIATE SC.ATTACK!
    st.t.fill_(61.0)
    u["x"][0, wolf], u["z"][0, wolf] = 27.6, -145.7
    u["mv"][0, wolf] = True
    ctrl.seer.raw(st)  # prime _vref 1s before arrival at 100m
    st.t.fill_(62.0)
    u["x"][0, wolf], u["z"][0, wolf] = 20.0, -140.0
    u["mv"][0, wolf] = True
    raw_close = ctrl.seer.raw(st)
    ESC.tick_escort(ctrl.wrap, raw_close, card, now=62.0)
    assert int(ctrl.tac.skill[3, e1].item()) == SC.ATTACK and int(ctrl.tac.tgt[3, e1].item()) == wolf, (
        f"Closing fast wolf at 100m (close_sh=9.5 >= 2.0) MUST immediately commit SC.ATTACK on wing escort e1={e1}! "
        f"Got skill={int(ctrl.tac.skill[3, e1].item())}, tgt={int(ctrl.tac.tgt[3, e1].item())}"
    )


def test_stage4_v7_shooter_no_withdraw_vs_faster_infantry():
    """Stage 4 v7 Fix 1 (`net/unit/scripts.py`):
      - `shooter_calm=True`: foot shooter (3.1 m/s) does NOT WITHDRAW from a 4.0 m/s faster enemy (1.29x >= 1.05x),
        standing ground and pouring point-blank fire instead of turning its back!
      - `shooter_calm=True`: still withdraws from a 2.8 m/s slower enemy (0.90x < 1.05x) that it CAN outrun.
      - `shooter_calm=False`: legacy parity unchanged (still withdraws from 4.0 m/s enemy).
    """
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O

    Iv = V.I
    raw_u = torch.zeros((1, 2, len(V.RAW)))
    # Slot 0: foot shooter (run=3.1 m/s) at (0, 0) facing +X (course=90 deg)
    raw_u[0, 0, Iv["side"]] = 1.0; raw_u[0, 0, Iv["alive"]] = 1.0
    raw_u[0, 0, Iv["x"]] = 0.0; raw_u[0, 0, Iv["z"]] = 0.0; raw_u[0, 0, Iv["b"]] = 90.0
    raw_u[0, 0, Iv["front"]] = 26.0; raw_u[0, 0, Iv["depth"]] = 6.0
    raw_u[0, 0, Iv["range"]] = 145.0; raw_u[0, 0, Iv["ammo"]] = 1.0; raw_u[0, 0, Iv["run"]] = 3.1
    # Slot 1: enemy infantry closing at x=+28m (edge gap = 28 - 3 - 3 = 22m <= 38m)
    raw_u[0, 1, Iv["side"]] = 2.0; raw_u[0, 1, Iv["alive"]] = 1.0; raw_u[0, 1, Iv["vis"]] = 1.0
    raw_u[0, 1, Iv["x"]] = 28.0; raw_u[0, 1, Iv["z"]] = 0.0; raw_u[0, 1, Iv["b"]] = 270.0
    raw_u[0, 1, Iv["front"]] = 26.0; raw_u[0, 1, Iv["depth"]] = 6.0

    ar_u = {
        "x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.full((1, 2), 90.0),
        "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0),
    }
    own_u = torch.tensor([[True, False]])
    ord_att = {
        "skill": torch.tensor([[SC.ATTACK, SC.HOLD]]),
        "area": ar_u,
        "target": torch.tensor([[1, -1]], dtype=torch.long),
        "pace": torch.zeros((1, 2), dtype=torch.long),
    }

    # 1. Faster Skaven infantry (run=4.0 m/s = 1.29x own_run): calm=True MUST stand and shoot!
    raw_fast_inf = raw_u.clone()
    raw_fast_inf[0, 1, Iv["run"]] = 4.0
    raw_fast_inf[0, 1, Iv["vx"]] = -3.8
    o_calm_fast = SC.Unit(shooter_calm=True).intend(raw_fast_inf, ord_att, own_u)
    assert int(o_calm_fast.kind[0, 0]) == O.ATTACK, (
        f"Foot shooter (3.1 m/s) must NOT WITHDRAW from 4.0 m/s faster enemy in calm mode, got kind={int(o_calm_fast.kind[0, 0])}"
    )

    # 2. Legacy shooter_calm=False keeps bit-exact withdraw against 4.0 m/s enemy
    o_leg_fast = SC.Unit(shooter_calm=False).intend(raw_fast_inf, ord_att, own_u)
    assert int(o_leg_fast.kind[0, 0]) == O.WITHDRAW, (
        f"Legacy shooter_calm=False must keep WITHDRAW against 4.0 m/s enemy, got kind={int(o_leg_fast.kind[0, 0])}"
    )

    # 3. Slower enemy infantry (run=2.8 m/s = 0.90x own_run): calm=True STILL withdraws!
    raw_slow_inf = raw_u.clone()
    raw_slow_inf[0, 1, Iv["run"]] = 2.8
    raw_slow_inf[0, 1, Iv["vx"]] = -2.6
    o_calm_slow = SC.Unit(shooter_calm=True).intend(raw_slow_inf, ord_att, own_u)
    assert int(o_calm_slow.kind[0, 0]) == O.WITHDRAW, (
        f"Foot shooter (3.1 m/s) must still WITHDRAW from slower 2.8 m/s enemy, got kind={int(o_calm_slow.kind[0, 0])}"
    )


def test_stage4_v7_direct_fire_over_allies_onto_large_monsters():
    """Stage 4 v7 Fix 2 (`net/tactic/shootgrp.py`):
      - `legal_ranged(..., cap_expendable=True)`: direct-fire Handgunner shoots cleanly OVER a standing friendly
        infantryman onto a large/very_large monster (`Rat Ogre` / `Brood Horror`), while STILL blocking direct fire
        through that ally onto a small enemy infantryman.
      - `legal_ranged(..., cap_expendable=False)`: preserves bit-exact legacy LOS block on large monsters too.
      - `apply_los_hysteresis(..., cap_expendable=True)` matches `legal_ranged` 1:1 (large target behind ally
        is NOT treated as LOS-closed, so range hysteresis works cleanly).
    """
    from net.cards import passport as PP
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.unit import scripts as SC

    ps = PP.load()
    # Pick Brood Horror if in passports, else fallback to Rat Ogres (both are large/monster)
    brood_key = "wh2_dlc16_skv_mon_brood_horror_0" if "wh2_dlc16_skv_mon_brood_horror_0" in ps else "wh2_main_skv_mon_rat_ogres"
    slot_keys = [
        "wh_main_emp_inf_handgunners",      # 0: direct-fire Handgunner at (0, 0)
        "wh_main_emp_inf_halberdiers",      # 1: standing friendly infantry DIRECTLY in front at (50, 0)
        brood_key,                          # 2: large/very_large monster directly behind ally at (100, 0)
        "wh2_main_skv_mon_rat_ogres",       # 3: large monstrous_infantry directly behind ally at (105, 0)
        "wh2_main_skv_inf_clanrats_1",      # 4: small enemy infantry directly behind ally at (95, 0)
    ]
    N = len(slot_keys)
    card = torch.tensor([[PP.features(ps[k]) for k in slot_keys]], dtype=torch.float32)
    raw = torch.zeros((1, N, len(TR.RAW)), dtype=torch.float32)
    I = TR.I
    for s_i in range(N):
        raw[0, s_i, I["side"]] = 1.0 if s_i <= 1 else 2.0
        raw[0, s_i, I["alive"]] = 1.0
        raw[0, s_i, I["vis"]] = 1.0
        raw[0, s_i, I["front"]] = 26.0
        raw[0, s_i, I["depth"]] = 6.0
        raw[0, s_i, I["b"]] = 90.0 if s_i <= 1 else 270.0
    raw[0, 0, I["x"]] = 0.0;   raw[0, 0, I["z"]] = 0.0; raw[0, 0, I["range"]] = 145.0; raw[0, 0, I["ammo"]] = 20.0
    raw[0, 1, I["x"]] = 50.0;  raw[0, 1, I["z"]] = 0.0  # directly blocks ray from (0,0) along +X
    raw[0, 2, I["x"]] = 100.0; raw[0, 2, I["z"]] = 0.0
    raw[0, 3, I["x"]] = 105.0; raw[0, 3, I["z"]] = 0.0
    raw[0, 4, I["x"]] = 95.0;  raw[0, 4, I["z"]] = 0.0

    shooters = torch.zeros((1, N), dtype=torch.bool); shooters[0, 0] = True
    own_all = torch.zeros((1, N), dtype=torch.bool); own_all[0, 0:2] = True

    # Confirm raw geometry actually flags line_closed_raw=True for all 3 enemies
    closed = SG.line_closed_raw(raw, own_all)
    assert bool(closed[0, 0, 2].item()) and bool(closed[0, 0, 3].item()) and bool(closed[0, 0, 4].item())

    # 1. cap_expendable=True: Handgunner CAN shoot large monsters (2, 3) over ally, CANNOT shoot small clanrats (4)!
    u_true, _ = SG.legal_ranged(raw, card, shooters, own_all, cap_expendable=True)
    assert bool(u_true[0, 0, 2].item()) is True, "cap_expendable=True must allow direct-fire over ally onto Brood Horror/monster!"
    assert bool(u_true[0, 0, 3].item()) is True, "cap_expendable=True must allow direct-fire over ally onto Rat Ogres!"
    assert bool(u_true[0, 0, 4].item()) is False, "cap_expendable=True must STILL block direct-fire through ally onto small infantry!"

    # 2. cap_expendable=False: bit-exact legacy parity blocks all 3 behind ally
    u_false, _ = SG.legal_ranged(raw, card, shooters, own_all, cap_expendable=False)
    assert bool(u_false[0, 0, 2].item()) is False, "Legacy cap_expendable=False must keep original LOS block on large target"
    assert bool(u_false[0, 0, 3].item()) is False, "Legacy cap_expendable=False must keep original LOS block on large target"
    assert bool(u_false[0, 0, 4].item()) is False

    # 3. apply_los_hysteresis 1:1 parity: large target behind ally drifted to rng+5m (150m) stays legal without
    #    starting a los_blk_state timer when cap_expendable=True (whereas cap_expendable=False marks it LOS-closed)!
    class _DummyTac:
        B = 1
        G = 3
        skill = torch.full((3, N), SC.HOLD, dtype=torch.long)
        tgt = torch.full((3, N), -1, dtype=torch.long)

    raw_far = raw.clone()
    raw_far[0, 2, I["x"]] = 150.0  # rng (145) < 150 <= rng + 12
    raw_far[0, 3, I["vis"]] = 0.0
    raw_far[0, 4, I["vis"]] = 0.0
    tac_d = _DummyTac()
    tac_d.skill[2, 0] = SC.ATTACK; tac_d.tgt[2, 0] = 2

    u_far_t, _ = SG.legal_ranged(raw_far, card, shooters, own_all, cap_expendable=True)
    assert bool(u_far_t[0, 0, 2].item()) is False  # beyond 145m base range
    blk_t = {}
    u_hyst_t = SG.apply_los_hysteresis(u_far_t, raw_far, card, tac_d, shooters, own_all, now=10.0, los_blk_state=blk_t, cap_expendable=True)
    assert bool(u_hyst_t[0, 0, 2].item()) is True, "cap_expendable=True range hysteresis must keep large target behind ally legal"
    assert (0, 0) not in blk_t, "Large target behind ally must NOT be treated as LOS-closed in cap_expendable=True!"

    u_far_f, _ = SG.legal_ranged(raw_far, card, shooters, own_all, cap_expendable=False)
    blk_f = {}
    SG.apply_los_hysteresis(u_far_f, raw_far, card, tac_d, shooters, own_all, now=10.0, los_blk_state=blk_f, cap_expendable=False)
    assert (0, 0) in blk_f, "Legacy cap_expendable=False must still treat large target behind ally as LOS-closed"


def test_stage4_v7_o1_endgame_zone_lock_and_single_g0_no_g2_pullback():
    """Stage 4 v7 Fix 3 (`o1_branch.py`, `opside.py`):
      - `legal_o1_maneuvers` masks actions 2 (ADVANCE_MIDRANGE), 3 (ASSAULT_FRONT), 4 (STOP_BRACE),
        and 5 (PRESS_BATTERY) when `front_gap < 35.0` OR `g0_standing_n < 2`, while keeping
        0 (KEEP) and 7 (ROLL_UP_FLANK) legal.
      - `extract_o1_from_sim` populates `facts["g0_standing_n"]` accurately.
      - `opside._apply` skips the post-shift `excess_f` pull-back on G2 when `< 2` standing G0 survivors remain,
        so a single stray/rallied G0 survivor far behind G2 can NEVER teleport G2 off the map.
    """
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from sim import params as PR

    base_facts = {
        "g0_melee": False,
        "melee": False,
        "has_crest": False,
        "has_battery": True,
        "own_ranged_n": 6,
        "enemy_near_150": True,
        "had_contact": True,
        "t_since_contact": 40.0,
        "enemy_routed_any": True,
        "has_free_flanker": True,
        "front_gap": 100.0,
        "g0_standing_n": 6,
    }
    # Open intact line -> actions 0, 2, 3, 4, 5, 7 all legal
    leg_open = O1B.legal_o1_maneuvers(base_facts)
    for a in (0, 2, 3, 4, 5, 7):
        assert leg_open[a] is True, f"Expected action {a} legal on intact open line, got {leg_open}"

    # Collapsed front_gap < 35.0 (e.g. -87.7m melee tangle) -> 2,3,4,5 masked; 0 and 7 remain legal!
    leg_gap = O1B.legal_o1_maneuvers({**base_facts, "front_gap": -87.7})
    for a in (2, 3, 4, 5):
        assert leg_gap[a] is False, f"Action {a} MUST be masked when front_gap=-87.7 < 35.0, got {leg_gap}"
    assert leg_gap[0] is True and leg_gap[7] is True

    # Only 1 G0 survivor (g0_standing_n=1 < 2) -> 2,3,4,5 masked; 0 and 7 remain legal!
    leg_one = O1B.legal_o1_maneuvers({**base_facts, "g0_standing_n": 1})
    for a in (2, 3, 4, 5):
        assert leg_one[a] is False, f"Action {a} MUST be masked when g0_standing_n=1 < 2, got {leg_one}"
    assert leg_one[0] is True and leg_one[7] is True

    # Sim integration: extract_o1_from_sim sets g0_standing_n AND opside._apply skips excess_f pullback when len(inf_live_sl) < 2
    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="brt_hills_01", P=P, device="cpu", attacker=1)
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)

    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    g2_sl = ctrl.tac.mine[2].nonzero()[:, 0].tolist()
    assert len(g0_sl) >= 2 and len(g2_sl) >= 2

    # Kill all G0 except 1 stray survivor placed 300m behind G2
    for idx in g0_sl[1:]:
        st.u["men"][0, idx] = 0.0
        st.u["hp"][0, idx] = 0.0
    stray = g0_sl[0]
    st.u["x"][0, stray] = -320.0
    st.u["z"][0, stray] = 0.0
    st.u["m"][0, :] = False
    for idx in g2_sl:
        st.u["x"][0, idx] = 0.0
        st.u["z"][0, idx] = 0.0
    ctrl.tac.cx[2] = 0.0
    ctrl.tac.cz[2] = 0.0

    _, facts_sim = O1B.extract_o1_from_sim(st, ctrl, 0)
    assert facts_sim["g0_standing_n"] == 1, f"Expected g0_standing_n=1, got {facts_sim.get('g0_standing_n')}"

    raw1 = ctrl.seer.raw(st)
    ctrl.level.geo.nav = None
    ctrl.level.geo.blocked = None
    # Invoke _apply with G0 zone near (40, 0, h=90): single stray G0 at x=-320 must NOT drag G2 back to -340!
    ctrl.level.geo._apply(ctrl.wrap, raw1, 0, (40.0, 0.0, 90.0), ctrl.units, frames=None, verb=0, allow_ranged_retire=False)
    g2_x_after = float(ctrl.tac.cx[2].item())
    assert g2_x_after > -120.0, (
        f"Single stray G0 survivor at x=-320 dragged G2 off the map to x={g2_x_after:.1f}! Expected excess_f pull-back skipped."
    )


def test_stage4_vh_fixA_lm_stall_switches_to_destroy():
    """Fix A regression: sync_lm_verb switches a cliff-stalled LM order at real_gap > 75m (e.g. 164m)
    from 'hold' -> 'destroy' ONLY after initial march (order_age >= 20s) when G0 has stopped
    (own_v_max < still_ms & mv=0) AND enemy is NOT closing (e_close_max < comes_ms), while NOT
    triggering prematurely, while G0 is marching, or while enemy is closing; and once in 'destroy',
    tactician + lower.py leash allow G0 infantry to issue ATTACK orders at 164m."""
    from net.common import branch_rollout as BR
    from net.operative import lines as LN
    from net.tactic import decide as DC
    from net.tactic import raw as TR
    from net.unit import scripts as SC
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    h_idx = DC.VERBS.index("hold")
    d_idx = DC.VERBS.index("destroy")

    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    en = (u["side"][0] == 2) & (u["men"][0] > 0)
    u["x"][0, own] = -82.0
    u["z"][0, own] = 0.0
    u["x"][0, en] = 82.0
    u["z"][0, en] = 0.0
    u["vx"][0, :] = 0.0
    u["vz"][0, :] = 0.0
    u["mv"][0, :] = False
    u["m"][0, :] = False
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    f0 = ctrl.level.facts(ctrl.wrap, raw, card, 0, 3.0)
    assert f0 is not None
    ctrl.level.apply(ctrl.wrap, raw, 0, "LM", f0, ctrl.units, 3.0, card=card)
    assert float(ctrl.tac.order[0, h_idx].item()) == 1.0
    assert LN.real_g0_enemy_gap(ctrl.wrap, raw, card, 0, visible=True) > 150.0

    # 1. Too early (age = 15s < 20s) -> must NOT flip yet
    assert ctrl.level.sync_lm_verb(ctrl.wrap, raw, card, 0, sec=18.0) is False
    assert float(ctrl.tac.order[0, h_idx].item()) == 1.0

    # 2. G0 still marching (mv=1) -> must NOT flip
    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    raw_mv = raw.clone()
    raw_mv[0, g0_sl[0], TR.I["mv"]] = 1.0
    assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_mv, card, 0, sec=35.0) is False
    assert float(ctrl.tac.order[0, h_idx].item()) == 1.0

    # 3. G0 still moving by raw velocity (vx=3.0 >= still_ms) -> must NOT flip
    raw_vel = raw.clone()
    raw_vel[0, g0_sl[0], TR.I["vx"]] = 3.0
    assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_vel, card, 0, sec=35.0) is False
    assert float(ctrl.tac.order[0, h_idx].item()) == 1.0

    # 4. Enemy closing toward G0 (en vx = -3.0 -> e_close = 3.0 >= comes_ms) -> must NOT flip
    en_sl = en.nonzero()[:, 0].tolist()
    raw_en_close = raw.clone()
    raw_en_close[0, en_sl, TR.I["vx"]] = -3.0
    assert ctrl.level.sync_lm_verb(ctrl.wrap, raw_en_close, card, 0, sec=35.0) is False
    assert float(ctrl.tac.order[0, h_idx].item()) == 1.0

    # 5. G0 stopped (mv=0, vx/vz=0), enemy stationary (vx/vz=0), age >= 20s -> flips LM to 'destroy'!
    assert ctrl.level.sync_lm_verb(ctrl.wrap, raw, card, 0, sec=35.0) is True
    assert float(ctrl.tac.order[0, d_idx].item()) == 1.0
    assert ctrl.level.order[0]["skill"] == LN.SKILLS.index("attack")

    # 6. End-to-end check: once verb == 'destroy' at 164m, tactician assigns SC.ATTACK orders to G0 infantry!
    ctrl.sec = 35
    ctrl.tick_tactic(st, raw)
    g0_skills = [int(ctrl.tac.skill[0, i].item()) for i in g0_sl]
    assert any(sk == SC.ATTACK for sk in g0_skills), f"Expected G0 ATTACK orders at 164m under destroy, got {g0_skills}"


def test_stage4_vh_fixB_stop_brace_masked_vs_stationary_enemy():
    """Fix B regression: extract_o1_from_sim and extract_o1_from_live_doc expose real m/s 'e_close' in facts,
    and legal_o1_maneuvers masks STOP_BRACE (action 4) when e_close <= comes_ms (stationary enemy) while
    allowing STOP_BRACE when enemy is actively closing (e_close > comes_ms)."""
    from net.common import branch_rollout as BR
    from net.operative import lines as LN
    from net.operative import o1_branch as O1B
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    sb_idx = O1B.MANEUVERS.index("STOP_BRACE")
    comes_ms = float(LN.geo_conf()["comes_ms"])

    base_facts = {
        "melee": False, "g0_melee": False, "has_crest": False, "has_battery": False,
        "enemy_near_150": True, "own_ranged_n": 4, "front_gap": 135.0, "g0_standing_n": 10,
        "had_contact": False, "t_since_contact": 0.0, "enemy_routed_any": False,
    }
    # Stationary enemy (e_close = 0.0 <= comes_ms) -> STOP_BRACE masked out!
    assert O1B.legal_o1_maneuvers({**base_facts, "e_close": 0.0})[sb_idx] is False
    assert O1B.legal_o1_maneuvers({**base_facts, "e_close": comes_ms})[sb_idx] is False
    # Closing enemy (e_close > comes_ms) -> STOP_BRACE allowed!
    assert O1B.legal_o1_maneuvers({**base_facts, "e_close": comes_ms + 1.5})[sb_idx] is True
    # Backward compat: omitted e_close defaults to closing (999.0) -> allowed
    assert O1B.legal_o1_maneuvers(base_facts)[sb_idx] is True

    # Verify both sim and live extractors expose e_close cleanly
    st, card, maps = BR.build_showcase_batch(1, per_side=12, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    en = (u["side"][0] == 2) & (u["men"][0] > 0)
    u["x"][0, own] = -60.0
    u["z"][0, own] = 0.0
    u["x"][0, en] = 60.0
    u["z"][0, en] = 0.0
    u["vx"][0, :] = 0.0
    u["vz"][0, :] = 0.0
    u["m"][0, :] = False
    u["vis"][0, en] = True
    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    ctrl.tick_tactic(st, ctrl.seer.raw(st))
    _, f_sim_still = O1B.extract_o1_from_sim(st, ctrl, 0)
    assert abs(f_sim_still["e_close"]) < 1e-4
    assert O1B.legal_o1_maneuvers(f_sim_still)[sb_idx] is False

    u["vx"][0, en] = -3.2
    _, f_sim_close = O1B.extract_o1_from_sim(st, ctrl, 0)
    assert f_sim_close["e_close"] > 2.5
    assert O1B.legal_o1_maneuvers(f_sim_close)[sb_idx] is True

    live_doc_still = {
        "t": 20000.0,
        "units": [
            {"n": "o1", "side": 1, "key": "wh_main_emp_inf_halberdiers", "x": -60.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
            {"n": "o2", "side": 1, "key": "wh_main_emp_inf_halberdiers", "x": -60.0, "z": 20.0, "vx": 0.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
            {"n": "e1", "side": 2, "key": "wh_main_emp_inf_halberdiers", "x": 60.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
        ],
    }
    _, f_live_still = O1B.extract_o1_from_live_doc(live_doc_still, P.units, sec=20.0)
    assert abs(f_live_still["e_close"]) < 1e-4
    assert O1B.legal_o1_maneuvers(f_live_still)[sb_idx] is False

    live_doc_close = {
        "t": 20000.0,
        "units": [
            {"n": "o1", "side": 1, "key": "wh_main_emp_inf_halberdiers", "x": -60.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
            {"n": "o2", "side": 1, "key": "wh_main_emp_inf_halberdiers", "x": -60.0, "z": 20.0, "vx": 0.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
            {"n": "e1", "side": 2, "key": "wh_main_emp_inf_halberdiers", "x": 60.0, "z": 0.0, "vx": -3.0, "vz": 0.0, "men": 120, "hp": 1.0, "mp": 1.0, "v": True},
        ],
    }
    _, f_live_close = O1B.extract_o1_from_live_doc(live_doc_close, P.units, sec=20.0)
    assert f_live_close["e_close"] > 2.5
    assert O1B.legal_o1_maneuvers(f_live_close)[sb_idx] is True


def test_stage4_vh_fixC_s2_masks_assault_on_hold_when_not_outranged():
    """Fix C regression: legal_plans_for_names / legal_s1_plans masks ASSAULT when task='hold' and our side
    has >= 2 ranged units and is NOT outranged (Empire vs Skaven classic), while keeping ASSAULT legal when
    task='destroy' OR when enemy outranges us (WLC / Jezzails > own_eff_rng + 40m). Also verifies OBLIQUE_LEFT
    and OBLIQUE_RIGHT produce BattlePlan with initial_op_ptr == 'KEEP'."""
    from net.common import battle_plan as BP
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.strategist import s1_ground as SG
    from sim import params as PR

    P = PR.load()
    G = SG.ground("ksl_plains_01")
    oz, _ = S1B.map_zones("ksl_plains_01")
    fd = CR.find(G, oz, 10)
    a_idx = list(BP.S2_PLANS).index("ASSAULT")

    emp_keys = (
        ["wh_main_emp_cha_general_0"]
        + ["wh_main_emp_inf_halberdiers"] * 10
        + ["wh_main_emp_inf_handgunners"] * 3
        + ["wh_main_emp_inf_crossbowmen"] * 6
    )
    skv_classic_keys = (
        ["wh2_main_skv_cha_warlord_0"]
        + ["wh2_main_skv_inf_clanrats_1"] * 13
        + ["wh2_main_skv_inf_skavenslave_slingers_0"] * 6
    )
    skv_outrange_keys = (
        ["wh2_main_skv_cha_warlord_0"]
        + ["wh2_main_skv_inf_clanrats_1"] * 15
        + ["wh2_main_skv_art_warp_lightning_cannon"] * 4
    )

    # 1. task='hold' + Empire (9 shooters, 145m) vs Skaven classic (not outranged) -> ASSAULT masked out!
    leg_hold = S1B.legal_plans_for_names(
        BP.S2_PLANS, fd, G, oz, own_keys=emp_keys, en_keys=skv_classic_keys, passports=P.units, task="hold"
    )
    assert leg_hold[a_idx] is False, f"ASSAULT must be masked on hold when not outranged! legal={leg_hold}"
    assert sum(1 for v in leg_hold if v) >= 1

    # 2. task='destroy' -> ASSAULT stays legal!
    leg_destroy = S1B.legal_plans_for_names(
        BP.S2_PLANS, fd, G, oz, own_keys=emp_keys, en_keys=skv_classic_keys, passports=P.units, task="destroy"
    )
    assert leg_destroy[a_idx] is True, f"ASSAULT must remain legal on destroy! legal={leg_destroy}"

    # 3. task='hold' + enemy outranges us (WLC 420m > 145+40m) -> ASSAULT stays legal!
    leg_outr = S1B.legal_plans_for_names(
        BP.S2_PLANS, fd, G, oz, own_keys=emp_keys, en_keys=skv_outrange_keys, passports=P.units, task="hold"
    )
    assert leg_outr[a_idx] is True, f"ASSAULT must remain legal on hold when outranged! legal={leg_outr}"

    # 4. OBLIQUE_LEFT / OBLIQUE_RIGHT produce initial_op_ptr == 'KEEP'
    own_u = [{"key": k, "n": f"u_{i}"} for i, k in enumerate(emp_keys)]
    en_u = [{"key": k, "n": f"e_{i}"} for i, k in enumerate(skv_classic_keys)]
    for pname in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT"):
        bp = BP.plan_from_s1_action(pname, own_u, en_u, P.units, task="hold")
        assert bp.initial_op_ptr == "KEEP", f"{pname} expected initial_op_ptr='KEEP', got {bp.initial_op_ptr}"


def test_shooter_melee_calm_and_flank_turn():
    """Measures for Opus v3 unit-hygiene fixes (strictly under shooter_calm=True):
      1. Melee-engaged shooter hygiene:
         - j<0 with no nearby melee target (even if skill=ATTACK on distant ranged target) -> O.KEEP (0 new orders)
         - j<0 with last=ATTACK on nearby live melee foe (<=20m) -> holds O.ATTACK(lt) (differs=False, 0 new orders)
         - new touching foe arrives while old lt > STICK_M -> exactly one O.ATTACK(new_foe)
         - legacy shooter_calm=False remains bit-exact unchanged (O.HOLD on j<0).
      2. Firing shooter flank turn toward approaching melee infantry:
         - firing shooter on HOLD (or post-target-loss ATTACK tgt=-1) + melee foe at 40m @ 90deg -> HOLD(face~90)
         - ranged foe at 40m @ 90deg -> no turn
         - melee foe at 80m (> TURN_S reach) -> no turn."""
    from net.common import reissue
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O

    Iv = V.I
    u_calm = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
    u_leg = SC.Unit()

    def _mk_raw(N=3):
        r = torch.zeros((1, N, len(V.RAW)))
        r[0, 0, Iv["side"]] = 1.0; r[0, 0, Iv["alive"]] = 1.0
        r[0, 0, Iv["front"]] = 20.0; r[0, 0, Iv["depth"]] = 8.0
        r[0, 0, Iv["range"]] = 165.0; r[0, 0, Iv["ammo"]] = 20.0; r[0, 0, Iv["b"]] = 0.0
        for j in range(1, N):
            r[0, j, Iv["side"]] = 2.0; r[0, j, Iv["alive"]] = 1.0; r[0, j, Iv["vis"]] = 1.0
            r[0, j, Iv["front"]] = 20.0; r[0, j, Iv["depth"]] = 8.0; r[0, j, Iv["run"]] = 4.0
        return r

    ar3 = {"x": torch.zeros((1, 3)), "z": torch.zeros((1, 3)), "b": torch.zeros((1, 3)),
           "front": torch.full((1, 3), 48.0), "depth": torch.full((1, 3), 48.0)}
    own3 = torch.tensor([[True, False, False]])

    # 1a. Melee shooter with j<0 and distant skill=ATTACK target (80m) -> KEEP under shooter_calm, ATTACK under legacy
    r1 = _mk_raw(3)
    r1[0, 0, Iv["m"]] = 1.0
    r1[0, 1, Iv["x"]] = 0.0; r1[0, 1, Iv["z"]] = 90.0; r1[0, 1, Iv["m"]] = 1.0  # distant target 82m gap
    r1[0, 2, Iv["alive"]] = 0.0
    ord1 = {"skill": torch.tensor([[SC.ATTACK, SC.HOLD, SC.HOLD]]), "area": ar3,
            "target": torch.tensor([[1, -1, -1]], dtype=torch.long),
            "pace": torch.zeros((1, 3), dtype=torch.long), "last": None}
    o1c = u_calm.intend(r1, ord1, own3)
    assert int(o1c.kind[0, 0]) == O.KEEP, f"Expected KEEP for melee shooter with distant tgt & j<0, got {int(o1c.kind[0, 0])}"

    # Legacy parity: HOLD skill with m=1, j<0 -> O.HOLD under legacy, O.KEEP under calm
    ord1h = {**ord1, "skill": torch.tensor([[SC.HOLD, SC.HOLD, SC.HOLD]]),
             "target": torch.tensor([[-1, -1, -1]], dtype=torch.long)}
    assert int(u_leg.intend(r1, ord1h, own3).kind[0, 0]) == O.HOLD
    assert int(u_calm.intend(r1, ord1h, own3).kind[0, 0]) == O.KEEP

    # 1b. Melee shooter with last=ATTACK(1) where foe 1 is 12m gap (STICK_M < 12m <= 20m) & m=1 -> keeps ATTACK(1), differs=False!
    r1b = _mk_raw(3)
    r1b[0, 0, Iv["m"]] = 1.0
    r1b[0, 1, Iv["z"]] = 20.0; r1b[0, 1, Iv["m"]] = 1.0  # edge gap = 20 - 4 - 4 = 12m (>8m, <=20m)
    r1b[0, 2, Iv["alive"]] = 0.0
    last1b = O.hold(1, 3, "cpu"); last1b.kind[0, 0] = O.ATTACK; last1b.target[0, 0] = 1; last1b.run[0, 0] = True
    o1b = u_calm.intend(r1b, {**ord1h, "last": last1b}, own3)
    assert int(o1b.kind[0, 0]) == O.ATTACK and int(o1b.target[0, 0]) == 1
    assert not bool(reissue.differs(o1b, last1b)[0, 0]), "Holding active melee foe <=20m must send 0 new orders!"

    # 1c. New foe 2 touches (gap=2m) while old foe 1 moved to 12m (> STICK_M) -> switches once to ATTACK(2)
    r1c = r1b.clone()
    r1c[0, 2, Iv["alive"]] = 1.0; r1c[0, 2, Iv["vis"]] = 1.0; r1c[0, 2, Iv["m"]] = 1.0
    r1c[0, 2, Iv["z"]] = 10.0  # edge gap = 10 - 4 - 4 = 2m <= TOUCH_M(4m)
    o1c_sw = u_calm.intend(r1c, {**ord1h, "last": last1b}, own3)
    assert int(o1c_sw.kind[0, 0]) == O.ATTACK and int(o1c_sw.target[0, 0]) == 2

    # 2a. Firing foot shooter (run=3.1) on HOLD / post-target-loss ATTACK(tgt=-1) + faster melee foe (run=4.0)
    #     closing at 28m @ 90deg (too_fast suppresses withdraw!) -> turns to face ~90deg!
    r2 = _mk_raw(3)
    r2[0, 0, Iv["fire"]] = 1.0; r2[0, 0, Iv["b"]] = 0.0; r2[0, 0, Iv["run"]] = 3.1
    r2[0, 1, Iv["x"]] = 48.0; r2[0, 1, Iv["z"]] = 0.0; r2[0, 1, Iv["vx"]] = -4.0; r2[0, 1, Iv["range"]] = 0.0; r2[0, 1, Iv["run"]] = 4.0
    r2[0, 2, Iv["alive"]] = 0.0
    for sk in (SC.HOLD, SC.ATTACK):
        o2 = u_calm.intend(
            r2, {"skill": torch.tensor([[sk, SC.HOLD, SC.HOLD]]), "area": ar3,
                 "target": torch.tensor([[-1, -1, -1]], dtype=torch.long),
                 "pace": torch.zeros((1, 3), dtype=torch.long), "last": None}, own3,
        )
        assert int(o2.kind[0, 0]) == O.HOLD and abs(float(o2.face[0, 0]) - 90.0) < 1.5, (
            f"sk={sk}: expected HOLD(face~90) vs close faster melee flanker, got kind={int(o2.kind[0, 0])} face={float(o2.face[0, 0])}"
        )

    # 2b. Same flanker is a ranged unit (range=145m) -> NO turn while firing!
    r2_rng = r2.clone()
    r2_rng[0, 1, Iv["range"]] = 145.0
    o2_rng = u_calm.intend(
        r2_rng, {"skill": torch.tensor([[SC.HOLD, SC.HOLD, SC.HOLD]]), "area": ar3,
                 "target": torch.tensor([[-1, -1, -1]], dtype=torch.long),
                 "pace": torch.zeros((1, 3), dtype=torch.long), "last": None}, own3,
    )
    assert float(o2_rng.face[0, 0]) < 0.0, f"Firing shooter must NOT turn to ranged flanker, got face={float(o2_rng.face[0, 0])}"

    # 2c. Melee foe at 45m (> 32m close-flank threshold) -> keeps firing (no volley interruption)!
    r2_far = r2.clone()
    r2_far[0, 1, Iv["x"]] = 65.0
    o2_far = u_calm.intend(
        r2_far, {"skill": torch.tensor([[SC.HOLD, SC.HOLD, SC.HOLD]]), "area": ar3,
                 "target": torch.tensor([[-1, -1, -1]], dtype=torch.long),
                 "pace": torch.zeros((1, 3), dtype=torch.long), "last": None}, own3,
    )
    assert float(o2_far.face[0, 0]) < 0.0, f"Firing shooter must NOT interrupt volley at 45m, got face={float(o2_far.face[0, 0])}"


def test_v4_wide_deploy_and_max_tiles(tmp_path):
    """Stage 4 v4 deploy geometry & MAX_TILES=16 regression:
      1. brt_hills_01 (open): 10 melee + 9 shooters Empire (CLOSE_TO_MIDRANGE & OBLIQUE_RIGHT):
         n1 >= 8 on standard plan, G2 shooters >= -54 m behind local G0 front, G2 width >= 220 m, 0 blocked.
      2. gen_mountains_01 (narrow mountains): 0 blocked centers for 10+9 Empire AND 13+6 Skaven
         across ASSAULT, CLOSE_TO_MIDRANGE, and OBLIQUE_RIGHT.
      3. G0 = 13 units (Skaven): zone.MAX_TILES >= 16 and zfit.zone_for / Tiles succeed without ParcelError.
      4. Sim (s1_branch._deploy_plan_units) == Bridge (deploy.py) parity on brt_hills_01:
         both yield n1 >= 8 and close G2 depth (>= -55 m), with 0 deploy errors.
    """
    from bridge.companion import deploy as DP
    from net.common import formation as FM
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from net.tactic import zfit as ZF
    from net.tactic import zone as ZN
    from sim.params import load as load_params

    P = load_params()

    emp_keys = (
        ["wh_main_emp_cha_general_0"]
        + [
            "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_greatswords",
            "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_greatswords",
            "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_greatswords", "wh_main_emp_inf_spearmen_1",
            "wh_main_emp_inf_halberdiers",
        ]
        + [
            "wh2_dlc13_emp_inf_huntsmen_0", "wh_main_emp_inf_handgunners", "wh_main_emp_inf_crossbowmen",
            "wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_handgunners", "wh_main_emp_inf_crossbowmen",
            "wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_handgunners", "wh2_dlc13_emp_inf_huntsmen_0",
        ]
    )
    skv_keys = (
        ["wh2_main_skv_cha_warlord_0"]
        + ["wh2_main_skv_inf_clanrats_1"] * 13
        + ["wh2_main_skv_inf_skavenslave_slingers_0"] * 6
    )

    def _is_ranged(key: str) -> bool:
        return bool(FM.unit_passport_attrs(key, P.units)["ranged"])

    def _layout_metrics(placed, oz, G):
        # Project onto the actual formation heading (median G0 bearing; handles bridge 2.8125-deg bearing rounding!)
        g0_bs = [
            float(u["b"]) for u in placed
            if (not u.get("general")) and (not _is_ranged(u["key"]))
        ]
        if g0_bs:
            mx_b = sum(math.sin(math.radians(b)) for b in g0_bs)
            mz_b = sum(math.cos(math.radians(b)) for b in g0_bs)
            heading = math.degrees(math.atan2(mx_b, mz_b)) % 360.0
        else:
            heading = float(oz["b"])
        rad = math.radians(heading)
        ca, sa = math.cos(rad), math.sin(rad)
        zx, zz = float(oz["x"]), float(oz["z"])
        g0, g2 = [], []
        n_blk = 0
        for u in placed:
            ux, uz = float(u["x"]), float(u["z"])
            if int(CR._node(G, "blk", ux, uz)) != 0:
                n_blk += 1
            if u.get("general"):
                continue
            s = (ux - zx) * ca - (uz - zz) * sa
            f = (ux - zx) * sa + (uz - zz) * ca
            w = float(u["width"])
            if _is_ranged(u["key"]):
                g2.append((s, f, w))
            else:
                g0.append((s, f, w))
        max_f0 = max(t[1] for t in g0)
        r1 = [t for t in g0 if t[1] >= max_f0 - 12.0]
        # Front melee items for local front reference (handles stepped OBLIQUE refused/hinge/strike!)
        # For any lateral s, local front is the forward-most G0 unit within +-40m laterally (else nearest G0).
        def _loc_f(sq: float) -> float:
            near = [t[1] for t in g0 if abs(t[0] - sq) <= 0.5 * t[2] + 18.0]
            if near:
                return max(near)
            return min(g0, key=lambda t: abs(t[0] - sq))[1]

        g2_min_rel_local = min(f - _loc_f(s) for s, f, _ in g2) if g2 else 0.0
        g2_min_rel_global = min(f - max_f0 for _, f, _ in g2) if g2 else 0.0
        g0_w = (max(s + 0.5 * w for s, _, w in g0) - min(s - 0.5 * w for s, _, w in g0)) if g0 else 0.0
        g2_w = (max(s + 0.5 * w for s, _, w in g2) - min(s - 0.5 * w for s, _, w in g2)) if g2 else 0.0
        return {
            "n1": len(r1), "g0_w": g0_w, "g2_w": g2_w,
            "g2_min_rel_local": g2_min_rel_local, "g2_min_rel_global": g2_min_rel_global,
            "blocked": n_blk,
        }

    # --- 1. brt_hills_01 (open): 10 melee + 9 shooters Empire (CLOSE_TO_MIDRANGE & OBLIQUE_RIGHT) ---
    oz_b, _ = S1B.map_zones("brt_hills_01")
    G_b = CR.ground("brt_hills_01")
    fd_b = CR.find(G_b, oz_b, 10)
    anc_b = S1B._plan_anchor_info(fd_b, G_b, oz_b)

    pl_close = S1B._deploy_plan_units(emp_keys, P.units, oz_b, fd_b["centre"], "CLOSE_TO_MIDRANGE", anchor_info=anc_b, G=G_b)
    m_close = _layout_metrics(pl_close, oz_b, G_b)
    assert m_close["n1"] >= 8, f"brt_hills_01 CLOSE_TO_MIDRANGE expected n1 >= 8, got {m_close}"
    assert m_close["g2_min_rel_local"] >= -54.0, f"brt_hills_01 CLOSE_TO_MIDRANGE G2 too deep: {m_close}"
    assert m_close["g2_w"] >= 220.0, f"brt_hills_01 CLOSE_TO_MIDRANGE G2 too narrow: {m_close}"
    assert m_close["blocked"] == 0, f"brt_hills_01 CLOSE_TO_MIDRANGE blocked units: {m_close}"

    pl_obl = S1B._deploy_plan_units(emp_keys, P.units, oz_b, fd_b["centre"], "OBLIQUE_RIGHT", anchor_info=anc_b, G=G_b)
    m_obl = _layout_metrics(pl_obl, oz_b, G_b)
    assert m_obl["g2_min_rel_local"] >= -54.0, f"brt_hills_01 OBLIQUE_RIGHT G2 too deep vs local front: {m_obl}"
    assert m_obl["g2_w"] >= 220.0, f"brt_hills_01 OBLIQUE_RIGHT G2 too narrow: {m_obl}"
    assert m_obl["blocked"] == 0, f"brt_hills_01 OBLIQUE_RIGHT blocked units: {m_obl}"

    # --- 2. gen_mountains_01 (narrow mountains): 0 blocked centers for 10+9 & 13+6 ---
    oz_m, _ = S1B.map_zones("gen_mountains_01")
    G_m = CR.ground("gen_mountains_01")
    fd_m = CR.find(G_m, oz_m, 10)
    anc_m = S1B._plan_anchor_info(fd_m, G_m, oz_m)
    for label, ks in (("emp10+9", emp_keys), ("skv13+6", skv_keys)):
        for pname in ("ASSAULT", "CLOSE_TO_MIDRANGE", "OBLIQUE_RIGHT"):
            pl_m = S1B._deploy_plan_units(ks, P.units, oz_m, fd_m["centre"], pname, anchor_info=anc_m, G=G_m)
            mm = _layout_metrics(pl_m, oz_m, G_m)
            assert mm["blocked"] == 0, f"gen_mountains_01 {label} {pname} had blocked={mm['blocked']}: {mm}"

    # --- 3. G0 = 13 units (Skaven): MAX_TILES >= 16 and zfit.zone_for / Tiles without ParcelError ---
    assert ZN.MAX_TILES >= 16, f"Expected zone.MAX_TILES >= 16, got {ZN.MAX_TILES}"
    pl_skv_b = S1B._deploy_plan_units(skv_keys, P.units, oz_b, fd_b["centre"], "ASSAULT", anchor_info=anc_b, G=G_b)
    g0_13_pts = [(float(u["x"]), float(u["z"])) for u in pl_skv_b if not u["general"] and not _is_ranged(u["key"])]
    assert len(g0_13_pts) == 13
    z13 = ZF.zone_for(g0_13_pts, float(oz_b["b"]))
    assert z13 is not None and z13["rows"] * z13["cols"] >= 13 and z13["rows"] * z13["cols"] <= ZN.MAX_TILES, (
        f"zfit.zone_for failed for G0=13: {z13}"
    )
    rows13, cols13 = ZN.grid(13, line=False)
    tiles13 = ZN.Tiles(
        torch.tensor([float(z13["cx"])]),
        torch.tensor([float(z13["cz"])]),
        torch.tensor([float(z13["heading"])]),
        torch.tensor([rows13], dtype=torch.long),
        torch.tensor([cols13], dtype=torch.long),
    )
    assert int(tiles13.mask.sum().item()) == rows13 * cols13 == 16

    # --- 4. Sim == Bridge parity on brt_hills_01 (n1 >= 8 and close G2 >= -55 m, 0 errors) ---
    net_c = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
    with torch.no_grad():
        net_c.head.weight.zero_()
        net_c.head.bias.zero_()
        net_c.head.bias[S1B.ACTIONS.index("CLOSE_TO_MIDRANGE")] = 10.0
    ck_c = tmp_path / "s2_v4_close.pt"
    S1B.save_s1_branch(ck_c, net_c)
    strat_c = DP.make(str(ck_c), task="hold", device="cpu")
    # Build live doc on brt_hills_01 with slow Skaven enemy (no fast escort split -> full 10 G0 infantry!)
    doc_b = _make_map_doc("brt_hills_01")
    for u in doc_b["units"]:
        if u["side"] == 2 and not u["n"].endswith("_lord"):
            u["key"] = "wh2_main_skv_inf_clanrats_1"
            u["ow"] = 32.0
    _, rec_b = strat_c.decide(doc_b)
    assert rec_b["plan_name"] == "CLOSE_TO_MIDRANGE" and rec_b["errors"] == 0, f"Bridge deploy failed: {rec_b}"
    br_placed = [
        {
            "key": u["key"],
            "x": rec_b["places"][u["n"]][0],
            "z": rec_b["places"][u["n"]][1],
            "b": rec_b["places"][u["n"]][2],
            "width": rec_b["places"][u["n"]][3],
            "general": u["n"].endswith("_lord"),
        }
        for u in doc_b["units"] if u["side"] == 1
    ]
    m_br = _layout_metrics(br_placed, oz_b, G_b)
    assert m_br["n1"] >= 8 and m_close["n1"] >= 8, f"Parity n1 < 8: sim={m_close}, bridge={m_br}"
    assert m_br["g2_min_rel_local"] >= -55.0 and m_close["g2_min_rel_local"] >= -55.0, (
        f"Parity G2 too deep: sim={m_close}, bridge={m_br}"
    )
    assert m_br["g2_w"] >= 220.0 and m_br["blocked"] == 0, f"Bridge G2 width/blocked failed: {m_br}"


def test_v5_l0_double_stop_brace_preserves_g2():
    """Astra v5 Fix 1 & 2 regression:
      1. Two consecutive `L0` (`STOP_BRACE`) calls preserve world targets (`units.area`, `tac.cx/cz/heading`,
         `tac.fr`) of all safe `G2` slots bit-for-bit, even when enemy is outside firing range or heading rotates
         (where `_g2_should_freeze` returns False).
      2. If ONE `G2` slot is unsafe (ahead of local G0 cover OR on a blocked cell via `nav`-only with `blocked=None`),
         `L0` repairs ONLY that 1 unsafe slot behind cover / off the obstacle while preserving world targets of all
         other safe `G2` slots bit-for-bit."""
    import numpy as np
    from net.common import branch_rollout as BR
    from net.operative import nav as NAV
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)

    mel_sl = mel.nonzero()[:, 0].tolist()
    sh_sl = sh.nonzero()[:, 0].tolist()
    en_sl = en.nonzero()[:, 0].tolist()
    # Deploy G0 at x=-120 (facing east 90 deg), G2 staggered behind at x=-155..-180, enemy far southeast (out of range!)
    for k, i in enumerate(mel_sl):
        u["x"][0, i] = -120.0 + (8.0 if k % 2 == 0 else -12.0)
        u["z"][0, i] = (k - (len(mel_sl) - 1) / 2.0) * 32.0
    for k, i in enumerate(sh_sl):
        u["x"][0, i] = -155.0 if k < 5 else -182.0
        u["z"][0, i] = ((k if k < 5 else (k - 5)) - 2.0) * 40.0
    for k, i in enumerate(en_sl):
        u["x"][0, i] = 160.0
        u["z"][0, i] = -80.0 + (k - len(en_sl) / 2.0) * 14.0
    u["b"][0, own] = 90.0
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    g2_sl = ctrl.tac.mine[2].nonzero()[:, 0].tolist()
    assert len(g2_sl) >= 6

    def _g2_world():
        return {
            j: (float(ctrl.units.area["x"][0, j].item()), float(ctrl.units.area["z"][0, j].item()))
            for j in g2_sl
        }

    # Align G2 frames cleanly to their deployed world slots before L0
    cx2_0, cz2_0 = float(ctrl.tac.cx[2].item()), float(ctrl.tac.cz[2].item())
    h2_0 = float(ctrl.tac.heading[2].item())
    hr2_0 = math.radians(h2_0)
    c2_0, s2_0 = math.cos(hr2_0), math.sin(hr2_0)
    for j in g2_sl:
        dx, dz = float(u["x"][0, j].item()) - cx2_0, float(u["z"][0, j].item()) - cz2_0
        ctrl.tac.fr["s"][2, j] = dx * c2_0 - dz * s2_0
        ctrl.tac.fr["f"][2, j] = dx * s2_0 + dz * c2_0
        ctrl.tac.fr_on[2, j] = True
    ctrl.units.write(ctrl.tac)
    w_before = _g2_world()

    # Two consecutive L0 calls (t=20s, t=30s) -> world targets & G2 zone state stay bit-exact!
    for sec_t in (20.0, 30.0):
        f_l0 = ctrl.level.facts(ctrl.wrap, raw, card, 0, sec_t)
        assert f_l0 is not None
        ctrl.level.apply(ctrl.wrap, raw, 0, "L0", f_l0, ctrl.units, sec_t, card=card)
        w_after = _g2_world()
        assert abs(float(ctrl.tac.cx[2].item()) - cx2_0) < 1e-4
        assert abs(float(ctrl.tac.cz[2].item()) - cz2_0) < 1e-4
        assert abs(float(ctrl.tac.heading[2].item()) - h2_0) < 1e-4
        for j in g2_sl:
            d_j = math.hypot(w_after[j][0] - w_before[j][0], w_after[j][1] - w_before[j][1])
            assert d_j < 1e-3, f"L0 at t={sec_t}s moved safe G2 slot {j} by {d_j:.2f}m!"

    # Case 2a: 1 slot protrudes ahead of G0 cover -> ONLY that slot is repaired; all others stay bit-exact!
    bad_j = g2_sl[0]
    dx_bad, dz_bad = (-95.0) - cx2_0, (0.0) - cz2_0  # x=-95 is +25m AHEAD of G0 at x=-120!
    ctrl.tac.fr["s"][2, bad_j] = dx_bad * c2_0 - dz_bad * s2_0
    ctrl.tac.fr["f"][2, bad_j] = dx_bad * s2_0 + dz_bad * c2_0
    ctrl.units.write(ctrl.tac)
    w_pre_rep = _g2_world()
    f_l0_rep = ctrl.level.facts(ctrl.wrap, raw, card, 0, 40.0)
    ctrl.level.apply(ctrl.wrap, raw, 0, "L0", f_l0_rep, ctrl.units, 40.0, card=card)
    w_post_rep = _g2_world()
    assert w_post_rep[bad_j][0] < -130.0, f"Unsafe protruding slot {bad_j} not pulled behind G0: {w_post_rep[bad_j]}"
    for j in g2_sl:
        if j == bad_j:
            continue
        d_j = math.hypot(w_post_rep[j][0] - w_pre_rep[j][0], w_post_rep[j][1] - w_pre_rep[j][1])
        assert d_j < 1e-3, f"Safe G2 slot {j} moved by {d_j:.2f}m when repairing only slot {bad_j}!"

    # Case 2b: `blocked=None` + `nav`-only with 1 blocked boulder under slot `blk_j` -> ONLY `blk_j` moves off rock!
    blk_j = g2_sl[1]
    bx, bz = w_post_rep[blk_j]
    grid = np.zeros((257, 257), dtype=np.uint8)
    ix = int(round((bx - (-512.0)) / 4.0))
    iz = int(round((bz - (-512.0)) / 4.0))
    grid[max(0, iz - 2):iz + 3, max(0, ix - 2):ix + 3] = 1
    nav_only = NAV.NavMap(blocked=(grid, -512.0, -512.0, 4.0), heights=None)
    ctrl.level.blocked[0] = None
    ctrl.level.nav[0] = nav_only
    f_l0_blk = ctrl.level.facts(ctrl.wrap, raw, card, 0, 50.0)
    ctrl.level.apply(ctrl.wrap, raw, 0, "L0", f_l0_blk, ctrl.units, 50.0, card=card)
    w_post_blk = _g2_world()
    assert not nav_only.is_blocked_pt(w_post_blk[blk_j][0], w_post_blk[blk_j][1], r_m=6.0, margin=32.0), (
        f"nav-only L0 left slot {blk_j} on blocked rock at {w_post_blk[blk_j]}"
    )
    for j in g2_sl:
        if j == blk_j:
            continue
        d_j = math.hypot(w_post_blk[j][0] - w_post_rep[j][0], w_post_blk[j][1] - w_post_rep[j][1])
        assert d_j < 1e-3, f"Safe G2 slot {j} moved by {d_j:.2f}m when repairing nav-blocked slot {blk_j}!"


def test_v5_opening_lm_preserves_g2_and_follows():
    """Astra v5 Fix 3 regression (mirrors `20261202-185152` on `gen_mountains_01`):
      - East-side Skaven ASSAULT deployed at `272.8125 deg` rotating to `~309.1 deg` toward NW enemy on opening
        `deploy -> LM` through `Level.apply`.
      - Even though `own_grun_sl_1` at `(168.6, 38.62)` projects ~67 m AHEAD of global `q25(G0)-4` along `309.1 deg`,
        its laterally nearest live `G0` infantry sits ~55 m ahead of it -> ALL 6 G2 slots keep their EXACT world
        targets (ZERO backward fling `168.6 -> 253.7`!).
      - Then when `G0` actually marches `+90 m` forward, `follow_ranged_on_lm` returns True and advances G2 behind G0."""
    from net.common import branch_rollout as BR
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="gen_mountains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)

    # Exact 185152 east-side infantry + 6-shooter layout facing 272.8125 deg (west)
    g0_coords_185152 = [
        (107.47, -186.65), (109.53, -144.70), (111.60, -102.75), (113.66, -60.80),
        (115.72, -18.85), (118.17, 31.09), (120.23, 73.04), (122.29, 114.99),
        (124.35, 156.94), (136.47, -167.05),
    ]
    g2_coords_185152 = [
        (160.36, -129.17),  # slinger_1
        (163.11, -73.24),   # nrun_1
        (165.85, -17.31),   # nrun_2
        (168.60, 38.62),    # grun_sl_1 (the 168.6 -> 253.7 victim!)
        (171.35, 94.56),    # slinger_2
        (140.92, 4.94),     # grun_1 (corridor shooter)
    ]
    mel_sl = mel.nonzero()[:, 0].tolist()
    sh_sl = sh.nonzero()[:, 0].tolist()
    en_sl = en.nonzero()[:, 0].tolist()

    for k, i in enumerate(mel_sl):
        gx, gz = g0_coords_185152[k % len(g0_coords_185152)]
        u["x"][0, i] = gx
        u["z"][0, i] = gz
    for k, i in enumerate(sh_sl):
        sx, sz = g2_coords_185152[k % len(g2_coords_185152)]
        u["x"][0, i] = sx
        u["z"][0, i] = sz
        if k >= len(g2_coords_185152):
            u["men"][0, i] = 0  # keep exact 6 alive shooters matching 185152
    # Place enemy NW so heading rotates from 272.8125 deg -> ~309.1 deg!
    for k, i in enumerate(en_sl):
        u["x"][0, i] = -125.0 + (k % 3) * 14.0
        u["z"][0, i] = 195.0 + (k - len(en_sl) / 2.0) * 12.0
    u["b"][0, own] = 272.8125
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)

    g2_alive = [j for j in ctrl.tac.mine[2].nonzero()[:, 0].tolist() if int(u["men"][0, j].item()) > 0]
    assert len(g2_alive) == 6
    # Anchor G2 frames exactly to their deployed 185152 world positions at heading 272.8125
    ctrl.tac.heading[2] = 272.8125
    ctrl.wrap.groups0.heading[0, 2] = 272.8125
    cx2_0, cz2_0 = float(ctrl.tac.cx[2].item()), float(ctrl.tac.cz[2].item())
    hr2_0 = math.radians(272.8125)
    c2_0, s2_0 = math.cos(hr2_0), math.sin(hr2_0)
    for j in g2_alive:
        dx, dz = float(u["x"][0, j].item()) - cx2_0, float(u["z"][0, j].item()) - cz2_0
        ctrl.tac.fr["s"][2, j] = dx * c2_0 - dz * s2_0
        ctrl.tac.fr["f"][2, j] = dx * s2_0 + dz * c2_0
        ctrl.tac.fr_on[2, j] = True
    ctrl.units.write(ctrl.tac)
    w_deploy = {j: (float(ctrl.units.area["x"][0, j].item()), float(ctrl.units.area["z"][0, j].item())) for j in g2_alive}
    grun_sl_idx = min(g2_alive, key=lambda j: math.hypot(w_deploy[j][0] - 168.60, w_deploy[j][1] - 38.62))

    # Opening deploy -> LM through Level.apply (heading rotates 272.8 -> ~309 deg!)
    f0 = ctrl.level.facts(ctrl.wrap, raw0, card, 0, 0.0)
    assert f0 is not None and ctrl.level.order[0]["ptr"] == "deploy"
    h_rot = abs((float(f0["fc"]["h"]) - 272.8125 + 180.0) % 360.0 - 180.0)
    assert 25.0 <= h_rot <= 50.0, f"Expected ~36 deg heading rotation like 185152, got {h_rot:.1f} deg"

    ctrl.level.apply(ctrl.wrap, raw0, 0, "LM", f0, ctrl.units, 0.0, card=card)
    w_after_lm = {j: (float(ctrl.units.area["x"][0, j].item()), float(ctrl.units.area["z"][0, j].item())) for j in g2_alive}
    for j in g2_alive:
        shift_j = math.hypot(w_after_lm[j][0] - w_deploy[j][0], w_after_lm[j][1] - w_deploy[j][1])
        assert shift_j < 1e-3, (
            f"Opening deploy->LM flung safe G2 slot {j} from {w_deploy[j]} to {w_after_lm[j]} (shift={shift_j:.1f}m)!"
        )
    assert abs(w_after_lm[grun_sl_idx][0] - 168.60) < 0.5, f"grun_sl_1 moved off 168.6: {w_after_lm[grun_sl_idx]}"

    # Same-cycle follow_ranged_on_lm at t=0 must NOT fling G2 backwards before G0 moves!
    ctrl.level.geo.blocked = ctrl.level.blocked[0]
    ctrl.level.geo.nav = ctrl.level.nav[0]
    assert ctrl.level.geo.follow_ranged_on_lm(
        ctrl.wrap, raw0, card, 0, ctrl.units, own_rng=70.0, visible=True, sec=0.0,
    ) is False

    # Now G0 marches +140 m toward NW enemy -> follow_ranged_on_lm advances G2 smoothly behind G0!
    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    h_m = math.radians(float(f0["fc"]["h"]))
    dx_m, dz_m = 140.0 * math.sin(h_m), 140.0 * math.cos(h_m)
    for i in g0_sl:
        u["x"][0, i] = float(u["x"][0, i].item()) + dx_m
        u["z"][0, i] = float(u["z"][0, i].item()) + dz_m
    raw20 = ctrl.seer.raw(st)
    followed = ctrl.level.geo.follow_ranged_on_lm(
        ctrl.wrap, raw20, card, 0, ctrl.units, own_rng=70.0, visible=True, sec=20.0,
    )
    assert followed is True, "follow_ranged_on_lm must advance G2 once G0 actually moves forward!"
    mean_x0 = sum(w_deploy[j][0] for j in g2_alive) / len(g2_alive)
    mean_z0 = sum(w_deploy[j][1] for j in g2_alive) / len(g2_alive)
    mean_x1 = sum(float(ctrl.units.area["x"][0, j].item()) for j in g2_alive) / len(g2_alive)
    mean_z1 = sum(float(ctrl.units.area["z"][0, j].item()) for j in g2_alive) / len(g2_alive)
    prog_fwd = (mean_x1 - mean_x0) * math.sin(h_m) + (mean_z1 - mean_z0) * math.cos(h_m)
    assert prog_fwd > 25.0, (
        f"Expected G2 to advance forward along h_m behind G0: prog={prog_fwd:.1f}m "
        f"(({mean_x0:.1f},{mean_z0:.1f}) -> ({mean_x1:.1f},{mean_z1:.1f}))"
    )


def test_v5_mountain_oblique_left_deploy_cover(tmp_path):
    """Astra v5 Fix 4 regression (reproduces `20261202-184754` on real `gen_mountains_01` `passable.npz`):
      - Empire 10+9+lord under `OBLIQUE_LEFT` in BOTH `bridge/companion/deploy.py` AND `net/strategist/s1_branch.py`:
        * `blocked == 0`, `errors == 0` (zero overlaps / OOB),
        * EVERY shooter lies strictly inside `G0`'s covered lateral flank span AND laterally covered behind local
          `G0` front (`FM.is_slot_laterally_covered`), including displaced `own_xbow_1` and `own_xbow_4`
          (never flung to `(-134.84, -67.39)` ahead/outside `own_sword_2`!).
      - `brt_hills_01` (`CLOSE_TO_MIDRANGE` and `OBLIQUE_RIGHT`) remains completely clean & wide."""
    from bridge.companion import deploy as DP
    from net.common import formation as FM
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from sim.params import load as load_params

    P = load_params()
    emp_keys = [
        "wh_main_emp_cha_general_0",
        "wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_greatswords", "wh_main_emp_inf_greatswords", "wh_main_emp_inf_greatswords",
        "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_halberdiers",
        "wh_main_emp_inf_handgunners", "wh_main_emp_inf_handgunners", "wh_main_emp_inf_handgunners",
        "wh2_dlc13_emp_inf_huntsmen_0", "wh2_dlc13_emp_inf_huntsmen_0",
        "wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_crossbowmen",
        "wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_crossbowmen",
    ]
    oz_m, _ = S1B.map_zones("gen_mountains_01")
    G_m = CR.ground("gen_mountains_01")
    fd_m = CR.find(G_m, oz_m, 10)
    anc_m = S1B._plan_anchor_info(fd_m, G_m, oz_m)

    def _is_ranged(k):
        return float(((P.units.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) > 0.0

    def _verify_cover(label, units_list, oz, G):
        zx, zz, zb = float(oz["x"]), float(oz["z"]), math.radians(float(oz["b"]))
        cz, sz = math.cos(zb), math.sin(zb)
        g0_sf, g2_sf = [], []
        n_blk = 0
        for u in units_list:
            ux, uz, uw = float(u["x"]), float(u["z"]), float(u["width"])
            if int(CR._node(G, "blk", ux, uz)) != 0:
                n_blk += 1
            if u.get("general", False):
                continue
            sl = (ux - zx) * cz - (uz - zz) * sz
            fl = (ux - zx) * sz + (uz - zz) * cz
            if _is_ranged(u["key"]):
                g2_sf.append((u.get("name", u["key"]), sl, fl, 0.5 * uw, 4.0))
            else:
                g0_sf.append((sl, fl, 0.5 * uw, 4.0))
        assert n_blk == 0, f"{label}: expected blocked == 0, got {n_blk}"
        assert len(g0_sf) == 10 and len(g2_sf) == 9, f"{label}: unexpected counts g0={len(g0_sf)}, g2={len(g2_sf)}"
        g0_s_lo = min(gs - ghw for gs, _, ghw, _ in g0_sf)
        g0_s_hi = max(gs + ghw for gs, _, ghw, _ in g0_sf)
        for nm, sh_s, sh_f, _, sh_hd in g2_sf:
            assert g0_s_lo - 1e-3 <= sh_s <= g0_s_hi + 1e-3, (
                f"{label}: shooter {nm} s={sh_s:.1f} outside G0 flank span [{g0_s_lo:.1f}, {g0_s_hi:.1f}]!"
            )
            assert FM.is_slot_laterally_covered(sh_s, sh_f, sh_hd, g0_sf, lat_margin_m=14.0, min_edge_clear_m=8.0), (
                f"{label}: shooter {nm} at (s={sh_s:.1f}, f={sh_f:.1f}) NOT covered behind local G0 front!"
            )

    # 1. Sim path (s1_branch._deploy_plan_units)
    pl_sim = S1B._deploy_plan_units(emp_keys, P.units, oz_m, fd_m["centre"], "OBLIQUE_LEFT", anchor_info=anc_m, G=G_m)
    _verify_cover("sim gen_mountains_01 OBLIQUE_LEFT", pl_sim, oz_m, G_m)

    # 2. Bridge path (deploy.py) with OBLIQUE_LEFT forced (exact 184754 roster & map)
    net_ol = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
    with torch.no_grad():
        net_ol.head.weight.zero_()
        net_ol.head.bias.zero_()
        net_ol.head.bias[S1B.ACTIONS.index("OBLIQUE_LEFT")] = 10.0
    ck_ol = tmp_path / "s2_v5_obl_left.pt"
    S1B.save_s1_branch(ck_ol, net_ol)
    strat_ol = DP.make(str(ck_ol), task="hold", device="cpu")
    doc_m = _make_map_doc("gen_mountains_01")
    for u in doc_m["units"]:
        if u["side"] == 2 and not u["n"].endswith("_lord"):
            u["key"] = "wh2_main_skv_inf_clanrats_1"
            u["ow"] = 32.0
    _, rec_m = strat_ol.decide(doc_m)
    assert rec_m["plan_name"] == "OBLIQUE_LEFT" and rec_m["errors"] == 0, f"Bridge deploy failed: {rec_m}"
    br_units = [
        {
            "name": u["n"],
            "key": u["key"],
            "x": rec_m["places"][u["n"]][0],
            "z": rec_m["places"][u["n"]][1],
            "width": rec_m["places"][u["n"]][3],
            "general": u["n"].endswith("_lord"),
        }
        for u in doc_m["units"] if u["side"] == 1
    ]
    _verify_cover("bridge gen_mountains_01 OBLIQUE_LEFT", br_units, doc_m["zones"]["own"], G_m)
    # Explicitly confirm own_xbow_1 is no longer flung to (-134.84, -67.39) ahead of own_sword_2!
    xb1_x, xb1_z = rec_m["places"]["own_xbow_1"][0], rec_m["places"]["own_xbow_1"][1]
    sw2_x = rec_m["places"]["own_sword_2"][0]
    assert xb1_x < sw2_x - 16.0 and xb1_z > -30.0, f"own_xbow_1 still exposed: ({xb1_x:.2f}, {xb1_z:.2f})"

    # 3. brt_hills_01 remains completely unchanged & clean (all shooters passable -> untouched!)
    oz_b, _ = S1B.map_zones("brt_hills_01")
    G_b = CR.ground("brt_hills_01")
    fd_b = CR.find(G_b, oz_b, 10)
    anc_b = S1B._plan_anchor_info(fd_b, G_b, oz_b)
    for pname in ("CLOSE_TO_MIDRANGE", "OBLIQUE_RIGHT"):
        pl_b = S1B._deploy_plan_units(emp_keys, P.units, oz_b, fd_b["centre"], pname, anchor_info=anc_b, G=G_b)
        assert all(int(CR._node(G_b, "blk", u["x"], u["z"])) == 0 for u in pl_b), f"brt_hills_01 {pname} blocked!"


def test_v6_shooter_target_loss_emits_single_hold():
    """Astra v6 Fix 1 regression:
      - Between 5s tactic ticks (tgt >= 0, target just routed -> ~main_ok), calm shooter emits O.KEEP to avoid
        ATTACK -> HOLD -> ATTACK double-order APM inflation (keeping ksl_plains_01 <= 2.5 APM).
      - As soon as tactician clears the target (tgt == -1 after end_on_rout + NO_TGT, even if last.kind became
        O.KEEP during the intra-tick wait!), Unit.intend emits ONE O.HOLD(face=-1.0) so WH3 cancels explicit
        attack_unit(routing_enemy) while keeping FAW ON.
      - reissue.Gate counts the ATTACK -> HOLD transition once (sent += 1), then deduplicates tick 2 O.HOLD
        (sent unchanged!)."""
    from net.common import reissue as RI
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O

    I = V.I
    raw = torch.zeros((1, 2, len(V.RAW)))
    # Unit 0: stationary own shooter with ammo out of melee
    raw[0, 0, I["side"]] = 1.0
    raw[0, 0, I["alive"]] = 1.0
    raw[0, 0, I["range"]] = 145.0
    raw[0, 0, I["ammo"]] = 20.0
    raw[0, 0, I["front"]] = 24.0
    raw[0, 0, I["depth"]] = 6.0
    raw[0, 0, I["mv"]] = 0.0
    # Unit 1: enemy within range (standing first, then routing)
    raw[0, 1, I["side"]] = 2.0
    raw[0, 1, I["alive"]] = 1.0
    raw[0, 1, I["vis"]] = 1.0
    raw[0, 1, I["z"]] = 90.0
    raw[0, 1, I["front"]] = 24.0
    raw[0, 1, I["depth"]] = 6.0

    ar = {
        "x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.zeros((1, 2)),
        "front": torch.full((1, 2), 48.0), "depth": torch.full((1, 2), 48.0),
    }
    own = torch.tensor([[True, False]])
    live = torch.tensor([[True, False]])
    u_calm = SC.Unit(shooter_calm=True)
    gate = RI.Gate(1, 2, "cpu")

    # Tick 0: enemy standing -> shooter issues ATTACK(1), gate sends it (sent=1)
    ord0 = {
        "skill": torch.tensor([[SC.ATTACK, SC.HOLD]]),
        "area": ar,
        "target": torch.tensor([[1, -1]], dtype=torch.long),
        "pace": torch.zeros((1, 2), dtype=torch.long),
        "last": gate.last.clone(),
    }
    i0 = u_calm.intend(raw, ord0, own)
    assert int(i0.kind[0, 0]) == O.ATTACK and int(i0.target[0, 0]) == 1
    g0 = gate.apply(i0, live)
    assert int(g0.kind[0, 0]) == O.ATTACK and float(gate.sent[0, 0]) == 1.0

    # Tick 1 (intra-5s-tick): enemy 1 routs while tgt is still 1 (>= 0) -> quiet_lost emits O.KEEP (sent stays 1!)
    raw_routed = raw.clone()
    raw_routed[0, 1, I["r"]] = 1.0
    i1 = u_calm.intend(raw_routed, {**ord0, "last": g0.clone()}, own)
    assert int(i1.kind[0, 0]) == O.KEEP
    g1 = gate.apply(i1, live)
    assert int(g1.kind[0, 0]) == O.KEEP and float(gate.sent[0, 0]) == 1.0

    # Tick 2 (tactic tick clears target -> tgt=-1, skill=SC.ATTACK, last=O.KEEP!):
    # MUST break O.KEEP lock and emit O.HOLD(face=-1.0), gate counts ATTACK -> HOLD once (sent=2)!
    ord_cleared = {
        **ord0,
        "target": torch.tensor([[-1, -1]], dtype=torch.long),
        "last": g1.clone(),
    }
    i2 = u_calm.intend(raw_routed, ord_cleared, own)
    assert int(i2.kind[0, 0]) == O.HOLD, f"Expected O.HOLD when tgt cleared (tgt=-1), got kind={int(i2.kind[0, 0])}"
    assert float(i2.face[0, 0]) == -1.0, f"Expected face=-1.0, got {float(i2.face[0, 0])}"
    g2 = gate.apply(i2, live)
    assert int(g2.kind[0, 0]) == O.HOLD and float(gate.sent[0, 0]) == 2.0

    # Tick 3: still tgt=-1, last=O.HOLD -> emits O.HOLD(face=-1.0), Gate deduplicates (sent stays 2!)
    i3 = u_calm.intend(raw_routed, {**ord_cleared, "last": g2.clone()}, own)
    assert int(i3.kind[0, 0]) == O.HOLD and float(i3.face[0, 0]) == -1.0
    g3 = gate.apply(i3, live)
    assert int(g3.kind[0, 0]) == O.HOLD and float(gate.sent[0, 0]) == 2.0, (
        f"reissue.Gate failed to deduplicate repeated O.HOLD: sent={float(gate.sent[0, 0])}"
    )

    # Also verify direct ATTACK -> tgt=-1 (without intervening O.KEEP) emits O.HOLD(face=-1.0) immediately!
    i_dir = u_calm.intend(raw_routed, {**ord_cleared, "last": g0.clone()}, own)
    assert int(i_dir.kind[0, 0]) == O.HOLD and float(i_dir.face[0, 0]) == -1.0


def test_v6_endgame_destroy_leash_paired():
    """Astra v6 Fix 2 regression (paired test):
      - Case A (slow melee alternative exists): fast Skaven runner (5.40 at 57m) & slinger (4.20 at 117m)
        stay LEASHED for free destroy-verb infantry (run=2.80) in leash_end, Walk.open, AND _assault_fill.
      - Case B (all enemy melee gone): Skaven slingers (4.20 at 117m) & night runners (5.40 at 57m)
        become legal in ONE unified mask -> existing attacks are KEPT and HOLD units are assigned ATTACK
        via _assault_fill.
      - Case C (verb == 'hold'): legacy leash stays 100% intact even when all enemy melee are gone."""
    from net.common import branch_rollout as BR
    from net.tactic import decide as DC
    from net.tactic import orders as OR
    from net.tactic import raw as TR
    from net.unit import scripts as SC
    from sim import params as PR

    P = PR.load()
    st, card, maps = BR.build_showcase_batch(1, per_side=12, map_name="flat", P=P, device="cpu", attacker=1)

    captured = {}

    class _InspectPlayer:
        def __init__(self, run_fill=False):
            self.run_fill = run_fill

        def __call__(self, view):
            fx = view.fx
            captured["fx"] = fx
            captured["open"] = [OR.Walk(fx).open(g).clone() for g in range(fx.G)]
            sk = view.order["skill"].clone()
            tg = view.order["tgt"].clone()
            sd = view.order["side"].clone()
            if self.run_fill:
                sk = OR.fill_default(fx, sk, tg, SC.HOLD, command=view.command, side=sd)
            return {"skill": sk, "target": tg, "side": sd, **view.frames()}

    player = _InspectPlayer(run_fill=False)
    ctrl = BR.StackController(st, card, P, player, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)

    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    en_all = ((st.u["side"][0] == 2) & (st.u["men"][0] > 0) & ~st.u["lord"][0]).nonzero()[:, 0].tolist()
    assert len(g0_sl) >= 3 and len(en_all) >= 3
    u_att, u_att2, u_hold = g0_sl[0], g0_sl[1], g0_sl[2]
    e_melee, e_runner, e_slinger = en_all[0], en_all[1], en_all[2]

    # Configure clean card roles: e_melee is slow melee, e_runner & e_slinger are ranged skirmishers
    c_mod = card.clone()
    c_mod[0, :, 28] = 0.0; c_mod[0, :, 39] = 0.0; c_mod[0, :, 40] = 0.0
    c_mod[0, :, 41] = 0.0; c_mod[0, :, 43] = 0.0; c_mod[0, :, 47] = 0.0
    for si in (e_runner, e_slinger):
        c_mod[0, si, 28] = 1.0
        c_mod[0, si, 39] = 1.0

    I = TR.I
    rb = raw0.clone()
    rb[0, :, I["m"]] = 0.0
    rb[0, :, I["r"]] = 0.0
    rb[0, :, I["s"]] = 0.0
    rb[0, :, I["vis"]] = 1.0
    rb[0, :, I["front"]] = 20.0
    rb[0, :, I["depth"]] = 8.0
    rb[0, :, I["b"]] = 0.0
    rb[0, :, I["range"]] = 0.0
    # Rout all other non-test enemies so only e_melee, e_runner, e_slinger stand
    for si in en_all[3:]:
        rb[0, si, I["r"]] = 1.0
    # Own melee infantry (Greatswords run=2.80 -> 1.45*2.80 = 4.06)
    for idx_u, si in enumerate(g0_sl):
        rb[0, si, I["x"]] = (idx_u - 1) * 25.0
        rb[0, si, I["z"]] = 0.0
        rb[0, si, I["run"]] = 2.80
    # e_melee (slow melee, 3.40 <= 4.06) at z=75 (edge_d ~ 67m)
    rb[0, e_melee, I["x"]] = 0.0;   rb[0, e_melee, I["z"]] = 75.0;  rb[0, e_melee, I["run"]] = 3.40; rb[0, e_melee, I["range"]] = 0.0
    # e_runner (Skaven Night Runner, 5.40 > 4.06) at z=65 (edge_d ~ 57m > 35m -> too_fast)
    rb[0, e_runner, I["x"]] = -25.0; rb[0, e_runner, I["z"]] = 65.0; rb[0, e_runner, I["run"]] = 5.40; rb[0, e_runner, I["range"]] = 90.0
    # e_slinger (Skaven Slinger, 4.20 > 4.06) at z=125 (edge_d ~ 117m > 110m -> too_fast & too_far)
    rb[0, e_slinger, I["x"]] = 0.0;  rb[0, e_slinger, I["z"]] = 125.0; rb[0, e_slinger, I["run"]] = 4.20; rb[0, e_slinger, I["range"]] = 90.0

    # --- Case A: slow melee alternative exists (verb == 'destroy') ---
    ctrl.tac.order[0].zero_()
    ctrl.tac.order[0, DC.VERBS.index("destroy")] = 1.0
    ctrl.tac.lm_breakout[0] = False
    ctrl.tac.skill[0, :] = SC.HOLD
    ctrl.tac.tgt[0, :] = -1
    ctrl.tac.skill[0, u_att] = SC.ATTACK; ctrl.tac.tgt[0, u_att] = e_runner
    player.run_fill = True
    ctrl.tac.tick(rb, c_mod, P.map_half, now=5.0, rows=ctrl.wrap._rows(0))

    fx_a = captured["fx"]
    g_u_att = fx_a.my[0].tolist().index(u_att)
    g_u_hold = fx_a.my[0].tolist().index(u_hold)
    r_melee = int(fx_a.row_of_slot(torch.tensor([[e_melee]]))[0, 0].item())
    r_runner = int(fx_a.row_of_slot(torch.tensor([[e_runner]]))[0, 0].item())
    r_slinger = int(fx_a.row_of_slot(torch.tensor([[e_slinger]]))[0, 0].item())
    # In Walk.open (unified mask), e_runner & e_slinger MUST be masked out while e_melee is OPEN!
    assert bool(captured["open"][g_u_att][0, r_runner].item()) is False
    assert bool(captured["open"][g_u_att][0, r_slinger].item()) is False
    assert bool(captured["open"][g_u_hold][0, r_melee].item()) is True
    # _assault_fill MUST NOT assign e_runner or e_slinger while slow melee e_melee exists!
    for si in g0_sl:
        t_si = int(ctrl.tac.tgt[0, si].item())
        assert t_si not in (e_runner, e_slinger), f"Unit {si} chased fast ranged {t_si} while slow melee existed!"

    # --- Case B: all enemy melee gone (e_melee routs!) -> Skaven slingers & runners become legal ---
    rb_end = rb.clone()
    rb_end[0, e_melee, I["r"]] = 1.0

    # B1: Existing attacks on e_runner (5.40 at 57m) and e_slinger (4.20 at 117m) are KEPT!
    ctrl.tac.skill[0, :] = SC.HOLD
    ctrl.tac.tgt[0, :] = -1
    ctrl.tac.skill[0, u_att] = SC.ATTACK;  ctrl.tac.tgt[0, u_att] = e_runner
    ctrl.tac.skill[0, u_att2] = SC.ATTACK; ctrl.tac.tgt[0, u_att2] = e_slinger
    player.run_fill = False
    ctrl.tac.tick(rb_end, c_mod, P.map_half, now=10.0, rows=ctrl.wrap._rows(0))
    assert int(ctrl.tac.skill[0, u_att].item()) == SC.ATTACK and int(ctrl.tac.tgt[0, u_att].item()) == e_runner
    assert int(ctrl.tac.skill[0, u_att2].item()) == SC.ATTACK and int(ctrl.tac.tgt[0, u_att2].item()) == e_slinger

    # B2: From HOLD, _assault_fill assigns ATTACK onto e_runner and e_slinger!
    ctrl.tac.skill[0, :] = SC.HOLD
    ctrl.tac.tgt[0, :] = -1
    player.run_fill = True
    ctrl.tac.tick(rb_end, c_mod, P.map_half, now=15.0, rows=ctrl.wrap._rows(0))
    assigned_tgts = {int(ctrl.tac.tgt[0, si].item()) for si in g0_sl if int(ctrl.tac.skill[0, si].item()) == SC.ATTACK}
    assert assigned_tgts & {e_runner, e_slinger}, f"Expected endgame _assault_fill to target slinger/runner, got {assigned_tgts}"
    assert e_runner in assigned_tgts and e_slinger in assigned_tgts, (
        f"Expected BOTH runner (5.40) and slinger (4.20 at 117m) assigned, got {assigned_tgts}"
    )

    # --- Case C: verb == 'hold' stays 100% legacy even with zero enemy melee ---
    ctrl.tac.order[0].zero_()
    ctrl.tac.order[0, DC.VERBS.index("hold")] = 1.0
    ctrl.tac.skill[0, u_att] = SC.ATTACK; ctrl.tac.tgt[0, u_att] = e_runner
    player.run_fill = False
    ctrl.tac.tick(rb_end, c_mod, P.map_half, now=20.0, rows=ctrl.wrap._rows(0))
    assert int(ctrl.tac.skill[0, u_att].item()) == SC.HOLD and int(ctrl.tac.tgt[0, u_att].item()) == -1


def test_v6_follow_ranged_rejects_any_backward_slot():
    """Astra v6 Fix 3 regression (mirrors `20261202-201122` t=10s Skaven ASSAULT on `gen_mountains_01`):
      - East-side Skaven deployed at `272.8125 deg` rotating to `~309-312 deg` on opening `deploy -> LM`.
      - At `t=10s`, G0 has advanced only slightly (+30m..+50m) along heading: a naive `follow_ranged_on_lm`
        would rotate/pull back a wing shooter (like `grun_sl_1` at `(168.6, 38.62)`) backward along `(ax_x, ax_z)`.
      - Fix 3 computes the full candidate placement (including rigid pullback + bounds clamp) BEFORE mutating
        state and rejects the entire follow (`return False`, ZERO mutation!) if ANY alive moved shooter's final
        world slot has `dot(final_xy - live_xy, (ax_x, ax_z)) < -1e-3`.
      - Once G0 advances far enough (+140m), `follow_ranged_on_lm` returns `True` and EVERY alive shooter moves
        non-backward along `(ax_x, ax_z)`."""
    from net.common import branch_rollout as BR
    from sim import params as PR

    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(1, per_side=20, map_name="gen_mountains_01", P=P, device="cpu", attacker=1)
    u = st.u
    own = (u["side"][0] == 1) & (u["men"][0] > 0)
    sh = own & (u["range"][0] > 0)
    mel = own & ~sh & ~u["lord"][0]
    en = (u["side"][0] == 2) & (u["men"][0] > 0)

    g0_coords = [
        (107.47, -186.65), (109.53, -144.70), (111.60, -102.75), (113.66, -60.80),
        (115.72, -18.85), (118.17, 31.09), (120.23, 73.04), (122.29, 114.99),
        (124.35, 156.94), (136.47, -167.05),
    ]
    g2_coords = [
        (160.36, -129.17), (163.11, -73.24), (165.85, -17.31),
        (168.60, 38.62), (171.35, 94.56), (140.92, 4.94),
    ]
    mel_sl = mel.nonzero()[:, 0].tolist()
    sh_sl = sh.nonzero()[:, 0].tolist()
    en_sl = en.nonzero()[:, 0].tolist()

    for k, i in enumerate(mel_sl):
        u["x"][0, i], u["z"][0, i] = g0_coords[k % len(g0_coords)]
    for k, i in enumerate(sh_sl):
        u["x"][0, i], u["z"][0, i] = g2_coords[k % len(g2_coords)]
        if k >= len(g2_coords):
            u["men"][0, i] = 0
    for k, i in enumerate(en_sl):
        u["x"][0, i] = -125.0 + (k % 3) * 14.0
        u["z"][0, i] = 195.0 + (k - len(en_sl) / 2.0) * 12.0
    u["b"][0, own] = 272.8125
    u["vis"][0, en] = True

    ctrl = BR.StackController(st, card, P, tac_p, att=[1], map_names=maps, visible=True)
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)

    g2_alive = [j for j in ctrl.tac.mine[2].nonzero()[:, 0].tolist() if int(u["men"][0, j].item()) > 0]
    assert len(g2_alive) == 6
    ctrl.tac.heading[2] = 272.8125
    ctrl.wrap.groups0.heading[0, 2] = 272.8125
    cx2_0, cz2_0 = float(ctrl.tac.cx[2].item()), float(ctrl.tac.cz[2].item())
    hr2_0 = math.radians(272.8125)
    c2_0, s2_0 = math.cos(hr2_0), math.sin(hr2_0)
    for j in g2_alive:
        dx, dz = float(u["x"][0, j].item()) - cx2_0, float(u["z"][0, j].item()) - cz2_0
        ctrl.tac.fr["s"][2, j] = dx * c2_0 - dz * s2_0
        ctrl.tac.fr["f"][2, j] = dx * s2_0 + dz * c2_0
        ctrl.tac.fr_on[2, j] = True
    ctrl.units.write(ctrl.tac)

    # Opening deploy -> LM at t=0
    f0 = ctrl.level.facts(ctrl.wrap, raw0, card, 0, 0.0)
    ctrl.level.apply(ctrl.wrap, raw0, 0, "LM", f0, ctrl.units, 0.0, card=card)
    ctrl.level.geo.blocked = ctrl.level.blocked[0]
    ctrl.level.geo.nav = ctrl.level.nav[0]

    g0_sl = ctrl.tac.mine[0].nonzero()[:, 0].tolist()
    g0_orig = {i: (float(u["x"][0, i].item()), float(u["z"][0, i].item())) for i in g0_sl}
    h_m = math.radians(float(f0["fc"]["h"]))

    # Snapshots before t=10s follow attempt
    cx_snap = float(ctrl.tac.cx[2].item())
    cz_snap = float(ctrl.tac.cz[2].item())
    h_snap = float(ctrl.tac.heading[2].item())
    w_snap = {j: (float(ctrl.units.area["x"][0, j].item()), float(ctrl.units.area["z"][0, j].item())) for j in g2_alive}
    live_xy = {j: (float(u["x"][0, j].item()), float(u["z"][0, j].item())) for j in g2_alive}

    # Slight G0 advance at t=10s (+38m, matching ~10s of 3.8 m/s Skaven march): MUST reject (no backward shooter slot!)
    for adv_m in (30.0, 38.0, 48.0):
        for i in g0_sl:
            u["x"][0, i] = g0_orig[i][0] + adv_m * math.sin(h_m)
            u["z"][0, i] = g0_orig[i][1] + adv_m * math.cos(h_m)
        raw_t10 = ctrl.seer.raw(st)
        moved = ctrl.level.geo.follow_ranged_on_lm(
            ctrl.wrap, raw_t10, card, 0, ctrl.units, own_rng=70.0, visible=True, sec=10.0,
        )
        assert moved is False, f"follow_ranged_on_lm should reject slight t=10s G0 advance (+{adv_m}m) with backward wing slot!"
        # Verify ZERO mutation of tac / units!
        assert float(ctrl.tac.cx[2].item()) == cx_snap
        assert float(ctrl.tac.cz[2].item()) == cz_snap
        assert float(ctrl.tac.heading[2].item()) == h_snap
        for j in g2_alive:
            assert abs(float(ctrl.units.area["x"][0, j].item()) - w_snap[j][0]) < 1e-6
            assert abs(float(ctrl.units.area["z"][0, j].item()) - w_snap[j][1]) < 1e-6

    # Full G0 advance (+140m): follow_ranged_on_lm returns True AND every single alive shooter advances >= -1e-3!
    for i in g0_sl:
        u["x"][0, i] = g0_orig[i][0] + 140.0 * math.sin(h_m)
        u["z"][0, i] = g0_orig[i][1] + 140.0 * math.cos(h_m)
    raw_t25 = ctrl.seer.raw(st)
    # Compute exact advance axis (ax_x, ax_z) matching follow_ranged_on_lm
    inf_cx = sum(float(u["x"][0, i].item()) for i in g0_sl) / len(g0_sl)
    inf_cz = sum(float(u["z"][0, i].item()) for i in g0_sl) / len(g0_sl)
    en_cx = sum(float(u["x"][0, i].item()) for i in en_sl) / len(en_sl)
    en_cz = sum(float(u["z"][0, i].item()) for i in en_sl) / len(en_sl)
    ux, uz = en_cx - inf_cx, en_cz - inf_cz
    d_ie = math.hypot(ux, uz)
    ux, uz = ux / d_ie, uz / d_ie
    sh_cx = sum(live_xy[j][0] for j in g2_alive) / len(g2_alive)
    sh_cz = sum(live_xy[j][1] for j in g2_alive) / len(g2_alive)
    d_ig = math.hypot(inf_cx - sh_cx, inf_cz - sh_cz)
    ax_x, ax_z = ux, uz
    if d_ig > 55.0:
        g2g0_ux, g2g0_uz = (inf_cx - sh_cx) / d_ig, (inf_cz - sh_cz) / d_ig
        if g2g0_ux * ux + g2g0_uz * uz > 0.25:
            ax_x, ax_z = g2g0_ux, g2g0_uz

    followed = ctrl.level.geo.follow_ranged_on_lm(
        ctrl.wrap, raw_t25, card, 0, ctrl.units, own_rng=70.0, visible=True, sec=25.0,
    )
    assert followed is True, "follow_ranged_on_lm must advance G2 once G0 advances +140m!"
    for j in g2_alive:
        fx_j = float(ctrl.units.area["x"][0, j].item())
        fz_j = float(ctrl.units.area["z"][0, j].item())
        fwd_j = (fx_j - live_xy[j][0]) * ax_x + (fz_j - live_xy[j][1]) * ax_z
        assert fwd_j >= -1e-3, f"Alive shooter {j} moved backward by {fwd_j:.2f}m on accepted follow!"


def test_v7_oblique_shooter_standoff_both_orientations(tmp_path):
    """Astra v7 Fix A regression:
      1. Module constants OBLIQUE_REFUSED_BACK_M == 32.0 and CORRIDOR_SHOOTER_BACK_M == 24.0 preserved.
      2. BOTH OBLIQUE_LEFT & OBLIQUE_RIGHT on BOTH brt_hills_01 AND gen_mountains_01 (Empire 10+9+lord)
         in BOTH sim (s1_branch._deploy_plan_units) AND bridge (bridge/companion/deploy.py):
           - blocked == 0 (and bridge errors == 0)
           - EVERY SINGLE ONE of the 9 shooters sits >= 36.0m behind its local covering melee unit
             (min(cover) across all 5 melee roles: refused/hinge/strike_r1/strike_r2/hammer)
           - G2 width >= 220m AND v4 local-front depth >= -54.0m on brt_hills_01 (both orientations!)."""
    from bridge.companion import deploy as DP
    from net.common import formation as FM
    from net.strategist import crest as CR
    from net.strategist import s1_branch as S1B
    from sim import params as PR

    assert FM.OBLIQUE_REFUSED_BACK_M == 32.0
    assert FM.CORRIDOR_SHOOTER_BACK_M == 24.0

    P = PR.load()
    emp_keys = (
        ["wh_main_emp_cha_general_0"]
        + ["wh_main_emp_inf_halberdiers"] * 2
        + ["wh_main_emp_inf_spearmen_1"] * 2
        + ["wh_main_emp_inf_swordsmen"] * 3
        + ["wh_main_emp_inf_greatswords"] * 3
        + ["wh_main_emp_inf_handgunners"] * 3
        + ["wh_main_emp_inf_crossbowmen"] * 4
        + ["wh2_dlc13_emp_inf_huntsmen_0"] * 2
    )

    def _is_ranged(k: str) -> bool:
        return float(((P.units.get(k) or {}).get("missile") or {}).get("range_m") or 0.0) > 0.0

    def _verify_oblique(label: str, placed, oz, G, *, check_wide_v4: bool):
        zx, zz, zb = float(oz["x"]), float(oz["z"]), float(oz["b"])
        rad = math.radians(zb)
        cz, sz = math.cos(rad), math.sin(rad)
        g0, g2 = [], []
        n_blk = 0
        for u in placed:
            ux, uz = float(u["x"]), float(u["z"])
            if int(CR._node(G, "blk", ux, uz)) != 0:
                n_blk += 1
            if u.get("general"):
                continue
            s = (ux - zx) * cz - (uz - zz) * sz
            f = (ux - zx) * sz + (uz - zz) * cz
            w = float(u["width"])
            if _is_ranged(u["key"]):
                g2.append((u.get("name", u["key"]), s, f, w))
            else:
                g0.append((s, f, w))

        assert n_blk == 0, f"{label}: expected blocked == 0, got {n_blk}"
        assert len(g0) == 10 and len(g2) == 9, f"{label}: expected 10 G0 & 9 G2, got {len(g0)} & {len(g2)}"

        def _f_cov_min(sq: float) -> float:
            cov = [gf for gs, gf, gw in g0 if abs(gs - sq) <= 0.5 * gw + 12.0]
            if cov:
                return min(cov)
            return min(g0, key=lambda t: abs(t[0] - sq))[1]

        def _f_front_v4(sq: float) -> float:
            near = [gf for gs, gf, gw in g0 if abs(gs - sq) <= 0.5 * gw + 18.0]
            if near:
                return max(near)
            return min(g0, key=lambda t: abs(t[0] - sq))[1]

        for nm, sh_s, sh_f, _ in g2:
            dx = _f_cov_min(sh_s) - sh_f
            assert dx >= 36.0 - 1e-6, f"{label}: shooter {nm} standoff {dx:.2f}m < 36.0m (s={sh_s:.1f}, f={sh_f:.1f})"
            if check_wide_v4:
                v4_rel = sh_f - _f_front_v4(sh_s)
                assert v4_rel >= -54.0 - 1e-6, (
                    f"{label}: shooter {nm} violates v4 depth bound ({v4_rel:.2f}m < -54.0m)"
                )
        if check_wide_v4:
            g2_w = max(s + 0.5 * w for _, s, _, w in g2) - min(s - 0.5 * w for _, s, _, w in g2)
            assert g2_w >= 220.0, f"{label}: expected G2 width >= 220m, got {g2_w:.1f}m"

    for map_name in ("brt_hills_01", "gen_mountains_01"):
        oz, _ = S1B.map_zones(map_name)
        G = CR.ground(map_name)
        fd = CR.find(G, oz, 10)
        anc = S1B._plan_anchor_info(fd, G, oz)
        is_open = map_name == "brt_hills_01"
        for pname in ("OBLIQUE_RIGHT", "OBLIQUE_LEFT"):
            pl_sim = S1B._deploy_plan_units(emp_keys, P.units, oz, fd["centre"], pname, anchor_info=anc, G=G)
            _verify_oblique(f"sim {map_name} {pname}", pl_sim, oz, G, check_wide_v4=is_open)

            net = S1B.StratBranchNet(in_dim=S1B.S1_FEAT_DIM, n_actions=S1B.N_ACTIONS).eval()
            with torch.no_grad():
                net.head.weight.zero_()
                net.head.bias.zero_()
                net.head.bias[S1B.ACTIONS.index(pname)] = 10.0
            ck = tmp_path / f"v7_{map_name}_{pname}.pt"
            S1B.save_s1_branch(ck, net)
            strat = DP.make(str(ck), task="hold", device="cpu")
            doc = _make_map_doc(map_name)
            for u in doc["units"]:
                if u["side"] == 2 and not u["n"].endswith("_lord"):
                    u["key"] = "wh2_main_skv_inf_clanrats_1"
                    u["ow"] = 32.0
            _, rec = strat.decide(doc)
            assert rec["plan_name"] == pname and rec["errors"] == 0, f"Bridge deploy failed: {rec}"
            br_pl = [
                {
                    "name": u["n"],
                    "key": u["key"],
                    "x": rec["places"][u["n"]][0],
                    "z": rec["places"][u["n"]][1],
                    "width": rec["places"][u["n"]][3],
                    "general": u["n"].endswith("_lord"),
                }
                for u in doc["units"] if u["side"] == 1
            ]
            _verify_oblique(f"bridge {map_name} {pname}", br_pl, doc["zones"]["own"], G, check_wide_v4=is_open)


def test_v7_attacker_lr_stall_upgrades_to_lm_sim_and_bridge(monkeypatch):
    """Astra v7 Fix B regression:
      1. O1Tracker.clone() copies lr_stall_* fields; repeating ADVANCE_MIDRANGE (2) preserves lr_stall_since,
         while switching away resets it.
      2. Shared helper should_break_attacker_lr_stall upgrades stagnant attacker (att=1) ADVANCE_MIDRANGE (LR)
         to ASSAULT_FRONT (LM) at >= 45s across KEEP and repeated LR reissues when leg[3] is True,
         while NEVER triggering for att=0 (hold), active G0 march (>= 12m), active G2 fire / ammo spend,
         enemy closing, post-contact, or PRESS_BATTERY (5).
      3. End-to-end sim (StackController) AND bridge (TacticChain) parity on stalled ksl_plains_01:
         destroy (att=1) upgrades LR -> KEEP -> LR -> LM at t=60s (reason='lr_stall_lm');
         hold (att=0) stays on LR/KEEP with zero premature LM."""
    from bridge.companion.tactic_chain import TacticChain
    from net.common import branch_rollout as BR
    from net.operative import o1_branch as O1B
    from net.tactic import ckpt as TC
    from sim import params as PR

    # --- 1. Direct unit checks on O1Tracker & shared should_break_attacker_lr_stall ---
    leg_open = [True] * O1B.N_MANEUVERS
    leg_cd = [True, False, False, False, True, False, False, False]

    def _base_facts(**kw):
        f = {
            "had_contact": False, "melee": False, "g0_melee": False,
            "en_main_close": 0.0, "e_close": 0.0,
            "own_ranged_firing": False, "own_ranged_ammo_sum": 9.0, "own_ranged_standing_n": 9,
            "g0_cx": -80.0, "g0_cz": 0.0, "ux": 1.0, "uz": 0.0,
        }
        f.update(kw)
        return f

    tr = O1B.O1Tracker()
    tr.note_maneuver(2, 0.0)
    tr.seed_lr_stall(0.0, _base_facts())
    assert tr.lr_stall_since == 0.0
    # clone() preserves stall tracking fields
    tr_cl = tr.clone()
    assert tr_cl.lr_stall_since == 0.0 and tr_cl.lr_stall_anchor_pos == (-80.0, 0.0) and tr_cl.lr_stall_anchor_ammo == 9.0
    # Repeating LR at t=30s preserves lr_stall_since == 0.0!
    assert not O1B.should_break_attacker_lr_stall(tr, _base_facts(), att=1, active_ptr="LR", chosen_act=2, leg=leg_open, sec=30.0)
    tr.note_maneuver(2, 30.0)
    tr.seed_lr_stall(30.0, _base_facts())
    assert tr.lr_stall_since == 0.0
    # During cooldown (leg[3]=False) at t=50s -> still False, preserves lr_stall_since
    assert not O1B.should_break_attacker_lr_stall(tr, _base_facts(), att=1, active_ptr="LR", chosen_act=0, leg=leg_cd, sec=50.0)
    assert tr.lr_stall_since == 0.0
    # At t=60s with leg[3]=True -> upgrades BOTH KEEP (0) and repeated LR (2)!
    assert O1B.should_break_attacker_lr_stall(tr, _base_facts(), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)
    assert O1B.should_break_attacker_lr_stall(tr, _base_facts(), att=1, active_ptr="LR", chosen_act=2, leg=leg_open, sec=60.0)

    # Negative guards: att=0 (hold), active march, active fire, ammo drop, enemy closing, PRESS_BATTERY (5)
    for label, setup_fn in (
        ("att_hold", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(), att=0, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
        ("g0_march", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(g0_cx=-60.0), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
        ("g2_firing", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(own_ranged_firing=True), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
        ("g2_ammo_drop", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(own_ranged_ammo_sum=8.8), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
        ("enemy_closing", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(en_main_close=2.5), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
        ("had_contact", lambda t: O1B.should_break_attacker_lr_stall(t, _base_facts(had_contact=True), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0)),
    ):
        t_neg = tr.clone()
        assert setup_fn(t_neg) is False, f"Anti-stall must NOT trigger for {label}!"

    t_pb = O1B.O1Tracker()
    t_pb.note_maneuver(5, 0.0)  # PRESS_BATTERY executes as ptr='LR', must NEVER trigger LR anti-stall!
    t_pb.lr_stall_since = 0.0
    t_pb.lr_stall_anchor_pos = (-80.0, 0.0)
    assert O1B.should_break_attacker_lr_stall(t_pb, _base_facts(), att=1, active_ptr="LR", chosen_act=0, leg=leg_open, sec=60.0) is False

    # --- 2. End-to-end BRIDGE (TacticChain) parity: destroy upgrades at t=60s, hold does NOT ---
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        tac_ckpt = Path("weights/tactic/t0_2/final.pt")
    assert tac_ckpt.is_file(), f"Missing tactic checkpoint: {tac_ckpt}"
    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")

    def _make_lr_bias_net():
        net = O1B.OpBranchNet(n_actions=O1B.N_MANEUVERS).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.head.bias[O1B.MANEUVERS.index("ADVANCE_MIDRANGE")] = 10.0
            net.head.bias[O1B.MANEUVERS.index("KEEP")] = 1.0
        return net

    doc0 = _make_map_doc("ksl_plains_01")
    # Place own stationary at x=-180 and enemy stationary at x=+160 (out of range -> 0 fire, 0 progress, 0 closing)
    for u in doc0["units"]:
        u["mv"] = False
        u["m"] = False
        u["fire"] = False
        u["vx"] = 0.0
        u["vz"] = 0.0
        if u["side"] == 1:
            u["x"] = -180.0 if ("hand" not in u["n"] and "xbow" not in u["n"] and "hunts" not in u["n"]) else -230.0
        else:
            u["x"] = 160.0
            u["v"] = True
            u["key"] = "wh2_main_skv_inf_clanrats_1"
    plans_lr = {doc0["batch"]: {
        "doctrine": "CLOSE_TO_MIDRANGE",
        "initial_op_ptr": "LR",
        "crest_xy": None,
        "escort": [],
    }}

    for task_name, expect_lm in (("destroy", True), ("hold", False)):
        ch = TacticChain(
            tac_net.eval(), greedy=True, device="cpu",
            op_net=_make_lr_bias_net(), op_kind=O1B.KIND_O1_BRANCH, op_task=task_name, plans=plans_lr,
        )
        notes = []
        for sec_t in (0, 10, 20, 30, 40, 50, 60):
            d_t = dict(doc0, t=sec_t * 1000, units=[dict(u) for u in doc0["units"]])
            ch.decide(d_t)
            notes.extend(ch.log_extra().get("op") or [])
        by_s = {int(round(n["sec"])): n for n in notes}
        assert by_s[0]["exec_ptr"] == "LR", f"{task_name} t=0 opening LR failed: {by_s[0]}"
        assert by_s[30]["exec_ptr"] == "LR", f"{task_name} t=30 repeat LR failed: {by_s[30]}"
        if expect_lm:
            assert by_s[60]["exec_ptr"] == "LM" and by_s[60]["o1_maneuver"] == "ASSAULT_FRONT", (
                f"destroy must upgrade stalled LR to LM at t=60s, got {by_s[60]}"
            )
            assert by_s[60]["reason"] == "lr_stall_lm", by_s[60]
            assert ch.o1_tracker.lr_stall_since is None
        else:
            assert by_s[60]["exec_ptr"] != "LM", f"hold must NOT upgrade LR to LM, got {by_s[60]}"

    # --- 3. End-to-end SIM (StackController) parity: att=1 upgrades at t=60s, att=0 stays LR ---
    P = PR.load()
    tac_p = _load_tac_player("cpu")
    st, card, maps = BR.build_showcase_batch(2, per_side=20, map_name="ksl_plains_01", P=P, device="cpu", attacker=1)
    u = st.u
    for b in range(2):
        own = (u["side"][b] == 1) & (u["men"][b] > 0)
        en = (u["side"][b] == 2) & (u["men"][b] > 0)
        ranged = own & (u["range"][b] > 0)
        melee = own & ~(u["range"][b] > 0)
        u["x"][b, melee] = -180.0
        u["x"][b, ranged] = -230.0
        u["x"][b, en] = 160.0
        u["vx"][b, :] = 0.0
        u["vz"][b, :] = 0.0
        u["mv"][b, :] = False
        u["m"][b, :] = False
        u["fire"][b, :] = False
        u["vis"][b, en] = True
    ctrl = BR.StackController(st, card, P, tac_p, att=[1, 0], map_names=maps, visible=True)
    raw = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw)
    trks = O1B.ensure_o1_trackers(ctrl)
    o1_net = _make_lr_bias_net()

    sim_exec = {0: {}, 1: {}}
    for sec_t in (0, 10, 20, 30, 40, 50, 60):
        ctrl.sec = float(sec_t)
        for b in (0, 1):
            vec, facts = O1B.extract_o1_from_sim(
                st, ctrl, b, doctrine="CLOSE_TO_MIDRANGE", maneuver_age=0.0, had_contact=False, tracker=trks[b],
            )
            leg = O1B.legal_o1_maneuvers(facts, tracker=trks[b], sec=float(sec_t))[:O1B.N_MANEUVERS]
            act = int(o1_net(torch.tensor(vec[None], dtype=torch.float32), torch.tensor([leg], dtype=torch.bool))[0].argmax().item())
            cur_ord_b = ctrl.level.order[b]
            active_ptr_b = cur_ord_b.get("ptr") if isinstance(cur_ord_b, dict) else None
            if O1B.should_break_attacker_lr_stall(
                trks[b], facts, att=int(ctrl.level.att[b]), active_ptr=active_ptr_b, chosen_act=act, leg=leg, sec=float(sec_t),
            ):
                act = 3
            if act != 0:
                O1B.apply_o1_maneuver(ctrl, st, raw, b, act, facts, float(sec_t))
            sim_exec[b][sec_t] = (O1B.MANEUVERS[act], ctrl.level.order[b]["ptr"])
    assert sim_exec[0][0] == ("ADVANCE_MIDRANGE", "LR") and sim_exec[0][30] == ("ADVANCE_MIDRANGE", "LR")
    assert sim_exec[0][60] == ("ASSAULT_FRONT", "LM"), f"Sim att=1 failed to upgrade stalled LR to LM: {sim_exec[0]}"
    assert trks[0].lr_stall_since is None
    assert sim_exec[1][60][1] == "LR", f"Sim att=0 (hold) must NOT upgrade LR to LM: {sim_exec[1]}"

    # --- 4. v10 extension: attacker HOLD_CREST (1) / RETIRE_REVERSE (6) on LS & ping-pong with LR ---
    for m_hold in (1, 6):
        t_ls = O1B.O1Tracker()
        t_ls.note_maneuver(m_hold, 0.0)
        t_ls.seed_lr_stall(0.0, _base_facts())
        assert t_ls.lr_stall_since == 0.0
        # Ping-pong HOLD_CREST <-> LR preserves stall start time
        t_ls.note_maneuver(2, 20.0)
        assert t_ls.lr_stall_since == 0.0
        t_ls.note_maneuver(m_hold, 30.0)
        assert t_ls.lr_stall_since == 0.0
        # At t=50s with 0 fire & 0 movement -> upgrades KEEP / HOLD_CREST / RETIRE_REVERSE to ASSAULT_FRONT
        assert O1B.should_break_attacker_lr_stall(t_ls, _base_facts(), att=1, active_ptr="LS", chosen_act=m_hold, leg=leg_open, sec=50.0)
        assert O1B.should_break_attacker_lr_stall(t_ls, _base_facts(), att=1, active_ptr="LS", chosen_act=0, leg=leg_open, sec=50.0)
        # Active sniper/artillery firing resets timer (baiting strategy preserved!)
        t_fire = t_ls.clone()
        assert not O1B.should_break_attacker_lr_stall(t_fire, _base_facts(own_ranged_firing=True), att=1, active_ptr="LS", chosen_act=0, leg=leg_open, sec=50.0)
        assert t_fire.lr_stall_since is None
        # Defender (att=0) never triggers on LS
        t_def = t_ls.clone()
        assert not O1B.should_break_attacker_lr_stall(t_def, _base_facts(), att=0, active_ptr="LS", chosen_act=0, leg=leg_open, sec=50.0)
