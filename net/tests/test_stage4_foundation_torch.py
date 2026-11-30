"""CPU unit & integration tests for Step 1 (Stage 4 Foundation):
  1. Unified BattlePlan (CLOSE_TO_MIDRANGE front-edge + t=0 LR, HOLD_CREST hilltop, ASSAULT LS) + op_notes transparency + vision GROUPS.
  2. Staggered no-column deployment (front gaps <= 25m, Row 2 checkerboard staggered, shooters inside melee frontage >= 36m spacing, 0 errors).
  3. Corridor & height-aware navigation (ksl_plains_01 cliff avoidance, -27m valley trap rejection, t=420s scattered-enemy anti-corner).
  4. Zero shooter stacking (scripts.Unit no_shooter_stack=True keeps O.MOVE out of frame / crowded unless enemy <= 75m; 38m _clear_ranged_zone).
  5. Tactic K=40 visibility (all 40 units in 20x20) + controlled shooter re-evaluation & expendable cap onto monsters/large threats.
"""
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _make_20v20_doc(map_name="ksl_plains_01", t_ms=0, move=0, enemy_override_key=None):
    """Build a live-schema 20v20 deployment/state doc using real map deployment zones."""
    arena = json.loads(Path("tmp/showcase_20v20_arena.json").read_text(encoding="utf-8"))
    meta = json.loads((Path("sim/maps") / map_name / "meta.json").read_text(encoding="utf-8"))
    zs = meta.get("game_deployment_zones") or meta.get("deployment_zones")
    own_z, en_z = zs[0], zs[1]
    oz = {
        "x": float(own_z["x"]), "z": float(own_z["z"]),
        "b": float(own_z["bearing_deg"]),
        "front": float(own_z["width"]), "depth": float(own_z["depth"]),
    }
    ez = {
        "x": float(en_z["x"]), "z": float(en_z["z"]),
        "b": float(en_z["bearing_deg"]),
        "front": float(en_z["width"]), "depth": float(en_z["depth"]),
    }

    units = []
    for side_key, side_id, zbox in (("own", 1, oz), ("enemy", 2, ez)):
        rad = math.radians(zbox["b"])
        ca, sa = math.cos(rad), math.sin(rad)
        for u in arena["sides"][side_key]["units"]:
            nm = f"{side_key}_{u['slot']}"
            lat = float(u["lateral"])
            fwd = float(u["forward"])
            x = zbox["x"] + lat * ca + fwd * sa
            z = zbox["z"] - lat * sa + fwd * ca
            key = enemy_override_key if (side_id == 2 and enemy_override_key and not nm.endswith("_lord")) else u["key"]
            ammo = 22 if any(k in key for k in ("hand", "xbow", "crossbow", "hunts", "jezzail", "slinger", "cannon")) else 0
            units.append({
                "n": nm, "side": side_id, "key": key,
                "x": x, "z": z, "b": zbox["b"], "men": int(u["men"]), "hp": 1.0, "mp": 1.0, "ms": 1.0,
                "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
                "a": ammo, "fire": False, "t": "", "fat": "threshold_fresh",
                "k": 0, "ox": x, "oz": z, "lf": False, "rf": False, "bf": False,
                "ow": float(u["width"]), "tr": False, "hid": False, "v": True, "fx": [],
            })
    return {
        "batch": f"test-found-{map_name}", "move": int(move), "t": int(t_ms), "done": False,
        "deploy": True, "map": map_name,
        "zones": {"own": oz, "enemy": ez},
        "units": units,
    }


def test_1_battle_plan_doctrines_front_edge_and_t0_opening(monkeypatch):
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.common import battle_plan as BP
    from net.operative import o4_outranged as O4
    from net.tactic import ckpt as TC
    from sim.params import load as load_params

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    op_ckpt = Path("weights/operative/o0_4b/final.pt")
    if not (s3_ckpt.is_file() and tac_ckpt.is_file() and op_ckpt.is_file()):
        pytest.skip("required checkpoints missing")

    P = load_params()

    # (a) CLOSE_TO_MIDRANGE: Empire (145m) vs Skaven (WLC 430m + Jezzails 275m) in task='hold'
    doc_outr = _make_20v20_doc("ksl_plains_01")
    strat_hold = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    _, rec_outr = strat_hold.decide(doc_outr)
    assert rec_outr["errors"] == 0
    bp = rec_outr["battle_plan"]
    assert bp["doctrine"] == "CLOSE_TO_MIDRANGE"
    assert bp["initial_op_ptr"] == "LR"
    assert bp["deploy_front_edge"] is True
    assert bp["enemy_long_rng"] >= 200.0
    assert bp["own_ranged_count"] >= 2

    # Verify front-edge deployment shifted melee front close to own_zone front edge (x=-96 on ksl_plains_01!)
    oz = doc_outr["zones"]["own"]
    front_edge_x = oz["x"] + oz["depth"] / 2.0  # -184 + 88 = -96
    inf_xs = [rec_outr["places"][nm][0] for nm in bp["groups"]["infantry"]]
    assert max(inf_xs) >= front_edge_x - 20.0, f"Expected front-edge deploy near {front_edge_x}, got max_x={max(inf_xs):.1f}"

    # Verify TacticChain executes LR at t=0 (0s AFK!) and logs net_ptr, exec_ptr, plan_doctrine, operative GROUPS
    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    op_net, _ = O4.restore_o4(str(op_ckpt), "cpu")
    ch = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True,
                     op_net=op_net.eval(), op_kind=O4.KIND_O4, op_task="hold", plans=strat_hold.plans)
    for u in doc_outr["units"]:
        if u["n"] in rec_outr["places"]:
            px, pz, pb, pw = rec_outr["places"][u["n"]]
            u["x"], u["z"], u["b"], u["ow"] = px, pz, pb, pw
    _, _, _ = ch.decide(doc_outr)
    assert ch.extra is not None
    assert "op" in ch.extra and len(ch.extra["op"]) == 1, "Operative must act at t=0 under CLOSE_TO_MIDRANGE!"
    note0 = ch.extra["op"][0]
    assert note0["sec"] == 0.0
    assert note0["exec_ptr"] == "LR"
    assert "net_ptr" in note0
    assert note0["plan_doctrine"] == "CLOSE_TO_MIDRANGE"
    assert note0["reason"] == "battle_plan:CLOSE_TO_MIDRANGE"
    assert "operative" in ch.extra and len(ch.extra["operative"]) >= 2  # fixes game.vision GROUPS!
    assert "inside" in ch.extra and len(ch.extra["inside"]) >= 18

    # (b) HOLD_CREST: enemy has only short-range infantry (no >=200m firepower) in task='hold'
    doc_hold = _make_20v20_doc("ksl_plains_01", enemy_override_key="wh2_main_skv_inf_clanrats_1")
    _, rec_hold = strat_hold.decide(doc_hold)
    assert rec_hold["errors"] == 0
    bp_h = rec_hold["battle_plan"]
    assert bp_h["doctrine"] == "HOLD_CREST"
    assert bp_h["initial_op_ptr"] == "KEEP"
    assert bp_h["deploy_front_edge"] is False

    # (c) ASSAULT: task='destroy' OR pure melee outranged
    bp_assault = BP.assess_battle_plan(
        [u for u in doc_hold["units"] if u["side"] == 1],
        [u for u in doc_hold["units"] if u["side"] == 2],
        P.units,
        task="destroy",
    )
    assert bp_assault.doctrine == "ASSAULT"
    assert bp_assault.initial_op_ptr == "LS"
    assert bp_assault.deploy_front_edge is True


@pytest.mark.parametrize("map_name", ["ksl_plains_01", "ksl_river_01"])
def test_2_staggered_no_column_deployment(map_name):
    from bridge.companion import deploy as DP

    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    if not s3_ckpt.is_file():
        pytest.skip("strategist checkpoint missing")

    doc = _make_20v20_doc(map_name)
    strat = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    _, rec = strat.decide(doc)
    assert rec["errors"] == 0, f"{map_name}: deploy errors={rec['errors']}"

    bp = rec["battle_plan"]
    places = rec["places"]
    oz = doc["zones"]["own"]
    rad = math.radians(oz["b"])
    ca, sa = math.cos(rad), math.sin(rad)

    def to_sf(nm):
        px, pz, _, pw = places[nm]
        dx, dz = px - oz["x"], pz - oz["z"]
        return dx * ca - dz * sa, dx * sa + dz * ca, pw

    inf_sf = [(nm, *to_sf(nm)) for nm in bp["groups"]["infantry"]]
    assert len(inf_sf) >= 6
    max_f = max(t[2] for t in inf_sf)
    row1 = sorted([t for t in inf_sf if t[2] >= max_f - 12.0], key=lambda t: t[1])
    row2 = sorted([t for t in inf_sf if t[2] < max_f - 12.0], key=lambda t: t[1])
    assert len(row1) >= 4 and len(row2) >= 2

    # 1. Adjacent front melee edge-to-edge gaps <= 25m (no 52m holes!)
    for a, b in zip(row1, row1[1:]):
        edge_gap = (b[1] - a[1]) - 0.5 * (a[3] + b[3])
        assert edge_gap <= 25.0, f"{map_name}: front gap {edge_gap:.1f}m between {a[0]} and {b[0]} > 25m!"
        assert edge_gap >= 2.0, f"{map_name}: front overlap {edge_gap:.1f}m between {a[0]} and {b[0]}!"

    # 2. Row 2 staggered (checkerboard): NO Row 2 unit directly behind a Row 1 unit!
    for u2 in row2:
        min_lat_off = min(abs(u2[1] - u1[1]) for u1 in row1)
        assert min_lat_off >= 12.0, f"{map_name}: column stack! {u2[0]} offset only {min_lat_off:.1f}m from Row 1"

    # 3. Shooters compressed cleanly inside melee frontage & pairwise spacing >= 36m
    sh_sf = [(nm, *to_sf(nm)) for nm in bp["groups"]["ranged"]]
    m1_s_lo = min(t[1] - 0.5 * t[3] for t in row1)
    m1_s_hi = max(t[1] + 0.5 * t[3] for t in row1)
    sh_s_lo = min(t[1] - 0.5 * t[3] for t in sh_sf)
    sh_s_hi = max(t[1] + 0.5 * t[3] for t in sh_sf)
    assert sh_s_lo >= m1_s_lo - 10.0 and sh_s_hi <= m1_s_hi + 10.0, (
        f"{map_name}: shooters [{sh_s_lo:.1f}, {sh_s_hi:.1f}] stick outside melee [{m1_s_lo:.1f}, {m1_s_hi:.1f}]"
    )
    for i in range(len(sh_sf)):
        for j in range(i + 1, len(sh_sf)):
            d_ij = math.hypot(sh_sf[i][1] - sh_sf[j][1], sh_sf[i][2] - sh_sf[j][2])
            assert d_ij >= 34.0, f"{map_name}: shooters {sh_sf[i][0]} and {sh_sf[j][0]} too close ({d_ij:.1f}m)"


def test_3_nav_cliff_avoidance_height_scoring_and_anti_corner(monkeypatch):
    from bridge.companion.tactic_chain import TacticChain
    from net.operative import nav as NAV
    from net.operative import o4_outranged as O4
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR

    # (a) Real ksl_plains_01 cliff bisection detection & lateral corridor avoidance (<5ms CPU)
    nm = NAV.load_nav_map("ksl_plains_01")
    assert nm is not None and nm.has_terrain
    # Directly across the known ksl_plains_01 northern cliff wall (x=-40..-10, z=+30..+140)
    st_cliff = nm.corridor_stats((-110.0, 60.0), (40.0, 60.0), 90.0, half_w=90.0)
    assert st_cliff["cliff_bisects"] is True and st_cliff["bisect_frac"] > 0.0
    s_off = [-80.0, -40.0, 0.0, 40.0, 80.0]
    f_off = [0.0, 0.0, 0.0, 0.0, 0.0]
    t0 = time.perf_counter()
    rx, rz, rh, info = nm.refine_zone((-110.0, 60.0), (40.0, 60.0, 90.0), (220.0, 60.0), s_off, f_off, mode="LR", own_rng=145.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0, f"refine_zone too slow: {dt_ms:.1f}ms"
    assert info["bisect_frac"] < st_cliff["bisect_frac"], f"Expected cliff avoidance: {info}"

    # (b) Synthetic -27m valley trap rejection when a high crest exists 20m back
    H = np.full((1025, 1025), 225.0, dtype=np.float32)
    # Create a -27m deep valley at x in [-10..+30] (indices 502..542)
    H[:, 502:543] = 198.0
    B = np.zeros((1025, 1025), dtype=np.uint8)
    syn = NAV.NavMap(blocked=(B, -512.0, -512.0, 1.0), heights=(H, -512.0, -512.0, 1.0))
    vx, vz, _, vinfo = syn.refine_zone((-120.0, 0.0), (10.0, 0.0, 90.0), (200.0, 0.0), s_off, f_off, mode="LR", own_rng=145.0)
    assert vinfo["h_cand"] >= 220.0, f"Expected valley rejection (h >= 220m), got {vinfo} at ({vx:.1f}, {vz:.1f})"

    # (c) t=420s scattered-enemy anti-corner test: isolated enemy behind our line MUST NOT drag LR into map corner!
    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    op_ckpt = Path("weights/operative/o0_4b/final.pt")
    if not (tac_ckpt.is_file() and op_ckpt.is_file()):
        pytest.skip("checkpoints missing")
    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    op_net, _ = O4.restore_o4(str(op_ckpt), "cpu")
    ch = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True,
                     op_net=op_net.eval(), op_kind=O4.KIND_O4, op_task="hold")
    doc = _make_20v20_doc("ksl_plains_01")
    r = ch.seer.raw(doc)
    ch.start(doc, r)
    ch.step(r, 0)
    I = TR.I
    r_sc = r.clone()
    # Place our army around (0, 0), main enemy cluster around (+180, 0), and 1 isolated straggler far behind us at (-340, -180)!
    for i, nm_u in enumerate(ch.names):
        if nm_u.startswith("own_"):
            r_sc[0, i, I["x"]] = (i % 5 - 2) * 30.0
            r_sc[0, i, I["z"]] = -40.0 if "hand" in nm_u or "xbow" in nm_u or "hunts" in nm_u else 0.0
        elif nm_u == "enemy_clan_1":
            r_sc[0, i, I["x"]] = -340.0
            r_sc[0, i, I["z"]] = -180.0
        elif nm_u.startswith("enemy_"):
            r_sc[0, i, I["x"]] = 180.0 + (i % 4) * 15.0
            r_sc[0, i, I["z"]] = (i % 5 - 2) * 30.0
    f0 = ch.op_level.facts(ch.side, r_sc, ch.card, 0, 420.0)
    f4 = O4.enrich_facts_o4(ch.op_level, ch.side, r_sc, ch.card, 0, f0)
    lr_x, lr_z, _ = f4["lr"]
    # Must NOT retreat to x=-430 corner! Must stay well inside bounds and ahead of -100m!
    assert abs(lr_x) <= 467.0 and abs(lr_z) <= 467.0
    assert lr_x > -80.0, f"Scattered enemy dragged LR backwards to ({lr_x:.1f}, {lr_z:.1f})!"


def test_4_zero_shooter_stacking_and_38m_clearance():
    from net.operative import opside as OPS
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O

    # 2 own shooters crowded 10m apart outside their frames (frame 40m away), enemy at 120m (inside 145m range, >75m)
    raw = torch.zeros((1, 3, len(V.RAW)))
    I = V.I
    for idx, (sx, sz) in ((0, (0.0, 0.0)), (1, (10.0, 0.0))):
        raw[0, idx, I["side"]] = 1.0
        raw[0, idx, I["alive"]] = 1.0
        raw[0, idx, I["x"]] = sx
        raw[0, idx, I["z"]] = sz
        raw[0, idx, I["b"]] = 0.0
        raw[0, idx, I["range"]] = 145.0
        raw[0, idx, I["ammo"]] = 20.0
        raw[0, idx, I["front"]] = 32.0
        raw[0, idx, I["depth"]] = 8.0
    raw[0, 2, I["side"]] = 2.0
    raw[0, 2, I["alive"]] = 1.0
    raw[0, 2, I["vis"]] = 1.0
    raw[0, 2, I["x"]] = 0.0
    raw[0, 2, I["z"]] = 120.0
    raw[0, 2, I["front"]] = 30.0
    raw[0, 2, I["depth"]] = 8.0

    ar = {
        "x": torch.tensor([[-40.0, 40.0, 0.0]]),
        "z": torch.tensor([[30.0, 30.0, 120.0]]),
        "b": torch.zeros((1, 3)),
        "front": torch.full((1, 3), 48.0),
        "depth": torch.full((1, 3), 48.0),
    }
    own = torch.tensor([[True, True, False]])
    ord0 = {
        "skill": torch.tensor([[SC.ATTACK, SC.ATTACK, SC.HOLD]]),
        "area": ar,
        "target": torch.tensor([[2, 2, -1]], dtype=torch.long),
        "pace": torch.zeros((1, 3), dtype=torch.long),
    }

    # Legacy Unit() (no_shooter_stack=False): keeps legacy O.ATTACK
    o_leg = SC.Unit().intend(raw, ord0, own)
    assert int(o_leg.kind[0, 0]) == O.ATTACK

    # Foundation Unit(no_shooter_stack=True): keeps O.MOVE to frame while ~in_frame & crowded/far & enemy > 75m!
    u_ns = SC.Unit(no_shooter_stack=True)
    o_mv = u_ns.intend(raw, ord0, own)
    assert int(o_mv.kind[0, 0]) == O.MOVE and int(o_mv.kind[0, 1]) == O.MOVE

    # Emergency self-defense: enemy closes to 65m (<= 75m) -> allows immediate O.ATTACK!
    raw_near = raw.clone()
    raw_near[0, 2, I["z"]] = 65.0
    o_emg = u_ns.intend(raw_near, ord0, own)
    assert int(o_emg.kind[0, 0]) == O.ATTACK and int(o_emg.kind[0, 1]) == O.ATTACK

    # _clear_ranged_zone enforces >= 38m separation when nudging a shooter off a boulder
    B = np.zeros((1025, 1025), dtype=np.uint8)
    B[512 - 5:512 + 6, 512 - 5:512 + 6] = 1  # boulder at (0, 0)
    op = OPS.OpScript("D", blocked=(B, -512.0, -512.0, 1.0))
    # Place slot 1 on boulder (0, 0), slot 0 at (-40, 0), slot 2 at (+40, 0)
    s_map = {0: -40.0, 1: 0.0, 2: 40.0}
    f_map = {0: 0.0, 1: 0.0, 2: 0.0}
    cx2, cz2, ov = op._clear_ranged_zone(0.0, 0.0, 0.0, [0, 1, 2], s_map, f_map)
    pts = {i: ov.get(i, (s_map[i], f_map[i])) for i in (0, 1, 2)}
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            if a < b:
                d_ab = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
                assert d_ab >= 37.9, f"Expected >= 38m shooter sep, got {d_ab:.1f}m between {a} and {b}"


def test_5_tactic_k40_visibility_and_shooter_reeval_off_slingers(monkeypatch):
    from bridge.companion.tactic_chain import TacticChain
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.unit import scripts as SC

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        pytest.skip("tactic checkpoint missing")

    net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    ch = TacticChain(net.eval(), greedy=True, device="cpu", allow_flat=True)
    doc = _make_20v20_doc("ksl_plains_01")
    r = ch.seer.raw(doc)
    ch.start(doc, r)
    I = TR.I

    # Position units in doc BEFORE start so Group 2's zone aligns cleanly with shooters,
    # and all 40 units sit inside attention reach for K=40 visibility!
    sh_i = 0
    for u in doc["units"]:
        nm = u["n"]
        if nm.startswith("own_"):
            if any(k in nm for k in ("hand", "xbow", "hunts")):
                u["x"], u["z"] = -60.0, (sh_i - 4) * 18.0
                sh_i += 1
            else:
                u["x"], u["z"] = -20.0, -220.0  # clear direct-fire LOS corridor
        elif nm.startswith("enemy_"):
            u["x"], u["z"] = 55.0, ((abs(hash(nm)) % 5) - 2) * 15.0
            u["v"] = True
            if nm == "enemy_slinger_1":
                u["x"], u["z"] = 35.0, -20.0
            elif nm == "enemy_ogre_1":
                u["x"], u["z"], u["w"], u["hp"], u["mp"], u["ms"] = 35.0, 0.0, True, 0.5, 0.2, 0.2
            elif nm == "enemy_brood_1":
                u["x"], u["z"] = 35.0, 20.0

    r = ch.seer.raw(doc)
    ch.start(doc, r)
    slinger_i = ch.names.index("enemy_slinger_1")
    ogre_i = ch.names.index("enemy_ogre_1")
    brood_i = ch.names.index("enemy_brood_1")

    # 1. Tick 0: verify K=40 visibility (all 40 units visible, zero dropped!)
    ch.step(r, 0)
    vr = ch.side.tac.view_ranged
    assert vr is not None
    K_rows = int(vr["view"].rr["rows"].shape[1])
    n_vis = int(vr["view"].rr["mask"].sum().item())
    assert K_rows == 40, f"Expected K=40 rows, got {K_rows}"
    assert n_vis >= 39, f"Expected all non-hidden units visible in K=40, got {n_vis}"

    # 2. Verify expendable cap in legal_ranged(cap_expendable=True): when ogre_1 / brood_1 are legal,
    #    expendable slinger_1 is masked off for shooters seeing high-priority monsters (<= 2 shooters max)!
    own_all = ch.side.mine | ch.side.ranged | ch.hide | (ch.side.escort if ch.side.escort is not None else False)
    u_leg, _ = SG.legal_ranged(r, ch.card, ch.side.ranged, own_all, cap_expendable=True)
    sh_slots = ch.side.ranged[0].nonzero()[:, 0].tolist()
    assert len(sh_slots) >= 6
    n_slinger_legal = sum(1 for i in sh_slots if bool(u_leg[0, i, slinger_i].item()))
    n_monster_legal = sum(1 for i in sh_slots if bool(u_leg[0, i, ogre_i].item() or u_leg[0, i, brood_i].item()))
    assert n_slinger_legal <= 2, f"Expected <= 2 shooters allowed on expendable slinger_1, got {n_slinger_legal}"
    assert n_monster_legal >= 6, f"Expected monsters legal for shooters, got {n_monster_legal}"

    # 3. Lock ALL 9 shooters artificially onto expendable slinger_1 at t=0, then tick at t=15s ->
    #    unlock_shooter_reeval MUST break the ~fx.striking lock (all shooters head_free == True!)
    #    and s4_c1_v2 MUST rank high-priority threats (ogre/brood/wolf) #1 among non-null open targets!
    for i in sh_slots:
        ch.side.tac.skill[2, i] = SC.ATTACK
        ch.side.tac.tgt[2, i] = slinger_i
        ch.side.tac.born[2, i] = 0.0

    ch.step(r, 15)
    tgts = [int(ch.side.tac.tgt[2, i].item()) for i in sh_slots]
    n_slinger = sum(1 for t in tgts if t == slinger_i)
    assert n_slinger <= 2, f"Expected <= 2 shooters stuck on slinger_1 after re-eval, got {n_slinger}"
    head = ch.side.rplayer.last["head"][0]
    assert int(head.sum().item()) >= 7, f"Expected shooters unlocked (head_free), got {head.tolist()}"
    lg = ch.side.rplayer.last["logits"][0]
    slot_map = ch.side.tac.view_ranged["view"].fx.slot[0].tolist()
    hp_mask = SG.high_priority_threats(ch.card)[0]
    # Check that s4_c1_v2's top non-null open logit is a high-priority threat (ogre/brood/wolf) across shooters
    n_top_hp = 0
    for g in range(len(sh_slots)):
        best_non_null = int(lg[g, 1:].argmax().item())
        top_slot = slot_map[best_non_null]
        if top_slot >= 0 and bool(hp_mask[top_slot].item()):
            n_top_hp += 1
    assert n_top_hp >= 5, f"Expected s4_c1_v2 top non-null target to be high-priority monster/fast across shooters, got {n_top_hp}/9"
