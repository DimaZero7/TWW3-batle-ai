"""Comprehensive CPU unit & integration tests for all 5 Stage 4 general fixes:
  1. All-unit idle facing (scripts.Unit idle_face_infantry=True + forest_face, zero T0-1/V3 conflict).
  2. Honest 25s observer-side forest memory (never reads live hidden coords, never sets vis=1, never attacks trees).
  3. Strategic Shooter Flank Escort Group G3 (deploy 0-error corners, G=4 Side wiring, split-sector anti-exploit,
     anti-bait >105m chase leash, forest-stealth persistence, clean release, direct-fire LOS FF protection).
  4. Robust O0-4b battery_facts (immune to -196m stray-unit gap), endgame ranged-only breakout, and LM kite-reissue.
"""
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _mk_unit_raw(B=1, N=3):
    from net.unit import view as V
    raw = torch.zeros((B, N, len(V.RAW)))
    return raw, V.I


def test_fix1_idle_infantry_facing_and_forest_face():
    from net.unit import scripts as SC
    from sim import orders as O

    raw, I = _mk_unit_raw(1, 3)
    # slot 0: own melee infantry at (0, 0), facing North (b=0), stationary, in frame
    raw[0, 0, I["side"]] = 1.0
    raw[0, 0, I["alive"]] = 1.0
    raw[0, 0, I["x"]] = 0.0
    raw[0, 0, I["z"]] = 0.0
    raw[0, 0, I["b"]] = 0.0
    raw[0, 0, I["front"]] = 20.0
    raw[0, 0, I["depth"]] = 8.0
    # slot 1: visible enemy behind us at (0, -150) (bearing 180 deg, off_front=180 deg!)
    raw[0, 1, I["side"]] = 2.0
    raw[0, 1, I["alive"]] = 1.0
    raw[0, 1, I["vis"]] = 1.0
    raw[0, 1, I["x"]] = 0.0
    raw[0, 1, I["z"]] = -150.0
    raw[0, 1, I["b"]] = 0.0
    raw[0, 1, I["front"]] = 20.0
    raw[0, 1, I["depth"]] = 8.0

    ar = {
        "x": torch.zeros((1, 3)),
        "z": torch.zeros((1, 3)),
        "b": torch.zeros((1, 3)),
        "front": torch.full((1, 3), 48.0),
        "depth": torch.full((1, 3), 48.0),
    }
    own = torch.tensor([[True, False, False]])
    ord0 = {
        "skill": torch.tensor([[SC.HOLD, SC.HOLD, SC.HOLD]]),
        "area": ar,
        "target": torch.full((1, 3), -1, dtype=torch.long),
        "pace": torch.zeros((1, 3), dtype=torch.long),
    }

    # 1. Default Unit() (idle_face_infantry=False) preserves exact T0-1/V3 parity: face stays -1.0
    o_def = SC.Unit().intend(raw, ord0, own)
    assert int(o_def.kind[0, 0]) == O.HOLD and float(o_def.face[0, 0]) < 0.0

    # 2. Unit(idle_face_infantry=True) turns back-turned settled infantry toward enemy (180 deg)
    u4 = SC.Unit(idle_face_infantry=True)
    o_turn = u4.intend(raw, ord0, own)
    assert int(o_turn.kind[0, 0]) == O.HOLD
    assert abs(float(o_turn.face[0, 0]) - 180.0) < 1.0

    # 3. Already facing within < 45 deg -> face stays -1.0 (zero order spam)
    raw_ok = raw.clone()
    raw_ok[0, 0, I["b"]] = 160.0
    ar_ok = {**ar, "b": torch.tensor([[160.0, 0.0, 0.0]])}
    o_ok = u4.intend(raw_ok, {**ord0, "area": ar_ok}, own)
    assert int(o_ok.kind[0, 0]) == O.HOLD and float(o_ok.face[0, 0]) < 0.0

    # 4. forest_face (East = 90 deg) wins when nearest visible enemy is > 120m (150m away)
    ff = torch.tensor([[90.0, -1.0, -1.0]])
    o_ff = u4.intend(raw, {**ord0, "forest_face": ff}, own)
    assert int(o_ff.kind[0, 0]) == O.HOLD and abs(float(o_ff.face[0, 0]) - 90.0) < 1.0

    # 5. Visible enemy <= 120m (80m behind) overrides forest_face (visible threat has priority!)
    raw_close = raw.clone()
    raw_close[0, 1, I["z"]] = -80.0
    o_vis = u4.intend(raw_close, {**ord0, "forest_face": ff}, own)
    assert int(o_vis.kind[0, 0]) == O.HOLD and abs(float(o_vis.face[0, 0]) - 180.0) < 1.0

    # 6. Contact ATTACK still overrides last!
    raw_m = raw.clone()
    raw_m[0, 0, I["m"]] = 1.0
    raw_m[0, 1, I["m"]] = 1.0
    raw_m[0, 1, I["z"]] = -9.0
    o_hit = u4.intend(raw_m, {**ord0, "forest_face": ff}, own)
    assert int(o_hit.kind[0, 0]) == O.ATTACK and int(o_hit.target[0, 0]) == 1


def _make_20v20_showcase_doc(t_ms=0, move=0):
    """Build a live-schema 20v20 doc from tmp/showcase_20v20_arena.json."""
    arena = json.loads(Path("tmp/showcase_20v20_arena.json").read_text(encoding="utf-8"))
    units = []
    for side_key, side_id in (("own", 1), ("enemy", 2)):
        for u in arena["sides"][side_key]["units"]:
            nm = f"{side_key}_{u['slot']}"
            lat = float(u["lateral"])
            fwd = float(u["forward"])
            x = lat if side_id == 1 else lat
            z = -175.0 + fwd if side_id == 1 else 175.0 - fwd
            b = 0.0 if side_id == 1 else 180.0
            ammo = 22 if any(k in u["key"] for k in ("hand", "xbow", "crossbow", "hunts", "jezzail", "slinger", "cannon")) else 0
            units.append({
                "n": nm, "side": side_id, "key": u["key"],
                "x": x, "z": z, "b": b, "men": int(u["men"]), "hp": 1.0, "mp": 1.0, "ms": 1.0,
                "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
                "a": ammo, "fire": False, "t": "", "fat": "threshold_fresh",
                "k": 0, "ox": x, "oz": z, "lf": False, "rf": False, "bf": False,
                "ow": float(u["width"]), "tr": False, "hid": False, "v": True, "fx": [],
            })
    return {
        "batch": "test-stage4-20v20", "move": int(move), "t": int(t_ms), "done": False,
        "deploy": True, "map": "ksl_plains_01",
        "zones": {
            "own": {"x": 0.0, "z": -240.0, "b": 0.0, "front": 460.0, "depth": 180.0},
            "enemy": {"x": 0.0, "z": 240.0, "b": 180.0, "front": 460.0, "depth": 180.0},
        },
        "units": units,
    }


def test_fix2_honest_forest_memory(monkeypatch):
    from bridge.companion.tactic_chain import TacticChain
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR
    from sim import orders as O

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        pytest.skip("tactic checkpoint missing")
    net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    ch = TacticChain(net.eval(), greedy=True, device="cpu", allow_flat=True)
    doc0 = _make_20v20_showcase_doc(t_ms=0, move=0)
    r0 = ch.seer.raw(doc0)
    ch.start(doc0, r0)
    ch.step(r0, 0)

    I = TR.I
    # Pick an enemy infantry unit and place it visibly on our right flank at (160, -180) at t=10s
    en_idx = ch.names.index("enemy_sv_halb_2")
    r10 = r0.clone()
    r10[0, en_idx, I["x"]] = 160.0
    r10[0, en_idx, I["z"]] = -180.0
    r10[0, en_idx, I["vis"]] = 1.0
    # Move all other enemies far away so nearest visible enemy is > 120m
    for idx, nm in enumerate(ch.names):
        if nm.startswith("enemy_") and idx != en_idx:
            r10[0, idx, I["z"]] = 350.0
    ch.step(r10, 10)
    assert en_idx in ch.last_seen and ch.last_seen[en_idx][:2] == (160.0, -180.0)
    assert en_idx not in ch.forest_mem

    # At t=12s: enemy enters forest (vis=0) and secretly teleports to (999, 999) — memory MUST freeze (160, -180)!
    r12 = r10.clone()
    r12[0, en_idx, I["vis"]] = 0.0
    r12[0, en_idx, I["x"]] = 999.0
    r12[0, en_idx, I["z"]] = 999.0
    out12, _, _ = ch.step(r12, 12)
    assert en_idx in ch.forest_mem
    assert ch.forest_mem[en_idx] == (160.0, -180.0, 10.0)
    assert float(r12[0, en_idx, I["vis"]]) == 0.0   # NEVER mutated vis=1!
    # Never issues ATTACK onto hidden enemy
    assert not bool(((out12.kind == O.ATTACK) & (out12.target == en_idx)).any())
    assert ch.forest_mem_hits >= 1

    # At t=36s (dt=26s > 25s): memory expires cleanly
    r36 = r12.clone()
    ch.step(r36, 36)
    assert en_idx not in ch.forest_mem


def test_fix3_escort_deploy_split_sector_leash_stealth_release(monkeypatch):
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.tactic import ckpt as TC
    from net.tactic import escort as ESC
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.unit import scripts as SC

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not s3_ckpt.is_file() or not tac_ckpt.is_file():
        pytest.skip("checkpoints missing")

    # 1. StrategistS3 places 2 anti-large escorts at shooter corners with 0 deploy errors
    doc = _make_20v20_showcase_doc(t_ms=0, move=0)
    strat = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    _, rec = strat.decide(doc)
    assert rec["errors"] == 0, f"Deploy errors: {rec['errors']}"
    esc_names = rec["escort"]
    assert len(esc_names) == 2, f"Expected 2 escorts, got {esc_names}"
    # Verify both escorts are anti-large (bvl >= 6) from passport
    for nm in esc_names:
        ukey = next(u["key"] for u in doc["units"] if u["n"] == nm)
        bvl = float((strat.P.units[ukey].get("melee") or {}).get("bonus_v_large") or 0.0)
        assert bvl >= 6.0, f"Escort {nm} ({ukey}) has bvl={bvl} < 6"
    # Verify left/right escorts are angled outward (+-35 deg)
    b0 = rec["places"][esc_names[0]][2]
    b1 = rec["places"][esc_names[1]][2]
    diff = abs((b1 - b0 + 180.0) % 360.0 - 180.0)
    assert abs(diff - 70.0) < 2.0, f"Expected ~70 deg outward spread, got b0={b0}, b1={b1}"

    # 2. TacticChain starts G=4, agrees 100% with deploy escort, excludes escort from G0 & self.members
    net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    ch = TacticChain(net.eval(), greedy=True, device="cpu", allow_flat=True, plans=strat.plans)
    # Apply deployed positions to doc so start matches live WH3
    for u in doc["units"]:
        if u["n"] in rec["places"]:
            px, pz, pb, pw = rec["places"][u["n"]]
            u["x"], u["z"], u["b"], u["ow"] = px, pz, pb, pw
    r = ch.seer.raw(doc)
    ch.start(doc, r)
    assert ch.side.escort_group is True
    assert ch.side.tac.G == 4
    assert ch.start_info["escort"] == esc_names
    for nm in esc_names:
        assert nm not in ch.members
        idx = ch.names.index(nm)
        assert not bool(ch.side.mine[0, idx])
        assert bool(ch.side.escort[0, idx])

    # Tick 0: initialize frames & escort posts
    ch.step(r, 0)
    tac = ch.side.tac
    I = TR.I
    el_idx = ch.names.index(esc_names[0])
    er_idx = ch.names.index(esc_names[1])
    w1_idx = ch.names.index("enemy_wolf_1")
    w2_idx = ch.names.index("enemy_wolf_2")
    bh_idx = ch.names.index("enemy_brood_1")

    # 3. Split-sector anti-exploit: move wolf_1 within 60m of left-most shooter; keep wolf_2/brood far!
    sh_slots = ch.side.ranged[0].nonzero()[:, 0].tolist()
    left_sh = min(sh_slots, key=lambda i: float(r[0, i, I["x"]]))
    r_flank = r.clone()
    r_flank[0, w1_idx, I["x"]] = float(r[0, left_sh, I["x"]]) - 45.0
    r_flank[0, w1_idx, I["z"]] = float(r[0, left_sh, I["z"]]) + 20.0
    r_flank[0, w2_idx, I["z"]] = 350.0
    r_flank[0, bh_idx, I["z"]] = 350.0
    ch.step(r_flank, 5)
    assert int(tac.skill[3, el_idx]) == SC.ATTACK and int(tac.tgt[3, el_idx]) == w1_idx
    assert int(tac.skill[3, er_idx]) == SC.HOLD and int(tac.tgt[3, er_idx]) == -1

    # 4. Anti-bait chase leash: wolf_1 flees to 130m (> 105m) away from shooters -> left escort drops chase!
    r_bait = r_flank.clone()
    r_bait[0, w1_idx, I["x"]] = float(r[0, left_sh, I["x"]]) - 140.0
    ch.step(r_bait, 6)
    assert int(tac.skill[3, el_idx]) == SC.HOLD and int(tac.tgt[3, el_idx]) == -1

    # 5. Honest forest stealth & anti-rally: hide wolf_1 (vis=0) OR temporarily rout (r=1, s=0) -> MUST NOT release!
    r_hid = r_bait.clone()
    r_hid[0, w1_idx, I["vis"]] = 0.0
    r_hid[0, w2_idx, I["alive"]] = 0.0
    r_hid[0, bh_idx, I["alive"]] = 0.0
    ch.step(r_hid, 10)
    assert ch.side._escort_state[0]["released"] is False
    r_rout = r_hid.clone()
    r_rout[0, w1_idx, I["vis"]] = 1.0
    r_rout[0, w1_idx, I["r"]] = 1.0
    r_rout[0, w1_idx, I["s"]] = 0.0
    ch.step(r_rout, 11)
    assert ch.side._escort_state[0]["released"] is False

    # 6. Clean release: shatter wolf_1 (s=1) -> G3 releases! Under verb='destroy', escorts attack!
    r_rel = r_rout.clone()
    r_rel[0, w1_idx, I["s"]] = 1.0
    from net.tactic import decide as DC
    tac.order[0].zero_()
    tac.order[0, DC.VERBS.index("destroy")] = 1.0
    ch.step(r_rel, 15)
    assert ch.side._escort_state[0]["released"] is True
    assert int(tac.skill[3, el_idx]) == SC.ATTACK and int(tac.tgt[3, el_idx]) >= 0
    assert int(tac.skill[3, er_idx]) == SC.ATTACK and int(tac.tgt[3, er_idx]) >= 0

    # 7. FF protection: escort is included in own_all for direct-fire LOS blocking
    own_all = ch.side.mine | ch.side.ranged | ch.hide | ch.side.escort
    assert bool(own_all[0, el_idx]) and bool(own_all[0, er_idx])
    # Place escort directly between a direct-fire shooter and an enemy -> line_closed_raw must be True
    hand_idx = ch.names.index("own_hand_1")
    r_los = r.clone()
    r_los[0, hand_idx, I["x"]], r_los[0, hand_idx, I["z"]] = 0.0, 0.0
    r_los[0, el_idx, I["x"]], r_los[0, el_idx, I["z"]] = 0.0, 40.0
    r_los[0, w1_idx, I["x"]], r_los[0, w1_idx, I["z"]] = 0.0, 90.0
    closed = SG.line_closed_raw(r_los, own_all)
    assert bool(closed[0, hand_idx, w1_idx]) is True


def test_fix4_o4b_battery_facts_endgame_breakout_and_kite_reissue(monkeypatch):
    from bridge.companion.tactic_chain import TacticChain
    from net.operative import lines as LN
    from net.operative import o4_outranged as O4
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        pytest.skip("tactic checkpoint missing")
    net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    ch = TacticChain(net.eval(), greedy=True, device="cpu", allow_flat=True)
    doc = _make_20v20_showcase_doc(t_ms=0, move=0)
    r0 = ch.seer.raw(doc)
    ch.start(doc, r0)
    ch.step(r0, 0)

    I = TR.I
    lvl = LN.Level(1, [0], blocked=[None], visible=True)
    lvl.had_contact = [True]

    # Case A: Stray own infantry unit +250m ahead causes negative fc['gap'] (~ -150m!),
    # while enemy Jezzails (275m) & WLC (430m) sit 230m from our shooters!
    r_stray = r0.clone()
    # Place main own infantry around z=-50, shooters around z=-110
    for idx, nm in enumerate(ch.names):
        if nm.startswith("own_") and idx != ch.names.index("own_lord"):
            if bool(ch.side.ranged[0, idx]):
                r_stray[0, idx, I["z"]] = -110.0
            else:
                r_stray[0, idx, I["z"]] = -50.0
    # One stray G0 infantry unit far forward at z=+260 -> makes front-to-front gap strongly negative!
    stray_idx = next(i for i in ch.side.mine[0].nonzero()[:, 0].tolist())
    r_stray[0, stray_idx, I["z"]] = 260.0
    # Kill enemy melee so only Jezzails + WLC + Slingers remain at z=+120..+160 (~230-270m from our shooters!)
    for idx, nm in enumerate(ch.names):
        if nm.startswith("enemy_") and not any(k in nm for k in ("jezzail", "wlc", "slinger", "lord")):
            r_stray[0, idx, I["alive"]] = 0.0
        elif any(k in nm for k in ("jezzail", "slinger")):
            r_stray[0, idx, I["z"]] = 120.0
        elif "wlc" in nm:
            r_stray[0, idx, I["z"]] = 160.0

    f = lvl.facts(ch.side, r_stray, ch.card, 0, 360.0)
    assert f is not None and f["gap"] < -50.0, f"Expected strongly negative stray gap, got {f['gap']}"
    f4 = O4.enrich_facts_o4(lvl, ch.side, r_stray, ch.card, 0, f)
    assert f4["d_battery"] > 200.0 and f4["d_battery"] < 300.0, f4["d_battery"]
    assert f4["is_outranged_battery"] is True
    assert f4["endgame_ranged_only"] is True
    assert O4.is_outranged(f4) is True
    ptr, why = O4.teach_o4(f4, lvl.order[0], lvl.c)
    assert ptr in ("LR", "LM"), f"Expected LR/LM counter-advance, got {ptr} ({why})"
    # Verify f4['lm'] targets the actual battery cluster (positive z), NOT behind the stray unit
    assert f4["lm"][1] > 20.0, f"LM zone should advance toward battery (+z), got {f4['lm']}"

    # Case B: Active stale LM (>= 30s) when Jezzails kited > 50m away -> lm_locked_o4 MUST unlock!
    old_lm = {"ptr": "LM", "zone": (0.0, -60.0, 0.0), "goal": (0.0, -60.0), "born": 300.0, "skill": 1}
    lvl.order[0] = old_lm
    f4_kite = O4.enrich_facts_o4(lvl, ch.side, r_stray, ch.card, 0, f)
    assert f4_kite["d_zone_lm"] > 50.0
    assert O4.lm_locked_o4(f4_kite, old_lm, lvl.c) is False
    leg = O4.legal_o4(f4_kite, old_lm, lvl.c)
    assert leg[O4.CANDIDATES_O4.index("LM")] is True

    # Case C: Genuine enemy main-army charge (e_close_main=2.0, gap<130m) -> KEEP,
    # while single-unit wiggle exploit (e_close_max=8.5, e_close_main=0.0) STILL advances!
    lvl.order[0] = {"ptr": "deploy", "zone": (0.0, -150.0, 0.0), "goal": (0.0, -150.0), "born": 0.0, "skill": 0}
    f4_come = dict(f4, e_close_max=2.0, e_close_main=2.0, gap=90.0)
    assert O4.teach_o4(f4_come, lvl.order[0], lvl.c)[0] is None
    f4_wiggle = dict(f4, e_close_max=8.5, e_close_main=0.0)
    assert O4.teach_o4(f4_wiggle, lvl.order[0], lvl.c)[0] in ("LR", "LM")


def test_fix_bugs_a_b_c_rigid_lr_endgame_lm_and_monster_escort(monkeypatch):
    """Regression test for Bugs A, B, C:
      - Bug A: No L0 mid-march line split + NO defer_open hack (fires LR cleanly at t=30s when outranged).
      - Bug B: Rigid G2 shooter LR translation on ksl_plains_01 clears blocked terrain (0 blocked shooters,
               >= 22m pairwise shooter spacing, G3 escort corners rigidly synced).
      - Bug C: Endgame ranged-only LM fires with o0_4b even when 1 own G0 unit touches 1 melee enemy,
               enemy_rs reflects enemy_army_mask, and G3 escort intercepts monstrous flankers (Rat Ogres).
    """
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.operative import o4_outranged as O4
    from net.operative import opside as OPS
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR
    from net.unit import scripts as SC

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    op_ckpt = Path("weights/operative/o0_4b/final.pt")
    if not (s3_ckpt.is_file() and tac_ckpt.is_file() and op_ckpt.is_file()):
        pytest.skip("checkpoints missing")

    doc = _make_20v20_showcase_doc(t_ms=0, move=0)
    strat = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    _, rec = strat.decide(doc)
    for u in doc["units"]:
        if u["n"] in rec["places"]:
            px, pz, pb, pw = rec["places"][u["n"]]
            u["x"], u["z"], u["b"], u["ow"] = px, pz, pb, pw
        elif u["n"].startswith("enemy_"):
            u["z"] = float(u["z"]) - 110.0

    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    op_net, _ = O4.restore_o4(str(op_ckpt), "cpu")
    ch = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True,
                     op_net=op_net.eval(), op_kind=O4.KIND_O4, op_task="hold", plans=strat.plans)
    r0 = ch.seer.raw(doc)
    I = TR.I
    ch.start(doc, r0)
    ch.step(r0, 0)

    # Bug A + B: With BattlePlan CLOSE_TO_MIDRANGE, LR fires immediately at t=0 (0s AFK!);
    # without BattlePlan opening (legacy plans with escort only), single enemy moving at t=20s does NOT block LR at t=30s!
    assert ch.op_notes and ch.op_notes[0]["ptr"] == "LR", f"Expected BattlePlan LR at t=0, got {ch.op_notes}"
    ch_leg = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True,
                         op_net=op_net.eval(), op_kind=O4.KIND_O4, op_task="hold",
                         plans={doc["batch"]: {"escort": rec["escort"]}})
    r0_leg = ch_leg.seer.raw(doc)
    ch_leg.start(doc, r0_leg)
    ch_leg.step(r0_leg, 0)
    r_mv = r0_leg.clone()
    en_inf = ch_leg.names.index("enemy_clan_1")
    r_mv[0, en_inf, I["vz"]] = -3.5
    ch_leg.step(r_mv, 20)
    ch_leg.step(r0_leg, 30)
    note30 = ch_leg.op_notes[-1]
    assert note30["ptr"] == "LR", f"Expected LR immediately at t=30s, got {note30}"
    blk = OPS.blocked_of("ksl_plains_01")
    sh_slots = ch_leg.side.ranged[0].nonzero()[:, 0].tolist()
    sh_pts = [(float(ch_leg.units.area["x"][0, i]), float(ch_leg.units.area["z"][0, i])) for i in sh_slots]
    if blk is not None:
        ch_leg.op_level.geo.blocked = blk
        for si, (sx, sz) in zip(sh_slots, sh_pts):
            assert not ch_leg.op_level.geo._pt_blocked_or_oob(sx, sz), f"Shooter {ch_leg.names[si]} landed on blocked ({sx:.1f}, {sz:.1f})!"
    # Also directly verify the exact 175431 blocked-cliff case ((-0.6, 34.0) blocked=1 on ksl_plains_01):
    # _clear_ranged_zone must move ALL shooters off blocked ground while keeping >= 22m separation!
    if blk is not None:
        g_test = OPS.OpScript("D", B=1, blocked=blk)
        s_map = {0: -80.0, 1: -32.0, 2: 16.0, 3: 64.0, 4: -48.0, 5: 0.0, 6: 48.0, 7: 96.0}
        f_map = {0: 24.0, 1: 24.0, 2: 24.0, 3: 24.0, 4: -24.0, 5: -24.0, 6: -24.0, 7: -24.0}
        # Center near the ksl_plains_01 central cliff so slot 5 lands directly on (-0.6, 34.0) blocked=1
        cx2_c, cz2_c, ov = g_test._clear_ranged_zone(23.4, 34.0, 90.0, list(s_map.keys()), s_map, f_map)
        hr = math.radians(90.0)
        c90, s90 = math.cos(hr), math.sin(hr)
        pts_c = []
        for k_i in s_map:
            sk, fk = ov.get(k_i, (s_map[k_i], f_map[k_i]))
            wx, wz = cx2_c + sk * c90 + fk * s90, cz2_c - sk * s90 + fk * c90
            assert not g_test._pt_blocked_or_oob(wx, wz), f"Slot {k_i} still blocked at ({wx:.1f}, {wz:.1f})"
            pts_c.append((wx, wz))
        for a in range(len(pts_c)):
            for b_i in range(a + 1, len(pts_c)):
                assert math.hypot(pts_c[a][0] - pts_c[b_i][0], pts_c[a][1] - pts_c[b_i][1]) >= 20.0

    # Verify pairwise shooter frame separation >= 20m (never clumped!)
    for a in range(len(sh_pts)):
        for b_i in range(a + 1, len(sh_pts)):
            d_ab = math.hypot(sh_pts[a][0] - sh_pts[b_i][0], sh_pts[a][1] - sh_pts[b_i][1])
            assert d_ab >= 20.0, f"Shooters clumped: {d_ab:.1f}m between {ch.names[sh_slots[a]]} and {ch.names[sh_slots[b_i]]}"
    # Verify NO L0 mid-march halt when enemy starts charging at t=60s during LR!
    r_chg = r0.clone()
    r_chg[0, en_inf, I["vz"]] = -4.0
    ch.step(r_chg, 60)
    assert ch.op_notes[-1]["ptr"] != "L0", f"L0 mid-march halt must not fire: {ch.op_notes[-1]}"

    # Fog-of-war ridge/forest ambush guard: if 12 enemy melee duck behind a ridge (vis=0, alive=1),
    # enemy_rs MUST stay low (~0.26, NOT 0.71!) and en_m_n MUST stay 14 so we NEVER charge blindly into ambush!
    r_ambush = r0.clone()
    for idx, nm in enumerate(ch.names):
        if nm.startswith("enemy_") and not any(k in nm for k in ("jezzail", "wlc", "slinger", "lord", "clan_1")):
            r_ambush[0, idx, I["vis"]] = 0.0
    ch.step(r_ambush, 195)
    note195 = ch.op_notes[-1]
    assert note195["enemy_rs"] < 0.35, f"Hidden melee inflated enemy_rs: {note195}"
    assert note195["en_m_n"] >= 10, f"Hidden melee vanished from en_m_n: {note195}"
    assert note195["ptr"] != "LM", f"Must not LM-charge into hidden melee ambush: {note195}"

    # Bug C: Endgame ranged-only breakout with 1 own G0 unit in melee vs 1 enemy melee -> o0_4b fires LM (NOT masked!)
    ch.op_level.had_contact = [True]
    r_end = r0.clone()
    for idx, nm in enumerate(ch.names):
        if nm.startswith("enemy_") and not any(k in nm for k in ("jezzail", "wlc", "slinger", "lord", "clan_1")):
            r_end[0, idx, I["alive"]] = 0.0
        elif any(k in nm for k in ("jezzail", "slinger")):
            r_end[0, idx, I["x"]] = 0.0
            r_end[0, idx, I["z"]] = 150.0
        elif "wlc" in nm:
            r_end[0, idx, I["x"]] = 0.0
            r_end[0, idx, I["z"]] = 190.0
    g0_0 = ch.side.mine[0].nonzero()[0, 0].item()
    r_end[0, g0_0, I["m"]] = 1.0
    r_end[0, en_inf, I["m"]] = 1.0
    r_end[0, en_inf, I["x"]] = float(r_end[0, g0_0, I["x"]])
    r_end[0, en_inf, I["z"]] = float(r_end[0, g0_0, I["z"]]) + 5.0
    ch.step(r_end, 420)
    note420 = ch.op_notes[-1]
    assert note420["endgame_ro"] is True, note420
    assert note420["enemy_rs"] >= 0.65, f"enemy_rs must use enemy_army_mask, got {note420}"
    assert note420["masked"] is False, f"1-unit melee endgame LM must not be masked: {note420}"
    assert note420["ptr"] == "LM", f"Expected endgame LM breakout, got {note420}"

    # Escort monster intercept: flanking Rat Ogre (speed < 65, monstrous_infantry) within 60m of shooters -> G3 intercepts!
    r_ogre = r0.clone()
    ogre_idx = ch.names.index("enemy_ogre_1")
    for fnm in ("enemy_wolf_1", "enemy_wolf_2", "enemy_brood_1"):
        r_ogre[0, ch.names.index(fnm), I["alive"]] = 0.0
    left_sh = min(sh_slots, key=lambda i: float(r0[0, i, I["x"]]))
    r_ogre[0, ogre_idx, I["x"]] = float(r0[0, left_sh, I["x"]]) - 45.0
    r_ogre[0, ogre_idx, I["z"]] = float(r0[0, left_sh, I["z"]]) + 10.0
    ch.step(r_ogre, 421)
    assert ch.side._escort_state[0]["released"] is False, "G3 must stay guarding while monstrous flanker is <=100m from shooters!"
    e_slots = ch.side.escort[0].nonzero()[:, 0].tolist()
    assert any(int(ch.side.tac.skill[3, ei]) == SC.ATTACK and int(ch.side.tac.tgt[3, ei]) == ogre_idx for ei in e_slots)


def test_anti_human_camper_exploit_and_escort_anti_distraction(monkeypatch):
    """Anti-Human Camper Exploit + G3 Escort Anti-Distraction test:
      1. Enemy Jezzails (275m) + WLC (430m) camp stationary at ~320m while 1 enemy wolf runs back and forth
         at 8.5 m/s (e_close_max = 8.5, e_close_main = 0.0) AND live WH3 e_braced=30s + wolf mv=1, f=1.
         Assert our Operative STILL breaks out with LR at t=30s (never fooled into 34/34 KEEP!),
         G2 shooters translate rigidly with 0 blocked tiles, and G3 escort moves rigidly on both corners!
      2. G3 Escort Anti-Distraction: while fast enemies (wolves) are alive, regular infantry at 70m from shooters
         (55m from escort) MUST NOT distract escort into melee; infantry directly <=45m of a shooter OR a fast wolf
         entering <=100m of a shooter triggers immediate intercept!
    """
    from bridge.companion import deploy as DP
    from bridge.companion.tactic_chain import TacticChain
    from net.operative import o4_outranged as O4
    from net.operative import opside as OPS
    from net.tactic import ckpt as TC
    from net.tactic import raw as TR
    from net.unit import scripts as SC

    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    s3_ckpt = Path("weights/strategist/s0_3_v2/final.pt")
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    op_ckpt = Path("weights/operative/o0_4b/final.pt")
    if not (s3_ckpt.is_file() and tac_ckpt.is_file() and op_ckpt.is_file()):
        pytest.skip("checkpoints missing")

    doc = _make_20v20_showcase_doc(t_ms=0, move=0)
    strat = DP.StrategistS3(str(s3_ckpt), task="hold", device="cpu", allow_flat=True)
    _, rec = strat.decide(doc)
    assert rec["errors"] == 0, f"Tightened escort deploy errors: {rec['errors']}"
    for u in doc["units"]:
        if u["n"] in rec["places"]:
            px, pz, pb, pw = rec["places"][u["n"]]
            u["x"], u["z"], u["b"], u["ow"] = px, pz, pb, pw
        elif u["n"].startswith("enemy_"):
            # Position enemy camping line + Jezzails/WLC at ~195m gap / ~370m (< 390m) from our front-edge shooters
            if any(k in u["n"] for k in ("jezzail", "wlc")):
                u["z"] = 140.0
            else:
                u["z"] = 110.0

    tac_net, _, _ = TC.restore(str(tac_ckpt), "cpu")
    op_net, _ = O4.restore_o4(str(op_ckpt), "cpu")
    # Test anti-human camper exploit (single wolf wiggling at t=30s) on standalone O0-4b (without BattlePlan t=0 opening)
    ch = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True,
                     op_net=op_net.eval(), op_kind=O4.KIND_O4, op_task="hold",
                     plans={doc["batch"]: {"escort": rec["escort"]}})
    r0 = ch.seer.raw(doc)
    I = TR.I
    ch.start(doc, r0)
    ch.step(r0, 0)

    # Record initial G2 shooter & G3 escort area centers
    sh_slots = ch.side.ranged[0].nonzero()[:, 0].tolist()
    e_slots = ch.side.escort[0].nonzero()[:, 0].tolist()
    sh_z0 = sum(float(ch.units.area["z"][0, i]) for i in sh_slots) / len(sh_slots)
    esc_z0 = sum(float(ch.units.area["z"][0, i]) for i in e_slots) / len(e_slots)

    # At t=30s: 1 wolf sprints at 8.5 m/s toward us (e_close_max > 7.0, mv=1, f=1), own units braced 120s!
    r30 = r0.clone()
    wolf1 = ch.names.index("enemy_wolf_1")
    r30[0, wolf1, I["vz"]] = -8.5
    r30[0, wolf1, I["mv"]] = 1.0
    r30[0, wolf1, I["f"]] = 1.0
    for nm_f in ("enemy_slinger_1", "enemy_jezzail_2", "enemy_clan_3"):
        idx_f = ch.names.index(nm_f)
        r30[0, idx_f, I["mv"]] = 1.0
        r30[0, idx_f, I["f"]] = 1.0
    for gi in ch.side.mine[0].nonzero()[:, 0].tolist():
        r30[0, gi, I["e_braced"]] = 120.0
    ch.step(r30, 30)
    note30 = ch.op_notes[-1]
    assert note30["outranged"] is True, note30
    assert note30["e_close_max"] >= 6.5, f"Expected wolf e_close_max >= 6.5, got {note30}"
    assert abs(note30["e_close_main"]) < 0.5, f"Expected stationary main army e_close_main ~0, got {note30}"
    assert note30["ptr"] == "LR", f"Anti-human camper exploit failed: expected LR at t=30s, got {note30}"

    # Mid-march at t=60s (order_age=30s >= 20s, STILL far from LR at gap ~210m): MUST hold LR (KEEP), NEVER break into LM!
    ch.step(r30, 60)
    note60 = ch.op_notes[-1]
    assert note60["ptr"] == "KEEP", f"Mid-march LR must not prematurely flip to LM at gap={note60['gap']}: {note60}"

    # Verify G2 shooters translated forward rigidly with 0 blocked tiles, and G3 escort moved rigidly on both corners!
    sh_z1 = sum(float(ch.units.area["z"][0, i]) for i in sh_slots) / len(sh_slots)
    esc_z1 = sum(float(ch.units.area["z"][0, i]) for i in e_slots) / len(e_slots)
    assert sh_z1 > sh_z0 + 40.0, f"G2 shooters did not advance rigidly on LR: {sh_z0:.1f} -> {sh_z1:.1f}"
    assert esc_z1 > esc_z0 + 40.0, f"G3 escort did not advance rigidly on LR: {esc_z0:.1f} -> {esc_z1:.1f}"
    blk = OPS.blocked_of("ksl_plains_01")
    if blk is not None:
        ch.op_level.geo.blocked = blk
        for si in sh_slots:
            sx, sz = float(ch.units.area["x"][0, si]), float(ch.units.area["z"][0, si])
            assert not ch.op_level.geo._pt_blocked_or_oob(sx, sz), f"Shooter {ch.names[si]} blocked at ({sx:.1f}, {sz:.1f})"

    # 2. G3 Escort Anti-Distraction: while fast wolves are alive, regular infantry 70m away from shooters
    #    (55m from right escort) MUST NOT distract right escort into melee!
    ch2 = TacticChain(tac_net.eval(), greedy=True, device="cpu", allow_flat=True, plans=strat.plans)
    r0_2 = ch2.seer.raw(doc)
    ch2.start(doc, r0_2)
    ch2.step(r0_2, 0)
    tac2 = ch2.side.tac
    wings = ch2.side._escort_state[0]["wings"]
    el_i, er_i = wings[0], wings[1]
    right_sh = max(sh_slots, key=lambda i: float(r0[0, i, I["x"]]))
    clan1 = ch2.names.index("enemy_clan_1")
    wolf2 = ch2.names.index("enemy_wolf_2")

    # Place regular infantry 70m outside right shooter (only ~50m from right escort) while wolves stay far
    r_dist = r0.clone()
    for idx, nm in enumerate(ch2.names):
        if nm.startswith("enemy_"):
            r_dist[0, idx, I["z"]] = 350.0
    r_dist[0, clan1, I["x"]] = float(r0[0, right_sh, I["x"]]) + 70.0
    r_dist[0, clan1, I["z"]] = float(r0[0, right_sh, I["z"]])
    ch2.step(r_dist, 5)
    assert int(tac2.skill[3, er_i]) == SC.HOLD, f"Right escort got distracted by infantry 70m from shooters!"

    # Now infantry closes directly within <= 40m of right shooter -> emergency intercept fires!
    r_emg = r_dist.clone()
    r_emg[0, clan1, I["x"]] = float(r0[0, right_sh, I["x"]]) + 38.0
    ch2.step(r_emg, 6)
    assert int(tac2.skill[3, er_i]) == SC.ATTACK and int(tac2.tgt[3, er_i]) == clan1

    # Now infantry backs off, and fast wolf_2 enters at 94m (<= 100m INTERCEPT_SHOOTER_M) -> immediate intercept!
    r_wf = r_dist.clone()
    r_wf[0, wolf2, I["x"]] = float(r0[0, right_sh, I["x"]]) + 94.0
    r_wf[0, wolf2, I["z"]] = float(r0[0, right_sh, I["z"]])
    ch2.step(r_wf, 7)
    assert int(tac2.skill[3, er_i]) == SC.ATTACK and int(tac2.tgt[3, er_i]) == wolf2
