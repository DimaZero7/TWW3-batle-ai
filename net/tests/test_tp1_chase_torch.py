"""Comprehensive unit, integration & sim<->bridge parity tests for TP-1
(«Провожать опасного бегущего» / Chase-Off Dangerous Routing Enemies).

Covers ALL 6 Astra Blockers + ALL 3 GPU Admission Criteria:
  1. Unified SV (`sim/morale.py:223-229`) with `cp != cost` units + strict unknown-key error (never 0)
  2. Map-edge distance `edge_k` parity across flat, rotated/offset captured map, and heterogeneous batch bounds
  3. Zero-diff init (`zero_diff == 0.0`) on BOTH `OrderPointer` (V2) AND `PointerV3` (V3) + `chase_bias = -8.0`
  4. Mask split (`fx.shattered`, `fx.valid` standing-only, `_assault_fill` standing-only, G0 shooter exclusion,
     strict `cap = 1`, `head_free_legacy` denominator invariance)
  5. Chase state lifecycle (`Tacticians.chase [B*G, N]` set AFTER `masks`, raw-slot retention on top-K drop,
     `end_on_rout` split, rally + enemy Lord re-check, dedicated 95m / 120s chase leash + per-target cooldown,
     `Unit.intend` `run=True`, `FRONT`, shooter immunity, and Astra Blocker #4 intercept `strike` priority)
  6. TP-1 teacher, 10-axis quiet twins, late-slot cheap escort vs earlier healthy elite, `free_g0 == 1` quota,
     `out_of_set == 0`, non-zero gradients on all 3 new param groups, live-walk == replay-batch parity
  7. End-to-end sim <-> bridge companion parity (`edge_k`, `sv`, `open_chase`, `chase`, gated `kind/target/run`)
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_1_unified_sv_sim_bridge_parity_and_cp_ne_cost():
    from net.tactic import chase as CH
    from net.tactic import raw as TR
    from net.unit import ckpt as UT
    from sim import morale, scenario
    from sim.params import load

    P = load()
    # Explicitly test units where combat_potential != multiplayer_cost (Astra parity requirement!)
    own_keys = [
        "wh_main_emp_cha_general_0",             # cost=600, cp_fixed=950
        "wh_main_emp_inf_swordsmen",             # cost=375, cp_fixed=400
        "wh_main_emp_inf_handgunners",           # cost=600, cp_fixed=120, cp_missile=480
    ]
    en_keys = [
        "wh2_main_skv_cha_warlord_0",            # cost=525, cp_fixed=900
        "wh2_dlc12_skv_inf_warplock_jezzails_0", # cost=1000, cp_fixed=150, cp_missile=1050
        "wh2_dlc16_skv_mon_brood_horror_0",      # cost=1050, cp_fixed=1170
    ]
    army = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire",
                "units": [{"key": k, "x": -30.0 + 30.0 * i, "z": -50.0, "b": 0.0, "general": i == 0}
                          for i, k in enumerate(own_keys)]},
            2: {"faction": "wh2_main_skv_skaven",
                "units": [{"key": k, "x": -30.0 + 30.0 * i, "z": 50.0, "b": 180.0, "general": i == 0}
                          for i, k in enumerate(en_keys)]},
        },
    }
    st = scenario.build([army], P)
    # Test both full ammo AND empty ammo on Jezzails + damaged HP on Warlord!
    st.u["hp"][0, 0] = 0.65
    st.u["hp"][0, 3] = 0.50
    st.u["hp"][0, 4] = 0.80
    st.u["a"][0, 4] = 0.0  # empty-ammo Jezzails: cp_missile drops dramatically!

    sv_sim = morale.strategic_value(st.u, P)
    card = UT.cards(st, "cpu")
    raw = TR.Seer(P).raw(st)
    sv_raw = CH.strategic_value_from_raw(raw, card, strict=True)
    sv_keys = CH.strategic_value_from_keys(st.keys, st.u["hp"], raw[..., TR.I["ammo"]], params=P)

    assert torch.allclose(sv_sim, sv_raw, atol=1e-3), (sv_sim, sv_raw)
    assert torch.allclose(sv_sim, sv_keys, atol=1e-3), (sv_sim, sv_keys)
    # Verify Warlord SV reflects cp_fixed=900 (450 at 0.50 HP), NOT cost=525 (262.5)!
    assert abs(float(sv_raw[0, 3].item()) - 450.0) < 1.0, float(sv_raw[0, 3].item())
    # Verify empty-ammo Jezzails SV dropped well below full-ammo (~144 vs ~960)!
    assert float(sv_raw[0, 4].item()) < 200.0, float(sv_raw[0, 4].item())

    # Unknown unit key MUST raise KeyError (never silently return 0!)
    with pytest.raises(KeyError):
        CH.cp_for_key("unknown_bogus_unit_key_xyz", params=P)

    # Unknown non-zero passport vector MUST raise ValueError in strict mode (and never return 0 in non-strict!)
    bogus_card = torch.zeros((1, 1, 69))
    bogus_card[0, 0, 27] = math.log1p(800.0) / math.log1p(5000.0)
    bogus_card[0, 0, 0] = 0.99
    with pytest.raises(ValueError):
        CH.cp_from_card(bogus_card, strict=True)
    cf_fb, _, cost_fb = CH.cp_from_card(bogus_card, strict=False)
    assert abs(float(cf_fb[0, 0].item()) - 800.0) < 1.0 and abs(float(cost_fb[0, 0].item()) - 800.0) < 1.0


def test_2_edge_k_sim_bridge_parity_flat_rotated_and_multibatch(tmp_path):
    from bridge.companion import tactic_input as TI
    from contract.test_tactic_bridge_parity_torch import doc_of_sim, skirmish, to_game_parcel, write_map
    from net.tactic import chase as CH
    from net.tactic import inputs as TIN
    from net.tactic import parcel as PC
    from net.tactic import raw as TR
    from net.tactic import zone as ZN
    from net.unit import ckpt as UT
    from sim import scenario, terrain
    from sim.params import load

    P = load()
    # 1. Flat battle parity
    st = scenario.build([skirmish(gap=120.0)], P)
    st.u["x"][0, 5] = 960.0   # 60 m from +x edge (map_half=1020)
    st.u["z"][0, 5] = 100.0
    card = UT.cards(st, "cpu")[:1]
    rs = TR.Seer(P).raw(st)[:1]
    seer = TI.TacticSeer(allow_flat=True, params=P, own=1)
    rg = seer.raw(doc_of_sim(st, 0, 1000, own=1, terrain_path="flat"))
    p = PC.Parcel.make(0, (st.u["side"][0] == 1), (st.u["side"][0] == 2), 0.0, 0.0, 0.0, True, 0)
    a = TIN.build(rs, card, p, ZN.Tiles.of(p), bounds=P.map_half)
    b = TIN.build(rg, seer.card, p, ZN.Tiles.of(p), bounds=P.map_half)
    assert "edge_k" in a and "edge_k" in b
    assert torch.allclose(a["edge_k"], b["edge_k"], atol=1e-4)
    # Check exact 60.0 m edge distance on slot 5
    k5 = int((a["slot"][0] == 5).nonzero()[0, 0].item())
    assert abs(float(a["edge_k"][0, k5].item()) - 60.0) < 1e-3

    # 2. Rotated & offset captured map: sim battle frame vs bridge raw map frame -> EXACT parity!
    folder = write_map(tmp_path / "testmap")
    mid = terrain.load_npz(folder / "heights.npz")
    st_m = scenario.build([skirmish(gap=100.0)], P)
    place = (150.0, 380.0, 35.0)
    terrain.set_map(st_m, mid, place=tuple(torch.tensor([v]) for v in place))
    card_m = UT.cards(st_m, "cpu")[:1]
    rs_m = TR.Seer(P).raw(st_m)[:1]
    seer_m = TI.TacticSeer(map_root=tmp_path, params=P, own=1)
    rg_m = seer_m.raw(doc_of_sim(st_m, 0, 1000, own=1, place=place, terrain_path="testmap"))
    pm = PC.Parcel.make(0, (st_m.u["side"][0] == 1), (st_m.u["side"][0] == 2), 0.0, 0.0, 0.0, True, 0)
    qm = to_game_parcel(pm, place)
    am = TIN.build(rs_m, card_m, pm, ZN.Tiles.of(pm), bounds=None)
    bm = TIN.build(rg_m, seer_m.card, qm, ZN.Tiles.of(qm), bounds=None)
    assert torch.allclose(am["edge_k"], bm["edge_k"], atol=1e-3), (am["edge_k"], bm["edge_k"])

    # 3. Multi-battle batch with heterogeneous bounds [500.0, 1020.0]
    x = torch.tensor([[450.0, 0.0], [450.0, 970.0]])
    z = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    bd = torch.tensor([500.0, 1020.0])
    ed = CH.edge_distance_xy(x, z, bounds=bd)
    assert torch.allclose(ed, torch.tensor([[50.0, 500.0], [570.0, 50.0]]), atol=1e-4)


def test_3_zero_diff_init_v2_and_v3_and_chase_bias():
    from net.tactic import train_tp1 as TTP1

    ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not ckpt.is_file():
        pytest.skip(f"parent checkpoint {ckpt} not mounted")
    rep = TTP1.verify_zero_diff_tp1(str(ckpt), device="cpu")
    assert rep["zero_diff"] == 0.0, rep
    assert rep["logit_diff_v2"] == 0.0 and rep["logit_diff_v3"] == 0.0, rep
    assert rep["init_chase_on_rate"] <= 0.10, rep


def test_4_mask_split_assault_fill_shattered_ranged_g0_and_cap1():
    from net.tactic import chase as CH
    from net.tactic import decide as DC
    from net.tactic import heads as HD
    from net.tactic import orders as OR
    from net.tactic import parcel as PC
    from net.tactic import raw as TR
    from net.tactic import rows as RW
    from net.tactic import zone as ZN
    from net.unit import ckpt as UT
    from net.unit import scripts as SC
    from sim import scenario
    from sim.params import load

    P = load()
    # Put 1 melee infantry (slot 0) + 1 shooter (slot 1) in G0 (simulating ranged_group=False!),
    # vs 1 routing non-shattered enemy Lord (slot 2) + 1 shattered enemy (slot 3)
    army = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_inf_swordsmen", "x": -10.0, "z": -30.0, "b": 0.0},
                {"key": "wh_main_emp_inf_crossbowmen", "x": 10.0, "z": -30.0, "b": 0.0},
            ]},
            2: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_cha_general_0", "x": -10.0, "z": 20.0, "b": 180.0, "general": True},
                {"key": "wh_main_emp_inf_greatswords", "x": 10.0, "z": 20.0, "b": 180.0},
            ]},
        },
    }
    st = scenario.build([army], P)
    # Slot 2 = enemy lord routing (r=True, s=False); Slot 3 = enemy shattered (r=True, s=True)
    st.u["r"][0, 2] = True
    st.u["s"][0, 2] = False
    st.u["r"][0, 3] = True
    st.u["s"][0, 3] = True

    card = UT.cards(st, "cpu")
    raw = TR.Seer(P).raw(st)
    mine = st.u["side"] == 1
    tgt_m = st.u["side"] == 2
    p = PC.Parcel.make(0, mine[0], tgt_m[0], 0.0, -30.0, 0.0, True, 0)
    tiles = ZN.Tiles.of(p)
    rr = RW.build(raw, card, p, tiles, rows=10)
    ctx = DC.ctx_of(rr, p, tiles, None)
    R, G = ctx.my.shape
    order = {
        "skill": torch.zeros((R, G), dtype=torch.long),
        "tgt": torch.full((R, G), -1, dtype=torch.long),
        "side": torch.full((R, G), -1, dtype=torch.long),
        "born": torch.zeros((R, G)),
        "approach": torch.zeros((R, G), dtype=torch.long),
        "chase": torch.zeros((R, G), dtype=torch.bool),
    }

    with CH.chase_ctx(False):
        fx_off = OR.Facts(rr, ctx, order)
        assert not bool(fx_off.chase_ok.any())
        assert not bool(HD.head_free(fx_off).any())
        hf_off = HD.head_free(fx_off).clone()

    with CH.chase_ctx(True):
        fx = OR.Facts(rr, ctx, order)
        # fx.shattered is distinct from fx.s (lateral metres!)
        assert fx.s.dtype == torch.float32 and fx.shattered.dtype == torch.bool
        assert not bool(fx.valid.any()), "No standing enemies -> fx.valid MUST be all-False!"
        k_lord = int((fx.slot[0] == 2).nonzero()[0, 0].item())
        k_shat = int((fx.slot[0] == 3).nonzero()[0, 0].item())
        assert bool(fx.chase_ok[0, k_lord].item()), "Routing enemy Lord MUST be in chase_ok!"
        assert not bool(fx.chase_ok[0, k_shat].item()), "Shattered enemy MUST NOT be in chase_ok!"

        # Melee infantry (g=0) can chase; shooter in G0 (g=1) MUST NOT chase!
        assert bool(fx.can_chase_g[0, 0].item()) and not bool(fx.can_chase_g[0, 1].item())
        w = OR.Walk(fx)
        assert not bool(w.open_standing(0).any())
        assert bool(w.open_chase(0)[0, k_lord].item()) and not bool(w.open_chase(0)[0, k_shat].item())
        assert not bool(w.open_chase(1).any()), "Shooter in G0 MUST NEVER get open_chase!"

        # Strict cap = 1 on chase targets!
        w.give(0, torch.tensor([k_lord]), torch.tensor([True]))
        assert not bool(w.open_chase(0)[0, k_lord].item()), "cap=1 must close router after 1 chaser!"

        # _assault_fill under verb=='destroy' uses open_standing ONLY -> NEVER assigns onto router!
        cmd_destroy = DC.order_vec(R, "destroy", "any", torch.device("cpu"))
        sk = torch.zeros((R, G), dtype=torch.long)
        tg = torch.full((R, G), -1, dtype=torch.long)
        sd = torch.full((R, G), -1, dtype=torch.long)
        sk_out = OR._assault_fill(fx, sk, tg, sd, cmd_destroy)
        assert (sk_out == SC.HOLD).all() and (tg == -1).all(), "_assault_fill must NEVER chase routers!"

        # head_free_legacy stays 100% invariant to chase.on=True!
        assert torch.equal(HD.head_free_legacy(fx), hf_off)
        assert bool(HD.head_free_chase(fx)[0, 0].item()) and not bool(HD.head_free_chase(fx)[0, 1].item())


def test_5_chase_lifecycle_topk_rally_shatter_leash_cooldown_and_intercept():
    from net.operative import groups as GR
    from net.operative import lower as LW
    from net.tactic import chase as CH
    from net.tactic import decide as DC
    from net.tactic import raw as TR
    from net.unit import ckpt as UT
    from net.unit import net as Nt
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O
    from sim import scenario
    from sim.params import load

    P = load()
    army = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_inf_swordsmen", "x": 0.0, "z": 0.0, "b": 0.0},
                {"key": "wh_main_emp_inf_crossbowmen", "x": 30.0, "z": -40.0, "b": 0.0},
                {"key": "wh_main_emp_inf_spearmen_0", "x": -30.0, "z": -40.0, "b": 0.0},
            ]},
            2: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_cha_general_0", "x": 0.0, "z": 70.0, "b": 180.0, "general": True},
                {"key": "wh_main_emp_inf_greatswords", "x": 20.0, "z": 70.0, "b": 180.0},
                {"key": "wh_main_emp_inf_swordsmen", "x": 200.0, "z": 200.0, "b": 180.0},
            ]},
        },
    }
    st = scenario.build([army], P)
    # per_side = 3 -> Side 1 slots: 0 (swordsmen), 1 (crossbowmen), 2 (spearmen)
    #                 Side 2 slots: 3 (enemy General), 4 (greatswords), 5 (swordsmen)
    LORD_SL = 3
    INTERCEPT_SL = 5
    st.u["r"][0, LORD_SL] = True
    st.u["s"][0, LORD_SL] = False
    card = UT.cards(st, "cpu")
    seer = TR.Seer(P)
    raw = seer.raw(st)

    class _ForcedPlayer:
        allow = (SC.HOLD, SC.ATTACK, SC.COUNTER)
        def __init__(self, want_slot):
            self.want_slot = want_slot
        def __call__(self, v):
            fr = v.frames()
            sk = v.order["skill"].clone()
            tg = v.order["tgt"].clone()
            sd = v.order["side"].clone()
            ap = v.order["approach"].clone()
            if self.want_slot is not None and tg[0, 0].item() < 0:
                sk[0, 0] = SC.ATTACK
                tg[0, 0] = self.want_slot
                ap[0, 0] = 1  # Try flank LEFT -> masks must force FRONT (0) on chase!
            return {"skill": sk, "target": tg, "side": sd, "approach": ap, **fr}

    with CH.chase_ctx(True):
        pl = _ForcedPlayer(want_slot=LORD_SL)
        tac = LW.Tacticians(1, st.N, 1, torch.device("cpu"), player=pl)
        g = GR.stage0(st.u["side"] == 1, None, DC.VERBS.index("hold"))
        tac.apply(g, torch.ones((1, 1), dtype=torch.bool), torch.zeros((1, 1), dtype=torch.bool), raw)

        # Tick 0 (t=0): Swordsman (slot 0) accepts chase on routing enemy Lord (slot 3) at 70 m (> 60m hold leash!)
        tac.tick(raw, card, bounds=P.map_half, now=0.0)
        assert int(tac.tgt[0, 0].item()) == LORD_SL and bool(tac.chase[0, 0].item()), "Chase flag must be set AFTER masks!"
        assert int(tac.approach[0, 0].item()) == 0, "Chase order MUST force FRONT approach!"

        # Tick 1 (t=5): Stay at 75 m (still > 60 m normal leash, <= 95 m chase leash) -> chase MUST persist!
        st.u["z"][0, LORD_SL] = 75.0
        raw1 = seer.raw(st)
        pl.want_slot = None
        tac.tick(raw1, card, bounds=P.map_half, now=5.0)
        assert int(tac.tgt[0, 0].item()) == LORD_SL and bool(tac.chase[0, 0].item()), "Active chase exempt from 60m normal leash!"
        assert bool(tac.view["view"].fx.striking[0, 0].item()), "Active chase must keep fx.striking=True!"

        # Explicit top-K drop retention: even if chased router drops out of top-K (`t_row == -1`),
        # raw-slot `chase_slot_valid` keeps `fx.t_valid == True` & `fx.striking == True`!
        from net.tactic import orders as OR
        v_cur = tac.view["view"]
        rr_drop = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in v_cur.rr.items()}
        hit_lord = rr_drop["slot"] == LORD_SL
        rr_drop["slot"] = torch.where(hit_lord, torch.full_like(rr_drop["slot"], -1), rr_drop["slot"])
        rr_drop["mask"] = rr_drop["mask"] & ~hit_lord
        fx_drop = OR.Facts(rr_drop, v_cur.ctx, v_cur.order, chase_slot_valid=torch.tensor([[True, False, False]]))
        assert int(fx_drop.t_row[0, 0].item()) == -1, "Target dropped from top-K"
        assert bool(fx_drop.t_valid[0, 0].item()) and bool(fx_drop.striking[0, 0].item()), (
            "Raw-slot chase_slot_valid MUST preserve t_valid & striking when router leaves top-K!"
        )

        # Test Unit.intend: PACE_SLOW + chase=True -> run=True! Shooter with chase=True -> HOLD!
        raw_u = V.raw(st, P.sim["formation"]["spacing_m"], missile=P.sim["missile"])
        unit = SC.Unit()
        ar = {"x": st.u["x"].clone(), "z": st.u["z"].clone(), "b": st.u["b"].clone(),
              "front": torch.full_like(st.u["x"], 48.0), "depth": torch.full_like(st.u["x"], 48.0)}
        ord_u = {
            "skill": torch.tensor([[SC.ATTACK, SC.ATTACK, 0, 0, 0, 0]]),
            "area": ar,
            "target": torch.tensor([[LORD_SL, LORD_SL, -1, -1, -1, -1]]),
            "pace": torch.tensor([[Nt.PACE_SLOW, Nt.PACE_SLOW, 0, 0, 0, 0]]),
            "approach": torch.tensor([[1, 0, 0, 0, 0, 0]]),
            "chase": torch.tensor([[True, True, False, False, False, False]]),
            "last": None,
        }
        own_m = torch.tensor([[True, True, False, False, False, False]])
        io = unit.intend(raw_u, ord_u, own_m)
        assert int(io.kind[0, 0].item()) == O.ATTACK and int(io.target[0, 0].item()) == LORD_SL and bool(io.run[0, 0].item()), (
            "Melee chaser must emit ATTACK(run=True) even under PACE_SLOW and approach=LEFT!"
        )
        assert int(io.kind[0, 1].item()) == O.HOLD, "Shooter MUST NEVER chase a router (v6 routing-fire fix untouched)!"

        # CRITICAL ASTRA BLOCKER #4: Standing interceptor touches chaser in melee -> IMMEDIATELY fights back via strike!
        st_int = scenario.build([army], P)
        st_int.u["r"][0, LORD_SL] = True
        st_int.u["s"][0, LORD_SL] = False
        # Put standing enemy slot 5 in direct melee contact with slot 0!
        st_int.u["x"][0, INTERCEPT_SL] = 0.0
        st_int.u["z"][0, INTERCEPT_SL] = 2.0
        st_int.u["m"][0, 0] = True
        st_int.u["m"][0, INTERCEPT_SL] = True
        raw_u_int = V.raw(st_int, P.sim["formation"]["spacing_m"], missile=P.sim["missile"])
        io_int = unit.intend(raw_u_int, ord_u, own_m)
        assert int(io_int.kind[0, 0].item()) == O.ATTACK and int(io_int.target[0, 0].item()) == INTERCEPT_SL, (
            f"Intercepted chaser MUST strike interceptor slot {INTERCEPT_SL}, got kind={io_int.kind[0, 0]}, tgt={io_int.target[0, 0]}"
        )

        # Simulate chase timeout (> 120 s) -> drops chase AND cooldown prevents immediate re-issue!
        pl.want_slot = LORD_SL
        tac.tick(raw1, card, bounds=P.map_half, now=125.0)
        assert int(tac.tgt[0, 0].item()) == -1 and not bool(tac.chase[0, 0].item()), (
            "Chase age > 120s must drop chase AND cooldown must block immediate re-issue on same tick!"
        )
        # Still in cooldown at t=130 (< 125 + 20) -> STILL blocked!
        tac.tick(raw1, card, bounds=P.map_half, now=130.0)
        assert int(tac.tgt[0, 0].item()) == -1, "Per-target cooldown must block re-issue before cooldown_s!"

        # After cooldown expires (t=150): re-issue chase, then test RALLY of enemy Lord -> immediate cancel!
        tac.tick(raw1, card, bounds=P.map_half, now=150.0)
        assert int(tac.tgt[0, 0].item()) == LORD_SL and bool(tac.chase[0, 0].item())
        st.u["r"][0, LORD_SL] = False  # Enemy Lord rallied!
        raw_ral = seer.raw(st)
        pl.want_slot = None
        tac.tick(raw_ral, card, bounds=P.map_half, now=155.0)
        assert int(tac.tgt[0, 0].item()) == -1 and not bool(tac.chase[0, 0].item()), (
            "When chased enemy Lord rallies, chase flag must clear AND illegal G0->Lord attack must cancel!"
        )

        # Test SHATTER (s=1) cancels active chase immediately!
        st.u["r"][0, LORD_SL] = True
        st.u["s"][0, LORD_SL] = False
        pl.want_slot = LORD_SL
        tac.tick(seer.raw(st), card, bounds=P.map_half, now=160.0)
        assert int(tac.tgt[0, 0].item()) == LORD_SL and bool(tac.chase[0, 0].item())
        st.u["s"][0, LORD_SL] = True  # Shattered!
        pl.want_slot = None
        tac.tick(seer.raw(st), card, bounds=P.map_half, now=165.0)
        assert int(tac.tgt[0, 0].item()) == -1 and not bool(tac.chase[0, 0].item()), (
            "Shattered target (s=1) MUST cancel active chase!"
        )


def test_6_tp1_teacher_quiet_twins_quota_grads_and_replay_parity():
    from net.tactic import scenes_chase as CHS
    from net.tactic import train_tp1 as TTP1
    from sim.params import load

    P = load()
    # 1. Verify all 10 axes (20 paired scenes = 10 cause + 10 quiet twins): 100% teacher MAKES & 0% false twin!
    sp = CHS.set_specs(20, 855_030_000, split="V_tp1")
    res = TTP1.eval_tp1_torch(sp, "T", None, P, device="cpu", chunk=20, compile_step=None)
    assert res["MAKES_cause"]["share"] == 1.0, res
    assert res["QUIET_twin_false"]["share"] == 0.0, res
    assert res["ELITE_kept"]["share"] == 1.0, res
    assert res["EXECUTES"]["n"] == 10, res

    # 2. Verify held-out H_tp1 axes (dist_band 70-85m, army_size 7v5, map kho_wastes_01)
    sp_h = CHS.set_specs(6, 870_000_000, split="H_tp1")
    res_h = TTP1.eval_tp1_torch(sp_h, "T", None, P, device="cpu", chunk=6, compile_step=None)
    assert res_h["MAKES_cause"]["share"] == 1.0, res_h
    assert res_h["QUIET_twin_false"]["share"] == 0.0, res_h
    assert res_h["EXECUTES"]["n"] == 3, res_h

    # 3. Verify out_of_set == 0, gradient flow into ALL 3 new params, and zero + non-zero live == replay parity!
    ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if ckpt.is_file():
        gr = TTP1.grad_and_replay_parity_audit(str(ckpt), device="cpu", n_scenes=20)
        assert gr["out_of_set"] == 0
        assert gr["n_pos_labels"] > 0 and gr["n_neg_labels"] > 0
        assert gr["grad_norm_chase_row_lin"] > 0.0
        assert gr["grad_norm_l1_chase"] > 0.0
        assert gr["grad_abs_chase_bias"] > 0.0
        assert gr["live_vs_replay_missed_keys"] == 0
        assert gr["live_vs_replay_max_diff"] < 1e-4
        assert gr["live_vs_replay_nonzero_max_diff"] < 1e-4
        assert gr["live_vs_replay_chase_slots_max_diff"] < 1e-4
        assert gr["live_vs_replay_chase_slots_checked"] > 0
        assert gr["live_vs_replay_nonzero_logit_shift"] > 0.1


def test_7_sim_bridge_full_chase_parity_through_gate():
    """End-to-end sim (`TacticSide`) <-> bridge (`TacticChain`) parity with `orders.chase.on = True`
    through rout -> chase -> shatter, verifying `edge_k`, `sv`, `open_chase`, `chase` flag after `masks`,
    and final gated orders (`kind`, `target`, `run`) after `reissue.Gate`!"""
    from bridge.companion import tactic_chain as TCH
    from contract.test_tactic_bridge_parity_torch import doc_of_sim
    from net.stage0 import battle as BA
    from net.tactic import chase as CH
    from net.tactic import heads as HD
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.unit import ckpt as UT
    from sim import battle, orders as O, scenario
    from sim import scripts as opponents
    from sim.params import load

    P = load()
    army = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_cha_general_0", "x": 0.0, "z": -90.0, "b": 0.0, "general": True},
                {"key": "wh_main_emp_inf_swordsmen", "x": -15.0, "z": -30.0, "b": 0.0},
                {"key": "wh_main_emp_inf_swordsmen", "x": 15.0, "z": -30.0, "b": 0.0},
            ]},
            2: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_cha_warlord_0", "x": 0.0, "z": 220.0, "b": 180.0, "general": True},
                {"key": "wh2_main_skv_inf_stormvermin_0", "x": -15.0, "z": 20.0, "b": 180.0},
                {"key": "wh2_main_skv_inf_clanrats_0", "x": 15.0, "z": 220.0, "b": 180.0},
            ]},
        },
    }
    st = scenario.build([army], P)
    # Start Stormvermin (slot 4) routing at 50 m distance (high value, cp != cost!), Warlord standing far
    st.u["x"][0, 3], st.u["z"][0, 3] = 0.0, 220.0
    st.u["r"][0, 4] = True
    st.u["s"][0, 4] = False
    st.u["hp"][0, 4] = 0.55
    st.u["hp_abs"][0, 4] = st.u["hp0"][0, 4] * 0.55

    # Build a small TacticNet2 configured to reliably pick the routing target when chase.on=True
    net = HD.TacticNet2(card=False).eval()
    with torch.no_grad():
        net.ptr.chase_bias.fill_(6.0)  # strongly prefer open routing target so chase activates deterministically!

    card = UT.cards(st, "cpu")
    sim_seer = TR.Seer(P)

    with CH.chase_ctx(True):
        me = BA.TacticSide(PN.NetPlayer(net, greedy=True))
        me.start(st, P, "cpu", card, None)
        comp = TCH.TacticChain(net, params=P, allow_flat=True)

        saw_chase = False
        saw_shatter_clear = False
        for s in range(18):
            if s == 10:
                # Force shatter at t=10s to verify synchronized chase cancellation -> HOLD!
                st.u["s"][0, 4] = True
                st.u["ms"][0, 4] = 7.0
            rs = sim_seer.raw(st)
            a = None
            if s % 5 == 0:
                me.tick(st, rs)
                a = TCH.tick_record(me.tac)
            me.second(st)
            comp.decide(doc_of_sim(st, 0, 1000 * s, own=1, terrain_path="flat"))
            if a is not None:
                rb = TCH.tick_record(comp.side.tac)
                assert torch.equal(a["slot"], rb["slot"]), s
                assert torch.allclose(a["edge_k"], rb["edge_k"], atol=1e-4), (s, a["edge_k"], rb["edge_k"])
                assert torch.allclose(a["sv"], rb["sv"], atol=1e-3), (s, a["sv"], rb["sv"])
                assert torch.equal(a["open_chase"], rb["open_chase"]), s
                assert torch.equal(a["chase"], rb["chase"]), s
                assert torch.equal(a["tgt"], rb["tgt"]), s
                assert torch.equal(a["skill"], rb["skill"]), s
                if bool(a["chase"].any()):
                    saw_chase = True
                if s >= 10 and not bool(a["chase"].any()):
                    saw_shatter_clear = True

            # Verify gated unit orders (kind, target, run) match 100% between sim & companion!
            mask = me.mine & (rs[..., TR.I["alive"]] > 0) & ~(rs[..., TR.I["r"]] > 0)
            oa, ob = me.units.intended, comp.units.intended
            assert torch.equal(oa.kind[mask], ob.kind[mask]), (s, oa.kind[mask], ob.kind[mask])
            assert torch.equal(oa.target[mask], ob.target[mask]), (s, oa.target[mask], ob.target[mask])
            assert torch.equal(oa.run[mask], ob.run[mask]), (s, oa.run[mask], ob.run[mask])

            for j in range(round(1.0 / P.dt)):
                o = O.merge(me.orders(st, j), opponents.hold(st), st.u["side"] == 2)
                battle.step(st, o, P)

    assert saw_chase, "Expected active chase order during ticks 0..9!"
    assert saw_shatter_clear, "Expected chase order to clear cleanly after shatter at t=10!"


def test_8_pregpu_blocker_fixes_cache_weights_watcher_and_stale_chase(tmp_path):
    """Covers Astra pre-GPU blockers 1-5 and Opus polish items 6-7:
      - `_CP_UNIT_CACHE` actually populates on default `params=None`
      - `Units.write` clears stale `chase` to `False` when `~o["on"]`
      - `paired_sim_battle_check` works cleanly with non-zero `n` and zero `AttributeError`
      - `compute_tp1_weights` applies `2.5x` ONLY on `is_router_target` (NOT standing attacks) and preserves exact
        `55/20/25` infantry/lord/shooter legacy balance
      - `v4_retention_ok` rejects `makes` drop > 0.05 or `false` rise > 0.02
      - `_save_ckpt` supports BOTH `TacticNet2` and `TacticNet3`
    """
    from net.operative import groups as GR
    from net.operative import lower as LW
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK
    from net.tactic import decide as DC
    from net.tactic import heads as HD
    from net.tactic import raw as TR
    from net.tactic import train_tp1 as TTP1
    from net.unit import ckpt as UT
    from sim import scenario
    from sim.params import load

    P = load()

    # 1. Opus #6: _CP_UNIT_CACHE populates cleanly on default params=None
    CH._CP_UNIT_CACHE = None
    tbl1 = CH._load_cp_units()
    assert CH._CP_UNIT_CACHE is not None and CH._CP_UNIT_CACHE is tbl1
    assert CH._load_cp_units() is tbl1

    # 2. Opus #7: Units.write clears stale `chase` when unit leaves active group (~o["on"])
    from net.stage0 import battle as BA
    army = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_inf_swordsmen", "x": 0.0, "z": 0.0, "b": 0.0},
            ]},
            2: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_cha_general_0", "x": 0.0, "z": 50.0, "b": 180.0, "general": True},
            ]},
        },
    }
    st = scenario.build([army], P)
    st.u["r"][0, 1] = True
    card = UT.cards(st, "cpu")
    raw = TR.Seer(P).raw(st)
    with CH.chase_ctx(True):
        me = BA.TacticSide(CH.TEACH_TP1_INF())
        me.start(st, P, "cpu", card, None)
        me.tick(st, raw)
        # Force chase=True on slot 0, then deactivate all groups (o["on"] becomes False) -> units.chase MUST clear!
        me.units.chase[0, 0] = True
        me.tac.active[:] = False
        me.units.write(me.tac)
        assert not bool(me.units.chase[0, 0].item()), "Stale chase flag must clear to False when ~o['on']!"

    # 3. Astra #1: paired_sim_battle_check 2-pair CPU dry-smoke (zero AttributeError, n == 2)
    paired = TTP1.paired_sim_battle_check(None, P, device="cpu", n=4, seed0=880_020_000, chunk=2, compile_step=None)
    assert paired["chase_off"]["rally_rate"]["n"] == 2
    assert paired["chase_on"]["rally_rate"]["n"] == 2

    # 4. Astra #4: v4_retention_ok enforces makes drop <= 0.05 and false rise <= 0.02
    base_v4 = {
        "TI1": {"MAKES_cause": {"share": 0.90}, "QUIET_pure_keep": {"share": 0.01}},
        "TS6": {"MAKES_cause": {"share": 0.88}, "slot_twin_false": {"share": 0.02}},
    }
    ok_good, _ = TTP1.v4_retention_ok(
        {"TI1": {"MAKES_cause": {"share": 0.86}, "QUIET_pure_keep": {"share": 0.03}},
         "TS6": {"MAKES_cause": {"share": 0.85}, "slot_twin_false": {"share": 0.03}}},
        base_v4,
    )
    assert ok_good
    ok_bad_m, _ = TTP1.v4_retention_ok(
        {"TI1": {"MAKES_cause": {"share": 0.84}, "QUIET_pure_keep": {"share": 0.01}},
         "TS6": {"MAKES_cause": {"share": 0.88}, "slot_twin_false": {"share": 0.02}}},
        base_v4,
    )
    assert not ok_bad_m
    ok_bad_f, _ = TTP1.v4_retention_ok(
        {"TI1": {"MAKES_cause": {"share": 0.90}, "QUIET_pure_keep": {"share": 0.04}},
         "TS6": {"MAKES_cause": {"share": 0.88}, "slot_twin_false": {"share": 0.02}}},
        base_v4,
    )
    assert not ok_bad_f

    # 5. Astra #5: _save_ckpt supports BOTH TacticNet2 and TacticNet3 round-trip
    n2 = HD.TacticNet2(card=False)
    p2 = tmp_path / "net2.pt"
    TTP1._save_ckpt(p2, n2, None, TTP1.TP1_DRILL_NAMES)
    r2, _, ck2 = TK.restore(str(p2), "cpu")
    assert type(r2) is HD.TacticNet2 and ck2["kind"] == TK.KIND2

    n3 = HD.TacticNet3(card=False)
    p3 = tmp_path / "net3.pt"
    TTP1._save_ckpt(p3, n3, None, TTP1.TP1_DRILL_NAMES)
    r3, _, ck3 = TK.restore(str(p3), "cpu")
    assert type(r3) is HD.TacticNet3 and ck3["kind"] == TK.KIND3

    # 6. Astra #3: compute_tp1_weights exact 55/20/25 legacy shares + 2.5x ONLY on router targets (NOT standing!)
    from types import SimpleNamespace
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.drill.levels import tactic_collect as TC
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import scenes_chase as CHS
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage4 as S4

    store_w = ST.Store(tmp_path / "wtest", "wtest", 1)
    buf_w = TC.ShardBuffer(store_w, side=False, check=0)
    sp_tp1_s = [{**s, "limit": 10, "end_s": 6} for s in CHS.set_specs(4, 855_050_000, split="V_tp1")]
    sp_s4_s = [{**s, "limit": 25, "end_s": 20} for s in S4S.set_specs(6, 805_050_000, split="V4", drills=("TI1", "TL2_LORD", "TS6"))]
    for kind, spx, is_tp1 in (("tp1_s", sp_tp1_s, True), ("s4_s", sp_s4_s, False)):
        gp_w = [None]
        def _mk(is_tp1=is_tp1, gp_w=gp_w):
            inf = CH.TEACH_TP1_INF() if is_tp1 else S4.TEACH_S4_INF()
            main = TC.Seen(inf)
            buf_w.seen = main
            rec_inf = CH.make_record_inf_tp1(main, hook=buf_w.hook(False)) if is_tp1 else S4.make_record_inf_s4(main, hook=buf_w.hook(False))
            rec_ld = S4.make_record_lord_s4(S4.LT4(enable_tl3=True), hook=buf_w.hook(False), enable_tl3=True)
            rec_sh = S4.make_record_shoot_s4(S4.SR4(enable_pack4=True), hook=buf_w.hook(False), enable_pack4=True)
            gp_w[0] = (rec_ld, rec_sh)
            return rec_inf
        ctx_m = CHS.ctx_tp1(enemy_lord=True, chase_on=True) if is_tp1 else S4S.ctx_s4(enemy_lord=True)
        with ctx_m:
            EP.run_player(
                "N", spx, [77101], len(spx), SimpleNamespace(device="cpu", sim=""), P,
                make=_mk,
                on_chunk=lambda ii, w, s, spx=spx, kind=kind: buf_w.flush(ii, spx, kind, False, ()),
                watch_cls=W.PinWatch, full=False, by_limit=False,
                group_player=lambda gp_w=gp_w: gp_w[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
            )
    rows_w, _, meta_w = ST.mixture_of([store_w], 10.0, LT.remap, None)
    w_all, w_st = TTP1.compute_tp1_weights(rows_w, meta_w, tp1_mass=0.30, mass_inf=0.55, mass_lord=0.20, mass_shoot=0.25)
    assert abs(w_st["legacy_shares"]["inf"] - 0.55) < 1e-3, w_st
    assert abs(w_st["legacy_shares"]["lord"] - 0.20) < 1e-3, w_st
    assert abs(w_st["legacy_shares"]["sh"] - 0.25) < 1e-3, w_st
    assert abs(w_st["shares_total"]["tp1_total"] - 0.30) < 1e-3, w_st
    assert w_st["weight_sums"]["tp1_router"] > 0.0 and w_st["weight_sums"]["tp1_null"] > 0.0, w_st
    # Verify per-slot weight ratio router vs null is exact 2.5x
    per_router = w_st["weight_sums"]["tp1_router"] / max(w_st["counts"]["tp1_router"], 1)
    per_null = w_st["weight_sums"]["tp1_null"] / max(w_st["counts"]["tp1_null"], 1)
    assert abs((per_router / per_null) - 2.5) < 1e-3, (per_router, per_null, w_st)
    if w_st["counts"]["tp1_standing"] > 0:
        per_stand = w_st["weight_sums"]["tp1_standing"] / w_st["counts"]["tp1_standing"]
        assert abs((per_stand / per_null) - 1.0) < 1e-3, (per_stand, per_null, w_st)
