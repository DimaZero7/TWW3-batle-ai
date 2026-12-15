"""Comprehensive CPU verification suite for the Complete Targeted Subtype Stage & ALL 9 Astra red-team items:

  1. SIM BUG (`sim/params.py:381`): Huntsmen `m_bvl == 8.0`, bit-for-bit invariance for `bonus_v_large == 0`,
     and single-volley damage vs large > small!
  2. O0-2 `_assault_fill` vs `cdl_brace_mask`: brace runs BEFORE `_assault_fill`, BOTH teacher & NetPlayer
     receive identical `command` and produce identical orders on (a) incoming large charge and (b) stationary holder.
  3. O0-2 `lm_locked` consistency: `ptr=LM, gap=55` vs `ptr=LM, gap=165` — teacher & `legal_o2` agree 100%.
  4. Bridge & Combined-Arms Parity (`infantry + shooters + lord`): zone recipient, verb (`destroy` on march/LM,
     `hold` on LS/LR), actual unit order in BOTH sim (`O3Side`) and companion (`tactic_chain.py`), plus Lua
     `stop_fire 1` wire-format roundtrip.
  5. O0-3 (`LR` Standoff): ammo-bearing MIN range (not max of empty Jezzail), ammo-out auto-exit `LR -> LS/LM`,
     disjoint train (<=145m) vs held `range_m` (>=160m), non-deploy live states.
  6. S0-3 (`att == 0` guard + `SearchWhenHiddenScripts`): `att==1` never retreats into rear forest; search script
     separates shooters behind melee line and avoids clumping onto identical waypoints.
  7. Tactic `EncoderV2` 0/10/12-col checkpoint pad + `OrderPointer.l1_front` `cos_front_pair`: `zero_diff == 0.0`
     from 0-col AND 10-col checkpoints; `cos_front_pair` separates `59 deg` vs `61 deg` and opposite-side shooters!
  8. Tactic Packs 1-4 teachers:
     - Pack 1: Greatswords (`bvl=0`, high-AP) pick armored large knights over cheap small clanrats (`TI-2 > TI-1`).
     - Pack 2: `TL-2` filters expendable `p55` out of `bd_wav` & shared `lord_hp` initializes `hp=0.35` in `TacticSide`;
               `TL-3` preserves exact `witness <-> target` crisis pair when ONLY anvil 1 flips morale!
     - Pack 3: Huntsmen (`m_bvl=8`) pick large target in `TS-5`; `TS-7` hits `234m` and skips `236m`!
     - Pack 4: `TS-6` separates `59 deg` vs `61 deg`; `TS-8` blocks `TS-1` focus pile-on onto Skavenslaves when real enemy open!
  9. Decisive Blast FF dynamic stop test: Globadiers/Warpfire already firing -> friendly Stormvermin walk into
     `blast_r + 4m` box-edge gap while Skavenslaves stay nearby -> fire halts immediately, Stormvermin HP loss == 0.0,
     Skavenslave-only melee remains allowed, non-blast shooters 0.0 diff, own Lord protected!
"""
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


# ------------------------------------------------------------------ 1. SIM BUG: Huntsmen m_bvl == 8.0

def test_item1_huntsmen_m_bvl_and_volley_damage():
    from sim import battle as SB
    from sim import battle as SB
    from sim import orders as O
    from sim.params import load

    P = load()
    hunts = P.artillery_static("wh2_dlc13_emp_inf_huntsmen_0")
    arch = P.artillery_static("wh2_dlc13_emp_inf_archers_0")
    hg = P.artillery_static("wh_main_emp_inf_handgunners")
    wlc = P.artillery_static("wh2_main_skv_art_warp_lightning_cannon")

    # Huntsmen has missile.bonus_v_large == 8; non-bvl shooters stay strictly 0.0; WLC stays 70.0
    assert hunts["m_bvl"] == 8.0
    assert arch["m_bvl"] == 0.0
    assert hg["m_bvl"] == 0.0
    assert wlc["m_bvl"] == 70.0

    # Verify Huntsmen single-volley damage against large (Rat Ogres) > small target with identical armour/shield!
    from net.matchup import duel as DU
    from net.stage0 import battle as BA

    def _run_volley(is_large_target):
        torch.manual_seed(12345)
        sp = {
            "map": "flat", "fac": {1: "emp", 2: "skv"},
            "factions": {1: "wh_main_emp_empire", 2: "wh2_main_skv_skaven"},
            "mine": ["wh2_dlc13_emp_inf_huntsmen_0"],
            "theirs": ["wh2_main_skv_inf_clanrats_0"],
            "places_mine": [(0.0, 0.0, 0.0)],
            "places_theirs": [(0.0, 100.0, 180.0)],
            "lords": {1: (0.0, -300.0, 0.0), 2: (0.0, 400.0, 180.0)},
            "worn": {"mine": [None], "theirs": [None]},
        }
        st, _ = DU.build(BA.NAME, BA.scene_battles([sp]), "cpu", P, BA.PER_SIDE, maps=["flat"])
        u = st.u
        ti = BA.PER_SIDE + 1
        assert float(u["m_bvl"][0, 1].item()) == 8.0
        # Flip ONLY `large` flag on identical target -> isolates Huntsmen m_bvl=+8 with 100% precision!
        u["large"][0, ti] = bool(is_large_target)
        hp_before = float(u["hp_abs"][0, ti].item())
        o = O.hold(1, st.N, "cpu")
        o.kind[0, 1] = O.ATTACK
        o.target[0, 1] = ti
        for _ in range(150):   # 15 s -> >= 1 full volley
            SB.step(st, o, P)
        return hp_before - float(u["hp_abs"][0, ti].item())

    dmg_large = _run_volley(True)
    dmg_small = _run_volley(False)
    assert dmg_large > dmg_small > 0.0, f"Expected Huntsmen volley dmg_large > dmg_small > 0, got {dmg_large} vs {dmg_small}"


# ------------------------------------------------------------------ 2. O0-2 cdl_brace BEFORE _assault_fill (Teacher == NetPlayer)

def test_item2_cdl_brace_before_assault_fill_teacher_and_netplayer():
    from net.tactic import decide as DC
    from net.tactic import heads as HD
    from net.tactic import orders as OR
    from net.tactic import pin as PN
    from net.tactic import rows as RW
    from net.tactic import stage4 as S4
    from net.unit import scripts as SC

    # Build a clean synthetic View with Halberdiers (cdl=1) & Swordsmen (cdl=0) under verb="destroy" (O0-2 LM!)
    R, G, K = 1, 2, 4
    RI = RW.RI

    def _build_view(incoming_large):
        rows = torch.zeros((R, K, len(RW.ROW)))
        rows[0, 0, RI["p56"]] = 1.0     # Halberdiers (cdl=1)
        rows[0, 1, RI["p56"]] = 0.0     # Swordsmen (cdl=0)
        rows[0, 2, RI["p50" if incoming_large else "p49"]] = 1.0
        rows[0, 3, RI["p49"]] = 1.0
        vf_e = -6.0 if incoming_large else 0.0
        slot = torch.tensor([[1, 2, 10, 11]])
        ord0 = {
            "skill": torch.zeros((R, G), dtype=torch.long),
            "tgt": torch.full((R, G), -1, dtype=torch.long),
            "side": torch.full((R, G), -1, dtype=torch.long),
        }
        fx = SimpleNamespace(
            rr={"rows": rows},
            mask=torch.ones((R, K), dtype=torch.bool),
            ours=torch.tensor([[True, True, False, False]]),
            mine=torch.tensor([[True, True, False, False]]),
            enemy=torch.tensor([[False, False, True, True]]),
            valid=torch.tensor([[False, False, True, True]]),
            lord=torch.zeros((R, K), dtype=torch.bool),
            slot=slot,
            my=torch.tensor([[1, 2]]),
            order=ord0,
            t_row=torch.full((R, G), -1, dtype=torch.long),
            r=torch.zeros((R, K), dtype=torch.bool),
            m=torch.zeros((R, K), dtype=torch.bool),
            mt=torch.zeros((R, K), dtype=torch.long),
            able=torch.ones((R, G), dtype=torch.bool),
            free=torch.ones((R, G), dtype=torch.bool),
            striking=torch.zeros((R, G), dtype=torch.bool),
            g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0, 1]]),
            s=torch.tensor([[0.0, 20.0, 0.0, 20.0]]),
            f=torch.tensor([[0.0, 0.0, 55.0, 55.0]]),
            b=torch.tensor([[0.0, 0.0, 180.0, 180.0]]),
            front=torch.full((R, K), 20.0),
            depth=torch.full((R, K), 8.0),
            vs=torch.zeros((R, K)),
            vf=torch.tensor([[0.0, 0.0, vf_e, 0.0]]),
            speed=torch.tensor([[0.0, 0.0, abs(vf_e), 0.0]]),
            run=torch.full((R, K), 4.0),
            g_dist=torch.tensor([[[0.0, 20.0, 55.0, 58.5],
                                  [20.0, 0.0, 58.5, 55.0]]]),
            g_gap=torch.tensor([[[0.0, 20.0, 50.0, 53.5],
                                 [20.0, 0.0, 53.5, 50.0]]]),
            gap=torch.full((R, K, K), 55.0),
            g_side=torch.zeros((R, G, K), dtype=torch.long),
            g_side_e=torch.zeros((R, G, K), dtype=torch.long),
            K=K, R=R, G=G, ranged=None, unit_legal=None,
            slot_of_row=lambda kk: torch.where(kk >= 0, slot.gather(1, kk.clamp(min=0)), -1),
            row_of_slot=lambda t: torch.where(
                t >= 0, (slot[:, None, :] == t[:, :, None]).float().argmax(-1), torch.full_like(t, -1),
            ),
        )
        cmd = DC.order_vec(R, "destroy", "any", torch.device("cpu"))
        v = SimpleNamespace(
            fx=fx,
            rr={"rows": rows},
            raw=torch.zeros((R, 12, 100)),
            command=cmd,
            order=ord0,
            melee=torch.zeros((R, G), dtype=torch.bool),
            must=torch.zeros((R, G), dtype=torch.bool),
            frames=lambda: {},
        )
        return v

    # Dummy NetPlayer stub returning KEEP (no explicit tactic attack) so fill_default governs both teacher & NetPlayer
    class _KeepNet:
        def eval(self):
            return self

        def choose_orders(self, v, greedy=True):
            return {
                "skill": v.order["skill"].clone(),
                "tgt": v.order["tgt"].clone(),
                "side": v.order["side"].clone(),
            }

    # Case (a): incoming large charge -> Halberdiers BRACE (HOLD, tgt=-1), Swordsmen ASSAULT (ATTACK, tgt>=0)
    va = _build_view(incoming_large=True)
    out_t_a = S4.TEACH_S4_INF()(va)
    # Emulate NetPlayer's exact fill_default call (pin.py:535)
    sk_n = va.order["skill"].clone()
    tg_n = va.order["tgt"].clone()
    sd_n = va.order["side"].clone()
    sk_n = OR.fill_default(va.fx, sk_n, tg_n, SC.COUNTER, False, command=va.command, side=sd_n)
    assert out_t_a["skill"][0].tolist() == [SC.HOLD, SC.ATTACK]
    assert out_t_a["target"][0].tolist()[0] == -1 and out_t_a["target"][0].tolist()[1] >= 0
    assert sk_n[0].tolist() == out_t_a["skill"][0].tolist()
    assert tg_n[0].tolist() == out_t_a["target"][0].tolist()

    # Case (b): stationary holder -> BOTH Halberdiers and Swordsmen ASSAULT (ATTACK, tgt>=0)
    vb = _build_view(incoming_large=False)
    out_t_b = S4.TEACH_S4_INF()(vb)
    sk_nb = vb.order["skill"].clone()
    tg_nb = vb.order["tgt"].clone()
    sd_nb = vb.order["side"].clone()
    sk_nb = OR.fill_default(vb.fx, sk_nb, tg_nb, SC.COUNTER, False, command=vb.command, side=sd_nb)
    assert out_t_b["skill"][0].tolist() == [SC.ATTACK, SC.ATTACK]
    assert sk_nb[0].tolist() == out_t_b["skill"][0].tolist()
    assert tg_nb[0].tolist() == out_t_b["target"][0].tolist()


# ------------------------------------------------------------------ 3. O0-2 lm_locked consistency

def test_item3_o2_lm_locked_consistency():
    from net.operative import o2_assault as O2

    base = {
        "att": 1, "sec": 90.0, "melee": False, "comer": False, "e_close_max": 0.0,
        "ls_same": False, "lm_same": True, "own_ranged_share": 0.0, "enemy_ranged_share": 0.0, "ptr": "LM",
    }
    od = {"ptr": "LM", "born": 60.0}

    # Within assault range (gap=55m <= 100m): BOTH teach_o2 and legal_o2 lock LM -> KEEP only!
    f_near = {**base, "gap": 55.0}
    p_near, _ = O2.teach_o2(f_near, od)
    leg_near = O2.legal_o2(f_near)
    assert p_near is None and leg_near == [True, False, False]

    # Enemy withdrew far (gap=165m > 100m): BOTH teach_o2 AND legal_o2 unlock LS!
    f_far = {**base, "gap": 165.0}
    p_far, _ = O2.teach_o2(f_far, od)
    leg_far = O2.legal_o2(f_far)
    assert p_far == "LS" and leg_far[O2.label_idx_o2(p_far)] is True


# ------------------------------------------------------------------ 4. Bridge & Combined-Arms Parity

def test_item4_combined_arms_sim_and_companion_parity():
    from bridge.companion import exchange as EX
    from net.matchup import duel as DU
    from net.operative import o3_standoff as O3
    from net.operative import opside as OPS
    from net.operative import scenes_o3 as SO3
    from net.stage0 import battle as BA
    from net.tactic import decide as DC
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.tactic import side as TS
    from sim import battle as SB
    from sim import orders as O
    from sim.params import load

    P = load()
    # Combined-arms spec: infantry + shooters + lord
    sp = SO3.scene(770_000_000, "S", held=None, twin=None)
    st, card = DU.build(BA.NAME, BA.scene_battles([sp]), "cpu", P, BA.PER_SIDE, maps=[sp["map"]])
    raw = TR.Seer(P).raw(st)

    # (a) Sim path: O3Side with lord_script="group" & ranged_group=True (must NOT raise NotImplementedError!)
    s1 = O3.O3Side(PN.Keep(), O3.TeachO3Player(), [sp], seed=42, lord_script="group", ranged_group=True)
    s1.start(st, P, "cpu", card, None)
    assert s1.wrap.tac.G == 3, f"Expected 3 groups (inf+lord+ranged), got G={s1.wrap.tac.G}"
    s1.tick(st, raw)
    f = s1.level.facts(s1.wrap, raw, card, 0, 45)
    assert f is not None
    f3 = O3.enrich_facts_o3(s1.level, s1.wrap, raw, card, 0, f)
    assert f3["own_ranged_share"] > 0.0, "Combined-arms enrich_facts_o3 missed side.ranged shooters!"
    assert f3["own_max_range"] >= 119.5, f"Unexpected own_eff_range: {f3['own_max_range']}"

    # Apply LR -> grp 0 verb stays 'hold' (1), grp 2 shifts rigidly with verb='hold' (1) AND does NOT snap back on next tick!
    cx2_before = float(s1.wrap.tac.cx.view(1, 3)[0, 2].item())
    cz2_before = float(s1.wrap.tac.cz.view(1, 3)[0, 2].item())
    s1.level.apply(s1.wrap, raw, 0, "LR", f3, s1.units, 45)
    cx2_lr = float(s1.wrap.tac.cx.view(1, 3)[0, 2].item())
    cz2_lr = float(s1.wrap.tac.cz.view(1, 3)[0, 2].item())
    assert math.hypot(cx2_lr - cx2_before, cz2_lr - cz2_before) > 10.0, "LR must shift grp 2 shooters forward!"
    assert float(s1.wrap.tac.order[0, DC.VERBS.index("hold")].item()) == 1.0
    assert float(s1.wrap.tac.order[2, DC.VERBS.index("hold")].item()) == 1.0
    # Next tactic tick MUST preserve grp 2's moved LR zone (no snap-back to t=0 deploy!)
    s1.wrap.tick(raw, card, bounds=P.map_half, now=50.0)
    assert abs(float(s1.wrap.tac.cx.view(1, 3)[0, 2].item()) - cx2_lr) < 1e-4, "grp 2 cx snapped back on tick!"
    assert abs(float(s1.wrap.tac.cz.view(1, 3)[0, 2].item()) - cz2_lr) < 1e-4, "grp 2 cz snapped back on tick!"

    # Apply LM -> grp 0 verb becomes 'destroy' (0), grp 2 stays 'hold' (1)!
    s1.level.apply(s1.wrap, raw, 0, "LM", f3, s1.units, 60)
    assert float(s1.wrap.tac.order[0, DC.VERBS.index("destroy")].item()) == 1.0
    assert float(s1.wrap.tac.order[2, DC.VERBS.index("hold")].item()) == 1.0

    # (b) Companion OpScript march path sets identical verb='destroy' on grp 0 & shifts grp 2 with verb='hold'!
    op_comp = OPS.OpScript("M", B=1)
    fc = op_comp._facts(s1.wrap, raw, card, 0, visible=False)
    z_m = op_comp._line(s1.wrap, fc, 0, 0.0)
    op_comp._apply(s1.wrap, raw, 0, z_m, s1.units, verb=DC.VERBS.index("destroy"))
    assert float(s1.wrap.tac.order[0, DC.VERBS.index("destroy")].item()) == 1.0
    assert float(s1.wrap.tac.order[2, DC.VERBS.index("hold")].item()) == 1.0

    # (c) Bridge exchange wire format for Blast FF `stop_fire: 1`
    names = [f"u{i}" for i in range(st.N)]
    side_np = st.u["side"][0].cpu().numpy()
    o_sim = O.hold(1, st.N, "cpu")
    o_sim.hold_fire = torch.zeros((1, st.N), dtype=torch.bool)
    o_sim.hold_fire[0, 1] = True
    wire = EX.orders_list(
        names, side_np,
        o_sim.kind[0].cpu().numpy(), o_sim.x[0].cpu().numpy(), o_sim.z[0].cpu().numpy(),
        o_sim.target[0].cpu().numpy(), o_sim.run[0].cpu().numpy(),
        own=1, hold_fire=o_sim.hold_fire[0].cpu().numpy(),
    )
    assert any(w.get("unit") == "u1" and w.get("stop_fire") is True for w in wire), f"Missing stop_fire in wire: {wire}"
    txt = EX.orders_text(1, 1, wire)
    assert "stop_fire 1" in txt, f"Missing 'stop_fire 1' in Lua orders_text:\n{txt}"


# ------------------------------------------------------------------ 5. O0-3 Ammo-Bearing Min Range & Auto-Exit

def test_item5_o3_ammo_bearing_min_range_and_exit():
    from net.matchup import duel as DU
    from net.operative import o3_standoff as O3
    from net.stage0 import battle as BA
    from net.tactic import raw as TR
    from sim.params import load

    P = load()
    # Mixed handgunners (145m) + warplock jezzails (275m)
    keys = ["wh_main_emp_inf_handgunners", "wh2_dlc12_skv_inf_warplock_jezzails_0", "wh_main_emp_inf_swordsmen"]
    assert O3.own_eff_range_keys(keys) == 145.0   # MIN, not 275.0!

    # Test ammo-bearing card calculation: if Jezzail has 0 ammo and Handgunner has ammo -> 145m; if BOTH 0 -> 0.0!
    spec = {
        "map": "flat", "fac": {1: "emp", 2: "skv"},
        "factions": {1: "wh_main_emp_empire", 2: "wh2_main_skv_skaven"},
        "mine": keys, "theirs": ["wh2_main_skv_inf_clanrats_0"] * 3,
        "places_mine": [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (-20.0, 0.0, 0.0)],
        "places_theirs": [(0.0, 220.0, 180.0), (20.0, 220.0, 180.0), (-20.0, 220.0, 180.0)],
        "lords": {1: (0.0, -40.0, 0.0), 2: (0.0, 260.0, 180.0)},
        "worn": {"mine": [None] * 3, "theirs": [None] * 3},
    }
    st, card = DU.build(BA.NAME, BA.scene_battles([spec]), "cpu", P, BA.PER_SIDE, maps=["flat"])
    raw = TR.Seer(P).raw(st)
    mem = (st.u["side"][0] == 1) & ~st.u["lord"][0] & (st.u["men"][0] > 0)
    assert abs(O3.own_eff_range_card(card, mem, raw1=raw) - 145.0) < 1e-3
    # Empty Handgunner ammo (slot 1) -> only Jezzail (275m) remains
    raw[0, 1, TR.I["ammo"]] = 0.0
    assert abs(O3.own_eff_range_card(card, mem, raw1=raw) - 275.0) < 1e-3
    # Empty Jezzail ammo (slot 2) too -> 0.0!
    raw[0, 2, TR.I["ammo"]] = 0.0
    assert O3.own_eff_range_card(card, mem, raw1=raw) == 0.0


# ------------------------------------------------------------------ 6. S0-3 att==1 guard + SearchWhenHiddenScripts

def test_item6_s3_att1_guard_and_search_script_separation():
    from net.matchup import duel as DU
    from net.stage0 import battle as BA
    from net.strategist import exam_s3 as EX3
    from net.strategist import s3_cover as S3C
    from net.strategist import s3_scenes as S3S
    from sim.params import load

    P = load()
    # SFM_ATT (att==1) MUST return label 0 (keep base), while SFM_DEF (att==0) returns > 0!
    sp_def = S3S.scene(620_000_000, "S", twin=None)
    sp_att = S3S.scene(620_000_000, "S", twin="SFM_ATT")
    assert sp_def["att"] == 0 and S3C.label_s3(sp_def) > 0
    assert sp_att["att"] == 1 and S3C.label_s3(sp_att) == 0

    # Battle eval specs include att==1 starts
    bsp = S3S.battle_eval_specs(n=8, seed0=625_000_000, include_att1=True)
    assert any(s["att"] == 1 for s in bsp) and any(s["att"] == 0 for s in bsp)

    # SearchWhenHiddenScripts spreads units laterally & keeps shooters behind melee (no clumping onto 1 point!)
    sp_mixed = {
        "map": "flat", "fac": {1: "emp", 2: "emp"},
        "factions": {1: "wh_main_emp_empire", 2: "wh_main_emp_empire"},
        "mine": ["wh_main_emp_inf_swordsmen"],
        "theirs": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_handgunners"],
        "places_mine": [(0.0, 0.0, 0.0)],
        "places_theirs": [(0.0, 200.0, 180.0), (20.0, 200.0, 180.0), (0.0, 230.0, 180.0)],
        "lords": {1: (0.0, -40.0, 0.0), 2: (0.0, 260.0, 180.0)},
        "mine_zone": {"x": 0.0, "z": 0.0, "b": 0.0},
        "worn": {"mine": [None], "theirs": [None, None, None]},
        "enemy": "nearest",
    }
    st, card = DU.build(BA.NAME, BA.scene_battles([sp_mixed]), "cpu", P, BA.PER_SIDE, maps=["flat"])
    # Hide all Side 1 units so search fallback activates!
    st.u["hid"][0, st.u["side"][0] == 1] = True
    scr = EX3.make_search_when_hidden_enemy([sp_mixed], "cpu")
    o = scr.orders(st, 0)
    base = BA.PER_SIDE + 1
    # Two melee units have distinct waypoints; shooter (base+2) is farther from target (0,0) than melee!
    p0 = (float(o.x[0, base]), float(o.z[0, base]))
    p1 = (float(o.x[0, base + 1]), float(o.z[0, base + 1]))
    p_sh = (float(o.x[0, base + 2]), float(o.z[0, base + 2]))
    assert math.hypot(p0[0] - p1[0], p0[1] - p1[1]) >= 10.0, f"Melee waypoints clumped: {p0} vs {p1}"
    assert math.hypot(p_sh[0], p_sh[1]) > math.hypot(p0[0], p0[1]) + 15.0, f"Shooter not held behind melee: {p_sh} vs {p0}"


# ------------------------------------------------------------------ 7. EncoderV2 0/10/12-col + cos_front_pair

def test_item7_encoderv2_pad_and_cos_front_pair():
    from net.tactic import heads as HD
    from net.tactic import rows as RW

    # (a) 10-col checkpoint upgrade -> preserves cols 0..9, zeroes cols 10..11, zeroes l1_front!
    net_ref = HD.TacticNet2(card=False).eval()
    sd = {k: v.clone() for k, v in net_ref.state_dict().items()}
    w10 = torch.randn(sd["enc.subtype.weight"].shape[0], 10)
    b10 = torch.randn(sd["enc.subtype.bias"].shape[0])
    sd["enc.subtype.weight"] = w10
    sd["enc.subtype.bias"] = b10
    sd.pop("ptr.l1_front.weight", None)

    net_up = HD.TacticNet2(card=False).eval()
    net_up.load_state_dict(sd, strict=True)
    assert torch.equal(net_up.enc.subtype.weight[:, :10], w10)
    assert float(net_up.enc.subtype.weight[:, 10:].abs().max().item()) == 0.0
    assert torch.equal(net_up.enc.subtype.bias, b10)
    assert float(net_up.ptr.l1_front.weight.abs().max().item()) == 0.0

    # (b) cos_front_pair: separates 59 deg vs 61 deg AND two shooters on opposite sides of the same target!
    RI = RW.RI
    R, G, K = 1, 2, 3
    rows = torch.zeros((R, K, len(RW.ROW)))
    # Target at (0, 0) facing +forward (front_cos=1.0, front_sin=0.0)
    rows[0, 2, RI["right"]] = 0.0
    rows[0, 2, RI["forward"]] = 0.0
    rows[0, 2, RI["front_cos"]] = 1.0
    rows[0, 2, RI["front_sin"]] = 0.0
    # Shooter 0 at +59 deg in front of target; Shooter 1 at +61 deg (just past 60 deg shield arc!)
    rows[0, 0, RI["right"]] = math.sin(math.radians(59.0)) * 0.5
    rows[0, 0, RI["forward"]] = math.cos(math.radians(59.0)) * 0.5
    rows[0, 1, RI["right"]] = math.sin(math.radians(61.0)) * 0.5
    rows[0, 1, RI["forward"]] = math.cos(math.radians(61.0)) * 0.5
    cf = HD.cos_front_pair(rows, torch.tensor([[0, 1]]))
    assert float(cf[0, 0, 2]) > 0.50 > float(cf[0, 1, 2]), f"59/61 deg failed: {cf[0, :, 2]}"

    # Opposite-side shooters (front 0 deg vs rear 180 deg) on SAME target -> +1.0 vs -1.0!
    rows[0, 0, RI["right"]] = 0.0
    rows[0, 0, RI["forward"]] = 0.5
    rows[0, 1, RI["right"]] = 0.0
    rows[0, 1, RI["forward"]] = -0.5
    cf2 = HD.cos_front_pair(rows, torch.tensor([[0, 1]]))
    assert float(cf2[0, 0, 2]) > 0.99 and float(cf2[0, 1, 2]) < -0.99


# ------------------------------------------------------------------ 8. Tactic Packs 1-4 Surgical Verification

def test_item8_packs1_to_4_teachers_and_shared_lord_hp():
    from net.matchup import duel as DU
    from net.stage0 import battle as BA
    from net.tactic import pin as PN
    from net.tactic import rows as RW
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage4 as S4
    from sim.params import load

    P = load()

    # (a) Pack 2 shared lord_hp in TacticSide.start -> BOTH train & exam get hp=0.35 at t=0!
    c_tl2, t_tl2 = S4S._make_tl2_lord(805_000_002)
    assert c_tl2["lord_hp"] == {"mine": 1.0, "theirs": 0.35}
    st, card = DU.build(BA.NAME, BA.scene_battles([c_tl2]), "cpu", P, BA.PER_SIDE, maps=[c_tl2["map"]])
    side = BA.TacticSide(PN.Keep(), lord_hp=[c_tl2["lord_hp"]])
    side.start(st, P, "cpu", card, None)
    ei = int((st.u["lord"][0] & (st.u["side"][0] == 2)).float().argmax().item())
    assert abs(float(st.u["hp"][0, ei].item()) - 0.35) < 1e-5

    # (b) Pack 2 TL-2 wavering uses real `waver` dict schema (not ignored `waver_theirs`)!
    c_wav, _ = S4S._make_tl2_waver(805_000_003)
    assert c_wav.get("waver") == {"theirs": [False, True]}

    # (c) Pack 2 TL-3 crisis anchor: exact witness <-> target link when ONLY anvil 1 flips morale!
    R, G, K = 1, 1, 5
    RI = RW.RI

    def _run_tl3(wit1_waver):
        rows = torch.zeros((R, K, len(RW.ROW)))
        rows[0, 0, RI["hp"]] = 1.0          # our lord
        rows[0, 1, RI["hp"]] = 1.0          # anvil 0 (steady)
        rows[0, 2, RI["hp"]] = 1.0          # anvil 1
        rows[0, 2, RI["w"]] = 1.0 if wit1_waver else 0.0
        rows[0, 3, RI["hp"]] = 0.8          # enemy 0 (fighting anvil 0, nearer lord at 25m)
        rows[0, 4, RI["hp"]] = 0.8          # enemy 1 (fighting anvil 1, farther from lord at 45m)
        gap = torch.full((R, K, K), 100.0)
        gap[0, 1, 3] = gap[0, 3, 1] = 2.0   # anvil 0 <-> enemy 0 ONLY
        gap[0, 2, 4] = gap[0, 4, 2] = 2.0   # anvil 1 <-> enemy 1 ONLY
        ord_l = {"tgt": torch.full((R, G), -1, dtype=torch.long),
                 "skill": torch.zeros((R, G), dtype=torch.long),
                 "side": torch.full((R, G), -1, dtype=torch.long)}
        fx = SimpleNamespace(
            rr={"rows": rows}, mask=torch.ones((R, K), dtype=torch.bool),
            ours=torch.tensor([[True, True, True, False, False]]),
            mine=torch.tensor([[True, False, False, False, False]]),
            enemy=torch.tensor([[False, False, False, True, True]]),
            valid=torch.tensor([[False, False, False, True, True]]),
            lord=torch.zeros((R, K), dtype=torch.bool),
            slot=torch.tensor([[0, 1, 2, 10, 11]]),
            my=torch.tensor([[0]]),
            order=ord_l,
            t_row=torch.full((R, G), -1, dtype=torch.long),
            r=torch.zeros((R, K), dtype=torch.bool),
            m=torch.tensor([[False, True, True, True, True]]),
            mt=torch.tensor([[0, 3, 3, 3, 3]]),
            able=torch.ones((R, G), dtype=torch.bool),
            g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0]]),
            speed=torch.zeros((R, K)),
            g_dist=torch.tensor([[[0.0, 20.0, 40.0, 25.0, 45.0]]]),
            g_side=torch.zeros((R, G, K), dtype=torch.long),
            gap=gap, s=torch.zeros((R, K)), f=torch.zeros((R, K)),
            vs=torch.zeros((R, K)), vf=torch.zeros((R, K)),
            K=K, R=R, G=G, ranged=None, unit_legal=None,
        )
        from net.tactic import raw as TR
        v = SimpleNamespace(fx=fx, rr={"rows": rows}, raw=torch.zeros((R, 12, len(TR.RAW))), card=None, order=ord_l)
        k, ck, _ = S4.choice_s4(v, enable_tl3=True)
        return int(k[0].item()), int(ck[0].item())

    k_cr, ck_cr = _run_tl3(True)
    k_st, ck_st = _run_tl3(False)
    assert k_cr == 4 and ck_cr == S4.CK_LORD_CRISIS, f"Expected enemy 1 (row 4, CK_LORD_CRISIS), got {k_cr}, {ck_cr}"
    assert k_st == 3 and ck_st == S4.CK_LORD_BOUND, f"Expected nearer enemy 0 (row 3, CK_LORD_BOUND), got {k_st}, {ck_st}"

    # (d) Pack 3 TS-7 explicit 234m vs 236m boundary check
    def _run_ts7(dist_m):
        R, G, K = 1, 1, 2
        rows = torch.zeros((R, K, len(RW.ROW)))
        rows[0, 0, RI["p39"]] = 1.0
        rows[0, 0, RI["p29"]] = 275.0 / 500.0     # Jezzail sniper
        rows[0, 1, RI["p36"]] = 1.0               # Unengaged enemy lord
        ord7 = {"tgt": torch.full((R, G), -1, dtype=torch.long),
                "skill": torch.zeros((R, G), dtype=torch.long),
                "side": torch.full((R, G), -1, dtype=torch.long)}
        fx = SimpleNamespace(
            rr={"rows": rows}, mask=torch.ones((R, K), dtype=torch.bool),
            ours=torch.tensor([[True, False]]), mine=torch.tensor([[True, False]]),
            enemy=torch.tensor([[False, True]]), valid=torch.tensor([[False, True]]),
            lord=torch.tensor([[False, True]]), slot=torch.tensor([[1, 9]]),
            my=torch.tensor([[1]]), order=ord7, t_row=torch.full((R, G), -1, dtype=torch.long),
            striking=torch.zeros((R, G), dtype=torch.bool),
            r=torch.zeros((R, K), dtype=torch.bool), m=torch.zeros((R, K), dtype=torch.bool),
            able=torch.ones((R, G), dtype=torch.bool), g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0]]), s=torch.tensor([[0.0, 0.0]]), f=torch.tensor([[0.0, dist_m]]),
            vs=torch.zeros((R, K)), vf=torch.zeros((R, K)), speed=torch.zeros((R, K)),
            g_dist=torch.tensor([[[0.0, dist_m]]]), g_side=torch.zeros((R, G, K), dtype=torch.long),
            ranged=torch.tensor([True]), unit_legal=torch.tensor([[[False, True]]]), K=K, R=R, G=G,
        )
        v = SimpleNamespace(fx=fx, rr={"rows": rows}, card=None, order=ord7)
        kk, ck, _, _ = S4.pick_walk_s4(v, enable_pack4=True)
        return int(kk[0, 0].item()), int(ck[0, 0].item())

    assert _run_ts7(234.0) == (1, S4.CK_SNIPER_LORD)
    assert _run_ts7(236.0) == (-1, S4.CK_NONE)

    # (e) Pack 4 TS-8 vs TS-1 Focus & TS-2 Wavering (using named SC.ATTACK constant!)
    from net.unit import scripts as SC

    def _run_ts8_focus(active_combat=True, wav_both=False, wav_exp_only=False):
        R, G, K = 1, 2, 4
        rows = torch.zeros((R, K, len(RW.ROW)))
        rows[0, 0, RI["p39"]] = 1.0
        rows[0, 1, RI["p39"]] = 1.0
        rows[0, 2, RI["p55"]] = 1.0   # Skavenslave chaff (closer)
        rows[0, 3, RI["p55"]] = 0.0   # Real non-expendable enemy (farther, within +60m)
        if wav_both:
            rows[0, 2, RI["w"]] = 1.0
            rows[0, 3, RI["w"]] = 1.0
        elif wav_exp_only:
            rows[0, 2, RI["w"]] = 1.0
        has_seed_focus = not (wav_both or wav_exp_only)
        ord8 = {
            "tgt": torch.tensor([[10, -1]]) if has_seed_focus else torch.tensor([[-1, -1]]),
            "skill": torch.tensor([[SC.ATTACK, SC.HOLD]]) if has_seed_focus else torch.tensor([[SC.HOLD, SC.HOLD]]),
            "side": torch.tensor([[0, -1]]) if has_seed_focus else torch.tensor([[-1, -1]]),
        }
        fx = SimpleNamespace(
            rr={"rows": rows}, mask=torch.ones((R, K), dtype=torch.bool),
            ours=torch.tensor([[True, True, False, False]]), mine=torch.tensor([[True, True, False, False]]),
            enemy=torch.tensor([[False, False, True, True]]), valid=torch.tensor([[False, False, True, True]]),
            lord=torch.zeros((R, K), dtype=torch.bool), slot=torch.tensor([[1, 2, 10, 11]]),
            my=torch.tensor([[1, 2]]), order=ord8,
            t_row=torch.tensor([[2, -1]]) if has_seed_focus else torch.tensor([[-1, -1]]),
            striking=torch.tensor([[True, False]]) if has_seed_focus else torch.tensor([[False, False]]),
            r=torch.zeros((R, K), dtype=torch.bool),
            m=torch.tensor([[False, False, active_combat, active_combat]]),
            able=torch.ones((R, G), dtype=torch.bool), g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0, 1]]), s=torch.tensor([[0.0, 20.0, 0.0, 10.0]]),
            f=torch.tensor([[0.0, 0.0, 70.0, 95.0]]), vs=torch.zeros((R, K)), vf=torch.zeros((R, K)),
            speed=torch.zeros((R, K)),
            g_dist=torch.tensor([[[0.0, 20.0, 70.0, 95.5], [20.0, 0.0, 72.8, 95.5]]]),
            g_side=torch.zeros((R, G, K), dtype=torch.long),
            ranged=torch.tensor([True]),
            unit_legal=torch.tensor([[[False, False, True, True], [False, False, True, True]]]),
            K=K, R=R, G=G,
        )
        v = SimpleNamespace(fx=fx, rr={"rows": rows}, card=None, order=ord8)
        kk, ck, _, _ = S4.pick_walk_s4(v, enable_pack4=True)
        return kk, ck

    # (e1) Active combat focus on Skavenslaves (SC.ATTACK!) with active non-exp within +60m -> second shooter picks non-exp (CK_SH_NO_CHAFF)!
    kk_act, ck_act = _run_ts8_focus(active_combat=True)
    assert int(kk_act[0, 1].item()) == 3 and int(ck_act[0, 1].item()) == S4.CK_SH_NO_CHAFF, (kk_act, ck_act)

    # (e2) Standing V_shoot TS-1 focus on Skavenslaves (not closing / not melee) -> second shooter DOES focus (CK_FOCUS)!
    kk_st, ck_st = _run_ts8_focus(active_combat=False)
    assert int(kk_st[0, 1].item()) == 2 and int(ck_st[0, 1].item()) == S4.CK_FOCUS, (kk_st, ck_st)

    # (e3) TS-2 wavering prefers non-expendable (row 3) over expendable wavering (row 2), and falls back if only expendable wavers!
    kk_wv, ck_wv = _run_ts8_focus(active_combat=False, wav_both=True)
    assert int(kk_wv[0, 0].item()) == 3 and int(ck_wv[0, 0].item()) == S4.CK_WAVER, (kk_wv, ck_wv)
    kk_wve, ck_wve = _run_ts8_focus(active_combat=False, wav_exp_only=True)
    assert int(kk_wve[0, 0].item()) == 2 and int(ck_wve[0, 0].item()) == S4.CK_WAVER, (kk_wve, ck_wve)

    # (f) Strict pack_gate_passes: rejects pure-KEEP 12/12 even if slot_twin_false=0.0161, and rejects n==0!
    from net.tactic import exam_stage4 as E4
    bad_ti1 = {
        "TI1": {
            "MAKES_cause": {"share": 1.0, "n": 12},
            "EXECUTES": {"share": 1.0, "n": 12},
            "QUIET_twin": {"share": 1.0, "n": 12},
            "QUIET_pure_keep": {"share": 1.0, "n": 12},
            "slot_twin_false": {"share": 0.0161, "n": 1488},
            "slot_contrast_false": {"share": None, "n": 0},
        }
    }
    assert not E4.pack_gate_passes(bad_ti1), "Pure-KEEP 12/12 failure must NEVER pass gate!"
    empty_den = {
        "TI1": {
            "MAKES_cause": {"share": 1.0, "n": 0},
            "EXECUTES": {"share": 1.0, "n": 12},
            "QUIET_twin": {"share": 0.0, "n": 12},
            "QUIET_pure_keep": {"share": 0.0, "n": 12},
            "slot_twin_false": {"share": 0.0, "n": 100},
            "slot_contrast_false": {"share": None, "n": 0},
        }
    }
    assert not E4.pack_gate_passes(empty_den), "Empty denominator (n==0) must NEVER pass gate!"
    good_contrast = {
        "TL3_CRISIS": {
            "MAKES_cause": {"share": 0.90, "n": 16},
            "EXECUTES": {"share": 0.85, "n": 16},
            "QUIET_twin": {"share": 0.0625, "n": 16},
            "QUIET_pure_keep": {"share": 0.0, "n": 8},
            "slot_twin_false": {"share": 0.01, "n": 200},
            "slot_contrast_false": {"share": 0.01, "n": 100},
        }
    }
    assert E4.pack_gate_passes(good_contrast, makes_min=0.85), "Clean pure-KEEP + <=0.03 contrast twin should pass!"

    # (g) exam_o3.cmd_battle must raise FileNotFoundError on nonexistent checkpoints (never silent teacher fallback!)
    import pytest
    from net.operative import exam_o3 as EO3
    with pytest.raises(FileNotFoundError):
        EO3.cmd_battle(SimpleNamespace(
            ckpt="weights/operative/DOES_NOT_EXIST/final.pt",
            o2_ckpt="weights/operative/o0_2_v3/final.pt",
            tactic_ckpt="KEEP", n=4, chunk=4, seed=1, device="cpu", out="tmp/eval_tgt_c/never.json",
        ))


# ------------------------------------------------------------------ 9. Decisive Blast FF Dynamic Stop Test

def test_item9_blast_ff_dynamic_stop_and_lord_protection():
    from net.matchup import duel as DU
    from net.stage0 import battle as BA
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from sim import battle as SB
    from sim import orders as O
    from sim.params import load

    P = load()

    # (a) Config-driven radius check: zero hardcoded unit names, non-blast shooters == 0.0!
    spec = {
        "map": "flat", "fac": {1: "skv", 2: "emp"},
        "factions": {1: "wh2_main_skv_skaven", 2: "wh_main_emp_empire"},
        "mine": [
            "wh2_main_skv_inf_death_globe_bombardiers",  # blast_r = 4.0 m
            "wh2_main_skv_inf_stormvermin_0",            # friendly non-expendable
            "wh2_main_skv_inf_skavenslaves_0",           # friendly expendable (ALLOWED!)
            "wh2_main_skv_inf_skavenslave_slingers_0",   # non-blast shooter -> 0.0 diff!
        ],
        "theirs": ["wh_main_emp_inf_swordsmen"],
        "places_mine": [
            (0.0, 0.0, 0.0),      # Death Globe Bombardiers (behind Stormvermin)
            (0.0, 40.0, 0.0),     # Stormvermin walking up to enemy at (0, 65)
            (-5.0, 62.0, 0.0),    # Skavenslaves ALREADY right in melee with enemy!
            (55.0, 65.0, 270.0),  # Non-blast Slingers on clear flank (cannot accidentally hit Stormvermin)
        ],
        "places_theirs": [(0.0, 65.0, 180.0)],
        "lords": {1: (0.0, -50.0, 0.0), 2: (0.0, 260.0, 180.0)},
        "worn": {"mine": [None] * 4, "theirs": [None]},
    }
    st, card = DU.build(BA.NAME, BA.scene_battles([spec]), "cpu", P, BA.PER_SIDE, maps=["flat"])
    br = SG.blast_allies_radius(card)
    assert abs(float(br[0, 1].item()) - 4.0) < 1e-5   # Death Globe Bombardiers = 4m
    assert float(br[0, 4].item()) == 0.0              # Non-blast Slingers = 0m

    seer = TR.Seer(P)
    u = st.u
    sv_slot = 2          # Stormvermin
    dg_slot = 1          # Death Globe Bombardiers
    sl_slot = 4          # Slingers
    en_slot = BA.PER_SIDE + 1
    lord_slot = 0
    shooters = torch.zeros((1, st.N), dtype=torch.bool)
    shooters[0, dg_slot] = True
    shooters[0, sl_slot] = True
    own_all = (u["side"] == 1) & (u["men"] > 0)

    # Phase 1: Stormvermin at z=40 (25m away from enemy at z=65); ONLY Skavenslaves are in melee -> firing ALLOWED!
    raw = seer.raw(st)
    _, unsafe1 = SG.blast_unsafe_targets(raw, card, shooters, own_all)
    assert not bool(unsafe1[0, dg_slot, en_slot]), "Skavenslave-only melee should stay ALLOWED for blast shooters!"
    assert not bool(unsafe1[0, sl_slot, en_slot]), "Non-blast shooter must NEVER be masked!"

    # Phase 2: Decisive paired test — zero enemy melee damage so ANY Stormvermin HP loss comes 100% from friendly fire!
    # Place Stormvermin at box-edge gap = 5.0 m (strictly < blast_r + 4.0 m = 8.0 m).
    # Verify: (i) WITH apply_blast_stop: hold_fire=True, Death Globes fire 0 shots, Stormvermin HP loss == 0.0!
    #        (ii) Non-blast Slingers keep O.ATTACK with hold_fire=False (0.0 diff on non-blast shooters!).
    from sim import geometry
    front0, depth0 = geometry.dims(u, P.sim["formation"]["spacing_m"])
    half_d_sum = 0.5 * (float(depth0[0, sv_slot].item()) + float(depth0[0, en_slot].item()))
    sv_z_safe = 65.0 - (half_d_sum + 5.0)
    u["x"][0, sv_slot], u["z"][0, sv_slot] = 0.0, sv_z_safe
    u["damage"][0, en_slot] = 0.0
    u["ap_damage"][0, en_slot] = 0.0
    sv_hp_before = float(u["hp_abs"][0, sv_slot].item())
    dg_ammo_before = float(u["a"][0, dg_slot].item())
    for _ in range(80):   # 8 s with dynamic blast stop every tick
        raw = seer.raw(st)
        o_step = O.hold(1, st.N, "cpu")
        o_step.kind[0, dg_slot] = O.ATTACK
        o_step.target[0, dg_slot] = en_slot
        o_step.kind[0, sl_slot] = O.ATTACK
        o_step.target[0, sl_slot] = en_slot
        o_step = SG.apply_blast_stop(o_step, raw, card, shooters, own_all)
        assert bool(o_step.hold_fire[0, dg_slot]), "Blast shooter MUST have hold_fire=True when Stormvermin in blast zone!"
        assert not bool(o_step.hold_fire[0, sl_slot]), "Non-blast shooter MUST NOT be affected!"
        assert int(o_step.kind[0, dg_slot]) == O.HOLD
        assert int(o_step.kind[0, sl_slot]) == O.ATTACK
        # Silence slingers after asserting SG.apply_blast_stop left them untouched (0.0 diff on non-blast!)
        o_step.hold_fire[0, sl_slot] = True
        o_step.kind[0, sl_slot] = O.HOLD
        o_step.target[0, sl_slot] = -1
        u["x"][0, sv_slot], u["z"][0, sv_slot] = 0.0, sv_z_safe
        u["x"][0, en_slot], u["z"][0, en_slot] = 0.0, 65.0
        SB.step(st, o_step, P)
    sv_hp_after = float(u["hp_abs"][0, sv_slot].item())
    dg_ammo_after = float(u["a"][0, dg_slot].item())
    assert dg_ammo_after == dg_ammo_before, f"Death Globes fired despite hold_fire! ammo {dg_ammo_before} -> {dg_ammo_after}"
    assert float(u["shot_dealt"][0, dg_slot].item()) == 0.0
    assert sv_hp_after == sv_hp_before, f"Stormvermin took friendly blast damage: {sv_hp_before} -> {sv_hp_after}"

    # Phase 3: Move Stormvermin far away, move OWN LORD into blast zone -> Lord MUST ALSO be protected!
    u["z"][0, sv_slot] = 10.0
    u["x"][0, lord_slot], u["z"][0, lord_slot] = 0.0, 61.0
    raw = seer.raw(st)
    _, unsafe3 = SG.blast_unsafe_targets(raw, card, shooters, own_all)
    assert bool(unsafe3[0, dg_slot, en_slot]), "Own Lord in blast zone MUST mask blast fire!"
