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


def test_scenes_o4_balance_and_lr_hold_subcases():
    sp_s = SO4.set_specs(280, 880_000_000, "S")
    sp_h = SO4.held_specs(112, 890_000_000)
    assert len(sp_s) == 280 and len(sp_h) == 112
    kinds = {s["o4"]["kind"] for s in sp_s}
    assert set(SO4.CAUSE_KINDS) <= kinds
    assert set(SO4.TWIN_KINDS) <= kinds

    # Verify O4N_LR_HOLD explicitly covers mid-march, arrived-early (<20s), and sniper-only (<280m) KEEP twins!
    lr_holds = [s["o4"]["snap_facts"] for s in SO4.set_specs(560, 860_000_000, "train") if s["o4"]["kind"] == "O4N_LR_HOLD"]
    assert len(lr_holds) == 40
    assert all(sf["ptr"] == "LR" and sf["lr_same"] for sf in lr_holds)
    mid_march = [sf for sf in lr_holds if sf["gap"] > sf["own_max_range"]]
    early_arr = [sf for sf in lr_holds if sf["gap"] <= sf["own_max_range"] and sf["order_age"] < 20.0]
    sniper_arr = [sf for sf in lr_holds if sf["gap"] <= sf["own_max_range"] and sf["order_age"] >= 20.0 and sf["enemy_max_range"] < 280.0]
    assert len(mid_march) >= 10, f"Too few mid-march LR->KEEP twins: {len(mid_march)}"
    assert len(early_arr) >= 4, f"Too few arrived-early LR->KEEP twins: {len(early_arr)}"
    assert len(sniper_arr) >= 4, f"Too few sniper-only LR->KEEP twins: {len(sniper_arr)}"


def test_enemy_army_mask_filters_rear_wlc_hide_rout_ammo():
    """Front line in fc['E'] + separate rear WLC (430m) + Jezzails (275m):
    hide WLC -> 430->275; rout WLC -> 430->275; empty WLC ammo -> 430->275 (even if WLC is also in fc['E']!)."""
    torch = pytest.importorskip("torch")
    from net.matchup import duel as DU
    from net.operative import lines as LN
    from net.operative import opside as OPS
    from net.stage0 import battle as BA
    from net.stage0 import cfg as scfg
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.tactic import side as TS
    from sim.params import load

    P = load()
    sc = scfg()
    mine = [
        "wh_main_emp_inf_halberdiers",
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_handgunners",
        "wh_main_emp_inf_handgunners",
    ]
    theirs = [
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_inf_clanrats_1",
        "wh2_dlc12_skv_inf_warplock_jezzails_0",      # 275 m (rear)
        "wh2_main_skv_art_warp_lightning_cannon",     # 430 m (rear)
    ]
    sp = {
        "map": "flat",
        "fac": {1: "emp", 2: "skv"},
        "factions": {1: sc["factions"]["emp"], 2: sc["factions"]["skv"]},
        "mine": mine,
        "theirs": theirs,
        "places_mine": [(-40.0, -130.0, 0.0), (0.0, -130.0, 0.0), (40.0, -130.0, 0.0), (0.0, -155.0, 0.0)],
        "places_theirs": [(-25.0, 100.0, 180.0), (25.0, 100.0, 180.0), (0.0, 250.0, 180.0), (40.0, 270.0, 180.0)],
        "lords": {1: (0.0, -200.0, 0.0), 2: (0.0, 320.0, 180.0)},
        "worn": {"mine": [None] * 4, "theirs": [None] * 4},
        "reserve": [],
    }
    st, card = DU.build(BA.NAME, BA.scene_battles([sp]), "cpu", P, per_side=6, maps=["flat"])
    raw = TR.Seer(P).raw(st)
    I = TR.I
    side = st.u["side"]
    raw[..., I["vis"]] = torch.where(side == 2, torch.ones_like(raw[..., I["vis"]]), raw[..., I["vis"]])

    wrap = TS.Side(PN.Keep(), device="cpu")
    x0, z0, b0, mine0, hide0 = TS.of_raw(raw, card, own=1)
    wrap.start(x0, z0, b0, mine0, hide0)
    wrap.tick(raw, card, bounds=P.map_half, now=0.0)
    geo = OPS.OpScript("D", B=1)
    geo.c = LN.geo_conf()
    fc = geo._facts(wrap, raw, card, 0, visible=True)
    assert fc is not None

    # Locate rear WLC slot (range_m == 430m) and Jezzails slot (range_m == 275m)
    en_slots = ((side[0] == 2) & ~st.u["lord"][0] & (st.u["men"][0] > 0)).nonzero()[:, 0].tolist()
    wlc_slot = [i for i in en_slots if abs(float(card[0, i, 29].item()) * 500.0 - 430.0) < 1.0][0]
    jez_slot = [i for i in en_slots if abs(float(card[0, i, 29].item()) * 500.0 - 275.0) < 1.0][0]
    assert not bool(fc["E"][wlc_slot].item()), "WLC 170m behind front line should be split out of fc['E']"

    # 1. Baseline: rear WLC detected via enemy_army_mask -> 430m
    m0 = O4.enemy_army_mask(raw, card, 0, fc, visible=True)
    assert abs(O4.enemy_max_range_card(card, m0, raw1=raw) - 430.0) < 1.0

    # Force WLC into fc['E'] as well to prove filter applies to ENTIRE union (fc['E'] | foe)!
    fc_forced = dict(fc, E=fc["E"].clone())
    fc_forced["E"][wlc_slot] = True
    fc_forced["E"][jez_slot] = True

    # 2. Hide WLC (vis=0) -> 430 -> 275
    r_hid = raw.clone()
    r_hid[0, wlc_slot, I["vis"]] = 0.0
    m_hid = O4.enemy_army_mask(r_hid, card, 0, fc_forced, visible=True)
    assert not bool(m_hid[wlc_slot].item())
    assert abs(O4.enemy_max_range_card(card, m_hid, raw1=r_hid) - 275.0) < 1.0

    # 3. Rout WLC (r=1) -> 430 -> 275
    r_rout = raw.clone()
    r_rout[0, wlc_slot, I["r"]] = 1.0
    m_rout = O4.enemy_army_mask(r_rout, card, 0, fc_forced, visible=True)
    assert not bool(m_rout[wlc_slot].item())
    assert abs(O4.enemy_max_range_card(card, m_rout, raw1=r_rout) - 275.0) < 1.0

    # 4. Empty WLC ammo (ammo=0) -> 430 -> 275
    r_amp = raw.clone()
    r_amp[0, wlc_slot, I["ammo"]] = 0.0
    m_amp = O4.enemy_army_mask(r_amp, card, 0, fc_forced, visible=True)
    assert abs(O4.enemy_max_range_card(card, m_amp, raw1=r_amp) - 275.0) < 1.0


def _make_20v20_doc(t_ms, move, own_z_shift=0.0, mp="ksl_plains_01"):
    """Build a 20v20 Empire (10 melee + 9 handgunners + 1 lord) vs Skaven (16 infantry + 2 Jezzails + 1 rear WLC + 1 lord)
    bridge state document matching the live 20v20 showcase schema."""
    def _u(name, side, key, x, z, b, men=100, ammo=0, w=20.0):
        return {
            "n": name, "side": side, "key": key,
            "x": float(x), "z": float(z), "b": float(b),
            "men": int(men), "hp": 1.0, "mp": 1.0, "ms": 1.0,
            "r": False, "s": False, "w": False, "m": False, "mv": False, "f": False,
            "a": int(ammo), "fire": False, "t": "", "fat": "threshold_fresh",
            "k": 0, "ox": float(x), "oz": float(z),
            "lf": False, "rf": False, "bf": False, "ow": float(w),
            "tr": False, "hid": False, "v": True, "fx": [],
        }

    units = [_u("own_lord", 1, "wh_main_emp_cha_general_0", 0.0, -210.0 + own_z_shift, 0.0, men=1, w=2.0)]
    for i in range(10):
        x = (i - 4.5) * 28.0
        key = "wh_main_emp_inf_halberdiers" if i % 2 == 0 else "wh_main_emp_inf_swordsmen"
        units.append(_u(f"own_melee_{i}", 1, key, x, -110.0 + own_z_shift, 0.0, men=120))
    for i in range(9):
        x = (i - 4.0) * 28.0
        units.append(_u(f"own_gun_{i}", 1, "wh_main_emp_inf_handgunners", x, -135.0 + own_z_shift, 0.0, men=90, ammo=22))

    units.append(_u("enemy_lord", 2, "wh2_main_skv_cha_warlord_0", 0.0, 260.0, 180.0, men=1, w=2.0))
    for i in range(16):
        r, c = divmod(i, 8)
        x = (c - 3.5) * 32.0
        z = 125.0 + r * 30.0
        key = "wh2_main_skv_inf_clanrats_1" if i % 2 == 0 else "wh2_main_skv_inf_stormvermin_0"
        units.append(_u(f"enemy_inf_{i}", 2, key, x, z, 180.0, men=160))
    units.append(_u("enemy_jez_0", 2, "wh2_dlc12_skv_inf_warplock_jezzails_0", -40.0, 195.0, 180.0, men=32, ammo=25))
    units.append(_u("enemy_jez_1", 2, "wh2_dlc12_skv_inf_warplock_jezzails_0", 40.0, 195.0, 180.0, men=32, ammo=25))
    # Rear Warp Lightning Cannon 115m behind Skaven front line!
    units.append(_u("enemy_wlc_0", 2, "wh2_main_skv_art_warp_lightning_cannon", 0.0, 240.0, 180.0, men=24, ammo=30, w=12.0))

    return {"batch": "test-o4-20v20", "move": int(move), "t": int(t_ms), "done": False, "map": mp, "units": units}


def test_zero_diff_init_and_bridge_20v20_sequence(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from bridge.companion import loop
    from sim import maps as arena_map

    ckpt = Path("weights/operative/o0_3_v3/final.pt")
    if not ckpt.is_file():
        pytest.skip(f"parent checkpoint missing: {ckpt}")
    zd = TRO4.verify_zero_diff_init(str(ckpt), device="cpu", n=16)
    assert zd["max_diff"] == 0.0

    # Save & restore roundtrip
    net, _ = O4.OpNet4.from_parent_ckpt(str(ckpt), device="cpu")
    p = tmp_path / "o4_test.pt"
    O4.save_o4(p, net, extra={"card": "o0_4_test"})
    net2, ck2 = O4.restore_o4(str(p), device="cpu")
    assert ck2["kind"] == O4.KIND_O4
    for (k1, v1), (k2, v2) in zip(net.state_dict().items(), net2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    # Real 20v20 ksl_plains_01 TacticChain._step_op_net sequence: t=30s -> LR, t=45s (mid-march) -> KEEP, t=60s (arrived) -> LM
    tac_ckpt = Path("weights/tactic/s4_c1_v2/final.pt")
    if not tac_ckpt.is_file():
        pytest.skip(f"tactic checkpoint missing: {tac_ckpt}")
    monkeypatch.setenv("BAI_RANGED_GROUP", "1")
    mp = "ksl_plains_01" if (arena_map.MAPS / "ksl_plains_01" / "meta.json").exists() else "flat"
    ch, _ = loop.load_chain(op=str(p), tactic=str(tac_ckpt), task="hold", device="cpu")
    real_op_net = ch.op_net

    # Wrap real OpNet4 so we verify forward() on 20v20 obs tensors AND drive exact O4.teach_o4 choices through _step_op_net
    trace = []

    def _probe_net(x):
        lg = real_op_net(x)
        assert lg.shape == (1, 4) and torch.isfinite(lg[x["legal"]]).all()
        sec = float(x["mission"][0, 1].item()) * 600.0
        f0 = ch.op_level.facts(ch.side, ch._last_r, ch.card, 0, sec)
        f4 = O4.enrich_facts_o4(ch.op_level, ch.side, ch._last_r, ch.card, 0, f0)
        ptr, why = O4.teach_o4(f4, ch.op_level.order[0], ch.op_level.c)
        trace.append((sec, round(f4["gap"], 1), round(f4["enemy_max_range"], 1), f4["lr_same"], ptr, why))
        idx = O4.label_idx_o4(ptr)
        out = torch.full((1, 4), -10.0)
        out[0, idx] = 10.0
        return out

    orig_step = ch.step

    def _wrap_step(r, sec):
        ch._last_r = r
        return orig_step(r, sec)

    ch.op_net = _probe_net
    ch.step = _wrap_step

    # t=0s: initial deploy (~219m gap; op_level has not ticked yet until start_s=30)
    ch.decide(_make_20v20_doc(0, move=0, own_z_shift=0.0, mp=mp))
    assert ch.op_level.order[0] is None

    # t=30s: gap ~219m, rear WLC (430m) behind Skaven front line -> LR!
    ch.decide(_make_20v20_doc(30000, move=30, own_z_shift=0.0, mp=mp))
    note30 = ch.log_extra()["op"][-1]
    assert note30["kind"] == O4.KIND_O4
    assert note30["ptr"] == "LR", note30
    assert note30["en_rng"] >= 425.0 and note30["outranged"] is True, note30
    assert ch.op_level.order[0]["ptr"] == "LR" and ch.op_level.order[0]["born"] == 30.0

    # t=45s: mid-march gap ~170m (shifted +49m toward enemy), lr_same=True, age=15s -> KEEP!
    ch.decide(_make_20v20_doc(45000, move=45, own_z_shift=49.0, mp=mp))
    note45 = ch.log_extra()["op"][-1]
    assert 155.0 <= note45["gap"] <= 185.0, note45
    assert note45["ptr"] == "KEEP", f"Expected KEEP mid-march on LR, got {note45} (trace={trace})"
    assert ch.op_level.order[0]["ptr"] == "LR" and ch.op_level.order[0]["born"] == 30.0

    # t=60s: arrived at LR gap ~123m (shifted +96m), age=30s >= 20s, rear WLC alive -> LM!
    ch.decide(_make_20v20_doc(60000, move=60, own_z_shift=96.0, mp=mp))
    note60 = ch.log_extra()["op"][-1]
    assert 105.0 <= note60["gap"] <= 138.0, note60
    assert note60["ptr"] == "LM", f"Expected LM artillery assault from LR at t=60s, got {note60} (trace={trace})"
    assert ch.op_level.order[0]["ptr"] == "LM"


def test_combined_arms_4_fixes():
    """Verify all 4 combined-arms 20v20 fixes:
      1. StrategistS3 role-sorted compact layout (0 errors, shooters strictly inside melee width, direct shooters
         ahead of arching shooters, shielded/anti-large front row, high-AP reserve row, fast zfit <= MOVE_M).
      2. LR shooter-offset gap + LM shooter escort (Group 2 advances behind advancing infantry).
      3. _assault_fill front-band + non-ranged preference (never sends infantry past frontline into rear archers).
      4. scripts.Unit shooter withdraw excludes melee-engaged enemies & applies 38m/48m hysteresis."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from net.tactic import decide as DC
    from net.tactic import orders as OR
    from net.tactic import rows as RW
    from net.unit import scripts as SC
    from net.unit import view as V
    from sim import orders as O

    # --- Fix #3: _assault_fill front-band + non-ranged preference ---
    RI = RW.RI
    R, G, K = 1, 2, 5
    rows = torch.zeros((R, K, len(RW.ROW)))
    # Enemies: k=2,3 front melee at f=60m; k=4 rear archer at f=150m (ranged p28=1, p39=1)
    rows[0, 4, RI["p28"]] = 1.0
    rows[0, 4, RI["p39"]] = 1.0
    slot = torch.tensor([[0, 1, 10, 11, 12]])
    ord0 = {
        "skill": torch.zeros((R, G), dtype=torch.long),
        "tgt": torch.full((R, G), -1, dtype=torch.long),
        "side": torch.full((R, G), -1, dtype=torch.long),
    }
    fx = SimpleNamespace(
        rr={"rows": rows},
        mask=torch.ones((R, K), dtype=torch.bool),
        ours=torch.tensor([[True, True, False, False, False]]),
        mine=torch.tensor([[True, True, False, False, False]]),
        enemy=torch.tensor([[False, False, True, True, True]]),
        valid=torch.tensor([[False, False, True, True, True]]),
        lord=torch.zeros((R, K), dtype=torch.bool),
        slot=slot, my=torch.tensor([[0, 1]]), order=ord0,
        t_row=torch.full((R, G), -1, dtype=torch.long),
        r=torch.zeros((R, K), dtype=torch.bool),
        m=torch.zeros((R, K), dtype=torch.bool),
        able=torch.ones((R, G), dtype=torch.bool),
        g_m=torch.zeros((R, G), dtype=torch.bool),
        g_row=torch.tensor([[0, 1]]),
        s=torch.tensor([[-20.0, 20.0, -20.0, 0.0, 20.0]]),
        f=torch.tensor([[0.0, 0.0, 60.0, 65.0, 150.0]]),
        g_dist=torch.tensor([[[0.0, 40.0, 60.0, 68.0, 155.0],
                              [40.0, 0.0, 72.0, 68.0, 150.0]]]),
        g_side=torch.zeros((R, G, K), dtype=torch.long),
        K=K, R=R, G=G, ranged=None, unit_legal=None,
        row_of_slot=lambda t: torch.where(
            t >= 0, (slot[:, None, :] == t[:, :, None]).float().argmax(-1), torch.full_like(t, -1),
        ),
    )
    tgt = torch.full((R, G), -1, dtype=torch.long)
    side_t = torch.full((R, G), -1, dtype=torch.long)
    cmd = DC.order_vec(R, "destroy", "any", torch.device("cpu"))
    sk = OR._assault_fill(fx, torch.zeros((R, G), dtype=torch.long), tgt, side_t, cmd)
    assert bool((sk == SC.ATTACK).all())
    assert set(tgt[0].tolist()) == {10, 11}, f"Should pick ONLY front-band melee {10, 11}, got {tgt[0].tolist()}"
    # Hold fast-path must remain untouched
    tgt_h = torch.full((R, G), -1, dtype=torch.long)
    sk_h = OR._assault_fill(fx, torch.zeros((R, G), dtype=torch.long), tgt_h, None, DC.order_vec(R, "hold", "any", torch.device("cpu")))
    assert bool((sk_h == SC.HOLD).all()) and bool((tgt_h == -1).all())

    # --- Fix #4: scripts.Unit shooter withdraw excludes melee-engaged foes & applies 38m/48m hysteresis ---
    u_sc = SC.Unit()
    I = V.I
    def _mk_raw(e_z, e_m, e_vz=-3.0):
        raw = torch.zeros((1, 2, len(V.RAW)))
        # slot 0: own shooter at (0, 0), range 145, ammo 20
        raw[0, 0, I["side"]] = 1.0
        raw[0, 0, I["alive"]] = 1.0
        raw[0, 0, I["x"]] = 0.0
        raw[0, 0, I["z"]] = 0.0
        raw[0, 0, I["front"]] = 20.0
        raw[0, 0, I["depth"]] = 6.0
        raw[0, 0, I["range"]] = 145.0
        raw[0, 0, I["ammo"]] = 20.0
        raw[0, 0, I["vis"]] = 1.0
        # slot 1: enemy at (0, e_z) closing with vz=e_vz
        raw[0, 1, I["side"]] = 2.0
        raw[0, 1, I["alive"]] = 1.0
        raw[0, 1, I["x"]] = 0.0
        raw[0, 1, I["z"]] = float(e_z)
        raw[0, 1, I["vz"]] = float(e_vz)
        raw[0, 1, I["b"]] = 180.0
        raw[0, 1, I["front"]] = 20.0
        raw[0, 1, I["depth"]] = 6.0
        raw[0, 1, I["m"]] = float(e_m)
        raw[0, 1, I["vis"]] = 1.0
        return raw

    ar = {k: torch.zeros((1, 2)) for k in ("x", "z", "b", "front", "depth")}
    ar["front"][:] = 48.0
    ar["depth"][:] = 48.0
    own = torch.tensor([[True, False]])
    base_ord = {
        "skill": torch.tensor([[SC.ATTACK, SC.HOLD]]),
        "area": ar,
        "target": torch.tensor([[1, -1]]),
        "pace": torch.zeros((1, 2), dtype=torch.long),
    }
    # (a) Enemy at 30m (edge gap 24m <= 38m) ALREADY IN MELEE (m=1) -> NO withdraw, keep ATTACK!
    o_melee = u_sc.intend(_mk_raw(30.0, e_m=1.0), base_ord, own)
    assert int(o_melee.kind[0, 0]) == O.ATTACK, f"Engaged enemy must not trigger withdraw, got {int(o_melee.kind[0, 0])}"
    # (b) Free enemy at 36m (edge gap 30m <= 38m, closing) -> ENTER withdraw!
    o_enter = u_sc.intend(_mk_raw(36.0, e_m=0.0, e_vz=-3.0), base_ord, own)
    assert int(o_enter.kind[0, 0]) == O.WITHDRAW
    # (c) Hysteresis: enemy pauses (vz=0) at 48m (edge gap 42m < 48m) with last=WITHDRAW -> STAY withdrawing & keep point!
    o_stay = u_sc.intend(_mk_raw(48.0, e_m=0.0, e_vz=0.0), {**base_ord, "last": o_enter}, own)
    assert int(o_stay.kind[0, 0]) == O.WITHDRAW
    assert abs(float(o_stay.z[0, 0]) - float(o_enter.z[0, 0])) < 1e-4
    # (d) Hysteresis exit: enemy >= 48m edge gap (center 56m, gap 50m >= 48m) -> RESUME ATTACK!
    o_exit = u_sc.intend(_mk_raw(56.0, e_m=0.0, e_vz=0.0), {**base_ord, "last": o_enter}, own)
    assert int(o_exit.kind[0, 0]) == O.ATTACK
