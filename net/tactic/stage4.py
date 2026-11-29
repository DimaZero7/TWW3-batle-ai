"""Stage 4 Wave 1: 5 Zero-Conflict Subtype-Targeted Drills across ALL 3 Tactic Groups on TacticNet2
(with 10-col zero-init subtype bypass in heads.EncoderV2 and cdl brace companion in orders.fill_default).

Unified stateless priority hierarchies per group (all signals read strictly from v.rr['rows'] / v.fx):
  grp 0 (Infantry — TEACH_S4_INF / pick_walk_inf_s4):
    Strictly inside T0-1's cand_t01.any() (100% identical attack-vs-KEEP to T0-1, zero false attacks on T0-1 twins):
    1. TI-1 Anti-Large Match: when pinned open enemies (within +60 m of nearest) contrast large (size != small) vs
       small, bvl >= 6 (p12 >= 0.12) strikes pinned large; bvl == 0 strikes pinned small.
    2. TI-2 AP-to-Armor Match: after TI-1, when pinned open enemies (within +50 m of nearest) contrast
       armour >= 70 (p16 >= 0.35) vs armour <= 30 (p16 <= 0.15), high-AP (ap/(dmg+ap) >= 0.60) strikes high-armor;
       low-AP (<= 0.35) strikes low-armor.
    3. T0-1 nearest pinned fallback.

  grp 1 (Lord — LT4 / choice_s4):
    Strictly inside TL-1's binding geometry (with lord_group.enemy_lord=True):
    (a) Bound vulnerable enemy lord (p36=1, hp < 0.50, own lord hp >= 0.65) -> strike lord.
    (b) Bound wavering/shaken non-lord (w > 0.5 or ms >= 4) -> strike wavering.
    (c) Else TL-1 nearest bound non-lord.
    (d) Quiet twin (healthy enemy lord hp >= 0.50, own hp < 0.65, or unbound) -> TL-1 / KEEP.

  grp 2 (Shooters — SR4 / pick_walk_s4):
    1.  TS-1  Focus (cnt > 0)
    2.  TS-2  Wavering (w > 0.5, ~r, ~s)
    3.  TS-4  Approaching Fast Threat (p45|p40|p41, ~m, dist <= 140 m, closing >= 2.0 m/s, cosv >= cos(45 deg))
    3b. TS-7  Sniper Lord-Hunt Out-of-Melee ONLY (p39=1 & p29 >= 0.50: Long Rifles / Jezzails -> unengaged ~m enemy lord p36=1;
              enemy lord IN MELEE m == 1 -> strictly KEEP!)
    4.  TS-3a Counter-Battery Artillery (p47=1, ammo > 0, ~m)
    5.  TS-3b Counter-Battery Missile Infantry (p39=1, ammo > 0, ~m)
    6.  TS-5  Shooter AP/Monster Match: among active-combat open targets (m == 1 or closing >= 1.0 m/s) contrasting
              (armour >= 70 or large) vs (armour <= 30 & small), when nearest active target is the wrong subtype,
              high-AP shooters (m_ap_share >= 0.65) pick high-armor/large; low-AP (<= 0.30) pick low-armor small.
              (Active-combat + wrong-nearest gating guarantees 0.0% conflict on ALL TS-1/2 and Stage 3A quiet twins!)
    7.  KEEP.
"""
import math

try:
    import torch
except ImportError:
    torch = None

from net.cards import passport as PP

STEP_S = 5.0
TIE_M = 1.0

# Subtype thresholds
TI1_DELTA_M = 60.0
TI1_BVL_MIN = 0.12              # p12 = bonus_v_large / 50 >= 6/50 = 0.12
TI2_DELTA_M = 50.0
TI2_HI_ARM = 0.35               # p16 = armour / 200 >= 70/200 = 0.35
TI2_LO_ARM = 0.15               # p16 = armour / 200 <= 30/200 = 0.15
TI2_HI_AP = 0.60                # ap / (dmg + ap) >= 0.60
TI2_LO_AP = 0.35                # ap / (dmg + ap) <= 0.35

TL2_OWN_HP_MIN = 0.65
TL2_ELORD_HP_MAX = 0.50
TL2_MS_SHAKEN = 4.0 / 7.0 - 1e-4  # ms >= 4 (shaken / wavering) on /7 scale

TS7_SNIPER_RANGE_MIN = 0.50     # p29 = range_m / 500 >= 250/500 = 0.50 (Long Rifles 0.52, Jezzails 0.55)
TS5_HI_AP = 0.65
TS5_LO_AP = 0.30
TS5_ACTIVE_CLOSE_MS = 1.0

FAST_DIST_M = 140.0
FAST_CLOSE_MS = 2.0
FAST_COS_MIN = math.cos(math.radians(45.0))
AMMO_EPS = 1e-6
LOG1P_500 = math.log1p(500.0)

# Cause kind codes
CK_NONE = 0
# grp 0
CK_INF_PIN = 1
CK_INF_TI1 = 11
CK_INF_TI2 = 12
# grp 1
CK_LORD_BOUND = 20
CK_LORD_ELORD = 21
CK_LORD_WAVER = 22
# grp 2
CK_FOCUS = 1
CK_WAVER = 2
CK_FAST = 3
CK_CB_ART = 4
CK_CB_RNG = 5
CK_SNIPER_LORD = 6
CK_SH_AP = 7


# ------------------------------------------------------------------ torch-free passport & rule verifier

def passport_stats(key):
    """Torch-free exact passport stats for unit key (mirrors tensor decode in stage4)."""
    p = PP.load()[key]
    m = p["melee"]
    ms = p.get("missile") or {}
    m_tot = float(m["damage"]) + float(m["ap_damage"])
    r_tot = float(ms.get("damage") or 0) + float(ms.get("ap_damage") or 0)
    attrs = set(p.get("attributes") or ())
    return {
        "caste": p["caste"],
        "size": p["size"],
        "is_large": p["size"] != "small",
        "is_small": p["size"] == "small",
        "armour": int(p["armour"]),
        "bvl": int(m["bonus_v_large"]),
        "melee_ap_share": float(m["ap_damage"]) / m_tot if m_tot > 0 else 0.0,
        "range_m": float(ms.get("range_m") or 0),
        "m_ap_share": float(ms.get("ap_damage") or 0) / r_tot if r_tot > 0 else 0.0,
        "cdl": "charge_defense_vs_large" in attrs,
        "is_sniper": p["caste"] == "missile_infantry" and float(ms.get("range_m") or 0) >= 250.0,
    }


def verify_rules_numpy():
    """Torch-free unit verification of all 5 Stage 4 subtype rules + cdl brace + quiet twins on real units.json."""
    # 1. TI-1: bvl vs large/small
    halb = passport_stats("wh_main_emp_inf_halberdiers")
    swd = passport_stats("wh_main_emp_inf_swordsmen")
    ogre = passport_stats("wh2_main_skv_mon_rat_ogres")
    kn = passport_stats("wh_main_emp_cav_empire_knights")
    clan = passport_stats("wh2_main_skv_inf_clanrats_0")
    assert halb["bvl"] >= 6 and swd["bvl"] == 0
    assert ogre["is_large"] and kn["is_large"] and clan["is_small"]
    assert halb["cdl"] and not swd["cdl"]

    # 2. TI-2: AP-to-armor
    gs = passport_stats("wh_main_emp_inf_greatswords")
    sv_h = passport_stats("wh2_main_skv_inf_stormvermin_0")
    cen = passport_stats("wh2_main_skv_inf_plague_monk_censer_bearer")
    assert gs["melee_ap_share"] >= TI2_HI_AP and sv_h["melee_ap_share"] >= TI2_HI_AP and cen["melee_ap_share"] >= TI2_HI_AP
    assert swd["melee_ap_share"] <= TI2_LO_AP and clan["melee_ap_share"] <= TI2_LO_AP
    assert gs["armour"] >= 70 and sv_h["armour"] >= 70 and swd["armour"] <= 30 and clan["armour"] <= 30

    # 3. TS-5: Shooter AP/Monster match
    hg = passport_stats("wh_main_emp_inf_handgunners")
    ir = passport_stats("wh3_dlc25_emp_inf_nuln_ironsides")
    rg = passport_stats("wh2_dlc12_skv_inf_ratling_gun_0")
    lr = passport_stats("wh3_dlc25_emp_inf_hochland_long_rifles")
    jz = passport_stats("wh2_dlc12_skv_inf_warplock_jezzails_0")
    ar = passport_stats("wh2_dlc13_emp_inf_archers_0")
    xb = passport_stats("wh_main_emp_inf_crossbowmen")
    sl = passport_stats("wh2_main_skv_inf_skavenslave_slingers_0")
    hu = passport_stats("wh2_dlc13_emp_inf_huntsmen_0")
    for u in (hg, ir, rg, lr, jz):
        assert u["m_ap_share"] >= TS5_HI_AP, u
    for u in (ar, xb, sl, hu):
        assert u["m_ap_share"] <= TS5_LO_AP, u

    # 4. TS-7: Snipers strictly Long Rifles + Jezzails
    assert lr["is_sniper"] and jz["is_sniper"]
    for u in (hg, ir, rg, ar, xb, sl, hu):
        assert not u["is_sniper"], u

    # 5. Pure-Python decision checks for all 5 drills + critical quiet twins
    def _ti1_pick(my_bvl, cands):
        # cands: [(id, dist, is_large, is_small)]
        dmin = min(d for _, d, _, _ in cands)
        sub = [c for c in cands if c[1] <= dmin + TI1_DELTA_M]
        if any(c[2] for c in sub) and any(c[3] for c in sub):
            want = [c for c in sub if (c[2] if my_bvl >= 6 else c[3])]
            return min(want, key=lambda c: c[1])[0]
        return min(cands, key=lambda c: c[1])[0]

    assert _ti1_pick(16, [("clan", 30.0, False, True), ("ogre", 55.0, True, False)]) == "ogre"
    assert _ti1_pick(0, [("ogre", 30.0, True, False), ("clan", 55.0, False, True)]) == "clan"

    def _ti2_pick(my_ap_sh, cands):
        # cands: [(id, dist, armour)]
        dmin = min(d for _, d, _ in cands)
        sub = [c for c in cands if c[1] <= dmin + TI2_DELTA_M]
        if any(c[2] >= 70 for c in sub) and any(c[2] <= 30 for c in sub):
            if my_ap_sh >= TI2_HI_AP:
                return min([c for c in sub if c[2] >= 70], key=lambda c: c[1])[0]
            if my_ap_sh <= TI2_LO_AP:
                return min([c for c in sub if c[2] <= 30], key=lambda c: c[1])[0]
        return min(cands, key=lambda c: c[1])[0]

    assert _ti2_pick(0.71, [("clan", 25.0, 25), ("sv", 45.0, 90)]) == "sv"
    assert _ti2_pick(0.23, [("sv", 25.0, 90), ("clan", 45.0, 25)]) == "clan"

    def _tl2_pick(own_hp, bound_cands):
        # bound_cands: [(id, dist, is_lord, hp, wav, ms)]
        el = [c for c in bound_cands if c[2] and c[3] < TL2_ELORD_HP_MAX and own_hp >= TL2_OWN_HP_MIN]
        if el:
            return min(el, key=lambda c: c[1])[0]
        nl = [c for c in bound_cands if not c[2]]
        wv = [c for c in nl if c[4] or c[5] >= 4]
        if wv:
            return min(wv, key=lambda c: c[1])[0]
        if nl:
            return min(nl, key=lambda c: c[1])[0]
        return None

    assert _tl2_pick(0.90, [("inf", 20.0, False, 0.8, False, 3), ("elord", 35.0, True, 0.40, False, 3)]) == "elord"
    assert _tl2_pick(0.90, [("elord", 20.0, True, 0.80, False, 3)]) is None  # healthy enemy lord twin -> KEEP
    assert _tl2_pick(0.50, [("elord", 20.0, True, 0.35, False, 3)]) is None  # low own hp twin -> KEEP
    assert _tl2_pick(0.90, [("inf1", 20.0, False, 0.8, False, 3), ("inf2", 45.0, False, 0.5, True, 5)]) == "inf2"

    def _ts7_ts5_pick(is_sniper, m_ap_sh, cands):
        # cands: [(id, dist, is_lord, in_melee, closing, armour, is_large)]
        if is_sniper:
            el = [c for c in cands if c[2] and not c[3]]
            if el:
                return min(el, key=lambda c: c[1])[0]
        act = [c for c in cands if c[3] or c[4] >= TS5_ACTIVE_CLOSE_MS]
        hi = [c for c in act if c[5] >= 70 or c[6]]
        lo = [c for c in act if c[5] <= 30 and not c[6]]
        if hi and lo:
            near = min(act, key=lambda c: c[1])
            near_is_hi = near[5] >= 70 or near[6]
            near_is_lo = near[5] <= 30 and not near[6]
            if m_ap_sh >= TS5_HI_AP and not near_is_hi:
                return min(hi, key=lambda c: c[1])[0]
            if m_ap_sh <= TS5_LO_AP and not near_is_lo:
                return min(lo, key=lambda c: c[1])[0]
        return None

    # TS-7 cause & critical melee twin
    assert _ts7_ts5_pick(True, 0.81, [("inf", 90.0, False, False, 0.0, 25, False), ("lord", 180.0, True, False, 0.0, 90, False)]) == "lord"
    assert _ts7_ts5_pick(True, 0.81, [("lord", 180.0, True, True, 0.0, 90, False)]) is None  # lord in melee -> KEEP!
    # TS-5 cause & quiet twins (same class, nearest matches, halted parent twin)
    assert _ts7_ts5_pick(False, 0.77, [("clan", 80.0, False, False, 2.5, 25, False), ("ogre", 110.0, False, False, 3.0, 30, True)]) == "ogre"
    assert _ts7_ts5_pick(False, 0.11, [("ogre", 80.0, False, False, 3.0, 30, True), ("clan", 110.0, False, False, 2.5, 25, False)]) == "clan"
    assert _ts7_ts5_pick(False, 0.77, [("ogre", 80.0, False, False, 3.0, 30, True), ("clan", 110.0, False, False, 2.5, 25, False)]) is None
    assert _ts7_ts5_pick(False, 0.77, [("clan", 80.0, False, False, 0.0, 25, False), ("sv", 110.0, False, False, 0.0, 90, False)]) is None
    return {"passed": True, "drills_verified": ["TI-1", "TI-2", "TL-2", "TS-5", "TS-7", "CDL_BRACE"]}


# ------------------------------------------------------------------ PyTorch live teachers & records

if torch is not None:
    from net.tactic import orders as OR
    from net.tactic import pin as PN
    from net.tactic import rows as RW
    from net.unit import scripts as SC

    def _melee_ap_share(x):
        RI = RW.RI
        dmg = torch.expm1(x[..., RI["p10"]] * LOG1P_500).clamp(min=0.0)
        ap = torch.expm1(x[..., RI["p11"]] * LOG1P_500).clamp(min=0.0)
        return ap / (dmg + ap).clamp(min=1e-6)

    def _missile_ap_share(x):
        RI = RW.RI
        dmg = torch.expm1(x[..., RI["p31"]] * LOG1P_500).clamp(min=0.0)
        ap = torch.expm1(x[..., RI["p32"]] * LOG1P_500).clamp(min=0.0)
        return ap / (dmg + ap).clamp(min=1e-6)

    def _is_large_row(x):
        RI = RW.RI
        return (x[..., RI["p50"]] > 0.5) | (x[..., RI["p51"]] > 0.5) | (x[..., RI["p52"]] > 0.5)

    def _is_small_row(x):
        return x[..., RW.RI["p49"]] > 0.5

    def _pick_min(mask, score, inf):
        has = mask.any(1)
        sc = torch.where(mask, score, inf)
        k = sc.argmin(1)
        sc2 = sc.clone()
        sc2.scatter_(1, k[:, None], float("inf"))
        best_v = sc.gather(1, k[:, None])[:, 0]
        tie = has & ((sc2.amin(1) - best_v) < TIE_M)
        return has, k, tie

    # -------------------------------------------------------------- grp 0: T0-1 + TI-1 + TI-2

    def pick_walk_inf_s4(v, base=None):
        """Unified stateless grp 0 infantry teacher: T0-1 + TI-1 (Anti-Large) + TI-2 (AP-to-Armor)."""
        from net.tactic import exam_pin as EP
        if base is None:
            base = EP.build_under("TEACH")
        fx = v.fx
        fr = v.frames()
        R, G, K = fx.R, fx.G, fx.K
        dev = fx.s.device
        reach = float(OR.c_orders()["reach_m"])
        pin = base._pinned(v)
        free = base._free(fx)
        w = OR.Walk(fx)
        skill, tgt, side = v.order["skill"].clone(), v.order["tgt"].clone(), v.order["side"].clone()
        melee = v.melee if base.melee_row else torch.zeros_like(v.melee)
        shut_u, shut_e = base._shut(v)
        elig = fx.able & ~melee & (free | v.must) & ~shut_u
        elig_a = elig & ~PN.come_own(fx, base.come_free, base.come_reach) if base.co else elig
        thr = PN.through_own(fx) if base.no_through else None

        x = v.rr["rows"]
        RI = RW.RI
        is_large = _is_large_row(x)                                        # [R, K]
        is_small = _is_small_row(x)                                        # [R, K]
        is_hi_arm = x[..., RI["p16"]] >= (TI2_HI_ARM - 1e-6)               # [R, K]
        is_lo_arm = x[..., RI["p16"]] <= (TI2_LO_ARM + 1e-6)               # [R, K]
        my_bvl = x[..., RI["p12"]].gather(1, fx.g_row)                     # [R, G]
        my_ap = _melee_ap_share(x).gather(1, fx.g_row)                     # [R, G]

        cause = torch.zeros_like(skill)
        k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
        slot_eps = fx.slot.double() * 1e-6

        for g in range(G):
            a = fx.able[:, g] & ~melee[:, g]
            if not bool(a.any()):
                continue
            go = a & ~shut_u[:, g] & (v.must[:, g] | free[:, g])
            op = w.open(g) & ~shut_e
            sd = base._side(fx)
            same = sd == sd[:, g:g + 1, :]
            d = fx.g_dist + torch.arange(G, device=dev)[None, :, None] * 1e-4
            ea = elig & elig_a
            eak = ea[:, :, None] if thr is None else ea[:, :, None] & ~thr
            best = torch.where(same & eak, d, torch.full_like(d, OR.INF)).amin(1)

            pin_open_g = pin & op & (fx.g_dist[:, g] <= reach) & eak[:, g]
            cand_t01 = pin_open_g & (d[:, g] <= best)
            has_t01 = cand_t01.any(1)

            dist_g = fx.g_dist[:, g].double()
            k_t01, _ = PN._nearest(fx.g_dist[:, g], cand_t01)
            d_min = torch.where(pin_open_g, dist_g, inf).amin(1)

            # TI-1: Anti-Large Match (within +60 m of nearest pinned open enemy)
            in_ti1 = pin_open_g & (dist_g <= (d_min[:, None] + TI1_DELTA_M))
            ti1_contrast = has_t01 & (in_ti1 & is_large).any(1) & (in_ti1 & is_small).any(1)
            g_bvl = my_bvl[:, g] >= (TI1_BVL_MIN - 1e-6)
            g_no_bvl = my_bvl[:, g] < 1e-6
            ti1_mask = torch.where(
                g_bvl[:, None], in_ti1 & is_large,
                torch.where(g_no_bvl[:, None], in_ti1 & is_small, torch.zeros_like(in_ti1)),
            )
            has_ti1_m, k_ti1, _ = _pick_min(ti1_mask & ti1_contrast[:, None], dist_g + slot_eps, inf)

            # TI-2: AP-to-Armor Match (after TI-1, within +50 m of nearest pinned open enemy)
            in_ti2 = pin_open_g & (dist_g <= (d_min[:, None] + TI2_DELTA_M))
            ti2_contrast = has_t01 & ~has_ti1_m & (in_ti2 & is_hi_arm).any(1) & (in_ti2 & is_lo_arm).any(1)
            g_hi_ap = my_ap[:, g] >= TI2_HI_AP
            g_lo_ap = my_ap[:, g] <= TI2_LO_AP
            ti2_mask = torch.where(
                g_hi_ap[:, None], in_ti2 & is_hi_arm,
                torch.where(g_lo_ap[:, None], in_ti2 & is_lo_arm, torch.zeros_like(in_ti2)),
            )
            has_ti2_m, k_ti2, _ = _pick_min(ti2_mask & ti2_contrast[:, None], dist_g + slot_eps, inf)

            k = torch.where(has_ti1_m, k_ti1, torch.where(has_ti2_m, k_ti2, k_t01))
            ck = torch.where(
                has_ti1_m, torch.full_like(k, CK_INF_TI1),
                torch.where(has_ti2_m, torch.full_like(k, CK_INF_TI2), torch.full_like(k, CK_INF_PIN)),
            )
            att = go & has_t01
            w.give(g, k, att)
            elig[:, g] = elig[:, g] & ~att
            skill[:, g] = torch.where(att, torch.full_like(skill[:, g], SC.ATTACK), skill[:, g])
            tgt[:, g] = torch.where(att, fx.slot.gather(1, k[:, None])[:, 0], tgt[:, g])
            side[:, g] = torch.where(att, w.side[:, g], side[:, g])
            cause[:, g] = torch.where(att, ck, cause[:, g])
            k_out[:, g] = torch.where(att, k, k_out[:, g])
            hold = go & v.must[:, g] & ~has_t01
            skill[:, g] = torch.where(hold, torch.full_like(skill[:, g], SC.HOLD), skill[:, g])
            tgt[:, g] = torch.where(hold, torch.full_like(tgt[:, g], -1), tgt[:, g])

        skill = OR.fill_default(fx, skill, tgt, base.idle, base.back)
        out = PN._out(v, fr, skill, tgt, side)
        return out, k_out, cause

    class TEACH_S4_INF:
        """Stateless Stage 4 grp 0 infantry teacher (T0-1 + TI-1 + TI-2 + cdl brace)."""
        name = "TEACH_S4_INF"
        needs_input = False

        def __init__(self):
            from net.tactic import exam_pin as EP
            self.base = EP.build_under("TEACH")
            self.allow = getattr(self.base, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))
            self.last_tags = None

        def __call__(self, v):
            out, k_out, cause = pick_walk_inf_s4(v, base=self.base)
            self.last_tags = {"cause": cause, "u": torch.full_like(out["target"], -1),
                              "cell": PN.cell(v.fx, out["target"]), "k": k_out}
            return out

    # -------------------------------------------------------------- grp 1: TL-1 + TL-2

    def bound_s4(v):
        """Returns (bd_nonlord [R, K], bd_elord_vuln [R, K], bd_wav [R, K]) strictly inside TL-1's binding geometry."""
        from net.tactic import lordgrp as LG
        from net.tactic import shootgrp as SG
        fx = v.fx
        touch = float(OR.c_orders()["teach"]["touch_m"])
        reach = float(OR.c_orders()["reach_m"])
        sh = LG.shattered(v)
        wit = fx.ours & ~fx.mine & ~fx.r & ~sh & fx.m
        if v.card is not None:
            mi = SG.is_missile_infantry(v.card)
            mi_row = torch.where(fx.slot >= 0, mi.gather(1, fx.slot.clamp(min=0)), torch.zeros_like(fx.mask))
            wit = wit & ~mi_row
        tch = (wit[:, :, None] & (fx.gap <= touch)).any(1)
        slow = fx.speed < SC.APPROACH_MS
        dist = fx.g_dist[:, 0]
        opn = OR.Walk(fx).open(0)
        base_bd = fx.valid & ~sh & opn & fx.m & slow & tch & (fx.mt >= 2) & (dist <= reach)

        x = v.rr["rows"]
        RI = RW.RI
        row_hp = x[..., RI["hp"]]
        row_w = x[..., RI["w"]] > 0.5
        row_ms = x[..., RI["ms"]]
        own_hp = row_hp.gather(1, fx.g_row[:, 0:1])[:, 0]                    # [R]

        bd_nonlord = base_bd & ~fx.lord
        bd_elord_vuln = base_bd & fx.lord & (row_hp < TL2_ELORD_HP_MAX) & (own_hp >= TL2_OWN_HP_MIN)[:, None]
        bd_wav = bd_nonlord & (row_w | (row_ms >= TL2_MS_SHAKEN))
        return bd_nonlord, bd_elord_vuln, bd_wav

    def choice_s4(v):
        """([R] chosen row or -1, [R] cause_kind, [R] tie bool) for grp 1 lord (TL-2 + TL-1)."""
        fx = v.fx
        bd_nl, bd_el, bd_wv = bound_s4(v)
        dist = fx.g_dist[:, 0].double() + fx.slot.double() * 1e-9
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=dist.device)

        has_el, k_el, t_el = _pick_min(bd_el, dist, inf)
        has_wv, k_wv, t_wv = _pick_min(bd_wv & ~has_el[:, None], dist, inf)
        has_nl, k_nl, t_nl = _pick_min(bd_nl & ~has_el[:, None] & ~has_wv[:, None], dist, inf)

        none_k = torch.full_like(k_nl, -1)
        none_c = torch.zeros_like(k_nl)
        none_t = torch.zeros_like(t_nl)

        k = torch.where(has_nl, k_nl, none_k)
        ck = torch.where(has_nl, torch.full_like(k_nl, CK_LORD_BOUND), none_c)
        tie = torch.where(has_nl, t_nl, none_t)

        k = torch.where(has_wv, k_wv, k)
        ck = torch.where(has_wv, torch.full_like(k_nl, CK_LORD_WAVER), ck)
        tie = torch.where(has_wv, t_wv, tie)

        k = torch.where(has_el, k_el, k)
        ck = torch.where(has_el, torch.full_like(k_nl, CK_LORD_ELORD), ck)
        tie = torch.where(has_el, t_el, tie)
        return k, ck, tie

    class LT4:
        """Stateless Stage 4 grp 1 lord teacher (TL-2 vulnerable enemy lord -> wavering bound -> TL-1 nearest bound)."""
        name = "LT4"
        needs_input = False

        def __init__(self):
            d = OR.default_skill()
            self.idle = None if d == SC.HOLD else d
            self.back = bool(OR.c_orders().get("back_default", False))
            self.allow = (SC.HOLD, SC.ATTACK) + (() if self.idle is None else (self.idle,))
            self.last_tags = None

        def pick(self, v):
            from net.tactic import lordgrp as LG
            k, ck, _ = choice_s4(v)
            fr = LG.free(v)
            return torch.where(fr, k, torch.full_like(k, -1)), torch.where(fr, ck, torch.zeros_like(ck))

        def __call__(self, v):
            fx = v.fx
            fr = v.frames()
            k, ck = self.pick(v)
            att = (k >= 0)[:, None] & (torch.arange(fx.G, device=k.device)[None] == 0)
            kk = torch.where(att, k[:, None].expand_as(att), torch.full_like(att, -1, dtype=torch.long))
            skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
            tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
            side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
            skill = OR.fill_default(fx, skill, tgt, self.idle, self.back)
            self.last_tags = {"cause": torch.where(att, ck[:, None].expand_as(att), 0),
                              "u": torch.full_like(tgt, -1), "cell": torch.full_like(tgt, -1)}
            return PN._out(v, fr, skill, tgt, side)

    # -------------------------------------------------------------- grp 2: SR4 (TS-1/2/4/7/3a/3b/5)

    def pick_walk_s4(v):
        """Unified stateless Stage 4 grp 2 shooter teacher (TS-1 -> TS-2 -> TS-4 -> TS-7 -> TS-3a -> TS-3b -> TS-5 -> KEEP)."""
        from net.tactic import heads as HD
        fx = v.fx
        R, G, K = fx.R, fx.G, fx.K
        dev = fx.s.device
        head = HD.head_free(fx)

        x = v.rr["rows"]
        RI = RW.RI
        w_flag = x[..., RI["w"]] > 0.5
        s_flag = x[..., RI["s"]] > 0.5
        ammo_ok = x[..., RI["ammo"]] > AMMO_EPS

        wav = fx.valid & w_flag & ~fx.r & ~s_flag
        free_stand = fx.valid & ~fx.m & ~fx.r & ~s_flag
        is_fast = free_stand & (
            (x[..., RI["p45"]] > 0.5) | (x[..., RI["p40"]] > 0.5) | (x[..., RI["p41"]] > 0.5)
        )
        is_lord_unengaged = free_stand & (x[..., RI["p36"]] > 0.5)
        is_art = free_stand & (x[..., RI["p47"]] > 0.5) & ammo_ok
        is_rng = free_stand & (x[..., RI["p39"]] > 0.5) & ammo_ok

        is_hi_tgt = (x[..., RI["p16"]] >= (TI2_HI_ARM - 1e-6)) | _is_large_row(x)
        is_lo_tgt = (x[..., RI["p16"]] <= (TI2_LO_ARM + 1e-6)) & _is_small_row(x)

        my_p39 = x[..., RI["p39"]].gather(1, fx.g_row)
        my_p29 = x[..., RI["p29"]].gather(1, fx.g_row)
        my_is_sniper = (my_p39 > 0.5) & (my_p29 >= (TS7_SNIPER_RANGE_MIN - 1e-6))   # [R, G]
        my_m_ap = _missile_ap_share(x).gather(1, fx.g_row)                           # [R, G]

        w = OR.Walk(fx)
        k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
        ckind = torch.zeros((R, G), dtype=torch.long, device=dev)
        tie_out = torch.zeros((R, G), dtype=torch.bool, device=dev)
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
        slot_eps = fx.slot.double() * 1e-6

        for g in range(G):
            op = w.open(g)
            dist = fx.g_dist[:, g].double()
            cnt = w.count.double()

            # 1. TS-1 Focus
            foc = op & (cnt > 0.5)
            has_f, kf, f_tie = _pick_min(foc, -cnt * 1e6 + dist + slot_eps, inf)

            # 2. TS-2 Wavering
            wv = op & wav & ~has_f[:, None]
            has_w, kw, w_tie = _pick_min(wv, dist + slot_eps, inf)

            # Closing velocity toward shooter g
            gs = fx.s.gather(1, fx.g_row[:, g:g + 1])
            gf = fx.f.gather(1, fx.g_row[:, g:g + 1])
            ws = gs - fx.s
            wf = gf - fx.f
            d_gk = torch.sqrt(ws * ws + wf * wf).clamp(min=1e-6)
            closing = (fx.vs * ws + fx.vf * wf) / d_gk
            cosv = closing / fx.speed.clamp(min=1e-6)

            # 3. TS-4 Approaching Fast Threat
            fast_m = (
                op & is_fast & (d_gk <= FAST_DIST_M) & (closing >= FAST_CLOSE_MS) & (cosv >= FAST_COS_MIN)
                & ~has_f[:, None] & ~has_w[:, None]
            )
            has_fa, kfa, fa_tie = _pick_min(fast_m, dist + slot_eps, inf)

            # 3b. TS-7 Sniper Lord-Hunt Out-of-Melee ONLY (m == 0 enforced by is_lord_unengaged!)
            p3b_prev = has_f | has_w | has_fa
            sn_m = op & is_lord_unengaged & my_is_sniper[:, g:g + 1] & ~p3b_prev[:, None]
            has_sn, ksn, sn_tie = _pick_min(sn_m, dist + slot_eps, inf)

            # 4. TS-3a Counter-Battery Artillery
            p4_prev = p3b_prev | has_sn
            art_m = op & is_art & ~p4_prev[:, None]
            has_a, ka, a_tie = _pick_min(art_m, dist + slot_eps, inf)

            # 5. TS-3b Counter-Battery Missile Infantry
            p5_prev = p4_prev | has_a
            rng_m = op & is_rng & ~p5_prev[:, None]
            has_r, kr, r_tie = _pick_min(rng_m, dist + slot_eps, inf)

            # 6. TS-5 Shooter AP/Monster Match (active-combat & wrong-nearest gated -> 0.0% conflict on TS-1..4 twins!)
            p6_prev = p5_prev | has_r
            op_act = op & ~fx.lord & (fx.m | (closing >= TS5_ACTIVE_CLOSE_MS)) & ~p6_prev[:, None]
            has_hi_act = (op_act & is_hi_tgt).any(1)
            has_lo_act = (op_act & is_lo_tgt).any(1)
            contrast = has_hi_act & has_lo_act
            has_near, k_near, _ = _pick_min(op_act, dist + slot_eps, inf)
            near_is_hi = has_near & is_hi_tgt.gather(1, k_near[:, None])[:, 0]
            near_is_lo = has_near & is_lo_tgt.gather(1, k_near[:, None])[:, 0]
            want_hi = (my_m_ap[:, g] >= TS5_HI_AP) & contrast & ~near_is_hi
            want_lo = (my_m_ap[:, g] <= TS5_LO_AP) & contrast & ~near_is_lo
            ap_m = torch.where(
                want_hi[:, None], op_act & is_hi_tgt,
                torch.where(want_lo[:, None], op_act & is_lo_tgt, torch.zeros_like(op_act)),
            )
            has_ap, kap, ap_tie = _pick_min(ap_m, dist + slot_eps, inf)

            none_k = torch.full_like(kf, -1)
            none_c = torch.zeros_like(kf)
            none_t = torch.zeros_like(f_tie)

            kg = torch.where(has_ap, kap, none_k)
            ck = torch.where(has_ap, torch.full_like(kf, CK_SH_AP), none_c)
            tg = torch.where(has_ap, ap_tie, none_t)

            for cond, kk, code, tt in (
                (has_r, kr, CK_CB_RNG, r_tie),
                (has_a, ka, CK_CB_ART, a_tie),
                (has_sn, ksn, CK_SNIPER_LORD, sn_tie),
                (has_fa, kfa, CK_FAST, fa_tie),
                (has_w, kw, CK_WAVER, w_tie),
                (has_f, kf, CK_FOCUS, f_tie),
            ):
                kg = torch.where(cond, kk, kg)
                ck = torch.where(cond, torch.full_like(kf, code), ck)
                tg = torch.where(cond, tt, tg)

            active = head[:, g]
            kg = torch.where(active, kg, none_k)
            ck = torch.where(active, ck, none_c)
            tg = active & tg
            k_out[:, g] = kg
            ckind[:, g] = ck
            tie_out[:, g] = tg
            on = active & (kg >= 0)
            if bool(on.any()):
                w.give(g, kg.clamp(min=0), on)
        return k_out, ckind, tie_out, head

    class SR4:
        """Unified stateless Stage 4 grp 2 shooter teacher (TS-1/2/4/7/3a/3b/5 -> KEEP)."""
        name = "SR4"
        needs_input = False

        def __init__(self):
            self.allow = (SC.HOLD, SC.ATTACK)
            self.last_tags = None

        def __call__(self, v):
            fx = v.fx
            fr = v.frames()
            kk, ckind, tie, head = pick_walk_s4(v)
            att = kk >= 0
            skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
            tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
            side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
            skill = torch.where(fx.able & (tgt < 0) & (skill != SC.HOLD), torch.full_like(skill, SC.HOLD), skill)
            self.last_tags = {"cause": ckind, "tie": tie, "head": head, "k": kk}
            return PN._out(v, fr, skill, tgt, side)

    # -------------------------------------------------------------- ShardBuffer label adapters

    def labels_inf_s4(v, lab):
        from net.tactic import tags as TG
        return TG.tick(v, lab)

    def labels_lord_s4(v, lab):
        from net.tactic import lordgrp as LG
        from net.tactic import tags as TG
        fx = v.fx
        o = v.order
        R, G, K = fx.R, fx.G, fx.K
        head = LG.free(v)[:, None] & (torch.arange(G, device=fx.s.device)[None] == 0) & fx.able
        att = head & (lab["skill"] == SC.ATTACK) & (lab["target"] >= 0) & (
            (lab["target"] != o["tgt"]) | (o["skill"] != SC.ATTACK)
        )
        k = fx.row_of_slot(torch.where(att, lab["target"], torch.full_like(lab["target"], -1)))
        _, _, tie = choice_s4(v)
        z = torch.zeros_like(head)
        return {
            "head_free": head, "attack": att, "k": k, "trivial": z, "dropped": head & tie[:, None],
            "dc_label": z, "dc_thr": z, "dc_band": z, "kinds": {n: z for n in TG.KINDS},
            "tags": {"near2": z}, "dc_keys": torch.zeros((R, G, K), dtype=torch.bool, device=fx.s.device),
        }

    def labels_shoot_s4(v, lab):
        from net.tactic import tags as TG
        fx = v.fx
        kk, _, tie, head = pick_walk_s4(v)
        att = head & (kk >= 0)
        k = torch.where(att, kk, torch.full_like(kk, -1))
        z = torch.zeros_like(head)
        return {
            "head_free": head, "attack": att, "k": k, "trivial": z, "dropped": head & tie,
            "dc_label": z, "dc_thr": z, "dc_band": z, "kinds": {n: z for n in TG.KINDS},
            "tags": {"near2": z}, "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
        }

    def make_record_lord_s4(player, hook=None):
        from net.tactic import tags as TGS

        class L4Record(TGS.Record):
            def __init__(self):
                super().__init__(player, LT4(), hook=hook)

            def __call__(self, v):
                out = self.main(v)
                lab = out if self.main is self.lab else self.lab(v)
                T = labels_lord_s4(v, lab)
                if self.hook is not None:
                    v.driver_out = out
                    self.hook(v, lab, T)
                return out

            @property
            def last(self):
                return getattr(self.main, "last", None)

        return L4Record()

    def make_record_shoot_s4(player, hook=None):
        from net.tactic import tags as TGS

        class S4Record(TGS.Record):
            def __init__(self):
                super().__init__(player, SR4(), hook=hook)

            def __call__(self, v):
                out = self.main(v)
                lab = out if self.main is self.lab else self.lab(v)
                T = labels_shoot_s4(v, lab)
                if self.hook is not None:
                    v.driver_out = out
                    self.hook(v, lab, T)
                return out

            @property
            def last(self):
                return getattr(self.main, "last", None)

        return S4Record()
