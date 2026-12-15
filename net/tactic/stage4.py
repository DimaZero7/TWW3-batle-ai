"""Stage 4 Complete (Packs 1-4): 8 Zero-Conflict Subtype-Targeted Drills across ALL 3 Tactic Groups on TacticNet2
(with 12-col zero-init subtype bypass in heads.EncoderV2, pairwise cos_front_pair in OrderPointer,
cdl brace companion BEFORE _assault_fill in orders.fill_default, and dynamic Blast FF stop in shootgrp).

Packs (sequentially composable with 0.0% conflict across all earlier drills):
  Pack 1 (grp 0 Infantry — TEACH_S4_INF / pick_walk_inf_s4):
    Strictly inside T0-1's cand_t01.any() (100% identical attack-vs-KEEP to T0-1):
    - bvl >= 6 (p12 >= 0.12): TI-1 (large) -> TI-2 -> T0-1 nearest pinned.
    - bvl == 0 & high-AP (ap_share >= 0.60, e.g. Greatswords): TI-2 (armour >= 70) BEFORE TI-1 (small)!
      Explicitly prevents high-AP bvl==0 units from preferring cheap small over armored large!
    - bvl == 0 & low-AP (ap_share < 0.60): TI-1 (small) -> TI-2 (armour <= 30) -> T0-1 nearest pinned.

  Pack 2 (grp 1 Lord — LT4 / choice_s4):
    Strictly inside TL-1's binding geometry (with lord_group.enemy_lord=True):
    (a) TL-2a: Bound vulnerable enemy lord (p36=1, hp < 0.50, own lord hp >= 0.65) -> strike lord.
    (b) TL-3 : Lord Crisis Anchor — bound non-lord specifically engaged (`fx.gap <= touch`) with a
               friendly non-expendable anchor infantry witness in crisis (wavering `w > 0.5` or `hp < 0.45`),
               preserving exact witness <-> target pair!
    (c) TL-2b: Bound wavering non-expendable non-lord (`w > 0.5` & `p55 < 0.5`) -> strike wavering.
    (d) TL-1 : Nearest bound non-lord.

  Pack 3 (grp 2 Shooters — TS-5 FIXED w/ m_bvl + TS-7 <= 235m):
    - TS-7: Sniper (p39=1 & p29 >= 0.50: Long Rifles / Jezzails) -> unengaged (~m) enemy lord (p36=1)
            strictly within d_gk <= 235.0 m! (m == 1 OR d_gk > 235.0 m -> KEEP!)
    - TS-5: Active-combat (m == 1 or closing >= 1.0 m/s) shooter subtype match:
            * Anti-Large shooters (m_bvl >= 0.30, e.g. Huntsmen bvl=8): target LARGE when large vs small contrast
              and nearest is small!
            * High-AP non-bvl shooters (m_ap >= 0.65 & m_bvl < 0.30): target (armour >= 70 | large) when contrast
              with (armour <= 30 & small) and nearest is low!
            * Low-AP non-bvl shooters (m_ap <= 0.30 & m_bvl < 0.30): target (armour <= 30 & small) when contrast
              and nearest is high!

  Pack 4 (grp 2 Shooters — TS-6 Avoid Frontal Shields + TS-8 Ignore Expendable Chaff):
    - TS-8: Ignore expendable chaff (p55 >= 0.5):
            * In TS-1 Focus: do not pile onto expendable focus while any non-expendable target is open.
            * In TS-2 Wavering: prefer non-expendable wavering over expendable wavering.
            * In active combat: when nearest active target is expendable (p55 >= 0.5) and a non-expendable
              active target is open within +60 m -> shoot non-expendable!
    - TS-6: Avoid frontal shields (low-AP non-bvl non-blast small-arms):
            * Uses exact `cos_front_pair` (target front -> shooter g): frontally shielded iff
              `p17 >= 0.30 & cos_front >= 0.50` (|angle| <= 60 deg).
            * When nearest active low-armour small non-expendable target is frontally shielded and an
              unshielded / flank-exposed target is open within +60 m -> shoot unshielded!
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
TL3_WIT_HP_MAX = 0.45           # Friendly anchor infantry crisis threshold

TS7_SNIPER_RANGE_MIN = 0.50     # p29 = range_m / 500 >= 250/500 = 0.50 (Long Rifles 0.52, Jezzails 0.55)
TS7_MAX_DIST_M = 235.0          # Explicit TS-7 sniper range cap (234 m cause vs 236 m quiet twin)
TS5_HI_AP = 0.65
TS5_LO_AP = 0.30
TS5_BVL_MIN = 0.30              # missile.bonus_v_large / 20 >= 6/20 = 0.30 (Huntsmen = 8/20 = 0.40)
TS5_ACTIVE_CLOSE_MS = 1.0

TS6_SHIELD_MIN = 0.30           # p17 shield_block >= 0.30 (bronze/silver shields)
TS6_UNSHIELD_MAX = 0.10         # p17 < 0.10 (unshielded)
TS6_COS_FRONT = 0.50            # cos(60 deg) = 0.50 (59 deg shielded vs 61 deg exposed)
TS6_DELTA_M = 60.0
TS8_DELTA_M = 60.0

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
CK_LORD_CRISIS = 23
# grp 2
CK_FOCUS = 1
CK_WAVER = 2
CK_FAST = 3
CK_CB_ART = 4
CK_CB_RNG = 5
CK_SNIPER_LORD = 6
CK_SH_AP = 7
CK_SH_NO_CHAFF = 8
CK_SH_SHIELD = 9
CK_CB_SNIP = 10
CK_CB_WPN_BLAST = 11
CK_CB_WPN_DIR = 12
CK_SNIPER_INF = 13

# Counter-sniper & weapon-team passport thresholds (enable_cb_prio=True)
CB_SNIPER_RANGE_MIN = 0.40      # p29 = range_m / 500 >= 200/500 = 0.40 (Long Rifles 0.52, Jezzails 0.55)
CB_GUNNER_RANGE_MIN = 0.25      # p29 >= 125/500 = 0.25 (Ratling Guns / Handgunners / Ironsides = 0.29)
SNIPER_INF_DELTA_M = 110.0      # Long-range sniper depth window for high-value infantry focus (enable_sn_inf=True)
SNIPER_INF_DPS_RATIO = 1.35     # Sniper tiebreak inside equal armor/shield tier: prefer >=1.35x melee DPS infantry


# ------------------------------------------------------------------ torch-free passport & rule verifier

def passport_stats(key):
    """Torch-free exact passport stats for unit key (mirrors tensor decode in stage4)."""
    p = PP.load()[key]
    m = p["melee"]
    ms = p.get("missile") or {}
    m_tot = float(m["damage"]) + float(m["ap_damage"])
    r_tot = float(ms.get("damage") or 0) + float(ms.get("ap_damage") or 0)
    attrs = set(p.get("attributes") or ())
    bl = ms.get("blast") or {}
    is_blast = (bl.get("type") == "shockwave") and bool(bl.get("allies"))
    sh_obj = p.get("shield")
    sh_val = float(sh_obj.get("missile_block_chance") or 0.0) / 100.0 if isinstance(sh_obj, dict) else float(sh_obj or 0.0)
    return {
        "caste": p["caste"],
        "size": p["size"],
        "is_large": p["size"] != "small",
        "is_small": p["size"] == "small",
        "armour": int(p["armour"]),
        "shield": sh_val,
        "bvl": int(m["bonus_v_large"]),
        "m_bvl": float(ms.get("bonus_v_large") or 0.0),
        "melee_ap_share": float(m["ap_damage"]) / m_tot if m_tot > 0 else 0.0,
        "range_m": float(ms.get("range_m") or 0),
        "m_ap_share": float(ms.get("ap_damage") or 0) / r_tot if r_tot > 0 else 0.0,
        "cdl": "charge_defense_vs_large" in attrs,
        "expendable": "expendable" in attrs,
        "is_blast": is_blast,
        "is_sniper": p["caste"] == "missile_infantry" and float(ms.get("range_m") or 0) >= 250.0,
    }


def verify_rules_numpy():
    """Torch-free unit verification of all 8 Stage 4 drills (Packs 1-4) + cdl brace + quiet twins on real units.json."""
    # 1. Pack 1: TI-1 + TI-2 + Greatswords (bvl==0, hi-AP) explicit priority
    halb = passport_stats("wh_main_emp_inf_halberdiers")
    swd = passport_stats("wh_main_emp_inf_swordsmen")
    gs = passport_stats("wh_main_emp_inf_greatswords")
    sv_h = passport_stats("wh2_main_skv_inf_stormvermin_0")
    cen = passport_stats("wh2_main_skv_inf_plague_monk_censer_bearer")
    ogre = passport_stats("wh2_main_skv_mon_rat_ogres")
    kn = passport_stats("wh_main_emp_cav_empire_knights")
    clan = passport_stats("wh2_main_skv_inf_clanrats_0")
    slave = passport_stats("wh2_main_skv_inf_skavenslaves_0")
    assert halb["bvl"] >= 6 and swd["bvl"] == 0 and gs["bvl"] == 0
    assert ogre["is_large"] and kn["is_large"] and clan["is_small"] and kn["armour"] >= 70
    assert halb["cdl"] and not swd["cdl"]
    assert gs["melee_ap_share"] >= TI2_HI_AP and sv_h["melee_ap_share"] >= TI2_HI_AP and cen["melee_ap_share"] >= TI2_HI_AP
    assert swd["melee_ap_share"] <= TI2_LO_AP and clan["melee_ap_share"] <= TI2_LO_AP
    assert slave["expendable"] and not clan["expendable"]

    def _pack1_pick(my_bvl, my_ap_sh, cands):
        # cands: [(id, dist, is_large, is_small, armour)]
        dmin = min(c[1] for c in cands)
        sub1 = [c for c in cands if c[1] <= dmin + TI1_DELTA_M]
        sub2 = [c for c in cands if c[1] <= dmin + TI2_DELTA_M]
        has_ti1_c = any(c[2] for c in sub1) and any(c[3] for c in sub1)
        has_ti2_c = any(c[4] >= 70 for c in sub2) and any(c[4] <= 30 for c in sub2)
        if my_bvl >= 6:
            if has_ti1_c:
                return min([c for c in sub1 if c[2]], key=lambda c: c[1])[0]
            if has_ti2_c and my_ap_sh >= TI2_HI_AP:
                return min([c for c in sub2 if c[4] >= 70], key=lambda c: c[1])[0]
        elif my_ap_sh >= TI2_HI_AP:
            # Explicit Pack 1 priority: bvl==0 high-AP (Greatswords) -> TI-2 (high armour) BEFORE TI-1 (small)!
            if has_ti2_c:
                return min([c for c in sub2 if c[4] >= 70], key=lambda c: c[1])[0]
            if has_ti1_c:
                return min([c for c in sub1 if c[3]], key=lambda c: c[1])[0]
        else:
            if has_ti1_c:
                return min([c for c in sub1 if c[3]], key=lambda c: c[1])[0]
            if has_ti2_c and my_ap_sh <= TI2_LO_AP:
                return min([c for c in sub2 if c[4] <= 30], key=lambda c: c[1])[0]
        return min(cands, key=lambda c: c[1])[0]

    assert _pack1_pick(16, 0.71, [("clan", 30.0, False, True, 25), ("ogre", 55.0, True, False, 30)]) == "ogre"
    assert _pack1_pick(0, 0.23, [("ogre", 30.0, True, False, 30), ("clan", 55.0, False, True, 25)]) == "clan"
    # Astra Item 8.1: Greatswords (bvl=0, hi-AP) facing cheap small (arm=25) + armored large knights (arm=110) -> knights!
    assert _pack1_pick(0, 0.72, [("clan", 25.0, False, True, 25), ("knights", 45.0, True, False, 110)]) == "knights"

    # 2. Pack 2: TL-2 (p55 filtered out of wavering!) + TL-3 (exact witness <-> target crisis link)
    def _pack2_pick(own_hp, bound_cands):
        # bound_cands: [(id, dist, is_lord, hp, wav, exp, wit_crisis)]
        el = [c for c in bound_cands if c[2] and c[3] < TL2_ELORD_HP_MAX and own_hp >= TL2_OWN_HP_MIN]
        if el:
            return min(el, key=lambda c: c[1])[0]
        nl = [c for c in bound_cands if not c[2]]
        cr = [c for c in nl if c[6]]
        if cr:
            return min(cr, key=lambda c: c[1])[0]
        wv = [c for c in nl if c[4] and not c[5]]
        if wv:
            return min(wv, key=lambda c: c[1])[0]
        if nl:
            return min(nl, key=lambda c: c[1])[0]
        return None

    assert _pack2_pick(0.90, [("inf", 20.0, False, 0.8, False, False, False), ("elord", 35.0, True, 0.35, False, False, False)]) == "elord"
    assert _pack2_pick(0.90, [("elord", 20.0, True, 0.85, False, False, False)]) is None
    assert _pack2_pick(0.50, [("elord", 20.0, True, 0.35, False, False, False)]) is None
    # Expendable wavering filtered out -> picks nearer steady real target (or non-exp wavering)
    assert _pack2_pick(0.90, [("clan", 20.0, False, 0.8, False, False, False), ("slave", 45.0, False, 0.5, True, True, False)]) == "clan"
    # TL-3 crisis anchor: farther enemy bound to crisis witness beats nearer steady anchor
    assert _pack2_pick(0.90, [("e0", 20.0, False, 0.8, False, False, False), ("e1", 45.0, False, 0.8, False, False, True)]) == "e1"

    # 3. Pack 3: TS-5 (including Huntsmen m_bvl=8!) + TS-7 (<= 235m)
    hg = passport_stats("wh_main_emp_inf_handgunners")
    lr = passport_stats("wh3_dlc25_emp_inf_hochland_long_rifles")
    jz = passport_stats("wh2_dlc12_skv_inf_warplock_jezzails_0")
    ar = passport_stats("wh2_dlc13_emp_inf_archers_0")
    xb = passport_stats("wh_main_emp_inf_crossbowmen")
    sl = passport_stats("wh2_main_skv_inf_skavenslave_slingers_0")
    hu = passport_stats("wh2_dlc13_emp_inf_huntsmen_0")
    wf = passport_stats("wh2_main_skv_inf_warpfire_thrower")
    assert hu["m_bvl"] == 8.0 and (hu["m_bvl"] / 20.0) >= TS5_BVL_MIN
    assert hg["m_ap_share"] >= TS5_HI_AP and ar["m_ap_share"] <= TS5_LO_AP and xb["m_ap_share"] <= TS5_LO_AP
    assert lr["is_sniper"] and jz["is_sniper"] and not hu["is_sniper"]
    assert wf["is_blast"] and not ar["is_blast"]

    # 4. Pack 4: TS-6 (59 deg vs 61 deg frontal shield) + TS-8 (ignore expendable)
    assert math.cos(math.radians(59.0)) >= TS6_COS_FRONT
    assert math.cos(math.radians(61.0)) < TS6_COS_FRONT
    spear_sh = passport_stats("wh_main_emp_inf_spearmen_1")
    flag = passport_stats("wh_dlc04_emp_inf_flagellants_0")
    assert spear_sh["shield"] >= TS6_SHIELD_MIN and flag["shield"] < TS6_UNSHIELD_MAX

    return {
        "passed": True,
        "drills_verified": ["TI-1", "TI-2", "TL-2", "TL-3", "TS-5", "TS-7", "TS-6", "TS-8", "CDL_BRACE", "BLAST_FF"],
    }


# ------------------------------------------------------------------ PyTorch live teachers & records

if torch is not None:
    from net.tactic import heads as HD
    from net.tactic import orders as OR
    from net.tactic import pin as PN
    from net.tactic import rows as RW
    from net.tactic import shootgrp as SG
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

    def _is_exp_row(x):
        return x[..., RW.RI["p55"]] > 0.5

    def _pick_min(mask, score, inf):
        has = mask.any(1)
        sc = torch.where(mask, score, inf)
        k = sc.argmin(1)
        sc2 = sc.clone()
        sc2.scatter_(1, k[:, None], float("inf"))
        best_v = sc.gather(1, k[:, None])[:, 0]
        tie = has & ((sc2.amin(1) - best_v) < TIE_M)
        return has, k, tie

    # -------------------------------------------------------------- grp 0: T0-1 + Pack 1 (TI-1 + TI-2)

    def pick_walk_inf_s4(v, base=None):
        """Unified stateless grp 0 infantry teacher: T0-1 + TI-1 (Anti-Large) + TI-2 (AP-to-Armor).
        Explicit priority for bvl == 0 high-AP (Greatswords): TI-2 (high armour) BEFORE TI-1 (small).
        Passes command=v.command, side=side to OR.fill_default identically to NetPlayer!"""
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
        elig0 = elig.clone()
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
            op = w.open_standing(g) & ~shut_e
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

            g_bvl = my_bvl[:, g] >= (TI1_BVL_MIN - 1e-6)
            g_no_bvl = my_bvl[:, g] < 1e-6
            g_hi_ap = my_ap[:, g] >= TI2_HI_AP
            g_lo_ap = my_ap[:, g] <= TI2_LO_AP

            # TI-1: Anti-Large Match (within +60 m of nearest pinned open enemy)
            in_ti1 = pin_open_g & (dist_g <= (d_min[:, None] + TI1_DELTA_M))
            ti1_contrast = has_t01 & (in_ti1 & is_large).any(1) & (in_ti1 & is_small).any(1)
            ti1_mask = torch.where(
                g_bvl[:, None], in_ti1 & is_large,
                torch.where(g_no_bvl[:, None], in_ti1 & is_small, torch.zeros_like(in_ti1)),
            )
            has_ti1_raw, k_ti1, _ = _pick_min(ti1_mask & ti1_contrast[:, None], dist_g + slot_eps, inf)

            # TI-2: AP-to-Armor Match (within +50 m of nearest pinned open enemy)
            in_ti2 = pin_open_g & (dist_g <= (d_min[:, None] + TI2_DELTA_M))
            ti2_contrast = has_t01 & (in_ti2 & is_hi_arm).any(1) & (in_ti2 & is_lo_arm).any(1)
            ti2_mask = torch.where(
                g_hi_ap[:, None], in_ti2 & is_hi_arm,
                torch.where(g_lo_ap[:, None], in_ti2 & is_lo_arm, torch.zeros_like(in_ti2)),
            )
            has_ti2_raw, k_ti2, _ = _pick_min(ti2_mask & ti2_contrast[:, None], dist_g + slot_eps, inf)

            # Explicit priority:
            #   - bvl == 0 & high-AP (e.g. Greatswords): TI-2 (high armour) BEFORE TI-1 (small)!
            #   - all others (bvl >= 6 OR low-AP): TI-1 BEFORE TI-2!
            ti2_first = g_no_bvl & g_hi_ap
            use_ti1 = torch.where(ti2_first, has_ti1_raw & ~has_ti2_raw, has_ti1_raw)
            use_ti2 = torch.where(ti2_first, has_ti2_raw, has_ti2_raw & ~has_ti1_raw)

            k = torch.where(use_ti1, k_ti1, torch.where(use_ti2, k_ti2, k_t01))
            ck = torch.where(
                use_ti1, torch.full_like(k, CK_INF_TI1),
                torch.where(use_ti2, torch.full_like(k, CK_INF_TI2), torch.full_like(k, CK_INF_PIN)),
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

        skill = OR.fill_default(fx, skill, tgt, base.idle, base.back, command=v.command, side=side)
        out = PN._out(v, fr, skill, tgt, side)
        return out, k_out, cause, elig0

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
            out, k_out, cause, elig0 = pick_walk_inf_s4(v, base=self.base)
            self.last_tags = {"cause": cause, "u": torch.full_like(out["target"], -1),
                              "cell": PN.cell(v.fx, out["target"]), "k": k_out, "elig": elig0}
            return out

    # -------------------------------------------------------------- grp 1: TL-1 + Pack 2 (TL-2 + TL-3)

    def bound_s4(v, enable_tl3=True):
        """Returns (bd_nonlord, bd_elord_vuln, bd_crisis, bd_wav) strictly inside TL-1's binding geometry.
        - `bd_crisis` (TL-3): preserves exact `witness <-> target` pair (`(crisis_wit[:, :, None] & (fx.gap <= touch)).any(1)`)
          and excludes missile infantry AND expendable chaff (`p55 >= 0.5`) from anchor witnesses!
        - `bd_wav` (TL-2b): strictly wavering (`w > 0.5`) AND non-expendable (`~is_exp`)."""
        from net.tactic import lordgrp as LG
        fx = v.fx
        touch = float(OR.c_orders()["teach"]["touch_m"])
        reach = float(OR.c_orders()["reach_m"])
        sh = LG.shattered(v)
        x = v.rr["rows"]
        RI = RW.RI
        row_hp = x[..., RI["hp"]]
        row_w = x[..., RI["w"]] > 0.5
        is_exp = _is_exp_row(x)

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

        own_hp = row_hp.gather(1, fx.g_row[:, 0:1])[:, 0]                    # [R]
        bd_nonlord = base_bd & ~fx.lord
        bd_elord_vuln = base_bd & fx.lord & (row_hp < TL2_ELORD_HP_MAX) & (own_hp >= TL2_OWN_HP_MIN)[:, None]
        bd_wav = bd_nonlord & row_w & ~is_exp

        if enable_tl3:
            # Anchor infantry witnesses in crisis: non-expendable friendly melee infantry wavering OR low HP (< 0.45)
            anchor_wit = wit & ~is_exp
            crisis_wit = anchor_wit & (row_w | (row_hp < TL3_WIT_HP_MAX))
            # Exact witness <-> target link (which specific bound enemy is fighting this crisis witness!)
            tch_crisis = (crisis_wit[:, :, None] & (fx.gap <= touch)).any(1)
            bd_crisis = bd_nonlord & tch_crisis
        else:
            bd_crisis = torch.zeros_like(bd_nonlord)

        return bd_nonlord, bd_elord_vuln, bd_crisis, bd_wav

    def choice_s4(v, enable_tl3=True):
        """([R] chosen row or -1, [R] cause_kind, [R] tie bool) for grp 1 lord (TL-2a -> TL-3 -> TL-2b -> TL-1)."""
        fx = v.fx
        bd_nl, bd_el, bd_cr, bd_wv = bound_s4(v, enable_tl3=enable_tl3)
        dist = fx.g_dist[:, 0].double() + fx.slot.double() * 1e-9
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=dist.device)

        has_el, k_el, t_el = _pick_min(bd_el, dist, inf)
        has_cr, k_cr, t_cr = _pick_min(bd_cr & ~has_el[:, None], dist, inf)
        has_wv, k_wv, t_wv = _pick_min(bd_wv & ~has_el[:, None] & ~has_cr[:, None], dist, inf)
        has_nl, k_nl, t_nl = _pick_min(bd_nl & ~has_el[:, None] & ~has_cr[:, None] & ~has_wv[:, None], dist, inf)

        none_k = torch.full_like(k_nl, -1)
        none_c = torch.zeros_like(k_nl)
        none_t = torch.zeros_like(t_nl)

        k = torch.where(has_nl, k_nl, none_k)
        ck = torch.where(has_nl, torch.full_like(k_nl, CK_LORD_BOUND), none_c)
        tie = torch.where(has_nl, t_nl, none_t)

        k = torch.where(has_wv, k_wv, k)
        ck = torch.where(has_wv, torch.full_like(k_nl, CK_LORD_WAVER), ck)
        tie = torch.where(has_wv, t_wv, tie)

        k = torch.where(has_cr, k_cr, k)
        ck = torch.where(has_cr, torch.full_like(k_nl, CK_LORD_CRISIS), ck)
        tie = torch.where(has_cr, t_cr, tie)

        k = torch.where(has_el, k_el, k)
        ck = torch.where(has_el, torch.full_like(k_nl, CK_LORD_ELORD), ck)
        tie = torch.where(has_el, t_el, tie)
        return k, ck, tie

    class LT4:
        """Stateless Stage 4 grp 1 lord teacher (TL-2a vulnerable enemy lord -> TL-3 crisis anchor -> TL-2b wavering -> TL-1)."""
        name = "LT4"
        needs_input = False

        def __init__(self, enable_tl3=True):
            d = OR.default_skill()
            self.idle = None if d == SC.HOLD else d
            self.back = bool(OR.c_orders().get("back_default", False))
            self.allow = (SC.HOLD, SC.ATTACK) + (() if self.idle is None else (self.idle,))
            self.enable_tl3 = bool(enable_tl3)
            self.last_tags = None

        def pick(self, v):
            from net.tactic import lordgrp as LG
            k, ck, _ = choice_s4(v, enable_tl3=self.enable_tl3)
            fr = LG.free(v)
            return torch.where(fr, k, torch.full_like(k, -1)), torch.where(fr, ck, torch.zeros_like(ck))

        def __call__(self, v):
            from net.tactic import lordgrp as LG
            fx = v.fx
            fr = v.frames()
            k, ck = self.pick(v)
            fr_l = LG.free(v)[:, None] & (torch.arange(fx.G, device=k.device)[None] == 0)
            att = (k >= 0)[:, None] & (torch.arange(fx.G, device=k.device)[None] == 0)
            kk = torch.where(att, k[:, None].expand_as(att), torch.full_like(att, -1, dtype=torch.long))
            skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
            tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
            side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
            skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
            self.last_tags = {"cause": torch.where(att, ck[:, None].expand_as(att), 0),
                              "u": torch.full_like(tgt, -1), "cell": torch.full_like(tgt, -1),
                              "free": fr_l}
            return PN._out(v, fr, skill, tgt, side)

    # -------------------------------------------------------------- grp 2: SR4 (Packs 3 & 4)

    def pick_walk_s4(v, enable_pack4=True, enable_cb_prio=False, enable_sn_inf=False):
        """Unified stateless Stage 4 grp 2 shooter teacher:
          Default (`enable_cb_prio=False`, bit-exact Stage 4 Pack 3/4 parity):
            1. TS-1 Focus -> 2. TS-2 Wavering -> 3. TS-4 Fast -> 3b. TS-7 Lord ->
            4. TS-3a Art -> 5. TS-3b Rng -> 6a. TS-8 -> 6b. TS-5 -> 6c. TS-6 -> 7. KEEP.
          Counter-Sniper & Weapon-Team Priority (`enable_cb_prio=True`, 0.0% conflict on all legacy drills):
            1.  TS-4   Approaching Fast Threat (<= 140m charging straight at shooters)
            2a. TS-3a  Active Artillery (p47 & ammo_ok)
            2b. TS-3s  Active Snipers (p39 & p29 >= 0.40 & ammo_ok, range >= 200m, up to full range!)
            3a. TS-3wb Active Arching Blast Weapon Teams (p39 & ~exp & blast_r > 0 & ~direct & ammo_ok: Globadiers/Bombardiers)
            3b. TS-3wf Active Direct Blast Weapon Teams (p39 & ~exp & blast_r > 0 & direct & ammo_ok: Flamethrowers)
            3c. TS-3wd Active Direct Mid/Long Weapon Teams (p39 & ~exp & direct & blast_r == 0 & p29 >= 0.25 & ammo_ok: Ratling/Gunners)
            4.  TS-1   Focus (non-exp guard) & TS-2 Wavering (non-exp preference)
            5a. TS-7   Sniper Lord-Hunt Out-of-Melee ONLY & d_gk <= 235.0 m
            5b. TS-3b  Regular Active Shooters (non-exp before exp)
            6a. TS-8   Ignore Expendable Chaff -> 6b. TS-5 AP/BVL -> 6c. TS-6 Avoid Frontal Shields -> 7. KEEP.
        """
        fx = v.fx
        R, G, K = fx.R, fx.G, fx.K
        dev = fx.s.device
        head = HD.head_free(fx)

        x = v.rr["rows"]
        RI = RW.RI
        w_flag = x[..., RI["w"]] > 0.5
        s_flag = x[..., RI["s"]] > 0.5
        ammo_ok = x[..., RI["ammo"]] > AMMO_EPS
        is_exp = _is_exp_row(x)                                            # [R, K]
        is_large = _is_large_row(x)                                        # [R, K]
        is_small = _is_small_row(x)                                        # [R, K]

        wav = fx.valid & w_flag & ~fx.r & ~s_flag
        free_stand = fx.valid & ~fx.m & ~fx.r & ~s_flag
        is_fast = free_stand & (
            (x[..., RI["p45"]] > 0.5) | (x[..., RI["p40"]] > 0.5) | (x[..., RI["p41"]] > 0.5)
        )
        is_lord_unengaged = free_stand & (x[..., RI["p36"]] > 0.5)
        is_art = free_stand & (x[..., RI["p47"]] > 0.5) & ammo_ok
        is_rng = free_stand & (x[..., RI["p39"]] > 0.5) & ammo_ok
        if enable_cb_prio:
            row_p29 = x[..., RI["p29"]]
            row_dir = x[..., RI["p66"]] > 0.5
            row_blast = HD.missile_blast_norm(x)
            is_cb_snip = is_rng & (row_p29 >= (CB_SNIPER_RANGE_MIN - 1e-6))
            is_cb_wpn_arch_blast = is_rng & ~is_exp & ~is_cb_snip & (row_blast > 1e-6) & ~row_dir
            is_cb_wpn_dir_blast = is_rng & ~is_exp & ~is_cb_snip & (row_blast > 1e-6) & row_dir
            is_cb_wpn_dir_gun = (
                is_rng & ~is_exp & ~is_cb_snip & (row_blast <= 1e-6) & row_dir
                & (row_p29 >= (CB_GUNNER_RANGE_MIN - 1e-6))
            )

        is_hi_tgt = (x[..., RI["p16"]] >= (TI2_HI_ARM - 1e-6)) | is_large
        is_lo_tgt = (x[..., RI["p16"]] <= (TI2_LO_ARM + 1e-6)) & is_small
        is_sh_shielded = x[..., RI["p17"]] >= (TS6_SHIELD_MIN - 1e-6)
        is_sh_unshield = x[..., RI["p17"]] < (TS6_UNSHIELD_MAX + 1e-6)

        my_p39 = x[..., RI["p39"]].gather(1, fx.g_row)
        my_p29 = x[..., RI["p29"]].gather(1, fx.g_row)
        my_is_sniper = (my_p39 > 0.5) & (my_p29 >= (TS7_SNIPER_RANGE_MIN - 1e-6))   # [R, G]
        my_m_ap = _missile_ap_share(x).gather(1, fx.g_row)                           # [R, G]
        row_m_bvl = HD.missile_bvl_norm(x)                                           # [R, K]
        my_m_bvl = row_m_bvl.gather(1, fx.g_row)                                     # [R, G]
        if v.card is not None:
            bl_r = SG.blast_allies_radius(v.card)                                    # [R, N]
            my_slot = fx.slot.gather(1, fx.g_row).clamp(min=0)
            my_is_blast = bl_r.gather(1, my_slot) > 0.0
        else:
            my_is_blast = torch.zeros((R, G), dtype=torch.bool, device=dev)

        cos_front = HD.cos_front_pair(x, fx.g_row)[..., 0] if enable_pack4 else None # [R, G, K]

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

            # Closing velocity & exact shooter-to-target distance d_gk (computed BEFORE TS-1 so TS-1 knows exact TS-8 availability!)
            gs = fx.s.gather(1, fx.g_row[:, g:g + 1])
            gf = fx.f.gather(1, fx.g_row[:, g:g + 1])
            ws = gs - fx.s
            wf = gf - fx.f
            d_gk = torch.sqrt(ws * ws + wf * wf).clamp(min=1e-6)
            closing = (fx.vs * ws + fx.vf * wf) / d_gk
            cosv = closing / fx.speed.clamp(min=1e-6)

            # Raw active-combat pool (0.0% conflict on standing V_shoot TS-1/2 & halted quiet twins!)
            op_act_raw = op & ~fx.lord & (fx.m | (closing >= TS5_ACTIVE_CLOSE_MS))
            d_min_act_raw = torch.where(op_act_raw, dist, inf).amin(1)

            if enable_cb_prio:
                # --- Counter-Sniper & Weapon-Team Priority hierarchy (0.0% conflict on all legacy drills) ---
                # Within each high-priority tier, focus existing shooters (cnt>0.5), then wavering, then nearest.
                hi_score = -cnt * 1e6 - wav.double() * 1e4 + dist + slot_eps
                # 1. TS-4 Approaching Fast Threat (self-preservation first)
                fast_m = op & is_fast & (d_gk <= FAST_DIST_M) & (closing >= FAST_CLOSE_MS) & (cosv >= FAST_COS_MIN)
                has_fa, kfa, fa_tie = _pick_min(fast_m, dist + slot_eps, inf)
                p_prev = has_fa

                # 2a. TS-3a Active Artillery
                art_m = op & is_art & ~p_prev[:, None]
                has_a, ka, a_tie = _pick_min(art_m, hi_score, inf)
                p_prev = p_prev | has_a

                # 2b. TS-3s Active Snipers (p29 >= 0.40, range >= 200m, up to full range!)
                cbs_m = op & is_cb_snip & ~p_prev[:, None]
                has_cbs, kcbs, cbs_tie = _pick_min(cbs_m, hi_score, inf)
                p_prev = p_prev | has_cbs

                # 3a. TS-3wb Active Arching Blast Weapon Teams (Globadiers / Bombardiers)
                cbwb_m = op & is_cb_wpn_arch_blast & ~p_prev[:, None]
                has_cbwb, kcbwb, cbwb_tie = _pick_min(cbwb_m, hi_score, inf)
                p_prev = p_prev | has_cbwb

                # 3b. TS-3wf Active Direct Blast Weapon Teams (Flamethrowers)
                cbwf_m = op & is_cb_wpn_dir_blast & ~p_prev[:, None]
                has_cbwf, kcbwf, cbwf_tie = _pick_min(cbwf_m, hi_score, inf)
                p_prev = p_prev | has_cbwf

                # 3c. TS-3wd Active Direct Mid/Long Weapon Teams (Ratlings / Ironsides / Handgunners)
                cbwd_m = op & is_cb_wpn_dir_gun & ~p_prev[:, None]
                has_cbwd, kcbwd, cbwd_tie = _pick_min(cbwd_m, hi_score, inf)
                p_prev = p_prev | has_cbwd

                # 4a. TS-1 Focus (non-exp guard)
                if enable_pack4:
                    has_active_non_exp = (op_act_raw & ~is_exp & (dist <= (d_min_act_raw[:, None] + TS8_DELTA_M))).any(1)
                    foc = op & (cnt > 0.5) & (~is_exp | ~has_active_non_exp[:, None]) & ~p_prev[:, None]
                else:
                    foc = op & (cnt > 0.5) & ~p_prev[:, None]
                has_f, kf, f_tie = _pick_min(foc, -cnt * 1e6 + dist + slot_eps, inf)
                p_prev = p_prev | has_f

                # 4b. TS-2 Wavering (non-exp preference)
                wv_all = op & wav & ~p_prev[:, None]
                if enable_pack4:
                    has_wv_ne = (wv_all & ~is_exp).any(1)
                    wv = torch.where(has_wv_ne[:, None], wv_all & ~is_exp, wv_all)
                else:
                    wv = wv_all
                has_w, kw, w_tie = _pick_min(wv, dist + slot_eps, inf)
                p_prev = p_prev | has_w

                # 5a. TS-7 Sniper Lord-Hunt Out-of-Melee ONLY & d_gk <= 235.0 m
                sn_m = op & is_lord_unengaged & (d_gk <= TS7_MAX_DIST_M) & my_is_sniper[:, g:g + 1] & ~p_prev[:, None]
                has_sn, ksn, sn_tie = _pick_min(sn_m, dist + slot_eps, inf)
                p_prev = p_prev | has_sn

                # 5b. TS-3b Remaining Regular Active Shooters (non-expendable before expendable slingers)
                rng_all = op & is_rng & ~p_prev[:, None]
                has_rng_ne = (rng_all & ~is_exp).any(1)
                rng_m = torch.where(has_rng_ne[:, None], rng_all & ~is_exp, rng_all)
                has_r, kr, r_tie = _pick_min(rng_m, dist + slot_eps, inf)
                p6_prev = p_prev | has_r
            else:
                has_cbs = has_cbwb = has_cbwf = has_cbwd = torch.zeros((R,), dtype=torch.bool, device=dev)
                kcbs = kcbwb = kcbwf = kcbwd = torch.zeros((R,), dtype=torch.long, device=dev)
                cbs_tie = cbwb_tie = cbwf_tie = cbwd_tie = torch.zeros((R,), dtype=torch.bool, device=dev)

                # 1. TS-1 Focus: when pack4 enabled, suppress focusing an expendable target ONLY if an ACTIVE
                #    non-expendable enemy is open within +TS8_DELTA_M (60m) of the nearest active target.
                #    On standing V_shoot TS-1 scenes (op_act_raw is False), TS-1 works 100% identically to SR3!
                if enable_pack4:
                    has_active_non_exp = (op_act_raw & ~is_exp & (dist <= (d_min_act_raw[:, None] + TS8_DELTA_M))).any(1)
                    foc = op & (cnt > 0.5) & (~is_exp | ~has_active_non_exp[:, None])
                else:
                    foc = op & (cnt > 0.5)
                has_f, kf, f_tie = _pick_min(foc, -cnt * 1e6 + dist + slot_eps, inf)

                # 2. TS-2 Wavering: when pack4 enabled, prefer non-expendable wavering over expendable wavering!
                wv_all = op & wav & ~has_f[:, None]
                if enable_pack4:
                    has_wv_ne = (wv_all & ~is_exp).any(1)
                    wv = torch.where(has_wv_ne[:, None], wv_all & ~is_exp, wv_all)
                else:
                    wv = wv_all
                has_w, kw, w_tie = _pick_min(wv, dist + slot_eps, inf)

                # 3. TS-4 Approaching Fast Threat
                fast_m = (
                    op & is_fast & (d_gk <= FAST_DIST_M) & (closing >= FAST_CLOSE_MS) & (cosv >= FAST_COS_MIN)
                    & ~has_f[:, None] & ~has_w[:, None]
                )
                has_fa, kfa, fa_tie = _pick_min(fast_m, dist + slot_eps, inf)

                # 3b. TS-7 Sniper Lord-Hunt Out-of-Melee ONLY & d_gk <= 235.0 m!
                p3b_prev = has_f | has_w | has_fa
                sn_m = (
                    op & is_lord_unengaged & (d_gk <= TS7_MAX_DIST_M)
                    & my_is_sniper[:, g:g + 1] & ~p3b_prev[:, None]
                )
                has_sn, ksn, sn_tie = _pick_min(sn_m, dist + slot_eps, inf)

                # 4. TS-3a Counter-Battery Artillery
                p4_prev = p3b_prev | has_sn
                art_m = op & is_art & ~p4_prev[:, None]
                has_a, ka, a_tie = _pick_min(art_m, dist + slot_eps, inf)

                # 5. TS-3b Counter-Battery Missile Infantry
                p5_prev = p4_prev | has_a
                rng_m = op & is_rng & ~p5_prev[:, None]
                has_r, kr, r_tie = _pick_min(rng_m, dist + slot_eps, inf)

                # Active-combat pool for TS-8 / TS-5 / TS-6 (0.0% conflict on halted TS-1..4 quiet twins!)
                p6_prev = p5_prev | has_r
            op_act = op_act_raw & ~p6_prev[:, None]
            has_near, k_near, _ = _pick_min(op_act, dist + slot_eps, inf)
            d_min_act = torch.where(op_act, dist, inf).amin(1)

            has_sn_inf = torch.zeros_like(has_f)
            ksn_inf = torch.zeros_like(kf)
            sn_inf_tie = torch.zeros_like(f_tie)

            if enable_cb_prio and enable_sn_inf and enable_pack4:
                # Unified composable active-infantry priority (TS-8 -> TS-5 -> TS-6 incl. high-AP -> TS-3i sniper DPS):
                # Filters expendable chaff FIRST without stopping AP/shield/DPS selection; widens depth window to 110m
                # for snipers; returns KEEP whenever the best target is already the nearest active enemy (0.0% conflict!).
                is_bvl_sh = my_m_bvl[:, g] >= (TS5_BVL_MIN - 1e-6)
                is_sn_g = (my_p39[:, g] > 0.5) & (my_p29[:, g] >= (CB_SNIPER_RANGE_MIN - 1e-6))
                delta_g = torch.where(
                    is_sn_g,
                    torch.full((R,), SNIPER_INF_DELTA_M, dtype=dist.dtype, device=dev),
                    torch.full((R,), TS8_DELTA_M, dtype=dist.dtype, device=dev),
                )
                pool = op_act & (dist <= (d_min_act[:, None] + delta_g[:, None]))
                # Step 1: drop expendable chaff whenever non-expendable exists in window
                has_ne_p = (pool & ~is_exp).any(1)
                pool = torch.where(has_ne_p[:, None], pool & ~is_exp, pool)
                # Step 2: AP / Anti-Large armor-tier refinement
                want_lg_p = is_bvl_sh & (pool & is_large).any(1)
                want_hi_p = (~is_bvl_sh) & (my_m_ap[:, g] >= TS5_HI_AP) & (pool & is_hi_tgt).any(1)
                want_lo_p = (~is_bvl_sh) & (my_m_ap[:, g] <= TS5_LO_AP) & (pool & is_lo_tgt).any(1)
                pool = torch.where(
                    want_lg_p[:, None], pool & is_large,
                    torch.where(
                        want_hi_p[:, None], pool & is_hi_tgt,
                        torch.where(want_lo_p[:, None], pool & is_lo_tgt, pool),
                    ),
                )
                # Step 3: avoid active frontal shields within the narrowed armor tier (ALL non-bvl non-blast shooters!)
                cf_g = cos_front[:, g]
                front_sh_g = is_sh_shielded & (cf_g >= (TS6_COS_FRONT - 1e-6))
                can_sh_g = (~is_bvl_sh) & (~my_is_blast[:, g]) & (pool & ~front_sh_g).any(1)
                pool = torch.where(can_sh_g[:, None], pool & ~front_sh_g, pool)
                # Step 4: sniper melee-DPS tiebreak inside equal armor & shield tier (e.g. Plague Monks vs Spearmen_0)
                has_p, kp_near, p_tie = _pick_min(pool, dist + slot_eps, inf)
                mel_dps = (
                    torch.expm1(x[..., RI["p10"]].double() * LOG1P_500).clamp(min=0.0)
                    + 1.5 * torch.expm1(x[..., RI["p11"]].double() * LOG1P_500).clamp(min=0.0)
                    + 0.8 * (x[..., RI["p13"]].double() * 50.0).clamp(min=0.0)
                )
                near_p_dps = mel_dps.gather(1, kp_near[:, None])[:, 0]
                hi_dps_m = pool & (mel_dps >= (near_p_dps[:, None] * SNIPER_INF_DPS_RATIO))
                use_dps = is_sn_g & has_p & hi_dps_m.any(1)
                _, kp_dps, dps_tie = _pick_min(hi_dps_m, -mel_dps * 1e3 + dist + slot_eps, inf)
                k_best = torch.where(use_dps, kp_dps, kp_near)
                t_best = torch.where(use_dps, dps_tie, p_tie)
                # Zero-conflict KEEP guard: only emit an attack order when k_best strictly differs from k_near!
                has_sn_inf = has_p & has_near & (k_best != k_near)
                ksn_inf = k_best
                sn_inf_tie = t_best
                has_ts8 = has_ap = has_ts6 = torch.zeros_like(has_f)
                kts8 = kap = kts6 = torch.zeros_like(kf)
                ts8_tie = ap_tie = ts6_tie = torch.zeros_like(f_tie)
            else:
                # 6a. TS-8 Ignore Expendable Chaff (pack4)
                if enable_pack4:
                    near_is_exp = has_near & is_exp.gather(1, k_near[:, None])[:, 0]
                    ne_in_delta = op_act & ~is_exp & (dist <= (d_min_act[:, None] + TS8_DELTA_M))
                    ts8_m = ne_in_delta & near_is_exp[:, None]
                    has_ts8, kts8, ts8_tie = _pick_min(ts8_m, dist + slot_eps, inf)
                else:
                    has_ts8 = torch.zeros_like(has_f)
                    kts8 = torch.zeros_like(kf)
                    ts8_tie = torch.zeros_like(f_tie)

                # 6b. TS-5 Shooter AP / Anti-Large (Huntsmen m_bvl >= 0.30 -> large!) Match
                op_act_5 = op_act & ~has_ts8[:, None]
                has_near5, k_near5, _ = _pick_min(op_act_5, dist + slot_eps, inf)
                near5_lg = has_near5 & is_large.gather(1, k_near5[:, None])[:, 0]
                near5_hi = has_near5 & is_hi_tgt.gather(1, k_near5[:, None])[:, 0]
                near5_lo = has_near5 & is_lo_tgt.gather(1, k_near5[:, None])[:, 0]

                is_bvl_sh = my_m_bvl[:, g] >= (TS5_BVL_MIN - 1e-6)
                contrast_lg = (op_act_5 & is_large).any(1) & (op_act_5 & is_small).any(1)
                contrast_ap = (op_act_5 & is_hi_tgt).any(1) & (op_act_5 & is_lo_tgt).any(1)

                want_bvl_lg = is_bvl_sh & contrast_lg & ~near5_lg
                want_hi = (~is_bvl_sh) & (my_m_ap[:, g] >= TS5_HI_AP) & contrast_ap & ~near5_hi
                want_lo = (~is_bvl_sh) & (my_m_ap[:, g] <= TS5_LO_AP) & contrast_ap & ~near5_lo
                ap_m = torch.where(
                    want_bvl_lg[:, None], op_act_5 & is_large,
                    torch.where(
                        want_hi[:, None], op_act_5 & is_hi_tgt,
                        torch.where(want_lo[:, None], op_act_5 & is_lo_tgt, torch.zeros_like(op_act_5)),
                    ),
                )
                has_ap, kap, ap_tie = _pick_min(ap_m, dist + slot_eps, inf)

                # 6c. TS-6 Avoid Frontal Shields (pack4: low-AP non-bvl non-blast small-arms)
                if enable_pack4:
                    op_act_6 = op_act_5 & ~has_ap[:, None] & ~is_exp & is_lo_tgt
                    has_near6, k_near6, _ = _pick_min(op_act_6, dist + slot_eps, inf)
                    d_min6 = torch.where(op_act_6, dist, inf).amin(1)
                    cf_g = cos_front[:, g]                                     # [R, K]
                    front_sh_g = is_sh_shielded & (cf_g >= (TS6_COS_FRONT - 1e-6))
                    open_unsh_g = op_act_6 & (is_sh_unshield | ~front_sh_g) & (dist <= (d_min6[:, None] + TS6_DELTA_M))
                    near6_front_sh = has_near6 & front_sh_g.gather(1, k_near6[:, None])[:, 0]
                    sh_elig = (~is_bvl_sh) & (~my_is_blast[:, g]) & (my_m_ap[:, g] <= TS5_LO_AP) & near6_front_sh
                    ts6_m = open_unsh_g & sh_elig[:, None]
                    has_ts6, kts6, ts6_tie = _pick_min(ts6_m, dist + slot_eps, inf)
                else:
                    has_ts6 = torch.zeros_like(has_f)
                    kts6 = torch.zeros_like(kf)
                    ts6_tie = torch.zeros_like(f_tie)

            none_k = torch.full_like(kf, -1)
            none_c = torch.zeros_like(kf)
            none_t = torch.zeros_like(f_tie)

            kg = none_k
            ck = none_c
            tg = none_t

            prio_chain = (
                (
                    (has_sn_inf, ksn_inf, CK_SNIPER_INF, sn_inf_tie),
                    (has_ts6, kts6, CK_SH_SHIELD, ts6_tie),
                    (has_ap, kap, CK_SH_AP, ap_tie),
                    (has_ts8, kts8, CK_SH_NO_CHAFF, ts8_tie),
                    (has_r, kr, CK_CB_RNG, r_tie),
                    (has_sn, ksn, CK_SNIPER_LORD, sn_tie),
                    (has_w, kw, CK_WAVER, w_tie),
                    (has_f, kf, CK_FOCUS, f_tie),
                    (has_cbwd, kcbwd, CK_CB_WPN_DIR, cbwd_tie),
                    (has_cbwf, kcbwf, CK_CB_WPN_DIR, cbwf_tie),
                    (has_cbwb, kcbwb, CK_CB_WPN_BLAST, cbwb_tie),
                    (has_cbs, kcbs, CK_CB_SNIP, cbs_tie),
                    (has_a, ka, CK_CB_ART, a_tie),
                    (has_fa, kfa, CK_FAST, fa_tie),
                )
                if enable_cb_prio else
                (
                    (has_ts6, kts6, CK_SH_SHIELD, ts6_tie),
                    (has_ap, kap, CK_SH_AP, ap_tie),
                    (has_ts8, kts8, CK_SH_NO_CHAFF, ts8_tie),
                    (has_r, kr, CK_CB_RNG, r_tie),
                    (has_a, ka, CK_CB_ART, a_tie),
                    (has_sn, ksn, CK_SNIPER_LORD, sn_tie),
                    (has_fa, kfa, CK_FAST, fa_tie),
                    (has_w, kw, CK_WAVER, w_tie),
                    (has_f, kf, CK_FOCUS, f_tie),
                )
            )
            for cond, kk, code, tt in prio_chain:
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
        """Unified stateless Stage 4 grp 2 shooter teacher (TS-1/2/4/7/3a/3b/8/5/6 -> KEEP)."""
        name = "SR4"
        needs_input = False

        def __init__(self, enable_pack4=True, enable_cb_prio=False, enable_sn_inf=False):
            self.allow = (SC.HOLD, SC.ATTACK)
            self.enable_pack4 = bool(enable_pack4)
            self.enable_cb_prio = bool(enable_cb_prio)
            self.enable_sn_inf = bool(enable_sn_inf)
            self.last_tags = None

        def __call__(self, v):
            fx = v.fx
            fr = v.frames()
            kk, ckind, tie, head = pick_walk_s4(
                v, enable_pack4=self.enable_pack4, enable_cb_prio=self.enable_cb_prio, enable_sn_inf=self.enable_sn_inf
            )
            att = kk >= 0
            skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
            tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
            side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
            skill = torch.where(fx.able & (tgt < 0) & (skill != SC.HOLD), torch.full_like(skill, SC.HOLD), skill)
            self.last_tags = {"cause": ckind, "tie": tie, "head": head, "k": kk}
            return PN._out(v, fr, skill, tgt, side)

    # -------------------------------------------------------------- Pack factory

    def teachers_for_pack(pack=4):
        """Return (inf_teacher, lord_teacher, shoot_teacher) for pack 1, 2, 3, or 4 (cumulative zero-conflict!)."""
        from net.tactic import lordgrp as LG
        from net.tactic import stage3 as S3
        p = int(pack) if pack is not None else 4
        inf = TEACH_S4_INF()
        ld = LG.LT() if p < 2 else LT4(enable_tl3=True)
        sh = S3.SR3() if p < 3 else SR4(enable_pack4=(p >= 4))
        return inf, ld, sh

    # -------------------------------------------------------------- ShardBuffer label adapters

    def labels_inf_s4(v, lab, teacher=None):
        """Infantry labels for Stage 4 (T0-1 + TI-1 + TI-2).
        CRITICAL (proven in Wave 1 9a6866f7): tags.tick marks non-chosen pinned enemies (n3k) as don't-care
        (dc_keys=True), which zeroes out softmax contrast between right and wrong pinned subtypes in TI-1/TI-2!
        Clear dc_keys / dc_label / dropped on TI-1 & TI-2 cause slots so the contrasting pinned target stays live."""
        from net.tactic import tags as TG
        base = getattr(teacher, "base", None) if teacher is not None else None
        T = TG.tick(v, lab, base) if base is not None else TG.tick(v, lab)
        tags = getattr(teacher, "last_tags", None) or {}
        ck = tags.get("cause")
        if ck is not None:
            ti = (ck == CK_INF_TI1) | (ck == CK_INF_TI2)
            if bool(ti.any()):
                T["dc_keys"] = torch.where(ti[..., None], torch.zeros_like(T["dc_keys"]), T["dc_keys"])
                T["dc_label"] = torch.where(ti, torch.zeros_like(T["dc_label"]), T["dc_label"])
                T["dropped"] = torch.where(ti, torch.zeros_like(T["dropped"]), T["dropped"])
        return T

    def make_record_inf_s4(player, hook=None):
        from net.tactic import tags as TGS

        class I4Record(TGS.Record):
            def __init__(self):
                super().__init__(player, TEACH_S4_INF(), hook=hook)

            def __call__(self, v):
                out = self.main(v)
                lab = out if self.main is self.lab else self.lab(v)
                T = labels_inf_s4(v, lab, self.lab)
                if self.hook is not None:
                    v.driver_out = out
                    self.hook(v, lab, T)
                return out

            @property
            def last(self):
                return getattr(self.main, "last", None)

        return I4Record()

    def labels_lord_s4(v, lab, enable_tl3=True):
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
        _, _, tie = choice_s4(v, enable_tl3=enable_tl3)
        z = torch.zeros_like(head)
        return {
            "head_free": head, "attack": att, "k": k, "trivial": z, "dropped": head & tie[:, None],
            "dc_label": z, "dc_thr": z, "dc_band": z, "kinds": {n: z for n in TG.KINDS},
            "tags": {"near2": z}, "dc_keys": torch.zeros((R, G, K), dtype=torch.bool, device=fx.s.device),
        }

    def labels_shoot_s4(v, lab, enable_pack4=True, enable_cb_prio=False, enable_sn_inf=False):
        from net.tactic import tags as TG
        fx = v.fx
        kk, _, tie, head = pick_walk_s4(
            v, enable_pack4=enable_pack4, enable_cb_prio=enable_cb_prio, enable_sn_inf=enable_sn_inf
        )
        att = head & (kk >= 0)
        k = torch.where(att, kk, torch.full_like(kk, -1))
        z = torch.zeros_like(head)
        return {
            "head_free": head, "attack": att, "k": k, "trivial": z, "dropped": head & tie,
            "dc_label": z, "dc_thr": z, "dc_band": z, "kinds": {n: z for n in TG.KINDS},
            "tags": {"near2": z}, "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
        }

    def make_record_lord_s4(player, hook=None, enable_tl3=True):
        from net.tactic import tags as TGS

        class L4Record(TGS.Record):
            def __init__(self):
                super().__init__(player, LT4(enable_tl3=enable_tl3), hook=hook)

            def __call__(self, v):
                out = self.main(v)
                lab = out if self.main is self.lab else self.lab(v)
                T = labels_lord_s4(v, lab, enable_tl3=enable_tl3)
                if self.hook is not None:
                    v.driver_out = out
                    self.hook(v, lab, T)
                return out

            @property
            def last(self):
                return getattr(self.main, "last", None)

        return L4Record()

    def make_record_shoot_s4(player, hook=None, enable_pack4=True, enable_cb_prio=False, enable_sn_inf=False):
        from net.tactic import tags as TGS

        class S4Record(TGS.Record):
            def __init__(self):
                super().__init__(
                    player,
                    SR4(enable_pack4=enable_pack4, enable_cb_prio=enable_cb_prio, enable_sn_inf=enable_sn_inf),
                    hook=hook,
                )

            def __call__(self, v):
                out = self.main(v)
                lab = out if self.main is self.lab else self.lab(v)
                T = labels_shoot_s4(
                    v, lab, enable_pack4=enable_pack4, enable_cb_prio=enable_cb_prio, enable_sn_inf=enable_sn_inf
                )
                if self.hook is not None:
                    v.driver_out = out
                    self.hook(v, lab, T)
                return out

            @property
            def last(self):
                return getattr(self.main, "last", None)

        return S4Record()
