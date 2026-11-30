"""Operative O0-4 'Outranged Counter-Advance Under Unanswered Long-Range Fire':
stateless teacher (teach_o4), enemy_max_range / is_outranged helpers, mission/order/cand feature builders,
O4Side (extending O3Side with enemy_max_range & outranged_flag observations), and OpNet4 (extending OpNet3
with 2 zero-init mission cols + zero-init O4 residual head -> exact zero_diff == 0.0 from o0_3_v3/final.pt).

Pure-Python teacher and feature helpers are importable without torch for CPU host verification.
"""
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3

KIND_O4 = "operative_o4_v1"
CANDIDATES_O4 = O3.CANDIDATES_O3                # ("KEEP", "LS", "LM", "LR")
POINTERS_O4 = O3.POINTERS_O3                    # ("deploy", "L0", "LS", "LM", "LR")
ORDER_O2 = O3.ORDER_O2                          # 8
ORDER_O3 = O3.ORDER_O3                          # 9
ORDER_O4 = O3.ORDER_O3                          # 9
MISSION_O1 = O3.MISSION_O1                      # 2
MISSION_O2 = O3.MISSION_O2                      # 4
MISSION_O3 = O3.MISSION_O3                      # 5
MISSION_O4 = 7                                  # [...o3(5), enemy_max_range/500, outranged_flag]
CAND_O1 = O3.CAND_O1                            # 4
CAND_O2 = O3.CAND_O2                            # 5
CAND_O3 = O3.CAND_O3                            # 6
CAND_O4 = O3.CAND_O3                            # 6
PLACE_M = O3.PLACE_M

# O0-4 outranged thresholds
OUTRANGED_EN_MIN_M = 200.0
OUTRANGED_DIFF_M = 40.0
OUTRANGED_MARGIN_M = 60.0
OUTRANGED_BAT_MARGIN_M = 50.0
OUTRANGED_MIN_GAP_M = 100.0
OUTRANGED_BAT_MIN_M = 85.0
OUTRANGED_OWN_RS_MIN = 0.25

# Robust main-army closing & unanswered fire pressure thresholds (anti-single-unit-wiggle exploit)
MAIN_CLOSE_MS = 1.5
MAIN_CLOSE_GAP_M = 130.0
BATTERY_SHRINK_M = 8.0
OUTRANGED_EARLY_S = 20.0
OUTRANGED_PERSIST_S = 15.0
OUTRANGED_REISSUE_S = 20.0
OUTRANGED_COMMIT_BAT_M = 150.0

# Endgame ranged-only breakout & LM kite-reissue thresholds
ENDGAME_EN_RS_MIN = 0.65
ENDGAME_MIN_DIST_M = 60.0
LM_REISSUE_AGE_S = 30.0
LM_REISSUE_MOVE_M = 50.0
LM_REISSUE_GAP_M = 80.0

# Secondary artillery pressure exit from LR
ART_PRESSURE_AGE_S = 20.0
ART_PRESSURE_EN_MIN_M = 280.0
ART_PRESSURE_DIFF_M = 80.0

REASONS_O4 = O3.REASONS_O3 + (
    "outranged_lr",
    "outranged_ls",
    "outranged_lm",
    "outranged_art_assault",
)


# ------------------------------------------------------------------ torch-free range & predicate helpers

def enemy_max_range_keys(unit_keys):
    """MAX missile range (m) across enemy `unit_keys` (0.0 if enemy has no ranged/artillery units)."""
    rngs = [O3.unit_range_m(k) for k in unit_keys if O3.unit_range_m(k) > 0.0]
    return max(rngs) if rngs else 0.0


def enemy_max_range_card(card1, mask, raw1=None):
    """MAX missile range (m) across standing AMMO-BEARING enemy units in `mask` [N]
    using card col 29 (range_m / 500) and raw ammo (`ammo > 0` when `raw1` is given). Returns 0.0 if none."""
    if int(mask.sum().item()) <= 0:
        return 0.0
    rng_m = mask & (card1[0, :, 29] > 0.0)
    if raw1 is not None:
        from net.tactic import raw as TR
        rng_m = rng_m & (raw1[0, :, TR.I["ammo"]] > 0.0)
    if int(rng_m.sum().item()) <= 0:
        return 0.0
    return float(card1[0, rng_m, 29].max().item()) * 500.0


def enemy_army_mask(raw, card, b, fc, visible=False):
    """Standing non-lord enemy units (superset of fc['E'] so rear-line artillery split into another piece
    is still detected in 20v20 live battles, while remaining identical to fc['E'] on single-cluster scenes).
    Strictly applies alive & ~routing & ~lord (& vis when visible=True) to the ENTIRE union."""
    from net.tactic import raw as TR
    from net.tactic import side as TS
    I = TR.I
    S = raw[b]
    mem = fc["mem"]
    if not bool(mem.any()):
        return torch.zeros_like(fc["E"])
    own = int(round(float(S[mem.nonzero()[0, 0], I["side"]])))
    ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
    foe = (S[:, I["side"]].round().long() != own) & (S[:, I["side"]] > 0)
    lord = card[b, :, TS.LORD_CARD] > 0.5 if card is not None else torch.zeros_like(foe)
    valid = ok & ~lord
    if visible:
        valid = valid & (S[:, I["vis"]] > 0)
    return (fc["E"] | foe) & valid


def is_outranged(f):
    """True iff enemy has long-range (>=200m) ammo-bearing firepower exceeding our effective range by >=40m,
    and enemy battery reaches our main group while our shooters cannot answer.
    Uses robust `is_outranged_battery` (immune to stray-unit negative gap) when populated by `battery_facts`,
    falling back identically to scalar `gap` formula for pure-Python / legacy scene dicts."""
    if "is_outranged_battery" in f:
        return bool(f["is_outranged_battery"])
    en_rng = float(f.get("enemy_max_range", 0.0))
    own_rng = float(f.get("own_max_range", 0.0))
    gap = float(f.get("gap", 0.0))
    return (
        en_rng >= OUTRANGED_EN_MIN_M
        and en_rng >= own_rng + OUTRANGED_DIFF_M
        and gap <= en_rng + OUTRANGED_MARGIN_M
        and gap > max(own_rng, OUTRANGED_MIN_GAP_M)
    )


def lm_locked_o4(f, order=None, c=None):
    """O0-4 LM lock: matches O2.lm_locked identically on all O0-1..O0-3 and opening scenes, but unlocks cleanly
    when an active LM order is stale (>= 30s), out of melee (or <= 1 unit in melee during endgame_ranged_only),
    enemy kited > 50m from the LM zone, and either endgame_ranged_only or (is_outranged & d_battery > 80m) holds."""
    if not O2.lm_locked(f, order, c):
        return False
    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", ""))
    endgame = bool(f.get("endgame_ranged_only", False))
    single_melee_eg = endgame and int(f.get("own_melee_count", 99)) <= 1 and int(f.get("enemy_melee_count", 99)) <= 1
    if ptr != "LM" or (bool(f.get("melee", False)) and not single_melee_eg):
        return True
    sec = float(f.get("sec", 0.0))
    born = float(order["born"]) if order is not None else float(f.get("born", 0.0))
    order_age = float(f["order_age"]) if "order_age" in f else (sec - born)
    d_zone_lm = float(f.get("d_zone_lm", 0.0))
    eff_gap = float(f.get("effective_gap", f.get("gap", 0.0)))
    bat_far = is_outranged(f) and (eff_gap > LM_REISSUE_GAP_M)
    if order_age >= LM_REISSUE_AGE_S and d_zone_lm > LM_REISSUE_MOVE_M and (endgame or bat_far):
        return False
    return True


def enemy_genuinely_closing(f, c=None):
    """True iff the enemy's main line (not a single wiggling wolf/skirmisher!) is genuinely advancing into us:
      - When robust `e_close_main` (median closing velocity of visible standing non-fast, non-ranged enemies) is
        present AND we are under outranged battery fire (`is_outranged(f)`):
        True when `e_close_main >= 1.5 m/s` AND (`d_battery_shrinking` OR `gap < 130 m`),
        OR when enemy main line is already close (`gap < 80 m` & `e_close_main >= 1.0 m/s`),
        OR when both main line and battery are steadily advancing (`gap < 120 m` & `e_close_main >= 0.8 m/s` & `d_battery_shrinking`).
      - Otherwise falls back identically to single-unit `e_close_max >= comes_ms` for exact O0-1..O0-3 parity.
    """
    comes_ms = float(c["comes_ms"]) if c and "comes_ms" in c else O2.COMES_MS
    if is_outranged(f) and "e_close_main" in f:
        e_main = float(f["e_close_main"])
        bat_shr = bool(f.get("d_battery_shrinking", False))
        gap = float(f.get("gap", float("inf")))
        return (
            ((e_main >= MAIN_CLOSE_MS) and (bat_shr or gap < MAIN_CLOSE_GAP_M))
            or ((e_main >= 1.0) and (gap < 80.0))
            or ((e_main >= 0.8) and bat_shr and (gap < 120.0))
        )
    return float(f.get("e_close_max", 0.0)) >= comes_ms


def outranged_override(f, order=None, c=None, legal=None):
    """General Mid-Range Superiority / Outranged Counter-Advance alignment for live O0-4:
    When enemy dominates long-range (>=200m) while we cannot return fire (`is_outranged_battery`), enemy main line is
    NOT genuinely closing (`~enemy_genuinely_closing`), `~melee`, `~comer`, `sec >= 20s`, and `~lm_locked_o4`:
      - Advance the entire combined-arms box rigidly (`LR` into 0.85 * own_rng, or `LS`/`LM` if pure melee).
      - If `ptr == 'LR'` and `order_age >= 20s` while still outranged: commit `LM` (when `d_battery <= 150m` or under
        `>= 280m` artillery) or re-advance `LR` (if `d_battery > own_rng` and not `lr_same`).
    Returns ('LR' | 'LS' | 'LM' | None). Returns None immediately when not outranged (0% effect on O0-1..O0-3)."""
    if not bool(f.get("is_outranged_battery", False)):
        return None
    sec = float(f.get("sec", 0.0))
    if sec < OUTRANGED_EARLY_S:
        return None
    if bool(f.get("melee", False)) or bool(f.get("comer", False)):
        return None
    if enemy_genuinely_closing(f, c):
        return None
    if lm_locked_o4(f, order, c):
        return None

    leg = legal if legal is not None else legal_o4(f, order, c)
    ok_ls = bool(leg[CANDIDATES_O4.index("LS")])
    ok_lm = bool(leg[CANDIDATES_O4.index("LM")])
    ok_lr = bool(leg[CANDIDATES_O4.index("LR")])

    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", "deploy"))
    born = float(order["born"]) if order is not None else float(f.get("born", 0.0))
    order_age = float(f["order_age"]) if "order_age" in f else (sec - born)

    gap = float(f.get("gap", 0.0))
    d_bat = float(f.get("d_battery", float("inf")))
    eff_gap = float(f.get("effective_gap", gap))
    own_rs = float(f.get("own_ranged_share", 0.0))
    own_rng = float(f.get("own_max_range", 0.0))
    en_rng = float(f.get("enemy_max_range", 0.0))
    lr_same = bool(f.get("lr_same", False))
    ls_same = bool(f.get("ls_same", False))
    lm_same = bool(f.get("lm_same", False))
    outr_dur = float(f.get("outranged_dur_s", 0.0))

    # Arrived/persistent LR still under long-range fire (>= 20s): escalate to LM ONLY when we are actually stalled
    # at range under camping artillery (never mid-march `gap > 150m`, and never when enemy melee line is already
    # < 75m away about to hit our braced LR wall where our shooters should fire freely!).
    d_zone_c = float("inf")
    if order is not None and "zone" in order and "fc" in f and "C" in f["fc"]:
        _c0 = f["fc"]["C"]
        d_zone_c = math.hypot(float(order["zone"][0]) - float(_c0[0]), float(order["zone"][1]) - float(_c0[1]))
    arrived_lr = (gap <= OUTRANGED_COMMIT_BAT_M) or (d_zone_c <= 35.0)
    en_melee_n = int(f.get("enemy_melee_count", 99))
    stalled_at_range = (gap > 75.0) or (en_melee_n <= 2)
    e_still = float(f.get("e_close_main", 0.0)) < 0.8 and not bool(f.get("d_battery_shrinking", False))
    if ptr == "LR" and (order_age >= ART_PRESSURE_AGE_S or (lr_same and outr_dur >= OUTRANGED_REISSUE_S)):
        if arrived_lr and stalled_at_range and e_still and (
            (d_bat <= OUTRANGED_COMMIT_BAT_M)
            or (en_rng >= ART_PRESSURE_EN_MIN_M and en_rng >= own_rng + ART_PRESSURE_DIFF_M)
        ):
            if (not lm_same) and ok_lm:
                return "LM"
            return None
        # Only re-issue LR mid-march if our CURRENT LR zone no longer reaches the enemy battery (prevents
        # sideways zig-zag ping-pong while marching cohesively to an already-valid LR zone!).
        cur_zone_reaches_bat = False
        if order is not None and "zone" in order and f.get("battery_pos") is not None and own_rng > 0.0:
            _bx, _bz = f["battery_pos"]
            _d_zbat = math.hypot(float(order["zone"][0]) - float(_bx), float(order["zone"][1]) - float(_bz))
            if _d_zbat <= own_rng + 20.0:
                cur_zone_reaches_bat = True
        if (not lr_same) and (not cur_zone_reaches_bat) and (d_bat > own_rng) and ok_lr:
            return "LR"
        if arrived_lr and stalled_at_range and e_still and lr_same and (d_bat <= OUTRANGED_COMMIT_BAT_M) and (not lm_same) and ok_lm:
            return "LM"

    # Primary outranged counter-advance: close into mid-range firing box (LR) or standoff/assault (LS/LM).
    # From deploy, avoid jumping blindly off high ground on the very first tick when enemy artillery is still beyond
    # effective range (`d_bat > en_rng - 40m` & no unanswered fire pressure yet): wait 1 tick (15s) to confirm enemy
    # is actually camping (`unanswered_fire_pressure`) rather than marching full-speed into our prepared plateau!
    if (
        ptr == "deploy"
        and (not bool(f.get("unanswered_fire_pressure", False)))
        and math.isfinite(d_bat)
        and (d_bat > max(en_rng - 40.0, OUTRANGED_EN_MIN_M))
    ):
        return None
    if (own_rs >= OUTRANGED_OWN_RS_MIN) and (own_rng >= O3.LR_MIN_RANGE_M) and (eff_gap > O3.LR_RANGE_FRAC * own_rng):
        if (not lr_same) and ok_lr:
            return "LR"
        return None
    if eff_gap > O2.ASSAULT_RNG_GAP_M:
        if (not ls_same) and ok_ls:
            return "LS"
        return None
    if (not lm_same) and ok_lm:
        return "LM"
    return None


# ------------------------------------------------------------------ stateless teacher teach_o4

def teach_o4(f, order=None, c=None):
    """Stateless O0-4 operative teacher (exact 0% conflict with O0-1/O0-2/O0-3 on all non-outranged states):
      1. Common live gates: sec >= start_s, ~melee, ~comer, ~enemy_genuinely_closing, ~lm_locked_o4.
      2. Secondary O0-4 artillery pressure exit from LR (checked BEFORE LR keep so arrived LR vs rear WLC exits to LM):
           - if ptr == 'LR' & order_age >= 20s & en_rng >= 280m & en_rng >= own_rng + 80m & gap <= 140m & ~lm_same:
               'LM' ('outranged_art_assault')
      3. O0-4 outranged counter-advance (BEFORE att != 1 check — works in BOTH defend & attack!):
           - if is_outranged(f):
               * if own_rs >= 0.25 and own_rng >= 70m and eff_gap > 0.85 * own_rng:
                   'LR' ('outranged_lr') if ~lr_same else KEEP (hold active LR march)
               * elif eff_gap > 140m:
                   'LS' ('outranged_ls') if ~ls_same else KEEP (hold active LS march)
               * elif ~lm_same:
                   'LM' ('outranged_lm')
               * else: KEEP
      4. Endgame ranged-only breakout (post-contact, ~melee, enemy_ranged_share_all >= 0.65, enemy ranged outside our fire):
           - if endgame_ranged_only and ~lm_same -> 'LM' ('outranged_lm')
      5. Fallback: delegate identically to O3.teach_o3(f, order, c).
    Returns (pointer | None, reason_str).
    """
    start_s = float(c["start_s"]) if c and "start_s" in c else O2.START_S

    sec = float(f["sec"])
    if sec < start_s:
        return None, "early"
    if bool(f["melee"]):
        return None, "melee"
    if bool(f["comer"]):
        return None, "comer"
    if enemy_genuinely_closing(f, c):
        return None, "comes"
    if lm_locked_o4(f, order, c):
        return None, "keep"

    gap = float(f["gap"])
    eff_gap = float(f.get("effective_gap", gap))
    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", "deploy"))
    born = float(order["born"]) if order is not None else float(f.get("born", 0.0))
    order_age = float(f["order_age"]) if "order_age" in f else (sec - born)

    own_rs = float(f.get("own_ranged_share", 0.0))
    own_rng = float(f.get("own_max_range", 0.0))
    en_rng = float(f.get("enemy_max_range", 0.0))
    ls_same = bool(f.get("ls_same", False))
    lm_same = bool(f.get("lm_same", False))
    lr_same = bool(f.get("lr_same", False))

    # Secondary O0-4 artillery pressure exit from LR: don't camp on LR trading HP vs 280m+ artillery forever
    if (
        ptr == "LR"
        and order_age >= ART_PRESSURE_AGE_S
        and en_rng >= ART_PRESSURE_EN_MIN_M
        and en_rng >= own_rng + ART_PRESSURE_DIFF_M
        and gap <= O2.ASSAULT_RNG_GAP_M
        and not lm_same
    ):
        return "LM", "outranged_art_assault"

    # Endgame ranged-only breakout: main-line melee ended, enemy melee wiped (>=65% ranged), enemy outside our fire
    if bool(f.get("endgame_ranged_only", False)):
        if not lm_same:
            return "LM", "outranged_lm"
        return None, "keep"

    # Primary O0-4 override: counter-advance under unanswered long-range fire (both att=0 and att=1)
    if is_outranged(f):
        if (own_rs >= OUTRANGED_OWN_RS_MIN) and (own_rng >= O3.LR_MIN_RANGE_M) and (eff_gap > O3.LR_RANGE_FRAC * own_rng):
            if not lr_same:
                return "LR", "outranged_lr"
            return None, "keep"
        if eff_gap > O2.ASSAULT_RNG_GAP_M:
            if not ls_same:
                return "LS", "outranged_ls"
            return None, "keep"
        if not lm_same:
            return "LM", "outranged_lm"
        return None, "keep"

    return O3.teach_o3(f, order, c)


def label_idx_o4(ptr):
    if ptr is None:
        return 0
    return CANDIDATES_O4.index(ptr)


def mission_feats_o4(f, sec):
    """[7]: cols 0:5 match mission_feats_o3 bit-for-bit;
    col 5 = min(enemy_max_range / 500.0, 2.0), col 6 = 1.0 iff (is_outranged(f) or endgame_ranged_only) else 0.0."""
    base = O3.mission_feats_o3(f, sec)
    if "enemy_ranged_share_all" in f:
        base[3] = max(base[3], float(f["enemy_ranged_share_all"]))
    outr = is_outranged(f) or bool(f.get("endgame_ranged_only", False))
    en_r = float(f.get("enemy_max_range", 0.0))
    if bool(f.get("endgame_ranged_only", False)) and en_r < 200.0:
        en_r = max(en_r, 250.0)
    return base + [
        min(en_r / 500.0, 2.0),
        1.0 if outr else 0.0,
    ]


def legal_o4(f, order=None, c=None):
    """[4] bool: KEEP, LS, LM, LR legality matching O3.legal_o3 and teach_o4.
    On endgame_ranged_only (enemy melee wiped >=65% ranged after main-line contact), mask LS/LR so
    breakout commits cleanly to LM assault (never camping on LR vs kiting snipers/artillery)."""
    locked = lm_locked_o4(f, order, c)
    endgame = bool(f.get("endgame_ranged_only", False))
    has_rng = (float(f.get("own_max_range", 0.0)) >= O3.LR_MIN_RANGE_M) and (not endgame)
    return [
        True,
        (not endgame) and (not bool(f.get("ls_same", False))) and (not locked),
        (not bool(f.get("lm_same", False))) and (not locked),
        has_rng and (not bool(f.get("lr_same", False))) and (not locked),
    ]


def table_o4():
    """Unit-test table for teach_o4 (O0-1/O0-2/O0-3 parity + all O0-4 causes, twins, and edge cases)."""
    base_f = {
        "att": 0, "sec": 60.0, "melee": False, "comer": False, "e_close_max": 0.0,
        "gap": 250.0, "ls_same": False, "lm_same": False, "lr_same": False,
        "own_ranged_share": 0.0, "enemy_ranged_share": 0.0,
        "own_max_range": 0.0, "enemy_max_range": 0.0,
    }
    dep = {"ptr": "deploy", "born": 0.0}
    ls_old = {"ptr": "LS", "born": 30.0}
    lr_old = {"ptr": "LR", "born": 30.0}
    lr_fresh = {"ptr": "LR", "born": 50.0}
    lm_ord = {"ptr": "LM", "born": 45.0}

    cases = [
        # O0-1 / O0-2 / O0-3 parity (enemy_max_range == 0 or <= 160m)
        ("O0-1 parity: att=1 far gap -> LS", {"att": 1}, dep, "LS"),
        ("O0-1 parity: att=0 no art -> KEEP", {"att": 0, "enemy_max_range": 145.0}, dep, None),
        ("O0-2a parity: att=1 hold after LS -> LM", {"att": 1, "gap": 55.0}, ls_old, "LM"),
        ("O0-2b parity: att=1 enemy rng sup <=140m -> LM",
         {"att": 1, "gap": 115.0, "enemy_ranged_share": 0.5, "enemy_max_range": 145.0}, dep, "LM"),
        ("O0-3 parity: att=1 own rng sup -> LR",
         {"att": 1, "gap": 220.0, "own_ranged_share": 0.5, "own_max_range": 145.0}, dep, "LR"),
        # O0-4 causes
        ("O4_DEF_LR: att=0 Empire mixed (0.4, 145m) vs Skaven WLC (430m) at 260m -> LR",
         {"att": 0, "gap": 260.0, "own_ranged_share": 0.4, "own_max_range": 145.0, "enemy_max_range": 430.0},
         dep, "LR"),
        ("O4_DEF_LR active march: already on LR (lr_same=True) at 210m -> KEEP (no LS flip-flop!)",
         {"att": 0, "gap": 210.0, "own_ranged_share": 0.4, "own_max_range": 145.0, "enemy_max_range": 430.0,
          "lr_same": True}, lr_old, None),
        ("O4_DEF_LS: att=0 pure melee vs Jezzails (275m) at 240m -> LS",
         {"att": 0, "gap": 240.0, "own_ranged_share": 0.0, "own_max_range": 0.0, "enemy_max_range": 275.0},
         dep, "LS"),
        ("O4_DEF_LS active march: already on LS (ls_same=True) at 200m -> KEEP",
         {"att": 0, "gap": 200.0, "own_ranged_share": 0.0, "own_max_range": 0.0, "enemy_max_range": 275.0,
          "ls_same": True}, ls_old, None),
        ("O4_DEF_LM: att=0 pure melee vs WLC (430m) at 125m -> LM",
         {"att": 0, "gap": 125.0, "own_ranged_share": 0.0, "own_max_range": 0.0, "enemy_max_range": 430.0},
         dep, "LM"),
        ("O4_ATT_LR: att=1 mixed (0.35, 145m) vs WLC (430m) at 280m -> LR",
         {"att": 1, "gap": 280.0, "own_ranged_share": 0.35, "enemy_ranged_share": 0.35,
          "own_max_range": 145.0, "enemy_max_range": 430.0}, dep, "LR"),
        ("O4_LR_ART_LM: att=0 on LR >=20s at 120m vs WLC (430m) -> LM",
         {"att": 0, "gap": 120.0, "own_ranged_share": 0.4, "own_max_range": 145.0, "enemy_max_range": 430.0},
         lr_old, "LM"),
        ("O4_LR_ART_LM fresh LR (<20s) at 120m -> KEEP",
         {"att": 0, "gap": 120.0, "own_ranged_share": 0.4, "own_max_range": 145.0, "enemy_max_range": 430.0},
         lr_fresh, None),
        # O0-4 quiet twins
        ("O4N_DEF_NO_ART: att=0 enemy crossbowmen (160m) at 240m -> KEEP",
         {"att": 0, "gap": 240.0, "own_ranged_share": 0.3, "own_max_range": 145.0, "enemy_max_range": 160.0},
         dep, None),
        ("O4N_DEF_EMPTY_AMMO: att=0 enemy WLC ammo==0 (en_rng=0) -> KEEP",
         {"att": 0, "gap": 260.0, "own_ranged_share": 0.3, "own_max_range": 145.0, "enemy_max_range": 0.0},
         dep, None),
        ("O4N_DEF_OUT_OF_RANGE: att=0 enemy Jezzails (275m) at 380m (> 335m) -> KEEP",
         {"att": 0, "gap": 380.0, "own_ranged_share": 0.3, "own_max_range": 145.0, "enemy_max_range": 275.0},
         dep, None),
        ("O4N_COME: att=0 enemy WLC (430m) but enemy closing (2.2 m/s) -> KEEP",
         {"att": 0, "gap": 240.0, "e_close_max": 2.2, "own_ranged_share": 0.3, "own_max_range": 145.0,
          "enemy_max_range": 430.0}, dep, None),
        ("O4N_IN_OWN_RNG: att=0 already at 120m <= own_rng (145m) in deploy -> KEEP",
         {"att": 0, "gap": 120.0, "own_ranged_share": 0.4, "own_max_range": 145.0, "enemy_max_range": 430.0},
         dep, None),
        ("O4N_MATCHED_RNG: att=0 both have Jezzails (275m vs 275m) -> KEEP",
         {"att": 0, "gap": 290.0, "own_ranged_share": 0.3, "own_max_range": 275.0, "enemy_max_range": 275.0},
         dep, None),
        ("O4N_LM_LOCKED: already on LM at 80m -> KEEP",
         {"att": 0, "gap": 80.0, "enemy_max_range": 430.0, "lm_same": True}, lm_ord, None),
        ("O4N_EARLY: t=15s -> KEEP",
         {"att": 0, "sec": 15.0, "gap": 240.0, "enemy_max_range": 430.0}, dep, None),
        ("O4N_MELEE: already in melee -> KEEP",
         {"att": 0, "melee": True, "gap": 240.0, "enemy_max_range": 430.0}, dep, None),
    ]
    out = []
    for name, df, od, want in cases:
        f = {**base_f, **df, "ptr": od["ptr"]}
        got, why = teach_o4(f, od)
        assert got == want, f"{name}: got={got} ({why}), want={want}"
        leg = legal_o4(f, od)
        assert leg[label_idx_o4(got)], f"{name}: teacher {got} illegal under legal_o4={leg}!"
        out.append((name, want, got, why))
    return out


# ------------------------------------------------------------------ PyTorch network & live observer

if torch is not None:

    def _fc_for_target(raw, b, fc, E_mask):
        """Build an outlier-proof facts dict `fc_bat` using median G0 position -> trimmed target cluster `E_mask`
        for computing clean LM/LR/LS zones when a stray unit corrupted `fc['gap']` or enemy battery kited.
        Excludes isolated enemy outliers behind our line (`a_E < -120m`) and uses 20th-percentile (instead of
        raw min) for `e_front_E` / `e_cmin_E` so scattered stragglers can NEVER drag LR backwards into a map corner!"""
        from net.operative import opside as OPS
        from net.tactic import raw as TR
        I = TR.I
        S = raw[b]
        mem = fc["mem"]
        if not bool(mem.any()) or not bool(E_mask.any()):
            return fc
        x, z = S[:, I["x"]].float(), S[:, I["z"]].float()
        C_med = torch.stack([x[mem].median(), z[mem].median()])
        Ec0 = torch.stack([x[E_mask].median(), z[E_mask].median()])
        d0 = Ec0 - C_med
        dist0 = max(float(torch.sqrt((d0 ** 2).sum()).item()), 1e-6)
        ux0, uz0 = float(d0[0].item()) / dist0, float(d0[1].item()) / dist0
        a_E0 = (x - Ec0[0]) * ux0 + (z - Ec0[1]) * uz0
        # Trim isolated enemy outliers behind our line (a_E < -120m) if main enemy cluster remains
        E_trim = E_mask & (a_E0 >= -120.0)
        if not bool(E_trim.any()):
            E_trim = E_mask

        Ec = torch.stack([x[E_trim].median(), z[E_trim].median()])
        d = Ec - C_med
        dist = max(float(torch.sqrt((d ** 2).sum()).item()), 1e-6)
        ux, uz = float(d[0].item()) / dist, float(d[1].item()) / dist
        h = math.degrees(math.atan2(ux, uz)) % 360.0
        along = (x - C_med[0]) * ux + (z - C_med[1]) * uz
        fr, dp, bb = S[:, I["front"]].float(), S[:, I["depth"]].float(), S[:, I["b"]].float()
        ext = OPS.extent(fr, dp, bb, ux, uz)
        a_E = (x - Ec[0]) * ux + (z - Ec[1]) * uz

        n_e = int(E_trim.sum().item())
        if n_e >= 3:
            e_front = float(torch.quantile((along - ext)[E_trim], 0.20).item())
            e_cmin = float(torch.quantile(along[E_trim], 0.20).item())
            e_front_E = float(torch.quantile((a_E - ext)[E_trim], 0.20).item())
            e_cmin_E = float(torch.quantile(a_E[E_trim], 0.20).item())
        else:
            e_front = float((along - ext)[E_trim].min().item())
            e_cmin = float(along[E_trim].min().item())
            e_front_E = float((a_E - ext)[E_trim].min().item())
            e_cmin_E = float(a_E[E_trim].min().item())

        our_front = float((along + ext)[mem].max().item())
        out = dict(fc)
        out.update(
            C=C_med, u=(ux, uz), h=h, E=E_trim,
            e_front=e_front, e_cmin=e_cmin, gap=e_front - our_front,
            Ec=(float(Ec[0].item()), float(Ec[1].item())),
            e_front_E=e_front_E,
            e_cmin_E=e_cmin_E,
            along=along,
        )
        return out


    def battery_facts(side, raw, card, b, fc, visible=False, had_contact=False, own_rng=0.0):
        """Robust battery-distance & endgame ranged-only breakout facts (immune to negative stray-unit `fc['gap']`):
          - `d_battery`: Euclidean distance from median of standing ammo-bearing shooters (or median G0 infantry)
            to the nearest actively outranging visible ammo-bearing enemy battery (`en_rng >= 200m`).
          - `is_outranged_battery`: True iff an enemy battery reaches our main group (`min(d_inf, d_ref) <= r_j + margin`)
            while exceeding `own_rng + 40m` and sitting beyond our return-fire range (`d_ref > ret_thr`).
          - `endgame_ranged_only`: True iff main line has already experienced contact (`had_contact`), is now out of
            melee, visible standing enemies are `>= 65%` ammo-bearing ranged, and enemy ranged sits beyond return-fire
            range (`> max(own_rng - 10m, 60m)`).
        """
        from net.tactic import raw as TR
        I = TR.I
        S = raw[b]
        mem = fc["mem"]
        x, z = S[:, I["x"]].float(), S[:, I["z"]].float()
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        en_all = enemy_army_mask(raw, card, b, fc, visible=visible)
        en_rng_col = card[b, :, 29].float() * 500.0
        en_ammo = S[:, I["ammo"]].float() > 0.0
        en_ranged_mask = en_all & (en_rng_col > 0.0) & en_ammo
        en_long_mask = en_all & (en_rng_col >= OUTRANGED_EN_MIN_M) & en_ammo

        g0_x = float(x[mem].median().item()) if bool(mem.any()) else float(fc["C"][0])
        g0_z = float(z[mem].median().item()) if bool(mem.any()) else float(fc["C"][1])
        has_ranged_grp = getattr(side, "ranged", None) is not None
        if has_ranged_grp:
            sh_ok = side.ranged[b] & ok & (S[:, I["ammo"]].float() > 0.0)
        else:
            sh_ok = mem & (card[b, :, 29].float() > 0.0) & (S[:, I["ammo"]].float() > 0.0)
        if bool(sh_ok.any()):
            ref_x = float(x[sh_ok].median().item())
            ref_z = float(z[sh_ok].median().item())
        else:
            ref_x, ref_z = g0_x, g0_z

        ret_thr = max(float(own_rng) - 10.0, OUTRANGED_BAT_MIN_M) if has_ranged_grp else max(float(own_rng), OUTRANGED_MIN_GAP_M)
        env_margin = OUTRANGED_BAT_MARGIN_M if has_ranged_grp else OUTRANGED_MARGIN_M

        outr_cands = []
        all_long = []
        for j in en_long_mask.nonzero()[:, 0].tolist():
            r_j = float(en_rng_col[j].item())
            jx, jz = float(x[j].item()), float(z[j].item())
            d_ref = math.hypot(jx - ref_x, jz - ref_z)
            d_inf = math.hypot(jx - g0_x, jz - g0_z)
            all_long.append((d_ref, r_j, j, jx, jz))
            if (
                r_j >= OUTRANGED_EN_MIN_M
                and r_j >= float(own_rng) + OUTRANGED_DIFF_M
                and min(d_inf, d_ref) <= r_j + env_margin
                and d_ref > ret_thr
            ):
                outr_cands.append((d_ref, r_j, j, jx, jz))

        if outr_cands:
            outr_cands.sort(key=lambda t: t[0])
            d_bat, bat_rng, bat_slot, bx, bz = outr_cands[0]
            is_outr_bat = True
            bat_pos = (bx, bz)
        elif all_long:
            all_long.sort(key=lambda t: t[0])
            d_bat, bat_rng, bat_slot, bx, bz = all_long[0]
            is_outr_bat = False
            bat_pos = (bx, bz)
        else:
            d_bat, bat_rng, bat_slot, is_outr_bat, bat_pos = float("inf"), 0.0, -1, False, None

        en_total = int(en_all.sum().item())
        en_is_ranged_type = en_rng_col > 0.0
        # Honest fog-of-war denominator: enemies that duck behind a ridge or into a forest (alive=1, vis=0)
        # have NOT been killed/routed! Count all alive non-lord enemies unless visibly routing/shattered so
        # hidden melee ambushes can never inflate enemy_ranged_share_all and trigger a premature LM charge!
        en_all_unseen_safe = enemy_army_mask(raw, card, b, fc, visible=False)
        en_honest_alive = en_all_unseen_safe & ~((S[:, I["vis"]] > 0) & ((S[:, I["r"]] > 0) | (S[:, I["s"]] > 0)))
        en_denom = max(en_total, int(en_honest_alive.sum().item()))
        own_melee_count = int((mem & (S[:, I["m"]].float() > 0.0)).sum().item())
        enemy_melee_count = int((en_honest_alive & ~en_is_ranged_type).sum().item())
        en_rs_all = float(en_ranged_mask.sum().item()) / float(en_denom) if en_denom > 0 else 0.0
        en_rs_type = float((en_all & en_is_ranged_type).sum().item()) / float(en_denom) if en_denom > 0 else 0.0
        if bool(en_ranged_mask.any()):
            d_any_ranged = min(
                math.hypot(float(x[j].item()) - ref_x, float(z[j].item()) - ref_z)
                for j in en_ranged_mask.nonzero()[:, 0].tolist()
            )
        else:
            d_any_ranged = float("inf")

        endgame_thr = max(float(own_rng) - 10.0, ENDGAME_MIN_DIST_M) if float(own_rng) >= O3.LR_MIN_RANGE_M else ENDGAME_MIN_DIST_M
        endgame_melee_ok = (not bool(fc["melee"])) or (own_melee_count <= 1 and enemy_melee_count <= 2)
        endgame_ranged_dom = (
            (en_rs_all >= ENDGAME_EN_RS_MIN)
            or (en_rs_type >= ENDGAME_EN_RS_MIN and en_rs_all >= 0.45)
            or (is_outr_bat and enemy_melee_count <= 2)
        )
        endgame_ro = (
            bool(had_contact)
            and endgame_melee_ok
            and endgame_ranged_dom
            and bool(en_ranged_mask.any())
            and (d_any_ranged > endgame_thr)
        )
        eff_gap = d_bat if is_outr_bat else (d_any_ranged if endgame_ro else float(fc["gap"]))

        # Robust main-army closing speed (median over visible standing non-fast, non-ranged enemies; fallback all visible)
        vx_c, vz_c = S[:, I["vx"]].float(), S[:, I["vz"]].float()
        tx_c, tz_c = g0_x - x, g0_z - z
        tn_c = torch.sqrt(tx_c * tx_c + tz_c * tz_c).clamp(min=1e-6)
        close_c = (vx_c * tx_c + vz_c * tz_c) / tn_c
        en_fast = card[b, :, 5].float() >= (6.5 / 10.0) - 1e-4
        en_main = en_all & ~en_fast & ~en_is_ranged_type
        if bool(en_main.any()):
            e_close_main = float(close_c[en_main].median().item())
        elif bool(en_all.any()):
            e_close_main = float(close_c[en_all].median().item())
        else:
            e_close_main = 0.0

        # Own army standing HP & shooter ammo/firing telemetry for unanswered fire pressure tracking
        own_side_val = int(round(float(S[mem.nonzero()[0, 0], I["side"]]))) if bool(mem.any()) else 1
        own_standing = (S[:, I["side"]].round().long() == own_side_val) & ok
        own_hp_sum = float(S[own_standing, I["hp"]].float().sum().item()) if bool(own_standing.any()) else 0.0
        own_ammo_sum = float(S[sh_ok, I["ammo"]].float().sum().item()) if bool(sh_ok.any()) else 0.0
        any_own_firing = bool((sh_ok & (S[:, I["fire"]].float() > 0.0)).any()) if bool(sh_ok.any()) else False

        return {
            "d_battery": d_bat,
            "battery_range": bat_rng,
            "battery_slot": bat_slot,
            "battery_pos": bat_pos,
            "is_outranged_battery": is_outr_bat,
            "d_any_ranged": d_any_ranged,
            "enemy_ranged_share_all": en_rs_all,
            "own_melee_count": own_melee_count,
            "enemy_melee_count": enemy_melee_count,
            "endgame_ranged_only": endgame_ro,
            "effective_gap": eff_gap,
            "e_close_main": e_close_main,
            "own_hp_sum": own_hp_sum,
            "own_ammo_sum": own_ammo_sum,
            "any_own_firing": any_own_firing,
            "en_all": en_all,
            "en_ranged_mask": en_ranged_mask,
        }


    def enrich_facts_o4(level, side, raw, card, b, f):
        """Enrich lines.Level.facts dict `f` with O0-2 + O0-3 + O0-4 + robust battery/endgame breakout fields."""
        f4 = O3.enrich_facts_o3(level, side, raw, card, b, f)
        fc = f4["fc"]
        vis = getattr(level, "visible", False)
        B_n = max(int(getattr(level, "B", b + 1)), b + 1)
        if not hasattr(level, "had_contact"):
            level.had_contact = [False] * B_n
        if bool(fc["melee"]):
            level.had_contact[b] = True
        had_contact = bool(level.had_contact[b]) or bool(getattr(level, "contact", [False] * B_n)[b])
        en_mask = enemy_army_mask(raw, card, b, fc, visible=vis)
        f4["enemy_max_range"] = enemy_max_range_card(card[b:b + 1], en_mask, raw1=raw[b:b + 1])

        bf = battery_facts(side, raw, card, b, fc, visible=vis, had_contact=had_contact, own_rng=f4["own_max_range"])
        f4.update({k: v for k, v in bf.items() if k not in ("en_all", "en_ranged_mask")})
        f4["_en_ranged_mask"] = bf["en_ranged_mask"]
        if bool(bf["en_all"].any()):
            f4["enemy_ranged_share"] = float(bf["enemy_ranged_share_all"])

        # Per-battle battery closing & unanswered fire pressure tracking (idempotent on repeated calls at same sec)
        for attr, init_val in (
            ("_o4_last_sec", None),
            ("_o4_prev_dbat", float("inf")),
            ("_o4_cur_dbat", float("inf")),
            ("_o4_outr_since", None),
            ("_o4_hp_start", None),
            ("_o4_prev_hp", None),
            ("_o4_cur_hp", None),
            ("_o4_prev_ammo", None),
            ("_o4_cur_ammo", None),
        ):
            if not hasattr(level, attr):
                setattr(level, attr, [init_val] * B_n)
        sec_now = float(f4.get("sec", 0.0))
        d_bat = float(bf["d_battery"])
        hp_now = float(bf["own_hp_sum"])
        ammo_now = float(bf["own_ammo_sum"])
        last_s = level._o4_last_sec[b]
        if last_s is None:
            level._o4_last_sec[b] = sec_now
            level._o4_prev_dbat[b] = d_bat
            level._o4_cur_dbat[b] = d_bat
            level._o4_outr_since[b] = sec_now if bf["is_outranged_battery"] else None
            level._o4_hp_start[b] = hp_now
            level._o4_prev_hp[b] = hp_now
            level._o4_cur_hp[b] = hp_now
            level._o4_prev_ammo[b] = ammo_now
            level._o4_cur_ammo[b] = ammo_now
        elif sec_now > last_s + 1e-6:
            level._o4_last_sec[b] = sec_now
            level._o4_prev_dbat[b] = level._o4_cur_dbat[b]
            level._o4_cur_dbat[b] = d_bat
            if bf["is_outranged_battery"]:
                if level._o4_outr_since[b] is None:
                    level._o4_outr_since[b] = sec_now
            else:
                level._o4_outr_since[b] = None
            level._o4_prev_hp[b] = level._o4_cur_hp[b]
            level._o4_cur_hp[b] = hp_now
            level._o4_prev_ammo[b] = level._o4_cur_ammo[b]
            level._o4_cur_ammo[b] = ammo_now

        prev_dbat = float(level._o4_prev_dbat[b])
        d_bat_delta = (d_bat - prev_dbat) if (math.isfinite(d_bat) and math.isfinite(prev_dbat)) else 0.0
        d_bat_shrinking = math.isfinite(d_bat) and math.isfinite(prev_dbat) and ((prev_dbat - d_bat) >= BATTERY_SHRINK_M)
        outr_since = level._o4_outr_since[b]
        outr_dur = (sec_now - float(outr_since)) if (bf["is_outranged_battery"] and outr_since is not None) else 0.0
        hp_start = float(level._o4_hp_start[b] or 0.0)
        prev_hp = float(level._o4_prev_hp[b] or 0.0)
        prev_ammo = float(level._o4_prev_ammo[b] or 0.0)
        hp_drop_start = (hp_start - hp_now) / max(hp_start, 1e-6) if hp_start > 0.0 else 0.0
        hp_drop_tick = (prev_hp - hp_now) / max(prev_hp, 1e-6) if prev_hp > 0.0 else 0.0
        own_fired = bool(bf["any_own_firing"]) or ((prev_ammo - ammo_now) > 0.01)
        en_rng = float(f4["enemy_max_range"])
        own_rng = float(f4["own_max_range"])
        unanswered_fire = (not bool(fc["melee"])) and (
            ((hp_drop_start >= 0.02 or hp_drop_tick >= 0.015) and not own_fired)
            or (
                bool(bf["is_outranged_battery"])
                and math.isfinite(d_bat)
                and (d_bat <= en_rng + 40.0)
                and (d_bat > max(own_rng - 10.0, OUTRANGED_BAT_MIN_M))
                and (outr_dur >= OUTRANGED_PERSIST_S)
            )
        )
        f4["d_battery_delta"] = d_bat_delta
        f4["d_battery_shrinking"] = d_bat_shrinking
        f4["outranged_dur_s"] = outr_dur
        f4["unanswered_fire_pressure"] = unanswered_fire
        f4["enemy_genuinely_closing"] = enemy_genuinely_closing(f4, level.c)

        # Compute clean battery/endgame-targeted zones when stray-unit negative gap or endgame breakout applies
        o = level.order[b]
        same_m = float(level.c.get("same_line_m", O2.SAME_LINE_M))
        need_retarget = bf["endgame_ranged_only"] or (
            bf["is_outranged_battery"]
            and (float(fc["gap"]) < 40.0 or (had_contact and bf["battery_slot"] >= 0 and not bool(fc["E"][bf["battery_slot"]])))
        )
        if need_retarget:
            e_tgt = bf["en_ranged_mask"] if (bf["endgame_ranged_only"] and bool(bf["en_ranged_mask"].any())) else bf["en_all"]
            if bool(e_tgt.any()):
                fc_bat = _fc_for_target(raw, b, fc, e_tgt)
                g = level.geo
                g.blocked = level.blocked[b]
                g.nav = level.nav[b] if hasattr(level, "nav") else None
                lm_b = g._line(side, fc_bat, b, 0.0, mode="LM")
                ls_b = g._line(side, fc_bat, b, float(level.c["standoff_m"]), mode="LS")
                lr_b = g._line(side, fc_bat, b, float(f4["lr_gap"]), mode="LR", own_rng=f4["own_max_range"])
                f4["fc"] = fc_bat
                f4["lm"] = lm_b
                f4["ls"] = ls_b
                f4["lr"] = lr_b
                f4["lm_same"] = (o["ptr"] == "LM") and (math.hypot(o["zone"][0] - lm_b[0], o["zone"][1] - lm_b[1]) <= same_m)
                f4["ls_same"] = (o["ptr"] == "LS") and (math.hypot(o["zone"][0] - ls_b[0], o["zone"][1] - ls_b[1]) <= same_m)
                f4["lr_same"] = (o["ptr"] == "LR") and (math.hypot(o["zone"][0] - lr_b[0], o["zone"][1] - lr_b[1]) <= same_m)

        f4["d_zone_lm"] = math.hypot(o["zone"][0] - f4["lm"][0], o["zone"][1] - f4["lm"][1])
        return f4


    def observe_o4(raw1, card1, f4, order, sec, axes):
        """Build OpNet4 observation dict from enriched O0-4 facts `f4`.
        On endgame_ranged_only (enemy melee wiped <= 1, >= 65% ranged), pass the FREE standing G0 infantry and the
        surviving ranged enemy cluster so 1 stray melee contact does not trigger OpNet4's melee-hold reflex."""
        from net.operative import heads as HD
        from net.tactic import raw as TR
        fc = f4["fc"]
        C = (float(fc["C"][0]), float(fc["C"][1]))
        mem_obs = fc["mem"]
        e_obs = fc["E"]
        if bool(f4.get("endgame_ranged_only", False)):
            free_mem = mem_obs & ~(raw1[0, :, TR.I["m"]] > 0)
            if bool(free_mem.any()):
                mem_obs = free_mem
            er = f4.get("_en_ranged_mask")
            if er is not None and bool(er.any()):
                e_obs = er
        o = HD.inputs_of(raw1, card1, mem_obs, e_obs, order["zone"], sec, axes)
        dev = raw1.device
        o["order"] = torch.tensor(O3.order_feats_o3(order, C, f4["ls"], sec), dtype=torch.float32, device=dev)
        o["mission"] = torch.tensor(mission_feats_o4(f4, sec), dtype=torch.float32, device=dev)
        o["cand"] = torch.tensor(O3.cand_feats_o3(order, C, f4["ls"], f4["lm"], f4["lr"]), dtype=torch.float32, device=dev)
        o["legal"] = torch.tensor(legal_o4(f4, order), dtype=torch.bool, device=dev)
        return o


    class OpNet4(nn.Module):
        """Extends OpNet3 with 2 zero-init mission inputs (enemy_max_range/500, outranged_flag)
        and a zero-init outranged residual MLP (o4_1/o4_2) scoring all 4 candidates (KEEP/LS/LM/LR).
        Loads bit-for-bit identically (max_diff == 0.0) from weights/operative/o0_3_v3/final.pt!
        """

        def __init__(self, card=True):
            super().__init__()
            from net.operative import cfg
            from net.operative import gframe as GF
            from net.operative import groups as GR
            from net.operative import heads as HD
            from net.tactic import cfg as tcfg
            from net.tactic import decide as DC
            from net.tactic import net as NT

            W = HD._w()
            self.W = W
            c = cfg()["council_extra"]
            self.analysis = NT.UnitAnalysis()
            A = int(tcfg()["analysis"]["out"])
            self.record = nn.Linear(A + 3 + len(GF.COLS), W)
            self.group = nn.Linear(W + GR.NUMBERS, W)
            self.enemy = nn.Linear(W, W)
            self.order = nn.Linear(ORDER_O4, W)
            self.mission = nn.Linear(MISSION_O4, W)
            self.council = DC.Council()
            h = int(c["hidden"])
            self.s1 = nn.Linear(2 * W + CAND_O4, h)
            self.s2 = nn.Linear(h, 1)
            self.use_pick = True
            self.pick = nn.Linear(2 * W, 4)
            res_in = 2 * W + ORDER_O4 + MISSION_O4 + CAND_O4
            self.lm1 = nn.Linear(res_in, h)
            self.lm2 = nn.Linear(h, 1)
            self.lr1 = nn.Linear(res_in, h)
            self.lr2 = nn.Linear(h, 1)
            self.o4_1 = nn.Linear(res_in, h)
            self.o4_2 = nn.Linear(h, 1)
            with torch.no_grad():
                for m in (self.s2, self.pick, self.lm2, self.lr2, self.o4_2):
                    m.weight.zero_()
                    m.bias.zero_()
            self.keep_bias = nn.Parameter(torch.tensor(float(c["keep_bias"])))
            if card:
                ck = torch.load(DC.CARD_CKPT, map_location="cpu", weights_only=False)
                self.analysis.load_state_dict(ck["analysis"])
            for p in self.analysis.parameters():
                p.requires_grad_(False)

        @torch.no_grad()
        def load_from_o3(self, o3_net):
            """Copy OpNet3 weights bit-for-bit; exact zero on mission cols 5:7 and o4_2 readout."""
            self.analysis.load_state_dict(o3_net.analysis.state_dict())
            self.record.load_state_dict(o3_net.record.state_dict())
            self.group.load_state_dict(o3_net.group.state_dict())
            self.enemy.load_state_dict(o3_net.enemy.state_dict())
            self.order.load_state_dict(o3_net.order.state_dict())
            self.council.load_state_dict(o3_net.council.state_dict())
            self.s1.load_state_dict(o3_net.s1.state_dict())
            self.s2.load_state_dict(o3_net.s2.state_dict())
            self.pick.load_state_dict(o3_net.pick.state_dict())
            self.keep_bias.copy_(o3_net.keep_bias)

            self.mission.weight[:, :MISSION_O3].copy_(o3_net.mission.weight)
            self.mission.weight[:, MISSION_O3:].zero_()
            self.mission.bias.copy_(o3_net.mission.bias)

            # Copy lm1 & lr1 slice-by-slice matching [2*W | order(9) | mission(5+2) | cand(6)]
            W2 = 2 * self.W
            m_off = W2 + ORDER_O4
            c_off_old = m_off + MISSION_O3
            c_off_new = m_off + MISSION_O4
            for dst, src in ((self.lm1, o3_net.lm1), (self.lr1, o3_net.lr1)):
                dst.weight.zero_()
                dst.weight[:, :m_off + MISSION_O3].copy_(src.weight[:, :m_off + MISSION_O3])
                dst.weight[:, c_off_new:c_off_new + CAND_O4].copy_(src.weight[:, c_off_old:c_off_old + CAND_O3])
                dst.bias.copy_(src.bias)
            self.lm2.load_state_dict(o3_net.lm2.state_dict())
            self.lr2.load_state_dict(o3_net.lr2.state_dict())

            self.o4_2.weight.zero_()
            self.o4_2.bias.zero_()
            for p in self.analysis.parameters():
                p.requires_grad_(False)
            return self

        @classmethod
        def from_parent_ckpt(cls, path, device="cpu"):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            kind = ck.get("kind")
            if kind == KIND_O4:
                return restore_o4(path, device=device)
            if kind == O3.KIND_O3:
                o3_net, ck = O3.restore_o3(path, device="cpu")
                return cls(card=False).load_from_o3(o3_net).to(device), ck
            o3_net, ck = O3.OpNet3.from_parent_ckpt(path, device="cpu")
            return cls(card=False).load_from_o3(o3_net).to(device), ck

        def forward(self, x):
            from net.unit.net import NEG
            mask = x["mask"]
            zero = torch.zeros((), device=mask.device)
            cards = self.analysis(x["rows"], mask)
            rec = torch.where(mask[..., None], F.relu(self.record(torch.cat([cards, x["place"], x["gframe"]], -1))), zero)

            def mean(sel):
                w = (sel & mask).float()
                return (rec * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)

            g = F.relu(self.group(torch.cat([mean(x["members"]), x["tokens"]], -1)))
            e = F.relu(self.enemy(mean(x["targets"])))
            o_lin = (
                F.linear(x["order"][:, :ORDER_O2].contiguous(), self.order.weight[:, :ORDER_O2].contiguous(), self.order.bias)
                + F.linear(x["order"][:, ORDER_O2:].contiguous(), self.order.weight[:, ORDER_O2:].contiguous())
            )
            o = F.relu(o_lin)
            s = (
                F.linear(x["mission"][:, :MISSION_O1].contiguous(), self.mission.weight[:, :MISSION_O1].contiguous(), self.mission.bias)
                + F.linear(x["mission"][:, MISSION_O1:MISSION_O2].contiguous(), self.mission.weight[:, MISSION_O1:MISSION_O2].contiguous())
                + F.linear(x["mission"][:, MISSION_O2:MISSION_O3].contiguous(), self.mission.weight[:, MISSION_O2:MISSION_O3].contiguous())
                + F.linear(x["mission"][:, MISSION_O3:].contiguous(), self.mission.weight[:, MISSION_O3:].contiguous())
            )
            M = mask.shape[0]
            seq = torch.cat([rec, g[:, None], e[:, None], o[:, None]], 1)
            mm = torch.cat([mask, torch.ones((M, 3), dtype=torch.bool, device=mask.device)], 1)
            after, sm = self.council(seq, s, mm)
            oa = after[:, -1]
            cand = x["cand"]
            Cn = cand.shape[1]
            sm_e = sm[:, None].expand(M, Cn, sm.shape[-1])
            oa_e = oa[:, None].expand(M, Cn, oa.shape[-1])
            o1_in = 2 * self.W + CAND_O1
            o2_in = 2 * self.W + CAND_O2
            z_o1 = torch.cat([sm_e, oa_e, cand[..., :CAND_O1]], -1)
            h_s1 = (
                F.linear(z_o1, self.s1.weight[:, :o1_in].contiguous(), self.s1.bias)
                + F.linear(cand[..., CAND_O1:CAND_O2].contiguous(), self.s1.weight[:, o1_in:o2_in].contiguous())
                + F.linear(cand[..., CAND_O2:].contiguous(), self.s1.weight[:, o2_in:].contiguous())
            )
            logit = self.s2(F.relu(h_s1))[..., 0]
            type_oh = torch.stack([cand[..., 0], cand[..., 1], cand[..., 4], cand[..., 5]], -1)
            sm_oa = torch.cat([sm, oa], -1)
            pk = torch.cat([
                F.linear(sm_oa, self.pick.weight[:2].contiguous(), self.pick.bias[:2].contiguous()),
                F.linear(sm_oa, self.pick.weight[2:3].contiguous(), self.pick.bias[2:3].contiguous()),
                F.linear(sm_oa, self.pick.weight[3:4].contiguous(), self.pick.bias[3:4].contiguous()),
            ], -1)
            logit = logit + (pk[:, None, :] * type_oh).sum(-1)

            W2 = 2 * self.W
            o_e = x["order"][:, None].expand(M, Cn, ORDER_O4)
            m_e = x["mission"][:, None].expand(M, Cn, MISSION_O4)
            m_off = W2 + ORDER_O4
            c_off = m_off + MISSION_O4

            # Exact O3-parity split for lm1
            res_lm_o2 = torch.cat([sm_e, oa_e, o_e[..., :ORDER_O2], m_e[..., :MISSION_O2], cand[..., :CAND_O2]], -1)
            res_lm_o3 = torch.cat([o_e[..., ORDER_O2:], m_e[..., MISSION_O2:MISSION_O3], cand[..., CAND_O2:]], -1)
            res_m_o4 = m_e[..., MISSION_O3:]
            w_lm_o2 = torch.cat([
                self.lm1.weight[:, :W2 + ORDER_O2],
                self.lm1.weight[:, m_off:m_off + MISSION_O2],
                self.lm1.weight[:, c_off:c_off + CAND_O2],
            ], -1)
            w_lm_o3 = torch.cat([
                self.lm1.weight[:, W2 + ORDER_O2:m_off],
                self.lm1.weight[:, m_off + MISSION_O2:m_off + MISSION_O3],
                self.lm1.weight[:, c_off + CAND_O2:],
            ], -1)
            w_lm_o4 = self.lm1.weight[:, m_off + MISSION_O3:c_off]
            h_lm = (
                F.linear(res_lm_o2, w_lm_o2, self.lm1.bias)
                + F.linear(res_lm_o3, w_lm_o3)
                + F.linear(res_m_o4, w_lm_o4)
            )
            logit = logit + self.lm2(F.relu(h_lm))[..., 0] * cand[..., 4]

            # Exact O3-parity split for lr1
            res_lr_o3 = torch.cat([sm_e, oa_e, o_e, m_e[..., :MISSION_O3], cand], -1)
            w_lr_o3 = torch.cat([
                self.lr1.weight[:, :m_off + MISSION_O3],
                self.lr1.weight[:, c_off:],
            ], -1)
            w_lr_o4 = self.lr1.weight[:, m_off + MISSION_O3:c_off]
            h_lr = F.linear(res_lr_o3, w_lr_o3, self.lr1.bias) + F.linear(res_m_o4, w_lr_o4)
            logit = logit + self.lr2(F.relu(h_lr))[..., 0] * cand[..., 5]

            # Dedicated O0-4 residual across all 4 candidates (zero-init o4_2 -> 0.0 at init)
            res_full = torch.cat([sm_e, oa_e, o_e, m_e, cand], -1)
            logit = logit + self.o4_2(F.relu(self.o4_1(res_full)))[..., 0]

            logit = logit + F.one_hot(torch.zeros((), dtype=torch.long, device=mask.device), Cn).float() * self.keep_bias
            return torch.where(x["legal"], logit, torch.full_like(logit, NEG))


    class NetPlayerO4:
        """Greedy operative player on OpNet4; returns None (KEEP), 'LS', 'LM', or 'LR'."""
        name = "NET_O4"
        wants_view = True

        def __init__(self, net):
            self.net = net.eval()

        def __call__(self, f, order, c=None, obs=None, b=None):
            from net.operative import heads as HD
            with torch.no_grad():
                lg = self.net(HD.stack([obs]))[0]
            k = int(lg.argmax())
            return None if k == 0 else CANDIDATES_O4[k]


    class TeachO4Player:
        name = "TEACH_O4"
        wants_view = False

        def __call__(self, f, order, c=None):
            return teach_o4(f, order, c)[0]


    from net.operative import exam_o1 as _EX1

    class O4Side(O3.O3Side):
        """Live operative side for O0-4 (supports KEEP, LS, LM, LR + enemy_max_range & outranged counter-advance)."""

        def tick(self, st, raw):
            from net.operative import heads as HD
            super(_EX1.O1Side, self).tick(st, raw)
            live = ~st.done
            if not bool(live.any()):
                return
            sec = int(round(float(st.t.float()[live].max())))
            c = self.c
            if sec < int(c["start_s"]) or (sec - int(c["start_s"])) % int(c["decide_s"]) or sec >= int(c["limit_s"]):
                return
            card = self.setup.card
            for b in range(st.B):
                if bool(st.done[b]):
                    continue
                f = self.level.facts(self.wrap, raw, card, b, sec)
                if f is None:
                    continue
                f4 = enrich_facts_o4(self.level, self.wrap, raw, card, b, f)
                order = self.level.order[b]
                lab, why = teach_o4(f4, order, c)
                obs = None
                if self.view:
                    if b not in self.axes_b:
                        self.axes_b[b] = HD.axes_of(raw[b:b + 1], self.bounds)
                    obs = observe_o4(raw[b:b + 1], card[b:b + 1], f4, order, sec, self.axes_b[b])
                ptr = self.op(f4, order, c, obs=obs, b=b) if getattr(self.op, "wants_view", False) else self.op(f4, order, c)
                masked = ptr is not None and f4["melee"]
                if masked:
                    ptr = None
                    self.n_masked[b] += 1
                if ptr is not None:
                    self.level.apply(self.wrap, raw, b, ptr, f4, self.units, sec)
                    self.n_change[b] += 1
                    self.moved_t[b] = True
                # Combined-arms LM shooter escort: keep Group 2 shooters advancing behind infantry even during melee!
                cur_ord = self.level.order[b]
                if cur_ord is not None and cur_ord.get("ptr") == "LM":
                    self.level.geo.blocked = self.level.blocked[b]
                    self.level.geo.follow_ranged_on_lm(
                        self.wrap, raw, card, b, self.units,
                        own_rng=float(f4.get("own_max_range", 0.0)),
                        visible=self.level.visible,
                    )
                if self.lord_mode != "group":
                    lp = self.level.lord(self.wrap, raw, b, f4)
                    if lp is not None:
                        self.lord_new[b] = lp
                self.ticks.append([b, sec, int(lab is not None), -1 if ptr is None else POINTERS_O4.index(ptr),
                                   REASONS_O4.index(why), int(masked), round(f4["gap"], 2), round(f4["e_close_max"], 3)]
                                  + [round(float(x), 4) for x in f["row"]])


    def save_o4(path, net, extra=None):
        import os
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with open(tmp, "wb") as fh:
            torch.save({"kind": KIND_O4, "net": net.state_dict(), **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


    def restore_o4(path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != KIND_O4:
            raise ValueError(f"not a {KIND_O4} checkpoint: {path}")
        net = OpNet4(card=False).to(device)
        net.load_state_dict(ck["net"])
        for p in net.analysis.parameters():
            p.requires_grad_(False)
        return net, ck
