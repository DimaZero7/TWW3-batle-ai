"""Operative O0-3 'Ranged Standoff (LR) Under Own Ranged Superiority':
stateless teacher (teach_o3), own_max_range helpers, candidate/mission/order feature builders,
O3Side (extending O1Side with LR + LM + ranged-share/range observations), and OpNet3 (extending
OpNet1/OpNet2 with 0-init inputs and LR candidate -> exact zero_diff == 0.0 from BOTH o0_1 and o0_2).

Pure-Python/numpy teacher and feature helpers are importable without torch for CPU host verification.
"""
import math
from functools import lru_cache

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

from net.cards import passport as PP
from net.operative import o2_assault as O2

KIND_O3 = "operative_o3_v1"
CANDIDATES_O3 = ("KEEP", "LS", "LM", "LR")
POINTERS_O3 = ("deploy", "L0", "LS", "LM", "LR")
ORDER_O2 = 8
ORDER_O3 = 9            # [p_deploy, p_L0, p_LS, p_LM, d_zone_C, d_zone_ls, d_goal_C, age, p_LR]
MISSION_O1 = 2
MISSION_O2 = 4
MISSION_O3 = 5          # [att, min(sec/600, 2.0), own_ranged_share, enemy_ranged_share, own_max_range/500]
CAND_O1 = 4
CAND_O2 = 5
CAND_O3 = 6             # [is_KEEP, is_LS, d_C, d_zone, is_LM, is_LR]
PLACE_M = O2.PLACE_M

LR_RANGE_FRAC = 0.85
LR_MIN_RANGE_M = 70.0
LR_RNG_MARGIN = O2.ASSAULT_RNG_MARGIN

REASONS_O3 = (
    "advance", "assault_hold", "assault_ranged", "standoff_ranged",
    "role", "early", "melee", "comer", "comes", "keep",
)


# ------------------------------------------------------------------ torch-free passport helpers

@lru_cache(maxsize=512)
def unit_range_m(key):
    """Missile range in meters for unit key (0.0 if non-ranged)."""
    p = PP.load().get(key) or {}
    m = p.get("missile") or {}
    return float(m.get("range_m") or 0.0)


def own_eff_range_keys(unit_keys):
    """Effective missile range (m): MIN range across own ranged units (0.0 if no ranged units).
    Using min (not max) guarantees ALL own shooters can fire at 0.85 * R instead of halting out of range
    for shorter-range shooters because of a single long-range Jezzail."""
    rngs = [unit_range_m(k) for k in unit_keys if unit_range_m(k) > 0.0]
    return min(rngs) if rngs else 0.0


own_max_range_keys = own_eff_range_keys


def own_eff_range_card(card1, mask, raw1=None):
    """Effective missile range (m): MIN range across standing AMMO-BEARING shooters in `mask` [N]
    using card col 29 (range_m / 500) and raw ammo (`am > 0` when `raw1` is given). Returns 0.0 if none."""
    if int(mask.sum().item()) <= 0:
        return 0.0
    rng_m = mask & (card1[0, :, 29] > 0.0)
    if raw1 is not None:
        from net.tactic import raw as TR
        rng_m = rng_m & (raw1[0, :, TR.I["ammo"]] > 0.0)
    if int(rng_m.sum().item()) <= 0:
        return 0.0
    return float(card1[0, rng_m, 29].min().item()) * 500.0


own_max_range_card = own_eff_range_card


# ------------------------------------------------------------------ stateless teacher teach_o3

def teach_o3(f, order=None, c=None):
    """Stateless O0-3 operative teacher (0.0% conflict with O0-1 advance.teach AND O0-2 teach_o2):
      1. Common gates: att == 1, sec >= start_s, ~melee, ~comer, e_close_max < comes_ms.
      2. Unified LM transition: shared `O2.lm_locked(f, order, c)` (locked while on LM & gap <= far_gap_m;
         unlocks cleanly if enemy withdraws past far_gap_m).
      3. O0-2b (enemy ranged superiority): enemy_rs > own_rs + 0.15 & gap <= 140 m & ~lm_same & ~locked -> 'LM'.
      4. O0-3 ammo-exit: if currently on LR (`ptr == 'LR'`) and no ammo-bearing shooters remain (`own_rng < 70m`),
         exit LR immediately -> 'LS' (if gap > 100m) else 'LM' (never stall with 0 shots!).
      5. O0-3 (own ranged superiority standoff): own_rs > enemy_rs + 0.15 & own_rng >= 70 m & ~locked:
           - if (gap > 0.85 * own_rng or ptr == 'LS') & ~lr_same -> 'LR' ('standoff_ranged')
           - else -> None ('keep': already in standoff range; never walk shooters into melee LS!)
      6. O0-1 (standoff advance): gap > 100 m & ~ls_same & ~locked -> 'LS'.
      7. O0-2a (passive holder after LS): ptr == 'LS' & gap <= 100 m & order_age >= 20 s & ~lm_same & ~locked -> 'LM'.
      8. Else None ('KEEP').
    Returns (pointer | None, reason_str).
    """
    start_s = float(c["start_s"]) if c and "start_s" in c else O2.START_S
    comes_ms = float(c["comes_ms"]) if c and "comes_ms" in c else O2.COMES_MS
    far_gap_m = float(c["far_gap_m"]) if c and "far_gap_m" in c else O2.FAR_GAP_M

    if int(f["att"]) != 1:
        return None, "role"
    sec = float(f["sec"])
    if sec < start_s:
        return None, "early"
    if bool(f["melee"]):
        return None, "melee"
    if bool(f["comer"]):
        return None, "comer"
    if float(f["e_close_max"]) >= comes_ms:
        return None, "comes"

    gap = float(f["gap"])
    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", "deploy"))
    born = float(order["born"]) if order is not None else float(f.get("born", 0.0))
    order_age = float(f["order_age"]) if "order_age" in f else (sec - born)

    own_rs = float(f.get("own_ranged_share", 0.0))
    en_rs = float(f.get("enemy_ranged_share", 0.0))
    own_rng = float(f.get("own_max_range", 0.0))
    ls_same = bool(f.get("ls_same", False))
    lm_same = bool(f.get("lm_same", False))
    lr_same = bool(f.get("lr_same", False))
    locked = O2.lm_locked(f, order, c)
    if locked:
        return None, "keep"

    # O0-2b: enemy ranged superiority within 140 m -> close in directly with LM
    if (en_rs > own_rs + O2.ASSAULT_RNG_MARGIN) and (gap <= O2.ASSAULT_RNG_GAP_M) and (not lm_same):
        return "LM", "assault_ranged"

    # O0-3 ammo-loss auto-exit: on LR with no ammo-bearing shooters left -> close in!
    if (ptr == "LR") and (own_rng < LR_MIN_RANGE_M):
        if (gap > far_gap_m) and (not ls_same):
            return "LS", "advance"
        if not lm_same:
            return "LM", "assault_hold"
        return None, "keep"

    # O0-3: own ranged superiority -> halt at 0.85 * own_eff_range (LR) instead of LS (45 m)
    if (own_rs > en_rs + LR_RNG_MARGIN) and (own_rng >= LR_MIN_RANGE_M):
        if ((gap > LR_RANGE_FRAC * own_rng) or (ptr == "LS")) and (not lr_same):
            return "LR", "standoff_ranged"
        return None, "keep"

    # O0-1: advance to standoff line LS when gap > 100 m
    if (gap > far_gap_m) and (not ls_same):
        return "LS", "advance"

    # O0-2a: passive holder after LS -> close in with LM
    if (ptr == "LS") and (gap <= O2.ASSAULT_HOLD_GAP_M) and (order_age >= O2.ASSAULT_HOLD_AGE_S) and (not lm_same):
        return "LM", "assault_hold"

    return None, "keep"


def label_idx_o3(ptr):
    if ptr is None:
        return 0
    return CANDIDATES_O3.index(ptr)


def order_feats_o3(order, C, ls_zone, sec):
    """[9]: cols 0:8 match heads.order_feats bit-for-bit; col 8 = 1.0 iff ptr == 'LR'."""
    k = PLACE_M
    pt = [0.0] * 4
    p = str(order["ptr"])
    if p in O2.POINTERS:
        pt[O2.POINTERS.index(p)] = 1.0
    zx, zz = float(order["zone"][0]), float(order["zone"][1])
    cx, cz = float(C[0]), float(C[1])
    return pt + [
        math.hypot(zx - cx, zz - cz) / k,
        math.hypot(zx - float(ls_zone[0]), zz - float(ls_zone[1])) / k,
        math.hypot(cx - float(order["goal"][0]), cz - float(order["goal"][1])) / k,
        min((float(sec) - float(order["born"])) / 60.0, 5.0),
        1.0 if p == "LR" else 0.0,
    ]


def cand_feats_o3(order, C, ls_zone, lm_zone, lr_zone):
    """[4, 6]: KEEP, LS, LM, LR with cols 0:4 matching OpNet1, cols 0:5 matching OpNet2, col 5 = is_LR."""
    k = PLACE_M
    zx, zz = float(order["zone"][0]), float(order["zone"][1])
    cx, cz = float(C[0]), float(C[1])
    return [
        [1.0, 0.0, math.hypot(zx - cx, zz - cz) / k, 0.0, 0.0, 0.0],
        [0.0, 1.0, math.hypot(float(ls_zone[0]) - cx, float(ls_zone[1]) - cz) / k,
         math.hypot(float(ls_zone[0]) - zx, float(ls_zone[1]) - zz) / k, 0.0, 0.0],
        [0.0, 0.0, math.hypot(float(lm_zone[0]) - cx, float(lm_zone[1]) - cz) / k,
         math.hypot(float(lm_zone[0]) - zx, float(lm_zone[1]) - zz) / k, 1.0, 0.0],
        [0.0, 0.0, math.hypot(float(lr_zone[0]) - cx, float(lr_zone[1]) - cz) / k,
         math.hypot(float(lr_zone[0]) - zx, float(lr_zone[1]) - zz) / k, 0.0, 1.0],
    ]


def legal_o3(f, c=None):
    """[4] bool: KEEP always legal; shares O2.lm_locked with teach_o3 so teacher output is ALWAYS legal!
    LR legal only when own_eff_range >= 70 m, ~lr_same, and ~locked."""
    locked = O2.lm_locked(f, None, c)
    has_rng = float(f.get("own_max_range", 0.0)) >= LR_MIN_RANGE_M
    return [
        True,
        (not bool(f.get("ls_same", False))) and (not locked),
        (not bool(f.get("lm_same", False))) and (not locked),
        has_rng and (not bool(f.get("lr_same", False))) and (not locked),
    ]


def mission_feats_o3(f, sec):
    """[5]: [att, min(sec/600, 2.0), own_ranged_share, enemy_ranged_share, own_max_range / 500.0]."""
    return [
        float(f["att"]),
        min(float(sec) / 600.0, 2.0),
        float(f.get("own_ranged_share", 0.0)),
        float(f.get("enemy_ranged_share", 0.0)),
        min(float(f.get("own_max_range", 0.0)) / 500.0, 2.0),
    ]


def table_o3():
    """Unit-test table for teach_o3 (0-conflict on O0-1 & O0-2 + all O0-3 causes & quiet twins)."""
    base_f = {
        "att": 1, "sec": 60.0, "melee": False, "comer": False, "e_close_max": 0.0,
        "gap": 250.0, "ls_same": False, "lm_same": False, "lr_same": False,
        "own_ranged_share": 0.0, "enemy_ranged_share": 0.0, "own_max_range": 0.0,
    }
    dep = {"ptr": "deploy", "born": 0.0}
    ls_old = {"ptr": "LS", "born": 30.0}
    lr_ord = {"ptr": "LR", "born": 30.0}
    lm_ord = {"ptr": "LM", "born": 45.0}

    cases = [
        # O0-1 parity
        ("O0-1 melee far gap -> LS", {}, dep, "LS"),
        ("O0-1 def -> KEEP", {"att": 0}, dep, None),
        ("O0-1 enemy coming -> KEEP", {"e_close_max": 1.3}, dep, None),
        # O0-2 parity
        ("O0-2a hold after LS -> LM", {"gap": 55.0}, ls_old, "LM"),
        ("O0-2b enemy rng sup -> LM", {"gap": 115.0, "enemy_ranged_share": 0.5}, dep, "LM"),
        ("O0-2 twin our rng close 85m (< 0.85*160=136m) -> KEEP",
         {"gap": 85.0, "own_ranged_share": 0.5, "enemy_ranged_share": 0.0, "own_max_range": 160.0}, dep, None),
        # O0-3 causes (LR)
        ("O0-3 cause: own rng 0.5 vs 0.0, rng=160m, gap=220m (> 136m) -> LR",
         {"gap": 220.0, "own_ranged_share": 0.5, "enemy_ranged_share": 0.0, "own_max_range": 160.0}, dep, "LR"),
        ("O0-3 cause: own rng 0.6 vs 0.2, rng=275m, gap=310m (> 233.75m) -> LR",
         {"gap": 310.0, "own_ranged_share": 0.6, "enemy_ranged_share": 0.2, "own_max_range": 275.0}, dep, "LR"),
        # O0-3 quiet twins
        ("O0-3 twin def: att=0 -> KEEP",
         {"att": 0, "gap": 220.0, "own_ranged_share": 0.5, "own_max_range": 160.0}, dep, None),
        ("O0-3 twin come: e_close=1.4 -> KEEP",
         {"e_close_max": 1.4, "gap": 220.0, "own_ranged_share": 0.5, "own_max_range": 160.0}, dep, None),
        ("O0-3 twin already within 0.85*R: gap=130m <= 136m -> KEEP",
         {"gap": 130.0, "own_ranged_share": 0.5, "own_max_range": 160.0}, dep, None),
        ("O0-3 twin already LR: lr_same=True -> KEEP",
         {"gap": 220.0, "own_ranged_share": 0.5, "own_max_range": 160.0, "lr_same": True}, lr_ord, None),
        ("O0-3 twin balanced rng: own 0.4 vs enemy 0.4, gap=220m -> LS",
         {"gap": 220.0, "own_ranged_share": 0.4, "enemy_ranged_share": 0.4, "own_max_range": 160.0}, dep, "LS"),
        ("O0-3 twin already LM within assault range: ptr=LM, gap=75m -> KEEP",
         {"gap": 75.0, "own_ranged_share": 0.5, "own_max_range": 160.0, "lm_same": True}, lm_ord, None),
        ("O0-3 LM enemy withdrew far (gap=220m, own rng sup) -> LR unlocked",
         {"gap": 220.0, "own_ranged_share": 0.5, "own_max_range": 160.0, "lm_same": False}, lm_ord, "LR"),
        ("O0-3 active LS walk with own rng sup -> LR halt (never walk shooters into 45m!)",
         {"gap": 115.0, "own_ranged_share": 0.5, "own_max_range": 160.0, "lr_same": False}, ls_old, "LR"),
        ("O0-3 ammo-depleted on LR at gap=130m -> LS exit",
         {"gap": 130.0, "own_ranged_share": 0.0, "own_max_range": 0.0, "lr_same": False}, lr_ord, "LS"),
        ("O0-3 ammo-depleted on LR at gap=85m -> LM exit",
         {"gap": 85.0, "own_ranged_share": 0.0, "own_max_range": 0.0, "lr_same": False}, lr_ord, "LM"),
    ]
    out = []
    for name, df, od, want in cases:
        f = {**base_f, **df, "ptr": od["ptr"]}
        got, why = teach_o3(f, od)
        assert got == want, f"{name}: got={got} ({why}), want={want}"
        leg = legal_o3(f)
        assert leg[label_idx_o3(got)], f"{name}: teacher {got} illegal under legal_o3={leg}!"
        out.append((name, want, got, why))
    return out


# ------------------------------------------------------------------ PyTorch network & live observer

if torch is not None:

    def enrich_facts_o3(level, side, raw, card, b, f):
        """Enrich lines.Level.facts dict `f` with O0-2 + O0-3 fields (lm, lr, ammo-bearing own_eff_range, ranged shares).
        When combined-arms ranged group 2 (`side.ranged`) is active, subtracts the actual infantry-front-to-shooters-median
        offset (clamped to [0, 70] m) from `LR_RANGE_FRAC * own_rng` (floor standoff_m=45m) so our SHOOTERS actually
        arrive inside firing range instead of halting 70-100m out of range behind the infantry line."""
        from net.tactic import raw as TR
        f3 = O2.enrich_facts_o2(level, side, raw, card, b, f)
        fc = f["fc"]
        g = level.geo
        g.blocked = level.blocked[b]
        g.nav = level.nav[b] if hasattr(level, "nav") else None
        own_all = O2.own_army_mask(side, raw, b, fc)
        own_rng = own_eff_range_card(card[b:b + 1], own_all, raw1=raw[b:b + 1])
        standoff_m = float(level.c["standoff_m"])
        shooter_offset_m = 0.0
        if getattr(side, "ranged", None) is not None and own_rng >= LR_MIN_RANGE_M:
            I = TR.I
            S = raw[b]
            sh_ok = side.ranged[b] & (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0) & (S[:, I["ammo"]] > 0)
            if bool(sh_ok.any()) and bool(fc["mem"].any()):
                our_front = float(fc["e_front"] - fc["gap"])
                sh_med = float(fc["along"][sh_ok].median().item())
                shooter_offset_m = max(0.0, min(70.0, our_front - sh_med))
        lr_gap = max(LR_RANGE_FRAC * own_rng - shooter_offset_m, standoff_m) if own_rng >= LR_MIN_RANGE_M else standoff_m
        lr = g._line(side, fc, b, lr_gap, mode="LR", own_rng=own_rng)
        o = level.order[b]
        d_olr = math.hypot(o["zone"][0] - lr[0], o["zone"][1] - lr[1])
        same_m = float(level.c.get("same_line_m", O2.SAME_LINE_M))
        f3["own_max_range"] = own_rng
        f3["shooter_offset_m"] = shooter_offset_m
        f3["lr_gap"] = lr_gap
        f3["lr"] = lr
        f3["lr_same"] = (o["ptr"] == "LR") and (d_olr <= same_m)
        return f3


    def observe_o3(raw1, card1, f3, order, sec, axes):
        """Build OpNet3 observation dict from enriched O0-3 facts `f3`."""
        from net.operative import heads as HD
        fc = f3["fc"]
        C = (float(fc["C"][0]), float(fc["C"][1]))
        o = HD.inputs_of(raw1, card1, fc["mem"], fc["E"], order["zone"], sec, axes)
        dev = raw1.device
        o["order"] = torch.tensor(order_feats_o3(order, C, f3["ls"], sec), dtype=torch.float32, device=dev)
        o["mission"] = torch.tensor(mission_feats_o3(f3, sec), dtype=torch.float32, device=dev)
        o["cand"] = torch.tensor(cand_feats_o3(order, C, f3["ls"], f3["lm"], f3["lr"]), dtype=torch.float32, device=dev)
        o["legal"] = torch.tensor(legal_o3(f3), dtype=torch.bool, device=dev)
        return o


    class OpNet3(nn.Module):
        """Extends OpNet2 with 0-init LR inputs & candidate:
          - order Linear(8 -> W) -> Linear(9 -> W), col 8 (is_ptr_LR) zero-init
          - mission Linear(4 -> W) -> Linear(5 -> W), col 4 (own_max_range/500) zero-init
          - s1 Linear(2*W + 5 -> h) -> Linear(2*W + 6 -> h), col 2*W+5 (is_LR) zero-init
          - pick Linear(2*W -> 3) -> Linear(2*W -> 4), row 3 (LR) zero-init
          - dedicated zero-init LR residual MLP gated by is_LR = cand[..., 5]
        Loads bit-for-bit identically (zero_diff == 0.0) from BOTH weights/operative/o0_1/final.pt
        AND weights/operative/o0_2/final.pt!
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
            self.order = nn.Linear(ORDER_O3, W)
            self.mission = nn.Linear(MISSION_O3, W)
            self.council = DC.Council()
            h = int(c["hidden"])
            self.s1 = nn.Linear(2 * W + CAND_O3, h)
            self.s2 = nn.Linear(h, 1)
            self.use_pick = True
            self.pick = nn.Linear(2 * W, 4)         # KEEP, LS, LM, LR
            res_in = 2 * W + ORDER_O3 + MISSION_O3 + CAND_O3
            self.lm1 = nn.Linear(res_in, h)
            self.lm2 = nn.Linear(h, 1)
            self.lr1 = nn.Linear(res_in, h)
            self.lr2 = nn.Linear(h, 1)
            with torch.no_grad():
                for m in (self.s2, self.pick, self.lm2, self.lr2):
                    m.weight.zero_()
                    m.bias.zero_()
            self.keep_bias = nn.Parameter(torch.tensor(float(c["keep_bias"])))
            if card:
                ck = torch.load(DC.CARD_CKPT, map_location="cpu", weights_only=False)
                self.analysis.load_state_dict(ck["analysis"])
            for p in self.analysis.parameters():
                p.requires_grad_(False)

        @torch.no_grad()
        def load_from_o1(self, o1_net):
            """Copy OpNet1 weights bit-for-bit; exact zero on all O0-2/O0-3 extension cols & readouts."""
            self.analysis.load_state_dict(o1_net.analysis.state_dict())
            self.record.load_state_dict(o1_net.record.state_dict())
            self.group.load_state_dict(o1_net.group.state_dict())
            self.enemy.load_state_dict(o1_net.enemy.state_dict())
            self.council.load_state_dict(o1_net.council.state_dict())
            self.s2.load_state_dict(o1_net.s2.state_dict())
            self.keep_bias.copy_(o1_net.keep_bias)

            self.order.weight[:, :ORDER_O2].copy_(o1_net.order.weight)
            self.order.weight[:, ORDER_O2:].zero_()
            self.order.bias.copy_(o1_net.order.bias)

            self.mission.weight[:, :MISSION_O1].copy_(o1_net.mission.weight)
            self.mission.weight[:, MISSION_O1:].zero_()
            self.mission.bias.copy_(o1_net.mission.bias)

            old_s1 = 2 * self.W + CAND_O1
            self.s1.weight[:, :old_s1].copy_(o1_net.s1.weight)
            self.s1.weight[:, old_s1:].zero_()
            self.s1.bias.copy_(o1_net.s1.bias)

            self.pick.weight.zero_()
            self.pick.bias.zero_()
            if getattr(o1_net, "use_pick", False):
                self.pick.weight[:2].copy_(o1_net.pick.weight)
                self.pick.bias[:2].copy_(o1_net.pick.bias)

            self.lm2.weight.zero_()
            self.lm2.bias.zero_()
            self.lr2.weight.zero_()
            self.lr2.bias.zero_()
            for p in self.analysis.parameters():
                p.requires_grad_(False)
            return self

        @torch.no_grad()
        def load_from_o2(self, o2_net):
            """Copy OpNet2 weights bit-for-bit; exact zero on all O0-3 LR extension cols & lr2 readout."""
            self.analysis.load_state_dict(o2_net.analysis.state_dict())
            self.record.load_state_dict(o2_net.record.state_dict())
            self.group.load_state_dict(o2_net.group.state_dict())
            self.enemy.load_state_dict(o2_net.enemy.state_dict())
            self.council.load_state_dict(o2_net.council.state_dict())
            self.s2.load_state_dict(o2_net.s2.state_dict())
            self.keep_bias.copy_(o2_net.keep_bias)

            self.order.weight[:, :ORDER_O2].copy_(o2_net.order.weight)
            self.order.weight[:, ORDER_O2:].zero_()
            self.order.bias.copy_(o2_net.order.bias)

            self.mission.weight[:, :MISSION_O2].copy_(o2_net.mission.weight)
            self.mission.weight[:, MISSION_O2:].zero_()
            self.mission.bias.copy_(o2_net.mission.bias)

            old_s1 = 2 * self.W + CAND_O2
            self.s1.weight[:, :old_s1].copy_(o2_net.s1.weight)
            self.s1.weight[:, old_s1:].zero_()
            self.s1.bias.copy_(o2_net.s1.bias)

            self.pick.weight.zero_()
            self.pick.bias.zero_()
            self.pick.weight[:3].copy_(o2_net.pick.weight)
            self.pick.bias[:3].copy_(o2_net.pick.bias)

            # Copy lm1 slice-by-slice matching [2*W | order(8+1) | mission(4+1) | cand(5+1)]
            W2 = 2 * self.W
            self.lm1.weight.zero_()
            self.lm1.weight[:, :W2].copy_(o2_net.lm1.weight[:, :W2])
            self.lm1.weight[:, W2:W2 + ORDER_O2].copy_(o2_net.lm1.weight[:, W2:W2 + ORDER_O2])
            o_off_new = W2 + ORDER_O3
            o_off_old = W2 + ORDER_O2
            self.lm1.weight[:, o_off_new:o_off_new + MISSION_O2].copy_(o2_net.lm1.weight[:, o_off_old:o_off_old + MISSION_O2])
            c_off_new = o_off_new + MISSION_O3
            c_off_old = o_off_old + MISSION_O2
            self.lm1.weight[:, c_off_new:c_off_new + CAND_O2].copy_(o2_net.lm1.weight[:, c_off_old:c_off_old + CAND_O2])
            self.lm1.bias.copy_(o2_net.lm1.bias)
            self.lm2.load_state_dict(o2_net.lm2.state_dict())

            self.lr2.weight.zero_()
            self.lr2.bias.zero_()
            for p in self.analysis.parameters():
                p.requires_grad_(False)
            return self

        @classmethod
        def from_parent_ckpt(cls, path, device="cpu"):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            kind = ck.get("kind")
            if kind == KIND_O3:
                return restore_o3(path, device=device)
            if kind == O2.KIND_O2:
                o2_net, ck = O2.restore_o2(path, device="cpu")
                return cls(card=False).load_from_o2(o2_net).to(device), ck
            from net.operative import ckpt as CK
            o1_net, ck = CK.restore_o1(path, device="cpu")
            return cls(card=False).load_from_o1(o1_net).to(device), ck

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
            o_lin = F.linear(x["order"][:, :ORDER_O2].contiguous(), self.order.weight[:, :ORDER_O2].contiguous(), self.order.bias) + F.linear(
                x["order"][:, ORDER_O2:].contiguous(), self.order.weight[:, ORDER_O2:].contiguous()
            )
            o = F.relu(o_lin)
            s = (
                F.linear(x["mission"][:, :MISSION_O1].contiguous(), self.mission.weight[:, :MISSION_O1].contiguous(), self.mission.bias)
                + F.linear(x["mission"][:, MISSION_O1:MISSION_O2].contiguous(), self.mission.weight[:, MISSION_O1:MISSION_O2].contiguous())
                + F.linear(x["mission"][:, MISSION_O2:].contiguous(), self.mission.weight[:, MISSION_O2:].contiguous())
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
            o_e = x["order"][:, None].expand(M, Cn, ORDER_O3)
            m_e = x["mission"][:, None].expand(M, Cn, MISSION_O3)
            res_old = torch.cat([sm_e, oa_e, o_e[..., :ORDER_O2], m_e[..., :MISSION_O2], cand[..., :CAND_O2]], -1)
            res_new = torch.cat([o_e[..., ORDER_O2:], m_e[..., MISSION_O2:], cand[..., CAND_O2:]], -1)
            o_off_new = W2 + ORDER_O3
            c_off_new = o_off_new + MISSION_O3
            w_lm_old = torch.cat([
                self.lm1.weight[:, :W2 + ORDER_O2],
                self.lm1.weight[:, o_off_new:o_off_new + MISSION_O2],
                self.lm1.weight[:, c_off_new:c_off_new + CAND_O2],
            ], -1)
            w_lm_new = torch.cat([
                self.lm1.weight[:, W2 + ORDER_O2:o_off_new],
                self.lm1.weight[:, o_off_new + MISSION_O2:c_off_new],
                self.lm1.weight[:, c_off_new + CAND_O2:],
            ], -1)
            h_lm = F.linear(res_old, w_lm_old, self.lm1.bias) + F.linear(res_new, w_lm_new)
            res_in = torch.cat([sm_e, oa_e, o_e, m_e, cand], -1)
            logit = logit + self.lm2(F.relu(h_lm))[..., 0] * cand[..., 4]
            logit = logit + self.lr2(F.relu(self.lr1(res_in)))[..., 0] * cand[..., 5]
            logit = logit + F.one_hot(torch.zeros((), dtype=torch.long, device=mask.device), Cn).float() * self.keep_bias
            return torch.where(x["legal"], logit, torch.full_like(logit, NEG))


    class NetPlayerO3:
        """Greedy operative player on OpNet3; returns None (KEEP), 'LS', 'LM', or 'LR'."""
        name = "NET_O3"
        wants_view = True

        def __init__(self, net):
            self.net = net.eval()

        def __call__(self, f, order, c=None, obs=None, b=None):
            from net.operative import heads as HD
            with torch.no_grad():
                lg = self.net(HD.stack([obs]))[0]
            k = int(lg.argmax())
            return None if k == 0 else CANDIDATES_O3[k]


    class TeachO3Player:
        name = "TEACH_O3"
        wants_view = False

        def __call__(self, f, order, c=None):
            return teach_o3(f, order, c)[0]


    from net.operative import exam_o1 as _EX1

    class O3Side(O2.O2Side):
        """Live operative side for O0-3 (supports KEEP, LS, LM, LR + combined-arms lord_script='group' & ranged_group=True)."""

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
                f3 = enrich_facts_o3(self.level, self.wrap, raw, card, b, f)
                order = self.level.order[b]
                lab, why = teach_o3(f3, order, c)
                obs = None
                if self.view:
                    if b not in self.axes_b:
                        self.axes_b[b] = HD.axes_of(raw[b:b + 1], self.bounds)
                    obs = observe_o3(raw[b:b + 1], card[b:b + 1], f3, order, sec, self.axes_b[b])
                ptr = self.op(f3, order, c, obs=obs, b=b) if getattr(self.op, "wants_view", False) else self.op(f3, order, c)
                masked = ptr is not None and f3["melee"]
                if masked:
                    ptr = None
                    self.n_masked[b] += 1
                if ptr is not None:
                    self.level.apply(self.wrap, raw, b, ptr, f3, self.units, sec)
                    self.n_change[b] += 1
                    self.moved_t[b] = True
                if self.lord_mode != "group":
                    lp = self.level.lord(self.wrap, raw, b, f3)
                    if lp is not None:
                        self.lord_new[b] = lp
                self.ticks.append([b, sec, int(lab is not None), -1 if ptr is None else POINTERS_O3.index(ptr),
                                   REASONS_O3.index(why), int(masked), round(f3["gap"], 2), round(f3["e_close_max"], 3)]
                                  + [round(float(x), 4) for x in f["row"]])


    def save_o3(path, net, extra=None):
        import os
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with open(tmp, "wb") as fh:
            torch.save({"kind": KIND_O3, "net": net.state_dict(), **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


    def restore_o3(path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != KIND_O3:
            raise ValueError(f"not a {KIND_O3} checkpoint: {path}")
        net = OpNet3(card=False).to(device)
        net.load_state_dict(ck["net"])
        for p in net.analysis.parameters():
            p.requires_grad_(False)
        return net, ck
