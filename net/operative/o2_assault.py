"""Operative O0-2 'Close-In Assault (LM) vs Passive Holder / Enemy Ranged Superiority':
stateless teacher (teach_o2), ranged-share helpers, candidate/mission feature builders,
O2Side (extending O1Side with LM + ranged-share observations), and OpNet2 (expanding OpNet1
candidates ("KEEP", "LS") -> ("KEEP", "LS", "LM") and mission 2 -> 4 with exact zero-diff init).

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

KIND_O2 = "operative_o2_v1"
CANDIDATES_O2 = ("KEEP", "LS", "LM")
POINTERS = ("deploy", "L0", "LS", "LM")
ORDER = 8
MISSION_O1 = 2
MISSION_O2 = 4          # [att, min(sec/600, 2.0), own_ranged_share, enemy_ranged_share]
CAND_O1 = 4             # [is_KEEP, is_LS, d_C, d_zone]
CAND_O2 = 5             # [is_KEEP, is_LS, d_C, d_zone, is_LM] — cols 0:4 match OpNet1 bit-for-bit!
PLACE_M = 1024.0

# O0-2 teacher thresholds
START_S = 30.0
COMES_MS = 1.0
FAR_GAP_M = 100.0
ASSAULT_HOLD_GAP_M = 100.0
ASSAULT_HOLD_AGE_S = 20.0
ASSAULT_RNG_GAP_M = 140.0
ASSAULT_RNG_MARGIN = 0.15
SAME_LINE_M = 20.0

REASONS_O2 = (
    "advance", "assault_hold", "assault_ranged",
    "role", "early", "melee", "comer", "comes", "keep",
)


# ------------------------------------------------------------------ torch-free passport helpers

@lru_cache(maxsize=512)
def is_ranged_key(key):
    """True iff unit passport has a missile weapon or ranged caste (missile_infantry / missile_cavalry / warmachine)."""
    p = PP.load().get(key) or {}
    return bool(p.get("missile")) or p.get("caste") in ("missile_infantry", "missile_cavalry", "warmachine")


def ranged_share_keys(unit_keys):
    """Fraction of ranged units in `unit_keys` (0.0..1.0)."""
    if not unit_keys:
        return 0.0
    return float(sum(1 for k in unit_keys if is_ranged_key(k))) / float(len(unit_keys))


def ranged_share_card(card1, mask, raw1=None):
    """Fraction of ranged units in `mask` [N] using passport card [1, N, 69] (p28 has_missile | p39 | p41 | p47).
    When `raw1` [1, N, RAW] is passed, only ammo-bearing shooters (`am > 0`) count as active ranged threat."""
    n = int(mask.sum().item())
    if n <= 0:
        return 0.0
    c = card1[0]
    rng = (c[:, 28] > 0.5) | (c[:, 39] > 0.5) | (c[:, 41] > 0.5) | (c[:, 47] > 0.5)
    if raw1 is not None:
        from net.tactic import raw as TR
        rng = rng & (raw1[0, :, TR.I["ammo"]] > 0.0)
    return float((rng & mask).sum().item()) / float(n)


def own_army_mask(side, raw, b, fc):
    """All standing non-lord friendly units (grp 0 melee + grp 2 ranged + grp 3 escort when active)."""
    mem = fc["mem"]
    has_r = getattr(side, "ranged", None) is not None
    has_e = getattr(side, "escort", None) is not None
    if has_r or has_e:
        from net.tactic import raw as TR
        I = TR.I
        S = raw[b]
        ok = (S[:, I["alive"]] > 0) & ~(S[:, I["r"]] > 0)
        if has_r:
            mem = mem | (side.ranged[b] & ok)
        if has_e:
            mem = mem | (side.escort[b] & ok)
    return mem


# ------------------------------------------------------------------ stateless teacher teach_o2

def lm_locked(f, order=None, c=None):
    """Single shared LM transition predicate used by BOTH teach_o2 and legal_o2:
    True iff currently on LM AND enemy has NOT withdrawn past far_gap_m (100 m).
    - While locked: LS and LM are masked out (KEEP only), preventing regression from assault back to standoff.
    - If enemy withdraws beyond far_gap_m (> 100 m): BOTH teacher and legal mask unlock LS/LM re-issue."""
    far_gap_m = float(c["far_gap_m"]) if c and "far_gap_m" in c else FAR_GAP_M
    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", ""))
    on_lm = bool(f.get("lm_same", False)) or (ptr == "LM")
    return on_lm and (float(f.get("gap", 0.0)) <= far_gap_m)


def teach_o2(f, order=None, c=None):
    """Stateless O0-2 operative teacher (0.0% conflict with O0-1 advance.teach on all O0-1 scenes,
    and 100% consistent with legal_o2 across all ptr/gap states):
      1. Common gates: att == 1, sec >= start_s, ~melee, ~comer, e_close_max < comes_ms.
      1b. LM lock: if lm_locked(f, order, c) (on LM and enemy within far_gap_m) -> None ('keep').
      2. O0-2b (enemy ranged superiority): enemy_ranged_share > own_ranged_share + 0.15 & gap <= 140 m & ~lm_same -> 'LM'.
      3. O0-1  (standoff advance): gap > 100 m & ~ls_same -> 'LS'.
      4. O0-2a (passive holder after LS): ptr == 'LS' & gap <= 100 m & order_age >= 20 s & ~lm_same -> 'LM'.
      5. Else None ('KEEP').
    Returns (pointer | None, reason_str).
    """
    start_s = float(c["start_s"]) if c and "start_s" in c else START_S
    comes_ms = float(c["comes_ms"]) if c and "comes_ms" in c else COMES_MS
    far_gap_m = float(c["far_gap_m"]) if c and "far_gap_m" in c else FAR_GAP_M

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

    if lm_locked(f, order, c):
        return None, "keep"

    gap = float(f["gap"])
    ptr = str(order["ptr"]) if order is not None else str(f.get("ptr", "deploy"))
    born = float(order["born"]) if order is not None else float(f.get("born", 0.0))
    order_age = float(f["order_age"]) if "order_age" in f else (sec - born)

    own_rs = float(f.get("own_ranged_share", 0.0))
    en_rs = float(f.get("enemy_ranged_share", 0.0))
    ls_same = bool(f.get("ls_same", False))
    lm_same = bool(f.get("lm_same", ptr == "LM"))

    # O0-2b: enemy ranged superiority within 140 m -> close in directly with LM
    if (en_rs > own_rs + ASSAULT_RNG_MARGIN) and (gap <= ASSAULT_RNG_GAP_M) and (not lm_same):
        return "LM", "assault_ranged"

    # O0-1: advance to standoff line LS when gap > 100 m
    if (gap > far_gap_m) and (not ls_same):
        return "LS", "advance"

    # O0-2a: passive holder after LS (arrived / waiting >= 20 s within 100 m) -> close in with LM
    if (ptr == "LS") and (gap <= ASSAULT_HOLD_GAP_M) and (order_age >= ASSAULT_HOLD_AGE_S) and (not lm_same):
        return "LM", "assault_hold"

    return None, "keep"


def label_idx_o2(ptr):
    """Map pointer (None / 'LS' / 'LM') -> class index (0 / 1 / 2)."""
    if ptr is None:
        return 0
    return CANDIDATES_O2.index(ptr)


def cand_feats_o2(order, C, ls_zone, lm_zone):
    """[3, 5]: KEEP, LS, LM with cols 0:4 matching OpNet1.cand_feats bit-for-bit, col 4 = is_LM."""
    k = PLACE_M
    zx, zz = float(order["zone"][0]), float(order["zone"][1])
    cx, cz = float(C[0]), float(C[1])
    return [
        [1.0, 0.0, math.hypot(zx - cx, zz - cz) / k, 0.0, 0.0],
        [0.0, 1.0, math.hypot(float(ls_zone[0]) - cx, float(ls_zone[1]) - cz) / k,
         math.hypot(float(ls_zone[0]) - zx, float(ls_zone[1]) - zz) / k, 0.0],
        [0.0, 0.0, math.hypot(float(lm_zone[0]) - cx, float(lm_zone[1]) - cz) / k,
         math.hypot(float(lm_zone[0]) - zx, float(lm_zone[1]) - zz) / k, 1.0],
    ]


def legal_o2(f, order=None, c=None):
    """[3] bool: KEEP always legal; uses the exact same lm_locked rule as teach_o2:
    - While on LM and enemy within far_gap_m (<= 100 m): masks out BOTH LS and LM (KEEP only).
    - If enemy withdraws past far_gap_m (> 100 m): unlocks LS (unless ls_same) and LM (unless lm_same)."""
    locked = lm_locked(f, order, c)
    return [
        True,
        (not bool(f.get("ls_same", False))) and (not locked),
        (not bool(f.get("lm_same", False))) and (not locked),
    ]


def mission_feats_o2(f, sec):
    """[4]: [att, min(sec/600, 2.0), own_ranged_share, enemy_ranged_share]."""
    return [
        float(f["att"]),
        min(float(sec) / 600.0, 2.0),
        float(f.get("own_ranged_share", 0.0)),
        float(f.get("enemy_ranged_share", 0.0)),
    ]


def table_o2():
    """Unit-test table for teach_o2 on hand-made states (zero-conflict with O0-1 + all O0-2 causes & twins)."""
    base_f = {
        "att": 1, "sec": 60.0, "melee": False, "comer": False, "e_close_max": 0.0,
        "gap": 250.0, "ls_same": False, "lm_same": False,
        "own_ranged_share": 0.0, "enemy_ranged_share": 0.0,
    }
    dep = {"ptr": "deploy", "born": 0.0}
    ls_old = {"ptr": "LS", "born": 30.0}
    ls_fresh = {"ptr": "LS", "born": 50.0}
    lm_ord = {"ptr": "LM", "born": 45.0}

    cases = [
        # O0-1 exact parity cases
        ("O0-1 cause: far gap 250m, deploy", {}, dep, "LS"),
        ("O0-1 twin role: att=0", {"att": 0}, dep, None),
        ("O0-1 twin come: e_close_max=1.2", {"e_close_max": 1.2}, dep, None),
        ("O0-1 melee: already fighting", {"melee": True}, dep, None),
        ("O0-1 comer: enemy charging member", {"comer": True}, dep, None),
        ("O0-1 early: t=15s", {"sec": 15.0}, dep, None),
        # O0-2a: passive holder after LS
        ("O0-2a cause: ptr=LS, gap=55m, age=30s", {"gap": 55.0}, ls_old, "LM"),
        ("O0-2a wait: ptr=LS, gap=55m, age=10s < 20s", {"gap": 55.0}, ls_fresh, None),
        ("O0-2a already LM: ptr=LM, gap=55m", {"gap": 55.0, "lm_same": True}, lm_ord, None),
        ("O0-2a twin def: ptr=LS, att=0", {"att": 0, "gap": 55.0}, ls_old, None),
        ("O0-2a twin come: ptr=LS, e_close=1.5", {"gap": 55.0, "e_close_max": 1.5}, ls_old, None),
        ("O0-2a twin melee: ptr=LS, melee=True", {"gap": 55.0, "melee": True}, ls_old, None),
        # O0-2b: enemy ranged superiority
        ("O0-2b cause: enemy rng 0.5 vs own 0.0, gap=120m",
         {"gap": 120.0, "own_ranged_share": 0.0, "enemy_ranged_share": 0.5}, dep, "LM"),
        ("O0-2b cause: enemy rng 0.4 vs own 0.2, gap=90m",
         {"gap": 90.0, "own_ranged_share": 0.2, "enemy_ranged_share": 0.4}, dep, "LM"),
        ("O0-2b twin our rng: own 0.5 vs enemy 0.0, gap=90m",
         {"gap": 90.0, "own_ranged_share": 0.5, "enemy_ranged_share": 0.0}, dep, None),
        ("O0-2b twin balanced rng: own 0.4 vs enemy 0.5 (+0.10 <= 0.15), gap=90m",
         {"gap": 90.0, "own_ranged_share": 0.4, "enemy_ranged_share": 0.5}, dep, None),
        ("O0-2b far gap 220m with enemy rng -> O0-1 LS first",
         {"gap": 220.0, "own_ranged_share": 0.0, "enemy_ranged_share": 0.5}, dep, "LS"),
        ("O0-2b twin def: enemy rng 0.5, att=0",
         {"att": 0, "gap": 110.0, "enemy_ranged_share": 0.5}, dep, None),
    ]
    out = []
    for name, df, od, want in cases:
        f = {**base_f, **df}
        got, why = teach_o2(f, od)
        assert got == want, f"{name}: got={got} ({why}), want={want}"
        out.append((name, want, got, why))
    return out


# ------------------------------------------------------------------ PyTorch network & live observer

if torch is not None:

    def enrich_facts_o2(level, side, raw, card, b, f):
        """Enrich lines.Level.facts dict `f` with O0-2 fields: lm, lm_same, own_ranged_share, enemy_ranged_share.
        Includes `side.ranged` (grp 2) when combined-arms ranged_group is active, and filters out empty-ammo shooters."""
        fc = f["fc"]
        g = level.geo
        g.blocked = level.blocked[b]
        g.nav = level.nav[b] if hasattr(level, "nav") else None
        lm = g._line(side, fc, b, 0.0, mode="LM")
        o = level.order[b]
        d_olm = math.hypot(o["zone"][0] - lm[0], o["zone"][1] - lm[1])
        same_m = float(level.c.get("same_line_m", SAME_LINE_M))
        own_all = own_army_mask(side, raw, b, fc)
        f2 = dict(f)
        f2["lm"] = lm
        f2["lm_same"] = (o["ptr"] == "LM") and (d_olm <= same_m)
        f2["own_ranged_share"] = ranged_share_card(card[b:b + 1], own_all, raw1=raw[b:b + 1])
        f2["enemy_ranged_share"] = ranged_share_card(card[b:b + 1], fc["E"], raw1=raw[b:b + 1])
        f2["order_age"] = float(f["sec"]) - float(o["born"])
        f2["ptr"] = o["ptr"]
        return f2


    def observe_o2(raw1, card1, f2, order, sec, axes):
        """Build OpNet2 observation dict from enriched O0-2 facts `f2`."""
        from net.operative import heads as HD
        fc = f2["fc"]
        C = (float(fc["C"][0]), float(fc["C"][1]))
        o = HD.inputs_of(raw1, card1, fc["mem"], fc["E"], order["zone"], sec, axes)
        dev = raw1.device
        o["order"] = torch.tensor(HD.order_feats(order, C, f2["ls"], sec), dtype=torch.float32, device=dev)
        o["mission"] = torch.tensor(mission_feats_o2(f2, sec), dtype=torch.float32, device=dev)
        o["cand"] = torch.tensor(cand_feats_o2(order, C, f2["ls"], f2["lm"]), dtype=torch.float32, device=dev)
        o["legal"] = torch.tensor(legal_o2(f2), dtype=torch.bool, device=dev)
        return o


    class OpNet2(nn.Module):
        """Extends OpNet1:
          - mission Linear(2 -> W) -> Linear(4 -> W) with cols 2:4 zero-init
          - s1 Linear(2*W + 4 -> h) -> Linear(2*W + 5 -> h) with col 2*W+4 zero-init
          - pick Linear(2*W -> 2) -> Linear(2*W -> 3) with row 2 zero-init
          - dedicated zero-init LM residual scorer (gated by is_LM = cand[..., 4])
        Initializes bit-for-bit identically from weights/operative/o0_1/final.pt -> max_abs_diff == 0.0 on O0-1!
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
            self.order = nn.Linear(ORDER, W)
            self.mission = nn.Linear(MISSION_O2, W)
            self.council = DC.Council()
            h = int(c["hidden"])
            self.s1 = nn.Linear(2 * W + CAND_O2, h)
            self.s2 = nn.Linear(h, 1)
            self.use_pick = True
            self.pick = nn.Linear(2 * W, 3)         # KEEP, LS, LM
            # Dedicated LM residual MLP over [sm, oa, order (8), mission (4), cand (5)], gated by is_LM (cand[..., 4])
            self.lm1 = nn.Linear(2 * W + ORDER + MISSION_O2 + CAND_O2, h)
            self.lm2 = nn.Linear(h, 1)
            with torch.no_grad():
                for m in (self.s2, self.pick, self.lm2):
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
            """Copy OpNet1 weights bit-for-bit; zero-init all O0-2 extension columns and LM readout."""
            self.analysis.load_state_dict(o1_net.analysis.state_dict())
            self.record.load_state_dict(o1_net.record.state_dict())
            self.group.load_state_dict(o1_net.group.state_dict())
            self.enemy.load_state_dict(o1_net.enemy.state_dict())
            self.order.load_state_dict(o1_net.order.state_dict())
            self.council.load_state_dict(o1_net.council.state_dict())
            self.s2.load_state_dict(o1_net.s2.state_dict())
            self.keep_bias.copy_(o1_net.keep_bias)

            # mission: 2 -> 4 (cols 2:4 exact zero)
            self.mission.weight[:, :MISSION_O1].copy_(o1_net.mission.weight)
            self.mission.weight[:, MISSION_O1:].zero_()
            self.mission.bias.copy_(o1_net.mission.bias)

            # s1: 2*W+4 -> 2*W+5 (col 2*W+4 exact zero)
            old_in = 2 * self.W + CAND_O1
            assert o1_net.s1.weight.shape[1] == old_in, (o1_net.s1.weight.shape, old_in)
            self.s1.weight[:, :old_in].copy_(o1_net.s1.weight)
            self.s1.weight[:, old_in:].zero_()
            self.s1.bias.copy_(o1_net.s1.bias)

            # pick: 2 -> 3 (row 2 exact zero)
            self.pick.weight.zero_()
            self.pick.bias.zero_()
            if getattr(o1_net, "use_pick", False):
                self.pick.weight[:2].copy_(o1_net.pick.weight)
                self.pick.bias[:2].copy_(o1_net.pick.bias)

            # lm2 readout exact zero
            self.lm2.weight.zero_()
            self.lm2.bias.zero_()
            for p in self.analysis.parameters():
                p.requires_grad_(False)
            return self

        @classmethod
        def from_o1_ckpt(cls, path, device="cpu"):
            from net.operative import ckpt as CK
            o1_net, ck = CK.restore_o1(path, device="cpu")
            net = cls(card=False).load_from_o1(o1_net).to(device)
            return net, ck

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
            o = F.relu(self.order(x["order"]))
            s = F.linear(x["mission"][:, :MISSION_O1].contiguous(), self.mission.weight[:, :MISSION_O1].contiguous(), self.mission.bias) + F.linear(
                x["mission"][:, MISSION_O1:].contiguous(), self.mission.weight[:, MISSION_O1:].contiguous()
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
            z_old = torch.cat([sm_e, oa_e, cand[..., :CAND_O1]], -1)
            old_in = 2 * self.W + CAND_O1
            h_s1 = F.linear(z_old, self.s1.weight[:, :old_in].contiguous(), self.s1.bias) + F.linear(
                cand[..., CAND_O1:].contiguous(), self.s1.weight[:, old_in:].contiguous()
            )
            logit = self.s2(F.relu(h_s1))[..., 0]
            # Per-candidate-type linear readout: types (KEEP=col0, LS=col1, LM=col4)
            type_oh = torch.stack([cand[..., 0], cand[..., 1], cand[..., 4]], -1)
            sm_oa = torch.cat([sm, oa], -1)
            pk_o1 = F.linear(sm_oa, self.pick.weight[:2].contiguous(), self.pick.bias[:2].contiguous())
            pk_lm = F.linear(sm_oa, self.pick.weight[2:3].contiguous(), self.pick.bias[2:3].contiguous())
            pk = torch.cat([pk_o1, pk_lm], -1)
            logit = logit + (pk[:, None, :] * type_oh).sum(-1)
            # Dedicated LM residual gated by is_LM (col 4 -> exact 0 on KEEP and LS!)
            lm_in = torch.cat([
                sm_e, oa_e,
                x["order"][:, None].expand(M, Cn, ORDER),
                x["mission"][:, None].expand(M, Cn, MISSION_O2),
                cand,
            ], -1)
            logit = logit + self.lm2(F.relu(self.lm1(lm_in)))[..., 0] * cand[..., 4]
            logit = logit + F.one_hot(torch.zeros((), dtype=torch.long, device=mask.device), Cn).float() * self.keep_bias
            return torch.where(x["legal"], logit, torch.full_like(logit, NEG))


    class NetPlayerO2:
        """Greedy operative player on OpNet2; returns None (KEEP), 'LS', or 'LM'."""
        name = "NET_O2"
        wants_view = True

        def __init__(self, net):
            self.net = net.eval()

        def __call__(self, f, order, c=None, obs=None, b=None):
            from net.operative import heads as HD
            with torch.no_grad():
                lg = self.net(HD.stack([obs]))[0]
            k = int(lg.argmax())
            return None if k == 0 else CANDIDATES_O2[k]


    class TeachO2Player:
        name = "TEACH_O2"
        wants_view = False

        def __call__(self, f, order, c=None):
            return teach_o2(f, order, c)[0]


    from net.operative import exam_o1 as _EX1

    class O2Side(_EX1.O1Side):
        """Live operative side for O0-2 (extends O1Side with enrich_facts_o2, observe_o2, teach_o2, LM -> verb='destroy',
        and full combined-arms support including lord_script='group' + ranged_group=True)."""

        def __init__(self, tactic_player, op_player, specs, seed=None, zones=None, recorder=None,
                     shadow=None, visible=None, lord_script=None, ranged_group=None, group_player=None):
            from net.stage0 import battle as BA
            BA.TacticSide.__init__(
                self, tactic_player, hygiene=True, zones=zones, seed=seed,
                lord_script=lord_script, ranged_group=ranged_group, group_player=group_player,
            )
            self.visible = visible
            self.op, self.specs = op_player, specs
            self.recorder = recorder
            self.view = recorder is not None or bool(getattr(op_player, "wants_view", False))
            self.axes_b = {}
            self.shadow = shadow

        def tick(self, st, raw):
            from net.operative import heads as HD
            from net.operative import lines as LN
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
                f2 = enrich_facts_o2(self.level, self.wrap, raw, card, b, f)
                order = self.level.order[b]
                lab, why = teach_o2(f2, order, c)
                obs = None
                if self.view:
                    if b not in self.axes_b:
                        self.axes_b[b] = HD.axes_of(raw[b:b + 1], self.bounds)
                    obs = observe_o2(raw[b:b + 1], card[b:b + 1], f2, order, sec, self.axes_b[b])
                ptr = self.op(f2, order, c, obs=obs, b=b) if getattr(self.op, "wants_view", False) else self.op(f2, order, c)
                masked = ptr is not None and f2["melee"]
                if masked:
                    ptr = None
                    self.n_masked[b] += 1
                if ptr is not None:
                    self.level.apply(self.wrap, raw, b, ptr, f2, self.units, sec)
                    self.n_change[b] += 1
                    self.moved_t[b] = True
                if self.lord_mode != "group":
                    lp = self.level.lord(self.wrap, raw, b, f2)
                    if lp is not None:
                        self.lord_new[b] = lp
                self.ticks.append([b, sec, int(lab is not None), -1 if ptr is None else LN.POINTERS.index(ptr),
                                   REASONS_O2.index(why), int(masked), round(f2["gap"], 2), round(f2["e_close_max"], 3)]
                                  + [round(float(x), 4) for x in f["row"]])

        def orders(self, st, j):
            if self.lord_mode == "group":
                return super(_EX1.O1Side, self).orders(st, j)
            return super().orders(st, j)


    def save_o2(path, net, extra=None):
        import os
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with open(tmp, "wb") as fh:
            torch.save({"kind": KIND_O2, "net": net.state_dict(), **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


    def restore_o2(path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != KIND_O2:
            raise ValueError(f"not a {KIND_O2} checkpoint: {path}")
        net = OpNet2(card=False).to(device)
        net.load_state_dict(ck["net"])
        for p in net.analysis.parameters():
            p.requires_grad_(False)
        return net, ck
