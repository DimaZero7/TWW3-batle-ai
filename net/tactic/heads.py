"""The tactic level's order head of drill T0-2 'strike the pinned one' (tmp/tactic_slice/design_attack_v23.md section 6;
review_attack_v23 C, G): the pointer with a null key is the whole output - for each head-free unit of mine, in slot
order, one categorical over {null} + the rows open for it (null = keep the order in force, row k = 'attack k').

    head_free(fx)        [R, G] alive, not routing, not in melee, no attack order on a valid target, at least one open
                         row (a fresh walk) - the unit-ticks that carry a loss or count in a rate (as tags.tick)
    walk(fx, given)      the walk in slot order (orders.Walk: the cap from the orders in force, an earlier order counts at
                         once): yields g, its open rows [R, K] and pair numbers [R, K, 7] (orders.Facts.pair with the
                         walk's holders at g's turn); fed with given [R, G] rows (-1 none)
    walk_inputs(fx, given)  {open [R, G, K], pair [R, G, K, 7]} of the walk fed with given (the teacher's choices: later
                         slots see them) - what the buffer stores and the teacher-path read asks on
    OrderPointer         score(g, k) = MLP([card_g | own_g | card_k | pair(g, k)]) -> pair_hidden -> 1, score(g, null) =
                         Linear([card_g | own_g]); the last layers zero at the start, the null bias orders.net.null_bias:
                         a fresh network keeps. logits_all - every g at once on stored walk inputs
    choose_orders(enc, fx, pointer, given=None, greedy=True)  the live walk: {k [R, G] the pointer's pick (row, -1 null),
                         fed [R, G] what fed the walk (given, else the picks), logits [R, G, 1 + K], head [R, G]}; with
                         given the picks are still the pointer's own (the teacher-path read: the walk fed with the
                         teacher's earlier choices)
    loss(lg, label, w, dc)  cross-entropy at the label over {null} + the open keys less the don't-care keys dc [M, G, K];
                         weight w [M, G] (0: a dropped tick, a don't-care label, not head-free); a label outside its
                         allowed set gets weight 0 and is counted
    SmallEncoder         the label probe's encoder (section 6 item 3): card + extra columns -> one linear layer to width,
                         my units' own() through a layer from zero added to their rows, one council block of that width,
                         no maps
    ProbeNet             SmallEncoder + OrderPointer
    frozen_analysis()    'Анализ отряда' (185 -> 128) from weights/tactic/card8/card8.pt, frozen
    net_inputs(v)        the network's inputs of a View beyond inputs.build (v.inp): the extra row columns cols [R, K,
                         len(cols.D2)] (cols.row_cols, D2's list - review_attack_v23 M), own() [R, G, 16], g_row, g_on
                         [R, G] (my unit g has its own row)
    EncoderV2            decide.Encoder (the input, the summary, the council - untouched) + the extra columns beside each
                         card through a layer from zero, my units' own() through a layer from zero added to their cards,
                         both before the council
    TacticNet2           EncoderV2 + OrderPointer. Frozen: 'Анализ отряда' and the squeeze (card8.pt); from zero: the
                         maps' convolutions, the summary, the council, the new layers, the pointer - a fresh one keeps.
                         act(v, greedy, given) - the live walk on a View (choose_orders); the network's player:
                         pin.NetPlayer; the checkpoint: ckpt.save_v2 / restore (kind tactic_v2)
Drill T0-2 'side of the strike' (tmp/drill2/design_merged.md decision 2, design_opus.md section 2):
    side_feats(fx)       [R, G, K, 11] the side head's columns of the pair (g, k): cols.side_pairs (8: per flank of k the
                         way's clearance to enemies / own, the extra path, |gP|) and k's cols.SIDE_ROW (3: lateral
                         clearance left / right, the anvil's off-facing angle); walk_inputs(..., approach) adds held [R,
                         G, K, 2] - k's left / right flank held by a striker at g's turn (the walk's own state, as count)
    SideHead             a conditional 3-way head {front, left, right} of the target's flank for the pair the pointer
                         picked: MLP([card_g | own_g (19) | card_k | pair(g, k) | side_feats + held | side_thr of
                         them (the columns re-centred on the rule's thresholds)]) -> pair_hidden ->
                         3, the last layer zero and its bias (null_bias, 0, 0): a fresh head says 'front'
    side_loss(lg, label, w)  cross-entropy at the approach label [N] (0 front, 1 left, 2 right) weighted w [N]
    EncoderV3, PointerV3 EncoderV2 / OrderPointer with own() of 19 (the approach one-hot) and the 3 S2 row columns: the
                         new inputs through their own layers from zero ADDED to the old ones - a v2 network's weights in
                         the old layers give bit for bit the v2 network's numbers
    TacticNet3           EncoderV3 + PointerV3 + SideHead; act(v, greedy, given, given_ap) -> choose_orders' dict +
                         approach [R, G] (0 front where no attack); load_v2(state) - a tactic_v2 network's weights into
                         the old parts (the new ones stay at their start); the checkpoint: ckpt.save_v3 / restore
                         (kind tactic_v3)
    net_inputs3(v)       net_inputs + own() of 19 + s2 [R, K, 3] (cols.side_rows)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.tactic import cfg
from net.tactic import chase as CH
from net.tactic import cols as CL
from net.tactic import decide as DC
from net.tactic import orders as OR
from net.tactic import rows as RW
from net.unit.net import NEG, Block

OWN = 16
OWN2 = OWN + len(OR.APPROACHES)          # own() with the approach one-hot (orders.own(approach=True))
PAIR = 7
CB_PAIR_V1_DIM = 14                      # s4_cb1 ranged counter-battery residual input width
CB_PAIR_DIM = 28                         # s4_cb2 ranged counter-battery + long-range infantry priority features
CTX_PAIR_DIM = 18                        # Pilot 1 contextual G2 breakthrough/switch residual features
LORD_PAIR_DIM = 18                       # Wave 2 contextual G0 Lord Rescue residual features
SCREEN_STATIC_DIM = 16                   # Static observable shooter-screening / rescue features per (g, k)
SCREEN_PAIR_DIM = 18                     # 16 static + 2 live Walk features (cur_strikers, max_sh_crisis_open)
POS_FEAT_DIM = 24                        # Wave 3 MOVE_FRAME tactical repositioning features (G0 shield + G2 shooter)
POS_ACTIONS = 5                          # 0:KEEP, 1:RETREAT_50m, 2:FLANK_LEFT_50m, 3:FLANK_RIGHT_50m, 4:ADVANCE_SHIELD_60m
POS_SHIFTS = (
    (0.0, 0.0),
    (0.0, -50.0),
    (-50.0, 10.0),
    (50.0, 10.0),
    (0.0, 60.0),
)
SIDE_X = len(CL.SIDE_PAIR) + len(CL.SIDE_ROW) + 2      # side_feats + held
# Stage 4 zero-init subtype bypass columns (13 cols; omitted by frozen card8):
# 0..9:  (dmg, ap, bvl, bvi, shield, range, m_dmg, m_ap, cdl, direct)  [10-col Wave 1 layout]
# 10:    p55 (expendable, already in rows.py passport col 55)
# 11:    m_bvl (missile.bonus_v_large / 20.0, e.g. Huntsmen 8/20 = 0.40, extracted cleanly from passport lookup)
# 12:    blast_r (missile.blast.radius_m / 5.0 when shockwave allies=True, e.g. Globadiers 0.40, Warpfire 0.60,
#        Bombardiers 0.80; zero-padded on 12-col checkpoints -> literal 0.0 zero_diff!)
SUBTYPE_ROW_COLS = ("p10", "p11", "p12", "p13", "p17", "p29", "p31", "p32", "p56", "p66", "p55")
SUBTYPE_ROW_IDX = tuple(RW.RI[c] for c in SUBTYPE_ROW_COLS)
SUBTYPE_COLS = SUBTYPE_ROW_COLS + ("m_bvl", "blast_r")
SUBTYPE_IDX = SUBTYPE_ROW_IDX  # backward-compatible alias for direct row indices (11 cols)
SUBTYPE_W1_DIM = 10
SUBTYPE_W2_DIM = 12
SUBTYPE_DIM = len(SUBTYPE_COLS)
assert SUBTYPE_DIM == 13

_MBVL_CACHE = {}
_BLAST_CACHE = {}


def _mbvl_table(device):
    """Config-driven (vecs [M, 69], vals [M]) of all units in units.json with missile.bonus_v_large > 0
    (normalized by / 20.0, e.g. Huntsmen 8/20 = 0.40, Warp Lightning Cannon 70/20 = 3.50)."""
    key = str(device)
    if key not in _MBVL_CACHE:
        from net.cards import passport as PP
        ps = PP.load()
        vecs, vals = [], []
        for _, p in sorted(ps.items()):
            bvl = float((p.get("missile") or {}).get("bonus_v_large") or 0.0)
            if bvl > 0.0:
                vecs.append(PP.features(p))
                vals.append(bvl / 20.0)
        if vecs:
            _MBVL_CACHE[key] = (
                torch.tensor(vecs, dtype=torch.float32, device=device),
                torch.tensor(vals, dtype=torch.float32, device=device),
            )
        else:
            _MBVL_CACHE[key] = (None, None)
    return _MBVL_CACHE[key]


def _blast_table(device):
    """Config-driven (vecs [M, 69], vals [M]) of all units in units.json with shockwave blast (blast.allies=True,
    radius_m > 0), normalized by / 5.0 (e.g. Poison Wind Globadiers 2/5=0.40, Warpfire 3/5=0.60, Bombardiers 4/5=0.80)."""
    key = str(device)
    if key not in _BLAST_CACHE:
        from net.cards import passport as PP
        ps = PP.load()
        vecs, vals = [], []
        for _, p in sorted(ps.items()):
            bl = (p.get("missile") or {}).get("blast") or {}
            rad = float(bl.get("radius_m") or 0.0)
            if bl.get("allies") and rad > 0.0:
                vecs.append(PP.features(p))
                vals.append(rad / 5.0)
        if vecs:
            _BLAST_CACHE[key] = (
                torch.tensor(vecs, dtype=torch.float32, device=device),
                torch.tensor(vals, dtype=torch.float32, device=device),
            )
        else:
            _BLAST_CACHE[key] = (None, None)
    return _BLAST_CACHE[key]


def missile_bvl_norm(rows):
    """[..., K] float: missile.bonus_v_large / 20.0 extracted cleanly from passport cols rows[..., :69]
    without altering card8's 185-col input tensor."""
    out = torch.zeros(rows.shape[:-1], dtype=rows.dtype, device=rows.device)
    vecs, vals = _mbvl_table(rows.device)
    if vecs is None:
        return out
    p69 = rows[..., :vecs.shape[-1]]
    # Fast guard: only rows with has_missile (p28 > 0.5) can have missile bonus_v_large
    has_m = p69[..., 28] > 0.5
    if not bool(has_m.any()):
        return out
    diff = (p69[..., None, :] - vecs.to(rows.dtype)).abs().amax(-1)
    best_d, best_m = diff.min(-1)
    hit = has_m & (best_d < 1e-3)
    if bool(hit.any()):
        out = torch.where(hit, vals.to(rows.dtype)[best_m], out)
    return out


def missile_blast_norm(rows):
    """[..., K] float: shockwave missile.blast.radius_m / 5.0 (allies=True) extracted cleanly from passport cols
    rows[..., :69] without altering card8's 185-col input tensor."""
    out = torch.zeros(rows.shape[:-1], dtype=rows.dtype, device=rows.device)
    vecs, vals = _blast_table(rows.device)
    if vecs is None:
        return out
    p69 = rows[..., :vecs.shape[-1]]
    has_m = p69[..., 28] > 0.5
    if not bool(has_m.any()):
        return out
    diff = (p69[..., None, :] - vecs.to(rows.dtype)).abs().amax(-1)
    best_d, best_m = diff.min(-1)
    hit = has_m & (best_d < 1e-3)
    if bool(hit.any()):
        out = torch.where(hit, vals.to(rows.dtype)[best_m], out)
    return out


def subtype_feats(rows, mask=None):
    """[..., 13] float: 11 direct subtype passport cols from rows + m_bvl + blast_r."""
    base = rows[..., SUBTYPE_ROW_IDX]
    mbvl = missile_bvl_norm(rows)[..., None]
    blst = missile_blast_norm(rows)[..., None]
    sub = torch.cat([base, mbvl, blst], -1)
    if mask is not None:
        sub = sub * mask[..., None].to(sub.dtype)
    return sub


def cb_pair_feats(rows, g_row, pair, mask=None, opn=None):
    """Build (pair_cb [M, G, K, 28], is_ranged_g [M, G, 1] bool) from raw passport + geometry + open-pool context
    (100% shared between live `choose_orders` and training replay `net/drill/levels/tactic.py`):
      Cols 0..13 (exact s4_cb1 layout, preserved bit-exact):
        my_p29, d_norm, d_frac, k_p47, k_p39, k_p29, k_blast, k_p66, k_p55,
        k_ammo_ok, k_free_stand, k_wav, k_cnt, k_fast.
      Cols 14..27 (zero-padded when loading s4_cb1 -> literal 0.0 zero_diff):
        my_m_ap, k_p16 (armor), k_p17 (shield), k_front_sh, k_is_large, k_mel_dps,
        k_act (m | closing>=0.8m/s & ~lord), k_lord, d_above_min, near_is_exp,
        near_p16, near_front_sh, near_mel_dps, has_hi_prio_open.
    `is_ranged_g` is True ONLY for missile infantry shooters (p39 > 0.5), guaranteeing exact 0.0 diff on G0 & G1."""
    import math as _math
    RI = RW.RI
    M, K, _ = rows.shape
    G = g_row.shape[1]
    dt = pair.dtype
    gr = g_row.clamp(min=0)
    my_p39 = rows[..., RI["p39"]].gather(1, gr)                       # [M, G]
    my_p29 = rows[..., RI["p29"]].gather(1, gr).to(dt)                # [M, G]
    is_ranged_g = (my_p39 > 0.5)[..., None]                           # [M, G, 1]

    d_norm = pair[..., 0].to(dt)                                      # [M, G, K] = d_gk / 150
    my_rng_m = (my_p29 * 500.0).clamp(min=50.0)[..., None]            # [M, G, 1]
    d_frac = (d_norm * 150.0 / my_rng_m).clamp(0.0, 2.0)              # [M, G, K]
    k_cnt = pair[..., 5].to(dt)                                       # [M, G, K]

    k_p47_b = rows[..., RI["p47"]] > 0.5
    k_p39_b = rows[..., RI["p39"]] > 0.5
    k_p29 = rows[..., RI["p29"]].to(dt)
    k_blast = missile_blast_norm(rows).to(dt)
    k_p66_b = rows[..., RI["p66"]] > 0.5
    k_p55_b = rows[..., RI["p55"]] > 0.5
    k_ammo_ok_b = rows[..., RI["ammo"]] > 1e-6
    k_m = rows[..., RI["m"]] > 0.5
    k_r = rows[..., RI["r"]] > 0.5
    k_s = rows[..., RI["s"]] > 0.5
    k_free_b = ~k_m & ~k_r & ~k_s
    k_wav_b = rows[..., RI["w"]] > 0.5
    k_fast_b = ((rows[..., RI["p45"]] > 0.5) | (rows[..., RI["p40"]] > 0.5) | (rows[..., RI["p41"]] > 0.5)) & ~k_m

    k_p47 = k_p47_b.to(dt)
    k_p39 = k_p39_b.to(dt)
    k_p66 = k_p66_b.to(dt)
    k_p55 = k_p55_b.to(dt)
    k_ammo_ok = k_ammo_ok_b.to(dt)
    k_free = k_free_b.to(dt)
    k_wav = k_wav_b.to(dt)
    k_fast = k_fast_b.to(dt)

    # --- Cols 14..27: sniper / ranged infantry priority & nearest-active-enemy context ---
    log500 = _math.log1p(500.0)
    m_dmg_g = torch.expm1(rows[..., RI["p31"]].gather(1, gr).float() * log500).clamp(min=0.0)
    m_ap_g = torch.expm1(rows[..., RI["p32"]].gather(1, gr).float() * log500).clamp(min=0.0)
    my_m_ap = (m_ap_g / (m_dmg_g + m_ap_g).clamp(min=1e-6)).to(dt)    # [M, G]

    k_p16 = rows[..., RI["p16"]].to(dt)                               # [M, K] armour / 200
    k_p17 = rows[..., RI["p17"]].to(dt)                               # [M, K] shield / 100
    k_is_large = ((rows[..., RI["p50"]] > 0.5) | (rows[..., RI["p51"]] > 0.5) | (rows[..., RI["p52"]] > 0.5)).to(dt)
    k_lord_b = rows[..., RI["p36"]] > 0.5
    k_lord = k_lord_b.to(dt)
    mel_d = torch.expm1(rows[..., RI["p10"]].float() * log500).clamp(min=0.0)
    mel_ap = torch.expm1(rows[..., RI["p11"]].float() * log500).clamp(min=0.0)
    mel_bvi = (rows[..., RI["p13"]].float() * 50.0).clamp(min=0.0)
    k_mel_dps = ((mel_d + 1.5 * mel_ap + 0.8 * mel_bvi) / 80.0).clamp(0.0, 2.0).to(dt)

    # Pairwise geometry from rows (unclamped right/forward * 100m, v_right/v_forward * 5m/s -> exact stage4 parity)
    c_t = cfg()
    pos_m = float(c_t["pos_m"])
    spd_ms = float(c_t["speed_ms"])
    s_m = rows[..., RI["right"]].float() * pos_m                      # [M, K]
    f_m = rows[..., RI["forward"]].float() * pos_m                    # [M, K]
    vs_ms = rows[..., RI["v_right"]].float() * spd_ms                 # [M, K]
    vf_ms = rows[..., RI["v_forward"]].float() * spd_ms               # [M, K]
    gs = s_m.gather(1, gr)[:, :, None]                                # [M, G, 1]
    gf = f_m.gather(1, gr)[:, :, None]                                # [M, G, 1]
    ws = gs - s_m[:, None, :]                                         # [M, G, K]
    wf = gf - f_m[:, None, :]                                         # [M, G, K]
    d_gk = torch.sqrt(ws * ws + wf * wf).clamp(min=1e-6)              # [M, G, K]
    closing = (vs_ms[:, None, :] * ws + vf_ms[:, None, :] * wf) / d_gk
    k_act_b = (~k_lord_b[:, None, :]) & (k_m[:, None, :] | (closing >= 0.8))  # [M, G, K]

    k_hi_rng = k_p39_b & k_ammo_ok_b & k_free_b & (
        (k_p29 >= (0.40 - 1e-6))
        | ((~k_p55_b) & ((k_blast > 1e-6) | (k_p66_b & (k_p29 >= (0.25 - 1e-6)))))
    )
    cf_gk = cos_front_pair(rows, gr)[..., 0].to(dt)                   # [M, G, K]
    # Mask high-priority ranged threats (e.g. shielded Jezzails) out of infantry frontal-shield penalty!
    k_front_sh_b = (k_p17[:, None, :] >= (0.25 - 1e-6)) & (cf_gk >= (0.50 - 1e-6)) & (~k_hi_rng[:, None, :])
    k_front_sh = k_front_sh_b.to(dt)

    if mask is not None:
        mk = mask.to(dt)
        k_p47, k_p39, k_p29, k_blast = k_p47 * mk, k_p39 * mk, k_p29 * mk, k_blast * mk
        k_p66, k_p55, k_ammo_ok, k_free, k_wav, k_fast = (
            k_p66 * mk, k_p55 * mk, k_ammo_ok * mk, k_free * mk, k_wav * mk, k_fast * mk
        )
        k_p16, k_p17, k_is_large, k_mel_dps, k_lord = (
            k_p16 * mk, k_p17 * mk, k_is_large * mk, k_mel_dps * mk, k_lord * mk
        )
        mk3 = mask[:, None, :]
        k_act_b = k_act_b & mk3
        k_front_sh = k_front_sh * mk3.to(dt)

    if opn is not None:
        opn_eff = opn.bool()
    elif mask is not None:
        opn_eff = mask.bool()[:, None, :].expand(M, G, K)
    else:
        opn_eff = torch.ones((M, G, K), dtype=torch.bool, device=rows.device)

    opn_act = opn_eff & k_act_b                                       # [M, G, K]
    has_act = opn_act.any(dim=-1, keepdim=True)                       # [M, G, 1]
    inf_d = torch.full_like(d_gk, 1e9)
    d_act = torch.where(opn_act, d_gk, inf_d)
    d_min_act, near_idx = d_act.min(dim=-1, keepdim=True)             # [M, G, 1]
    d_above_min = torch.where(
        has_act,
        ((d_gk - d_min_act) / 100.0).clamp(-0.5, 2.0),
        torch.zeros_like(d_gk),
    ).to(dt)

    # Nearest active NON-EXPENDABLE enemy (so chaff screen never hides shielded/weak core inf behind it!)
    opn_act_ne = opn_act & (~k_p55_b[:, None, :])
    has_act_ne = opn_act_ne.any(dim=-1, keepdim=True)
    d_act_ne = torch.where(opn_act_ne, d_gk, inf_d)
    _, near_ne_idx = d_act_ne.min(dim=-1, keepdim=True)
    ref_idx = torch.where(has_act_ne, near_ne_idx, near_idx)

    def _ex(t):
        return t[:, None, :].expand(M, G, K)

    has_act_f = has_act.to(dt)
    near_is_exp = (_ex(k_p55).gather(2, near_idx) * has_act_f).expand(M, G, K)
    near_p16 = (_ex(k_p16).gather(2, ref_idx) * has_act_f).expand(M, G, K)
    near_front_sh = (k_front_sh.gather(2, ref_idx) * has_act_f).expand(M, G, K)
    near_mel_dps = (_ex(k_mel_dps).gather(2, ref_idx) * has_act_f).expand(M, G, K)

    k_hi_any = _ex(k_p47_b | k_fast_b | k_wav_b | k_hi_rng) | (k_cnt > 0.5)
    has_hi_prio_open = (opn_eff & k_hi_any).any(dim=-1, keepdim=True).to(dt).expand(M, G, K)

    feats = torch.stack([
        my_p29[:, :, None].expand(M, G, K),
        d_norm,
        d_frac,
        _ex(k_p47),
        _ex(k_p39),
        _ex(k_p29),
        _ex(k_blast),
        _ex(k_p66),
        _ex(k_p55),
        _ex(k_ammo_ok),
        _ex(k_free),
        _ex(k_wav),
        k_cnt,
        _ex(k_fast),
        my_m_ap[:, :, None].expand(M, G, K),
        _ex(k_p16),
        _ex(k_p17),
        k_front_sh,
        _ex(k_is_large),
        _ex(k_mel_dps),
        k_act_b.to(dt),
        _ex(k_lord),
        d_above_min,
        near_is_exp,
        near_p16,
        near_front_sh,
        near_mel_dps,
        has_hi_prio_open,
    ], dim=-1)
    return feats, is_ranged_g


def ctx_pair_feats(
    rows,
    g_row,
    pair,
    mask=None,
    opn=None,
    ctx_dhp=None,
    ctx_dmp=None,
    prev_row=None,
    prev_age=None,
):
    """([M, G, K, CTX_PAIR_DIM=18] float, [M, G, 1] bool is_ranged_g):
    Generic contextual G2 target-switching features built strictly from observable `rows` + 10s (hp, mp) trends
    + shooter's unlocked previous target (100% sim == bridge parity; 0 overhead on non-ranged groups)."""
    from sim import geometry
    RI = RW.RI
    M, K, _ = rows.shape
    G = g_row.shape[1]
    dt = rows.dtype
    dev = rows.device
    gr = g_row.clamp(min=0)

    my_p39 = rows[..., RI["p39"]].gather(1, gr) > 0.5
    my_p29 = rows[..., RI["p29"]].gather(1, gr)
    is_ranged_g = (my_p39 | (my_p29 > 1e-4))[..., None]               # [M, G, 1]
    if not bool(is_ranged_g.any()):
        return torch.zeros((M, G, K, CTX_PAIR_DIM), dtype=dt, device=dev), is_ranged_g

    mk = mask.bool() if mask is not None else torch.ones((M, K), dtype=torch.bool, device=dev)
    mk_f = mk.to(dt)
    hp = rows[..., RI["hp"]].to(dt).clamp(0.0, 1.0)
    mp = rows[..., RI["mp"]].to(dt).clamp(0.0, 1.0)
    dhp = torch.zeros((M, K), dtype=dt, device=dev) if ctx_dhp is None else ctx_dhp.to(dt).clamp(-1.0, 1.0)
    dmp = torch.zeros((M, K), dtype=dt, device=dev) if ctx_dmp is None else ctx_dmp.to(dt).clamp(-1.0, 1.0)

    in_m = rows[..., RI["m"]] > 0.5
    is_r = rows[..., RI["r"]] > 0.5
    is_s = rows[..., RI["s"]] > 0.5
    stand = mk & ~is_r & ~is_s
    own_u = stand & ((rows[..., RI["own_group"]] > 0.5) | (rows[..., RI["own_other"]] > 0.5))
    own_non_lord = own_u & ~(rows[..., RI["p36"]] > 0.5)
    en_u = stand & ((rows[..., RI["enemy_target"]] > 0.5) | (rows[..., RI["enemy_other"]] > 0.5))
    own_sh = own_u & ((rows[..., RI["p39"]] > 0.5) | (rows[..., RI["p29"]] > 1e-4))

    c_t = cfg()
    pos_m = float(c_t["pos_m"])
    size_m = float(c_t["size_m"])
    spd_ms = float(c_t["speed_ms"])
    s_m = rows[..., RI["right"]].float() * pos_m
    f_m = rows[..., RI["forward"]].float() * pos_m
    vs_m = rows[..., RI["v_right"]].float() * spd_ms
    vf_m = rows[..., RI["v_forward"]].float() * spd_ms
    b_deg = torch.rad2deg(torch.atan2(rows[..., RI["front_sin"]].float(), rows[..., RI["front_cos"]].float()))
    front_m = rows[..., RI["front"]].float() * size_m
    depth_m = rows[..., RI["depth"]].float() * size_m
    gap_kk = geometry.rect_gap(s_m, f_m, b_deg, front_m, depth_m)      # [M, a, k]
    dist_kk = torch.sqrt((s_m[:, :, None] - s_m[:, None, :]) ** 2 + (f_m[:, :, None] - f_m[:, None, :]) ** 2)

    own_melee = own_non_lord & ~own_sh
    ally_eng = own_melee[:, :, None] & (gap_kk <= 36.0)                # [M, a, k]
    ally_near_k_b = ally_eng.any(dim=1)                                # [M, K]
    inf_f = torch.full((M, K, K), 1e9, dtype=dt, device=dev)
    ally_min_hp = torch.where(ally_eng, hp[:, :, None].expand(M, K, K), inf_f).amin(dim=1)
    ally_hp_danger = torch.where(ally_near_k_b, (1.0 - ally_min_hp).clamp(0.0, 1.0), torch.zeros_like(hp))
    ally_min_mp = torch.where(ally_eng, mp[:, :, None].expand(M, K, K), inf_f).amin(dim=1)
    ally_mp_danger = torch.where(ally_near_k_b, (1.0 - ally_min_mp).clamp(0.0, 1.0), torch.zeros_like(mp))
    ally_min_dhp = torch.where(ally_eng, dhp[:, :, None].expand(M, K, K), inf_f).amin(dim=1)
    ally_dhp_drop = torch.where(ally_near_k_b, (-ally_min_dhp * 3.0).clamp(0.0, 1.0), torch.zeros_like(hp))
    ally_min_dmp = torch.where(ally_eng, dmp[:, :, None].expand(M, K, K), inf_f).amin(dim=1)
    ally_dmp_drop = torch.where(ally_near_k_b, (-ally_min_dmp * 3.0).clamp(0.0, 1.0), torch.zeros_like(mp))

    # Smooth 75m proximity-weighted friendly-melee vs enemy strength around k (ZERO hard step cutoff!)
    w75 = (1.0 - dist_kk.to(dt) / 75.0).clamp(0.0, 1.0)
    own_str_75 = (hp[:, :, None] * own_melee[:, :, None].to(dt) * w75).sum(dim=1)
    en_str_75 = (hp[:, :, None] * en_u[:, :, None].to(dt) * w75).sum(dim=1)
    local_outnum = torch.where(
        en_u,
        (en_str_75 - own_str_75) / (en_str_75 + own_str_75 + 1e-6),
        torch.zeros_like(hp),
    ).clamp(-1.0, 1.0)
    min_ally_d = torch.where(own_melee[:, :, None], dist_kk.to(dt), inf_f).amin(dim=1)
    has_own_mel = own_melee.any(dim=1, keepdim=True)
    min_ally_d_norm = torch.where(has_own_mel, (1.0 - min_ally_d / 90.0).clamp(0.0, 1.0), torch.zeros_like(hp))

    # Continuous corridor screen cover between shooter g and enemy k:
    # does standing friendly melee stand along the approach lane from k to g (no hard 25m/45m cliff!)?
    gs = s_m.gather(1, gr)[:, :, None]                                 # [M, G, 1]
    gf = f_m.gather(1, gr)[:, :, None]                                 # [M, G, 1]
    dx_gk = s_m[:, None, :] - gs                                       # [M, G, K] g -> k
    dz_gk = f_m[:, None, :] - gf
    d_gk = torch.sqrt(dx_gk * dx_gk + dz_gk * dz_gk).clamp(min=1e-6)   # [M, G, K]
    ux_gk = dx_gk / d_gk
    uz_gk = dz_gk / d_gk
    # Relative vector g -> ally a: [M, G, 1, A]
    dx_ga = s_m[:, None, None, :] - gs[:, :, :, None]
    dz_ga = f_m[:, None, None, :] - gf[:, :, :, None]
    along_a = dx_ga * ux_gk[:, :, :, None] + dz_ga * uz_gk[:, :, :, None]
    across_a = (dx_ga * (-uz_gk[:, :, :, None]) + dz_ga * ux_gk[:, :, :, None]).abs()
    in_corridor = (
        own_melee[:, None, None, :]
        & (along_a >= 4.0)
        & (along_a <= d_gk[:, :, :, None] + 15.0)
        & (across_a <= 34.0)
    )
    # Also weight closer lateral interceptors higher
    lat_w = (1.0 - across_a / 36.0).clamp(0.0, 1.0)
    screen_cover_gk = (hp[:, None, None, :] * in_corridor.to(dt) * lat_w.to(dt)).sum(dim=-1).clamp(0.0, 1.5) / 1.5

    # Closing velocity of enemy k directly toward shooter g (positive = charging straight at shooter!)
    k_closing_to_g = (
        (vs_m[:, None, :] * (-ux_gk) + vf_m[:, None, :] * (-uz_gk)) / 5.0
    ).clamp(-1.0, 1.5).to(dt)

    my_rng_m = (my_p29 * 500.0).clamp(min=50.0)[..., None]             # [M, G, 1]
    k_dist_to_sh_norm = (1.0 - d_gk.to(dt) / my_rng_m).clamp(0.0, 1.0)
    sh_d_min = torch.where(own_sh[:, :, None], dist_kk.to(dt), inf_f).amin(dim=1)
    has_own_sh = own_sh.any(dim=1, keepdim=True)
    k_near_any_sh = torch.where(has_own_sh, (1.0 - sh_d_min / 100.0).clamp(0.0, 1.0), torch.zeros_like(hp))

    if prev_row is not None:
        k_idx = torch.arange(K, device=dev)[None, None, :]
        has_prev_b = prev_row >= 0                                     # [M, G]
        is_prev_tgt = (has_prev_b[:, :, None] & (k_idx == prev_row[:, :, None])).to(dt)
        k_hp_thr = (
            (rows[..., RI["p47"]] > 0.5)
            | (
                (rows[..., RI["p39"]] > 0.5)
                & (rows[..., RI["p55"]] < 0.5)
                & ((rows[..., RI["p29"]] >= (0.40 - 1e-6)) | (rows[..., RI["p66"]] > 0.5) | (missile_blast_norm(rows) > 1e-6))
            )
        )
        prev_is_hp = (k_hp_thr.gather(1, prev_row.clamp(min=0)) & has_prev_b).to(dt)[:, :, None].expand(M, G, K)
    else:
        z_mgk = torch.zeros((M, G, K), dtype=dt, device=dev)
        is_prev_tgt = prev_is_hp = z_mgk

    # Global observable breakthrough-threat context across open targets (mirrors cb_pair_feats's `has_hi_prio_open`!):
    # High ONLY when a non-ranged standing enemy approaches our shooter UNSCREENED (`screen_cover_gk` low)
    # AND without friendly melee nearby (`local_outnum > 0`), near 0.0 on screened Twin A & legacy drills!
    k_is_melee_foe = en_u & ~(rows[..., RI["p39"]] > 0.5) & ~(rows[..., RI["p47"]] > 0.5) & ~(rows[..., RI["p36"]] > 0.5)
    near_g_90 = (1.0 - d_gk.to(dt) / 90.0).clamp(0.0, 1.0)
    unscr_out = (local_outnum[:, None, :]).clamp(0.0, 1.0)
    # Require enemy actually advancing toward shooter (closing > 0.15 -> ~0 on static t=0 old-drill scenes!)
    adv_g = ((k_closing_to_g - 0.15) / 0.50).clamp(0.0, 1.0)
    unscr_threat_gk = (
        k_is_melee_foe[:, None, :].to(dt)
        * (1.0 - screen_cover_gk).clamp(0.0, 1.0)
        * unscr_out
        * near_g_90
        * adv_g
        * 3.5
    ).clamp(0.0, 1.0)
    opn_eff = opn.bool() if opn is not None else mk[:, None, :].expand(M, G, K)
    max_crisis_open = torch.where(opn_eff, unscr_threat_gk, torch.zeros_like(unscr_threat_gk)).amax(dim=-1, keepdim=True).expand(M, G, K)

    def _ex(t):
        return t[:, None, :].expand(M, G, K)

    feats = torch.stack([
        _ex(hp * mk_f),
        _ex(mp * mk_f),
        _ex((dhp * 2.0).clamp(-1.0, 1.0) * mk_f),
        _ex((dmp * 2.0).clamp(-1.0, 1.0) * mk_f),
        _ex(in_m.to(dt) * mk_f),
        screen_cover_gk * _ex(mk_f),
        _ex(ally_hp_danger * mk_f),
        _ex(ally_mp_danger * mk_f),
        _ex(ally_dhp_drop * mk_f),
        _ex(ally_dmp_drop * mk_f),
        _ex(local_outnum * mk_f),
        k_dist_to_sh_norm,
        _ex(k_near_any_sh * mk_f),
        is_prev_tgt,
        k_closing_to_g * _ex(mk_f),
        _ex(min_ally_d_norm * mk_f),
        prev_is_hp,
        max_crisis_open,
    ], dim=-1)
    return feats, is_ranged_g


def lord_rescue_pair_feats(
    rows,
    g_row,
    pair,
    own_lord_obs,
    own_lord_gap_k,
    own_lord_dist_k,
    mask=None,
    opn=None,
):
    """([M, G, K, LORD_PAIR_DIM=18] float, [M, G, 1] bool is_melee_g):
    Generic observable contextual Lord-Rescue features for G0 melee infantry (`~is_ranged_g & ~is_lord_g`).
    Separates observation (from `full_raw`) from command authority (G0 NEVER commands G1!).
    100% world-rotation invariant & sim == TacticChain parity; returns None-equivalent zero mask on G1/G2."""
    RI = RW.RI
    M, K, _ = rows.shape
    G = g_row.shape[1]
    dt = rows.dtype
    dev = rows.device
    gr = g_row.clamp(min=0)

    my_p39 = rows[..., RI["p39"]].gather(1, gr) > 0.5
    my_p29 = rows[..., RI["p29"]].gather(1, gr)
    my_p36 = rows[..., RI["p36"]].gather(1, gr) > 0.5
    is_melee_g = (~my_p39 & ~(my_p29 > 1e-4) & ~my_p36)[..., None]     # [M, G, 1]
    if own_lord_obs is None or not bool(is_melee_g.any()):
        return torch.zeros((M, G, K, LORD_PAIR_DIM), dtype=dt, device=dev), torch.zeros_like(is_melee_g)

    mk = mask.bool() if mask is not None else torch.ones((M, K), dtype=torch.bool, device=dev)
    mk_f = mk.to(dt)
    hp = rows[..., RI["hp"]].to(dt).clamp(0.0, 1.0)
    in_m = rows[..., RI["m"]] > 0.5
    is_r = rows[..., RI["r"]] > 0.5
    is_s = rows[..., RI["s"]] > 0.5
    stand = mk & ~is_r & ~is_s
    own_u = stand & ((rows[..., RI["own_group"]] > 0.5) | (rows[..., RI["own_other"]] > 0.5))
    own_sh = own_u & ((rows[..., RI["p39"]] > 0.5) | (rows[..., RI["p29"]] > 1e-4))
    own_mel = own_u & ~own_sh & ~(rows[..., RI["p36"]] > 0.5)
    en_u = stand & ((rows[..., RI["enemy_target"]] > 0.5) | (rows[..., RI["enemy_other"]] > 0.5))
    en_mel_free = en_u & ~in_m & ~(rows[..., RI["p39"]] > 0.5) & ~(rows[..., RI["p47"]] > 0.5)

    obs = own_lord_obs.to(dt)                                          # [M, 8]
    has_l = obs[:, 0]                                                  # [M]
    l_hp = obs[:, 1]
    l_mp = obs[:, 2]
    l_dhp = obs[:, 3]
    l_dmp = obs[:, 4]
    l_eng = obs[:, 5]

    gap_l = own_lord_gap_k.to(dt)                                      # [M, K]
    dist_l = own_lord_dist_k.to(dt)                                    # [M, K]
    k_eng_lord = (1.0 - gap_l / 18.0).clamp(0.0, 1.0) * mk_f           # [M, K]: 1.0 if k is fighting own lord!
    k_near_lord = (1.0 - gap_l / 55.0).clamp(0.0, 1.0) * mk_f          # [M, K]
    k_is_lord = ((rows[..., RI["p36"]] > 0.5) & en_u).to(dt)           # [M, K]
    hp_disadv = (hp - l_hp[:, None]).clamp(-1.0, 1.0) * k_eng_lord     # [M, K]: >0 when enemy k healthier than our lord

    # Own-lord local melee balance within 35m edge gap EXCLUDING unit g itself (positive = lord outnumbered / unassisted!)
    w35 = (1.0 - gap_l / 35.0).clamp(0.0, 1.0)                         # [M, K]
    en_l35 = (hp * en_u.to(dt) * w35).sum(dim=1)[:, None]              # [M, 1]
    k_idx = torch.arange(K, device=dev)[None, None, :]
    other_mel_l = own_mel[:, None, :] & (k_idx != gr[:, :, None])      # [M, G, K]
    own_l35 = (hp[:, None, :] * other_mel_l.to(dt) * w35[:, None, :]).sum(dim=-1)  # [M, G]
    lord_outnum_g = ((en_l35 - own_l35) / (en_l35 + own_l35 + 1e-6)).clamp(-1.0, 1.0) * has_l[:, None]

    # Unit g's distance to own lord & to enemy k (exact meters)
    g_dist_l = dist_l.gather(1, gr)                                    # [M, G]
    g_near_lord = ((1.0 - g_dist_l / 110.0).clamp(0.0, 1.0) * has_l[:, None])[:, :, None].expand(M, G, K)
    pos_m = float(cfg()["pos_m"])
    s_m = rows[..., RI["right"]].float() * pos_m
    f_m = rows[..., RI["forward"]].float() * pos_m
    dist_kk = torch.sqrt((s_m[:, :, None] - s_m[:, None, :]) ** 2 + (f_m[:, :, None] - f_m[:, None, :]) ** 2)
    dist_gk_all = dist_kk.gather(1, gr[:, :, None].expand(M, G, K))    # [M, G, K]
    g_near_k = (1.0 - dist_gk_all.to(dt) / 110.0).clamp(0.0, 1.0)
    k_cnt = pair[..., 5].to(dt)                                        # [M, G, K] existing strikers on k

    # Crucial Twin B feature: does unit g currently screen an UNSCREENED free enemy approaching g's own line
    # (NOT the enemy fighting our lord!)? If high, pulling g off the line to help the lord collapses our front!
    # Free enemies within 65m of g that are NOT already on our lord (gap_l > 18m)
    en_front_mask = en_mel_free[:, None, :] & (gap_l[:, None, :] > 18.0) & (dist_gk_all <= 65.0)
    front_w = (1.0 - dist_gk_all.to(dt) / 65.0).clamp(0.0, 1.0)
    g_front_threat = (hp[:, None, :] * en_front_mask.to(dt) * front_w).sum(dim=-1).clamp(0.0, 2.0) / 2.0  # [M, G]
    # Other standing own melee within 45m of g (excluding g itself) who can hold the line if g leaves
    other_mel = other_mel_l & (dist_gk_all <= 45.0)
    g_ally_cover = (hp[:, None, :] * other_mel.to(dt)).sum(dim=-1).clamp(0.0, 2.0) / 2.0  # [M, G]

    # Global crisis signal on open targets: is an open enemy actively killing our low-HP / outnumbered lord?
    opn_eff = opn.bool() if opn is not None else mk[:, None, :].expand(M, G, K)
    crisis_gk = (
        k_eng_lord[:, None, :]
        * (1.0 - l_hp[:, None, None]).clamp(0.0, 1.0)
        * (0.5 + 0.5 * lord_outnum_g[:, :, None].clamp(0.0, 1.0))
    )
    any_lord_crisis = torch.where(opn_eff, crisis_gk, torch.zeros((M, G, K), dtype=dt, device=dev)).amax(dim=-1, keepdim=True).expand(M, G, K)

    def _ex_m(t):
        return t[:, None, None].expand(M, G, K)

    def _ex_k(t):
        return t[:, None, :].expand(M, G, K)

    def _ex_g(t):
        return t[:, :, None].expand(M, G, K)

    feats = torch.stack([
        _ex_m(has_l),
        _ex_m(l_hp),
        _ex_m(l_mp),
        _ex_m(l_dhp),
        _ex_m(l_dmp),
        _ex_m(l_eng),
        _ex_k(k_eng_lord),
        _ex_k(k_near_lord),
        _ex_k(k_is_lord),
        _ex_k(hp * mk_f),
        _ex_k(hp_disadv),
        g_near_lord,
        g_near_k,
        _ex_g(lord_outnum_g),
        _ex_g(g_front_threat),
        _ex_g(g_ally_cover),
        k_cnt,
        any_lord_crisis,
    ], dim=-1)
    active_g = is_melee_g & (has_l[:, None, None] > 0.5)
    return feats, active_g


def build_shooter_screen_static(
    S_full,
    cd_r,
    own_side_r,
    my_slots,
    rr_slot,
    rr_mask,
):
    """Compute 100% observable, world-rotation-invariant shooter-screening & rescue static features from FULL army state
    (sim == WH3 HybridChain 1:1 parity, independent of own-lord status or local top-K truncation).

    Args:
      S_full     [R, N, RAW] float: full army raw state per active tactic row
      cd_r       [R, N, 69]  float: passport cards per active tactic row
      own_side_r [R, 1]      long : own side id (1 or 2)
      my_slots   [R, G]      long : battle slot of each unit g in the group (-1 if empty)
      rr_slot    [R, K]      long : battle slot of each row k in fx (-1 if empty)
      rr_mask    [R, K]      bool : valid row mask in fx

    Returns:
      screen_static      [R, G, K, 16] float32
      screen_crisis_base [R, G, K]     float32 (used to compute live `max_sh_crisis_open` over Walk `op`)
      screen_has_sh      [R]           bool    (True when at least one standing own shooter exists)
    """
    from net.tactic import raw as TR
    from sim import geometry as _sim_geom

    I_r = TR.I
    R, N, _ = S_full.shape
    G = my_slots.shape[1]
    K = rr_slot.shape[1]
    dev = S_full.device
    dt = torch.float32

    side_f = S_full[..., I_r["side"]].round().long()
    alive = S_full[..., I_r["alive"]] > 0
    stand = alive & ~(S_full[..., I_r["r"]] > 0) & ~(S_full[..., I_r["s"]] > 0)
    vis = S_full[..., I_r["vis"]] > 0
    in_m = S_full[..., I_r["m"]] > 0

    own_st = stand & (side_f == own_side_r) & (own_side_r > 0)
    en_st = stand & (side_f != own_side_r) & (side_f > 0) & vis

    is_sh_n = (cd_r[..., 39] > 0.5) | (cd_r[..., 29] > 1e-4)
    is_lord_n = cd_r[..., 36] > 0.5
    own_sh_n = own_st & is_sh_n                                              # [R, N]
    own_mel_n = own_st & ~is_sh_n                                            # [R, N] (infantry + own lord)
    has_sh = own_sh_n.any(dim=1)                                             # [R]

    z_stat = torch.zeros((R, G, K, SCREEN_STATIC_DIM), dtype=dt, device=dev)
    z_cris = torch.zeros((R, G, K), dtype=dt, device=dev)
    if not bool(has_sh.any()):
        return z_stat, z_cris, has_sh

    x = S_full[..., I_r["x"]].float()
    z = S_full[..., I_r["z"]].float()
    vx = S_full[..., I_r["vx"]].float()
    vz = S_full[..., I_r["vz"]].float()
    hp = S_full[..., I_r["hp"]].float().clamp(0.0, 1.0)
    run_n = S_full[..., I_r["run"]].float().clamp(min=1.0)
    cost_n = cd_r[..., 27].float().clamp(0.0, 1.0)
    rng_n = cd_r[..., 29].float().clamp(0.0, 1.0)
    rng_m = (rng_n * 500.0).clamp(min=0.0)

    gap_nn = _sim_geom.rect_gap(
        x, z, S_full[..., I_r["b"]].float(), S_full[..., I_r["front"]].float(), S_full[..., I_r["depth"]].float()
    )                                                                        # [R, N, N]
    dx_nn = x[:, None, :] - x[:, :, None]                                    # [R, i, j]: i -> j
    dz_nn = z[:, None, :] - z[:, :, None]
    dist_nn = torch.sqrt(dx_nn * dx_nn + dz_nn * dz_nn).clamp(min=1e-4)      # [R, i, j]

    # Map row k -> battle slot s_k [R, K]
    sk = rr_slot.clamp(min=0)                                                # [R, K]
    mg = my_slots.clamp(min=0)                                               # [R, G]
    g_on = my_slots >= 0                                                     # [R, G]
    k_en = rr_mask & en_st.gather(1, sk)                                     # [R, K] visible standing enemy

    # Per-enemy k -> nearest standing own shooter s (excluding g itself when g is a shooter? Computed per (r, k)
    # first over ALL standing own shooters, then for engaged shooter we also exclude g via self-check when g==s_best).
    # Better: compute nearest OTHER standing own shooter for each (g, k) cleanly without O(R*G*K*N) blowup:
    # For each k, find top-2 nearest own shooters (s1, s2); if g == s1, pick s2 (if valid), else s1!
    inf_f = torch.full((R, K, N), 1e6, dtype=dt, device=dev)
    gap_kn = gap_nn.gather(1, sk[:, :, None].expand(R, K, N))                # [R, K, N]: gap(k, n)
    dist_kn = dist_nn.gather(1, sk[:, :, None].expand(R, K, N))              # [R, K, N]: dist(k, n)

    # (A) Nearest standing own shooter (top-2 so shooter g never treats itself as "another shooter to rescue")
    sh_gap_kn = torch.where(own_sh_n[:, None, :], gap_kn, inf_f)             # [R, K, N]
    k2 = min(2, N)
    top_g, top_i = sh_gap_kn.topk(k2, dim=2, largest=False)                  # [R, K, k2]
    s1_gap = top_g[:, :, 0]                                                  # [R, K]
    s1_idx = top_i[:, :, 0]                                                  # [R, K]
    if k2 == 2:
        s2_gap = top_g[:, :, 1]
        s2_idx = top_i[:, :, 1]
    else:
        s2_gap = torch.full_like(s1_gap, 1e6)
        s2_idx = s1_idx

    # (B) Nearest own shooter CURRENTLY IN MELEE (`m > 0`) with enemy k (also top-2 for self-exclusion)
    own_sh_m_n = own_sh_n & in_m                                             # [R, N]
    sh_mgap_kn = torch.where(own_sh_m_n[:, None, :], gap_kn, inf_f)
    mtop_g, mtop_i = sh_mgap_kn.topk(k2, dim=2, largest=False)
    m1_gap, m1_idx = mtop_g[:, :, 0], mtop_i[:, :, 0]
    if k2 == 2:
        m2_gap, m2_idx = mtop_g[:, :, 1], mtop_i[:, :, 1]
    else:
        m2_gap, m2_idx = torch.full_like(m1_gap, 1e6), m1_idx

    # Select per-(g, k) target shooter `s_idx [R, G, K]` & `s_gap [R, G, K]` (excluding self if g == s1)
    same_s1 = (my_slots[:, :, None] == s1_idx[:, None, :]) & g_on[:, :, None]
    s_idx = torch.where(same_s1, s2_idx[:, None, :], s1_idx[:, None, :])     # [R, G, K]
    s_gap = torch.where(same_s1, s2_gap[:, None, :], s1_gap[:, None, :])     # [R, G, K]
    has_other_sh = s_gap < 1e5                                               # [R, G, K]

    same_m1 = (my_slots[:, :, None] == m1_idx[:, None, :]) & g_on[:, :, None]
    ms_idx = torch.where(same_m1, m2_idx[:, None, :], m1_idx[:, None, :])    # [R, G, K]
    ms_gap = torch.where(same_m1, m2_gap[:, None, :], m1_gap[:, None, :])    # [R, G, K]

    k_m_f = in_m.gather(1, sk).to(dt)[:, None, :].expand(R, G, K)            # [R, G, K]
    k_en_f = k_en.to(dt)[:, None, :].expand(R, G, K)
    # Feature 0: k_eng_sh (requires BOTH enemy k AND own shooter s to have m > 0 and gap <= 14m!)
    k_eng_sh = ((1.0 - ms_gap / 14.0).clamp(0.0, 1.0) * k_m_f * k_en_f)       # [R, G, K]
    ms_c = ms_idx.clamp(min=0)
    s_c = s_idx.clamp(min=0)
    # Gather shooter cost/hp/range on [R, G, K]
    r_ar = torch.arange(R, device=dev)[:, None, None]
    eng_mask_f = (k_eng_sh > 1e-4).to(dt)
    k_eng_sh_cost = cost_n[r_ar, ms_c] * eng_mask_f                          # Feature 1
    k_eng_sh_hp = hp[r_ar, ms_c] * eng_mask_f                                # Feature 2
    k_near_sh = (1.0 - s_gap / 140.0).clamp(0.0, 1.0) * has_other_sh.to(dt) * k_en_f  # Feature 3

    # Feature 4 & 5: Relative closing speed `(v_k - v_sh) . unit(k -> sh)` & ETA to shooter (0 when moving away!)
    kx = x.gather(1, sk)[:, None, :]                                         # [R, 1, K]
    kz = z.gather(1, sk)[:, None, :]
    kvx = vx.gather(1, sk)[:, None, :]
    kvz = vz.gather(1, sk)[:, None, :]
    sx = x[r_ar, s_c]                                                        # [R, G, K]
    sz = z[r_ar, s_c]
    svx = vx[r_ar, s_c]
    svz = vz[r_ar, s_c]
    dx_ks = sx - kx
    dz_ks = sz - kz
    d_ks = torch.sqrt(dx_ks * dx_ks + dz_ks * dz_ks).clamp(min=1e-4)
    ux_ks = dx_ks / d_ks
    uz_ks = dz_ks / d_ks
    rel_closing_mps = (kvx - svx) * ux_ks + (kvz - svz) * uz_ks              # m/s
    k_closing_sh = (rel_closing_mps / 5.0).clamp(-1.0, 1.5) * has_other_sh.to(dt) * k_en_f  # Feature 4
    adv_mask = (rel_closing_mps > 0.25) & has_other_sh & k_en[:, None, :]
    eta_ks = torch.where(adv_mask, (s_gap / rel_closing_mps.clamp(min=0.25)).clamp(0.0, 60.0), torch.full_like(s_gap, 60.0))
    k_eta_sh = torch.where(adv_mask, (1.0 - eta_ks / 60.0).clamp(0.0, 1.0), torch.zeros_like(s_gap))  # Feature 5

    # Feature 6: k_sh_unscreened — corridor `k -> s1` cover by OTHER own melee units (excluding g!)
    # Computed on [R, K, N] for s1_idx (and adjusted for g's own contribution so g never thinks ITSELF is already covering!)
    s1x = x.gather(1, s1_idx.clamp(min=0))[:, :, None]                       # [R, K, 1]
    s1z = z.gather(1, s1_idx.clamp(min=0))[:, :, None]
    kx_k = x.gather(1, sk)[:, :, None]
    kz_k = z.gather(1, sk)[:, :, None]
    dx_k1 = s1x - kx_k
    dz_k1 = s1z - kz_k
    d_k1 = torch.sqrt(dx_k1 * dx_k1 + dz_k1 * dz_k1).clamp(min=1e-4)
    ux_k1 = dx_k1 / d_k1
    uz_k1 = dz_k1 / d_k1
    dx_ka = x[:, None, :] - kx_k                                             # [R, K, N]: k -> ally a
    dz_ka = z[:, None, :] - kz_k
    along_a = dx_ka * ux_k1 + dz_ka * uz_k1
    across_a = (dx_ka * (-uz_k1) + dz_ka * ux_k1).abs()
    in_corr = own_mel_n[:, None, :] & (along_a >= 4.0) & (along_a <= d_k1 + 15.0) & (across_a <= 34.0)
    lat_w = (1.0 - across_a / 36.0).clamp(0.0, 1.0)
    corr_contrib = hp[:, None, :] * in_corr.to(dt) * lat_w                   # [R, K, N]
    corr_tot = corr_contrib.sum(dim=2)[:, None, :]                           # [R, 1, K]
    # Subtract g's own corridor contribution when g is in own_mel_n
    g_corr = corr_contrib.permute(0, 2, 1).gather(1, mg[:, :, None].expand(R, G, K)) * g_on[:, :, None].to(dt)
    cover_other = ((corr_tot - g_corr).clamp(min=0.0) / 1.5).clamp(0.0, 1.0)
    k_sh_unscreened = (1.0 - cover_other) * has_other_sh.to(dt) * k_en_f     # Feature 6

    # Feature 7: k_sh_outnum — local enemy vs other-ally melee balance within 55m of s1 (excluding g)
    d_s1_n = dist_nn.gather(1, s1_idx.clamp(min=0)[:, :, None].expand(R, K, N))  # [R, K, N]
    w55 = (1.0 - d_s1_n / 55.0).clamp(0.0, 1.0)
    en_55 = (hp[:, None, :] * en_st[:, None, :].to(dt) * w55).sum(dim=2)[:, None, :]
    own_55_contrib = hp[:, None, :] * own_mel_n[:, None, :].to(dt) * w55
    own_55_tot = own_55_contrib.sum(dim=2)[:, None, :]
    g_55 = own_55_contrib.permute(0, 2, 1).gather(1, mg[:, :, None].expand(R, G, K)) * g_on[:, :, None].to(dt)
    own_55_oth = (own_55_tot - g_55).clamp(min=0.0)
    k_sh_outnum = ((en_55 - own_55_oth) / (en_55 + own_55_oth + 1e-6)).clamp(-1.0, 1.0) * has_other_sh.to(dt) * k_en_f

    # Features 8 & 9: target shooter cost & range (pure raw observable traits, no hardcoded priority score!)
    k_tgt_sh_cost = cost_n[r_ar, s_c] * has_other_sh.to(dt) * k_en_f
    k_tgt_sh_range = rng_n[r_ar, s_c] * has_other_sh.to(dt) * k_en_f

    # Feature 10: k_is_lord_near_sh
    k_is_lord = is_lord_n.gather(1, sk).to(dt)[:, None, :].expand(R, G, K)
    k_is_lord_near_sh = k_is_lord * torch.maximum(k_eng_sh, k_near_sh)

    # Features 11 & 12: g_intercept_adv & g_dist_k_norm
    dist_gk = dist_nn.gather(1, mg[:, :, None].expand(R, G, N)).gather(2, sk[:, None, :].expand(R, G, K))  # [R, G, K]
    g_run = run_n.gather(1, mg)[:, :, None]                                  # [R, G, 1]
    g_rng_m = rng_m.gather(1, mg)[:, :, None]                                # [R, G, 1]
    g_is_sh = is_sh_n.gather(1, mg)[:, :, None]                              # [R, G, 1]
    g_is_lord = is_lord_n.gather(1, mg)[:, :, None]                          # [R, G, 1]
    eta_gk = (dist_gk / g_run.clamp(min=1.0)).clamp(0.0, 90.0)
    mel_int_adv = torch.where(adv_mask, ((eta_ks - eta_gk) / 30.0).clamp(-1.0, 1.0), torch.zeros_like(eta_gk))
    sh_in_rng_adv = ((dist_gk <= g_rng_m.clamp(min=1.0)).to(dt) * 2.0 - 1.0) * (k_eng_sh > 0.0).to(dt)
    g_intercept_adv = torch.where(g_is_sh, sh_in_rng_adv, mel_int_adv) * g_on[:, :, None].to(dt) * k_en_f
    g_dist_k_norm = (1.0 - dist_gk / 140.0).clamp(0.0, 1.0) * g_on[:, :, None].to(dt) * k_en_f

    # Feature 13: g_front_hold_cost — unscreened free enemy near g (excluding k) weighted by lack of nearby ally cover
    d_gn = dist_nn.gather(1, mg[:, :, None].expand(R, G, N))                 # [R, G, N]
    en_free_n = en_st & ~in_m & ~is_sh_n                                     # [R, N]
    w65 = (1.0 - d_gn / 65.0).clamp(0.0, 1.0)
    en_g_tot = (hp[:, None, :] * en_free_n[:, None, :].to(dt) * w65).sum(dim=2, keepdim=True)  # [R, G, 1]
    # Subtract enemy k's own contribution so k doesn't inflate g_front_hold_cost against itself
    k_w65 = (1.0 - dist_gk / 65.0).clamp(0.0, 1.0) * (hp.gather(1, sk) * en_free_n.gather(1, sk).to(dt))[:, None, :]
    en_g_other = (en_g_tot - k_w65).clamp(min=0.0)
    # Nearby other standing own melee within 45m of g
    n_ar = torch.arange(N, device=dev)[None, None, :]
    oth_ally_45 = own_mel_n[:, None, :] & (n_ar != my_slots[:, :, None]) & (d_gn <= 45.0)
    ally_cov_g = (hp[:, None, :] * oth_ally_45.to(dt)).sum(dim=2, keepdim=True).clamp(0.0, 2.0) / 2.0
    g_front_hold_cost = ((en_g_other / 1.5).clamp(0.0, 1.0) * (1.0 - 0.5 * ally_cov_g)) * g_on[:, :, None].to(dt) * k_en_f

    # Feature 14: k_in_melee_not_sh
    k_in_melee_not_sh = k_m_f * (1.0 - eng_mask_f) * k_en_f

    # Feature 15: g_role_code (+1.0 melee inf, +0.5 lord, -1.0 shooter)
    g_role = torch.where(g_is_sh, torch.full_like(g_run, -1.0),
                         torch.where(g_is_lord, torch.full_like(g_run, 0.5), torch.ones_like(g_run)))
    g_role = g_role.expand(R, G, K) * g_on[:, :, None].to(dt)

    # Observable base crisis indicator per (g, k) for live Walk max over `op`
    screen_crisis_base = torch.maximum(
        k_eng_sh,
        k_near_sh * k_sh_unscreened * k_closing_sh.clamp(0.0, 1.0),
    ) * has_other_sh.to(dt) * k_en_f

    static = torch.stack([
        k_eng_sh,
        k_eng_sh_cost,
        k_eng_sh_hp,
        k_near_sh,
        k_closing_sh,
        k_eta_sh,
        k_sh_unscreened,
        k_sh_outnum,
        k_tgt_sh_cost,
        k_tgt_sh_range,
        k_is_lord_near_sh,
        g_intercept_adv,
        g_dist_k_norm,
        g_front_hold_cost,
        k_in_melee_not_sh,
        g_role,
    ], dim=-1)                                                               # [R, G, K, 16]
    # Zero out rows where has_sh is False
    h_m = has_sh[:, None, None].to(dt)
    return static * h_m[..., None], screen_crisis_base * h_m, has_sh


def _direct_los_open_frac(px, pz, gh_g, v_g, rng_g, g_slot, S_full, own_stand, en_in_rng, nav_list=None, card=None, unit_height=None):
    """[M, G] float in [0, 1]: fraction of `en_in_rng` ([M, G, N] bool) that are within `rng_g + 10.0` of candidate
    world point `(px, pz)` AND NOT direct-fire LOS-blocked by any standing own unit `own_stand` ([M, N], excluding
    `g_slot` itself). Uses exact `shootgrp.line_closed_raw` ballistic arc + ground-height clearance (100% sim==bridge)."""
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    I = TR.I
    M, G = px.shape
    N = S_full.shape[1]
    dev = px.device
    dt = px.dtype

    n_en = en_in_rng.float().sum(dim=-1)                                       # [M, G]
    if not bool((n_en > 0).any()):
        return torch.zeros((M, G), dtype=dt, device=dev)

    x_n = S_full[..., I["x"]].float()                                          # [M, N]
    z_n = S_full[..., I["z"]].float()
    gh_n = S_full[..., I["gh"]].float()
    fr_n = S_full[..., I["front"]].float()
    dp_n = S_full[..., I["depth"]].float().clamp(min=2.0)

    # Candidate point p [M, G, 1] -> enemy j [M, 1, N]
    dx = x_n[:, None, :] - px[:, :, None]                                      # [M, G, N]
    dz = z_n[:, None, :] - pz[:, :, None]
    L = torch.sqrt(dx * dx + dz * dz).clamp(min=1e-6)
    ux, uz = dx / L, dz / L
    in_r = en_in_rng & (L <= (rng_g[:, :, None] + 20.0))

    # Candidate point p [M, G, 1] -> friend f [M, 1, N]
    fx_f = x_n[:, None, :] - px[:, :, None]                                    # [M, G, N]
    fz_f = z_n[:, None, :] - pz[:, :, None]
    # along/across [M, G, j, f]
    along = fx_f[:, :, None, :] * ux[:, :, :, None] + fz_f[:, :, None, :] * uz[:, :, :, None]
    across = (fx_f[:, :, None, :] * (-uz[:, :, :, None]) + fz_f[:, :, None, :] * ux[:, :, :, None]).abs()
    hw = (fr_n * 0.5)[:, None, None, :]
    n_idx = torch.arange(N, device=dev)[None, None, :]
    not_self = (n_idx != g_slot[:, :, None])[:, :, None, :]                    # [M, G, 1, f]
    blk = (
        own_stand[:, None, None, :]
        & not_self
        & in_r[:, :, :, None]
        & (along > SG.LINE_MARGIN_M)
        & (along < (L[:, :, :, None] - SG.LINE_MARGIN_M))
        & (across < hw)
    )
    if bool(blk.any()):
        L4 = L[:, :, :, None]
        hd4 = (dp_n * 0.5)[:, None, None, :]
        gh_i = gh_g[:, :, None, None] + 1.5
        gh_j = gh_n[:, None, :, None] + 1.1
        gh_f_top = gh_n[:, None, None, :] + 2.8
        v2_2 = (2.0 * v_g * v_g)[:, :, None, None]
        arc_low = torch.zeros_like(blk)
        for sgn in (-1.0, 1.0):
            ax = (along + sgn * hd4).clamp(min=0.0)
            ax = torch.minimum(ax, L4)
            y_line = gh_i + (ax / L4) * (gh_j - gh_i)
            y_arc = y_line + (9.81 * ax * (L4 - ax).clamp(min=0.0)) / v2_2
            arc_low = arc_low | (y_arc <= gh_f_top)
        blk = blk & arc_low
    unblk = in_r & ~blk.any(dim=-1)                                            # [M, G, N]
    if nav_list is not None and bool(unblk.any()):
        has_h = [nv is not None and getattr(nv, "_h_arr", None) is not None for nv in nav_list[:M]]
        if any(has_h):
            nz = unblk.nonzero(as_tuple=False)                                 # [K, 3] (m, g, j)
            mi_k, gi_k, ji_k = nz[:, 0], nz[:, 1], nz[:, 2]
            ox_k = px[mi_k, gi_k].float()
            oz_k = pz[mi_k, gi_k].float()
            tx_k = x_n[mi_k, ji_k]
            tz_k = z_n[mi_k, ji_k]
            from sim import missile as _SIM_MIS
            from net.tactic import shootgrp as _SG_MOD
            hm_c, aim_f_c, _, samp_c = _SG_MOD._sim_terrain_los_cfg()
            h0_k = gh_g[mi_k, gi_k].float() + hm_c
            h_tgt_k = _SG_MOD.target_height_of(card, mi_k, ji_k, gh_n, unit_height=unit_height)
            ht_k = gh_n[mi_k, ji_k] + (aim_f_c * h_tgt_k)
            v_k = v_g[mi_k, gi_k].float().clamp(min=1.0)
            L_k = torch.sqrt((tx_k - ox_k) ** 2 + (tz_k - oz_k) ** 2).clamp(min=1.0)
            dh_k = ht_k - h0_k
            tan_k = _SIM_MIS._arc_tan(v_k, L_k, dh_k)
            a_k = ((tan_k * L_k - dh_k) / (L_k * L_k)).clamp(min=0.0)
            ks = torch.arange(1, int(samp_c) + 1, device=dev, dtype=torch.float32) / float(int(samp_c) + 1)
            xs_k = L_k[:, None] * ks[None, :]
            stop_k = xs_k < (L_k[:, None] - 0.1)
            sx_k = ox_k[:, None] + (tx_k - ox_k)[:, None] * ks[None, :]
            sz_k = oz_k[:, None] + (tz_k - oz_k)[:, None] * ks[None, :]
            y_k = h0_k[:, None] + tan_k[:, None] * xs_k - a_k[:, None] * xs_k * xs_k

            uniq_nv = {id(nv): nv for nv in nav_list[:M] if nv is not None and getattr(nv, "_h_arr", None) is not None}
            if len(uniq_nv) == 1 and all(has_h) and len(nav_list) >= M:
                nv0 = next(iter(uniq_nv.values()))
                hit_k = ((nv0.height_at_torch(sx_k, sz_k) > y_k) & stop_k).any(dim=-1)
                unblk = unblk.clone()
                unblk[mi_k, gi_k, ji_k] = ~hit_k
            else:
                unblk = unblk.clone()
                nv_ids = torch.tensor(
                    [id(nav_list[m]) if (m < len(nav_list) and has_h[m]) else 0 for m in range(M)],
                    device=dev, dtype=torch.long,
                )
                pair_nv = nv_ids[mi_k]
                for nid, nv in uniq_nv.items():
                    mk = pair_nv == nid
                    if bool(mk.any()):
                        hit_k = ((nv.height_at_torch(sx_k[mk], sz_k[mk]) > y_k[mk]) & stop_k[mk]).any(dim=-1)
                        unblk[mi_k[mk], gi_k[mk], ji_k[mk]] = ~hit_k
    return (unblk.float().sum(dim=-1) / n_en.clamp(min=1.0)).to(dt)


OPEN_FLANK_POS: bool = False


def pos_reposition_feats(
    S_full, card, rows, g_row, g_slot, g_able, g_melee, g_striking,
    heading, bounds, dhp_full, in_transit_g, cd_active_g, already_adv_b,
    has_open_tgt, mask=None, nav_list=None, unit_height=None,
):
    """Wave 3 (MOVE_FRAME) world-rotation-invariant observable features, strict causal legality mask,
    and candidate world coordinates `(tx, tz)` for the 5 discrete actions:
      0: KEEP (0, 0)
      1: RETREAT_50m (0, -50)          [G2 shooters only]
      2: FLANK_LEFT_50m (-50, +10)     [G2 shooters only]
      3: FLANK_RIGHT_50m (+50, +10)    [G2 shooters only]
      4: ADVANCE_SHIELD_60m (0, +60)   [G0 shielded melee (shield >= 0.30) only]
    100% observable (`sim == bridge` parity), zero side-channels, zero activation on legacy drills."""
    import numpy as np
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.unit import zmap as Z

    I = TR.I
    M, N, _ = S_full.shape
    G = g_slot.shape[1]
    dev = S_full.device
    dt = rows.dtype

    sl_c = g_slot.clamp(min=0)
    on_g = (g_slot >= 0) & g_able
    # Unit g's own observable properties from S_full & card
    x_n = S_full[..., I["x"]].float()
    z_n = S_full[..., I["z"]].float()
    vx_n = S_full[..., I["vx"]].float()
    vz_n = S_full[..., I["vz"]].float()
    hp_n = S_full[..., I["hp"]].float().clamp(0.0, 1.0)
    gh_n = S_full[..., I["gh"]].float()
    ammo_n = S_full[..., I["ammo"]].float()
    alive_n = S_full[..., I["alive"]] > 0
    vis_n = S_full[..., I["vis"]] > 0
    m_n = S_full[..., I["m"]] > 0
    r_n = S_full[..., I["r"]] > 0
    s_n = S_full[..., I["s"]] > 0
    side_n = S_full[..., I["side"]].round().long()
    stand_n = alive_n & ~r_n & ~s_n

    # Own side per row m (derived from g_slot members, fallback 1)
    g_sides = side_n.gather(1, sl_c)
    own_side = torch.where(g_slot >= 0, g_sides, torch.zeros_like(g_sides)).amax(dim=1, keepdim=True)
    own_side = torch.where(own_side > 0, own_side, torch.ones_like(own_side))

    own_stand = stand_n & (side_n == own_side)
    en_stand = stand_n & (side_n != own_side) & (side_n > 0) & vis_n

    p17_n = card[..., SG.SHIELD_COL].float()                                   # shield / 100
    p29_n = card[..., SG.RANGE_COL].float()                                    # range / 500
    p36_n = card[..., SG.LORD_COL].float() > 0.5                               # lord
    p39_n = card[..., SG.CAST_MISSILE_COL].float() > 0.5                       # missile_infantry
    p47_n = card[..., SG.WARMACHINE_COL].float() > 0.5                         # artillery
    p66_n = card[..., SG.DIRECT_COL].float() > 0.5                             # direct fire
    p68_n = card[..., SG.MUZZLE_VEL_COL].float() * 100.0
    v_n = torch.where(p68_n > 1.0, p68_n, torch.full_like(p68_n, 100.0)).clamp(min=30.0)
    rng_n = (p29_n * 500.0).clamp(min=0.0)

    own_sh_n = own_stand & p39_n & (ammo_n > 0)
    own_mel_n = own_stand & ~p39_n & ~p47_n & ~p36_n
    en_rng_n = en_stand & (p39_n | p47_n) & (rng_n > 10.0)
    en_mel_n = en_stand & ~p39_n & ~p47_n

    # Per-unit g attributes [M, G]
    ux = x_n.gather(1, sl_c)
    uz = z_n.gather(1, sl_c)
    ugh = gh_n.gather(1, sl_c)
    uhp = hp_n.gather(1, sl_c)
    ushield = p17_n.gather(1, sl_c)
    urng_norm = p29_n.gather(1, sl_c)
    urng_m = rng_n.gather(1, sl_c)
    uv = v_n.gather(1, sl_c)
    uammo_ok = (ammo_n.gather(1, sl_c) > 0)
    is_ranged_g = p39_n.gather(1, sl_c)
    is_direct_g = is_ranged_g & p66_n.gather(1, sl_c)
    is_lord_g = p36_n.gather(1, sl_c)
    is_melee_g = ~is_ranged_g & ~is_lord_g & ~(p47_n.gather(1, sl_c))

    # Candidate world points (tx, tz) for all 5 actions [M, G, 5, 2]
    shifts_t = torch.tensor(POS_SHIFTS, dtype=torch.float32, device=dev)       # [5, 2]
    h_exp = heading[:, None, None].expand(M, G, POS_ACTIONS)
    tx, tz = Z.world(
        shifts_t[None, None, :, 0].expand(M, G, POS_ACTIONS),
        shifts_t[None, None, :, 1].expand(M, G, POS_ACTIONS),
        ux[:, :, None].expand(M, G, POS_ACTIONS),
        uz[:, :, None].expand(M, G, POS_ACTIONS),
        h_exp,
    )
    cand_xy = torch.stack([tx, tz], dim=-1)                                    # [M, G, 5, 2]

    # Map bounds & NavMap passability for actions 1..4
    in_bounds = torch.ones((M, G, POS_ACTIONS), dtype=torch.bool, device=dev)
    if bounds is not None:
        if torch.is_tensor(bounds):
            lim_t = (bounds.to(dev).float() - 28.0).clamp(min=50.0)
            if lim_t.ndim == 0:
                lim_t = lim_t.view(1, 1, 1)
            elif lim_t.numel() == M:
                lim_t = lim_t.view(M, 1, 1)
            else:
                lim_t = lim_t.reshape(-1)[0].view(1, 1, 1)
            in_bounds[:, :, 1:] = (tx[:, :, 1:].abs() <= lim_t) & (tz[:, :, 1:].abs() <= lim_t)
        else:
            lim = max(50.0, float(bounds) - 28.0)
            in_bounds[:, :, 1:] = (tx[:, :, 1:].abs() <= lim) & (tz[:, :, 1:].abs() <= lim)
    if nav_list is not None:
        # Fast path: when all non-None entries share a single NavMap object (standard training batch),
        # run ONE batched GPU blocked_mask_torch call (0 GPU->CPU->NumPy roundtrips, exact float64/rint parity!).
        uniq_nv = {id(nv): nv for nv in nav_list[:M] if nv is not None and getattr(nv, "has_terrain", False)}
        if len(uniq_nv) == 1 and all(mi < len(nav_list) and nav_list[mi] is not None and getattr(nav_list[mi], "has_terrain", False) for mi in range(M)):
            nv0 = next(iter(uniq_nv.values()))
            xs_g = tx[:, :, 1:]
            zs_g = tz[:, :, 1:]
            xm_g = 0.5 * (ux[:, :, None] + xs_g)
            zm_g = 0.5 * (uz[:, :, None] + zs_g)
            blk_t = nv0.blocked_mask_torch(xs_g, zs_g, r_m=6.0, margin=28.0) | nv0.blocked_mask_torch(xm_g, zm_g, r_m=6.0, margin=28.0)
            in_bounds[:, :, 1:] = in_bounds[:, :, 1:] & ~blk_t
        elif uniq_nv:
            for mi in range(M):
                nv = nav_list[mi] if mi < len(nav_list) else None
                if nv is None or not getattr(nv, "has_terrain", False):
                    continue
                xs_g = tx[mi, :, 1:]
                zs_g = tz[mi, :, 1:]
                xm_g = 0.5 * (ux[mi, :, None] + xs_g)
                zm_g = 0.5 * (uz[mi, :, None] + zs_g)
                blk_t = nv.blocked_mask_torch(xs_g, zs_g, r_m=6.0, margin=28.0) | nv.blocked_mask_torch(xm_g, zm_g, r_m=6.0, margin=28.0)
                in_bounds[mi, :, 1:] = in_bounds[mi, :, 1:] & ~blk_t

    # Relative local coordinates (ds, df) from unit g to EVERY unit n in zone axes [M, G, N]
    ds_gn, df_gn = Z.local(
        x_n[:, None, :].expand(M, G, N),
        z_n[:, None, :].expand(M, G, N),
        ux[:, :, None].expand(M, G, N),
        uz[:, :, None].expand(M, G, N),
        heading[:, None, None].expand(M, G, N),
    )
    d_gn = torch.sqrt(ds_gn * ds_gn + df_gn * df_gn).clamp(min=1e-6)           # [M, G, N]
    n_idx = torch.arange(N, device=dev)[None, None, :]
    not_self_gn = n_idx != sl_c[:, :, None]

    # --- 1) Direct-fire LOS blockage & candidate LOS gain (W3A) ---
    en_in_rng = en_stand[:, None, :] & (d_gn <= (urng_m[:, :, None] + 20.0)) & is_direct_g[:, :, None]
    has_en_in_rng = en_in_rng.any(dim=-1)                                      # [M, G]
    open_curr = _direct_los_open_frac(ux, uz, ugh, uv, urng_m, sl_c, S_full, own_stand, en_in_rng, nav_list=nav_list, card=card, unit_height=unit_height)
    direct_los_blk_frac = torch.where(has_en_in_rng, (1.0 - open_curr).clamp(0.0, 1.0), torch.zeros_like(open_curr))
    if bool(has_en_in_rng.any()):
        # True candidate ground heights from NavMap heights.npz (never stale current ugh!)
        cand_gh = ugh[:, :, None].expand(M, G, 3).clone()
        if nav_list is not None:
            has_h_n = [nv is not None and getattr(nv, "_h_arr", None) is not None for nv in nav_list[:M]]
            uniq_h = {id(nv): nv for nv in nav_list[:M] if nv is not None and getattr(nv, "_h_arr", None) is not None}
            if len(uniq_h) == 1 and all(has_h_n) and len(nav_list) >= M:
                nv0 = next(iter(uniq_h.values()))
                cand_gh = nv0.height_at_torch(tx[:, :, 1:4], tz[:, :, 1:4])
            elif uniq_h:
                for mi in range(M):
                    if mi < len(nav_list) and has_h_n[mi]:
                        cand_gh[mi] = nav_list[mi].height_at_torch(tx[mi, :, 1:4], tz[mi, :, 1:4])
        open_ret = _direct_los_open_frac(tx[:, :, 1], tz[:, :, 1], cand_gh[:, :, 0], uv, urng_m, sl_c, S_full, own_stand, en_in_rng, nav_list=nav_list, card=card, unit_height=unit_height)
        open_fl = _direct_los_open_frac(tx[:, :, 2], tz[:, :, 2], cand_gh[:, :, 1], uv, urng_m, sl_c, S_full, own_stand, en_in_rng, nav_list=nav_list, card=card, unit_height=unit_height)
        open_fr = _direct_los_open_frac(tx[:, :, 3], tz[:, :, 3], cand_gh[:, :, 2], uv, urng_m, sl_c, S_full, own_stand, en_in_rng, nav_list=nav_list, card=card, unit_height=unit_height)
        retreat_los_gain = torch.where(has_en_in_rng, (open_ret - open_curr).clamp(0.0, 1.0), torch.zeros_like(open_curr))
        flank_l_los_gain = torch.where(has_en_in_rng, (open_fl - open_curr).clamp(0.0, 1.0), torch.zeros_like(open_curr))
        flank_r_los_gain = torch.where(has_en_in_rng, (open_fr - open_curr).clamp(0.0, 1.0), torch.zeros_like(open_curr))
    else:
        retreat_los_gain = torch.zeros_like(open_curr)
        flank_l_los_gain = torch.zeros_like(open_curr)
        flank_r_los_gain = torch.zeros_like(open_curr)

    # --- 2) Front screen health, trend, outnumbering & reserve behind screen (W3B) ---
    # Standing friendly melee in front cone of g: df in [-10, +90], |ds| <= 65
    in_front_cone = own_mel_n[:, None, :] & not_self_gn & (df_gn >= -10.0) & (df_gn <= 90.0) & (ds_gn.abs() <= 65.0)
    has_scr = in_front_cone.any(dim=-1)                                        # [M, G]
    # Weakest front screen unit (or closest among low-HP): score = hp + 0.002 * d
    scr_score = torch.where(in_front_cone, hp_n[:, None, :] + 0.002 * d_gn, torch.full_like(d_gn, 1e6))
    scr_idx = scr_score.argmin(dim=-1)                                         # [M, G]
    scr_hp = torch.where(has_scr, hp_n.gather(1, scr_idx), torch.ones((M, G), device=dev))
    scr_dhp = torch.where(has_scr, (dhp_full.gather(1, scr_idx) * 2.0).clamp(-1.0, 1.0), torch.zeros((M, G), device=dev))
    scr_x = x_n.gather(1, scr_idx)
    scr_z = z_n.gather(1, scr_idx)
    d_to_scr = torch.sqrt((x_n[:, None, :] - scr_x[:, :, None]) ** 2 + (z_n[:, None, :] - scr_z[:, :, None]) ** 2)
    near_scr45 = d_to_scr <= 45.0
    en_hp_scr = (hp_n[:, None, :] * (en_mel_n[:, None, :] & near_scr45).float()).sum(dim=-1)
    own_hp_scr = (hp_n[:, None, :] * (own_mel_n[:, None, :] & near_scr45).float()).sum(dim=-1)
    scr_outnum = torch.where(
        has_scr,
        ((en_hp_scr - own_hp_scr) / (en_hp_scr + own_hp_scr + 1e-6)).clamp(-1.0, 1.0),
        torch.zeros((M, G), device=dev),
    )
    # Fresh / unengaged reserve own melee behind or beside the front screen (excluding the weakest screen unit itself!)
    not_scr = n_idx != scr_idx[:, :, None]
    res_mask = (
        own_mel_n[:, None, :] & not_self_gn & not_scr & (~m_n[:, None, :])
        & (d_to_scr <= 65.0) & (hp_n[:, None, :] >= 0.45)
    )
    scr_reserve = torch.where(
        has_scr,
        (hp_n[:, None, :] * res_mask.float()).sum(dim=-1).clamp(0.0, 1.5) / 1.5,
        torch.zeros((M, G), device=dev),
    )

    # --- 3) Unscreened / close enemy melee threat to g & to own shooters ---
    # Closing speed of enemy n toward unit g
    dx_eg = ux[:, :, None] - x_n[:, None, :]
    dz_eg = uz[:, :, None] - z_n[:, None, :]
    closing_gn = (vx_n[:, None, :] * dx_eg + vz_n[:, None, :] * dz_eg) / d_gn
    en_rush_g = en_mel_n[:, None, :] & ((~m_n[:, None, :]) | (d_gn <= 60.0))
    d_en_rush = torch.where(en_rush_g, d_gn, torch.full_like(d_gn, 1e6))
    d_min_rush, idx_rush = d_en_rush.min(dim=-1)
    unscreened_en_close = (1.0 - d_min_rush / 100.0).clamp(0.0, 1.0)
    en_flank_bias = torch.where(
        d_min_rush < 140.0,
        (ds_gn.gather(2, idx_rush[:, :, None])[:, :, 0] / 60.0).clamp(-1.0, 1.0),
        torch.zeros((M, G), device=dev),
    )
    unscreened_gate_g = (en_mel_n[:, None, :] & (~m_n[:, None, :]) & (d_gn <= 95.0) & ((closing_gn >= 0.5) | (d_gn <= 65.0))).any(dim=-1)

    # Distance from standing enemies to candidate shift targets (actions 1, 2, 3) -> safety clearance
    def _cand_clear(cx_g, cz_g, rad_m):
        dc = torch.sqrt((x_n[:, None, :] - cx_g[:, :, None]) ** 2 + (z_n[:, None, :] - cz_g[:, :, None]) ** 2)
        dmin = torch.where(en_mel_n[:, None, :], dc, torch.full_like(dc, 1e6)).amin(dim=-1)
        return (dmin / rad_m).clamp(0.0, 1.0)

    retreat_clear = _cand_clear(tx[:, :, 1], tz[:, :, 1], 55.0) * in_bounds[:, :, 1].float()
    adv_clear = _cand_clear(tx[:, :, 4], tz[:, :, 4], 100.0) * in_bounds[:, :, 4].float()
    ret_or_adv_clear = torch.where(is_ranged_g, retreat_clear, adv_clear)
    flank_l_clear = _cand_clear(tx[:, :, 2], tz[:, :, 2], 60.0) * in_bounds[:, :, 2].float()
    flank_r_clear = _cand_clear(tx[:, :, 3], tz[:, :, 3], 60.0) * in_bounds[:, :, 3].float()

    # --- 4) Sniper-duel meat-shield context (W3C, battle-level observable) ---
    # Project all units into group's zone forward axis (relative to origin 0,0) for clean forward comparison
    h_rad = heading * TR.DEG
    sn_h, cs_h = torch.sin(h_rad)[:, None], torch.cos(h_rad)[:, None]
    f_all = x_n * sn_h + z_n * cs_h                                            # [M, N]

    has_own_sh = own_sh_n.any(dim=1)                                           # [M]
    n_own_sh = own_sh_n.float().sum(dim=1).clamp(min=1.0)
    mean_sh_x = (x_n * own_sh_n.float()).sum(dim=1) / n_own_sh                 # [M]
    mean_sh_z = (z_n * own_sh_n.float()).sum(dim=1) / n_own_sh
    mean_sh_f = (f_all * own_sh_n.float()).sum(dim=1) / n_own_sh
    max_own_sh_rng = torch.where(own_sh_n, rng_n, torch.zeros_like(rng_n)).amax(dim=1)

    d_en_to_sh = torch.sqrt((x_n - mean_sh_x[:, None]) ** 2 + (z_n - mean_sh_z[:, None]) ** 2)  # [M, N]
    en_sniper_ok = en_rng_n & has_own_sh[:, None] & (d_en_to_sh <= 320.0) & (rng_n >= (max_own_sh_rng[:, None] + 25.0))
    has_outranged_sniper = en_sniper_ok.any(dim=1)                             # [M]
    max_en_sniper_rng = torch.where(en_sniper_ok, rng_n, torch.zeros_like(rng_n)).amax(dim=1)
    outranged_gap_m = torch.where(
        has_outranged_sniper,
        ((max_en_sniper_rng - max_own_sh_rng) / 100.0).clamp(0.0, 1.0),
        torch.zeros(M, device=dev),
    )
    d_min_sniper = torch.where(en_sniper_ok, d_en_to_sh, torch.full_like(d_en_to_sh, 1e6)).amin(dim=1)
    en_sniper_near_m = torch.where(has_outranged_sniper, (1.0 - d_min_sniper / 320.0).clamp(0.0, 1.0), torch.zeros(M, device=dev))

    # Nearest standing enemy melee to our own shooters (key Twin B1 signal for W3C!)
    en_mel_near_sh_d = torch.where(en_mel_n & has_own_sh[:, None], d_en_to_sh, torch.full_like(d_en_to_sh, 1e6)).amin(dim=1)
    en_mel_near_sh_m = torch.where(has_own_sh, (1.0 - en_mel_near_sh_d / 110.0).clamp(0.0, 1.0), torch.zeros(M, device=dev))

    # Frontmost standing own melee forward offset relative to mean own shooter f
    has_own_mel = own_mel_n.any(dim=1)
    max_mel_f = torch.where(own_mel_n, f_all, torch.full_like(f_all, -1e6)).amax(dim=1)
    mel_ahead_m = torch.where(has_own_sh & has_own_mel, max_mel_f - mean_sh_f, torch.zeros(M, device=dev))
    meat_shield_gap_m = (mel_ahead_m / 60.0).clamp(-1.0, 1.0)
    already_shielded_m = (mel_ahead_m >= 25.0) | already_adv_b

    # --- 5) Strict Causal Legality Mask `pos_legal [M, G, 5]` ---
    pos_legal = torch.zeros((M, G, POS_ACTIONS), dtype=torch.bool, device=dev)
    pos_legal[:, :, 0] = True                                                  # KEEP always legal!
    can_move = on_g & ~g_melee & ~in_transit_g & ~cd_active_g

    # G2 shooters (action 1 = RETREAT_50m): breakthrough screen crisis OR unscreened close melee rush
    # (Direct-fire W3A LOS branch & forward-flank actions 2/3 intentionally closed in Wave 3 after simulator truth
    # showed negative payoff on hills and forward-flank (+10m) colliding with enemy `taken` 65m rule.)
    scr_crisis_gate = has_scr & (scr_hp < 0.65)
    los_blk_retreat_gate = is_direct_g & has_en_in_rng & (direct_los_blk_frac >= 0.95) & (retreat_los_gain >= 0.25)
    sh_gate = can_move & is_ranged_g & uammo_ok & (scr_crisis_gate | unscreened_gate_g | los_blk_retreat_gate)
    pos_legal[:, :, 1] = sh_gate & in_bounds[:, :, 1]
    if OPEN_FLANK_POS:
        pos_legal[:, :, 2] = can_move & in_bounds[:, :, 2]
        pos_legal[:, :, 3] = can_move & in_bounds[:, :, 3]
    else:
        pos_legal[:, :, 2] = False
        pos_legal[:, :, 3] = False

    # G0 shielded melee (action 4): outranged sniper duel & no friendly melee already >=25m ahead of shooters
    shield_gate = (
        can_move & is_melee_g & ~g_striking & (ushield >= 0.30)
        & has_outranged_sniper[:, None] & (~already_shielded_m[:, None])
    )
    pos_legal[:, :, 4] = shield_gate & in_bounds[:, :, 4]

    feats = torch.stack([
        is_ranged_g.float(),
        is_direct_g.float(),
        uhp,
        ushield,
        urng_norm,
        uammo_ok.float(),
        direct_los_blk_frac,
        has_open_tgt.float(),
        scr_hp,
        scr_dhp,
        scr_outnum,
        scr_reserve,
        unscreened_en_close,
        en_mel_near_sh_m[:, None].expand(M, G),
        ret_or_adv_clear,
        flank_l_clear,
        flank_r_clear,
        flank_l_los_gain,
        flank_r_los_gain,
        retreat_los_gain,
        outranged_gap_m[:, None].expand(M, G),
        en_sniper_near_m[:, None].expand(M, G),
        meat_shield_gap_m[:, None].expand(M, G),
        en_flank_bias,
    ], dim=-1).to(dt)
    assert feats.shape[-1] == POS_FEAT_DIM
    return feats, pos_legal, cand_xy


def c_net():
    return cfg()["orders"]["net"]


def head_free_legacy(fx):
    """[R, G] legacy head-free mask using standing open targets ONLY (preserves exact denominators of
    T0-1, T0-2, TL-1, TS-1..8, and И3 even when orders.chase.on=True)."""
    w = OR.Walk(fx)
    opn = torch.stack([w.open_standing(g) for g in range(fx.G)], 1)
    return fx.able & ~fx.g_m & ~fx.striking & opn.any(2)


def head_free_chase(fx):
    """[R, G] TP-1 chase-eligible head-free mask (uses open_chase ONLY; all-False when chase.on=False)."""
    if not getattr(fx, "chase_on", False):
        return torch.zeros_like(fx.able)
    w = OR.Walk(fx)
    opn = torch.stack([w.open_chase(g) for g in range(fx.G)], 1)
    return fx.able & ~fx.g_m & ~fx.striking & opn.any(2)


def head_free(fx):
    """(module doc) [R, G]: equals head_free_legacy when chase.on=False, else head_free_legacy | head_free_chase."""
    w = OR.Walk(fx)
    opn = torch.stack([w.open(g) for g in range(fx.G)], 1)
    return fx.able & ~fx.g_m & ~fx.striking & opn.any(2)


def held_of(w):
    """[R, K, 2] float: each row's left / right flank held by a striker of the walk w now (orders.Walk.held)."""
    return w.held[..., OR.LEFT:OR.RIGHT + 1].float()


def walk(fx, given, approach=None, with_held=False):
    """(module doc) yields (g, open [R, K], pair [R, K, 7]) in slot order (with_held: + held_of [R, K, 2]); given[:, g]
    goes to the walk before g + 1, with its approach[:, g] (drill T0-2; None: the side it stands on)."""
    w = OR.Walk(fx)
    for g in range(fx.G):
        op = w.open(g)
        yield (g, op, fx.pair(g, w.count)) + ((held_of(w),) if with_held else ())
        k = given[:, g]
        on = (k >= 0) & fx.able[:, g]
        if bool(on.any()):
            w.give(g, k.clamp(min=0), on, approach=None if approach is None else approach[:, g])


def walk_inputs(fx, given, approach=None):
    """(module doc); with approach [R, G] (the teacher's, drill T0-2) the walk is fed with it and held [R, G, K, 2] is
    returned too."""
    ops, prs, hs = [], [], []
    for x in walk(fx, given, approach, with_held=approach is not None):
        ops.append(x[1])
        prs.append(x[2])
        if approach is not None:
            hs.append(x[3])
    out = {"open": torch.stack(ops, 1), "pair": torch.stack(prs, 1)}
    if approach is not None:
        out["held"] = torch.stack(hs, 1)
    return out


def side_feats(fx):
    """(module doc) [R, G, K, 11]."""
    return torch.cat([CL.side_pairs(fx), CL.side_rows(fx)[:, None].expand(-1, fx.G, -1, -1)], -1)


def cos_front_pair(rows, g_row):
    """[M, G, K, 1] float: cos(angle from target k's facing to unit g's position) in [-1, 1].
    +1.0 = g is directly in front of k (frontal shield blocks!); 0.0 = 90 deg flank; -1.0 = rear.
    Cleanly separates 59 deg (> 0.5) vs 61 deg (< 0.5) and opposite-side shooters for TS-6."""
    RI = RW.RI
    s = rows[..., RI["right"]]
    f = rows[..., RI["forward"]]
    fcos = rows[..., RI["front_cos"]]
    fsin = rows[..., RI["front_sin"]]
    gs = s.gather(1, g_row)
    gf = f.gather(1, g_row)
    ds = gs[:, :, None] - s[:, None, :]
    df = gf[:, :, None] - f[:, None, :]
    d = torch.sqrt(ds * ds + df * df).clamp(min=1e-6)
    cos_f = (ds * fsin[:, None, :] + df * fcos[:, None, :]) / d
    return cos_f.clamp(-1.0, 1.0)[..., None]


class OrderPointer(nn.Module):
    def __init__(self, width, pair=PAIR, own=OWN, hidden=None, null_bias=None):
        super().__init__()
        h = int(hidden or c_net()["pair_hidden"])
        self.l1 = nn.Linear(2 * width + own + pair, h)
        # Zero-init pairwise frontal-angle feature bypass (TS-6: cos angle from target front to shooter g)
        self.l1_front = nn.Linear(1, h, bias=False)
        # Zero-init TP-1 pairwise chase bypass + residual chase MLP + routing logit bias (-8.0 -> ~0% false chases at init)
        self.l1_chase = nn.Linear(CH.CHASE_PAIR_DIM, h, bias=False)
        self.chase_mlp1 = nn.Linear(CH.CHASE_PAIR_DIM, 64)
        self.chase_mlp2 = nn.Linear(64, 32)
        self.chase_mlp_out = nn.Linear(32, 1)
        self.chase_bias = nn.Parameter(torch.tensor(float(CH.chase_cfg().get("bias_init", -8.0))))
        # Zero-init CB-1 ranged counter-sniper & weapon-team priority residual (gated strictly on is_ranged_g -> 0.0 diff on G0/G1!)
        self.cb_mlp1 = nn.Linear(CB_PAIR_DIM, 64)
        self.cb_mlp2 = nn.Linear(64, 32)
        self.cb_mlp_out = nn.Linear(32, 1)
        # Zero-init Pilot 1 contextual G2 target-switching residual (strictly gated on is_ranged_g -> 0.0 diff at init!)
        # Outputs 2 channels: [0] additive logit delta, [1] smooth cb_delta damper `2*sigmoid(-alpha)` (=1.0 exact at 0!)
        self.ctx_mlp1 = nn.Linear(CTX_PAIR_DIM, 48)
        self.ctx_mlp2 = nn.Linear(48, 24)
        self.ctx_mlp_out = nn.Linear(24, 2)
        # Zero-init Wave 2 contextual G0 Lord Rescue residual (strictly gated on ~is_ranged_g & ~is_lord_g & k_eng_lord -> 0.0 diff!)
        # Outputs 2 channels: [0] additive logit delta, [1] null-calibration gate alpha=tanh(x).clamp(min=0) canceling
        # arbitrary untrained base logits (-2..-8) on enemy lords across unseen unit types (exact 0.0 at 0-init!).
        self.lord_mlp1 = nn.Linear(LORD_PAIR_DIM, 48)
        self.lord_mlp2 = nn.Linear(48, 24)
        self.lord_mlp_out = nn.Linear(24, 2)
        # Zero-init Shooter-Screening & Rescue residual (active across melee inf, lord, and neighboring shooters when
        # `shooter_screen_open=True` and own standing shooter exists; exact 0.0 diff at init!).
        # Outputs 2 channels: [0] additive logit delta, [1] smooth bidirectional null-calibration gate 0.5*tanh(x).
        self.screen_mlp1 = nn.Linear(SCREEN_PAIR_DIM, 48)
        self.screen_mlp2 = nn.Linear(48, 32)
        self.screen_mlp_out = nn.Linear(32, 2)
        # Zero-init Wave 3 MOVE_FRAME tactical repositioning head (strictly gated by pos_legal -> 0.0 diff at init!)
        # Outputs 5 logits: 0:KEEP (+null_bias), 1:RETREAT_50m, 2:FLANK_LEFT_50m, 3:FLANK_RIGHT_50m, 4:ADVANCE_SHIELD_60m.
        self.pos_mlp1 = nn.Linear(POS_FEAT_DIM, 48)
        self.pos_mlp2 = nn.Linear(48, 24)
        self.pos_mlp_out = nn.Linear(24, POS_ACTIONS)
        self.l2 = nn.Linear(h, 1)
        self.null = nn.Linear(width + own, 1)
        with torch.no_grad():
            self.l1_front.weight.zero_()
            self.l1_chase.weight.zero_()
            self.chase_mlp_out.weight.zero_()
            self.chase_mlp_out.bias.zero_()
            self.cb_mlp_out.weight.zero_()
            self.cb_mlp_out.bias.zero_()
            self.ctx_mlp_out.weight.zero_()
            self.ctx_mlp_out.bias.zero_()
            self.lord_mlp_out.weight.zero_()
            self.lord_mlp_out.bias.zero_()
            self.screen_mlp_out.weight.zero_()
            self.screen_mlp_out.bias.zero_()
            self.pos_mlp_out.weight.zero_()
            self.pos_mlp_out.bias.zero_()
            self.pos_mlp_out.bias[0] = float(c_net()["null_bias"] if null_bias is None else null_bias)
            self.l2.weight.zero_()
            self.l2.bias.zero_()
            self.null.weight.zero_()
            self.null.bias.fill_(float(c_net()["null_bias"] if null_bias is None else null_bias))

    def pos_logits(self, pos_feats, pos_legal):
        """[M, G, 5] MOVE_FRAME logits masked by `pos_legal`. At 0-init, KEEP has +null_bias -> 0.0 diff."""
        lg = self.pos_mlp_out(F.relu(self.pos_mlp2(F.relu(self.pos_mlp1(pos_feats)))))
        return lg.masked_fill(~pos_legal, NEG)

    def logits_all(self, cards, own, g_row, pair, opn, pair_front=None, pair_chase=None, is_router=None,
                   pair_cb=None, is_ranged_g=None, pair_ctx=None, pair_lord=None, is_melee_g=None,
                   pair_screen=None, screen_on=None):
        """[M, G, 1 + K]: cards [M, K, W] (after the council), own [M, G, OWN], g_row [M, G] my units' rows, pair
        [M, G, K, P], opn [M, G, K] the open keys (closed ones NEG); column 0 the null key.
        pair_front [M, G, K, 1] optional zero-init pairwise frontal cosine feature.
        pair_chase [M, G, K, 3] optional zero-init TP-1 pairwise chase features (active only when chase.on=True).
        is_router  [M, G, K] bool optional routing-target mask adding learnable `chase_bias`.
        pair_cb    [M, G, K, 14] optional zero-init CB-1 counter-sniper/weapon-team residual (gated on is_ranged_g)."""
        M, K, W = cards.shape
        G = g_row.shape[1]
        cg = cards.gather(1, g_row[..., None].expand(-1, -1, W))                       # [M, G, W]
        x = torch.cat([cg[:, :, None].expand(-1, -1, K, -1), own[:, :, None].expand(-1, -1, K, -1),
                       cards[:, None].expand(-1, G, -1, -1), pair], -1)
        hdn = self.l1(x)
        if pair_front is not None:
            hdn = hdn + self.l1_front(pair_front)
        if pair_chase is not None:
            hdn = hdn + self.l1_chase(pair_chase)
        s = self.l2(F.relu(hdn))[..., 0]                                               # [M, G, K]
        if is_router is not None:
            ch_delta = self.chase_bias
            if pair_chase is not None:
                ch_delta = ch_delta + self.chase_mlp_out(F.relu(self.chase_mlp2(F.relu(self.chase_mlp1(pair_chase)))))[..., 0]
            s = s + ch_delta * is_router.to(s.dtype)
        if pair_cb is not None and is_ranged_g is not None:
            cb_delta = self.cb_mlp_out(F.relu(self.cb_mlp2(F.relu(_apply_cb_mlp1(self.cb_mlp1, pair_cb)))))[..., 0]
            if pair_ctx is not None:
                ctx_out = self.ctx_mlp_out(F.relu(self.ctx_mlp2(F.relu(self.ctx_mlp1(pair_ctx)))))
                ctx_delta = ctx_out[..., 0]
                cb_damp = 2.0 * torch.sigmoid(-ctx_out[..., 1])  # exact 1.0 when ctx_out[...,1] == 0.0!
                s = s + (cb_delta * cb_damp + ctx_delta) * is_ranged_g.to(s.dtype)
            else:
                s = s + cb_delta * is_ranged_g.to(s.dtype)
        elif pair_ctx is not None and is_ranged_g is not None:
            ctx_delta = self.ctx_mlp_out(F.relu(self.ctx_mlp2(F.relu(self.ctx_mlp1(pair_ctx)))))[..., 0]
            s = s + ctx_delta * is_ranged_g.to(s.dtype)
        n = self.null(torch.cat([cg, own], -1))                                         # [M, G, 1]
        if pair_lord is not None and is_melee_g is not None:
            lo = self.lord_mlp_out(F.relu(self.lord_mlp2(F.relu(self.lord_mlp1(pair_lord)))))
            alpha = torch.tanh(lo[..., 1]).clamp(min=0.0)
            k_eng_l = (pair_lord[..., 0] > 0.5) & (pair_lord[..., 6] > 0.0)
            s = s + ((n.detach() - s.detach()) * alpha + lo[..., 0]) * (is_melee_g & k_eng_l).to(s.dtype)
        if pair_screen is not None and screen_on is not None:
            so = self.screen_mlp_out(F.relu(self.screen_mlp2(F.relu(self.screen_mlp1(pair_screen)))))
            s_alpha = 0.5 * torch.tanh(so[..., 1])
            s = s + ((n.detach() - s.detach()) * s_alpha + so[..., 0]) * screen_on.to(s.dtype)
        s = s.masked_fill(~opn, NEG)
        return torch.cat([n, s], -1)


def _pick(lg, greedy):
    return lg.argmax(-1) if greedy else torch.distributions.Categorical(logits=lg).sample()


def slot_logits_for_g(
    pointer,
    enc,
    fx,
    g: int,
    op,
    pr,
    *,
    head=None,
    extra_pair=None,
    use_chase: bool = False,
    sv_cached=None,
    ir_cached=None,
    ctx_dhp=None,
    ctx_dmp=None,
    ctx_prev_row=None,
    ctx_prev_age=None,
    ctx_open_mode: bool = False,
    own_lord_obs=None,
    own_lord_gap_k=None,
    own_lord_dist_k=None,
):
    """Unified single-source-of-truth slot logits `[R, 1 + K]` for live `choose_orders`, CF `_live_slot_logits`,
    and PPO replay (guarantees exact max_dlp == 0.0 across all 3 paths!)."""
    if extra_pair is not None:
        pr = torch.cat([pr, extra_pair[:, g]], -1)
    pf = cos_front_pair(enc["rows"], fx.g_row[:, g:g + 1]) if "rows" in enc else None
    pc, ir = None, None
    if use_chase:
        pc = CH.chase_pair_feats(enc["rows"], fx.g_row[:, g:g + 1], pr[:, None], mask=enc.get("mask"),
                                 sv=sv_cached, edge_k=enc.get("edge_k"))
        ir = ir_cached
    pcb, irg = (
        cb_pair_feats(enc["rows"], fx.g_row[:, g:g + 1], pr[:, None], mask=enc.get("mask"), opn=op[:, None])
        if "rows" in enc else (None, None)
    )
    pctx = None
    if "rows" in enc and irg is not None and bool(irg.any()):
        p_row_g = None if ctx_prev_row is None else ctx_prev_row[:, g:g + 1]
        p_age_g = None if ctx_prev_age is None else ctx_prev_age[:, g:g + 1]
        pctx, _ = ctx_pair_feats(
            enc["rows"], fx.g_row[:, g:g + 1], pr[:, None], mask=enc.get("mask"), opn=op[:, None],
            ctx_dhp=ctx_dhp, ctx_dmp=ctx_dmp, prev_row=p_row_g, prev_age=p_age_g,
        )
    plord, img = None, None
    if "rows" in enc and own_lord_obs is not None:
        plord, img = lord_rescue_pair_feats(
            enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
            own_lord_obs, own_lord_gap_k, own_lord_dist_k,
            mask=enc.get("mask"), opn=op[:, None],
        )
    pscr, son = None, None
    if getattr(fx, "shooter_screen_open", False) and getattr(fx, "screen_static", None) is not None:
        s_stat = fx.screen_static[:, g:g + 1]                                     # [R, 1, K, 16]
        s_has = fx.screen_has_sh                                                  # [R] bool
        s_cbase = fx.screen_crisis_base[:, g:g + 1]                               # [R, 1, K]
        cur_stk = pr[:, None, :, 5].to(s_stat.dtype)                              # [R, 1, K] live Walk count/2!
        op_1 = op[:, None, :]                                                     # [R, 1, K]
        max_cris = torch.where(op_1, s_cbase, torch.zeros_like(s_cbase)).amax(dim=-1, keepdim=True).expand_as(s_cbase)
        pscr = torch.cat([s_stat, cur_stk[..., None], max_cris[..., None]], dim=-1)  # [R, 1, K, 18]
        son = s_has[:, None, None] & op_1 & (fx.slot[:, None, :] >= 0)            # [R, 1, K] bool

    lg = pointer.logits_all(
        enc["cards"], enc["own"][:, g:g + 1], fx.g_row[:, g:g + 1], pr[:, None],
        op[:, None], pair_front=pf, pair_chase=pc, is_router=ir,
        pair_cb=pcb, is_ranged_g=irg, pair_ctx=pctx,
        pair_lord=plord, is_melee_g=img,
        pair_screen=pscr, screen_on=son,
    )[:, 0]                                                                       # [R, 1 + K]

    if ctx_open_mode and ctx_prev_row is not None and irg is not None and head is not None:
        pr_g = ctx_prev_row[:, g]
        has_prev_open = (
            head[:, g] & irg[:, 0, 0] & (pr_g >= 0)
            & op.gather(1, pr_g.clamp(min=0)[:, None])[:, 0]
        )
        if bool(has_prev_open.any()):
            lg = lg.clone()
            lg[:, 0] = torch.where(has_prev_open, torch.full_like(lg[:, 0], NEG), lg[:, 0])
    return lg


def choose_orders(enc, fx, pointer, given=None, greedy=True, extra_pair=None, side=None, given_ap=None, given_pos=None):
    """(module doc) enc {cards [R, K, W], own [R, G, OWN]}; extra_pair [R, G, K, e] more pair columns (the probe's X).
    side - a SideHead (drill T0-2): for each g the approach of the pair (g, its pick) - + approach [R, G] (0 where no
    pick), side_logits [R, G, 3]; the walk is fed with the approach too (given_ap [R, G] with given: the teacher's)."""
    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device
    head = head_free(fx)
    k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
    lg_out = torch.full((R, G, 1 + K), NEG, device=dev)
    if side is not None:
        sx = side_feats(fx)
        ap_out = torch.zeros((R, G), dtype=torch.long, device=dev)
        sl_out = torch.zeros((R, G, len(OR.APPROACHES)), device=dev)

    use_chase = getattr(fx, "chase_on", False) and "rows" in enc
    sv_cached = enc.get("sv") if use_chase else None
    if use_chase and sv_cached is None:
        sv_cached = CH.strategic_value_from_rows(enc["rows"], mask=enc.get("mask"))
    ir_cached = CH.router_mask(enc["rows"], mask=enc.get("mask"))[:, None, :] if use_chase else None

    ctx_dhp = getattr(fx, "ctx_dhp", None)
    ctx_dmp = getattr(fx, "ctx_dmp", None)
    ctx_prev_tgt = getattr(fx, "ctx_prev_tgt", None)
    ctx_prev_age = getattr(fx, "ctx_prev_age", None)
    ctx_prev_row = fx.row_of_slot(ctx_prev_tgt) if ctx_prev_tgt is not None else None
    ctx_open_mode = bool(getattr(fx, "ctx_open", False))
    own_lord_obs = getattr(fx, "own_lord_obs", None)
    own_lord_gap_k = getattr(fx, "own_lord_gap_k", None)
    own_lord_dist_k = getattr(fx, "own_lord_dist_k", None)

    def one(g, op, pr):
        lg = slot_logits_for_g(
            pointer, enc, fx, g, op, pr,
            head=head, extra_pair=extra_pair, use_chase=use_chase,
            sv_cached=sv_cached, ir_cached=ir_cached,
            ctx_dhp=ctx_dhp, ctx_dmp=ctx_dmp,
            ctx_prev_row=ctx_prev_row, ctx_prev_age=ctx_prev_age,
            ctx_open_mode=ctx_open_mode,
            own_lord_obs=own_lord_obs, own_lord_gap_k=own_lord_gap_k, own_lord_dist_k=own_lord_dist_k,
        )
        lg = torch.where(head[:, g:g + 1], lg, torch.full_like(lg, NEG))
        lg[:, 0] = torch.where(head[:, g], lg[:, 0], torch.zeros_like(lg[:, 0]))       # (not head-free: null only)
        lg_out[:, g] = lg
        c = _pick(lg, greedy)
        k = torch.where(head[:, g] & (c > 0), c - 1, torch.full_like(c, -1))
        k_out[:, g] = k
        return k

    def one_side(g, k, pr, held):
        kc = k.clamp(min=0)
        sl = side_logits(side, enc["cards"], enc["own"][:, g], fx.g_row[:, g], kc, pr, sx[:, g], held)
        a = _pick(sl, greedy)
        ap_out[:, g] = torch.where(k >= 0, a, torch.zeros_like(a))
        sl_out[:, g] = sl
        return ap_out[:, g]

    fed = torch.full((R, G), -1, dtype=torch.long, device=dev)
    w = OR.Walk(fx)
    for g in range(G):
        op = w.open(g)
        pr = fx.pair(g, w.count)
        k = one(g, op, pr)
        f = given[:, g] if given is not None else k
        fed[:, g] = f
        a = None
        if side is not None:
            ap = one_side(g, k if given is None else f, pr, held_of(w))
            a = given_ap[:, g] if (given is not None and given_ap is not None) else ap
        on = (f >= 0) & fx.able[:, g]
        if bool(on.any()):
            w.give(g, f.clamp(min=0), on, approach=a)
    out = {"k": k_out, "fed": fed, "logits": lg_out, "head": head}
    if side is not None:
        out.update(approach=ap_out, side_logits=sl_out)
    if (
        getattr(fx, "pos_reposition_open", False)
        and getattr(fx, "pos_feats", None) is not None
        and getattr(fx, "pos_legal", None) is not None
    ):
        pos_lg = pointer.pos_logits(fx.pos_feats, fx.pos_legal)
        pos_raw = given_pos.to(dev).long() if given_pos is not None else _pick(pos_lg, greedy)
        pos_act = pos_raw
        # Enforce at most 1 shielded melee unit advancing per battle per tick in slot order (even under given_pos!)
        is_adv = pos_act == 4
        if bool(is_adv.any()):
            adv_seen = torch.zeros(R, dtype=torch.bool, device=dev)
            pos_act = pos_act.clone()
            for g in range(G):
                dup = is_adv[:, g] & adv_seen
                pos_act[:, g] = torch.where(dup, torch.zeros_like(pos_act[:, g]), pos_act[:, g])
                adv_seen = adv_seen | (pos_act[:, g] == 4)
        out.update(pos_action=pos_act, pos_action_raw=pos_raw, pos_logits=pos_lg, pos_legal=fx.pos_legal)
    return out


def side_logits(head, cards, own_g, g_row, k, pair, sx, held):
    """[R, 3] the SideHead's logits of the pairs (g, k) [R] (one g): cards [R, K, W], own_g [R, OWN2], g_row [R], k [R],
    pair [R, K, 7], sx [R, K, 11], held [R, K, 2]."""
    W = cards.shape[-1]
    cg = cards.gather(1, g_row[:, None, None].expand(-1, 1, W))[:, 0]
    ck = cards.gather(1, k[:, None, None].expand(-1, 1, W))[:, 0]
    at = lambda t: t.gather(1, k[:, None, None].expand(-1, 1, t.shape[-1]))[:, 0]      # noqa: E731
    return head(cg, own_g, ck, at(pair), torch.cat([at(sx), at(held)], -1))


THR_X = 10        # side_thr's columns


def side_thr(x):
    """[.., THR_X] the side columns x [.., SIDE_X] re-centred on the rule's thresholds (config orders.side), 1 unit 5 m
    (5 deg), clamped to +-10: per flank l / r the way's clearance to enemies and to own units, the extra path; the
    lateral clearance l / r; the anvil's off-facing angle; and the extra path's left - right (1 unit = 1 m) - functions
    of the existing columns, no new fact (the label probe's recipe R3, tmp/t02/fix/b/probe_recipes.md: held-out followed
    0.959 / 0.937 / 0.929 against 0.935 / 0.867 / 0.861 without it)."""
    c = CL.c_side()
    pos = float(cfg()["pos_m"])
    cl = lambda t: t.clamp(-10.0, 10.0)                                              # noqa: E731
    out = []
    for o in (0, 4):
        out += [cl((x[..., o] - 1) * float(c["clear_enemy_m"]) / 5), cl((x[..., o + 1] - 1) * float(c["clear_own_m"]) / 5),
                cl((x[..., o + 2] - float(c["extra_cap_m"]) / pos) * pos / 5)]
    out += [cl((x[..., 8] - 1) * float(c["band_lat_m"]) / 5), cl((x[..., 9] - 1) * float(c["band_lat_m"]) / 5),
            cl((x[..., 10] - float(c["frontal_deg"]) / 180) * 180 / 5), cl((x[..., 2] - x[..., 6]) * pos / 1.0)]
    return torch.stack(out, -1)


class SideHead(nn.Module):
    """(module doc); its MLP reads x together with side_thr(x)."""

    def __init__(self, width, own=OWN2, pair=PAIR, extra=SIDE_X, hidden=None, front_bias=None):
        super().__init__()
        h = int(hidden or c_net()["pair_hidden"])
        self.l1 = nn.Linear(2 * width + own + pair + extra + THR_X, h)
        self.l2 = nn.Linear(h, len(OR.APPROACHES))
        with torch.no_grad():
            self.l2.weight.zero_()
            self.l2.bias.zero_()
            # (the null key's start, config orders.net.null_bias: e^4 ~ 55 against each flank - a fresh head 'front')
            self.l2.bias[OR.FRONT] = float(c_net()["null_bias"] if front_bias is None else front_bias)

    def forward(self, cg, own, ck, pair, x):
        return self.l2(F.relu(self.l1(torch.cat([cg, own, ck, pair, x, side_thr(x)], -1))))


def side_loss(lg, label, w):
    """(module doc) -> (mean loss, n): lg [N, 3], label [N] (0-2), w [N]."""
    ce = F.cross_entropy(lg, label.clamp(min=0), reduction="none")
    w = w * (label >= 0).float()
    return (w * ce).sum() / w.sum().clamp(min=1e-9), int((w > 0).sum())


def loss(lg, label, w, dc):
    """(module doc) -> (mean loss, {n, out_of_set}): lg [M, G, 1 + K], label [M, G] row (-1 null), w [M, G], dc
    [M, G, K]."""
    allowed = torch.cat([torch.ones_like(dc[..., :1]), ~dc], -1) & (lg > NEG / 2)
    lgm = lg.masked_fill(~allowed, NEG)
    tgt = (label + 1).clamp(min=0)
    ok = allowed.gather(-1, tgt[..., None])[..., 0]
    w = w * ok.float()
    ce = -F.log_softmax(lgm, -1).gather(-1, tgt[..., None])[..., 0]
    tot = w.sum().clamp(min=1e-9)
    return (w * ce).sum() / tot, {"n": int((w > 0).sum()), "out_of_set": int(((~ok) & (label >= 0)).sum())}


class SmallEncoder(nn.Module):
    def __init__(self, extra, width=64, heads=4, ff=128, card=128, own=OWN):
        super().__init__()
        self.inp = nn.Linear(card + extra, width)
        self.own = nn.Linear(own, width)
        with torch.no_grad():
            self.own.weight.zero_()
            self.own.bias.zero_()
        self.block = Block(width, heads, ff)

    def forward(self, card, cols, mask, own, g_row, g_on):
        """[M, K, W]: card [M, K, 128], cols [M, K, extra], mask [M, K], own [M, G, OWN], g_row [M, G], g_on [M, G]
        my unit there."""
        x = self.inp(torch.cat([card, cols], -1))
        add = self.own(own) * g_on[..., None].float()                                   # [M, G, W]
        x = x.scatter_add(1, g_row[..., None].expand(-1, -1, x.shape[-1]), add)
        zero = torch.zeros((), device=x.device)
        x = torch.where(mask[..., None], x, zero)
        return torch.where(mask[..., None], self.block(x, x, mask), zero)


class ProbeNet(nn.Module):
    """The label probe's model (module doc): extra row columns, extra pair columns."""

    def __init__(self, extra, extra_pair=0, width=64, heads=4, ff=128):
        super().__init__()
        self.enc = SmallEncoder(extra, width, heads, ff)
        self.ptr = OrderPointer(width, pair=PAIR + extra_pair)

    def forward(self, b):
        """[M, G, 1 + K] of a batch {card, cols, mask, own, g_row, g_on, pair, open}."""
        cards = self.enc(b["card"], b["cols"], b["mask"], b["own"], b["g_row"], b["g_on"])
        return self.ptr.logits_all(cards, b["own"], b["g_row"], b["pair"], b["open"])


class SideProbe(nn.Module):
    """Drill T0-2's label probe (METHOD step 4): SmallEncoder on the card + extra row columns, own() of 19, and a
    SideHead on the labelled pairs - the side the teacher gave its attack (g, k)."""

    def __init__(self, extra, width=64, heads=4, ff=128):
        super().__init__()
        self.enc = SmallEncoder(extra, width, heads, ff, own=OWN2)
        self.side = SideHead(width, hidden=2 * width)

    def forward(self, b):
        """[M, G, 3] of a batch {card, cols, mask, own, g_row, g_on, k [M, G] (clamped), pair_k [M, G, 7], x_k [M, G,
        SIDE_X]}."""
        cards = self.enc(b["card"], b["cols"], b["mask"], b["own"], b["g_row"], b["g_on"])
        W = cards.shape[-1]
        G = b["g_row"].shape[1]
        cg = cards.gather(1, b["g_row"][..., None].expand(-1, -1, W))
        ck = cards.gather(1, b["k"].clamp(min=0)[..., None].expand(-1, -1, W))
        return self.side(cg, b["own"][:, :G], ck, b["pair_k"], b["x_k"])


def d2_cols():
    """The names of the network's extra row columns (cols.D2: one list) and their indices into cols.COLS."""
    return CL.D2, tuple(CL.COLS.index(n) for n in CL.D2)


def g_on_of(fx):
    """[R, G] my unit g has its own row (the row g_row holds its slot) - the network's and the probe's one rule."""
    return (fx.my >= 0) & (fx.slot.gather(1, fx.g_row) == fx.my) & fx.mask.gather(1, fx.g_row)


def net_inputs(v):
    """(module doc) {cols, own, g_row, g_on} of a View."""
    fx = v.fx
    _, idx = d2_cols()
    cols = CL.row_cols(fx)[..., list(idx)]
    own = OR.own(v.order, v.ctx.prev, fx, v.now)
    return {"cols": cols, "own": own, "g_row": fx.g_row, "g_on": g_on_of(fx)}


def pad_subtype_state(state_dict, module, prefix=""):
    """Return a shallow copy of state_dict with zero-init `subtype.{weight,bias}` padded to current SUBTYPE_DIM (12):
      - 0-col pre-Stage-4 ckpts (e.g. s3a/final.pt): creates all-zero [W, 12] weight and [W] bias
      - 10-col Wave 1 ckpts: copies cols 0:10 bit-for-bit and pads cols 10:12 with exact zeros
      - 12-col ckpts: loads directly unchanged
    Guarantees exact zero_diff == 0.0 across 0-col, 10-col, and 12-col checkpoints."""
    sd = dict(state_dict)
    w_key = f"{prefix}subtype.weight"
    b_key = f"{prefix}subtype.bias"
    sub = getattr(module, "subtype", None)
    if sub is None and hasattr(module, "enc"):
        sub = getattr(module.enc, "subtype", None)
        w_key = f"{prefix}enc.subtype.weight"
        b_key = f"{prefix}enc.subtype.bias"
    if sub is not None:
        want_in = sub.weight.shape[1]
        if w_key not in sd:
            sd[w_key] = torch.zeros_like(sub.weight)
        elif sd[w_key].shape[1] < want_in:
            pad_w = torch.zeros((sub.weight.shape[0], want_in - sd[w_key].shape[1]),
                                dtype=sd[w_key].dtype, device=sd[w_key].device)
            sd[w_key] = torch.cat([sd[w_key], pad_w], dim=1)
        if b_key not in sd:
            sd[b_key] = torch.zeros_like(sub.bias)
    # Also zero-pad OrderPointer.l1_front.weight when absent in pre-Pack-4 checkpoints -> exact zero_diff == 0.0
    ptr = getattr(module, "ptr", None) if hasattr(module, "ptr") else (module if hasattr(module, "l1_front") else None)
    if ptr is not None and hasattr(ptr, "l1_front"):
        fk = f"{prefix}ptr.l1_front.weight" if hasattr(module, "ptr") else f"{prefix}l1_front.weight"
        if fk not in sd:
            sd[fk] = torch.zeros_like(ptr.l1_front.weight)
    # Zero-pad TP-1 chase bypasses when loading pre-TP-1 checkpoints (e.g. s4_c1_v2/final.pt) -> exact zero_diff == 0.0
    enc_mod = getattr(module, "enc", None) if hasattr(module, "enc") else (module if hasattr(module, "chase_row_lin") else None)
    if enc_mod is not None and hasattr(enc_mod, "chase_row_lin"):
        ck = f"{prefix}enc.chase_row_lin.weight" if hasattr(module, "enc") else f"{prefix}chase_row_lin.weight"
        if ck not in sd:
            sd[ck] = torch.zeros_like(enc_mod.chase_row_lin.weight)
    if enc_mod is not None and hasattr(enc_mod, "rel_proj"):
        rk = f"{prefix}enc.rel_proj.proj.weight" if hasattr(module, "enc") else f"{prefix}rel_proj.proj.weight"
        if rk not in sd:
            sd[rk] = torch.zeros_like(enc_mod.rel_proj.proj.weight)
        if enc_mod.rel_proj.proj.bias is not None:
            rbk = f"{prefix}enc.rel_proj.proj.bias" if hasattr(module, "enc") else f"{prefix}rel_proj.proj.bias"
            if rbk not in sd:
                sd[rbk] = torch.zeros_like(enc_mod.rel_proj.proj.bias)
    if ptr is not None and hasattr(ptr, "l1_chase"):
        pk = f"{prefix}ptr.l1_chase.weight" if hasattr(module, "ptr") else f"{prefix}l1_chase.weight"
        if pk not in sd:
            sd[pk] = torch.zeros_like(ptr.l1_chase.weight)
    if ptr is not None and hasattr(ptr, "chase_mlp1"):
        for sub_nm in ("chase_mlp1.weight", "chase_mlp1.bias", "chase_mlp2.weight", "chase_mlp2.bias",
                       "chase_mlp_out.weight", "chase_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
    if ptr is not None and hasattr(ptr, "chase_bias"):
        bk = f"{prefix}ptr.chase_bias" if hasattr(module, "ptr") else f"{prefix}chase_bias"
        if bk not in sd:
            sd[bk] = torch.full_like(ptr.chase_bias, float(CH.chase_cfg().get("bias_init", -8.0)))
    if ptr is not None and hasattr(ptr, "cb_mlp1"):
        for sub_nm in ("cb_mlp1.weight", "cb_mlp1.bias", "cb_mlp2.weight", "cb_mlp2.bias",
                       "cb_mlp_out.weight", "cb_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
            elif sub_nm == "cb_mlp1.weight" and sd[mk].shape[1] < ptr.cb_mlp1.weight.shape[1]:
                want_in = ptr.cb_mlp1.weight.shape[1]
                pad_w = torch.zeros((ptr.cb_mlp1.weight.shape[0], want_in - sd[mk].shape[1]),
                                    dtype=sd[mk].dtype, device=sd[mk].device)
                sd[mk] = torch.cat([sd[mk], pad_w], dim=1)
    if ptr is not None and hasattr(ptr, "ctx_mlp1"):
        for sub_nm in ("ctx_mlp1.weight", "ctx_mlp1.bias", "ctx_mlp2.weight", "ctx_mlp2.bias",
                       "ctx_mlp_out.weight", "ctx_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
    if ptr is not None and hasattr(ptr, "lord_mlp1"):
        for sub_nm in ("lord_mlp1.weight", "lord_mlp1.bias", "lord_mlp2.weight", "lord_mlp2.bias",
                       "lord_mlp_out.weight", "lord_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
    if ptr is not None and hasattr(ptr, "screen_mlp1"):
        for sub_nm in ("screen_mlp1.weight", "screen_mlp1.bias", "screen_mlp2.weight", "screen_mlp2.bias",
                       "screen_mlp_out.weight", "screen_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
    if ptr is not None and hasattr(ptr, "pos_mlp1"):
        for sub_nm in ("pos_mlp1.weight", "pos_mlp1.bias", "pos_mlp2.weight", "pos_mlp2.bias",
                       "pos_mlp_out.weight", "pos_mlp_out.bias"):
            mk = f"{prefix}ptr.{sub_nm}" if hasattr(module, "ptr") else f"{prefix}{sub_nm}"
            if mk not in sd:
                lay_nm, p_nm = sub_nm.split(".")
                sd[mk] = getattr(getattr(ptr, lay_nm), p_nm).detach().clone()
    return sd


def _apply_cb_mlp1(layer, x):
    """Contiguous split linear over [0:14] + [14:28] so loading 14-col s4_cb1 into 28-col
    OrderPointer / PointerV3 gives literal 0.0 bit-for-bit diff even on CPU AVX2 GEMM."""
    return (
        F.linear(x[..., :CB_PAIR_V1_DIM], layer.weight[:, :CB_PAIR_V1_DIM], layer.bias)
        + F.linear(x[..., CB_PAIR_V1_DIM:], layer.weight[:, CB_PAIR_V1_DIM:], None)
    )


def _apply_subtype(layer, sub):
    """Contiguous split linear over [0:10] + [10:12] + [12:13] so loading a 10-col or 12-col checkpoint
    into 13-col EncoderV2/V3 gives literal 0.0 bit-for-bit diff even on CPU AVX2 GEMM."""
    return (
        F.linear(sub[..., :SUBTYPE_W1_DIM].contiguous(), layer.weight[:, :SUBTYPE_W1_DIM].contiguous(), layer.bias)
        + F.linear(sub[..., SUBTYPE_W1_DIM:SUBTYPE_W2_DIM].contiguous(), layer.weight[:, SUBTYPE_W1_DIM:SUBTYPE_W2_DIM].contiguous())
        + F.linear(sub[..., SUBTYPE_W2_DIM:].contiguous(), layer.weight[:, SUBTYPE_W2_DIM:].contiguous())
    )


class EncoderV2(DC.Encoder):
    """(module doc) forward(inp, order, cols, own, g_row, g_on) -> {cards, summary, mask, slot, map, own}."""

    def __init__(self):
        super().__init__()
        W = int(cfg()["council"]["width"])
        self.col_names = d2_cols()[0]
        self.subtype_cols = SUBTYPE_COLS
        self.cols = nn.Linear(len(self.col_names), W)
        self.subtype = nn.Linear(len(SUBTYPE_COLS), W)
        self.own = nn.Linear(OWN, W)
        # Separate zero-init TP-1 row chase bypass (leaves SUBTYPE_ROW_IDX 0:10 & 10:12 100% untouched!)
        self.chase_row_lin = nn.Linear(CH.CHASE_ROW_DIM, W, bias=False)
        for layer in (self.cols, self.subtype, self.own):
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()
        with torch.no_grad():
            self.chase_row_lin.weight.zero_()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(pad_subtype_state(state_dict, self), strict=strict, assign=assign)

    def forward(self, inp, order, cols, own, g_row, g_on):
        o = self.inp(inp)
        s = self.summary(torch.cat([o["map_vec"], o["numbers"], order], 1))
        sub = subtype_feats(inp["rows"], o["mask"])
        x = o["cards"] + self.cols(cols) + _apply_subtype(self.subtype, sub)
        sv = None
        if CH.chase_on():
            sv = CH.strategic_value_from_rows(inp["rows"], mask=o["mask"])
            ch_r = CH.chase_row_feats(inp["rows"], o["mask"], edge_k=inp.get("edge_k"), sv=sv)
            x = x + self.chase_row_lin(ch_r)
        add = self.own(own) * g_on[..., None].float()                                   # [R, G, W]
        x = x.scatter_add(1, g_row[..., None].expand(-1, -1, x.shape[-1]), add)
        x = torch.where(o["mask"][..., None], x, torch.zeros((), device=x.device))
        cards, sm = self.council(x, s, o["mask"])
        out = {"cards": cards, "summary": sm, "mask": o["mask"], "slot": o["slot"], "map": o["map_near"], "own": own, "rows": inp["rows"]}
        if sv is not None:
            out["sv"] = sv
        if "edge_k" in inp:
            out["edge_k"] = inp["edge_k"]
        return out


class TacticNet2(nn.Module):
    """(module doc)"""

    def __init__(self, card=True):
        super().__init__()
        self.enc = EncoderV2()
        self.ptr = OrderPointer(int(cfg()["council"]["width"]))
        if card:
            self.enc.load_card()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(pad_subtype_state(state_dict, self), strict=strict, assign=assign)

    def encode(self, v, x=None):
        """The encoder on a View (v.inp, v.command); x - net_inputs(v) if already built."""
        x = x or net_inputs(v)
        return self.enc(v.inp, v.command, x["cols"], x["own"], x["g_row"], x["g_on"])

    def act(self, v, greedy=True, given=None, given_pos=None):
        """choose_orders on a View: {k, fed, logits, head} (module doc); given [R, G] rows - the walk fed with them (the
        teacher's choices: the update and the teacher-path read)."""
        return choose_orders(self.encode(v), v.fx, self.ptr, given=given, greedy=greedy, given_pos=given_pos)

    def frozen(self):
        return list(self.enc.inp.analysis.parameters()) + list(self.enc.inp.squeeze.parameters())


def net_inputs3(v):
    """(module doc) {cols, own [R, G, 19], g_row, g_on, s2 [R, K, 3]} of a View."""
    x = net_inputs(v)
    x["own"] = OR.own(v.order, v.ctx.prev, v.fx, v.now, approach=True)
    x["s2"] = CL.side_rows(v.fx)
    return x


class EncoderV3(EncoderV2):
    """(module doc) forward(inp, order, cols, own [.., 19], g_row, g_on, s2 [R, K, 3])."""

    def __init__(self):
        super().__init__()
        W = int(cfg()["council"]["width"])
        self.own_ap = nn.Linear(OWN2 - OWN, W)
        self.side_rows = nn.Linear(len(CL.SIDE_ROW), W)
        from net.common.rel_backbone import ZeroInitRelProj
        self.rel_proj = ZeroInitRelProj(128, W)
        for layer in (self.own_ap, self.side_rows):
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()

    def forward(self, inp, order, cols, own, g_row, g_on, s2):
        o = self.inp(inp)
        s = self.summary(torch.cat([o["map_vec"], o["numbers"], order], 1))
        sub = subtype_feats(inp["rows"], o["mask"])
        x = o["cards"] + self.cols(cols) + _apply_subtype(self.subtype, sub) + self.side_rows(s2)
        rel_h = inp.get("rel_h")
        if rel_h is not None:
            x = x + self.rel_proj(rel_h, o["slot"], o["mask"], bi=inp.get("rel_bi"))
        sv = None
        if CH.chase_on():
            sv = CH.strategic_value_from_rows(inp["rows"], mask=o["mask"])
            ch_r = CH.chase_row_feats(inp["rows"], o["mask"], edge_k=inp.get("edge_k"), sv=sv)
            x = x + self.chase_row_lin(ch_r)
        add = (self.own(own[..., :OWN]) + self.own_ap(own[..., OWN:])) * g_on[..., None].float()
        x = x.scatter_add(1, g_row[..., None].expand(-1, -1, x.shape[-1]), add)
        x = torch.where(o["mask"][..., None], x, torch.zeros((), device=x.device))
        cards, sm = self.council(x, s, o["mask"])
        out = {"cards": cards, "summary": sm, "mask": o["mask"], "slot": o["slot"], "map": o["map_near"], "own": own, "rows": inp["rows"]}
        if sv is not None:
            out["sv"] = sv
        if "edge_k" in inp:
            out["edge_k"] = inp["edge_k"]
        return out


class PointerV3(OrderPointer):
    """(module doc) OrderPointer on own() of 19: the approach one-hot through l1_ap / null_ap from zero."""

    def __init__(self, width):
        super().__init__(width)
        h = self.l1.out_features
        self.l1_ap = nn.Linear(OWN2 - OWN, h)
        self.null_ap = nn.Linear(OWN2 - OWN, 1)
        for layer in (self.l1_ap, self.null_ap):
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()

    def logits_all(self, cards, own, g_row, pair, opn, pair_front=None, pair_chase=None, is_router=None,
                   pair_cb=None, is_ranged_g=None, pair_ctx=None, pair_lord=None, is_melee_g=None,
                   pair_screen=None, screen_on=None):
        M, K, W = cards.shape
        G = g_row.shape[1]
        o16, oa = own[..., :OWN], own[..., OWN:]
        cg = cards.gather(1, g_row[..., None].expand(-1, -1, W))
        x = torch.cat([cg[:, :, None].expand(-1, -1, K, -1), o16[:, :, None].expand(-1, -1, K, -1),
                       cards[:, None].expand(-1, G, -1, -1), pair], -1)
        hdn = self.l1(x) + self.l1_ap(oa)[:, :, None]
        if pair_front is not None:
            hdn = hdn + self.l1_front(pair_front)
        if pair_chase is not None:
            hdn = hdn + self.l1_chase(pair_chase)
        s = self.l2(F.relu(hdn))[..., 0]
        if is_router is not None:
            ch_delta = self.chase_bias
            if pair_chase is not None:
                ch_delta = ch_delta + self.chase_mlp_out(F.relu(self.chase_mlp2(F.relu(self.chase_mlp1(pair_chase)))))[..., 0]
            s = s + ch_delta * is_router.to(s.dtype)
        if pair_cb is not None and is_ranged_g is not None:
            cb_delta = self.cb_mlp_out(F.relu(self.cb_mlp2(F.relu(_apply_cb_mlp1(self.cb_mlp1, pair_cb)))))[..., 0]
            if pair_ctx is not None:
                ctx_out = self.ctx_mlp_out(F.relu(self.ctx_mlp2(F.relu(self.ctx_mlp1(pair_ctx)))))
                ctx_delta = ctx_out[..., 0]
                cb_damp = 2.0 * torch.sigmoid(-ctx_out[..., 1])
                s = s + (cb_delta * cb_damp + ctx_delta) * is_ranged_g.to(s.dtype)
            else:
                s = s + cb_delta * is_ranged_g.to(s.dtype)
        elif pair_ctx is not None and is_ranged_g is not None:
            ctx_delta = self.ctx_mlp_out(F.relu(self.ctx_mlp2(F.relu(self.ctx_mlp1(pair_ctx)))))[..., 0]
            s = s + ctx_delta * is_ranged_g.to(s.dtype)
        n = self.null(torch.cat([cg, o16], -1)) + self.null_ap(oa)
        if pair_lord is not None and is_melee_g is not None:
            lo = self.lord_mlp_out(F.relu(self.lord_mlp2(F.relu(self.lord_mlp1(pair_lord)))))
            alpha = torch.tanh(lo[..., 1]).clamp(min=0.0)
            k_eng_l = (pair_lord[..., 0] > 0.5) & (pair_lord[..., 6] > 0.0)
            s = s + ((n.detach() - s.detach()) * alpha + lo[..., 0]) * (is_melee_g & k_eng_l).to(s.dtype)
        if pair_screen is not None and screen_on is not None:
            so = self.screen_mlp_out(F.relu(self.screen_mlp2(F.relu(self.screen_mlp1(pair_screen)))))
            s_alpha = 0.5 * torch.tanh(so[..., 1])
            s = s + ((n.detach() - s.detach()) * s_alpha + so[..., 0]) * screen_on.to(s.dtype)
        s = s.masked_fill(~opn, NEG)
        return torch.cat([n, s], -1)


class TacticNet3(nn.Module):
    """(module doc)"""

    def __init__(self, card=True):
        super().__init__()
        W = int(cfg()["council"]["width"])
        self.enc = EncoderV3()
        self.ptr = PointerV3(W)
        self.side = SideHead(W)
        if card:
            self.enc.load_card()

    def encode(self, v, x=None):
        x = x or net_inputs3(v)
        return self.enc(v.inp, v.command, x["cols"], x["own"], x["g_row"], x["g_on"], x["s2"])

    def act(self, v, greedy=True, given=None, given_ap=None, given_pos=None):
        return choose_orders(self.encode(v), v.fx, self.ptr, given=given, greedy=greedy, side=self.side,
                             given_ap=given_ap, given_pos=given_pos)

    def frozen(self):
        return list(self.enc.inp.analysis.parameters()) + list(self.enc.inp.squeeze.parameters())

    NEW = ("enc.own_ap.", "enc.side_rows.", "enc.subtype.", "enc.chase_row_lin.", "enc.rel_proj.",
           "ptr.l1_ap.", "ptr.null_ap.", "ptr.l1_chase.", "ptr.chase_mlp1.", "ptr.chase_mlp2.",
           "ptr.chase_mlp_out.", "ptr.chase_bias", "ptr.ctx_mlp1.", "ptr.ctx_mlp2.", "ptr.ctx_mlp_out.",
           "ptr.lord_mlp1.", "ptr.lord_mlp2.", "ptr.lord_mlp_out.",
           "ptr.screen_mlp1.", "ptr.screen_mlp2.", "ptr.screen_mlp_out.",
           "ptr.pos_mlp1.", "ptr.pos_mlp2.", "ptr.pos_mlp_out.", "side.")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(pad_subtype_state(state_dict, self), strict=strict, assign=assign)

    def load_v2(self, sd):
        """A tactic_v2 network's state into the old parts (module doc); every key of sd must land, the missing ones
        are exactly the new layers."""
        r = self.load_state_dict(sd, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys
        bad = [k for k in r.missing_keys if not k.startswith(self.NEW)]
        assert not bad, bad
        return self


def frozen_analysis(device="cpu", path=None):
    """(module doc) a UnitAnalysis in eval mode, no grad."""
    from net.tactic import decide as DC
    from net.tactic import net as NT
    a = NT.UnitAnalysis()
    ck = torch.load(path or DC.CARD_CKPT, map_location="cpu", weights_only=False)
    a.load_state_dict(ck["analysis"])
    for p in a.parameters():
        p.requires_grad_(False)
    return a.to(device).eval()
