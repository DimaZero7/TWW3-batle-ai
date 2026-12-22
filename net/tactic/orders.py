"""The tactic level's orders in force and its masks (tmp/tactic_slice/design_flank_v2.md sections 2-4,
stage0_results.md): an order = skill + main target + side + frame + age; the frame lives in lower.Tacticians beside
the rest of the order. Code, no weights; the same for every player (K, T, ...: tactic/pin.py) and, later, the network.

    Facts(rr, ctx, order)   what the level reads at a tick, from its input only (rows.build's rows - place, facing,
                            front, depth, speed, the flags m and r, mine / enemy by 'who', the lord and the run from the
                            passport) and the orders in force; never spd, contact_s, hit_sec (not the same on the bridge)
    Walk(fx)                the strikers' cap within one tick in slot order: at most orders.strikers an enemy and one a
                            side (sides: 'axis' within half the enemy's front of the line along its facing - no count -,
                            else 'left' / 'right'; a striker keeps the side written at its order); an order given earlier
                            in the walk counts at once
    frame_walk(...)         the frames of a tick: the units that keep first (uzone.Seq.keep; the fixed ones - a unit in
                            melee, a striker - are never let go), then each unit that must change, in slot order, takes a
                            frame of frame_m x frame_m at the open cell whose nudged frame is nearest it
    masks(view, out)        the code's masks over a player's output: (1) hygiene - no new order to a unit in melee;
                            (3, 4) skills hold / attack (counter for a reference player), an attack only on a valid open
                            target; returns the orders as given and the counts of what was masked
    own(...)                the orders in force as the 16 numbers a unit of mine (the pointer's input, tactic/heads.py);
                            Facts.pair(g, count) - the pointer's 7 pair numbers of my unit g
    View                    what a player gets at a tick (lower.Tacticians builds it)
A player: a callable view -> {skill, target (the battle's slot, -1 none), side [r, G] long; frames, fell, kept, must,
forced (frame_walk's / decide.choose's); drop [r, G] bool optional: frames to take off} in my-slot order (decide.my_slots).
"""
from dataclasses import dataclass

import torch

from net.tactic import cfg
from net.tactic import decide as DC
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import uzone as U
from net.unit import scripts as SC
from net.unit import zmap as Z

SIDES = ("axis", "left", "right")
AXIS, LEFT, RIGHT = range(3)
# an attack order's approach (drill T0-2 'side of the strike', tmp/drill2/design_merged.md): straight at the target, or
# round to the TARGET's own left / right flank (the same codes as SIDES' left / right: the strikers' cap holds that side)
APPROACHES = ("front", "left", "right")
FRONT = 0
LORD_COL = RW.RI["p36"]            # the passport's caste one-hot starts at 36 (net/cards/passport.features): 'lord'
RUN_COL = RW.RI["p5"]              # the run speed / 10 m/s
INF = float("inf")


def c_orders():
    return cfg()["orders"]


def default_skill():
    """The skill (unit/scripts.SKILLS index) a player built on the level's default hands a unit it leaves without an
    attack order (config orders.default_skill)."""
    return SC.SKILLS.index(str(c_orders().get("default_skill", "hold")))


CDL_COL = RW.RI["p56"]             # attribute charge_defense_vs_large
LARGE_COLS = (RW.RI["p50"], RW.RI["p51"], RW.RI["p52"])  # size != small (medium, large, very_large)
NON_MELEE_INF_COLS = (
    RW.RI["p28"],  # has_missile
    RW.RI["p36"],  # lord
    RW.RI["p39"],  # missile_infantry
    RW.RI["p40"],  # melee_cavalry
    RW.RI["p41"],  # missile_cavalry
    RW.RI["p43"],  # monstrous_cavalry
    RW.RI["p47"],  # warmachine
)
VERB_DESTROY_IDX = DC.VERBS.index("destroy")
CDL_BRACE_M = 90.0                 # brace range (m) when large enemy approaches a cdl infantry unit
CDL_CLOSE_MS = 1.0                 # radial closing speed threshold (m/s) for approaching large enemy
CDL_COS_MIN = 0.5                  # cos(60 deg) approach alignment


def cdl_brace_mask(fx, reach_m=None):
    """[R, G] bool: my able non-ranged infantry unit g has charge_defense_vs_large (p56 > 0.5) AND faces an
    approaching standing non-melee large enemy (size != small: p50|p51|p52) within reach_m (default 90 m).
    Fast-paths to all-False whenever no large enemy exists (keeps all T0-1 non-large scenes bit-for-bit identical)."""
    x = fx.rr["rows"]
    large_e = (
        fx.enemy & ~fx.r & ~fx.m
        & ((x[..., LARGE_COLS[0]] > 0.5) | (x[..., LARGE_COLS[1]] > 0.5) | (x[..., LARGE_COLS[2]] > 0.5))
    )
    if not bool(large_e.any()):
        return torch.zeros_like(fx.able)
    my_cdl = (x[..., CDL_COL] > 0.5).gather(1, fx.g_row) & fx.able & ~fx.g_m
    if getattr(fx, "ranged", None) is not None:
        my_cdl = my_cdl & ~fx.ranged[:, None]
    if not bool(my_cdl.any()):
        return torch.zeros_like(fx.able)
    rm = float(c_orders().get("cdl_brace_m", CDL_BRACE_M) if reach_m is None else reach_m)
    gs = fx.s.gather(1, fx.g_row)                                  # [R, G]
    gf = fx.f.gather(1, fx.g_row)                                  # [R, G]
    ws = gs[:, :, None] - fx.s[:, None, :]                         # [R, G, K] enemy -> my unit g
    wf = gf[:, :, None] - fx.f[:, None, :]
    d = torch.sqrt(ws * ws + wf * wf).clamp(min=1e-6)
    closing = (fx.vs[:, None, :] * ws + fx.vf[:, None, :] * wf) / d
    cosv = closing / fx.speed[:, None, :].clamp(min=1e-6)
    gi = fx.g_row[:, :, None].expand(-1, -1, fx.K)
    cm = comes(fx).gather(1, gi)
    approaching = cm | ((closing >= CDL_CLOSE_MS) & (cosv >= CDL_COS_MIN))
    near_large = large_e[:, None, :] & (fx.g_dist <= rm) & approaching
    return my_cdl & near_large.any(2)


def _assault_fill(fx, skill, tgt, side, command, exempt=None):
    """Gated STRICTLY on verb == 'destroy' (command[:, VERB_DESTROY_IDX] > 0.5, set by Operative LM).
    Assigns SC.ATTACK + across-the-front rank-paired standing enemy target to each able non-ranged melee
    infantry unit with tgt < 0 and not in melee (~fx.g_m) and not exempt (e.g. cdl_brace_mask), respecting
    Walk(fx) striker caps. Mutates tgt and side in-place where assigned and returns updated skill.
    Fast-paths immediately with 0.0 diff whenever verb == 'hold'."""
    if command is None:
        return skill
    destroy = command[:, VERB_DESTROY_IDX] > 0.5
    if getattr(fx, "ranged", None) is not None:
        destroy = destroy & ~fx.ranged
    if not bool(destroy.any()):
        return skill
    x = fx.rr["rows"]
    non_mi = torch.zeros_like(fx.mask)
    for col in NON_MELEE_INF_COLS:
        non_mi = non_mi | (x[..., col] > 0.5)
    is_melee_inf = ~non_mi.gather(1, fx.g_row)
    elig = destroy[:, None] & fx.able & ~fx.g_m & (tgt < 0) & is_melee_inf
    if exempt is not None:
        elig = elig & ~exempt
    e_valid_mask = fx.valid
    inf_leash = getattr(fx, "inf_leash_ok", None)
    if inf_leash is not None:
        e_valid_mask = e_valid_mask & (inf_leash & elig[:, :, None]).any(dim=1)
    row_active = elig.any(dim=1) & e_valid_mask.any(dim=1)
    if not bool(row_active.any()):
        return skill

    out = skill.clone()
    dev = out.device
    t_row_init = fx.row_of_slot(tgt)
    sd_init = side.clone() if side is not None else fx.order["side"].clone()
    w = Walk(fx, skill=out.clone(), t_row=t_row_init, side=sd_init)
    gs = fx.s.gather(1, fx.g_row)  # [R, G]

    RANGED_E_COLS = (RW.RI["p28"], RW.RI["p39"], RW.RI["p41"], RW.RI["p47"])
    e_is_ranged = torch.zeros_like(fx.mask)
    for col in RANGED_E_COLS:
        e_is_ranged = e_is_ranged | (x[..., col] > 0.5)

    # Restrict LM assault targets to front-band enemies (fx.f points toward the enemy, so smaller fx.f is closer
    # to our line!) to prevent center infantry sprinting through the enemy frontline toward rear archers/artillery.
    f64 = fx.f.double()
    inf64 = torch.full_like(f64, INF)
    frontmost_f = torch.where(e_valid_mask, f64, inf64).amin(dim=1, keepdim=True)
    e_front_mask = e_valid_mask & (f64 <= (frontmost_f + 45.0))
    e_front_mask = torch.where(e_front_mask.any(dim=1, keepdim=True), e_front_mask, e_valid_mask)
    e_fm = e_front_mask & ~e_is_ranged
    e_fr = e_front_mask & e_is_ranged
    has_fm = e_fm.any(dim=1)
    has_fr = e_fr.any(dim=1)
    min_fm_f = torch.where(e_fm, f64, inf64).amin(dim=1)
    min_fr_f = torch.where(e_fr, f64, inf64).amin(dim=1)
    use_fm = has_fm & (~has_fr | (min_fm_f <= (min_fr_f + 15.0)))
    pool_mask = torch.where(use_fm[:, None], e_fm, e_front_mask)

    # Across-the-front rank pairing (left-to-right in zone s axis, matching Human.attack; stable sort preserves ties)
    u_sorted = torch.where(elig, gs, torch.full_like(gs, INF)).argsort(dim=1, stable=True)            # [R, G]
    nu = elig.sum(dim=1)                                                                               # [R]
    e_sorted = torch.where(pool_mask, fx.s, torch.full_like(fx.s, INF)).argsort(dim=1, stable=True)   # [R, K]
    ne = pool_mask.sum(dim=1)                                                                          # [R]

    r_ar = torch.arange(fx.R, device=dev, dtype=torch.long)
    ne_m1 = (ne - 1).clamp(min=0)
    nu_m1 = (nu - 1).clamp(min=1).double()
    ne_half = torch.div(ne, 2, rounding_mode="floor")
    inf_dist = torch.full((fx.R, fx.K), INF, dtype=fx.g_dist.dtype, device=dev)

    # Batched rank walk over ALL destroy rows in parallel (O(G) instead of O(R^2), zero per-row syncs!)
    for rank_i in range(fx.G):
        step_active = row_active & (rank_i < nu)                                                       # [R]
        g_r = u_sorted[:, rank_i]                                                                      # [R]
        sd_r = fx.g_side[r_ar, g_r]                                                                    # [R, K]
        held_r = w.held.gather(2, sd_r.clamp(min=0)[..., None])[..., 0]                                # [R, K]
        # Standing enemies ONLY — never chase routers in _assault_fill! (destroy already excludes fx.ranged)
        op = fx.valid & (w.count < w.cap) & ((sd_r == AXIS) | ~held_r)                                 # [R, K]
        if inf_leash is not None:
            op = op & inf_leash[r_ar, g_r]
        do_assign = step_active & op.any(dim=1)                                                        # [R]

        pref_gt1 = torch.round((float(rank_i) * (ne - 1).double()) / nu_m1).long()
        pref_idx = torch.where(nu > 1, pref_gt1, ne_half).clamp(min=0)
        pref_idx = torch.minimum(pref_idx, ne_m1)
        pref_k = e_sorted.gather(1, pref_idx[:, None])[:, 0]                                           # [R]

        dist_r = fx.g_dist[r_ar, g_r]                                                                  # [R, K]
        pref_ok = op.gather(1, pref_k[:, None])[:, 0]
        op_pool = op & pool_mask
        k_pool = torch.where(op_pool, dist_r, inf_dist).argmin(dim=1)
        k_any = torch.where(op, dist_r, inf_dist).argmin(dim=1)
        chosen_k = torch.where(pref_ok, pref_k, torch.where(op_pool.any(dim=1), k_pool, k_any))        # [R]

        sd_chosen = sd_r.gather(1, chosen_k[:, None])[:, 0]                                            # [R]
        add_on = do_assign & w.holder[r_ar, g_r]
        w.count[r_ar, chosen_k] = w.count[r_ar, chosen_k] + add_on.float()
        hs = add_on & (sd_chosen > AXIS)
        sd_c = sd_chosen.clamp(min=0)
        w.held[r_ar, chosen_k, sd_c] = w.held[r_ar, chosen_k, sd_c] | hs

        out[r_ar, g_r] = torch.where(do_assign, torch.full_like(out[r_ar, g_r], SC.ATTACK), out[r_ar, g_r])
        tgt[r_ar, g_r] = torch.where(do_assign, fx.slot[r_ar, chosen_k].to(tgt.dtype), tgt[r_ar, g_r])
        if side is not None:
            side[r_ar, g_r] = torch.where(do_assign, sd_chosen.to(side.dtype), side[r_ar, g_r])
    return out


DISABLE_ASSAULT_FILL: bool = False


def fill_default(fx, skill, tgt, idle, back=False, cdl_brace=None, command=None, side=None, assault_fill=None):
    """[r, G] skill with the level's default idle (a unit/scripts.SKILLS index; None: no fill) handed to every able unit
    of mine left without a target under 'hold' - and, with back, under an attack whose target ended (attack, no target:
    config orders.back_default). One function for the teacher (pin.Teacher), the default player C (pin.Counter) and the
    network's player (pin.NetPlayer).
    Code companion (Stage 4): cdl_brace runs BEFORE _assault_fill so cdl (p56 > 0.5) infantry facing an approaching
    large enemy within 90 m stays/switches to HOLD (braced!) even under O0-2 LM (verb == 'destroy').
    Assault close-in (O0-2 LM): gated STRICTLY on command verb == 'destroy' (command[:, 0] > 0.5); bit-for-bit 0.0
    diff whenever verb == 'hold' or command is None."""
    use_brace = bool(c_orders().get("cdl_brace", True)) if cdl_brace is None else bool(cdl_brace)
    br = cdl_brace_mask(fx) if use_brace else None
    out = skill
    use_assault = (not DISABLE_ASSAULT_FILL) if assault_fill is None else bool(assault_fill)
    if use_assault and command is not None and bool((command[:, VERB_DESTROY_IDX] > 0.5).any()):
        out = _assault_fill(fx, out, tgt, side, command, exempt=br)
    if idle is None:
        if br is not None and bool(br.any()):
            idle_now = fx.able & ~fx.g_m & (tgt < 0) & ((out == SC.HOLD) | (out == SC.COUNTER) | ((out == SC.ATTACK) & back))
            out = torch.where(br & idle_now, torch.full_like(out, SC.HOLD), out)
        return out
    on = fx.able & (tgt < 0) & ((out == SC.HOLD) | ((out == SC.ATTACK) & back))
    if getattr(fx, "ranged", None) is not None:
        on = on & ~fx.ranged[:, None]
    out = torch.where(on, torch.full_like(out, idle), out)
    if br is not None and idle != SC.HOLD and bool(br.any()):
        idle_now = fx.able & ~fx.g_m & (tgt < 0) & ((out == SC.HOLD) | (out == SC.COUNTER) | ((out == SC.ATTACK) & back))
        out = torch.where(br & idle_now, torch.full_like(out, SC.HOLD), out)
    return out


def comes(fx):
    """[R, i, j] row j comes at row i - the unit script's rule of coming (scripts.Facts.comes, the same code) on the
    level's rows: place, velocity and facing in the zone's axes (a rotation of the world's: the rule's dot product and
    its angle to the front are the same), the flags m and mv. Cached on fx."""
    if getattr(fx, "_comes", None) is None:
        from net.unit import view as V
        x = fx.rr["rows"]
        raw = torch.zeros(x.shape[:2] + (len(V.RAW),), device=x.device)
        for k, v in (("x", fx.s), ("z", fx.f), ("vx", fx.vs), ("vz", fx.vf), ("b", fx.b),
                     ("m", x[..., RW.RI["m"]]), ("mv", x[..., RW.RI["mv"]])):
            raw[..., V.I[k]] = v
        f = SC.Facts.__new__(SC.Facts)              # (only its raw: comes() reads nothing else)
        f.raw = raw
        fx._comes = f.comes() & fx.mask[:, :, None] & fx.mask[:, None, :]
    return fx._comes


class Facts:
    """The level's facts at a tick (module doc). Rows k of rr [R, K]; my units g in slot order [R, G] (ctx.rows: their
    row). order {skill, tgt, side} [R, G] the orders in force (tgt: the battle's slot)."""

    def __init__(self, rr, ctx, order, bind=None, lord_ok=None, ranged=None, unit_legal=None, inf_leash_ok=None,
                 chase_leash_ok=None, chase_slot_valid=None, chase_on=None, g0_lord_ok_k=None, unit_ranged=None):
        from sim import geometry
        from net.tactic import chase as CH
        c = cfg()
        x = rr["rows"]
        RI = RW.RI
        pos, size, spd = float(c["pos_m"]), float(c["size_m"]), float(c["speed_ms"])
        self.rr, self.ctx, self.order = rr, ctx, order
        self.ranged = ranged
        self.unit_legal = unit_legal
        self.unit_ranged = unit_ranged
        self.inf_leash_ok = inf_leash_ok
        self.chase_leash_ok = chase_leash_ok
        self.chase_on = CH.chase_on(chase_on)
        self.mask = rr["mask"]
        self.slot = rr["slot"]
        # mt [R, K]: each row's ticks in melee (lower.Tacticians keeps it in the level's seat and sets it here; a tick
        # built by hand: 0, or set it)
        self.mt = rr.get("mt", torch.zeros_like(self.slot))
        who = rr["who"]
        self.s, self.f = x[..., RI["right"]] * pos, x[..., RI["forward"]] * pos
        self.b = torch.rad2deg(torch.atan2(x[..., RI["front_sin"]], x[..., RI["front_cos"]]))   # (the zone's axes)
        self.front, self.depth = x[..., RI["front"]] * size, x[..., RI["depth"]] * size
        self.vs, self.vf = x[..., RI["v_right"]] * spd, x[..., RI["v_forward"]] * spd
        self.speed = torch.sqrt(self.vs ** 2 + self.vf ** 2)
        self.m = (x[..., RI["m"]] > 0.5) & self.mask
        self.r = (x[..., RI["r"]] > 0.5) & self.mask
        self.shattered = (x[..., RI["s"]] > 0.5) & self.mask
        self.lord = x[..., LORD_COL] > 0.5
        self.run = x[..., RUN_COL] * 10.0
        self.mine = (who == RW.OWN_GROUP) & self.mask
        self.enemy = ((who == RW.ENEMY_TARGET) | (who == RW.ENEMY_OTHER)) & self.mask
        self.valid = self.enemy & ~self.r & ~self.lord                          # [R, K] valid(e): strictly standing!
        if g0_lord_ok_k is not None:
            # Wave 2 (Lord Rescue): open standing enemy Lord BEFORE derived masks (t_valid, striking, free)!
            self.valid = self.valid | (self.enemy & ~self.r & self.lord & g0_lord_ok_k)
        # TP-1 chase-eligible targets: enemy & routing & NOT shattered (enemy Lord IS allowed!).
        # Never open on ranged rows or anchored (bind) rows.
        if self.chase_on:
            ch_ok = self.enemy & self.r & ~self.shattered
            if ranged is not None:
                ch_ok = ch_ok & ~ranged[:, None]
            if bind is not None:
                ch_ok = ch_ok & ~bind[:, None]
            self.chase_ok = ch_ok
        else:
            self.chase_ok = torch.zeros_like(self.valid)
        # ours: pin.pinned's witnesses of 'bound by ours' - my units (as before); an anchored group's row (bind [R]): the
        # other own groups' units (stage 0: the anchor's infantry), never the anchored unit itself. bind: only the
        # enemies of its parcel's target mask are valid (lower.Tacticians module doc)
        self.ours = self.mine
        if lord_ok is not None:         # (lord row whose parcel admits the enemy lord — works with or without anchor!)
            self.valid = self.valid | (self.enemy & ~self.r & self.lord & lord_ok[:, None])
        if ranged is not None:          # (ranged rows may target enemy lords when legal in the parcel target mask)
            self.valid = self.valid | (self.enemy & ~self.r & self.lord & ranged[:, None])
        if bind is not None:
            self.ours = torch.where(bind[:, None], (who == RW.OWN_OTHER) & self.mask, self.mine)
            self.valid = self.valid & (~bind[:, None] | (who == RW.ENEMY_TARGET))
        rng_lord_ok = self.enemy & ~self.r & self.lord
        if bind is not None:
            rng_lord_ok = rng_lord_ok & (~bind[:, None] | (who == RW.ENEMY_TARGET))
        self.rng_lord_ok = rng_lord_ok
        self.gap = geometry.rect_gap(self.s, self.f, self.b, self.front, self.depth)       # [R, K, K]
        self.dist = torch.sqrt((self.s[:, :, None] - self.s[:, None, :]) ** 2 + (self.f[:, :, None] - self.f[:, None, :]) ** 2)
        # my units g -> their rows
        self.my = ctx.my
        self.able = ctx.able
        self.g_row = ctx.rows
        R, G = self.my.shape
        self.R, self.G, self.K = R, G, x.shape[1]
        # Per-unit TP-1 chase eligibility: melee G0 infantry ONLY (~is_ranged_unit & ~is_lord_unit & ~ranged_row & ~bind)
        if self.chase_on:
            is_rng_u = (
                (x[..., RI["p28"]] > 0.5)
                | (x[..., RI["p39"]] > 0.5)
                | (x[..., RI["p41"]] > 0.5)
                | (x[..., RI["p47"]] > 0.5)
            ).gather(1, self.g_row)
            is_lord_u = self.lord.gather(1, self.g_row)
            cc = ~is_rng_u & ~is_lord_u & (self.my >= 0)
            if ranged is not None:
                cc = cc & ~ranged[:, None]
            if bind is not None:
                cc = cc & ~bind[:, None]
            self.can_chase_g = cc
        else:
            self.can_chase_g = torch.zeros((R, G), dtype=torch.bool, device=x.device)
        k = torch.arange(R, device=x.device)[:, None]
        self.g_m = self.m[k, self.g_row] & self.able
        # the orders' targets -> rows (-1: no row - hidden, dead, no target)
        tgt = order["tgt"]
        hit = (self.slot[:, None, :] == tgt[:, :, None]) & self.mask[:, None, :] & (tgt[:, :, None] >= 0)    # [R, G, K]
        self.t_row = torch.where(hit.any(2), hit.float().argmax(2), torch.full_like(tgt, -1))
        self.t_valid = (self.t_row >= 0) & self.valid.gather(1, self.t_row.clamp(min=0))
        if unit_legal is not None:
            ul_t = unit_legal.gather(2, self.t_row.clamp(min=0)[..., None])[..., 0]
            if unit_ranged is not None:
                rng_lord_t = (self.t_row >= 0) & self.rng_lord_ok.gather(1, self.t_row.clamp(min=0))
                self.t_valid = (self.t_valid | (unit_ranged & rng_lord_t)) & (~unit_ranged | ul_t)
            elif ranged is not None:
                self.t_valid = self.t_valid & (~ranged[:, None] | ul_t)
        if self.chase_on:
            if chase_slot_valid is not None:
                # Active chase checked by raw battle slot (so leaving top-K reach_s does NOT drop the chase!)
                self.t_valid = self.t_valid | chase_slot_valid
            elif order.get("chase") is not None:
                ch_row_ok = (self.t_row >= 0) & self.chase_ok.gather(1, self.t_row.clamp(min=0))
                self.t_valid = self.t_valid | (order["chase"].bool() & ch_row_ok)
        self.attack = order["skill"] == SC.ATTACK
        self.striking = self.able & self.attack & self.t_valid                   # its attack has a valid target
        # my units against the rows: gap, distance, side
        gi = self.g_row[:, :, None].expand(R, G, self.K)
        self.g_gap = self.gap.gather(1, gi)                                       # [R, G, K]
        self.g_dist = self.dist.gather(1, gi)
        self.g_side = self.side_of(self.s.gather(1, self.g_row), self.f.gather(1, self.g_row))
        # free(i): mine, standing, not in melee, no standing enemy within STICK_M, its order hold or an attack whose
        # target is not valid
        near = (self.enemy & ~self.r)[:, None, :] & (self.g_gap <= SC.STICK_M)
        idle = (order["skill"] == SC.HOLD) | (order["skill"] == SC.COUNTER)
        self.free = self.able & ~self.g_m & ~near.any(2) & (idle | (self.attack & ~self.t_valid))

    def side_of(self, gs, gf):
        """[R, G, K] the side of each row's enemy my unit at (gs, gf) [R, G] stands on: its offset across the line through
        the enemy's centre along its facing - AXIS within half its front, else LEFT / RIGHT."""
        th = torch.deg2rad(self.b)[:, None, :]
        off = (gs[:, :, None] - self.s[:, None, :]) * torch.cos(th) - (gf[:, :, None] - self.f[:, None, :]) * torch.sin(th)
        side = torch.where(off < 0, torch.full_like(off, LEFT), torch.full_like(off, RIGHT)).long()
        return torch.where(off.abs() <= self.front[:, None, :] / 2, torch.full_like(side, AXIS), side)

    def row_of_slot(self, t):
        """[R, G] the row of the battle's slots t [R, G] (-1: none)."""
        hit = (self.slot[:, None, :] == t[:, :, None]) & self.mask[:, None, :] & (t[:, :, None] >= 0)
        return torch.where(hit.any(2), hit.float().argmax(2), torch.full_like(t, -1))

    def slot_of_row(self, k):
        """[R, G] the battle's slot of rows k [R, G] (-1 stays -1)."""
        return torch.where(k >= 0, self.slot.gather(1, k.clamp(min=0)), torch.full_like(k, -1))

    def pairs(self, prev=None):
        """[R,G,K,7] invariant columns. The sequential walk fills count at each turn."""
        pos = float(cfg()["pos_m"])
        k = torch.arange(self.K, device=self.s.device)
        target = self.t_row[..., None] == k
        if prev is not None:
            target |= (self.order["tgt"][..., None] < 0) & (prev[..., None] == k)
        return torch.cat(((self.g_dist / pos)[..., None], (self.g_gap / pos)[..., None],
                          torch.nn.functional.one_hot(self.g_side.clamp(0, 2), 3).float(),
                          torch.zeros_like(target[..., None], dtype=torch.float32),
                          target[..., None].float()), -1)

    def pair(self, g, count):
        """[R, K, 7] the pointer's pair numbers of my unit g against each row k (design_attack_v23 section 6 'Pair
        numbers' - plain geometry, none of the rule's results): dist(g, k) and gap(g, k) / pos_m, side(g, k) one-hot 3
        (AXIS, LEFT, RIGHT), count [R, K] (the walk's holders on k at g's turn) / 2, 'k is the target of g's order in
        force'."""
        pos = float(cfg()["pos_m"])
        sd = torch.nn.functional.one_hot(self.g_side[:, g].clamp(0, 2), 3).float()
        tg = (self.t_row[:, g:g + 1] == torch.arange(self.K, device=self.s.device)[None]).float()
        return torch.cat([(self.g_dist[:, g] / pos)[..., None], (self.g_gap[:, g] / pos)[..., None], sd,
                          (count / 2.0)[..., None], tg[..., None]], -1)


class Walk:
    """The strikers' cap within one tick (module doc): count [R, K], held [R, K, 3] from the orders in force of my
    units - every unit of mine holding an attack order on the enemy, routing or not (config orders.cap_all; off: the
    standing ones only); give() / release() as the walk goes."""

    def __init__(self, fx, skill=None, t_row=None, side=None):
        self.fx = fx
        self.cap = int(c_orders()["strikers"])
        R, K = fx.R, fx.K
        dev = fx.s.device
        self.count = torch.zeros((R, K), device=dev)
        self.held = torch.zeros((R, K, 3), dtype=torch.bool, device=dev)
        self.k = torch.arange(R, device=dev)
        self.skill = fx.order["skill"].clone() if skill is None else skill
        self.t_row = fx.t_row.clone() if t_row is None else t_row
        self.side = fx.order["side"].clone() if side is None else side
        self.holder = (fx.my >= 0) if bool(c_orders().get("cap_all", True)) else fx.able
        self._has_chase = bool(getattr(fx, "chase_on", False) and fx.chase_ok.any())
        if K:
            on = self.holder & (self.skill == SC.ATTACK) & (self.t_row >= 0)
            self.count.scatter_add_(1, self.t_row.clamp_min(0), on.float())
            i, g = (on & (self.side > AXIS)).nonzero(as_tuple=True)
            self.held[i, self.t_row[i, g], self.side[i, g]] = True

    def _add(self, g, on, sign):
        if self.fx.K == 0:
            return
        k = self.t_row[:, g].clamp(min=0)
        self.count[self.k, k] += sign * on.float()
        sd = self.side[:, g].clamp(min=0)
        hs = on & (self.side[:, g] > AXIS)
        if sign > 0:
            self.held[self.k, k, sd] = self.held[self.k, k, sd] | hs
        else:
            self.held[self.k, k, sd] = self.held[self.k, k, sd] & ~hs

    def open_standing(self, g):
        """[R, K] standing enemies open for my unit g now: valid, under the cap, its side free (or the axis).
        For ranged rows (fx.ranged) or ranged units in mixed groups (fx.unit_ranged[:, g]):
        strikers cap lifted (99), flank lock lifted, intersected with fx.unit_legal."""
        sd = self.fx.g_side[:, g]                                                  # [R, K]
        held = self.held.gather(2, sd.clamp(min=0)[..., None])[..., 0]
        base = self.fx.valid & (self.count < self.cap) & ((sd == AXIS) | ~held)
        if getattr(self.fx, "inf_leash_ok", None) is not None:
            base = base & self.fx.inf_leash_ok[:, g]
        ur = getattr(self.fx, "unit_ranged", None)
        if ur is not None:
            is_rng_g = ur[:, g]                                                    # [R]
        elif self.fx.ranged is not None:
            is_rng_g = self.fx.ranged                                              # [R]
        else:
            return base
        rng_lord = getattr(self.fx, "rng_lord_ok", None)
        rng_valid = self.fx.valid if rng_lord is None else (self.fx.valid | rng_lord)
        rng_ok = rng_valid & (self.count < 99)
        if self.fx.unit_legal is not None:
            rng_ok = rng_ok & self.fx.unit_legal[:, g]
        return torch.where(is_rng_g[:, None], rng_ok, base)

    def open_chase(self, g):
        """[R, K] TP-1 routing enemies open for chase by melee G0 infantry unit g (strict cap=1, no flank lock).
        Returns all-False when `orders.chase.on` is False."""
        if not self._has_chase:
            return torch.zeros_like(self.fx.valid)
        ok = self.fx.chase_ok & self.fx.can_chase_g[:, g:g + 1] & (self.count < 1)
        if getattr(self.fx, "chase_leash_ok", None) is not None:
            ok = ok & self.fx.chase_leash_ok[:, g]
        return ok

    def open(self, g):
        """[R, K] all enemies open for my unit g: standing open | chase open (bit-exact standing when chase.on=False)."""
        st = self.open_standing(g)
        if not getattr(self.fx, "chase_on", False):
            return st
        return st | self.open_chase(g)

    def release(self, g, on):
        """My unit g's attack order ends where on [R] (its count and side freed)."""
        self._add(g, on & self.holder[:, g] & (self.skill[:, g] == SC.ATTACK) & (self.t_row[:, g] >= 0), -1.0)
        self.skill[:, g] = torch.where(on, torch.full_like(self.skill[:, g], SC.HOLD), self.skill[:, g])
        self.t_row[:, g] = torch.where(on, torch.full_like(self.t_row[:, g], -1), self.t_row[:, g])

    def give(self, g, k, on, approach=None):
        """My unit g attacks row k [R] where on [R] (its old attack released first); its side written - the side it
        stands on, or (approach [R]: APPROACHES, drill T0-2) the target's flank it goes round to where LEFT / RIGHT: one
        hammer a flank."""
        self.release(g, on)
        self.skill[:, g] = torch.where(on, torch.full_like(self.skill[:, g], SC.ATTACK), self.skill[:, g])
        self.t_row[:, g] = torch.where(on, k, self.t_row[:, g])
        sd = self.fx.g_side[:, g].gather(1, k.clamp(min=0)[:, None])[:, 0]
        if approach is not None:
            sd = torch.where(approach > FRONT, approach, sd)
        self.side[:, g] = torch.where(on, sd, self.side[:, g])
        self._add(g, on & self.holder[:, g], 1.0)

    def flank_free(self, k, approach):
        """[R] row k's flank approach (LEFT / RIGHT [R]) is held by no striker now (FRONT: True)."""
        kc = k.clamp(min=0)
        h = self.held[self.k, kc, approach.clamp(min=0)]
        return (approach <= FRONT) | ~h


def frame_walk(mine_raw, able, tiles, prev, must, fixed=None, size=None):
    """The frames of a tick (module doc): mine_raw [R, G, RAW] my units' raw rows, able [R, G], tiles, prev the frames in
    force {s, f, hw, hd, on} [R, G] or None, must [R, G] the units that must change, fixed [R, G] never let go. Returns
    {frames, fell, kept, must, forced (changing: must or let go), let_go}."""
    R, G = able.shape
    dev = able.device
    seq = U.Seq(tiles, G)
    on = torch.zeros_like(able) if prev is None else prev["on"]
    want = able & ~must & on
    kept = seq.keep(want.clone(), prev, able, fixed)
    changing = (able & must) | (want & ~kept)
    left = DC.left_after(changing)
    us, uf = Z.local(mine_raw[..., TR.I["x"]], mine_raw[..., TR.I["z"]], tiles.cx[:, None], tiles.cz[:, None],
                     tiles.heading[:, None])
    m = torch.full((R,), float(size or c_orders()["frame_m"]), device=dev)
    fell = torch.zeros(R, device=dev)
    for j in range(G):
        a = changing[:, j]
        if not bool(a.any()):
            continue
        ok, s, f, wm, dm, fb = seq.place_or_least(j, m, m, left[:, j], a)
        d = ((s - us[:, j].view(-1, 1, 1)) ** 2 + (f - uf[:, j].view(-1, 1, 1)) ** 2).flatten(1)
        c = d.masked_fill(~ok.flatten(1), 1e12).argmin(1)
        seq.commit(j, c, s, f, wm, dm, a)
        fell = fell + fb.float()
    return {"frames": seq.frames(), "fell": fell, "kept": kept, "must": must, "forced": changing, "let_go": want & ~kept}


@dataclass
class View:
    """A tick of the level for a player (module doc)."""
    rr: dict                # rows.build's
    ctx: object             # decide.Ctx (prev: the frames in force)
    tiles: object
    fx: Facts
    order: dict             # {skill, tgt, side, born} [r, G] the orders in force (my-slot order)
    must: torch.Tensor      # [r, G] must change (the frame): the causes less the exempt
    fixed: torch.Tensor     # [r, G] never let go, never forced: in melee (hygiene), striking
    melee: torch.Tensor     # [r, G] my unit in melee (its row's m)
    cause: dict             # {first, hole, zone} [r, G] (before the exemptions)
    now: float              # battle seconds
    idx: torch.Tensor       # [r] the Tacticians' rows
    hygiene: bool = True
    # what a recorder stores (design_attack_v23 section 6): the level's raw state of the rows' battles [r, N, RAW] as
    # the level got it (my lord hidden), the passport cards [r, N, 69], the battle's bounds; None where not given
    raw: object = None
    card: object = None
    bounds: object = None
    sim: object = None      # the simulator's state (a tagger's, never a labeller's; None on the bridge)
    # for a player with needs_input (pin.NetPlayer): inputs.build of the rows' groups (its rows are rr's) and the group's
    # command [r, 7] (decide.order_vec: the operative's verb and pace); None for every other player
    inp: object = None
    command: object = None
    # the rows' parcel (R groups, parcel.Parcel) as the level got it: what inputs.build reads beside raw, card, tiles,
    # the areas and bounds - the training buffer rebuilds the network's input from them (tactic/imitate.py)
    parcel: object = None
    # our lord (tactic/lordtac.facts' dict, the level with a lord player; None without): his unhidden raw row, slot,
    # issued order, eligible, legal [r, K], ...; after the lord's player also request, new, (label)
    lord: object = None

    def frames(self, must=None):
        """frame_walk with this tick's frames in force and masks (must: another set of units forced)."""
        return frame_walk(self.ctx.mine_raw, self.ctx.able, self.tiles, self.ctx.prev, self.must if must is None else must,
                          self.fixed)


def masks(view, out, allow=(SC.HOLD, SC.ATTACK), with_approach=False):
    """(skill, target, side, change [r, G], counts {melee_changes, melee_blocked, rejected}) - the player's out after the
    code's masks (module doc), walked in slot order so an earlier order counts at once. change: the order (skill,
    target or frame) differs from the one in force. with_approach: also approach [r, G] (APPROACHES, drill T0-2) as the
    sixth: a new attack order takes out's approach (absent: FRONT), a flank another striker already holds turns FRONT;
    an order in force keeps its own (the side never changes an order in force); any other new order - FRONT."""
    fx = view.fx
    o = view.order
    skill, tgt, side = out["skill"].clone(), out["target"].clone(), out["side"].clone()
    ap_in = o.get("approach")
    ap_in = torch.zeros_like(skill) if ap_in is None else ap_in
    ap_out = out.get("approach")
    ap_out = torch.zeros_like(skill) if ap_out is None else ap_out.clone()
    want = (skill != o["skill"]) | (tgt != o["tgt"])
    melee = view.melee
    blocked = want & melee & view.hygiene
    t_row = fx.row_of_slot(tgt)
    w = Walk(fx)
    rejected = torch.zeros_like(want)
    allow_t = torch.tensor(allow, device=skill.device)
    for g in range(fx.G):
        on = want[:, g] & ~blocked[:, g] & fx.able[:, g]
        att = on & (skill[:, g] == SC.ATTACK)
        k = t_row[:, g]
        ok = att & (k >= 0) & w.open(g).gather(1, k.clamp(min=0)[:, None])[:, 0]
        bad = (att & ~ok) | (on & ~torch.isin(skill[:, g], allow_t))
        rejected[:, g] = bad
        a = torch.where(att & w.flank_free(k, ap_out[:, g]), ap_out[:, g], torch.zeros_like(ap_out[:, g]))
        if getattr(fx, "chase_on", False):
            is_ch_k = (k >= 0) & fx.chase_ok.gather(1, k.clamp(min=0)[:, None])[:, 0]
            a = torch.where(att & is_ch_k, torch.zeros_like(a), a)
        ap_out[:, g] = torch.where(on, a, ap_out[:, g])
        w.give(g, k, ok & ~bad, approach=a if with_approach else None)
        w.release(g, on & ~att & ~bad)
        side[:, g] = torch.where(ok & ~bad, w.side[:, g], side[:, g])
    # (a unit that does not choose - routing, dead - may only have its order taken away: hold, no target)
    gone = want & ~fx.able & ~((skill == SC.HOLD) & (tgt < 0))
    undo = blocked | rejected | gone
    skill = torch.where(undo, o["skill"], skill)
    tgt = torch.where(undo, o["tgt"], tgt)
    side = torch.where(undo, o["side"], side)
    given = (skill != o["skill"]) | (tgt != o["tgt"])
    fr = out["forced"] if "forced" in out else torch.zeros_like(given)
    change = (given | fr) & fx.able
    cnt = {"melee_changes": (change & melee).float(), "melee_blocked": blocked.float(), "rejected": rejected.float()}
    if not with_approach:
        return skill, tgt, side, change, cnt
    ap = torch.where(given, torch.where((skill == SC.ATTACK) & (tgt >= 0), ap_out, torch.zeros_like(ap_out)), ap_in)
    return skill, tgt, side, change, cnt, ap


def own(order, frames, fx, now, approach=False):
    """[R, G, 16] the orders in force as numbers a unit of mine (design_flank_v2.md section 7: frame on, s, f, hw, hd /
    pos_m; skill one-hot 4; has a target; the target's place s, f / pos_m (0 without a row); side one-hot 3; age / 60
    s). Mended as design_attack_v23 section 6 (critic 2, 6): the side is zeroed when the order has no target, and the
    age is 0 with no order (no target: the level's default skill is not an order of its own) and capped at
    orders.net.age_cap_s. frames None: no frame in force. The pointer's input (tactic/heads.py). approach (drill T0-2):
    [R, G, 19] - the order's approach one-hot 3 (APPROACHES; zeroed without a target; absent in order: FRONT) appended."""
    if approach:
        a = order.get("approach")
        a = torch.zeros_like(order["skill"]) if a is None else a
        hot = torch.nn.functional.one_hot(a.clamp(0, 2), 3).float() * (order["tgt"] >= 0).float()[..., None]
        return torch.cat([own(order, frames, fx, now), hot], -1)
    pos = float(cfg()["pos_m"])
    cap = float(c_orders()["net"]["age_cap_s"])
    if frames is None:
        z = torch.zeros(order["skill"].shape, device=order["skill"].device)
        frames = {"on": torch.zeros_like(z, dtype=torch.bool), "s": z, "f": z, "hw": z, "hd": z}
    on = frames["on"].float()
    fr = torch.stack([on, frames["s"] * on / pos, frames["f"] * on / pos, frames["hw"] * on / pos,
                      frames["hd"] * on / pos], -1)
    sk = torch.nn.functional.one_hot(order["skill"].clamp(0, len(SC.SKILLS) - 1), len(SC.SKILLS)).float()
    tg = order["tgt"] >= 0
    has = tg.float()[..., None]
    k = fx.t_row.clamp(min=0)
    seen = (fx.t_row >= 0).float()
    tp = torch.stack([fx.s.gather(1, k) * seen / pos, fx.f.gather(1, k) * seen / pos], -1)
    sd = torch.nn.functional.one_hot(order["side"].clamp(min=0), 3).float() * ((order["side"] >= 0) & tg).float()[..., None]
    age = torch.where(tg, (now - order["born"]).clamp(0.0, cap), torch.zeros_like(order["born"])) / 60.0
    return torch.cat([fr, sk, has, tp, sd, age[..., None]], -1)
