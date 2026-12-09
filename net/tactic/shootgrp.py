"""Stage 'Shooters' (ranged infantry, grp 2 anchored to infantry grp 0): unified teacher SR, per-shooter legality mask
(range, ammo > 0, direct-fire LOS), training labels and episode metrics for the two basic skills on the shared TacticNet2
pointer:
    1. Focus fire (TS-1): support an open legal target already targeted by an allied shooter (max count > 0, tie: nearest).
    2. Finish wavering (TS-2): when no target has count > 0, shoot the nearest open legal wavering target (w=1, r=0).
    Otherwise KEEP.

One consistent stateless rule (Astra 6.2 review finding 2: avoids conflicting labels between focus and wavering twins).
"""
import math

import torch

from net.tactic import cfg as tcfg
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.unit import scripts as SC

STEP_S = 5.0
LORD_COL = 36             # net/cards/passport.py: CASTES.index('lord') = 0 -> 36 (matches escort.py)
CAST_MISSILE_COL = 39     # net/cards/passport.py: CASTES.index('missile_infantry') = 3 -> 36 + 3 = 39
EXPENDABLE_COL = 55       # net/cards/passport.py: ATTRIBUTES.index('expendable') = 1 -> 54 + 1 = 55
DIRECT_COL = 66           # net/cards/passport.py: FLIGHT[0] ('direct') = 66
MUZZLE_VEL_COL = 68       # net/cards/passport.py: FLIGHT[2] ('muzzle_velocity' / 100 m/s) = 68
LINE_MARGIN_M = 10.0      # net/operative/lower.py:782 line_closed corridor margin
BLAST_FF_MARGIN_M = 4.0   # shockwave ex_allies FF exclusion: blast_r + 4.0 m edge gap
DIRECT_MELEE_FF_GAP_M = 14.0  # direct-fire melee-FF hygiene: small melee enemy <= 14m edge gap to non-exp ally
TIE_M = 1.0
SHIELD_COL = 17           # net/cards/passport.py: shield["missile_block_chance"] / 100.0
RUN_SPEED_COL = 5         # net/cards/passport.py: speed["run"] / 10.0
RANGE_COL = 29            # net/cards/passport.py: missile["range_m"] / 500.0
WARMACHINE_COL = 47       # net/cards/passport.py: CASTES.index('warmachine') = 11 -> 47
HIGH_PRIORITY_LARGE_COLS = (42, 43, 44, 51, 52)  # monstrous_infantry, monstrous_cavalry, monster, large, very_large
FAST_THREAT_RUN_NORM = 0.65      # speed >= 65
SNIPER_RANGE_NORM = 0.40         # range >= 200m
EXPENDABLE_FOCUS_CAP = 2         # max shooters on an expendable target when non-expendable targets are legal
REEVAL_AGE_S = 10.0              # seconds before shooters can re-evaluate low-priority / shielded targets
CALM_HOLD_S = 12.0               # calm mode: hold valid live target >= 12s unless wavering/HP threat/lost
CALM_LOS_BLOCK_S = 8.0           # calm mode: tolerate <8s direct-fire LOS flicker (bridges 5s tactic tick cleanly!)
CALM_RANGE_HYST_M = 12.0         # calm mode: +12m range hysteresis on existing target (aligned with unit/scripts.py!)
CALM_SCORE_RATIO = 1.35          # calm mode: require >=1.35x target score to switch targets

_BLAST_CACHE = {}


def _blast_allies_table(device):
    """Config-driven (vecs [M, 69], radii [M]) of all missile_infantry units in units.json whose missile
    blast is type='shockwave' with allies=True (e.g. warpfire_thrower 3m, poison_wind_globadiers 2m,
    death_globe_bombardiers 4m). Built from passport.load() with zero hardcoded unit names."""
    key = str(device)
    if key not in _BLAST_CACHE:
        from net.cards import passport as PP
        ps = PP.load()
        vecs, radii = [], []
        for _, p in sorted(ps.items()):
            if p.get("caste") != "missile_infantry":
                continue
            bl = (p.get("missile") or {}).get("blast") or {}
            if bl.get("type") == "shockwave" and bool(bl.get("allies")):
                vecs.append(PP.features(p))
                radii.append(float(bl["radius_m"]))
        if vecs:
            _BLAST_CACHE[key] = (
                torch.tensor(vecs, dtype=torch.float32, device=device),
                torch.tensor(radii, dtype=torch.float32, device=device),
            )
        else:
            _BLAST_CACHE[key] = (None, None)
    return _BLAST_CACHE[key]


def blast_allies_radius(card):
    """[..., N] float: shockwave blast radius (m) for missile_infantry units with ex_allies=True, else 0.0.
    Matches passport vectors strictly (max abs diff < 1e-3); guaranteed 0.0 for all non-blast shooters."""
    out = torch.zeros(card.shape[:-1], dtype=torch.float32, device=card.device)
    mi = is_missile_infantry(card)
    if not bool(mi.any()):
        return out
    vecs, radii = _blast_allies_table(card.device)
    if vecs is None:
        return out
    c69 = card[..., :vecs.shape[-1]]
    # [..., N, M] max abs diff against shockwave allies=True passport vectors
    diff = (c69[..., None, :] - vecs).abs().amax(-1)
    best_d, best_m = diff.min(-1)
    hit = mi & (best_d < 1e-3)
    if bool(hit.any()):
        out = torch.where(hit, radii[best_m], out)
    return out


def is_missile_infantry(card):
    """[B, N] bool: unit passport has caste == 'missile_infantry' (p39 > 0.5)."""
    return card[..., CAST_MISSILE_COL] > 0.5


def is_direct_fire(card):
    """[B, N] bool: unit passport has direct trajectory (p66 > 0.5)."""
    return card[..., DIRECT_COL] > 0.5


def line_closed_raw(raw, own_mask, card=None):
    """[B, i, j] bool: a standing own unit (other than i) lies in the direct-fire corridor from slot i to slot j.
    When `card is None` (default): exact 2D flat check (legacy bit-exact parity with lower.py:782-803).
    When `card is not None`: real WH3 ballistic arc + ground-height (`gh`) clearance matching `sim/missile.py:72,850`
    game probes (a flat v=100 m/s shot to 95-110m past friends at 40-50m is blocked; long-range 160-260m arcs or
    elevated shooters clear mid-field friendly heads cleanly!)."""
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    front = raw[..., I["front"]].float()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    friend = own_mask & stand                                            # [B, f]
    B, N = x.shape
    dx = x[:, None, :] - x[:, :, None]                                   # [B, i, j]
    dz = z[:, None, :] - z[:, :, None]
    L = torch.sqrt(dx * dx + dz * dz).clamp(min=1e-6)                    # [B, i, j]
    ux, uz = dx / L, dz / L
    # friend f relative to shooter i: [B, i, f]
    fx = x[:, None, :] - x[:, :, None]
    fz = z[:, None, :] - z[:, :, None]
    # along [B, i, j, f], across [B, i, j, f]
    along = fx[:, :, None, :] * ux[:, :, :, None] + fz[:, :, None, :] * uz[:, :, :, None]
    across = (fx[:, :, None, :] * (-uz[:, :, :, None]) + fz[:, :, None, :] * ux[:, :, :, None]).abs()
    hw = (front * 0.5)[:, None, None, :]                                 # [B, 1, 1, f]
    eye = torch.eye(N, dtype=torch.bool, device=raw.device)[None, :, None, :]  # i == f
    blk = (
        friend[:, None, None, :]
        & ~eye
        & (along > LINE_MARGIN_M)
        & (along < (L[:, :, :, None] - LINE_MARGIN_M))
        & (across < hw)
    )
    if card is not None and bool(blk.any()):
        # Real WH3 parabolic arc + terrain elevation clearance (sim/missile.py:72,850 game probes):
        # muzzle 1.5m, aim 1.1m, friend effective head+spread clearance 2.8m above friend ground gh_f.
        gh = raw[..., I["gh"]].float()                                   # [B, N]
        depth = raw[..., I["depth"]].float().clamp(min=2.0)              # [B, N]
        v_raw = card[..., MUZZLE_VEL_COL].float() * 100.0
        v = torch.where(v_raw > 1.0, v_raw, torch.full_like(v_raw, 100.0)).clamp(min=30.0)
        L4 = L[:, :, :, None]                                            # [B, i, j, 1]
        hd4 = (depth * 0.5)[:, None, None, :]                            # [B, 1, 1, f]
        gh_i = gh[:, :, None, None] + 1.5
        gh_j = gh[:, None, :, None] + 1.1
        gh_f_top = gh[:, None, None, :] + 2.8
        v2_2 = (2.0 * v * v)[:, :, None, None]                           # [B, i, 1, 1]
        arc_low = torch.zeros_like(blk)
        for sgn in (-1.0, 1.0):
            ax = (along + sgn * hd4).clamp(min=0.0)
            ax = torch.minimum(ax, L4)
            y_line = gh_i + (ax / L4) * (gh_j - gh_i)
            y_arc = y_line + (9.81 * ax * (L4 - ax).clamp(min=0.0)) / v2_2
            arc_low = arc_low | (y_arc <= gh_f_top)
        blk = blk & arc_low
    return blk.any(3)                                                    # [B, i, j]


def blast_unsafe_targets(raw, card, shooters, own_all):
    """([B, N] is_blast_shooter, [B, N, N] unsafe_pair [i, j]) using formation bounding-box edge gap
    (geometry.rect_gap) between EVERY standing non-expendable own unit (including own Lord!) and enemy j.
    Fast-paths cleanly when no shockwave ex_allies=True shooter is present."""
    I = TR.I
    blast_r = blast_allies_radius(card)
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    is_blast = shooters & stand & (blast_r > 0.0)
    B, N = shooters.shape
    if not bool(is_blast.any()):
        return is_blast, torch.zeros((B, N, N), dtype=torch.bool, device=raw.device)
    from sim import geometry
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b_ang = raw[..., I["b"]].float()
    front = raw[..., I["front"]].float()
    depth = raw[..., I["depth"]].float()
    gap = geometry.rect_gap(x, z, b_ang, front, depth)                  # [B, f, j]
    ally_val = own_all & stand & (card[..., EXPENDABLE_COL] < 0.5)      # [B, f] non-expendable allies (incl. Lord)
    inf = torch.full_like(gap, float("inf"))
    min_ally_gap = torch.where(ally_val[:, :, None], gap, inf).amin(1)  # [B, j]
    unsafe = is_blast[:, :, None] & (min_ally_gap[:, None, :] <= (blast_r[:, :, None] + BLAST_FF_MARGIN_M))
    return is_blast, unsafe


def apply_blast_stop(out, raw, card, shooters, own_all, tac=None):
    """Dynamic per-second Blast FF stop for shockwave ex_allies=True missile infantry (sim + bridge parity):
    - If a blast shooter's active ATTACK order (or in-force tac target) targets an enemy j with a standing
      non-expendable own unit (including own Lord) within blast_r + 4.0 m box edge gap -> immediately release
      to HOLD + hold_fire=True (sim ready &= ~hold_fire; bridge orders.stop_firing(uc) = halt + fire_at_will(false))!
    - If a blast shooter is on HOLD/KEEP (fire-at-will) while ANY standing enemy in range is blast-unsafe ->
      set HOLD + hold_fire=True so fire-at-will cannot nuke allies walking into the blast zone!
    - Fast-paths with 0.0 diff whenever no blast shooter is present."""
    is_blast, unsafe = blast_unsafe_targets(raw, card, shooters, own_all)
    if not bool(is_blast.any()):
        return out
    from sim import orders as O
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    side = raw[..., I["side"]].round().long()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    vis = raw[..., I["vis"]] > 0
    rng = raw[..., I["range"]].float()
    own_side = torch.where(shooters, side, torch.zeros_like(side)).amax(1)
    foe = (side != own_side[:, None]) & (side > 0) & stand & vis
    dist = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    in_rng = foe[:, None, :] & (dist <= rng[:, :, None])

    # Determine effective active target (from out if ATTACK, else from tac order in force if KEEP)
    eff_kind = out.kind
    eff_tgt = out.target
    if tac is not None:
        tac_o = tac.orders_of()
        is_keep = (out.kind == O.KEEP) & tac_o["on"]
        tac_att = is_keep & (tac_o["skill"] == SC.ATTACK) & (tac_o["tgt"] >= 0)
        eff_kind = torch.where(tac_att, torch.full_like(eff_kind, O.ATTACK), eff_kind)
        eff_tgt = torch.where(tac_att, tac_o["tgt"], eff_tgt)

    has_att = is_blast & (eff_kind == O.ATTACK) & (eff_tgt >= 0)
    tc = eff_tgt.clamp(min=0)
    att_unsafe = has_att & unsafe.gather(2, tc[..., None])[..., 0]
    faw_unsafe = is_blast & ~has_att & (in_rng & unsafe).any(2)
    stop = att_unsafe | faw_unsafe
    if not bool(stop.any()):
        return out

    out = out.clone()
    out.kind = torch.where(stop, torch.full_like(out.kind, O.HOLD), out.kind)
    out.target = torch.where(stop, torch.full_like(out.target, -1), out.target)
    hf = torch.zeros_like(stop) if out.hold_fire is None else out.hold_fire.clone()
    out.hold_fire = hf | stop
    if tac is not None and bool(att_unsafe.any()):
        # Clear stale active attack order in Tacticians store across whichever active group owns each unsafe shooter
        B, G, N = tac.B, tac.G, tac.N
        s_m = att_unsafe[:, None, :].expand(B, G, N).reshape(B * G, N) & tac.mine & tac.active[:, None]
        if bool(s_m.any()):
            tac.skill = torch.where(s_m, torch.full_like(tac.skill, SC.HOLD), tac.skill)
            tac.tgt = torch.where(s_m, torch.full_like(tac.tgt, -1), tac.tgt)
    return out


def is_large_unit(card):
    """[..., N] bool: monster / monstrous_infantry / monstrous_cavalry / large / very_large."""
    lg = torch.zeros(card.shape[:-1], dtype=torch.bool, device=card.device)
    for col in HIGH_PRIORITY_LARGE_COLS:
        lg = lg | (card[..., col] > 0.5)
    return lg


def is_weapon_team(card):
    """[..., N] bool: 100% passport-driven high-threat non-expendable missile infantry weapon teams:
    direct-fire elite gunners/snipers (Warpfire Throwers, Ratling Guns, Jezzails, Handgunners, Ironsides,
    Long Rifles) OR shockwave blast weapon teams (Poison Wind Globadiers, Death Globe Bombardiers);
    excludes expendable / ordinary arching shooters."""
    return (
        (card[..., CAST_MISSILE_COL] > 0.5)
        & (card[..., EXPENDABLE_COL] < 0.5)
        & ((card[..., DIRECT_COL] > 0.5) | (blast_allies_radius(card) > 0.0))
    )


def is_small_lord(card):
    """[..., N] bool: small (non-large) foot lord."""
    return (card[..., LORD_COL] > 0.5) & ~is_large_unit(card)


def direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=False):
    """[B, N] bool: small (non-large) standing enemy j locked in melee (m > 0) with a standing
    non-expendable own unit within <= DIRECT_MELEE_FF_GAP_M (14.0 m) formation edge gap.
    When `allow_shooter_rescue=True`, exempts enemies locked in melee (`m > 0`) with an own standing
    shooter (also `m > 0`, gap <= 14m) so neighboring direct-fire shooters with clear physical LOS
    (`~line_closed_raw`) can legally rescue our shooters."""
    I = TR.I
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    melee = raw[..., I["m"]] > 0
    small_melee = stand & melee & ~is_large_unit(card)
    if not bool(small_melee.any()):
        return torch.zeros_like(small_melee)
    ally_val = own_all & stand & (card[..., EXPENDABLE_COL] < 0.5)
    if not bool(ally_val.any()):
        return torch.zeros_like(small_melee)
    from sim import geometry
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    b_ang = raw[..., I["b"]].float()
    front = raw[..., I["front"]].float()
    depth = raw[..., I["depth"]].float()
    gap = geometry.rect_gap(x, z, b_ang, front, depth)                  # [B, f, j]
    inf = torch.full_like(gap, float("inf"))
    min_ally_gap = torch.where(ally_val[:, :, None], gap, inf).amin(1)  # [B, j]
    res = small_melee & (min_ally_gap <= DIRECT_MELEE_FF_GAP_M)
    if allow_shooter_rescue and bool(res.any()):
        own_sh_m = own_all & stand & melee & is_missile_infantry(card)
        if bool(own_sh_m.any()):
            min_sh_gap = torch.where(own_sh_m[:, :, None], gap, inf).amin(1)
            res = res & ~(min_sh_gap <= DIRECT_MELEE_FF_GAP_M)
    return res


def high_priority_threats(card):
    """[..., N] bool: 100% passport-driven high-priority ranged targets:
    monsters / monstrous infantry / monstrous cavalry / large / very_large, fast flankers (speed >= 65),
    direct-fire non-expendable weapon teams / elite gunners, or long-range snipers / artillery
    (range >= 200m or warmachine)."""
    hp = (
        (card[..., RUN_SPEED_COL] >= FAST_THREAT_RUN_NORM - 1e-4)
        | (card[..., RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4)
        | (card[..., WARMACHINE_COL] > 0.5)
        | is_weapon_team(card)
        | is_large_unit(card)
    )
    return hp


def legal_ranged(raw, card, shooters, own_all, cap_expendable=False, contextual_open=False, screen_open=False):
    """([B, N, N] per-shooter legal [i, j], [B, N] group mask any_i) for ranged group 2.
    For each shooter slot i in `shooters`:
      - shooter is alive, standing (not routing/shattered), not in melee, ammo > 0
      - enemy j is alive, seen (vis > 0), standing (~r & ~s), different side
      - centre-to-centre dist(i, j) <= range(i)
      - if direct fire (p66 > 0.5): ~line_closed_raw(i, j)
      - if shockwave blast with ex_allies=True: no standing non-expendable (p55 < 0.5) own unit
        (including own Lord) within blast_r + 4.0 m formation box edge gap of j.
      - if cap_expendable=True (strictly preserving cap_expendable=False bit-exact legacy parity):
        (a) Small foot enemy Lord mask: mask small (non-large) foot lords whenever any non-small-lord enemy is legal.
        (b) Direct-fire friendly-fire melee hygiene: for direct-fire shooters, mask small melee-locked enemies
            within <= 14m edge gap of a standing non-expendable ally whenever any clear/large target is legal.
        When contextual_open=False (legacy scripted priority masks):
        (c) High-priority vs shielded infantry hygiene: mask shielded non-HP infantry whenever a high-priority
            non-small-lord threat (weapon teams, monsters, fast flankers, snipers/artillery) is legal.
        (d) Expendable cap: cap expendable targets (p55 > 0.5) at <= EXPENDABLE_FOCUS_CAP (2) shooters and
            mask expendables completely for shooters with legal high-priority threats.
        When contextual_open=True (Pilot 1 contextual RL): physical/FF safety (a, b) stays active while scripted
        priority masks (c, d) are lifted so the neural net decides target priority from battlefield context.
    """
    I = TR.I
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    side = raw[..., I["side"]].round().long()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    ammo_ok = raw[..., I["ammo"]].float() > 0
    rng = raw[..., I["range"]].float()
    melee = raw[..., I["m"]] > 0
    vis = raw[..., I["vis"]] > 0
    # shooter's side (assume side 1 where shooters exist)
    own_side = torch.where(shooters, side, torch.zeros_like(side)).amax(1)  # [B]
    foe = (side != own_side[:, None]) & (side > 0) & stand & vis         # [B, j]
    dist = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    direct = is_direct_fire(card)                                        # [B, i]
    closed = line_closed_raw(raw, own_all, card=card if cap_expendable else None)  # [B, i, j]
    if cap_expendable:
        # WH3 physics: direct-fire gunners shoot cleanly OVER friendly human infantry onto large/very_large monsters.
        large_tgt = is_large_unit(card)                                  # [B, j]
        eff_closed = closed & ~large_tgt[:, None, :]
    else:
        eff_closed = closed
    sh_ok = shooters & stand & ~melee & ammo_ok & (rng > 0)              # [B, i]
    ok = (
        sh_ok[:, :, None]
        & foe[:, None, :]
        & (dist <= rng[:, :, None])
        & (~direct[:, :, None] | ~eff_closed)
    )
    _, unsafe = blast_unsafe_targets(raw, card, sh_ok, own_all)
    ok = ok & ~unsafe
    if cap_expendable and bool(ok.any()):
        is_exp = card[..., EXPENDABLE_COL] > 0.5                         # [B, N]
        is_hp = high_priority_threats(card) & ~is_exp                    # [B, N]
        small_lord = is_small_lord(card)                                 # [B, N]
        shld = card[..., SHIELD_COL] > 0.05                              # [B, N]
        melee_ff = direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=screen_open) if bool((sh_ok & direct).any()) else None
        B, N = shooters.shape
        ok = ok.clone()
        for b in range(B):
            sh_list = ok[b].any(1).nonzero()[:, 0].tolist()
            if not sh_list:
                continue
            sm_lord_b = small_lord[b]
            has_sm_lord = (not screen_open) and bool(sm_lord_b.any().item())
            melee_ff_b = melee_ff[b] if melee_ff is not None else None
            has_melee_ff = bool(melee_ff_b is not None and melee_ff_b.any().item())
            hp_unexp = is_hp[b] & ~sm_lord_b
            shld_non_hp = shld[b] & ~is_hp[b]
            has_shld_non_hp = bool(shld_non_hp.any().item())
            for i in sh_list:
                # (a) Small foot enemy Lord mask (mounted/large lords remain legal!)
                if has_sm_lord and bool((ok[b, i] & sm_lord_b).any().item()):
                    if bool((ok[b, i] & ~sm_lord_b).any().item()):
                        ok[b, i, sm_lord_b] = False
                # (b) Direct-fire friendly-fire melee hygiene: avoid shooting small melee-locked
                #     enemies in the backs of our own G0 infantry when any clear/large target is legal
                if has_melee_ff and bool(direct[b, i].item()) and bool((ok[b, i] & melee_ff_b).any().item()):
                    if bool((ok[b, i] & ~melee_ff_b).any().item()):
                        ok[b, i, melee_ff_b] = False
                # (c) High-priority vs shielded infantry hygiene (lifted when contextual_open=True so RL can stop breakthroughs!)
                if (not contextual_open) and has_shld_non_hp and bool((ok[b, i] & hp_unexp).any().item()):
                    ok[b, i, shld_non_hp] = False
            if contextual_open:
                continue
            exp_enemies = (foe[b] & is_exp[b]).nonzero()[:, 0].tolist()
            if not exp_enemies:
                continue
            for e in exp_enemies:
                sh_for_e = ok[b, :, e].nonzero()[:, 0].tolist()
                if not sh_for_e:
                    continue
                only_exp = []
                val_no_hp = []
                val_has_hp = []
                for i in sh_for_e:
                    has_non_exp = bool((ok[b, i] & ~is_exp[b]).any().item())
                    if not has_non_exp:
                        only_exp.append(i)
                    elif bool((ok[b, i] & hp_unexp).any().item()):
                        val_has_hp.append(i)
                    else:
                        val_no_hp.append(i)
                # Shooters with legal high-priority threats never waste fire on expendable trash
                for i in val_has_hp:
                    ok[b, i, e] = False
                # Cap total shooters allowed to target expendable e at EXPENDABLE_FOCUS_CAP
                # (keeping only_exp untouched so no shooter ever goes idle)
                allow_extra = max(0, EXPENDABLE_FOCUS_CAP - len(only_exp))
                if len(val_no_hp) > allow_extra:
                    val_no_hp.sort(key=lambda i: float(dist[b, i, e].item()))
                    for i in val_no_hp[allow_extra:]:
                        ok[b, i, e] = False
    return ok, ok.any(1)


def _calm_target_scores(raw_b, card_b, shooter_i):
    """Per-enemy target priority score for calm shooter hysteresis (100% passport/state-driven).
    Mirrors Point 2/3/4 priority hierarchy so `calm` unlocks after 12s when a strictly higher-tier
    threat enters range (Snipers > Arching Blast > Direct Blast/Gunners > Armored/High-DPS inf > Shielded inf > Expendable),
    while preserving legacy calm ratios (wt > ogre * 1.20, small_lord < clan * 0.60)."""
    I = TR.I
    N = raw_b.shape[0]
    hp = high_priority_threats(card_b)
    wt = is_weapon_team(card_b)
    sm_lord = is_small_lord(card_b)
    exp = card_b[:, EXPENDABLE_COL] > 0.5
    shld = card_b[:, SHIELD_COL] > 0.05
    wav = (raw_b[:, I["w"]] > 0.5) & ~(raw_b[:, I["r"]] > 0)
    is_sn_tgt = (card_b[:, CAST_MISSILE_COL] > 0.5) & (card_b[:, RANGE_COL] >= SNIPER_RANGE_NORM - 1e-4) & ~exp
    bl_r = blast_allies_radius(card_b)
    is_arch_bl = (bl_r > 0.0) & ~(card_b[:, DIRECT_COL] > 0.5) & ~exp
    # Shooter AP share for armored-infantry unlock (e.g. Long Rifles switching from shielded Spearmen to Greatswords)
    log500 = math.log1p(500.0)
    sh_md = max(math.expm1(float(card_b[shooter_i, 31].item()) * log500), 0.0)
    sh_ma = max(math.expm1(float(card_b[shooter_i, 32].item()) * log500), 0.0)
    sh_hi_ap = (sh_ma / max(sh_md + sh_ma, 1e-6)) >= 0.65
    hi_arm_inf = (card_b[:, 16] >= 0.35 - 1e-4) & ~hp & ~exp & ~sm_lord
    mel_d = torch.expm1(card_b[:, 10].float() * log500).clamp(min=0.0)
    mel_ap = torch.expm1(card_b[:, 11].float() * log500).clamp(min=0.0)
    mel_bvi = (card_b[:, 13].float() * 50.0).clamp(min=0.0)
    hi_dps_unsh = (~shld) & (~exp) & (~hp) & (~sm_lord) & ((mel_d + 1.5 * mel_ap + 0.8 * mel_bvi) >= 36.0)

    sx, sz = float(raw_b[shooter_i, I["x"]].item()), float(raw_b[shooter_i, I["z"]].item())
    rng = max(float(raw_b[shooter_i, I["range"]].item()), 50.0)
    dx = raw_b[:, I["x"]].float() - sx
    dz = raw_b[:, I["z"]].float() - sz
    dist = torch.sqrt(dx * dx + dz * dz)
    prox = 1.0 + 0.35 * (1.0 - (dist / rng).clamp(0.0, 1.0))
    sc = torch.ones(N, dtype=torch.float32, device=raw_b.device) * prox
    sc = torch.where(exp, sc * 0.55, sc)
    sc = torch.where(sm_lord, sc * 0.45, sc)
    sc = torch.where(shld & ~hp, sc * 0.80, sc)
    if sh_hi_ap:
        sc = torch.where(hi_arm_inf, sc * 1.30, sc)
    sc = torch.where(hi_dps_unsh, sc * 1.15, sc)
    sc = torch.where(hp & ~exp, sc * 2.10, sc)
    sc = torch.where(wt, sc * 1.25, sc)
    sc = torch.where(is_arch_bl, sc * 1.08, sc)
    sc = torch.where(is_sn_tgt, sc * 1.18, sc)
    sc = torch.where(wav, sc * 1.45, sc)
    return sc


def _shooter_tac_row(tac, b, i):
    """Find the active Tacticians row index `b * G + g` owning shooter slot `i` (works for both legacy G=3 g=2 and dynamic G=40)."""
    G = tac.G
    r_base = b * G
    if G >= 3 and bool(tac.active[r_base + 2].item()) and bool(tac.mine[r_base + 2, i].item()):
        return r_base + 2
    col = tac.active[r_base:r_base + G] & tac.mine[r_base:r_base + G, i]
    if bool(col.any()):
        return r_base + int(col.nonzero()[0, 0].item())
    return (r_base + 2) if G >= 3 else -1


def apply_los_hysteresis(
    unit_legal,
    raw,
    card,
    tac,
    shooters,
    own_all,
    now,
    los_blk_state,
    block_s=CALM_LOS_BLOCK_S,
    cap_expendable=True,
    contextual_open=False,
    screen_open=False,
):
    """Calm mode LOS flicker tolerance: if a shooter's current live target is still alive, standing, visible,
    in range, ammo > 0, and blast-safe, and ONLY blocked by direct-fire `line_closed_raw` for < `block_s` (8s)
    or drifted <= CALM_RANGE_HYST_M (12m) past range, keep it legal in `unit_legal` so 1-tick LOS flickers do not
    cause attack<->hold drops. NEVER restores targets masked out by cap_expendable / (a) small_lord /
    (b) direct-fire melee-FF / (c) shielded non-HP vs HP threat."""
    if tac is None or tac.G < 1 or shooters is None or unit_legal is None or los_blk_state is None:
        return unit_legal
    I = TR.I
    B, G = tac.B, tac.G
    now = float(now)
    direct = is_direct_fire(card)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    alive = raw[..., I["alive"]] > 0
    stand = alive & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    vis = raw[..., I["vis"]] > 0
    rng = raw[..., I["range"]].float()
    ammo_ok = raw[..., I["ammo"]].float() > 0
    melee = raw[..., I["m"]] > 0
    _, unsafe = blast_unsafe_targets(raw, card, shooters, own_all)
    closed = line_closed_raw(raw, own_all, card=card if cap_expendable else None)
    if cap_expendable:
        large_tgt = is_large_unit(card)
        eff_closed = closed & ~large_tgt[:, None, :]
        is_exp = card[..., EXPENDABLE_COL] > 0.5
        is_hp = high_priority_threats(card) & ~is_exp
        small_lord = is_small_lord(card)
        shld = card[..., SHIELD_COL] > 0.05
        melee_ff = direct_melee_ff_enemies(raw, card, own_all, allow_shooter_rescue=screen_open) if bool((shooters & direct).any()) else None
    else:
        eff_closed = closed
        is_exp = is_hp = small_lord = shld = melee_ff = None

    out = unit_legal
    cloned = False
    for b in range(B):
        sh_sl = shooters[b].nonzero()[:, 0].tolist()
        for i in sh_sl:
            key = (b, i)
            r2 = _shooter_tac_row(tac, b, i)
            if r2 < 0:
                los_blk_state.pop(key, None)
                continue
            if int(tac.skill[r2, i].item()) != SC.ATTACK:
                los_blk_state.pop(key, None)
                continue
            t_cur = int(tac.tgt[r2, i].item())
            if t_cur < 0:
                los_blk_state.pop(key, None)
                continue
            if bool(unit_legal[b, i, t_cur].item()):
                los_blk_state.pop(key, None)
                continue
            # NEVER restore targets masked out by (a) small_lord, (b) direct-fire melee-FF,
            # (c) shielded non-HP vs HP threat, or (d) cap_expendable when a valid target exists!
            if cap_expendable and bool(unit_legal[b, i].any().item()):
                sm_lord_b = small_lord[b]
                hp_unexp = is_hp[b] & ~sm_lord_b
                if (not screen_open) and bool(sm_lord_b[t_cur].item()) and bool((unit_legal[b, i] & ~sm_lord_b).any().item()):
                    los_blk_state.pop(key, None)
                    continue
                if (
                    melee_ff is not None
                    and bool(direct[b, i].item())
                    and bool(melee_ff[b, t_cur].item())
                    and bool((unit_legal[b, i] & ~melee_ff[b]).any().item())
                ):
                    los_blk_state.pop(key, None)
                    continue
                if (
                    (not contextual_open)
                    and bool(shld[b, t_cur].item())
                    and (not bool(is_hp[b, t_cur].item()))
                    and bool((unit_legal[b, i] & hp_unexp).any().item())
                ):
                    los_blk_state.pop(key, None)
                    continue
                if (not contextual_open) and bool(is_exp[b, t_cur].item()) and bool((unit_legal[b, i] & ~is_exp[b]).any().item()):
                    los_blk_state.pop(key, None)
                    continue
            # Restore when:
            #   (a) existing target drifted 1..CALM_RANGE_HYST_M (12m) past range (matching scripts.py +12m hysteresis!), OR
            #   (b) direct-fire LOS (`closed`) flickered for < block_s (8s) while within range + 12m!
            sh_base_ok = (
                bool(stand[b, i].item())
                and (not bool(melee[b, i].item()))
                and bool(ammo_ok[b, i].item())
            )
            t_valid = bool(stand[b, t_cur].item()) and bool(vis[b, t_cur].item()) and (not bool(unsafe[b, i, t_cur].item()))
            if sh_base_ok and t_valid:
                d_it = math.hypot(float(x[b, t_cur].item()) - float(x[b, i].item()),
                                  float(z[b, t_cur].item()) - float(z[b, i].item()))
                rng_i = float(rng[b, i].item())
                is_closed = bool(direct[b, i].item()) and bool(eff_closed[b, i, t_cur].item())
                if (not is_closed) and (rng_i < d_it <= rng_i + CALM_RANGE_HYST_M):
                    los_blk_state.pop(key, None)
                    if not cloned:
                        out = unit_legal.clone()
                        cloned = True
                    out[b, i, t_cur] = True
                    continue
                if is_closed and d_it <= rng_i + CALM_RANGE_HYST_M:
                    prev = los_blk_state.get(key)
                    if prev is None or prev[0] != t_cur:
                        los_blk_state[key] = (t_cur, now)
                        t0 = now
                    else:
                        t0 = float(prev[1])
                    if (now - t0) < float(block_s):
                        if not cloned:
                            out = unit_legal.clone()
                            cloned = True
                        out[b, i, t_cur] = True
                    continue
            los_blk_state.pop(key, None)
    return out


def unlock_shooter_reeval(
    tac,
    raw,
    card,
    shooters,
    unit_legal,
    now,
    min_age_s=REEVAL_AGE_S,
    calm=False,
    out_saved=None,
    contextual_open=False,
    ctx_reeval_s=10.0,
):
    """Controlled Group 2 shooter target re-evaluation (breaking the permanent ~fx.striking lock on trash):
    Clears stale/low-priority shooter targets in `tac` BEFORE TacticNet ticks so `head_free(fx)` unlocks
    and TacticNet itself re-aims onto high-priority threats (monsters, monstrous inf, fast flankers, snipers)
    or unshielded targets! Zero forced targets — purely unlocks `~fx.striking`.

    When `calm=True` (Wave 2 Calm Shooter Hysteresis):
      - Holds a valid live target in range & LOS for at least `CALM_HOLD_S` (12 s) UNLESS:
          (a) a legal wavering enemy (`TS-2`) exists while current target is not wavering, OR
          (b) a high-priority threat enters range while shooting an expendable/low-prio target AND
              new target score >= 1.35x current!
      - Records unlocked targets in `out_saved[(b, i)]` so caller restores them if TacticNet chooses KEEP
        (preventing 1-tick attack->hold->attack drops whenever a legal target exists!)."""
    if tac is None or tac.G < 1 or shooters is None or unit_legal is None:
        return 0
    I = TR.I
    B, G = tac.B, tac.G
    hp_all = high_priority_threats(card)
    exp_all = card[..., EXPENDABLE_COL] > 0.5
    shld_all = card[..., SHIELD_COL] > 0.05
    wav_all = (raw[..., I["w"]] > 0.5) & ~(raw[..., I["r"]] > 0)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    now = float(now)
    hold_age_s = CALM_HOLD_S if calm else float(min_age_s)
    unlocked = 0
    for b in range(B):
        sh_sl = shooters[b].nonzero()[:, 0].tolist()
        hp_b = hp_all[b] & ~exp_all[b]
        exp_b = exp_all[b]
        shld_b = shld_all[b]
        wav_b = wav_all[b]
        for i in sh_sl:
            r2 = _shooter_tac_row(tac, b, i)
            if r2 < 0:
                continue
            if int(tac.skill[r2, i].item()) != SC.ATTACK:
                continue
            t_cur = int(tac.tgt[r2, i].item())
            if t_cur < 0:
                continue
            leg_i = unit_legal[b, i]
            if not bool(leg_i.any().item()):
                continue
            age = now - float(tac.born[r2, i].item())
            cur_is_hp = bool(hp_b[t_cur].item())
            cur_is_exp = bool(exp_b[t_cur].item())
            cur_is_shld = bool(shld_b[t_cur].item())
            hp_leg = leg_i & hp_b
            has_hp = bool(hp_leg.any().item())
            should_unlock = False

            if calm:
                if not bool(leg_i[t_cur].item()):
                    continue
                other_leg = leg_i.clone()
                other_leg[t_cur] = False
                if not bool(other_leg.any().item()):
                    continue
                scores = _calm_target_scores(raw[b], card[b], i)
                cur_sc = float(scores[t_cur].item())
                cur_is_wav = bool(wav_b[t_cur].item())
                wav_other = other_leg & wav_b
                hp_other = other_leg & hp_b
                if (not cur_is_wav) and bool(wav_other.any().item()):
                    # Exception (b): wavering TS-2 target available while current target is steady
                    should_unlock = True
                elif (not cur_is_hp) and bool(hp_other.any().item()):
                    # Exception (c): high-prio threat enters range while shooting low-prio/expendable AND >= 1.35x score
                    best_hp_sc = float(scores[hp_other].max().item())
                    if best_hp_sc >= CALM_SCORE_RATIO * cur_sc:
                        should_unlock = True
                elif age >= hold_age_s:
                    # After >= 12s hold: only unlock if another legal target is >= 1.35x higher priority
                    best_other_sc = float(scores[other_leg].max().item())
                    if best_other_sc >= CALM_SCORE_RATIO * cur_sc:
                        should_unlock = True
                # Independent contextual_open age gate (never swallowed by hp_other branch!)
                if (not should_unlock) and contextual_open and age >= float(ctx_reeval_s):
                    should_unlock = True
            else:
                # Legacy behavior (exact V_shoot parity when calm=False)
                if (not cur_is_hp) and has_hp:
                    should_unlock = True
                elif age >= hold_age_s and (cur_is_exp or cur_is_shld):
                    better = leg_i & ~exp_b & (~shld_b | hp_b)
                    if bool(better.any().item()):
                        should_unlock = True
                elif age >= hold_age_s and cur_is_hp and has_hp:
                    d_cur = math.hypot(float(x[b, t_cur].item()) - float(x[b, i].item()),
                                       float(z[b, t_cur].item()) - float(z[b, i].item()))
                    d_hp = min(
                        math.hypot(float(x[b, j].item()) - float(x[b, i].item()),
                                   float(z[b, j].item()) - float(z[b, i].item()))
                        for j in hp_leg.nonzero()[:, 0].tolist()
                    )
                    if d_hp + 25.0 < d_cur:
                        should_unlock = True

            if should_unlock:
                if out_saved is not None:
                    out_saved[(b, i)] = (
                        int(tac.skill[r2, i].item()),
                        int(tac.tgt[r2, i].item()),
                        int(tac.side[r2, i].item()),
                        float(tac.born[r2, i].item()),
                    )
                tac.tgt[r2, i] = -1
                tac.skill[r2, i] = SC.HOLD
                unlocked += 1
    return unlocked


def _raw_rows(v, col):
    fx = v.fx
    x = v.raw[..., TR.I[col]].float()
    return torch.where(fx.slot >= 0, x.gather(1, fx.slot.clamp(min=0)), torch.zeros_like(fx.s))


def wavering_rows(v):
    """[R, K] bool: valid standing enemy rows that are wavering (w > 0, r == 0, s == 0)."""
    fx = v.fx
    w = _raw_rows(v, "w") > 0.5
    s = _raw_rows(v, "s") > 0.5
    return fx.valid & w & ~fx.r & ~s


def pick_walk(v):
    """Unified stateless shooter teacher over v (grp 2) in slot order:
    returns (k_out [R, G] chosen row or -1, cause_kind [R, G] 0=none 1=focus 2=waver, tie [R, G] bool,
    head [R, G] bool)."""
    from net.tactic import heads as HD
    fx = v.fx
    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device
    head = HD.head_free(fx)
    wav = wavering_rows(v)                                               # [R, K]
    w = OR.Walk(fx)
    k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
    ckind = torch.zeros((R, G), dtype=torch.long, device=dev)
    tie_out = torch.zeros((R, G), dtype=torch.bool, device=dev)
    inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
    for g in range(G):
        op = w.open(g)                                                   # [R, K]
        dist = fx.g_dist[:, g].double()
        cnt = w.count.double()                                           # [R, K]
        # 1. Focus: open targets with count > 0 -> maximize count, tiebreak min dist
        foc = op & (cnt > 0.5)
        has_f = foc.any(1)
        f_score = torch.where(foc, -cnt * 1e6 + dist + fx.slot.double() * 1e-6, inf)
        kf = f_score.argmin(1)
        # tie check for focus (two targets with equal max count and dist within TIE_M)
        f2 = f_score.clone()
        f2.scatter_(1, kf[:, None], float("inf"))
        f_tie = has_f & ((f2.amin(1) - f_score.gather(1, kf[:, None])[:, 0]) < TIE_M)
        # 2. Wavering: when no focus target, nearest open wavering target
        wv = op & wav & ~has_f[:, None]
        has_w = wv.any(1)
        w_score = torch.where(wv, dist + fx.slot.double() * 1e-6, inf)
        kw = w_score.argmin(1)
        w2 = w_score.clone()
        w2.scatter_(1, kw[:, None], float("inf"))
        w_tie = has_w & ((w2.amin(1) - w_score.gather(1, kw[:, None])[:, 0]) < TIE_M)
        # combine
        kg = torch.where(has_f, kf, torch.where(has_w, kw, torch.full_like(kf, -1)))
        ck = torch.where(has_f, torch.ones_like(kf), torch.where(has_w, torch.full_like(kf, 2), torch.zeros_like(kf)))
        tg = torch.where(has_f, f_tie, torch.where(has_w, w_tie, torch.zeros_like(f_tie)))
        active = head[:, g]
        kg = torch.where(active, kg, torch.full_like(kg, -1))
        ck = torch.where(active, ck, torch.zeros_like(ck))
        tg = active & tg
        k_out[:, g] = kg
        ckind[:, g] = ck
        tie_out[:, g] = tg
        on = active & (kg >= 0)
        if bool(on.any()):
            w.give(g, kg.clamp(min=0), on)
    return k_out, ckind, tie_out, head


class SR:
    """Unified stateless shooter teacher (Focus -> Wavering -> KEEP)."""
    name = "SR"
    needs_input = False

    def __init__(self):
        self.allow = (SC.HOLD, SC.ATTACK)
        self.last_tags = None

    def __call__(self, v):
        from net.tactic import pin as PN
        fx = v.fx
        fr = v.frames()
        kk, ckind, tie, head = pick_walk(v)
        att = kk >= 0
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
        # idle stays HOLD (never COUNTER for shooters)
        skill = torch.where(fx.able & (tgt < 0) & (skill != SC.HOLD), torch.full_like(skill, SC.HOLD), skill)
        self.last_tags = {"cause": ckind, "tie": tie, "head": head, "k": kk}
        return PN._out(v, fr, skill, tgt, side)


def labels(v, lab):
    """Training tags T for ShardBuffer on a shooter group tick (matches imitate.NetBuffer schema)."""
    from net.tactic import tags as TG
    fx = v.fx
    kk, ckind, tie, head = pick_walk(v)
    att = head & (kk >= 0)
    k = torch.where(att, kk, torch.full_like(kk, -1))
    z = torch.zeros_like(head)
    return {
        "head_free": head,
        "attack": att,
        "k": k,
        "trivial": z,
        "dropped": head & tie,
        "dc_label": z,
        "dc_thr": z,
        "dc_band": z,
        "kinds": {n: z for n in TG.KINDS},
        "tags": {"near2": z},
        "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
    }


def make_record(driver, hook=None):
    """tags.Record wrapper for the shooter group (grp 2)."""
    from net.tactic import tags as TGS

    class SRecord(TGS.Record):
        def __init__(self):
            super().__init__(driver, SR(), hook=hook)

        def __call__(self, v):
            out = self.main(v)
            lab = out if self.main is self.lab else self.lab(v)
            T = labels(v, lab)
            if self.hook is not None:
                v.driver_out = out
                self.hook(v, lab, T)
            now = int(round(float(v.now)))
            for r, g in T["attack"].nonzero().tolist():
                self.labels.append({"b": int(v.idx[r]), "sec": now, "slot": int(v.fx.my[r, g]),
                                    "target": int(lab["target"][r, g]), "dropped": bool(T["dropped"][r, g])})
            return out

        @property
        def last(self):
            return getattr(self.main, "last", None)

    return SRecord()


# ------------------------------------------------------------------ Exam telemetry & episode metrics
TICK_COLS = ("b", "sec", "g", "slot", "head", "cause_kind", "t_tgt", "p_tgt", "p_new", "n_open", "ammo", "melee")


class ShootWatch:
    """Thin wrapper over stage0.watch.PinWatch that records shooter group (grp 2) tactic ticks, strict target-matched
    execution, legal focus seed injection, and all-tick empty-ammo melee charge monitoring."""

    def __init__(self, P, gcfg, chain=None, seed_orders=None, **kw):
        from net.stage0 import watch as W
        self._w = W.PinWatch(P, gcfg, chain=chain, **kw)
        self.chain = chain
        self.seed_orders = seed_orders or {}      # {battle_idx: (preferred_sh_slot, preferred_en_slot)}
        self.actual_seeds = {}                    # {battle_idx: (injected_sh_slot, injected_en_slot)}
        self.seeded = False
        self.sticks = []                          # list of [K_rows, len(TICK_COLS)] tensors
        self.shot_sec = []                        # per-second (t, ammo, fire, melee, target, aim_tgt)
        self._seen_vr = None
        self._prev_melee = None
        self.ammo_charge_sim = None               # [B] long: all-tick empty-ammo melee attacks out of melee

    def __getattr__(self, name):
        return getattr(self._w, name)

    def _inject_seed_orders(self, st, vr=None):
        """After tick 0 apply, inject a verified-legal focus ATTACK order on one shooter in grp 2 such that the target
        is legal for BOTH the seeded shooter AND at least one other free shooter in grp 2 (Astra finding 2)."""
        if self.seeded or not self.seed_orders:
            return
        wrap = getattr(self.chain, "wrap", None)
        if wrap is None or not wrap.applied or wrap.tac is None:
            return
        tac = wrap.tac
        B, G = tac.B, tac.G
        if G < 3:
            return
        # Build battle -> row map from tick-0 view_ranged legality (fx.unit_legal & fx.valid)
        leg_by_b = {}
        if vr is not None:
            fx = vr["view"].fx
            bi = vr["bi"]
            ul = fx.unit_legal
            for r in range(fx.R):
                b = int(bi[r])
                # [Gm, K] bool legal for each shooter g and enemy row k
                lg = fx.valid[r][None, :] & (fx.my[r] >= 0)[:, None] & fx.able[r][:, None]
                if ul is not None:
                    lg = lg & ul[r]
                leg_by_b[b] = (fx.my[r], fx.slot[r], lg, fx.g_dist[r])
        for b, (sh_pref, en_pref) in self.seed_orders.items():
            if b >= B:
                continue
            r_row = b * G + 2
            chosen = None
            if b in leg_by_b:
                my_r, sl_r, lg, g_dist = leg_by_b[b]
                my_list = my_r.tolist()
                sl_list = sl_r.tolist()
                # Check if preferred (sh_pref, en_pref) is legal for sh_pref AND >= 1 other free shooter
                if sh_pref in my_list and en_pref in sl_list:
                    gp = my_list.index(sh_pref)
                    kp = sl_list.index(en_pref)
                    if bool(lg[gp, kp]) and int(lg[:, kp].sum().item()) >= 2:
                        chosen = (sh_pref, en_pref)
                if chosen is None:
                    # Fallback: pick the farthest enemy row k legal for >= 2 shooters in grp 2
                    cnt_k = lg.sum(0)
                    cand_k = (cnt_k >= 2).nonzero()[:, 0].tolist()
                    if cand_k:
                        mean_d = g_dist.mean(0)
                        best_k = max(cand_k, key=lambda kk: float(mean_d[kk]))
                        legal_gs = lg[:, best_k].nonzero()[:, 0].tolist()
                        best_g = my_list.index(sh_pref) if (sh_pref in my_list and my_list.index(sh_pref) in legal_gs) else legal_gs[0]
                        chosen = (int(my_r[best_g]), int(sl_r[best_k]))
            elif bool(tac.mine[r_row, sh_pref]):
                chosen = (int(sh_pref), int(en_pref))
            if chosen is not None:
                sh_sl, en_sl = chosen
                if bool(tac.mine[r_row, sh_sl]):
                    tac.skill[r_row, sh_sl] = SC.ATTACK
                    tac.tgt[r_row, sh_sl] = int(en_sl)
                    tac.side[r_row, sh_sl] = OR.AXIS
                    tac.born[r_row, sh_sl] = 0.0
                    self.actual_seeds[b] = (int(sh_sl), int(en_sl))
        if getattr(self.chain, "units", None) is not None:
            self.chain.units.write(tac)
        self.seeded = True

    def __call__(self, sec, st):
        from sim import orders as O
        self._w(sec, st)
        u = st.u
        t = float(st.t.float().max())
        ammo = (u["a"] / u["ammo0"].clamp(min=1)).cpu()
        fire = u["fire"].bool().cpu() if "fire" in u else torch.zeros_like(ammo, dtype=torch.bool)
        melee = u["m"].bool().cpu()
        tgt = u["target"].long().cpu() if "target" in u else torch.full_like(melee, -1, dtype=torch.long)
        aim_tgt = u["aim_tgt"].long().cpu() if "aim_tgt" in u else tgt
        self.shot_sec.append((t, ammo, fire, melee, tgt, aim_tgt))
        # All-tick AMMO_CHARGE check: any own ranged unit with ammo <= 0, alive, standing, out of melee executing ATTACK
        if self.ammo_charge_sim is None:
            self.ammo_charge_sim = torch.zeros(st.B, dtype=torch.long)
            self._prev_melee = u["m"].bool().clone()
            self._prev_empty = (u["a"] <= 0).clone()
        live = ~st.done[:, None]
        own_rng = (u["side"] == 1) & (u["range"] > 0) & (u["men"] > 0) & ~u["gone"] & ~u["r"]
        empty = u["a"] <= 0
        out_m = ~u["m"].bool() & ~self._prev_melee
        exec_att = (u["order_kind"] == O.ATTACK) if "order_kind" in u else torch.zeros_like(own_rng)
        if getattr(self.chain, "units", None) is not None and getattr(self.chain.units, "intended", None) is not None:
            exec_att = exec_att | (self.chain.units.intended.kind == O.ATTACK)
        bad_charge = live & own_rng & empty & self._prev_empty & out_m & exec_att
        self.ammo_charge_sim += bad_charge.long().sum(1).cpu()
        self._prev_melee = u["m"].bool().clone()
        self._prev_empty = empty.clone()
        wrap = getattr(self.chain, "wrap", None)
        vr_now = None
        if wrap is not None and wrap.tac is not None:
            vr = getattr(wrap.tac, "view_ranged", None)
            if vr is not None and vr is not self._seen_vr:
                self._seen_vr = vr
                vr_now = vr
                self._log_tick(vr, st.done)
        self._inject_seed_orders(st, vr=vr_now)

    def _log_tick(self, vr, done=None):
        v = vr["view"]
        fx = v.fx
        kk, ckind, _, head = pick_walk(v)
        t_slot = fx.slot_of_row(kk)
        p_tgt = vr["tgt"]
        p_new = vr["new_attack"]
        bi = vr["bi"]
        w = OR.Walk(fx)
        n_open = torch.stack([w.open(g).sum(1) for g in range(fx.G)], 1)
        ammo_r = _raw_rows(v, "ammo")
        rows = []
        for r in range(fx.R):
            b = int(bi[r])
            if done is not None and bool(done[b]):
                continue
            for g in range(fx.G):
                sl = int(fx.my[r, g])
                if sl < 0:
                    continue
                if not bool(head[r, g]) and not bool(p_new[r, g]):
                    continue
                gr = int(fx.g_row[r, g])
                am = float(ammo_r[r, gr]) if gr >= 0 else 0.0
                rows.append([
                    b, float(v.now), g, sl, int(head[r, g]), int(ckind[r, g]),
                    int(t_slot[r, g]), int(p_tgt[r, g]), int(p_new[r, g]),
                    int(n_open[r, g]), am, int(fx.g_m[r, g]),
                ])
        if rows:
            self.sticks.append(torch.tensor(rows, dtype=torch.float32))


def episode(ticks, shot_sec, spec, actual_seed=None, sim_ammo_charge=0):
    """Score one battle's shooter ticks -> dict of behavioural episode outcomes with strict per-kind attribution:
      - SF:  focus cause ONLY (non-seeded free shooters targeting actual seeded target_slot).
      - SW:  wavering cause ONLY (free shooters targeting SW's wavering target_slot).
      - SFN / SWN: quiet twins ONLY (never enter MAKES_FOCUS / MAKES_WAVER / EXECUTES).
      - EXECUTES: strict target-matched firing/ammo drop against the ordered target_slot within 20 s.
      - AMMO_CHARGE: tactic empty-ammo orders + all-tick sim empty-ammo melee attacks out of melee.
    """
    sh = spec.get("shoot") or {}
    kind = sh.get("kind", "G")
    out = {
        "kind": kind, "held": sh.get("held"),
        "ammo_charge": int(sim_ammo_charge), "n_ticks": 0 if ticks is None else int(ticks.shape[0]),
        "cause": 0, "makes": None, "quiet_false": None, "executes": None,
    }
    if ticks is None or ticks.numel() == 0:
        return out
    tick_ac = int(((ticks[:, 10] <= 1e-6) & (ticks[:, 8] > 0.5)).sum().item())
    out["ammo_charge"] = tick_ac + int(sim_ammo_charge)
    nc_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] < 0.5) & (ticks[:, 9] >= 2)]
    if nc_rows.shape[0] > 0:
        out["quiet_false"] = 1.0 if bool((nc_rows[:, 8] > 0.5).any().item()) else 0.0
    # Quiet twins NEVER enter MAKES / MAKES_FOCUS / MAKES_WAVER / EXECUTES
    if kind in ("SFN", "SWN"):
        return out
    if kind == "SF":
        seed_sh = int(actual_seed[0]) if actual_seed is not None else (int(sh["seed_order"][0]) if sh.get("seed_order") else -1)
        tgt_slot = int(actual_seed[1]) if actual_seed is not None else sh.get("target_slot")
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == 1) & (ticks[:, 3] != seed_sh)]
        if tgt_slot is not None:
            c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        out["cause"] = 1
    elif kind == "SW":
        tgt_slot = sh.get("target_slot")
        # In SW, shooter #0 gets cause_kind==2 (waver) and later shooters in the same tick get 1 via w.give on the
        # same wavering target_slot; anchor to ticks where the wavering cause is active (cause_kind==2 exists on tick)
        w2 = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == 2)]
        if tgt_slot is not None:
            w2 = w2[w2[:, 6] == int(tgt_slot)]
        if w2.shape[0] > 0:
            t_wav0 = float(w2[0, 1].item())
            c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 1] == t_wav0) & (ticks[:, 5] > 0.5)]
            if tgt_slot is not None:
                c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        else:
            c_rows = ticks[:0]
        out["cause"] = 2
    else:
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] > 0.5)]
        out["cause"] = int(c_rows[0, 5].item()) if c_rows.shape[0] > 0 else 0

    if c_rows.shape[0] > 0:
        slots = sorted(set(int(x) for x in c_rows[:, 3].tolist()))
        hits = exec_hits = total = 0
        for sl in slots:
            st_sl = ticks[ticks[:, 3] == sl]
            cs = c_rows[c_rows[:, 3] == sl]
            if cs.shape[0] == 0:
                continue
            t0 = float(cs[0, 1].item())
            t_tgt0 = int(cs[0, 6].item())
            # premature attack strictly before t0 on a no-cause tick
            prem = st_sl[(st_sl[:, 1] < t0 - 0.1) & (st_sl[:, 8] > 0.5) & (st_sl[:, 5] < 0.5)]
            win = st_sl[(st_sl[:, 1] >= t0 - 0.1) & (st_sl[:, 1] <= t0 + STEP_S + 0.1) & (st_sl[:, 8] > 0.5)]
            ok = (prem.shape[0] == 0) and (win.shape[0] > 0) and (int(win[0, 7].item()) == t_tgt0)
            total += 1
            if ok:
                hits += 1
                t_ord = float(win[0, 1].item())
                # Strict EXECUTES: target-matched firing or ammo drop against t_tgt0 within 20 s
                fired = False
                if shot_sec:
                    prev_a = None
                    prev_on = False
                    for rec in shot_sec:
                        ts, am, fi, ml = rec[0], rec[1], rec[2], rec[3]
                        tg = rec[4] if len(rec) > 4 else None
                        aim = rec[5] if len(rec) > 5 else tg
                        if ts < t_ord - 0.5:
                            continue
                        if ts > t_ord + 20.0:
                            break
                        cur_a = float(am[sl])
                        dropped = (prev_a is not None) and (cur_a < prev_a - 1e-4)
                        if tg is not None:
                            t_cur, a_cur = int(tg[sl]), int(aim[sl])
                            cur_on = (t_cur == t_tgt0) or (a_cur == t_tgt0)
                            cur_other = (t_cur >= 0 and t_cur != t_tgt0) and (a_cur != t_tgt0)
                            if (cur_on and (bool(fi[sl]) or dropped)) or (prev_on and dropped and not cur_other):
                                fired = True
                                break
                            prev_on = cur_on
                        else:
                            if bool(fi[sl]) or dropped:
                                fired = True
                                break
                        prev_a = cur_a
                if fired:
                    exec_hits += 1
        if total > 0:
            out["makes"] = hits / total
            out["executes"] = exec_hits / total
    return out


def _stat(xs):
    n = len(xs)
    if n == 0:
        return {"share": None, "err": None, "n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1)) if n > 1 else 0.0
    return {"share": round(m, 4), "err": round(2.0 * sd / math.sqrt(n), 4), "n": n}


def table(eps):
    """Aggregate episode dicts into a compact metric summary with strict per-kind attribution."""
    foc = [e["makes"] for e in eps if e["kind"] == "SF" and e["makes"] is not None]
    wav = [e["makes"] for e in eps if e["kind"] == "SW" and e["makes"] is not None]
    all_m = [e["makes"] for e in eps if e["kind"] in ("SF", "SW") and e["makes"] is not None]
    exe = [e["executes"] for e in eps if e["kind"] in ("SF", "SW") and e["executes"] is not None]
    qui = [e["quiet_false"] for e in eps if e["quiet_false"] is not None and e["kind"] in ("SFN", "SWN")]
    qui_all = [e["quiet_false"] for e in eps if e["quiet_false"] is not None]
    ac = sum(e.get("ammo_charge", 0) for e in eps)
    return {
        "MAKES": _stat(all_m),
        "MAKES_FOCUS": _stat(foc),
        "MAKES_WAVER": _stat(wav),
        "EXECUTES": _stat(exe),
        "QUIET_TWINS": _stat(qui),
        "QUIET_ALL": _stat(qui_all),
        "AMMO_CHARGE": ac,
        "n_battles": len(eps),
    }
