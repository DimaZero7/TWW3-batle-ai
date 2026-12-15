"""Stage 4 Strategic Shooter Flank Escort Group (Group 3, anchored to Group 2 shooters):
100% general passport/state-driven flank defense (zero hardcoded unit names).

Activation (pre-battle player-visible roster only):
  - Own army has >= 2 shooters (missile_infantry)
  - Own melee count >= 6
  - Enemy army has >= 1 fast unit (speed run >= 6.5 m/s, i.e., WH3 displayed speed >= 65)

Assignment:
  - Picks 2 anti-large melee infantry units (bvl >= 6, preferring unshielded polearms/halberds over
    shielded line holders, fallback highest bvl / reserve melee) as [left_escort, right_escort].
  - Excluded from Group 0 infantry & self.members so LM front-line assaults do not drag them away
    while enemy fast threats remain active.
  - Included in own_all for friendly-fire & direct-fire LOS protection!

Deterministic G3 controller (anti-exploit split-sector defense):
  - Tracks all enemy fast units (speed >= 65) present at battle start.
  - A hidden fast unit (alive=1, vis=0) is STILL considered active (never releases guard on forest stealth!).
  - While any known enemy fast unit is NOT confirmed dead or visibly routing (and >= 1 shooter stands):
      * Holds left/right moving corner posts relative to standing Group 2 shooters (angled +-35 deg outward),
        updating smoothly (>= 14 m hysteresis) whenever shooters advance on LR/LM.
      * Split-sector intercept: engages nearest visible standing enemy (prioritizing fast units speed >= 65,
        then melee threats) within <= 85 m of any standing shooter or <= 65 m of the escort itself, EXCEPT if
        the threat is clearly on the opposite wing (sgn * s < -20 m) and the other escort is standing & closer.
      * Anti-bait chase leash: immediately drops chase and returns to shooter corner post if an intercepted
        target flees > 105 m away from the nearest standing shooter (while escort is out of melee).
  - Release: once ALL known enemy fast units are confirmed dead or visibly routing (or no shooters stand),
    G3 releases cleanly to follow Group 0's current Operative verb (attack nearest standing enemy on destroy,
    or guard Group 0's flanks on hold) so escorts never sit AFK in endgame.
"""
import math
import re

import torch

from net.tactic import decide as DC
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.unit import net as Nt
from net.unit import scripts as SC

FAST_RUN_MS = 6.5            # WH3 displayed speed >= 65 (card col 5 >= 0.65)
FAST_CARD_COL = 5            # net/cards/passport.py: speed["run"] / 10.0
BVL_CARD_COL = 12            # net/cards/passport.py: melee["bonus_v_large"] / 50.0
SHIELD_CARD_COL = 17         # net/cards/passport.py: shield["missile_block_chance"] / 100.0
RANGED_CARD_COL = 28         # net/cards/passport.py: float(bool(missile))
LORD_CARD_COL = 36           # net/cards/passport.py: CASTES.index('lord') = 0 -> 36
WARMACHINE_CARD_COL = 47     # net/cards/passport.py: CASTES.index('warmachine') = 11 -> 47
# Monstrous / large flanker passport cols: monstrous_infantry(42), monstrous_cavalry(43),
# monster(44), war_beast(45), chariot(46), size large(51), size very_large(52)
LARGE_MONSTER_COLS = (42, 43, 44, 45, 46, 51, 52)
BVL_MIN = 6.0
MIN_SHOOTERS = 2
MIN_MELEE = 6

INTERCEPT_SHOOTER_M = 115.0  # intercept fast/large threats entering within 115 m of any standing shooter
INTERCEPT_APPROACH_M = 135.0 # early intercept fast/large threats <= 135 m actively closing toward shooters (>= 2 m/s)
INTERCEPT_SELF_M = 70.0      # or within 70 m of escort itself (while still <= CHASE_LEASH_M of shooters)
INF_EMERGENCY_SHOOTER_M = 45.0  # while fast enemies are alive, only intercept regular infantry <= 45 m from a shooter
CHASE_LEASH_M = 140.0        # anti-bait leash: drop chase if target flees > 140 m from nearest standing shooter
WING_SPLIT_M = 20.0          # opposite-wing exclusion margin when opposite escort is standing & closer
CENTER_EMERGENCY_M = 75.0    # fast/large threat <= 75 m of shooters overrides opposite-wing split exclusion
OUTWARD_DEG = 35.0           # outward corner guard angle (+-35 deg from shooter group heading)
POST_HYST_M = 14.0           # corner post update hysteresis to avoid order jitter
INTERCEPT_HYST_M = 16.0      # path-intercept brace frame hysteresis to eliminate 1s jitter
ESCORT_RUN_M = 15.0          # set PACE_FAST whenever escort frame is > 15 m away (run instead of 1.8 m/s walk)
MONSTER_ENGAGED_SHOOTER_M = 80.0  # allow anti-large escorts to engage monsters <= 80 m of shooters even if in melee
CORNER_MARGIN_M = 16.0       # lateral clearance outside standing shooter box edge (20m total) to catch wide flanking wolves earlier
POST_FWD_OFF_M = 12.0        # forward of shooter median row so halberds meet chargers further ahead of G2!
FRAME_HALF_M = 24.0          # 48 m x 48 m escort guard frame
MAP_BOUND_M = 480.0          # safe playable world coordinate bound [-480, 480] even on flat maps (nav=None)


def _clamp_world_xy(px, pz, side=None, b=0, margin=32.0):
    """Clamp world position `(px, pz)` inside playable map bounds (always within [-480.0, 480.0] even if nav is None)."""
    lim = min(MAP_BOUND_M, max(0.0, 512.0 - float(margin)))
    xb0, xb1, zb0, zb1 = -lim, lim, -lim, lim
    nav_src = getattr(side, "nav", None) if side is not None else None
    nav_b = None
    if isinstance(nav_src, (list, tuple)) and b < len(nav_src):
        nav_b = nav_src[b]
    elif nav_src is not None and hasattr(nav_src, "bounds"):
        nav_b = nav_src
    if nav_b is not None and hasattr(nav_b, "bounds"):
        nb0, nb1, nz0, nz1 = nav_b.bounds(margin=margin)
        xb0, xb1 = max(-MAP_BOUND_M, float(nb0)), min(MAP_BOUND_M, float(nb1))
        zb0, zb1 = max(-MAP_BOUND_M, float(nz0)), min(MAP_BOUND_M, float(nz1))
    return max(xb0, min(xb1, float(px))), max(zb0, min(zb1, float(pz)))


def _slot_no(name):
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else 10 ** 6


def is_fast_passport(p):
    """True iff unit passport dict has run speed >= 6.5 m/s (WH3 speed >= 65)."""
    if not p:
        return False
    return float((p.get("speed") or {}).get("run") or 0.0) >= FAST_RUN_MS - 1e-6


def has_fast_enemy_passports(enemy_units, passports):
    """True iff any unit in pre-battle enemy roster has run speed >= 6.5 m/s (WH3 speed >= 65)."""
    for u in enemy_units:
        if is_fast_passport(passports.get(u.get("key") or "")):
            return True
    return False


def pick_escort_passports(melee_units, shooter_units, enemy_units, passports):
    """Deterministically pick [left_escort, right_escort] from own `melee_units` using passport attributes only.
    Returns [] when escort activation criteria are not met."""
    if len(shooter_units) < MIN_SHOOTERS or len(melee_units) < MIN_MELEE:
        return []
    if not has_fast_enemy_passports(enemy_units, passports):
        return []

    def _key(u):
        p = passports.get(u.get("key") or "") or {}
        bvl = float((p.get("melee") or {}).get("bonus_v_large") or 0.0)
        sh = float((p.get("shield") or {}).get("missile_block_chance") or 0.0)
        is_al = bvl >= BVL_MIN
        unshielded_al = is_al and (sh <= 0.0)
        return (
            0 if is_al else 1,
            0 if unshielded_al else 1,
            -bvl,
            _slot_no(u["n"]),
        )

    ranked = sorted(melee_units, key=_key)
    return [ranked[0], ranked[1]]


def fast_enemy_card_mask(card, enemy_mask):
    """[B, N] bool: enemy slots with passport run speed >= 6.5 m/s (card col 5 >= 0.65)."""
    return enemy_mask & (card[..., FAST_CARD_COL] >= (FAST_RUN_MS / 10.0) - 1e-4)


def select_escort_mask(mine, ranged, enemy, card, names=None, plan_escort=None, x=None, z=None, heading=None):
    """Build (escort_mask [B, N], escort_order {b: [left_slot, right_slot]}) matching `pick_escort_passports` 100%.
    If `plan_escort` ([left_name, right_name] from StrategistS3) is given for b=0, uses those exact slots."""
    B, N = mine.shape
    dev = mine.device
    esc = torch.zeros((B, N), dtype=torch.bool, device=dev)
    order = {}
    melee = mine & ~ranged
    fast_en = fast_enemy_card_mask(card, enemy)

    for b in range(B):
        sh_sl = ranged[b].nonzero()[:, 0].tolist()
        ml_sl = melee[b].nonzero()[:, 0].tolist()
        if len(sh_sl) < MIN_SHOOTERS or len(ml_sl) < MIN_MELEE or not bool(fast_en[b].any()):
            continue

        chosen = None
        if b == 0 and plan_escort and names is not None and len(plan_escort) == 2:
            if plan_escort[0] in names and plan_escort[1] in names:
                s0, s1 = names.index(plan_escort[0]), names.index(plan_escort[1])
                if bool(melee[b, s0]) and bool(melee[b, s1]) and s0 != s1:
                    chosen = [s0, s1]

        if chosen is None:
            def _ckey(i):
                bvl = float(card[b, i, BVL_CARD_COL].item()) * 50.0
                sh = float(card[b, i, SHIELD_CARD_COL].item()) * 100.0
                is_al = bvl >= BVL_MIN - 1e-4
                unsh_al = is_al and (sh <= 1e-4)
                nm = names[i] if names is not None else str(i)
                return (0 if is_al else 1, 0 if unsh_al else 1, -round(bvl, 2), _slot_no(nm), i)

            ranked = sorted(ml_sl, key=_ckey)
            chosen = [ranked[0], ranked[1]]

        # Always order [left_slot, right_slot] by deployed lateral position relative to shooter heading
        # so left-deployed escort ALWAYS guards left wing (s_min - 12m) and right-deployed guards right wing (s_max + 12m),
        # even when plan_escort was passed from a mirrored OBLIQUE_RIGHT deployment!
        if x is not None and z is not None and len(chosen) >= 2:
            c0, c1 = chosen[0], chosen[1]
            h_deg = float(heading[b]) if heading is not None else 0.0
            hr = math.radians(h_deg)
            rx, rz = math.cos(hr), -math.sin(hr)
            cx_s = float(x[b, sh_sl].mean().item())
            cz_s = float(z[b, sh_sl].mean().item())
            s0 = (float(x[b, c0].item()) - cx_s) * rx + (float(z[b, c0].item()) - cz_s) * rz
            s1 = (float(x[b, c1].item()) - cx_s) * rx + (float(z[b, c1].item()) - cz_s) * rz
            chosen = [c0, c1] if s0 <= s1 else [c1, c0]

        esc[b, chosen[0]] = True
        esc[b, chosen[1]] = True
        order[b] = chosen

    return esc, order


def _world_to_local(px, pz, cx, cz, h_deg):
    hr = math.radians(h_deg)
    c, s = math.cos(hr), math.sin(hr)
    dx, dz = px - cx, pz - cz
    return dx * c - dz * s, dx * s + dz * c


def _local_to_world(ls, lf, cx, cz, h_deg):
    hr = math.radians(h_deg)
    c, s = math.cos(hr), math.sin(hr)
    return cx + ls * c + lf * s, cz - ls * s + lf * c


def _is_large_melee_card(card_b, j):
    """True iff enemy slot j is a non-ranged, non-warmachine, non-lord monstrous or large unit
    (e.g. Rat Ogres, Brood Horror, Monsters, Cavalry, Chariots, War Beasts — 100% passport-driven)."""
    if float(card_b[j, RANGED_CARD_COL].item()) > 0.5:
        return False
    if float(card_b[j, WARMACHINE_CARD_COL].item()) > 0.5 or float(card_b[j, LORD_CARD_COL].item()) > 0.5:
        return False
    return any(float(card_b[j, col].item()) > 0.5 for col in LARGE_MONSTER_COLS)


def _mirror_g3_zone(side, tac, b, r3, cx3, cz3, h3):
    tac.cx[r3] = cx3
    tac.cz[r3] = cz3
    tac.heading[r3] = h3
    g0 = getattr(side, "groups0", None)
    if g0 is not None and g0.G >= 4:
        g0.cx[b, 3] = cx3
        g0.cz[b, 3] = cz3
        g0.heading[b, 3] = h3


def sync_escort_to_ranged_zone(side, raw, b):
    """Immediately translate G3 escort corner frames rigidly to match Group 2's newly shifted & clamped zone
    (NEVER jumping to G0's projected enemy-backline zone!). If G3 is released and no G2 shooters remain,
    anchors to actual live standing G0 infantry centroid."""
    tac = side.tac
    if tac is None or tac.G < 4 or getattr(side, "escort", None) is None:
        return
    st = (getattr(side, "_escort_state", None) or {}).get(b)
    if st is None:
        return
    r0 = b * tac.G
    r2 = r0 + 2
    r3 = r0 + 3
    S = raw[b]
    alive = S[:, TR.I["alive"]] > 0
    routing = (S[:, TR.I["r"]] > 0) | (S[:, TR.I["s"]] > 0)
    stand = alive & ~routing
    sh_mask = side.ranged[b] if getattr(side, "ranged", None) is not None else torch.zeros_like(alive)
    sh_sl = (sh_mask & stand & tac.fr_on[r2]).nonzero()[:, 0].tolist()
    if st.get("released", False):
        if sh_sl:
            h_anc = float(tac.heading[r2].item())
            cx_anc, cz_anc = float(tac.cx[r2].item()), float(tac.cz[r2].item())
        else:
            inf_ok = tac.mine[r0] & stand
            h_anc = float(tac.heading[r0].item())
            if bool(inf_ok.any()):
                cx_anc = float(S[inf_ok, TR.I["x"]].float().mean().item())
                cz_anc = float(S[inf_ok, TR.I["z"]].float().mean().item())
            else:
                cx_anc, cz_anc = float(tac.cx[r2].item()), float(tac.cz[r2].item())
        cx_anc, cz_anc = _clamp_world_xy(cx_anc, cz_anc, side=side, b=b, margin=32.0)
        _mirror_g3_zone(side, tac, b, r3, cx_anc, cz_anc, h_anc)
        for wi, ei in enumerate(st["wings"]):
            sgn = -1.0 if wi == 0 else 1.0
            wx_r, wz_r = _local_to_world(sgn * 80.0, -10.0, cx_anc, cz_anc, h_anc)
            wx_r, wz_r = _clamp_world_xy(wx_r, wz_r, side=side, b=b, margin=32.0)
            ls_r, lf_r = _world_to_local(wx_r, wz_r, cx_anc, cz_anc, h_anc)
            tac.fr["s"][r3, ei] = ls_r
            tac.fr["f"][r3, ei] = lf_r
            tac.fr["hw"][r3, ei] = FRAME_HALF_M
            tac.fr["hd"][r3, ei] = FRAME_HALF_M
            tac.fr_on[r3, ei] = bool(alive[ei].item())
            d_fr = math.hypot(wx_r - float(S[ei, TR.I["x"]].item()), wz_r - float(S[ei, TR.I["z"]].item()))
            tac.pace[r3, ei] = Nt.PACE_FAST if (bool(stand[ei].item()) and d_fr > ESCORT_RUN_M) else Nt.PACE_ANY
        return
    if not sh_sl:
        return
    h2 = float(tac.heading[r2].item())
    cx2, cz2 = _clamp_world_xy(float(tac.cx[r2].item()), float(tac.cz[r2].item()), side=side, b=b, margin=32.0)
    s_vals = [float(tac.fr["s"][r2, si].item()) for si in sh_sl]
    f_vals = [float(tac.fr["f"][r2, si].item()) for si in sh_sl]
    s_min, s_max = min(s_vals), max(s_vals)
    f_med = sorted(f_vals)[len(f_vals) // 2]
    s_left = max(-190.0, s_min - CORNER_MARGIN_M - 4.0)
    s_right = min(190.0, s_max + CORNER_MARGIN_M + 4.0)

    _mirror_g3_zone(side, tac, b, r3, cx2, cz2, h2)
    if getattr(side, "escort_face", None) is None or side.escort_face.shape != (tac.B, tac.N):
        side.escort_face = torch.full((tac.B, tac.N), -1.0, dtype=torch.float32, device=tac.dev)
    # Never let G3 corner posts protrude ahead of G2's clamped front row (keeps G3 >= 18m behind live G0!)
    f_post = min(f_med + POST_FWD_OFF_M, max(f_vals))
    for wi, ei in enumerate(st["wings"]):
        sgn = -1.0 if wi == 0 else 1.0
        ps = s_left if wi == 0 else s_right
        wx, wz = _local_to_world(ps, f_post, cx2, cz2, h2)
        wx, wz = _clamp_world_xy(wx, wz, side=side, b=b, margin=32.0)
        ps_c, fp_c = _world_to_local(wx, wz, cx2, cz2, h2)
        st["post_xy"][ei] = (wx, wz)
        side.escort_face[b, ei] = (h2 + sgn * OUTWARD_DEG) % 360.0
        tac.fr["s"][r3, ei] = ps_c
        tac.fr["f"][r3, ei] = fp_c
        tac.fr["hw"][r3, ei] = FRAME_HALF_M
        tac.fr["hd"][r3, ei] = FRAME_HALF_M
        tac.fr_on[r3, ei] = bool(alive[ei].item())
        d_fr = math.hypot(wx - float(S[ei, TR.I["x"]].item()), wz - float(S[ei, TR.I["z"]].item()))
        tac.pace[r3, ei] = Nt.PACE_FAST if (bool(stand[ei].item()) and d_fr > ESCORT_RUN_M) else Nt.PACE_ANY


def tick_escort(side, raw, card, now=0.0):
    """Deterministic Group 3 escort controller (run after Group 2 ranged pass, and on fast-threat 1s checks).
    Updates Group 3 frames (moving shooter corner posts) and orders (split-sector intercept + anti-bait leash +
    clean release when all known fast enemies are dead/visibly routing or no shooters stand)."""
    tac = side.tac
    if tac is None or tac.G < 4 or getattr(side, "escort", None) is None:
        return
    B, G, N = tac.B, tac.G, tac.N
    I = TR.I
    dev = tac.dev
    if not hasattr(side, "_escort_state") or side._escort_state is None:
        side._escort_state = {}
    if not hasattr(side, "escort_face") or side.escort_face is None or side.escort_face.shape != (B, N):
        side.escort_face = torch.full((B, N), -1.0, dtype=torch.float32, device=dev)

    verb_destroy = DC.VERBS.index("destroy")
    now = float(now)
    # Hoist read-only tensors to CPU once per tick to avoid >100k per-element CUDA .item() syncs at large B
    raw_c = raw.detach().cpu()
    card_c = card.detach().cpu()
    esc_c = side.escort.detach().cpu()
    rng_c = side.ranged.detach().cpu() if getattr(side, "ranged", None) is not None else None

    for b in range(B):
        e_mask = esc_c[b]
        if not bool(e_mask.any()):
            continue
        r0 = b * G
        r2 = r0 + 2
        r3 = r0 + 3
        S = raw_c[b]
        alive = S[:, I["alive"]] > 0
        routing = (S[:, I["r"]] > 0) | (S[:, I["s"]] > 0)
        shattered = S[:, I["s"]] > 0
        stand = alive & ~routing
        melee = S[:, I["m"]] > 0
        vis = S[:, I["vis"]] > 0
        x = S[:, I["x"]].float()
        z = S[:, I["z"]].float()
        unit_side = S[:, I["side"]].round().long()

        e_slots = e_mask.nonzero()[:, 0].tolist()
        own_side = int(unit_side[e_slots[0]].item())
        en_all = (unit_side != own_side) & (unit_side > 0)

        # Initialize per-battle fast-enemy roster & left/right wing assignment once at battle start
        st = side._escort_state.get(b)
        if st is None:
            fast_slots = (en_all & alive & (card_c[b, :, FAST_CARD_COL] >= (FAST_RUN_MS / 10.0) - 1e-4)).nonzero()[:, 0].tolist()
            pref = (getattr(side, "escort_order", None) or {}).get(b)
            if pref and len(pref) == 2 and pref[0] in e_slots and pref[1] in e_slots:
                wings = [int(pref[0]), int(pref[1])]
            elif len(e_slots) >= 2:
                h2_0 = float(tac.heading[r2].item())
                cx2_0, cz2_0 = float(tac.cx[r2].item()), float(tac.cz[r2].item())
                s_vals = [(_world_to_local(float(x[i].item()), float(z[i].item()), cx2_0, cz2_0, h2_0)[0], i) for i in e_slots]
                s_vals.sort(key=lambda t: t[0])
                wings = [s_vals[0][1], s_vals[-1][1]]
            else:
                wings = list(e_slots)
            st = {"fast_slots": fast_slots, "wings": wings, "released": False, "post_xy": {}, "intercept_xy": {}}
            side._escort_state[b] = st

        # Check fast-enemy active status (HONEST fog-of-war + anti-rally: hidden alive OR temporarily routing fast
        # enemies are STILL active — release ONLY once every known fast enemy is dead or visibly SHATTERED!)
        active_fast = [
            j for j in st["fast_slots"]
            if bool(alive[j].item()) and not (bool(vis[j].item()) and bool(shattered[j].item()))
        ]
        sh_mask = rng_c[b] if rng_c is not None else torch.zeros_like(alive)
        sh_ok = sh_mask & stand
        has_shooters = bool(sh_ok.any())

        # Clear stale escort_face for this battle before recomputing
        side.escort_face[b].fill_(-1.0)

        # Visible standing enemies
        foe_vis = en_all & stand & vis
        foe_slots = foe_vis.nonzero()[:, 0].tolist()

        # Also check if any visible large/monstrous melee flanker (e.g. Rat Ogres, Monsters) is within <= 85m
        # of our standing shooters so G3 never releases while monsters are attacking our shooters!
        sh_idx = sh_ok.nonzero()[:, 0].tolist() if has_shooters else []
        flanking_monster_near = False
        if has_shooters and foe_slots:
            for j in foe_slots:
                if _is_large_melee_card(card_c[b], j):
                    jx, jz = float(x[j].item()), float(z[j].item())
                    d_sh_j = min(math.hypot(jx - float(x[si].item()), jz - float(z[si].item())) for si in sh_idx)
                    if d_sh_j <= INTERCEPT_SHOOTER_M:
                        flanking_monster_near = True
                        break

        if (active_fast or flanking_monster_near) and has_shooters:
            st["released"] = False
            # Live shooter box center (median — outlier-proof if 1 shooter routes/lags) & heading.
            # When shooters are actively marching (>25m from their G2 target zone after LR/LM), anchor G3 corner
            # posts to the G2 TARGET frames so escorts march in lockstep with shooters instead of lagging behind!
            h2 = float(tac.heading[r2].item())
            sh_cx = float(x[sh_ok].median().item())
            sh_cz = float(z[sh_ok].median().item())
            cx2, cz2 = float(tac.cx[r2].item()), float(tac.cz[r2].item())
            tgt_pts = [
                _local_to_world(float(tac.fr["s"][r2, si].item()), float(tac.fr["f"][r2, si].item()), cx2, cz2, h2)
                for si in sh_idx if bool(tac.fr_on[r2, si].item())
            ]
            use_target_zone = False
            if tgt_pts:
                tgt_cx = sorted(p[0] for p in tgt_pts)[len(tgt_pts) // 2]
                tgt_cz = sorted(p[1] for p in tgt_pts)[len(tgt_pts) // 2]
                if math.hypot(tgt_cx - sh_cx, tgt_cz - sh_cz) > 25.0:
                    use_target_zone = True
            if use_target_zone:
                anchor_cx, anchor_cz = cx2, cz2
                sh_loc = [
                    (float(tac.fr["s"][r2, si].item()), float(tac.fr["f"][r2, si].item()))
                    for si in sh_idx if bool(tac.fr_on[r2, si].item())
                ]
            else:
                anchor_cx, anchor_cz = sh_cx, sh_cz
                sh_loc = [_world_to_local(float(x[si].item()), float(z[si].item()), sh_cx, sh_cz, h2) for si in sh_idx]
            s_min = max(-160.0, min(p[0] for p in sh_loc))
            s_max = min(160.0, max(p[0] for p in sh_loc))
            sh_f_min = min(p[1] for p in sh_loc)
            f_med = sorted(p[1] for p in sh_loc)[len(sh_loc) // 2]

            s_left = max(-190.0, s_min - CORNER_MARGIN_M - 4.0)
            s_right = min(190.0, s_max + CORNER_MARGIN_M + 4.0)
            f_post = min(f_med + POST_FWD_OFF_M, max(p[1] for p in sh_loc))

            anchor_cx, anchor_cz = _clamp_world_xy(anchor_cx, anchor_cz, side=side, b=b, margin=32.0)
            _mirror_g3_zone(side, tac, b, r3, anchor_cx, anchor_cz, h2)
            tac.active[r3] = bool((e_mask & alive).any())

            wings = st["wings"]
            # Map each escort to (sgn, desired_world_x, desired_world_z, outward_heading)
            wing_info = {}
            for wi, ei in enumerate(wings):
                sgn = -1.0 if wi == 0 else 1.0
                ps = s_left if wi == 0 else s_right
                wx, wz = _local_to_world(ps, f_post, anchor_cx, anchor_cz, h2)
                wx, wz = _clamp_world_xy(wx, wz, side=side, b=b, margin=32.0)
                out_b = (h2 + sgn * OUTWARD_DEG) % 360.0
                wing_info[ei] = (sgn, wx, wz, out_b)
                side.escort_face[b, ei] = out_b

                # Update corner post frame with hysteresis so escorts don't jitter
                prev_xy = st["post_xy"].get(ei)
                if prev_xy is None or (not bool(tac.fr_on[r3, ei])) or math.hypot(wx - prev_xy[0], wz - prev_xy[1]) >= POST_HYST_M:
                    st["post_xy"][ei] = (wx, wz)
                px_u, pz_u = _clamp_world_xy(st["post_xy"][ei][0], st["post_xy"][ei][1], side=side, b=b, margin=32.0)
                st["post_xy"][ei] = (px_u, pz_u)
                ls_u, lf_u = _world_to_local(px_u, pz_u, anchor_cx, anchor_cz, h2)
                tac.fr["s"][r3, ei] = ls_u
                tac.fr["f"][r3, ei] = lf_u
                tac.fr["hw"][r3, ei] = FRAME_HALF_M
                tac.fr["hd"][r3, ei] = FRAME_HALF_M
                tac.fr_on[r3, ei] = bool(alive[ei].item())

            # Precompute enemy distances & closing velocity toward nearest standing shooter & lateral wing offset
            vx = S[:, I["vx"]].float()
            vz = S[:, I["vz"]].float()
            d_sh_map = {}
            best_sh_map = {}
            close_sh_map = {}
            s_en_map = {}
            fast_en_set = set()
            monster_en_set = set()
            ranged_en_set = set()
            for j in foe_slots:
                jx, jz = float(x[j].item()), float(z[j].item())
                jvx, jvz = float(vx[j].item()), float(vz[j].item())
                best_si = min(sh_idx, key=lambda si: math.hypot(jx - float(x[si].item()), jz - float(z[si].item())))
                dx_s, dz_s = float(x[best_si].item()) - jx, float(z[best_si].item()) - jz
                d_min_j = math.hypot(dx_s, dz_s)
                d_sh_map[j] = d_min_j
                best_sh_map[j] = best_si
                close_sh_map[j] = ((jvx * dx_s + jvz * dz_s) / max(d_min_j, 1e-3))
                s_en_map[j] = _world_to_local(jx, jz, sh_cx, sh_cz, h2)[0]
                if float(card_c[b, j, FAST_CARD_COL].item()) >= (FAST_RUN_MS / 10.0) - 1e-4:
                    fast_en_set.add(j)
                elif _is_large_melee_card(card_c[b], j):
                    monster_en_set.add(j)
                if float(card_c[b, j, RANGED_CARD_COL].item()) > 0.5:
                    ranged_en_set.add(j)

            # Count visible fast threats within 140m of shooters (for 1-escort-per-threat deduplication!)
            vis_fast_near = [j for j in fast_en_set if d_sh_map[j] <= CHASE_LEASH_M]
            claimed_targets = set()

            intercept_xy = st.setdefault("intercept_xy", {})

            # Split-sector intercept + anti-bait chase leash + path-intercept bracing per escort
            for wi, ei in enumerate(wings):
                if not bool(stand[ei].item()):
                    tac.skill[r3, ei] = SC.HOLD
                    tac.tgt[r3, ei] = -1
                    tac.pace[r3, ei] = Nt.PACE_ANY
                    intercept_xy.pop(ei, None)
                    continue
                sgn = wing_info[ei][0]
                other_ei = wings[1 - wi] if len(wings) == 2 else None
                # Opposite escort covers its wing only if standing AND NOT already pinned in melee
                other_ok = other_ei is not None and bool(stand[other_ei].item()) and not bool(melee[other_ei].item())
                ex, ez = float(x[ei].item()), float(z[ei].item())
                ox, oz = (float(x[other_ei].item()), float(z[other_ei].item())) if other_ok else (0.0, 0.0)

                # Hygiene: never override active melee fight
                if bool(melee[ei].item()):
                    tac.pace[r3, ei] = Nt.PACE_ANY
                    intercept_xy.pop(ei, None)
                    continue

                # Anti-bait chase leash check on current target
                cur_t = int(tac.tgt[r3, ei].item())
                if cur_t >= 0:
                    if (cur_t not in d_sh_map) or (d_sh_map[cur_t] > CHASE_LEASH_M):
                        tac.skill[r3, ei] = SC.HOLD
                        tac.tgt[r3, ei] = -1
                        cur_t = -1

                # Build priority threat candidates:
                #   prio 0: FREE fast unit (F, ~melee) — top priority!
                #   prio 1: FREE large/monstrous unit (X, ~melee), OR engaged large/monstrous within <= 80m of
                #           standing shooters, OR engaged fast unit touching shooters (<= 50m)
                #   prio 2: other melee threats directly next to shooters (<= INF_EMERGENCY_SHOOTER_M 45m)
                # Regular frontline infantry (> 45m from shooters) are IGNORED while fast enemies live so halberds
                # don't walk into the main brawl and leave shooters naked!
                cands = []
                for j in foe_slots:
                    d_sh = d_sh_map[j]
                    if d_sh > CHASE_LEASH_M:
                        continue
                    j_in_melee = bool(melee[j].item())
                    is_fast_j = j in fast_en_set
                    is_mon_j = j in monster_en_set
                    if is_fast_j and (not j_in_melee):
                        prio = 0
                    elif (is_mon_j and ((not j_in_melee) or d_sh <= MONSTER_ENGAGED_SHOOTER_M)) or (is_fast_j and d_sh <= 50.0):
                        prio = 1
                    elif j not in ranged_en_set:
                        prio = 2
                    else:
                        prio = 3
                    d_self = math.hypot(float(x[j].item()) - ex, float(z[j].item()) - ez)
                    early_fast = is_fast_j and (not j_in_melee) and (d_sh <= INTERCEPT_APPROACH_M) and (close_sh_map[j] >= 2.0)
                    if active_fast and prio >= 2:
                        if d_sh > INF_EMERGENCY_SHOOTER_M:
                            continue
                    elif not (d_sh <= INTERCEPT_SHOOTER_M or early_fast or (d_self <= INTERCEPT_SELF_M and prio <= 1)):
                        continue
                    # Free escort double-team on active shooter breach (<= 35m) when own wing is clear:
                    own_wing_busy = any(
                        k != j and d_sh_map[k] <= 90.0 and (sgn * s_en_map[k] >= -WING_SPLIT_M)
                        for k in fast_en_set
                    )
                    breach_assist = (is_fast_j or is_mon_j) and (d_sh <= 35.0) and (not own_wing_busy)
                    # 1 escort per threat: skip already-claimed target if another threat exists (or if threat > 60m),
                    # UNLESS this threat is breaching right on top of shooters (<= 35m) and our own wing is clear!
                    if (not breach_assist) and j in claimed_targets and (len(vis_fast_near) >= 2 or d_sh > 60.0):
                        continue
                    # Split-sector anti-exploit: do not cross to opposite wing when opposite escort is free & closer
                    # UNLESS our own wing is clear AND either a fast threat penetrated within CENTER_EMERGENCY_M (75m)
                    # (unclaimed) or a fast/monster threat is breaching right on top of shooters (<= 35m)!
                    if (
                        (not breach_assist)
                        and other_ok
                        and (sgn * s_en_map[j] < -WING_SPLIT_M)
                        and not (is_fast_j and d_sh <= CENTER_EMERGENCY_M and j not in claimed_targets and not own_wing_busy)
                    ):
                        d_other = math.hypot(float(x[j].item()) - ox, float(z[j].item()) - oz)
                        if d_other + 5.0 < d_self:
                            continue
                    cands.append((prio, d_sh, d_self, j))

                if cands:
                    cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
                    best_j = cands[0][3]
                    # Keep current valid fast/monster target unless a much closer priority threat (< d_sh - 15m) appears
                    if cur_t >= 0 and cur_t in d_sh_map and any(c[3] == cur_t for c in cands):
                        cur_c = next(c for c in cands if c[3] == cur_t)
                        if cur_c[0] <= cands[0][0] and d_sh_map[cur_t] <= cands[0][1] + 15.0:
                            best_j = cur_t
                    claimed_targets.add(best_j)
                    d_self_best = math.hypot(float(x[best_j].item()) - ex, float(z[best_j].item()) - ez)
                    d_sh_best = d_sh_map[best_j]
                    # Early-intercept direct SC.ATTACK commitment: commit immediately when threat is within <= 75m of
                    # escort OR <= 85m of shooters OR a fast threat is <= 115m from shooters actively closing (>= 2 m/s),
                    # giving halberds ~11s / 35m of full-speed run to meet charging wolves well outside G2.
                    # Otherwise (distant / non-closing fast threat), run onto a hysteresis-stabilized path-intercept
                    # brace frame ~25m in front of the threatened shooter (never retreating behind min(sh_f) - 12m).
                    commit_attack = (
                        d_self_best <= 75.0
                        or d_sh_best <= 85.0
                        or ((best_j in fast_en_set) and d_sh_best <= 115.0 and close_sh_map[best_j] >= 2.0)
                    )
                    if (best_j in fast_en_set) and not commit_attack:
                        si_t = best_sh_map[best_j]
                        sh_x, sh_z = float(x[si_t].item()), float(z[si_t].item())
                        tx_j, tz_j = float(x[best_j].item()), float(z[best_j].item())
                        vdx, vdz = tx_j - sh_x, tz_j - sh_z
                        vn = max(math.hypot(vdx, vdz), 1e-3)
                        step_d = min(25.0, 0.5 * vn)
                        ix_w, iz_w = _clamp_world_xy(
                            sh_x + step_d * (vdx / vn), sh_z + step_d * (vdz / vn),
                            side=side, b=b, margin=32.0,
                        )
                        ls_i, lf_i = _world_to_local(ix_w, iz_w, anchor_cx, anchor_cz, h2)
                        if lf_i < sh_f_min - 12.0:
                            lf_i = sh_f_min - 12.0
                            ix_w, iz_w = _clamp_world_xy(
                                *_local_to_world(ls_i, lf_i, anchor_cx, anchor_cz, h2),
                                side=side, b=b, margin=32.0,
                            )
                        prev_ixy = intercept_xy.get(ei)
                        if prev_ixy is None or math.hypot(ix_w - prev_ixy[0], iz_w - prev_ixy[1]) >= INTERCEPT_HYST_M:
                            intercept_xy[ei] = (ix_w, iz_w)
                        ix_u, iz_u = _clamp_world_xy(intercept_xy[ei][0], intercept_xy[ei][1], side=side, b=b, margin=32.0)
                        ls_u, lf_u = _world_to_local(ix_u, iz_u, anchor_cx, anchor_cz, h2)
                        if lf_u < sh_f_min - 12.0:
                            lf_u = sh_f_min - 12.0
                            ix_u, iz_u = _clamp_world_xy(
                                *_local_to_world(ls_u, lf_u, anchor_cx, anchor_cz, h2),
                                side=side, b=b, margin=32.0,
                            )
                            ls_u, lf_u = _world_to_local(ix_u, iz_u, anchor_cx, anchor_cz, h2)
                        intercept_xy[ei] = (ix_u, iz_u)
                        tac.fr["s"][r3, ei] = ls_u
                        tac.fr["f"][r3, ei] = lf_u
                        tac.fr_on[r3, ei] = True
                        side.escort_face[b, ei] = math.degrees(math.atan2(vdx, vdz)) % 360.0
                        tac.skill[r3, ei] = SC.HOLD
                        tac.tgt[r3, ei] = -1
                    else:
                        intercept_xy.pop(ei, None)
                        if int(tac.skill[r3, ei].item()) != SC.ATTACK or int(tac.tgt[r3, ei].item()) != best_j:
                            tac.skill[r3, ei] = SC.ATTACK
                            tac.tgt[r3, ei] = best_j
                            tac.side[r3, ei] = OR.AXIS
                            tac.approach[r3, ei] = 0
                            tac.born[r3, ei] = now
                else:
                    intercept_xy.pop(ei, None)
                    tac.skill[r3, ei] = SC.HOLD
                    tac.tgt[r3, ei] = -1

                # Always RUN (PACE_FAST) when escort frame is > 15m away; reset to PACE_ANY once within <= 15m
                fx_e, fz_e = _local_to_world(
                    float(tac.fr["s"][r3, ei].item()), float(tac.fr["f"][r3, ei].item()), anchor_cx, anchor_cz, h2
                )
                d_fr = math.hypot(fx_e - ex, fz_e - ez)
                tac.pace[r3, ei] = Nt.PACE_FAST if d_fr > ESCORT_RUN_M else Nt.PACE_ANY
        else:
            # MODE B — RELEASED: all known fast enemies dead/routing (or no shooters remain).
            # ALWAYS keep G3's zone anchored at G2's actual clamped zone (or actual live G0 centroid if no shooters
            # remain) — NEVER jump G3's zone to G0's projected enemy-backline target!
            st["released"] = True
            st.setdefault("intercept_xy", {}).clear()
            tac.order[r3] = tac.order[r0]
            if has_shooters:
                h_anc = float(tac.heading[r2].item())
                cx_anc, cz_anc = float(tac.cx[r2].item()), float(tac.cz[r2].item())
            else:
                inf_ok = tac.mine[r0].detach().cpu() & stand
                h_anc = float(tac.heading[r0].item())
                if bool(inf_ok.any()):
                    cx_anc = float(x[inf_ok].mean().item())
                    cz_anc = float(z[inf_ok].mean().item())
                else:
                    cx_anc, cz_anc = float(tac.cx[r2].item()), float(tac.cz[r2].item())
            cx_anc, cz_anc = _clamp_world_xy(cx_anc, cz_anc, side=side, b=b, margin=32.0)
            _mirror_g3_zone(side, tac, b, r3, cx_anc, cz_anc, h_anc)
            tac.active[r3] = bool((e_mask & alive).any())
            is_destroy = bool(tac.order[r0, verb_destroy].item() > 0.5)

            for wi, ei in enumerate(st["wings"]):
                sgn = -1.0 if wi == 0 else 1.0
                # Flank frame on Group 0 / G2 clamped inside [-480, 480] / map bounds
                wx_r, wz_r = _local_to_world(sgn * 80.0, -10.0, cx_anc, cz_anc, h_anc)
                wx_r, wz_r = _clamp_world_xy(wx_r, wz_r, side=side, b=b, margin=32.0)
                ls_r, lf_r = _world_to_local(wx_r, wz_r, cx_anc, cz_anc, h_anc)
                tac.fr["s"][r3, ei] = ls_r
                tac.fr["f"][r3, ei] = lf_r
                tac.fr["hw"][r3, ei] = FRAME_HALF_M
                tac.fr["hd"][r3, ei] = FRAME_HALF_M
                tac.fr_on[r3, ei] = bool(alive[ei].item())
                d_fr = math.hypot(wx_r - float(x[ei].item()), wz_r - float(z[ei].item()))
                tac.pace[r3, ei] = Nt.PACE_FAST if (bool(stand[ei].item()) and not bool(melee[ei].item()) and d_fr > ESCORT_RUN_M) else Nt.PACE_ANY

                if not bool(stand[ei].item()) or bool(melee[ei].item()):
                    continue
                if is_destroy and foe_slots:
                    ex, ez = float(x[ei].item()), float(z[ei].item())
                    # Prefer non-lord enemies unless only lord remains
                    non_lord = [j for j in foe_slots if float(card[b, j, 36].item()) < 0.5] or foe_slots
                    best_j = min(non_lord, key=lambda j: math.hypot(float(x[j].item()) - ex, float(z[j].item()) - ez))
                    if int(tac.skill[r3, ei].item()) != SC.ATTACK or int(tac.tgt[r3, ei].item()) != best_j:
                        tac.skill[r3, ei] = SC.ATTACK
                        tac.tgt[r3, ei] = best_j
                        tac.side[r3, ei] = OR.AXIS
                        tac.approach[r3, ei] = 0
                        tac.born[r3, ei] = now
                else:
                    # On hold: keep existing valid attack target if any, else hold Group 0 flank
                    cur_t = int(tac.tgt[r3, ei].item())
                    if cur_t < 0 or cur_t not in foe_slots:
                        tac.skill[r3, ei] = SC.HOLD
                        tac.tgt[r3, ei] = -1


def apply_escort_facing(side, units):
    """Apply outward corner guard facing (+-35 deg) to Group 3 escort units' areas right after units.write(tac)."""
    ef = getattr(side, "escort_face", None)
    if ef is None or units is None:
        return
    m = ef >= 0.0
    if bool(m.any()):
        units.area["b"] = torch.where(m, ef.to(units.area["b"].dtype), units.area["b"])
