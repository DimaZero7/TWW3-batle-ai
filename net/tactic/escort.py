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
from net.unit import scripts as SC

FAST_RUN_MS = 6.5            # WH3 displayed speed >= 65 (card col 5 >= 0.65)
FAST_CARD_COL = 5            # net/cards/passport.py: speed["run"] / 10.0
BVL_CARD_COL = 12            # net/cards/passport.py: melee["bonus_v_large"] / 50.0
SHIELD_CARD_COL = 17         # net/cards/passport.py: shield["missile_block_chance"] / 100.0
BVL_MIN = 6.0
MIN_SHOOTERS = 2
MIN_MELEE = 6

INTERCEPT_SHOOTER_M = 85.0   # intercept enemies entering within 85 m of any standing shooter
INTERCEPT_SELF_M = 65.0      # or within 65 m of escort itself (while still <= CHASE_LEASH_M of shooters)
CHASE_LEASH_M = 105.0        # anti-bait leash: drop chase if target flees > 105 m from nearest standing shooter
WING_SPLIT_M = 20.0          # opposite-wing exclusion margin when opposite escort is standing & closer
OUTWARD_DEG = 35.0           # outward corner guard angle (+-35 deg from shooter group heading)
POST_HYST_M = 14.0           # corner post update hysteresis to avoid order jitter
CORNER_MARGIN_M = 22.0       # lateral clearance outside standing shooter box edge
FRAME_HALF_M = 24.0          # 48 m x 48 m escort guard frame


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
            c0, c1 = ranked[0], ranked[1]
            # Order left vs right by lateral position relative to shooter heading if coordinates are given
            if x is not None and z is not None:
                h_deg = float(heading[b]) if heading is not None else 0.0
                hr = math.radians(h_deg)
                rx, rz = math.cos(hr), -math.sin(hr)
                cx_s = float(x[b, sh_sl].mean().item())
                cz_s = float(z[b, sh_sl].mean().item())
                s0 = (float(x[b, c0].item()) - cx_s) * rx + (float(z[b, c0].item()) - cz_s) * rz
                s1 = (float(x[b, c1].item()) - cx_s) * rx + (float(z[b, c1].item()) - cz_s) * rz
                chosen = [c0, c1] if s0 <= s1 else [c1, c0]
            else:
                chosen = [c0, c1]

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

    for b in range(B):
        e_mask = side.escort[b]
        if not bool(e_mask.any()):
            continue
        r0 = b * G
        r2 = r0 + 2
        r3 = r0 + 3
        S = raw[b]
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
            fast_slots = (en_all & alive & (card[b, :, FAST_CARD_COL] >= (FAST_RUN_MS / 10.0) - 1e-4)).nonzero()[:, 0].tolist()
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
            st = {"fast_slots": fast_slots, "wings": wings, "released": False, "post_xy": {}}
            side._escort_state[b] = st

        # Check fast-enemy active status (HONEST fog-of-war + anti-rally: hidden alive OR temporarily routing fast
        # enemies are STILL active — release ONLY once every known fast enemy is dead or visibly SHATTERED!)
        active_fast = [
            j for j in st["fast_slots"]
            if bool(alive[j].item()) and not (bool(vis[j].item()) and bool(shattered[j].item()))
        ]
        sh_mask = side.ranged[b] if getattr(side, "ranged", None) is not None else torch.zeros_like(alive)
        sh_ok = sh_mask & stand
        has_shooters = bool(sh_ok.any())

        # Clear stale escort_face for this battle before recomputing
        side.escort_face[b].fill_(-1.0)

        # Visible standing enemies
        foe_vis = en_all & stand & vis
        foe_slots = foe_vis.nonzero()[:, 0].tolist()

        if active_fast and has_shooters:
            st["released"] = False
            # Live shooter box center & heading
            h2 = float(tac.heading[r2].item())
            sh_idx = sh_ok.nonzero()[:, 0].tolist()
            sh_cx = float(x[sh_ok].mean().item())
            sh_cz = float(z[sh_ok].mean().item())
            sh_loc = [_world_to_local(float(x[si].item()), float(z[si].item()), sh_cx, sh_cz, h2) for si in sh_idx]
            s_min = min(p[0] for p in sh_loc)
            s_max = max(p[0] for p in sh_loc)
            f_med = sorted(p[1] for p in sh_loc)[len(sh_loc) // 2]

            s_left = max(-190.0, s_min - CORNER_MARGIN_M - 15.0)
            s_right = min(190.0, s_max + CORNER_MARGIN_M + 15.0)

            tac.cx[r3] = sh_cx
            tac.cz[r3] = sh_cz
            tac.heading[r3] = h2
            tac.active[r3] = bool((e_mask & alive).any())

            wings = st["wings"]
            # Map each escort to (sgn, desired_world_x, desired_world_z, outward_heading)
            wing_info = {}
            for wi, ei in enumerate(wings):
                sgn = -1.0 if wi == 0 else 1.0
                ps = s_left if wi == 0 else s_right
                wx, wz = _local_to_world(ps, f_med, sh_cx, sh_cz, h2)
                out_b = (h2 + sgn * OUTWARD_DEG) % 360.0
                wing_info[ei] = (sgn, wx, wz, out_b)
                side.escort_face[b, ei] = out_b

                # Update corner post frame with hysteresis so escorts don't jitter
                prev_xy = st["post_xy"].get(ei)
                if prev_xy is None or (not bool(tac.fr_on[r3, ei])) or math.hypot(wx - prev_xy[0], wz - prev_xy[1]) >= POST_HYST_M:
                    st["post_xy"][ei] = (wx, wz)
                px_u, pz_u = st["post_xy"][ei]
                ls_u, lf_u = _world_to_local(px_u, pz_u, sh_cx, sh_cz, h2)
                tac.fr["s"][r3, ei] = ls_u
                tac.fr["f"][r3, ei] = lf_u
                tac.fr["hw"][r3, ei] = FRAME_HALF_M
                tac.fr["hd"][r3, ei] = FRAME_HALF_M
                tac.fr_on[r3, ei] = bool(alive[ei].item())

            # Precompute enemy distances to nearest standing shooter & lateral wing offset
            d_sh_map = {}
            s_en_map = {}
            fast_en_set = set()
            ranged_en_set = set()
            for j in foe_slots:
                jx, jz = float(x[j].item()), float(z[j].item())
                d_sh_map[j] = min(math.hypot(jx - float(x[si].item()), jz - float(z[si].item())) for si in sh_idx)
                s_en_map[j] = _world_to_local(jx, jz, sh_cx, sh_cz, h2)[0]
                if float(card[b, j, FAST_CARD_COL].item()) >= (FAST_RUN_MS / 10.0) - 1e-4:
                    fast_en_set.add(j)
                if float(card[b, j, 28].item()) > 0.5:
                    ranged_en_set.add(j)

            # Split-sector intercept + anti-bait chase leash per escort
            for wi, ei in enumerate(wings):
                if not bool(stand[ei].item()):
                    tac.skill[r3, ei] = SC.HOLD
                    tac.tgt[r3, ei] = -1
                    continue
                sgn = wing_info[ei][0]
                other_ei = wings[1 - wi] if len(wings) == 2 else None
                other_ok = other_ei is not None and bool(stand[other_ei].item())
                ex, ez = float(x[ei].item()), float(z[ei].item())
                ox, oz = (float(x[other_ei].item()), float(z[other_ei].item())) if other_ok else (0.0, 0.0)

                # Hygiene: never override active melee fight
                if bool(melee[ei].item()):
                    continue

                # Anti-bait chase leash check on current target
                cur_t = int(tac.tgt[r3, ei].item())
                if cur_t >= 0:
                    if (cur_t not in d_sh_map) or (d_sh_map[cur_t] > CHASE_LEASH_M):
                        tac.skill[r3, ei] = SC.HOLD
                        tac.tgt[r3, ei] = -1
                        cur_t = -1

                # Build split-sector threat candidates
                cands = []
                for j in foe_slots:
                    d_sh = d_sh_map[j]
                    if d_sh > CHASE_LEASH_M:
                        continue
                    d_self = math.hypot(float(x[j].item()) - ex, float(z[j].item()) - ez)
                    if not (d_sh <= INTERCEPT_SHOOTER_M or d_self <= INTERCEPT_SELF_M):
                        continue
                    # Split-sector anti-exploit: do not cross to opposite wing when opposite escort is standing & closer
                    if other_ok and (sgn * s_en_map[j] < -WING_SPLIT_M):
                        d_other = math.hypot(float(x[j].item()) - ox, float(z[j].item()) - oz)
                        if d_other + 5.0 < d_self:
                            continue
                    # Priority: 0 = fast unit, 1 = melee non-ranged threat, 2 = other threat
                    prio = 0 if j in fast_en_set else (1 if j not in ranged_en_set else 2)
                    cands.append((prio, d_sh, d_self, j))

                if cands:
                    cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
                    best_j = cands[0][3]
                    # Keep current valid fast target unless a much closer fast threat (< d_sh - 15m) appears
                    if cur_t >= 0 and cur_t in d_sh_map and any(c[3] == cur_t for c in cands):
                        cur_prio = 0 if cur_t in fast_en_set else (1 if cur_t not in ranged_en_set else 2)
                        if cur_prio <= cands[0][0] and d_sh_map[cur_t] <= cands[0][1] + 15.0:
                            best_j = cur_t
                    if int(tac.skill[r3, ei].item()) != SC.ATTACK or int(tac.tgt[r3, ei].item()) != best_j:
                        tac.skill[r3, ei] = SC.ATTACK
                        tac.tgt[r3, ei] = best_j
                        tac.side[r3, ei] = OR.AXIS
                        tac.approach[r3, ei] = 0
                        tac.born[r3, ei] = now
                else:
                    tac.skill[r3, ei] = SC.HOLD
                    tac.tgt[r3, ei] = -1
        else:
            # MODE B — RELEASED: all known fast enemies dead/routing (or no shooters remain)
            st["released"] = True
            tac.order[r3] = tac.order[r0]
            h0 = float(tac.heading[r0].item())
            cx0, cz0 = float(tac.cx[r0].item()), float(tac.cz[r0].item())
            tac.cx[r3] = cx0
            tac.cz[r3] = cz0
            tac.heading[r3] = h0
            tac.active[r3] = bool((e_mask & alive).any())
            is_destroy = bool(tac.order[r0, verb_destroy].item() > 0.5)

            for wi, ei in enumerate(st["wings"]):
                sgn = -1.0 if wi == 0 else 1.0
                # Flank frame on Group 0
                tac.fr["s"][r3, ei] = sgn * 80.0
                tac.fr["f"][r3, ei] = -10.0
                tac.fr["hw"][r3, ei] = FRAME_HALF_M
                tac.fr["hd"][r3, ei] = FRAME_HALF_M
                tac.fr_on[r3, ei] = bool(alive[ei].item())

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
