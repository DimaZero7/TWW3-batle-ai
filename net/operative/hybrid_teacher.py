"""Living Human-Style Multi-Group School Teacher for `OperativeNet` (`Hybrid-Op-v1`).

Produces clean, valid teacher targets `(act, labels)` compatible with:
  - `verbs_open = ("destroy", "hold")` (center/wings actively advance & flank with `destroy`, line/shooters hold with `hold`),
  - `max_changes = 3` human attention cap on t > 0 (never teaches illegal changes past the cap),
  - anti-fragmentation rule (re-groups fragmented singletons back into 2-3 unit tactical wings/batteries).

Used ONLY in Phase 1 ("School") to give `OperativeNet` a sensible human starting style (~75-85% agreement),
before Phase 2 ("Free PPO") unfreezes the entire network to learn live maneuvers from real battle outcomes.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from net.operative import army as AM
from net.operative import cfg
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import net as ONN
from net.operative import step as SP
from net.operative import target as TG
from net.tactic import decide as DC
from net.tactic import raw as TR


def _unit_roles(cards_np: np.ndarray) -> List[str]:
    """Role per row (lord / sniper / shooter / anti / line) from 69-col passport."""
    return AM.roles(cards_np)


def _plan_battle(
    own_rows: List[int],
    enemy_rows: List[int],
    pos: np.ndarray,
    cards: np.ndarray,
    routing: np.ndarray,
    have: Dict[int, set],
    destroy: bool,
    ranges: np.ndarray,
    old_centers: Dict[int, np.ndarray],
) -> List[Tuple[List[int], Optional[int], Optional[np.ndarray], bool, bool, int]]:
    """Return list of `(rows, seed_row, goal_xy, holds, use_line, verb_idx)` for one battle.
    Groups are formed into 2-3 unit wings/batteries (preventing 20-singleton fragmentation),
    with active flanking on `destroy`, counter-attack on wavering/close enemies under `hold`,
    shooter range-follow & threat-retreat, and anti-threat reserve interception."""
    if not own_rows:
        return []
    rl = _unit_roles(cards)
    alive = set(own_rows)
    foes = [e for e in enemy_rows if not routing[e]]
    me = np.mean([pos[j] for j in own_rows], axis=0)
    fc = np.mean([pos[e] for e in foes], axis=0) if foes else me + np.array([1.0, 0.0], dtype=np.float32)
    f_vec = fc - me
    fn = max(float(np.hypot(*f_vec)), 1e-6)
    f = f_vec / fn
    right = np.array([f[1], -f[0]], dtype=np.float32)
    lat_of = lambda j: float((pos[j] - me) @ right)  # noqa: E731

    # Role counts to detect pathological singleton fragmentation
    role_counts: Dict[str, int] = {}
    for j in own_rows:
        role_counts[rl[j]] = role_counts.get(rl[j], 0) + 1

    max_sz = {"line": 3, "anti": 2, "shooter": 3, "sniper": 3, "art": 4, "fast": 2, "lord": 1}
    pref_sz = {"line": 2, "anti": 2, "shooter": 3, "sniper": 2, "art": 3, "fast": 2, "lord": 1}

    # Keep existing well-formed homogeneous groups (rejecting excessive singletons when >=2 units of role exist)
    kept_groups: List[List[int]] = []
    singleton_kept: Dict[str, int] = {}
    for g_id in sorted(have.keys()):
        g = sorted(have[g_id] & alive)
        if not g:
            continue
        r0 = rl[g[0]]
        if any(rl[j] != r0 for j in g):
            continue
        if len(g) > max_sz[r0]:
            continue
        # Check spatial coherence (<= 115m max spread)
        if len(g) >= 2:
            c_g = np.mean([pos[j] for j in g], axis=0)
            if max(float(np.hypot(*(pos[j] - c_g))) for j in g) > 115.0:
                continue
        if len(g) == 1 and r0 != "lord" and role_counts.get(r0, 0) >= 2:
            # Allow at most 1 odd-remainder singleton per role
            if singleton_kept.get(r0, 0) >= 1:
                continue
            singleton_kept[r0] = singleton_kept.get(r0, 0) + 1
        kept_groups.append(g)

    kept_set = set().union(*map(set, kept_groups)) if kept_groups else set()
    by_role: Dict[str, List[int]] = {}
    for j in own_rows:
        if j not in kept_set:
            by_role.setdefault(rl[j], []).append(j)

    groups = list(kept_groups)
    for r in ("line", "anti", "shooter", "sniper", "art", "fast", "lord"):
        rows_r = sorted(by_role.get(r, []), key=lat_of)
        if not rows_r:
            continue
        k = pref_sz[r]
        # Avoid trailing singleton when >= 3 units: pack last 3 into a trio instead of 2+1
        i = 0
        while i < len(rows_r):
            rem = len(rows_r) - i
            if k == 2 and rem == 3 and max_sz[r] >= 3:
                groups.append(rows_r[i:i + 3])
                break
            groups.append(rows_r[i:i + k])
            i += k

    # Enemy buckets & battlefield state
    er: Dict[str, List[int]] = {}
    for e in foes:
        er.setdefault(rl[e], []).append(e)
    en_melee = [e for e in foes if rl[e] not in ("shooter", "sniper", "art")]
    en_ranged = er.get("sniper", []) + er.get("shooter", []) + er.get("art", [])
    en_no_lord = [e for e in foes if rl[e] != "lord"] or foes
    n_en = max(len(enemy_rows), 1)
    wavers = (sum(bool(routing[e]) for e in enemy_rows) / n_en) >= 0.25

    mel_own = [j for j in own_rows if rl[j] in ("line", "anti") and not routing[j]]
    sh_own = [j for j in own_rows if rl[j] in ("shooter", "sniper", "art") and not routing[j]]
    front_f = max(float(pos[j] @ f) for j in mel_own) if mel_own else float(me @ f)
    back_f = min(float(pos[j] @ f) for j in mel_own) if mel_own else float(me @ f)

    # Identify immediate melee threats near our shooters (< 90m)
    sh_threats = []
    if sh_own and en_melee:
        for e in en_melee:
            d_sh = min(float(np.hypot(*(pos[e] - pos[j]))) for j in sh_own)
            if d_sh <= 90.0:
                sh_threats.append((d_sh, e))
        sh_threats.sort(key=lambda x: x[0])

    # Sort line groups left-to-right to designate left wing / center / right wing for flanking!
    line_indices = [gi for gi, g in enumerate(groups) if rl[g[0]] == "line"]
    line_indices.sort(key=lambda gi: float(np.mean([lat_of(j) for j in groups[gi]])))
    left_wing = line_indices[0] if len(line_indices) >= 3 else -1
    right_wing = line_indices[-1] if len(line_indices) >= 3 else -1

    # Enemy lateral span for flank targets
    en_ref = en_melee or foes
    if en_ref:
        en_lats = [float((pos[e] - me) @ right) for e in en_ref]
        en_min_lat, en_max_lat = min(en_lats), max(en_lats)
        en_fwd_mid = float(np.mean([float(pos[e] @ f) for e in en_ref]))
    else:
        en_min_lat, en_max_lat, en_fwd_mid = -60.0, 60.0, float(fc @ f)

    v_des = DC.VERBS.index("destroy")
    v_hld = DC.VERBS.index("hold")

    def _nearest(xy, cands):
        if not cands:
            return None
        return min(cands, key=lambda e: float(np.hypot(*(pos[e] - xy))))

    out = []
    anti_assigned = 0
    for gi, g in enumerate(groups):
        r = rl[g[0]]
        c = np.mean([pos[j] for j in g], axis=0)
        reach = min(float(ranges[j]) for j in g)
        use_line = r in ("line", "shooter", "sniper")

        if r == "lord":
            lords_e = [e for e in foes if rl[e] == "lord"]
            d_el = float(np.hypot(*(pos[lords_e[0]] - c))) if lords_e else 1e9
            seed_l = lords_e[0] if lords_e else None
            # Duel/intercept enemy lord when within 130m (or push when enemy army wavers), else stay safely 28m behind infantry!
            if lords_e and d_el <= 130.0:
                v = pos[seed_l] - c
                vn = max(float(np.hypot(*v)), 1e-6)
                goal = pos[seed_l] - v / vn * min(18.0, vn)
                out.append((g, seed_l, goal, False, False, v_des))
                continue
            if wavers:
                seed_w = seed_l or _nearest(c, foes)
                if seed_w is not None:
                    v = pos[seed_w] - c
                    vn = max(float(np.hypot(*v)), 1e-6)
                    goal = pos[seed_w] - v / vn * min(22.0, vn)
                    out.append((g, seed_w, goal, False, False, v_des))
                    continue
            lc = np.mean([pos[j] for j in mel_own], axis=0) if mel_own else me
            goal = lc - f * 28.0
            holds_l = float(np.hypot(*(goal - c))) < 28.0
            out.append((g, seed_l, (None if holds_l else goal), holds_l, False, v_hld))
            continue

        if r in ("shooter", "sniper"):
            # Target priority: close melee threat -> enemy snipers/shooters in reach+70m -> nearest non-lord
            near_th = [e for _, e in sh_threats if float(np.hypot(*(pos[e] - c))) <= max(reach, 90.0)]
            r_cands = [e for e in en_ranged if float(np.hypot(*(pos[e] - c))) <= reach + 70.0]
            seed = (
                (_nearest(c, near_th) if near_th else None)
                or (_nearest(c, er.get("sniper", [])) if r == "sniper" and er.get("sniper") else None)
                or _nearest(c, r_cands)
                or _nearest(c, foes if wavers else en_no_lord)
            )
            # Retreat straight back behind own infantry ONLY if enemy melee closes <= 70m
            close_me = [e for e in en_melee if float(np.hypot(*(pos[e] - c))) <= 70.0]
            if close_me and float(c @ f) > back_f - 30.0:
                goal = c + f * ((back_f - 36.0) - float(c @ f))
                out.append((g, seed, goal, False, True, v_hld))
                continue
            # Calm shooters: if ALREADY in firing range of any standing enemy, HOLD IN PLACE (zero aimless wandering!)
            d_any_en = min((float(np.hypot(*(pos[e] - c))) for e in foes), default=1e9)
            if reach > 0.0 and d_any_en <= reach - 12.0:
                out.append((g, seed, None, True, True, v_hld))
                continue
            # Out of range: step straight forward in OWN lateral lane (never collapse sideways into another shooter group!)
            if seed is not None and reach > 0.0:
                d_s = float(np.hypot(*(pos[seed] - c)))
                if d_s > reach - 12.0:
                    need_fwd = min(d_s - (reach - 24.0), max(0.0, (front_f - (14.0 if destroy else 24.0)) - float(c @ f)))
                    if need_fwd > 24.0:
                        gl = c + f * need_fwd
                        out.append((g, seed, gl, False, True, v_hld))
                        continue
            out.append((g, seed, None, True, True, v_hld))
            continue

        if r == "anti":
            # Reserve/anti-flank: intercept shooter threats first (1 pair per threat), else guard wings or push on destroy
            if sh_threats and anti_assigned < len(sh_threats):
                seed = sh_threats[anti_assigned][1]
                anti_assigned += 1
                v = pos[seed] - c
                vn = max(float(np.hypot(*v)), 1e-6)
                goal = pos[seed] - v / vn * min(28.0, vn)
                out.append((g, seed, goal, False, False, v_des))
                continue
            seed = _nearest(c, en_no_lord)
            d_s = float(np.hypot(*(pos[seed] - c))) if seed is not None else 1e9
            if (destroy or wavers or d_s <= 80.0) and seed is not None:
                v = pos[seed] - c
                vn = max(float(np.hypot(*v)), 1e-6)
                goal = pos[seed] - v / vn * min(38.0, vn)
                out.append((g, seed, goal, False, False, v_des))
            else:
                out.append((g, seed, None, True, False, v_hld))
            continue

        # Default: `line` (main battle infantry wings + center)
        seed = _nearest(c, en_no_lord)
        d_s = float(np.hypot(*(pos[seed] - c))) if seed is not None else 1e9
        # Decide attack vs hold:
        #   - On `destroy` OR enemy wavering OR close clash (< 85m): active `destroy`!
        #   - On `hold` while enemy is far: hold the line (`hold`).
        active_push = destroy or wavers or (d_s <= 85.0)
        if active_push and seed is not None:
            # Outer wings flank around enemy edge when still >= 70m out (living pincer maneuver!)
            if destroy and (gi == left_wing or gi == right_wing) and d_s >= 70.0 and len(en_ref) >= 2:
                wing_lat = (en_min_lat - 48.0) if gi == left_wing else (en_max_lat + 48.0)
                flank_pt = me + right * wing_lat + f * ((en_fwd_mid - float(me @ f)) - 22.0)
                # Blend halfway toward flank point so step.clamp produces a smooth diagonal arc
                goal = flank_pt
            else:
                v = pos[seed] - c
                vn = max(float(np.hypot(*v)), 1e-6)
                goal = pos[seed] - v / vn * min(35.0, vn)
            out.append((g, seed, goal, False, True, v_des))
        else:
            out.append((g, seed, None, True, True, v_hld))

    return out


def teacher_targets(
    inp: Dict[str, torch.Tensor],
    ctx,
    destroy: torch.Tensor,
    *,
    max_changes: Optional[int] = HR.HYBRID_MAX_CHANGES,
    g_order: Optional[List[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Build valid `(act, labels)` for `OperativeNet.choose(..., verbs_open=HYBRID_VERBS_OPEN, max_changes=..., g_order=...)`."""
    c = cfg()
    tc = c["teacher"]
    raw, axes, old = ctx.raw, ctx.axes, ctx.groups
    G = old.G
    B, K = ctx.slot.shape
    dev = raw.device
    I = TR.I

    own = ctx.own.cpu().numpy()
    enemy = ctx.enemy.cpu().numpy()
    J = ctx.J[..., [I["x"], I["z"]]].cpu().numpy()
    rng = ctx.J[..., I["range"]].cpu().numpy()
    routing = (ctx.J[..., I["r"]] > 0).cpu().numpy()
    cards = inp["rows"][..., :69].cpu().numpy()
    rg = ctx.row_group.cpu().numpy()
    on = old.on.cpu().numpy()
    old_cx = old.cx.cpu().numpy()
    old_cz = old.cz.cpu().numpy()
    old_hd = old.heading.cpu().numpy()
    old_line = old.line.cpu().numpy()
    old_verb = old.verb.cpu().numpy()
    des_np = destroy.bool().cpu().numpy()

    keep = np.full((B, G), GR.REFORM, dtype=np.int64)
    comp_l = np.full((B, K), -1, dtype=np.int64)
    tgt_rows = np.zeros((B, G, K + 1), dtype=np.float32)
    tgt_act = np.full((B, G), K, dtype=np.int64)
    form_l = np.zeros((B, G), dtype=np.int64)
    verb_l = np.full((B, G), DC.VERBS.index("hold"), dtype=np.int64)
    want = np.zeros((B, G), dtype=bool)
    goal_xy = np.zeros((B, G, 2), dtype=np.float32)
    has_goal = np.zeros((B, G), dtype=bool)
    holds_arr = np.ones((B, G), dtype=bool)
    gxy = np.zeros((B, G, 2), dtype=np.float32)
    txy = np.zeros((B, G, 2), dtype=np.float32)
    has_t = np.zeros((B, G), dtype=bool)

    move_m = float(tc.get("move_m", 25.0))
    order = list(range(G)) if g_order is None else [int(x) for x in g_order]

    for b in range(B):
        mine = [j for j in range(K) if own[b, j]]
        if not mine:
            continue
        foes = [j for j in range(K) if enemy[b, j]]
        have = {g: set(j for j in mine if rg[b, j] == g) for g in range(G) if on[b, g]}
        old_c_map = {g: np.array([old_cx[b, g], old_cz[b, g]], dtype=np.float32) for g in have}
        plan_b = _plan_battle(mine, foes, J[b], cards[b], routing[b], have, bool(des_np[b]), rng[b], old_c_map)

        # Match planned groups to existing group indices
        taken, matched = set(), []
        fresh_items = []
        for item in plan_b:
            rows = set(item[0])
            exact_g = next((g for g, m in have.items() if g not in taken and m == rows), None)
            if exact_g is not None:
                taken.add(exact_g)
                matched.append((exact_g, item, True))
            else:
                fresh_items.append(item)

        free_ids = [g for g in range(G) if g not in taken and not on[b, g]]
        # Also allow reusing existing groups that are being reformed
        reformed_old = [g for g in have if g not in taken]
        free_ids = sorted(free_ids + reformed_old)

        # Respect per-battle `max_changes` on t > 0 (first_b = not on[b].any())!
        is_first = not bool(on[b].any())
        budget = 999 if (is_first or max_changes is None) else int(max_changes)

        # Decide KEEP vs MOVE vs REFORM for existing groups in `order`
        keep[b, :] = np.where(on[b], GR.KEEP, GR.REFORM)
        used = 0

        # Priority pass: determine desired action per existing group `g`
        desired_keep = {}
        matched_map = {}
        for g_id, item, is_exact in matched:
            rows_l, seed, gl, hld, u_line, vb = item
            c_g = np.mean([J[b, j] for j in rows_l], axis=0)
            want_move = False
            if (not hld) and gl is not None:
                d_mv = float(np.hypot(gl[0] - old_cx[b, g_id], gl[1] - old_cz[b, g_id]))
                if d_mv >= move_m:
                    want_move = True
            if int(vb) != int(old_verb[b, g_id]) or bool(u_line) != bool(old_line[b, g_id]):
                want_move = True
            desired_keep[g_id] = GR.MOVE if want_move else GR.KEEP
            matched_map[g_id] = (item, c_g)

        for g_id in reformed_old:
            desired_keep[g_id] = GR.REFORM

        # Walk `order` cleanly obeying `budget` (exact same cost rule as `choose()`: MOVE=1, REFORM=2)
        reformed_actual = set()
        for g_id in order:
            if not on[b, g_id]:
                continue
            dk = desired_keep.get(g_id, GR.KEEP)
            if dk == GR.REFORM and used + 2 <= budget:
                keep[b, g_id] = GR.REFORM
                used += 2
                reformed_actual.add(g_id)
            elif dk == GR.MOVE and used + 1 <= budget:
                keep[b, g_id] = GR.MOVE
                used += 1
            else:
                keep[b, g_id] = GR.KEEP

        # Fill matched groups that actually moved (or kept)
        for g_id, (item, c_g) in matched_map.items():
            rows_l, seed, gl, hld, u_line, vb = item
            if keep[b, g_id] == GR.MOVE:
                want[b, g_id] = True
                form_l[b, g_id] = ONN.LINE if u_line else ONN.SQUARE
                verb_l[b, g_id] = int(vb)
                holds_arr[b, g_id] = bool(hld)
                gxy[b, g_id] = c_g
                if seed is not None:
                    tgt_rows[b, g_id, seed] = 1.0
                    tgt_act[b, g_id] = int(seed)
                    txy[b, g_id] = J[b, seed]
                    has_t[b, g_id] = True
                else:
                    tgt_rows[b, g_id, K] = 1.0
                    tgt_act[b, g_id] = K
                if gl is not None:
                    goal_xy[b, g_id] = gl
                    has_goal[b, g_id] = True

        # Only free units (from newly formed or actually reformed groups) get assigned in `comp`
        free_set = set(j for j in mine if (rg[b, j] < 0) or (rg[b, j] in reformed_actual))
        if free_set:
            avail_g = sorted([g for g in range(G) if (not on[b, g]) or (g in reformed_actual)])
            # Re-plan free units cleanly from fresh_items (filtering strictly to free_set)
            used_free = set()
            for item in fresh_items:
                rows_l = [j for j in item[0] if j in free_set]
                if not rows_l or not avail_g:
                    continue
                g_id = avail_g.pop(0)
                _, seed, gl, hld, u_line, vb = item
                c_g = np.mean([J[b, j] for j in rows_l], axis=0)
                for j in rows_l:
                    comp_l[b, j] = g_id
                    used_free.add(j)
                want[b, g_id] = True
                form_l[b, g_id] = ONN.LINE if u_line else ONN.SQUARE
                verb_l[b, g_id] = int(vb)
                holds_arr[b, g_id] = bool(hld)
                gxy[b, g_id] = c_g
                if seed is not None:
                    tgt_rows[b, g_id, seed] = 1.0
                    tgt_act[b, g_id] = int(seed)
                    txy[b, g_id] = J[b, seed]
                    has_t[b, g_id] = True
                else:
                    tgt_rows[b, g_id, K] = 1.0
                    tgt_act[b, g_id] = K
                if gl is not None:
                    goal_xy[b, g_id] = gl
                    has_goal[b, g_id] = True
            # Any leftover free unit (if budget blocked a partial reform) gets its own available group
            for j in sorted(free_set - used_free):
                if not avail_g:
                    break
                g_id = avail_g.pop(0)
                comp_l[b, j] = g_id
                want[b, g_id] = True
                form_l[b, g_id] = ONN.SQUARE
                verb_l[b, g_id] = DC.VERBS.index("hold")
                gxy[b, g_id] = J[b, j]
                tgt_rows[b, g_id, K] = 1.0
                tgt_act[b, g_id] = K

    # Compute target cells & turn sectors (avoiding already-occupied cells so OperativeNet's `occ_map` learns zero stacking!)
    S = int(c["sectors"])
    C_sz = int(c["cells"])
    turn_l = np.zeros((B, G), dtype=np.int64)
    cell_l = np.zeros((B, G), dtype=np.int64)
    for b in range(B):
        ax_b = axes.take(torch.tensor([b], device=dev))
        # Seed occupied cells with all active groups that are staying via KEEP
        used_cells = set()
        for g_k in range(G):
            if on[b, g_k] and keep[b, g_k] == GR.KEEP:
                ck = SP.cell_of(ax_b, torch.tensor([float(old_cx[b, g_k])], device=dev),
                                torch.tensor([float(old_cz[b, g_k])], device=dev))
                used_cells.add(int(ck[0].item()))
        for g_id in order:
            if not want[b, g_id]:
                continue
            gx, gz = float(gxy[b, g_id, 0]), float(gxy[b, g_id, 1])
            if has_goal[b, g_id]:
                px, pz = float(goal_xy[b, g_id, 0]), float(goal_xy[b, g_id, 1])
            else:
                px, pz = gx, gz
            cl = SP.cell_of(ax_b, torch.tensor([px], device=dev), torch.tensor([pz], device=dev))
            cl_i = int(cl[0].item())
            if cl_i in used_cells:
                r0, c0 = divmod(cl_i, C_sz)
                # Prefer nearest laterally adjacent free cell (same depth first, then +-1 depth)
                best_c = cl_i
                for dr, dc in ((0, 1), (0, -1), (0, 2), (0, -2), (-1, 0), (1, 0), (-1, 1), (-1, -1), (1, 1), (1, -1)):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < C_sz and 0 <= cc < C_sz:
                        cand_c = rr * C_sz + cc
                        if cand_c not in used_cells:
                            best_c = cand_c
                            break
                cl_i = best_c
            used_cells.add(cl_i)
            cell_l[b, g_id] = cl_i
            # Sector 0 always faces the target (or axes.heading when no target)
            turn_l[b, g_id] = 0

    pace_l = np.full((B, G), DC.PACES.index("any"), dtype=np.int64)
    act = {
        "keep": torch.as_tensor(keep, dtype=torch.long, device=dev),
        "comp": torch.as_tensor(comp_l, dtype=torch.long, device=dev),
        "form": torch.as_tensor(form_l, dtype=torch.long, device=dev),
        "target": torch.as_tensor(tgt_act, dtype=torch.long, device=dev),
        "turn": torch.as_tensor(turn_l, dtype=torch.long, device=dev),
        "cell": torch.as_tensor(cell_l, dtype=torch.long, device=dev),
        "verb": torch.as_tensor(verb_l, dtype=torch.long, device=dev),
        "pace": torch.as_tensor(pace_l, dtype=torch.long, device=dev),
    }
    labels = {
        "keep": act["keep"],
        "comp": act["comp"],
        "form": act["form"],
        "target": torch.as_tensor(tgt_rows, dtype=torch.float32, device=dev),
        "turn": act["turn"],
        "cell": act["cell"],
        "verb": act["verb"],
        "pace": act["pace"],
    }
    return act, labels


def teacher_loss(
    net: ONN.OperativeNet,
    inp: Dict[str, torch.Tensor],
    ctx,
    destroy: torch.Tensor,
    *,
    max_changes: Optional[int] = HR.HYBRID_MAX_CHANGES,
    g_order: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run teacher-forced forward pass on `net` to compute imitation loss & per-head agreement."""
    act, labels = teacher_targets(inp, ctx, destroy, max_changes=max_changes, g_order=g_order)
    out, _ = net(
        inp, ctx, act=act, labels=labels,
        verbs_open=HR.HYBRID_VERBS_OPEN,
        max_changes=max_changes,
        g_order=g_order,
    )
    te = out["teach"]
    n = max(float(te["n"]), 1.0)
    loss = te["term"] / n
    stats = {
        "keep_part": te["keep_term"] / n,
        "closed": float(te.get("closed", 0.0)),
    }
    for h in ONN.HEADS:
        hn = float(te[f"{h}_n"])
        stats[h] = round(float(te[f"{h}_ok"]) / hn, 4) if hn > 0 else None
    return loss, stats


@torch.no_grad()
def teacher_play(
    inp: Dict[str, torch.Tensor],
    ctx,
    destroy: torch.Tensor,
    *,
    max_changes: Optional[int] = HR.HYBRID_MAX_CHANGES,
    g_order: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Execute the School teacher directly through `ONN.choose(..., NullHeads)` (0 network needed)."""
    B, K = ctx.slot.shape
    G = ctx.groups.G
    dev = ctx.raw.device
    act, _ = teacher_targets(inp, ctx, destroy, max_changes=max_changes, g_order=g_order)
    return ONN.choose(
        ONN.null_enc(B, K, G, dev), inp, ctx, ONN.NullHeads(B, K, G, dev),
        act=act, greedy=True,
        verbs_open=HR.HYBRID_VERBS_OPEN,
        max_changes=max_changes,
        g_order=g_order,
    )
