"""Observable deployment distillation. No battle rollout or blind labels required."""
from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.operative.army import roles as infer_roles
from net.operative.nav import load_nav_map
from net.strategist import generic_net as GN, train_generic_strat as shared
from net.strategist.features import canonical_roster_order, zone_uv
from net.strategist.realizer import GroupSpec, ParametricPlan, inside, realize_plan


def teacher(scene, params):
    """Two lines, oblique attack or refused flank. Only the own roster and public map enter."""
    own, _, zone, nav, ctx = scene
    roster, roles, boxes = GN.roster_info(own, params)
    attack = ctx.side_role == "attacker"
    mode = 0 if not attack else (2 if 2 in roles else 1)
    # 6-group doctrine: strict preference order matching GN.draw_plan soft_cap (<=5 per group)
    # so greedy draw_plan can reproduce the teacher assignment exactly.
    teams = [[] for _ in range(GN.GROUPS)]
    capacity = int(GN.tactic_cfg()["max_group"])
    soft_cap = GN.group_soft_cap(GN.GROUPS, capacity)
    preference = {
        0: (0, 1, 2, 5, 3, 4),  # melee/anti: wings 0, 1, 2 (up to 5 each -> 15 melee max)
        1: (3, 4, 0, 1, 2, 5),  # arching shooters: pure ranged 3, overflow 4
        2: (1, 2, 0, 5, 3, 4),  # fast/flankers: wings 1, 2 first, then center 0
        3: (5, 0, 1, 2, 3, 4),  # lord: isolated in 5
        4: (4, 3, 0, 1, 2, 5),  # direct shooters: pure ranged 4, overflow 3 (NEVER mix with lord 5)
    }

    assignments, allowed = [], []
    for unit, role in zip(roster, roles.tolist()):
        legal = [len(team) < soft_cap for team in teams]
        if not any(legal):
            legal = [len(team) < capacity for team in teams]
        g = next(i for i in preference[role] if legal[i])
        teams[g].append(unit.uid)
        assignments.append(g)
        allowed.append(legal)

    anchors = (
        (.50, .72),  # 0: melee center
        (.24, .66),  # 1: melee left wing
        (.76, .66),  # 2: melee right wing
        (.50, .34),  # 3: arching shooters behind center
        (.76, .42),  # 4: direct shooters on open wing
        (.36, .42),  # 5: lord behind center-left in aura range
    )
    specs = []
    for gid, members in enumerate(teams):
        if not members:
            continue
        w, d = GN.footprint(members, boxes)
        u, v = anchors[gid]
        if mode == 2 and gid == 1:
            u, v = .18, .78
        elif mode == 1 and gid == 2:
            u, v = .82, .78
        theta = (0., 8., 14. if gid == 1 else -4.)[mode]
        support = gid in (3, 4, 5)
        effect = "SUPPORT" if support else ("PRESSURE" if attack else "CONTROL")
        specs.append(GroupSpec(gid, (u, v), zone["b"]+theta, w*1.04, d*1.10, effect, tuple(members),
                               normalized=True, sync_to=0 if gid and teams[0] else -1,
                               t_effect=60. if support else 30., pace="RUN" if attack and not support else "WALK"))
    result = realize_plan(ParametricPlan(tuple(specs)), own, zone, nav, params=params)
    # Clone the realized centres (including terrain/LOS corrections), in the zone frame.
    target = dict(role=roles, allowed=torch.tensor(allowed), assign=torch.tensor(assignments),
                  active=torch.tensor(list(map(bool, teams))), geom=torch.zeros(GN.GROUPS, GN.GEOM),
                  **{k: torch.zeros(GN.GROUPS, dtype=torch.long) for k in ("effect", "pace", "sync")})
    a = math.radians(zone["b"])
    for g in result.groups:
        x, z, theta, w, d = g.goal
        x, z = x-zone["x"], z-zone["z"]
        u = .5+(x*math.cos(a)-z*math.sin(a))/zone["front"]
        v = .5+(x*math.sin(a)+z*math.cos(a))/zone["depth"]
        angle = (theta-zone["b"]+180) % 360-180
        fw, fd = GN.footprint(g.members, boxes)
        target["geom"][g.gid] = torch.tensor([u, v, angle/45, w/fw, d/fd, g.t_effect/180])
        target["effect"][g.gid] = GN.EFFECTS.index(g.effect)
        target["pace"][g.gid] = GN.PACES.index(g.pace)
        target["sync"][g.gid] = g.sync_to+1
    return mode, target


def targets(labels, device):
    modes, traces = zip(*labels)
    perms = torch.tensor(list(itertools.permutations(range(GN.GROUPS))), device=device)
    return torch.tensor(modes, device=device), GN.stack_traces(traces, device), perms


def bc_loss(output, modes, target, perms):
    """Exact minimum over G! bijections, including remapping both ends of each sync edge."""
    logits, heads = output
    n_groups = int(heads.shape[-2])
    sizes = GN.sizes_for(n_groups)
    row = torch.arange(len(modes), device=modes.device)
    geom, assign, effect, pace, sync = heads[row, modes].split(sizes, -1)
    # Each permutation maps a teacher group to the corresponding prediction.
    scores = assign.transpose(1, 2)[row[:, None], target["role"]]
    legal = target["allowed"]
    scores = scores[:, :, perms].permute(0, 2, 1, 3).masked_fill(~legal[:, None], -1e9)
    active = target["active"]
    count = active.sum(-1, keepdim=True)

    def nll(pred, label, mask):
        index = label[:, None, :, None].expand(-1, len(perms), -1, 1)
        losses = -pred.log_softmax(-1).gather(-1, index).squeeze(-1)
        return (losses*mask[:, None]).sum(-1)/mask.sum(-1, keepdim=True)

    assignment = nll(scores, target["assign"], legal.any(-1))
    diff = GN.geometry_values(geom)[:, perms]-target["geom"][:, None]
    geometry = (diff.square().sum(-1)*active[:, None]).sum(-1)/count
    links = active[:, None, :] & ~torch.eye(n_groups, dtype=torch.bool, device=logits.device)
    synced = sync[:, perms]
    partners = (perms+1)[None, :, None].expand_as(synced[..., 1:])
    synced = torch.cat((synced[..., :1], synced.gather(-1, partners)), -1)
    synced = synced.masked_fill(~F.pad(links, (1, 0), value=True)[:, None], -1e9)
    intent = (nll(effect[:, perms], target["effect"], active) +
              nll(pace[:, perms], target["pace"], active) + nll(synced, target["sync"], active))
    return F.cross_entropy(logits, modes) + (assignment+4*geometry+intent).amin(1).mean()


@torch.no_grad()
def evaluate(model, scenes, params):
    widths, spans, gaps = [], [], []
    valid = blocked = outside = fallback = unresolved = 0
    for scene in scenes:
        own, _, zone, nav, _ = scene
        try:
            plan, mode = model.propose(*scene, params=params)
        except ValueError:
            continue
        fallback += int(mode < 0)
        unresolved += len(plan.direct_los_unresolved)
        bad = sum(nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth) for p in plan.places)
        out = sum(not inside(zone, p) for p in plan.places)
        blocked += int(bad)
        outside += out
        valid += int(not bad and not out and len(plan.places) == len(own))
        for g in plan.groups:
            widths.append(g.goal[3])
            theta = math.radians(g.goal[2])
            edges = [p.x*math.cos(theta)-p.z*math.sin(theta)+sign*p.front/2
                     for p in plan.places if p.gid == g.gid for sign in (-1, 1)]
            spans.append(max(edges)-min(edges))
        roster, roles, _ = GN.roster_info(own, params)
        ranged = {u.uid: r in (1, 4) for u, r in zip(roster, roles.tolist())}
        a = math.radians(zone["b"])
        lines = [[], []]
        for p in plan.places:
            lines[ranged[p.uid]].append(p.x*math.sin(a)+p.z*math.cos(a))
        if all(lines):
            gaps.append(sum(lines[0])/len(lines[0])-sum(lines[1])/len(lines[1]))
    return dict(valid_rate=valid/len(scenes), blocked=blocked, outside=outside, fallback=fallback,
                direct_los_unresolved=unresolved, mean_width_m=sum(widths)/max(1, len(widths)),
                mean_realized_span_m=sum(spans)/max(1, len(spans)),
                mixed_armies=len(gaps), melee_ahead_rate=sum(x > 0 for x in gaps)/max(1, len(gaps)),
                mean_front_gap_m=sum(gaps)/max(1, len(gaps)))


def _split_chunk(units: list, chunk_size: int) -> list[list]:
    if not units:
        return []
    n_groups = max(1, math.ceil(len(units) / chunk_size))
    out, idx = [], 0
    for g in range(n_groups):
        rem_u = len(units) - idx
        rem_g = n_groups - g
        take = (rem_u + rem_g - 1) // rem_g
        out.append(units[idx:idx + take])
        idx += take
    return out


def _group_role(units: list, unit_role: dict[int, str]) -> str:
    """Recompute a group's effective tactical role from its actual members after any merge."""
    counts: dict[str, int] = {}
    for u in units:
        r = unit_role[u.uid]
        counts[r] = counts.get(r, 0) + 1
    melee_n = counts.get("melee", 0)
    fast_n = counts.get("fast", 0)
    if melee_n > 0 or fast_n > 0:
        return "melee" if melee_n >= fast_n else "fast"
    direct_n = counts.get("direct", 0)
    arch_n = counts.get("arch", 0)
    if direct_n > 0 and arch_n > 0:
        return "ranged"
    if direct_n > 0:
        return "direct"
    if arch_n > 0:
        return "arch"
    return "lord"


def teacher_v6(scene, params):
    """Variable-group tactical teacher for GenericStrategistNetV6 (no fixed GROUPS=6, no soft_cap, no G!)."""
    own, _, zone, nav, ctx = scene
    roster = canonical_roster_order(own, zone, params)
    _, _, boxes = GN.roster_info(own, params)
    cards = GN.build_passport_ext([u.key for u in roster])["card75"].numpy()
    role_names = infer_roles(cards)
    attack = ctx.side_role == "attacker"
    capacity = int(GN.tactic_cfg()["max_group"])
    max_g = GN.max_groups_for(len(roster), hard_cap=GN.V6_HARD_CAP, capacity=capacity)

    # Role buckets (no hardcoded unit names — purely passport roles).
    lords, melee, arch_sh, direct_sh, fast = [], [], [], [], []
    unit_role: dict[int, str] = {}
    role_id_map = {"line": 0, "anti": 0, "shooter": 1, "art": 1, "sniper": 1, "fast": 2, "lord": 3}
    for u, rn, c in zip(roster, role_names, cards):
        if rn == "lord":
            lords.append(u)
            unit_role[u.uid] = "lord"
        elif rn in ("line", "anti"):
            melee.append(u)
            unit_role[u.uid] = "melee"
        elif rn == "fast":
            fast.append(u)
            unit_role[u.uid] = "fast"
        elif role_id_map[rn] == 1 and c[66] > 0.5:
            direct_sh.append(u)
            unit_role[u.uid] = "direct"
        else:
            arch_sh.append(u)
            unit_role[u.uid] = "arch"

    mode = 0 if not attack else (2 if fast else 1)

    # Target tactical group sizes scale naturally with army size (2..5 per wing/squad, never > capacity=10).
    wing_cap = 3 if len(roster) <= 12 else (4 if len(roster) <= 40 else 3)
    wing_cap = max(2, min(capacity, wing_cap))
    groups_raw: list[tuple[str, list]] = []
    for chunk in _split_chunk(melee, wing_cap):
        groups_raw.append(("melee", chunk))
    for chunk in _split_chunk(fast, max(2, min(capacity, 3))):
        groups_raw.append(("fast", chunk))
    for chunk in _split_chunk(arch_sh, max(2, min(capacity, 4))):
        groups_raw.append(("arch", chunk))
    for chunk in _split_chunk(direct_sh, max(2, min(capacity, 4))):
        groups_raw.append(("direct", chunk))
    for chunk in _split_chunk(lords, 1):
        groups_raw.append(("lord", chunk))

    def _try_merge(allowed_pair_fn) -> bool:
        best_pair = None
        best_size = capacity + 1
        for i in range(len(groups_raw)):
            for j in range(i + 1, len(groups_raw)):
                ri, rj = groups_raw[i][0], groups_raw[j][0]
                if not allowed_pair_fn(ri, rj):
                    continue
                sz = len(groups_raw[i][1]) + len(groups_raw[j][1])
                if sz <= capacity and sz < best_size:
                    best_size = sz
                    best_pair = (i, j)
        if best_pair is None:
            return False
        i, j = best_pair
        merged_units = groups_raw[i][1] + groups_raw[j][1]
        groups_raw[i] = (_group_role(merged_units, unit_role), merged_units)
        groups_raw.pop(j)
        return True

    ranged_roles = {"direct", "arch", "ranged"}
    combat_roles = {"melee", "fast"}
    non_shooter_roles = {"lord", "melee", "fast"}

    # Merge priority preserves pure shooter groups whenever possible and ALWAYS recomputes role after merge:
    # 1) Same-role groups; 2) Non-shooter groups (lord+melee/fast, fast+melee); 3) Pure shooter groups (direct+arch);
    # 4) Last resort: any pair fitting in capacity (preferring smallest resulting group).
    while len(groups_raw) > max_g:
        if _try_merge(lambda a, b: a == b):
            continue
        if _try_merge(lambda a, b: a in non_shooter_roles and b in non_shooter_roles):
            continue
        if _try_merge(lambda a, b: a in ranged_roles and b in ranged_roles):
            continue
        if _try_merge(lambda a, b: (a in combat_roles and b == "lord") or (b in combat_roles and a == "lord")):
            continue
        if not _try_merge(lambda _a, _b: True):
            break

    # Canonically renumber groups 0, 1, ... in order of first appearance in canonical_own_order_from_obs!
    uid_pos = {u.uid: idx for idx, u in enumerate(roster)}
    groups_raw.sort(key=lambda item: min(uid_pos[u.uid] for u in item[1]))
    ordered_groups = [(_group_role(us, unit_role), sorted(us, key=lambda u: uid_pos[u.uid])) for _, us in groups_raw]

    # Assign spread anchors by role band so even G=20..40 plans realize cleanly without pileups.
    by_role: dict[str, list[int]] = {}
    for gid, (r, _) in enumerate(ordered_groups):
        by_role.setdefault(r, []).append(gid)

    role_v = {"melee": 0.72, "fast": 0.68, "direct": 0.42, "ranged": 0.36, "arch": 0.30, "lord": 0.22}
    anchor_map: dict[int, tuple[float, float]] = {}
    for r, gids in by_role.items():
        cnt = len(gids)
        v_base = role_v[r]
        if cnt <= 6:
            for k, gid in enumerate(gids):
                u = 0.50 if cnt == 1 else 0.14 + 0.72 * (k / (cnt - 1))
                v = v_base
                if mode == 2 and r in ("melee", "fast") and k == 0:
                    v = min(0.84, v + 0.08)
                elif mode == 1 and r in ("melee", "fast") and k == cnt - 1:
                    v = min(0.84, v + 0.08)
                anchor_map[gid] = (u, v)
        else:
            # Two sub-rows for very large armies (e.g. 80x80 with 20-40 groups).
            cols = math.ceil(cnt / 2)
            for k, gid in enumerate(gids):
                row_i, col_i = divmod(k, cols)
                row_len = min(cols, cnt - row_i * cols)
                u = 0.50 if row_len == 1 else 0.08 + 0.84 * (col_i / (row_len - 1))
                v = max(0.08, min(0.92, v_base + (0.06 if row_i == 0 else -0.06)))
                anchor_map[gid] = (u, v)

    # Lead/anchor group is always a combat group (melee first, then fast) when any exists.
    if "melee" in by_role:
        anchor_gid = by_role["melee"][0]
    elif "fast" in by_role:
        anchor_gid = by_role["fast"][0]
    else:
        anchor_gid = 0
    specs = []
    for gid, (r, us) in enumerate(ordered_groups):
        members = tuple(u.uid for u in us)
        w, d = GN.footprint(members, boxes)
        u_a, v_a = anchor_map[gid]
        theta = (0., 6., 10. if r == "fast" else -4.)[mode]
        support = r in ("arch", "direct", "ranged", "lord")
        effect = "SUPPORT" if support else ("PRESSURE" if attack else "CONTROL")
        sync_to = anchor_gid if gid != anchor_gid and r != "lord" else -1
        specs.append(GroupSpec(
            gid, (u_a, v_a), zone["b"] + theta, w * 1.04, d * 1.10, effect, members,
            normalized=True, sync_to=sync_to, t_effect=60. if support else 30.,
            pace="RUN" if attack and not support else "WALK",
        ))

    result = realize_plan(ParametricPlan(tuple(specs)), own, zone, nav, params=params, strict_groups=True)

    # Canonical trace aligned to observation() slot indices (own occupies 0 .. len(own)-1).
    own_slot = {u.uid: i for i, u in enumerate(own)}
    order_slots = torch.tensor([own_slot[u.uid] for u in roster], dtype=torch.long)
    uid_to_gid = {uid: g.gid for g in result.groups for uid in g.members}
    assign_t = torch.tensor([uid_to_gid[u.uid] for u in roster], dtype=torch.long)
    n_own = len(roster)
    n_g = len(result.groups)
    target = dict(
        order=order_slots,
        unit_mask=torch.ones(n_own, dtype=torch.bool),
        assign=assign_t,
        active=torch.ones(n_g, dtype=torch.bool),
        geom=torch.zeros(n_g, GN.GEOM),
        effect=torch.zeros(n_g, dtype=torch.long),
        pace=torch.zeros(n_g, dtype=torch.long),
        sync=torch.zeros(n_g, dtype=torch.long),
        direct_los_unresolved=torch.tensor(len(result.direct_los_unresolved), dtype=torch.long),
    )
    for g in result.groups:
        x, z, theta, w, d = g.goal
        u_loc, v_loc = zone_uv(x, z, zone)
        angle = (theta - zone["b"] + 180) % 360 - 180
        fw, fd = GN.footprint(g.members, boxes)
        target["geom"][g.gid] = torch.tensor([u_loc, v_loc, angle / 45, w / fw, d / fd, g.t_effect / 180])
        target["effect"][g.gid] = GN.EFFECTS.index(g.effect)
        target["pace"][g.gid] = GN.PACES.index(g.pace)
        target["sync"][g.gid] = g.sync_to + 1
    return mode, target


def targets_v6(labels, device):
    modes, traces = zip(*labels)
    return torch.tensor(modes, device=device), GN.stack_traces(traces, device)


def bc_loss_v6(model, inputs, modes, target, *, label_smoothing: float = 0.05):
    """O(N + G) teacher-forced BC loss for GenericStrategistNetV6 (zero G! permutations)."""
    parent = torch.arange(len(modes), device=modes.device)
    ev = model.evaluate_traces(inputs, parent, modes, target)
    mode_loss = F.cross_entropy(ev["mode_logits"], modes)

    # Factorized pointer assignment CE with label smoothing over valid actions at unforced steps.
    unforced = ev["unforced"]
    if unforced.shape[1] > 0 and bool(unforced.any()):
        z_new = ev["z_new"]
        s_exist = ev["s_exist"]
        ex_mask = ev["exist_mask"]
        can_new = ev["can_new"]
        has_ex = ev["has_exist"]
        chosen_new = ev["chosen_is_new"]
        assign = ev["assign"]

        safe_s = s_exist.masked_fill(~ex_mask, -1e9)
        if not bool(has_ex.all()):
            safe_s = safe_s.clone()
            safe_s[~has_ex, 0] = 0.0
        lp_ex_cond = safe_s.log_softmax(dim=-1)
        lp_new = F.logsigmoid(z_new)
        lp_old = F.logsigmoid(-z_new)

        both = unforced & can_new
        G_lim = s_exist.shape[-1]
        gid_safe = assign.clamp(0, G_lim - 1)

        # Full log-prob of every existing group at each step.
        lp_ex_full = torch.where(both.unsqueeze(-1), lp_old.unsqueeze(-1) + lp_ex_cond, lp_ex_cond)
        lp_ex_sum = (lp_ex_full * ex_mask).sum(dim=-1)
        lp_sum_valid = torch.where(both, lp_ex_sum + lp_new, lp_ex_sum)
        m_valid = ex_mask.sum(dim=-1).to(z_new.dtype) + both.to(z_new.dtype)

        lp_ex_gold = lp_ex_full.gather(-1, gid_safe.unsqueeze(-1)).squeeze(-1)
        lp_gold = torch.where(both & chosen_new, lp_new, lp_ex_gold)

        eps = float(label_smoothing)
        step_nll = -(1.0 - eps) * lp_gold - eps * (lp_sum_valid / m_valid.clamp_min(1.0))
        assign_loss = (step_nll * unforced).sum() / unforced.sum().clamp_min(1)
    else:
        assign_loss = mode_loss.new_zeros(())

    active = target["active"].to(ev["geom"].device).bool()
    n_act = active.sum().clamp_min(1)
    geom_diff = GN.geometry_values(ev["geom"]) - target["geom"].to(ev["geom"].device)
    geom_loss = (geom_diff.square().sum(dim=-1) * active).sum() / n_act

    def ce_masked(logits, label, mask=None):
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        lp = logits.log_softmax(dim=-1)
        nll = -lp.gather(-1, label.to(logits.device)[..., None]).squeeze(-1)
        return (nll * active).sum() / n_act

    intent_loss = (
        ce_masked(ev["effect"], target["effect"])
        + ce_masked(ev["pace"], target["pace"])
        + ce_masked(ev["sync"], target["sync"], ev["links"])
    )
    return mode_loss + assign_loss + 4.0 * geom_loss + intent_loss


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("v6", "v3"), default="v6")
    p.add_argument("--ood-pool", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=.001)
    args = p.parse_args(argv)
    if min(args.n_train, args.n_val) < 4 or min(args.steps, args.batch_size) < 1:
        p.error("Need all four missions and positive step and batch counts")
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    params = shared.v2.load_params()
    train, val = shared.pools(args)

    if args.arch == "v6":
        def dataset_v6(pool):
            scenes = [shared.observable_scene(e, load_nav_map(e["map"])) for e in pool]
            inputs = GN.batch_inputs([GN.observation(*s) for s in scenes], args.device)
            raw_labels = [teacher_v6(s, params) for s in scenes]
            los_unres = sum(int(t["direct_los_unresolved"].item()) > 0 for _, t in raw_labels)
            los_rate = los_unres / max(1, len(raw_labels))
            labels = targets_v6(raw_labels, args.device)
            return scenes, inputs, labels, los_rate

        _, inputs, (modes, target), train_los_rate = dataset_v6(train)
        scenes, held, (val_modes, val_target), val_los_rate = dataset_v6(val)
        print(f"teacher_v6 direct_los_unresolved_rate train={train_los_rate:.3f} val={val_los_rate:.3f}", flush=True)
        model = GN.GenericStrategistNetV6().to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        with torch.no_grad():
            initial = float(bc_loss_v6(model, held, val_modes, val_target))
        best = math.inf
        args.out_dir.mkdir(exist_ok=True, parents=True)
        path = args.out_dir/"bc_best.pt"
        for step in range(1, args.steps+1):
            ids = torch.randint(len(train), (args.batch_size,), device=args.device)
            b_inputs = tuple(x[ids] for x in inputs)
            b_target = {k: v[ids] for k, v in target.items()}
            loss = bc_loss_v6(model, b_inputs, modes[ids], b_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step % 30 == 0 or step == args.steps:
                with torch.no_grad():
                    score = float(bc_loss_v6(model, held, val_modes, val_target))
                print(f"step={step} train_loss={float(loss.detach()):.4f} val_loss={score:.4f}", flush=True)
                if score < best:
                    best = score
                    GN.save_generic_strategist(path, model, dict(step=step, val_loss=score, seed=args.seed))
        if not math.isfinite(best):
            raise RuntimeError("No finite validation loss")
        metrics = evaluate(GN.load_generic_strategist(path, args.device), scenes, params)
        metrics.update(initial_val_loss=initial, best_val_loss=best, arch="v6",
                       teacher_los_unresolved_rate_train=train_los_rate,
                       teacher_los_unresolved_rate_val=val_los_rate)
        print(f"bc_best={path} seconds={time.perf_counter()-start:.1f} {metrics}", flush=True)
        return metrics

    def dataset(pool):
        scenes = [shared.observable_scene(e, load_nav_map(e["map"])) for e in pool]
        inputs = GN.batch_inputs([GN.observation(*s) for s in scenes], args.device)
        labels = targets([teacher(s, params) for s in scenes], args.device)
        return scenes, inputs, labels

    _, inputs, (modes, target, perms) = dataset(train)
    scenes, held, labels = dataset(val)
    model = GN.GenericStrategistNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    with torch.no_grad():
        initial = float(bc_loss(model(*held), *labels))
    best = math.inf
    args.out_dir.mkdir(exist_ok=True, parents=True)
    path = args.out_dir/"bc_best.pt"
    for step in range(1, args.steps+1):
        ids = torch.randint(len(train), (args.batch_size,), device=args.device)
        loss = bc_loss(model(*(x[ids] for x in inputs)), modes[ids], {k: v[ids] for k, v in target.items()}, perms)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 30 == 0 or step == args.steps:
            with torch.no_grad():
                score = float(bc_loss(model(*held), *labels))
            print(f"step={step} train_loss={float(loss.detach()):.4f} val_loss={score:.4f}", flush=True)
            if score < best:
                best = score
                GN.save_generic_strategist(path, model, dict(step=step, val_loss=score, seed=args.seed))
    if not math.isfinite(best):
        raise RuntimeError("No finite validation loss")
    metrics = evaluate(GN.load_generic_strategist(path, args.device), scenes, params)
    metrics.update(initial_val_loss=initial, best_val_loss=best, arch="v3")
    print(f"bc_best={path} seconds={time.perf_counter()-start:.1f} {metrics}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
