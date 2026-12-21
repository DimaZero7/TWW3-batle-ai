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

from net.operative.nav import load_nav_map
from net.strategist import generic_net as GN, train_generic_strat as shared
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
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
    metrics.update(initial_val_loss=initial, best_val_loss=best)
    print(f"bc_best={path} seconds={time.perf_counter()-start:.1f} {metrics}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
