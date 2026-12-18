"""One observable deployment policy for simulation and WH3."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from net.common.intent import EFFECTS, PACES, MissionContext
from net.common.vision_v2 import build_passport_ext
from net.operative.nav import NavMap
from net.strategist.realizer import BOX_GAP_M, GroupSpec, ParametricPlan, realize_plan
from net.tactic import cfg as tactic_cfg
from net.tactic.side import LORD_CARD

MODES, GROUPS, PARAMS = 3, 4, 21
SIGMA = .45


@lru_cache(maxsize=64)
def _grid(nav, zone, bounds):
    x0, x1, z0, z1 = bounds
    dx, dz = (x1-x0)/24, (z1-z0)/24
    t = np.arange(24)+.5
    x, z = np.meshgrid(x0+t*dx, z0+t*dz)
    h = nav.heights_at(x, z)
    gz, gx = np.gradient(h, dz, dx)
    blocked = nav.blocked_mask(x, z, 0)
    forest = nav.ground_class_torch(torch.from_numpy(x), torch.from_numpy(z)).numpy() == 1
    cx, cz, bearing, front, depth = zone
    a = math.radians(bearing)
    c, s = math.cos(a), math.sin(a)
    lat = (x-cx)*c - (z-cz)*s
    fwd = (x-cx)*s + (z-cz)*c
    inside = (abs(lat) <= front/2) & (abs(fwd) <= depth/2)
    # Approximate horizon features only. Exact direct rays belong to realize_plan.
    ahead = nav.heights_at(x+dx*s, z+dz*c)
    far = nav.heights_at(x+2*dx*s, z+2*dz*c)
    layers = (h/100, gx, gz, np.hypot(gx, gz), ~blocked, nav.blocked_mask(x, z, min(dx, dz)/2),
              forest, inside, lat/front, fwd/depth, (far-h)/50, (ahead-.5*(far+h))/10)
    return torch.from_numpy(np.stack(layers).astype(np.float32))


def map_features(nav, zone, context):
    return _grid(nav, tuple(float(zone[k]) for k in ("x", "z", "b", "front", "depth")),
                 context.map_bounds)


def mission(task, attacker, nav, limit=600.0):
    return MissionContext(task, "attacker" if attacker == 1 else "defender", 0., limit, nav.bounds(0))


def observation(own, visible, zone, nav: NavMap, context: MissionContext):
    """Filter hidden enemies before even looking up their passports."""
    units = list(own) + list(visible)
    card = build_passport_ext([u.key for u in units])["card75"]
    geom = torch.tensor([[u.start[0]/512, u.start[1]/512, (u.width or 0.)/100, float(i < len(own))]
                         for i, u in enumerate(units)])
    side = geom[:, -1].bool()
    meta = torch.tensor([float(context.mission_type == "destroy"), float(context.mission_type == "hold"),
                         float(context.side_role == "attacker"), context.time_sec/900,
                         (context.time_limit_sec or 0.)/900, *(v/512 for v in context.map_bounds),
                         sum(context.score_state)], dtype=torch.float32)
    return torch.cat((card, geom), -1), side, ~side, map_features(nav, zone, context), meta


def batch_inputs(rows, device):
    return tuple((nn.utils.rnn.pad_sequence(col, batch_first=True) if i < 3 else torch.stack(col)).to(device)
                 for i, col in enumerate(zip(*rows)))


class GenericStrategistNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.army = nn.Sequential(nn.Linear(79, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cnn = nn.Sequential(nn.Conv2d(12, 24, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(), nn.Flatten())
        self.shared = nn.Sequential(nn.Linear(384+288+10, 192), nn.LayerNorm(192), nn.SiLU())
        self.modes = nn.Linear(192, MODES)
        self.params = nn.Linear(192, MODES*GROUPS*PARAMS)

    def forward(self, units, own, visible_enemy, grid, mission_features):
        h = self.army(units.masked_fill(~(own | visible_enemy).unsqueeze(-1), 0.))

        def pool(mask):
            # Canonical reduction order gives bitwise permutation invariance.
            values = h.masked_fill(~mask.unsqueeze(-1), 0.).sort(1).values
            total = values.sum(1)
            maximum = h.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
            return (total/mask.sum(1, keepdim=True).clamp_min(1),
                    maximum.masked_fill(~mask.any(1, keepdim=True), 0.), total)

        x = self.shared(torch.cat((*pool(own), *pool(visible_enemy), self.cnn(grid), mission_features), 1))
        return self.modes(x), self.params(x).view(-1, MODES, GROUPS, PARAMS)

    @torch.no_grad()
    def propose(self, own, visible, zone, nav, context, params=None):
        args = batch_inputs([observation(own, visible, zone, nav, context)], next(self.parameters()).device)
        logits, means = self(*args)
        return realize_modes(logits[0], means[0], own, zone, nav, params)

    deploy = propose


def decode_plan(values, own, zone):
    """Allocate each role by its learned group proportions, subject to physical capacity."""
    roster = sorted(own, key=lambda u: (u.key, u.start, u.width or 0., u.uid))
    cards = build_passport_ext([u.key for u in roster])["card75"]
    roles = torch.where(cards[:, LORD_CARD] > .5, 2, (cards[:, 28] > .5).long())
    p = values.detach().cpu()
    affinities = p[:, :3].softmax(0).numpy()
    members = [[] for _ in range(GROUPS)]
    capacity = int(tactic_cfg()["max_group"])
    for role in range(3):
        assigned = np.zeros(GROUPS)
        for i in (roles == role).nonzero(as_tuple=True)[0].tolist():
            allowed = [g for g in range(GROUPS) if len(members[g]) < capacity]
            gid = max(allowed, key=lambda g: affinities[g, role]/(1+assigned[g]))
            members[gid].append(roster[i].uid)
            assigned[gid] += 1
    specs = []
    for gid, ids in enumerate(members):
        if not ids:
            continue
        row = p[gid]
        u, v, width, depth, gap, lead = row[[3, 4, 6, 7, 8, 18]].sigmoid().tolist()
        partners = [-1] + [g for g, team in enumerate(members) if team and g != gid]
        specs.append(GroupSpec(
            gid, (u, v), zone["b"]+90*float(row[5].tanh()), width*zone["front"], depth*zone["depth"],
            EFFECTS[int(row[9:13].argmax())], tuple(ids), normalized=True,
            sync_to=max(partners, key=lambda g: float(row[14+g])), t_effect=180*lead,
            pace=PACES[int(row[19:21].argmax())], spacing=BOX_GAP_M+gap*20))
    return ParametricPlan(tuple(specs))


def realize_modes(logits, means, own, zone, nav, params):
    """Greedy feasible mode, same physical rejection and ordering in both runtimes."""
    for mode in logits.argsort(descending=True).tolist():
        try:
            return realize_plan(decode_plan(means[mode], own, zone), own, zone, nav, params=params), mode
        except ValueError:
            continue

    # Preserve the preferred grouping and intent. Retry only physical packing,
    # always through the same wire rounding, terrain, separation and LOS checks.
    groups = decode_plan(means[int(logits.argmax())], own, zone).groups
    for cols in (2, len(groups), 1):
        rows = math.ceil(len(groups)/cols)
        for reverse in (False, True):
            layout = []
            for i, g in enumerate(reversed(groups) if reverse else groups):
                anchor = ((i % cols+.5)/cols, (i//cols+.5)/rows)
                layout.append(replace(g, anchor=anchor, theta=zone["b"], spacing=BOX_GAP_M,
                                      width=zone["front"]/cols, depth=zone["depth"]/rows))
            try:
                return realize_plan(ParametricPlan(tuple(layout)), own, zone, nav, params=params), -1
            except ValueError:
                continue

    from net.cards import passport
    from net.operative.army import roles

    lines = [[], []]
    for unit, role in zip(own, roles(passport.table([u.key for u in own]))):
        ranged = (unit.role or role) in ("art", "sniper", "shooter")
        lines[int(ranged)].append(unit.uid)
    standard = ParametricPlan(tuple(
        GroupSpec(i, (.5, .75 if i == 0 else .25), zone["b"], zone["front"],
                  zone["depth"]/2, "PRESSURE" if i == 0 else "SUPPORT",
                  tuple(ids), normalized=True)
        for i, ids in enumerate(lines) if ids
    ))
    return realize_plan(standard, own, zone, nav, params=params), -2


def save_generic_strategist(path, model, meta):
    torch.save(dict(kind="generic_strategist", net=model.state_dict(), meta=meta), path)


def load_generic_strategist(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["kind"] != "generic_strategist":
        raise ValueError("Expected generic strategist checkpoint")
    model = GenericStrategistNet().to(device)
    model.load_state_dict(data["net"])
    model.meta = data["meta"]
    return model.eval()
