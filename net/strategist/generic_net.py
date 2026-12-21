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
from net.operative.army import roles
from sim import geometry, scenario
from sim.params import load

MODES, GROUPS, ROLES = 3, 6, 5
# Six Gaussian coordinates per group, all other decisions are categorical.
GEOM = 6


def sizes_for(n_groups: int = GROUPS):
    return (GEOM, ROLES, len(EFFECTS), len(PACES), int(n_groups) + 1)


SIZES = sizes_for(GROUPS)
SIGMA = .25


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
    """Encode the prefiltered roster from features.visible_enemies."""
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
    def __init__(self, n_groups: int = GROUPS):
        super().__init__()
        self.n_groups = int(n_groups)
        self.sizes = sizes_for(self.n_groups)
        self.army = nn.Sequential(nn.Linear(79, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cnn = nn.Sequential(nn.Conv2d(12, 24, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(), nn.Flatten())
        self.shared = nn.Sequential(nn.Linear(384+288+10, 192), nn.LayerNorm(192), nn.SiLU())
        self.modes = nn.Linear(192, MODES)
        self.heads = nn.ModuleDict({name: nn.Linear(192, MODES*self.n_groups*n)
                                    for name, n in zip(("geom", "assign", "effect", "pace", "sync"), self.sizes)})
        with torch.no_grad():
            self.heads["effect"].bias.view(-1, len(EFFECTS))[:, -1] = -2.
            self.heads["sync"].bias.view(-1, self.n_groups+1)[:, 0] = 1.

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
        return self.modes(x), torch.cat([head(x).view(-1, MODES, self.n_groups, n)
                                         for head, n in zip(self.heads.values(), self.sizes)], -1)

    @torch.no_grad()
    def propose(self, own, visible, zone, nav, context, params=None):
        args = batch_inputs([observation(own, visible, zone, nav, context)], next(self.parameters()).device)
        logits, means = self(*args)
        return realize_modes(logits[0], means[0], own, zone, nav, params)

    deploy = propose


def roster_info(own, params=None):
    """Match the realizer's simulator boxes, including engines and single entities."""
    params = params or load()
    roster = sorted(own, key=lambda u: (u.key, u.start, u.width or 0., u.uid))
    cards = build_passport_ext([u.key for u in roster])["card75"].numpy()
    role_ids = {"line": 0, "anti": 0, "shooter": 1, "art": 1, "sniper": 1, "fast": 2, "lord": 3}
    ids = [4 if role_ids[r] == 1 and c[66] > .5 else role_ids[r]
           for r, c in zip(roles(cards), cards)]
    units = [dict(key=u.key, width=round(u.width or params.static(u.key)["width"], 2),
                  x=0., z=0., b=0.) for u in roster]
    st = scenario.build([{"sides": {1: {"units": units}, 2: {"units": [dict(units[0])]}}}], params)
    front, depth = geometry.dims(st.u, params.sim["formation"]["spacing_m"])
    boxes = {u.uid: (float(front[0, i]), float(depth[0, i])) for i, u in enumerate(roster)}
    return roster, torch.tensor(ids), boxes


def footprint(members, boxes):
    # One rank at the realizer's uniform file pitch, no empty outer gap.
    w, d = zip(*(boxes[i] for i in members))
    return max(w)*len(w) + BOX_GAP_M*(len(w)-1), max(d)


def geometry_values(raw):
    u, v, angle, width, depth, time = raw.unbind(-1)
    return torch.stack((u.sigmoid(), v.sigmoid(), angle.tanh(),
                        .85+1.35*(width-1.6).sigmoid(), .85+1.35*(depth-1.6).sigmoid(),
                        time.sigmoid()), -1)


def group_soft_cap(n_groups: int, capacity: int) -> int:
    """Cap groups at 5 when n_groups >= 6 so greedy draw_plan splits melee into <=5-unit wings."""
    return min(5, capacity) if int(n_groups) >= 6 else capacity


def draw_plan(values, info, zone, sample=False):
    """Return a plan and its complete conditional action trace for replay on the GPU."""
    roster, role, boxes = info
    n_groups = int(values.shape[-2])
    sizes = sizes_for(n_groups)
    if values.shape[-1] != sum(sizes):
        raise ValueError(f"Expected last dim {sum(sizes)} for n_groups={n_groups}, got {values.shape[-1]}")
    geom, assign, effect, pace, sync = values.detach().cpu().split(sizes, -1)

    def choose(scores):
        if sample:
            scores = scores - torch.empty_like(scores).exponential_().log()
        return scores.argmax(-1)

    capacity = int(tactic_cfg()["max_group"])
    soft_cap = group_soft_cap(n_groups, capacity)
    counts = torch.zeros(n_groups, dtype=torch.long)
    teams = [[] for _ in range(n_groups)]
    masks, choices = [], []
    for unit, scores in zip(roster, assign.T[role]):
        allowed = counts < soft_cap
        if not allowed.any():
            allowed = counts < capacity
        if not allowed.any():
            raise ValueError("Roster exceeds group capacity")
        gid = int(choose(scores.masked_fill(~allowed, -torch.inf)))
        counts[gid] += 1
        teams[gid].append(unit.uid)
        masks.append(allowed)
        choices.append(gid)
    active = counts > 0
    links = nn.functional.pad(active[None] & ~torch.eye(n_groups, dtype=torch.bool), (1, 0), value=True)
    pointer = choose(sync.masked_fill(~links, -torch.inf))
    effects, paces = choose(effect), choose(pace)
    if sample:
        geom = geom + SIGMA*torch.randn_like(geom)
    specs = []
    for gid, (u, v, angle, width, depth, lead) in enumerate(geometry_values(geom).tolist()):
        members = tuple(teams[gid])
        if members:
            w, d = footprint(members, boxes)
            specs.append(GroupSpec(gid, (u, v), zone["b"]+45*angle, w*width, d*depth,
                                   EFFECTS[effects[gid]], members, normalized=True,
                                   sync_to=int(pointer[gid])-1, t_effect=180*lead, pace=PACES[paces[gid]]))
    return ParametricPlan(tuple(specs)), dict(geom=geom, role=role, allowed=torch.stack(masks),
                                             assign=torch.tensor(choices), active=active, links=links,
                                             effect=effects, pace=paces, sync=pointer)


def decode_plan(values, own, zone, params=None):
    return draw_plan(values, roster_info(own, params), zone)[0]


def stack_traces(traces, device):
    return {key: nn.utils.rnn.pad_sequence([t[key] for t in traces], batch_first=True).to(device)
            for key in traces[0]}


def action_stats(output, reference, parent, modes, trace):
    """Latent proposal log score and conditional KL at the visited decision prefixes."""
    logits, heads = output
    old_logits, old_heads = reference
    row = torch.arange(len(parent), device=parent.device)

    def categorical(x, y, choice, mask=None):
        if mask is not None:
            x, y = (v.masked_fill(~mask, -1e9) for v in (x, y))
        p, q = x.log_softmax(-1), y.log_softmax(-1)
        return p.gather(-1, choice[..., None]).squeeze(-1), (p.exp()*(p-q)).sum(-1)

    score, kl = categorical(logits[parent], old_logits[parent], modes)
    sizes = sizes_for(int(heads.shape[-2]))
    cur, old = [x[parent, modes].split(sizes, -1) for x in (heads, old_heads)]
    active = trace["active"]
    score = score - .5*((cur[0]-trace["geom"])/SIGMA).square().sum(-1).mul(active).sum(-1)
    kl = kl + .5*((cur[0]-old[0])/SIGMA).square().sum(-1).mul(active).sum(-1)
    for i, key in enumerate(("assign", "effect", "pace", "sync"), 1):
        a, b = cur[i], old[i]
        mask, used = None, active
        if key == "assign":
            a, b = (x.transpose(1, 2)[row[:, None], trace["role"]] for x in (a, b))
            mask = trace["allowed"]
            used = mask.any(-1)
        elif key == "sync":
            mask = trace["links"]
        lp, div = categorical(a, b, trace[key], mask)
        score, kl = score+(lp*used).sum(-1), kl+(div*used).sum(-1)
    return score, kl


def realize_modes(logits, means, own, zone, nav, params, info=None):
    info = info or roster_info(own, params)
    for mode in logits.argsort(descending=True).tolist():
        proposal = draw_plan(means[mode], info, zone)[0]
        try:
            return realize_plan(proposal, own, zone, nav, params=params), mode
        except ValueError:
            continue
    groups = draw_plan(means[int(logits.argmax())], info, zone)[0].groups
    for cols in (2, len(groups), 1):
        rows = math.ceil(len(groups)/cols)
        for reverse in (False, True):
            layout = []
            for i, g in enumerate(reversed(groups) if reverse else groups):
                anchor = ((i % cols+.5)/cols, (i//cols+.5)/rows)
                layout.append(replace(g, anchor=anchor, theta=zone["b"]))
            try:
                return realize_plan(ParametricPlan(tuple(layout)), own, zone, nav, params=params), -1
            except ValueError:
                continue
    raise ValueError("No feasible deployment in any mode or packing")


def save_generic_strategist(path, model, meta):
    n_groups = int(model.n_groups)
    torch.save(dict(kind="generic_strategist", arch_version="v3", n_groups=n_groups, net=model.state_dict(),
                    meta=dict(meta, arch_version="v3", n_groups=n_groups)), path)


def load_generic_strategist(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["kind"] != "generic_strategist" or data.get("arch_version") != "v3":
        raise ValueError("Expected generic strategist v3 checkpoint")
    meta = dict(data["meta"])
    n_groups = data.get("n_groups", meta.get("n_groups"))
    if n_groups is None:
        geom_bias = data["net"]["heads.geom.bias"]
        sync_bias = data["net"]["heads.sync.bias"]
        n_groups = int(geom_bias.numel() // (MODES * GEOM))
        if sync_bias.numel() != MODES * n_groups * (n_groups + 1):
            raise ValueError(f"Inconsistent strategist head shapes: geom={geom_bias.numel()}, sync={sync_bias.numel()}")
    n_groups = int(n_groups)
    model = GenericStrategistNet(n_groups=n_groups).to(device)
    model.load_state_dict(data["net"])
    meta.setdefault("n_groups", n_groups)
    model.meta = meta
    return model.eval()
