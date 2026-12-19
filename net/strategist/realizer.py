"""One map-space deployment contract for sim and companion. Bearings in degrees from +z."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from net.common.intent import IntentState, canonicalize
from net.operative import cfg as ocfg
from net.operative.nav import NavMap
from net.strategist.deploy import round_bearing
from net.tactic import cfg as tcfg
from sim import geometry, missile, scenario, stealth, terrain
from sim.params import load

BOX_GAP_M = 2.0
# Reserve a centimetre on each side for the bridge's two-decimal wire coordinates.
WIRE_MARGIN = 0.02


@dataclass(frozen=True)
class DeployUnit:
    uid: int
    key: str
    start: tuple[float, float]
    width: float | None = None
    role: str | None = None


@dataclass(frozen=True)
class GroupSpec:
    gid: int
    anchor: tuple[float, float]
    theta: float
    width: float
    depth: float
    effect: str
    members: tuple[int, ...] = ()
    role_filter: str | None = None
    normalized: bool = False  # [0,1] across / forward in the deployment zone
    sync_to: int = -1
    t_effect: float = 0.
    pace: str = "WALK"
    spacing: float = BOX_GAP_M


@dataclass(frozen=True)
class ParametricPlan:
    groups: tuple[GroupSpec, ...]
    # Public engagement point and optional target profile, never a hidden enemy slot.
    engagement: tuple[float, float] | None = None
    target_key: str | None = None


@dataclass(frozen=True)
class Placement:
    uid: int
    gid: int
    x: float
    z: float
    heading: float
    width: float
    front: float
    depth: float
    men: int


@dataclass(frozen=True)
class Deployment:
    places: tuple[Placement, ...]
    groups: tuple[IntentState, ...]
    los_repaired: tuple[int, ...]
    direct_los_unresolved: tuple[int, ...] = ()

    def apply(self, state, uid_to_slot, battle=0):
        """Install the result into the simulator before building the first observation."""
        slots = uid_to_slot
        if set(slots) != {p.uid for p in self.places}:
            raise ValueError("Deployment requires one slot per UID")
        selected = [slots[p.uid] for p in self.places]
        own = ((state.u["side"][battle] == 1) & (state.u["men"][battle] > 0)
               & ~state.u["gone"][battle]).nonzero(as_tuple=True)[0]
        if sorted(selected) != own.tolist():
            raise ValueError("Invalid own deployment slots")
        for p in self.places:
            for field, value in zip(("x", "z", "b", "width", "ox", "oz"),
                                    (p.x, p.z, p.heading, p.width, p.x, p.z)):
                state.u[field][battle, slots[p.uid]] = value
        stealth.refresh_start(state.u, state.cfg, battles=torch.arange(state.B, device=state.device) == battle)


def _rotate(x, z, bearing):
    angle = math.radians(bearing)
    c, s = math.cos(angle), math.sin(angle)
    return x*c + z*s, z*c - x*s


def _wire_position(p, dx, dz):
    """Snap the front-rank teleport, then recover the physical centre used for LOS."""
    heading = p.heading
    sx, sz = _rotate(0., p.depth / 2 if p.men > 1 else 0., heading)
    return replace(p, heading=heading, x=round(p.x+dx+sx, 2)-sx, z=round(p.z+dz+sz, 2)-sz)


def _half(p, bearing):
    a = math.radians(p.heading - bearing)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return (p.front*c + p.depth*s)/2, (p.front*s + p.depth*c)/2


def inside(zone, p):
    s, f = _rotate(p.x-zone["x"], p.z-zone["z"], -zone["b"])
    hs, hf = _half(p, zone["b"])
    return (abs(s)+hs <= zone["front"]/2 - WIRE_MARGIN
            and abs(f)+hf <= zone["depth"]/2 - WIRE_MARGIN)


def _separated(p, q):
    # A separating axis with >= gap is a lower bound on the Euclidean box gap.
    for bearing in (p.heading, q.heading):
        dx, dz = _rotate(p.x-q.x, p.z-q.z, -bearing)
        a, b = _half(p, bearing)
        c, d = _half(q, bearing)
        if max(abs(dx)-a-c, abs(dz)-b-d) >= BOX_GAP_M + WIRE_MARGIN:
            return True
    return False


def _offsets(radius, step):
    yield 0., 0.
    for ring in range(1, math.ceil(radius/step)+1):
        for j in range(-ring, ring):
            for x, z in ((ring, j), (-j, ring), (-ring, -j), (j, -ring)):
                yield x*step, z*step


def _candidate_offsets(batch, radius, zone, placed):
    """Prune impossible translations in vectorized rings. Keep the original search
    order and a full wire margin of slack for rounding. valid() is authoritative.
    """
    yield 0., 0.
    limit = math.ceil(radius/BOX_GAP_M)
    for start in range(1, limit+1, 16):
        rings = np.arange(start, min(start+16, limit+1))
        r = np.repeat(rings, 2*rings)
        j = np.arange(len(r)) - (r*(r-1)-start*(start-1)) - r
        dx = np.stack((r, -j, -r, j), axis=1).ravel()*BOX_GAP_M
        dz = np.stack((j, r, -j, -r), axis=1).ravel()*BOX_GAP_M
        for p in batch:
            s, f = _rotate(p.x+dx-zone["x"], p.z+dz-zone["z"], -zone["b"])
            hs, hf = _half(p, zone["b"])
            keep = (abs(s)+hs <= zone["front"]/2) & (abs(f)+hf <= zone["depth"]/2)
            dx, dz = dx[keep], dz[keep]
            for q in placed.values():
                if not dx.size:
                    break
                clear = np.zeros(dx.size, dtype=bool)
                for angle in (p.heading, q.heading):
                    x, z = _rotate(p.x+dx-q.x, p.z+dz-q.z, -angle)
                    a, b = _half(p, angle)
                    c, d = _half(q, angle)
                    clear |= (abs(x) >= a+c+BOX_GAP_M) | (abs(z) >= b+d+BOX_GAP_M)
                dx, dz = dx[clear], dz[clear]
            if not dx.size:
                break
        yield from zip(dx.tolist(), dz.tolist())


def _layout(spec, team, zone):
    x, z = spec.anchor
    if spec.normalized:
        if not (0 <= x <= 1 and 0 <= z <= 1):
            raise ValueError("Normalized anchors must be in [0,1]")
        x, z = _rotate((x-.5)*zone["front"], (z-.5)*zone["depth"], zone["b"])
        x, z = x + zone["x"], z + zone["z"]
    heading = float(round_bearing(torch.tensor(spec.theta, dtype=torch.float64)))
    gap = max(BOX_GAP_M, spec.spacing) + 2*WIRE_MARGIN
    dx = max(p.front for p in team) + gap
    dz = max(p.depth for p in team) + gap
    n = len(team)
    cols = min(range(1, n+1), key=lambda k: abs(k*dx-spec.width)/spec.width
               + abs(math.ceil(n/k)*dz-spec.depth)/spec.depth)
    centre = sum(i//cols for i in range(n))/n
    for i, p in enumerate(team):
        count = min(cols, n - i//cols*cols)
        sx, sz = _rotate((i%cols-(count-1)/2)*dx, (centre-i//cols)*dz, heading)
        yield replace(p, x=x+sx, z=z+sz, heading=heading, gid=spec.gid)


def _direct_check(st, places, params, engagement):
    """The two exact closure predicates used by missile.clear_shot, without retargeting."""
    u = st.u
    n = len(places)
    for i, p in enumerate(places):
        u["x"][0, i], u["z"][0, i], u["b"][0, i] = p.x, p.z, p.heading
    if engagement is not None:
        u["x"][0, n], u["z"][0, n] = engagement
    else:
        dx = u["range"][0, :n] * torch.sin(torch.deg2rad(u["b"][0, :n]))
        dz = u["range"][0, :n] * torch.cos(torch.deg2rad(u["b"][0, :n]))
        u["x"][0, n:] = u["x"][0, :n] + dx
        u["z"][0, n:] = u["z"][0, :n] + dz
    pw = geometry.pairwise(u, params.sim["formation"]["spacing_m"],
                           rect=bool(params.sim["contact"].get("rect_gap")),
                           melee_depth=geometry.melee_depth(params.sim))
    pw["dh"] = terrain.pair_dh(u)
    target = torch.full_like(u["side"], -1, dtype=torch.long)
    aim = torch.arange(n, 2*n) if engagement is None else n
    direct = u["direct"][0, :n] & (u["range"][0, :n] > 0)
    target[0, :n] = torch.where(direct, aim, -1)
    closed = missile.friend_rays(u, pw, target, params) | terrain.ground_closed(u, pw, target, params)
    return set((closed[0, :n] & direct).nonzero(as_tuple=True)[0].tolist())


_LOS_MAP_IDS = OrderedDict()


def _los_map_id(grid, x0, z0, step):
    data = np.ascontiguousarray(grid, dtype=np.float32)
    key = (data.shape, float(x0), float(z0), float(step), hashlib.sha256(data).digest())
    if key in _LOS_MAP_IDS:
        _LOS_MAP_IDS.move_to_end(key)
        return _LOS_MAP_IDS[key]
    # Only recycle private LOS slots. Evicting just the hash would still grow
    # terrain's host list and its padded device tensor on every new map.
    if len(_LOS_MAP_IDS) < 64:
        mid = terrain.register(data.copy(), x0, z0, step)
    else:
        _, mid = _LOS_MAP_IDS.popitem(last=False)
        terrain._MAPS[mid] = (data.copy(), float(x0), float(z0), float(step))
        terrain.set_frame(mid, x0, x0+(data.shape[1]-1)*step, z0, z0+(data.shape[0]-1)*step)
        terrain._DEV.clear()
    _LOS_MAP_IDS[key] = mid
    return mid


@torch.no_grad()
def realize_plan(plan: ParametricPlan, units, zone, nav: NavMap | None = None, *, params=None) -> Deployment:
    """Own roster only. Reject infeasible plans atomically instead of dropping or duplicating units."""
    params = params or load()
    nav = nav if nav is not None else NavMap(map_half=params.map_half)
    zone = {k: float(zone[k]) for k in ("x", "z", "b", "front", "depth")}
    if (not all(map(math.isfinite, zone.values())) or min(zone["front"], zone["depth"]) <= 0
            or (plan.engagement is not None and not all(map(math.isfinite, plan.engagement)))):
        raise ValueError("Invalid zone or engagement point")
    roster = sorted(units, key=lambda u: (u.start, u.key, u.width or 0., u.uid))
    specs = sorted(plan.groups, key=lambda g: g.gid)
    if any(g.role_filter is not None for g in specs) and any(u.role is None for u in roster):
        from net.cards import passport
        from net.operative.army import roles
        inferred = roles(passport.table([u.key for u in roster]))
        roster = [replace(u, role=role) if u.role is None else u for u, role in zip(roster, inferred)]
    capacity = int(tcfg()["max_group"])
    limit = int(ocfg()["groups"])
    reserved = {g.gid for g in specs}
    if len(reserved) != len(specs) or any(not 0 <= gid < limit for gid in reserved):
        raise ValueError("Duplicate or out-of-range group ID")
    if any(g.sync_to != -1 and g.sync_to not in reserved for g in specs):
        raise ValueError("Unknown synchronization group")
    free = iter(sorted(set(range(limit)) - reserved))
    assigned = {}
    normalized = []
    for spec in specs:
        if not math.isfinite(spec.spacing) or spec.spacing < 0:
            raise ValueError("Invalid spacing")
        if bool(spec.members) == (spec.role_filter is not None):
            raise ValueError("Expected unique gid and exactly one of members or role_filter")
        members = spec.members or tuple(u.uid for u in roster if u.role == spec.role_filter)
        if not members:
            raise ValueError("Empty deployment group")
        for start in range(0, len(members), capacity):
            gid = spec.gid if start == 0 else next(free, None)
            if gid is None:
                raise ValueError("Plan exceeds operative group capacity")
            chunk = members[start:start + capacity]
            normalized.append(replace(spec, gid=gid, members=chunk, role_filter=None))
            assigned[gid] = IntentState(gid, chunk, (*spec.anchor, spec.theta, spec.width, spec.depth),
                                        spec.effect, spec.sync_to, spec.t_effect, spec.pace)
    groups = canonicalize(assigned.values())
    if not roster or sorted(u.uid for u in roster) != sorted(i for g in groups for i in g.members):
        raise ValueError("Plan must partition the own roster")

    # Use simulator spacing, file count and single-entity geometry in both runtimes.
    own = [dict(key=u.key, width=round(u.width or params.static(u.key)["width"], 2), x=0., z=0., b=0.)
           for u in roster]
    targets = [dict(key=plan.target_key or u.key, x=0., z=0., b=180.) for u in roster]
    st = scenario.build([{"sides": {1: {"units": own}, 2: {"units": targets}}}], params)
    front, depth = geometry.dims(st.u, params.sim["formation"]["spacing_m"])
    shapes = [Placement(u.uid, -1, 0., 0., 0., float(st.u["width"][0, i]),
                        float(front[0, i]), float(depth[0, i]), int(st.u["men0"][0, i]))
              for i, u in enumerate(roster)]
    placed = {}

    def valid(p):
        return (inside(zone, p) and all(_separated(p, q) for q in placed.values() if q.uid != p.uid)
                and not nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth))

    def try_place(batch, radius):
        for dx, dz in _candidate_offsets(batch, radius, zone, placed):
            moved = [_wire_position(p, dx, dz) for p in batch]
            if all(map(valid, moved)):
                placed.update((p.uid, p) for p in moved)
                return True
        return False

    for spec in normalized:
        team = [p for p in shapes if p.uid in assigned[spec.gid].members]
        layout = list(_layout(spec, team, zone))
        # Translate the intact formation first. If it cannot fit, use individual offsets.
        if len(layout) > 1 and try_place(layout, max(spec.width, spec.depth)):
            continue
        for p in layout:
            if not try_place([p], math.hypot(zone["front"], zone["depth"])):
                raise ValueError(f"No legal deployment for UID {p.uid}")

    repaired = []
    unresolved = ()
    if bool((st.u["direct"][:, :len(roster)] & (st.u["range"][:, :len(roster)] > 0)).any()):
        if nav.heights is not None:
            nav._los_map = _los_map_id(*nav.heights)
            terrain.set_map(st, nav._los_map)

        def blocked():
            return _direct_check(st, [placed[u.uid] for u in roster], params, plan.engagement)

        pending = blocked()
        while pending:
            # Recheck the whole formation after each move so a repair cannot mask another gun.
            for i in sorted(pending):
                p = placed[roster[i].uid]
                for dx, dz in _offsets(2*max(p.front, p.depth), BOX_GAP_M):
                    q = _wire_position(p, dx, dz)
                    if not valid(q):
                        continue
                    placed[p.uid] = q
                    remaining = blocked()
                    if i not in remaining and remaining < pending:
                        pending = remaining
                        repaired.append(p.uid)
                        break
                    placed[p.uid] = p
                else:
                    continue
                break
            else:
                # Failed trials restored the last legal formation.
                unresolved = tuple(sorted(roster[i].uid for i in pending))
                break

    def realized(g):
        team = [placed[i] for i in g.members]
        centre = tuple(math.fsum(getattr(p, k) for p in team)/len(team) for k in ("x", "z"))
        return replace(g, goal=(*centre, team[0].heading, *g.goal[3:]))

    return Deployment(tuple(placed[u.uid] for u in roster), tuple(map(realized, groups)),
                      tuple(repaired), direct_los_unresolved=unresolved)
