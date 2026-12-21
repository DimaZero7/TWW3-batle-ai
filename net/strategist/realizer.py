"""One map-space deployment contract for sim and companion. Bearings in degrees from +z."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from net.common.intent import IntentState, canonicalize
from net.operative import cfg as ocfg
from net.operative.nav import NavMap
from net.strategist.deploy import round_bearing
from net.strategist.features import DeployUnit as DeployUnit
from net.tactic import cfg as tcfg
from sim import geometry, missile, scenario, stealth, terrain
from sim.params import load

BOX_GAP_M = 2.0
# Reserve a centimetre on each side for the bridge's two-decimal wire coordinates.
WIRE_MARGIN = 0.02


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
        apply_deployments(state, [(battle, self, uid_to_slot)])


def apply_deployments(state, deployments):
    """Validate all UID partitions before writing. One transfer and refresh per batch."""
    if not deployments:
        return
    u = state.u
    own = ((u["side"] == 1) & (u["men"] > 0) & ~u["gone"]).tolist()
    rows, slots, values = [], [], []
    selected = []
    for battle, plan, mapping in deployments:
        if mapping is None or set(mapping) != {p.uid for p in plan.places}:
            raise ValueError("Deployment requires one slot per UID")
        if sorted(mapping[p.uid] for p in plan.places) != [i for i, on in enumerate(own[battle]) if on]:
            raise ValueError("Invalid own deployment slots")
        selected.append(battle)
        for p in plan.places:
            rows.append(battle)
            slots.append(mapping[p.uid])
            values.append((p.x, p.z, p.heading, p.width))
    if rows:
        index = torch.tensor([rows, slots], device=state.device).unbind()
        x, z, heading, width = u["x"].new_tensor(values).unbind(1)
        for name, value in zip(("x", "z", "b", "width", "ox", "oz"), (x, z, heading, width, x, z)):
            u[name][index] = value
    mask = torch.zeros(state.B, dtype=torch.bool, device=state.device)
    mask[selected] = True
    stealth.refresh_start(u, state.cfg, battles=mask)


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


def _placed_meta(p):
    a = math.radians(p.heading)
    c, s = math.cos(a), math.sin(a)
    ac, abs_s = abs(c), abs(s)
    hx = (p.front * ac + p.depth * abs_s) * 0.5
    hz = (p.front * abs_s + p.depth * ac) * 0.5
    return (p, p.x, p.z, hx, hz, c, s, math.hypot(p.front, p.depth) * 0.5)


def _separated_meta(p, pm, qm):
    """Exact separating-axis test with fast bounding-circle and world-AABB prefilters."""
    q, qx, qz, qhx, qhz, qc, qs, qr = qm
    px, pz, phx, phz, pc, ps, pr = pm
    gap = BOX_GAP_M + WIRE_MARGIN
    dx = px - qx
    dz = pz - qz
    if abs(dx) >= phx + qhx + gap or abs(dz) >= phz + qhz + gap:
        return True
    rad = pr + qr + gap
    if dx * dx + dz * dz >= rad * rad:
        return True
    # Project onto p's axes (dx, dz rotated by -p.heading).
    p_rx = dx * pc - dz * ps
    p_rz = dx * ps + dz * pc
    q_to_p_c = abs(pc * qc + ps * qs)
    q_to_p_s = abs(ps * qc - pc * qs)
    qa = (q.front * q_to_p_c + q.depth * q_to_p_s) * 0.5
    qb = (q.front * q_to_p_s + q.depth * q_to_p_c) * 0.5
    if max(abs(p_rx) - p.front * 0.5 - qa, abs(p_rz) - p.depth * 0.5 - qb) >= gap:
        return True
    # Project onto q's axes.
    q_rx = dx * qc - dz * qs
    q_rz = dx * qs + dz * qc
    pa = (p.front * q_to_p_c + p.depth * q_to_p_s) * 0.5
    pb = (p.front * q_to_p_s + p.depth * q_to_p_c) * 0.5
    return max(abs(q_rx) - pa - q.front * 0.5, abs(q_rz) - pb - q.depth * 0.5) >= gap


def _separated(p, q):
    # A separating axis with >= gap is a lower bound on the Euclidean box gap.
    pm = _placed_meta(p)[1:]
    qm = _placed_meta(q)
    return _separated_meta(p, pm, qm)


def _offsets(radius, step):
    yield 0., 0.
    for ring in range(1, math.ceil(radius/step)+1):
        for j in range(-ring, ring):
            for x, z in ((ring, j), (-j, ring), (-ring, -j), (j, -ring)):
                yield x*step, z*step


def _candidate_offsets(batch, radius, zone, placed, placed_meta=None):
    """Prune impossible translations in vectorized rings. Keep the original search
    order and a full wire margin of slack for rounding. valid() is authoritative.
    """
    yield 0., 0.
    limit = math.ceil(radius/BOX_GAP_M)
    zb = zone["b"]
    zx, zz, zf2, zd2 = zone["x"], zone["z"], zone["front"] / 2, zone["depth"] / 2
    za = math.radians(-zb)
    zc, zs = math.cos(za), math.sin(za)
    if placed_meta is None:
        p_metas = [_placed_meta(q) for q in placed.values()]
    else:
        p_metas = list(placed_meta.values())
    b_info = []
    for p in batch:
        hs, hf = _half(p, zb)
        pa = math.radians(p.heading)
        pc, ps = math.cos(pa), math.sin(pa)
        ac, abs_s = abs(pc), abs(ps)
        phx = (p.front * ac + p.depth * abs_s) * 0.5
        phz = (p.front * abs_s + p.depth * ac) * 0.5
        pr = math.hypot(p.front, p.depth) * 0.5
        b_info.append((p, hs, hf, pc, ps, phx, phz, pr))
    for start in range(1, limit+1, 16):
        ring_hi = min(start + 15, limit)
        max_shift = ring_hi * BOX_GAP_M
        rings = np.arange(start, ring_hi + 1)
        r = np.repeat(rings, 2*rings)
        j = np.arange(len(r)) - (r*(r-1)-start*(start-1)) - r
        dx = np.stack((r, -j, -r, j), axis=1).ravel()*BOX_GAP_M
        dz = np.stack((j, r, -j, -r), axis=1).ravel()*BOX_GAP_M
        for p, hs, hf, pc, ps, phx, phz, pr in b_info:
            rel_x = p.x + dx - zx
            rel_z = p.z + dz - zz
            s = rel_x * zc + rel_z * zs
            f = rel_z * zc - rel_x * zs
            keep = (np.abs(s) + hs <= zf2) & (np.abs(f) + hf <= zd2)
            dx, dz = dx[keep], dz[keep]
            if not dx.size:
                break
            pf2, pd2 = p.front * 0.5, p.depth * 0.5
            for q, qx, qz, qhx, qhz, qc, qs, qr in p_metas:
                # Skip placed units whose world AABB cannot touch any shift in this ring chunk.
                if (abs(p.x - qx) > max_shift + phx + qhx + BOX_GAP_M
                        or abs(p.z - qz) > max_shift + phz + qhz + BOX_GAP_M):
                    continue
                rx = p.x + dx - qx
                rz = p.z + dz - qz
                # Fast world-AABB and bounding-circle prefilters matching _separated_meta.
                rad = pr + qr + BOX_GAP_M
                clear = ((np.abs(rx) >= phx + qhx + BOX_GAP_M)
                         | (np.abs(rz) >= phz + qhz + BOX_GAP_M)
                         | (rx * rx + rz * rz >= rad * rad))
                if clear.all():
                    continue
                q_to_p_c = abs(pc * qc + ps * qs)
                q_to_p_s = abs(ps * qc - pc * qs)
                qa = (q.front * q_to_p_c + q.depth * q_to_p_s) * 0.5
                qb = (q.front * q_to_p_s + q.depth * q_to_p_c) * 0.5
                pa = (p.front * q_to_p_c + p.depth * q_to_p_s) * 0.5
                pb = (p.front * q_to_p_s + p.depth * q_to_p_c) * 0.5
                p_rx = rx * pc - rz * ps
                p_rz = rx * ps + rz * pc
                clear |= (np.abs(p_rx) >= pf2 + qa + BOX_GAP_M) | (np.abs(p_rz) >= pd2 + qb + BOX_GAP_M)
                q_rx = rx * qc - rz * qs
                q_rz = rx * qs + rz * qc
                clear |= (np.abs(q_rx) >= pa + q.front * 0.5 + BOX_GAP_M) | (np.abs(q_rz) >= pb + q.depth * 0.5 + BOX_GAP_M)
                dx, dz = dx[clear], dz[clear]
                if not dx.size:
                    break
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


def _los_map_id(grid, x0, z0, step):
    """Return a local terrain handle accepted by terrain.set_map."""
    return terrain.LocalHeights.from_grid(grid, x0, z0, step)


@torch.no_grad()
def realize_plan(plan: ParametricPlan, units, zone, nav: NavMap | None = None, *, params=None,
                 strict_groups: bool = False) -> Deployment:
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
    if any(g.sync_to == g.gid for g in specs):
        raise ValueError("Group cannot synchronize with itself")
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
        if strict_groups and len(members) > capacity:
            raise ValueError(f"Group {spec.gid} exceeds max_group capacity {capacity}")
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
    shape_by_uid = {p.uid: p for p in shapes}
    placed = {}
    placed_meta = {}

    def valid(p):
        if not inside(zone, p):
            return False
        pm = _placed_meta(p)[1:]
        for uid, qm in placed_meta.items():
            if uid != p.uid and not _separated_meta(p, pm, qm):
                return False
        return not nav.formation_blocked(p.x, p.z, p.heading, p.front, p.depth)

    def try_place(batch, radius):
        for dx, dz in _candidate_offsets(batch, radius, zone, placed, placed_meta):
            moved = [_wire_position(p, dx, dz) for p in batch]
            if all(map(valid, moved)):
                for p in moved:
                    placed[p.uid] = p
                    placed_meta[p.uid] = _placed_meta(p)
                return True
        return False

    # Pack largest groups first only when strict_groups=True (v6) to keep legacy v3/v5 bit-exact.
    # Always lay out members in spec.members order (never UID-sorted IntentState.members).
    if strict_groups:
        pack_order = sorted(
            normalized,
            key=lambda spec: (-sum(shape_by_uid[uid].front * shape_by_uid[uid].depth
                                   for uid in spec.members), spec.gid),
        )
    else:
        pack_order = normalized
    for spec in pack_order:
        if strict_groups:
            team = [shape_by_uid[uid] for uid in spec.members]
        else:
            members = assigned[spec.gid].members
            team = [p for p in shapes if p.uid in members]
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
                pm_old = placed_meta[p.uid]
                for dx, dz in _offsets(2*max(p.front, p.depth), BOX_GAP_M):
                    q = _wire_position(p, dx, dz)
                    if not valid(q):
                        continue
                    placed[p.uid] = q
                    placed_meta[p.uid] = _placed_meta(q)
                    remaining = blocked()
                    if i not in remaining and remaining < pending:
                        pending = remaining
                        repaired.append(p.uid)
                        break
                    placed[p.uid] = p
                    placed_meta[p.uid] = pm_old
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
