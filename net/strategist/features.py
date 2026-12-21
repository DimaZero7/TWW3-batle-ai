"""Observable deployment inputs shared by training, evaluation and the companion."""
import math
from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class DeployUnit:
    uid: int
    key: str
    start: tuple[float, float]
    width: float | None = None
    role: str | None = None


def visible_enemies(enemies: Iterable[Mapping]) -> list[DeployUnit]:
    """Pre-battle composition is shown unless explicitly hidden. Never read enemy poses or hidden passports."""
    return [DeployUnit(i, unit["key"], (0., 0.))
            for i, unit in enumerate(enemies) if unit.get("vis", unit.get("v", True))]


def scenario_rosters(sides: Mapping) -> tuple[list[DeployUnit], list[DeployUnit]]:
    """Simulator slots put the general first. JSON side keys are strings."""
    sides = {int(k): v for k, v in sides.items()}
    units = sorted(sides[1]["units"], key=lambda u: not u.get("general"))
    own = [DeployUnit(i, u["key"], (u["x"], u["z"]), u.get("width"))
           for i, u in enumerate(units)]
    return own, visible_enemies(sides[2]["units"])


def _bearing_cos_sin(bearing_deg: float) -> tuple[float, float]:
    """Symmetric cos/sin so flip_sides (b -> b + 180°) negates both components bit-for-bit on ALL angles."""
    b = float(bearing_deg) % 360.0
    sign = 1.0
    if b >= 180.0:
        b -= 180.0
        sign = -1.0
    if abs(b) < 1e-12 or abs(b - 180.0) < 1e-12:
        c, s = (1.0, 0.0) if b < 90.0 else (-1.0, 0.0)
    elif abs(b - 90.0) < 1e-12:
        c, s = 0.0, 1.0
    else:
        a = math.radians(b)
        c, s = math.cos(a), math.sin(a)
    return sign * c, sign * s


def zone_uv(x: float, z: float, zone: Mapping) -> tuple[float, float]:
    """Convert world (x, z) into normalized zone-local (u, v) coordinates (invariant under 180° flip_sides)."""
    c, s = _bearing_cos_sin(float(zone["b"]))
    dx = float(x) - float(zone["x"])
    dz = float(z) - float(zone["z"])
    u = 0.5 + (dx * c - dz * s) / float(zone["front"])
    v = 0.5 + (dx * s + dz * c) / float(zone["depth"])
    return u, v


def canonical_roster_order(roster: Iterable[DeployUnit], zone: Mapping, params=None,
                           *, obs=None) -> list[DeployUnit]:
    """Sort own units deterministically by observable features in zone-local (u, v) coordinates.

    When `obs` (output of generic_net.observation) is provided, delegates directly to
    generic_net.canonical_own_order_from_obs so teacher and network share the exact same order.
    Standalone calls use identical quantization (card75/width at 1e-4, local (u, v) at 1e-3) and
    exact quarter-turn trigonometry so flip_sides and FP32 grid inversion agree.
    """
    del params  # width uses raw observable DeployUnit.width / 100 to match observation() bit-for-bit.
    units = list(roster)
    if not units:
        return []
    if obs is not None:
        from net.strategist.generic_net import canonical_own_order_from_obs
        idx, _, _ = canonical_own_order_from_obs(obs[0], obs[1], obs[3], obs[4])
        return [units[i] for i in idx[0].tolist() if i >= 0]

    from net.common.vision_v2 import build_passport_ext

    cards = build_passport_ext([u.key for u in units])["card75"].tolist()

    def sort_key(item):
        u, card = item
        lu, lv = zone_uv(u.start[0], u.start[1], zone)
        w = float(u.width or 0.0) / 100.0
        return (tuple(round(float(x), 4) for x in card), round(w, 4), round(lu, 3), round(lv, 3), u.uid)

    return [u for u, _ in sorted(zip(units, cards), key=sort_key)]
