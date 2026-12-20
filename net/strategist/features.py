"""Observable deployment inputs shared by training, evaluation and the companion."""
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
