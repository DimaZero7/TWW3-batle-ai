"""Strategic group state. UIDs are join keys only, never numeric network inputs."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from operator import index
from typing import Literal

import torch

EFFECTS = ("CONTROL", "PRESSURE", "SUPPORT", "DISENGAGE")
PACES = ("WALK", "RUN")
D_INTENT = 15


@dataclass(frozen=True)
class MissionContext:
    mission_type: str
    side_role: str
    time_sec: float
    time_limit_sec: float | None
    map_bounds: tuple[float, float, float, float]
    score_state: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "map_bounds", tuple(map(float, self.map_bounds)))
        object.__setattr__(self, "score_state", tuple(map(float, self.score_state)))


@dataclass(frozen=True)
class IntentState:
    gid: int
    members: tuple[int, ...]
    goal: tuple[float, float, float, float, float]
    effect: Literal["CONTROL", "PRESSURE", "SUPPORT", "DISENGAGE"]
    sync_to: int
    t_effect: float
    pace: Literal["WALK", "RUN"]

    def __post_init__(self):
        object.__setattr__(self, "gid", index(self.gid))
        object.__setattr__(self, "sync_to", index(self.sync_to))
        object.__setattr__(self, "members", tuple(sorted(map(index, self.members))))
        object.__setattr__(self, "goal", tuple(map(float, self.goal)))
        object.__setattr__(self, "t_effect", float(self.t_effect))
        if self.gid < 0 or self.sync_to < -1 or self.effect not in EFFECTS or self.pace not in PACES:
            raise ValueError("Invalid group, effect, synchronization or pace")
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError("Each group requires distinct members")
        if (len(self.goal) != 5 or min(self.goal[3:]) <= 0
                or not all(map(math.isfinite, (*self.goal, self.t_effect)))):
            raise ValueError("Invalid goal or effect time")


def canonicalize(groups):
    groups = tuple(sorted(groups, key=lambda g: g.gid))
    members = [uid for g in groups for uid in g.members]
    if len(set(members)) != len(members) or len({g.gid for g in groups}) != len(groups):
        raise ValueError("Duplicate group or unit")
    return groups


def serialize_intents(groups, context: MissionContext | None = None) -> str:
    return json.dumps(dict(groups=[asdict(g) for g in canonicalize(groups)],
                           context=None if context is None else asdict(context)),
                      sort_keys=True, separators=(",", ":"), allow_nan=False)


def encode_intent_features(groups, *, device=None) -> torch.Tensor:
    """[groups, 15] in gid order. Only observable strategic state enters the encoder."""
    rows = []
    for group in canonicalize(groups):
        x, z, theta, width, depth = group.goal
        angle = math.radians(theta)
        rows.append([x/512, z/512, math.sin(angle), math.cos(angle), width/200, depth/100,
                     len(group.members)/20, group.gid/8, group.t_effect/180,
                     -1 if group.sync_to == -1 else group.sync_to/8, float(group.pace == "RUN"),
                     *(float(group.effect == effect) for effect in EFFECTS)])
    return torch.tensor(rows, dtype=torch.float32, device=device).reshape(-1, D_INTENT)
