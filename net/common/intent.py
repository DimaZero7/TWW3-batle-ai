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
D_OP_INTENT = 12
_EFFECT_IDX = {effect: i for i, effect in enumerate(EFFECTS)}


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


def _unwrap_orig_mod(mod):
    while hasattr(mod, "_orig_mod"):
        mod = mod._orig_mod
    return mod


_W2_NZ_CACHE: list = []


def _w2_nonzero_cached(w2) -> bool:
    import weakref
    if w2 is None:
        return False
    if (not w2.requires_grad) and (not torch.is_inference(w2)):
        try:
            ver = int(w2._version)
        except RuntimeError:
            ver = None
        if ver is not None:
            for ref, v_prev, ok_prev in _W2_NZ_CACHE:
                if ref() is w2 and v_prev == ver:
                    return ok_prev
            ok = bool((w2.detach().abs().max() > 0.0).item())
            alive = [(r, v, o) for r, v, o in _W2_NZ_CACHE if r() is not None and r() is not w2]
            alive.append((weakref.ref(w2), ver, ok))
            _W2_NZ_CACHE[:] = alive[-8:]
            return ok
    return bool((w2.detach().abs().max() > 0.0).item())


def effective_coord_has_adapter(op_net, tac_net) -> bool:
    """True iff both OperativeNet2 permits sync/lead AND TacticNet4's intent_adapter.W2 is non-zero."""
    op_raw = _unwrap_orig_mod(op_net)
    tac_raw = _unwrap_orig_mod(tac_net)
    op_ok = bool(getattr(op_raw, "_coord_has_adapter", True))
    adapter = getattr(tac_raw, "intent_adapter", None)
    w2 = getattr(getattr(adapter, "W2", None), "weight", None)
    tac_ok = _w2_nonzero_cached(w2)
    return op_ok and tac_ok


def group_live_centroids(raw, members, fallback_cx, fallback_cz, alive_mask=None):
    """Mean world (x, z) [B, G] (float64) of alive units currently belonging to each group.

    `members`: `[B, G, N]` bool (e.g. `groups.members()`).
    Excludes dead units and non-finite coordinates before summing so `0 * NaN` cannot poison groups.
    Falls back to `(fallback_cx, fallback_cz)` for any group with 0 valid alive members.
    """
    from net.tactic import raw as TR

    dev = fallback_cx.device
    fb_x = fallback_cx.to(device=dev, dtype=torch.float64)
    fb_z = fallback_cz.to(device=dev, dtype=torch.float64)
    if raw is None or raw.shape[1] == 0:
        return fb_x, fb_z
    alive = (raw[..., TR.I["alive"]].to(dev) > 0) if alive_mask is None else alive_mask.to(dev).bool()
    ux = raw[..., TR.I["x"]].to(device=dev, dtype=torch.float64)
    uz = raw[..., TR.I["z"]].to(device=dev, dtype=torch.float64)
    valid = alive & torch.isfinite(ux) & torch.isfinite(uz)
    mask = members.to(dev).bool() & valid.unsqueeze(1)
    cnt = mask.sum(dim=-1).double()
    has = cnt > 0.0
    zero64 = torch.zeros((), dtype=torch.float64, device=dev)
    sum_x = torch.where(mask, ux.unsqueeze(1), zero64).sum(dim=-1)
    sum_z = torch.where(mask, uz.unsqueeze(1), zero64).sum(dim=-1)
    safe_cnt = torch.where(has, cnt, torch.ones_like(cnt))
    ucx = torch.where(has, sum_x / safe_cnt, fb_x)
    ucz = torch.where(has, sum_z / safe_cnt, fb_z)
    return ucx, ucz


def pack_op_intent_static(intents, G: int, *, device=None) -> torch.Tensor:
    """Build GPU-cacheable `[B, G, 12]` FP64 static intent buffer (no `groups.on` or `sec` dependency).

    Slot 5 holds raw `t_effect` (float64); slot 6 holds `1.0` when `0 <= sync_to < G and sync_to != gid`;
    slot 7 holds `float(sync_to)`; slots 9..10 hold world `(goal_x, goal_z)`; slot 11 holds presence flag `1.0`.
    """
    B = len(intents)
    packed_cpu = torch.zeros((B, G, D_OP_INTENT), dtype=torch.float64)
    for b, states in enumerate(intents):
        if not states:
            continue
        for gid, g in states.items():
            if not (0 <= gid < G):
                continue
            packed_cpu[b, gid, _EFFECT_IDX[g.effect]] = 1.0
            packed_cpu[b, gid, 4] = float(g.pace == "RUN")
            packed_cpu[b, gid, 5] = float(g.t_effect)
            p = int(g.sync_to)
            if 0 <= p < G and p != gid:
                packed_cpu[b, gid, 6] = 1.0
                packed_cpu[b, gid, 7] = float(p)
            packed_cpu[b, gid, 9] = float(g.goal[0])
            packed_cpu[b, gid, 10] = float(g.goal[1])
            packed_cpu[b, gid, 11] = 1.0
    return packed_cpu if device is None else packed_cpu.to(device)


def encode_op_intent_features(
    intents, groups, axes, sec, *, unit_cx=None, unit_cz=None, device=None, cached_static=None
) -> torch.Tensor:
    """[B, G, 12] frame-invariant Strategist -> Operative intent tensor.

    Strictly 0.0 for inactive groups or groups absent from `intents[b]`.
    Uses FP64 rotation with exact cardinal trig snapping so 180-degree flips match exactly.
    When `cached_static` (from `pack_op_intent_static`) is supplied, runs 100% on-device with zero host sync.
    """
    B, G = groups.on.shape
    if len(intents) != B:
        raise ValueError(f"Expected len(intents)=={B}, got {len(intents)}")
    work_dev = groups.cx.device
    target_dev = work_dev if device is None else device
    sec_f = float(sec)
    on_b = groups.on.to(device=work_dev).bool()

    if cached_static is not None and cached_static.shape == (B, G, D_OP_INTENT):
        buf = cached_static.to(device=work_dev, dtype=torch.float64)
        has_int = (buf[..., 11] > 0.5) & on_b
        sync_idx = buf[..., 7].long().clamp_min(0)
        has_sync = (buf[..., 6] > 0.5) & on_b & on_b.gather(1, sync_idx)
        cd = ((buf[..., 5] - sec_f) / 180.0).clamp(-1.0, 1.0)
        buf = buf.clone()
        buf[..., 5] = torch.where(has_int, cd, torch.zeros_like(cd))
        buf[..., 6] = torch.where(has_sync, torch.ones_like(cd), torch.zeros_like(cd))
    else:
        on_rows = groups.on.detach().cpu().tolist()
        # Single host tensor packed in float64 (slot 7 carries sync partner index while slots 9..10 hold world goal).
        packed_cpu = torch.zeros((B, G, D_OP_INTENT), dtype=torch.float64)
        for b, states in enumerate(intents):
            if not states:
                continue
            on_r = on_rows[b]
            for gid, g in states.items():
                if not (0 <= gid < G and on_r[gid]):
                    continue
                packed_cpu[b, gid, _EFFECT_IDX[g.effect]] = 1.0
                packed_cpu[b, gid, 4] = float(g.pace == "RUN")
                cd = (float(g.t_effect) - sec_f) / 180.0
                packed_cpu[b, gid, 5] = -1.0 if cd < -1.0 else (1.0 if cd > 1.0 else cd)
                p = int(g.sync_to)
                if 0 <= p < G and p != gid and on_r[p]:
                    packed_cpu[b, gid, 6] = 1.0
                    packed_cpu[b, gid, 7] = float(p)
                packed_cpu[b, gid, 9] = float(g.goal[0])
                packed_cpu[b, gid, 10] = float(g.goal[1])
                packed_cpu[b, gid, 11] = 1.0
        buf = packed_cpu.to(work_dev)
        has_int = buf[..., 11] > 0.5
        has_sync = buf[..., 6] > 0.5
        sync_idx = buf[..., 7].long().clamp_min(0)

    cx_d = groups.cx.double()
    cz_d = groups.cz.double()
    ref_cx = cx_d if unit_cx is None else unit_cx.to(device=work_dev, dtype=torch.float64)
    ref_cz = cz_d if unit_cz is None else unit_cz.to(device=work_dev, dtype=torch.float64)
    heading_mod = torch.remainder(axes.heading.double().to(work_dev), 360.0)
    # Compute trig modulo 180 deg with an explicit half-turn sign so `theta` and `theta + 180` are bit-exact.
    half_turn = heading_mod >= 180.0
    h_base = torch.where(half_turn, heading_mod - 180.0, heading_mod)
    sign_h = torch.where(half_turn, -1.0, 1.0)
    is_0 = (h_base <= 1e-9) | ((180.0 - h_base).abs() <= 1e-9)
    is_90 = (h_base - 90.0).abs() <= 1e-9
    rad = h_base * (math.pi / 180.0)
    cos_b = torch.where(is_0, 1.0, torch.where(is_90, 0.0, torch.cos(rad)))
    sin_b = torch.where(is_0, 0.0, torch.where(is_90, 1.0, torch.sin(rad)))
    cos_h = (cos_b * sign_h).unsqueeze(-1)
    sin_h = (sin_b * sign_h).unsqueeze(-1)

    ps_dx = cx_d.gather(1, sync_idx) - cx_d
    ps_dz = cz_d.gather(1, sync_idx) - cz_d
    sync_s = ps_dx * cos_h - ps_dz * sin_h
    sync_f = ps_dx * sin_h + ps_dz * cos_h

    dg_x = buf[..., 9] - ref_cx
    dg_z = buf[..., 10] - ref_cz
    goal_s = dg_x * cos_h - dg_z * sin_h
    goal_f = dg_x * sin_h + dg_z * cos_h

    zero = torch.zeros((), dtype=torch.float32, device=work_dev)
    out = buf.float()
    out[..., 7] = torch.where(has_sync, (sync_s / 512.0).clamp(-2.0, 2.0).float(), zero)
    out[..., 8] = torch.where(has_sync, (sync_f / 512.0).clamp(-2.0, 2.0).float(), zero)
    out[..., 9] = torch.where(has_int, (goal_s / 512.0).clamp(-2.0, 2.0).float(), zero)
    out[..., 10] = torch.where(has_int, (goal_f / 512.0).clamp(-2.0, 2.0).float(), zero)

    out = torch.where(groups.on.to(device=work_dev).unsqueeze(-1), out, zero)
    if out.device != torch.device(target_dev):
        out = out.to(target_dev)
    return out
