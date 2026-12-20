"""Orders to the game (METHOD.md 'Уровень': the code re-issues an order only when its point has moved past a threshold):
a unit's intended order goes to the game only when it differs from the one last sent there; otherwise the last one is
re-given as it was (the simulator takes an identical order as no new one: battle.py new_order - the same kind, target,
a point within 1 m, the same facing; the leash still sees the attack in force). The same gate in the drills, the
exams, the general battles and the bridge, so 'orders a minute' counts what the game would get, not the decisions.

A new order (against the last one sent): another kind (hold / move / attack / withdraw); another attack target; a move
or withdraw point MOVE_M or more away; a facing given FACE_DEG or more off the one sent (or one given where none was);
a width given WIDTH_M or more off (or one given where none was). A hold stays a hold wherever the unit stands; a facing
or width taken away is no new order (the game keeps the one in force). KEEP sends nothing.

    Gate(B, N, device)        per slot: the last order sent, the counts
    gate.apply(intended, live) -> the orders to give (intended where new, else the last sent); counts new ones
    gate.per_minute(mask)     [B] new orders a unit a minute of its live seconds (mask [B, N]: whose)

The thresholds: MOVE_M - game/vision's 'a new order' (events.ORDER_M, the person's ~1 a minute); FACE_DEG - four of the
game's 64 facing sectors; WIDTH_M - one file. Not yet from a probe: the probe 'a turn
when the course changes' (tmp/critique/method_learn.md V1) will set them.
"""
import torch

from sim import orders as O

MOVE_M = 8.0
FACE_DEG = 22.5
WIDTH_M = 1.0


_ALL_FIELDS = tuple(O.FIELDS)
_MOTION_FIELDS = tuple(f for f in O.FIELDS if f not in ("ability", "cast_target"))


def _angle(a, b):
    return (torch.remainder(a - b + 180.0, 360.0) - 180.0).abs()


def _field(order, name):
    v = getattr(order, name)
    if v is None and name == "hold_fire":
        return torch.zeros_like(order.run, dtype=torch.bool)
    return v


def differs(new, old, move_m=MOVE_M, face_deg=FACE_DEG, width_m=WIDTH_M):
    """[B, N] bool: the order new is another order to the game than old (module doc); new KEEP: False; old KEEP (none
    sent yet): any order is new."""
    k, k0 = new.kind, old.kind
    point = (k == O.MOVE) | (k == O.WITHDRAW)
    moved = point & ((new.x - old.x) ** 2 + (new.z - old.z) ** 2 >= move_m ** 2)
    target = (k == O.ATTACK) & (new.target != old.target)
    f, f0 = new.face, old.face
    turned = (k != O.ATTACK) & (f >= 0) & ((f0 < 0) | (_angle(f, f0) >= face_deg))
    w, w0 = new.width, old.width
    wide = (k != O.ATTACK) & (w >= 0) & ((w0 < 0) | ((w - w0).abs() >= width_m))
    nf = new.hold_fire
    of = old.hold_fire
    if nf is None and of is None:
        return (k != O.KEEP) & ((k0 == O.KEEP) | (k != k0) | target | moved | turned | wide)
    fire = _field(new, "hold_fire").bool() != _field(old, "hold_fire").bool()
    return (k != O.KEEP) & ((k0 == O.KEEP) | (k != k0) | target | moved | turned | wide | fire)


class Gate:
    def __init__(self, B, N, device, move_m=MOVE_M, face_deg=FACE_DEG, width_m=WIDTH_M):
        self.move_m, self.face_deg, self.width_m = move_m, face_deg, width_m
        self.last = O.hold(B, N, device)
        self.last.kind[:] = O.KEEP
        self.prev = self.last.clone()
        z = lambda: torch.zeros((B, N), device=device)          # noqa: E731
        self.sent, self.raw, self.live_s = z(), z(), z()

    def apply(self, intended, live, seconds=1.0, new_mask=None):
        """The orders to give for intended [B, N] (a decision's): new ones as they are, the rest the last sent (KEEP
        stays KEEP); live [B, N] the units counted (alive, standing, ours) for seconds.
        new_mask: optional precomputed differs(intended, self.last, ...) bool mask [B, N]."""
        th = (self.move_m, self.face_deg, self.width_m)
        new = differs(intended, self.last, *th) if new_mask is None else new_mask
        raw_chg = differs(intended, self.prev, *th) & live
        self.raw.add_(raw_chg.float())
        keep = intended.kind == O.KEEP
        new_or_keep = new | keep
        # Skip torch.where on ability/cast_target: the gate caches motion only, presses always pass through.
        vals = {f: torch.where(new_or_keep, _field(intended, f), _field(self.last, f)) for f in _MOTION_FIELDS}
        out = O.Orders(
            kind=vals["kind"], x=vals["x"], z=vals["z"], target=vals["target"], run=vals["run"],
            ability=intended.ability.clone(), cast_target=intended.cast_target.clone(),
            face=vals["face"], width=vals["width"], hold_fire=vals["hold_fire"],
        )
        # Update self.last and self.prev in-place on the common same-dtype, non-aliased fast path;
        # fall back to out-of-place torch.where / clone when dtype differs or storage cross-aliases.
        last = self.last
        prev = self.prev
        new_ptr = new.untyped_storage().data_ptr()
        int_srcs = {f: _field(intended, f) for f in _ALL_FIELDS}
        last_dsts = {f: _field(last, f) for f in _MOTION_FIELDS}
        int_sptrs = {f: t.untyped_storage().data_ptr() for f, t in int_srcs.items()}
        can_inplace_last = True
        for f, dst in last_dsts.items():
            src = int_srcs[f]
            dp = dst.untyped_storage().data_ptr()
            if (f == "hold_fire" and last.hold_fire is None) or src.dtype != dst.dtype or dp == new_ptr:
                can_inplace_last = False
                break
            if any(dp == sp for g, sp in int_sptrs.items() if g != f):
                can_inplace_last = False
                break
        if can_inplace_last:
            for f in _MOTION_FIELDS:
                torch.where(new, int_srcs[f], last_dsts[f], out=last_dsts[f])
        else:
            for f in _MOTION_FIELDS:
                setattr(last, f, torch.where(new, int_srcs[f], last_dsts[f]))
        last.ability.fill_(-1)
        last.cast_target.fill_(-1)
        can_inplace_prev = True
        for f in _ALL_FIELDS:
            dst = getattr(prev, f)
            src = int_srcs[f]
            if dst is None or src.dtype != dst.dtype:
                can_inplace_prev = False
                break
            dp = dst.untyped_storage().data_ptr()
            if any(dp == sp for g, sp in int_sptrs.items() if g != f):
                can_inplace_prev = False
                break
        if can_inplace_prev:
            for f in _ALL_FIELDS:
                getattr(prev, f).copy_(int_srcs[f])
        else:
            for f in _ALL_FIELDS:
                setattr(prev, f, int_srcs[f].clone())
        self.sent.add_((new & live).float())
        self.live_s.add_(live.float(), alpha=seconds)
        return out

    def per_minute(self, mask=None, raw=False):
        """[B] new orders (raw: changes of the intended order, no gate) a unit a minute of its live seconds."""
        c = self.raw if raw else self.sent
        m = torch.ones_like(c, dtype=torch.bool) if mask is None else mask
        return 60.0 * (c * m).sum(1) / (self.live_s * m).sum(1).clamp(min=1e-6)
