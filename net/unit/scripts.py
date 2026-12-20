"""The unit level - a script, no network (METHOD.md 'Уровень', «Личный уровень — без сети»): the tactician's order to a
unit (a skill, its frame, its main target, the pace) is carried out by the script below, every second, in the unit
level's place (operative/lower.Units: the same latency, the order gate net/common/reissue.py, the leash). Whether to
start a skill, for whom and where is not its business; inside a skill it goes from phase to phase by facts only - in
the frame, in melee, the target within X m, the target routing or unseen. It reads only the input's columns of the
contract (net/unit/view.RAW: what the bridge gives as unit_input.game_raw), never the simulator's own state.

The skills of stage 0 (SKILLS; design/unit, METHOD.md table):
    hold      to the frame's centre (a run beyond RUN_M, the order's pace first) facing the frame's course; there
              (within the gate's MOVE_M, facing within its FACE_DEG) settled: a HOLD where it stands with no facing,
              kept while it is in the frame
    counter   'meet': hold; out of melee, the main target or else the nearest seen standing enemy coming at the unit
              (Facts.coming) within the counter's reach (CHARGE_M + its run x LEAD_S, edge to edge: ~35 m) - attack it
              at a run (the charge on the last metres), kept on that target while it stands, is seen and is within
              KEEP_M (no switch to a nearer one, no drop at the reach's edge); in melee no attack of its own (the
              reflexes strike / melee_still); its fight over out of the frame - a HOLD where it stands (not back to the
              frame: the same health, 0.10 fewer orders a unit-minute, tmp/tactic_slice/v2/stage1c). Not memorised:
              a frame moved while the unit holds out of it is not followed (the tactician's 'hold' brings it back)
    attack    attack the main target (a run unless the pace is slow) while it stands and is seen; then stand where it is.
              With the order's approach the target's left / right (drill T0-2, tmp/drill2/design_merged.md; order
              'approach', 'age' - s since the order; config tactic.json orders.side) first WALK: a MOVE at a run to P =
              the target's centre + side x (its front / 2 + off_m + our depth / 2) across its facing, from its raw
              columns each second (sent again only when P moved reissue.MOVE_M from the point sent and side.reissue_s
              passed since that MOVE), facing the target; the order's first second out of melee always walks; then
              the attack above (CHARGE) once within near_m of P or walk_max_s after the order - or at once, for good
              (FALLBACK), when no other standing unit of our side is in melee within STICK_M of the target, the target
              turned its front sector over the side P was on at the order's birth (the level's face0), or (side.cancel_comer, off: the game's probe) another standing seen
              enemy's centre is within cancel_clear_m of the way left (seen always: Unit.comer); an attack on the target already given is kept (one way: the order
              in force 'last' is the only memory). Unit.trace [B, N] - the PHASES code of each unit this second
              (game/probe/unit_probe.py side2r measured this walk: P 35 m off, 8 m, 30 s)
    withdraw  out of the frame: break off and go to its centre (WITHDRAW: a run), facing its course, no strike on the
              way; in the frame: hold (the game's price - 24 s with no blow, struck in the back - is paid once: the
              WITHDRAW is one order to the game, never flipped to a strike and back; a push out of the frame up to
              WD_SLACK_M after it came does not start it again)
The reflexes (REFLEXES, a short list with their mechanics):
    strike    in melee, strike the one touching (the nearest standing seen enemy in melee whose formation is within
              TOUCH_M of ours; the one it already attacks first while within STICK_M - its own order in force): ATTACK
              it. Not over 'attack' while the main target stands and is seen, not over
              'withdraw' out of the frame. The mechanic: a unit fights back under any order, but its order decides
              whom it strikes (sim.json contact.fresh_why: an order given in melee - another kind or target - and it
              strikes the others 0 HP for 24 s).
    melee_still  under hold / counter, in melee (its m column) with nobody touching it - a HOLD where it stands, no
              facing: a MOVE to a point 10 m off or a facing given in melee is a leave (sim.json contact.fresh_why,
              move_melee_leave, face_breakoff: 24 s with no blow, struck in the back).
    taken     under hold / counter, out of its frame and out of melee: a seen standing enemy's centre within TAKEN_M
              of the frame (the enemy holds it) - a HOLD where it stands facing that enemy: it does not walk into the
              enemy alone (a wider rule - an enemy within 60 m of a frame no own unit covers - stopped U2's unit short
              of its frame: in the frame at contact 0.33, met head-on 0.53) (game/manual.md §3: the game's AI sends its units into the line one by one - the punished
              stupidity). The cause of 'straight' (the script without it) trading worse than 'stand' in the general
              battles (tmp/u2/razbor2.md: battles 84, 10, 233 seen - a unit routed, rallied 100-200 m back and walked
              alone 500-1300 m back into its frame, into the enemy that broke it, and broke again).
    turn      (on; Unit(turn=False) without it) out of melee, standing in its frame under hold (counter's charge faces
              the one coming itself): the
              nearest seen standing enemy coming at it (its velocity towards us over APPROACH_MS; one in melee, whose
              velocity column is 0 by the bridge's rule: moving with us in its front - Facts.coming) within the turn's
              reach (CHARGE_M + its run x TURN_S) and off our front by more than FRONT_DEG - face it (a HOLD facing
              it): the brace and the stand-first strike work only for the front (game/manual.md 'Упор'; sim.json
              contact.front_deg).

A player: intend(raw, order, own) -> Orders [B, N] (KEEP for the slots not own); raw [B, N, len(view.RAW)] the input's
columns now; order {skill [B, N] long (SKILLS), area {x, z, b, front, depth} [B, N], target [B, N] long (-1 none),
pace [B, N] long (net.PACE_*)}.
    Unit()        the script (any skill)
    Stand()       the default ('hold'): stand where the unit is, no facing given; the strike reflex
    Random()      the bad one (run2's flaw in the game: a new course every second): hold with a facing at random
"""
import math

import torch

from sim import geometry
from sim import orders as O
from net.common import reissue
from net.unit import decode as Dc
from net.unit import net as Nt
from net.unit import view as V

SKILLS = ("hold", "counter", "attack", "withdraw")
HOLD, COUNTER, ATTACK, WITHDRAW = range(len(SKILLS))
REFLEXES = ("strike", "melee_still", "taken", "turn")

RUN_M = 40.0          # m to the frame's centre beyond which a hold runs (pace 'any')
# the edge gap of two formations in melee: the fronts part 1.1-1.4 m at contact, 3.0 m later (sim.json melee.wave_why,
# the wave probe), + 1 m of the sim's push (from the simulator, not checked in the game)
TOUCH_M = 4.0
# the counter's reach: the enemy's charge distance (the database's charge_distance_commence_run, 30 m for infantry) +
# its run x LEAD_S. The game (game/probe/evidence/counter_game.json, 13.11: swordsmen against running clanrats, the
# trade of 30 s): the attack ordered at a front-to-front gap of 17 / 26 / 37 m +0.038 / +0.047 / +0.032, at 46 m
# +0.026, at 68 m +0.017, at contact -0.014, never -0.067 - the plateau is 17-37 m, so the order goes at ~35 m and
# the unit stays in its line till then (spearmen gain nothing from it over an attack at contact: whom to give the
# skill is the tactician's business)
CHARGE_M = 30.0
LEAD_S = 1.0
# the turn's reach: CHARGE_M + its run x TURN_S - the time a standing unit needs to face about (the game, the reissue
# probe game/probe/evidence/reissue_game.json: a turn of 11-22.5 deg costs 7-8 s with no brace; the simulator's
# turn.face_delay 3.9 s) is ~35 m of an infantry run, + the charge distance: the turn is over before the contact
TURN_S = 4.0
# a counter's attack in force is kept while its target is within this edge gap: the game's counter probe still gains at
# its farthest lane (counter_game.json c60, the order at a measured 64-67 m: swordsmen +0.016 over 30 s against -0.069
# standing, sim/evidence/counter/spec.md) - the plateau's far end as the plan laid it; beyond, nothing is measured
KEEP_M = 60.0
STICK_M = 8.0         # the strike keeps its target while within this edge gap (TOUCH_M + a pushed rank's depth)
FRONT_DEG = 45.0      # our front sector (sim.json contact.front_deg: the sector a contact is labelled front by)
APPROACH_MS = 0.5     # 'coming at us': its velocity towards us over this (m/s; a walk is 1-1.5)
WD_SLACK_M = 20.0     # (doc: withdraw) a push this far out of the frame after the withdraw keeps it over
TAKEN_M = 10.0        # (doc: taken) an enemy centre this far out of the frame still holds it (the melee's push)


def _c(raw, k):
    return raw[..., V.I[k]]


class Facts:
    """The facts the script goes by, from the input's columns only (module doc)."""

    def __init__(self, raw, gap=None):
        self.raw = raw
        side, alive = _c(raw, "side"), _c(raw, "alive") > 0
        self.alive = alive
        self.standing = alive & (_c(raw, "r") <= 0)
        self.routing = alive & (_c(raw, "r") > 0) & (_c(raw, "s") <= 0)
        self.melee = _c(raw, "m") > 0
        self.enemy = (side[:, :, None] != side[:, None, :]) & (side[:, None, :] > 0)          # [B, i, j]
        self.seen = (_c(raw, "vis") > 0)[:, None, :] | ~self.enemy
        if gap is None:
            from net.tactic import raw as TR
            gap = TR.get_cached_rect_gap(raw)
        if gap is None:
            gap = geometry.rect_gap(_c(raw, "x"), _c(raw, "z"), _c(raw, "b"), _c(raw, "front"), _c(raw, "depth"))
        self.gap = gap
        self.foe = self.enemy & self.standing[:, None, :] & self.seen                         # standing, seen enemies
        self.foe_chase = self.enemy & self.routing[:, None, :] & self.seen                    # routing, non-shattered, seen enemies

    def nearest(self, ok):
        """[B, N] the nearest j (by the edge gap) where ok [B, i, j], -1 none."""
        g = torch.where(ok, self.gap, torch.full_like(self.gap, float("inf")))
        j = g.argmin(2)
        return torch.where(ok.any(2), j, torch.full_like(j, -1))

    def touching(self):
        """[B, N] the one touching each unit (module doc: strike), -1 none."""
        ok = self.foe & self.melee[:, :, None] & self.melee[:, None, :] & (self.gap <= TOUCH_M)
        return self.nearest(ok)

    def strike(self, last=None):
        """[B, N] whom the strike reflex attacks (-1 none): the one it already attacks (last: its order in force) while
        that one stands, is seen, fights and is within STICK_M - the same attack again is no new order, another target
        in melee costs 24 s of blows on the others (sim.json contact.fresh_why); else the one touching."""
        j = self.touching()
        if last is None:
            return j
        lt = torch.where(last.kind == O.ATTACK, last.target, torch.full_like(last.target, -1))
        fights = self.melee & self.melee.gather(1, lt.clamp(min=0))
        stick = self.valid(lt) & fights & (self.gap_to(lt) <= STICK_M)
        return torch.where(stick, lt, j)

    def valid(self, t):
        """[B, N] the slot t stands and is seen (an enemy)."""
        tc = t.clamp(min=0)
        ok = self.foe.gather(2, tc[:, :, None])[:, :, 0]
        return (t >= 0) & ok

    def valid_chase(self, t):
        """[B, N] the slot t is a routing, non-shattered, alive, seen enemy (TP-1 chase-off)."""
        tc = t.clamp(min=0)
        ok = self.foe_chase.gather(2, tc[:, :, None])[:, :, 0]
        return (t >= 0) & ok

    def gap_to(self, t):
        return self.gap.gather(2, t.clamp(min=0)[:, :, None])[:, :, 0]

    def reach(self, t, lead_s=LEAD_S):
        """[B, N] the reach of enemy t: its charge distance + its run x lead_s (module doc: counter, turn)."""
        return CHARGE_M + _c(self.raw, "run").gather(1, t.clamp(min=0)) * lead_s

    def bearing(self, t):
        """[B, N] the world bearing from each unit to slot t, degrees 0..360."""
        x, z = _c(self.raw, "x"), _c(self.raw, "z")
        tc = t.clamp(min=0)
        return torch.remainder(torch.rad2deg(torch.atan2(x.gather(1, tc) - x, z.gather(1, tc) - z)), 360.0)

    def off_front(self, t):
        return (torch.remainder(self.bearing(t) - _c(self.raw, "b") + 180.0, 360.0) - 180.0).abs()

    def coming(self, t):
        """[B, N] enemy t comes at the unit: its velocity towards us over APPROACH_MS; or, where its velocity column says
        nothing - 0 by the bridge's rule for a unit in melee in both snapshots (view.shift_velocity: the centre of a
        formation in melee jitters) - it moves (its mv, the game's is_moving) in melee and has us in its front sector
        (FRONT_DEG of its facing: a unit walks along its facing). Mostly a pursuer or a unit sliding off a fight at a run
        (tmp/unit_vel: 92 % of the turns the shift column lost; the game's records: in melee with mv in both seconds the
        centre moves 2.2 m/s by the median, without mv 0.45)."""
        raw = self.raw
        tc = t.clamp(min=0)
        x, z = _c(raw, "x"), _c(raw, "z")
        wx, wz = x - x.gather(1, tc), z - z.gather(1, tc)
        n = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
        vx, vz = _c(raw, "vx").gather(1, tc), _c(raw, "vz").gather(1, tc)
        v = (vx * wx + vz * wz) / n
        g = lambda k: _c(raw, k).gather(1, tc)                                       # noqa: E731
        unread = (vx == 0) & (vz == 0) & (g("m") > 0) & (g("mv") > 0)
        to_us = torch.rad2deg(torch.atan2(wx, wz))
        faces = (torch.remainder(to_us - g("b") + 180.0, 360.0) - 180.0).abs() <= FRONT_DEG
        return (v > APPROACH_MS) | (unread & faces)

    def comes(self):
        """[B, i, j] coming(j) of each unit i for every slot j (the same rule; mask the enemies yourself)."""
        raw = self.raw
        x, z = _c(raw, "x"), _c(raw, "z")
        wx, wz = x[:, :, None] - x[:, None, :], z[:, :, None] - z[:, None, :]                # from j to i
        n = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
        vx, vz = _c(raw, "vx")[:, None, :], _c(raw, "vz")[:, None, :]
        v = (vx * wx + vz * wz) / n
        unread = (vx == 0) & (vz == 0) & (_c(raw, "m") > 0)[:, None, :] & (_c(raw, "mv") > 0)[:, None, :]
        to_us = torch.rad2deg(torch.atan2(wx, wz))
        faces = (torch.remainder(to_us - _c(raw, "b")[:, None, :] + 180.0, 360.0) - 180.0).abs() <= FRONT_DEG
        return (v > APPROACH_MS) | (unread & faces)


def _keep(raw):
    B, N = raw.shape[:2]
    o = O.hold(B, N, raw.device)
    o.kind[:] = O.KEEP
    return o


_UNIT_ARANGE_CACHE = {}
_UNIT_EYE_CACHE = {}
_COMPILED_UNIT = {}


def _u_arange_cached(n, device):
    key = (device, n)
    t = _UNIT_ARANGE_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.arange(n, device=device)
        _UNIT_ARANGE_CACHE[key] = t
    return t


def _u_eye_cached(n, device):
    key = (device, n)
    t = _UNIT_EYE_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.eye(n, dtype=torch.bool, device=device)[None]
        _UNIT_EYE_CACHE[key] = t
    return t


def _set(o, m, kind, x=None, z=None, target=None, run=None, face=None):
    """o's fields where m [B, N] set to these (None: leave; scalars broadcast)."""
    o.kind = torch.where(m, kind, o.kind)
    for f, v in (("x", x), ("z", z), ("target", target), ("run", run), ("face", face)):
        if v is not None:
            ref = getattr(o, f)
            if torch.is_tensor(v):
                setattr(o, f, torch.where(m, v.to(ref.dtype), ref))
            else:
                setattr(o, f, torch.where(m, v, ref))
    return o


_PH_NONE = 0
_PH_WALK = 1
_PH_ARRIVED = 2
_PH_TIMEOUT = 3
_PH_FB_ANVIL = 4
_PH_FB_TURNED = 5
_PH_FB_COMER = 6
_PH_FB_INVALID = 7
_PH_ATTACKING = 8


def _intend_core(
    turn, taken, idle_face_infantry, no_shooter_stack, shooter_calm, wave1_retreat_safe,
    off_m, near_m, cancel_clear_m, walk_max_s, reissue_s, cancel_comer,
    run_flank_inline,
    raw, gap,
    skill, ar_x, ar_z, ar_b, ar_front, ar_depth, tgt, pace, own,
    last_kind, last_x, last_z, last_target, last_run, last_face,
    chase_raw, arrived_in, ap_in, age_in, walk_s_in, face0_in, move_s_in, ff_in,
    ar_n, eye_n,
):
    B, N = raw.shape[:2]
    dev = raw.device
    has_last = last_kind is not None

    side = raw[..., V.I["side"]]
    alive = raw[..., V.I["alive"]] > 0
    r_col = raw[..., V.I["r"]]
    s_col = raw[..., V.I["s"]]
    m_col = raw[..., V.I["m"]]
    x = raw[..., V.I["x"]]
    z = raw[..., V.I["z"]]
    b = raw[..., V.I["b"]]
    front = raw[..., V.I["front"]]
    depth = raw[..., V.I["depth"]]
    vis = raw[..., V.I["vis"]]
    rng_val = raw[..., V.I["range"]]
    ammo = raw[..., V.I["ammo"]]
    run_spd = raw[..., V.I["run"]]
    vx = raw[..., V.I["vx"]]
    vz = raw[..., V.I["vz"]]
    mv = raw[..., V.I["mv"]] > 0
    fire = raw[..., V.I["fire"]] > 0

    standing = alive & (r_col <= 0)
    routing = alive & (r_col > 0) & (s_col <= 0)
    melee = m_col > 0
    enemy = (side[:, :, None] != side[:, None, :]) & (side[:, None, :] > 0)
    seen = (vis > 0)[:, None, :] | ~enemy
    foe = enemy & standing[:, None, :] & seen
    foe_chase = enemy & routing[:, None, :] & seen
    is_rng = rng_val > 0
    ammo_ok = ammo > 0
    dt = x.dtype

    def _nearest(ok):
        g = torch.where(ok, gap, float("inf"))
        j = g.argmin(2)
        return torch.where(ok.any(2), j, -1)

    def _gap_to(t):
        return gap.gather(2, t.clamp(min=0)[:, :, None])[:, :, 0]

    def _valid(t):
        return (t >= 0) & foe.gather(2, t.clamp(min=0)[:, :, None])[:, :, 0]

    def _valid_chase(t):
        return (t >= 0) & foe_chase.gather(2, t.clamp(min=0)[:, :, None])[:, :, 0]

    def _reach(t, lead_s=LEAD_S):
        return CHARGE_M + run_spd.gather(1, t.clamp(min=0)) * lead_s

    def _bearing(t):
        tc = t.clamp(min=0)
        return torch.remainder(torch.rad2deg(torch.atan2(x.gather(1, tc) - x, z.gather(1, tc) - z)), 360.0)

    def _off_front(brg):
        return (torch.remainder(brg - b + 180.0, 360.0) - 180.0).abs()

    def _coming(t):
        tc = t.clamp(min=0)
        wx = x - x.gather(1, tc)
        wz = z - z.gather(1, tc)
        n_v = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
        tvx = vx.gather(1, tc)
        tvz = vz.gather(1, tc)
        v_dot = (tvx * wx + tvz * wz) / n_v
        unread = (tvx == 0) & (tvz == 0) & melee.gather(1, tc) & mv.gather(1, tc)
        to_us = torch.rad2deg(torch.atan2(wx, wz))
        faces = (torch.remainder(to_us - b.gather(1, tc) + 180.0, 360.0) - 180.0).abs() <= FRONT_DEG
        return (v_dot > APPROACH_MS) | (unread & faces)

    # Single shared nearest(foe) (+ lazy gap/bearing/off_front/coming) instead of 4-5 redundant [B, N, N] passes!
    n_foe = _nearest(foe)
    n_foe_gap = None
    n_foe_brg = None
    n_foe_off = None
    n_foe_com = None

    def _get_n_foe_gap():
        nonlocal n_foe_gap
        if n_foe_gap is None:
            n_foe_gap = _gap_to(n_foe)
        return n_foe_gap

    def _get_n_foe_brg():
        nonlocal n_foe_brg
        if n_foe_brg is None:
            n_foe_brg = _bearing(n_foe)
        return n_foe_brg

    def _get_n_foe_off():
        nonlocal n_foe_off
        if n_foe_off is None:
            n_foe_off = _off_front(_get_n_foe_brg())
        return n_foe_off

    def _get_n_foe_com():
        nonlocal n_foe_com
        if n_foe_com is None:
            n_foe_com = _coming(n_foe)
        return n_foe_com

    # Output buffers (initialized to KEEP/defaults)
    o_kind = torch.full((B, N), O.KEEP, dtype=torch.int64, device=dev)
    o_x = torch.zeros((B, N), dtype=dt, device=dev)
    o_z = torch.zeros((B, N), dtype=dt, device=dev)
    o_target = torch.full((B, N), -1, dtype=torch.int64, device=dev)
    o_run = torch.zeros((B, N), dtype=torch.bool, device=dev)
    o_face = torch.full((B, N), -1.0, dtype=dt, device=dev)

    def _put(msk, k, px=None, pz=None, tg=None, rn=None, fc=None):
        nonlocal o_kind, o_x, o_z, o_target, o_run, o_face
        o_kind = torch.where(msk, k, o_kind)
        if px is not None:
            o_x = torch.where(msk, px, o_x)
        if pz is not None:
            o_z = torch.where(msk, pz, o_z)
        if tg is not None:
            o_target = torch.where(msk, tg, o_target)
        if rn is not None:
            o_run = torch.where(msk, rn, o_run)
        if fc is not None:
            o_face = torch.where(msk, fc, o_face)

    dist = torch.sqrt((ar_x - x) ** 2 + (ar_z - z) ** 2)
    if shooter_calm:
        run_thr = torch.where(is_rng, 15.0, RUN_M)
        any_run = dist > run_thr
    else:
        any_run = dist > RUN_M
    run_to = torch.where(pace == Nt.PACE_FAST, True, torch.where(pace == Nt.PACE_SLOW, False, any_run))
    course = torch.remainder(ar_b, 360.0)
    ar_dict = {"x": ar_x, "z": ar_z, "b": ar_b, "front": ar_front, "depth": ar_depth}
    sdf = Dc.signed_dist(x, z, ar_dict)
    in_frame = sdf >= 0

    # strike reflex
    j_touch = _nearest(foe & melee[:, :, None] & melee[:, None, :] & (gap <= TOUCH_M))
    if has_last:
        lt_s = torch.where(last_kind == O.ATTACK, last_target, -1)
        fights = melee & melee.gather(1, lt_s.clamp(min=0))
        stick = _valid(lt_s) & fights & (_gap_to(lt_s) <= STICK_M)
        j = torch.where(stick, lt_s, j_touch)
    else:
        lt_s = None
        j = j_touch

    came = in_frame
    if has_last:
        came = came | ((sdf >= -WD_SLACK_M) & (last_kind != O.WITHDRAW) & (last_kind != O.KEEP))
    base = own & ((skill == HOLD) | (skill == COUNTER) | ((skill == WITHDRAW) & came))
    _put(base, O.MOVE, px=ar_x, pz=ar_z, rn=run_to, fc=course)

    off = (torch.remainder(b - course + 180.0, 360.0) - 180.0).abs()
    arrived = (dist <= reissue.MOVE_M) & (off <= reissue.FACE_DEG)
    if shooter_calm:
        sh_settled = is_rng & ammo_ok & ~melee & (dist <= 12.0) & ((off <= FRONT_DEG) | fire)
        arrived = arrived | sh_settled
    reface_hold = None
    if has_last:
        firing_rng = is_rng & fire
        facing_threat = (
            (n_foe >= 0) & _get_n_foe_com() & (_get_n_foe_gap() <= _reach(n_foe, TURN_S))
            & (_get_n_foe_off() <= FRONT_DEG)
        )
        arrived = arrived | (
            (last_kind == O.HOLD)
            & ((off <= FRONT_DEG) | melee | firing_rng | (last_face >= 0) | facing_threat)
        )
        reface_hold = base & in_frame & ~arrived & (last_kind == O.HOLD) & ~melee & (off > FRONT_DEG)
    _put(base & in_frame & arrived, O.HOLD, px=x, pz=z, rn=False, fc=-1.0)
    if reface_hold is not None:
        _put(reface_hold, O.HOLD, px=x, pz=z, rn=False, fc=course)
    _put(base & melee & (j < 0), O.HOLD, px=x, pz=z, rn=False, fc=-1.0)

    if taken:
        a1 = {"x": ar_x[:, :, None], "z": ar_z[:, :, None], "b": ar_b[:, :, None],
              "front": ar_front[:, :, None], "depth": ar_depth[:, :, None]}
        sd = Dc.signed_dist(x[:, None, :], z[:, None, :], a1)
        k_tk = _nearest(foe & (sd >= -TAKEN_M))
        stop = base & ~in_frame & ~melee & (k_tk >= 0)
        if shooter_calm or idle_face_infantry:
            stop = stop & ((dist <= 55.0) | (_gap_to(k_tk) <= 65.0))
        _put(stop, O.HOLD, px=x, pz=z, rn=False, fc=_bearing(k_tk))

    chase_ord = torch.zeros_like(own) if chase_raw is None else chase_raw.bool()
    main_ok_stand = _valid(tgt)
    main_ok_chase = chase_ord & ~is_rng & _valid_chase(tgt)
    main_ok = main_ok_stand | main_ok_chase

    # counter
    cnt = own & (skill == COUNTER) & ~melee & ~is_rng
    wx_c = x[:, :, None] - x[:, None, :]
    wz_c = z[:, :, None] - z[:, None, :]
    n_c = torch.sqrt(wx_c * wx_c + wz_c * wz_c).clamp(min=1e-6)
    vx_c, vz_c = vx[:, None, :], vz[:, None, :]
    v_c = (vx_c * wx_c + vz_c * wz_c) / n_c
    unread_c = (vx_c == 0) & (vz_c == 0) & melee[:, None, :] & mv[:, None, :]
    faces_c = (torch.remainder(torch.rad2deg(torch.atan2(wx_c, wz_c)) - b[:, None, :] + 180.0, 360.0) - 180.0).abs() <= FRONT_DEG
    comes_all = (v_c > APPROACH_MS) | (unread_c & faces_c)
    pool = foe & comes_all & (gap <= CHARGE_M + run_spd[:, None, :] * LEAD_S)
    c_t = torch.where(main_ok_stand & (_gap_to(tgt) <= _reach(tgt)), tgt, _nearest(pool))
    if has_last:
        c_t = torch.where(_valid(lt_s) & (_gap_to(lt_s) <= KEEP_M), lt_s, c_t)
        if arrived_in is not None:
            after = cnt & ~in_frame & (c_t < 0) & ((last_kind == O.ATTACK) | ((last_kind == O.HOLD) & arrived_in))
        else:
            after = cnt & ~in_frame & (c_t < 0) & ((last_kind == O.ATTACK) | (last_kind == O.HOLD))
        _put(after, O.HOLD, px=x, pz=z, rn=False, fc=-1.0)
    _put(cnt & (c_t >= 0), O.ATTACK, tg=c_t, rn=True, fc=-1.0)

    # attack
    att = own & (skill == ATTACK)
    att_go = att & main_ok & (~is_rng | ammo_ok | melee)
    att_run = ((pace != Nt.PACE_SLOW) | main_ok_chase) & (~is_rng | melee)
    _put(att_go, O.ATTACK, tg=tgt, rn=att_run, fc=-1.0)
    if shooter_calm and has_last:
        quiet_lost = (att & ~att_go & is_rng & ammo_ok & ~melee & ~main_ok & (tgt >= 0)
                      & ((last_kind == O.ATTACK) | (last_kind == O.KEEP)) & ~mv)
        _put(att & ~att_go & ~quiet_lost, O.HOLD, px=x, pz=z, rn=False, fc=-1.0)
    else:
        _put(att & ~att_go, O.HOLD, px=x, pz=z, rn=False, fc=-1.0)

    tc = tgt.clamp(min=0)
    d_tgt = torch.sqrt((x.gather(1, tc) - x) ** 2 + (z.gather(1, tc) - z) ** 2)
    if shooter_calm and has_last:
        same_att = (last_kind == O.ATTACK) & (last_target == tgt)
        eff_lim = torch.where(same_att, rng_val + 12.0, rng_val)
        too_far = att_go & is_rng & ammo_ok & ~melee & (d_tgt > eff_lim)
    else:
        too_far = att_go & is_rng & ammo_ok & ~melee & (d_tgt > rng_val)
    if shooter_calm:
        tf_face = torch.where(last_kind == O.HOLD, last_face, -1.0) if has_last else -1.0
        _put(too_far & in_frame, O.HOLD, px=x, pz=z, rn=False, fc=tf_face)
    else:
        _put(too_far & in_frame, O.HOLD, px=x, pz=z, rn=False, fc=_bearing(tgt))
    _put(too_far & ~in_frame, O.MOVE, px=ar_x, pz=ar_z, rn=run_to, fc=course)
    if no_shooter_stack:
        sh_att = att_go & is_rng & ammo_ok & ~melee & ~too_far
        ally_sh = (side[:, :, None] == side[:, None, :]) & standing[:, None, :] & is_rng[:, None, :] & ~eye_n
        d_cc = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
        d_ally_sh = torch.where(ally_sh, d_cc, 1e9).amin(2)
        d_near_en = torch.where(foe, d_cc, 1e9).amin(2)
        keep_move = sh_att & ~in_frame & ((dist > 22.0) | (d_ally_sh < 24.0)) & (d_near_en > 75.0)
        if shooter_calm and has_last:
            keep_move = keep_move & (last_kind != O.ATTACK)
        _put(keep_move, O.MOVE, px=ar_x, pz=ar_z, rn=run_to, fc=course)

    # attack round the target's flank
    trace_out = None
    comer_out = None
    has_flank_out = None
    if run_flank_inline and ap_in is not None:
        ap = torch.where(chase_ord, 0, ap_in)
        on = att & (ap > 0)
        has_flank_out = on.any()
        tx_f, tz_f, tb_f = x.gather(1, tc), z.gather(1, tc), b.gather(1, tc)
        sg_f = torch.where(ap == 1, -1.0, 1.0)
        half_f = front.gather(1, tc) / 2 + off_m + depth / 2
        th_f = torch.deg2rad(tb_f)
        px_f = tx_f + sg_f * half_f * torch.cos(th_f)
        pz_f = tz_f - sg_f * half_f * torch.sin(th_f)
        pb_f = torch.remainder(torch.rad2deg(torch.atan2(tx_f - px_f, tz_f - pz_f)), 360.0)
        if has_last:
            charged = (last_kind == O.ATTACK) & (last_target == tgt)
            if age_in is not None:
                charged = charged & ((age_in >= 0.5) | melee)
                charged = charged | ((age_in >= 0.5) & (last_kind != O.MOVE))
        else:
            charged = torch.zeros_like(own)
        ours_f = (side[:, :, None] == side[:, None, :]) & standing[:, None, :] & ~eye_n
        gt_f = gap.gather(1, tc[:, :, None].expand(B, N, N))
        no_anvil = ~(ours_f & melee[:, None, :] & (gt_f <= STICK_M)).any(2)
        if face0_in is not None:
            w0_f = face0_in + sg_f * 90.0
            turned = torch.isfinite(face0_in) & ((torch.remainder(w0_f - tb_f + 180.0, 360.0) - 180.0).abs() < FRONT_DEG)
        else:
            turned = torch.zeros_like(own)
        other_f = foe & (ar_n[None, None, :] != tc[:, :, None])
        d_seg = seg_dist(x[:, None, :], z[:, None, :], x[:, :, None], z[:, :, None], px_f[:, :, None], pz_f[:, :, None])
        seen_c = (other_f & (d_seg < cancel_clear_m)).any(2)
        comer = seen_c if cancel_comer else torch.zeros_like(own)
        arrived_f = torch.sqrt((px_f - x) ** 2 + (pz_f - z) ** 2) <= near_m
        lim_f = walk_s_in if walk_s_in is not None else walk_max_s
        late_f = (age_in >= lim_f) if age_in is not None else torch.zeros_like(own)
        code = torch.full((B, N), _PH_WALK, dtype=torch.int64, device=dev)
        for ph_code, m_ph in (
            (_PH_TIMEOUT, late_f), (_PH_ARRIVED, arrived_f), (_PH_FB_COMER, comer),
            (_PH_FB_TURNED, turned), (_PH_FB_ANVIL, no_anvil), (_PH_ATTACKING, charged), (_PH_FB_INVALID, ~main_ok),
        ):
            code = torch.where(m_ph, ph_code, code)
        code = torch.where(on, code, _PH_NONE)
        walk = on & (code == _PH_WALK)
        comer_out = on & seen_c & ((code == _PH_WALK) | (code == _PH_FB_COMER))
        trace_out = code
        _put(walk, O.MOVE, px=px_f, pz=pz_f, rn=(pace != Nt.PACE_SLOW), fc=pb_f)
        if has_last and age_in is not None:
            moved_f = (px_f - last_x) ** 2 + (pz_f - last_z) ** 2 >= reissue.MOVE_M ** 2
            if move_s_in is not None:
                moved_f = moved_f & (move_s_in >= reissue_s)
            hold_f = walk & (age_in >= 0.5) & (last_kind == O.MOVE) & ~moved_f
            _put(hold_f, O.MOVE, px=last_x, pz=last_z, rn=last_run, fc=last_face)

    # withdraw
    wd = own & (skill == WITHDRAW) & ~came
    _put(wd, O.WITHDRAW, px=ar_x, pz=ar_z, rn=True, fc=course)

    # turn reflex (reuses n_foe!)
    if turn:
        if shooter_calm:
            nc_t = n_foe.clamp(min=0)
            n_run_t = run_spd.gather(1, nc_t)
            n_is_melee_foe = ~(rng_val.gather(1, nc_t) > 0)
            if wave1_retreat_safe:
                rng_hold_flank = is_rng & (o_kind == O.HOLD) & n_is_melee_foe & (_get_n_foe_gap() <= 32.0)
            else:
                n_faster = (run_spd > 0.1) & (run_spd < 5.5) & (n_run_t >= 1.05 * run_spd.clamp(min=0.1))
                rng_hold_flank = is_rng & (o_kind == O.HOLD) & n_is_melee_foe & n_faster & (_get_n_foe_gap() <= 32.0)
            standing_in = (((base & (skill != COUNTER) & in_frame & ~(is_rng & fire)) | rng_hold_flank)
                           & ~melee & (n_foe >= 0))
        else:
            standing_in = base & (skill != COUNTER) & in_frame & ~melee & ~(is_rng & fire) & (n_foe >= 0)
        side_on = standing_in & _get_n_foe_com() & (_get_n_foe_gap() <= _reach(n_foe, TURN_S)) & (_get_n_foe_off() > FRONT_DEG)
        _put(side_on, O.HOLD, px=x, pz=z, rn=False, fc=_get_n_foe_brg())

    # retreat reflex
    if not wave1_retreat_safe:
        foe_free = foe & ~melee[:, None, :]
        too_fast = None
        if shooter_calm:
            tgt_run = run_spd[:, None, :]
            too_fast = (run_spd[:, :, None] > 0.1) & (run_spd[:, :, None] < 5.5) & (
                tgt_run >= 1.05 * run_spd[:, :, None].clamp(min=0.1)
            )
            foe_free = foe_free & ~too_fast
        n_r = _nearest(foe_free)
        gap_nr = _gap_to(n_r)
        can_wd = own & is_rng & ammo_ok & ~melee & (n_r >= 0) & (gap_nr > TOUCH_M)
        if shooter_calm:
            r_enter = torch.clamp(0.30 * rng_val, min=18.0, max=38.0)
            r_exit = torch.clamp(0.42 * rng_val, min=26.0, max=53.0)
            wd_dist = torch.clamp(0.35 * rng_val, min=22.0, max=45.0)
            hold_wd_lim = torch.clamp(0.33 * rng_val, min=20.0, max=42.0)
        else:
            r_enter = 38.0
            r_exit = 48.0
            wd_dist = 35.0
            hold_wd_lim = 42.0
        screened = torch.zeros_like(own)
        if shooter_calm:
            ally_mel = (side[:, :, None] == side[:, None, :]) & standing[:, None, :] & (~is_rng)[:, None, :]
            nc0 = n_r.clamp(min=0)
            ex_nr = x.gather(1, nc0)
            ez_nr = z.gather(1, nc0)
            d_self_nr = torch.sqrt((x - ex_nr) ** 2 + (z - ez_nr) ** 2)
            d_ally_nr = torch.sqrt((x[:, None, :] - ex_nr[:, :, None]) ** 2 + (z[:, None, :] - ez_nr[:, :, None]) ** 2)
            min_ally_nr = torch.where(ally_mel, d_ally_nr, 1e9).amin(2)
            screened = (gap_nr > 22.0) & (min_ally_nr + 15.0 < d_self_nr)
        enter_wd = can_wd & ~screened & _coming(n_r) & (gap_nr <= r_enter)
        was_wd = (last_kind == O.WITHDRAW) if has_last else torch.zeros_like(own)
        stay_wd = can_wd & ~screened & was_wd & (gap_nr < r_exit)
        if shooter_calm and has_last:
            n_any = _nearest(foe & ~too_fast)
            still_moving_wd = ((last_x - x) ** 2 + (last_z - z) ** 2) > (10.0 ** 2)
            hold_wd = own & is_rng & ammo_ok & ~melee & was_wd & still_moving_wd & (n_any >= 0) & (_gap_to(n_any) <= hold_wd_lim)
            stay_wd = stay_wd | hold_wd
        threat = enter_wd | stay_wd
        n_fb = _nearest(foe & ~too_fast) if shooter_calm else n_foe
        n_use = torch.where(n_r >= 0, n_r, n_fb)
        nc = n_use.clamp(min=0)
        wx_w = x - x.gather(1, nc)
        wz_w = z - z.gather(1, nc)
        wn = torch.sqrt(wx_w * wx_w + wz_w * wz_w).clamp(min=1e-6)
        if shooter_calm:
            fc_x = torch.sin(course * V.DEG)
            fc_z = torch.cos(course * V.DEG)
            fwd_dot = wx_w * fc_x + wz_w * fc_z
            bad_fwd = fwd_dot > 0.25 * wn
            wx_w = torch.where(bad_fwd, wx_w - 2.0 * fwd_dot * fc_x, wx_w)
            wz_w = torch.where(bad_fwd, wz_w - 2.0 * fwd_dot * fc_z, wz_w)
            wn = torch.sqrt(wx_w * wx_w + wz_w * wz_w).clamp(min=1e-6)
        dst_x = x + wx_w / wn * wd_dist
        dst_z = z + wz_w / wn * wd_dist
        wd_face = _bearing(n_use)
        if has_last:
            keep_pt = stay_wd & ((last_x - x) ** 2 + (last_z - z) ** 2 > reissue.MOVE_M ** 2)
            if shooter_calm:
                ldx, ldz = last_x - x, last_z - z
                ldn = torch.sqrt(ldx * ldx + ldz * ldz).clamp(min=1e-6)
                keep_pt = keep_pt & ((ldx * fc_x + ldz * fc_z) <= 0.25 * ldn)
            dst_x = torch.where(keep_pt, last_x, dst_x)
            dst_z = torch.where(keep_pt, last_z, dst_z)
            wd_face = torch.where(keep_pt & (last_face >= 0), last_face, wd_face)
        _put(threat, O.WITHDRAW, px=dst_x, pz=dst_z, rn=True, fc=wd_face)

    # idle ranged facing reflex (reuses n_foe!)
    turn_deg = 45.0 if shooter_calm else 30.0
    off_s = _get_n_foe_off()
    ns_c = n_foe.clamp(min=0)
    d_ns = torch.sqrt((x.gather(1, ns_c) - x) ** 2 + (z.gather(1, ns_c) - z) ** 2)
    near_ok = ((d_ns <= rng_val) | (off_s >= 60.0)) if shooter_calm else True
    idle_turn = (own & is_rng & ~melee & (o_kind == O.HOLD) & (o_face < 0)
                 & ~fire & ~mv & (n_foe >= 0) & near_ok & (off_s >= turn_deg))
    _put(idle_turn, O.HOLD, px=x, pz=z, rn=False, fc=_get_n_foe_brg())
    if shooter_calm and has_last:
        keep_hf = own & is_rng & ~melee & (o_kind == O.HOLD) & (o_face < 0) & (last_kind == O.HOLD) & (last_face >= 0)
        _put(keep_hf, O.HOLD, px=x, pz=z, rn=False, fc=last_face)

    # Stage 4 idle infantry facing (reuses n_foe!)
    if idle_face_infantry:
        inf_cand = (own & ~is_rng & (skill == HOLD) & ~melee
                    & (o_kind == O.HOLD) & (o_face < 0) & ~mv & (j < 0))
        closing_near = (n_foe >= 0) & _get_n_foe_com() & (_get_n_foe_gap() <= _reach(n_foe, TURN_S))
        can_turn = inf_cand & ~closing_near
        if ff_in is not None:
            no_close_vis = (n_foe < 0) | (_get_n_foe_gap() > 120.0)
            ff_off = (torch.remainder(ff_in - b + 180.0, 360.0) - 180.0).abs()
            ff_turn = can_turn & (ff_in >= 0.0) & no_close_vis & (ff_off >= FRONT_DEG)
            _put(ff_turn, O.HOLD, px=x, pz=z, rn=False, fc=torch.remainder(ff_in, 360.0))
        else:
            ff_turn = torch.zeros_like(can_turn)
        vis_turn = can_turn & ~ff_turn & (n_foe >= 0) & (_get_n_foe_off() >= FRONT_DEG)
        _put(vis_turn, O.HOLD, px=x, pz=z, rn=False, fc=_get_n_foe_brg())

    busy = (att & main_ok & ~is_rng & ~chase_ord) | wd
    hit = own & (j >= 0) & ~busy & (~is_rng | melee)
    _put(hit, O.ATTACK, tg=j, rn=True, fc=-1.0)
    if shooter_calm:
        rm = own & is_rng & melee & ~wd
        if has_last:
            lt_ok = (
                (last_kind == O.ATTACK)
                & _valid(lt_s)
                & melee.gather(1, lt_s.clamp(min=0))
                & (_gap_to(lt_s) <= 20.0)
            )
            keep_lt = rm & (j < 0) & lt_ok
            _put(keep_lt, O.ATTACK, tg=lt_s, rn=True, fc=-1.0)
            _put(rm & (j < 0) & ~lt_ok, O.KEEP, tg=-1, rn=False, fc=-1.0)
        else:
            _put(rm & (j < 0), O.KEEP, tg=-1, rn=False, fc=-1.0)
    return o_kind, o_x, o_z, o_target, o_run, o_face, trace_out, comer_out, has_flank_out


_UNIT_BUCKETS = (16, 24, 32, 48, 64, 96)


def _unit_bucket(b):
    for bk in _UNIT_BUCKETS:
        if b <= bk:
            return bk
    return b


def _pad_b(t, B, b_pad):
    if t is None or b_pad <= B:
        return t
    pad_n = b_pad - B
    return torch.cat([t, t[:1].expand(pad_n, *t.shape[1:])], dim=0)


class Unit:
    """The unit's script (module doc). turn - the reflex 'turn to the one coming at our flank'; taken - 'the frame held by
    the enemy: stop' (both on)."""
    name = "unit"

    def __init__(self, turn=True, taken=True, idle_face_infantry=False, no_shooter_stack=False, shooter_calm=False, wave1_retreat_safe=False):
        self.turn = bool(turn)
        self.taken = bool(taken)
        self.idle_face_infantry = bool(idle_face_infantry)
        self.no_shooter_stack = bool(no_shooter_stack)
        self.shooter_calm = bool(shooter_calm)
        self.wave1_retreat_safe = bool(wave1_retreat_safe)
        self._trace_raw = None
        self._comer_raw = None
        self._trace_any = None
        self._comer_any = None

    @property
    def trace(self):
        if self._trace_any is not None and not bool(self._trace_any.item()):
            return None
        return self._trace_raw

    @trace.setter
    def trace(self, value):
        self._trace_raw = value
        self._trace_any = None

    @property
    def comer(self):
        if self._comer_any is not None and not bool(self._comer_any.item()):
            return None
        return self._comer_raw

    @comer.setter
    def comer(self, value):
        self._comer_raw = value
        self._comer_any = None

    def intend(self, raw, order, own):
        B, N = raw.shape[:2]
        dev = raw.device
        from net.tactic import raw as TR
        gap = TR.get_cached_rect_gap(raw)
        if gap is None:
            gap = geometry.rect_gap(_c(raw, "x"), _c(raw, "z"), _c(raw, "b"), _c(raw, "front"), _c(raw, "depth"))

        skill = order["skill"]
        ar = order["area"]
        tgt = order["target"]
        pace = order["pace"]
        last = order.get("last")
        ap = order.get("approach")
        chase_raw = order.get("chase")
        arrived_in = order.get("arrived")
        age_in = order.get("age")
        walk_s_in = order.get("walk_s")
        face0_in = order.get("face0")
        move_s_in = order.get("move_s")
        ff_in = order.get("forest_face")

        is_cuda = (dev.type == "cuda")
        # On CPU, skip the [B, N, N] flank seg_dist when nobody has ap > 0 (no GPU stall on CPU!).
        # On CUDA, run flank inline unconditionally when ap is not None (0 host syncs!).
        if ap is None:
            run_flank_inline = False
        elif is_cuda:
            run_flank_inline = True
        else:
            chase_m = torch.zeros_like(own) if chase_raw is None else chase_raw.bool()
            ap_eff = torch.where(chase_m, 0, ap)
            run_flank_inline = bool((own & (skill == ATTACK) & (ap_eff > 0)).any())

        if run_flank_inline:
            sc = side_cfg()
            off_m = float(sc["off_m"])
            near_m = float(sc["near_m"])
            cancel_clear_m = float(sc["cancel_clear_m"])
            walk_max_s = float(sc["walk_max_s"])
            reissue_s = float(sc["reissue_s"])
            cancel_comer = bool(sc.get("cancel_comer", False)) if CANCEL_COMER is None else bool(CANCEL_COMER)
        else:
            off_m = near_m = cancel_clear_m = walk_max_s = reissue_s = 0.0
            cancel_comer = False

        if last is not None:
            lk, lx, lz, lt, lr, lf = last.kind, last.x, last.z, last.target, last.run, last.face
        else:
            lk = lx = lz = lt = lr = lf = None

        ar_n = _u_arange_cached(N, dev)
        eye_n = _u_eye_cached(N, dev)

        from sim import compiled as C
        flags = (self.turn, self.taken, self.idle_face_infantry, self.no_shooter_stack, self.shooter_calm, self.wave1_retreat_safe)
        flank_cfg = (off_m, near_m, cancel_clear_m, walk_max_s, reissue_s, cancel_comer, run_flank_inline)
        use_compile = is_cuda and not C.FORCE_EAGER and (8 <= B <= _UNIT_BUCKETS[-1])
        b_pad = _unit_bucket(B) if use_compile else B
        if b_pad > B:
            args = (
                _pad_b(raw, B, b_pad), _pad_b(gap, B, b_pad),
                _pad_b(skill, B, b_pad), _pad_b(ar["x"], B, b_pad), _pad_b(ar["z"], B, b_pad),
                _pad_b(ar["b"], B, b_pad), _pad_b(ar["front"], B, b_pad), _pad_b(ar["depth"], B, b_pad),
                _pad_b(tgt, B, b_pad), _pad_b(pace, B, b_pad), _pad_b(own, B, b_pad),
                _pad_b(lk, B, b_pad), _pad_b(lx, B, b_pad), _pad_b(lz, B, b_pad),
                _pad_b(lt, B, b_pad), _pad_b(lr, B, b_pad), _pad_b(lf, B, b_pad),
                _pad_b(chase_raw, B, b_pad), _pad_b(arrived_in, B, b_pad), _pad_b(ap, B, b_pad),
                _pad_b(age_in, B, b_pad), _pad_b(walk_s_in, B, b_pad), _pad_b(face0_in, B, b_pad),
                _pad_b(move_s_in, B, b_pad), _pad_b(ff_in, B, b_pad),
                ar_n, eye_n,
            )
        else:
            args = (
                raw, gap,
                skill, ar["x"], ar["z"], ar["b"], ar["front"], ar["depth"], tgt, pace, own,
                lk, lx, lz, lt, lr, lf,
                chase_raw, arrived_in, ap, age_in, walk_s_in, face0_in, move_s_in, ff_in,
                ar_n, eye_n,
            )

        if use_compile:
            presence = (
                lk is not None, chase_raw is not None, arrived_in is not None,
                ap is not None, age_in is not None, walk_s_in is not None,
                face0_in is not None, move_s_in is not None, ff_in is not None,
            )
            key = (flags, flank_cfg, presence, b_pad, N)
            fn = _COMPILED_UNIT.get(key)
            if fn is None:
                def _wrap(*targs):
                    return _intend_core(*flags, *flank_cfg, *targs)
                fn = C.compiled(_wrap, dynamic=False)
                _COMPILED_UNIT[key] = fn
            o_kind, o_x, o_z, o_target, o_run, o_face, trace_out, comer_out, has_flank_t = fn(*args)
        else:
            o_kind, o_x, o_z, o_target, o_run, o_face, trace_out, comer_out, has_flank_t = _intend_core(*flags, *flank_cfg, *args)

        if b_pad > B:
            o_kind = o_kind[:B]
            o_x = o_x[:B]
            o_z = o_z[:B]
            o_target = o_target[:B]
            o_run = o_run[:B]
            o_face = o_face[:B]
            if trace_out is not None:
                trace_out = trace_out[:B]
            if comer_out is not None:
                comer_out = comer_out[:B]

        # Store raw tensors + 0-d bool guard with 0 GPU->CPU syncs in rollout;
        # .trace / .comer properties lazily return None when no unit actually flanked.
        self._trace_raw = trace_out
        self._comer_raw = comer_out
        self._trace_any = has_flank_t
        self._comer_any = has_flank_t
        return O.Orders(kind=o_kind, x=o_x, z=o_z, target=o_target, run=o_run, face=o_face)

    def flank(self, f, raw, on, tgt, ap, age, last, main_ok, walk_s=None, face0=None, move_s=None):
        """(walk [B, N], code [B, N] PHASES index, px, pz, pb [B, N], hold [B, N] or None) of the units on [B, N] under
        an attack whose approach ap is the target's left (1) or right (2) (module doc 'attack'): P from the target's raw
        columns now, the facing at P towards the target; walk - the unit goes on to P (MOVE), else the attack in force
        stands: arrived, late, or a fact of the fallback; an attack on the target already given (last) is kept - one
        way. face0 - the target's facing at the order's birth (birth(); the side P was on then), move_s - seconds since
        the unit's last MOVE sent to the game (sent_move()); hold - walking, the MOVE in force given again as it was
        (P moved less than reissue.MOVE_M from the point sent, or less than side.reissue_s since that MOVE)."""
        c = side_cfg()
        B, N = tgt.shape
        dev = raw.device
        tc = tgt.clamp(min=0)
        x, z = _c(raw, "x"), _c(raw, "z")
        tg = lambda k: _c(raw, k).gather(1, tc)                                         # noqa: E731
        tb = tg("b")
        px, pz, pb = flank_point(raw, tgt, ap)
        z0 = torch.zeros((B, N), dtype=torch.bool, device=dev)
        charged = z0 if last is None else (last.kind == O.ATTACK) & (last.target == tgt)
        if last is not None and age is not None:
            # a fresh flank order (its first second) starts with the walk whatever the unit did before - out of melee
            # an attack in force on the same target (a counter's charge) is no strike begun; in melee it is kept
            charged = charged & ((age >= 0.5) | f.melee)
            # one way: past the order's first second the walk goes on only from its own MOVE (a hold sent while the
            # target was unseen, an attack - the walk is over)
            charged = charged | ((age >= 0.5) & (last.kind != O.MOVE))
        # the anvil: another standing unit of my side in melee within STICK_M of the target (edge to edge)
        side = _c(raw, "side")
        eye = torch.eye(N, dtype=torch.bool, device=dev)[None]
        ours = (side[:, :, None] == side[:, None, :]) & f.standing[:, None, :] & ~eye
        gt = f.gap.gather(1, tc[:, :, None].expand(B, N, N))                            # [b, i, j] gap(tgt_i, j)
        no_anvil = ~(ours & f.melee[:, None, :] & (gt <= STICK_M)).any(2)
        # the target turned its front to P's side: the side P was on at the order's birth (the target's facing then
        # + 90 deg to its right, - 90 to its left - flank_point's geometry) now in its front sector; measured from the
        # birth, not from the last MOVE (P turns with the target: the point last sent never enters its front)
        turned = z0
        if face0 is not None:
            sg = torch.where(ap == 1, torch.full_like(tb, -1.0), torch.ones_like(tb))
            w0 = face0 + sg * 90.0
            turned = (torch.isfinite(face0)
                      & ((torch.remainder(w0 - tb + 180.0, 360.0) - 180.0).abs() < FRONT_DEG))
        # a comer: another standing seen enemy's centre within cancel_clear_m of the way left - always seen (self.comer,
        # for the exam), a fallback only with the switch (config side.cancel_comer; CANCEL_COMER overrides it)
        other = f.foe & (torch.arange(N, device=dev)[None, None, :] != tc[:, :, None])
        d = seg_dist(x[:, None, :], z[:, None, :], x[:, :, None], z[:, :, None], px[:, :, None], pz[:, :, None])
        seen = (other & (d < float(c["cancel_clear_m"]))).any(2)
        switch = bool(c.get("cancel_comer", False)) if CANCEL_COMER is None else bool(CANCEL_COMER)
        comer = seen if switch else z0
        arrived = torch.sqrt((px - x) ** 2 + (pz - z) ** 2) <= float(c["near_m"])
        # the walk's time (a guard against a stuck unit, not the drill's rule): walk_s of the order - walk_limit at the
        # order (the level's Units); without it the flat walk_max_s
        lim = walk_s if walk_s is not None else torch.full_like(x, float(c["walk_max_s"]))
        late = z0 if age is None else age >= lim
        code = torch.full((B, N), PHASES.index("walk"), dtype=torch.long, device=dev)
        for name, m in (("timeout", late), ("arrived", arrived), ("fb_comer", comer), ("fb_turned", turned),
                        ("fb_anvil", no_anvil), ("attacking", charged), ("fb_invalid", ~main_ok)):
            code = torch.where(m, torch.full_like(code, PHASES.index(name)), code)
        code = torch.where(on, code, torch.zeros_like(code))
        walk = on & (code == PHASES.index("walk"))
        self.comer = on & seen & ((code == PHASES.index("walk")) | (code == PHASES.index("fb_comer")))
        hold = None
        if last is not None and age is not None:
            # the walk's MOVE again only when P moved MOVE_M from the point sent AND reissue_s passed since that MOVE
            # (arrival above is tested against P now): a turning target moves P every second
            moved = (px - last.x) ** 2 + (pz - last.z) ** 2 >= reissue.MOVE_M ** 2
            if move_s is not None:
                moved = moved & (move_s >= float(c["reissue_s"]))
            hold = walk & (age >= 0.5) & (last.kind == O.MOVE) & ~moved
        return walk, code, px, pz, pb, hold


def flank_point(raw, tgt, ap):
    """(px, pz, pb [B, N]) P of each unit at its target tgt's side ap (1 left, else right; orders.side off_m): the
    target's centre + side x (front / 2 + off_m + own depth / 2) across its facing; pb faces the target."""
    c = side_cfg()
    tc = tgt.clamp(min=0)
    x = _c(raw, "x")
    tg = lambda k: _c(raw, k).gather(1, tc)                                             # noqa: E731
    tx, tz, tb = tg("x"), tg("z"), tg("b")
    sg = torch.where(ap == 1, torch.full_like(x, -1.0), torch.ones_like(x))
    half = tg("front") / 2 + float(c["off_m"]) + _c(raw, "depth") / 2
    th = torch.deg2rad(tb)
    px, pz = tx + sg * half * torch.cos(th), tz - sg * half * torch.sin(th)
    pb = torch.remainder(torch.rad2deg(torch.atan2(tx - px, tz - pz)), 360.0)
    return px, pz, pb


def walk_limit(raw, tgt, ap):
    """(walk_s, dist [B, N]) at the order: walk_base_s + walk_k x |unit -> P| / the unit's run speed (raw 'run', m/s;
    orders.side) - the walk's time guard; dist the way's length, m."""
    c = side_cfg()
    px, pz, _ = flank_point(raw, tgt, ap)
    d = torch.sqrt((px - _c(raw, "x")) ** 2 + (pz - _c(raw, "z")) ** 2)
    run = _c(raw, "run").clamp(min=0.5)
    return float(c["walk_base_s"]) + float(c["walk_k"]) * d / run, d


def birth(raw, tgt):
    """[B, N] the target's facing (raw 'b', deg) at a flank order's birth - the side its P was on then (Unit.flank's
    'turned'); NaN with no target."""
    b = _c(raw, "b").gather(1, tgt.clamp(min=0))
    return torch.where(tgt >= 0, b, torch.full_like(b, float("nan")))


def sent_move(intended, gate, new_mask=None):
    """[B, N] the intended orders that go to the game as a new MOVE (reissue.Gate's own test against the last sent;
    no gate: every MOVE) - before gate.apply; the level keeps the second of each for Unit.flank's move_s.
    new_mask: optional precomputed reissue.differs(intended, gate.last, ...) bool mask [B, N]."""
    mv = intended.kind == O.MOVE
    if gate is None:
        return mv
    diff = reissue.differs(intended, gate.last, gate.move_m, gate.face_deg, gate.width_m) if new_mask is None else new_mask
    return mv & diff


CANCEL_COMER = None     # the exam's override of config side.cancel_comer (None: the config; exam_side TEACH2_ON)

PHASES =("none", "walk", "arrived", "timeout", "fb_anvil", "fb_turned", "fb_comer", "fb_invalid", "attacking")


def side_cfg():
    """The flank approach's settings (drill T0-2: net/config/tactic.json orders.side)."""
    from net.tactic import cfg
    return cfg()["orders"]["side"]


def seg_dist(ps, pz, ax, az, bx, bz):
    """Distance of points (ps, pz) to the segments a -> b (broadcast)."""
    dx, dz = bx - ax, bz - az
    L2 = (dx * dx + dz * dz).clamp(min=1e-9)
    t = (((ps - ax) * dx + (pz - az) * dz) / L2).clamp(0.0, 1.0)
    return torch.sqrt((ps - ax - t * dx) ** 2 + (pz - az - t * dz) ** 2)


class Stand:
    """The default ('hold' as the game's units stand): a HOLD where the unit is, no facing; the strike reflex."""
    name = "stand"

    def intend(self, raw, order, own):
        f = Facts(raw)
        o = _set(_keep(raw), own, O.HOLD, x=_c(raw, "x"), z=_c(raw, "z"), run=False)
        j = f.strike(order.get("last"))
        return _set(o, own & (j >= 0), O.ATTACK, target=j, run=True, face=-1.0)


class Straight(Unit):
    """The script without the reflex 'taken' (tmp/u2/razbor.md 'прямо' with the input's columns): hold, walking back to
    its frame's centre whatever holds it."""
    name = "straight"

    def __init__(self):
        super().__init__(taken=False)


class Random(Unit):
    """The bad one: hold with a new facing at random every second (the formation never re-forms)."""
    name = "random"

    def __init__(self, seed=0):
        super().__init__()
        self.gen, self.seed = None, seed

    def intend(self, raw, order, own):
        if self.gen is None or self.gen.device != raw.device:
            self.gen = torch.Generator(device=raw.device).manual_seed(self.seed)
        b = torch.rand(order["area"]["b"].shape, generator=self.gen, device=raw.device) * 360.0
        return super().intend(raw, {**order, "area": {**order["area"], "b": b}}, own)


PLAYERS = {"unit": Unit, "stand": Stand, "random": Random, "straight": Straight,
           "unit_noturn": lambda: Unit(turn=False)}


def player(name):
    return PLAYERS[name]()
