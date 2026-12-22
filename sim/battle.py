"""One step of every battle in the batch, and running battles to the end
(docs/en/training/simulator.md).

A step (0.5 s): take the orders -> contacts -> melee blows and shots -> damage, men, kills ->
morale (wavering, rout, rally) -> fatigue -> movement -> the observed flags -> is the battle over.
A side loses when none of its units stands (all dead, routing, shattered or gone); at the time
limit the defender wins (the side that is not the attacker).
"""
import copy
import hashlib
import json
import math
import weakref

import torch

from sim import abilities, artillery, effects, fatigue, geometry, knobs, lone_rout, magic, melee, missile, morale
from sim import movement
from sim import detour, direct, ground, impact, reform, regen, skirmish, stealth, terrain, vortex
from sim import orders as O
from sim import core_trace
from sim import core
from sim.params import load

# the time constant of u shot_dealt, a bookkeeping sum for net/strategist/drill_s1's metric (no effect on the battle;
# the old morale balance's 30 s, kept so the metric reads as before)
SHOT_DEALT_FADE_S = 30.0


def threat_flags(u, pw, params, *, alive=None, standing=None):
    """Native lf/rf/bf proxies, shared by observation and exposed-flank morale.

    The optional geometry trial requires the threatening enemy to face the unit.
    It does not redefine the companion's native flags or the direction of a hit.
    """
    cal = params.sim["threat"]
    trial = cal.get("calibration", {})
    enabled = trial.get("on", False)
    radius = trial["range_m"] if enabled else cal["range_m"]
    front = trial["front_deg"] if enabled else 60
    rear = trial["rear_deg"] if enabled else 120
    if alive is None:
        alive = (u["side"] > 0) & (u["men"] > 0) & ~u["gone"]
    if standing is None:
        standing = alive & ~u["r"]
    # a hidden enemy threatens nobody's flank (stealth.py: the enemy's morale does not count it)
    standing = standing & stealth.seen(u)
    threat = pw["enemy"] & standing[:, None, :] & (pw["dist"] <= radius)
    if enabled:
        threat = threat & (pw["rel_j"].abs() <= trial["facing_deg"] * geometry.DEG)
    rel = pw["rel_i"] / geometry.DEG
    return {"lf": alive & (threat & (rel < -front) & (rel > -rear)).any(2),
            "rf": alive & (threat & (rel > front) & (rel < rear)).any(2),
            "bf": alive & (threat & (rel.abs() >= rear)).any(2)}


_MECH_FLAGS = ("has_abilities", "has_active_vortices", "has_artillery", "has_magic", "has_trees", "has_direct",
                "has_contact_fx", "has_passable")
_EYE_CACHE = {}
_ARANGE_CACHE = {}
_CONST_CACHE = {}


def _eye_bool(n, device):
    key = (device, n)
    t = _EYE_CACHE.get(key)
    if t is None:
        t = torch.eye(n, dtype=torch.bool, device=device)[None]
        _EYE_CACHE[key] = t
    return t


def _arange_long(n, device):
    key = (device, n)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        t = torch.arange(n, dtype=torch.long, device=device)
        _ARANGE_CACHE[key] = t
    return t


def _const_tensor(values, dtype, device):
    key = (device, dtype, tuple(values))
    t = _CONST_CACHE.get(key)
    if t is None:
        t = torch.tensor(values, dtype=dtype, device=device)
        _CONST_CACHE[key] = t
    return t


def prepare(st, params):
    """Finalize optional state and classify immutable rosters outside compiled frames."""
    u = st.u
    if core.on(params, "share") or core.on(params, "shared_front_cap"):
        core.ensure(u)
    if "pa_n" in u and detour.escape_of(detour.cfg_of(params)) is not None:
        detour.add_escape_state(u)
    layers_ver = ground._LAYERS_VERSION
    trees_stale = getattr(st, "_trees_ver", None) != layers_ver
    passable_stale = getattr(st, "_passable_ver", None) != layers_ver
    if not trees_stale and not passable_stale and all(hasattr(st, name) for name in _MECH_FLAGS):
        return
    active = getattr(st, "_active_slots", None)
    if active is None:
        # Empty scenario padding may have ability ID 0. Only present owners can fire.
        # Include residual records so that loading an in-flight snapshot is safe.
        active = torch.tensor([not (params.abilities[k]["passive"] or params.abilities[k].get("auto"))
                               for k in abilities.keys(params)] + [False], device=st.device)
    _classify_mechanics(st, active, params)


def _classify_mechanics(st, active, params=None):
    """Reuse only the immutable passport lookup across forks, never batch flags."""
    st._active_slots = active
    u = st.u
    dev = st.device
    # When both legacy flags are absent (fresh State, clone(), or invalidate_mechanic_flags()),
    # reclassify all mechanic flags together in a single host sync.
    layers_ver = ground._LAYERS_VERSION
    trees_stale = getattr(st, "_trees_ver", None) != layers_ver
    passable_stale = getattr(st, "_passable_ver", None) != layers_ver
    if not hasattr(st, "has_abilities") and not hasattr(st, "has_active_vortices"):
        need = list(_MECH_FLAGS)
    else:
        need = [name for name in _MECH_FLAGS
                if not hasattr(st, name)
                or (name == "has_trees" and trees_stale)
                or (name == "has_passable" and passable_stale)]
    if not need:
        return
    present = u["side"] > 0
    tensors = []
    if "has_abilities" in need:
        slots = torch.stack([u[f"ab{k}"] for k in range(abilities.SLOTS)])
        has_ab = (active[slots] & present).any()
        for k in range(abilities.SLOTS):
            ticking = (u[f"ab{k}_on"] > 0) | (u[f"ab{k}_cd"] > 0)
            has_ab = has_ab | (active[slots[k]] & ticking).any()
        for name in ("snap_s", "ab_en", "ab_rx"):
            if name in u:
                has_ab = has_ab | (u[name] != 0).any()
        if "snap_ab" in u:
            has_ab = has_ab | (u["snap_ab"] != -1).any()
        tensors.append(("has_abilities", has_ab))
    if "has_active_vortices" in need:
        has_vx = (u["vx_fx"] >= 0).any()
        for name in ("vx_q1", "vx_q2", "vk_p"):
            if name in u:
                has_vx = has_vx | (u[name] != 0).any()
        tensors.append(("has_active_vortices", has_vx))
    if "has_artillery" in need:
        has_art = torch.zeros((), dtype=torch.bool, device=dev)
        if "eng0" in u:
            has_art = has_art | (u["eng0"] > 0).any()
        if "rd" in u:
            has_art = has_art | u["rd"].any()
        if "sh_s" in u:
            has_art = has_art | (u["sh_s"] >= 0).any()
        if "sh_left" in u:
            has_art = has_art | (u["sh_left"] > 0).any()
        if "hole_m" in u:
            has_art = has_art | (u["hole_m"] > 0).any()
        if "lie_p" in u:
            has_art = has_art | (u["lie_p"] > 0).any()
        if "art_s" in u:
            has_art = has_art | (u["art_s"] < 1e6).any()
        if "artd_s" in u:
            has_art = has_art | (u["artd_s"] < 1e6).any()
        tensors.append(("has_artillery", has_art))
    if "has_magic" in need:
        has_mg = torch.zeros((), dtype=torch.bool, device=dev)
        for k in range(magic.SLOTS):
            for name in (f"sp{k}", f"bm{k}_s"):
                if name in u:
                    has_mg = has_mg | (u[name] >= 0).any()
            for name in (f"sp{k}_cd", f"sp{k}_on"):
                if name in u:
                    has_mg = has_mg | (u[name] > 0).any()
        for name in ("cq_k", "cast_k"):
            if name in u:
                has_mg = has_mg | (u[name] >= 0).any()
        if "bm_w" in u:
            has_mg = has_mg | (u["bm_w"] != 0).any()
        if "bm_hit" in u:
            has_mg = has_mg | u["bm_hit"].any()
        tensors.append(("has_magic", has_mg))
    if "has_trees" in need:
        if "terr" in u and ground.on(u):
            g_out, _, _ = ground._device(dev)
            mid = u["terr"][:, 0]
            has_tr = (g_out["has_trees"][mid.clamp(min=0)] & (mid >= 0)).any()
        else:
            has_tr = torch.zeros((), dtype=torch.bool, device=dev)
        tensors.append(("has_trees", has_tr))
    if "has_direct" in need:
        if "direct" in u and "range" in u:
            has_dr = (u["direct"] & present & (u["range"] > 0)).any()
        else:
            has_dr = torch.zeros((), dtype=torch.bool, device=dev)
        tensors.append(("has_direct", has_dr))
    if "has_contact_fx" in need:
        has_cfx = torch.zeros((), dtype=torch.bool, device=dev)
        if params is not None and direct.on(params):
            for j, i in direct.contact_rows(params):
                if f"cfx{j}_s" in u:
                    has_cfx = has_cfx | (u[f"cfx{j}_s"] > 0).any()
                for owner_k in ("ex_fx", "mfx", "sfx"):
                    if owner_k in u:
                        has_cfx = has_cfx | ((u[owner_k] == i) & present).any()
        elif params is None:
            for j in range(effects.CONTACT_SLOTS):
                if f"cfx{j}_s" in u:
                    has_cfx = has_cfx | (u[f"cfx{j}_s"] > 0).any()
                if f"cdd{j}_by" in u:
                    has_cfx = has_cfx | (u[f"cdd{j}_by"] >= 0).any()
        tensors.append(("has_contact_fx", has_cfx))
    if "has_passable" in need:
        has_ps = torch.zeros((), dtype=torch.bool, device=dev)
        if "terr" in u and ground.on(u) and ground.has_passable():
            p_tab = detour.passable_table(dev)
            mid = u["terr"][:, 0]
            has_ps = (p_tab[mid.clamp(min=0)] & (mid >= 0)).any()
        if "es_on" in u:
            has_ps = has_ps | u["es_on"].any()
        if "es_hold" in u:
            has_ps = has_ps | u["es_hold"].any()
        if "es_rt" in u:
            has_ps = has_ps | (u["es_rt"] > -1e8).any()
        if "pa_c" in u:
            has_ps = has_ps | (u["pa_c"] > 0).any()
        tensors.append(("has_passable", has_ps))
    vals = torch.stack([t for _, t in tensors]).tolist()
    for (name, _), v in zip(tensors, vals):
        setattr(st, name, bool(v))
    stale_bump = False
    if "has_trees" in need:
        had_ver = hasattr(st, "_trees_ver")
        st._trees_ver = layers_ver
        if trees_stale and had_ver:
            stale_bump = True
    if "has_passable" in need:
        had_pver = hasattr(st, "_passable_ver")
        st._passable_ver = layers_ver
        if passable_stale and had_pver:
            stale_bump = True
    if stale_bump:
        st._meta_version = getattr(st, "_meta_version", 0) + 1


def _clear_due_flags(st):
    vars(st).pop("_detour_plan_due", None)
    vars(st).pop("_detour_escape_due", None)
    vars(st).pop("_art_holes_due", None)
    vars(st).pop("_art_fire_due", None)


def step(st, orders, params=None, dt=None):
    """Advance every unfinished battle of st by one step (in place). orders: sim/orders.Orders."""
    params = params or load()
    dt = dt or params.dt
    if not torch.compiler.is_compiling():
        try:
            st.cfg = params.sim         # (the scripts read the config the battle runs with: scripts.game_line)
            prepare(st, params)
            has_pre_due = (getattr(st, "_detour_plan_due", None) is not None
                           or getattr(st, "_detour_escape_due", None) is not None
                           or getattr(st, "_art_holes_due", None) is not None
                           or getattr(st, "_art_fire_due", None) is not None)
            if not has_pre_due:
                _sync_due_flags(st, params, dt, orders)
            return _step_body(st, orders, params, dt)
        finally:
            _clear_due_flags(st)
    return _step_body(st, orders, params, dt)


_ART_ALIAS_KEYS = ("sh_s", "sh_left", "cellm", "hole_a", "hole_m", "hole_rd", "hole_t", "fw")
_COND_ALIAS_KEYS = frozenset((*detour.STATE, *detour.ESC_STATE, *_ART_ALIAS_KEYS))


def _cond_alias_keys():
    return _COND_ALIAS_KEYS


@torch.compiler.disable
def _art_land_dispatch(st, u, params, dt, front, depth, art_firing, noise):
    """Non-CG eager dispatcher for artillery land_idle vs land: reads due flags & has_artillery outside Dynamo
    and keeps conditionally mutated artillery tensor aliasing invariant across the resume graph."""
    prev = {k: u[k] for k in _ART_ALIAS_KEYS if k in u}
    art_info = {}
    if not getattr(st, "has_artillery", True):
        art_fire_due = False
        art_holes_due = False
    else:
        art_fire_due = getattr(st, "_art_fire_due", None)
        art_holes_due = getattr(st, "_art_holes_due", None)
    if art_fire_due is False:
        hp, kills, hits, knocks = artillery.land_idle(
            u, params, dt, front, depth, art_firing, info=art_info, holes_due=art_holes_due)
    else:
        hp, kills, hits, knocks = artillery.land(
            u, params, dt, front, depth, art_firing, noise=noise, info=art_info)
    for k, old_t in prev.items():
        if u[k] is old_t:
            u[k] = old_t.clone()
    return hp, kills, hits, knocks, art_info["own"], art_info["near"], art_info["touch"]


@torch.compiler.disable
def _art_launch_dispatch(st, u, pw, params, shots, volley_target, keep_t, lob):
    """Non-CG eager dispatcher for artillery.launch: reads due flags & has_artillery outside Dynamo."""
    if not getattr(st, "has_artillery", True):
        aim_holed_due = False
    else:
        art_holes_due = getattr(st, "_art_holes_due", None)
        art_fire_due = getattr(st, "_art_fire_due", None)
        aim_holed_due = False if (art_holes_due is False and art_fire_due is False) else None
    artillery.launch(u, pw, params, shots, volley_target, keep=keep_t, lob=lob, aim_holed_due=aim_holed_due)


def _step_body(st, orders, params, dt):
    u = st.u
    old = dict(u)
    live = ~st.done
    cg_mode = bool(getattr(st, "_cg_mode", False))
    # Canonicalize Stage 3 _MECH_FLAGS only inside compiled non-CG traces (zero Dynamo recompiles
    # on compaction/map switches, while keeping eager gating and CG capture flags intact).
    canon_mech = torch.compiler.is_compiling() and not cg_mode
    cal = params.sim
    R = params.battle
    spacing = cal["formation"]["spacing_m"]
    rect = bool(cal["contact"].get("rect_gap"))     # the formations' true rectangle gap (geometry.rect_gap)
    mdepth = geometry.melee_depth(cal)              # a formation in melee keeps room for its dead (geometry.dims)

    present = u["side"] > 0
    alive = present & (u["men"] > 0) & ~u["gone"]
    standing = alive & ~u["r"]
    same_side = u["side"][:, :, None] == u["side"][:, None, :]
    N = st.N
    eye = _eye_bool(N, st.device)
    slot = _arange_long(N, st.device)
    has_art = ("sh_s" in u) if canon_mech else getattr(st, "has_artillery", True)
    has_mg = getattr(st, "has_magic", True)
    has_trees = True if canon_mech else getattr(st, "has_trees", True)
    has_direct = True if canon_mech else getattr(st, "has_direct", True)
    has_cfx = True if canon_mech else getattr(st, "has_contact_fx", True)
    # the units the other side sees (stealth.py: not hidden at the last step's end; all of them without stealth)
    seen = stealth.seen(u)

    # (the skirmish run's far point shown in ox, oz last step - skirmish.show_far_point, below: the order's own point back)
    if "sk_shown" in u:
        u["ox"] = torch.where(u["sk_shown"], u["sk_ox"], u["ox"])
        u["oz"] = torch.where(u["sk_shown"], u["sk_oz"], u["oz"])
    # --- orders --- (KEEP: the order in force goes on)
    take = standing & (orders.kind != O.KEEP)
    has_ab = (True if canon_mech else getattr(st, "has_abilities", True)) or abilities.RECEIVED is not None
    snare, busy = (abilities.snared(u, params), abilities.busy(u, params)) if has_ab else (None, None)
    if snare is not None or busy is not None:
        # (31.10.2026, the Warp Grinders; the last step's records and timers) a snared unit (abilities.snared: Seismic
        # Snare - the game's program sim/evidence/diag_roster/wh2_dlc14_skv_inf_warp_grinder_0/mechanic.md T2) refuses an order
        # to move and an attack on a target not within reach - in contact (hit_sec, else its melee flag) or, for a
        # shooter, within its range; the owner of an active loop-stance ability (abilities.busy) refuses every order.
        # The order in force of either is dropped to a halt the same way (the probe 'grinder', tmp/old-build/diag_grinder:
        # snared swordsmen stopped at once and stood on after the 13 s; the Grinders did not take up a move given
        # during Warp-Quake): an attack on a target within reach stays
        def in_reach(tg):
            ti0 = tg.clamp(min=0)
            if "hit_sec" in u:
                hs = u["hit_sec"].reshape(u["men"].shape[0], N, N)
                touching = (hs.gather(2, ti0[:, :, None]).squeeze(2) > 0) | (
                    hs.transpose(1, 2).gather(2, ti0[:, :, None]).squeeze(2) > 0)
            else:
                touching = u["m"].bool()
            d_t = torch.sqrt((u["x"].gather(1, ti0) - u["x"]) ** 2 + (u["z"].gather(1, ti0) - u["z"]) ** 2)
            return (tg >= 0) & (touching | ((u["range"] > 0) & (d_t <= u["range"])))
        held = torch.zeros_like(take)
        if snare is not None:
            held = held | snare
            take = take & ~(snare & ((orders.kind == O.MOVE) | (orders.kind == O.WITHDRAW)
                                     | ((orders.kind == O.ATTACK) & ~in_reach(orders.target))))
        if busy is not None:
            held = held | busy
            take = take & ~busy
        k_in = u["order_kind"]
        drop = held & ((k_in == O.MOVE) | (k_in == O.WITHDRAW) | ((k_in == O.ATTACK) & ~in_reach(u["order_target"])))
        u["order_kind"] = torch.where(drop, torch.full_like(k_in, O.HOLD), k_in)
        u["order_target"] = torch.where(drop, torch.full_like(u["order_target"], -1), u["order_target"])
    passable = (True if canon_mech else getattr(st, "has_passable", True)) and ground.passable_on(u, params)
    if passable:
        # 'cannot stand' (ground.blocked, the map's passable.npz; sim/config/sim.json terrain.passable): the game refuses a
        # move / withdraw order whose point (the formation's centre) is on such a node whole - the unit does not move, its
        # ordered position stays (the probe 31.10, sim/evidence/diag_map/scan.md: 5 of 5 on land, deep water and the river's
        # closed wings). The order in force goes on (its face and width too: the order is not taken)
        refused = take & ((orders.kind == O.MOVE) | (orders.kind == O.WITHDRAW)) & ground.blocked(u, orders.x, orders.z)
        take = take & ~refused
        if "blk_o" in u:
            u["blk_o"] = u["blk_o"] + refused.float()
    kind = torch.where(take, orders.kind, u["order_kind"])
    tgt = torch.where(take, orders.target, u["order_target"])
    # A withdraw always runs, whatever the order's run flag: in the game the companion and the bridge give it at a run
    # (exchange.orders_list, goto_location(point, true); the gate's withdrawing units ran 89 % of their seconds at 3.0
    # m/s median, sim/evidence/audit_orders), as ai_like gives it. Before, the network's withdraw walked here (decide.to_orders
    # keeps the run flag of MOVE and ATTACK only) and ran in the game.
    run = torch.where(take, orders.run | (orders.kind == O.WITHDRAW), u["order_run"])
    # (an attack order on a hidden enemy is no order, as on a dead one: stealth.py)
    t_ok = ((tgt >= 0) & alive.gather(1, tgt.clamp(min=0)) & seen.gather(1, tgt.clamp(min=0))
            & ~same_side.gather(2, tgt.clamp(min=0)[:, :, None]).squeeze(2))
    kind = torch.where((kind == O.ATTACK) & ~t_ok, torch.full_like(kind, O.HOLD), kind)
    tgt = torch.where(kind == O.ATTACK, tgt, torch.full_like(tgt, -1))
    # --- spells (magic.py; sim/config/sim.json magic): the winds flow, casts asked (magic.request) start, a caster out of
    # range runs in, one winding up stands; their orders here replace the given ones ---
    cast_move = None
    magic_on = magic.on(params) and "cast_k" in u
    if magic_on and has_mg:
        # a cast ordered (Orders.ability SPELL_AT + k at Orders.cast_target: the network's) is asked of the caster now
        magic.request(u, orders.spell(), orders.cast_target)
        kind, tgt, run, cast_move, cast_x, cast_z = magic.steer(u, params, dt, kind, tgt, run, standing, alive, same_side)
    elif magic_on:
        w_cal = magic.cal(params).get("winds") or {}
        flow_dt = float(w_cal.get("flow_per_s", 0.0)) * dt
        flow = torch.minimum(torch.full_like(u["wm_res"], flow_dt), u["wm_res"].clamp(min=0))
        u["wm_cur"] = u["wm_cur"] + flow
        u["wm_res"] = u["wm_res"] - flow
        if w_cal.get("current_cap") is not None:
            u["wm_cur"] = u["wm_cur"].clamp(max=float(w_cal["current_cap"]))
    point = (kind == O.MOVE) | (kind == O.WITHDRAW)
    # another order than the one in force (kind, target or a point moved over 1 m): ends a latched leave (below)
    new_order = (kind != u["order_kind"]) | (tgt != u["order_target"]) | (
        take & point & (((orders.x - u["ox"]) ** 2 + (orders.z - u["oz"]) ** 2) > 1.0))
    # (the skirmish run's cut, skirmish.py: another kind, another target or a point moved new_point_m or more)
    sk_cal = cal.get("skirmish") or {}
    sk_new = (kind != u["order_kind"]) | (tgt != u["order_target"]) | (take & point & (
        ((orders.x - u["ox"]) ** 2 + (orders.z - u["oz"]) ** 2)
        >= knobs.get(u, "sk_new_point_m", float(sk_cal.get("new_point_m", 5.0))) ** 2))
    u["ox"] = torch.where(take & point, orders.x, u["ox"])
    u["oz"] = torch.where(take & point, orders.z, u["oz"])
    if cast_move is not None:
        u["ox"] = torch.where(cast_move, cast_x, u["ox"])
        u["oz"] = torch.where(cast_move, cast_z, u["oz"])
    # A new order (another kind, or another attack target) makes a shooter aim again (missile.aim_reset_on_order;
    # measured: a firing unit given one in the game shoots its next 10 s at 0.6-0.75 of the rate of one given none).
    # By category, measured (missile.order_quiet_why): direct fire and throwing weapons lose nothing (rt_s 0: loaded men
    # fire at the new target at once); arcing fire already aiming keeps quiet_s (8.5 s) without a shot from each new
    # order whatever its reload (the window does not hide in it), then fires by its reload.
    changed = (kind != u["order_kind"]) | (tgt != u["order_target"])
    if cal["missile"].get("aim_reset_on_order"):
        own_rt = u["rt_s"] >= 0
        u["aim"] = torch.where(changed, torch.where(own_rt, torch.minimum(u["aim"], u["aim_s"] - u["rt_s"]),
                                                    torch.zeros_like(u["aim"])), u["aim"])
        if cal["missile"].get("burst_cut_reload"):
            # a burst weapon given a new order mid-burst ends the burst: the men who had begun it reload from the cut
            # (the cycle less the burst), the others stay loaded; a new full burst once loaded and spun up
            # (missile.burst_cut_reload; the ratlingrt / ratlingrt2 probes)
            missile.burst_cut(u, changed, float(cal["missile"].get("burst_cut_spread_s") or 0.0))
    u["order_kind"], u["order_target"], u["order_run"] = kind, tgt, run
    face_new = torch.zeros_like(take)
    if "oface" in u:
        # the facing to stand at (Orders.face snapped to the game's 64 sectors, orders.snap_face; -1 none): a new order
        # (not KEEP) replaces it; another facing restarts the re-form's clock (the same one re-issued does not)
        face = torch.where(take, O.snap_face(orders.face), u["oface"])
        # a facing order given now (another facing than the one in force; the same one re-given is no new order, as a
        # move point within 1 m): in melee it opens the melee exit's window below (contact.face_breakoff)
        face_new = take & (face >= 0) & (face != u["oface"]) & (kind != O.ATTACK)
        u["oface_s"] = torch.where(face != u["oface"], torch.zeros_like(u["oface_s"]), u["oface_s"])
        u["oface"] = face
    rf = cal["formation"].get("reform") or {}
    if rf.get("on") and "wnew" in u:
        # A new width (Orders.width; reform.py; sim/config/sim.json formation.reform): a width order given now starts the
        # re-form from the width in force over the game's time; the box changes evenly over it, a held unit keeps its
        # front rank in place. In melee it is the facing's move order: it opens the melee exit's window below
        # (contact.face_breakoff), the unit stays in contact.
        width_new = reform.order(u, orders.width, take, kind, run, point, rf, spacing)
        face_new = face_new | width_new
        reform.advance(u, dt, spacing, standing & (kind == O.HOLD) & ~u["mv"], mdepth)
    br_cal = cal["melee"].get("brace_reform") or {}
    if br_cal.get("on") and "brf" in u:
        # The brace's re-form (melee.brace_reform; sim/evidence/reissue): a unit standing out of melee that takes another
        # point (a move over 1 m off the one in force), another facing or another width loses its brace while its men
        # walk to their new places and settle_s after (rf 1 -> 3, battle's end of step); a point farther than reform_m is
        # a march - braced again as it stands at the point (rf 2). The same order re-given, a halt and an attack: none.
        trig = (standing & ~u["mv"] & ~u["m"] & (kind != O.ATTACK)
                & ((take & point & new_order) | face_new))
        far = point & (((u["ox"] - u["x"]) ** 2 + (u["oz"] - u["z"]) ** 2) > float(br_cal["reform_m"]) ** 2)
        u["brf"] = torch.where(trig, torch.where(far, torch.full_like(u["brf"], 2), torch.ones_like(u["brf"])), u["brf"])
        u["unbr_s"] = torch.where(trig, torch.zeros_like(u["unbr_s"]), u["unbr_s"])
    if "order_s" in u:
        # the order's clock (contact.fresh_incidental, melee.py): a new order given in melee starts it at 0, out of
        # melee at the window (an order given before the fight is not a fresh order in melee)
        win = float(R.get("melee_breakoff_secs", 0.0))
        u["order_s"] = torch.where(new_order, torch.where(u["m"], torch.zeros_like(u["order_s"]),
                                                          torch.full_like(u["order_s"], win)), u["order_s"] + dt)

    # --- contacts ---
    pw = geometry.pairwise(u, spacing, rect=rect, melee_depth=mdepth)
    if terrain.on(u):
        # the ground's height (terrain.py; a battle without a height map: none of it, bit for bit): the ground under j's
        # centre less i's - melee and missile damage, the launch angle, the line of fire past friends and the ground
        pw["dh"] = terrain.pair_dh(u)
    both = alive[:, :, None] & alive[:, None, :]
    # Formations touch when their edges overlap by -reach_m (the game's formations step into each other at the
    # contact); a lone man (a lord) stops at a formation's edge (contact.lord_reach_m). Units already fighting stay in
    # contact a little longer (contact.hold_m; with contact.engage two formations stay in contact while their outer men
    # are within the database's formed combat distance: geometry.contact_limit).
    lim = geometry.contact_limit(u, pw, cal["contact"], R, spacing)
    # The rout's exit (contact.rout_pin_s; sim/config/sim.json contact.rout_pin_why): a formation that began to rout in
    # melee keeps its men in contact for rout_pin_s seconds - the contact test does not count the way it has run since
    # (rpin_d), so the enemies it fought go on striking it (at the pursuit rate, melee.py) while it pulls away.
    gap_c = pw["gap"]
    if cal["contact"].get("rout_pin_s") and "rpin_s" in u:
        back = torch.where(alive & u["r"] & (u["rpin_s"] > 0), u["rpin_d"], torch.zeros_like(u["rpin_d"]))
        gap_c = gap_c - back[:, :, None] - back[:, None, :]
    touch = pw["enemy"] & both & (gap_c <= lim)
    # The pursuit's reach (contact.pursue_gap_m; sim/config/sim.json contact.pursue_gap_why; absent / 0: off): a router
    # stays in contact with a formation chasing it - a standing enemy, not a missile unit, with an attack order on it -
    # while their formations' edges are within pursue_gap_m (the pursuers' men pick charge targets among the routing
    # mob's men within the database's pursue_charge_max_unit_separation 8 m, and the mob strings out ~8 m beyond its box);
    # the chaser strikes it (melee.py: the pursuit's rate), the router counts as in melee (u["m"] below), the chaser's own
    # melee flag is not lit by it (the game's: off 5 s after the rout). touch_geo: the contacts without these pairs (the
    # missiles' contact test, the chaser's melee flag).
    touch_geo = touch
    chase_touch = torch.zeros_like(touch)
    pursue_gap = float(cal["contact"].get("pursue_gap_m") or 0.0)
    if pursue_gap > 0:
        chaser = alive & ~u["r"] & (kind == O.ATTACK) & (tgt >= 0) & (u["range"] <= 0)
        onto = tgt[:, :, None] == slot[None, None, :]
        chase_touch = (chaser[:, :, None] & onto & (alive & u["r"])[:, None, :] & pw["enemy"]
                       & (pw["gap"] <= pursue_gap))
        chase_touch = chase_touch | chase_touch.transpose(1, 2)
        touch = touch | chase_touch
    # Stuck men (contact.rout_stuck; sim/config/sim.json contact.rout_stuck_why; absent / off: none): a router whose men ran
    # into a standing enemy formation leaves stk_n of them among its men (below, after the melee) - they stay in contact
    # with it wherever the rest of the router is: it strikes them (melee.py), the router counts as in melee, the striker's
    # own flag is not lit by them (the game's bystanders: off).
    stuck_cal = cal["contact"].get("rout_stuck") or {}
    stuck_touch = torch.zeros_like(touch)
    if stuck_cal.get("on") and "stk_n" in u:
        k_of = u["stk_k"].clamp(min=0)
        k_ok = alive.gather(1, k_of) & ~u["r"].gather(1, k_of)
        has = alive & u["r"] & (u["stk_n"] > 0) & (u["stk_k"] >= 0) & k_ok
        u["stk_n"] = torch.where(has, u["stk_n"], torch.zeros_like(u["stk_n"]))
        among = has[:, None, :] & (u["stk_k"][:, None, :] == slot[None, :, None])
        stuck_touch = (among | among.transpose(1, 2)) & pw["enemy"]
        touch = touch | stuck_touch
    # Leaving melee: a withdraw order, or any unit told to move contact.leave_m or more away (0: off).
    # It walks out of the fight: it strikes nobody and is not held in place, the enemies in contact
    # still strike it (measured in the game, sim/config/sim.json contact.why).
    leave_m = float(cal["contact"].get("leave_m", 0.0))
    point_d = torch.sqrt((u["ox"] - u["x"]) ** 2 + (u["oz"] - u["z"]) ** 2)
    far_point = point_d >= leave_m
    if cal["contact"].get("leave_away_only"):
        # A move order through the enemy it touches is not a leave (contact.leave_away_only; the probe tmp/old-build/probes7
        # P3: spearmen ordered to walk to a point 60 m beyond the clanrat spearmen attacking them, as CA's planner
        # does, fought on - 213 / 317 / 521 HP dealt at 0-5 / 5-15 / 15-30 s, the simulator's leaver none): it leaves
        # only when its point lies away from every enemy it touches (the way to the point at more than 90 deg from
        # the way to that enemy's centre).
        mdx, mdz = u["ox"] - u["x"], u["oz"] - u["z"]
        dx, dz = u["x"][:, None, :] - u["x"][:, :, None], u["z"][:, None, :] - u["z"][:, :, None]
        toward = (mdx[:, :, None] * dx + mdz[:, :, None] * dz) > 0
        # A point away from every enemy it touches is a leave from contact.leave_away_m on (the fresh-order probe,
        # tmp/old-build/charge-probe/runs/20261008-145559 / -145641: swordsmen in melee told to walk 5 m back turned about
        # and struck nothing for 21-25 s, 2 lanes of 2; sim/config/sim.json contact.leave_away_why); absent: leave_m.
        away_m = float(cal["contact"].get("leave_away_m", leave_m))
        far_point = ~(touch & toward).any(2) & (point_d >= away_m)
        if cal["contact"].get("missile_leave_any"):
            # A formation with a missile weapon leaves on a move leave_m or more away whatever its direction, through
            # the enemy too, given before the contact or in it (contact.missile_leave_any; sim/config/sim.json
            # contact.missile_leave_why: the 72 gate battles, the game AI's shooters in melee under a run move
            # 10-1000 m away moved 0.92 of the seconds at 2.3 m/s with the point through the nearest enemy, 0.96 at
            # 3.0 m/s with it away; P3 above - spearmen that fought on - is a melee unit's)
            far_point = far_point | ((u["range"] > 0) & (u["men0"] > 1) & (point_d >= leave_m))
        if cal["contact"].get("move_melee_leave") and "order_s" in u:
            # A move order given in melee is a leave in any direction, through the enemy too (contact.move_melee_leave;
            # the meleeorders probe, tmp/old-build/charge-probe/runs/20261008-162358 / -162441: swordsmen in melee told to run
            # 5 / 15 / 40 m ahead through the clanrats or 5 / 15 m aside struck 0-17 HP/s in 0-5 s and none at 5-20 s,
            # moving all the time, 7 lanes of 7, then fought again at 20-30 s - the 24 s window). One given before the
            # contact keeps pushing and fighting (P3 above; R3: walking into the target 0.70 of attacking): order_s
            # starts at the window for an order given out of melee.
            in_melee = u["order_s"] < float(R.get("melee_breakoff_secs", 0.0))
            far_point = far_point | (in_melee & (point_d >= away_m))
    leaving = (kind == O.WITHDRAW) | ((kind == O.MOVE) & far_point & (leave_m > 0))
    # A move given before the contact (contact.pre_order_free; sim/config/sim.json contact.shootcontact_why): a
    # formation with a missile weapon that an enemy catches while it already carries out a move or withdraw - one given
    # out of melee (its order clock order_s started at the window, melee_breakoff_secs) or over the window before its
    # exit began - is not held (pin_s) and the 24 s window (breakoff) does not drop its order: it goes on to its point
    # (the shootcontact probe: archers and crossbowmen walking / running 300 m away from clanrats that caught them kept
    # moving all 75 s, 4 lanes of 4); at its point the move is over (no leave_latch) and it fights. A move given in
    # melee keeps both (the wavemiss2 probe: such a shooter strikes back 25-35 s after the order).
    # pre_move: such a move of such a formation (contact.leave_run_missile below uses it too).
    pre_move = torch.zeros_like(leaving)
    if "order_s" in u and "exit_s" in u:
        win = float(R.get("melee_breakoff_secs", 0.0))
        pre_move = ((u["range"] > 0) & (u["men0"] > 1) & ((kind == O.MOVE) | (kind == O.WITHDRAW))
                    & ((u["order_s"] - u["exit_s"]) >= win - 0.5 * dt))
    pre_order = pre_move if cal["contact"].get("pre_order_free") else torch.zeros_like(leaving)
    if cal["contact"].get("leave_latch") and "exit_s" in u:
        # A move that began as a leave in contact stays one while its order stands (contact.leave_latch): arrived at
        # a near point, the unit still strikes nobody until the 24 s window drops the order (the same probe: the
        # 5 m leavers stood chased at their point, moving, 0 HP dealt until 21-25 s, then fought on).
        leaving = leaving | ((kind == O.MOVE) & (u["exit_s"] > 0) & ~new_order & ~pre_order)
    if cal["contact"].get("attack_leave"):
        # An attack order on an enemy it does not touch, its edge contact.leave_m or more away, given to a formation
        # without a missile weapon that touches a standing enemy, is a leave too (contact.attack_leave;
        # sim/config/sim.json contact.attack_leave_why): it walks off towards its target, strikes nobody, is held
        # pin_melee_s and chased like a withdraw; the 24 s window (breakoff) drops the order if it is still in contact
        # then. Any direction: through the enemy or away. A lone man (a lord) too (contact.attack_leave_lord; sim/config/
        # sim.json contact.attack_leave_lord_why: the network's lord in melee told to attack an enemy 15 m or more away
        # walks off and barely strikes in the game) - not held (pin: formations only), leave_taken the formations'.
        ti_a = tgt.clamp(min=0)[:, :, None]
        tgt_away = ~touch.gather(2, ti_a).squeeze(2) & (pw["gap"].gather(2, ti_a).squeeze(2) >= leave_m)
        fighting = (touch & standing[:, None, :]).any(2)
        who = (u["men0"] > 1) | bool(cal["contact"].get("attack_leave_lord"))
        if cal["contact"].get("attack_leave_melee") and "order_s" in u:
            # Only an attack order given in melee is a leave (contact.attack_leave_melee; sim/config/sim.json
            # contact.attack_leave_melee_why; reverse/notes/melee_turn.md 2.2-2.5: the exit's 'do not strike' state is
            # set by a new order, for the enemies touching the unit then): a unit caught on its way under an attack
            # order given out of melee (its order clock started at the window) fights whoever strikes it and walks on
            # to its target (retarget_walk below).
            who = who & (u["order_s"] < float(R.get("melee_breakoff_secs", 0.0)))
        leaving = leaving | ((kind == O.ATTACK) & (tgt >= 0) & tgt_away & fighting & (u["range"] <= 0)
                             & who & (leave_m > 0))
    # --- the skirmish mode (skirmish.py; sim/config/sim.json skirmish): a shooter with the mode on runs, over its order
    # and without shooting, while an enemy moving at it is within its gap; caught, it goes on running - a leave ---
    sk_run = torch.zeros_like(standing)
    if sk_cal.get("on") and "skr" in u:
        in_touch = standing & (touch & standing[:, None, :]).any(2)
        sk_run, sk_x, sk_z = skirmish.update(u, pw, standing, in_touch, st.bounds, sk_cal, spacing, st.t, dt,
                                             new_order=sk_new if sk_cal.get("order_cuts", 1) else None)
        if sk_cal.get("melee_run"):
            leaving = leaving | (sk_run & in_touch)
    if cal["contact"].get("engage") and cal["contact"].get("engage_release"):
        # The engage hold is for units that stay fighting (contact.engage_release; sim/config/sim.json
        # contact.engage_release_why): a pair where either unit leaves (a withdraw, a far move, an attack_leave, a
        # skirmish run) or has an attack order on another unit touches only by the old hold (reach_m + hold_m). The
        # chase and the rout's stuck men keep their own contacts.
        other = (kind == O.ATTACK)[:, :, None] & (tgt >= 0)[:, :, None] & (tgt[:, :, None] != slot[None, None, :])
        rel = leaving[:, :, None] | other
        rel = rel | rel.transpose(1, 2)
        lim_old = geometry.contact_limit(u, pw, cal["contact"], R, spacing, engage=False)
        drop = rel & (gap_c > lim_old) & ~chase_touch & ~stuck_touch
        touch = touch & ~drop
        touch_geo = touch_geo & ~drop
    striker = standing & ~leaving
    if cal["contact"].get("hold_breakoff") and "brk_s" in u:
        # A hold does not close the melee exit's window (contact.hold_breakoff; sim/config/sim.json
        # contact.hold_breakoff_why): a formation without a missile weapon given in melee a leave (a withdraw, a far
        # move, an attack_leave) or an attack on an enemy it does not touch, then a hold while still in melee, strikes
        # nobody until the database's melee_breakoff_secs (24 s) from that first order are over, then fights as any
        # held unit (the holdmelee probe, tmp/old-build/charge-probe/runs/20261011-090746 and -090858: swordsmen halted 3 / 10 s
        # after a run 15 m back or an attack on clanrats 4 m aside dealt 0 HP for 10-25 s, 6 lanes of 6, back from
        # 25-26 s after the first order; a plain halt fought on). brk_s: seconds left of that window. Another order
        # (not a hold) ends it; the other rules (fresh_incidental, leave_latch, breakoff) go on as they were.
        # A lone man (a lord) too (contact.hold_breakoff_lord; sim/config/sim.json contact.hold_breakoff_lord_why: the
        # holdlord probe - the General told in melee to attack clanrats 25 m aside, halted 3 s later, struck the
        # clanrats he touched nothing for 15 s after the halt and fought again 22.5 s / over 40 s after the attack order).
        win = float(R.get("melee_breakoff_secs", 0.0))
        form = ((u["men0"] > 1) | bool(cal["contact"].get("hold_breakoff_lord"))) & (u["range"] <= 0)
        ti_b = tgt.clamp(min=0)[:, :, None]
        att_other = (kind == O.ATTACK) & (tgt >= 0) & ~touch.gather(2, ti_b).squeeze(2)
        begin = new_order & u["m"] & standing & form & (leaving | att_other)
        hold_on = new_order & take & (orders.kind == O.HOLD) & u["m"]      # (an order, not a dead target's hold)
        u["brk_s"] = torch.where(begin, torch.full_like(u["brk_s"], win),
                                 torch.where(new_order & ~hold_on, torch.zeros_like(u["brk_s"]),
                                             (u["brk_s"] - dt).clamp(min=0)))
        striker = striker & ~((kind == O.HOLD) & (u["brk_s"] > 0) & form)
    # (blows do not fall on a hidden enemy - in contact it is revealed at the step's end: stealth.py)
    strike = touch & striker[:, :, None] & seen[:, None, :]
    if cal["contact"].get("face_breakoff") and "fbk_s" in u:
        # A facing order in melee is a move order (the game's goto_location_angle_width): it opens the melee exit's window
        # (contact.face_breakoff; sim/config/sim.json contact.face_breakoff_why; sim/evidence/diag_g49/turn_melee/mechanic.md).
        # A formation given a new facing while it touches a standing enemy starts no blow on every enemy it touches then
        # for the database's melee_breakoff_secs (24 s; per enemy unit - fbk_s [B, N * N], row i the unit, column j the
        # enemy - kept while that enemy is within enemy_melee_neighbour_radius, 100 m: parted and met again, still none),
        # and for the first melee_breakoff_total_immunity_secs (10 s; fim_s) strikes nobody but its order's target (a
        # facing has none). An attack order on that enemy ends its window at once; another facing restarts both; a hold
        # neither opens nor ends them. The enemy strikes it as before; its defence, attack and morale are untouched.
        win = float(R.get("melee_breakoff_secs", 0.0))
        imm = float(R.get("melee_breakoff_total_immunity_secs", 0.0))
        near_m = float(R.get("enemy_melee_neighbour_radius", 1e9))
        fbk = u["fbk_s"].view(st.B, N, N)
        engaged_now = standing & (touch & standing[:, None, :]).any(2)
        begin_f = face_new & engaged_now & (u["men0"] > 1)
        pair_new = begin_f[:, :, None] & touch & pw["enemy"] & standing[:, None, :]
        attacked = (kind == O.ATTACK)[:, :, None] & (tgt[:, :, None] == slot[None, None, :])
        fbk = torch.where(pair_new, torch.full_like(fbk, win),
                          torch.where(attacked | (pw["dist"] > near_m), torch.zeros_like(fbk), (fbk - dt).clamp(min=0)))
        u["fbk_s"] = fbk.reshape(st.B, N * N)
        u["fim_s"] = torch.where(begin_f, torch.full_like(u["fim_s"], imm), (u["fim_s"] - dt).clamp(min=0))
        strike = strike & ~(fbk > 0) & ~((u["fim_s"] > 0)[:, :, None] & ~attacked)
    # A lone man chasing a lone router (the enemy lord after our lord) strikes him only within his own reach - the
    # regular contact -, not across the pursuit's box gap (the routing mob strings out beyond its box, a lone man does
    # not); the router's melee flag keeps the chase (lone_rout.strike_cut, sim/config/sim.json contact.lone_rout own_reach)
    strike = strike & ~lone_rout.strike_cut(cal["contact"], u["men0"], chase_touch, touch_geo)
    engaged = standing & (touch & standing[:, None, :]).any(2)
    # Pinned: a missile unit leaving melee stays held where it is (not striking, struck) until it has been leaving in
    # contact for contact.pin_s seconds; a unit without a missile weapon for contact.pin_melee_s (absent: 0, not held:
    # it walks out unless it is chased, below); a lone man (a lord) is not held (sim/config/sim.json contact.pin_why;
    # pin_s is 0 there: the game's shooters move from the order on).
    pin_s = knobs.get(u, "pin_s", float(cal["contact"].get("pin_s", 0.0)))
    pin_melee_s = knobs.get(u, "pin_melee_s", float(cal["contact"].get("pin_melee_s", 0.0)))
    in_exit = leaving & engaged & (u["men0"] > 1)
    hold_for = torch.where(u["range"] > 0, knobs.full_like(u["leave_s"], pin_s),
                           knobs.full_like(u["leave_s"], pin_melee_s))
    stuck = in_exit & (hold_for > 0) & ~pre_order
    pinned = stuck & (u["leave_s"] < hold_for)
    u["leave_s"] = torch.where(stuck, u["leave_s"] + dt, torch.zeros_like(u["leave_s"]))
    # The melee exit's window (the database's melee_breakoff_secs, 24 s; contact.breakoff on): a unit still touching
    # an enemy that long after it began to leave melee drops its order and fights again (the melee probe,
    # tmp/old-build/movelords: chased swordsmen and spearmen struck nothing for 24 s after a withdraw order, then fought on).
    # exit_s: seconds since it began to leave in contact, out of contact too, while it keeps leaving.
    # A lone man (a lord) too (contact.breakoff_lord; the leave probe: the Empire General leaving clanrats that chase
    # him stood and fought 24-25 s after the order; sim/config/sim.json contact.breakoff_lord_why) - he is still never
    # held (pin) and leave_taken stays the formations'.
    exit_now = in_exit
    if cal["contact"].get("breakoff_lord"):
        exit_now = leaving & engaged
    if "exit_s" in u:
        u["exit_s"] = torch.where(leaving & (exit_now | (u["exit_s"] > 0)), u["exit_s"] + dt, torch.zeros_like(u["exit_s"]))
    # (the order is dropped at the end of this step: it fights from the next one)
    brk = float(R.get("melee_breakoff_secs", 0.0)) if cal["contact"].get("breakoff") and "exit_s" in u else 0.0
    broke_off = (exit_now & (u["exit_s"] >= brk) & ~pre_order) if brk > 0 else None
    # The chase (contact.chase; sim/evidence/open_battle/spec.md 2, sim/evidence/open_melee/spec.md R4): a unit with an attack order
    # on an enemy that is leaving melee in contact with it is not held in the fight: it follows the leaver at its own
    # speed (closing up whenever the formations overlap by less than contact.reach_m) and strikes it while they touch -
    # so a chased unit stays in contact and the 24 s window drops its order, an unchased one walks out (the game's
    # probe: out of contact ~4 s after a withdraw order without a chaser; with one the chasers ran 10-15 m behind,
    # centre to centre, and kept striking until the window).
    chasing = torch.zeros_like(leaving)
    if cal["contact"].get("chase"):
        ti0 = tgt.clamp(min=0)
        chasing = (engaged & (kind == O.ATTACK) & (tgt >= 0) & leaving.gather(1, ti0)
                   & touch.gather(2, ti0[:, :, None]).squeeze(2))
        if cal["contact"].get("chase_walk") and cal["contact"].get("retarget_walk"):
            # The chase of a walker (contact.chase_walk; sim/config/sim.json contact.chase_walk_why): an enemy in contact
            # that walks on to its own attack's target (retarget_walk below: not a leave, it fights on) is followed the
            # same way - the men's free fight keeps its target while that one moves slower than the man's walk
            # (reverse/notes/hold_rate.md 2.2, 14307f80c) - so the attacker stays on it instead of falling behind.
            on_t = touch.gather(2, ti0[:, :, None]).squeeze(2)
            walks_on = (engaged & ~leaving & (kind == O.ATTACK) & (tgt >= 0) & ~on_t & (u["men0"] > 1)
                        & (u["range"] <= 0))
            chasing = chasing | (engaged & (kind == O.ATTACK) & (tgt >= 0) & walks_on.gather(1, ti0) & on_t)
    speed =torch.sqrt(u["vx"] ** 2 + u["vz"] ** 2)
    # --- innate effects (attributes, passives, game-fired timed passives: sim/config/effects.json): their
    # stats and rule flags hold for this step ---
    innate = effects.apply(u, params, dt, standing, engaged, pw["dist"], same_side)
    # (effects.speed_add) the innate speed factor, (v - 1) sum and count: the abilities add theirs to them
    fx_speed = innate.pop(effects.SPEED, None)
    g_share = None
    if ground.on(u):
        # the ground under the men (ground.py; a map without a ground layer: none): the database's multipliers of the
        # walk / run and the melee attack by each man's cell, laid with the step's effects (effects.restore puts them back)
        g_share = ground.shares(u, pw["front"], pw["depth"], params)
        g_speed, g_attack = ground.factors(u, g_share, params)
        u["walk"], u["run"] = u["walk"] * g_speed, u["run"] * g_speed
        u["attack"] = u["attack"] * g_attack
    # The melee clock: seconds since the contact began; it goes on through gaps out of contact shorter than
    # contact.reset_s (the game: pull-outs of 4-7 s do not restart a fight, tmp/old-build/cyclecharge).
    reset_s = float(cal["contact"].get("reset_s", 0.0))
    fresh = engaged & (u["contact_s"] <= 0)              # its fight starts this step
    # The opening once a battle (contact.opening_once; sim/config/sim.json contact.opening_once_why): a formation's
    # opening - the wave (melee.py, its clock melee_s: seconds in melee over the whole battle, never reset) and the
    # first strike below - comes at its first contact of the battle only; back in melee after any time out it fights at
    # the steady rate from the first second (the recontact probe: swordsmen charging clanrats again after 2-80 s out
    # struck 0.24-1.35 of their 10-20 s rate in the first 3 s, their first contact 2.87).
    opened = torch.zeros_like(fresh)
    # (charge.first_runup_m) a unit's first fight of the battle: its seconds in melee before this step, up to the
    # charge's order_grace_s (the attack order may come just after the contact it ran into)
    virgin = (u["melee_s"] <= float(cal["charge"]["order_grace_s"])) if "melee_s" in u else None
    if "melee_s" in u:
        if cal["contact"].get("opening_once"):
            opened = (u["melee_s"] > 0) & (u["men0"] > 1)
        u["melee_s"] = torch.where(engaged, u["melee_s"] + dt, u["melee_s"])
    u["out_s"] = torch.where(engaged, torch.zeros_like(u["out_s"]), u["out_s"] + dt)
    u["contact_s"] = torch.where(engaged, u["contact_s"] + dt,
                                 torch.where(u["out_s"] < reset_s, u["contact_s"], torch.zeros_like(u["contact_s"])))
    # --- the charge (CA Feature Focus #2, sim/evidence/charge/spec.md): an attack order and a run-up - charge.min_runup_m
    # run at charge.min_speed_share of the run speed or faster - give the full charge bonus at the contact (an
    # attack order given within charge.order_grace_s after the contact still counts); it fades on its own clock,
    # linear to 0 over charge_decay_duration from the first blow, in contact or out of it; a new charge restarts it.
    ccal = cal["charge"]
    decay = R["charge_decay_duration"]
    hold_s = impact.charge_hold(params)
    if hold_s > 0 and "size_k" in u:
        # (contact.impact wave charge_hold_s; impact.charge_hold) a horse's charge multiplier holds while he still rides in
        # his charge after the landing - the program refreshes each man's deadline (now + decay) every tick of his
        # charge - and decays from then (the cavalry: size medium)
        keep = engaged & (u["size_k"] == 2) & (u["contact_s"] < hold_s)
        u["charge"] = torch.where(keep, u["charge"], u["charge"] - dt / decay).clamp(min=0)
    else:
        u["charge"] = (u["charge"] - dt / decay).clamp(min=0)
    # The attack target is already fighting another of our units (charge.free_target_only; sim/evidence/open_battle/spec.md
    # 5): the way in is blocked by our own men - no charge sprint and no charge (CA: no charge when the path is blocked
    # by one's own unit; the recordings: 2 s before contact 1.09-1.12 of the run speed into a free target, 0.79-0.86
    # into one already in melee).
    busy_t = torch.zeros_like(standing)
    if ccal.get("free_target_only"):
        rows = touch.gather(1, tgt.clamp(min=0)[:, :, None].expand(-1, -1, N))        # [B, i, k]: i's target touches k
        block = rows & same_side & ~eye & standing[:, None, :]
        if ccal.get("blocked_side"):
            # (charge.blocked_side, the busycharge probe) only our unit fighting the target on the side the charger
            # comes from blocks the way (front, right, rear, left of the target: contact.front_deg / rear_deg); into
            # its flank or back the charge is whole - the game's swordsmen into clanrats busy with our spearmen: rear
            # 402 / 594 HP in 0-2 / 0-5 s (free rear 418 / 597), sprint 3.70 m/s in the last 10 m (free 3.71)
            side4 = geometry.side4(pw["rel_j"], cal["contact"]["front_deg"], cal["contact"]["rear_deg"])   # [B, x, j]
            ti = tgt.clamp(min=0)
            s_i = side4.gather(2, ti[:, :, None]).squeeze(2)                               # i's side of its target
            s_k = side4.transpose(1, 2).gather(1, ti[:, :, None].expand(-1, -1, N))       # k's side of i's target
            block = block & (s_k == s_i[:, :, None])
        busy_t = (tgt >= 0) & block.any(2)
    min_runup = knobs.get(u, "min_runup_m", float(ccal["min_runup_m"]))
    if ccal.get("first_runup_m") is not None and virgin is not None:
        # (charge.first_runup_m; the counter probe, sim/evidence/counter) the first contact of the battle charges after
        # a short run-up - the game's men take the charge gait as the attack order comes within the charge distance;
        # a re-entry keeps min_runup_m (the cyclecharge lords, the knights' second charge)
        min_runup = torch.where(virgin, torch.full_like(u["runup"], float(ccal["first_runup_m"])),
                                knobs.full_like(u["runup"], min_runup))
    fire = engaged & (kind == O.ATTACK) & (u["runup"] >= min_runup) & ~busy_t
    u["charge"] = torch.where(fire, torch.ones_like(u["charge"]), u["charge"])
    charge_now = u["charge"]
    fast = (speed >= float(ccal["min_speed_share"]) * u["run"]) & (speed > 0.1)
    speed_to = speed
    if ccal.get("runup_towards"):
        # (sim/evidence/open_melee/spec.md R6) the run-up counts only the speed towards the attack target, else towards the
        # nearest enemy - not running away from it (the game: a Warlord that ran 10 m off came back at 1.5 m/s and
        # struck one ordinary blow)
        dd = torch.where(pw["enemy"] & both, pw["dist"], torch.full_like(pw["dist"], 1e9))
        toward = torch.where(tgt >= 0, tgt, dd.argmin(2))
        dxt = u["x"].gather(1, toward) - u["x"]
        dzt = u["z"].gather(1, toward) - u["z"]
        v_to = (u["vx"] * dxt + u["vz"] * dzt) / torch.sqrt(dxt ** 2 + dzt ** 2).clamp(min=1e-6)
        v_to = torch.where((tgt >= 0) | (dd.min(2).values < 1e9), v_to, torch.zeros_like(v_to))
        fast = (v_to >= float(ccal["min_speed_share"]) * u["run"]) & (v_to > 0.1)
        speed_to = v_to.clamp(min=0)
    grace = engaged & (u["contact_s"] < float(ccal["order_grace_s"])) & ~fire
    u["runup"] = torch.where(engaged, torch.where(grace, u["runup"], torch.zeros_like(u["runup"])),
                             torch.where(fast, u["runup"] + speed_to * dt, torch.zeros_like(u["runup"])))
    # The first strike (the game: a man's attack interval starts only after his blow, CA Feature Focus #2): a unit
    # that comes into a fight moving - or whose charge lands - strikes once at once with every man in contact (the
    # charge's full bonus with it), then at the steady rate; a standing unit under HOLD that it reaches strikes once
    # at once too with its men facing it (contact.stand_first_strike, below). ran_in keeps that it came in moving for
    # the rest of the fight (melee.py: men gather round a lord only when he ran in).
    # (an attack order given within order_grace_s of a contact it ran into charges then: no second first strike)
    arrive = fresh & (speed > 0.3)
    first = (arrive | (fire & ~(u["ran_in"] & (u["contact_s"] <= float(ccal["order_grace_s"]) + dt)))) & ~opened
    u["ran_in"] = (u["ran_in"] | arrive | fire) & (u["contact_s"] > 0)

    # --- lord abilities cast by the game's AI by its rule or by the network's order: their effects hold
    # for this step ---
    if has_ab:
        base = abilities.apply(u, params, dt, standing, engaged, pw["dist"], same_side, orders.ability, fx_speed=fx_speed)
    else:
        # apply() caps innate physical resistance even when no ability fires.
        base = {"resist_physical": u["resist_physical"]}
        u["resist_physical"] = u["resist_physical"].clamp(max=0.9)
    vigour = abilities.vigour(u, params, standing) if has_ab else torch.zeros_like(u["men"])
    # --- fatigue's stat multipliers (the database's unit_fatigue_effects_tables), for this step ---
    tired = fatigue.effects(u, params)

    # --- a large body's impact (impact.py; sim/config/sim.json contact.impact): a large charger whose charge lands now
    # (fire; a new charge lands again) knocks down the smaller men it meets rank by rank and deals collision damage; the
    # men lying strike nobody (up_share below) ---
    big_on = impact.on(params)
    lance = big_on and impact.strike_first(params)
    if lance:
        # (contact.impact strike_first: the first rank's men the lances kill before the bodies touch, below)
        hp_imp, men0, per0 = impact.land(u, pw, strike, fire, params, dt, speed, charge_now, parts=True)
    else:
        hp_imp = impact.land(u, pw, strike, fire, params, dt, speed, charge_now) if big_on else None

    # --- melee ---
    late = d_pair = d_share = d_front = None
    parts = None
    if big_on and (cal["contact"].get("impact") or {}).get("ride_in"):
        # (impact.deferred) a large charger that rode in: its front rank's first blow lands as the men it knocked down
        # get up, not at the landing
        if impact.comb(params):
            # (contact.impact wave comb) the cohorts' blows: the ranks behind's (d_share) and the front rank's (d_front)
            d_pair, d_share, d_front = impact.deferred(u, params, strike, dt)
            late = ((d_share + d_front) > 0).any(dim=2)
            parts = {}
        else:
            d_pair, d_share = impact.deferred(u, params, strike, dt)
            # (contact.impact wave: the deferred blow is every man's in contact - the ranks behind wait too,
            # melee.strikes - not the front rank's alone)
            late = (d_share > 0).any(dim=2)
    kcal = cal.get("kills") or {}
    w_hp = bool(kcal.get("wound_hp")) and bool(kcal.get("wound_pool"))
    if w_hp and parts is None:
        parts = {}                           # (kills.wound_hp: melee.strikes fills the HP a hit on an unwounded man)
    # (parts only with the comb or kills.wound_hp: a hook in place of melee.strikes - the fighters lab - keeps the old
    # call)
    if (cal["melee"].get("answer_free") or {}).get("on") and "afw" in u:
        # (melee.answer_free) the pairs where a unit on its way answers the enemy that struck it: begun when that enemy
        # strikes it while it is on its way, held while they touch - its men keep their free fight's target when the
        # unit reaches its own (reverse/notes/hold_rate.md 2.2: an action lives while its target is valid and in reach)
        fw = melee.free_way(u, strike, cal["melee"])
        not_t = u["order_target"][:, :, None] != slot[None, None, :]
        begin_fw = fw[:, :, None] & not_t & strike.transpose(1, 2) & pw["enemy"]
        afw = u["afw"].view(st.B, N, N)
        u["afw"] = torch.where(begin_fw | ((afw > 0) & touch), torch.ones_like(afw), torch.zeros_like(afw)).reshape(
            st.B, N * N)
    if core_trace.HOOK is not None:
        core_trace.HOOK.pre(st, u, pw, touch, strike, params, dt)      # (melee.core read-outs: sim/core_trace.py)
    kw = {"parts": parts} if parts is not None else {}
    assert core.on(params, "share") or not core.on(params, "stack"), "melee.core.stack reads share's ledger: share 1"
    if core.on(params, "share") or core.on(params, "shared_front_cap"):
        # (melee.core.share; sim/core.py) the pair clock of the enemy formations' contact (melee.core.shared_front_cap
        # reads it too), and that contact for the classes
        assert float(dt) == float(params.dt), "melee.core.share: core.classes reads params.dt as the step"
        core.ensure(u)
        # (cons. A.5) a routing unit leaves the ledger: its pair's time routing is a gap (contact.reset_s), not age
        core.clock(u, touch & pw["enemy"] & standing[:, :, None] & standing[:, None, :], params, dt)
    if core.on(params, "share"):
        kw["touch"] = touch & pw["enemy"]
    rate, mhit, sector, F_men, swing = melee.strikes(u, pw, strike, params, charge_now, first=True, ran=first & fire,
                                                     late=late, **kw)
    if core_trace.HOOK is not None:
        core_trace.HOOK.post(rate, mhit, sector, F_men)
    if big_on:
        # (impact.up_share) the front men of a unit knocked down by a large enemy do not strike it while they lie
        rate, swing = impact.up_share(u, params, rate), impact.up_share(u, params, swing)
    vx_on = vortex.on(params) and "vx_fx" in u and (True if canon_mech else getattr(st, "has_active_vortices", True))
    if vx_on:
        # (vortex.up_share) the front men an enemy vortex knocked down strike nobody while they lie (x 1 elsewhere)
        rate, swing = vortex.up_share(u, rate), vortex.up_share(u, swing)
    if artillery.on(params) and has_art and "lie_p" in u:
        # (artillery.lie) the men a shell without guns knocked down strike nobody while they lie (x 1 elsewhere)
        keep_up = (1 - u["lie_p"])[:, :, None]
        rate, swing = rate * keep_up, swing * keep_up
    if stuck_cal.get("on") and "stk_n" in u:
        # A router running into a standing enemy formation (its boxes touching by their own edges - not the rout's exit
        # contact - with the router moving towards it, not a formation chasing it by order) leaves among its men as many
        # of its own as that formation's men strike it now (F_men); the most of them, one formation per router.
        raw = pw["enemy"] & both & (pw["gap"] <= lim)
        dxk, dzk = u["x"][:, :, None] - u["x"][:, None, :], u["z"][:, :, None] - u["z"][:, None, :]   # [k, j]: j to k
        into = (u["vx"][:, None, :] * dxk + u["vz"][:, None, :] * dzk) > 0
        by_order = (kind == O.ATTACK)[:, :, None] & (tgt[:, :, None] == slot[None, None, :])
        new = (raw & into & ~by_order & standing[:, :, None] & (alive & u["r"])[:, None, :]
               & (u["men0"] > 1)[:, :, None] & (u["men0"] > 1)[:, None, :])
        cand = torch.where(new, F_men, torch.zeros_like(F_men)).clamp(max=u["men"][:, None, :])
        best, k_best = cand.max(1)
        take_k = best > u["stk_n"]
        u["stk_n"] = torch.where(take_k, best, u["stk_n"])
        u["stk_k"] = torch.where(take_k, k_best, u["stk_k"])
    first_pair = first[:, :, None]
    if cal["contact"].get("stand_first_strike"):
        # (sim/evidence/open_melee/spec.md R1) a unit standing under HOLD that an enemy reaches strikes once at once too, with
        # every man in contact facing it (within contact.front_deg of its front): its men's intervals have run out (CA
        # Feature Focus #2: the interval runs after a blow); the probe: a charger lost 106-194 HP in the first second
        # to braced spearmen, 120 to swordsmen, 0 to a target facing away
        stand = fresh & (speed <= 0.3) & (kind == O.HOLD) & ~opened
        if (cal["melee"].get("brace_reform") or {}).get("on") and "brf" in u:
            # (melee.brace_reform) its men walking to their new places (a re-form begun standing, rf 1) do not stand
            stand = stand & (u["brf"] != 1)
        deg = float(cal["contact"]["front_deg"])
        if cal["contact"].get("stand_first_angle") == "bracing":
            # (contact.stand_first_angle "bracing") within the database's bracing_attack_angle (80 deg) of its front, not
            # front_deg: the brace probe - clanrats charging held spearmen at 60 deg lost 83 / 127 HP in their first
            # second (in front 166, at 100 deg 0 / 0); contact.stand_first_why
            deg = float(params.battle["bracing_attack_angle"])
        facing = pw["rel_i"].abs() <= deg * geometry.DEG
        first_pair = first_pair | (stand[:, :, None] & facing)
        if cal["melee"].get("stand_interval") and "stood_in" in u:
            # (melee.stand_interval; reverse/notes/hold_rate.md 2.3) the men who struck the standing first strike wait
            # their interval as a charger's do (melee.swing_interval reads it)
            swung_now = stand & (strike & facing).any(2)
            u["stood_in"] = (u["stood_in"] | swung_now) & (u["contact_s"] > 0)
    swung = torch.where(first_pair, swing, torch.zeros_like(swing))
    if d_pair is not None:
        # (contact.impact strike_first, impact.strike_first: the front rank's swing lands at the landing too - its lances
        # reach the men before the bodies touch; the deferred share is the ranks behind's, melee.strikes)
        if d_front is not None and parts and "s_rear" in parts:
            # (comb) each cohort's share of every man's blow (melee.strikes parts; without melee.swing_interval the comb's
            # shares are not computed: the strike_first rule below)
            cohort = parts["s_rear"] * d_share + parts["s_front"] * d_front
            swung = torch.where(d_pair, swing * cohort + torch.where(first_pair, swing, torch.zeros_like(swing)), swung)
        elif impact.strike_first(params):
            swung = torch.where(d_pair, swing * d_share + torch.where(first_pair, swing, torch.zeros_like(swing)), swung)
        else:
            swung = torch.where(d_pair, swing * d_share, swung)
    hp_melee = rate * dt + swung
    own_k = None
    if kcal.get("wound_face_cavalry") and "size_k" in u:
        # (kills.wound_face_cavalry; the game's memory, tmp/old-build/diag_mem/cav2) the wounded pool of a unit struck by a horseman
        # holds its men within the horses' reach, not only its own men striking (F): a knight stands at ~2 men, and the
        # knights' blows land on fresh men all 13 s (the struck man's HP 55-60 at 1-10 s; the clanrats' wounded HP 300-800
        # at 6-12 s against the twin's pool full at 500 from 6 s, its blows then the smoothed 30 HP against the game's
        # 44-49); the men at the face: F / fighting_files (the twin 26-33 at 6-12 s, the memory's men within 3.15 m of a
        # knight 27-55)
        cav_on = (u["large"][:, :, None] & (u["size_k"][:, :, None] == 2) & (u["size_k"][:, :, None] > u["size_k"][:, None, :])
                  & (hp_melee > 0)).any(1)
        own_k = torch.where(cav_on, 1.0 / max(melee.files_share(cal["melee"]), 1e-6), torch.ones_like(u["men"]))
    if w_hp:
        # (kills.wound_hp; melee.wound_hp) a fresh unit's men take the whole hit until the pool of its wounded is full
        hp_melee, mhit_n = melee.wound_hp(u, hp_melee, mhit, parts["fresh"], F_men, own_k=own_k)
    else:
        mhit_n = mhit
    if big_on:
        # the impact's collision damage, and the knock of a large striker's hits on smaller men (impact.knock: the front
        # share lying from blows, by the game's mass ratio rule)
        if lance:
            # (impact.lance_first; M36) the front rank's lances kill before the bodies touch: those men take no collision
            hp_imp = impact.lance_first(u, hp_imp, men0, per0, torch.where(first_pair, swing, torch.zeros_like(swing)))
        hp_melee = hp_melee + hp_imp
        impact.knock(u, params, dt, rate, swung, mhit, F_men,
                     charge_now)
    # A unit leaving melee (held or walking out) still in contact takes contact.leave_taken of the blows: melee
    # units more (they turn their backs, sim/config/sim.json contact.pin_why), missile units in full (the shootcontact
    # probe, contact.shootcontact_why).
    taken_cal = cal["contact"].get("leave_taken")
    if taken_cal:
        out = leaving & engaged & (u["men0"] > 1)
        taken_melee = knobs.get(u, "leave_taken_melee", float(taken_cal["melee"]))
        mult = torch.where(u["range"] > 0, float(taken_cal["missile"]), taken_melee)
        pursuit = cal["contact"].get("pursuit_rate")
        if cal["contact"].get("leave_run_pursuit") and pursuit is not None:
            # A leaver without a missile weapon (a lord too) on the move, not held, is struck as a router is: at
            # contact.pursuit_rate of the rule (contact.leave_run_pursuit; the leave probe: chased swordsmen and shield
            # spearmen running out lost 102 HP at 5-10 s against the twin's 213 with x1.25, 0.25-0.40 of it; standing
            # at their point, their backs to the chasers, 43-93 HP/s - that keeps leave_taken). On the move: its
            # speed last step over 0.3 m/s (the observed moving flag's threshold). Off for now (contact.leave_run_why:
            # the game makes it up at the stopping point, which the chase here lacks).
            run_out = leaving & engaged & (u["range"] <= 0) & ~pinned & (speed > 0.3)
            out = out | run_out
            mult = torch.where(run_out, knobs.full_like(mult, knobs.get(u, "pursuit_rate", float(pursuit))), mult)
        if cal["contact"].get("leave_run_missile") and pursuit is not None:
            # A formation with a missile weapon running on a move given before the contact (pre_move above; not held,
            # its speed last step over its walk + 0.3 m/s: the simulator's running flag) is struck at
            # contact.pursuit_rate of the rule (contact.leave_run_missile; the shootcontact probe: such a shooter loses
            # 0.41 [0.16-0.63] of a standing one's HP a second in contact, 4 lanes; sim/config/sim.json
            # contact.shootcontact_why); at a walk it takes leave_taken.missile. A run given in melee keeps
            # leave_taken.missile (the wavemiss2 probe: such shooters lost ~0.8 %/s running, as standing ones).
            run_sh = out & pre_move & ~pinned & (speed > u["walk"] + 0.3)
            mult = torch.where(run_sh, knobs.full_like(mult, knobs.get(u, "pursuit_rate", float(pursuit))), mult)
        hp_melee = torch.where(out[:, None, :], hp_melee * mult[:, None, :], hp_melee)

    # --- shooting ---
    # (fire whilst moving, attribute mounted_fire_move: shoots and aims on the move too)
    still = (speed < 0.2) | u["fire_move"]
    # (a unit that shoots in melee too - missile.fire_in_melee, the Ratling Gun: the suppress probe's gun fired on at the
    # swordsmen in contact with it)
    free = ~engaged | u["melee_fire"] if "melee_fire" in u else ~engaged
    ready = standing & free & (u["a"] > 0) & (u["range"] > 0) & still & (~sk_run | u["fire_move"])
    hf = getattr(orders, "hold_fire", None)
    if hf is not None:
        ready = ready & ~hf
        if "aim_tgt" in u:
            u["aim_tgt"] = torch.where(hf, torch.full_like(u["aim_tgt"], -1), u["aim_tgt"])
    art_cfg_on = artillery.on(params)
    art_on = art_cfg_on and has_art
    if art_on:
        # an artillery unit fires while one of its guns has its crew (artillery.guns; sim/config/sim.json artillery)
        ready = ready & artillery.can_fire(u)
    # On the move (fire whilst moving) a unit shoots only at targets within missile.move_fire_arc_deg of its
    # facing (the way it walks): walking away it holds fire (measured, sim/config/sim.json missile.move_fire_why) -
    # unless its own fire arc (the database's, passport missile.fire_arc_deg) is wider: the Night Runners' throwing
    # stars (360) shoot behind on the move (missile.move_fire_own_arc; the probe starsmove: volleys at 178 deg off
    # the facing while walking away, at 82-151 deg walking and running across).
    arc = float(cal["missile"].get("move_fire_arc_deg", 180.0))
    on_move = u["fire_move"] & (speed >= 0.2)
    behind = None
    if arc < 180:
        lim = torch.full_like(u["arc"], arc)
        if cal["missile"].get("move_fire_own_arc"):
            lim = torch.maximum(lim, u["arc"])
        behind = on_move[:, :, None] & (pw["rel_i"].abs() > (lim * geometry.DEG)[:, :, None])
    # Standing, a unit keeps its facing while its target is within missile.stand_fire_arc_deg of it (measured,
    # missile.stand_fire_why) and turns to a target beyond it first (the facing below, at turn.*_deg_s) until the
    # target is within missile.turn_done_deg (then it keeps that facing again); it aims only once the turn is done.
    # Without an ordered target it keeps its target while that stays in range and stands (missile.sticky_target),
    # else takes the nearest within stand_fire_arc_deg, else turns to the nearest beyond it. A target that routs is
    # kept by the measured share of the game's free shooters (missile.router_keep_s / _share, missile.router_keep).
    ms_cal = cal["missile"]
    prev = u["aim_tgt"] if ms_cal.get("sticky_target") else None
    per_man = missile.per_man_mask(u, params)
    reach = missile.reach_of(params)
    keep_r = missile.router_keep(u, prev, params, st.t, dt)
    aim_at = missile.choose_target(u, pw, ready, tgt, kind == O.ATTACK, exclude=behind, prev=prev, per_man=per_man,
                                   reach=reach, keep_router=keep_r)
    s_arc = float(ms_cal.get("stand_fire_arc_deg", 180.0))
    turning = torch.zeros_like(ready)
    done_deg = ms_cal.get("turn_done_deg")
    if s_arc < 180:
        on_stand = ready & (speed < 0.2)
        out = on_stand[:, :, None] & (pw["rel_i"].abs() > s_arc * geometry.DEG)
        ahead = missile.choose_target(u, pw, ready, tgt, kind == O.ATTACK,
                                      exclude=out if behind is None else (out | behind), prev=prev, per_man=per_man,
                                      reach=reach, keep_router=keep_r)
        ordered = (kind == O.ATTACK) & (aim_at == tgt) & (aim_at >= 0)
        aim_at = torch.where(ordered | (ahead < 0), aim_at, ahead)
        beyond = (aim_at >= 0) & out.gather(2, aim_at.clamp(min=0)[:, :, None]).squeeze(2)
        if ms_cal.get("turn_ordered_only"):
            # firing at will a unit never turns (the probe: a target 50 deg off, no turn, 6 % of the men fired);
            # it turns only to the target of an attack order
            beyond = beyond & (kind == O.ATTACK) & (aim_at == tgt)
        if done_deg is not None:
            off = pw["rel_i"].gather(2, aim_at.clamp(min=0)[:, :, None]).squeeze(2).abs()
            # (a skirmish run's end, skirmish.py `skt`: the unit turns back to its target once it stands, whatever its order)
            back_on = u["turn_on"] | u["skt"] if "skt" in u else u["turn_on"]
            go_on = back_on & on_stand & (aim_at >= 0) & (off > float(done_deg) * geometry.DEG)
            turning = beyond | go_on
            u["turn_on"] = turning
            if "skt" in u:
                u["skt"] = u["skt"] & ~on_stand
        else:
            turning = beyond
    # A new target (another enemy than last step's, an order's or its own) costs missile.retarget_s without fire
    # (measured, missile.retarget_why): the aim clock goes back to retarget_s before aim_s.
    # Taking a target from none is a new target too (missile.retarget_from_none; the probe, sim/evidence/open_missile S4: a
    # standing unit's first projectile came 1.5-2.5 s after a running target entered its range, not at once).
    retarget_s = ms_cal.get("retarget_s")
    new_tgt = (aim_at >= 0) & (aim_at != u["aim_tgt"])
    if retarget_s:
        from_none = bool(ms_cal.get("retarget_from_none"))
        switched = ready & new_tgt & ((u["aim_tgt"] >= 0) | from_none)
        # (a unit's own cost, missile.retarget_cat_s, for a switch from a target it had; taking one from none keeps
        # retarget_s: the handgunners' first shot from the go 2.5-4 s, as before)
        own_rt = (u["rt_s"] >= 0) & (u["aim_tgt"] >= 0)
        cost = torch.where(own_rt, u["rt_s"], torch.full_like(u["rt_s"], float(retarget_s)))
        u["aim"] = torch.where(switched, torch.minimum(u["aim"], u["aim_s"] - cost), u["aim"])
    # the quiet window (missile.order_quiet_cat_s): a new order or a new target to a unit already aiming starts it again
    hush = (u["quiet_s"] > 0) & (u["aim_tgt"] >= 0) & (changed | (ready & new_tgt))
    u["quiet"] = torch.where(hush, u["quiet_s"], u["quiet"])
    reaim = bool(ms_cal.get("reaim"))
    if reaim:
        # a new target: every man has a living target man again
        u["late"] = torch.where(new_tgt | (aim_at < 0), torch.zeros_like(u["late"]), u["late"])
    u["aim_tgt"] = torch.where(ready, aim_at, torch.full_like(aim_at, -1))
    u["aim"] = torch.where(ready & ~turning, u["aim"] + dt, torch.zeros_like(u["aim"]))
    quiet = u["quiet"] > 1e-6
    u["quiet"] = (u["quiet"] - dt).clamp(min=0)
    can = ready & ~turning & (u["aim"] >= u["aim_s"]) & ~quiet
    m_target = torch.where(can, aim_at, torch.full_like(aim_at, -1))
    # the line of fire past friends (missile.py clear_shot; missile.friend_los: the game's rules - a closed line holds
    # direct fire and lifts arcing fire to 45 deg, a friend's man in a man's path costs that man his shot)
    los = {}
    aimed_at = m_target
    m_target, clear, catch = missile.clear_shot(u, pw, m_target, can, tgt, kind == O.ATTACK, params, with_catch=True,
                                                contact=touch_geo, info=los, has_direct=has_direct)
    if los:
        # bookkeeping (no effect on the battle): the fire the friends' men took away and the forced 45 deg arcs
        cap = torch.where((aimed_at >= 0) & (u["a"] > 0), u["men"] * dt / u["reload"].clamp(min=1e-6),
                          torch.zeros_like(u["men"]))
        u["fc_cap"] = cap
        u["fc_skip"] = cap * torch.where(los["held"], torch.ones_like(cap), los["blocked"])
        u["fc_lob"] = cap * los["lob"].float() * (1 - los["blocked"])
    # a standing unit's men fire only at a target centre within their fire arc (missile.arc_share; the database's
    # battle_entities fire arc): out-of-arc men lose the volley like blocked ones (they reload too)
    if ms_cal.get("per_man_arc"):
        clear = torch.where(speed < 0.2, clear * missile.arc_share(u, pw, m_target), clear)
    if behind is not None:
        back = behind.gather(2, m_target.clamp(min=0)[:, :, None]).squeeze(2) & (m_target >= 0)
        m_target = torch.where(back, torch.full_like(m_target, -1), m_target)
    # the men reload all the time (moving too); the unit shoots when it can and enough of its men are loaded
    # (missile.py: whole-unit volleys one reload apart). When the unit fires, every loaded man
    # starts reloading, those whose line is blocked too (clear_shot): else the blocked men stayed
    # loaded and fired on the next steps, and a screen that blocks half the men blocked nothing.
    unready = (u["unready"] - dt / u["reload"].clamp(min=1e-6)).clamp(min=0)
    loaded = 1 - unready
    # missile.volley_load: the unit shoots only once this share of its men is loaded (1: whole-unit volleys one
    # reload apart, as the game; 0: every loaded man at once, the volley then a steady trickle).
    load_min = float(cal["missile"].get("volley_load", 0.0))
    full = loaded >= load_min - 1e-3
    if reaim:
        # Re-aim (missile.reaim; sim/evidence/open_missile spec S3): a man keeps his target man; when that man has died since
        # his last shot he aims again (aim_s) before the next one. The unit's volley waits the mean of it, aim_s x
        # the share of its men whose target died (late): its men's interval is reload + aim_s x that share (a lone
        # lord, who does not die man by man: the reload alone).
        # (the wait rounded to the step: the volley comes in the step nearest to aim_s x late after the men loaded)
        # A broken target (missile.reaim_broken_cat_share; arrows and bolts): once the unit's target has lost
        # broken_at of its starting men, every man aims again (aim_s) after each reload - the volley splits and the
        # men's cycle is reload + aim_s (a lone man: never).
        late = u["late"]
        if "broken_at" in u:
            ti = aim_at.clamp(min=0)
            men0_t = u["men0"].gather(1, ti)
            lost_t = 1 - u["men"].gather(1, ti) / men0_t.clamp(min=1e-6)
            broken = (u["broken_at"] > 0) & (aim_at >= 0) & (men0_t > 1) & (lost_t >= u["broken_at"] - 1e-6)
            late = torch.where(broken, torch.ones_like(late), late)
        # A volley of single shells (land_w > 0: the Globadiers, the Bombardiers) does not wait for a re-aim: its cycle stays one number while the target's men die
        # (memory, starts of the volleys: the Bombardiers 11.6 s while 30-65 % of the spearmen die, the Globadiers 13.5-13.8 s; missile.reload_projectile_why)
        if "land_w" in u:
            late = torch.where(u["land_w"] > 0, torch.zeros_like(late), late)
        waited = u["loaded_s"] >= u["aim_s"] * late - dt / 2 - 1e-6
        u["loaded_s"] = torch.where(full & (m_target >= 0), u["loaded_s"] + dt, torch.zeros_like(u["loaded_s"]))
        full = full & waited
    # (between volleys the unit is still shooting at its target: the game's IsFiringMissiles, the `fire` flag)
    volley_target = torch.where(full, m_target, torch.full_like(m_target, -1))
    share = loaded.clamp(max=1.0)
    burst = None
    if "bst_s" in u:
        # A burst (missile.py burst_share): a volley of spv shots a man (the Ratling Gun's 18) leaves at the measured
        # rate over spv / bst_rate s from its start; the reload runs from the start (the cycle start to start)
        # (a shell without guns: its stream arrives after the flight, artillery.round_delay)
        burst, start, share, volley_target = missile.burst_share(
            u, volley_target, m_target, share, dt, delay=artillery.round_delay(u, pw, volley_target) if art_on else None)
    pen_info = {}
    if (cal["missile"].get("penetration") or {}).get("on") and missile.pen_limit(params) > 1 and cal["kills"].get(
            "missile_front") and "fw" in u:
        # (the front rank's share of the hits, once: the penetration's first man and the kills below)
        pen_info["front"] = missile.front_share(u, pw, params)
    shots, hp_missile, shit = missile.volley(u, pw, volley_target, dt, params, contact=touch_geo, clear=clear,
                                             loaded=share, catch=catch, info=pen_info)
    trunk = None
    if ground.on(u):
        if has_trees:
            # the trunks on the way (ground.trunk_keep: a projectile meeting a trunk past its first ~42 m stops, no damage)
            trunk = ground.trunk_keep(u, pw, volley_target, los.get("lob"), params)
            hp_missile = hp_missile * trunk[:, :, None]
        # the cover of a target's men on forest ground (ground.missile_cover: the hits on it x forest_cover by the share
        # of its men on forest cells; the probe cover's measure)
        cover_sh = g_share if g_share is not None else ground.shares(u, pw["front"], pw["depth"], params)
        hp_missile = hp_missile * ground.missile_cover(u, cover_sh, params)[:, None, :]
    hp_art = kills_art = hits_art = None
    if art_on:
        # artillery's shells (artillery.py): the volleys in flight that land now - their own hits (a fixed shell) and
        # blasts on every unit round the landing point, friends too - then this step's volleys take flight (a direct
        # shell a trunk stopped does not reach its target: trunk_keep; a fixed one flies over the trees)
        art_info = {}
        art_firing = (shots > 0) & artillery.shell(u)
        if cg_mode:
            art_holes_due = getattr(st, "_art_holes_due", None)
            art_fire_due = getattr(st, "_art_fire_due", None)
            if art_fire_due is False:
                hp_art, kills_art, hits_art, knocks_art = artillery.land_idle(
                    u, params, dt, pw["front"], pw["depth"], art_firing, info=art_info, holes_due=art_holes_due)
            else:
                hp_art, kills_art, hits_art, knocks_art = artillery.land(
                    u, params, dt, pw["front"], pw["depth"], art_firing,
                    noise=bool((params.sim.get("noise") or {}).get("blows")), info=art_info)
        else:
            hp_art, kills_art, hits_art, knocks_art, art_own, art_near, art_touch = _art_land_dispatch(
                st, u, params, dt, pw["front"], pw["depth"], art_firing,
                bool((params.sim.get("noise") or {}).get("blows")),
            )
            art_info["own"] = art_own
            art_info["near"] = art_near
            art_info["touch"] = art_touch
        if artillery.morale_cal(params):
            # (artillery.morale_mark) the artillery's morale clocks: fired at now, a shell landed near, a man hit by a
            # projectile's own hit - a ball's (missile.volley's hits of a gun) or a fixed shell's (land's own)
            # (cat_art: a gun's, or a projectile of the category artillery; the Warpfire Throwers' have none of it)
            gun = u["cat_art"] & (shots > 0) & (volley_target >= 0)
            fired_at = torch.zeros_like(u["men"]).scatter_add_(1, volley_target.clamp(min=0), gun.float()) > 0
            ball = torch.where(u["cat_art"][:, :, None] & pw["enemy"], hp_missile / shit.clamp(min=1e-6),
                               torch.zeros_like(hp_missile)).sum(1)
            own = ball + art_info["own"]
            draw = morale.hash_uniform(u["men"].shape[0], u["men"].shape[1], torch.round(st.t / dt).long(),
                                        u["men"].device, salt=52817, ids=morale.battle_ids(u))
            hit_now = (own > 0) & (draw < 1 - torch.exp(-own))
            artillery.morale_mark(u, params, dt, fired_at, art_info["near"] > 0, hit_now)
        keep_t = None if trunk is None else torch.where(u["fix_el"] > 0, torch.ones_like(trunk), trunk)
        if cg_mode:
            aim_holed_due = False if (art_holes_due is False and art_fire_due is False) else None
            artillery.launch(u, pw, params, shots, volley_target, keep=keep_t, lob=los.get("lob"),
                             aim_holed_due=aim_holed_due)
        else:
            _art_launch_dispatch(st, u, pw, params, shots, volley_target, keep_t, los.get("lob"))
        # (shells without guns: their knocks lay the men down, artillery.lie; none of them: no change)
        artillery.lie(u, params, dt, knocks_art)
        u["art_kd"] = u["art_kd"] + (knocks_art * pw["enemy"]).sum(2)
    elif art_cfg_on and "cellm" in u:
        # Keep artillery.holes.ready idle clocks (hole_t, hole_rd) bit-exact without entering eager artillery.land().
        hc = artillery.holes_cal(params)
        rd = artillery.ready_cal(hc) if hc else {}
        if rd:
            artillery.holes_ready(u, hc, dict(rd, spacing=spacing), dt, speed)
    hp_bomb = kills_bomb = None
    if magic.on(params) and has_mg and "bm0_s" in u:
        # the bombardments landing this step (magic.py): the HP and the men each caster's strike takes from each unit,
        # their own kill rule; the HP counts with the missiles' below (casualties, the fight's balance, under fire: the
        # spells' projectiles are projectiles of the database)
        bomb_extra = {}
        hp_bomb, kills_bomb, hits_bomb = magic.bombard(u, params, dt, pw["front"], pw["depth"],
                                                       noise=bool((params.sim.get("noise") or {}).get("blows")),
                                                       extra=bomb_extra)
    fired = shots > 0 if burst is None else torch.where(burst, start, shots > 0)
    u["unready"] = torch.where(fired, torch.ones_like(unready), unready)
    if reaim:
        u["late"] = torch.where(shots > 0, torch.zeros_like(u["late"]), u["late"])
        u["loaded_s"] = torch.where(shots > 0, torch.zeros_like(u["loaded_s"]), u["loaded_s"])
    u["a"] = (u["a"] - shots).clamp(min=0)
    firing = (m_target >= 0) & ((shots > 0) | (load_min > 0))
    # The observed flag (u["fire"], the network's "firing" input; the game's CCO IsFiringMissiles) and the target shown
    # with it: with missile.fire_flag_aiming the flag is on from the moment a standing shooter has taken a target and
    # aims at it (not turning, its aim clock still running), as the game's - its flag came on a median 1.5 s after a stop
    # with a target in range and arc, 4.5 s before the first shot (ammo drop), and a new order hardly put it out
    # (missile.fire_flag_why). The shots, the aim clock and everything inside the step keep `firing`.
    if ms_cal.get("fire_flag_aiming"):
        aiming = ready & ~turning & (aim_at >= 0) & ((u["aim"] < u["aim_s"]) | quiet) & ~firing
        shown, shown_tgt = firing | aiming, torch.where(firing, m_target, aim_at)
    else:
        shown, shown_tgt = firing, m_target

    # --- the Pusbags' class (31.10.2026): an effect's direct damage on its owner (direct.py: the Unshakable Pathogen's
    # ticks while in melee) and the vortices of the men who died a delay ago (vortex.py: Pestilent Perfection) ---
    hp_fx = kills_fx = hits_vx = kn_vx = None
    dd_on = direct.on(params) and "dd_fx" in u
    # (31.10.2026, the Warp Grinders' Warp-Quake: direct.from_abilities) the enemies' active abilities' direct damage
    dq_on = direct.enemy_on(params) and "dq_t" in u
    # Contact effects also share this block, independently of vortex owners.
    if dd_on or (vortex.on(params) and "vx_fx" in u) or dq_on:
        hp_fx = torch.zeros_like(hp_melee)
        kills_fx = torch.zeros_like(hp_melee)
        if art_on or (art_cfg_on and has_cfx):
            # (02.11.2026, the Globadiers' poison: direct.from_contact) a blast's contact effect with direct damage, ticks and the rings of this step
            touch_cd = art_info.get("touch") if art_on else torch.zeros_like(hp_melee)
            hp_cd, kills_cd = direct.from_contact(u, params, dt, touch_cd)
            if hp_cd is not None:
                hp_fx, kills_fx = hp_fx + hp_cd, kills_fx + kills_cd
        if dq_on:
            hp_dq, kills_dq = direct.from_abilities(u, params, dt, pw["dist"], same_side)
            if hp_dq is not None:
                hp_fx, kills_fx = hp_fx + hp_dq, kills_fx + kills_dq
        if dd_on:
            hp_dd, kills_dd, _ = direct.strike(u, params, dt)
            hp_fx = hp_fx + torch.diag_embed(hp_dd)
            kills_fx = kills_fx + torch.diag_embed(kills_dd)
        if vx_on:
            hp_vx, kills_vx, hits_vx, kn_vx = vortex.strike(u, params, dt, touch | touch.transpose(1, 2))
            hp_fx, kills_fx = hp_fx + hp_vx, kills_fx + kills_vx

    # --- damage, men, kills ---
    if (params.sim.get("noise") or {}).get("blows"):
        # noise.blows: a Poisson number of blows / hits of the pair's mean HP a blow (the game rolls each; the probes'
        # identical lanes differ as independent blows do, sim/config/sim.json noise.blows_why); off: the mean
        def rolled(hp, per):
            ok = (hp > 0) & (per > 0) & torch.isfinite(hp) & torch.isfinite(per)
            lam = torch.where(ok, hp / torch.where(ok, per, torch.ones_like(per)), torch.zeros_like(hp))
            return torch.where(ok, torch.poisson(lam) * per, hp)
        hp_melee = rolled(hp_melee, mhit_n)
        hp_missile = rolled(hp_missile, shit)
    gun_hp = None
    if art_on:
        # an artillery unit's guns take their share of the HP it takes (artillery.gun_share), its crew the rest: the
        # rules below see the crew's health (hp_abs less the guns' eng_w), the guns' pool goes down after
        # (artillery.guns_after); a unit without guns keeps all (share 0)
        gs = artillery.gun_share(u)
        keep_c = (1 - gs)[:, None, :]
        gsh = pen_info.get("gun_share")
        if gsh is None:
            gun_hp = (hp_melee + hp_missile).sum(1)
            hp_melee, hp_missile = hp_melee * keep_c, hp_missile * keep_c
        else:
            # (artillery.gun_share "bodies") the projectiles' hits on the guns by their bodies (missile.battery: the
            # pair's share, gsh), every other harm by the count; gun_hp is a share of gs below, so the missile part
            # enters over gs
            gun_m = (hp_missile * gsh).sum(1)
            gun_hp = hp_melee.sum(1) + torch.where(gs > 0, gun_m / gs.clamp(min=1e-9), torch.zeros_like(gun_m))
            hp_melee, hp_missile = hp_melee * keep_c, hp_missile * (1 - gsh)
        if hp_bomb is not None:
            gun_hp = gun_hp + hp_bomb.sum(1)
            hp_bomb, kills_bomb = hp_bomb * keep_c, kills_bomb * keep_c
        gun_hp = gun_hp + hp_art.sum(1)
        if hp_fx is not None:
            gun_hp = gun_hp + hp_fx.sum(1)
            hp_fx, kills_fx = hp_fx * keep_c, kills_fx * keep_c
        hp_art, kills_art, hits_art = hp_art * keep_c, kills_art * keep_c, hits_art * keep_c
        gun_hp = gun_hp * gs
        u["hp_abs"] = u["hp_abs"] - u["eng_w"]
    dmg = hp_melee + hp_missile
    if hp_bomb is not None:
        dmg = dmg + hp_bomb
    if hp_art is not None:
        dmg = dmg + hp_art
    if hp_fx is not None:
        dmg = dmg + hp_fx
    hit = torch.where(hp_missile > 0, shit, mhit)
    taken = dmg.sum(1)
    scale = torch.where(taken > u["hp_abs"], u["hp_abs"] / taken.clamp(min=1e-9), torch.ones_like(taken))
    dmg = dmg * scale[:, None, :]
    taken = dmg.sum(1)
    share = melee.kill_share(u["hp_man"][:, None, :], hit, cal["kills"]["exponent"])
    db_bomb = hp_bomb * scale[:, None, :] if hp_bomb is not None else torch.zeros_like(dmg)    # (the bombardments' own kills)
    db = db_bomb if hp_art is None else db_bomb + hp_art * scale[:, None, :]                   # (the shells' own kills, as the bombardments': artillery.land)
    if hp_bomb is not None and "bm_hit" in u:
        # bookkeeping (no effect on the battle): who spell projectiles struck (the network's spell_strike) and each
        # caster's gold of enemy and own health and the enemy men knocked down so far (the spell price's bricks)
        per_hp = (u["cost"] / u["hp0"].clamp(min=1e-6))[:, None, :]
        friend = same_side & ~eye & present[:, None, :]
        u["bm_hit"] = hits_bomb.sum(1) > 0
        u["bm_gold_e"] = u["bm_gold_e"] + (db_bomb * pw["enemy"] * per_hp).sum(2)
        u["bm_gold_f"] = u["bm_gold_f"] + (db_bomb * friend * per_hp).sum(2)
        u["bm_knock"] = u["bm_knock"] + (bomb_extra["knock"] * pw["enemy"]).sum(2)
    # (the direct damage's and the vortices' HP have their own kills, as the bombardments': direct.py, vortex.py)
    db_k = db if hp_fx is None else db + hp_fx * scale[:, None, :]
    kills = (dmg - db_k) / u["hp_man"][:, None, :].clamp(min=1e-6) * share
    if cal["kills"].get("wound_pool"):
        # The wounded pool (kills.wound_pool; sim/evidence/open_melee/spec.md R7): the game keeps every man's health and the
        # blows beyond a man's health are lost (CA), so the wounded among the living - W = men x HP a man - the unit's
        # HP - stay at most W* = the unit's own men in contact x (HP a man - the HP-weighted hit of its strikers) (each
        # man struck is cut down in E[N] = HP a man / hit blows); the melee HP beyond the pool is whole men. Missiles
        # keep the exponent rule; a lone man (a lord) is one pool of health.
        hm = u["hp_man"].clamp(min=1e-6)
        dm = hp_melee * scale[:, None, :]
        D = dm.sum(1)
        hit_m = (dm * mhit).sum(1) / D.clamp(min=1e-9)
        own = F_men.sum(2)                                   # its own men striking in contact
        own = torch.where(own > 0, own, F_men.sum(1))      # (not striking back: the men striking it)
        if own_k is not None:
            own = own * own_k                                  # (kills.wound_face_cavalry: the men at the horses' face)
        own = own.clamp(max=u["men"].clamp(min=0))
        W = (u["men"] * u["hp_man"] - u["hp_abs"]).clamp(min=0)
        W_cap = own * (u["hp_man"] - hit_m).clamp(min=0)
        k_m = torch.minimum((W + D - W_cap).clamp(min=0), D) / hm
        if w_hp:
            # (kills.wound_hp) while the pool fills, the hits that kill an unwounded man outright are men (the game's
            # memory, the knights' charge: the clanrats' wounded 30-56 HP till 6 s while a blow of 58-60 HP killed -
            # not a pool filling first); their share of the HP: P(kill) x HP a man / the fresh hit
            kap = (dm * parts["fresh_kill"] * hm[:, None, :] / parts["fresh"].clamp(min=1e-6)).sum(1) / D.clamp(min=1e-9)
            k_m = torch.maximum(k_m, kap.clamp(0, 1) * D / hm)
        pool_k = dm / D.clamp(min=1e-9)[:, None, :] * k_m[:, None, :]
        shot_k = (dmg - dm - db_k) / hm[:, None, :] * melee.kill_share(u["hp_man"][:, None, :], shit,
                                                                     cal["kills"]["exponent"])
        if cal["kills"].get("missile_uniform"):
            # kills.missile_uniform (tmp/old-build/open2): projectile hits spread evenly over the living men, each with his
            # own health (melee.shot_kills: Poisson hits a man, tau from the unit's wounded); per pair by its hits
            h_pair = (dmg - dm - db_k).clamp(min=0) / shit.clamp(min=1e-6)
            H = h_pair.sum(1)
            # the hits' mean HP (HP a man / their hits-weighted E[N] to kill)
            K_t = (h_pair * hm[:, None, :] / shit.clamp(min=1e-6)).sum(1) / H.clamp(min=1e-9)
            eff_t = torch.where(H > 0, hm / K_t.clamp(min=1e-6), hm)
            if cal["kills"].get("missile_front") and "fw" in u:
                # kills.missile_front: a flat shot strikes the front man of its file first (missile.front_share), so
                # the hits fall on the front rank (its files) and the rest evenly; a man takes at most his health -
                # the hits beyond the dead men's are lost (melee.front_kills)
                fs = pen_info["front"] if "front" in pen_info else missile.front_share(u, pw, params)
                if "pen" in pen_info:
                    # the men a penetrating projectile strikes past its first stand behind the front rank (missile.py
                    # penetration: the pair's hits are its first men's x pen)
                    fs = fs / pen_info["pen"].clamp(min=1.0)
                h_f = (h_pair * fs).sum(1)
                files = (pw["front"] / u["sp_h"].clamp(min=0.1)).clamp(min=1)
                k_t, lost, fw_new = melee.front_kills(h_f, (H - h_f).clamp(min=0), u["men"], files, u["hp_man"],
                                                      u["hp_abs"], eff_t, u["fw"])
                many = u["men0"] > 1
                u["fw"] = torch.where(many & (H > 0), fw_new, u["fw"])
                # the lost hits' health back out of the taken (each pair by its hits)
                lost_hp = torch.where(many, lost * eff_t, torch.zeros_like(lost))
                cut = h_pair / H.clamp(min=1e-9)[:, None, :] * lost_hp[:, None, :]
                cut = torch.minimum(cut, (dmg - dm - db_k).clamp(min=0))
                dmg = dmg - cut
                taken = dmg.sum(1)
            else:
                k_t = melee.shot_kills(H, u["men"], u["hp_man"], u["hp_abs"], eff_t)
            shot_k = h_pair / H.clamp(min=1e-9)[:, None, :] * k_t[:, None, :]
        kills = torch.where((u["men0"] > 1)[:, None, :], pool_k + shot_k, kills)
    if kills_bomb is not None:
        kills = kills + torch.where((u["men0"] > 1)[:, None, :], kills_bomb * scale[:, None, :], torch.zeros_like(kills))
    if kills_fx is not None:
        kills = kills + torch.where((u["men0"] > 1)[:, None, :], kills_fx * scale[:, None, :], torch.zeros_like(kills))
    if kills_art is not None:
        kills = kills + torch.where((u["men0"] > 1)[:, None, :], kills_art * scale[:, None, :], torch.zeros_like(kills))
    # bookkeeping (no effect on the battle): the gold of enemy health each unit destroyed AFTER front-rank overkill cut
    u["gold_out"] = u["gold_out"] + (dmg * pw["enemy"] * (u["cost"] / u["hp0"].clamp(min=1e-6))[:, None, :]).sum(2)
    hp_new = (u["hp_abs"] - taken).clamp(min=0)
    floor = torch.ceil(hp_new / u["hp_man"].clamp(min=1e-6) - 1e-6)
    men_new = torch.maximum(u["men"] - kills.sum(1), floor)
    men_new = torch.minimum(men_new, u["men"])
    men_new = torch.where(u["men0"] <= 1, (hp_new > 0).float(), men_new)
    men_new = torch.where(hp_new <= 0, torch.zeros_like(men_new), men_new)
    drop = u["men"] - men_new
    if reaim:
        # the shooter's men whose target man died this step: the share of its target's men lost (a lone man: none)
        lost_share = torch.where(u["men0"] > 1, drop / u["men"].clamp(min=1e-6), torch.zeros_like(drop)).clamp(0, 1)
        at = u["aim_tgt"]
        died = lost_share.gather(1, at.clamp(min=0))
        u["late"] = torch.where(at >= 0, 1 - (1 - u["late"]) * (1 - died), torch.zeros_like(u["late"]))
    if burst is not None and "bst_p" in u:
        # A bursting man whose target man died aims again (missile.burst_reaim): its flat fire aims at the target's
        # front rank, so a man lost there is the target of the target's files' share of the burst (files: its front /
        # its spacing across); those men lose aim_s of their burst (burst_share). The probe: the gun's bursts on
        # swordsmen fell from 576 to 364-482 bullets as their men died, the rate halving within 0.5 s of 3-4 deaths;
        # on the lone General (no man dies) every burst was 576
        at = u["aim_tgt"]
        ti = at.clamp(min=0)
        files = (pw["front"] / u["sp_h"].clamp(min=0.1)).clamp(min=1).gather(1, ti)
        lost = torch.where(u["men0"] > 1, drop, torch.zeros_like(drop)).gather(1, ti)
        front = (lost / files).clamp(0, 1)
        on = burst & u["bst_cut"] & (at >= 0) & (u["bst_s"] > 0) & bool((cal["missile"].get("burst_reaim") or 0))
        u["bst_p"] = torch.where(on, 1 - (1 - u["bst_p"]) * (1 - front), u["bst_p"])
    want = kills.sum(1)
    credit = kills * (drop / want.clamp(min=1e-9)).clamp(max=10)[:, None, :] * pw["enemy"]
    if vx_on:
        # (vortex.py) this step's dead of the vortex owners next to each enemy, into the queue: their vortices strike
        # after the delay; the men the vortices knocked down lie (vk_p)
        deaths = kills * (drop / want.clamp(min=1e-9)).clamp(max=10)[:, None, :]
        m_share = torch.where(dmg > 0, (hp_melee * scale[:, None, :]) / dmg.clamp(min=1e-9), torch.zeros_like(dmg))
        near = vortex.dead_near(u, params, vortex.owners(u, params, None), drop, deaths, m_share, F_men, u["men"],
                                pw["enemy"])
        vortex.queue(u, params, near)
        own_f = F_men.sum(2)
        vortex.lie(u, params, dt, kn_vx * scale, torch.where(own_f > 0, own_f, F_men.sum(1)))
    u["k"] = u["k"] + credit.sum(2)
    u["hp_abs"], u["men"] = hp_new, men_new
    if gun_hp is not None:
        # the guns' pool and the guns left (none once the crew is dead); hp_abs back to the unit's whole health
        w0 = u["eng_w"]
        artillery.guns_after(u, gun_hp)
        gun_lost = w0 - u["eng_w"]
        taken = taken + gun_lost
        u["hp_abs"] = u["hp_abs"] + u["eng_w"]
        hp_new = u["hp_abs"]
    if stuck_cal.get("on") and "stk_n" in u:
        # the stuck men are the ones dying (nobody else reaches them) and the rest work free over escape_s (measured)
        left = (u["stk_n"] - drop).clamp(min=0) * math.exp(-dt / float(stuck_cal["escape_s"]))
        u["stk_n"] = torch.where(left >= float(stuck_cal.get("min_men", 0.5)), torch.minimum(left, men_new),
                                 torch.zeros_like(left))
    if regen.on(params):
        # regeneration (regen.py: the Brood Horror's 6 HP/s, half for 10 s after a flaming blow, 75 % of its health a battle
        # at most); a battle without a regenerating unit heals nobody
        # (any fire: a flaming shell's own hit and its blast too - the Warpfire Throwers)
        regen.burn(u, params, dt, hp_melee * scale[:, None, :], pw["enemy"].float(), hp_missile * scale[:, None, :],
                   None if hp_art is None else hp_art * scale[:, None, :])
        regen.heal(u, params, dt)
        hp_new = u["hp_abs"]
    u["hp"] = torch.where(present, hp_new / u["hp0"].clamp(min=1e-6), torch.zeros_like(hp_new))
    # seconds since its health first fell below a quarter (never back: the Wounds, effects.py)
    if "low_s" in u:
        low = present & ((u["hp"] < 0.25) | (u["low_s"] > 0))
        u["low_s"] = torch.where(low, u["low_s"] + dt, u["low_s"])
    # The game's casualty rings and the fight's HP (morale.casualty_windows: HP taken and dealt each step - every harm
    # with a striking unit, friendly fire too, as 0x143260a34 books it; the rings move on whole seconds)
    phase = morale.cell_phase(st.t + dt, params, dt)
    morale.casualty_windows(u, taken, dmg.sum(2), params, dt, phase)
    melee_scaled = hp_melee * scale[:, None, :]
    # bookkeeping: missile HP dealt to enemies, decaying (net/strategist/drill_s1's metric; no effect on the battle)
    shot_scaled = (hp_missile * scale[:, None, :] + db) * pw["enemy"]
    u["shot_dealt"] = u["shot_dealt"] * math.exp(-dt / SHOT_DEALT_FADE_S) + shot_scaled.sum(2)
    # contact effects (poison, the censer's contagion, suppressing fire): a hit of a weapon that lays one starts it on
    # the enemy hit (effects.lay; friendly fire lays none); it acts from the next step
    effects.lay(u, params, dt, melee_scaled, mhit, hp_missile * scale[:, None, :], shit, pw["enemy"].float(), st.t,
                blast=None if hits_art is None else hits_art * scale[:, None, :],
                vortex=None if hits_vx is None else hits_vx * scale[:, None, :],
                touch=art_info.get("touch") if art_on else None)
    # the slowing from hits of gunpowder (missile.hit_slow): a hit starts its timer on the enemy hit; it acts in this
    # step's movement (below)
    missile.hit_slow_lay(u, params, dt, hp_missile * scale[:, None, :], shit, pw["enemy"].float(), st.t)
    db_fire = db
    if hp_art is not None and cal["morale"].get("art_not_under_fire"):
        # morale.art_not_under_fire: a shell does not set 'attacked by projectile' (-5) - only the artillery's own -8 /
        # -10 (the game's memory, tmp/old-build/diag_mem/morale: clanrats under a mortar's fire, 673 readings with the
        # artillery effect, the projectile's fields never set, no -5; under warpfire the -5 was there)
        # ... a shell of the artillery's morale (cat_art): the Warpfire Throwers' blast sets the -5, the memory's record
        db_fire = db - torch.where(u["cat_art"][:, :, None], hp_art * scale[:, None, :], torch.zeros_like(hp_art))
    # (a shell without guns of the category artillery, the Globadiers: its own hit sets no 'attacked by projectile' either - the memory's effects of the unit under them: only -8 / -10,
    # tmp/old-build/diag_globadiers/morale_terms.log; as the mortar's shell)
    hp_shot = torch.where((u["rd"] & u["cat_art"])[:, :, None], torch.zeros_like(hp_missile), hp_missile) if art_on else hp_missile
    shot_at = ((hp_shot + db_fire) * pw["enemy"]).sum(1) > 0     # friendly fire does not count (ume_concerned_under_friendly_fire 0)
    u["under_fire_s"] = torch.where(shot_at, torch.zeros_like(u["under_fire_s"]), u["under_fire_s"] + dt)
    attackers = strike & standing[:, :, None]
    # the worst side it is struck from this step (morale: attacked in the flank / rear while it lasts)
    u["flank_hit"] = torch.where(attackers, sector, torch.zeros_like(sector)).amax(1).float()
    u_push = None
    if (cal["morale"].get("attacked_first") or {}).get("on") and "hit_sec" in u:
        # morale.attacked_first: the side is the one each attacker's contact BEGAN on (the database's was_attacked_in_flank
        # / _rear: 'first contact from the flank / rear'), held while that pair stays in contact (the recordings: the
        # first contact's side keeps the game's label as the struck unit turns to face its attacker; the morale probe
        # T-A: from the first blow to the attacker's leaving); u hit_sec [B, N * N] (state.PAIRS), side + 1, 0 none
        Bn, Nn = touch.shape[0], touch.shape[1]
        prev = u["hit_sec"].reshape(Bn, Nn, Nn)
        af = cal["morale"]["attacked_first"]
        side_m = sector.float()
        if af.get("side") == "diagonal":
            # (morale.attacked_first side 'diagonal'; reverse/notes/morale_module.md 2.6, 0x14302682c) the morale's side
            # is the centre-to-centre vector against the diagonals of the struck unit's formation rectangle (front /
            # flank / rear; closer than 2 m: front) - not the blows' +-45 / 135 deg sector, which stays the combat's
            rel = pw["rel_j"]                                         # [B, striker, struck]: the striker seen from j
            sn, cs = torch.sin(rel).abs(), torch.cos(rel)
            fj, dj = pw["front"][:, None, :], pw["depth"][:, None, :]
            in_end = sn * dj <= cs.abs() * fj                         # through its front or back (the diagonals)
            side_m = torch.where(in_end, torch.where(cs >= 0, 0.0, 2.0), 1.0) * torch.ones_like(prev)
            lone = (u["men0"] <= 1)[:, None, :]
            side_m = torch.where(lone, sector.float(), side_m)       # (a lone man: a circle, the blows' sector)
            side_m = torch.where(pw["dist"] < 2.0, torch.zeros_like(side_m), side_m)
        new_pair = (prev <= 0) & attackers
        held = torch.where(prev > 0, prev, torch.where(attackers, side_m + 1, torch.zeros_like(prev)))
        held = torch.where(touch & standing[:, :, None] & (held > 0), held, torch.zeros_like(held))
        u["hit_sec"] = held.reshape(Bn, Nn * Nn)
        u["flank_hit"] = (held.amax(1) - 1).clamp(min=0)
        if af.get("push"):
            # (morale.attacked_first push; morale_module.md 2.6) the recount in which an enemy has just come into
            # contact takes a one-off push: was_attacked_in_flank / _rear (front 0), x2 when that enemy comes in its
            # charge (the run-up: its charge on, 0x1430dbc50); the strongest new one a unit
            pts = torch.where(held == 3, float(params.morale["was_attacked_in_rear"]),
                              torch.where(held == 2, float(params.morale["was_attacked_in_flank"]), 0.0))
            pts = pts * torch.where((charge_now > 0)[:, :, None], 2.0, 1.0)
            pts = torch.where(new_pair & (held > 0), pts, torch.zeros_like(pts))
            u_push = pts.amin(1)
        else:
            u_push = None

    alive = present & (u["men"] > 0) & ~u["gone"]
    standing = alive & ~u["r"]

    # --- the lords ---
    # A lord who falls (dead or shattered) takes his aura with him (the aura below counts standing
    # lords only); st.lord_dead_s times the fall (the metrics' "lord lost").
    has_lord = torch.stack([(u["lord"] & (u["side"] == s)).any(1) for s in (1, 2)], 1)
    lord_alive = torch.stack([(u["lord"] & (u["side"] == s) & alive & ~u["s"]).any(1) for s in (1, 2)], 1)
    dead = has_lord & ~lord_alive
    st.lord_dead_s = torch.where(live[:, None] & dead, torch.where(st.lord_dead_s < 0, torch.zeros_like(st.lord_dead_s),
                                                                    st.lord_dead_s + dt), st.lord_dead_s)
    # sim.json morale.lord_fall: a KILLED lord (health 0) costs the rest of his army the database's
    # general_died_recently (-16) for recent_s, then general_dead (-10) to the end; one who routed OFF
    # THE MAP (gone, men left) general_fled_recently (-16) for fled_s, then nothing; a routed or
    # shattered one still on the field only his aura (+ `routed`, 0) - unless his faction's routed
    # lord crumbles to death (rout_death_s: Vampire Counts, counted as killed that long into his rout).
    fall = cal["morale"]["lord_fall"]
    killed = present & (u["men"] <= 0) & ~u["gone"]
    crumbled = alive & u["r"] & (u["rout_death_s"] > 0) & (u["rout_s"] >= u["rout_death_s"])
    u["dead_s"] = torch.where(live[:, None] & (killed | crumbled | (u["dead_s"] > 0)), u["dead_s"] + dt, u["dead_s"])
    left = present & u["gone"] & (u["men"] > 0) & (u["dead_s"] <= 0)
    u["gone_s"] = torch.where(live[:, None] & (left | (u["gone_s"] > 0)), u["gone_s"] + dt, u["gone_s"])
    side_idx = (u["side"] - 1).clamp(min=0)

    def lords_max(x):           # [B, N]: the side's lords' largest x, for each unit of the side
        return torch.stack([torch.where(u["lord"] & (u["side"] == s), x, torch.zeros_like(x)).amax(1)
                            for s in (1, 2)], 1).gather(1, side_idx)
    killed_s, fled_s = lords_max(u["dead_s"]), lords_max(u["gone_s"])
    fallen = st.lord_dead_s.gather(1, side_idx) >= 0
    M = params.morale
    lord_pts = torch.where(fallen, float(fall.get("routed", 0.0)), 0.0)
    if fall.get("fled"):
        lord_pts = torch.where((fled_s > 0) & (fled_s <= float(fall["fled_s"])),
                               M["ume_concerned_general_fled_recently"], lord_pts)
    if fall.get("killed"):
        lord_pts = torch.where(killed_s > 0, torch.where(killed_s <= float(fall["recent_s"]),
                                                          M["ume_concerned_general_died_recently"],
                                                          M["ume_concerned_general_dead"]), lord_pts)

    # --- morale ---
    d = pw["dist"]
    friends = same_side & ~eye & alive[:, None, :]
    # (the morale does not count a hidden enemy: stealth.py)
    foes = pw["enemy"] & alive[:, None, :] & seen[:, None, :]
    # The lord's aura: full within general_aura_radius, fading linearly to 0 at
    # x inspiration_radius_max_effect_range_modifier (database: 70 m, 105 m).
    r0 = M["general_aura_radius"]
    r1 = r0 * (M["inspiration_radius_max_effect_range_modifier"] if cal["morale"].get("aura_fade") else 1.0)
    reach_share = ((r1 - d) / max(r1 - r0, 1e-6)).clamp(0, 1) if r1 > r0 else (d <= r0).float()
    # morale.lord_own_aura false: the aura reaches the lord's units, not the lord himself (measured: a lord at full
    # health with a friend near stands at leadership + flanks secure, no +4; sim/config/sim.json morale.lord_why).
    giver = same_side & standing[:, None, :] & u["encourages"][:, None, :]
    if not cal["morale"].get("lord_own_aura", True):
        giver = giver & ~eye
    aura = torch.where(giver, reach_share, torch.zeros_like(d)).amax(2)
    worth = u["cost"] * u["hp"]
    collapse = morale.army_collapse(u, params)
    mcal = cal["morale"]
    # Flanks secure (morale.secure, the morale probe): no standing enemy within enemy_m (centre to centre), or friends
    # (not lords) within side_m at both sides (side_deg off the unit's facing, left and right); never while a flank is
    # threatened (lf / rf / bf).
    sc = mcal["secure"]
    enemy_d = torch.where(foes & standing[:, None, :], d, torch.full_like(d, 1e9)).amin(2)
    rel = pw["rel_i"] / geometry.DEG
    side_lo, side_hi = float(sc["side_deg"][0]), float(sc["side_deg"][1])
    beside = friends & standing[:, None, :] & (u["men0"][:, None, :] > 1) & (d <= float(sc["side_m"]))
    covered = ((beside & (rel <= -side_lo) & (rel >= -side_hi)).any(2)
               & (beside & (rel >= side_lo) & (rel <= side_hi)).any(2))
    secure = ~(u["lf"] | u["rf"] | u["bf"]) & ((enemy_d >= float(sc["enemy_m"])) | covered)
    if sc.get("rule") == "sides":
        # morale.secure.rule 'sides' (the probes flankslot / flankslot2, tmp/old-build/diag_stage0_probe; the program: the
        # +5 when no flank slot is threatened and no enemy near on a side whose slot a friend does not hold): an enemy
        # in the unit's list (its centre within the enemy's box widened by list_m + its own radius) counts on its half
        # - left or right of the unit's facing line - and, behind the unit's flank line, on the rear too; a side is
        # held by a friend (not a lord) within friend_m centre to centre at side_deg; the rear is never held
        own_r = 0.5 * torch.sqrt(pw["front"] ** 2 + pw["depth"] ** 2)
        listed = foes & standing[:, None, :] & (
            geometry.centre_box_dist(u, pw["front"], pw["depth"]) <= (float(sc["list_m"]) + own_r)[:, :, None])
        mate = friends & standing[:, None, :] & (u["men0"][:, None, :] > 1) & (d <= float(sc["friend_m"]))
        held_l = (mate & (rel <= -side_lo) & (rel >= -side_hi)).any(2)
        held_r = (mate & (rel >= side_lo) & (rel <= side_hi)).any(2)
        # (straight ahead, rel 0: the left - the morale probe's 'side' lane, a friend 32 m right and the enemy dead ahead:
        # no +5)
        open_ = (((listed & (rel <= 0)).any(2) & ~held_l) | ((listed & (rel > 0)).any(2) & ~held_r)
                 | (listed & (rel.abs() > 90)).any(2))
        secure = ~(u["lf"] | u["rf"] | u["bf"]) & ~open_
    # Winning / losing the fight (morale.outcome, the game's 0x142f55cd4): each unit's combat list - on whole seconds
    # an enemy is in it while in melee contact with the unit (touch: the game's contact list) or while one of the two
    # shoots at the other (aimed: the fire task with its target on top of the shooter's task stack, 0x142f59498 both
    # ways); reverse/notes/morale_module.md 2.6
    aimed = (firing & (m_target >= 0))[:, :, None] & (m_target.clamp(min=0)[:, :, None] == slot[None, None, :])
    t_end = st.t + dt
    rel = (touch | aimed | aimed.transpose(1, 2)) & pw["enemy"] & alive[:, None, :] & alive[:, :, None]
    morale.combat_list(u, rel, phase, t_end)
    combat_pts = morale.outcome(u, params, dt, phase, t_end)
    # The charge's morale (+15, morale.charge): a block of block_s from the charge pose (an attack order, its target's
    # edge within the unit's charge_pose distance - the database's charge_distance_adopt_charge_pose, inside the
    # sprint's charge_dist - not yet in melee), a next one when it ends while the unit still charges or its charge
    # has landed, at most `blocks` a charge; none while routing.
    ti = tgt.clamp(min=0)
    shooter = (u["range"] > 0) & (u["a"] > 0)
    t_reach = pw["gap"].gather(2, ti[:, :, None]).squeeze(2)
    # a shooter under an attack order walks until its target's centre is within range and stops there (the scripted
    # range: archers stopped ~131 m centre to centre, range 130; missile.range_why); range_centre false: the old
    # edge-to-edge 0.95 x range
    if cal["missile"].get("range_centre"):
        in_range = pw["dist"].gather(2, ti[:, :, None]).squeeze(2) <= u["range"]
    else:
        in_range = t_reach <= 0.95 * u["range"]
    close_in = (kind == O.ATTACK) & ~(shooter & in_range) & ~sk_run
    mc = mcal["charge"]
    charging = standing & close_in & ~engaged & (t_reach <= u["charge_pose"])
    landed = standing & engaged & (kind == O.ATTACK) & (charge_now > 0)
    left_s = (u["chm_s"] - dt).clamp(min=0)
    first_block = charging & (u["chm_n"] <= 0)
    next_block = ((u["chm_s"] > 0) & (left_s <= 0) & (charging | landed) & (u["chm_n"] >= 1)
                  & (u["chm_n"] < float(mc["blocks"])))
    if (mc.get("moving") or {}).get("on"):
        # morale.charge.moving: the charge's morale goes with the unit charging = moving (u mv: the last step's own move)
        # under an attack order. A block ends; another follows if the unit still moves, with no cap; in melee a unit that
        # moves under an attack order with no block running starts one (the recordings, 92 battles: at a block's end
        # another block followed in 54-64 % of the cases when the game's moving flag was on, 0-2 % when off, for the
        # 1st, 2nd and 3rd block alike; 93 % of the label's starts deep in melee came with the flag on, against 12 % of
        # deep-melee seconds; the block is the database's charge_timeout 60 in tenths of a second, as waver_base_timeout)
        moving_att = standing & (kind == O.ATTACK) & u["mv"] & ~sk_run
        next_block = (u["chm_s"] > 0) & (left_s <= 0) & moving_att
        if mc["moving"].get("melee_start"):
            first_block = first_block | (moving_att & engaged & (u["chm_s"] <= 0))
    new_block = first_block | next_block
    u["chm_s"] = torch.where(new_block, torch.full_like(left_s, float(mc["block_s"])), left_s)
    u["chm_n"] = torch.where(new_block, u["chm_n"] + 1, u["chm_n"])
    u["chm_n"] = torch.where(~charging & ~engaged & (u["chm_s"] <= 0), torch.zeros_like(u["chm_n"]), u["chm_n"])
    u["chm_s"] = torch.where(standing, u["chm_s"], torch.zeros_like(u["chm_s"]))
    rr = mcal.get("routing_enemies_reach") or {}
    routing_enemies_m = float(rr["m"]) if rr.get("on") else M["routing_unit_effect_distance_front"]
    blocks = torch.ones_like(foes)
    rw = mcal.get("rally_weak") or {}
    if rw.get("on"):
        # morale.rally_weak: an enemy weaker than rally_weak.ratio of the router (strategic value: combat potential x
        # health) neither blocks its rally nor counts as the nearest enemy (the probe hyp: night runners at 3 % kept
        # 25-30 m from a router and it rallied at the clock's 18.6 s; the recordings: the strongest enemy within 95 m
        # at 0.17-0.33 of the router - rallies 0.087 a second, none within 95 m 0.136, 0.33-0.5 - 0.006)
        sv = morale.strategic_value(u, params)
        blocks = sv[:, None, :] >= float(rw["ratio"]) * sv[:, :, None]
    if terrain.on(u):
        # on the hill (+10, the database's ume_encouraged_on_the_hill; terrain.hill)
        ctx_hill = terrain.hill(u, pw, alive, params)
    ctx = {
        "aura": aura * standing.float(),
        "collapse": collapse,
        "lord_dead_points": lord_pts,
        "secure": secure,
        "hill": ctx_hill if terrain.on(u) else None,
        "in_melee": engaged,
        "combat": combat_pts,
        "attack_push": u_push,
        # A routing expendable unit scares nobody (morale.expendable_scares_expendable: only other expendable units;
        # the database's attribute text, measured: sim/config/sim.json morale.expendable_why).
        "routing_friends": (friends & u["r"][:, None, :] & ~(u["expendable"][:, None, :] & ~(
            u["expendable"][:, :, None] & bool(cal["morale"].get("expendable_scares_expendable"))))
                            & (d <= M["routing_unit_effect_distance_front"])).float().sum(2),
        # routing enemies within the database's routing_unit_effect_distance_front (100 m, centre to centre), or within
        # morale.routing_enemies_reach m when it is on (measured: the recordings' labels count routers to ~200 m)
        "routing_enemies": (foes & u["r"][:, None, :] & (d <= routing_enemies_m)).float().sum(2),
        # The game's "under missile attack" holds morale.under_fire_s after the last projectile hit (measured).
        "under_fire": u["under_fire_s"] < float(cal["morale"].get("under_fire_s", 2.0)),
        # A standing enemy within enemy_effect_range (70 m) worth morale.strong_ratio times the unit or more (cost x
        # health): the game's 'enemies superior in strength and speed' (the morale probe; speed is not needed).
        "strong_enemy": (foes & standing[:, None, :] & (d <= M["enemy_effect_range"])
                         & (worth[:, None, :] >= knobs.get(u, "strong_ratio", float(mcal["strong_ratio"]), 3)
                            * worth[:, :, None])).any(2),
        # morale.strong_enemy rule "balance": the enemies' strength around the unit against its own and its
        # friends' (morale.strong_power); the term is then the database's -3 ... -24 scale (morale.strong_points).
        # Rule "code" (the game's program, the memory's points: tmp/old-build/diag_mem/morale): the same with the program's
        # weights by the formations' rectangle distance (geometry.rect_gap) and whole strengths, rounded points.
        "strong_power": (morale.strong_power(u, d, foes & standing[:, None, :], friends & standing[:, None, :], params,
                                             gap=(geometry.rect_gap(u["x"], u["z"], u["b"], pw["front"], pw["depth"])
                                                  if (mcal.get("strong_enemy") or {}).get("rule") == "code" else None))
                         if (mcal.get("strong_enemy") or {}).get("rule") in ("balance", "code") else None),
        # (morale.rally_any_enemy: any enemy blocks the rally, routing ones too - the recordings: within 95 m of a
        # routing enemy 0.9 % rallied a second, 12.6 % with none; sim/evidence/open_battle/spec.md 4)
        "enemy_near": (foes & (standing[:, None, :] | bool(mcal.get("rally_any_enemy"))) & blocks
                       & (d <= mcal["rally_free_m"])).any(2),
        # the nearest standing enemy's centre (m; morale.rally_hazard: the rally's chance a second by it) and the time
        "foe_d": torch.where(foes & standing[:, None, :] & blocks, d, torch.full_like(d, 1e9)).amin(2),
        "t": st.t,
    }
    if (mcal.get("fear") or {}).get("on") and "fear" in u:
        # Fear (morale.fear; the database's causes_fear: ume_concerned_unit_frightened -8 within fear_effect_range 20 m):
        # an enemy that causes fear with its formation's edge within that range of the unit's (pw gap: the men nearest,
        # the box of a 51 m wide demigryph line - not its centre); not to a unit immune to psychology (itp) or that causes
        # fear itself (docs/ru/game/mechanics/monsters.md); several do not stack
        near = pw["gap"] <= float(M["fear_effect_range"])
        if mcal["fear"].get("reach") == "centre_box":
            # morale.fear.reach "centre_box" (the game's program, its list of units near: the unit's centre within the
            # enemy's rectangle widened by fear_effect_range + the unit's own radius - half its box's diagonal; the
            # memory's fear onsets, tmp/old-build/diag_mem/morale: at 35.2 / 32.6-34.3 m from the enemy box against 35.6)
            near = geometry.centre_box_dist(u, pw["front"], pw["depth"]) <= (
                float(M["fear_effect_range"]) + 0.5 * torch.sqrt(pw["front"] ** 2 + pw["depth"] ** 2))[:, :, None]
        ctx["fear"] = ((foes & u["fear"][:, None, :] & near).any(2) & ~u["itp"] & ~u["fear"])
    if (mcal.get("terror") or {}).get("on") and "terror" in u:
        # Terror (morale.terror; the database's causes_terror: terror_effect_range 5 m): an enemy that causes terror with its
        # edge within that range of the unit's (pw gap, as fear's); who runs and for how long: morale.py
        ctx["terror"] = (foes & u["terror"][:, None, :] & (pw["gap"] <= float(M["terror_effect_range"]))).any(2)
    began = morale.step(u, ctx, params, dt)
    standing = alive & ~u["r"]
    pin_s = float(cal["contact"].get("rout_pin_s") or 0.0)
    r_pin = torch.zeros_like(alive)
    if pin_s > 0 and "rpin_s" in u:
        # the rout's exit starts for a formation that routs from melee (in melee the step before); it ends after
        # rout_pin_s, at a rally, or when the unit is gone
        start_pin = began & u["m"] & (u["men0"] > 1)
        keep = alive & u["r"] & ((u["rpin_s"] > 0) | start_pin)
        u["rpin_s"] = torch.where(start_pin, torch.full_like(u["rpin_s"], 1e-6),
                                  torch.where(keep, u["rpin_s"], torch.zeros_like(u["rpin_s"])))
        u["rpin_d"] = torch.where(keep & ~start_pin, u["rpin_d"], torch.zeros_like(u["rpin_d"]))
        r_pin = keep

    # --- fatigue ---
    # An ended move is rest too: KEEP preserves the order, not an eternal ready stance.
    # Explicit attacks and aiming/turning shooters remain ready between active bouts.
    # The recordings do not expose a combat-stance flag; pending work is our proxy.
    # movement.velocity brakes to rest within 0.5 m of the destination.
    pending_move = point & (((u["ox"] - u["x"]) ** 2 + (u["oz"] - u["z"]) ** 2) > 0.5 ** 2)
    idle = standing & ~pending_move & (kind != O.ATTACK) & (aim_at < 0) & ~sk_run
    # The charge sprint (the database's battle_entities charge distance and charge speed): under an attack order, at
    # a run or a walk, a unit closes the last charge_dist metres (30 infantry, 35 lords) to its target at its charge
    # speed - a charge then (the run-up above); a move order gives none (the melee probe: the last 30 m at 3.65-3.88
    # m/s at a run of 3.0, the last 10 m 3.9-4.7, at a walk the same). Movement below runs it; fatigue pays for it.
    sprint = close_in & (t_reach <= u["charge_dist"]) & ~busy_t
    if not cal["contact"].get("pursuit_sprint", True):
        # (contact.pursuit_sprint false: no sprint after a routing target - the pursuit has no charge, pursuit_why; a
        # pursuer runs at its run speed and falls behind a faster router: the routmob probe, contact.pursuit_sprint_why)
        # A large chaser (size above small: the cavalry) takes it (contact.pursuit_large_charge): the game gives every
        # chaser man a new charge on the nearest router within max(4 m, pursue_max_charge_time 5 s x (its charge speed -
        # the router's run)) - ~35 m for a horse: always (reverse/notes/charge_module.md 2.4)
        big_chase = u["large"] & bool(cal["contact"].get("pursuit_large_charge")) if "large" in u else False
        sprint = sprint & (~u["r"].gather(1, ti) | big_chase)
    fcal = cal["fatigue"].get("calibration", {})
    if fcal.get("charging") == "sprint":
        # The charge's fatigue (the database's charging +34 a tick) while the unit sprints at its target under the
        # attack order, up to the contact; nothing after the blow (fatigue.calibration.charging_why).
        fat_charge = standing & sprint & ~engaged
    else:
        # (the old rule: +34 only in the first fatigue.calibration.charge_s seconds after a charge's first blow)
        charge_s = float(fcal.get("charge_s", decay))
        fat_charge = engaged & (charge_now > 1 - charge_s / decay)
    activity = {"melee": engaged, "charging": fat_charge, "shooting": firing,
                "running": speed > u["walk"] + 0.3, "walking": speed > 0.3,
                "idle": idle, "active": alive, "attack": kind == O.ATTACK, "single": u["men0"] <= 1,
                "run_order": u["order_run"].bool(), "routing": alive & u["r"], "vigour": vigour,
                "move_order": (kind == O.MOVE) | (kind == O.WITHDRAW), "shooter": u["range"] > 0,
                # it strikes the enemies it touches this step (not leaving, not in a hold's exit window): a lone man
                # in melee pays by it (fatigue.calibration.single_melee)
                "strikes": striker & engaged}
    near_m = float(cal["fatigue"].get("calibration", {}).get("ready_enemy_m", 0.0))
    if near_m > 0:
        activity["enemy_near"] = (foes & standing[:, None, :] & (d <= near_m)).any(2)
    fatigue.step(u, activity, params, dt)

    # --- movement ---
    gx, gz = u["x"].clone(), u["z"].clone()
    gx = torch.where(point, u["ox"], gx)
    gz = torch.where(point, u["oz"], gz)
    tx, tz = u["x"].gather(1, ti), u["z"].gather(1, ti)
    attack = kind == O.ATTACK
    # (t_reach, in_range, close_in: the target's reach above, at the charge's morale)
    gx = torch.where(close_in, tx, gx)
    gz = torch.where(close_in, tz, gz)
    want = torch.where(run, u["run"], u["walk"])
    # (the charge sprint: `sprint` above, at the fatigue)
    want = torch.where(sprint, u["charge_speed"], want)
    moving = standing & (point | close_in)
    if sk_cal.get("on") and "skr" in u:
        # the skirmish run: away from the nearest enemy at the run speed, whatever the order
        gx = torch.where(sk_run, sk_x, gx)
        gz = torch.where(sk_run, sk_z, gz)
        want = torch.where(sk_run, u["run"], want)
        moving = moving | sk_run
    # (morale.flee_near_m: 0 - away from every standing enemy weighted 1/d, the own edge only with none standing;
    # absent / 150 - the old rule: only enemies within 150 m, the own edge beyond; sim/config/sim.json flee_near_why)
    fx, fz = movement.flee_goal(u, pw, alive, st.bounds, float(cal["morale"].get("flee_near_m", 150.0)))
    routing = alive & u["r"]
    dodge = cal["morale"].get("rout_dodge")
    if dodge and dodge.get("on", True):
        # A chased router does not run straight from its chaser (morale.rout_dodge; sim/config/sim.json rout_dodge_why):
        # with a standing enemy formation within dodge["m"] it heads dodge["deg"] off the line from that enemy, to a
        # side fixed per (battle row, unit), so its speed away from the chaser is cos(deg) of its speed (the game's
        # routers: 0.48-0.52 at 3-20 s of the rout; the simulator's straight flight gave 0.85-0.90).
        fx, fz = movement.dodge_goal(u, pw, alive, fx, fz, float(dodge["m"]), float(dodge["deg"]), st.bounds)
    gx = torch.where(routing, fx, gx)
    gz = torch.where(routing, fz, gz)
    want = torch.where(routing, u["run"] * cal["morale"]["rout_speed"], want)
    if pin_s > 0 and cal["contact"].get("rout_pin_speed"):
        # in its rout's exit it gathers speed: the recordings' share of its own free rout speed by second (0.41 in the
        # first second to 1.0 by the seventh; contact.rout_pin_speed)
        want = torch.where(r_pin, want * movement.ramp(u["rpin_s"], cal["contact"]["rout_pin_speed"]), want)
    crowd = cal["morale"].get("rout_crowd")
    if crowd:
        # A router among other formations is slowed by their men (morale.rout_crowd; soft collision of the models): a
        # share of its rout speed by the standing formations (any, lords too) whose centres are within crowd["m"] of
        # its own - own and enemy counted apart, the lower share taken; not in its rout's exit (that has its ramp).
        near = (pw["dist"] < float(crowd["m"])) & standing[:, None, :] & ~eye
        n_own = (near & same_side).sum(2).clamp(max=len(crowd["own"]) - 1)
        n_en = (near & ~same_side & (u["side"][:, None, :] > 0)).sum(2).clamp(max=len(crowd["enemy"]) - 1)
        c_own = _const_tensor(crowd["own"], want.dtype, want.device)
        c_en = _const_tensor(crowd["enemy"], want.dtype, want.device)
        f_own = c_own[n_own]
        f_en = c_en[n_en]
        slow = routing & (u["men0"] > 1) & ~r_pin
        want = torch.where(slow, want * torch.minimum(f_own, f_en), want)
        if cal["contact"].get("move_crowd"):
            # A formation on the move through its own that stand still: the same soft collision (contact.move_crowd), the
            # own's shares; a lord or a friend on the move does not count (not measured: the one lane's friend stood)
            still = (torch.sqrt(u["vx"] ** 2 + u["vz"] ** 2) <= 0.3) & (u["men0"] > 1)
            n_st = (near & same_side & still[:, None, :]).sum(2).clamp(max=len(crowd["own"]) - 1)
            f_st = c_own[n_st]
            want = torch.where(moving & ~routing & ~engaged & (u["men0"] > 1), want * f_st, want)
    moving = moving | routing
    # A unit in melee closes up to its nearest opponent (walking) until the formations touch.
    foe_gap = torch.where(touch & standing[:, None, :], pw["gap"], torch.full_like(pw["gap"], 1e9))
    close_to = foe_gap.argmin(2)
    close_gap = foe_gap.min(2).values
    closing = engaged & ~leaving & (close_gap > 0) & (close_gap < 1e9)
    retarget = torch.zeros_like(closing)
    if cal["contact"].get("retarget_walk"):
        # A formation in melee told to attack an enemy it does not touch (and not leaving: the target nearer than
        # attack_leave's leave_m) is not held where it fights nor closes on its nearest foe: it walks to its target
        # (contact.retarget_walk; the fresh-order probe: swordsmen told to attack clanrats 4 m beside the clanrats
        # they fought turned 75-80 deg and walked 8 m to them in 6-8 s, moving 0.85-0.90 of the first 10 s).
        ti_r = tgt.clamp(min=0)[:, :, None]
        retarget = (engaged & ~leaving & (kind == O.ATTACK) & (tgt >= 0) & ~touch.gather(2, ti_r).squeeze(2)
                    & (u["men0"] > 1) & (u["range"] <= 0))
        closing = closing & ~retarget
        want = torch.where(retarget, u["walk"], want)
    push = torch.zeros_like(closing)
    push_cal = cal["contact"].get("move_push") or {}
    if push_cal.get("on") and leave_m > 0:
        # A formation under a move contact.leave_m or more away that is not a leave (given before the contact, its point
        # through the enemy: leave_away_only) is not held where it touches the enemy: it pushes on to its point, fighting,
        # at a share of its order's speed by the share of its front the enemy formations it touches cover across its way
        # (geometry.blocked_share; contact.move_push walk / run tables; sim/config/sim.json contact.move_push_why: the
        # walkpass2 probe - swordsmen whose straight way clipped held clanrats by 2-6 m went on at 0.65-0.89 of their
        # speed with the melee flag lit, by 11 m at 0.26-0.49, by 14-15 m and straight through at 0.08-0.21).
        push = engaged & (kind == O.MOVE) & ~leaving & (point_d >= leave_m) & (u["men0"] > 1)
        cover = geometry.blocked_share(u, pw, touch & standing[:, None, :], u["ox"], u["oz"])
        share = torch.where(run, movement.ramp(cover, push_cal["run"]), movement.ramp(cover, push_cal["walk"]))
        want = torch.where(push, want * share, want)
        closing = closing & ~push
    cx, cz = u["x"].gather(1, close_to), u["z"].gather(1, close_to)
    gx = torch.where(closing, cx, gx)
    gz = torch.where(closing, cz, gz)
    want = torch.where(closing, u["walk"], want)
    moving = moving | closing
    locked = engaged & (~leaving | pinned) & ~closing & ~retarget & ~push
    if cal["contact"].get("chase"):
        # a chaser in contact with its leaving target (above) is not held in place: it moves with it (below)
        locked = locked & ~chasing
    # Hits of gunpowder slow the small formations they hit, routers too (missile.hit_slow; sim/config/sim.json hit_slow.why:
    # the hitslow probe - clanrats running at handgunners x0.68, walking x0.94; bolts nothing; the hit reactions)
    if "hs_s" in u:
        want = want * missile.hit_slow_factor(u, params, want > u["walk"] + 0.3)
    # The way round 'cannot stand' ground (detour.py; sim/config/sim.json terrain.passable.detour; sim/evidence/diag_map/
    # pathing.md): a unit heading for its point or closing on its attack's target, out of melee, walks the shortest way
    # of straight legs from corner to corner round the closed areas grown by half its front + pad_m - its goal this step
    # is its next corner; a straight line clear of the growth: no corner, the step as before bit for bit. (fgx, fgz: the
    # goal itself - the side-step, the arrival and the facing read it.)
    fgx, fgz, has_way = gx, gz, None
    if passable and "pa_n" in u and detour.cfg_of(params) is not None:
        follow = standing & (point | close_in) & ~routing & ~engaged & ~sk_run & ~closing & ~retarget & ~push
        if cg_mode:
            gx, gz, has_way, way_d = detour.steer(
                u, params, gx, gz, follow, pw["front"], dt, st.t, st.bounds,
                plan_due=getattr(st, "_detour_plan_due", None),
                escape_due=getattr(st, "_detour_escape_due", None),
            )
        else:
            gx, gz, has_way, way_d = detour.steer_dispatch(
                st, u, params, gx, gz, follow, pw["front"], dt, st.t, st.bounds,
            )
    # Turning on the move (turn.move_turn; the database's battle_entities turn_rate, the turning probe
    # tmp/old-build/movelords): a unit heading for a point off its facing turns towards it at its men's turn rate (a formation's
    # men about-face where they stand: its front becomes the old back rank) and runs only the way it faces - its speed
    # towards the point is its speed x cos(the angle between its facing and the way), none beyond 90 deg. A formation
    # stepping a few metres back or aside (contact.step_m) and a unit held in melee do not turn so.
    t_cal = cal.get("turn") or {}
    steer = torch.zeros_like(moving)
    if t_cal.get("move_turn"):
        dxg, dzg = gx - u["x"], gz - u["z"]
        d2 = dxg * dxg + dzg * dzg
        step_m = float(cal["contact"]["step_m"])
        # (a unit on a way round closed ground side-steps only near its goal, not near a corner)
        d2f = d2 if has_way is None else torch.where(has_way, (fgx - u["x"]) ** 2 + (fgz - u["z"]) ** 2, d2)
        sidestep = standing & point & ~routing & (d2f < step_m ** 2) & (u["men0"] > 1)
        steer = moving & alive & ~locked & ~sidestep & (d2 > 0.25)
        before_b = u["b"].clone()
        movement.face(u, dxg, dzg, steer)
        movement.limit_turn(u, before_b, steer, u["turn"] * dt)
        off = torch.remainder(torch.rad2deg(torch.atan2(dxg, dzg)) - u["b"] + 180, 360) - 180
        want = torch.where(steer, want * torch.cos(torch.deg2rad(off)).clamp(min=0), want)
    if terrain.on(u):
        # the slope along the way (terrain.speed_factor: up x 1 / (1 + g), down x (1 + |g|) at most x1.5; the probe
        # terrain's shuttles; sim/config/sim.json terrain.why)
        dxw, dzw = gx - u["x"], gz - u["z"]
        dw = torch.sqrt(dxw * dxw + dzw * dzw).clamp(min=1e-6)
        tcal = params.sim["terrain"]
        g = terrain.slope(u, u["x"], u["z"], dxw / dw, dzw / dw, float(tcal["slope_L_m"]))
        want = want * terrain.speed_factor(g, float(tcal["speed_down_max"]))
        if ground.on(u) and has_trees:
            # the trunks in the way (ground.trunk_speed: each man's detour round the trunks he meets; strider and
            # ignore_trees pass through)
            want = want * ground.trunk_speed(u, pw["front"], pw["depth"], params)
    vx, vz = movement.velocity(u, gx, gz, want, moving, dt, None if has_way is None else (has_way, way_d))
    stop = locked | ~alive
    snare_now, busy_now = (abilities.snared(u, params), abilities.busy(u, params)) if has_ab else (None, None)
    if snare_now is not None:
        # (abilities.snared, this step's records: the Seismic Snare) a snared unit does not walk - its melee goes on in
        # place (the game's program T2: its men do not reach for an enemy beyond their weapons); a router neither
        stop = stop | snare_now
    if busy_now is not None:
        # (abilities.busy, this step's timers) the owner of an active loop-stance ability stands (the Grinders' drills)
        stop = stop | busy_now
    vx = torch.where(stop, torch.zeros_like(vx), vx)
    vz = torch.where(stop, torch.zeros_like(vz), vz)
    if cal["contact"].get("chase"):
        # a chaser in contact keeps pace with its leaving target, at most at its own run speed (it falls behind a faster
        # leaver; out of contact it runs at the target like any attacker)
        tvx, tvz = vx.gather(1, ti), vz.gather(1, ti)
        cap = (u["run"] / torch.sqrt(tvx * tvx + tvz * tvz).clamp(min=1e-6)).clamp(max=1.0)
        keep_pace = chasing & standing
        vx = torch.where(keep_pace, tvx * cap, vx)
        vz = torch.where(keep_pace, tvz * cap, vz)
    u["vx"], u["vz"] = vx, vz
    u["x"] = u["x"] + vx * dt
    u["z"] = u["z"] + vz * dt
    if pin_s > 0 and "rpin_s" in u:
        # the rout's exit: the way run since it began (the contact test above leaves it out) and its clock
        u["rpin_d"] = torch.where(r_pin, u["rpin_d"] + torch.sqrt(vx * vx + vz * vz) * dt, u["rpin_d"])
        u["rpin_s"] = torch.where(r_pin, u["rpin_s"] + dt, u["rpin_s"])
        over = r_pin & (u["rpin_s"] >= pin_s)
        u["rpin_s"] = torch.where(over, torch.zeros_like(u["rpin_s"]), u["rpin_s"])
        u["rpin_d"] = torch.where(over, torch.zeros_like(u["rpin_d"]), u["rpin_d"])
    if cal["contact"].get("friend_push", True):
        # (contact.friend_push false: own formations stand in each other as in the game - the recordings show own
        # centres within 2 m in 0.2-0.3 % of pair-seconds and no drift apart; sim/config/sim.json contact.friend_push_why)
        pw2 = geometry.pairwise(u, spacing)
        px, pz = movement.separate(pw2, standing[:, :, None] & standing[:, None, :] & same_side & ~eye)
        u["x"] = u["x"] + px
        u["z"] = u["z"] + pz
    movement.clamp_to_map(u, st.bounds)
    if passable:
        # 'cannot stand' (terrain.passable): a unit's centre does not step onto such a node - a step that would end on one
        # (from a free node) is not made, the unit stays where the step began and stands this step (the game's men keep
        # out of the navigation's closed areas: the lord stopped ~1.8 m short of the first closed node, scan.md; the
        # game's path round the area is not modelled - terrain.passable.why). A unit already on one walks off freely
        into = alive & ground.blocked(u, u["x"], u["z"]) & ~ground.blocked(u, old["x"], old["z"])
        u["x"] = torch.where(into, old["x"], u["x"])
        u["z"] = torch.where(into, old["z"], u["z"])
        vx = torch.where(into, torch.zeros_like(vx), vx)
        vz = torch.where(into, torch.zeros_like(vz), vz)
        u["vx"], u["vz"] = vx, vz
        if "blk_s" in u:
            u["blk_s"] = u["blk_s"] + into.float() * dt
        if has_way is not None:
            detour.spoil(u, into, st.t)

    # --- facing and the observed flags ---
    spd = torch.sqrt(vx * vx + vz * vz)
    mv = alive & (spd > 0.3)
    # A formation steps a few metres back or aside to its point without turning round.
    goal_d = torch.sqrt((fgx - u["x"]) ** 2 + (fgz - u["z"]) ** 2)
    shuffle = standing & point & ~routing & (goal_d < cal["contact"]["step_m"]) & (u["men0"] > 1)
    # (a unit turning on the move keeps the facing it turned to above)
    movement.face(u, vx, vz, mv & ~shuffle & ~steer)
    near_foe = torch.where(touch & standing[:, None, :], d, torch.full_like(d, 1e9))
    opp = near_foe.argmin(2)
    has_opp = near_foe.min(2).values < 1e9
    ox_, oz_ = u["x"].gather(1, opp), u["z"].gather(1, opp)
    # A formation under a move to a point farther than contact.step_m keeps the facing of its way: it does not turn to the
    # enemy it clips (contact.push_keep_facing; the walkpass2 probe: the game's walker stays within 15 deg of its way while
    # it pushes past held clanrats, melee flag lit; turned to them, the twin's walker ran only cos(53 deg) of its speed
    # towards its point - the stall of rect_gap)
    face_opp = has_opp & ~mv & standing & ~steer
    if cal["contact"].get("push_keep_facing"):
        face_opp = face_opp & ~((kind == O.MOVE) & (point_d >= float(cal["contact"]["step_m"])) & (u["men0"] > 1))
    fdx, fdz = ox_ - u["x"], oz_ - u["z"]
    if cal["contact"].get("square_front"):
        # Formation against formation (contact.square_front; sim/config/sim.json contact.square_front_why): the fight's
        # anchor is the unit's attack target where it touches it, else its nearest opponent. A formation attacking its
        # anchor faces square to the anchor's side it touches (its front if it meets the anchor's front: the fronts
        # parallel), not the anchor's centre; one that does not attack it keeps its facing, and turns (square to that
        # side) only to an anchor attacking it from outside its front (contact.front_deg) - not to a passer or a unit
        # fighting another (the sidecontact probe: swordsmen attacking clanrats 6-18 m off their line turned 6-16 deg on
        # the way in and back to 180-186 in melee, the held clanrats stayed at 3-5; the twin turned both to the other's
        # centre, 206 / 17, the box's corner off the bystander; the walkpass2 probe: held clanrats the walker clipped
        # never targeted it). The anchor's side: where this unit is seen from it, as geometry.pairwise.
        on_t = (kind == O.ATTACK) & (tgt >= 0) & touch.gather(2, tgt.clamp(min=0)[:, :, None]).squeeze(2)
        anc = torch.where(on_t, tgt.clamp(min=0), opp)
        ax_, az_ = u["x"].gather(1, anc), u["z"].gather(1, anc)
        ob = u["b"].gather(1, anc) * geometry.DEG
        rel = geometry.wrap(torch.atan2(u["x"] - ax_, u["z"] - az_) - ob)
        of, od = pw["front"].gather(1, anc), pw["depth"].gather(1, anc)
        s, c = torch.sin(rel), torch.cos(rel)
        thru = s.abs() * od <= c.abs() * of
        side = torch.where(thru, torch.where(c >= 0, 0.0, 180.0), torch.where(s >= 0, 90.0, -90.0)) * geometry.DEG
        into = ob + side + math.pi                                     # against the outward normal of that side
        sq = (u["men0"] > 1) & (u["men0"].gather(1, anc) > 1)
        attacked = (kind.gather(1, anc) == O.ATTACK) & (tgt.gather(1, anc) == slot[None, :])
        seen = geometry.wrap(torch.atan2(ax_ - u["x"], az_ - u["z"]) - u["b"] * geometry.DEG).abs()
        outside = seen > float(cal["contact"]["front_deg"]) * geometry.DEG
        face_opp = face_opp & (~sq | on_t | (attacked & outside))
        fdx = torch.where(sq, torch.sin(into), fdx)
        fdz = torch.where(sq, torch.cos(into), fdz)
    movement.face(u, fdx, fdz, face_opp)
    wt = aim_at.clamp(min=0)
    if done_deg is not None:
        # a standing shooter keeps its facing; it turns only to a target beyond stand_fire_arc_deg (turning above)
        movement.face(u, u["x"].gather(1, wt) - u["x"], u["z"].gather(1, wt) - u["z"],
                      turning & ~mv & ~has_opp & standing)
    else:
        mt = m_target.clamp(min=0)
        movement.face(u, u["x"].gather(1, mt) - u["x"], u["z"].gather(1, mt) - u["z"], firing & ~mv & ~has_opp)
        # A shooter that aims or turns to its target (not yet shooting) faces it too.
        movement.face(u, u["x"].gather(1, wt) - u["x"], u["z"].gather(1, wt) - u["z"],
                      (aim_at >= 0) & ~firing & ~mv & ~has_opp & standing)
    # A formation in melee turns slowly (measured): an enemy on its flank or rear stays there.
    movement.limit_turn(u, old["b"], engaged & ~leaving & (u["men0"] > 1), cal["contact"]["melee_turn_deg_s"] * dt)
    # Out of melee a standing unit turns in place at turn.formation_deg_s (measured, sim/config/sim.json turn.why); a
    # lord or another single entity at his turn rate (the database's battle_entities turn_rate; turn.single_deg_s, if
    # set, overrides it). A unit on the move turns as above (turn.move_turn), else it faces the way it walks.
    if "oface" in u:
        # The facing order (Orders.face; turn.face_delay_s, sim/config/sim.json turn.face_why - the game's
        # goto_location_angle_width): a unit standing at its point (HOLD, or its move / withdraw ended within 1 m), out
        # of melee, not touching an enemy, not shooting, aiming or turning to a missile target, re-forms for
        # face_delay_s (a lone man: face_delay_single_s) with its facing unchanged, then turns to the facing at the
        # standing rate below (formation_deg_s; a lone man his own). Under ATTACK and in melee the facing does nothing;
        # a shooter's own target wins over it.
        arrived = ~point | (goal_d <= 1.0)
        shooting = (aim_at >= 0) | firing | turning
        off = (torch.remainder(u["oface"] - u["b"] + 180, 360) - 180).abs()
        face_ready = (standing & (u["oface"] >= 0) & (kind != O.ATTACK) & arrived & ~mv & ~engaged & ~steer & ~has_opp
                 & ~shooting & (off > 1e-3))
        # In melee (turn.face_melee_delay_s; sim/config/sim.json turn.face_melee_why: the meleeturn / meleeturn2 probes):
        # a formation at its point holding a facing order while engaged keeps its bearing (no 2 deg/s drift to its opponent) for
        # face_melee_delay_s, then turns to the facing at formation_deg_s.
        fm_delay = t_cal.get("face_melee_delay_s")
        # (at its point: a move to a farther point given in melee is a leave - it turns and walks as any leaver, the
        # facing waits for the arrival)
        melee_face = ((standing & (u["oface"] >= 0) & (kind != O.ATTACK) & engaged & (u["men0"] > 1) & (off > 1e-3)
                       & arrived) if fm_delay is not None else torch.zeros_like(face_ready))
        u["oface_s"] = torch.where(face_ready | melee_face, u["oface_s"] + dt, torch.zeros_like(u["oface_s"]))
        if fm_delay is not None:
            turned = old["b"].clone()
            tmp = {"b": u["oface"].clone()}
            movement.limit_turn(tmp, old["b"], torch.ones_like(melee_face), float(t_cal.get("formation_deg_s", 360.0)) * dt)
            turned = torch.where(u["oface_s"] >= float(fm_delay) - 1e-6, tmp["b"], turned)
            u["b"] = torch.where(melee_face, turned, u["b"])
        delay = torch.where(u["men0"] > 1, torch.full_like(u["b"], float(t_cal.get("face_delay_s", 0.0))),
                            torch.full_like(u["b"], float(t_cal.get("face_delay_single_s", 0.0))))
        am = t_cal.get("face_after_move_s")
        if am is not None:
            # (turn.face_after_move_s; sim/evidence/reissue) a unit that walked to its point turns to its facing
            # face_after_move_s after it stands, not face_delay_s: its clock is kept that far on while it moves
            moving_f = mv & (u["oface"] >= 0) & ~engaged & (kind != O.ATTACK)
            u["oface_s"] = torch.where(moving_f, (delay - float(am)).clamp(min=0), u["oface_s"])
        u["b"] = torch.where(face_ready & (u["oface_s"] >= delay - 1e-6), u["oface"], u["b"])
    if t_cal.get("formation_deg_s"):
        single = (torch.full_like(u["b"], float(t_cal["single_deg_s"])) if t_cal.get("single_deg_s") is not None
                  else u["turn"])
        rate = torch.where(u["men0"] > 1, torch.full_like(u["b"], float(t_cal["formation_deg_s"])), single)
        movement.limit_turn(u, old["b"], standing & ~mv & ~engaged & ~steer, rate * dt)
    router_hit = torch.where(strike & touch_geo & u["r"][:, None, :], d, torch.full_like(d, 1e9))
    router = router_hit.argmin(2)
    has_router = router_hit.min(2).values < 1e9
    target = torch.where(has_opp & standing, opp, torch.where(shown, shown_tgt,
                                                               torch.where(has_router, router, torch.full_like(opp, -1))))
    u["target"] = torch.where(alive, target, torch.full_like(target, -1))
    # a router in its rout's exit touched by a standing enemy is in melee too (the game's flag: median 7 s after a rout
    # from melee, contact.rout_pin_why)
    held_router = r_pin & (u["rpin_s"] > 0) & (touch & standing[:, None, :]).any(2) if pin_s > 0 else torch.zeros_like(alive)
    # a router within the pursuit's reach of a chaser (contact.pursue_gap_m above) is in melee too (the pursuit probe: the
    # game's flag on 0.96-1.00 with the formations' edges within 16 m, 0.26 beyond)
    held_router = held_router | (alive & u["r"] & chase_touch.any(2))
    # a router with men stuck among a standing enemy's (contact.rout_stuck above) is in melee too (the routmob2 probe's
    # 'neighbours': the slaves' flag on to 45 s after the rout while a third to a tenth of their men stayed there)
    held_router = held_router | (alive & u["r"] & stuck_touch.any(1))
    u["m"] = alive & (engaged | has_router | held_router)
    u["mv"] = mv
    if br_cal.get("on") and "brf" in u:
        # (melee.brace_reform, above) the re-form is under way while the unit moves, turns to its facing order or widens;
        # then a re-form in place counts settle_s down (rf 3), a march is braced at once
        f_off = (torch.remainder(u["oface"] - u["b"] + 180, 360) - 180).abs()
        busy = (mv | ((u["oface"] >= 0) & (f_off > 1.0) & (kind != O.ATTACK))
                | (u["wnew"] >= 0)) & alive & ~u["r"]
        on = u["brf"] > 0
        settle = float(br_cal["settle_s"])
        walking = on & busy
        u["unbr_s"] = torch.where(walking, torch.where(u["brf"] == 2, torch.zeros_like(u["unbr_s"]),
                                                        torch.full_like(u["unbr_s"], settle)),
                                  (u["unbr_s"] - dt).clamp(min=0))
        u["brf"] = torch.where(walking & (u["brf"] == 3), torch.ones_like(u["brf"]), u["brf"])
        done = on & ~walking & (u["unbr_s"] <= 0)
        u["brf"] = torch.where(done | ~alive | u["r"], torch.zeros_like(u["brf"]),
                              torch.where(on & ~walking, torch.full_like(u["brf"], 3), u["brf"]))
    u["f"] = mv & (spd > u["walk"] + 0.3)
    u["fire"] = shown
    hold = standing & (kind == O.HOLD)
    u["ox"] = torch.where(hold, u["x"], torch.where(attack & standing, tx, u["ox"]))
    u["oz"] = torch.where(hold, u["z"], torch.where(attack & standing, tz, u["oz"]))
    if broke_off is not None:
        # the melee exit's window is over in contact: HOLD from the next step (contact.breakoff above)
        u["order_kind"] = torch.where(broke_off, torch.full_like(u["order_kind"], O.HOLD), u["order_kind"])
        u["order_target"] = torch.where(broke_off, torch.full_like(u["order_target"], -1), u["order_target"])
        u["ox"] = torch.where(broke_off, u["x"], u["ox"])
        u["oz"] = torch.where(broke_off, u["z"], u["oz"])
        u["leave_s"] = torch.where(broke_off, torch.zeros_like(u["leave_s"]), u["leave_s"])
        u["exit_s"] = torch.where(broke_off, torch.zeros_like(u["exit_s"]), u["exit_s"])
    if sk_cal.get("on") and sk_cal.get("show_far_point") and "sk_shown" in u:
        # the observed order point of a unit on a skirmish run is the run's far point, as the game shows it (its
        # ordered position >= 1000 m away: tmp/old-build/skirm/f_farpoint.py); the order's own point is kept for the next step
        shown = sk_run & standing
        u["sk_ox"] = torch.where(shown, u["ox"], u["sk_ox"])
        u["sk_oz"] = torch.where(shown, u["oz"], u["sk_oz"])
        u["ox"] = torch.where(shown, sk_x, u["ox"])
        u["oz"] = torch.where(shown, sk_z, u["oz"])
        u["sk_shown"] = shown
    # --- hiding and spotting (stealth.py; sim/config/sim.json stealth): who is hidden for the next step and the observation;
    # firing (its shooting state), melee and an attack order in force reveal, an enemy within its spotting distance x the
    # unit's hiding_scalar sees it (the step's start's gap) ---
    stealth.update(u, pw, params, dt, firing, u["m"], (kind == O.ATTACK) & (tgt >= 0))
    threat_cal = cal["threat"].get("calibration", {})
    # A calibrated flag uses the position and bearing visible in this observation.
    # OFF preserves the legacy pre-move geometry for exact baseline comparison.
    threat_pw = geometry.pairwise(u, spacing, rect=rect, melee_depth=mdepth) if threat_cal.get("on") else pw
    masks = {} if threat_cal.get("on") else {"alive": alive, "standing": standing}
    u.update(threat_flags(u, threat_pw, params, **masks))
    dead = present & ((u["men"] <= 0) | u["gone"])
    for k in ("m", "mv", "f", "fire", "w", "lf", "rf", "bf"):
        u[k] = u[k] & ~dead

    u.update(tired)
    abilities.restore(u, base)
    effects.restore(u, innate)
    effects.refresh_on(u, params)

    # --- is the battle over ---
    standing = present & (u["men"] > 0) & ~u["gone"] & ~u["r"]
    stand1 = (standing & (u["side"] == 1)).any(1)
    stand2 = (standing & (u["side"] == 2)).any(1)
    t_new = st.t + dt
    defender = 3 - st.attacker
    over = ~stand1 | ~stand2 | (t_new >= params.limit_s)
    winner = torch.where(stand1 & ~stand2, 1, torch.where(stand2 & ~stand1, 2, defender))
    finish = live & over
    # Frozen battles keep their last state.
    keep = live[:, None]
    if cg_mode:
        for k in list(u):
            if u[k] is not old[k]:
                u[k] = torch.where(keep, u[k], old[k])
    else:
        cond_keys = _cond_alias_keys()
        for k in list(u):
            if k in cond_keys or u[k] is not old[k]:
                u[k] = torch.where(keep, u[k], old[k])
    st.t = torch.where(live, t_new, st.t)
    st.winner = torch.where(finish, winner, st.winner)
    st.done = st.done | finish
    if not torch.compiler.is_compiling():
        _clear_due_flags(st)
    return st


_COMPILED = {}
_CUDA_GRAPHS = {}
_CUDA_GRAPH_BAD = set()
_CUDA_GRAPH_MAX = 16


_PARAMS_SIG_CACHE = {}
_EFFECTS_SIG_CACHE = {}
_PARAMS_SIG_MAX = 16
_PARAMS_SIG_VERSIONS = 8


_strict_eq = abilities._strict_eq
_build_strict_guard = abilities._build_strict_guard
_matches_strict_guard = abilities._matches_strict_guard


def _compute_params_graph_sig(sim_obj, ab_obj, dt_f, lim_f, half_f):
    raw = json.dumps(sim_obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ab_raw = json.dumps(ab_obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return (dt_f, lim_f, half_f,
            hashlib.blake2b(raw, digest_size=16).digest(),
            hashlib.blake2b(ab_raw, digest_size=16).digest())


def freeze_params_cache(params, device=None):
    """Opt-in O(1) fast-path for immutable Params instances (caller guarantees no further mutations)."""
    params._frozen_graph_sig = None
    params._frozen_effects_sig = None
    params._frozen_abilities = False
    params._frozen_abilities_tables = None
    params._frozen_effects = False
    params._frozen_effects_tables = None
    sig = _params_graph_sig(params)
    ef_sig = _effects_graph_sig(params)
    frozen_tbl = {}
    frozen_ef_tbl = {}
    if device is not None:
        dev = torch.device(device)
        dev_s = str(dev)
        dtype_s = str(torch.get_default_dtype())
        t = abilities.table(params, dev)
        frozen_tbl[dev] = t
        frozen_tbl[dev_s] = t
        te = effects.table(params, dev)
        frozen_ef_tbl[(dev, dtype_s)] = te
        frozen_ef_tbl[(dev_s, dtype_s)] = te
    params._frozen_graph_sig = sig
    params._frozen_effects_sig = ef_sig
    params._frozen_abilities = True
    params._frozen_abilities_tables = frozen_tbl
    params._frozen_effects = True
    params._frozen_effects_tables = frozen_ef_tbl
    return params


def _effects_graph_sig(params):
    """Digest of mutable params.effects for CUDA Graph key invalidation (keeps _params_graph_sig's 5-tuple unchanged)."""
    frozen = getattr(params, "_frozen_effects_sig", None)
    if frozen is not None:
        return frozen
    ef = getattr(params, "effects", None)
    pid = id(params)
    rec = _EFFECTS_SIG_CACHE.get(pid)
    if rec is not None:
        p_ref, versions = rec
        if p_ref() is params:
            for i, (ef_snap, ef_g, sig) in enumerate(versions):
                if _matches_strict_guard(ef, ef_snap, ef_g):
                    if i:
                        versions.insert(0, versions.pop(i))
                    return sig
        else:
            del _EFFECTS_SIG_CACHE[pid]
            rec = None
    try:
        p_ref = weakref.ref(params)
        ef_snap = copy.deepcopy(ef)
        ef_g = _build_strict_guard(ef_snap)
    except Exception:
        ef_raw = json.dumps(ef, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.blake2b(ef_raw, digest_size=16).digest()
    ef_raw = json.dumps(ef_snap, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    sig = hashlib.blake2b(ef_raw, digest_size=16).digest()
    if rec is None:
        if len(_EFFECTS_SIG_CACHE) >= _PARAMS_SIG_MAX:
            for k in list(_EFFECTS_SIG_CACHE):
                if _EFFECTS_SIG_CACHE[k][0]() is None:
                    del _EFFECTS_SIG_CACHE[k]
            if len(_EFFECTS_SIG_CACHE) >= _PARAMS_SIG_MAX:
                _EFFECTS_SIG_CACHE.clear()
        _EFFECTS_SIG_CACHE[pid] = (p_ref, [(ef_snap, ef_g, sig)])
    else:
        versions = rec[1]
        versions.insert(0, (ef_snap, ef_g, sig))
        if len(versions) > _PARAMS_SIG_VERSIONS:
            del versions[_PARAMS_SIG_VERSIONS:]
    return sig


def _params_graph_sig(params):
    """Digest of mutable params/sim/abilities fields for CUDA Graph key invalidation (handles nested dicts safely).
    Fast path pairs C-level == with flat type/sign/container guards (exact _strict_eq semantics); digest uses snapshot."""
    frozen = getattr(params, "_frozen_graph_sig", None)
    if frozen is not None:
        return frozen
    dt_f = float(params.dt)
    lim_f = float(params.limit_s)
    half_f = float(getattr(params, "map_half", 0.0))
    sim = params.sim
    ab = getattr(params, "abilities", None)
    pid = id(params)
    rec = _PARAMS_SIG_CACHE.get(pid)
    if rec is not None:
        p_ref, versions = rec
        if p_ref() is params:
            for i, (sim_snap, ab_snap, sim_g, ab_g, d_v, l_v, h_v, sig) in enumerate(versions):
                if (_strict_eq(d_v, dt_f) and _strict_eq(l_v, lim_f) and _strict_eq(h_v, half_f)
                        and _matches_strict_guard(sim, sim_snap, sim_g)
                        and _matches_strict_guard(ab, ab_snap, ab_g)):
                    if i:
                        versions.insert(0, versions.pop(i))
                    return sig
        else:
            del _PARAMS_SIG_CACHE[pid]
            rec = None
    # Snapshot first, then hash the snapshot itself to avoid mutation races between hash and snapshot.
    try:
        p_ref = weakref.ref(params)
        sim_snap = copy.deepcopy(sim)
        ab_snap = copy.deepcopy(ab)
        sim_g = _build_strict_guard(sim_snap)
        ab_g = _build_strict_guard(ab_snap)
    except Exception:
        return _compute_params_graph_sig(sim, ab, dt_f, lim_f, half_f)
    sig = _compute_params_graph_sig(sim_snap, ab_snap, dt_f, lim_f, half_f)
    if rec is None:
        if len(_PARAMS_SIG_CACHE) >= _PARAMS_SIG_MAX:
            for k in list(_PARAMS_SIG_CACHE):
                if _PARAMS_SIG_CACHE[k][0]() is None:
                    del _PARAMS_SIG_CACHE[k]
            if len(_PARAMS_SIG_CACHE) >= _PARAMS_SIG_MAX:
                _PARAMS_SIG_CACHE.clear()
        _PARAMS_SIG_CACHE[pid] = (p_ref, [(sim_snap, ab_snap, sim_g, ab_g, dt_f, lim_f, half_f, sig)])
    else:
        versions = rec[1]
        versions.insert(0, (sim_snap, ab_snap, sim_g, ab_g, dt_f, lim_f, half_f, sig))
        if len(versions) > _PARAMS_SIG_VERSIONS:
            del versions[_PARAMS_SIG_VERSIONS:]
    return sig


def _frozen_abilities_table(params, device):
    frozen = getattr(params, "_frozen_abilities_tables", None)
    if frozen is None:
        return None
    return abilities.table(params, device)


def _frozen_effects_table(params, device):
    frozen = getattr(params, "_frozen_effects_tables", None)
    if frozen is None:
        return None
    return effects.table(params, device)


def _ext_cache_sig(frozen_ab=None, frozen_ef=None):
    detour_dev = getattr(detour, "_DEV", {})
    frame_tab = getattr(detour, "_FRAME_TAB", {})
    ab_dev = getattr(abilities, "_TABLE_DEV", {})
    ef_dev = getattr(effects, "_TABLE_DEV", {})
    sig = (
        tuple((k, id(v)) for k, v in sorted(detour._STACK.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(detour_dev.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(frame_tab.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(terrain._DEV.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(ground._DEV.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(ab_dev.items(), key=lambda kv: repr(kv[0]))),
        tuple((k, id(v)) for k, v in sorted(ef_dev.items(), key=lambda kv: repr(kv[0]))),
    )
    if frozen_ab is not None:
        sig = sig + (id(frozen_ab),)
    if frozen_ef is not None:
        sig = sig + (("ef", id(frozen_ef)),)
    return sig


def _is_cuda_graph_safe(st, params):
    """True when one compiled step(st, ...) executes zero @_eager/host-sync branches and is CUDA Graph capture-safe."""
    if st.device.type != "cuda" or torch.is_inference_mode_enabled():
        return False
    if core_trace.HOOK is not None or abilities.RECEIVED is not None or effects.RECEIVED is not None:
        return False
    if (params.sim.get("noise") or {}).get("blows"):
        return False
    if getattr(st, "has_magic", True):
        return False
    if getattr(st, "has_artillery", True) and artillery.on(params):
        if (getattr(st, "_art_holes_due", True) is not False
                or getattr(st, "_art_fire_due", True) is not False):
            return False
    if getattr(st, "has_passable", True) and "pa_n" in st.u:
        cfg = detour.cfg_of(params)
        if cfg is not None:
            if getattr(st, "_detour_plan_due", True) is not False:
                return False
            if detour.escape_of(cfg) is not None and getattr(st, "_detour_escape_due", True) is not False:
                return False
    return True


def _cuda_graph_key(st, ord_, params, dt):
    u_sig = tuple((k, tuple(v.shape), v.dtype) for k, v in st.u.items())
    o_sig = tuple((k, tuple(v.shape), v.dtype) for k in O.FIELDS for v in (getattr(ord_, k),))
    map_ver = (len(terrain._MAPS), ground._LAYERS_VERSION, terrain._FRAMES_VERSION)
    flags = tuple(bool(getattr(st, name, True)) for name in _MECH_FLAGS)
    flags += (
        getattr(st, "_detour_plan_due", None),
        getattr(st, "_detour_escape_due", None),
        getattr(st, "_art_holes_due", None),
        getattr(st, "_art_fire_due", None),
    )
    stream_id = int(torch.cuda.current_stream(st.device).cuda_stream) if st.device.type == "cuda" else 0
    frozen_ab = _frozen_abilities_table(params, st.device)
    frozen_ef = _frozen_effects_table(params, st.device)
    return (st.device, stream_id, st.B, st.N, getattr(st, "_meta_version", 0), map_ver,
            flags, float(st.bounds), float(dt), _params_graph_sig(params), _effects_graph_sig(params),
            _ext_cache_sig(frozen_ab, frozen_ef), u_sig, o_sig)


def _copy_state_meta(dst, src):
    for name in _MECH_FLAGS:
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))
    for name in ("_active_slots", "_trees_ver", "_passable_ver", "_meta_version", "_cg_mode",
                 "_detour_plan_due", "_detour_escape_due", "_art_holes_due", "_art_fire_due"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))
    dst.bounds = src.bounds
    dst.cfg = src.cfg


def _build_cg_pack(items):
    """Allocate one contiguous 1D buffer per dtype with non-overlapping view slices for CUDA Graph outputs."""
    by_dt = {}
    for tag, t in items:
        by_dt.setdefault(t.dtype, []).append((tag, t.numel(), tuple(t.shape), t.device))
    bufs = {}
    dst_views = {}
    slices = {}
    for dtype, spec in by_dt.items():
        total = sum(n for _, n, _, _ in spec)
        buf = torch.empty((total,), dtype=dtype, device=spec[0][3])
        bufs[dtype] = buf
        dlist = []
        slist = []
        off = 0
        for tag, n, shape, _ in spec:
            end = off + n
            dlist.append(buf[off:end].view(shape))
            slist.append((tag, off, end, shape))
            off = end
        dst_views[dtype] = dlist
        slices[dtype] = slist
    return bufs, dst_views, slices


def _run_cuda_graph(inner, st, ord_, params, dt, cg_stats=None):
    from sim.state import State
    key = _cuda_graph_key(st, ord_, params, dt)
    if key in _CUDA_GRAPH_BAD:
        if cg_stats is not None:
            cg_stats["fallbacks"] += 1
        return inner(st, ord_, params, dt)
    entry = _CUDA_GRAPHS.get(key)
    meta_names = ("t", "attacker", "done", "winner", "lord_dead_s")
    if entry is None:
        if len(_CUDA_GRAPHS) >= _CUDA_GRAPH_MAX:
            _CUDA_GRAPHS.clear()
        in_u = {k: torch.empty_like(v) for k, v in st.u.items()}
        in_meta = tuple(torch.empty_like(getattr(st, m)) for m in meta_names)
        ord_buf = O.Orders(*(torch.empty_like(getattr(ord_, k)) for k in O.FIELDS))
        st_buf = State(dict(in_u), *in_meta, st.bounds, st.keys, st.cfg)
        _copy_state_meta(st_buf, st)

        def load_inputs():
            for k, v in st.u.items():
                in_u[k].copy_(v)
            for dst, m in zip(in_meta, meta_names):
                dst.copy_(getattr(st, m))
            for k in O.FIELDS:
                getattr(ord_buf, k).copy_(getattr(ord_, k))
            st_buf.u = dict(in_u)
            st_buf.t, st_buf.attacker, st_buf.done, st_buf.winner, st_buf.lord_dead_s = in_meta
            _copy_state_meta(st_buf, st)

        try:
            cur_stream = torch.cuda.current_stream(st.device)
            side = torch.cuda.Stream(device=st.device)
            side.wait_stream(cur_stream)
            with torch.cuda.stream(side):
                for _ in range(3):
                    load_inputs()
                    inner(st_buf, ord_buf, params, dt)
                    out_u = dict(st_buf.u)
                    out_meta = (st_buf.t, st_buf.attacker, st_buf.done, st_buf.winner, st_buf.lord_dead_s)
                dirty_keys = tuple(k for k in out_u if out_u[k] is not in_u.get(k))
                pack_items = [(("u", k), out_u[k]) for k in dirty_keys]
                pack_items.extend((("m", i), out_meta[i]) for i in range(len(meta_names)))
                out_pack_bufs, out_pack_dsts, out_pack_slices = _build_cg_pack(pack_items)
                # Warm up the multi-tensor pack copy once on side stream before capture.
                for dtype, slist in out_pack_slices.items():
                    srcs = [out_u[k_] if kind == "u" else out_meta[k_] for (kind, k_), _, _, _ in slist]
                    torch._foreach_copy_(out_pack_dsts[dtype], srcs)
                load_inputs()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    inner(st_buf, ord_buf, params, dt)
                    cap_out_u = dict(st_buf.u)
                    cap_out_meta = (st_buf.t, st_buf.attacker, st_buf.done, st_buf.winner, st_buf.lord_dead_s)
                    cap_dirty = tuple(k for k in cap_out_u if cap_out_u[k] is not in_u.get(k))
                    if cap_dirty != dirty_keys:
                        raise RuntimeError("CUDA Graph dirty_keys changed between warmup and capture")
                    for dtype, slist in out_pack_slices.items():
                        srcs = []
                        for (kind, k_), _, _, shape in slist:
                            t = cap_out_u[k_] if kind == "u" else cap_out_meta[k_]
                            if t.dtype != dtype or tuple(t.shape) != shape:
                                raise RuntimeError(f"CUDA Graph output spec mismatch for {kind}:{k_}")
                            srcs.append(t)
                        torch._foreach_copy_(out_pack_dsts[dtype], srcs)
                    out_u = cap_out_u
                    out_meta = cap_out_meta
            cur_stream.wait_stream(side)
        except RuntimeError:
            if cg_stats is not None:
                cg_stats["errors"] += 1
                cg_stats["fallbacks"] += 1
            if len(_CUDA_GRAPH_BAD) >= _CUDA_GRAPH_MAX * 4:
                _CUDA_GRAPH_BAD.clear()
            _CUDA_GRAPH_BAD.add(key)
            return inner(st, ord_, params, dt)
        dirty_set = frozenset(dirty_keys)
        clean_keys = tuple(k for k in in_u if k not in dirty_set)
        in_group_map = {}
        for k in dirty_keys:
            t = in_u[k]
            g = in_group_map.setdefault(t.dtype, ([], [], [], []))
            g[0].append(t)
            g[1].append(k)
        for dst, m in zip(in_meta, meta_names):
            g = in_group_map.setdefault(dst.dtype, ([], [], [], []))
            g[0].append(dst)
            g[2].append(m)
        for k in O.FIELDS:
            dst = getattr(ord_buf, k)
            g = in_group_map.setdefault(dst.dtype, ([], [], [], []))
            g[0].append(dst)
            g[3].append(k)
        in_groups = tuple(in_group_map.values())
        # Retain explicit references to external map/clearance/ability/effect tensors captured by the graph.
        frozen_ab = _frozen_abilities_table(params, st.device)
        frozen_ef = _frozen_effects_table(params, st.device)
        ext_refs = (dict(detour._STACK), dict(getattr(detour, "_DEV", {})),
                    dict(getattr(detour, "_FRAME_TAB", {})), dict(terrain._DEV),
                    dict(ground._DEV), dict(getattr(abilities, "_TABLE_DEV", {})), frozen_ab,
                    dict(getattr(effects, "_TABLE_DEV", {})), frozen_ef)
        entry = {
            "graph": graph,
            "in_u": in_u,
            "in_meta": in_meta,
            "ord_buf": ord_buf,
            "out_u": out_u,
            "out_meta": out_meta,
            "dirty_keys": dirty_keys,
            "clean_keys": clean_keys,
            "in_groups": in_groups,
            "out_pack_bufs": out_pack_bufs,
            "out_pack_dsts": out_pack_dsts,
            "out_pack_slices": out_pack_slices,
            "static_ptrs": {},
            "ext_refs": ext_refs,
        }
        key_store = _cuda_graph_key(st, ord_, params, dt)
        _CUDA_GRAPHS[key_store] = entry
        if cg_stats is not None:
            cg_stats["captures"] += 1
    graph = entry["graph"]
    in_u = entry["in_u"]
    clean_keys = entry["clean_keys"]
    in_groups = entry["in_groups"]
    out_pack_bufs = entry["out_pack_bufs"]
    out_pack_slices = entry["out_pack_slices"]
    static_ptrs = entry["static_ptrs"]
    u_d = st.u
    for k in clean_keys:
        v = u_d[k]
        if torch.is_inference(v):
            in_u[k].copy_(v)
            static_ptrs.pop(k, None)
            continue
        ptr = v.data_ptr()
        ver = v._version
        prev = static_ptrs.get(k)
        if prev is None or prev[1] != ptr or prev[2] != ver or prev[0]() is not v:
            in_u[k].copy_(v)
            static_ptrs[k] = (weakref.ref(v), ptr, ver)
    for dsts, u_keys, m_names, o_fields in in_groups:
        srcs = [u_d[k] for k in u_keys]
        if m_names:
            srcs.extend(getattr(st, m) for m in m_names)
        if o_fields:
            srcs.extend(getattr(ord_, k) for k in o_fields)
        torch._foreach_copy_(dsts, srcs)
    graph.replay()
    if cg_stats is not None:
        cg_stats["replays"] += 1
    meta_out = [None] * len(meta_names)
    for dtype, buf in out_pack_bufs.items():
        cloned = buf.clone()
        for (kind, k_), off, end, shape in out_pack_slices[dtype]:
            v = cloned[off:end].view(shape)
            if kind == "u":
                u_d[k_] = v
            else:
                meta_out[k_] = v
    st.t, st.attacker, st.done, st.winner, st.lord_dead_s = meta_out
    return st


def _sync_due_flags(st, params, dt_, ord_=None):
    """Compute detour and artillery due flags using at most one batched sync on odd substeps."""
    live = ~st.done
    need_detour = bool(getattr(st, "has_passable", False))
    need_art = bool(getattr(st, "has_artillery", False) and artillery.on(params))
    if need_detour and not need_art:
        st._detour_plan_due, st._detour_escape_due = detour.due_flags(
            st.u, st.t, params, dt_, live, orders=ord_, has_magic=getattr(st, "has_magic", True))
        return
    items = []
    plan_thunk = None
    if need_detour:
        p_flag, e_flag, plan_thunk = detour._due_precheck(
            st.u, st.t, params, dt_, live, orders=ord_, has_magic=getattr(st, "has_magic", True))
        if isinstance(p_flag, torch.Tensor):
            items.append(("_detour_plan_due", p_flag))
        else:
            st._detour_plan_due = bool(p_flag)
        if isinstance(e_flag, torch.Tensor):
            items.append(("_detour_escape_due", e_flag))
        else:
            st._detour_escape_due = bool(e_flag)
    if need_art:
        h_due, f_due = artillery.due_tensors(st.u, st.t, params, dt_, live)
        items.append(("_art_holes_due", h_due))
        items.append(("_art_fire_due", f_due))
    if len(items) == 1:
        name, t = items[0]
        setattr(st, name, bool(t.item()))
    elif items:
        vals = torch.stack([t for _, t in items]).tolist()
        for (name, _), v in zip(items, vals):
            setattr(st, name, bool(v))
    if plan_thunk is not None and getattr(st, "_detour_plan_due", False):
        st._detour_plan_due = bool(plan_thunk().item())


def _prepare_compiled_caches(st, params, dt_, ord_=None):
    st.cfg = params.sim
    prepare(st, params)
    _sync_due_flags(st, params, dt_, ord_=ord_)
    if getattr(st, "has_abilities", True) or abilities.RECEIVED is not None:
        abilities.table(params, st.device)
    if (getattr(st, "has_active_vortices", True)
            or getattr(st, "has_contact_fx", True)
            or getattr(st, "has_direct", True)
            or effects.RECEIVED is not None):
        effects.table(params, st.device)
    _eye_bool(st.N, st.device)
    _arange_long(st.N, st.device)
    crowd = params.sim["morale"].get("rout_crowd")
    if crowd:
        _const_tensor(crowd["own"], st.u["x"].dtype, st.device)
        _const_tensor(crowd["enemy"], st.u["x"].dtype, st.device)
    if "_los_grid" in st.u or ("terr" in st.u and terrain._MAPS):
        tc = params.sim.get("terrain") or {}
        with torch.inference_mode(False):
            terrain._pair_offsets(int(tc.get("pairs", 5)), st.u["x"].dtype, st.device)
    if "terr" in st.u and terrain._MAPS:
        terrain._device(st.device)
        if ground.on(st.u):
            ground._device(st.device)
            t_cfg = params.sim.get("terrain") or {}
            trees_cfg = t_cfg.get("trees") or {}
            ground_cfg = t_cfg.get("ground") or {}
            g_dev = st.u["x"].device
            g_dt = st.u["x"].dtype
            with torch.inference_mode(False):
                if "samples" in trees_cfg:
                    ground._ray_k(g_dev, g_dt, int(trees_cfg["samples"]))
                if "points" in ground_cfg:
                    nf, nd = (int(v) for v in ground_cfg["points"])
                    pkey = (g_dev, g_dt, nf, nd)
                    if pkey not in ground._PTS_CACHE:
                        a = (torch.arange(nf, device=g_dev, dtype=g_dt) + 0.5) / nf - 0.5
                        c = (torch.arange(nd, device=g_dev, dtype=g_dt) + 0.5) / nd - 0.5
                        A = (a[:, None] * torch.ones_like(c)[None, :]).reshape(-1)
                        D = (torch.ones_like(a)[:, None] * c[None, :]).reshape(-1)
                        ground._PTS_CACHE[pkey] = (A, D)
            if ground.has_passable():
                detour.passable_table(st.device)
        cfg = detour.cfg_of(params)
        if cfg and "pa_n" in st.u and getattr(st, "has_passable", True):
            detour._stack(cfg, st.device)
            if detour.escape_of(cfg) is not None:
                detour._frame_table(st.device, st.u["x"].dtype, float(st.bounds))


def stepper(device, compile=None, cuda_graph=False):
    """The step function to use: compiled by torch.compile on CUDA (about 10x faster on the GPU;
    the container has no C++ compiler for the CPU; with the eager numbers, sim/compiled.py), plain elsewhere or
    when compile is False.
    cuda_graph=True (opt-in, CUDA + compile=True only): captures static-shape graph-safe steps with
    torch.cuda.CUDAGraph and seamlessly falls back to the compiled step whenever unsafe flags are active."""
    dev = torch.device(device)
    use = compile if compile is not None else dev.type == "cuda"
    if not use:
        return step
    use_cg = bool(cuda_graph and dev.type == "cuda")
    cache_key = "step_cg" if use_cg else "step"
    if cache_key not in _COMPILED:
        from sim.compiled import compiled
        if "inner" not in _COMPILED:
            _COMPILED["inner"] = compiled(step)
        inner = _COMPILED["inner"]

        cg_stats = {"replays": 0, "captures": 0, "fallbacks": 0, "errors": 0} if use_cg else None

        def advance(st, orders, params=None, dt=None):
            params = params or load()
            dt_ = dt or params.dt
            try:
                _prepare_compiled_caches(st, params, dt_, ord_=orders)
                if use_cg and _is_cuda_graph_safe(st, params):
                    st._cg_mode = True
                    return _run_cuda_graph(inner, st, orders, params, dt_, cg_stats=cg_stats)
                if cg_stats is not None:
                    cg_stats["fallbacks"] += 1
                return inner(st, orders, params, dt_)
            finally:
                vars(st).pop("_cg_mode", None)
                _clear_due_flags(st)
        if cg_stats is not None:
            advance.cg_stats = cg_stats
        _COMPILED[cache_key] = advance
    return _COMPILED[cache_key]


def run(st, policy, params=None, until_s=None, every_s=None, record=None, compile=None):
    """Run the batch until every battle is over (or until_s): policy(st) -> Orders, asked every
    every_s seconds (default: every step); record(st), if given, after every step."""
    params = params or load()
    dt = params.dt
    limit = until_s or params.limit_s
    every = max(1, int(round((every_s or dt) / dt)))
    advance = stepper(st.device, compile)
    st.cfg = params.sim             # (the policy's first call comes before the first step)
    n = 0
    orders = None
    while not bool((st.done | (st.t >= limit)).all()):
        if orders is None or n % every == 0:
            orders = policy(st)
        advance(st, orders, params, dt)
        if record is not None:
            record(st)
        n += 1
    return st
