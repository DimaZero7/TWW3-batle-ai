"""Scene generator for TP-1 («Провожать опасного бегущего» / Chase-Off Dangerous Routing Enemies).

Generates strictly paired 50% Cause (`TP1`) / 50% Quiet Twin (`TP1N`) scenes covering ALL doctrine axes:
  1. `shattered`    : identical router with `s = 1` (shattered) -> KEEP
  2. `trash`        : cheap / expendable router (Skavenslaves / cheap Clanrats < 700 gold) -> KEEP
  3. `crisis_near`  : standing enemy threat < 55 m of escort (vs >= 70 m / none in cause) -> KEEP
  4. `crisis_ratio` : local standing strength ratio < 1.0 within 150 m (outnumbered) -> KEEP
  5. `crisis_shoot` : unscreened standing enemy <= 45 m of own shooter -> KEEP
  6. `weak_sv`      : `sv_ratio < 0.333` (`rally_weak` trap: beaten cheap unit cannot block rally) -> KEEP
  7. `too_fast`     : fast router (`d0 + 45*max(0, 0.985*v_k - v_g) > 95 m`, uncatchable) -> KEEP
  8. `low_men`      : non-lord router with `men < 0.10` (shatters on its own) -> KEEP
  9. `near_edge`    : router within `< 60 m` of map edge (exits on its own) -> KEEP
 10. `elite_choice` : healthy elite in EARLIER slot + cheaper eligible escort in LATER slot ->
                      cheaper unit chases, healthy elite MUST KEEP! (Twin: only cheap unit is too weak OR router shattered)

Also includes `free_g0 == 1` single-escort scenes (verifying `quota = max(1, min(2, free_g0 // 2)) = 1`)
and routing enemy Lord scenes (`lord_theirs=True`).

Held-out `H_tp1` generalization axes:
  - `dist_band` : unseen distance band `70–85 m` (train uses `22–65 m`)
  - `army_size` : unseen larger army composition (7–8 units/side)
  - `map`       : unseen real terrain map (`kho_wastes_01`)

Strictly disjoint seed ranges `[850_000_000, 890_000_000)`:
  - `train` : `[850_000_000, 855_000_000)`
  - `V_tp1` : `[855_000_000, 860_000_000)`
  - `S_tp1` : `[860_000_000, 870_000_000)`
  - `H_tp1` : `[870_000_000, 880_000_000)`
  - `G_tp1` : `[880_000_000, 890_000_000)`

Torch-free: runs cleanly on host CPU as well as in the training container.
"""
from __future__ import annotations

import contextlib
import random

from net.stage0 import cfg as scfg
from net.stage0 import specs as SP

PER_SIDE = 9
_HELD_MAP = "kho_wastes_01"

SEED_RANGES = {
    "train": (850_000_000, 855_000_000),
    "V_tp1": (855_000_000, 860_000_000),
    "S_tp1": (860_000_000, 870_000_000),
    "H_tp1": (870_000_000, 880_000_000),
    "G_tp1": (880_000_000, 890_000_000),
}

TWIN_AXES = (
    "shattered",
    "trash",
    "crisis_near",
    "crisis_ratio",
    "crisis_shoot",
    "weak_sv",
    "too_fast",
    "low_men",
    "near_edge",
    "elite_choice",
)
HELD_AXES = ("dist_band", "army_size", "map")

# Verified unit pools from sim/config/units.json:
# Escorts (melee infantry, non-expendable, reliable SV)
ESCORT_CHEAP = {
    "emp": ["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
    "skv": ["wh2_main_skv_inf_clanrats_0"],
}
ESCORT_ELITE = {
    "emp": ["wh_main_emp_inf_greatswords"],
    "skv": ["wh2_main_skv_inf_stormvermin_0", "wh2_main_skv_inf_plague_monk_censer_bearer"],
}
ESCORT_WEAK_TRAP = {
    "emp": ["wh_main_emp_inf_spearmen_0"],       # worn to 0.20 -> sv=65 vs sv_k>=450 (ratio ~0.14 < 0.333)
    "skv": ["wh2_main_skv_inf_skavenslaves_0"],  # worn to 0.40 -> sv=50 vs sv_k>=450 (ratio ~0.11 < 0.333)
}
# Valuable slow/catchable routers (cost >= 700 non-exp OR missile men >= 0.40)
ROUTER_ELITE = {
    "emp": ["wh_main_emp_inf_greatswords"],                                # cost=850, cp=850, run=2.8
    "skv": ["wh2_main_skv_inf_stormvermin_0"],                             # cost=950, cp=1050, run=3.8
}
ROUTER_MISSILE = {
    "emp": ["wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_handgunners"], # run=3.3, missile
    "skv": ["wh2_dlc12_skv_inf_ratling_gun_0"],                            # cost=800, run=3.8, missile
}
ROUTER_TRASH = {
    "emp": ["wh_main_emp_inf_spearmen_0"],       # cost=300 < 700, non-missile
    "skv": ["wh2_main_skv_inf_skavenslaves_0", "wh2_main_skv_inf_clanrats_0"],  # expendable or cost=300
}
ROUTER_FAST = {
    "emp": ["wh_main_emp_cav_empire_knights", "wh_main_emp_cav_reiksguard"],    # run=7.8
    "skv": ["wh2_dlc16_skv_mon_brood_horror_0", "wh2_main_skv_mon_rat_ogres"],  # run=9.5 / 6.0
}
OWN_SHOOTER = {
    "emp": ["wh_main_emp_inf_crossbowmen"],
    "skv": ["wh2_main_skv_inf_night_runners_1"],
}


def assert_seed_range(split: str, seed0: int, count: int):
    lo, hi = SEED_RANGES[split]
    s0, s1 = int(seed0), int(seed0) + max(int(count), 1)
    if not (lo <= s0 and s1 <= hi):
        raise ValueError(f"seed range [{s0}, {s1}) for split {split!r} violates disjoint bounds [{lo}, {hi})")


@contextlib.contextmanager
def ctx_tp1(enemy_lord: bool = True, chase_on: bool = True):
    """Combined 3-group Stage 4 context + `orders.chase.on` toggle."""
    from net.tactic import chase as CH
    from net.tactic import scenes_stage4 as S4S
    with S4S.ctx_s4(enemy_lord=enemy_lord), CH.chase_ctx(on=chase_on):
        yield


def _pick_factions(rnd: random.Random, axis: str):
    # Ensure speed catchability cleanly across both factions (Skaven run=4.2 catches everything;
    # Empire run=3.0 catches Greatswords 2.8, Crossbowmen/Handgunners 3.3, General 3.4 easily!)
    if axis == "too_fast":
        return rnd.choice((("emp", "emp"), ("emp", "skv"), ("skv", "emp"), ("skv", "skv")))
    return rnd.choice((("emp", "emp"), ("skv", "emp"), ("skv", "skv")))


def _make_pair(seed: int, axis: str, held: str | None = None):
    """Build ONE paired `(cause_spec, twin_spec)` for `axis` with exact single-axis flip."""
    rnd = random.Random(int(seed) * 10009 + 73)
    c = scfg()
    f1, f2 = _pick_factions(rnd, axis)
    mp = _HELD_MAP if held == "map" else ("ksl_plains_01" if rnd.random() < 0.20 else "flat")
    # For near_edge, use flat map so exact edge distance (bounds=1020) is cleanly controlled on both cause and twin
    if axis == "near_edge" and held != "map":
        mp = "flat"

    east = rnd.random() < 0.5
    mz, ez = SP.zone(1 if east else 0), SP.zone(0 if east else 1)
    b1, b2 = float(mz["b"]), (float(mz["b"]) + 180.0) % 360.0

    # Distance between escort and router (centre-to-centre):
    # Held-out `dist_band` uses strictly unseen 70-85 m band (catchable by speed-matched escort!)
    if held == "dist_band":
        d_chase = rnd.uniform(72.0, 84.0)
    else:
        d_chase = rnd.uniform(26.0, 62.0)

    # Base coordinates in mz local frame (stay well inside map bounds >= 250 m from edge!)
    s0 = rnd.uniform(-60.0, 60.0)
    f0 = rnd.uniform(-20.0, 20.0)
    rout_s_init = round(rnd.uniform(2.5, 7.5), 1)

    # Choose router archetype: Lord (~20% on compatible axes), Missile (~30%), Elite melee (~50%)
    use_lord_router = (
        axis in ("shattered", "crisis_near", "crisis_ratio", "crisis_shoot", "weak_sv", "near_edge", "elite_choice")
        and (f1 == "skv" or d_chase <= 60.0)
        and rnd.random() < 0.25
    )
    use_missile_router = (not use_lord_router) and (rnd.random() < 0.40)

    esc_cheap = rnd.choice(ESCORT_CHEAP[f1])
    esc_elite = rnd.choice(ESCORT_ELITE[f1])
    router_key = rnd.choice(ROUTER_MISSILE[f2] if use_missile_router else ROUTER_ELITE[f2])
    # Ensure Empire Swordsmen (run=3.0) can catch the router at d_chase (especially in held dist_band 72-84m!)
    if f1 == "emp" and f2 == "skv" and not use_lord_router:
        router_key = "wh2_dlc12_skv_inf_ratling_gun_0" if d_chase <= 58.0 else "wh_main_emp_inf_greatswords"
        if router_key == "wh_main_emp_inf_greatswords":
            f2 = "emp"
    if f1 == "emp" and use_lord_router and f2 == "skv":
        f2 = "emp"

    # Build base unit rosters & worn shares
    # Guarantee:
    #   - On cause: sv_g >= 0.45 * sv_k (safe margin >= 0.55!), d_chase + 45*max(0, 0.985*v_k - v_g) <= 95,
    #     edge_k >= 80 m, local standing SV ratio >= 1.0, no standing enemy <= 60 m of escort!
    single_g0 = (axis not in ("elite_choice", "crisis_shoot") and held != "army_size" and rnd.random() < 0.35)
    mine_keys: list[str] = []
    mine_places: list[tuple[float, float, float]] = []
    mine_worn: list[float | None] = []
    theirs_keys: list[str] = []
    theirs_places: list[tuple[float, float, float]] = []
    theirs_worn: list[float | None] = []
    theirs_rout: list[float | bool] = []
    theirs_shatter: list[float | bool] = []

    if axis == "elite_choice":
        # Slot 0: healthy expensive elite (EARLIER slot!)
        # Slot 1: cheaper battered eligible escort (LATER slot!) -> teacher MUST pick slot 1, slot 0 MUST KEEP!
        mine_keys = [esc_elite, esc_cheap]
        mine_places = [
            (*SP.world(mz, s0 - 10.0, f0), b1),
            (*SP.world(mz, s0 + 10.0, f0), b1),
        ]
        mine_worn = [0.95, 0.80]
    elif single_g0:
        # Tests Astra's `free_g0 == 1` quota fix (`quota = 1`, NOT `0`!)
        mine_keys = [esc_cheap]
        mine_places = [(*SP.world(mz, s0, f0), b1)]
        mine_worn = [0.85]
    elif held == "army_size":
        # Larger 7-unit army composition on held-out split
        mine_keys = [esc_elite, esc_cheap, esc_cheap, esc_cheap, rnd.choice(ESCORT_ELITE[f1]), rnd.choice(OWN_SHOOTER[f1])]
        mine_places = [
            (*SP.world(mz, s0 - 60.0, f0), b1),
            (*SP.world(mz, s0 - 30.0, f0), b1),
            (*SP.world(mz, s0, f0), b1),
            (*SP.world(mz, s0 + 30.0, f0), b1),
            (*SP.world(mz, s0 + 60.0, f0), b1),
            (*SP.world(mz, s0, f0 - 55.0), b1),
        ]
        mine_worn = [0.90, 0.82, 0.78, 0.84, 0.85, 0.90]
    else:
        mine_keys = [esc_cheap, esc_cheap]
        mine_places = [
            (*SP.world(mz, s0 - 22.0, f0), b1),
            (*SP.world(mz, s0 + 22.0, f0), b1),
        ]
        mine_worn = [0.82, 0.86]

    if axis == "crisis_shoot":
        # Add own shooter behind the line (unscreened in twin, safely screened/far in cause)
        mine_keys.append(rnd.choice(OWN_SHOOTER[f1]))
        mine_places.append((*SP.world(mz, s0 + 45.0, f0 - 45.0), b1))
        mine_worn.append(0.95)

    # Primary routing target position: directly ahead of escort at `d_chase`
    esc_idx = 1 if axis == "elite_choice" else (2 if held == "army_size" else 0)
    ex_esc, ez_esc, _ = mine_places[esc_idx]
    # Place router along mz forward direction (`b1`) at distance `d_chase`
    import math
    rad1 = math.radians(b1)
    rx = ex_esc + d_chase * math.sin(rad1)
    rz = ez_esc + d_chase * math.cos(rad1)

    lord1_place = (*SP.world(mz, s0, f0 - 85.0), b1)
    lord2_place = (rx, rz, b2) if use_lord_router else (*SP.world(mz, s0, f0 + 240.0), b2)

    # Guarantee sv_ratio >= 0.50 on cause for both Empire (cp>=325) & Skaven (cp=300) escorts vs Stormvermin (cp=1050)
    router_hp = 0.45 if (use_lord_router or not use_missile_router) else 0.55
    if not use_lord_router:
        theirs_keys.append(router_key)
        theirs_places.append((rx, rz, b2))
        theirs_worn.append(router_hp)
        theirs_rout.append(rout_s_init)
        theirs_shatter.append(False)

    # Optional standing enemy backdrop (kept safely away > 75 m in cause, preserving local_ratio >= 1.0)
    if axis == "crisis_near":
        # Cause: standing enemy 82 m (> 60 m) from ALL escorts; Twin: moves to ~37 m (< 55 m) of ALL escorts!
        theirs_keys.append(rnd.choice(ESCORT_CHEAP[f2]))
        theirs_places.append((*SP.world(mz, s0, f0 - 82.0), b2))
        theirs_worn.append(0.55)
        theirs_rout.append(False)
        theirs_shatter.append(False)
    elif axis == "crisis_ratio":
        # Cause: one worn cheap standing enemy at 110 m (our SV > their SV -> ratio > 1.0)
        # Twin: 3 full-HP elite standing enemies at 105 m (their SV >> our SV -> ratio < 1.0 -> VETO!)
        theirs_keys.append(rnd.choice(ESCORT_CHEAP[f2]))
        theirs_places.append((*SP.world(mz, s0 - 90.0, f0 + 65.0), b2))
        theirs_worn.append(0.45)
        theirs_rout.append(False)
        theirs_shatter.append(False)
    elif axis == "crisis_shoot":
        # Cause: standing enemy 90 m from own shooter (safe, > 45 m); Twin: standing enemy 30 m from shooter (<= 45 m -> VETO!)
        sh_x, sh_z, _ = mine_places[-1]
        theirs_keys.append(rnd.choice(ESCORT_CHEAP[f2]))
        theirs_places.append((sh_x + 90.0 * math.cos(rad1), sh_z - 90.0 * math.sin(rad1), b2))
        theirs_worn.append(0.50)
        theirs_rout.append(False)
        theirs_shatter.append(False)
    elif held == "army_size":
        # Add 3 standing enemies far enough (> 85 m) so local ratio stays >= 1.0 and army is 7v5
        for off_s in (-75.0, 0.0, 75.0):
            theirs_keys.append(rnd.choice(ESCORT_CHEAP[f2]))
            theirs_places.append((*SP.world(mz, s0 + off_s, f0 + 115.0), b2))
            theirs_worn.append(0.50)
            theirs_rout.append(False)
            theirs_shatter.append(False)

    # Ensure every battle has at least 1 non-lord enemy in `theirs` (scene_battles expects non-empty lists)
    if not theirs_keys:
        theirs_keys.append(rnd.choice(ESCORT_CHEAP[f2]))
        theirs_places.append((*SP.world(mz, s0 + 180.0, f0 + 210.0), b2))
        theirs_worn.append(0.45)
        theirs_rout.append(False)
        theirs_shatter.append(False)

    def _build_spec(recipe: str, is_twin: bool, m_keys, m_pl, m_w, t_keys, t_pl, t_w, t_rt, t_sh,
                    l1_pl, l2_pl, l2_hp, l2_rt, l2_sh):
        spec = {
            "map": mp,
            "fac": {1: f1, 2: f2},
            "factions": {1: c["factions"][f1], 2: c["factions"][f2]},
            "mine": list(m_keys),
            "theirs": list(t_keys),
            "places_mine": list(m_pl),
            "places_theirs": list(t_pl),
            "lords": {1: l1_pl, 2: l2_pl},
            "mine_zone": mz,
            "enemy_zone": ez,
            "plan_theirs": [{"kind": "halt", "k": 0, "gap": 300.0, "run": False} for _ in t_keys],
            "enemy": "scene",
            "family": "TP1",
            "limit": 45,
            "end_s": 40,
            "recipe": recipe,
            "seed": int(seed),
            "held": held,
            "worn": {"mine": list(m_w), "theirs": list(t_w)},
            "steady_boost": {"mine": [True] * len(m_keys), "theirs": [not bool(r) for r in t_rt]},
            "rout": {"theirs": list(t_rt), "lord_theirs": l2_rt},
            "shatter": {"theirs": list(t_sh), "lord_theirs": l2_sh},
            "lord_hp": {"theirs": l2_hp} if l2_hp is not None else None,
            "tp1": {
                "axis": axis,
                "cause": not is_twin,
                "use_lord_router": use_lord_router,
                "router_slot": PER_SIDE if use_lord_router else (PER_SIDE + 1),
                "single_g0": single_g0,
                "expected_escort_idx": None if is_twin else esc_idx,
                "expected_chaser_slot": None if is_twin else (1 + esc_idx),
                "elite_idx": 0 if axis == "elite_choice" else None,
                "elite_slot": 1 if axis == "elite_choice" else None,
                "held": held,
            },
        }
        if is_twin:
            spec["twin_of"] = ("TP1", int(seed))
        return spec

    cause_spec = _build_spec(
        "TP1", False, mine_keys, mine_places, mine_worn,
        theirs_keys, theirs_places, theirs_worn, theirs_rout, theirs_shatter,
        lord1_place, lord2_place, router_hp if use_lord_router else None,
        rout_s_init if use_lord_router else False, False,
    )

    # Construct exact single-axis Quiet Twin (`TP1N`)
    tm_keys = list(mine_keys)
    tm_pl = list(mine_places)
    tm_w = list(mine_worn)
    tt_keys = list(theirs_keys)
    tt_pl = list(theirs_places)
    tt_w = list(theirs_worn)
    tt_rt = list(theirs_rout)
    tt_sh = list(theirs_shatter)
    tl1_pl = lord1_place
    tl2_pl = lord2_place
    tl2_hp = router_hp if use_lord_router else None
    tl2_rt = rout_s_init if use_lord_router else False
    tl2_sh = False

    if axis == "shattered":
        # Flip ONLY `s: 0 -> 1` on the exact same router!
        if use_lord_router:
            tl2_sh = rout_s_init
        else:
            tt_sh[0] = rout_s_init
    elif axis == "trash":
        # Replace valuable router with cheap/expendable trash (`cost < 700` or `p55 = 1`)
        tt_keys[0] = rnd.choice(ROUTER_TRASH[f2])
        tl2_rt = False
        tt_rt[0] = rout_s_init
    elif axis == "crisis_near":
        # Move standing enemy within <= 40 m (< 55 m) of ALL escorts!
        tt_pl[-1] = (*SP.world(mz, s0, f0 - 30.0), b2)
    elif axis == "crisis_ratio":
        # Add 3 full-HP elite standing enemies within 105 m -> local standing strength ratio < 1.0!
        el2 = rnd.choice(ESCORT_ELITE[f2])
        tt_keys[-1] = el2
        tt_w[-1] = 1.0
        for off_s in (-65.0, 65.0):
            tt_keys.append(el2)
            tt_pl.append((*SP.world(mz, s0 + off_s, f0 + 95.0), b2))
            tt_w.append(1.0)
            tt_rt.append(False)
            tt_sh.append(False)
    elif axis == "crisis_shoot":
        # Move standing enemy to 28 m from own shooter (unscreened, <= 45 m!)
        sh_x, sh_z, _ = tm_pl[-1]
        tt_pl[-1] = (sh_x + 28.0 * math.cos(rad1), sh_z - 28.0 * math.sin(rad1), b2)
    elif axis == "weak_sv":
        # `rally_weak` trap: weaken own escorts to `sv_ratio < 0.30` (< 0.333!)
        wk = rnd.choice(ESCORT_WEAK_TRAP[f1])
        tm_keys = [wk for _ in tm_keys]
        tm_w = [0.22 for _ in tm_w]
    elif axis == "too_fast":
        # Replace router with fast cavalry/monster (`run >= 6.0` at `d >= 45 m`) -> uncatchable!
        tt_keys[0] = rnd.choice(ROUTER_FAST[f2])
        d_fast = max(d_chase, 50.0)
        tt_pl[0] = (ex_esc + d_fast * math.sin(rad1), ez_esc + d_fast * math.cos(rad1), b2)
        tl2_rt = False
        tt_rt[0] = rout_s_init
    elif axis == "low_men":
        # Non-lord router with `men = 0.08 < 0.15` (shatters on its own!)
        tt_w[0] = 0.08
        tl2_rt = False
        tt_rt[0] = rout_s_init
    elif axis == "near_edge":
        # Shift entire engagement toward the boundary `b1` faces so router has exact `edge_k` in [35, 52] m (< 80 m)
        # while all friendly units stay safely inside the playable area!
        half = 512.0 if mp != "flat" else 1020.0
        margin = rnd.uniform(35.0, 52.0)
        ref_x, ref_z = (tl2_pl[0], tl2_pl[1]) if use_lord_router else (tt_pl[0][0], tt_pl[0][1])
        sx_dir, sz_dir = math.sin(rad1), math.cos(rad1)
        if abs(sx_dir) >= abs(sz_dir):
            target_x = (half - margin) if sx_dir >= 0 else (-half + margin)
            dx_shift, dz_shift = target_x - ref_x, 0.0
        else:
            target_z = (half - margin) if sz_dir >= 0 else (-half + margin)
            dx_shift, dz_shift = 0.0, target_z - ref_z
        tm_pl = [(px + dx_shift, pz + dz_shift, pb) for (px, pz, pb) in tm_pl]
        tt_pl = [(px + dx_shift, pz + dz_shift, pb) for (px, pz, pb) in tt_pl]
        tl1_pl = (tl1_pl[0] + dx_shift, tl1_pl[1] + dz_shift, tl1_pl[2])
        tl2_pl = (tl2_pl[0] + dx_shift, tl2_pl[1] + dz_shift, tl2_pl[2])
    elif axis == "elite_choice":
        # Twin: target is shattered (`s=1`) so NEITHER healthy elite NOR cheaper unit should chase!
        if use_lord_router:
            tl2_sh = rout_s_init
        else:
            tt_sh[0] = rout_s_init

    twin_spec = _build_spec(
        "TP1N", True, tm_keys, tm_pl, tm_w,
        tt_keys, tt_pl, tt_w, tt_rt, tt_sh,
        tl1_pl, tl2_pl, tl2_hp, tl2_rt, tl2_sh,
    )
    return cause_spec, twin_spec


def set_specs(n: int, seed0: int, split: str = "train", held: str | None = None,
              axes: tuple[str, ...] = TWIN_AXES) -> list[dict]:
    """Generate `n` balanced TP-1 specs (50% Cause `TP1` / 50% Quiet Twin `TP1N`) in disjoint `SEED_RANGES[split]`."""
    n = int(n)
    assert n >= 2 and n % 2 == 0, f"n must be an even integer >= 2, got {n}"
    n_pairs = n // 2
    assert_seed_range(split, seed0, n_pairs)
    out = []
    for i in range(n_pairs):
        ax = axes[i % len(axes)]
        h_ax = held
        if split == "H_tp1" and held is None:
            h_ax = HELD_AXES[i % len(HELD_AXES)]
        c_sp, t_sp = _make_pair(int(seed0) + i, ax, held=h_ax)
        out.append(c_sp)
        out.append(t_sp)
    return out
