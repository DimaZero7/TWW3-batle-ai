"""Pilot 1 (Point 4): Contextual G2 Target Switching via Teacher-Free CRN-RLOO.

Validates teacher-free experience-driven RL on 1x RTX without forgetting legacy skills:
  - Freezes `weights/tactic/s4_cb2/final.pt` 100% (`requires_grad=False`, literal 0.0 drift on G0/G1/TP-1/I3).
  - Trains ONLY the zero-init 18-dim contextual residual `ptr.ctx_mlp` (`18 -> 48 -> 24 -> 1`) on G2.
  - Uses counterfactual twin roots (6v6..8v8, ZERO teacher labels) where Twin A and Twin B share the EXACT
    same shooter, enemy target types, enemy distances, and active shooting order on `E_prio`, differing ONLY
    in whether our friendly flank facing `E_flank` is healthy/supported (A) or collapsing/outnumbered (B).
  - Critic-free CRN-RLOO (K=4, shared `BATTLE_ID`, raw LOO advantage with noise dead-zone, NO std division)
    + 25% cached old-drill `KL(pi_0 || pi_theta)` & quiet-twin shield.
  - Evaluates strict 3-way control on 64 held-out twin pairs (unseen unit keys, unseen map, unseen enemy script):
      Base-1 (s4_cb2 as-shipped, contextual_open=False)
      Base-2 (s4_cb2 + contextual_open=True + 0-init ctx_mlp)
      RL     (s4_cb2 + contextual_open=True + CRN-RLOO trained ctx_mlp)
  - Saves ONLY to NEW `weights/tactic/s4_rl_p1/final.pt` (refuses to overwrite any accepted checkpoint).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass

from net.common import branch_rollout as BR
from net.matchup import duel as DU
from net.tactic import chase as CH
from net.tactic import ckpt as TK
from net.tactic import heads as HD
from net.tactic import orders as OR
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.tactic import side as TS
from net.unit import ckpt as UT
from net.unit import scripts as SC
from sim import battle as sim_battle
from sim import orders as O
from sim import scenario
from sim import state as S
from sim import terrain

PROTECTED_DIRS = ("s4_c1_v2", "s4_tp1", "s4_cb1", "s4_cb2")

# Strictly disjoint Train vs Held-Out unit pools (all Stage-4 mastered infantry + ranged + foot lord)
TRAIN_SHOOTERS = (
    ("wh_main_emp_empire", "wh_main_emp_inf_crossbowmen", 160.0, False),
    ("wh_main_emp_empire", "wh2_dlc13_emp_inf_archers_0", 130.0, False),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_gutter_runner_slingers_0", 140.0, False),
    ("wh_main_emp_empire", "wh_main_emp_inf_handgunners", 145.0, True),
)
HELD_SHOOTERS = (
    ("wh_main_emp_empire", "wh2_dlc13_emp_inf_huntsmen_0", 160.0, False),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_night_runners_1", 140.0, False),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_gutter_runner_slingers_1", 140.0, False),
    ("wh_main_emp_empire", "wh3_dlc25_emp_inf_nuln_ironsides", 145.0, True),
)

TRAIN_E_PRIO = (
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_gutter_runner_slingers_0"),
    ("wh_main_emp_empire", "wh_main_emp_inf_handgunners"),
    ("wh_main_emp_empire", "wh_main_emp_inf_crossbowmen"),
    ("wh_main_emp_empire", "wh2_dlc13_emp_inf_archers_0"),
)
HELD_E_PRIO = (
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_night_runners_1"),
    ("wh_main_emp_empire", "wh3_dlc25_emp_inf_nuln_ironsides"),
    ("wh_main_emp_empire", "wh_dlc04_emp_inf_free_company_militia_0"),
    ("wh_main_emp_empire", "wh2_dlc13_emp_inf_huntsmen_0"),
)

TRAIN_E_FLANK = (
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_plague_monks"),
    ("wh2_main_skv_skaven", "wh2_dlc14_skv_inf_warp_grinder_0"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_clanrats_0"),
    ("wh_main_emp_empire", "wh_main_emp_inf_greatswords"),
    ("wh_main_emp_empire", "wh_main_emp_inf_spearmen_0"),
)
HELD_E_FLANK = (
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_plague_monk_censer_bearer"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_death_runners_0"),
    ("wh2_main_skv_skaven", "wh2_dlc14_skv_inf_eshin_triads_0"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_stormvermin_0"),
    ("wh_main_emp_empire", "wh_main_emp_inf_halberdiers"),
)

OWN_INF_BY_FAC = {
    "wh_main_emp_empire": (
        "wh_main_emp_inf_swordsmen",
        "wh_main_emp_inf_spearmen_1",
        "wh_main_emp_inf_halberdiers",
    ),
    "wh2_main_skv_skaven": (
        "wh2_main_skv_inf_clanrats_1",
        "wh2_main_skv_inf_stormvermin_1",
        "wh2_main_skv_inf_clanrat_spearmen_1",
    ),
}
LORD_BY_FAC = {
    "wh_main_emp_empire": "wh_main_emp_cha_general_0",
    "wh2_main_skv_skaven": "wh2_main_skv_cha_warlord_0",
}

TRAIN_MAPS = ("flat", "ksl_plains_01")
HELD_MAPS = ("brt_hills_01",)
TRAIN_ENEMY_SCRIPTS = ("nearest",)
HELD_ENEMY_SCRIPTS = ("human",)

# Strict train/held-out disjointness guards (unit keys, maps, enemy scripts!)
HELD_ALL_KEYS = (
    set(x[1] for x in HELD_SHOOTERS)
    | set(x[1] for x in HELD_E_PRIO)
    | set(x[1] for x in HELD_E_FLANK)
)
assert set(x[1] for x in TRAIN_SHOOTERS).isdisjoint(x[1] for x in HELD_SHOOTERS)
assert set(x[1] for x in TRAIN_E_PRIO).isdisjoint(x[1] for x in HELD_E_PRIO)
assert set(x[1] for x in TRAIN_E_FLANK).isdisjoint(x[1] for x in HELD_E_FLANK)
assert set(TRAIN_MAPS).isdisjoint(HELD_MAPS)
assert set(TRAIN_ENEMY_SCRIPTS).isdisjoint(HELD_ENEMY_SCRIPTS)


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for binomial k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    # Binary search on Beta CDF via incomplete beta / exact binomial tail sum
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # P(X <= k | n, p=mid)
        s = 0.0
        for i in range(k + 1):
            s += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if s > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10_000, seed: int = 4242) -> Dict[str, float]:
    """Paired bootstrap over independent units (twin pairs). Returns mean, lo95, hi95."""
    arr = [float(x) for x in diffs]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "lo95": 0.0, "hi95": 0.0, "n": 0}
    rng = random.Random(seed)
    mean_v = sum(arr) / n
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += arr[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(mean_v, 6), "lo95": round(lo, 6), "hi95": round(hi, 6), "n": n}


def sample_twin_pair_specs(
    n_pairs: int,
    seed: int,
    *,
    held_out: bool = False,
) -> List[Dict[str, Any]]:
    """Sample `n_pairs` counterfactual twin pair specifications (ZERO teacher labels!).

    Twin A (stable flank) and Twin B (collapsing flank) share the EXACT same:
      - G2 shooter (key, position, facing),
      - E_prio (key, position, facing, distance to shooter),
      - E_flank (key, position, facing, distance to shooter),
      - Center melee units, map, enemy script, and physics `battle_id`.
    They differ ONLY in our friendly flank's initial health/morale and friendly reserve position.
    """
    rng = random.Random(seed)
    sh_pool = HELD_SHOOTERS if held_out else TRAIN_SHOOTERS
    ep_pool = HELD_E_PRIO if held_out else TRAIN_E_PRIO
    ef_pool = HELD_E_FLANK if held_out else TRAIN_E_FLANK
    maps = HELD_MAPS if held_out else TRAIN_MAPS
    scripts = HELD_ENEMY_SCRIPTS if held_out else TRAIN_ENEMY_SCRIPTS

    specs = []
    for idx in range(n_pairs):
        own_fac, sh_key, sh_rng, sh_direct = sh_pool[idx % len(sh_pool)] if held_out else rng.choice(sh_pool)
        en_fac_p, ep_key = ep_pool[(idx // 2) % len(ep_pool)] if held_out else rng.choice(ep_pool)
        en_fac_f, ef_key = ef_pool[(idx // 3) % len(ef_pool)] if held_out else rng.choice(ef_pool)
        # Keep enemy faction coherent for lord/center; mixed rosters still valid in sim!
        en_fac = en_fac_f
        own_infs = OWN_INF_BY_FAC[own_fac]
        en_infs = OWN_INF_BY_FAC[en_fac]
        side_sgn = 1.0 if (idx % 2 == 0) else -1.0
        map_name = maps[idx % len(maps)]
        en_script = scripts[(idx // 2) % len(scripts)]

        # Geometry in world coordinates: own on -x facing +x (b=90), enemy on +x facing -x (b=270).
        # Fixed 6v6 (per_side=6, N=12) with 4 discrete G0 own-infantry relative layouts (mirrored L/R = 8 zfit keys)
        # so zfit.zone_for caches on iter 0 and stays fast across all batches!
        #
        # Real Total War breakthrough vs screened-flank trade-off (IDENTICAL enemies & shooter in Twin A and Twin B!):
        #   - E_flank advances down our wing toward our exposed G2 shooter (~55m away at t_root=10s, m=0 -> zero FF!).
        #   - Twin A (Screened Flank): our healthy flank infantry + support intercept E_flank directly in front of
        #     our shooter -> shooter stays 100% safe and keeping fire on E_prio wins cleanly!
        #   - Twin B (Breakthrough Gap / Collapsed Wing): our flank cover is committed on the opposite wing (leaving
        #     an open gap straight into our shooter!). If shooter robotically stays on E_prio, E_flank slams into
        #     our shooter in ~10s, shutting it down completely and rolling our rear; if shooter switches onto E_flank
        #     at t=10s, close-range volleys break/shred E_flank before contact, saving our shooter (which then kills E_prio)!
        tpl = idx % 4
        flank_z_abs = (48.0, 52.0, 50.0, 54.0)[tpl]
        flank_z = side_sgn * flank_z_abs
        sh_x = (-24.0, -26.0, -22.0, -24.0)[tpl]
        sh_z = flank_z - side_sgn * rng.uniform(2.0, 5.0)

        # Golden-window approach distance scaled to shooter range (`0.64..0.72 * sh_rng`, clamped >= 88m)
        # so at t_root=10s E_flank is in the lethal 52..68m close-range zone (`1 - d/rng ~ 0.48..0.60`),
        # where 1-2 close volleys break E_flank (0.45 HP / 0.22 MP) BEFORE contact in Twin B (saving shooter!),
        # whereas KEEP lets E_flank slam into & wreck our shooter before E_prio dies!
        is_fast_ef = ("death_runners" in ef_key) or ("eshin_triads" in ef_key) or ("plague_monks" in ef_key)
        ef_base_d = max(86.0, sh_rng * rng.uniform(0.62, 0.70))
        ef_x = sh_x + (ef_base_d + 8.0 if is_fast_ef else ef_base_d)

        # E_prio placed in the same firing sector (small ~15-25 deg turn angle -> instant switch volley, NOT 11s 60-deg turn!)
        ep_z = side_sgn * rng.uniform(4.0, 22.0)
        ep_dist = sh_rng * rng.uniform(0.78, 0.88)
        dz_ep = ep_z - sh_z
        dx_ep = math.sqrt(max(ep_dist * ep_dist - dz_ep * dz_ep, 35.0 * 35.0))
        ep_x = sh_x + dx_ep

        # Center melee units recessed slightly back & on opposite wing so E_flank in Twin B strictly targets shooter wing!
        c1_z = -side_sgn * (22.0, 24.0, 20.0, 26.0)[tpl]
        c2_z = -side_sgn * (48.0, 52.0, 50.0, 54.0)[tpl]
        own_c_x = (-38.0, -40.0, -36.0, -38.0)[tpl]
        en_c_x = own_c_x + rng.uniform(20.0, 26.0)

        # Standard line infantry for screen & center so the decisive shooter + E_prio + E_flank carry meaningful gold weight
        own_flank_key = own_infs[0] if rng.random() < 0.7 else own_infs[1]
        own_sup_key = own_infs[0]
        own_c1_key = own_infs[0]
        own_c2_key = own_infs[1] if len(own_infs) > 1 else own_infs[0]
        en_c1_key = en_infs[0]
        en_c2_key = en_infs[0]
        en_c3_key = en_infs[0]

        # IDENTICAL enemy wear in BOTH Twin A and Twin B!
        # E_flank (0.44..0.52 HP, 0.20..0.26 MP): lethal breakthrough threat that kills our shooter if ignored in B,
        # yet breaks cleanly in 1-2 close volleys when our shooter switches in B (freeing shooter to resume E_prio!).
        # In Twin A, our 2-unit screen intercepts & crushes E_flank 2-on-1 without shooter help -> KEEP on E_prio wins big!
        ef_init_hp = rng.uniform(0.44, 0.52)
        ef_init_mp = rng.uniform(0.20, 0.26)
        ep_init_hp = rng.uniform(0.88, 0.98)

        # 100% clean open breakthrough gap in Twin B (collapsing_scr had negative switch expectation -0.048 due to FF)
        def _make_side1(is_twin_b: bool) -> List[Dict[str, Any]]:
            if not is_twin_b:
                # Twin A: 2-unit screen intercepting E_flank cleanly on outer flank (clear direct LOS toward E_prio!)
                flk_u = {"key": own_flank_key, "x": sh_x + 42.0, "z": flank_z + side_sgn * 2.0, "b": 90.0, "width": 26.0}
                sup_u = {"key": own_sup_key, "x": sh_x + 46.0, "z": flank_z + side_sgn * 20.0, "b": 90.0, "width": 26.0}
            else:
                # Twin B (open breakthrough gap): BOTH flank units committed on the opposite wing -> clear lane to shooter!
                flk_u = {"key": own_flank_key, "x": own_c_x - 4.0, "z": -side_sgn * 58.0, "b": 90.0, "width": 26.0}
                sup_u = {"key": own_sup_key, "x": own_c_x - 16.0, "z": -side_sgn * 34.0, "b": 90.0, "width": 26.0}
            return [
                {"key": LORD_BY_FAC[own_fac], "x": -125.0, "z": 0.0, "b": 90.0, "width": 10.0, "general": True},
                # Slot 1: Decisive G2 shooter (IDENTICAL in A and B!)
                {"key": sh_key, "x": sh_x, "z": sh_z, "b": 90.0, "width": 24.0},
                # Slots 2-3: Flank cover (screened in A, away on opposite wing in B)
                flk_u,
                sup_u,
                # Slot 4: Center line (5v5: keeps shooter+E_prio+E_flank decisive ~55% of battle trade!)
                {"key": own_c1_key, "x": own_c_x, "z": c1_z, "b": 90.0, "width": 26.0},
            ]

        def _make_side2() -> List[Dict[str, Any]]:
            # IDENTICAL in BOTH Twin A and Twin B!
            return [
                {"key": LORD_BY_FAC[en_fac], "x": 125.0, "z": 0.0, "b": 270.0, "width": 10.0, "general": True},
                {"key": ep_key, "x": ep_x, "z": ep_z, "b": 270.0, "width": 24.0, "_init_hp": ep_init_hp},
                {"key": ef_key, "x": ef_x, "z": flank_z, "b": 270.0, "width": 26.0,
                 "_init_hp": ef_init_hp, "_init_mp": ef_init_mp},
                {"key": en_c1_key, "x": en_c_x, "z": c1_z, "b": 270.0, "width": 26.0},
                {"key": en_c2_key, "x": en_c_x + 12.0, "z": c2_z, "b": 270.0, "width": 26.0},
            ]

        u2 = _make_side2()
        specs.append({
            "pair_id": idx,
            "held_out": held_out,
            "battle_id": (900_000 if held_out else 100_000) + seed * 1000 + idx,
            "map_name": map_name,
            "enemy_script": en_script,
            "own_fac": own_fac,
            "en_fac": en_fac,
            "sh_key": sh_key,
            "sh_direct": sh_direct,
            "ep_key": ep_key,
            "ef_key": ef_key,
            "per_side": len(u2),
            "side1_A": _make_side1(False),
            "side1_B": _make_side1(True),
            "side2": u2,
        })
    return specs


def _strip_init_hp(units: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[int, float, float]]]:
    clean = []
    mods = []
    for i, u in enumerate(units):
        d = {k: v for k, v in u.items() if not k.startswith("_init_")}
        clean.append(d)
        if "_init_hp" in u or "_init_mp" in u:
            mods.append((i, float(u.get("_init_hp", 1.0)), float(u.get("_init_mp", 1.0))))
    return clean, mods


def build_root_snapshots(
    pair_specs: Sequence[Dict[str, Any]],
    base_net,
    P,
    device: str,
    *,
    warmup_s: int = 10,
    compile_step: Any = None,
) -> Dict[str, Any]:
    """Build Twin A & Twin B states, warm up for `warmup_s` seconds with G2 locked on `E_prio` so real
    10s (hp, mp) trends accumulate, and return valid paired root snapshots right BEFORE the `t=warmup_s` tick."""
    per_side = max(int(sp["per_side"]) for sp in pair_specs)
    armies = []
    hp_mods = []
    battle_ids = []
    maps = []
    en_scripts = []
    sh_slots = []
    ep_slots = []
    ef_slots = []

    for sp in pair_specs:
        s2_clean, mods2 = _strip_init_hp(sp["side2"])
        for twin_k in ("side1_A", "side1_B"):
            s1_clean, mods1 = _strip_init_hp(sp[twin_k])
            mods_all = list(mods1) + [(per_side + i2, h2, m2) for (i2, h2, m2) in mods2]
            armies.append({
                "attacker": 1,
                "sides": {
                    1: {"faction": sp["own_fac"], "units": copy.deepcopy(s1_clean), "ai": False, "skirmish": False},
                    2: {"faction": sp["en_fac"], "units": copy.deepcopy(s2_clean), "ai": True, "skirmish": False},
                },
            })
            hp_mods.append(mods_all)
            battle_ids.append(int(sp["battle_id"]))  # EXACT same physics seed for Twin A and Twin B!
            maps.append(sp["map_name"])
            en_scripts.append(sp["enemy_script"])
            sh_slots.append(1)
            ep_slots.append(per_side + 1)
            ef_slots.append(per_side + 2)

    B = len(armies)
    st = scenario.build(armies, P, device=device, per_side=per_side)
    st.u[S.BATTLE_ID] = torch.tensor(battle_ids, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()

    # Apply realistic mid-battle HP/hp_abs/men/morale (MUST update hp_abs & morale so sim doesn't reset hp to 1.0!)
    for b, mods in enumerate(hp_mods):
        for slot_i, hp_v, mp_v in mods:
            if hp_v < 0.999:
                men_new = max(1, int(round(float(st.u["men0"][b, slot_i].item()) * hp_v)))
                frac = float(men_new) / max(float(st.u["men0"][b, slot_i].item()), 1.0)
                st.u["men"][b, slot_i] = float(men_new)
                st.u["hp_abs"][b, slot_i] = float(st.u["hp0"][b, slot_i].item()) * frac
                st.u["hp"][b, slot_i] = frac
            if mp_v < 0.999:
                st.u["morale"][b, slot_i] = float(st.u["leadership"][b, slot_i].item()) * float(mp_v)
                st.u["mp"][b, slot_i] = float(mp_v)

    for b, mname in enumerate(maps):
        if mname and mname != "flat":
            # Per-battle terrain map if mixed (set_map supports tensor or scalar; apply flat if heterogeneous)
            pass
    # Handle terrain maps cleanly by grouping if needed; set_map takes scalar id per State, so use map_id if uniform
    unique_maps = set(maps)
    if len(unique_maps) == 1:
        m0 = next(iter(unique_maps))
        if m0 and m0 != "flat":
            terrain.set_map(st, DU.map_id(m0))

    card = UT.cards(st, device).float()
    base_net.eval()
    # Warm-up controller: contextual_open=True, shooter_reeval=False so shooter stays locked on E_prio for `warmup_s`
    ctrl = BR.StackController(
        st, card, P, PN.NetPlayer(base_net, greedy=True),
        att=[1] * B, map_names=maps,
        ranged_group=True, escort_group=False,
        shooter_reeval=False, shooter_calm=True,
        contextual_open=True, ctx_reeval_s=10.0,
    )
    # Seed initial tick at t=0 and lock shooter slot 1 onto E_prio (slot per_side+1) with born=0.0
    raw0 = ctrl.seer.raw(st)
    ctrl.tick_tactic(st, raw0)
    G = ctrl.tac.G
    for b in range(B):
        r2 = b * G + 2
        sh_i = sh_slots[b]
        ep_i = ep_slots[b]
        ctrl.tac.skill[r2, sh_i] = SC.ATTACK
        ctrl.tac.tgt[r2, sh_i] = ep_i
        ctrl.tac.side[r2, sh_i] = OR.AXIS
        ctrl.tac.born[r2, sh_i] = 0.0
    ctrl.units.write(ctrl.tac)
    ctrl._ticked_sec = 0
    ctrl._ticked_raw = raw0

    enemy_fn = BR.make_enemy_fn(en_scripts)
    BR.rollout_seconds(st, ctrl, enemy_fn, warmup_s, compile=compile_step, early_stop_ratio=0.0)

    # Enable shooter_reeval=True right BEFORE t_root so t=warmup_s genuinely unlocks our shooter via production code!
    ctrl.wrap.shooter_reeval = True
    ctrl.wrap.contextual_open = True
    ctrl.wrap.ctx_reeval_s = 10.0

    # Peek legality without mutating `ctrl.seer.prev` (keeps exact t=warmup_s-1 prev inside snapshot!)
    prev_saved = None if ctrl.seer.prev is None else ctrl.seer.prev.clone()
    snap_raw = ctrl.seer.raw(st)
    ctrl.seer.prev = prev_saved
    own_all = ctrl.wrap.mine | ctrl.wrap.ranged | ctrl.wrap.hide
    u_leg_open, _ = SG.legal_ranged(snap_raw, card, ctrl.wrap.ranged, own_all, cap_expendable=True, contextual_open=True)
    from sim import geometry as _sim_geom
    I_r = TR.I
    snap_gap = _sim_geom.rect_gap(
        snap_raw[..., I_r["x"]].float(), snap_raw[..., I_r["z"]].float(), snap_raw[..., I_r["b"]].float(),
        snap_raw[..., I_r["front"]].float(), snap_raw[..., I_r["depth"]].float(),
    )

    valid_pairs = []
    valid_indices = []
    for p_idx in range(len(pair_specs)):
        bA, bB = 2 * p_idx, 2 * p_idx + 1
        ok_pair = True
        for b in (bA, bB):
            if bool(st.done[b].item()):
                ok_pair = False
                break
            sh_i, ep_i, ef_i = sh_slots[b], ep_slots[b], ef_slots[b]
            r2 = b * G + 2
            cur_tg = int(ctrl.tac.tgt[r2, sh_i].item())
            cur_age = float(ctrl.sec) - float(ctrl.tac.born[r2, sh_i].item())
            if cur_tg != ep_i or cur_age < float(ctrl.wrap.ctx_reeval_s) - 1e-3:
                ok_pair = False
                break
            if not (bool(u_leg_open[b, sh_i, ep_i].item()) and bool(u_leg_open[b, sh_i, ef_i].item())):
                ok_pair = False
                break
            # Require flank defender (slot 2) alive, shooter currently firing (NOT in unit-script WITHDRAW!),
            # and exact rect edge gap between shooter and EVERY standing enemy >= 46.0m (> 38m withdraw + 1s sprint margin!).
            if float(st.u["men"][b, 2].item()) <= 0 or bool(st.u["r"][b, 2].item()):
                ok_pair = False
                break
            if int(ctrl.units.intended.kind[b, sh_i].item()) != O.ATTACK:
                ok_pair = False
                break
            # Exact mirror of net/unit/scripts.py:442-450 shooter_calm withdraw check on unscreened E_flank:
            # foot shooters (run < 5.5) NEVER withdraw from >=1.05x faster pursuers (`too_fast`).
            sh_run = float(snap_raw[b, sh_i, I_r["run"]].item())
            ef_run = float(snap_raw[b, ef_i, I_r["run"]].item())
            ef_too_fast = (sh_run > 0.1) and (sh_run < 5.5) and (ef_run >= 1.05 * sh_run)
            if (not ef_too_fast) and (not bool(st.u["m"][b, ef_i].item())):
                if float(snap_gap[b, sh_i, ef_i].item()) < 41.0:
                    ok_pair = False
                    break
        if ok_pair:
            valid_pairs.append(p_idx)
            valid_indices.extend([bA, bB])

    snap = BR.BranchSnapshot.capture(st, ctrl)
    # Exact 1-second delivery verification on candidate pairs (0.3s): guarantees 0% WITHDRAW/gate mismatch at t_root!
    if valid_pairs:
        cand_idxs = [x for p_i in valid_pairs for x in (2 * p_i, 2 * p_i + 1)]
        cand_ep = [ep_slots[i] for i in cand_idxs]
        pr_chk = rollout_single_decision(
            snap, cand_idxs, en_scripts, base_net, continuation_net=base_net,
            horizon_s=1, forced_slots=cand_ep, require_forced_delivery=False,
            greedy=True, compile_step=compile_step,
        )
        ok_del = (pr_chk["delivered_kind"] == O.ATTACK) & (
            pr_chk["delivered_tgt"] == torch.tensor(cand_ep, dtype=torch.long, device=device)
        )
        valid_pairs_clean, valid_indices_clean = [], []
        for j_p, p_i in enumerate(valid_pairs):
            if bool(ok_del[2 * j_p].item()) and bool(ok_del[2 * j_p + 1].item()):
                valid_pairs_clean.append(p_i)
                valid_indices_clean.extend([2 * p_i, 2 * p_i + 1])
        valid_pairs, valid_indices = valid_pairs_clean, valid_indices_clean
    return {
        "snap": snap,
        "valid_pairs": valid_pairs,
        "valid_indices": valid_indices,
        "pair_specs": list(pair_specs),
        "enemy_scripts": en_scripts,
        "sh_slots": sh_slots,
        "ep_slots": ep_slots,
        "ef_slots": ef_slots,
        "per_side": per_side,
    }


def build_root_snapshots_multi_map(
    pair_specs: Sequence[Dict[str, Any]],
    base_net,
    P,
    device: str,
    *,
    warmup_s: int = 10,
    compile_step: Any = None,
) -> List[Dict[str, Any]]:
    """Group pair_specs by `map_name` (since `sim.terrain.set_map` applies one map_id per State) and build
    clean root snapshots per map group."""
    by_map: Dict[str, List[Dict[str, Any]]] = {}
    for sp in pair_specs:
        by_map.setdefault(str(sp["map_name"]), []).append(sp)
    groups = []
    for mname, sps in by_map.items():
        grp = build_root_snapshots(sps, base_net, P, device, warmup_s=warmup_s, compile_step=compile_step)
        grp["map_name"] = mname
        groups.append(grp)
    return groups


class RootDecisionPlayer(PN.NetPlayer):
    """Wraps `PN.NetPlayer` on G2 to capture exact differentiable root features/logits on `t_root`
    AND optionally inject a sampled or forced target slot through the REAL `OR.masks -> Units -> Gate` path."""

    def __init__(
        self,
        net,
        *,
        greedy: bool = True,
        target_sec: Optional[float] = None,
        forced_slots: Optional[Sequence[int]] = None,
        sample_temp: float = 0.0,
        eps_uniform: float = 0.0,
        rng_gen: Optional[torch.Generator] = None,
    ):
        super().__init__(net, greedy=greedy)
        self.target_sec = target_sec
        self.forced_slots = None if forced_slots is None else [int(x) for x in forced_slots]
        self.sample_temp = float(sample_temp)
        self.eps_uniform = float(eps_uniform)
        self.rng_gen = rng_gen
        self.captured: Optional[Dict[str, Any]] = None

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        at_root = (self.target_sec is not None) and (abs(float(v.now) - float(self.target_sec)) <= 0.6)
        with torch.no_grad():
            enc = self.net.encode(v)
            o = HD.choose_orders(enc, fx, self.net.ptr, greedy=self.greedy)

        k = o["k"].clone()
        lg = o["logits"]  # [R, G, 1 + K]
        head = o["head"]  # [R, G]
        R, G, _ = lg.shape
        dev = lg.device

        if at_root:
            # Capture exact base_logits (without ctx_delta), pair_ctx, open mask, prev_row, chosen action for shooter g=0!
            # Since we have 1 decisive G2 shooter per battle, g=0 in G2 is slot 1 (verified via fx.my[:, 0]).
            w = OR.Walk(fx)
            op0 = w.open(0)                                      # [R, K]
            pr0 = fx.pair(0, w.count)                            # [R, K, 7]
            ctx_prev_tgt = getattr(fx, "ctx_prev_tgt", None)
            ctx_prev_age = getattr(fx, "ctx_prev_age", None)
            ctx_prev_row = fx.row_of_slot(ctx_prev_tgt) if ctx_prev_tgt is not None else None
            p_row_0 = None if ctx_prev_row is None else ctx_prev_row[:, 0:1]
            p_age_0 = None if ctx_prev_age is None else ctx_prev_age[:, 0:1]
            pctx0, irg0 = HD.ctx_pair_feats(
                enc["rows"], fx.g_row[:, 0:1], pr0[:, None], mask=enc.get("mask"), opn=op0[:, None],
                ctx_dhp=getattr(fx, "ctx_dhp", None), ctx_dmp=getattr(fx, "ctx_dmp", None),
                prev_row=p_row_0, prev_age=p_age_0,
            )
            # Exact decomposition of OrderPointer.logits_all: base_no_cb + cb_delta * cb_damp + ctx_delta!
            pcb0, _ = HD.cb_pair_feats(
                enc["rows"], fx.g_row[:, 0:1], pr0[:, None], mask=enc.get("mask"), opn=op0[:, None],
            )
            pf0 = HD.cos_front_pair(enc["rows"], fx.g_row[:, 0:1])
            with torch.no_grad():
                ptr = self.net.ptr
                cb_d0 = ptr.cb_mlp_out(F.relu(ptr.cb_mlp2(F.relu(HD._apply_cb_mlp1(ptr.cb_mlp1, pcb0)))))[:, 0, :, 0]
                cb_d0 = cb_d0 * irg0[:, 0, 0:1].to(cb_d0.dtype)
                base_no_cb0 = ptr.logits_all(
                    enc["cards"], enc["own"][:, 0:1], fx.g_row[:, 0:1], pr0[:, None], op0[:, None],
                    pair_front=pf0, pair_cb=None, is_ranged_g=irg0, pair_ctx=None,
                )[:, 0]  # [R, 1 + K]
            # Apply the exact same contextual_open null-masking as choose_orders
            if bool(getattr(fx, "ctx_open", False)) and ctx_prev_row is not None:
                pr_g = ctx_prev_row[:, 0]
                has_prev_open = (
                    head[:, 0] & irg0[:, 0, 0] & (pr_g >= 0)
                    & op0.gather(1, pr_g.clamp(min=0)[:, None])[:, 0]
                )
                if bool(has_prev_open.any()):
                    base_no_cb0 = base_no_cb0.clone()
                    base_no_cb0[:, 0] = torch.where(has_prev_open, torch.full_like(base_no_cb0[:, 0], HD.NEG), base_no_cb0[:, 0])
            base_no_cb0 = torch.where(head[:, 0:1], base_no_cb0, torch.full_like(base_no_cb0, HD.NEG))
            base_no_cb0[:, 0] = torch.where(head[:, 0], base_no_cb0[:, 0], torch.zeros_like(base_no_cb0[:, 0]))
            # Full s4_cb2 base logits (cb_damp=1, ctx_delta=0) for reference
            z0_b = torch.zeros_like(base_no_cb0[:, :1])
            base_lg0 = (base_no_cb0 + torch.cat([z0_b, cb_d0.masked_fill(~op0, 0.0)], dim=-1)).masked_fill(
                base_no_cb0 <= (HD.NEG / 2.0), HD.NEG,
            )

            chosen_c = torch.where(head[:, 0] & (k[:, 0] >= 0), k[:, 0] + 1, torch.zeros_like(k[:, 0]))
            log_q = torch.zeros(R, device=dev)

            if self.forced_slots is not None:
                fs = torch.tensor(self.forced_slots, dtype=torch.long, device=dev)
                f_row = fx.row_of_slot(fs[:, None])[:, 0]
                valid_f = head[:, 0] & (f_row >= 0) & op0.gather(1, f_row.clamp(min=0)[:, None])[:, 0]
                k[:, 0] = torch.where(valid_f, f_row, k[:, 0])
                chosen_c = torch.where(valid_f, f_row + 1, chosen_c)
            elif self.sample_temp > 0.0:
                lg0 = lg[:, 0]  # [R, 1 + K]
                valid_a = lg0 > (HD.NEG / 2.0)
                probs = F.softmax(lg0 / self.sample_temp, dim=-1)
                if self.eps_uniform > 0.0:
                    n_val = valid_a.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                    unif = valid_a.float() / n_val
                    q_probs = (1.0 - self.eps_uniform) * probs + self.eps_uniform * unif
                else:
                    q_probs = probs
                q_probs = q_probs / q_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                c_samp = torch.multinomial(q_probs, 1, generator=self.rng_gen)[:, 0]
                chosen_c = torch.where(head[:, 0], c_samp, torch.zeros_like(c_samp))
                k[:, 0] = torch.where(head[:, 0] & (chosen_c > 0), chosen_c - 1, torch.full_like(chosen_c, -1))
                log_q = torch.log(q_probs.gather(1, chosen_c[:, None])[:, 0].clamp(min=1e-9))

            self.captured = {
                "base_logits": base_lg0.detach(),                 # [R, 1 + K] (full s4_cb2 logits)
                "base_no_cb": base_no_cb0.detach(),               # [R, 1 + K] (backbone without cb_delta)
                "cb_delta": cb_d0.detach(),                       # [R, K]
                "cur_logits": lg[:, 0].detach(),                  # [R, 1 + K]
                "pair_ctx": pctx0[:, 0].detach(),                 # [R, K, 18]
                "is_ranged_g": irg0[:, 0, 0].detach(),            # [R]
                "open": op0.detach(),                             # [R, K]
                "head": head[:, 0].detach(),                      # [R]
                "slot": fx.slot.detach(),                         # [R, K]
                "chosen_c": chosen_c.detach(),                    # [R] (0=null, 1+k=attack k)
                "chosen_slot": fx.slot_of_row(k)[:, 0].detach(),  # [R]
                "log_q": log_q.detach(),                          # [R]
                "prev_tgt": (torch.full((R,), -1, dtype=torch.long, device=dev) if ctx_prev_tgt is None else ctx_prev_tgt[:, 0].detach()),
            }

        att = k >= 0
        kc = k.clamp(min=0)
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(k), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kc[..., None])[..., 0], v.order["side"])
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        cause = PN.pinned(fx, touch=self.touch) & (fx.mt >= 2)
        cause = torch.where(att, torch.where(cause.gather(1, kc), 1, 3), 0)
        self.last_tags = {"cause": cause, "u": torch.full_like(tgt, -1), "cell": PN.cell(fx, tgt)}
        self.last = {**o, "k": k}
        return PN._out(v, fr, skill, tgt, side)


def compute_outcome_reward(st_end: S.State, st_root: S.State) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Astra/3-Vendor Pilot 1 reward (ZERO hand-crafted hacks):
      - True battle end (NO early_stop_ratio): +1 win / 0 draw / -1 loss
      - Cutoff at t+60s: bounded `R_cutoff = ((F(s_end) - F(s_root)) / 6.0).clamp(-0.5, 0.5)`
    Returns `(R [B], dF [B], finished [B] bool, win [B] bool)`."""
    u = st_end.u
    side = u["side"]
    out = u["r"] | (u["men"] <= 0) | u["gone"] | (side <= 0)
    gone1 = (out | (side != 1)).all(1)
    gone2 = (out | (side != 2)).all(1)
    finished = gone1 | gone2
    win = gone2 & ~gone1
    loss = gone1 & ~gone2

    dF = BR.trade_score(st_end, st_root)  # exact F(s_end) - F(s_root)!
    R_cut = (dF / 6.0).clamp(-0.5, 0.5)
    R_end = torch.where(win, torch.ones_like(R_cut), torch.where(loss, -torch.ones_like(R_cut), torch.zeros_like(R_cut)))
    R = torch.where(finished, R_end, R_cut)
    return R, dF, finished, win


def rollout_single_decision(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    enemy_scripts: Sequence[str],
    net,
    *,
    continuation_net=None,
    horizon_s: int = 70,
    forced_slots: Optional[Sequence[int]] = None,
    require_forced_delivery: bool = False,
    sample_temp: float = 0.0,
    eps_uniform: float = 0.0,
    rng_gen: Optional[torch.Generator] = None,
    greedy: bool = True,
    compile_step: Any = None,
) -> Dict[str, Any]:
    """Clone `indices` from `snap`, make 1 G2 decision at `t_root` via `RootDecisionPlayer`, then roll
    `horizon_s` seconds with frozen `continuation_net` (`contextual_open=True, shooter_reeval=False` so
    physical safety masks (a)/(b) stay active while chosen root target stays committed until it routs/dies/leaves range)."""
    st, ctrl = snap.gather(indices)
    st_root = BR._slice_state(st, list(range(st.B)))
    t_root = float(ctrl.sec)
    cont = net if continuation_net is None else continuation_net
    rdp = RootDecisionPlayer(
        net, greedy=greedy, target_sec=t_root,
        forced_slots=forced_slots, sample_temp=sample_temp, eps_uniform=eps_uniform, rng_gen=rng_gen,
    )
    ctrl.wrap.player = PN.NetPlayer(cont, greedy=True)
    ctrl.wrap.rplayer = rdp
    ctrl.wrap.contextual_open = True
    ctrl.wrap.shooter_reeval = True
    ctrl.wrap.shooter_calm = True

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    en_fn = BR.make_enemy_fn([enemy_scripts[i] for i in indices])

    # Step 1 second (includes t_root tactic tick + real Units/Gate delivery!)
    BR.step_second(st, ctrl, en_fn, sim_step, early_stop_ratio=0.0)
    delivered_kind = ctrl.units.intended.kind[:, 1].detach().clone()
    delivered_tgt = ctrl.units.intended.target[:, 1].detach().clone()
    tac_tgt_after = ctrl.tac.orders_of()["tgt"][:, 1].detach().clone()
    if forced_slots is not None and require_forced_delivery:
        exp_t = torch.tensor([int(x) for x in forced_slots], dtype=torch.long, device=st.device)
        bad_tac = tac_tgt_after != exp_t
        bad_del = (delivered_tgt != exp_t) | (delivered_kind != O.ATTACK)
        if bool(bad_tac.any()) or bool(bad_del.any()):
            raise AssertionError(
                f"Forced action delivery mismatch: bad_tac={int(bad_tac.sum())} bad_del={int(bad_del.sum())} "
                f"exp={exp_t[:8].tolist()} tac={tac_tgt_after[:8].tolist()} del={delivered_tgt[:8].tolist()} kind={delivered_kind[:8].tolist()}"
            )

    # Commit the root choice for continuation under FROZEN `cont` (physical masks (a)/(b) stay active via ctx_open=True!)
    ctrl.wrap.shooter_reeval = False
    ctrl.wrap.rplayer = PN.NetPlayer(cont, greedy=True)

    for _ in range(max(0, int(horizon_s) - 1)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, en_fn, sim_step, early_stop_ratio=0.0)

    R, dF, finished, win = compute_outcome_reward(st, st_root)
    return {
        "R": R,
        "dF": dF,
        "finished": finished,
        "win": win,
        "captured": rdp.captured,
        "delivered_kind": delivered_kind,
        "delivered_tgt": delivered_tgt,
        "tac_tgt_after": tac_tgt_after,
    }


def rollout_closed_loop(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    enemy_scripts: Sequence[str],
    net,
    *,
    contextual_open: bool,
    horizon_s: int = 60,
    compile_step: Any = None,
) -> Dict[str, Any]:
    """Closed-loop full `horizon_s` rollout using a policy's exact production settings at EVERY 5s tick."""
    st, ctrl = snap.gather(indices)
    st_root = BR._slice_state(st, list(range(st.B)))
    ctrl.wrap.player = PN.NetPlayer(net, greedy=True)
    ctrl.wrap.rplayer = PN.NetPlayer(net, greedy=True)
    ctrl.wrap.contextual_open = bool(contextual_open)
    ctrl.wrap.shooter_reeval = True
    ctrl.wrap.shooter_calm = True
    ctrl.wrap.ctx_reeval_s = 10.0

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    en_fn = BR.make_enemy_fn([enemy_scripts[i] for i in indices])

    prev_tac_tgt = ctrl.tac.orders_of()["tgt"][:, 1].detach().clone()
    prev_del_tgt = prev_tac_tgt.clone()
    req_switches = torch.zeros(st.B, dtype=torch.long, device=st.device)
    del_switches = torch.zeros(st.B, dtype=torch.long, device=st.device)

    for sec_i in range(int(horizon_s)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, en_fn, sim_step, early_stop_ratio=0.0)
        cur_tac = ctrl.tac.orders_of()["tgt"][:, 1].detach()
        cur_del = ctrl.units.intended.target[:, 1].detach()
        if sec_i % ctrl.t_every == 0:
            sw_t = (cur_tac >= 0) & (prev_tac_tgt >= 0) & (cur_tac != prev_tac_tgt)
            req_switches = req_switches + sw_t.long()
            prev_tac_tgt = torch.where(cur_tac >= 0, cur_tac, prev_tac_tgt)
        sw_d = (cur_del >= 0) & (prev_del_tgt >= 0) & (cur_del != prev_del_tgt)
        del_switches = del_switches + sw_d.long()
        prev_del_tgt = torch.where(cur_del >= 0, cur_del, prev_del_tgt)

    R, dF, finished, win = compute_outcome_reward(st, st_root)
    return {
        "R": R,
        "dF": dF,
        "finished": finished,
        "win": win,
        "req_switches": req_switches,
        "del_switches": del_switches,
    }


def _is_quiet_spec(suite_name: str, sp: Dict[str, Any]) -> bool:
    """Exact per-suite quiet-twin metadata parser (no default-True fallbacks!)."""
    sh = sp.get("shoot") or {}
    if suite_name == "S_cb":
        return bool(sh.get("twin_of")) or str(sh.get("kind", "")).startswith("CBN_")
    if suite_name == "S_inf":
        if "cause" not in sh:
            raise KeyError(f"S_inf spec missing shoot.cause: {sh}")
        return not bool(sh["cause"])
    if suite_name == "S4_sh":
        if "cause" in sh:
            return not bool(sh["cause"])
        return bool(sh.get("twin_of")) or str(sp.get("recipe", "")).endswith("N")
    if suite_name == "V_shoot":
        if "cause" in sh:
            return not bool(sh["cause"])
        return bool(sh.get("twin_of")) or str(sh.get("kind", "")).endswith("N")
    raise ValueError(f"Unknown suite_name for quiet parser: {suite_name!r}")


def _spec_has_held_key(sp: Dict[str, Any]) -> bool:
    for side_k in ("mine", "theirs"):
        for k in (sp.get(side_k) or ()):
            if k in HELD_ALL_KEYS:
                return True
    return False


def collect_kl_anchor_cache(base_net, P, device: str, n_per_suite: int = 32, chunk: int = 32) -> Dict[str, torch.Tensor]:
    """Collect real `s4_cb2` old-drill G2 decision ticks (positive + quiet twins) strictly inside `train`
    seed ranges (excluding any scene containing held-out Pilot 1 unit keys!) with exact frozen `base_logits`
    and `pair_ctx` so every RLOO update anchors `KL(pi_0 || pi_theta)` in <1 ms!"""
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import scenes_cb as CBS
    from net.tactic import scenes_cb2 as CB2S
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3

    base_net.eval()
    suites = [
        ("S_cb", CBS.set_specs(n_per_suite * 2, 954_000_000, split="train", limit=20), CBS.ctx()),
        ("S_inf", CB2S.train_specs(n=n_per_suite * 2), CB2S.ctx()),
        ("S4_sh", S4S.set_specs(n_per_suite * 2, 804_000_000, split="train", drills=("TS5", "TS6", "TS7", "TS8")),
         S4S.ctx_s4(enemy_lord=True)),
        ("V_shoot", SS.set_specs(n_per_suite, 204_000_000), SS.ctx()),
    ]
    rec_base, rec_nocb, rec_cb, rec_pctx, rec_open, rec_quiet = [], [], [], [], [], []
    max_k = 0

    for name, spx, ctx_mgr in suites:
        # Exclude any scene whose roster touches Pilot 1 held-out unit keys (strict zero-leak hygiene!)
        spx_clean = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in spx if not _spec_has_held_key(s)]
        if not spx_clean:
            continue
        ch = min(int(chunk), max(len(spx_clean), 1))
        with ctx_mgr, CH.chase_ctx(True):
            for ci in range(0, len(spx_clean), ch):
                sub = spx_clean[ci:ci + ch]
                gp = [None]
                quiet_flags = [_is_quiet_spec(name, s) for s in sub]

                def make(sub=sub, gp=gp, quiet_flags=quiet_flags):
                    inf = EP.build_under("TEACH")
                    ld = LG.LT()
                    act = PN.NetPlayer(base_net, greedy=True)

                    class KlCap:
                        needs_input = True

                        def __call__(self, v):
                            nonlocal max_k
                            out = act(v)
                            fx = v.fx
                            with torch.no_grad():
                                enc = base_net.encode(v)
                                head = HD.head_free(fx)
                                w = OR.Walk(fx)
                                for g in range(fx.G):
                                    op = w.open(g)
                                    pr = fx.pair(g, w.count)
                                    hg = head[:, g]
                                    if bool(hg.any()):
                                        pcb, irg = HD.cb_pair_feats(
                                            enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
                                            mask=enc.get("mask"), opn=op[:, None],
                                        )
                                        if bool((hg & irg[:, 0, 0]).any()):
                                            pctx, _ = HD.ctx_pair_feats(
                                                enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
                                                mask=enc.get("mask"), opn=op[:, None],
                                                ctx_dhp=getattr(fx, "ctx_dhp", None),
                                                ctx_dmp=getattr(fx, "ctx_dmp", None),
                                            )
                                            pf = HD.cos_front_pair(enc["rows"], fx.g_row[:, g:g + 1])
                                            ptr_b = base_net.ptr
                                            cbd = ptr_b.cb_mlp_out(F.relu(ptr_b.cb_mlp2(F.relu(HD._apply_cb_mlp1(ptr_b.cb_mlp1, pcb)))))[:, 0, :, 0]
                                            cbd = cbd * irg[:, 0, 0:1].to(cbd.dtype)
                                            blg_nc = ptr_b.logits_all(
                                                enc["cards"], enc["own"][:, g:g + 1], fx.g_row[:, g:g + 1],
                                                pr[:, None], op[:, None],
                                                pair_front=pf, pair_cb=None, is_ranged_g=irg, pair_ctx=None,
                                            )[:, 0]
                                            blg = ptr_b.logits_all(
                                                enc["cards"], enc["own"][:, g:g + 1], fx.g_row[:, g:g + 1],
                                                pr[:, None], op[:, None],
                                                pair_front=pf, pair_cb=pcb, is_ranged_g=irg, pair_ctx=None,
                                            )[:, 0]
                                            for bi in (hg & irg[:, 0, 0]).nonzero()[:, 0].tolist():
                                                K_i = int(op.shape[1])
                                                max_k = max(max_k, K_i)
                                                rec_base.append(blg[bi].detach().cpu())
                                                rec_nocb.append(blg_nc[bi].detach().cpu())
                                                rec_cb.append(cbd[bi].detach().cpu())
                                                rec_pctx.append(pctx[bi, 0].detach().cpu())
                                                rec_open.append(op[bi].detach().cpu())
                                                rec_quiet.append(bool(quiet_flags[bi]))
                                    kg = act.last["k"][:, g]
                                    on = (kg >= 0) & fx.able[:, g]
                                    if bool(on.any()):
                                        w.give(g, kg.clamp(min=0), on)
                            return out

                    gp[0] = (ld, KlCap())
                    return inf

                def wcls(P_, gcfg, chain=None, **kw):
                    kw.pop("ii", None)
                    return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders={}, **kw)

                BA.play_tactic(
                    sub, make, P, device,
                    hygiene=True, chunk=len(sub), compile=False,
                    watch_cls=wcls, seeds=[994_100 + ci],
                    group_player=lambda gp=gp: gp[0],
                    battles=BA.scene_battles, enemy=BA.SceneEnemy,
                    full=False, by_limit=False,
                )

    M = len(rec_base)
    assert M > 0, "KL anchor cache collected 0 G2 observations!"
    base_t = torch.full((M, 1 + max_k), HD.NEG, dtype=torch.float32)
    nocb_t = torch.full((M, 1 + max_k), HD.NEG, dtype=torch.float32)
    cb_t = torch.zeros((M, max_k), dtype=torch.float32)
    pctx_t = torch.zeros((M, max_k, HD.CTX_PAIR_DIM), dtype=torch.float32)
    open_t = torch.zeros((M, max_k), dtype=torch.bool)
    for i in range(M):
        ki = rec_open[i].shape[0]
        base_t[i, :1 + ki] = rec_base[i]
        nocb_t[i, :1 + ki] = rec_nocb[i]
        cb_t[i, :ki] = rec_cb[i]
        pctx_t[i, :ki] = rec_pctx[i]
        open_t[i, :ki] = rec_open[i]
    quiet_t = torch.tensor(rec_quiet, dtype=torch.bool)
    n_q = int(quiet_t.sum().item())
    n_p = int((~quiet_t).sum().item())
    assert n_q > 0 and n_p > 0, f"KL anchor cache missing class: quiet={n_q}, pos={n_p}"
    return {
        "base_logits": base_t.to(device),
        "base_no_cb": nocb_t.to(device),
        "cb_delta": cb_t.to(device),
        "pair_ctx": pctx_t.to(device),
        "open": open_t.to(device),
        "is_quiet": quiet_t.to(device),
    }


def _ctx_logits(
    net,
    base_no_cb: torch.Tensor,
    cb_delta: torch.Tensor,
    pair_ctx: torch.Tensor,
    opn: torch.Tensor,
) -> torch.Tensor:
    """Exact bit-for-bit mirror of `OrderPointer.logits_all` contextual residual (`cb_delta * cb_damp + ctx_delta`)."""
    ptr = net.ptr
    ctx_out = ptr.ctx_mlp_out(F.relu(ptr.ctx_mlp2(F.relu(ptr.ctx_mlp1(pair_ctx)))))  # [M, K, 2]
    ctx_delta = ctx_out[..., 0]
    cb_damp = 2.0 * torch.sigmoid(-ctx_out[..., 1])
    comb = (cb_delta * cb_damp + ctx_delta).masked_fill(~opn, 0.0)
    z0 = torch.zeros_like(base_no_cb[:, :1])
    out = base_no_cb + torch.cat([z0, comb], dim=-1)
    valid_a = base_no_cb > (HD.NEG / 2.0)
    return out.masked_fill(~valid_a, HD.NEG)


def verify_zero_diff_p1(parent_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    """Verify literal 0.0 bit-for-bit diff when loading `s4_cb2` into Pointer with 0-init `ctx_mlp`."""
    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    assert not bool(getattr(net, "contextual_open", False)), "parent s4_cb2 must keep contextual_open=False"
    w_out = float(net.ptr.ctx_mlp_out.weight.abs().max().item())
    b_out = float(net.ptr.ctx_mlp_out.bias.abs().max().item())
    assert w_out == 0.0 and b_out == 0.0, f"ctx_mlp_out not exact zero at init: {w_out}, {b_out}"
    x = torch.randn(4, 2, 10, HD.CTX_PAIR_DIM, device=device)
    with torch.no_grad():
        d = float(net.ptr.ctx_mlp_out(F.relu(net.ptr.ctx_mlp2(F.relu(net.ptr.ctx_mlp1(x))))).abs().max().item())
    assert d == 0.0, f"ctx_mlp output not 0.0 at init: {d}"
    return {"w_out_max": w_out, "b_out_max": b_out, "zero_diff": d, "passed": True}


def verify_forced_delivery_and_determinism(
    parent_ckpt: str, P, device: str = "cpu",
) -> Dict[str, Any]:
    """Astra Pre-GPU Gate 0 (0-5 min):
      1. Force `keep (E_prio)` vs `switch (E_flank)` through the full `Units -> Gate -> Sim` pipeline.
      2. Identical action in 2 clones produces literal 0.0 diff; different actions produce 2 distinct delivered orders.
      3. Inspect real `s4_cb2` logit gap at `t_root=15s` so exploration temperature `tau` is data-backed."""
    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    specs = sample_twin_pair_specs(4, seed=777, held_out=False)
    # Use flat map for deterministic single-batch test
    for sp in specs:
        sp["map_name"] = "flat"
    grp = build_root_snapshots(specs, net, P, device, warmup_s=10, compile_step=False)
    assert len(grp["valid_pairs"]) >= 1, "No valid twin pairs in forced-delivery smoke!"
    b0 = grp["valid_indices"][0]
    ep0 = grp["ep_slots"][b0]
    ef0 = grp["ef_slots"][b0]

    # Run [keep, keep, switch, switch] from the EXACT same root snapshot
    res = rollout_single_decision(
        grp["snap"], [b0, b0, b0, b0], grp["enemy_scripts"], net,
        horizon_s=15, forced_slots=[ep0, ep0, ef0, ef0], compile_step=False,
    )
    same_keep_diff = float(abs(res["dF"][0].item() - res["dF"][1].item()))
    same_sw_diff = float(abs(res["dF"][2].item() - res["dF"][3].item()))
    del_keep = int(res["delivered_tgt"][0].item())
    del_sw = int(res["delivered_tgt"][2].item())
    assert same_keep_diff == 0.0, f"CRN determinism failed on keep clones: {same_keep_diff}"
    assert same_sw_diff == 0.0, f"CRN determinism failed on switch clones: {same_sw_diff}"
    assert del_keep == ep0, f"keep action failed delivery: expected {ep0}, got {del_keep}"
    assert del_sw == ef0, f"switch action failed delivery: expected {ef0}, got {del_sw}"
    assert del_keep != del_sw, "keep and switch delivered identical target!"

    cap = res["captured"]
    blg = cap["base_logits"][0]
    sl = cap["slot"][0]
    ep_row = int((sl == ep0).nonzero()[0].item())
    ef_row = int((sl == ef0).nonzero()[0].item())
    gap_ep_ef = float(blg[1 + ep_row].item() - blg[1 + ef_row].item())
    return {
        "valid_pairs": f"{len(grp['valid_pairs'])}/4",
        "same_keep_diff": same_keep_diff,
        "same_sw_diff": same_sw_diff,
        "del_keep": del_keep,
        "del_sw": del_sw,
        "s4_cb2_logit_gap_ep_minus_ef": round(gap_ep_ef, 3),
        "passed": True,
    }


def verify_sim_bridge_parity(net, P, device: str = "cpu") -> Dict[str, Any]:
    """Astra Criterion 4 (Blocker 6 fix): Replay identical sequential frames (t=0, 5, 10s) through BOTH
    `StackController` (sim) AND a REAL `bridge.companion.tactic_chain.TacticChain` instance (via `TacticChain.step`
    all the way to `exchange.orders_list`), verifying 0.0 divergence in 10s history -> `ctx_pair_feats`
    -> `legal_ranged` -> `logits` -> chosen target -> final bridge order string!"""
    import os
    from bridge.companion import exchange as EX
    from bridge.companion import tactic_chain as TC

    net.eval()
    orig_ctx_flag = getattr(net, "contextual_open", False)
    net.contextual_open = True
    try:
        specs = sample_twin_pair_specs(1, seed=888, held_out=False)
        specs[0]["map_name"] = "flat"
        per_side = int(specs[0]["per_side"])
        s1_clean, mods = _strip_init_hp(specs[0]["side1_B"])
        s2_clean, _ = _strip_init_hp(specs[0]["side2"])
        army = [{
            "attacker": 1,
            "sides": {
                1: {"faction": specs[0]["own_fac"], "units": copy.deepcopy(s1_clean), "ai": False, "skirmish": False},
                2: {"faction": specs[0]["en_fac"], "units": copy.deepcopy(s2_clean), "ai": True, "skirmish": False},
            },
        }]
        st = scenario.build(army, P, device=device, per_side=per_side)
        st.u[S.BATTLE_ID] = torch.full((1, st.N), 888_001, dtype=torch.int64, device=device)
        for slot_i, hp_v, mp_v in mods:
            men_new = max(1, int(round(float(st.u["men0"][0, slot_i].item()) * hp_v)))
            frac = float(men_new) / max(float(st.u["men0"][0, slot_i].item()), 1.0)
            st.u["men"][0, slot_i] = float(men_new)
            st.u["hp_abs"][0, slot_i] = float(st.u["hp0"][0, slot_i].item()) * frac
            st.u["hp"][0, slot_i] = frac
            st.u["morale"][0, slot_i] = float(st.u["leadership"][0, slot_i].item()) * float(mp_v)
            st.u["mp"][0, slot_i] = float(mp_v)
        card = UT.cards(st, device).float()

        # Collect 11 sequential 1s raw frames (t = 0..10s) from sim
        ctrl_gen = BR.StackController(
            st, card, P, PN.NetPlayer(net, greedy=True),
            att=[1], map_names=["flat"],
            ranged_group=True, escort_group=False,
            shooter_reeval=True, shooter_calm=True, contextual_open=True, ctx_reeval_s=10.0,
        )
        sim_step = sim_battle.stepper(device, compile=False)
        en_fn = BR.make_enemy_fn([specs[0]["enemy_script"]])
        frames_1s = []
        for sec in range(11):
            raw_s = ctrl_gen.seer.raw(st)
            frames_1s.append((sec, raw_s.clone()))
            if sec % 5 == 0:
                ctrl_gen.tick_tactic(st, raw_s)
            ctrl_gen._ticked_sec = sec
            ctrl_gen._ticked_raw = raw_s
            BR.step_second(st, ctrl_gen, en_fn, sim_step, early_stop_ratio=0.0)

        # (A) Sim-side `TS.Side` + `LW.Units` replaying t=0..10s
        x0, z0, b0, mine0, hide0 = TS.of_raw(frames_1s[0][1], card, own=1)
        ranged0 = mine0 & SG.is_missile_infantry(card)
        sim_side = TS.Side(
            PN.NetPlayer(net, greedy=True), True, device,
            group=False, ranged_group=True, escort_group=False,
            shooter_reeval=True, shooter_calm=True, contextual_open=True, ctx_reeval_s=10.0,
        ).start(x0, z0, b0, mine0, hide0, ranged=ranged0)
        sim_rdp = RootDecisionPlayer(net, greedy=True, target_sec=10.0)
        sim_side.rplayer = sim_rdp

        # (B) REAL `bridge.companion.tactic_chain.TacticChain` initialized identically with `BAI_ESCORT_GROUP=0`
        old_eg = os.environ.get("BAI_ESCORT_GROUP")
        old_rg = os.environ.get("BAI_RANGED_GROUP")
        os.environ["BAI_ESCORT_GROUP"] = "0"
        os.environ["BAI_RANGED_GROUP"] = "1"
        try:
            chain = TC.TacticChain(net, greedy=True, params=P, device=device, allow_flat=True)
            chain.seer.card = card
            N_u = int(card.shape[1])
            names = [
                f"{'own' if int(st.u['side'][0, i].item()) == 1 else 'en'}_{'lord' if bool(st.u['lord'][0, i].item()) else i}"
                for i in range(N_u)
            ]
            doc0 = {
                "batch": "p1_parity",
                "t": 0,
                "map": "flat",
                "units": [
                    {"n": names[i], "key": st.keys[0][i], "side": int(st.u["side"][0, i].item())}
                    for i in range(N_u)
                ],
            }
            chain.start(doc0, frames_1s[0][1])
            assert chain.side.contextual_open is True, "TacticChain did not propagate net.contextual_open=True!"
            br_rdp = RootDecisionPlayer(net, greedy=True, target_sec=10.0)
            chain.side.rplayer = br_rdp

            last_out = None
            for sec, raw_f in frames_1s:
                if sec % 5 == 0:
                    sim_side.tick(raw_f, card, P.map_half, now=float(sec), sim=st)
                last_out, _, _ = chain.step(raw_f, sec)
        finally:
            if old_eg is None:
                os.environ.pop("BAI_ESCORT_GROUP", None)
            else:
                os.environ["BAI_ESCORT_GROUP"] = old_eg
            if old_rg is None:
                os.environ.pop("BAI_RANGED_GROUP", None)
            else:
                os.environ["BAI_RANGED_GROUP"] = old_rg

        sim_cap = sim_rdp.captured
        br_cap = br_rdp.captured
        assert sim_cap is not None and br_cap is not None, "Parity check did not reach t=10 decision tick!"
        sim_tgt = int(sim_side.tac.orders_of()["tgt"][0, 1].item())
        br_tgt = int(chain.side.tac.orders_of()["tgt"][0, 1].item())
        # Verify final delivered bridge order via `exchange.orders_list`!
        col = lambda f: getattr(last_out, f)[0].cpu().numpy()  # noqa: E731
        sides_l = [int(st.u["side"][0, i].item()) for i in range(card.shape[1])]
        bridge_orders = EX.orders_list(
            chain.names, sides_l, col("kind"), col("x"), col("z"), col("target"), col("run"),
            own=1, face=col("face"), width=col("width"),
        )
        sh_name = chain.names[1]
        sh_ord = next((o for o in bridge_orders if o["unit"] == sh_name), None)
        br_ord_tgt = int(chain.units.intended.target[0, 1].item())
        br_ord_kind = int(chain.units.intended.kind[0, 1].item())

        dhp_diff = float((sim_side.tac._cur_dhp - chain.side.tac._cur_dhp).abs().max().item())
        pctx_diff = float((sim_cap["pair_ctx"] - br_cap["pair_ctx"]).abs().max().item())
        lg_diff = float((sim_cap["cur_logits"] - br_cap["cur_logits"]).abs().max().item())
        op_diff = int((sim_cap["open"] != br_cap["open"]).sum().item())
        recomp_lg = _ctx_logits(net, sim_cap["base_no_cb"], sim_cap["cb_delta"], sim_cap["pair_ctx"], sim_cap["open"])
        valid_m = sim_cap["cur_logits"] > (HD.NEG / 2.0)
        decomp_diff = float((recomp_lg[valid_m] - sim_cap["cur_logits"][valid_m]).abs().max().item())

        assert dhp_diff == 0.0, f"sim!=bridge 10s hist diff: {dhp_diff}"
        assert pctx_diff < 1e-5, f"sim!=bridge pair_ctx diff: {pctx_diff}"
        assert lg_diff < 1e-5, f"sim!=bridge logits diff: {lg_diff}"
        assert op_diff == 0, f"sim!=bridge legal mask diff: {op_diff}"
        assert decomp_diff < 1e-4, f"_ctx_logits != live logits_all diff: {decomp_diff}"
        assert sim_tgt == br_tgt == br_ord_tgt, f"sim!=bridge tgt diff: sim={sim_tgt} br={br_tgt} intended={br_ord_tgt}"
        assert br_ord_kind == O.ATTACK and sh_ord is not None, f"bridge order missing attack: {sh_ord}"
        return {
            "dhp_10s_max_diff": dhp_diff,
            "pair_ctx_max_diff": pctx_diff,
            "logits_max_diff": lg_diff,
            "decomp_max_diff": round(decomp_diff, 6),
            "legal_mask_diff": op_diff,
            "sim_tgt": sim_tgt,
            "bridge_tgt": br_tgt,
            "bridge_order": sh_ord,
            "passed": True,
        }
    finally:
        net.contextual_open = orig_ctx_flag


def verify_rl_grad_smoke(parent_ckpt: str, P, device: str = "cpu") -> Dict[str, Any]:
    """Astra Polish: Verify `log_q == log_pi_a` at init AND finite non-zero gradient from `rl_loss` ALONE."""
    net = TK.restore(parent_ckpt, device=device)[0]
    base_net = TK.restore(parent_ckpt, device=device)[0]
    for p in net.parameters():
        p.requires_grad_(False)
    ctx_params = [p for nm, p in net.named_parameters() if "ctx_mlp" in nm]
    for p in ctx_params:
        p.requires_grad_(True)

    specs = sample_twin_pair_specs(4, seed=778, held_out=False)
    for sp in specs:
        sp["map_name"] = "flat"
    grp = build_root_snapshots(specs, base_net, P, device, warmup_s=10, compile_step=False)
    assert len(grp["valid_pairs"]) >= 1
    b0 = grp["valid_indices"][0]
    rng_g = torch.Generator(device=device).manual_seed(12345)
    temp = 35.0
    res = rollout_single_decision(
        grp["snap"], [b0, b0, b0, b0], grp["enemy_scripts"], net, continuation_net=base_net,
        horizon_s=5, sample_temp=temp, eps_uniform=0.0, rng_gen=rng_g, greedy=False, compile_step=False,
    )
    cap = res["captured"]
    net.train()
    lg_all = _ctx_logits(net, cap["base_no_cb"], cap["cb_delta"], cap["pair_ctx"], cap["open"])
    log_pi_a = F.log_softmax(lg_all / temp, dim=-1).gather(1, cap["chosen_c"][:, None])[:, 0]
    logq_diff = float((log_pi_a.detach() - cap["log_q"]).abs().max().item())
    assert logq_diff < 1e-5, f"log_q != log_pi_a mismatch: {logq_diff}"

    # Synthetic non-zero zero-sum advantages to test rl_loss gradient flow ALONE
    fake_adv = torch.tensor([0.1, -0.1, 0.05, -0.05], device=device)
    rl_loss = -(temp * fake_adv * log_pi_a).mean()
    rl_loss.backward()
    g_w = float(net.ptr.ctx_mlp_out.weight.grad.abs().max().item())
    g_b = float(net.ptr.ctx_mlp_out.bias.grad.abs().max().item())
    assert math.isfinite(g_w) and g_w > 0.0 and math.isfinite(g_b) and g_b > 0.0, f"Bad rl_loss grad: {g_w}, {g_b}"
    return {"logq_diff": logq_diff, "grad_w_max": round(g_w, 6), "grad_b_max": round(g_b, 6), "passed": True}


def eval_extended_quiet(cand_net, P, device: str, n_quiet: int = 108, chunk: int = 32) -> Dict[str, Any]:
    """Astra Criterion 3 (Blocker 1, 2, 6 fixes):
      - Uses legal `paired` split (seed0=985_000_000 in [980M, 990M)) and exact `_is_quiet_spec('S_cb', s)`!
      - Requires EXACTLY `n_quiet` (108) unique evaluated quiet scenes (asserts completeness; rejects empty/partial!).
      - Counts PER-SCENE false positive ('at least one false attack on that scene'), NOT per-shooter denominator!
      - Evaluates BOTH legacy Side config AND candidate combat config (`contextual_open=True, reeval=True, calm=True`)."""
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import scenes_cb as CBS
    from net.tactic import stage3 as S3

    cand_net.eval()
    all_sp = CBS.set_specs(n_quiet * 2 + 24, 985_000_000, split="paired", limit=20)
    q_specs = [dict(s, limit=20) for s in all_sp if _is_quiet_spec("S_cb", s)][:n_quiet]
    assert len(q_specs) == n_quiet, f"Expected {n_quiet} quiet specs, got {len(q_specs)}"

    def _run_quiet_pass(combat_cfg: bool) -> Dict[str, Any]:
        n_scenes = 0
        n_false_scenes = 0
        ch = min(int(chunk), max(len(q_specs), 1))
        with CBS.ctx(), CH.chase_ctx(True):
            for ci in range(0, len(q_specs), ch):
                sub = q_specs[ci:ci + ch]
                done_b = [False] * len(sub)
                gp = [None]

                def make(sub=sub, done_b=done_b, gp=gp):
                    inf = EP.build_under("TEACH")
                    ld = LG.LT()
                    act = PN.NetPlayer(cand_net, greedy=True)

                    class QRec:
                        needs_input = True

                        def __call__(self, v):
                            nonlocal n_scenes, n_false_scenes
                            out = act(v)
                            head = HD.head_free(v.fx)
                            for b in range(v.fx.R):
                                if done_b[b] or not bool(head[b].any()):
                                    continue
                                done_b[b] = True
                                n_scenes += 1
                                any_att = False
                                for g in range(v.fx.G):
                                    if not bool(head[b, g]):
                                        continue
                                    if int(out["skill"][b, g].item()) == SC.ATTACK and int(out["target"][b, g].item()) >= 0:
                                        any_att = True
                                if any_att:
                                    n_false_scenes += 1
                            return out

                    gp[0] = (ld, QRec())
                    return inf

                def wcls(P_, gcfg, chain=None, **kw):
                    kw.pop("ii", None)
                    return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders={}, **kw)

                # In combat_cfg mode, patch TS.Side defaults briefly so G2 runs with contextual_open=True, reeval=True, calm=True
                orig_side_init = TS.Side.__init__
                if combat_cfg:
                    def _combat_init(self, *a, **kw):
                        kw["contextual_open"] = True
                        kw["shooter_reeval"] = True
                        kw["shooter_calm"] = True
                        return orig_side_init(self, *a, **kw)
                    TS.Side.__init__ = _combat_init
                try:
                    BA.play_tactic(
                        sub, make, P, device,
                        hygiene=True, chunk=len(sub), compile=False,
                        watch_cls=wcls, seeds=[985_500 + ci],
                        group_player=lambda gp=gp: gp[0],
                        battles=BA.scene_battles, enemy=BA.SceneEnemy,
                        full=False, by_limit=False,
                    )
                finally:
                    TS.Side.__init__ = orig_side_init

        assert n_scenes == n_quiet, f"Incomplete quiet evaluation (combat={combat_cfg}): evaluated {n_scenes}/{n_quiet} scenes!"
        ub95 = _clopper_pearson_upper(n_false_scenes, n_scenes, alpha=0.05)
        return {
            "false": n_false_scenes,
            "n": n_scenes,
            "rate": round(n_false_scenes / n_scenes, 5),
            "upper95": round(ub95, 5),
        }

    leg_q = _run_quiet_pass(combat_cfg=False)
    cmb_q = _run_quiet_pass(combat_cfg=True)
    return {"legacy_cfg": leg_q, "combat_cfg": cmb_q, "rate": max(leg_q["rate"], cmb_q["rate"])}


def run_three_way_exam(
    base_net,
    rl_net,
    P,
    device: str,
    *,
    n_pairs: int = 64,
    seed: int = 202612,
    horizon_s: int = 60,
    compile_step: Any = None,
) -> Dict[str, Any]:
    """Strict 3-Way Held-Out Control on `n_pairs` fresh counterfactual twin pairs (unseen units, map, script):
      - Base-1: `s4_cb2` as-shipped (`contextual_open=False`)
      - Base-2: `s4_cb2` + `contextual_open=True` + 0-init `ctx_mlp`
      - RL    : `s4_cb2` + `contextual_open=True` + trained `ctx_mlp`
    Evaluates BOTH:
      (A) Single-decision action-value oracle (exact causal counterfactual flip test, Criterion 2)
      (B) Closed-loop full 60s rollout (all 3 policies with their real production settings, Criterion 1)."""
    t0 = time.time()
    base_net.eval()
    rl_net.eval()

    # Collect per-pair results across deterministic candidate chunks until EXACTLY `n_pairs` valid held-out pairs!
    oracle_pairs = []
    cl_pairs = []
    cand_chunk = max(64, int(n_pairs * 1.5))

    for ch_i in range(12):
        if len(oracle_pairs) >= n_pairs:
            break
        specs = sample_twin_pair_specs(cand_chunk, seed=seed + ch_i * 1009, held_out=True)
        groups = build_root_snapshots_multi_map(specs, base_net, P, device, warmup_s=10, compile_step=compile_step)

        for grp in groups:
            vp = grp["valid_pairs"]
            if not vp:
                continue
            rem = n_pairs - len(oracle_pairs)
            if rem <= 0:
                break
            take_pairs = vp[:rem]
            idxs = []
            for p_idx in take_pairs:
                idxs.extend([2 * p_idx, 2 * p_idx + 1])

            snap = grp["snap"]
            en_sc = grp["enemy_scripts"]
            ep_s = [grp["ep_slots"][i] for i in idxs]
            ef_s = [grp["ef_slots"][i] for i in idxs]

            # 1. Action-value oracle: roll out BOTH actions (`keep=E_prio` and `switch=E_flank`) with strict delivery assert!
            res_keep = rollout_single_decision(
                snap, idxs, en_sc, base_net, continuation_net=base_net,
                horizon_s=horizon_s, forced_slots=ep_s, require_forced_delivery=True, compile_step=compile_step,
            )
            res_sw = rollout_single_decision(
                snap, idxs, en_sc, base_net, continuation_net=base_net,
                horizon_s=horizon_s, forced_slots=ef_s, require_forced_delivery=True, compile_step=compile_step,
            )
            # Also query greedy picks at t_root for Base-1 (contextual_open=False), Base-2 (open, base_net), RL (open, rl_net)
            def _greedy_root_pick(net_p, ctx_open: bool) -> Tuple[List[int], List[int]]:
                st_q, ctrl_q = snap.gather(idxs)
                rdp = RootDecisionPlayer(net_p, greedy=True, target_sec=float(ctrl_q.sec))
                ctrl_q.wrap.rplayer = rdp
                ctrl_q.wrap.contextual_open = bool(ctx_open)
                ctrl_q.wrap.shooter_reeval = True
                ctrl_q.wrap.shooter_calm = True
                sim_step = sim_battle.stepper(st_q.device, compile=compile_step)
                en_fn = BR.make_enemy_fn([en_sc[i] for i in idxs])
                BR.step_second(st_q, ctrl_q, en_fn, sim_step, early_stop_ratio=0.0)
                tac_t = ctrl_q.tac.orders_of()["tgt"][:, 1].detach().cpu().tolist()
                del_t = ctrl_q.units.intended.target[:, 1].detach().cpu().tolist()
                return [int(x) for x in tac_t], [int(x) for x in del_t]

            b1_tac, b1_del = _greedy_root_pick(base_net, False)
            b2_tac, b2_del = _greedy_root_pick(base_net, True)
            rl_tac, rl_del = _greedy_root_pick(rl_net, True)

            # Roll out any other target chosen (if a policy picked a 3rd enemy slot) so EVERY greedy pick has exact R!
            extra_slots: Dict[Tuple[int, int], Tuple[float, float, bool, bool]] = {}
            extra_jobs = []
            for j, idx_b in enumerate(idxs):
                for tg in (b1_tac[j], b2_tac[j], rl_tac[j]):
                    if tg not in (ep_s[j], ef_s[j]) and tg >= 0 and (j, tg) not in extra_slots:
                        extra_slots[(j, tg)] = (0.0, 0.0, False, False)
                        extra_jobs.append((j, idx_b, tg))
            if extra_jobs:
                ej_idxs = [x[1] for x in extra_jobs]
                ej_tgts = [x[2] for x in extra_jobs]
                res_ex = rollout_single_decision(
                    snap, ej_idxs, en_sc, base_net, continuation_net=base_net,
                    horizon_s=horizon_s, forced_slots=ej_tgts, require_forced_delivery=True, compile_step=compile_step,
                )
                for ei, (j, _, tg) in enumerate(extra_jobs):
                    extra_slots[(j, tg)] = (
                        float(res_ex["R"][ei].item()),
                        float(res_ex["dF"][ei].item()),
                        bool(res_ex["finished"][ei].item()),
                        bool(res_ex["win"][ei].item()),
                    )

            def _val_of(j: int, tg: int) -> Tuple[float, float, bool, bool]:
                if tg == ep_s[j]:
                    return (float(res_keep["R"][j].item()), float(res_keep["dF"][j].item()),
                            bool(res_keep["finished"][j].item()), bool(res_keep["win"][j].item()))
                if tg == ef_s[j]:
                    return (float(res_sw["R"][j].item()), float(res_sw["dF"][j].item()),
                            bool(res_sw["finished"][j].item()), bool(res_sw["win"][j].item()))
                if (j, tg) in extra_slots:
                    return extra_slots[(j, tg)]
                raise AssertionError(f"Unmapped target slot {tg} at root index {j} (ep={ep_s[j]}, ef={ef_s[j]})")

            # 2. Closed-loop full rollouts for all 3 policies!
            cl_b1 = rollout_closed_loop(snap, idxs, en_sc, base_net, contextual_open=False, horizon_s=horizon_s, compile_step=compile_step)
            cl_b2 = rollout_closed_loop(snap, idxs, en_sc, base_net, contextual_open=True, horizon_s=horizon_s, compile_step=compile_step)
            cl_rl = rollout_closed_loop(snap, idxs, en_sc, rl_net, contextual_open=True, horizon_s=horizon_s, compile_step=compile_step)

            for pi in range(len(take_pairs)):
                jA, jB = 2 * pi, 2 * pi + 1
                r_kA, df_kA = float(res_keep["R"][jA].item()), float(res_keep["dF"][jA].item())
                r_sA, df_sA = float(res_sw["R"][jA].item()), float(res_sw["dF"][jA].item())
                r_kB, df_kB = float(res_keep["R"][jB].item()), float(res_keep["dF"][jB].item())
                r_sB, df_sB = float(res_sw["R"][jB].item()), float(res_sw["dF"][jB].item())

                no_tie_A = abs(r_kA - r_sA) > 1e-6
                no_tie_B = abs(r_kB - r_sB) > 1e-6
                bestA = ep_s[jA] if r_kA > r_sA else ef_s[jA]
                bestB = ep_s[jB] if r_kB > r_sB else ef_s[jB]
                gapA = abs(df_kA - df_sA)
                gapB = abs(df_kB - df_sB)
                strong_flip = no_tie_A and no_tie_B and (bestA != bestB) and (gapA >= 0.03) and (gapB >= 0.03)

                v_b1A, v_b1B = _val_of(jA, b1_tac[jA]), _val_of(jB, b1_tac[jB])
                v_b2A, v_b2B = _val_of(jA, b2_tac[jA]), _val_of(jB, b2_tac[jB])
                v_rlA, v_rlB = _val_of(jA, rl_tac[jA]), _val_of(jB, rl_tac[jB])

                oracle_pairs.append({
                    "pair_idx": len(oracle_pairs),
                    "map": grp["map_name"],
                    "strong_flip": strong_flip,
                    "gapA": round(gapA, 4),
                    "gapB": round(gapB, 4),
                    "bestA_is_sw": bestA == ef_s[jA],
                    "bestB_is_sw": bestB == ef_s[jB],
                    "b1_R": 0.5 * (v_b1A[0] + v_b1B[0]),
                    "b2_R": 0.5 * (v_b2A[0] + v_b2B[0]),
                    "rl_R": 0.5 * (v_rlA[0] + v_rlB[0]),
                    "b1_hit_both": (b1_tac[jA] == bestA) and (b1_tac[jB] == bestB),
                    "b2_hit_both": (b2_tac[jA] == bestA) and (b2_tac[jB] == bestB),
                    "rl_hit_both": (rl_tac[jA] == bestA) and (rl_tac[jB] == bestB),
                    "rl_sw_A": rl_tac[jA] == ef_s[jA],
                    "rl_sw_B": rl_tac[jB] == ef_s[jB],
                    "b2_sw_A": b2_tac[jA] == ef_s[jA],
                    "b2_sw_B": b2_tac[jB] == ef_s[jB],
                    "rl_del_match": (rl_tac[jA] == rl_del[jA]) and (rl_tac[jB] == rl_del[jB]),
                    "rl_fin": [v_rlA[2], v_rlB[2]],
                    "rl_win": [v_rlA[3], v_rlB[3]],
                    "b2_fin": [v_b2A[2], v_b2B[2]],
                    "b2_win": [v_b2A[3], v_b2B[3]],
                })
                cl_pairs.append({
                    "b1_R": 0.5 * (float(cl_b1["R"][jA].item()) + float(cl_b1["R"][jB].item())),
                    "b2_R": 0.5 * (float(cl_b2["R"][jA].item()) + float(cl_b2["R"][jB].item())),
                    "rl_R": 0.5 * (float(cl_rl["R"][jA].item()) + float(cl_rl["R"][jB].item())),
                    "rl_req_sw": int(cl_rl["req_switches"][jA].item() + cl_rl["req_switches"][jB].item()),
                    "rl_del_sw": int(cl_rl["del_switches"][jA].item() + cl_rl["del_switches"][jB].item()),
                    "b2_req_sw": int(cl_b2["req_switches"][jA].item() + cl_b2["req_switches"][jB].item()),
                    "rl_fin": [bool(cl_rl["finished"][jA].item()), bool(cl_rl["finished"][jB].item())],
                    "rl_win": [bool(cl_rl["win"][jA].item()), bool(cl_rl["win"][jB].item())],
                    "b2_fin": [bool(cl_b2["finished"][jA].item()), bool(cl_b2["finished"][jB].item())],
                    "b2_win": [bool(cl_b2["win"][jA].item()), bool(cl_b2["win"][jB].item())],
                })
            print(f"  [exam ch{ch_i}] +{len(take_pairs)} -> {len(oracle_pairs)}/{n_pairs} pairs ({time.time() - t0:.1f}s)", flush=True)

    np_tot = len(oracle_pairs)
    assert np_tot == n_pairs, f"Held-out exam got only {np_tot}/{n_pairs} valid pairs — increase oversampling!"
    strong = [p for p in oracle_pairs if p["strong_flip"]]
    n_strong = len(strong)
    rl_both_strong = sum(1 for p in strong if p["rl_hit_both"])
    b2_both_strong = sum(1 for p in strong if p["b2_hit_both"])
    b1_both_strong = sum(1 for p in strong if p["b1_hit_both"])
    rl_flip_rate = rl_both_strong / max(n_strong, 1)
    b2_flip_rate = b2_both_strong / max(n_strong, 1)
    b1_flip_rate = b1_both_strong / max(n_strong, 1)

    # Bootstrap CIs over independent twin pairs (BOTH oracle and closed-loop!)
    or_vs_b1 = _paired_bootstrap_ci([p["rl_R"] - p["b1_R"] for p in oracle_pairs])
    or_vs_b2 = _paired_bootstrap_ci([p["rl_R"] - p["b2_R"] for p in oracle_pairs])
    b2_vs_b1_or = _paired_bootstrap_ci([p["b2_R"] - p["b1_R"] for p in oracle_pairs])

    cl_vs_b1 = _paired_bootstrap_ci([p["rl_R"] - p["b1_R"] for p in cl_pairs])
    cl_vs_b2 = _paired_bootstrap_ci([p["rl_R"] - p["b2_R"] for p in cl_pairs])
    b2_vs_b1_cl = _paired_bootstrap_ci([p["b2_R"] - p["b1_R"] for p in cl_pairs])

    # Finished-battle win rates & unfinished shares (separate per Astra Criterion 1)
    def _fin_stats(plist, key_fin, key_win):
        fins = [f for p in plist for f in p[key_fin]]
        wins = [w for p in plist for w in p[key_win]]
        nf = sum(1 for f in fins if f)
        nw = sum(1 for f, w in zip(fins, wins) if f and w)
        return {
            "finished": nf,
            "unfinished": len(fins) - nf,
            "total_roots": len(fins),
            "win_among_finished": round(nw / max(nf, 1), 4) if nf > 0 else None,
        }

    del_match_rate = sum(1 for p in oracle_pairs if p["rl_del_match"]) / max(np_tot, 1)
    gate_combat_or = (or_vs_b1["mean"] > 0.0) and (or_vs_b2["lo95"] > 0.0)
    gate_combat_cl = (cl_vs_b1["mean"] > 0.0) and (cl_vs_b2["lo95"] > 0.0)
    gate_flip = (n_strong >= 20) and (rl_flip_rate >= 0.70) and ((rl_flip_rate - b2_flip_rate) >= 0.15)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "n_pairs": np_tot,
        "oracle": {
            "base1_R": round(sum(p["b1_R"] for p in oracle_pairs) / max(np_tot, 1), 5),
            "base2_R": round(sum(p["b2_R"] for p in oracle_pairs) / max(np_tot, 1), 5),
            "rl_R": round(sum(p["rl_R"] for p in oracle_pairs) / max(np_tot, 1), 5),
            "dR_rl_vs_b1": or_vs_b1,
            "dR_rl_vs_b2": or_vs_b2,
            "dR_b2_vs_b1": b2_vs_b1_or,
            "rl_sw_rate_A": round(sum(1 for p in oracle_pairs if p["rl_sw_A"]) / max(np_tot, 1), 4),
            "rl_sw_rate_B": round(sum(1 for p in oracle_pairs if p["rl_sw_B"]) / max(np_tot, 1), 4),
            "b2_sw_rate_A": round(sum(1 for p in oracle_pairs if p["b2_sw_A"]) / max(np_tot, 1), 4),
            "b2_sw_rate_B": round(sum(1 for p in oracle_pairs if p["b2_sw_B"]) / max(np_tot, 1), 4),
            "rl_delivery_match": round(del_match_rate, 4),
            "rl_finished": _fin_stats(oracle_pairs, "rl_fin", "rl_win"),
            "b2_finished": _fin_stats(oracle_pairs, "b2_fin", "b2_win"),
        },
        "counterfactual_flip": {
            "n_strong": n_strong,
            "b1_both": f"{b1_both_strong}/{n_strong}",
            "b2_both": f"{b2_both_strong}/{n_strong}",
            "rl_both": f"{rl_both_strong}/{n_strong}",
            "b1_rate": round(b1_flip_rate, 4),
            "b2_rate": round(b2_flip_rate, 4),
            "rl_rate": round(rl_flip_rate, 4),
            "gain_vs_b2_pp": round((rl_flip_rate - b2_flip_rate) * 100.0, 2),
        },
        "closed_loop": {
            "base1_R": round(sum(p["b1_R"] for p in cl_pairs) / max(np_tot, 1), 5),
            "base2_R": round(sum(p["b2_R"] for p in cl_pairs) / max(np_tot, 1), 5),
            "rl_R": round(sum(p["rl_R"] for p in cl_pairs) / max(np_tot, 1), 5),
            "dR_rl_vs_b1": cl_vs_b1,
            "dR_rl_vs_b2": cl_vs_b2,
            "dR_b2_vs_b1": b2_vs_b1_cl,
            "rl_req_switches": sum(p["rl_req_sw"] for p in cl_pairs),
            "rl_del_switches": sum(p["rl_del_sw"] for p in cl_pairs),
            "b2_req_switches": sum(p["b2_req_sw"] for p in cl_pairs),
            "rl_finished": _fin_stats(cl_pairs, "rl_fin", "rl_win"),
            "b2_finished": _fin_stats(cl_pairs, "b2_fin", "b2_win"),
        },
        "gates": {
            "combat_oracle": gate_combat_or,
            "combat_closed_loop": gate_combat_cl,
            "counterfactual_flip": gate_flip,
        },
    }


def _pad_cat_buffers(bufs: List[Dict[str, torch.Tensor]], device: str) -> Dict[str, torch.Tensor]:
    """Concatenate exact-action root buffers with potentially varying K across batches."""
    assert len(bufs) > 0, "Empty exact-action buffer list"
    max_k = max(int(b["open"].shape[1]) for b in bufs)
    M_tot = sum(int(b["open"].shape[0]) for b in bufs)
    base_nc = torch.full((M_tot, 1 + max_k), HD.NEG, dtype=torch.float32, device=device)
    base_lg = torch.full((M_tot, 1 + max_k), HD.NEG, dtype=torch.float32, device=device)
    cb_d = torch.zeros((M_tot, max_k), dtype=torch.float32, device=device)
    pctx = torch.zeros((M_tot, max_k, HD.CTX_PAIR_DIM), dtype=torch.float32, device=device)
    opn = torch.zeros((M_tot, max_k), dtype=torch.bool, device=device)
    slot = torch.full((M_tot, max_k), -1, dtype=torch.long, device=device)
    R_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.float32, device=device)
    dF_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.float32, device=device)
    val_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.bool, device=device)
    ep_s = torch.full((M_tot,), -1, dtype=torch.long, device=device)
    ef_s = torch.full((M_tot,), -1, dtype=torch.long, device=device)

    pos = 0
    for b in bufs:
        m = int(b["open"].shape[0])
        k = int(b["open"].shape[1])
        base_nc[pos:pos + m, :1 + k] = b["base_no_cb"].to(device)
        base_lg[pos:pos + m, :1 + k] = b["base_logits"].to(device)
        cb_d[pos:pos + m, :k] = b["cb_delta"].to(device)
        pctx[pos:pos + m, :k] = b["pair_ctx"].to(device)
        opn[pos:pos + m, :k] = b["open"].to(device)
        slot[pos:pos + m, :k] = b["slot"].to(device)
        R_mat[pos:pos + m, :1 + k] = b["R_mat"].to(device)
        dF_mat[pos:pos + m, :1 + k] = b["dF_mat"].to(device)
        val_mat[pos:pos + m, :1 + k] = b["val_mat"].to(device)
        ep_s[pos:pos + m] = b["ep_slots"].to(device)
        ef_s[pos:pos + m] = b["ef_slots"].to(device)
        pos += m
    return {
        "base_no_cb": base_nc,
        "base_logits": base_lg,
        "cb_delta": cb_d,
        "pair_ctx": pctx,
        "open": opn,
        "slot": slot,
        "R_mat": R_mat,
        "dF_mat": dF_mat,
        "val_mat": val_mat,
        "ep_slots": ep_s,
        "ef_slots": ef_s,
    }


def collect_exact_action_buffer(
    base_net,
    cont_net,
    P,
    device: str,
    *,
    n_batches: int,
    pairs_per_batch: int,
    seed0: int,
    horizon_s: int = 70,
    max_rollout_batch: int = 192,
    tag: str = "R1",
) -> Dict[str, torch.Tensor]:
    """Zero-teacher-label, Zero-Variance Exact All-Actions CRN Experience Collector:
    For each fresh counterfactual root `s` (strictly on TRAIN_MAPS / TRAIN_UNITS / TRAIN_SCRIPTS),
    evaluates EVERY unique legal open target `a in Open(s)` EXACTLY ONCE under identical CRN `BATTLE_ID`,
    producing exact outcome vector `R(s, a)` with zero duplicate rollouts and zero sampling variance!"""
    base_net.eval()
    cont_net.eval()
    bufs = []
    for bi in range(n_batches):
        t_b = time.time()
        specs = sample_twin_pair_specs(int(pairs_per_batch * 1.9) + 6, seed=seed0 + bi * 31, held_out=False)
        map_bi = TRAIN_MAPS[bi % len(TRAIN_MAPS)]
        for sp in specs:
            sp["map_name"] = map_bi
        grp = build_root_snapshots(specs, base_net, P, device, warmup_s=10, compile_step=False)
        vp = grp["valid_pairs"][:pairs_per_batch]
        if len(vp) < 2:
            print(f"  [{tag} b{bi:02d}] skipped (only {len(vp)} valid pairs)", flush=True)
            continue
        root_idxs = []
        for p_idx in vp:
            root_idxs.extend([2 * p_idx, 2 * p_idx + 1])
        M = len(root_idxs)

        # 1-second probe to capture exact root features, base_no_cb, cb_delta, pair_ctx, and ALL legal open slots
        probe = rollout_single_decision(
            grp["snap"], root_idxs, grp["enemy_scripts"], base_net, continuation_net=base_net,
            horizon_s=1, greedy=True, compile_step=False,
        )
        cap = probe["captured"]
        K = int(cap["open"].shape[1])

        jobs: List[Tuple[int, int, int, int]] = []  # (snap_idx, forced_slot, m_local, k_col)
        for m, r_idx in enumerate(root_idxs):
            if not bool(cap["head"][m].item()):
                continue
            for k_col in cap["open"][m].nonzero()[:, 0].tolist():
                sl_k = int(cap["slot"][m, k_col].item())
                if sl_k >= 0:
                    jobs.append((r_idx, sl_k, m, int(k_col)))

        R_mat = torch.zeros((M, 1 + K), dtype=torch.float32, device=device)
        dF_mat = torch.zeros((M, 1 + K), dtype=torch.float32, device=device)
        val_mat = torch.zeros((M, 1 + K), dtype=torch.bool, device=device)

        # Roll out EVERY unique open action across all roots in GPU chunks
        for ci in range(0, len(jobs), max_rollout_batch):
            sub_j = jobs[ci:ci + max_rollout_batch]
            b_idxs = [x[0] for x in sub_j]
            f_slots = [x[1] for x in sub_j]
            res = rollout_single_decision(
                grp["snap"], b_idxs, grp["enemy_scripts"], cont_net, continuation_net=cont_net,
                horizon_s=horizon_s, forced_slots=f_slots, require_forced_delivery=False,
                greedy=True, compile_step=False,
            )
            for ji, (_, f_sl, m_loc, k_col) in enumerate(sub_j):
                # Only trust outcomes where forced action was genuinely delivered as ATTACK to f_sl
                if int(res["delivered_tgt"][ji].item()) == f_sl and int(res["delivered_kind"][ji].item()) == O.ATTACK:
                    R_mat[m_loc, 1 + k_col] = res["R"][ji]
                    dF_mat[m_loc, 1 + k_col] = res["dF"][ji]
                    val_mat[m_loc, 1 + k_col] = True

        # Diagnostics on collected experience (never used in loss!)
        ep_t = torch.tensor([grp["ep_slots"][i] for i in root_idxs], dtype=torch.long, device=device)
        ef_t = torch.tensor([grp["ef_slots"][i] for i in root_idxs], dtype=torch.long, device=device)
        r_max = R_mat.masked_fill(~val_mat, -1e9).amax(dim=-1)
        r_min = R_mat.masked_fill(~val_mat, 1e9).amin(dim=-1)
        has2 = val_mat.sum(dim=-1) >= 2
        spr = torch.where(has2, r_max - r_min, torch.zeros_like(r_max))

        bufs.append({
            "base_no_cb": cap["base_no_cb"].detach().cpu(),
            "base_logits": cap["base_logits"].detach().cpu(),
            "cb_delta": cap["cb_delta"].detach().cpu(),
            "pair_ctx": cap["pair_ctx"].detach().cpu(),
            "open": cap["open"].detach().cpu(),
            "slot": cap["slot"].detach().cpu(),
            "R_mat": R_mat.detach().cpu(),
            "dF_mat": dF_mat.detach().cpu(),
            "val_mat": val_mat.detach().cpu(),
            "ep_slots": ep_t.detach().cpu(),
            "ef_slots": ef_t.detach().cpu(),
        })
        print(
            f"  [{tag} b{bi:02d}] {map_bi:13s} pairs={len(vp):2d} roots={M:2d} branches={len(jobs):3d} "
            f"spr={float(spr.mean().item()):.4f} ({time.time() - t_b:.1f}s)",
            flush=True,
        )
    return _pad_cat_buffers(bufs, device=device)


def _eval_exact_buffer(net, buf: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Diagnostic-only greedy evaluation on a collected exact-action buffer (train or internal val)."""
    with torch.no_grad():
        net.eval()
        val_m = buf["val_mat"]
        lg_base = buf["base_logits"].masked_fill(~val_m, HD.NEG)
        lg_cur = _ctx_logits(net, buf["base_no_cb"], buf["cb_delta"], buf["pair_ctx"], buf["open"]).masked_fill(~val_m, HD.NEG)
        pick_b = lg_base.argmax(dim=-1)
        pick_c = lg_cur.argmax(dim=-1)
        R_b = buf["R_mat"].gather(1, pick_b[:, None])[:, 0]
        R_c = buf["R_mat"].gather(1, pick_c[:, None])[:, 0]
        dR = float((R_c - R_b).mean().item())
        pick_sl = buf["slot"].gather(1, (pick_c - 1).clamp(min=0)[:, None])[:, 0]
        ef = buf["ef_slots"]
        swA = float((pick_sl[0::2] == ef[0::2]).float().mean().item())
        swB = float((pick_sl[1::2] == ef[1::2]).float().mean().item())
        # Count strong-flip pairs inside this buffer
        M = int(val_m.shape[0])
        n_strong, n_hit = 0, 0
        for p in range(M // 2):
            iA, iB = 2 * p, 2 * p + 1
            epA, efA = int(buf["ep_slots"][iA].item()), int(buf["ef_slots"][iA].item())
            epB, efB = int(buf["ep_slots"][iB].item()), int(buf["ef_slots"][iB].item())
            rA_ep = (buf["slot"][iA] == epA).nonzero()[:, 0]
            rA_ef = (buf["slot"][iA] == efA).nonzero()[:, 0]
            rB_ep = (buf["slot"][iB] == epB).nonzero()[:, 0]
            rB_ef = (buf["slot"][iB] == efB).nonzero()[:, 0]
            if len(rA_ep) == 0 or len(rA_ef) == 0 or len(rB_ep) == 0 or len(rB_ef) == 0:
                continue
            cA_k, cA_s = 1 + int(rA_ep[0].item()), 1 + int(rA_ef[0].item())
            cB_k, cB_s = 1 + int(rB_ep[0].item()), 1 + int(rB_ef[0].item())
            if not (bool(val_m[iA, cA_k]) and bool(val_m[iA, cA_s]) and bool(val_m[iB, cB_k]) and bool(val_m[iB, cB_s])):
                continue
            rkA, rsA = float(buf["R_mat"][iA, cA_k].item()), float(buf["R_mat"][iA, cA_s].item())
            rkB, rsB = float(buf["R_mat"][iB, cB_k].item()), float(buf["R_mat"][iB, cB_s].item())
            dfkA, dfsA = float(buf["dF_mat"][iA, cA_k].item()), float(buf["dF_mat"][iA, cA_s].item())
            dfkB, dfsB = float(buf["dF_mat"][iB, cB_k].item()), float(buf["dF_mat"][iB, cB_s].item())
            bA = epA if rkA > rsA else efA
            bB = epB if rkB > rsB else efB
            if abs(rkA - rsA) > 1e-6 and abs(rkB - rsB) > 1e-6 and (bA != bB) and abs(dfkA - dfsA) >= 0.03 and abs(dfkB - dfsB) >= 0.03:
                n_strong += 1
                if int(pick_sl[iA].item()) == bA and int(pick_sl[iB].item()) == bB:
                    n_hit += 1
        return {
            "dR": round(dR, 5),
            "swA": round(swA, 3),
            "swB": round(swB, 3),
            "flip_n": n_strong,
            "flip_hit": n_hit,
            "flip_rate": round(n_hit / max(n_strong, 1), 3),
        }


def optimize_exact_crn_pg(
    net,
    ctx_params: List[torch.nn.Parameter],
    train_buf: Dict[str, torch.Tensor],
    val_buf: Dict[str, torch.Tensor],
    kl_cache: Dict[str, torch.Tensor],
    *,
    steps: int = 320,
    lr: float = 8.0e-3,
    beta_R: float = 0.005,
    beta_kl: float = 0.20,
    beta_quiet: float = 1.50,
    deadzone_r: float = 0.003,
    tag: str = "OPT-R1",
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Zero-Variance, Zero-Vanishing-Gradient MPO / Boltzmann-Target Exact CRN-PG on `ctx_mlp` (ZERO teacher labels!).
    Computes pure experience-driven Boltzmann target `q*(a|s) = softmax((R(s,a) - R_max)/beta_R)` from exact CRN
    battle outcomes `R(s, a)` across ALL unique open targets, weighted by `((spread - deadzone)/0.01).clamp(0, 4)`
    (flat roots get weight 0, NO std division!). Minimizing `-sum q* log pi_theta` at combat temperature `T=1.0`
    has gradient `w_s * (pi_theta - q*)`, which NEVER vanishes even across `s4_cb2`'s +38..+68 logit gap!
    Selects best checkpoint strictly on internal train-distribution `val_buf` (NEVER touches held-out exam!)."""
    opt = torch.optim.AdamW(ctx_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    val_m = train_buf["val_mat"]
    R_mat = train_buf["R_mat"]
    r_max = R_mat.masked_fill(~val_m, -1e9).amax(dim=-1)
    r_min = R_mat.masked_fill(~val_m, 1e9).amin(dim=-1)
    n_val = val_m.sum(dim=-1)
    spread = torch.where(n_val >= 2, r_max - r_min, torch.zeros_like(r_max))
    w_root = ((spread - deadzone_r) / 0.01).clamp(min=0.0, max=4.0) * (n_val >= 2).float()
    w_sum = w_root.sum().clamp(min=1e-6)
    # Pure experience-driven Boltzmann target distribution over ALL legal open actions (zero teacher labels!)
    r_shift = (R_mat - r_max[:, None]).masked_fill(~val_m, -1e9)
    q_star = F.softmax(r_shift / float(beta_R), dim=-1) * val_m.float()
    q_star = q_star / q_star.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    kl_blg = kl_cache["base_logits"]
    kl_nc = kl_cache["base_no_cb"]
    kl_cb = kl_cache["cb_delta"]
    kl_pctx = kl_cache["pair_ctx"]
    kl_op = kl_cache["open"]
    kl_q_mask = kl_cache["is_quiet"]
    with torch.no_grad():
        kl_p0 = F.softmax(kl_blg, dim=-1)
        q_p0_att = 1.0 - kl_p0[kl_q_mask, 0]
        # Augment positive KL scenes with simulated `is_prev_tgt=1, prev_is_hp=1` on s4_cb2's chosen target
        # so `ctx_mlp` can NEVER hack `is_prev_tgt` as a shortcut to disable `cb_damp` outside `kl_cache`!
        kl_p_mask = ~kl_q_mask
        kl_pctx_prev = kl_pctx[kl_p_mask].clone()
        top_c = kl_blg[kl_p_mask].argmax(dim=-1)  # [Mp] (0=null, 1+k=row k)
        has_att_p = top_c > 0
        if bool(has_att_p.any()):
            rows_p = torch.arange(kl_pctx_prev.shape[0], device=kl_pctx.device)[has_att_p]
            cols_p = (top_c[has_att_p] - 1).clamp(min=0)
            kl_pctx_prev[rows_p, cols_p, 13] = 1.0
            kl_pctx_prev[rows_p, :, 16] = 1.0
        kl_p0_prev = kl_p0[kl_p_mask]
        kl_nc_prev = kl_nc[kl_p_mask]
        kl_cb_prev = kl_cb[kl_p_mask]
        kl_op_prev = kl_op[kl_p_mask]

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "ctx_mlp" in k}
    history = []

    for st_i in range(steps):
        net.train()
        opt.zero_grad(set_to_none=True)

        lg = _ctx_logits(net, train_buf["base_no_cb"], train_buf["cb_delta"], train_buf["pair_ctx"], train_buf["open"])
        lg = lg.masked_fill(~val_m, HD.NEG)
        log_pi = F.log_softmax(lg, dim=-1)
        ce_root = -(q_star * log_pi.masked_fill(~val_m, 0.0)).sum(dim=-1)
        rl_loss = (w_root * ce_root).sum() / w_sum

        kl_new = _ctx_logits(net, kl_nc, kl_cb, kl_pctx, kl_op)
        kl_loss_raw = F.kl_div(F.log_softmax(kl_new, dim=-1), kl_p0, reduction="batchmean")
        kl_new_prev = _ctx_logits(net, kl_nc_prev, kl_cb_prev, kl_pctx_prev, kl_op_prev)
        kl_loss_prev = F.kl_div(F.log_softmax(kl_new_prev, dim=-1), kl_p0_prev, reduction="batchmean")
        # Direct zero-residual anchor on calm old-drill ticks (keeps cb_damp ~ 1.0 & ctx_delta ~ 0.0 off-crisis!)
        ptr_m = net.ptr
        ctx_kl_out = ptr_m.ctx_mlp_out(F.relu(ptr_m.ctx_mlp2(F.relu(ptr_m.ctx_mlp1(kl_pctx)))))
        ctx_kl_l2 = (ctx_kl_out ** 2).mean()
        kl_loss_total = kl_loss_raw + 0.5 * kl_loss_prev + 0.02 * ctx_kl_l2
        q_pt_att = 1.0 - F.softmax(kl_new[kl_q_mask], dim=-1)[:, 0]
        quiet_pen = (q_pt_att - q_p0_att).clamp(min=0.0).mean()

        total_loss = rl_loss + beta_kl * kl_loss_total + beta_quiet * quiet_pen
        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(ctx_params, 2.0).item())
        opt.step()
        sched.step()

        if (st_i + 1) % 40 == 0 or st_i == 0 or st_i == steps - 1:
            tr_ev = _eval_exact_buffer(net, train_buf)
            va_ev = _eval_exact_buffer(net, val_buf)
            kl_v = float(kl_loss_raw.item())
            qp_v = float(quiet_pen.item())
            w_out = float(net.ptr.ctx_mlp_out.weight.abs().max().item())
            row = {
                "step": st_i + 1,
                "rl_loss": round(float(rl_loss.item()), 5),
                "kl_loss": round(kl_v, 5),
                "quiet_pen": round(qp_v, 5),
                "grad_norm": round(grad_norm, 4),
                "tr_dR": tr_ev["dR"],
                "tr_swA": tr_ev["swA"],
                "tr_swB": tr_ev["swB"],
                "val_dR": va_ev["dR"],
                "val_swA": va_ev["swA"],
                "val_swB": va_ev["swB"],
                "val_flip": f"{va_ev['flip_hit']}/{va_ev['flip_n']}",
                "w_out": round(w_out, 4),
            }
            history.append(row)
            # Select best checkpoint strictly on internal val_buf when KL & quiet shield are clean
            if st_i >= 39 and kl_v <= 0.05 and qp_v <= 0.005:
                sc = va_ev["dR"] + 0.004 * va_ev["flip_rate"] - 0.05 * kl_v
                if sc > best_score:
                    best_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "ctx_mlp" in k}
            print(
                f"  [{tag} st {st_i + 1:3d}] rl={row['rl_loss']:.4f} tr_dR={tr_ev['dR']:+.4f} (swA={tr_ev['swA']:.2f} swB={tr_ev['swB']:.2f}) "
                f"val_dR={va_ev['dR']:+.4f} (swA={va_ev['swA']:.2f} swB={va_ev['swB']:.2f} flip={row['val_flip']}) "
                f"kl={kl_v:.5f} qpen={qp_v:.5f} w={w_out:.3f}",
                flush=True,
            )

    # Restore best internal-val checkpoint if found
    if best_score > -1e8:
        sd = net.state_dict()
        for k, v in best_state.items():
            sd[k].copy_(v.to(sd[k].device))
    return history, best_state


def train_crn_rloo(
    parent_ckpt: str,
    out_dir: Path,
    work_dir: Path,
    P,
    device: str,
    *,
    iters: int = 10,
    pairs_per_iter: int = 16,
    K: int = 4,
    horizon_s: int = 70,
    lr: float = 8.0e-3,
    sample_temp: float = 0.005,
    eps_uniform: float = 0.0,
    beta_kl: float = 0.20,
    beta_quiet: float = 1.50,
    deadzone_r: float = 0.003,
    exam_pairs: int = 64,
    chunk: int = 32,
    reuse_cache: bool = False,
) -> Dict[str, Any]:
    """Full Pilot 1 MPO/Boltzmann-Target Exact All-Actions CRN-PG training (Round 1 + Round 2 closed-loop)
    + 3-way held-out exam + parity + 108-scene extended quiet + full legacy 6-gate."""
    from net.tactic import train_cb2 as CB2T
    from net.tactic import train_tp1 as TP1T

    if out_dir.name in PROTECTED_DIRS:
        raise ValueError(f"Refusing to overwrite protected weights directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    base_net = TK.restore(parent_ckpt, device=device)[0]
    base_net.eval()
    for p in base_net.parameters():
        p.requires_grad_(False)

    net = TK.restore(parent_ckpt, device=device)[0]
    for p in net.parameters():
        p.requires_grad_(False)
    ctx_params = [p for nm, p in net.named_parameters() if "ctx_mlp" in nm]
    assert len(ctx_params) == 6, f"Expected 6 ctx_mlp params, got {len(ctx_params)}"
    for p in ctx_params:
        p.requires_grad_(True)

    cache_path = work_dir / "exact_r1_cache.pt"
    if reuse_cache and cache_path.exists():
        print(f"=== PILOT 1: LOADING CACHED KL + R1 BUFFERS FROM {cache_path} ===", flush=True)
        blob = torch.load(cache_path, map_location=device, weights_only=False)
        kl_cache = {k: v.to(device) for k, v in blob["kl_cache"].items()}
        train_buf_r1 = {k: v.to(device) for k, v in blob["train_buf_r1"].items()}
        val_buf = {k: v.to(device) for k, v in blob["val_buf"].items()}
    else:
        print("=== PILOT 1: COLLECTING OLD-DRILL KL ANCHOR CACHE ===", flush=True)
        t_kl = time.time()
        kl_cache = collect_kl_anchor_cache(base_net, P, device, n_per_suite=32, chunk=chunk)
        n_kl = int(kl_cache["base_logits"].shape[0])
        n_kl_q = int(kl_cache["is_quiet"].sum().item())
        print(f"  KL cache ready: M={n_kl} (quiet={n_kl_q}, pos={n_kl - n_kl_q}) in {time.time() - t_kl:.1f}s", flush=True)

        print(f"\n=== PILOT 1 ROUND 1: COLLECTING EXACT ALL-ACTIONS CRN BUFFER ({iters} train + 2 val batches x {pairs_per_iter} pairs, H={horizon_s}s) ===", flush=True)
        train_buf_r1 = collect_exact_action_buffer(
            base_net, base_net, P, device,
            n_batches=iters, pairs_per_batch=pairs_per_iter, seed0=5000, horizon_s=horizon_s, tag="R1-TR",
        )
        val_buf = collect_exact_action_buffer(
            base_net, base_net, P, device,
            n_batches=2, pairs_per_batch=pairs_per_iter, seed0=8800, horizon_s=horizon_s, tag="R1-VA",
        )
        torch.save({
            "kl_cache": {k: v.detach().cpu() for k, v in kl_cache.items()},
            "train_buf_r1": {k: v.detach().cpu() for k, v in train_buf_r1.items()},
            "val_buf": {k: v.detach().cpu() for k, v in val_buf.items()},
        }, cache_path)
        print(f"  Saved R1 exact buffer cache to {cache_path}", flush=True)

    beta_R = float(sample_temp) if float(sample_temp) <= 0.1 else 0.005
    print(f"\n=== PILOT 1 ROUND 1: MPO / BOLTZMANN-TARGET EXACT CRN-PG (320 steps, beta_R={beta_R}, lr={lr}) ===", flush=True)
    hist_r1, _ = optimize_exact_crn_pg(
        net, ctx_params, train_buf_r1, val_buf, kl_cache,
        steps=320, lr=lr, beta_R=beta_R, beta_kl=beta_kl, beta_quiet=beta_quiet, deadzone_r=deadzone_r, tag="OPT-R1",
    )

    # Round 2: Closed-loop consistency refinement (collect 4 fresh batches using frozen Round-1 policy as continuation!)
    net_r1 = copy.deepcopy(net).eval()
    for p in net_r1.parameters():
        p.requires_grad_(False)
    n_r2 = max(2, min(4, iters // 2))
    print(f"\n=== PILOT 1 ROUND 2: CLOSED-LOOP REFINEMENT ({n_r2} batches x {pairs_per_iter} pairs with R1 continuation) ===", flush=True)
    train_buf_r2 = collect_exact_action_buffer(
        base_net, net_r1, P, device,
        n_batches=n_r2, pairs_per_batch=pairs_per_iter, seed0=7200, horizon_s=horizon_s, tag="R2-TR",
    )
    train_buf_all = _pad_cat_buffers([train_buf_r1, train_buf_r2], device=device)
    hist_r2, _ = optimize_exact_crn_pg(
        net, ctx_params, train_buf_all, val_buf, kl_cache,
        steps=160, lr=lr * 0.4, beta_R=beta_R, beta_kl=beta_kl, beta_quiet=beta_quiet, deadzone_r=deadzone_r, tag="OPT-R2",
    )
    history = hist_r1 + hist_r2

    net.eval()
    net.contextual_open = True
    cand_pt = work_dir / "cand_rl_p1.pt"
    opt_dummy = torch.optim.AdamW(ctx_params, lr=lr)
    TP1T._save_ckpt(cand_pt, net, opt_dummy, CB2T.CB2_DRILL_NAMES + ["RL-P1"], init=parent_ckpt, contextual_open=True)
    (work_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # === 3-WAY HELD-OUT EXAM ===
    print(f"\n=== PILOT 1: 3-WAY HELD-OUT EXAM ({exam_pairs} pairs = {exam_pairs * 2} roots) ===", flush=True)
    ex3 = run_three_way_exam(base_net, net, P, device, n_pairs=exam_pairs, seed=202612, horizon_s=horizon_s, compile_step=False)
    print(f"  ORACLE     : Base1={ex3['oracle']['base1_R']:+.5f}  Base2={ex3['oracle']['base2_R']:+.5f}  RL={ex3['oracle']['rl_R']:+.5f}", flush=True)
    print(f"  OR dR vs B2: {ex3['oracle']['dR_rl_vs_b2']}  vs B1: {ex3['oracle']['dR_rl_vs_b1']}", flush=True)
    print(f"  FLIP       : {ex3['counterfactual_flip']}", flush=True)
    print(f"  CLOSED-LOOP: Base1={ex3['closed_loop']['base1_R']:+.5f}  Base2={ex3['closed_loop']['base2_R']:+.5f}  RL={ex3['closed_loop']['rl_R']:+.5f}", flush=True)
    print(f"  CL dR vs B2: {ex3['closed_loop']['dR_rl_vs_b2']}  vs B1: {ex3['closed_loop']['dR_rl_vs_b1']}", flush=True)
    print(f"  3-WAY GATES: {ex3['gates']}", flush=True)

    # === PARITY CHECK ===
    par = verify_sim_bridge_parity(net, P, device=device)
    print(f"  PARITY     : {par}", flush=True)

    # === EXTENDED INDEPENDENT QUIET SET (N >= 100) ===
    ext_q = eval_extended_quiet(net, P, device=device, n_quiet=108, chunk=chunk)
    print(f"  EXT QUIET  : {ext_q}", flush=True)

    # === FULL LEGACY 6-GATE RETENTION EXAM ===
    leg_rep = CB2T.run_full_exam(cand_pt, net, parent_ckpt, P, device=device, out_json=work_dir / "legacy_exam.json", chunk=chunk)

    accepted = bool(
        ex3["gates"]["combat_oracle"]
        and ex3["gates"]["combat_closed_loop"]
        and ex3["gates"]["counterfactual_flip"]
        and par["passed"]
        and leg_rep["accepted"]
        and ext_q["rate"] <= 0.03
    )
    report = {
        "accepted": accepted,
        "elapsed_s": round(time.time() - t_start, 1),
        "three_way": ex3,
        "parity": par,
        "extended_quiet": ext_q,
        "legacy_gates": leg_rep["gates"],
        "legacy_accepted": leg_rep["accepted"],
        "history_tail": history[-6:],
    }
    (work_dir / "pilot1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== PILOT 1 VERDICT: accepted={accepted} ({report['elapsed_s']}s) ===", flush=True)
    if accepted:
        shutil.copy2(cand_pt, out_dir / "final.pt")
        print(f"ACCEPTED! Saved weights to {out_dir / 'final.pt'}", flush=True)
    return report


def run_preflight(parent_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    from sim.params import load
    P = load()
    t0 = time.time()
    print("=== PILOT 1 PREFLIGHT ===", flush=True)
    zd = verify_zero_diff_p1(parent_ckpt, device="cpu")
    print(f"  1. zero_diff vs s4_cb2: {zd}", flush=True)
    fd = verify_forced_delivery_and_determinism(parent_ckpt, P, device=device)
    print(f"  2. forced delivery & CRN determinism: {fd}", flush=True)
    net = TK.restore(parent_ckpt, device=device)[0]
    par = verify_sim_bridge_parity(net, P, device=device)
    print(f"  3. sim == TacticChain parity: {par}", flush=True)
    gr = verify_rl_grad_smoke(parent_ckpt, P, device=device)
    print(f"  4. pure rl_loss grad & log_q smoke: {gr}", flush=True)
    kl_sm = collect_kl_anchor_cache(net, P, device=device, n_per_suite=8, chunk=16)
    print(f"  5. KL cache schema smoke: M={int(kl_sm['base_logits'].shape[0])} quiet={int(kl_sm['is_quiet'].sum())}", flush=True)
    eq_sm = eval_extended_quiet(net, P, device=device, n_quiet=16, chunk=16)
    print(f"  6. ext_quiet schema smoke (16): {eq_sm}", flush=True)
    print(f"=== PILOT 1 PREFLIGHT DONE ({time.time() - t0:.1f}s) ===", flush=True)
    return {"zero_diff": zd, "forced_delivery": fd, "parity": par, "grad_smoke": gr, "kl_M": int(kl_sm["base_logits"].shape[0]), "ext_quiet_smoke": eq_sm}


def main():
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "train", "exam"))
    ap.add_argument("--parent", default="weights/tactic/s4_cb2/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_rl_p1")
    ap.add_argument("--work", default="tmp/neon_fast/train_rl_p1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--pairs-per-iter", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--horizon-s", type=int, default=70)
    ap.add_argument("--lr", type=float, default=8.0e-3)
    ap.add_argument("--temp", type=float, default=0.005)
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--beta-kl", type=float, default=0.20)
    ap.add_argument("--beta-quiet", type=float, default=1.50)
    ap.add_argument("--exam-pairs", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight(args.parent, device=args.device)
        return

    P = load()
    if args.cmd == "train":
        rep = train_crn_rloo(
            args.parent, Path(args.out), Path(args.work), P, args.device,
            iters=args.iters, pairs_per_iter=args.pairs_per_iter, K=args.K,
            horizon_s=args.horizon_s, lr=args.lr, sample_temp=args.temp,
            eps_uniform=args.eps, beta_kl=args.beta_kl, beta_quiet=args.beta_quiet,
            exam_pairs=args.exam_pairs, chunk=args.chunk, reuse_cache=args.reuse_cache,
        )
        if not rep["accepted"]:
            sys.exit(2)
    elif args.cmd == "exam":
        base_net = TK.restore(args.parent, device=args.device)[0]
        rl_net = TK.restore(str(Path(args.out) / "final.pt"), device=args.device)[0]
        ex3 = run_three_way_exam(base_net, rl_net, P, args.device, n_pairs=args.exam_pairs, seed=202612, horizon_s=args.horizon_s)
        print(json.dumps(ex3, indent=2), flush=True)


if __name__ == "__main__":
    main()
