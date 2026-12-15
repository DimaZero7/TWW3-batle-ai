"""Hybrid-Op-v1 Trainer: Multi-Group `OperativeNet` School (DAgger) -> Free PPO on Whole Stage-4 Battles.

Implements the 05.12.2026 Hybrid Course ("beginning player with a teacher -> learns to play freely by PPO"):
  - True multi-group `OperativeNet` (`operative_v1`, G=40, dynamically builds 5-9 live groups without scripted 1-blob)
  - Modern `s4_rl_p3` TacticNet across ALL active groups + `SC.Unit + reissue.Gate` (`HybridTacticEngine`)
  - Anti-AI-god human constraints built into both training and WH3 inference:
      * Human Attention Cap: `max_changes=3` active group changes per 15s tick (cyclic `g_order`, per-battle budget)
      * Exact categorical KL anchor to `school.pt` on visited autoregressive prefixes (`exact_kl_to_ref`, FP32)
      * Choice-normalized entropy (`ent_sum / n_choices`) so entropy never rewards spawning extra moves/groups
      * Anti-twitch shaping (`-0.015 * reforms - 0.004 * far_moves`)
      * Proper `last_value = critic(inp_last)` bootstrap on unfinished `H=240s` rollouts (no zero-truncation bug!)

Commands:
  preflight : CPU/GPU verification of all 5 Astra blockers (replay Δlp=0, self-KL=0, max_changes<=3,
              sim == HybridChain WH3 parity, BattlePlan handoff, teacher 20v20 smoke).
  bench     : Measure 1 full RTX rollout+update wall-clock & peak VRAM to calibrate Phase 1 & Phase 2 budget.
  school    : Phase 1 ("School" DAgger + Critic pre-train) -> saves `weights/operative/hybrid_v1_school/final.pt`.
  ppo       : Phase 2 (Critic warmup + Unfrozen Free PPO with exact categorical KL to school + held-out exam)
              -> saves `weights/operative/hybrid_v1/final.pt`.
  eval      : Compare `o2_positional_v4` (old 1-blob) vs `hybrid_v1_school` vs `hybrid_v1` on 20v20 + `game.vision`.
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
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

from net.common import branch_rollout as BR
from net.common import ppo
from net.common import reissue
from net.matchup import duel as DU
from net.operative import cfg as ocfg
from net.operative import ckpt as OC
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import hybrid_teacher as HT
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import nav as NAV
from net.operative import net as ONN
from net.tactic import ckpt as TK
from net.tactic import parcel as PC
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
from sim.params import load as load_params

PROTECTED_OP_DIRS = (
    "o0_1", "o0_2", "o0_3", "o0_4", "o0_4b",
    "o2_positional", "o2_positional_v2", "o2_positional_v3", "o2_positional_v4", "run8",
    "hybrid_v1", "hybrid_v2", "hybrid_v4", "hybrid_v5", "hybrid_v6", "hybrid_v7",
    "hybrid_v8_cf_v3", "hybrid_v11_cf_coord", "hybrid_v14_ppo",
)

# Mastered Stage-4 pools (Empire & Skaven infantry + shooters + snipers/weapon teams + foot lords)
EMP_LINE = ("wh_main_emp_inf_swordsmen", "wh_main_emp_inf_greatswords")
EMP_ANTI = ("wh_main_emp_inf_spearmen_1", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_spearmen_0")
EMP_SH = ("wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_archers_0", "wh_main_emp_inf_handgunners",
          "wh2_dlc13_emp_inf_huntsmen_0", "wh3_dlc25_emp_inf_nuln_ironsides")
EMP_SN = ("wh3_dlc25_emp_inf_hochland_long_rifles",)

SKV_LINE = ("wh2_main_skv_inf_clanrats_1", "wh2_main_skv_inf_plague_monks", "wh2_main_skv_inf_stormvermin_1",
            "wh2_main_skv_inf_plague_monk_censer_bearer", "wh2_main_skv_inf_skavenslaves_0")
SKV_ANTI = ("wh2_main_skv_inf_clanrat_spearmen_1", "wh2_main_skv_inf_stormvermin_0")
SKV_SH = ("wh2_main_skv_inf_gutter_runner_slingers_0", "wh2_main_skv_inf_night_runners_1",
          "wh2_dlc12_skv_inf_ratling_gun_0", "wh2_main_skv_inf_skavenslave_slingers_0")
SKV_SN = ("wh2_dlc12_skv_inf_warplock_jezzails_0",)

# Use real terrain maps so `terrain_on=True` stays constant and `torch.compile` compiles ONCE!
TRAIN_MAPS = ("ksl_plains_01", "brt_hills_01")
_NAV_CACHE: Dict[str, Any] = {}


def _get_nav_map(map_name: Optional[str]):
    key = str(map_name or "")
    if key not in _NAV_CACHE:
        _NAV_CACHE[key] = NAV.load_nav_map(map_name)
    return _NAV_CACHE[key]


def _snap_units_passable(units: List[Dict[str, Any]], nav_map, zone: Optional[Dict[str, float]] = None) -> None:
    """Move any spawned unit standing on blocked terrain (`ground.blocked`) to the nearest passable non-overlapping
    point inside its deployment zone (fixes Astra P1: 29/32 enemy starts spawning inside rocks on `ksl_plains_01`)."""
    if nav_map is None or not getattr(nav_map, "has_terrain", False):
        return
    if zone is not None:
        zx, zz = float(zone["x"]), float(zone["z"])
        zb = math.radians(float(zone["b"]))
        cz, sz = math.cos(zb), math.sin(zb)
        hf = float(zone["front"]) * 0.5 - 12.0
        hd = float(zone["depth"]) * 0.5 - 12.0
    else:
        zx = zz = cz = sz = hf = hd = 0.0
    offsets = sorted(
        ((dx * dx + dz * dz, dx, dz)
         for dx in range(-120, 121, 10)
         for dz in range(-120, 121, 10)
         if not (dx == 0 and dz == 0)),
        key=lambda t: t[0],
    )
    for idx_u, u in enumerate(units):
        ux, uz = float(u["x"]), float(u["z"])
        if not nav_map.is_blocked_pt(ux, uz, r_m=2.0, margin=6.0):
            continue
        for min_d2 in (484.0, 225.0, 100.0):
            found = False
            for _, dx, dz in offsets:
                nx, nz = ux + dx, uz + dz
                if zone is not None:
                    sl = (nx - zx) * cz - (nz - zz) * sz
                    fl = (nx - zx) * sz + (nz - zz) * cz
                    if abs(sl) > hf or abs(fl) > hd:
                        continue
                if nav_map.is_blocked_pt(nx, nz, r_m=2.0, margin=6.0):
                    continue
                clash = False
                for j, o in enumerate(units):
                    if j == idx_u:
                        continue
                    if (nx - float(o["x"])) ** 2 + (nz - float(o["z"])) ** 2 < min_d2:
                        clash = True
                        break
                if clash:
                    continue
                u["x"] = round(nx, 1)
                u["z"] = round(nz, 1)
                found = True
                break
            if found:
                break


def _sample_side_units(fac: str, n_units: int, rng: random.Random, P, *, side_sign: float) -> Tuple[List[Dict[str, Any]], int]:
    """Generate a balanced, realistic Stage-4 army of `n_units` (1 lord + melee wings/anti + shooters/snipers)."""
    is_emp = "emp" in fac
    lord_k = "wh_main_emp_cha_general_0" if is_emp else "wh2_main_skv_cha_warlord_0"
    line_p = EMP_LINE if is_emp else SKV_LINE
    anti_p = EMP_ANTI if is_emp else SKV_ANTI
    sh_p = EMP_SH if is_emp else SKV_SH
    sn_p = EMP_SN if is_emp else SKV_SN

    rem = max(n_units - 1, 4)
    n_rng = max(2, min(rem - 3, int(round(rem * rng.uniform(0.32, 0.45)))))
    n_mel = rem - n_rng
    n_anti = max(1, min(n_mel - 2, int(round(n_mel * rng.uniform(0.30, 0.45)))))
    n_line = n_mel - n_anti
    n_sn = 1 if (n_rng >= 4 and rng.random() < 0.6) else (2 if (n_rng >= 7 and rng.random() < 0.5) else 0)
    n_sh = n_rng - n_sn

    mel_keys = [rng.choice(line_p) for _ in range(n_line)] + [rng.choice(anti_p) for _ in range(n_anti)]
    rng.shuffle(mel_keys)
    rng_keys = [rng.choice(sh_p) for _ in range(n_sh)] + [rng.choice(sn_p) for _ in range(n_sn)]

    # Place neatly in 2 rows facing each other; distance varies realistically (240..320m gap!)
    x_front = side_sign * rng.uniform(115.0, 150.0)
    x_back = x_front + side_sign * rng.uniform(36.0, 48.0)
    x_lord = x_front + side_sign * rng.uniform(55.0, 72.0)
    b_deg = 90.0 if side_sign < 0 else 270.0
    span_m = min(320.0, max(120.0, n_mel * 28.0))
    span_r = min(260.0, max(80.0, n_rng * 30.0))

    units = [{"key": lord_k, "x": round(x_lord, 1), "z": round(rng.uniform(-15.0, 15.0), 1),
              "b": b_deg, "width": 10.0, "general": True}]
    cost = int(P.units[lord_k].get("multiplayer_cost", 800))
    for i, k in enumerate(mel_keys):
        z = -0.5 * span_m + (i * span_m / max(len(mel_keys) - 1, 1)) if len(mel_keys) > 1 else 0.0
        units.append({"key": k, "x": round(x_front + rng.uniform(-5.0, 5.0), 1), "z": round(z, 1),
                      "b": b_deg, "width": 28.0})
        cost += int(P.units[k].get("multiplayer_cost", 500))
    for i, k in enumerate(rng_keys):
        z = -0.5 * span_r + (i * span_r / max(len(rng_keys) - 1, 1)) if len(rng_keys) > 1 else 0.0
        units.append({"key": k, "x": round(x_back + rng.uniform(-5.0, 5.0), 1), "z": round(z, 1),
                      "b": b_deg, "width": 32.0})
        cost += int(P.units[k].get("multiplayer_cost", 550))
    return units, cost


def filter_strat_pool(
    strat_pool: Sequence[Dict[str, Any]],
    *,
    stage_split: Optional[str] = None,
    family_ids: Optional[Sequence[Any]] = None,
    scenario_ids: Optional[Sequence[Any]] = None,
    map_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Explicit leak-free filtering of a Strategist pool by `stage_split`, `family_id`, `id`, and/or `map`.
    Replaces implicit seed-parity half-splits (where odd seeds 88001/99107 collided in the same half)."""
    out = list(strat_pool)
    if stage_split is not None:
        want_sp = str(stage_split)
        out = [e for e in out if str(e.get("stage_split", e.get("split", ""))) == want_sp]
    if family_ids is not None:
        fam_set = {str(f) for f in family_ids}
        out = [e for e in out if e.get("family_id") is not None and str(e.get("family_id")) in fam_set]
    if scenario_ids is not None:
        by_id = {e.get("id"): e for e in out}
        out = [by_id[sid] for sid in scenario_ids if sid in by_id]
    if map_name is not None:
        out = [e for e in out if e.get("map") == map_name]
    return out


def assert_disjoint_family_splits(
    train_pool: Sequence[Dict[str, Any]],
    val_pool: Sequence[Dict[str, Any]],
    ood_pool: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    require_family_id: bool = True,
) -> Dict[str, int]:
    """Assert 0% overlap of `family_id` across train / val / ood pools."""
    def _extract(pool_s: Sequence[Dict[str, Any]], name: str) -> set:
        out = set()
        for e in pool_s:
            fid = e.get("family_id")
            if fid is None or str(fid).strip() == "":
                if require_family_id:
                    raise ValueError(f"Missing family_id in {name} pool entry id={e.get('id')}")
                continue
            out.add(str(fid))
        return out
    f_tr = _extract(train_pool, "train")
    f_va = _extract(val_pool, "val")
    f_oo = _extract(ood_pool or (), "ood")
    ov_tv = f_tr & f_va
    ov_to = f_tr & f_oo
    ov_vo = f_va & f_oo
    if ov_tv or ov_to or ov_vo:
        raise ValueError(
            f"family_id leak detected: train∩val={len(ov_tv)}, train∩ood={len(ov_to)}, val∩ood={len(ov_vo)}"
        )
    return {"train_families": len(f_tr), "val_families": len(f_va), "ood_families": len(f_oo)}


def build_stage4_batch(
    B: int,
    per_side: int,
    map_name: str,
    P,
    device: str,
    seed: int,
    *,
    destroy_prob: float = 0.5,
    enemy_scripts_pool: Sequence[str] = ("ai_like", "human", "nearest"),
    fixed_destroy: Optional[bool] = None,
    pad_per_side: Optional[int] = None,
    strat_pool: Optional[List[Dict[str, Any]]] = None,
    shuffle_pool: bool = False,
    strict_pool: bool = False,
    stage_split: Optional[str] = None,
    family_ids: Optional[Sequence[Any]] = None,
    scenario_ids: Optional[Sequence[Any]] = None,
    explicit_order: bool = False,
) -> Dict[str, Any]:
    """Build a diverse, cost-balanced Stage-4 battle batch (10v10..20v20) on `map_name`.
    When `strat_pool` is provided, samples REAL Strategist deployed starts & BattlePlans!
    When `pad_per_side` is fixed (e.g. 20), tensor shape `(B, 2*pad_per_side)` stays constant so
    `torch.compile` compiles ONCE across all army sizes!"""
    rng = random.Random(seed)
    armies = []
    destroy_list = []
    en_scripts = []
    plans_list: List[Optional[Dict[str, Any]]] = []
    bids = []
    facs = ("wh_main_emp_empire", "wh2_main_skv_skaven")

    pool_m = None
    if strat_pool:
        src_pool = filter_strat_pool(
            strat_pool,
            stage_split=stage_split,
            family_ids=family_ids,
            scenario_ids=scenario_ids,
        )
        if pad_per_side is not None and int(per_side) == int(pad_per_side):
            pool_m = [e for e in src_pool if e.get("map") == map_name and 0 < int(e.get("per_side", 0)) <= int(pad_per_side)]
        else:
            pool_m = [e for e in src_pool if e.get("map") == map_name and int(e.get("per_side", 0)) == int(per_side)]
        if not pool_m and scenario_ids is None:
            pool_m = [e for e in src_pool if e.get("map") == map_name]
        if pool_m and fixed_destroy is not None:
            want = "destroy" if fixed_destroy else "hold"
            pool_t = [e for e in pool_m if str(e.get("plan", {}).get("task", "")) == want]
            if pool_t:
                pool_m = pool_t
    if strict_pool and not pool_m:
        raise RuntimeError(f"strict_pool=True but no strat_pool entries found for map={map_name}, per_side={per_side}")

    pool_order = None
    opp_order = None
    if pool_m:
        if explicit_order or scenario_ids is not None:
            if strict_pool and len(pool_m) < B:
                raise RuntimeError(f"explicit_order requires len(pool_m) >= B (got {len(pool_m)} < {B})")
            pool_order = [b % len(pool_m) for b in range(B)]
        elif shuffle_pool:
            idxs = list(range(len(pool_m)))
            rng.shuffle(idxs)
            pool_order = [idxs[b % len(idxs)] for b in range(B)]
            opp_order = [enemy_scripts_pool[b % len(enemy_scripts_pool)] for b in range(B)]
            rng.shuffle(opp_order)
        elif family_ids is not None or stage_split is not None:
            # Explicit family/split pool: walk deterministically without seed-parity half-splitting
            idxs_f = list(range(len(pool_m)))
            if len(pool_m) > B:
                random.Random(int(seed) * 1009 + 17).shuffle(idxs_f)
            pool_order = [idxs_f[b % len(idxs_f)] for b in range(B)]
        elif len(pool_m) >= 2 * B:
            # Legacy fallback when caller passes an unsplit pool: partition by explicit family_id hash
            # (NEVER by seed % 2 parity so two odd seeds like 88001/99107 don't collide into the same half!)
            fams_sorted = sorted({str(e.get("family_id", idx_e)) for idx_e, e in enumerate(pool_m)})
            fam_to_half = {f: (i % 2) for i, f in enumerate(fams_sorted)}
            want_half = (int(seed) * 2654435761 >> 16) % 2
            idxs_h = [i for i, e in enumerate(pool_m) if fam_to_half[str(e.get("family_id", i))] == want_half]
            if len(idxs_h) < B:
                idxs_h = list(range(len(pool_m)))
            random.Random(int(seed) * 1009 + 17).shuffle(idxs_h)
            pool_order = [idxs_h[b % len(idxs_h)] for b in range(B)]
        else:
            if strict_pool:
                raise RuntimeError(
                    f"strict_pool=True requires len(pool_m) >= B (or pass stage_split/family_ids) "
                    f"(got len(pool_m)={len(pool_m)}, B={B}, map={map_name})"
                )
            idxs = list(range(len(pool_m)))
            random.Random(int(seed) * 1009 + 17).shuffle(idxs)
            pool_order = [idxs[b % len(idxs)] for b in range(B)]

    nav_m = _get_nav_map(map_name)
    for b in range(B):
        if pool_m:
            ent = pool_m[pool_order[b]] if pool_order is not None else pool_m[(seed * 7 + b) % len(pool_m)]
            army_b = copy.deepcopy(ent["army"])
            army_b["sides"] = {int(k): v for k, v in army_b["sides"].items()}
            plan_b = copy.deepcopy(ent["plan"])
            des = bool(fixed_destroy) if fixed_destroy is not None else (plan_b.get("task") == "destroy")
            if fixed_destroy is not None:
                army_b["attacker"] = 1 if des else 2
                plan_b["task"] = "destroy" if des else "hold"
            armies.append(army_b)
            plans_list.append(plan_b)
            destroy_list.append(des)
            en_scripts.append(opp_order[b] if opp_order is not None else enemy_scripts_pool[b % len(enemy_scripts_pool)])
            bids.append(700_000 + seed * 100 + b)
            continue

        own_fac = facs[b % 2] if (b % 3 != 2) else rng.choice(facs)
        en_fac = facs[1 - (b % 2)] if (b % 3 != 2) else rng.choice(facs)
        swap_z = ((b // max(2 * len(enemy_scripts_pool), 1)) % 2 == 1)
        own_sign = 1.0 if swap_z else -1.0
        u1, c1 = _sample_side_units(own_fac, per_side, rng, P, side_sign=own_sign)
        best_u2, best_diff = None, 1e9
        for _ in range(5):
            u2, c2 = _sample_side_units(en_fac, per_side, rng, P, side_sign=-own_sign)
            if abs(c1 - c2) < best_diff:
                best_diff = abs(c1 - c2)
                best_u2 = u2
                if best_diff <= 0.08 * max(c1, 1):
                    break
        _snap_units_passable(u1, nav_m)
        _snap_units_passable(best_u2, nav_m)
        if fixed_destroy is not None:
            des = bool(fixed_destroy)
        elif destroy_prob < 0.0:
            des = ((b // max(len(enemy_scripts_pool), 1)) % 2 == 0)
        else:
            des = (rng.random() < destroy_prob)
        armies.append({
            "attacker": (1 if des else 2),
            "sides": {
                1: {"faction": own_fac, "units": u1, "ai": False, "skirmish": False},
                2: {"faction": en_fac, "units": best_u2, "ai": True, "skirmish": True},
            },
        })
        destroy_list.append(des)
        en_scripts.append(enemy_scripts_pool[b % len(enemy_scripts_pool)])
        plans_list.append(None)
        bids.append(700_000 + seed * 100 + b)

    ps_eff = int(pad_per_side) if pad_per_side is not None else int(per_side)
    st = scenario.build(armies, P, device=device, per_side=ps_eff)
    st.u[S.BATTLE_ID] = torch.tensor(bids, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()
    if map_name and map_name != "flat":
        terrain.set_map(st, DU.map_id(map_name))
    card = UT.cards(st, device).float()
    destroy = torch.tensor(destroy_list, dtype=torch.bool, device=device)
    return {
        "st": st,
        "card": card,
        "destroy": destroy,
        "enemy_scripts": en_scripts,
        "map_name": map_name,
        "nav_list": [nav_m] * B,
        "armies": armies,
        "plans": plans_list,
    }


def build_strategist_pool(
    out_path: str,
    strat_ckpt: str = "weights/strategist/s2_positional_v2/final.pt",
    n_per_map: int = 64,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Pre-deploy `n_per_map` diverse Stage-4 battles per map using REAL `s2_positional_v2` (auto task!),
    saving exact deployed Side-1 coordinates & BattlePlans for 1:1 Strategist->Operative training."""
    from bridge.companion import deploy as DEP
    P = load_params()
    strat = DEP.StrategistS1Branch(strat_ckpt, task="auto", device="cpu")
    entries = []
    t0 = time.time()
    for mi, mname in enumerate(TRAIN_MAPS):
        meta = json.loads((Path("sim/maps") / mname / "meta.json").read_text(encoding="utf-8"))
        zs = meta.get("game_deployment_zones") or []
        if len(zs) >= 2:
            z_west, z_east = (zs[0], zs[1]) if float(zs[0]["x"]) <= float(zs[1]["x"]) else (zs[1], zs[0])
            oz = {"x": float(z_west["x"]), "z": float(z_west["z"]), "b": float(z_west["bearing_deg"]),
                  "front": float(z_west.get("width", z_west.get("front", 416.0))), "depth": float(z_west.get("depth", 176.0))}
            ez = {"x": float(z_east["x"]), "z": float(z_east["z"]), "b": float(z_east["bearing_deg"]),
                  "front": float(z_east.get("width", z_east.get("front", 416.0))), "depth": float(z_east.get("depth", 176.0))}
        else:
            oz = {"x": -184.0, "z": 0.0, "b": 90.0, "front": 416.0, "depth": 176.0}
            ez = {"x": 184.0, "z": 0.0, "b": 270.0, "front": 416.0, "depth": 176.0}
        rng = random.Random(seed + mi * 997)
        facs = ("wh_main_emp_empire", "wh2_main_skv_skaven")
        for bi in range(n_per_map):
            ps = 16 if (bi % 2 == 0) else 20
            # Alternate attacker (1, 1, 2, 2) and West/East zones (50/50) so all levels see both map sides!
            attacker = 1 if ((bi // 2) % 2 == 0) else 2
            swap_z = ((bi // 4) % 2 == 1)
            oz_b, ez_b = (ez, oz) if swap_z else (oz, ez)
            own_sign = 1.0 if swap_z else -1.0
            own_fac = facs[bi % 2] if (bi % 3 != 2) else rng.choice(facs)
            en_fac = facs[1 - (bi % 2)] if (bi % 3 != 2) else rng.choice(facs)
            u1, c1 = _sample_side_units(own_fac, ps, rng, P, side_sign=own_sign)
            best_u2, best_diff = None, 1e9
            for _ in range(5):
                u2, c2 = _sample_side_units(en_fac, ps, rng, P, side_sign=-own_sign)
                if abs(c1 - c2) < best_diff:
                    best_diff = abs(c1 - c2)
                    best_u2 = u2
                    if best_diff <= 0.08 * max(c1, 1):
                        break
            nav_mp = NAV.load_nav_map(mname)
            _snap_units_passable(best_u2, nav_mp, zone=ez_b)
            _snap_units_passable(u1, nav_mp, zone=oz_b)
            units_doc = []
            for j, u in enumerate(u1):
                nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
                men_j = int(u.get("men", P.units[u["key"]].get("men", 1 if j == 0 else 120)))
                units_doc.append({
                    "n": nm, "key": u["key"], "side": 1,
                    "x": float(u["x"]), "z": float(u["z"]), "b": float(u["b"]),
                    "men": men_j, "w": float(u["width"]),
                })
            for j, u in enumerate(best_u2):
                nm = "enemy_lord" if j == 0 else f"enemy_u_{j:02d}"
                men_j = int(u.get("men", P.units[u["key"]].get("men", 1 if j == 0 else 120)))
                units_doc.append({
                    "n": nm, "key": u["key"], "side": 2,
                    "x": float(u["x"]), "z": float(u["z"]), "b": float(u["b"]),
                    "men": men_j, "w": float(u["width"]),
                })
            doc = {
                "batch": f"sp_{mname}_{bi}",
                "map": mname,
                "attacker": attacker,
                "factions": {"1": own_fac, "2": en_fac},
                "zones": {"own": oz_b, "enemy": ez_b},
                "units": units_doc,
            }
            _, rec = strat.decide(doc)
            places = rec["places"]
            u1_dep = []
            for j, u in enumerate(u1):
                nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
                u_c = dict(u)
                if nm in places:
                    px, pz, pb, pw = places[nm]
                    u_c["x"] = round(float(px), 2)
                    u_c["z"] = round(float(pz), 2)
                    u_c["b"] = round(float(pb), 2)
                    u_c["width"] = round(float(pw), 2)
                u1_dep.append(u_c)
            entries.append({
                "map": mname,
                "per_side": ps,
                "attacker": attacker,
                "plan": rec["battle_plan"],
                "plan_name": rec.get("plan_name", ""),
                "army": {
                    "attacker": attacker,
                    "sides": {
                        1: {"faction": own_fac, "units": u1_dep, "ai": False, "skirmish": False},
                        2: {"faction": en_fac, "units": best_u2, "ai": True, "skirmish": True},
                    },
                },
            })
        print(f"  [STRAT POOL] {mname}: {n_per_map} real s2_positional_v2 starts built ({time.time()-t0:.1f}s)", flush=True)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(entries), encoding="utf-8")
    docs_cnt: Dict[str, int] = {}
    task_cnt: Dict[str, int] = {}
    for e in entries:
        pn = str(e.get("plan_name") or e["plan"].get("doctrine", "?"))
        docs_cnt[pn] = docs_cnt.get(pn, 0) + 1
        tk = str(e["plan"].get("task", "?"))
        task_cnt[tk] = task_cnt.get(tk, 0) + 1
    print(f"=== STRAT POOL SAVED -> {out_p} ({len(entries)} starts, {time.time()-t0:.1f}s) | plans={docs_cnt} | auto_tasks={task_cnt} ===", flush=True)
    return entries


def _battle_done_and_winner(st: S.State) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(finished [B], win [B], loss [B]) strictly from true battle state (NO early_stop_ratio)."""
    u = st.u
    side = u["side"]
    out = u["r"] | (u["men"] <= 0) | u["gone"] | (side <= 0)
    gone1 = (out | (side != 1)).all(1)
    gone2 = (out | (side != 2)).all(1)
    finished = gone1 | gone2
    win = gone2 & ~gone1
    loss = gone1 & ~gone2
    return finished, win, loss


def _terminal_bonus(
    win: torch.Tensor,
    loss: torch.Tensor,
    is_stall: torch.Tensor,
    is_timeout: torch.Tensor,
    is_attacker: torch.Tensor,
    win_bonus: float,
    stall_pen: float,
) -> torch.Tensor:
    """Unified Total War terminal outcome reward across Tactic / Operative / Strategist:
    - True battlefield rout win / loss: +1.0 / -1.0 * win_bonus.
    - Battle timer expiry (Total War rule: attacker loses on time, defender wins!):
      defender gets +0.75 * win_bonus, attacker gets -0.75 * win_bonus (0% unresolved draws,
      while true rout victory still pays more than holding out to timer!).
    - Anti-stall (120s zero damage): attacker penalized `-max(stall_pen, 0.75*win_bonus)`,
      defender gets 0.0 (never punished for enemy refusing to attack, never rewarded for kiting)."""
    wb = float(win_bonus)
    sp = max(float(stall_pen), 0.75 * wb)
    z = torch.zeros(win.shape, dtype=torch.float32, device=win.device)
    to_b = torch.where(is_attacker, torch.full_like(z, -0.75 * wb), torch.full_like(z, 0.75 * wb))
    st_b = torch.where(is_attacker, torch.full_like(z, -sp), z)
    return torch.where(
        win, torch.full_like(z, wb),
        torch.where(
            loss, torch.full_like(z, -wb),
            torch.where(
                is_stall, st_b,
                torch.where(is_timeout, to_b, z),
            ),
        ),
    )


def _min_front_gap(raw: torch.Tensor) -> torch.Tensor:
    """[B] minimum 2D distance (m) between standing own and standing enemy units (inf if none)."""
    I = TR.I
    B, N, _ = raw.shape
    side = raw[..., I["side"]].round().long()
    stand = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    own = stand & (side == 1)
    foe = stand & (side == 2)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    valid = own[:, :, None] & foe[:, None, :]
    d = torch.where(valid, d, torch.full_like(d, 1e6))
    return d.amin(dim=(1, 2))


def _shooter_breached(raw: torch.Tensor, card: torch.Tensor, dist_m: float = 25.0) -> torch.Tensor:
    """[B] float: 1.0 if any standing enemy melee is within `dist_m` of any standing own shooter."""
    I = TR.I
    side = raw[..., I["side"]].round().long()
    stand = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    own_sh = stand & (side == 1) & SG.is_missile_infantry(card)
    en_mel = stand & (side == 2) & ~SG.is_missile_infantry(card) & ~(card[..., TS.LORD_CARD] > 0.5)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    hit = (own_sh[:, :, None] & en_mel[:, None, :] & (d <= dist_m)).any(dim=(1, 2))
    return hit.float()


def _enemy_shooter_breached(raw: torch.Tensor, card: torch.Tensor, dist_m: float = 25.0) -> torch.Tensor:
    """[B] float: 1.0 if any standing own melee is within `dist_m` of any standing enemy shooter."""
    I = TR.I
    side = raw[..., I["side"]].round().long()
    stand = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    en_sh = stand & (side == 2) & SG.is_missile_infantry(card)
    own_mel = stand & (side == 1) & ~SG.is_missile_infantry(card) & ~(card[..., TS.LORD_CARD] > 0.5)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    hit = (own_mel[:, :, None] & en_sh[:, None, :] & (d <= dist_m)).any(dim=(1, 2))
    return hit.float()


def _shooter_overlap(raw: torch.Tensor, card: torch.Tensor, dist_m: float = 30.0) -> torch.Tensor:
    """[B] float: count of overlapping standing own shooter pairs closer than `dist_m` (models WH3 firing-line collision)."""
    I = TR.I
    B, N, _ = raw.shape
    side = raw[..., I["side"]].round().long()
    stand = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    own_sh = stand & (side == 1) & SG.is_missile_infantry(card)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    tri = torch.triu(torch.ones((N, N), dtype=torch.bool, device=raw.device), diagonal=1)[None]
    ov = (own_sh[:, :, None] & own_sh[:, None, :] & tri & (d < dist_m)).sum(dim=(1, 2))
    return ov.float()


def _melee_blob_score(raw: torch.Tensor, card: torch.Tensor, *, own_side: int = 1, dist_m: float = 18.0) -> torch.Tensor:
    """[B] float: excess melee infantry clustering (`>= 3` friendly standing melee units within `dist_m`).
    Directly measures and discourages the s27 4-5 infantry stacking anomaly (easy to surround) while
    allowing normal 2-unit adjacent frontline pairs (zero penalty for <= 1 neighbor within `dist_m`)."""
    I = TR.I
    B, N, _ = raw.shape
    side = raw[..., I["side"]].round().long()
    stand = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
    own_mel = stand & (side == own_side) & ~SG.is_missile_infantry(card) & ~(card[..., TS.LORD_CARD] > 0.5)
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    eye = torch.eye(N, dtype=torch.bool, device=raw.device)[None]
    nbrs = (own_mel[:, :, None] & own_mel[:, None, :] & ~eye & (d < dist_m)).sum(dim=2)
    excess = (nbrs - 1).clamp(min=0).float() * own_mel.float()
    return excess.sum(dim=1)


def _army_hp_sum(st: S.State) -> torch.Tensor:
    """[B] combined remaining gold-weighted HP of both armies (2.0 at start -> 0.0 when both destroyed)."""
    u = st.u
    cost = u["cost"].float()
    side = u["side"]
    alive = (u["men"] > 0) & ~u["gone"]
    hp_a = u["hp"].clamp(0.0, 1.0) * alive.float()
    g1 = (cost * (side == 1).float()).sum(1).clamp(min=1e-6)
    g2 = (cost * (side == 2).float()).sum(1).clamp(min=1e-6)
    own_hp = (cost * hp_a * (side == 1).float()).sum(1) / g1
    en_hp = (cost * hp_a * (side == 2).float()).sum(1) / g2
    return own_hp + en_hp


@torch.no_grad()
def play_hybrid_batch(
    batch_spec: Dict[str, Any],
    op_net: Optional[ONN.OperativeNet],
    critic: Optional[ONN.OperativeCritic],
    tac_net,
    P,
    device: str,
    *,
    horizon_s: int = 240,
    greedy: bool = False,
    teacher_prob: float = 0.0,
    keep_traj: bool = True,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    sim_step=None,
    check_parcels: bool = True,
    sp_op_net: Optional[ONN.OperativeNet] = None,
    sp_mask: Optional[torch.Tensor] = None,
    win_bonus: float = 1.5,
    stall_s: int = 105,
    stall_pen: float = 0.85,
    blob_pen: float = 0.0,
    move_pen: float = 0.004,
    pingpong_pen: float = 0.006,
    sh_move_pen: float = 0.008,
    reform_pen: float = 0.005,
    zone_ov_pen: float = 0.008,
    sh_ov_pen: float = 0.008,
    early_lord_pen: float = 0.20,
    battle_limit_s: int = 900,
    fair_timeout: bool = False,
    rel_backbone: Optional[Any] = None,
    rel_mix: float = 0.0,
    widen_shooter_lord_targets: bool = True,
    sp_rel_backbone: Optional[Any] = None,
    sp_rel_mix: float = 0.0,
    sp_widen_shooter_lord_targets: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Run one full multi-group hybrid battle batch in the simulator (1:1 with WH3 HybridChain!).
    Returns `(traj_batch, stats)` with proper `last_value` bootstrap on unfinished battles.
    Supports optional Side-2 Self-Play (`sp_op_net` + `sp_mask [B] bool`)."""
    st = batch_spec["st"]
    card = batch_spec["card"]
    destroy = batch_spec["destroy"].clone()
    en_scripts = list(batch_spec["enemy_scripts"])
    nav_list = batch_spec["nav_list"]

    B, N = st.B, st.N
    c = ocfg()
    G = int(c["groups"])
    K = OEN.rows_of(N)
    every = int(c["decide_s"])         # 15s operative tick
    t_every = int(ocfg().get("tactic_decide_s", 5))
    steps = round(1.0 / P.dt)
    Dmax = horizon_s // every + 1

    st_root = BR._slice_state(st, list(range(B)))
    seer = TR.Seer(P)
    side_t = torch.ones(B, dtype=torch.long, device=device)
    cmd_t = HR.command_vec(destroy, device)
    groups = GR.Groups.empty(B, N, G, device)

    engine = HR.HybridTacticEngine(
        B, N, G, device, tac_net, greedy=True, nav_list=nav_list, own_side=1,
        widen_shooter_lord_targets=widen_shooter_lord_targets,
    )
    own_mask = st.u["side"] == 1
    en_mask = st.u["side"] == 2
    setup_u = SimpleNamespace(
        st=st, P=P, device=device, own=own_mask, own_side=1,
        shooter=(st.u["range"] > 0) & own_mask, card=card,
    )
    unit_script = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
    units = LW.Units(setup_u, unit_script, False, targets=False, still=True, aim=True, own=1)
    units.gate = reissue.Gate(B, N, device)
    # Seed initial area so unit script never sees zero-area on t=0 before first write
    _ar0 = units.area
    _ar0["x"] = st.u["x"].clone()
    _ar0["z"] = st.u["z"].clone()
    _ar0["b"] = st.u["b"].clone()
    _ar0["front"] = torch.full((B, N), 40.0, device=device)
    _ar0["depth"] = torch.full((B, N), 40.0, device=device)
    _ar0["on"] = own_mask.clone()

    # Optional Side-2 Self-Play controller (frozen past OperativeNet + HybridTacticEngine on Side 2)
    use_sp = (sp_op_net is not None) and (sp_mask is not None) and bool(sp_mask.any())
    if use_sp:
        sp_mask_b = sp_mask.bool().to(device)
        side2_t = torch.full((B,), 2, dtype=torch.long, device=device)
        # Opposite stance to Side 1 so every self-play battle has an active attacker vs defender!
        cmd2_t = HR.command_vec(~destroy, device)
        groups_en = GR.Groups.empty(B, N, G, device)
        engine_en = HR.HybridTacticEngine(
            B, N, G, device, tac_net, greedy=True, nav_list=nav_list, own_side=2,
            widen_shooter_lord_targets=sp_widen_shooter_lord_targets,
        )
        setup_en = SimpleNamespace(
            st=st, P=P, device=device, own=en_mask, own_side=2,
            shooter=(st.u["range"] > 0) & en_mask, card=card,
        )
        unit_script_en = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
        units_en = LW.Units(setup_en, unit_script_en, False, targets=False, still=True, aim=True, own=2)
        units_en.gate = reissue.Gate(B, N, device)
        _ar2 = units_en.area
        _ar2["x"] = st.u["x"].clone()
        _ar2["z"] = st.u["z"].clone()
        _ar2["b"] = st.u["b"].clone()
        _ar2["front"] = torch.full((B, N), 40.0, device=device)
        _ar2["depth"] = torch.full((B, N), 40.0, device=device)
        _ar2["on"] = en_mask.clone()
        axes_en = None
        seer_en = TR.Seer(P, own=2)
    else:
        sp_mask_b = torch.zeros(B, dtype=torch.bool, device=device)
        seer_en = None

    en_fn = BR.make_enemy_fn([s if s != "selfplay" else "human" for s in en_scripts])
    if sim_step is None:
        sim_step = sim_battle.stepper(device, compile=False)

    axes = None
    store: Dict[str, List[Any]] = {"raw": [], "groups": [], "act": [], "g_order": [], "cmd": []}
    lp_old = torch.zeros((Dmax, B), device=device)
    lp_head_old = {h: torch.zeros((Dmax, B), device=device) for h in ONN.HEADS}
    val = torch.zeros((Dmax, B), device=device)
    rew = torch.zeros((Dmax, B), device=device)
    done_m = torch.zeros((Dmax, B), dtype=torch.bool, device=device)
    valid_m = torch.zeros((Dmax, B), dtype=torch.bool, device=device)
    lord_lost_paid = torch.zeros(B, dtype=torch.bool, device=device)

    prev_trade = torch.zeros(B, device=device)
    prev_gap = torch.full((B,), 300.0, device=device)
    had_contact = torch.zeros(B, dtype=torch.bool, device=device)
    first_contact_t = torch.full((B,), -1.0, device=device)
    term_paid = torch.zeros(B, dtype=torch.bool, device=device)
    term_seen = torch.zeros(B, dtype=torch.bool, device=device)
    stalled = torch.zeros(B, dtype=torch.bool, device=device)
    term_win = torch.zeros(B, dtype=torch.bool, device=device)
    term_loss = torch.zeros(B, dtype=torch.bool, device=device)
    term_stall = torch.zeros(B, dtype=torch.bool, device=device)
    term_rout_done = torch.zeros(B, dtype=torch.bool, device=device)
    term_trade = torch.zeros(B, device=device)
    last_hp = _army_hp_sum(st)
    last_dmg_sec = torch.zeros(B, device=device)
    r_acc = torch.zeros(B, device=device)

    stats = {
        "decisions": 0, "reforms": 0.0, "moves": 0.0, "moves_far": 0.0, "pingpongs": 0.0, "keeps": 0.0,
        "groups_on": 0.0, "parcels": 0, "parcel_errors": 0, "audit_errors": 0,
        "destroy_groups": 0.0, "hold_groups": 0.0, "orders_given": 0,
        "sh_overlap": 0.0, "melee_blob": 0.0, "zone_ov": 0.0,
        "grp_hist": {"1": 0, "2_3": 0, "4_6": 0, "7p": 0},
        "ent": {h: 0.0 for h in ONN.HEADS}, "n_choices": 0.0,
    }
    prev_mv_dx = torch.zeros((B, G), device=device)
    prev_mv_dz = torch.zeros((B, G), device=device)
    prev_mv_sec = torch.full((B, G), -1e6, device=device)

    d = -1
    op_step_idx = 0
    move_m = float(c["teacher"].get("move_m", 25.0))
    rng_t = random.Random(int(st.u[S.BATTLE_ID][0, 0].item()) + 17)
    hf_zero = torch.zeros((B, N), dtype=torch.bool, device=device)

    for sec in range(horizon_s):
        fin_now, win_now, loss_now = _battle_done_and_winner(st)
        if stall_s > 0 and sec % t_every == 0 and sec > 0:
            cur_hp = _army_hp_sum(st)
            dmg_ok = (last_hp - cur_hp) >= 0.004
            last_hp = torch.where(dmg_ok, cur_hp, last_hp)
            last_dmg_sec = torch.where(dmg_ok, torch.full_like(last_dmg_sec, float(sec)), last_dmg_sec)
            if sec >= max(180, int(stall_s)):
                st_lim = torch.where(last_dmg_sec > 0.5, torch.full_like(last_dmg_sec, float(stall_s)),
                                     torch.full_like(last_dmg_sec, float(max(180, int(stall_s)))))
                stalled = stalled | ((~fin_now) & (~term_seen) & (~stalled) & ((float(sec) - last_dmg_sec) >= st_lim))
        done_now = fin_now | stalled
        # Freeze per-battle terminal snapshot on the EXACT first second of completion/stall (irreversible, 0 syncs!)
        just_snap = done_now & ~term_seen
        is_st_s = stalled & ~fin_now
        is_att_s = (st.attacker == 1)
        snap_tr = BR.trade_score(st, st_root)
        term_win = torch.where(just_snap, win_now, term_win)
        term_loss = torch.where(just_snap, loss_now | (is_st_s & is_att_s), term_loss)
        term_stall = torch.where(just_snap, is_st_s, term_stall)
        term_rout_done = torch.where(just_snap, fin_now & ~is_st_s, term_rout_done)
        term_trade = torch.where(just_snap, snap_tr, term_trade)
        term_seen = term_seen | just_snap
        done_eff = term_seen
        if bool(done_eff.all()):
            break
        raw_t = seer.raw(st)
        raw2_t = seer_en.raw(st) if use_sp else raw_t
        if axes is None:
            axes = FR.Axes.of(raw_t, side_t, st.bounds)
            prev_gap = _min_front_gap(raw_t)
            # True Strategist -> Operative handoff: seed initial Groups from Strategist's deployment & BattlePlan
            # (identical 1:1 to WH3 HybridChain.start(), zero t=0 scramble!)
            groups = HR.strategist_to_groups(raw_t, card, G, 1, destroy, plan_dicts=batch_spec.get("plans"))
            engine.apply_operative(groups, groups.on.clone(), torch.zeros_like(groups.on), raw_t, card=card)
            if check_parcels:
                engine.record_audit(raw_t, OEN.field_dict(axes, None), is_t0=True)
                stats["audit_errors"] = int(engine.audit_errors)
            if use_sp:
                axes_en = FR.Axes.of(raw2_t, side2_t, st.bounds)
                groups_en = HR.strategist_to_groups(raw2_t, card, G, 2, ~destroy)
                engine_en.apply_operative(
                    groups_en, groups_en.on & sp_mask_b[:, None], torch.zeros_like(groups_en.on), raw2_t, card=card,
                )

        # Track real melee contact (only on active non-terminated battles)
        own_m = (raw_t[..., TR.I["side"]].round().long() == 1) & (raw_t[..., TR.I["alive"]] > 0) & (raw_t[..., TR.I["m"]] > 0)
        own_m_live = own_m.any(dim=1) & ~term_seen
        new_c = own_m_live & ~had_contact
        first_contact_t = torch.where(new_c, torch.full_like(first_contact_t, float(sec)), first_contact_t)
        had_contact = had_contact | own_m_live

        if sec % every == 0:
            if d >= 0:
                # Step shaping over the completed 15s interval (single telescopic prev_trade update!)
                cur_trade = BR.trade_score(st, st_root)
                sh_ov = _shooter_overlap(raw_t, card, dist_m=20.0)
                sh_ov_hard = _shooter_overlap(raw_t, card, dist_m=16.0)
                m_blob = _melee_blob_score(raw_t, card, own_side=1, dist_m=18.0)
                live_prev = valid_m[d] & ~term_paid
                live_pen = live_prev & ~term_seen
                stats["sh_overlap"] += float((sh_ov * live_pen.float()).sum().item())
                stats["melee_blob"] += float((m_blob * live_pen.float()).sum().item())
                # Real Total War early-Lord-loss penalty attributed to the completed 15s interval `d` (active battles only)
                I_tr = TR.I
                is_lord_u = (card[..., TS.LORD_CARD] > 0.5)
                own_st_u = (raw_t[..., I_tr["alive"]] > 0) & ~(raw_t[..., I_tr["r"]] > 0) & ~(raw_t[..., I_tr["s"]] > 0) & own_mask
                has_own_lord = (own_mask & is_lord_u).any(dim=1)
                lord_up = (own_st_u & is_lord_u).any(dim=1)
                nl_tot = (own_mask & ~is_lord_u).float().sum(dim=1).clamp(min=1.0)
                nl_frac = (own_st_u & ~is_lord_u).float().sum(dim=1) / nl_tot
                just_lord_lost = live_pen & has_own_lord & (~lord_up) & (~lord_lost_paid) & (nl_frac >= 0.40)
                lord_lost_paid = lord_lost_paid | just_lord_lost
                # Pure outcome-first shaping: 1.0x telescopic trade (NO triple-trade, NO gap_prog/pass_pen crutches!)
                cur_trade_eff = torch.where(term_seen, term_trade, cur_trade)
                d_tr = cur_trade_eff - prev_trade
                prev_trade = cur_trade_eff
                r_acc = (
                    r_acc
                    + live_prev.float() * (1.0 * d_tr)
                    - live_pen.float() * (
                        float(sh_ov_pen) * sh_ov_hard.clamp(max=2.0)
                        + float(blob_pen) * m_blob.clamp(max=4.0)
                    )
                    - float(early_lord_pen) * just_lord_lost.float()
                )
                # Terminal bonus/penalty paid ONCE using exact first-second frozen outcome snapshots
                just_fin = done_eff & ~term_paid
                if bool(just_fin.any()):
                    is_att_b = (st.attacker == 1)
                    is_st_j = term_stall
                    w_j = term_win
                    l_j = term_loss & ~(is_st_j & is_att_b)
                    t_bon = _terminal_bonus(w_j, l_j, is_st_j, torch.zeros_like(is_st_j), is_att_b, win_bonus, stall_pen)
                    r_acc = r_acc + just_fin.float() * t_bon
                    term_paid = term_paid | just_fin
                rew[d] = r_acc
                done_m[d] = valid_m[d] & done_eff
                r_acc = torch.zeros(B, device=device)

            d += 1
            destroy, esc_now = HR.maybe_escalate_attacker(st.attacker, raw_t, destroy, sec, own_side=1)
            if esc_now:
                cmd_t = HR.command_vec(destroy, device)
            groups.drop_dead(raw_t)
            inp = OIN.build(raw_t, card, side_t, axes, groups, cmd_t, bounds=st.bounds, K=K)
            if rel_backbone is not None:
                inp["rel_h"] = rel_backbone(raw_t, card, side_t, axes=axes, bounds=st.bounds)["h"]
                inp["rel_mix"] = float(rel_mix)
            ctx = ONN.ctx_of(inp, raw_t, axes, groups)
            g_ord = HR.cyclic_g_order(op_step_idx, G)
            op_step_idx += 1

            use_teacher = (op_net is None) or (teacher_prob > 0.0 and rng_t.random() < teacher_prob)
            if use_teacher:
                o = HT.teacher_play(inp, ctx, destroy, max_changes=max_changes, g_order=g_ord)
                if op_net is not None:
                    # Evaluate log_prob under current `op_net` if needed for logging
                    o_lp, _ = op_net(inp, ctx, act=o["act"], verbs_open=HR.HYBRID_VERBS_OPEN,
                                     max_changes=max_changes, g_order=g_ord)
                    lp_old[d] = o_lp["lp"]
                    for h in ONN.HEADS:
                        lp_head_old[h][d] = o_lp["lp_head"][h]
                if critic is not None:
                    val[d] = critic(inp)
            else:
                o, _ = op_net(inp, ctx, greedy=greedy, verbs_open=HR.HYBRID_VERBS_OPEN,
                              max_changes=max_changes, g_order=g_ord)
                lp_old[d] = o["lp"]
                for h in ONN.HEADS:
                    lp_head_old[h][d] = o["lp_head"][h]
                if critic is not None:
                    val[d] = critic(inp)
                for h in stats["ent"]:
                    stats["ent"][h] += float(o["ent"][h][~fin_now].sum())
                stats["n_choices"] += float(o["n_choices"][~fin_now].sum())

            valid_m[d] = ~done_eff & ctx.own.any(1)
            if keep_traj:
                store["raw"].append(raw_t)
                store["groups"].append(groups.clone())
                store["act"].append({k: v.clone() for k, v in o["act"].items()})
                store["g_order"].append(g_ord)
                store["cmd"].append(cmd_t.clone())

            new = o["new"]
            live = valid_m[d]
            if bool(live.any()):
                g_cnts = new.on.sum(dim=1)[live]
                stats["grp_hist"]["1"] += int((g_cnts <= 1).sum().item())
                stats["grp_hist"]["2_3"] += int(((g_cnts >= 2) & (g_cnts <= 3)).sum().item())
                stats["grp_hist"]["4_6"] += int(((g_cnts >= 4) & (g_cnts <= 6)).sum().item())
                stats["grp_hist"]["7p"] += int((g_cnts >= 7).sum().item())
            paid_ref = o["reformed"] & live[:, None]
            mv_dx = new.cx - groups.cx
            mv_dz = new.cz - groups.cz
            mv_d2 = mv_dx * mv_dx + mv_dz * mv_dz
            far = mv_d2 >= (move_m ** 2)
            # Count ANY zone shift of an existing non-reformed group (even if `line <-> square` flipped `o['moved']=False`!)
            moved_any = o["task"] & groups.on & new.on & ~paid_ref & far & live[:, None]
            paid_mv = moved_any
            # Anti-AI-god ping-pong detection: reversing a zone move back toward previous cell within <= 30s!
            prev_n = torch.sqrt(prev_mv_dx * prev_mv_dx + prev_mv_dz * prev_mv_dz).clamp(min=1e-6)
            cur_n = torch.sqrt(mv_d2).clamp(min=1e-6)
            cos_rev = (mv_dx * prev_mv_dx + mv_dz * prev_mv_dz) / (cur_n * prev_n)
            is_pp = paid_mv & ((float(sec) - prev_mv_sec) <= 30.5) & (prev_n >= move_m * 0.5) & (cos_rev < -0.3)
            prev_mv_dx = torch.where(paid_mv, mv_dx, torch.where(paid_ref, torch.zeros_like(prev_mv_dx), prev_mv_dx))
            prev_mv_dz = torch.where(paid_mv, mv_dz, torch.where(paid_ref, torch.zeros_like(prev_mv_dz), prev_mv_dz))
            prev_mv_sec = torch.where(paid_mv, torch.full_like(prev_mv_sec, float(sec)), prev_mv_sec)
            # Physical volley-loss cost ONLY when moving a shooter group that ALREADY has a genuine legal firing target
            # (checked via `SG.legal_ranged` -> excludes shooters in melee or direct-fire with blocked LOS!)
            is_sh_u = SG.is_missile_infantry(card)
            mem_b = (new.member[:, None, :] == torch.arange(G, device=device)[None, :, None])
            mem_cnt = mem_b.float().sum(2).clamp(min=1.0)
            sh_grp = new.on & ((mem_b & is_sh_u[:, None, :]).float().sum(2) >= 0.5 * mem_cnt)
            I_tr = TR.I
            u_own_al = (raw_t[..., I_tr["alive"]] > 0) & (raw_t[..., I_tr["side"]].round().long() == 1)
            u_sh_own = u_own_al & is_sh_u
            if bool(u_sh_own.any()):
                u_leg_sh, _ = SG.legal_ranged(
                    raw_t, card, u_sh_own, u_own_al, cap_expendable=True,
                    contextual_open=engine.ctx_open, screen_open=engine.screen_open,
                    nav_list=nav_list, unit_height=st.u.get("height"),
                )
                has_shot_u = u_leg_sh.any(dim=2)
            else:
                has_shot_u = torch.zeros_like(u_sh_own)
            sh_grp_can_shoot = (mem_b & has_shot_u[:, None, :]).any(dim=2)
            paid_sh_mv = moved_any & sh_grp & sh_grp_can_shoot

            # Physical melee-zone stacking penalty: discourage MOVING a melee group onto another melee group's cell (<45m)
            # (only charges pairs where >=1 group actively moved this tick so `KEEP` groups aren't taxed repeatedly!)
            is_lord_u = (card[..., TS.LORD_CARD] > 0.5)
            is_mel_u = (~is_sh_u) & (~is_lord_u)
            mel_grp = new.on & ((mem_b & is_mel_u[:, None, :]).float().sum(2) >= 0.5 * mem_cnt)
            tri_g = torch.triu(torch.ones((G, G), dtype=torch.bool, device=device), diagonal=1)[None]
            gd2 = (new.cx[:, :, None] - new.cx[:, None, :]) ** 2 + (new.cz[:, :, None] - new.cz[:, None, :]) ** 2
            moved_pair = paid_mv[:, :, None] | paid_mv[:, None, :]
            z_ov_cnt = (mel_grp[:, :, None] & mel_grp[:, None, :] & tri_g & (gd2 < 45.0 * 45.0) & moved_pair).sum(dim=(1, 2)).float()
            stats["zone_ov"] += float((z_ov_cnt * live.float()).sum().item())

            r_acc = (
                r_acc
                - float(reform_pen) * paid_ref.sum(1).float()
                - float(move_pen) * paid_mv.sum(1).float()
                - float(pingpong_pen) * is_pp.sum(1).float()
                - float(sh_move_pen) * paid_sh_mv.sum(1).float()
                - float(zone_ov_pen) * (z_ov_cnt.clamp(max=3.0) * live.float())
            )

            stats["decisions"] += int(live.sum())
            stats["reforms"] += float(paid_ref.sum())
            stats["moves"] += float((o["task"] & o["moved"] & live[:, None]).sum())
            stats["moves_far"] += float(paid_mv.sum())
            stats["pingpongs"] += float(is_pp.sum())
            stats["keeps"] += float((groups.on & (o["act"]["keep"] == GR.KEEP) & live[:, None]).sum())
            stats["groups_on"] += float((new.on & live[:, None]).sum())
            stats["destroy_groups"] += float((new.on & (new.verb == 0) & live[:, None]).sum())
            stats["hold_groups"] += float((new.on & (new.verb == 1) & live[:, None]).sum())

            new.age = torch.where(new.on, new.age + every, new.age)
            parcels, idx = engine.apply_operative(
                new, o["task"] & live[:, None], o["moved"], raw_t,
                card=card, prev_groups=groups, bounds=st.bounds, is_first=(op_step_idx == 1),
            )
            if check_parcels and idx.numel():
                errs = PC.check(raw_t, parcels, OEN.field_dict(axes, None))
                stats["parcels"] += len(errs)
                stats["parcel_errors"] += sum(1 for e in errs if e)
            if check_parcels:
                engine.record_audit(raw_t, OEN.field_dict(axes, None), is_t0=False)
                stats["audit_errors"] = int(engine.audit_errors)
            groups = new

            if use_sp:
                if axes_en is None:
                    axes_en = FR.Axes.of(raw2_t, side2_t, st.bounds)
                groups_en.drop_dead(raw2_t)
                inp_en = OIN.build(raw2_t, card, side2_t, axes_en, groups_en, cmd2_t, bounds=st.bounds, K=K)
                if sp_rel_backbone is not None:
                    inp_en["rel_h"] = sp_rel_backbone(raw2_t, card, side2_t, axes=axes_en, bounds=st.bounds)["h"]
                    inp_en["rel_mix"] = float(sp_rel_mix)
                ctx_en = ONN.ctx_of(inp_en, raw2_t, axes_en, groups_en)
                o_en, _ = sp_op_net(
                    inp_en, ctx_en, greedy=False, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=max_changes, g_order=g_ord,
                )
                new_en = o_en["new"]
                live_en = (~fin_now) & sp_mask_b & ctx_en.own.any(1)
                new_en.age = torch.where(new_en.on, new_en.age + every, new_en.age)
                engine_en.apply_operative(
                    new_en, o_en["task"] & live_en[:, None], o_en["moved"], raw2_t,
                    card=card, prev_groups=groups_en, bounds=st.bounds, is_first=(op_step_idx == 1),
                )
                groups_en = new_en

        if sec % t_every == 0:
            engine.tick_tactic(raw_t, card, st.bounds, now=float(sec), sim=st)
            units.write(engine.tac)
            if use_sp:
                engine_en.tick_tactic(raw2_t, card, st.bounds, now=float(sec), sim=st)
                units_en.write(engine_en.tac)

        # 1-second unit script step (EXACT same pipeline as WH3 HybridChain!)
        raw_u = raw_t[..., :TR.BASE]
        ar = {k: units.area[k] for k in ("x", "z", "b", "front", "depth")}
        from net.unit import decode as Dc
        from net.unit import view as V
        inside = Dc.signed_dist(raw_u[..., V.I["x"]], raw_u[..., V.I["z"]], ar) >= 0
        units.arrived = units.arrived | (inside & own_mask)
        live_u = own_mask & (raw_u[..., V.I["alive"]] > 0) & ~(raw_u[..., V.I["r"]] > 0)
        now_t = torch.full_like(units.born, float(sec))
        ord_u = units.script_order(raw_u, ar, now_t)
        intended = units.net.intend(raw_u, ord_u, live_u)
        intended = HR.snap_passable_orders(intended, raw_u, live_u, ar, engine.tac._pos_nav)
        units.note_sent(intended, live_u, now_t)
        out_o = units.gate.apply(intended, live_u)
        out_o = engine.apply_blast_safety(out_o, raw_t, card)
        units.intended = out_o

        # Step simulator 1 full second (constant Tensor hold_fire prevents sim_step recompilation!)
        en_o = en_fn(st)
        if use_sp:
            raw2_u = raw2_t[..., :TR.BASE]
            ar_en = {k: units_en.area[k] for k in ("x", "z", "b", "front", "depth")}
            inside_en = Dc.signed_dist(raw2_u[..., V.I["x"]], raw2_u[..., V.I["z"]], ar_en) >= 0
            units_en.arrived = units_en.arrived | (inside_en & en_mask)
            live_en_u = en_mask & sp_mask_b[:, None] & (raw2_u[..., V.I["alive"]] > 0) & ~(raw2_u[..., V.I["r"]] > 0)
            ord_en = units_en.script_order(raw2_u, ar_en, now_t)
            int_en = units_en.net.intend(raw2_u, ord_en, live_en_u)
            int_en = HR.snap_passable_orders(int_en, raw2_u, live_en_u, ar_en, engine_en.tac._pos_nav)
            units_en.note_sent(int_en, live_en_u, now_t)
            en_o_sp = units_en.gate.apply(int_en, live_en_u)
            en_o_sp = engine_en.apply_blast_safety(en_o_sp, raw2_t, card)
            units_en.intended = en_o_sp
            en_o = O.merge(en_o, en_o_sp, sp_mask_b[:, None])

        # CRITICAL: O.merge(first, second, use_second) takes `second` where use_second is True -> en_mask (`side == 2`)!
        o_step = O.merge(out_o, en_o, en_mask)
        if o_step.hold_fire is None:
            o_step = O.Orders(
                o_step.kind, o_step.x, o_step.z, o_step.target, o_step.run,
                o_step.ability, o_step.cast_target, o_step.face, o_step.width,
                hold_fire=hf_zero,
            )
        keep_mask = own_mask | (en_mask & sp_mask_b[:, None])
        for s_i in range(steps):
            sim_step(st, o_step, P)
            if s_i + 1 < steps:
                # Only deliver new orders on tick 0; KEEP on sub-ticks 1..steps-1 for gated neural sides
                o_step = O.Orders(
                    torch.where(keep_mask, torch.full_like(o_step.kind, O.KEEP), o_step.kind),
                    o_step.x, o_step.z, o_step.target, o_step.run, o_step.ability, o_step.cast_target, o_step.face, o_step.width,
                    hold_fire=o_step.hold_fire,
                )

    # Finalize last decision reward + frozen terminal snapshots + PROPER bootstrap `last_value` on unfinished battles!
    fin_end, win_end, loss_end = _battle_done_and_winner(st)
    cur_trade = BR.trade_score(st, st_root)
    done_now_e = fin_end | stalled
    just_snap_e = done_now_e & ~term_seen
    if bool(just_snap_e.any()):
        is_st_se = stalled & ~fin_end
        is_att_se = (st.attacker == 1)
        term_win = torch.where(just_snap_e, win_end, term_win)
        term_loss = torch.where(just_snap_e, loss_end | (is_st_se & is_att_se), term_loss)
        term_stall = torch.where(just_snap_e, is_st_se, term_stall)
        term_rout_done = torch.where(just_snap_e, fin_end & ~is_st_se, term_rout_done)
        term_trade = torch.where(just_snap_e, cur_trade, term_trade)
        term_seen = term_seen | just_snap_e
    done_end = term_seen
    is_att_b = (st.attacker == 1)
    is_timeout_h = (int(horizon_s) >= int(battle_limit_s))
    timeout_end = (torch.full((B,), is_timeout_h, dtype=torch.bool, device=device)) & (~term_seen)
    if d >= 0:
        cur_trade_e = torch.where(term_seen, term_trade, cur_trade)
        d_tr = cur_trade_e - prev_trade
        live_last = valid_m[d] & ~term_paid
        live_last_pen = live_last & ~term_seen
        raw_end_r = seer.raw(st)
        sh_ov_h_e = _shooter_overlap(raw_end_r, card, dist_m=16.0)
        m_blob_e = _melee_blob_score(raw_end_r, card, own_side=1, dist_m=18.0)
        is_lord_e = (card[..., TS.LORD_CARD] > 0.5)
        own_st_e = (raw_end_r[..., TR.I["alive"]] > 0) & ~(raw_end_r[..., TR.I["r"]] > 0) & ~(raw_end_r[..., TR.I["s"]] > 0) & own_mask
        has_own_l_e = (own_mask & is_lord_e).any(dim=1)
        lord_up_e = (own_st_e & is_lord_e).any(dim=1)
        nl_tot_e = (own_mask & ~is_lord_e).float().sum(dim=1).clamp(min=1.0)
        nl_frac_e = (own_st_e & ~is_lord_e).float().sum(dim=1) / nl_tot_e
        just_lord_e = live_last_pen & has_own_l_e & (~lord_up_e) & (~lord_lost_paid) & (nl_frac_e >= 0.40)
        lord_lost_paid = lord_lost_paid | just_lord_e
        r_acc = (
            r_acc
            + live_last.float() * (1.0 * d_tr)
            - live_last_pen.float() * (
                float(sh_ov_pen) * sh_ov_h_e.clamp(max=2.0)
                + float(blob_pen) * m_blob_e.clamp(max=4.0)
            )
            - float(early_lord_pen) * just_lord_e.float()
        )
        just_fin = (done_end | timeout_end) & ~term_paid
        if bool(just_fin.any()):
            is_st_e = term_stall
            w_e = term_win
            l_e = term_loss & ~(is_st_e & is_att_b)
            is_to_e = timeout_end & ~done_end
            if fair_timeout:
                # Fair WH3-aligned timeout: neither side wins on 900s draw; small -0.5 draw penalty nudges decisive wins!
                term_win = torch.where(just_fin, w_e, term_win)
                term_loss = torch.where(just_fin, l_e | (is_st_e & is_att_b), term_loss)
                term_trade = torch.where(just_fin, cur_trade_e, term_trade)
                t_bon = _terminal_bonus(w_e, l_e, is_st_e, torch.zeros_like(is_to_e), is_att_b, win_bonus, stall_pen)
                t_bon = torch.where(is_to_e & ~w_e & ~l_e & ~is_st_e, torch.full_like(t_bon, -0.5), t_bon)
            else:
                to_win = is_to_e & (~is_att_b)
                to_loss = is_to_e & is_att_b
                term_win = torch.where(just_fin, w_e | to_win, term_win)
                term_loss = torch.where(just_fin, l_e | to_loss | (is_st_e & is_att_b), term_loss)
                term_trade = torch.where(just_fin, cur_trade_e, term_trade)
                t_bon = _terminal_bonus(w_e, l_e, is_st_e, is_to_e, is_att_b, win_bonus, stall_pen)
            r_acc = r_acc + just_fin.float() * t_bon
            term_paid = term_paid | just_fin
        rew[d] = r_acc
        done_m[d] = valid_m[d] & (done_end | timeout_end)

    final_win = torch.where(term_paid | term_seen, term_win, win_end)
    final_loss = torch.where(term_paid | term_seen, term_loss, loss_end)
    final_stall = torch.where(term_paid | term_seen, term_stall, stalled & ~fin_end)
    final_rout_done = torch.where(term_seen, term_rout_done, fin_end & ~final_stall)
    final_timeout = timeout_end
    final_done = final_rout_done
    final_trade = torch.where(term_paid | term_seen, term_trade, cur_trade)

    D = d + 1
    last_val = torch.zeros(B, device=device)
    if critic is not None and bool((~(done_end | timeout_end)).any()):
        raw_end = seer.raw(st)
        destroy, esc_e = HR.maybe_escalate_attacker(st.attacker, raw_end, destroy, horizon_s, own_side=1)
        if esc_e:
            cmd_t = HR.command_vec(destroy, device)
        groups.drop_dead(raw_end)
        inp_end = OIN.build(raw_end, card, side_t, axes, groups, cmd_t, bounds=st.bounds, K=K)
        if rel_backbone is not None:
            inp_end["rel_h"] = rel_backbone(raw_end, card, side_t, axes=axes, bounds=st.bounds)["h"]
            inp_end["rel_mix"] = float(rel_mix)
        lv = critic(inp_end)
        last_val = torch.where(~(done_end | timeout_end), lv, torch.zeros_like(lv))

    n_dec = max(stats["decisions"], 1)
    ct_valid = first_contact_t[had_contact]
    by_opp = {}
    for opp_nm in sorted(set(en_scripts)):
        sel_o = [i for i, x in enumerate(en_scripts) if x == opp_nm]
        if sel_o:
            by_opp[opp_nm] = {
                "n": len(sel_o),
                "trade": round(float(final_trade[sel_o].mean().item()), 4),
                "win": round(float(final_win[sel_o].float().mean().item()), 3),
                "loss": round(float(final_loss[sel_o].float().mean().item()), 3),
                "stall": round(float(final_stall[sel_o].float().mean().item()), 3),
                "done": round(float(final_done[sel_o].float().mean().item()), 3),
                "contact": round(float(had_contact[sel_o].float().mean().item()), 3),
            }
    gh_tot = max(sum(stats["grp_hist"].values()), 1)
    grp_dist = {k: round(v / gh_tot, 3) for k, v in stats["grp_hist"].items()}
    att_m = (st.attacker == 1)
    def_m = ~att_m
    att_wr = round(float(final_win[att_m].float().mean().item()), 3) if bool(att_m.any()) else 0.0
    def_wr = round(float(final_win[def_m].float().mean().item()), 3) if bool(def_m.any()) else 0.0
    out_stats = {
        "battles": B,
        "decisions": stats["decisions"],
        "trade_mean": round(float(final_trade.mean().item()), 4),
        "win_rate": round(float(final_win.float().mean().item()), 3),
        "true_win_rate": round(float((final_win & ~final_timeout).float().mean().item()), 3),
        "att_win_rate": att_wr,
        "def_win_rate": def_wr,
        "loss_rate": round(float(final_loss.float().mean().item()), 3),
        "done_rate": round(float(final_done.float().mean().item()), 3),
        "timeout_rate": round(float(final_timeout.float().mean().item()), 3),
        "stall_rate": round(float(final_stall.float().mean().item()), 3),
        "contact_rate": round(float(had_contact.float().mean().item()), 3),
        "contact_t_mean": round(float(ct_valid.mean().item()), 1) if ct_valid.numel() else None,
        "groups_mean": round(stats["groups_on"] / n_dec, 2),
        "grp_dist": grp_dist,
        "destroy_grp_share": round(stats["destroy_groups"] / max(stats["groups_on"], 1.0), 3),
        "moves_per_battle": round(stats["moves"] / B, 2),
        "moves_far_per_battle": round(stats["moves_far"] / B, 2),
        "keep_share": round(stats["keeps"] / max(stats["keeps"] + stats["moves"] + stats["reforms"], 1.0), 3),
        "pingpongs_per_battle": round(stats["pingpongs"] / B, 2),
        "reforms_per_battle": round(stats["reforms"] / B, 2),
        "sh_overlap": round(stats["sh_overlap"] / max(n_dec, 1), 3),
        "melee_blob": round(stats["melee_blob"] / max(n_dec, 1), 3),
        "zone_ov": round(stats["zone_ov"] / max(n_dec, 1), 3),
        "orders_per_unit_min": round(float(units.gate.per_minute(own_mask).mean().item()), 2),
        "parcel_errors": stats["parcel_errors"],
        "audit_errors": int(engine.audit_errors),
        "reward_mean": round(float(rew[:D].sum().item()) / B, 4),
        "ent_per_choice": round(sum(stats["ent"].values()) / max(stats["n_choices"], 1.0), 4),
        "by_opp": by_opp,
    }

    traj = None
    if keep_traj and D > 0:
        traj = {
            "raw": torch.stack(store["raw"]),
            "groups": GR.Groups.stack(store["groups"]),
            "act": {k: torch.stack([a[k] for a in store["act"]]) for k in store["act"][0]},
            "g_order": store["g_order"],
            "lp": lp_old[:D],
            "lp_head": {h: v[:D] for h, v in lp_head_old.items()},
            "value": val[:D],
            "reward": rew[:D],
            "done": done_m[:D],
            "valid": valid_m[:D],
            "last_value": last_val,
            "card": card,
            "side": side_t,
            "command": torch.stack(store["cmd"], dim=0),
            "destroy": destroy,
            "axes": axes,
            "bounds": st.bounds,
            "K": K,
            "rel_backbone": rel_backbone,
            "rel_mix": float(rel_mix),
        }
    return traj, out_stats


def rebuild_minibatch(traj: Dict[str, Any], di: torch.Tensor, bi: torch.Tensor):
    raw = traj["raw"][di, bi]
    g = traj["groups"].take((di, bi))
    axes = traj["axes"].take(bi)
    cmd = traj["command"][di, bi] if traj["command"].dim() == 3 else traj["command"][bi]
    inp = OIN.build(raw, traj["card"][bi], traj["side"][bi], axes, g, cmd,
                    bounds=traj["bounds"], K=traj["K"])
    rel_bb = traj.get("rel_backbone")
    if rel_bb is not None:
        with torch.no_grad():
            inp["rel_h"] = rel_bb(raw, traj["card"][bi], traj["side"][bi], axes=axes, bounds=traj["bounds"])["h"]
            inp["rel_mix"] = float(traj.get("rel_mix", 0.0))
    ctx = ONN.ctx_of(inp, raw, axes, g)
    act = {k: v[di, bi] for k, v in traj["act"].items()}
    return inp, ctx, act


def update_school(
    net: ONN.OperativeNet,
    critic: ONN.OperativeCritic,
    opt: torch.optim.Optimizer,
    traj: Dict[str, Any],
    device: str,
    *,
    epochs: int = 3,
    minibatch: int = 16,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
) -> Dict[str, Any]:
    """Phase 1 ("School"): DAgger imitation on all active decision ticks + critic value pre-training."""
    adv, ret = ppo.gae(traj["reward"], traj["value"], traj["done"], traj["last_value"], 0.99, 0.95)
    d_idx, b_idx = traj["valid"].nonzero(as_tuple=True)
    M = int(d_idx.shape[0])
    if M == 0:
        return {"teach_loss": 0.0, "v_loss": 0.0, "samples": 0}
    r_all = ret[d_idx, b_idx]
    pa = [p for p in net.parameters() if p.requires_grad]
    pc = [p for p in critic.parameters() if p.requires_grad]

    t_losses, v_losses, closed_tot = [], [], 0.0
    agree_acc: Dict[str, List[float]] = {h: [] for h in ONN.HEADS}
    preds, rets = [], []

    # Precompute `(inp, ctx)` ONCE per decision tick `dv` (6x faster than rebuilding 32x32 map tensors every epoch!)
    unique_d = torch.unique(d_idx).tolist()
    cached_d = {}
    with torch.no_grad():
        for dv in unique_d:
            sel = (d_idx == dv).nonzero()[:, 0]
            di_d, bi_d = d_idx[sel], b_idx[sel]
            inp_d, ctx_d, _ = rebuild_minibatch(traj, di_d, bi_d)
            g_ord = traj["g_order"][int(dv)]
            des_d = (traj["command"][di_d, bi_d, 0] > 0.5) if traj["command"].dim() == 3 else traj["destroy"][bi_d]
            act_t, lab_t = HT.teacher_targets(inp_d, ctx_d, des_d, max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord)
            cached_d[int(dv)] = (inp_d, ctx_d, act_t, lab_t, r_all[sel], g_ord)

    for _ in range(epochs):
        random.shuffle(unique_d)
        for dv in unique_d:
            inp_d, ctx_d, act_t, lab_t, ret_d, g_ord = cached_d[int(dv)]
            out_t, _ = net(
                inp_d, ctx_d, act=act_t, labels=lab_t,
                verbs_open=HR.HYBRID_VERBS_OPEN,
                max_changes=max_changes,
                g_order=g_ord,
            )
            te = out_t["teach"]
            n_te = max(float(te["n"]), 1.0)
            tl = te["term"] / n_te
            v = critic(inp_d)
            vl = F.mse_loss(v, ret_d)
            w_t = 1.5 if int(dv) == 0 else 1.0
            loss = w_t * tl + 0.5 * vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pa, 1.0)
            torch.nn.utils.clip_grad_norm_(pc, 1.0)
            opt.step()
            t_losses.append(float(tl.detach()))
            v_losses.append(float(vl.detach()))
            closed_tot += float(te.get("closed", 0.0))
            preds.append(v.detach())
            rets.append(ret_d)
            for h in ONN.HEADS:
                hn = float(te[f"{h}_n"])
                if hn > 0:
                    agree_acc[h].append(float(te[f"{h}_ok"]) / hn)

    ev = float(ppo.explained_variance(torch.cat(preds), torch.cat(rets))) if preds else 0.0
    return {
        "teach_loss": round(float(np.mean(t_losses)), 4) if t_losses else 0.0,
        "v_loss": round(float(np.mean(v_losses)), 4) if v_losses else 0.0,
        "ev": round(ev, 3),
        "closed": round(closed_tot, 1),
        "samples": M,
        "agree": {h: (round(float(np.mean(v)), 3) if v else None) for h, v in agree_acc.items()},
    }


def update_ppo(
    net: ONN.OperativeNet,
    critic: ONN.OperativeCritic,
    school_net: ONN.OperativeNet,
    opt_a: torch.optim.Optimizer,
    opt_c: torch.optim.Optimizer,
    traj: Dict[str, Any],
    device: str,
    *,
    critic_only: bool = False,
    epochs: int = 3,
    minibatch: int = 16,
    clip_eps: float = 0.15,
    beta_kl: float = 0.03,
    ent_coef: float = 0.004,
    target_kl: float = 0.04,
    gamma: float = 0.995,
    lam: float = 0.98,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    accum_ticks: int = 4,
    school_rel_backbone: Optional[Any] = None,
    school_rel_mix: float = 0.0,
) -> Dict[str, Any]:
    """Phase 2 ("Free PPO"):
      - Per-head clipped PPO surrogate + independent unclipped joint KL safety guard
      - Exact categorical KL(pi_cur || pi_school) anchor on visited prefixes (zero MC variance!)
      - Choice-normalized entropy (`ent_sum / n_choices`) so entropy never rewards extra moves/groups
      - Separate `old->new` approx KL early stopping."""
    adv, ret = ppo.gae(traj["reward"], traj["value"], traj["done"], traj["last_value"], float(gamma), float(lam))
    d_idx, b_idx = traj["valid"].nonzero(as_tuple=True)
    M = int(d_idx.shape[0])
    if M == 0:
        return {"pi_loss": 0.0, "v_loss": 0.0, "samples": 0}
    a_all = adv[d_idx, b_idx].float()
    a_all = (a_all - a_all.mean()) / (a_all.std() + 1e-8)
    r_all = ret[d_idx, b_idx].float()
    lp_all = traj["lp"][d_idx, b_idx].float()
    lp_h_all = {h: traj["lp_head"][h][d_idx, b_idx].float() for h in ONN.HEADS} if "lp_head" in traj else None

    pa = [p for p in net.parameters() if p.requires_grad]
    pc = [p for p in critic.parameters() if p.requires_grad]
    unique_d = torch.unique(d_idx).tolist()

    pi_ls, v_ls, kl_schs, kl_olds, clips, ents = [], [], [], [], [], []
    preds, rets = [], []
    stop_actor = False
    opt_steps = 0

    # Build (inp, ctx, act) on the fly per `dv` so H=900s (60 ticks x B=64) NEVER OOMs VRAM!
    # Cache only lightweight `kl_ref` on CPU when `not critic_only` (~10 MB total).
    dv_slices = {}
    kl_ref_cpu = {}
    with torch.no_grad():
        for dv in unique_d:
            sel = (d_idx == dv).nonzero()[:, 0]
            lph_d = ({h: lp_h_all[h][sel] for h in ONN.HEADS} if lp_h_all is not None else None)
            dv_slices[int(dv)] = (d_idx[sel], b_idx[sel], a_all[sel], r_all[sel], lp_all[sel], traj["g_order"][int(dv)], lph_d)
            if not critic_only and float(beta_kl) > 0.0:
                di_d, bi_d = dv_slices[int(dv)][0], dv_slices[int(dv)][1]
                inp_d, ctx_d, act_d = rebuild_minibatch(traj, di_d, bi_d)
                if school_rel_backbone is not None:
                    inp_sch = dict(inp_d)
                    inp_sch["rel_h"] = school_rel_backbone(
                        traj["raw"][di_d, bi_d], traj["card"][bi_d], traj["side"][bi_d],
                        axes=traj["axes"].take(bi_d), bounds=traj["bounds"],
                    )["h"]
                    inp_sch["rel_mix"] = float(school_rel_mix)
                elif "rel_h" in inp_d or "rel_mix" in inp_d:
                    inp_sch = {k: v for k, v in inp_d.items() if k not in ("rel_h", "rel_mix")}
                else:
                    inp_sch = inp_d
                res_sch, _ = school_net(
                    inp_sch, ctx_d, act=act_d,
                    verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=max_changes,
                    g_order=dv_slices[int(dv)][5],
                    collect_kl=True,
                    strict_given=True,
                )
                if res_sch.get("masked_given") is not None and bool(res_sch["masked_given"].any()):
                    raise RuntimeError(
                        f"Incompatible strict replay against school_net at dv={int(dv)}: "
                        f"masked_given={int(res_sch['masked_given'].sum().item())}"
                    )
                kl_ref_cpu[int(dv)] = [(nm_r, lg_r.detach().cpu(), u_r.detach().cpu()) for nm_r, lg_r, u_r in res_sch["kl_steps"]]
                del inp_d, ctx_d, act_d, res_sch

    acc_k = max(1, int(accum_ticks))
    H_NORM = 4.0  # Fixed constant head scale so KEEP-only ticks and MOVE ticks keep exact equal per-choice PG weight!
    for _ in range(epochs):
        random.shuffle(unique_d)
        # Chunk ticks into accumulation windows and weight EVERY tick by `n_tick / n_window` so every valid
        # transition across early (64 alive) and late (12 alive) ticks gets exact equal weight!
        chunks = [unique_d[i:i + acc_k] for i in range(0, len(unique_d), acc_k)]
        for ch_ticks in chunks:
            win_n = float(sum(int(dv_slices[int(dv)][0].numel()) for dv in ch_ticks))
            if win_n <= 0.0:
                continue
            opt_c.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            a_did = False
            c_did = False
            c_bad = False
            chunk_kl_pc: List[float] = []
            chunk_kl_jt: List[float] = []
            for dv in ch_ticks:
                di_d, bi_d, adv_d, ret_d, lp_d, g_ord, lph_d = dv_slices[int(dv)]
                w_tick = float(di_d.numel()) / win_n
                inp_d, ctx_d, act_d = rebuild_minibatch(traj, di_d, bi_d)

                # Critic update (sample-weighted across accumulation window)
                v = critic(inp_d).float()
                vl = F.mse_loss(v, ret_d)
                if not bool(torch.isfinite(vl)):
                    opt_c.zero_grad(set_to_none=True)
                    c_did = False
                    c_bad = True
                elif not c_bad:
                    (vl * w_tick).backward()
                    c_did = True
                    v_ls.append(float(vl.detach()))
                    preds.append(v.detach())
                    rets.append(ret_d)

                if critic_only or stop_actor:
                    continue

                # Actor PPO update: exact per-head trust region + independent true joint-KL guard + exact school KL
                need_kl = float(beta_kl) > 0.0 and int(dv) in kl_ref_cpu
                res_cur, _ = net(
                    inp_d, ctx_d, act=act_d,
                    verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=max_changes,
                    g_order=g_ord,
                    collect_kl=need_kl,
                    strict_given=True,
                )

                mg = res_cur.get("masked_given")
                if (mg is not None and bool(mg.any())) or (not bool(torch.isfinite(res_cur["lp"]).all())):
                    print(
                        f"[ppo skip] incompatible strict replay at dv={int(dv)}: "
                        f"masked_given={int(mg.sum().item()) if mg is not None else 0}",
                        flush=True,
                    )
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                    continue

                n_ch = res_cur["n_choices"].float().clamp(min=1.0)
                # Independent true joint Schulman KL from UNCLIPPED saved joint `lp_d` (prevents silent joint drift!)
                log_r_j_raw = res_cur["lp"].float() - lp_d
                if not bool(torch.isfinite(log_r_j_raw).all()):
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                    continue
                log_r_j = log_r_j_raw.clamp(-4.0, 4.0)
                kl_j_vec = torch.expm1(log_r_j_raw.detach()) - log_r_j_raw.detach()
                if not bool(torch.isfinite(kl_j_vec).all()):
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                    continue
                kl_old_joint_true = float(kl_j_vec.mean().item())
                kl_old_pc_pre = float((kl_j_vec / n_ch).mean().item())
                if (not math.isfinite(kl_old_joint_true)) or kl_old_pc_pre > float(target_kl) * 2.0 or kl_old_joint_true > 0.30:
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                    continue

                if lph_d is not None and "lp_head" in res_cur:
                    pi_sum = torch.zeros_like(adv_d)
                    clip_num = 0.0
                    clip_den = 0.0
                    for h in ONN.HEADS:
                        nh = res_cur["n_head"][h].float()
                        has_h = nh > 0.5
                        if not bool(has_h.any()):
                            continue
                        has_f = has_h.float()
                        lr_h = (res_cur["lp_head"][h].float() - lph_d[h]).clamp(-4.0, 4.0)
                        r_h = lr_h.exp()
                        s1_h = r_h * adv_d
                        s2_h = r_h.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_d
                        pi_sum = pi_sum - torch.minimum(s1_h, s2_h) * has_f
                        clip_num += float((((r_h.detach() - 1.0).abs() > clip_eps) & has_h).float().sum().item())
                        clip_den += float(has_f.sum().item())
                    pi_loss = pi_sum.mean() / H_NORM
                    clip_f = clip_num / max(clip_den, 1.0)
                else:
                    ratio = log_r_j.exp()
                    surr1 = ratio * adv_d
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_d
                    pi_loss = -torch.minimum(surr1, surr2).mean()
                    clip_f = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())

                if need_kl:
                    kl_ref_d = [(nm_r, lg_r.to(device), u_r.to(device)) for nm_r, lg_r, u_r in kl_ref_cpu[int(dv)]]
                    kl_sch = ONN.exact_kl_to_ref(res_cur["kl_steps"], kl_ref_d)
                else:
                    kl_sch = torch.zeros((), device=device)
                ent_sum = sum(res_cur["ent"].values()).float()
                ent_norm = (ent_sum / n_ch).mean()

                loss_a = pi_loss + float(beta_kl) * kl_sch - float(ent_coef) * ent_norm
                if not bool(torch.isfinite(loss_a)):
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                    continue
                (loss_a * w_tick).backward()
                a_did = True
                pi_ls.append(float(pi_loss.detach()))
                kl_schs.append(float(kl_sch.detach()))
                kl_olds.append(kl_old_pc_pre)
                clips.append(clip_f)
                ents.append(float(ent_norm.detach()))
                chunk_kl_pc.append(kl_old_pc_pre)
                chunk_kl_jt.append(kl_old_joint_true)

            if c_did and not c_bad:
                c_grads_ok = all((p.grad is None) or bool(torch.isfinite(p.grad).all()) for p in pc)
                if c_grads_ok:
                    c_gn = torch.nn.utils.clip_grad_norm_(pc, 1.0)
                    if bool(torch.isfinite(c_gn)):
                        opt_c.step()
                    else:
                        opt_c.zero_grad(set_to_none=True)
                else:
                    opt_c.zero_grad(set_to_none=True)
            if a_did and not stop_actor:
                a_grads_ok = all((p.grad is None) or bool(torch.isfinite(p.grad).all()) for p in pa)
                if not a_grads_ok:
                    opt_a.zero_grad(set_to_none=True)
                    a_did = False
                    stop_actor = True
                else:
                    a_gn = torch.nn.utils.clip_grad_norm_(pa, 0.8)
                    if not bool(torch.isfinite(a_gn)):
                        opt_a.zero_grad(set_to_none=True)
                        a_did = False
                        stop_actor = True
                    else:
                        opt_a.step()
                        opt_steps += 1
                        if (chunk_kl_pc and max(chunk_kl_pc) > float(target_kl)) or (chunk_kl_jt and max(chunk_kl_jt) > 0.25):
                            stop_actor = True

    ev = float(ppo.explained_variance(torch.cat(preds), torch.cat(rets))) if preds else 0.0
    _m = lambda xs: round(float(np.mean(xs)), 4) if xs else 0.0  # noqa: E731
    return {
        "pi_loss": _m(pi_ls),
        "v_loss": _m(v_ls),
        "ev": round(ev, 3),
        "kl_school": _m(kl_schs),
        "kl_old_pc": _m(kl_olds),
        "clip": _m(clips),
        "ent_pc": _m(ents),
        "actor_steps": opt_steps,
        "ticks": len(pi_ls),
        "samples": M,
    }


def save_hybrid_ckpt(
    path: Path,
    net: ONN.OperativeNet,
    critic: ONN.OperativeCritic,
    opt_state: dict,
    updates: int,
    meta: dict,
    *,
    source_ck: Optional[dict] = None,
    rel_backbone: Any = None,
    rel_mix: Optional[float] = None,
    widen_shooter_lord_targets: Optional[bool] = None,
    exported_from: Optional[Any] = None,
):
    if "weights" in path.parts and path.parent.name in PROTECTED_OP_DIRS:
        raise ValueError(f"Refusing to overwrite protected operative weights: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "kind": OC.KIND,
        "groups": int(ocfg()["groups"]),
        "net": net.state_dict(),
        "critic": critic.state_dict(),
        "opt": opt_state,
        "updates": int(updates),
        "hybrid_meta": meta,
    }
    explicit = {
        "rel_backbone": rel_backbone,
        "rel_mix": rel_mix,
        "widen_shooter_lord_targets": widen_shooter_lord_targets,
        "exported_from": exported_from,
    }
    net_extra = getattr(net, "_ckpt_extra", None)
    for k in OC.CHAMPION_EXTRA_KEYS:
        val = explicit[k]
        if val is None and isinstance(meta, dict) and k in meta and meta[k] is not None:
            val = meta[k]
        if val is None and isinstance(source_ck, dict) and k in source_ck and source_ck[k] is not None:
            val = source_ck[k]
        if val is None and hasattr(net, k) and getattr(net, k) is not None:
            val = getattr(net, k)
        if val is None and isinstance(net_extra, dict) and k in net_extra and net_extra[k] is not None:
            val = net_extra[k]
        if val is not None:
            if k == "rel_backbone" and isinstance(val, torch.nn.Module):
                val = val.state_dict()
            payload[k] = val
    torch.save(payload, path)


def _raw_sim_orders_for_compare(
    out_s,
    names: Sequence[str],
    side_l: Sequence[int],
    ctrl: Optional[set] = None,
    own: int = 1,
) -> List[Dict[str, Any]]:
    """Extract raw simulator `O.Orders` fields directly without `EX.orders_list()` normalization
    (preserves `ATTACK(target=-1)` so parity mismatches cannot be masked)."""
    from bridge.companion import exchange as EX
    kind = out_s.kind[0].detach().cpu().numpy()
    xs = out_s.x[0].detach().cpu().numpy()
    zs = out_s.z[0].detach().cpu().numpy()
    tgt = out_s.target[0].detach().cpu().numpy()
    run = out_s.run[0].detach().cpu().numpy()
    face = out_s.face[0].detach().cpu().numpy()
    width = out_s.width[0].detach().cpu().numpy()
    hf = None if out_s.hold_fire is None else out_s.hold_fire[0].detach().cpu().numpy()
    res: List[Dict[str, Any]] = []
    for i, nm in enumerate(names):
        if int(side_l[i]) != own:
            continue
        k_str = EX.KINDS[int(kind[i])]
        o: Dict[str, Any] = {"unit": nm, "kind": k_str}
        if k_str in ("hold", "move", "withdraw"):
            if float(face[i]) >= 0:
                o["face"] = round(float(face[i]), 2)
            if float(width[i]) >= 0:
                o["width"] = round(float(width[i]), 1)
        if k_str in ("move", "withdraw"):
            o.update(x=round(float(xs[i]), 1), z=round(float(zs[i]), 1), run=bool(run[i]) or k_str == "withdraw")
        elif k_str == "attack":
            ti = int(tgt[i])
            o["target"] = names[ti] if (0 <= ti < len(names)) else None
            o["run"] = bool(run[i])
        if hf is not None and bool(hf[i]):
            o["stop_fire"] = True
        if ctrl is not None and nm not in ctrl:
            o["out"] = True
        res.append(o)
    return res


def _decode_bridge_orders_for_compare(batch: str, move: int, orders: Sequence[Dict[str, Any]], mode: Optional[str] = None) -> List[Dict[str, Any]]:
    """Round-trip bridge orders through wire text (`orders_text -> parse_orders`), preserving `out=True` markers."""
    from bridge.companion import exchange as EX
    txt = EX.orders_text(batch, move, orders, mode=mode)
    parsed = EX.parse_orders(txt)
    assert parsed is not None, f"Failed to parse bridge orders_text for move={move}"
    wire = parsed["orders"]
    out: List[Dict[str, Any]] = []
    for o in orders:
        nm = str(o["unit"])
        if o.get("out"):
            assert nm not in wire, f"out=True unit {nm} leaked into orders_text!"
            out.append(dict(o))
        else:
            assert nm in wire, f"live unit {nm} missing from orders_text!"
            out.append({"unit": nm, **wire[nm]})
    return out


def _compare_preflight_orders(
    bridge_orders: Sequence[Dict[str, Any]],
    sim_orders: Any,
    *,
    names: Optional[Sequence[str]] = None,
    side_l: Optional[Sequence[int]] = None,
    ctrl: Optional[set] = None,
) -> List[str]:
    """Compare decoded bridge orders against raw simulator `O.Orders` (or order dicts) unit-by-unit."""
    if not isinstance(sim_orders, (list, tuple)):
        assert names is not None and side_l is not None, "names and side_l required when passing O.Orders"
        sim_orders = _raw_sim_orders_for_compare(sim_orders, names, side_l, ctrl=ctrl)
    b_map = {str(o["unit"]): o for o in bridge_orders}
    s_map = {str(o["unit"]): o for o in sim_orders}
    mism: List[str] = []
    if set(b_map.keys()) != set(s_map.keys()):
        mism.append(f"unit_keys_mismatch: bridge={sorted(b_map)} sim={sorted(s_map)}")
        return mism
    for nm in sorted(b_map):
        bo, so = b_map[nm], s_map[nm]
        if bool(bo.get("out", False)) != bool(so.get("out", False)):
            mism.append(f"{nm}: out {bool(bo.get('out', False))} != {bool(so.get('out', False))}")
        if bo.get("kind") != so.get("kind"):
            mism.append(f"{nm}: kind {bo.get('kind')} != {so.get('kind')}")
            continue
        if ("target" in bo) != ("target" in so) or bo.get("target") != so.get("target"):
            mism.append(f"{nm}: target {bo.get('target')} != {so.get('target')}")
        if bool(bo.get("run", False)) != bool(so.get("run", False)):
            mism.append(f"{nm}: run {bo.get('run')} != {so.get('run')}")
        if bool(bo.get("stop_fire", False)) != bool(so.get("stop_fire", False)):
            mism.append(f"{nm}: stop_fire {bo.get('stop_fire')} != {so.get('stop_fire')}")
        if bo.get("kind") in ("move", "withdraw"):
            dx = abs(float(bo.get("x", 0.0)) - float(so.get("x", 0.0)))
            dz = abs(float(bo.get("z", 0.0)) - float(so.get("z", 0.0)))
            if dx > 0.25 or dz > 0.25:
                mism.append(f"{nm}: xy ({bo.get('x')},{bo.get('z')}) != ({so.get('x')},{so.get('z')})")
        if ("face" in bo) != ("face" in so):
            mism.append(f"{nm}: face presence {('face' in bo)} != {('face' in so)}")
        elif "face" in bo:
            df = abs(((float(bo["face"]) - float(so["face"]) + 180.0) % 360.0) - 180.0)
            if df > 0.5:
                mism.append(f"{nm}: face {bo['face']} != {so['face']}")
        if ("width" in bo) != ("width" in so):
            mism.append(f"{nm}: width presence {('width' in bo)} != {('width' in so)}")
        elif "width" in bo and abs(float(bo["width"]) - float(so["width"])) > 0.25:
            mism.append(f"{nm}: width {bo['width']} != {so['width']}")
    return mism


def _build_preflight_doc(st20, *, batch: str = "battle_plan_test", move: int = 1, t_ms: int = 0, map_name: str = "brt_hills_01") -> Dict[str, Any]:
    """Build a valid WH3 bridge state doc from `st20` matching `bridge/companion/exchange.py` + `unit_input.py`."""
    from bridge.companion import exchange as EX
    u20 = st20.u
    N = int(st20.N)
    own_i = en_i = 0
    units_doc = []
    for sl in range(N):
        side_i = int(u20["side"][0, sl])
        if side_i == 0:
            continue
        k_str = str(st20.keys[0][sl])
        if side_i == 1:
            nm = "own_lord" if own_i == 0 else f"own_u_{own_i:02d}"
            own_i += 1
        else:
            nm = "enemy_lord" if en_i == 0 else f"enemy_u_{en_i:02d}"
            en_i += 1
        fat_idx = int(u20["fat"][0, sl]) if "fat" in u20 else 0
        fat_idx = max(0, min(fat_idx, len(EX.FATIGUE_LEVELS) - 1))
        units_doc.append({
            "n": nm,
            "key": k_str,
            "side": side_i,
            "x": float(u20["x"][0, sl]),
            "z": float(u20["z"][0, sl]),
            "b": float(u20["b"][0, sl]),
            "men": int(u20["men"][0, sl]),
            "hp": float(u20["hp"][0, sl]),
            "mp": float(u20["mp"][0, sl]),
            "ms": float(u20["ms"][0, sl]),
            "r": bool(u20["r"][0, sl]),
            "s": bool(u20["s"][0, sl]),
            "w": bool(u20["w"][0, sl]),
            "m": bool(u20["m"][0, sl]),
            "mv": bool(u20["mv"][0, sl]),
            "f": bool(u20["f"][0, sl]),
            "fire": bool(u20["fire"][0, sl]),
            "a": float(u20["a"][0, sl]),
            "fat": EX.FATIGUE_LEVELS[fat_idx],
            "v": bool(u20["vis"][0, sl]),
            "ow": float(u20["width"][0, sl]),
            "fx": [],
            "tr": False,
            "hid": False,
            "t": "",
        })
    return {
        "batch": batch,
        "move": int(move),
        "t": int(t_ms),
        "map": map_name,
        "attacker": int(st20.attacker[0].item()),
        "units": units_doc,
    }


def run_preflight(tac_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    """Verify ALL 5 Astra blockers BEFORE touching GPU:
      1. `choose(act=act)` replay exactness (`Δlp < 1e-4`, `ratio == 1.0`, `self_kl == 0.0`, `max_changes <= 3`).
      2. Teacher 20v20 smoke on `destroy` & `hold` (`parcel_errors == 0`, 5-10 live groups, real contact).
      3. `sim == HybridChain (WH3)` exact parity + `s2_positional_v2` `BattlePlan` handoff (no `KeyError: 'on'`)."""
    from types import SimpleNamespace
    from bridge.companion import exchange as EX
    from bridge.companion.hybrid_chain import HybridChain
    from net.unit import decode as Dc
    from net.unit import view as V

    t0 = time.time()
    P = load_params()
    tac_net = TK.restore(tac_ckpt, device=device)[0].eval()
    op_net = ONN.OperativeNet().to(device).eval()
    critic = ONN.OperativeCritic().to(device).eval()

    print("=== HYBRID-OP-V1 PREFLIGHT ===", flush=True)
    with torch.no_grad():
        # 1. Teacher 10v10 smoke (destroy + hold, flat) + parcel_errors == 0
        spec_sm = build_stage4_batch(4, 10, "flat", P, device, seed=901, destroy_prob=0.5)
        traj_t, st_t = play_hybrid_batch(spec_sm, None, critic, tac_net, P, device, horizon_s=60, teacher_prob=1.0, keep_traj=True)
        assert st_t["parcel_errors"] == 0, f"Teacher parcel errors: {st_t['parcel_errors']}"
        assert st_t["groups_mean"] >= 3.5, f"Too few groups: {st_t['groups_mean']}"
        print(f"  1. Teacher 10v10 smoke: {st_t}", flush=True)

        # 2. Network rollout + replay exactness + self-KL == 0.0 + max_changes <= 3!
        spec_n = build_stage4_batch(4, 10, "brt_hills_01", P, device, seed=902, destroy_prob=0.5)
        traj_n, st_n = play_hybrid_batch(spec_n, op_net, critic, tac_net, P, device, horizon_s=45, greedy=False, keep_traj=True)
        assert st_n["parcel_errors"] == 0, f"Net parcel errors: {st_n['parcel_errors']}"
        max_dlp = 0.0
        max_self_kl = 0.0
        for dv in range(traj_n["raw"].shape[0]):
            bi = torch.arange(4, device=device)
            di = torch.full_like(bi, dv)
            inp, ctx, act = rebuild_minibatch(traj_n, di, bi)
            g_ord = traj_n["g_order"][dv]
            r1, _ = op_net(inp, ctx, act=act, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True)
            r2, _ = op_net(inp, ctx, act=act, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord, collect_kl=True)
            dlp = float((r1["lp"] - traj_n["lp"][dv]).abs().max().item())
            skl = float(ONN.exact_kl_to_ref(r1["kl_steps"], r2["kl_steps"]).item())
            max_dlp = max(max_dlp, dlp)
            max_self_kl = max(max_self_kl, skl)
            if dv > 0:
                on_prev = traj_n["groups"].take((di, bi)).on
                k_act = act["keep"]
                cost_b = ((on_prev & (k_act == GR.MOVE)).sum(1) + 2 * (on_prev & (k_act == GR.REFORM)).sum(1))
                assert int(cost_b.max().item()) <= HR.HYBRID_MAX_CHANGES, f"Attention cap violated: {cost_b.tolist()}"
        assert max_dlp < 1e-4, f"Replay Δlp too high: {max_dlp}"
        assert max_self_kl < 1e-6, f"Self-KL non-zero: {max_self_kl}"
        print(f"  2. Replay exactness & cap: max_dlp={max_dlp:.2e} self_kl={max_self_kl:.2e} cap<=3 OK", flush=True)

        # 3. WH3 Bridge `HybridChain` + `s2_positional_v2` BattlePlan handoff + 1:1 raw & order parity!
        fake_plan = {"battle_plan_test": {"doctrine": "HOLD_CREST", "task": "hold", "initial_op_ptr": "KEEP", "groups": []}}
        hc = HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, plans=fake_plan, task="destroy", device=device)
        spec20 = build_stage4_batch(1, 20, "brt_hills_01", P, device, seed=903, fixed_destroy=False)
        st20 = spec20["st"]
        doc0 = _build_preflight_doc(st20, batch="battle_plan_test", move=1, t_ms=0, map_name="brt_hills_01")
        orders0, ms0, _ = hc.decide(doc0)
        assert hc.verb == "hold", f"BattlePlan task not picked up: {hc.verb}"
        assert hc.stats["parcel_errors"] == 0, f"HybridChain parcel errors: {hc.stats['parcel_errors']}"
        assert len(orders0) == 20, f"Expected 20 orders, got {len(orders0)}"
        assert hc.last_extra["n_groups"] >= 2, f"Expected live groups, got {hc.last_extra['n_groups']}"
        doc15 = dict(doc0, move=16, t=15000)
        orders15, ms15, _ = hc.decide(doc15)
        assert hc.stats["parcel_errors"] == 0

        # Independent simulator-side raw + order parity check at t=0 and t=15 on the exact same st20 & plan
        raw_sim = TR.Seer(P).raw(st20)
        raw_br = hc.seer.raw(doc0)
        max_front_diff = float((raw_br[0, :, V.I["front"]] - raw_sim[0, :, V.I["front"]]).abs().max().item())
        max_w_diff = float((raw_br[0, :, V.I["w"]] - raw_sim[0, :, V.I["w"]]).abs().max().item())
        max_ammo_diff = float((raw_br[0, :, V.I["ammo"]] - raw_sim[0, :, V.I["ammo"]]).abs().max().item())
        assert max_front_diff < 1e-3, f"Preflight raw front mismatch (bridge vs sim): {max_front_diff}"
        assert max_w_diff == 0.0, f"Preflight raw wavering mismatch (bridge vs sim): {max_w_diff}"
        assert max_ammo_diff < 1e-5, f"Preflight raw ammo mismatch (bridge vs sim): {max_ammo_diff}"

        G = int(ocfg()["groups"])
        N_p = int(raw_sim.shape[1])
        K_p = OEN.rows_of(N_p)
        card_sim = UT.cards(st20, device).float()
        side_sim = torch.ones(1, dtype=torch.long, device=device)
        bounds_sim = st20.bounds
        axes_sim = FR.Axes.of(raw_sim, side_sim, bounds_sim)
        destroy_sim = torch.tensor([False], dtype=torch.bool, device=device)
        cmd_sim = HR.command_vec(destroy_sim, device)
        plan_b = fake_plan["battle_plan_test"]
        groups_sim = HR.strategist_to_groups(raw_sim, card_sim, G, 1, destroy_sim, plan_dicts=[plan_b])
        nav_sim = _get_nav_map("brt_hills_01")
        eng_sim = HR.HybridTacticEngine(
            1, N_p, G, device, tac_net, greedy=True, nav_list=[nav_sim], unit_height=st20.u["height"],
        )
        eng_sim.apply_operative(groups_sim, groups_sim.on.clone(), torch.zeros_like(groups_sim.on), raw_sim, card=card_sim)
        names_p = [u["n"] for u in doc0["units"]]
        side_l_p = [int(u["side"]) for u in doc0["units"]]
        side_n_p = raw_sim[..., TR.I["side"]].round().long() == 1
        setup_sim = SimpleNamespace(
            st=st20, P=P, device=device, own=side_n_p,
            shooter=(st20.u["range"] > 0) & side_n_p, card=card_sim,
        )
        units_sim = LW.Units(
            setup_sim, SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True),
            False, targets=False, still=True, aim=True,
        )
        units_sim.gate = reissue.Gate(1, N_p, device)
        _ar_sim = units_sim.area
        _ar_sim["x"] = st20.u["x"].clone()
        _ar_sim["z"] = st20.u["z"].clone()
        _ar_sim["b"] = st20.u["b"].clone()
        _ar_sim["front"] = torch.full((1, N_p), 40.0, device=device)
        _ar_sim["depth"] = torch.full((1, N_p), 40.0, device=device)
        _ar_sim["on"] = side_n_p.clone()

        def _sim_parity_tick(sec_val: int, step_idx: int):
            nonlocal groups_sim
            groups_sim.drop_dead(raw_sim)
            inp_s = OIN.build(raw_sim, card_sim, side_sim, axes_sim, groups_sim, cmd_sim, bounds=bounds_sim, K=K_p)
            ctx_s = ONN.ctx_of(inp_s, raw_sim, axes_sim, groups_sim)
            o_s, _ = op_net(
                inp_s, ctx_s, greedy=True,
                verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=HR.HYBRID_MAX_CHANGES,
                g_order=HR.cyclic_g_order(step_idx, G),
            )
            new_s = o_s["new"]
            new_s.age = torch.where(new_s.on, new_s.age + int(ocfg()["decide_s"]), new_s.age)
            task_s = o_s["task"] & ctx_s.own.any(1)[:, None]
            eng_sim.apply_operative(new_s, task_s, o_s["moved"], raw_sim, card=card_sim, prev_groups=groups_sim, bounds=bounds_sim, is_first=(step_idx == 0))
            groups_sim = new_s
            eng_sim.tick_tactic(raw_sim, card_sim, bounds_sim, now=float(sec_val), sim=st20)
            units_sim.write(eng_sim.tac)
            raw_u_s = raw_sim[..., :TR.BASE]
            own_s = units_sim.setup.own
            ar_s = {k: units_sim.area[k] for k in ("x", "z", "b", "front", "depth")}
            inside_s = Dc.signed_dist(raw_u_s[..., V.I["x"]], raw_u_s[..., V.I["z"]], ar_s) >= 0
            units_sim.arrived = units_sim.arrived | (inside_s & own_s)
            live_s = own_s & (raw_u_s[..., V.I["alive"]] > 0) & ~(raw_u_s[..., V.I["r"]] > 0)
            now_s = torch.full_like(units_sim.born, float(sec_val))
            ord_s = units_sim.script_order(raw_u_s, ar_s, now_s)
            int_s = units_sim.net.intend(raw_u_s, ord_s, live_s)
            int_s = HR.snap_passable_orders(int_s, raw_u_s, live_s, ar_s, eng_sim.tac._pos_nav)
            units_sim.note_sent(int_s, live_s, now_s)
            out_s = units_sim.gate.apply(int_s, live_s)
            out_s = eng_sim.apply_blast_safety(out_s, raw_sim, card_sim)
            units_sim.intended = out_s
            ctrl_s = {
                names_p[i] for i in range(N_p)
                if side_l_p[i] == 1 and float(raw_u_s[0, i, V.I["alive"]]) > 0
                and not float(raw_u_s[0, i, V.I["r"]]) > 0 and not bool(st20.u["s"][0, i])
            }
            return out_s, ctrl_s

        sim_out0, sim_ctrl0 = _sim_parity_tick(0, 0)
        sim_out15, sim_ctrl15 = _sim_parity_tick(15, 1)
        br_dec0 = _decode_bridge_orders_for_compare("battle_plan_test", 1, orders0, mode=hc.MODE)
        br_dec15 = _decode_bridge_orders_for_compare("battle_plan_test", 16, orders15, mode=hc.MODE)
        mism0 = _compare_preflight_orders(br_dec0, sim_out0, names=names_p, side_l=side_l_p, ctrl=sim_ctrl0)
        mism15 = _compare_preflight_orders(br_dec15, sim_out15, names=names_p, side_l=side_l_p, ctrl=sim_ctrl15)
        assert not mism0, f"Preflight t=0 bridge vs sim order mismatches: {mism0}"
        assert not mism15, f"Preflight t=15 bridge vs sim order mismatches: {mism15}"
        orders_checked = len(orders0) + len(orders15)
        print(
            f"  3. WH3 HybridChain + BattlePlan handoff: n_groups={hc.last_extra['n_groups']} "
            f"t0={ms0:.1f}ms t15={ms15:.1f}ms parcel_err=0 orders_parity={orders_checked}/{orders_checked} "
            f"(d_front={max_front_diff:.2e}, d_w={max_w_diff:.1f}, d_ammo={max_ammo_diff:.2e}) OK",
            flush=True,
        )

        # 3b. Verify O.merge side assignment & Side-2 Self-Play (both sides MUST move and differ from HOLD!)
        spec_sp = build_stage4_batch(2, 10, "ksl_plains_01", P, device, seed=904, destroy_prob=-1.0, enemy_scripts_pool=("nearest",))
        x0_sp = spec_sp["st"].u["x"].clone()
        z0_sp = spec_sp["st"].u["z"].clone()
        spec_sp["enemy_scripts"] = ["nearest", "selfplay"]
        sp_m = torch.tensor([False, True], dtype=torch.bool, device=device)
        _, st_sp = play_hybrid_batch(
            spec_sp, op_net, None, tac_net, P, device,
            horizon_s=45, greedy=True, teacher_prob=0.0, keep_traj=False, check_parcels=True,
            sp_op_net=op_net, sp_mask=sp_m,
        )
        disp = torch.sqrt((spec_sp["st"].u["x"] - x0_sp) ** 2 + (spec_sp["st"].u["z"] - z0_sp) ** 2)
        d1_b0 = float(disp[0, spec_sp["st"].u["side"][0] == 1].mean())
        d2_b0 = float(disp[0, spec_sp["st"].u["side"][0] == 2].mean())
        d1_b1 = float(disp[1, spec_sp["st"].u["side"][1] == 1].mean())
        d2_b1 = float(disp[1, spec_sp["st"].u["side"][1] == 2].mean())
        assert d1_b0 > 5.0 and d2_b0 > 5.0, f"O.merge broken on script battle! disp s1={d1_b0:.1f}m s2={d2_b0:.1f}m"
        assert d1_b1 > 5.0 and d2_b1 > 5.0, f"Self-play broken! disp s1={d1_b1:.1f}m s2={d2_b1:.1f}m"
        assert st_sp["parcel_errors"] == 0, f"Self-play parcel errors: {st_sp['parcel_errors']}"
        assert "selfplay" in st_sp["by_opp"], f"Missing selfplay in by_opp: {st_sp['by_opp']}"
        print(f"  3b. O.merge & Side-2 Self-Play: script(s1={d1_b0:.1f}m, s2={d2_b0:.1f}m) selfplay(s1={d1_b1:.1f}m, s2={d2_b1:.1f}m) OK", flush=True)

    # 4. School + PPO gradient smoke (finite grads, 0 NaN, real actor step on own trajectory)
    op_net.train(); critic.train()
    school_ref = copy.deepcopy(op_net).eval()
    op_ppo = copy.deepcopy(school_ref).train()
    opt_s = torch.optim.Adam(list(op_net.parameters()) + list(critic.parameters()), lr=3e-4)
    us = update_school(op_net, critic, opt_s, traj_t, device, epochs=1, minibatch=8)
    opt_a = torch.optim.Adam([p for p in op_ppo.parameters() if p.requires_grad], lr=1e-4)
    opt_c = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=3e-4)
    up = update_ppo(op_ppo, critic, school_ref, opt_a, opt_c, traj_n, device, epochs=1, minibatch=8)
    assert int(up.get("actor_steps", 0)) > 0, f"Preflight PPO actor made 0 optimizer steps: {up}"
    assert all(bool(torch.isfinite(p).all()) for p in op_ppo.parameters()), "Non-finite actor parameter after preflight PPO"
    assert all(bool(torch.isfinite(p).all()) for p in critic.parameters()), "Non-finite critic parameter after preflight PPO"
    print(f"  4. Grad smoke: school={us} | ppo={up}", flush=True)
    print(f"=== PREFLIGHT PASSED ({time.time() - t0:.1f}s) ===", flush=True)
    return {
        "teacher": st_t,
        "max_dlp": max_dlp,
        "self_kl": max_self_kl,
        "bridge_groups": hc.last_extra["n_groups"],
        "orders_checked": orders_checked,
        "order_mismatches": 0,
        "max_front_diff": max_front_diff,
        "max_w_diff": max_w_diff,
        "max_ammo_diff": max_ammo_diff,
    }


@torch.no_grad()
def eval_suite(op_net, tac_net, P, device: str, *, n_battles: int = 8, per_side: int = 20, horizon_s: int = 240, seed: int = 88000, sim_step=None, compiled_b: int = 0, strat_pool=None, opponents: Optional[Sequence[str]] = None, fair_timeout: bool = False, eval_maps: Optional[Sequence[str]] = None, rel_backbone: Optional[Any] = None, rel_mix: float = 0.0, widen_shooter_lord_targets: bool = True) -> Dict[str, Any]:
    """Evaluate policy on held-out 20v20 battles across `eval_maps` (auto-detected from `strat_pool` or default 2 maps).
    When `n_battles // len(eval_maps) == compiled_b` and `sim_step is not None`, reuses compiled `sim_step`."""
    if op_net is not None:
        op_net.eval()
    eval_opps = tuple(opponents) if opponents else ("human_train", "human_train", "nearest", "ai_train")
    if eval_maps is not None and len(eval_maps) > 0:
        maps_use = tuple(eval_maps)
    elif strat_pool:
        maps_use = tuple(sorted({str(e["map"]) for e in strat_pool if e.get("map")})) or ("brt_hills_01", "ksl_plains_01")
    else:
        maps_use = ("brt_hills_01", "ksl_plains_01")
    per_map = max(2, n_battles // max(len(maps_use), 1))
    use_compiled = (sim_step is not None) and (compiled_b > 0) and (per_map == compiled_b)
    eval_step = sim_step if use_compiled else sim_battle.stepper(device, compile=False)
    res_all = []
    ev_fam_ids = sorted({str(e["family_id"]) for e in strat_pool if e.get("family_id") is not None}) if strat_pool else None
    if ev_fam_ids is not None and len(ev_fam_ids) == 0:
        ev_fam_ids = None
    for mi, mname in enumerate(maps_use):
        spec = build_stage4_batch(
            per_map, per_side, mname, P, device, seed=seed + mi * 18,
            destroy_prob=-1.0, enemy_scripts_pool=eval_opps,
            pad_per_side=20, strat_pool=strat_pool, strict_pool=bool(strat_pool),
            family_ids=ev_fam_ids,
        )
        _, st_m = play_hybrid_batch(
            spec, op_net, None, tac_net, P, device,
            horizon_s=horizon_s, greedy=True, teacher_prob=(1.0 if op_net is None else 0.0),
            keep_traj=False, sim_step=eval_step, check_parcels=True,
            fair_timeout=fair_timeout,
            rel_backbone=rel_backbone, rel_mix=rel_mix,
            widen_shooter_lord_targets=widen_shooter_lord_targets,
        )
        res_all.append(st_m)
    # Aggregate per-opponent breakdown
    opp_agg: Dict[str, Dict[str, float]] = {}
    for r in res_all:
        for onm, od in (r.get("by_opp") or {}).items():
            a = opp_agg.setdefault(onm, {"n": 0, "trade": 0.0, "win": 0.0, "loss": 0.0, "done": 0.0, "contact": 0.0})
            a["n"] += od["n"]
            a["trade"] += od["trade"] * od["n"]
            a["win"] += od["win"] * od["n"]
            a["loss"] += od.get("loss", 0.0) * od["n"]
            a["done"] += od.get("done", 0.0) * od["n"]
            a["contact"] += od["contact"] * od["n"]
    for onm, a in opp_agg.items():
        nn = max(a["n"], 1)
        a["trade"] = round(a["trade"] / nn, 4)
        a["win"] = round(a["win"] / nn, 3)
        a["loss"] = round(a["loss"] / nn, 3)
        a["done"] = round(a["done"] / nn, 3)
        a["contact"] = round(a["contact"] / nn, 3)
    agg = {
        "trade_mean": round(float(np.mean([r["trade_mean"] for r in res_all])), 4),
        "win_rate": round(float(np.mean([r["win_rate"] for r in res_all])), 3),
        "true_win_rate": round(float(np.mean([r.get("true_win_rate", r["win_rate"]) for r in res_all])), 3),
        "att_win_rate": round(float(np.mean([r.get("att_win_rate", 0.0) for r in res_all])), 3),
        "def_win_rate": round(float(np.mean([r.get("def_win_rate", 0.0) for r in res_all])), 3),
        "loss_rate": round(float(np.mean([r["loss_rate"] for r in res_all])), 3),
        "done_rate": round(float(np.mean([r.get("done_rate", 0.0) for r in res_all])), 3),
        "stall_rate": round(float(np.mean([r.get("stall_rate", 0.0) for r in res_all])), 3),
        "contact_rate": round(float(np.mean([r["contact_rate"] for r in res_all])), 3),
        "groups_mean": round(float(np.mean([r["groups_mean"] for r in res_all])), 2),
        "destroy_grp_share": round(float(np.mean([r["destroy_grp_share"] for r in res_all])), 3),
        "moves_per_battle": round(float(np.mean([r["moves_per_battle"] for r in res_all])), 2),
        "moves_far_per_battle": round(float(np.mean([r.get("moves_far_per_battle", 0.0) for r in res_all])), 2),
        "keep_share": round(float(np.mean([r.get("keep_share", 0.0) for r in res_all])), 3),
        "pingpongs_per_battle": round(float(np.mean([r.get("pingpongs_per_battle", 0.0) for r in res_all])), 2),
        "reforms_per_battle": round(float(np.mean([r["reforms_per_battle"] for r in res_all])), 2),
        "sh_overlap": round(float(np.mean([r.get("sh_overlap", 0.0) for r in res_all])), 3),
        "melee_blob": round(float(np.mean([r.get("melee_blob", 0.0) for r in res_all])), 3),
        "zone_ov": round(float(np.mean([r.get("zone_ov", 0.0) for r in res_all])), 3),
        "orders_per_unit_min": round(float(np.mean([r.get("orders_per_unit_min", 0.0) for r in res_all])), 2),
        "parcel_errors": sum(r["parcel_errors"] for r in res_all),
        "audit_errors": sum(r.get("audit_errors", 0) for r in res_all),
        "by_opp": opp_agg,
        "by_map": {mname: res_all[i] for i, mname in enumerate(maps_use)},
    }
    return agg


def _load_strat_pool(path_str: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Strategist pool not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _split_strat_pool(pool: Optional[List[Dict[str, Any]]]) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Stratified disjoint train/eval split.
    Honors explicit saved `stage_split` (`train`/`val`) first, then `split` (`train`/`eval`), and asserts
    0% `family_id` overlap whenever `family_id` is present (Astra P0 #1)."""
    if not pool:
        return None, None
    if any(e.get("stage_split") in ("train", "val") for e in pool):
        train_p = [e for e in pool if e.get("stage_split") == "train"]
        eval_p = [e for e in pool if e.get("stage_split") == "val"]
        ood_p = [e for e in pool if e.get("stage_split") == "ood"]
        if any(e.get("family_id") is not None for e in pool):
            assert_disjoint_family_splits(train_p, eval_p, ood_p, require_family_id=True)
        return train_p, eval_p
    if all(e.get("split") in ("train", "eval") for e in pool):
        train_p = [e for e in pool if e["split"] == "train"]
        eval_p = [e for e in pool if e["split"] == "eval"]
        t_ids = {e.get("id") for e in train_p if e.get("id") is not None}
        e_ids = {e.get("id") for e in eval_p if e.get("id") is not None}
        assert t_ids.isdisjoint(e_ids), "Train/eval ID overlap in saved strat_pool!"
        if any(e.get("family_id") is not None for e in pool):
            assert_disjoint_family_splits(train_p, eval_p, require_family_id=True)
        return train_p, eval_p
    buckets: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for e in pool:
        sides = e.get("army", {}).get("sides", {})
        s1 = sides.get("1") or sides.get(1) or {}
        key = (str(e.get("map", "")), int(e.get("per_side", 0)), str(s1.get("faction", "")))
        buckets.setdefault(key, []).append(e)
    train_p, eval_p = [], []
    has_any_fam = any(e.get("family_id") is not None for e in pool)
    fam_split: Dict[str, str] = {}
    for k in sorted(buckets.keys()):
        items = buckets[k]
        if has_any_fam:
            fams_k = sorted({str(it.get("family_id", f"__nofam_{k}_{i}")) for i, it in enumerate(items)})
            n_tr = sum(1 for f in fams_k if fam_split.get(f) == "train")
            n_ev = sum(1 for f in fams_k if fam_split.get(f) == "eval")
            for f in fams_k:
                if f not in fam_split:
                    if n_tr <= n_ev:
                        fam_split[f] = "train"
                        n_tr += 1
                    else:
                        fam_split[f] = "eval"
                        n_ev += 1
            for i, it in enumerate(items):
                fk = str(it.get("family_id", f"__nofam_{k}_{i}"))
                (train_p if fam_split[fk] == "train" else eval_p).append(it)
        else:
            for i, it in enumerate(items):
                (train_p if i % 2 == 0 else eval_p).append(it)
    if has_any_fam:
        assert_disjoint_family_splits(train_p, eval_p, require_family_id=True)
    return train_p, eval_p


def run_school(args):
    P = load_params()
    dev = args.device
    tac_net = TK.restore(args.tactic, device=dev)[0].eval()
    op_net = ONN.OperativeNet().to(dev)
    critic = ONN.OperativeCritic().to(dev)
    init_ck = None
    rel_bb, rel_mix, widen_sh = None, 0.0, True
    if args.init:
        bun = OC.restore_bundle(args.init, dev)
        op_net, critic, init_ck = bun["net"], bun["critic"], bun["ck"]
        rel_bb, rel_mix, widen_sh = bun["rel_backbone"], bun["rel_mix"], bun["widen_shooter_lord_targets"]
    strat_pool = _load_strat_pool(args.strat_pool)
    train_pool, eval_pool = _split_strat_pool(strat_pool)
    if train_pool and eval_pool and any(e.get("family_id") is not None for e in (train_pool + eval_pool)):
        assert_disjoint_family_splits(train_pool, eval_pool, require_family_id=True)
    train_fam_ids = sorted({str(e["family_id"]) for e in train_pool if e.get("family_id") is not None}) if train_pool else None
    if train_fam_ids is not None and len(train_fam_ids) == 0:
        train_fam_ids = None

    params = [p for p in op_net.parameters() if p.requires_grad] + [p for p in critic.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    eval_per_map = max(2, int(args.eval_battles) // 2)
    eval_sim_step = sim_step if (eval_per_map == int(args.battles)) else sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))

    out_dir = Path(args.out)
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "school_log.jsonl"

    t0 = time.time()
    best_score = -1e9
    seed_off = int(args.seed_offset)
    tp_max = float(args.t_prob_max)
    print(f"=== PHASE 1: SCHOOL (max {args.updates} updates / {args.minutes:.0f} min, B={args.battles}, H={args.horizon_s}s, tp_max={tp_max:.2f}, strat_pool={len(strat_pool) if strat_pool else 0}) ===", flush=True)
    last_upd = 0
    for upd in range(1, args.updates + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        last_upd = upd
        ts = time.time()
        mname = TRAIN_MAPS[(upd - 1) % len(TRAIN_MAPS)]
        per_side = 20 if args.always_20 else (16 if (upd % 3 != 0) else 20)
        t_prob = max(0.0, tp_max * (1.0 - (upd - 1) / max(args.updates * 0.45, 1.0)))
        spec = build_stage4_batch(
            args.battles, per_side, mname, P, dev,
            seed=1000 + seed_off + upd * 13, destroy_prob=-1.0, pad_per_side=20,
            strat_pool=train_pool, family_ids=train_fam_ids,
        )
        op_net.eval(); critic.eval()
        traj, rs = play_hybrid_batch(
            spec, op_net, critic, tac_net, P, dev,
            horizon_s=args.horizon_s, greedy=False, teacher_prob=t_prob,
            keep_traj=True, sim_step=sim_step, check_parcels=False,
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
        )
        t_roll = time.time() - ts
        op_net.train(); critic.train()
        us = update_school(op_net, critic, opt, traj, dev, epochs=3, minibatch=args.minibatch)
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()
        row = {
            "upd": upd, "min": round((time.time() - t0) / 60.0, 2),
            "map": mname, "n": per_side, "t_prob": round(t_prob, 2),
            "roll_s": round(t_roll, 1), "upd_s": round(time.time() - ts - t_roll, 1),
            "rs": rs, "us": us,
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        ag = us.get("agree") or {}
        print(
            f"  [SCH {upd:3d} | {row['min']:5.1f}m] {mname:13s} {per_side:2d}v{per_side:2d} tp={t_prob:.2f} | "
            f"tl={us['teach_loss']:.3f} ev={us['ev']:+.2f} ag(k={ag.get('keep')} c={ag.get('comp')} cl={ag.get('cell')} v={ag.get('verb')}) | "
            f"grp={rs['groups_mean']:.1f} tr={rs['trade_mean']:+.3f} ov={rs['sh_overlap']:.2f} mv={rs['moves_per_battle']:.1f} err={rs['parcel_errors']}",
            flush=True,
        )
        if upd % args.eval_every == 0 or upd == args.updates:
            ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=240, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            print(f"  [SCH EVAL 20v20 upd={upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
            sc = ev20["trade_mean"] + 0.3 * ev20["win_rate"] - 0.05 * ev20["sh_overlap"] - 0.1 * ev20["parcel_errors"]
            save_hybrid_ckpt(work_dir / "latest_school.pt", op_net, critic, opt.state_dict(), upd, {"phase": "school", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            if sc > best_score and ev20["parcel_errors"] == 0:
                best_score = sc
                save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, opt.state_dict(), upd, {"phase": "school", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
                print(f"  -> NEW BEST SCHOOL saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    if last_upd > 0 and (last_upd % args.eval_every != 0):
        ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=240, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        print(f"  [SCH ROUND-END EVAL 20v20 upd={last_upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
        save_hybrid_ckpt(work_dir / "latest_school.pt", op_net, critic, opt.state_dict(), last_upd, {"phase": "school", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        sc = ev20["trade_mean"] + 0.3 * ev20["win_rate"] - 0.05 * ev20["sh_overlap"] - 0.1 * ev20["parcel_errors"]
        if sc > best_score and ev20["parcel_errors"] == 0:
            best_score = sc
            save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, opt.state_dict(), last_upd, {"phase": "school", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            print(f"  -> NEW BEST SCHOOL saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    print(f"=== PHASE 1 SCHOOL DONE in {(time.time() - t0)/60:.1f} min ===", flush=True)


def run_ppo(args):
    P = load_params()
    dev = args.device
    tac_net = TK.restore(args.tactic, device=dev)[0].eval()
    op_bun = OC.restore_bundle(args.init, dev)
    op_net, critic, init_ck = op_bun["net"], op_bun["critic"], op_bun["ck"]
    rel_bb, rel_mix, widen_sh = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    school_path = args.school_ref if args.school_ref else args.init
    sch_bun = OC.restore_bundle(school_path, dev)
    school_net = sch_bun["net"].eval()
    sch_rel_bb, sch_rel_mix = sch_bun["rel_backbone"], sch_bun["rel_mix"]
    for p in school_net.parameters():
        p.requires_grad_(False)

    # Optional Self-Play opponent pool (frozen snapshots + periodic live snapshot of current policy!)
    sp_frac = float(args.selfplay_frac)
    sp_paths = [x.strip() for x in (args.selfplay_ckpts or "").split(",") if x.strip()]
    sp_pool: List[Tuple[str, ONN.OperativeNet, Optional[Any], float, bool]] = []
    if sp_frac > 0.0:
        for sp_p in sp_paths:
            if Path(sp_p).exists():
                sp_bun = OC.restore_bundle(sp_p, dev)
                m_sp = sp_bun["net"].eval()
                for p in m_sp.parameters():
                    p.requires_grad_(False)
                sp_pool.append((Path(sp_p).name, m_sp, sp_bun["rel_backbone"], sp_bun["rel_mix"], sp_bun["widen_shooter_lord_targets"]))
        # Always include a frozen copy of starting policy if pool was empty
        if not sp_pool:
            m_sp = copy.deepcopy(op_net).eval()
            for p in m_sp.parameters():
                p.requires_grad_(False)
            sp_pool.append(("init_self", m_sp, rel_bb, rel_mix, widen_sh))

    opp_pool = tuple(x.strip() for x in args.opponents.split(",") if x.strip())
    seed_off = int(args.seed_offset)
    random.seed(1337 + seed_off)
    np.random.seed(1337 + seed_off)
    torch.manual_seed(1337 + seed_off)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337 + seed_off)
    if bool(args.freeze_comp):
        _COMP_KEYS = ("heads.cq.", "heads.ck.", "heads.mix.", "heads.join.", "heads.near_w", "heads.empty_b", "heads.count_w")
        for nm, p in op_net.named_parameters():
            if any(k in nm for k in _COMP_KEYS):
                p.requires_grad_(False)
    opt_a = torch.optim.AdamW([p for p in op_net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    opt_c = torch.optim.AdamW([p for p in critic.parameters() if p.requires_grad], lr=args.lr * 3.0, weight_decay=1e-4)
    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    out_dir = Path(args.out)
    if out_dir.resolve().name.lower() in {d.lower() for d in PROTECTED_OP_DIRS} | {"hybrid_v1_school", "hybrid_v2_school"}:
        raise ValueError(f"Refusing to overwrite protected Operative folder: {out_dir}")
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "ppo_log.jsonl"
    strat_pool = _load_strat_pool(args.strat_pool)
    train_pool, eval_pool = _split_strat_pool(strat_pool)
    if train_pool and eval_pool and any(e.get("family_id") is not None for e in (train_pool + eval_pool)):
        assert_disjoint_family_splits(train_pool, eval_pool, require_family_id=True)
    train_fam_ids = sorted({str(e["family_id"]) for e in train_pool if e.get("family_id") is not None}) if train_pool else None
    if train_fam_ids is not None and len(train_fam_ids) == 0:
        train_fam_ids = None
    if args.pool_always and (not train_pool or not eval_pool):
        raise RuntimeError(f"--pool-always requires non-empty train_pool and eval_pool (got train={len(train_pool or [])}, eval={len(eval_pool or [])})")
    active_maps = (
        tuple(sorted({str(e["map"]) for e in train_pool if e.get("map")}))
        if (train_pool and args.pool_always)
        else TRAIN_MAPS
    ) or TRAIN_MAPS
    if getattr(args, "eval_maps", ""):
        eval_maps = tuple(x.strip() for x in str(args.eval_maps).split(",") if x.strip())
    else:
        eval_maps = (
            tuple(sorted({str(e["map"]) for e in eval_pool if e.get("map")}))
            if eval_pool
            else ("brt_hills_01", "ksl_plains_01")
        ) or ("brt_hills_01", "ksl_plains_01")
    # Pre-register ALL maps and warm nav cache BEFORE creating compiled sim_step so terrain._DEV never
    # resizes across maps (eliminates 4x redundant torch.compile recompilations on 5-map runs!).
    for _m_pre in sorted(set(active_maps) | set(eval_maps)):
        if _m_pre and _m_pre != "flat":
            DU.map_id(_m_pre)
            _get_nav_map(_m_pre)
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    eval_per_map = max(2, int(args.eval_battles) // max(len(eval_maps), 1))
    eval_sim_step = sim_step if (eval_per_map == int(args.battles)) else sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    eval_h = int(args.eval_horizon_s)
    ev_opps = tuple(dict.fromkeys(opp_pool)) if opp_pool else ("human_train", "ai_train", "nearest", "flank_hunter")

    def _op_eval_score(evd: Dict[str, Any]) -> float:
        return (
            0.80 * (evd["win_rate"] - evd["loss_rate"])
            + 0.50 * evd.get("true_win_rate", evd["win_rate"])
            + 0.45 * evd["trade_mean"]
            - 0.35 * evd.get("stall_rate", 0.0)
            - 0.03 * evd.get("sh_overlap", 0.0)
            - 0.10 * evd.get("parcel_errors", 0)
        )

    def _audit_parcels() -> Dict[str, int]:
        aud = eval_suite(
            op_net, tac_net, P, dev, n_battles=8 * len(eval_maps), per_side=20, horizon_s=180,
            seed=88504, sim_step=None, compiled_b=0, strat_pool=eval_pool, opponents=ev_opps,
            eval_maps=eval_maps, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
        )
        return {"parcel_errors": int(aud.get("parcel_errors", 0)), "audit_errors": int(aud.get("audit_errors", 0))}

    t0 = time.time()
    print(f"=== PHASE 2: FREE PPO (B={args.battles}, H={args.horizon_s}s/eval={eval_h}s, maps={active_maps}, eval_maps={eval_maps}({eval_per_map}/map), warmup={args.critic_warmup}, max {args.updates} upd / {args.minutes:.0f}m, lr={args.lr}, beta_kl={args.beta_kl}, gamma={args.gamma}, lam={args.lam}, clip={args.clip_eps}, win_bonus={args.win_bonus}, opps={opp_pool}, sp={sp_frac:.2f} pool={[x[0] for x in sp_pool]}, strat_pool={len(strat_pool) if strat_pool else 0}) ===", flush=True)
    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [PPO SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        base_ev = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, seed=88000, sim_step=eval_sim_step, compiled_b=eval_per_map, strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout), eval_maps=eval_maps, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        print(f"  [PPO START BASELINE 20v20 {eval_h}s] {json.dumps({k: v for k, v in base_ev.items() if k != 'by_map'})}", flush=True)
        best_score = _op_eval_score(base_ev)
        print(f"  [PPO BASELINE SCORE] {best_score:+.4f}", flush=True)
        t0 = time.time()

    last_upd = 0
    last_eval_upd = -1
    actor_updates = 0
    for upd in range(1, args.updates + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        last_upd = upd
        ts = time.time()
        critic_only = upd <= int(args.critic_warmup)
        mname = active_maps[(upd - 1) % len(active_maps)]
        per_side = 20 if args.always_20 else (16 if (upd % 3 != 0) else 20)
        use_pool_upd = train_pool if (train_pool and (args.pool_always or upd % 2 == 1)) else None
        spec = build_stage4_batch(
            args.battles, per_side, mname, P, dev, seed=5000 + seed_off + upd * 19,
            destroy_prob=-1.0, enemy_scripts_pool=opp_pool, pad_per_side=20, strat_pool=use_pool_upd,
            shuffle_pool=bool(args.pool_always), strict_pool=bool(args.pool_always),
        )
        # Assign Side-2 Self-Play to `round(B * sp_frac)` battles cleanly
        sp_net_cur = None
        sp_bb_cur = None
        sp_mix_cur = 0.0
        sp_widen_cur = True
        sp_mask_cur = None
        n_sp = 0
        if sp_frac > 0.0 and sp_pool:
            n_sp = min(max(2, int(round(args.battles * sp_frac))), args.battles)
            sp_mask_cur = torch.zeros(args.battles, dtype=torch.bool, device=dev)
            for idx_sp, bi in enumerate(range(args.battles - n_sp, args.battles)):
                sp_mask_cur[bi] = True
                spec["enemy_scripts"][bi] = "selfplay"
                if not use_pool_upd:
                    des_sp = (idx_sp % 2 == 0)
                    spec["destroy"][bi] = des_sp
                    spec["st"].attacker[bi] = 1 if des_sp else 2
            _, sp_net_cur, sp_bb_cur, sp_mix_cur, sp_widen_cur = sp_pool[(upd - 1) % len(sp_pool)]

        op_net.eval(); critic.eval()
        traj, rs = play_hybrid_batch(
            spec, op_net, critic, tac_net, P, dev,
            horizon_s=args.horizon_s, greedy=False, teacher_prob=0.0,
            keep_traj=True, max_changes=args.max_changes, sim_step=sim_step, check_parcels=False,
            sp_op_net=sp_net_cur, sp_mask=sp_mask_cur, win_bonus=args.win_bonus,
            stall_s=args.stall_s, stall_pen=args.stall_pen, blob_pen=args.blob_pen,
            move_pen=args.move_pen, pingpong_pen=args.pingpong_pen,
            sh_move_pen=args.sh_move_pen, reform_pen=args.reform_pen,
            zone_ov_pen=args.zone_ov_pen, sh_ov_pen=args.sh_ov_pen, early_lord_pen=args.early_lord_pen,
            fair_timeout=bool(args.fair_timeout),
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
            sp_rel_backbone=sp_bb_cur, sp_rel_mix=sp_mix_cur, sp_widen_shooter_lord_targets=sp_widen_cur,
        )
        t_roll = time.time() - ts
        op_net.train(); critic.train()
        up = update_ppo(
            op_net, critic, school_net, opt_a, opt_c, traj, dev,
            critic_only=critic_only, epochs=args.epochs, minibatch=args.minibatch,
            clip_eps=args.clip_eps, beta_kl=args.beta_kl, ent_coef=args.ent_coef,
            target_kl=args.target_kl, gamma=args.gamma, lam=args.lam,
            max_changes=args.max_changes, accum_ticks=args.accum_ticks,
            school_rel_backbone=sch_rel_bb, school_rel_mix=sch_rel_mix,
        )
        del traj
        if (not critic_only) and int(up.get("actor_steps", 0)) > 0:
            actor_updates += 1
            save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "upd": upd}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()
        row = {
            "upd": upd, "min": round((time.time() - t0) / 60.0, 2),
            "mode": "CRITIC" if critic_only else "PPO",
            "map": mname, "n": per_side,
            "roll_s": round(t_roll, 1), "upd_s": round(time.time() - ts - t_roll, 1),
            "rs": rs, "up": up,
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        opp_s = " ".join(f"{k}:{v['win']:.2f}/{v.get('loss', 0.0):.2f}({v['trade']:+.2f})" for k, v in (rs.get("by_opp") or {}).items())
        print(
            f"  [{row['mode']:6s} {upd:3d} | {row['min']:5.1f}m] {mname:13s} {per_side:2d}v{per_side:2d} ({t_roll:.0f}+{row['upd_s']:.0f}s) | "
            f"pi={up['pi_loss']:+.4f} vl={up['v_loss']:.3f} ev={up['ev']:+.2f} kl_s={up['kl_school']:.4f} kl_o={up['kl_old_pc']:.4f} clp={up['clip']:.2f} | "
            f"W/L={rs['win_rate']:.2f}/{rs['loss_rate']:.2f} grp={rs['groups_mean']:.1f} kp={rs.get('keep_share', 0.0):.2f} mvF={rs.get('moves_far_per_battle', 0.0):.0f} pp={rs.get('pingpongs_per_battle', 0.0):.0f} tr={rs['trade_mean']:+.3f} ({opp_s})",
            flush=True,
        )
        if actor_updates > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, seed=88000, sim_step=eval_sim_step, compiled_b=eval_per_map, strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout), eval_maps=eval_maps, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            if eval_per_map > 16:
                aud_r = _audit_parcels()
                ev20["audit_parcel_errors"] = aud_r["parcel_errors"]
                ev20["audit_errors"] = aud_r["audit_errors"]
            last_eval_upd = upd
            print(f"  [PPO EVAL 20v20 {eval_h}s upd={upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
            save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            if sp_frac > 0.0:
                m_snap = copy.deepcopy(op_net).eval()
                for p in m_snap.parameters():
                    p.requires_grad_(False)
                if len(sp_pool) >= 4:
                    sp_pool[1] = (f"live_u{upd}", m_snap, rel_bb, rel_mix, widen_sh)
                else:
                    sp_pool.append((f"live_u{upd}", m_snap, rel_bb, rel_mix, widen_sh))
            sc = _op_eval_score(ev20)
            if sc > best_score and ev20["parcel_errors"] == 0 and ev20.get("audit_parcel_errors", 0) == 0 and ev20["contact_rate"] >= 0.50:
                best_score = sc
                save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
                print(f"  -> NEW BEST HYBRID PPO saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    if actor_updates > 0 and last_upd > 0 and last_eval_upd != last_upd:
        ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, seed=88000, sim_step=eval_sim_step, compiled_b=eval_per_map, strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout), eval_maps=eval_maps, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        if eval_per_map > 16:
            aud_r = _audit_parcels()
            ev20["audit_parcel_errors"] = aud_r["parcel_errors"]
            ev20["audit_errors"] = aud_r["audit_errors"]
        print(f"  [PPO ROUND-END EVAL 20v20 {eval_h}s upd={last_upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
        save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, last_upd, {"phase": "ppo", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
        sc = _op_eval_score(ev20)
        if sc > best_score and ev20["parcel_errors"] == 0 and ev20.get("audit_parcel_errors", 0) == 0 and ev20["contact_rate"] >= 0.50:
            best_score = sc
            save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, last_upd, {"phase": "ppo", "eval": ev20}, source_ck=init_ck, rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh)
            print(f"  -> NEW BEST HYBRID PPO saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    print(f"=== PHASE 2 FREE PPO ROUND DONE in {(time.time() - t0)/60:.1f} min ===", flush=True)


def run_bench(args):
    P = load_params()
    dev = args.device
    tac_net = TK.restore(args.tactic, device=dev)[0].eval()
    op_net = ONN.OperativeNet().to(dev)
    critic = ONN.OperativeCritic().to(dev)
    school_net = copy.deepcopy(op_net).eval()
    opt_a = torch.optim.AdamW([p for p in op_net.parameters() if p.requires_grad], lr=1e-4)
    opt_c = torch.optim.AdamW([p for p in critic.parameters() if p.requires_grad], lr=3e-4)
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    for step_i, per_side in enumerate((12, 20)):
        t0 = time.time()
        spec = build_stage4_batch(args.battles, per_side, "brt_hills_01", P, dev, seed=400 + step_i, pad_per_side=20)
        sp_m = None
        if args.selfplay_frac > 0.0:
            n_sp = max(2, int(round(args.battles * args.selfplay_frac)))
            sp_m = torch.zeros(args.battles, dtype=torch.bool, device=dev)
            sp_m[args.battles - n_sp:] = True
            for bi in range(args.battles - n_sp, args.battles):
                spec["enemy_scripts"][bi] = "selfplay"
        traj, rs = play_hybrid_batch(
            spec, op_net, critic, tac_net, P, dev, horizon_s=args.horizon_s, keep_traj=True,
            sim_step=sim_step, check_parcels=False, sp_op_net=(school_net if sp_m is not None else None), sp_mask=sp_m,
        )
        t1 = time.time()
        up = update_ppo(op_net, critic, school_net, opt_a, opt_c, traj, dev, epochs=3, minibatch=args.minibatch)
        t2 = time.time()
        vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.device(dev).type == "cuda" else 0.0
        print(f"BENCH #{step_i} B={args.battles} {per_side}v{per_side} (pad=20) H={args.horizon_s}s: roll={t1-t0:.1f}s upd={t2-t1:.1f}s tot={t2-t0:.1f}s vram={vram}GB battles/min={args.battles / max((t2-t0)/60, 1e-3):.1f} tr={rs['trade_mean']:+.3f} by_opp={rs['by_opp']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "bench", "strat_pool", "school", "ppo"))
    ap.add_argument("--tactic", default="weights/tactic/s4_rl_p3/final.pt")
    ap.add_argument("--strategist", default="weights/strategist/s2_positional_v2/final.pt")
    ap.add_argument("--strat-pool", default=None)
    ap.add_argument("--pool-per-map", type=int, default=64)
    ap.add_argument("--init", default=None)
    ap.add_argument("--school-ref", default=None)
    ap.add_argument("--opponents", default="human_train,human_train,nearest,ai_train")
    ap.add_argument("--selfplay-ckpts", default="")
    ap.add_argument("--selfplay-frac", type=float, default=0.0)
    ap.add_argument("--t-prob-max", type=float, default=0.65)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default="weights/operative/hybrid_v1")
    ap.add_argument("--work", default="tmp/neon_fast/hybrid_v1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--battles", type=int, default=16)
    ap.add_argument("--eval-battles", type=int, default=8)
    ap.add_argument("--horizon-s", type=int, default=240)
    ap.add_argument("--eval-horizon-s", type=int, default=240)
    ap.add_argument("--win-bonus", type=float, default=1.5)
    ap.add_argument("--stall-s", type=int, default=105)
    ap.add_argument("--stall-pen", type=float, default=0.85)
    ap.add_argument("--blob-pen", type=float, default=0.0)
    ap.add_argument("--move-pen", type=float, default=0.004)
    ap.add_argument("--pingpong-pen", type=float, default=0.006)
    ap.add_argument("--sh-move-pen", type=float, default=0.008)
    ap.add_argument("--reform-pen", type=float, default=0.005)
    ap.add_argument("--zone-ov-pen", type=float, default=0.008)
    ap.add_argument("--sh-ov-pen", type=float, default=0.008)
    ap.add_argument("--early-lord-pen", type=float, default=0.20)
    ap.add_argument("--eval-maps", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum-ticks", type=int, default=4)
    ap.add_argument("--max-changes", type=int, default=HR.HYBRID_MAX_CHANGES)
    ap.add_argument("--skip-start-eval", action="store_true")
    ap.add_argument("--base-score", type=float, default=-1e9)
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--minutes", type=float, default=90.0)
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--minibatch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta-kl", type=float, default=0.03)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--target-kl", type=float, default=0.04)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.98)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--freeze-comp", action="store_true")
    ap.add_argument("--always-20", action="store_true")
    ap.add_argument("--pool-always", action="store_true")
    ap.add_argument("--fair-timeout", action="store_true")
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight(args.tactic, device=args.device)
    elif args.cmd == "bench":
        run_bench(args)
    elif args.cmd == "strat_pool":
        build_strategist_pool(args.strat_pool or "tmp/neon_fast/hybrid_v2/strat_pool.json", args.strategist, n_per_map=args.pool_per_map)
    elif args.cmd == "school":
        run_school(args)
    elif args.cmd == "ppo":
        run_ppo(args)


if __name__ == "__main__":
    main()
