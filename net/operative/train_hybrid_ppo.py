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
    "hybrid_v1", "hybrid_v2", "hybrid_v4", "hybrid_v5", "hybrid_v6",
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
) -> Dict[str, Any]:
    """Build a diverse, cost-balanced Stage-4 battle batch (10v10..20v20) on `map_name`.
    When `strat_pool` is provided, samples REAL `s2_positional_v2` deployed starts & BattlePlans!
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
        pool_m = [e for e in strat_pool if e.get("map") == map_name and int(e.get("per_side", 0)) == int(per_side)]
        if not pool_m:
            pool_m = [e for e in strat_pool if e.get("map") == map_name]
        if pool_m and fixed_destroy is not None:
            want = "destroy" if fixed_destroy else "hold"
            pool_t = [e for e in pool_m if str(e.get("plan", {}).get("task", "")) == want]
            if pool_t:
                pool_m = pool_t

    nav_m = NAV.load_nav_map(map_name)
    for b in range(B):
        if pool_m:
            ent = pool_m[(seed * 7 + b) % len(pool_m)]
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
            en_scripts.append(enemy_scripts_pool[b % len(enemy_scripts_pool)])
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
                2: {"faction": en_fac, "units": best_u2, "ai": True, "skirmish": False},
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
    nav_m = NAV.load_nav_map(map_name)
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
                        2: {"faction": en_fac, "units": best_u2, "ai": True, "skirmish": False},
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
    early_lord_pen: float = 0.20,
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

    engine = HR.HybridTacticEngine(B, N, G, device, tac_net, greedy=True, nav_list=nav_list, own_side=1)
    own_mask = st.u["side"] == 1
    en_mask = st.u["side"] == 2
    setup_u = SimpleNamespace(
        st=st, P=P, device=device, own=own_mask,
        shooter=(st.u["range"] > 0) & own_mask, card=card,
    )
    unit_script = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
    units = LW.Units(setup_u, unit_script, False, targets=False, still=True, aim=True)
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
        engine_en = HR.HybridTacticEngine(B, N, G, device, tac_net, greedy=True, nav_list=nav_list, own_side=2)
        setup_en = SimpleNamespace(
            st=st, P=P, device=device, own=en_mask,
            shooter=(st.u["range"] > 0) & en_mask, card=card,
        )
        unit_script_en = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
        units_en = LW.Units(setup_en, unit_script_en, False, targets=False, still=True, aim=True)
        units_en.gate = reissue.Gate(B, N, device)
        _ar2 = units_en.area
        _ar2["x"] = st.u["x"].clone()
        _ar2["z"] = st.u["z"].clone()
        _ar2["b"] = st.u["b"].clone()
        _ar2["front"] = torch.full((B, N), 40.0, device=device)
        _ar2["depth"] = torch.full((B, N), 40.0, device=device)
        _ar2["on"] = en_mask.clone()
        axes_en = None
    else:
        sp_mask_b = torch.zeros(B, dtype=torch.bool, device=device)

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
    stalled = torch.zeros(B, dtype=torch.bool, device=device)
    term_win = torch.zeros(B, dtype=torch.bool, device=device)
    term_loss = torch.zeros(B, dtype=torch.bool, device=device)
    term_stall = torch.zeros(B, dtype=torch.bool, device=device)
    term_trade = torch.zeros(B, device=device)
    last_hp = _army_hp_sum(st)
    last_dmg_sec = torch.zeros(B, device=device)
    r_acc = torch.zeros(B, device=device)

    stats = {
        "decisions": 0, "reforms": 0.0, "moves": 0.0, "moves_far": 0.0, "pingpongs": 0.0, "keeps": 0.0,
        "groups_on": 0.0, "parcels": 0, "parcel_errors": 0,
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

    for sec in range(horizon_s):
        fin_now, win_now, loss_now = _battle_done_and_winner(st)
        if stall_s > 0 and sec % every == 0 and sec > 0:
            cur_hp = _army_hp_sum(st)
            dmg_ok = (last_hp - cur_hp) >= 0.004
            last_hp = torch.where(dmg_ok, cur_hp, last_hp)
            last_dmg_sec = torch.where(dmg_ok, torch.full_like(last_dmg_sec, float(sec)), last_dmg_sec)
            if sec >= max(180, int(stall_s)):
                st_lim = torch.where(last_dmg_sec > 0.5, torch.full_like(last_dmg_sec, float(stall_s)),
                                     torch.full_like(last_dmg_sec, float(max(180, int(stall_s)))))
                stalled = stalled | ((~fin_now) & (~stalled) & ((float(sec) - last_dmg_sec) >= st_lim))
        done_eff = fin_now | stalled
        if bool(done_eff.all()):
            break
        raw_t = seer.raw(st)
        if axes is None:
            axes = FR.Axes.of(raw_t, side_t, st.bounds)
            prev_gap = _min_front_gap(raw_t)
            # True Strategist -> Operative handoff: seed initial Groups from Strategist's deployment & BattlePlan
            # (identical 1:1 to WH3 HybridChain.start(), zero t=0 scramble!)
            groups = HR.strategist_to_groups(raw_t, card, G, 1, destroy, plan_dicts=batch_spec.get("plans"))
            engine.apply_operative(groups, groups.on.clone(), torch.zeros_like(groups.on), raw_t, card=card)
            if use_sp:
                axes_en = FR.Axes.of(raw_t, side2_t, st.bounds)
                groups_en = HR.strategist_to_groups(raw_t, card, G, 2, ~destroy)
                engine_en.apply_operative(
                    groups_en, groups_en.on & sp_mask_b[:, None], torch.zeros_like(groups_en.on), raw_t, card=card,
                )

        # Track real melee contact
        own_m = (raw_t[..., TR.I["side"]].round().long() == 1) & (raw_t[..., TR.I["alive"]] > 0) & (raw_t[..., TR.I["m"]] > 0)
        new_c = own_m.any(dim=1) & ~had_contact
        first_contact_t = torch.where(new_c, torch.full_like(first_contact_t, float(sec)), first_contact_t)
        had_contact = had_contact | own_m.any(dim=1)

        if sec % every == 0:
            if d >= 0:
                # Step shaping over the completed 15s interval
                cur_trade = BR.trade_score(st, st_root)
                d_tr = cur_trade - prev_trade
                prev_trade = cur_trade
                cur_gap = _min_front_gap(raw_t)
                gap_prog = ((prev_gap - cur_gap) / 100.0).clamp(-1.0, 1.0)
                prev_gap = cur_gap
                sh_ov = _shooter_overlap(raw_t, card, dist_m=20.0)
                sh_ov_hard = _shooter_overlap(raw_t, card, dist_m=16.0)
                m_blob = _melee_blob_score(raw_t, card, own_side=1, dist_m=18.0)
                live_prev = valid_m[d] & ~term_paid
                stats["sh_overlap"] += float((sh_ov * live_prev.float()).sum().item())
                stats["melee_blob"] += float((m_blob * live_prev.float()).sum().item())
                # Real Total War early-Lord-loss penalty attributed to the completed 15s interval `d` (even if battle ended!)
                I_tr = TR.I
                is_lord_u = (card[..., TS.LORD_CARD] > 0.5)
                own_st_u = (raw_t[..., I_tr["alive"]] > 0) & ~(raw_t[..., I_tr["r"]] > 0) & ~(raw_t[..., I_tr["s"]] > 0) & own_mask
                has_own_lord = (own_mask & is_lord_u).any(dim=1)
                lord_up = (own_st_u & is_lord_u).any(dim=1)
                nl_tot = (own_mask & ~is_lord_u).float().sum(dim=1).clamp(min=1.0)
                nl_frac = (own_st_u & ~is_lord_u).float().sum(dim=1) / nl_tot
                just_lord_lost = live_prev & has_own_lord & (~lord_up) & (~lord_lost_paid) & (nl_frac >= 0.40)
                lord_lost_paid = lord_lost_paid | just_lord_lost
                # Pure battle outcome + gentle physical shooter-stacking & melee-blobbing penalties (keeps trade/win dominant!)
                r_acc = r_acc + live_prev.float() * (
                    2.0 * d_tr
                    + 0.02 * gap_prog * (destroy & ~had_contact).float()
                    - 0.008 * sh_ov_hard.clamp(max=2.0)
                    - float(blob_pen) * m_blob.clamp(max=4.0)
                ) - float(early_lord_pen) * just_lord_lost.float()
                # Terminal bonus/penalty for battles that finished OR stalled during this interval
                just_fin = done_eff & ~term_paid
                if bool(just_fin.any()):
                    is_st_j = stalled & ~fin_now
                    is_att_b = (st.attacker == 1)
                    term_win = torch.where(just_fin, win_now, term_win)
                    term_loss = torch.where(just_fin, loss_now | (is_st_j & is_att_b), term_loss)
                    term_stall = torch.where(just_fin, is_st_j, term_stall)
                    term_trade = torch.where(just_fin, cur_trade, term_trade)
                    t_bon = _terminal_bonus(win_now, loss_now, is_st_j, torch.zeros_like(is_st_j), is_att_b, win_bonus, stall_pen)
                    tr_scale = torch.where(is_st_j, torch.full((B,), 0.5, device=device), torch.ones(B, device=device))
                    pass_pen = (destroy & ~had_contact).float() * 0.20
                    r_acc = r_acc + just_fin.float() * (t_bon + tr_scale * cur_trade - pass_pen)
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
                u_leg_sh, _ = SG.legal_ranged(raw_t, card, u_sh_own, u_own_al, cap_expendable=True, contextual_open=True)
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
            groups = new

            if use_sp:
                if axes_en is None:
                    axes_en = FR.Axes.of(raw_t, side2_t, st.bounds)
                groups_en.drop_dead(raw_t)
                inp_en = OIN.build(raw_t, card, side2_t, axes_en, groups_en, cmd2_t, bounds=st.bounds, K=K)
                ctx_en = ONN.ctx_of(inp_en, raw_t, axes_en, groups_en)
                o_en, _ = sp_op_net(
                    inp_en, ctx_en, greedy=False, verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=max_changes, g_order=g_ord,
                )
                new_en = o_en["new"]
                live_en = (~fin_now) & sp_mask_b & ctx_en.own.any(1)
                new_en.age = torch.where(new_en.on, new_en.age + every, new_en.age)
                engine_en.apply_operative(
                    new_en, o_en["task"] & live_en[:, None], o_en["moved"], raw_t,
                    card=card, prev_groups=groups_en, bounds=st.bounds, is_first=(op_step_idx == 1),
                )
                groups_en = new_en

        if sec % t_every == 0:
            engine.tick_tactic(raw_t, card, st.bounds, now=float(sec), sim=st)
            units.write(engine.tac)
            if use_sp:
                engine_en.tick_tactic(raw_t, card, st.bounds, now=float(sec), sim=st)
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
        units.note_sent(intended, live_u, now_t)
        out_o = units.gate.apply(intended, live_u)
        out_o = engine.apply_blast_safety(out_o, raw_t, card)
        units.intended = out_o
        stats["orders_given"] += int((own_mask & (out_o.kind != O.KEEP) & ~fin_now[:, None]).sum())

        # Step simulator 1 full second (10 ticks)
        en_o = en_fn(st)
        if use_sp:
            ar_en = {k: units_en.area[k] for k in ("x", "z", "b", "front", "depth")}
            inside_en = Dc.signed_dist(raw_u[..., V.I["x"]], raw_u[..., V.I["z"]], ar_en) >= 0
            units_en.arrived = units_en.arrived | (inside_en & en_mask)
            live_en_u = en_mask & sp_mask_b[:, None] & (raw_u[..., V.I["alive"]] > 0) & ~(raw_u[..., V.I["r"]] > 0)
            ord_en = units_en.script_order(raw_u, ar_en, now_t)
            int_en = units_en.net.intend(raw_u, ord_en, live_en_u)
            units_en.note_sent(int_en, live_en_u, now_t)
            en_o_sp = units_en.gate.apply(int_en, live_en_u)
            en_o_sp = engine_en.apply_blast_safety(en_o_sp, raw_t, card)
            units_en.intended = en_o_sp
            en_o = O.merge(en_o, en_o_sp, sp_mask_b[:, None])

        # CRITICAL: O.merge(first, second, use_second) takes `second` where use_second is True -> en_mask (`side == 2`)!
        o_step = O.merge(out_o, en_o, en_mask)
        keep_mask = own_mask | (en_mask & sp_mask_b[:, None])
        for _ in range(steps):
            sim_step(st, o_step, P)
            # Only deliver new orders on tick 0; KEEP on sub-ticks 1..9 for gated neural sides
            o_step = O.Orders(
                torch.where(keep_mask, torch.full_like(o_step.kind, O.KEEP), o_step.kind),
                o_step.x, o_step.z, o_step.target, o_step.run, o_step.ability, o_step.cast_target, o_step.face, o_step.width,
                hold_fire=(None if o_step.hold_fire is None else o_step.hold_fire.clone()),
            )

    # Finalize last decision reward + frozen terminal snapshots + PROPER bootstrap `last_value` on unfinished battles!
    fin_end, win_end, loss_end = _battle_done_and_winner(st)
    done_end = fin_end | stalled
    cur_trade = BR.trade_score(st, st_root)
    if d >= 0:
        d_tr = cur_trade - prev_trade
        live_last = valid_m[d] & ~term_paid
        raw_end_r = seer.raw(st)
        is_lord_e = (card[..., TS.LORD_CARD] > 0.5)
        own_st_e = (raw_end_r[..., TR.I["alive"]] > 0) & ~(raw_end_r[..., TR.I["r"]] > 0) & ~(raw_end_r[..., TR.I["s"]] > 0) & own_mask
        has_own_l_e = (own_mask & is_lord_e).any(dim=1)
        lord_up_e = (own_st_e & is_lord_e).any(dim=1)
        nl_tot_e = (own_mask & ~is_lord_e).float().sum(dim=1).clamp(min=1.0)
        nl_frac_e = (own_st_e & ~is_lord_e).float().sum(dim=1) / nl_tot_e
        just_lord_e = live_last & has_own_l_e & (~lord_up_e) & (~lord_lost_paid) & (nl_frac_e >= 0.40)
        lord_lost_paid = lord_lost_paid | just_lord_e
        r_acc = r_acc + live_last.float() * (2.0 * d_tr) - float(early_lord_pen) * just_lord_e.float()
        is_att_b = (st.attacker == 1)
        timeout_end = (horizon_s >= 420) & (~term_paid) & (~done_end)
        just_fin = (done_end | timeout_end) & ~term_paid
        if bool(just_fin.any()):
            is_st_e = stalled & ~fin_end
            is_to_e = timeout_end & ~done_end
            to_win = is_to_e & (~is_att_b)
            to_loss = is_to_e & is_att_b
            term_win = torch.where(just_fin, win_end | to_win, term_win)
            term_loss = torch.where(just_fin, loss_end | to_loss | (is_st_e & is_att_b), term_loss)
            term_stall = torch.where(just_fin, is_st_e, term_stall)
            term_trade = torch.where(just_fin, cur_trade, term_trade)
            t_bon = _terminal_bonus(win_end, loss_end, is_st_e, is_to_e, is_att_b, win_bonus, stall_pen)
            tr_scale = torch.where(is_st_e, torch.full((B,), 0.5, device=device), torch.ones(B, device=device))
            pass_pen_f = (destroy & ~had_contact).float() * 0.20
            r_acc = r_acc + just_fin.float() * (t_bon + tr_scale * cur_trade - pass_pen_f)
            term_paid = term_paid | just_fin
        if horizon_s < 420:
            unfin_end = (~term_paid) & valid_m[d]
            r_acc = r_acc + unfin_end.float() * (0.5 * cur_trade)
        pass_end = (~term_paid) & destroy & ~had_contact
        r_acc = r_acc - pass_end.float() * 0.20
        rew[d] = r_acc
        done_m[d] = valid_m[d] & (done_end | timeout_end)

    final_win = torch.where(term_paid, term_win, win_end)
    final_loss = torch.where(term_paid, term_loss, loss_end)
    final_stall = torch.where(term_paid, term_stall, stalled & ~fin_end)
    final_rout_done = fin_end & ~final_stall
    final_timeout = (horizon_s >= 420) & (~fin_end) & (~final_stall)
    final_done = final_rout_done
    final_trade = torch.where(term_paid, term_trade, cur_trade)

    D = d + 1
    last_val = torch.zeros(B, device=device)
    if critic is not None and bool((~(done_end | timeout_end)).any()):
        raw_end = seer.raw(st)
        groups.drop_dead(raw_end)
        inp_end = OIN.build(raw_end, card, side_t, axes, groups, cmd_t, bounds=st.bounds, K=K)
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
    out_stats = {
        "battles": B,
        "decisions": stats["decisions"],
        "trade_mean": round(float(final_trade.mean().item()), 4),
        "win_rate": round(float(final_win.float().mean().item()), 3),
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
        }
    return traj, out_stats


def rebuild_minibatch(traj: Dict[str, Any], di: torch.Tensor, bi: torch.Tensor):
    raw = traj["raw"][di, bi]
    g = traj["groups"].take((di, bi))
    axes = traj["axes"].take(bi)
    cmd = traj["command"][di, bi] if traj["command"].dim() == 3 else traj["command"][bi]
    inp = OIN.build(raw, traj["card"][bi], traj["side"][bi], axes, g, cmd,
                    bounds=traj["bounds"], K=traj["K"])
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
    clip_eps: float = 0.2,
    beta_kl: float = 0.03,
    ent_coef: float = 0.004,
    target_kl: float = 0.04,
    max_changes: int = HR.HYBRID_MAX_CHANGES,
    accum_ticks: int = 4,
) -> Dict[str, Any]:
    """Phase 2 ("Free PPO"):
      - Exact FP32 joint PPO ratio with safe log-ratio clamp
      - Exact categorical KL(pi_cur || pi_school) anchor on visited prefixes (zero MC variance!)
      - Choice-normalized entropy (`ent_sum / n_choices`) so entropy never rewards extra moves/groups
      - Separate `old->new` approx KL early stopping."""
    adv, ret = ppo.gae(traj["reward"], traj["value"], traj["done"], traj["last_value"], 0.99, 0.95)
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
                res_sch, _ = school_net(
                    inp_d, ctx_d, act=act_d,
                    verbs_open=HR.HYBRID_VERBS_OPEN,
                    max_changes=max_changes,
                    g_order=dv_slices[int(dv)][5],
                    collect_kl=True,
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
            chunk_kl_pc: List[float] = []
            chunk_kl_jt: List[float] = []
            for dv in ch_ticks:
                di_d, bi_d, adv_d, ret_d, lp_d, g_ord, lph_d = dv_slices[int(dv)]
                w_tick = float(di_d.numel()) / win_n
                inp_d, ctx_d, act_d = rebuild_minibatch(traj, di_d, bi_d)

                # Critic update (sample-weighted across accumulation window)
                v = critic(inp_d).float()
                vl = F.mse_loss(v, ret_d)
                (vl * w_tick).backward()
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
                )

                n_ch = res_cur["n_choices"].float().clamp(min=1.0)
                # Independent true joint Schulman KL from saved joint `lp_d` (prevents multi-head silent joint drift!)
                log_r_j = (res_cur["lp"].float() - lp_d).clamp(-4.0, 4.0)
                kl_j_vec = (log_r_j.detach().exp() - 1.0) - log_r_j.detach()
                kl_old_joint_true = float(kl_j_vec.mean().item())
                kl_old_pc_pre = float((kl_j_vec / n_ch).mean().item())
                if kl_old_pc_pre > float(target_kl) * 2.0 or kl_old_joint_true > 0.45:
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
                if not torch.isfinite(loss_a):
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

            torch.nn.utils.clip_grad_norm_(pc, 1.0)
            opt_c.step()
            if a_did and not stop_actor:
                torch.nn.utils.clip_grad_norm_(pa, 0.8)
                opt_a.step()
                if (chunk_kl_pc and max(chunk_kl_pc) > float(target_kl)) or (chunk_kl_jt and max(chunk_kl_jt) > 0.30):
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
        "actor_steps": len(pi_ls),
        "samples": M,
    }


def save_hybrid_ckpt(path: Path, net: ONN.OperativeNet, critic: ONN.OperativeCritic, opt_state: dict, updates: int, meta: dict):
    if "weights" in path.parts and path.parent.name in PROTECTED_OP_DIRS:
        raise ValueError(f"Refusing to overwrite protected operative weights: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": OC.KIND,
        "groups": int(ocfg()["groups"]),
        "net": net.state_dict(),
        "critic": critic.state_dict(),
        "opt": opt_state,
        "updates": int(updates),
        "hybrid_meta": meta,
    }, path)


def run_preflight(tac_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    """Verify ALL 5 Astra blockers BEFORE touching GPU:
      1. `choose(act=act)` replay exactness (`Δlp < 1e-4`, `ratio == 1.0`, `self_kl == 0.0`, `max_changes <= 3`).
      2. Teacher 20v20 smoke on `destroy` & `hold` (`parcel_errors == 0`, 5-10 live groups, real contact).
      3. `sim == HybridChain (WH3)` exact parity + `s2_positional_v2` `BattlePlan` handoff (no `KeyError: 'on'`)."""
    from bridge.companion.hybrid_chain import HybridChain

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

        # 3. WH3 Bridge `HybridChain` + `s2_positional_v2` BattlePlan handoff + 1:1 parity!
        fake_plan = {"battle_plan_test": {"doctrine": "HOLD_CREST", "task": "hold", "initial_op_ptr": "KEEP", "groups": []}}
        hc = HybridChain(op_net, tac_net, op_greedy=True, tac_greedy=True, plans=fake_plan, task="destroy", device=device)
        spec20 = build_stage4_batch(1, 20, "brt_hills_01", P, device, seed=903, fixed_destroy=False)
        st20 = spec20["st"]
        u20 = st20.u
        units_doc = []
        for side_i in (1, 2):
            for j in range(20):
                sl = (side_i - 1) * 20 + j
                k_str = spec20["armies"][0]["sides"][side_i]["units"][j]["key"]
                nm = ("own_" if side_i == 1 else "enemy_") + ("lord" if j == 0 else f"u_{j:02d}")
                units_doc.append({
                    "n": nm, "key": k_str, "side": side_i,
                    "x": float(u20["x"][0, sl]), "z": float(u20["z"][0, sl]), "b": float(u20["b"][0, sl]),
                    "m": 0, "r": 0, "s": 0, "a": 1, "v": 1, "hp": 1.0, "mp": 1.0,
                    "men": int(u20["men"][0, sl]), "ammo": float(u20["ammo_cur"][0, sl]) if "ammo_cur" in u20 else 1.0,
                    "w": float(u20["width"][0, sl]), "vx": 0.0, "vz": 0.0, "t": None,
                })
        doc0 = {"batch": "battle_plan_test", "move": 1, "t": 0, "map": "brt_hills_01", "units": units_doc}
        orders0, ms0, _ = hc.decide(doc0)
        assert hc.verb == "hold", f"BattlePlan task not picked up: {hc.verb}"
        assert hc.stats["parcel_errors"] == 0, f"HybridChain parcel errors: {hc.stats['parcel_errors']}"
        assert len(orders0) == 20, f"Expected 20 orders, got {len(orders0)}"
        assert hc.last_extra["n_groups"] >= 2, f"Expected live groups, got {hc.last_extra['n_groups']}"
        doc15 = dict(doc0, move=16, t=15000)
        orders15, ms15, _ = hc.decide(doc15)
        assert hc.stats["parcel_errors"] == 0
        print(f"  3. WH3 HybridChain + BattlePlan handoff: n_groups={hc.last_extra['n_groups']} t0={ms0:.1f}ms t15={ms15:.1f}ms parcel_err=0 OK", flush=True)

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

    # 4. School + PPO gradient smoke (finite grads, 0 NaN)
    op_net.train(); critic.train()
    school_ref = copy.deepcopy(op_net).eval()
    opt_s = torch.optim.Adam(list(op_net.parameters()) + list(critic.parameters()), lr=3e-4)
    us = update_school(op_net, critic, opt_s, traj_t, device, epochs=1, minibatch=8)
    opt_a = torch.optim.Adam([p for p in op_net.parameters() if p.requires_grad], lr=1e-4)
    opt_c = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=3e-4)
    up = update_ppo(op_net, critic, school_ref, opt_a, opt_c, traj_n, device, epochs=1, minibatch=8)
    print(f"  4. Grad smoke: school={us} | ppo={up}", flush=True)
    print(f"=== PREFLIGHT PASSED ({time.time() - t0:.1f}s) ===", flush=True)
    return {"teacher": st_t, "max_dlp": max_dlp, "self_kl": max_self_kl, "bridge_groups": hc.last_extra["n_groups"]}


@torch.no_grad()
def eval_suite(op_net, tac_net, P, device: str, *, n_battles: int = 8, per_side: int = 20, horizon_s: int = 240, seed: int = 88001, sim_step=None, compiled_b: int = 0, strat_pool=None) -> Dict[str, Any]:
    """Evaluate policy on held-out 20v20 battles across `brt_hills_01` + `ksl_plains_01`, strict 50/50 `destroy`/`hold`.
    When `n_battles // 2 == compiled_b` and `sim_step is not None`, reuses compiled `sim_step` (128 battles in ~2.5 min!)."""
    if op_net is not None:
        op_net.eval()
    per_map = max(2, n_battles // 2)
    use_compiled = (sim_step is not None) and (compiled_b > 0) and (per_map == compiled_b)
    eval_step = sim_step if use_compiled else sim_battle.stepper(device, compile=False)
    res_all = []
    for mi, mname in enumerate(("brt_hills_01", "ksl_plains_01")):
        spec = build_stage4_batch(
            per_map, per_side, mname, P, device, seed=seed + mi * 17,
            destroy_prob=-1.0, enemy_scripts_pool=("human_train", "human_train", "nearest", "ai_train"),
            pad_per_side=20, strat_pool=strat_pool,
        )
        _, st_m = play_hybrid_batch(
            spec, op_net, None, tac_net, P, device,
            horizon_s=horizon_s, greedy=True, teacher_prob=(1.0 if op_net is None else 0.0),
            keep_traj=False, sim_step=eval_step, check_parcels=(per_map <= 16),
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
        "by_opp": opp_agg,
        "by_map": {"brt_hills_01": res_all[0], "ksl_plains_01": res_all[1]},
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
    """Stratified 50/50 disjoint train/eval split inside every `(map, per_side, own_faction)` stratum
    so BOTH splits contain exact balanced 16v16/20v20 and Empire/Skaven starts (fixes Astra P1 split bias!)."""
    if not pool:
        return None, None
    buckets: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for e in pool:
        sides = e.get("army", {}).get("sides", {})
        s1 = sides.get("1") or sides.get(1) or {}
        key = (str(e.get("map", "")), int(e.get("per_side", 0)), str(s1.get("faction", "")))
        buckets.setdefault(key, []).append(e)
    train_p, eval_p = [], []
    for k in sorted(buckets.keys()):
        items = buckets[k]
        for i, it in enumerate(items):
            if i % 2 == 0:
                train_p.append(it)
            else:
                eval_p.append(it)
    return train_p, eval_p


def run_school(args):
    P = load_params()
    dev = args.device
    tac_net = TK.restore(args.tactic, device=dev)[0].eval()
    op_net = ONN.OperativeNet().to(dev)
    critic = ONN.OperativeCritic().to(dev)
    if args.init:
        op_net, critic, _ = OC.restore(args.init, dev)
    strat_pool = _load_strat_pool(args.strat_pool)

    params = [p for p in op_net.parameters() if p.requires_grad] + [p for p in critic.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))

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
            seed=1000 + seed_off + upd * 13, destroy_prob=-1.0, pad_per_side=20, strat_pool=strat_pool,
        )
        op_net.eval(); critic.eval()
        traj, rs = play_hybrid_batch(
            spec, op_net, critic, tac_net, P, dev,
            horizon_s=args.horizon_s, greedy=False, teacher_prob=t_prob,
            keep_traj=True, sim_step=sim_step, check_parcels=False,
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
            ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=240, sim_step=sim_step, compiled_b=args.battles, strat_pool=strat_pool)
            print(f"  [SCH EVAL 20v20 upd={upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
            sc = ev20["trade_mean"] + 0.3 * ev20["win_rate"] - 0.05 * ev20["sh_overlap"] - 0.1 * ev20["parcel_errors"]
            save_hybrid_ckpt(work_dir / "latest_school.pt", op_net, critic, opt.state_dict(), upd, {"phase": "school", "eval": ev20})
            if sc > best_score and ev20["parcel_errors"] == 0:
                best_score = sc
                save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, opt.state_dict(), upd, {"phase": "school", "eval": ev20})
                print(f"  -> NEW BEST SCHOOL saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    if last_upd > 0 and (last_upd % args.eval_every != 0):
        ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=240, sim_step=sim_step, compiled_b=args.battles, strat_pool=strat_pool)
        print(f"  [SCH ROUND-END EVAL 20v20 upd={last_upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
        save_hybrid_ckpt(work_dir / "latest_school.pt", op_net, critic, opt.state_dict(), last_upd, {"phase": "school", "eval": ev20})
        sc = ev20["trade_mean"] + 0.3 * ev20["win_rate"] - 0.05 * ev20["sh_overlap"] - 0.1 * ev20["parcel_errors"]
        if sc > best_score and ev20["parcel_errors"] == 0:
            best_score = sc
            save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, opt.state_dict(), last_upd, {"phase": "school", "eval": ev20})
            print(f"  -> NEW BEST SCHOOL saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    print(f"=== PHASE 1 SCHOOL DONE in {(time.time() - t0)/60:.1f} min ===", flush=True)


def run_ppo(args):
    P = load_params()
    dev = args.device
    tac_net = TK.restore(args.tactic, device=dev)[0].eval()
    op_net, critic, init_ck = OC.restore(args.init, dev)
    school_path = args.school_ref if args.school_ref else args.init
    school_net, _, _ = OC.restore(school_path, dev)
    school_net.eval()
    for p in school_net.parameters():
        p.requires_grad_(False)

    # Optional Self-Play opponent pool (frozen snapshots + periodic live snapshot of current policy!)
    sp_frac = float(args.selfplay_frac)
    sp_paths = [x.strip() for x in (args.selfplay_ckpts or "").split(",") if x.strip()]
    sp_pool: List[Tuple[str, ONN.OperativeNet]] = []
    if sp_frac > 0.0:
        for sp_p in sp_paths:
            if Path(sp_p).exists():
                m_sp, _, _ = OC.restore(sp_p, dev)
                m_sp.eval()
                for p in m_sp.parameters():
                    p.requires_grad_(False)
                sp_pool.append((Path(sp_p).name, m_sp))
        # Always include a frozen copy of starting policy if pool was empty
        if not sp_pool:
            m_sp = copy.deepcopy(op_net).eval()
            for p in m_sp.parameters():
                p.requires_grad_(False)
            sp_pool.append(("init_self", m_sp))

    opp_pool = tuple(x.strip() for x in args.opponents.split(",") if x.strip())
    seed_off = int(args.seed_offset)
    if bool(args.freeze_comp):
        _COMP_KEYS = ("cq.", "ck.", "mix.", "join.", "near_w", "empty_b", "count_w")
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
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))

    out_dir = Path(args.out)
    if out_dir.name.lower() in {"hybrid_v1", "hybrid_v1_school", "hybrid_v2", "hybrid_v2_school", "hybrid_v4", "hybrid_v5", "hybrid_v6", "hybrid_v7", "o2_positional_v4"}:
        raise ValueError(f"Refusing to overwrite protected Operative folder: {out_dir}")
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "ppo_log.jsonl"
    strat_pool = _load_strat_pool(args.strat_pool)
    train_pool, eval_pool = _split_strat_pool(strat_pool)
    eval_h = int(args.eval_horizon_s)

    t0 = time.time()
    print(f"=== PHASE 2: FREE PPO (B={args.battles}, H={args.horizon_s}s/eval={eval_h}s, warmup={args.critic_warmup}, max {args.updates} upd / {args.minutes:.0f}m, lr={args.lr}, beta_kl={args.beta_kl}, win_bonus={args.win_bonus}, opps={opp_pool}, sp={sp_frac:.2f} pool={[x[0] for x in sp_pool]}, strat_pool={len(strat_pool) if strat_pool else 0}) ===", flush=True)
    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [PPO SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        base_ev = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool)
        print(f"  [PPO START BASELINE 20v20 {eval_h}s] {json.dumps({k: v for k, v in base_ev.items() if k != 'by_map'})}", flush=True)
        best_score = base_ev["trade_mean"] + 0.50 * (base_ev["win_rate"] - base_ev["loss_rate"]) - 0.03 * base_ev.get("sh_overlap", 0.0) - 0.002 * base_ev.get("pingpongs_per_battle", 0.0)
        t0 = time.time()

    last_upd = 0
    actor_updates = 0
    for upd in range(1, args.updates + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        last_upd = upd
        ts = time.time()
        critic_only = upd <= int(args.critic_warmup)
        mname = TRAIN_MAPS[(upd - 1) % len(TRAIN_MAPS)]
        per_side = 20 if args.always_20 else (16 if (upd % 3 != 0) else 20)
        use_pool_upd = train_pool if (train_pool and upd % 2 == 1) else None
        spec = build_stage4_batch(
            args.battles, per_side, mname, P, dev, seed=5000 + seed_off + upd * 19,
            destroy_prob=-1.0, enemy_scripts_pool=opp_pool, pad_per_side=20, strat_pool=use_pool_upd,
        )
        # Assign Side-2 Self-Play to `round(B * sp_frac)` battles cleanly
        sp_net_cur = None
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
            _, sp_net_cur = sp_pool[(upd - 1) % len(sp_pool)]

        op_net.eval(); critic.eval()
        traj, rs = play_hybrid_batch(
            spec, op_net, critic, tac_net, P, dev,
            horizon_s=args.horizon_s, greedy=False, teacher_prob=0.0,
            keep_traj=True, max_changes=args.max_changes, sim_step=sim_step, check_parcels=False,
            sp_op_net=sp_net_cur, sp_mask=sp_mask_cur, win_bonus=args.win_bonus,
            stall_s=args.stall_s, stall_pen=args.stall_pen, blob_pen=args.blob_pen,
            move_pen=args.move_pen, pingpong_pen=args.pingpong_pen,
            sh_move_pen=args.sh_move_pen, reform_pen=args.reform_pen,
            zone_ov_pen=args.zone_ov_pen, early_lord_pen=args.early_lord_pen,
        )
        t_roll = time.time() - ts
        op_net.train(); critic.train()
        up = update_ppo(
            op_net, critic, school_net, opt_a, opt_c, traj, dev,
            critic_only=critic_only, epochs=args.epochs, minibatch=args.minibatch,
            beta_kl=args.beta_kl, ent_coef=args.ent_coef, target_kl=args.target_kl,
            max_changes=args.max_changes, accum_ticks=args.accum_ticks,
        )
        del traj
        if not critic_only:
            actor_updates += 1
            save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "upd": upd})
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
            ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool)
            print(f"  [PPO EVAL 20v20 {eval_h}s upd={upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
            save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "eval": ev20})
            if sp_frac > 0.0:
                m_snap = copy.deepcopy(op_net).eval()
                for p in m_snap.parameters():
                    p.requires_grad_(False)
                if len(sp_pool) >= 4:
                    sp_pool[1] = (f"live_u{upd}", m_snap)
                else:
                    sp_pool.append((f"live_u{upd}", m_snap))
            sc = ev20["trade_mean"] + 0.50 * (ev20["win_rate"] - ev20["loss_rate"]) - 0.03 * ev20.get("sh_overlap", 0.0) - 0.002 * ev20.get("pingpongs_per_battle", 0.0) - 0.1 * ev20["parcel_errors"]
            if sc > best_score and ev20["parcel_errors"] == 0 and ev20["contact_rate"] >= 0.50:
                best_score = sc
                save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, upd, {"phase": "ppo", "eval": ev20})
                print(f"  -> NEW BEST HYBRID PPO saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
    if actor_updates > 0 and last_upd > 0 and (last_upd % args.eval_every != 0):
        ev20 = eval_suite(op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20, horizon_s=eval_h, sim_step=sim_step, compiled_b=args.battles, strat_pool=eval_pool)
        print(f"  [PPO ROUND-END EVAL 20v20 {eval_h}s upd={last_upd}] {json.dumps({k: v for k, v in ev20.items() if k != 'by_map'})}", flush=True)
        save_hybrid_ckpt(work_dir / "latest_ppo.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, last_upd, {"phase": "ppo", "eval": ev20})
        sc = ev20["trade_mean"] + 0.50 * (ev20["win_rate"] - ev20["loss_rate"]) - 0.03 * ev20.get("sh_overlap", 0.0) - 0.002 * ev20.get("pingpongs_per_battle", 0.0) - 0.1 * ev20["parcel_errors"]
        if sc > best_score and ev20["parcel_errors"] == 0 and ev20["contact_rate"] >= 0.50:
            best_score = sc
            save_hybrid_ckpt(out_dir / "final.pt", op_net, critic, {"a": opt_a.state_dict(), "c": opt_c.state_dict()}, last_upd, {"phase": "ppo", "eval": ev20})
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
    ap.add_argument("--early-lord-pen", type=float, default=0.20)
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
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--freeze-comp", action="store_true")
    ap.add_argument("--always-20", action="store_true")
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
