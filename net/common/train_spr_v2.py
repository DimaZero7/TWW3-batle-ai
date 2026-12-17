"""Self-contained Step-3A Trainer for `RelEntityBackboneV2 + SPRPhysicsHeadV2` (`net/common/train_spr_v2.py`).

Collects fresh battlefield trajectories on 5 clean training maps strictly disjoint from `OOD_MAPS` & `P4`:
    SPR_TRAIN_MAPS = ("ksl_plains_01", "brt_hills_01", "emp_forest_01", "badlands_wastelands_01", "dar_mountains_01")
Splits `train` / `val` strictly by canonical `family_id` (`0%` leak), trains with `BF16` AMP on GPU,
supervises `+5s / +15s` physical targets `(d_hp, d_mp, melee, real_ammo_spent, rout, terrain_los)`,
strictly masked `* has_trees` trunk loss, and auxiliary `V_rem` (51-bin HL-Gauss), and saves the best
checkpoint by `val_loss` to `tmp/s2p3_runs/backbone_v2_spr/best.pt` with `.sha256` sidecar & JSON metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from net.common import branch_rollout as BR
from net.common import campaign_reward as CR
from net.common import parallel_rollout as PR
from net.common import rel_backbone_v2 as RB2
from net.common import remaining_value as RV
from net.common import vision_v2 as V2
from net.common.scenarios import generator as SGEN
from net.operative import frame as FR
from net.operative import nav as NAV
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.unit import ckpt as UT
from net.unit import scripts as SC
from sim import orders as O
from sim import params as SP_PARAMS
from sim import scenario as SIM_SCN

SPR_TRAIN_MAPS: Tuple[str, ...] = (
    "ksl_plains_01",
    "brt_hills_01",
    "emp_forest_01",
    "badlands_wastelands_01",
    "dar_mountains_01",
)
P4_MAPS: Tuple[str, ...] = ("ksl_river_01", "emp_grasslands_01")
assert set(SPR_TRAIN_MAPS).isdisjoint(set(SGEN.OOD_MAPS) | set(P4_MAPS))


def _atomic_save_with_sha256(obj: Dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    Path(str(path) + ".sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8")
    return sha


def build_spr_family_pools(
    *,
    n_train: int = 80,
    n_val: int = 20,
    seed: int = 20261216,
    load_terrain: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build disjoint `train` / `val` scenario pools over `SPR_TRAIN_MAPS` with 0% `family_id` overlap."""
    gen = SGEN.ScenarioGenerator(
        train_maps=SPR_TRAIN_MAPS,
        ood_maps=SGEN.OOD_MAPS,
        load_terrain=load_terrain,
    )
    used_fams: set[str] = set()
    train_entries: List[Dict[str, Any]] = []
    val_entries: List[Dict[str, Any]] = []
    cursor = int(seed)
    n_maps = len(SPR_TRAIN_MAPS)
    n_forms = len(SGEN.ENEMY_FORMATIONS)
    attempts = 0
    max_attempts = max((int(n_train) + int(n_val)) * 40, 200)
    while (len(train_entries) < int(n_train) or len(val_entries) < int(n_val)) and attempts < max_attempts:
        attempts += 1
        cursor += 1
        idx_tot = len(train_entries) + len(val_entries)
        m_name = SPR_TRAIN_MAPS[idx_tot % n_maps]
        en_form = SGEN.ENEMY_FORMATIONS[(idx_tot // n_maps) % n_forms]
        ent = gen.sample_scenario(
            cursor,
            mode="equal_1x",
            split="val" if (len(train_entries) >= int(n_train)) else "train",
            map_name=m_name,
            enemy_formation=en_form,
            ood=False,
            scenario_id=f"spr_s_{idx_tot:04d}",
        )
        fid = str(ent["family_id"])
        if fid in used_fams:
            continue
        is_val = V2.is_val_family(fid)
        if is_val and len(val_entries) < int(n_val):
            ent["split"] = "val"
            ent["stage_split"] = "val"
            used_fams.add(fid)
            val_entries.append(ent)
        elif (not is_val) and len(train_entries) < int(n_train):
            ent["split"] = "train"
            ent["stage_split"] = "train"
            used_fams.add(fid)
            train_entries.append(ent)

    f_tr = {str(e["family_id"]) for e in train_entries}
    f_va = {str(e["family_id"]) for e in val_entries}
    assert f_tr.isdisjoint(f_va), "family_id leak between SPR train and val!"
    maps_used = {e["map"] for e in train_entries + val_entries}
    assert maps_used.isdisjoint(set(SGEN.OOD_MAPS) | set(P4_MAPS))
    info = {
        "train_scenarios": len(train_entries),
        "val_scenarios": len(val_entries),
        "train_families": len(f_tr),
        "val_families": len(f_va),
        "maps": sorted(maps_used),
    }
    return train_entries, val_entries, info


def _rollout_spr_trajectories(
    entries: Sequence[Dict[str, Any]],
    P: Any,
    device: str | torch.device,
    *,
    batch_size: int = 8,
    max_sec: int = 160,
    sample_stride_s: int = 5,
    seed: int = 101,
    compile_sim: bool = False,
    compile_b: Optional[int] = None,
) -> Tuple[List[Dict[str, torch.Tensor]], Dict[str, float]]:
    """Simulate fresh active combat trajectories grouped by map and extract clean `(node, edge, mask, +5s/+15s GT, +5s trunk, V_rem)`."""
    stride = max(1, int(sample_stride_s))
    assert 5 % stride == 0 and 15 % stride == 0, f"sample_stride_s={stride} must divide 5 and 15"
    rng = random.Random(seed)
    by_map: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_map.setdefault(str(e["map"]), []).append(e)

    from net.matchup import duel as DU
    from sim import terrain as TER

    if compile_sim:
        # Keep the terrain registry fixed across both splits before the first graph.
        for name in SPR_TRAIN_MAPS:
            DU.map_id(name)
    sim_step = PR.stepper(device, not compile_sim, compile_b or batch_size)
    steps_per_sec = round(1.0 / P.dt)
    nav_cache: Dict[str, Any] = {}
    samples: List[Dict[str, torch.Tensor]] = []
    stats_acc = {
        "n_battles": 0, "fin_end": 0, "invis_picks": 0,
        "unit_steps": 0, "nz_dhp": 0, "nz_ammo": 0, "contact": 0, "rout": 0, "order_valid": 0, "own_steps": 0,
    }

    I = TR.I
    for map_name, m_entries in by_map.items():
        t_map0 = time.perf_counter()
        if map_name not in nav_cache:
            nav_cache[map_name] = NAV.load_nav_map(map_name)
        nav_m = nav_cache[map_name]
        for start_i in range(0, len(m_entries), batch_size):
            chunk = list(m_entries[start_i:start_i + batch_size])
            if not chunk:
                continue
            specs = [e["army"] for e in chunk]
            st = SIM_SCN.build(specs, P, device=device, per_side=20)
            st_root = BR._slice_state(st, list(range(st.B)))
            B, N = int(st.B), int(st.N)
            # Load real terrain / ground / trees / passable layers onto `st`
            mid = DU.map_id(map_name)
            if mid is not None and int(mid) >= 0:
                TER.set_map(st, mid)

            card = UT.cards(st, device).float()
            pext = V2.passport_75_from_state(st, device=device)
            card75, unit_h, veg_m, reload_s = pext["card75"], pext["unit_h"], pext["veg_m"], pext["reload_s"]
            has_miss = card75[..., 28] > 0.5
            seer = TR.Seer(P)
            ring = V2.HistoryRing1s(B, N, device=device)
            side_t = torch.ones(B, dtype=torch.long, device=device)

            en_names = [
                str(e.get("enemy_script") or rng.choice(("ai_like", "human", "nearest")))
                for e in chunk
            ]
            en_fn = BR.make_enemy_fn(en_names)
            own_mask = st.u["side"] == 1
            en_mask = st.u["side"] == 2
            unit_s1 = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=False, wave1_retreat_safe=True)
            r0_cfg = RV.starting_gold_ratio(st_root, own_side=1)
            phi0 = torch.zeros(B, dtype=torch.float32, device=device)

            # Fix battlefield axes at t=0 (1:1 contract with hybrid_snapshot and bridge)
            axes_0: Optional[FR.Axes] = None
            last_own_o: Optional[O.Orders] = None
            last_o_live = torch.zeros((B, N), dtype=torch.bool, device=device)
            last_o_tgt = torch.full((B, N), -1, dtype=torch.long, device=device)
            last_o_kind = torch.full((B, N), O.HOLD, dtype=torch.long, device=device)
            last_o_x = st.u["x"].clone()
            last_o_z = st.u["z"].clone()
            last_o_run = torch.zeros((B, N), dtype=torch.bool, device=device)

            trace: List[Dict[str, Any]] = []
            done_hist = torch.zeros(B, dtype=torch.bool, device=device)
            eye_n = torch.eye(N, dtype=torch.bool, device=device)[None]

            for sec in range(int(max_sec)):
                raw_t = seer.raw(st)
                if axes_0 is None:
                    axes_0 = FR.Axes.of(raw_t, side_t, st.bounds)
                alive_n = raw_t[..., I["alive"]] > 0
                obs_h = alive_n & (
                    (raw_t[..., I["side"]].round().long() == 1) | (raw_t[..., I["vis"]] > 0)
                )
                ring.push(
                    raw_t[..., I["ammo"]], raw_t[..., I["hp"]], raw_t[..., I["mp"]],
                    raw_t[..., I["fire"]] > 0.5, obs_h, t_sec=float(sec),
                )
                fin_b = st.done.clone()
                done_hist = done_hist | fin_b

                if sec % stride == 0:
                    hist5 = ring.features(reload_s, has_miss)
                    # Extract valid finite move/withdraw ox/oz from previous second's issued own orders
                    if last_own_o is not None:
                        mv_o = own_mask & ((last_own_o.kind == O.MOVE) | (last_own_o.kind == O.WITHDRAW))
                        ox = torch.where(mv_o, last_own_o.x.float(), torch.full_like(last_own_o.x.float(), float("nan")))
                        oz = torch.where(mv_o, last_own_o.z.float(), torch.full_like(last_own_o.z.float(), float("nan")))
                    else:
                        ox = torch.full((B, N), float("nan"), dtype=torch.float32, device=device)
                        oz = torch.full((B, N), float("nan"), dtype=torch.float32, device=device)

                    inp = V2.build_v2_inputs(
                        raw_t, card75, side_t, axes=axes_0, bounds=st.bounds,
                        ox=ox, oz=oz, hist5=hist5, unit_h=unit_h, veg_m=veg_m,
                        nav_list=[nav_m] * B, include_threat=True,
                    )

                    # Observable pair mask strictly enforcing: side_j != side_i & alive_i & alive_j & vis_j & is_missile_i & in_range_ij & (i != j)
                    side_l = raw_t[..., I["side"]].round().long()
                    vis_j = (raw_t[..., I["vis"]] > 0)
                    e_t = inp["edge"]
                    in_rng_ij = e_t[..., 2] >= 0.0
                    fire_pair_mask = (
                        (side_l[:, :, None] != side_l[:, None, :])
                        & (side_l[:, :, None] > 0)
                        & (side_l[:, None, :] > 0)
                        & alive_n[:, :, None]
                        & alive_n[:, None, :]
                        & vis_j[:, None, :]
                        & has_miss[:, :, None]
                        & in_rng_ij
                        & (~eye_n)
                    )
                    # Store per-unit terrain_los at this timestep (only used at future t+5s/t+15s, zero current leakage!)
                    terr_los_u = (
                        torch.where(fire_pair_mask, e_t[..., 12], torch.zeros_like(e_t[..., 12])).sum(dim=-1)
                        / fire_pair_mask.float().sum(dim=-1).clamp(min=1.0)
                    )
                    terr_los_has = fire_pair_mask.any(dim=-1)
                    has_trees_b = e_t[:, 0, 0, 17] > 0.5
                    trunk_mask_ij = fire_pair_mask & has_trees_b[:, None, None]
                    phi_now = CR.state_potential(st, r0=r0_cfg, phi0=phi0, own_side=1).float()

                    ord_v_cnt = int((inp["node"][..., 75 + 22 + 1 + 28 + 15 + 3 + 2] > 0.5).sum().item())
                    stats_acc["order_valid"] += ord_v_cnt
                    stats_acc["own_steps"] += int((own_mask & alive_n).sum().item())

                    trace.append({
                        "sec": sec,
                        "node": inp["node"].detach().cpu(),
                        "edge": inp["edge"].detach().cpu(),
                        "mask": inp["mask"].detach().cpu(),
                        "hp": raw_t[..., I["hp"]].float().detach().cpu(),
                        "mp": raw_t[..., I["mp"]].float().detach().cpu(),
                        "ammo": raw_t[..., I["ammo"]].float().detach().cpu(),
                        "melee": (raw_t[..., I["m"]] > 0.5).float().detach().cpu(),
                        "rout": ((raw_t[..., I["r"]] > 0.5) | (raw_t[..., I["s"]] > 0.5) | ~alive_n).float().detach().cpu(),
                        "terr_los": terr_los_u.detach().cpu(),
                        "terr_los_has": terr_los_has.detach().cpu(),
                        "trunk_gt": e_t[..., 16].detach().cpu(),
                        "trunk_mask": trunk_mask_ij.detach().cpu(),
                        "has_trees": has_trees_b.detach().cpu(),
                        "done": done_hist.clone().cpu(),
                        "phi": phi_now.detach().cpu(),
                    })
                if bool(done_hist.all()):
                    break

                # Step physics 1s with genuine per-unit nearest-VISIBLE-enemy engagement + advance orders
                raw_u = raw_t[..., :TR.BASE]
                ux_n = raw_t[..., I["x"]].float()
                uz_n = raw_t[..., I["z"]].float()
                d_en = torch.sqrt((ux_n[:, :, None] - ux_n[:, None, :]) ** 2 + (uz_n[:, :, None] - uz_n[:, None, :]) ** 2 + 1e-6)
                vis_n = raw_t[..., I["vis"]] > 0.5
                en_tgt_ok = en_mask[:, None, :] & alive_n[:, None, :] & vis_n[:, None, :] & ~(raw_t[..., I["r"]][:, None, :] > 0)
                d_masked = torch.where(en_tgt_ok, d_en, torch.full_like(d_en, 1e9))
                nearest_j = d_masked.argmin(dim=-1)
                has_tgt = en_tgt_ok.any(dim=-1)
                tx_n = ux_n.gather(1, nearest_j)
                tz_n = uz_n.gather(1, nearest_j)
                d_min = d_masked.amin(dim=-1)

                # Shooters move into 0.85 * range_m if beyond range, then attack nearest visible enemy; melee engages!
                rng_u = (card[..., SG.RANGE_COL].float() * 500.0).clamp(min=0.0)
                sh_far = has_miss & has_tgt & (d_min > (0.85 * rng_u).clamp(min=60.0))
                goal_x = torch.where(has_tgt & (~has_miss | sh_far), tx_n, ux_n)
                goal_z = torch.where(has_tgt & (~has_miss | sh_far), tz_n, uz_n)
                skill_u = torch.where(
                    own_mask & has_tgt & (~sh_far),
                    torch.full((B, N), SC.ATTACK, dtype=torch.long, device=device),
                    torch.where(own_mask, torch.full((B, N), SC.HOLD, dtype=torch.long, device=device), torch.zeros((B, N), dtype=torch.long, device=device)),
                )
                tgt_u = torch.where(own_mask & has_tgt & (~sh_far), nearest_j, torch.full((B, N), -1, dtype=torch.long, device=device))
                invis_cnt = int(((tgt_u >= 0) & ~vis_n.gather(1, tgt_u.clamp(min=0))).sum().item())
                stats_acc["invis_picks"] += invis_cnt
                assert invis_cnt == 0, f"Invisible enemy selected in SPR target! count={invis_cnt}"

                ar = {
                    "x": goal_x, "z": goal_z, "b": st.u["b"],
                    "front": torch.full((B, N), 40.0, device=device),
                    "depth": torch.full((B, N), 40.0, device=device),
                }
                last_o_obj = O.Orders(last_o_kind, last_o_x, last_o_z, last_o_tgt, last_o_run, None, None, None, None)
                ord_u = {
                    "skill": skill_u,
                    "area": ar,
                    "target": tgt_u,
                    "pace": torch.where(sh_far | ~has_miss, torch.full((B, N), 2, dtype=torch.long, device=device), torch.zeros((B, N), dtype=torch.long, device=device)),
                    "last": last_o_obj,
                    "arrived": (~sh_far) & (has_miss | (d_min < 25.0)),
                    "approach": torch.zeros((B, N), dtype=torch.long, device=device),
                    "chase": torch.zeros((B, N), dtype=torch.bool, device=device),
                    "age": torch.full((B, N), 1.0, device=device),
                    "walk_s": torch.zeros((B, N), device=device),
                    "face0": torch.full((B, N), float("nan"), device=device),
                    "move_s": torch.zeros((B, N), device=device),
                }
                live_u = own_mask & alive_n & ~(raw_u[..., I["r"]] > 0)
                own_o = unit_s1.intend(raw_u, ord_u, live_u)
                en_o = en_fn(st)
                step_o = O.merge(own_o, en_o, en_mask)
                last_own_o = own_o
                last_o_kind = torch.where(own_mask, own_o.kind, last_o_kind)
                last_o_x = torch.where(own_mask, own_o.x, last_o_x)
                last_o_z = torch.where(own_mask, own_o.z, last_o_z)
                last_o_tgt = torch.where(own_mask, own_o.target, last_o_tgt)
                last_o_run = torch.where(own_mask, own_o.run, last_o_run)

                for j in range(steps_per_sec):
                    sim_step(st, step_o, P)
                    if j + 1 < steps_per_sec:
                        step_o = O.Orders(
                            torch.where(own_mask, torch.full_like(step_o.kind, O.KEEP), step_o.kind),
                            step_o.x, step_o.z, step_o.target, step_o.run,
                            step_o.ability, step_o.cast_target, step_o.face, step_o.width,
                        )

            if len(trace) < 2:
                continue
            # Aux V_rem strictly ONLY on actually finished battles (fin_end == True; never fake TIMEOUT!)
            st_end_done = trace[-1]["done"]
            fin_end = st.done.cpu() | st_end_done
            win_end = st.winner == 1
            loss_end = st.winner == 2
            oc_end = torch.where(
                win_end, torch.full((B,), int(CR.OutcomeKind.ROUT_WIN), dtype=torch.long, device=device),
                torch.where(loss_end, torch.full((B,), int(CR.OutcomeKind.ROUT_LOSS), dtype=torch.long, device=device),
                            torch.full((B,), int(CR.OutcomeKind.MUTUAL_DESTRUCTION), dtype=torch.long, device=device)),
            )
            u_term_b = CR.state_terminal_utility(
                st, oc_end, r0=r0_cfg, is_attacker=(st.attacker == 1), allow_non_terminal=True, own_side=1,
            )["U"].float().detach().cpu()
            stats_acc["n_battles"] += B
            stats_acc["fin_end"] += int(fin_end.sum().item())

            T_len = len(trace)
            for ti in range(T_len):
                tr0 = trace[ti]
                unit_gt = torch.zeros((B, N, 2, len(RB2.SPR_V2_TARGETS)), dtype=torch.float32)
                unit_valid = torch.zeros((B, N, 2), dtype=torch.bool)
                terr_los_valid = torch.zeros((B, N, 2), dtype=torch.bool)
                for hi, h_s in enumerate(RB2.SPR_V2_HORIZONS):
                    ti_f = ti + (int(h_s) // stride)
                    if ti_f >= T_len or trace[ti_f]["sec"] != tr0["sec"] + int(h_s):
                        continue
                    trf = trace[ti_f]
                    ok_b = (~tr0["done"]) & (~trf["done"])
                    if not bool(ok_b.any()):
                        continue
                    dhp = trf["hp"] - tr0["hp"]
                    dam = (tr0["ammo"] - trf["ammo"]).clamp(min=0.0)
                    unit_gt[:, :, hi, 0] = dhp
                    unit_gt[:, :, hi, 1] = trf["mp"] - tr0["mp"]
                    unit_gt[:, :, hi, 2] = trf["melee"]
                    unit_gt[:, :, hi, 3] = dam
                    unit_gt[:, :, hi, 4] = trf["rout"]
                    # Future +5s/+15s terrain_los masked strictly to shooters with >=1 valid target in range
                    unit_gt[:, :, hi, 5] = torch.where(trf["terr_los_has"], trf["terr_los"], torch.zeros_like(trf["terr_los"]))
                    u_v = tr0["mask"] & ok_b[:, None]
                    unit_valid[:, :, hi] = u_v
                    terr_los_valid[:, :, hi] = u_v & trf["terr_los_has"]
                    if hi == 0:
                        stats_acc["unit_steps"] += int(u_v.sum().item())
                        stats_acc["nz_dhp"] += int((u_v & (dhp.abs() > 1e-4)).sum().item())
                        stats_acc["nz_ammo"] += int((u_v & (dam > 1e-4)).sum().item())
                        stats_acc["contact"] += int((u_v & (trf["melee"] > 0.5)).sum().item())
                        stats_acc["rout"] += int((u_v & (trf["rout"] > 0.5)).sum().item())

                if not bool(unit_valid.any()):
                    continue

                # Future +5s trunk_keep target & mask (zero edge[...,16] current leakage!)
                h5_val = int(RB2.SPR_V2_HORIZONS[0])
                ti_5 = ti + (h5_val // stride)
                if ti_5 < T_len and trace[ti_5]["sec"] == tr0["sec"] + h5_val:
                    tr5 = trace[ti_5]
                    trunk_gt = tr5["trunk_gt"]
                    trunk_mask = tr0["mask"][:, :, None] & tr5["trunk_mask"] & (~tr0["done"])[:, None, None] & (~tr5["done"])[:, None, None]
                    has_trees_s = tr5["has_trees"]
                else:
                    trunk_gt = torch.zeros_like(tr0["trunk_gt"])
                    trunk_mask = torch.zeros_like(tr0["trunk_mask"])
                    has_trees_s = torch.zeros_like(tr0["has_trees"])

                # V_rem ONLY on actually finished battles (fin_end == True!)
                vrem_gt = RV.remaining_target(u_term_b, tr0["phi"], tr0["done"])
                vrem_valid = (~tr0["done"]) & fin_end
                samples.append({
                    "node": tr0["node"],
                    "edge": tr0["edge"],
                    "mask": tr0["mask"],
                    "unit_gt": unit_gt,
                    "unit_valid": unit_valid,
                    "terr_los_valid": terr_los_valid,
                    "trunk_gt": trunk_gt,
                    "trunk_mask": trunk_mask,
                    "has_trees": has_trees_s,
                    "v_rem_gt": vrem_gt,
                    "v_rem_valid": vrem_valid.float(),
                })
        print(f"[SPR-v2 collect] map={map_name} battles={len(m_entries)} elapsed={time.perf_counter() - t_map0:.1f}s", flush=True)

    n_us = max(stats_acc["unit_steps"], 1)
    n_os = max(stats_acc["own_steps"], 1)
    n_bt = max(stats_acc["n_battles"], 1)
    traj_stats = {
        "n_battles": stats_acc["n_battles"],
        "frac_fin_end": round(stats_acc["fin_end"] / n_bt, 4),
        "invis_picks": stats_acc["invis_picks"],
        "unit_steps": stats_acc["unit_steps"],
        "frac_nonzero_dhp": round(stats_acc["nz_dhp"] / n_us, 4),
        "frac_contact": round(stats_acc["contact"] / n_us, 4),
        "frac_nonzero_ammo": round(stats_acc["nz_ammo"] / n_us, 4),
        "frac_rout": round(stats_acc["rout"] / n_us, 4),
        "frac_order_valid": round(stats_acc["order_valid"] / n_os, 4),
    }
    return samples, traj_stats


def _collate_spr(batch_samples: Sequence[Dict[str, torch.Tensor]], device: str | torch.device) -> Dict[str, torch.Tensor]:
    max_n = max(int(s["node"].shape[1]) for s in batch_samples)
    out: Dict[str, List[torch.Tensor]] = {k: [] for k in batch_samples[0]}
    for s in batch_samples:
        N_s = int(s["node"].shape[1])
        pad_n = max_n - N_s
        for k, v in s.items():
            if pad_n > 0 and v.ndim >= 3 and v.shape[1] == N_s:
                if k in ("edge", "trunk_gt", "trunk_mask"):
                    v = torch.nn.functional.pad(v, (0,) * (2 * (v.ndim - 3)) + (0, pad_n, 0, pad_n))
                else:
                    v = torch.nn.functional.pad(v, (0,) * (2 * (v.ndim - 2)) + (0, pad_n))
            elif pad_n > 0 and v.ndim == 2 and v.shape[1] == N_s:
                v = torch.nn.functional.pad(v, (0, pad_n))
            out[k].append(v)
    return {k: torch.cat(vs, dim=0).to(device) for k, vs in out.items()}


def train_spr_v2(
    *,
    out_dir: str | Path = "tmp/s2p3_runs/backbone_v2_spr",
    device: str = "cuda",
    epochs: int = 12,
    batch_size: int = 16,
    n_train_scenarios: int = 80,
    n_val_scenarios: int = 20,
    max_sec: int = 160,
    sample_stride_s: int = 5,
    lr: float = 3e-4,
    use_amp: bool = True,
    no_compile: bool = False,
    init_from_v1: Optional[str] = None,
    seed: int = 20261216,
) -> Dict[str, Any]:
    """Full Step-3A training pipeline for `RelEntityBackboneV2 + SPRPhysicsHeadV2`."""
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    amp_ok = bool(use_amp and dev.type == "cuda")

    P = SP_PARAMS.load()
    tr_entries, va_entries, pool_info = build_spr_family_pools(
        n_train=n_train_scenarios, n_val=n_val_scenarios, seed=seed, load_terrain=True,
    )
    compile_sim = dev.type == "cuda" and not no_compile
    compile_b = min(32, max(4, len(tr_entries), len(va_entries)))
    tr_samples, tr_traj_stats = _rollout_spr_trajectories(
        tr_entries, P, dev, batch_size=compile_b,
        max_sec=max_sec, sample_stride_s=sample_stride_s, seed=seed + 1, compile_sim=compile_sim, compile_b=compile_b,
    )
    va_samples, va_traj_stats = _rollout_spr_trajectories(
        va_entries, P, dev, batch_size=compile_b,
        max_sec=max_sec, sample_stride_s=sample_stride_s, seed=seed + 2, compile_sim=compile_sim, compile_b=compile_b,
    )
    assert len(tr_samples) > 0 and len(va_samples) > 0, f"Empty SPR splits: tr={len(tr_samples)}, va={len(va_samples)}"
    print(f"[SPR-v2 traj train] {tr_traj_stats}", flush=True)
    print(f"[SPR-v2 traj val]   {va_traj_stats}", flush=True)

    bb = RB2.RelEntityBackboneV2().to(dev)
    spr = RB2.SPRPhysicsHeadV2(d_model=bb.d_model, d_hidden=128, with_aux_vrem=True).to(dev)
    v1_info = None
    if init_from_v1:
        ck1 = torch.load(init_from_v1, map_location=dev, weights_only=False)
        sd1 = ck1.get("rel_backbone") or ck1.get("net") or ck1
        v1_info = bb.init_transformer_from_v1(sd1)

    params = list(bb.parameters()) + list(spr.parameters())
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_path / "best.pt"
    best_val = float("inf")
    history: List[Dict[str, Any]] = []

    def _run_epoch(slist: List[Dict[str, torch.Tensor]], train_mode: bool) -> Dict[str, float]:
        idxs = list(range(len(slist)))
        if train_mode:
            random.shuffle(idxs)
            bb.train(); spr.train()
        else:
            bb.eval(); spr.eval()
        acc = {"loss": 0.0, "cont": 0.0, "bin": 0.0, "trunk": 0.0, "vrem": 0.0}
        steps = 0
        step_b = max(1, batch_size // 4)
        for p_i in range(0, len(idxs), step_b):
            chunk = [slist[k] for k in idxs[p_i:p_i + step_b]]
            batch = _collate_spr(chunk, dev)
            if train_mode:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok):
                h = bb.forward_tensors(batch["node"], batch["edge"], batch["mask"])
                pred = spr(h, mask=batch["mask"])
                loss, st_l = RB2.compute_spr_v2_loss(pred, batch, batch["mask"], spr)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite SPR loss encountered: {st_l}")
            if train_mode:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            for k in acc:
                acc[k] += float(st_l[k])
            steps += 1
        return {k: round(v / max(steps, 1), 6) for k, v in acc.items()}

    for ep in range(1, int(epochs) + 1):
        tr_m = _run_epoch(tr_samples, train_mode=True)
        with torch.no_grad():
            va_m = _run_epoch(va_samples, train_mode=False)
        sched.step()
        row = {"epoch": ep, "train": tr_m, "val": va_m, "lr": float(opt.param_groups[0]["lr"])}
        history.append(row)
        if math.isfinite(va_m["loss"]) and va_m["loss"] <= best_val:
            best_val = va_m["loss"]
            ckpt_obj = {
                "kind": "rel_backbone_v2_spr",
                "d_node": int(bb.d_node),
                "d_edge": int(bb.d_edge),
                "d_model": int(bb.d_model),
                "include_threat": bool(bb.include_threat),
                "rel_backbone": {k: v.detach().cpu() for k, v in bb.state_dict().items()},
                "spr_head": {k: v.detach().cpu() for k, v in spr.state_dict().items()},
                "val_loss": float(best_val),
                "epoch": ep,
                "train_maps": list(SPR_TRAIN_MAPS),
                "pool_info": pool_info,
            }
            sha = _atomic_save_with_sha256(ckpt_obj, best_ckpt)
            row["best_sha256"] = sha
        print(
            f"[SPR-v2 ep {ep}/{epochs}] tr={tr_m['loss']:.4f} val={va_m['loss']:.4f} "
            f"(cont={va_m['cont']:.4f} bin={va_m['bin']:.4f} trk={va_m['trunk']:.4f} vrem={va_m['vrem']:.4f})",
            flush=True,
        )

    summary = {
        "best_ckpt": str(best_ckpt),
        "best_val_loss": float(best_val),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "device": str(dev),
        "amp_bf16": amp_ok,
        "pool_info": pool_info,
        "traj_stats_train": tr_traj_stats,
        "traj_stats_val": va_traj_stats,
        "v1_transfer": v1_info,
        "n_train_batches": len(tr_samples),
        "n_val_batches": len(va_samples),
        "history": history,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Stage 2 Step-3A Trainer: RelEntityBackboneV2 + SPRPhysicsHeadV2")
    p.add_argument("--out-dir", default="tmp/s2p3_runs/backbone_v2_spr")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-train", type=int, default=80)
    p.add_argument("--n-val", type=int, default=20)
    p.add_argument("--max-sec", type=int, default=160)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--init-from-v1", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args(argv)
    n_tr = 4 if args.smoke else args.n_train
    n_va = 2 if args.smoke else args.n_val
    ep = 1 if args.smoke else args.epochs
    msec = 60 if args.smoke else args.max_sec
    train_spr_v2(
        out_dir=args.out_dir,
        device=args.device,
        epochs=ep,
        batch_size=args.batch_size,
        n_train_scenarios=n_tr,
        n_val_scenarios=n_va,
        max_sec=msec,
        sample_stride_s=args.stride,
        lr=args.lr,
        use_amp=not args.no_amp,
        no_compile=args.no_compile,
        init_from_v1=args.init_from_v1,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
