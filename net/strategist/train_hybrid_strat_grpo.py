"""Full-Battle CRN-GRPO / MPO Trainer for Strategist (`s2_positional_v2` -> `s2_positional_v3`) under Frozen Operative & Tactic.

Designed specifically for Strategist's 1-step contextual bandit structure (distinct from Tactic's 5s PPO and Operative's 15s PPO):
  - At each update, builds `S = B // K` diverse 16v16 / 20v20 battles (`16` starts x `K=4` distinct legal BattlePlans = `B=64`!).
  - TRUE Common Random Numbers (CRN): all `K` copies share the EXACT SAME `(map, army, attacker, enemy_script, BATTLE_ID)`!
  - Exact L<->R reflection augmentation via `S1B.reflect_s1_sample` preserves `s2_positional_v2`'s reflection symmetry.
  - Exact full-support KL-regularized MPO target `q_full`: redistributes probability mass ONLY among the uniquely evaluated
    plans proportionally to `p_ref(a) * exp(adv / temp)` while keeping unvisited plans at their `p_ref` mass (handles `<K`
    legal plans cleanly without duplicate overweighting).
  - Paired CRN evaluation packs 32 candidate + 32 reference battles into ONE compiled `B=64` batch with IDENTICAL `BATTLE_ID`
    per pair `(i, i+32)` and compares unrounded paired `Delta R`.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bridge.companion import deploy as DEP
from bridge.companion import strategist_input as SI
from net.common import battle_plan as BP
from net.operative import ckpt as OC
from net.operative import nav as NAV
from net.operative import train_hybrid_ppo as OP_T
from net.strategist import crest as CR
from net.strategist import s1_branch as S1B
from net.tactic import ckpt as TK
from net.tactic import raw as TR
from net.tactic import side as TS
from net.tactic import train_hybrid_tactic_ppo as TAC_T
from sim import battle as sim_battle
from sim import scenario


def _zones_for_map(mname: str) -> Tuple[Dict[str, float], Dict[str, float]]:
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
    return oz, ez


def _sample_battle_start(
    mname: str, per_side: int, attacker: int, rng: random.Random, P, *, swap_zones: bool = False,
) -> Dict[str, Any]:
    oz, ez = _zones_for_map(mname)
    if swap_zones:
        oz, ez = ez, oz
    own_sign = 1.0 if swap_zones else -1.0
    facs = ("wh_main_emp_empire", "wh2_main_skv_skaven")
    own_fac = rng.choice(facs)
    en_fac = facs[1 - facs.index(own_fac)] if rng.random() < 0.7 else rng.choice(facs)
    u1, c1 = OP_T._sample_side_units(own_fac, per_side, rng, P, side_sign=own_sign)
    best_u2, best_diff = None, 1e9
    for _ in range(5):
        u2, c2 = OP_T._sample_side_units(en_fac, per_side, rng, P, side_sign=-own_sign)
        if abs(c1 - c2) < best_diff:
            best_diff = abs(c1 - c2)
            best_u2 = u2
            if best_diff <= 0.08 * max(c1, 1):
                break
    nav_m = NAV.load_nav_map(mname)
    OP_T._snap_units_passable(best_u2, nav_m, zone=ez)
    OP_T._snap_units_passable(u1, nav_m, zone=oz)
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
        "batch": f"grpo_{mname}_{rng.randint(1, 999999)}",
        "map": mname,
        "attacker": int(attacker),
        "factions": {"1": own_fac, "2": en_fac},
        "zones": {"own": oz, "enemy": ez},
        "units": units_doc,
    }
    return {"doc": doc, "u1": u1, "u2": best_u2, "own_fac": own_fac, "en_fac": en_fac, "attacker": int(attacker)}


def _extract_start_context(strat: DEP.StrategistS1Branch, doc: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Strategist's exact `(feat, legal, fd, G, mz, anc, laid, eff_task, plan_names)` once per battle start."""
    laid = SI.laid_out(doc, strat.P, strat.device)
    raw = strat.seer.tactic.raw(laid)
    card = strat.seer.tactic.card
    own_all_units = [u for u in laid["units"] if int(u["side"]) == 1]
    enemy_all_units = [u for u in laid["units"] if int(u["side"]) == 2]
    by_name = torch.tensor([[u["n"].endswith("_lord") for u in laid["units"]]], device=strat.device)
    is_lord = (card[..., TS.LORD_CARD] > 0.5) | by_name
    own_lords = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 1 and bool(is_lord[0, i])]
    own_rest = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 1 and not bool(is_lord[0, i])]
    en_lords = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 2 and bool(is_lord[0, i])]
    en_rest = [u for i, u in enumerate(laid["units"]) if int(u["side"]) == 2 and not bool(is_lord[0, i])]
    own_keys = [str(u.get("key") or "") for u in (own_lords + own_rest)]
    en_keys = [str(u.get("key") or "") for u in (en_lords + en_rest)]

    mz = {k: float(doc["zones"]["own"][k]) for k in SI.KEYS}
    G = strat._ground(doc)
    n_find = min(max(len(own_rest), 1), 10)
    fd = CR.find(G, mz, n_find)
    anc = S1B._plan_anchor_info(fd, G, mz)
    plan_names = tuple(strat.ckpt_meta.get("plan_names") or BP.S2_PLANS)
    eff_task = BP.resolve_auto_task(doc.get("attacker", 2), own_all_units, enemy_all_units, strat.P.units)
    legal = S1B.legal_plans_for_names(
        plan_names, fd, G, mz, own_keys=own_keys, en_keys=en_keys, passports=strat.P.units, anchor_info=anc, task=eff_task,
    )
    feat_full = S1B.extract_s1_features(own_keys, en_keys, fd, G, mz, strat.P.units, task=eff_task, anchor_info=anc)
    feat = feat_full[:int(strat.net.in_dim)]
    return {
        "feat": feat, "legal": legal, "plan_names": plan_names, "eff_task": eff_task,
        "fd": fd, "G": G, "mz": mz, "anc": anc, "laid": laid,
        "own_all_units": own_all_units, "enemy_all_units": enemy_all_units,
    }


def _deploy_for_action(strat: DEP.StrategistS1Branch, start: Dict[str, Any], ctx: Dict[str, Any], act_idx: int, nav_map) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Lay out Side-1 units for action `act_idx` matching `StrategistS1Branch.decide` 1:1 (including `crest_xy`)."""
    plan_name = ctx["plan_names"][act_idx]
    eff_task = ctx["eff_task"]
    cands = ctx["fd"].get("cands") or []
    pre_plan = BP.plan_from_s1_action(plan_name, ctx["own_all_units"], ctx["enemy_all_units"], strat.P.units, task=eff_task)
    if 0 <= pre_plan.ridge_idx < len(cands) and bool(cands[pre_plan.ridge_idx].get("valid", False)):
        tok = cands[pre_plan.ridge_idx]
    else:
        tok = ctx["fd"]["centre"]

    places = strat._layout_points(
        tok, ctx["mz"], ctx["laid"],
        deploy_front_edge=pre_plan.deploy_front_edge,
        nav_map=nav_map,
        reverse_slope_back_m=pre_plan.reverse_slope_back_m,
        oblique_side=pre_plan.oblique_side,
        anchor_info=ctx["anc"],
        use_corridors=True,
        G=ctx["G"],
        archetype=pre_plan.archetype,
    )
    strat._finalize_places(ctx["laid"], places, ctx["mz"], nav_map)
    escort_names = list(getattr(strat, "_last_escort", []) or [])
    bp = BP.plan_from_s1_action(plan_name, ctx["own_all_units"], ctx["enemy_all_units"], strat.P.units, task=eff_task, escort_names=escort_names)
    if getattr(strat, "_last_oblique_meta", None):
        bp.oblique_ratio = float(strat._last_oblique_meta.get("oblique_ratio", 0.0))
    best_crest = None
    if 0 <= pre_plan.ridge_idx < len(cands) and bool(cands[pre_plan.ridge_idx].get("valid", False)):
        best_crest = [round(float(cands[pre_plan.ridge_idx]["x"]), 2), round(float(cands[pre_plan.ridge_idx]["z"]), 2)]
    else:
        for c_tok in cands:
            if bool(c_tok.get("valid", False)):
                best_crest = [round(float(c_tok["x"]), 2), round(float(c_tok["z"]), 2)]
                break
    bp.crest_xy = best_crest

    u1_dep = []
    for j, u in enumerate(start["u1"]):
        nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
        uc = dict(u)
        if nm in places:
            px, pz, pb, pw = places[nm]
            uc["x"] = round(float(px), 2)
            uc["z"] = round(float(pz), 2)
            uc["b"] = round(float(pb), 2)
            uc["width"] = round(float(pw), 2)
        u1_dep.append(uc)

    army = {
        "attacker": int(start["attacker"]),
        "sides": {
            1: {"faction": start["own_fac"], "units": u1_dep, "ai": False, "skirmish": False},
            2: {"faction": start["en_fac"], "units": copy.deepcopy(start["u2"]), "ai": True, "skirmish": True},
        },
    }
    return army, bp.to_dict()


def _pick_k_distinct_legal(
    logits_1d: torch.Tensor,
    legal_1d: Sequence[bool],
    plan_names: Sequence[str],
    K: int,
    rng: random.Random,
) -> Tuple[List[int], List[bool], int]:
    """Return `(picks [K], unique_mask [K], greedy_idx)`:
    - #0 is always current greedy `argmax` among legal plans;
    - #1..K-1 uniformly sample distinct alternatives without replacement (skipping layout-identical ASSAULT/CLOSE_TO_MIDRANGE duplicates)
      so rare legal plans get clean uniform coverage;
    - Any padded slots when fewer than K distinct legal plans exist have `unique_mask=False`."""
    leg_idx = [i for i, ok in enumerate(legal_1d) if ok]
    if not leg_idx:
        return [0] * K, [True] + [False] * (K - 1), 0
    best = max(leg_idx, key=lambda i: float(logits_1d[i].item()))

    def _equiv_key(idx: int) -> str:
        nm = str(plan_names[idx])
        # Under Hybrid Operative, ASSAULT and CLOSE_TO_MIDRANGE share the same deployment layout
        return "FRONT_ADVANCE" if nm in ("ASSAULT", "CLOSE_TO_MIDRANGE") else nm

    chosen = [best]
    seen_keys = {_equiv_key(best)}
    rem = [i for i in leg_idx if _equiv_key(i) not in seen_keys]
    rng.shuffle(rem)
    for i in rem:
        if len(chosen) >= K:
            break
        ek = _equiv_key(i)
        if ek not in seen_keys:
            chosen.append(i)
            seen_keys.add(ek)
    uniq_mask = [True] * len(chosen)
    while len(chosen) < K:
        chosen.append(best)
        uniq_mask.append(False)
    return chosen[:K], uniq_mask[:K], best


def build_crn_batch(
    strat: DEP.StrategistS1Branch,
    n_starts: int,
    K: int,
    per_side: int,
    mname: str,
    P,
    device: str,
    seed: int,
    opp_pool: Sequence[str],
    *,
    pad_per_side: int = 20,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Build `B = n_starts * K` battles where each K-tuple shares IDENTICAL start & `BATTLE_ID` (true CRN!)."""
    rng = random.Random(seed)
    nav_m = NAV.load_nav_map(mname)
    armies, plans_list, destroy_list, en_scripts, battle_ids = [], [], [], [], []
    group_meta: List[Dict[str, Any]] = []
    n_opp = max(len(opp_pool), 1)

    strat.net.eval()
    for si in range(n_starts):
        # Balanced orthogonal pairing of `attacker x opp_pool x West/East zone`!
        opp = opp_pool[si % n_opp]
        attacker = 1 if ((si // n_opp) % 2 == 0) else 2
        swap_z = ((si // (2 * n_opp)) % 2 == 1)
        start = _sample_battle_start(mname, per_side, attacker, rng, P, swap_zones=swap_z)
        ctx = _extract_start_context(strat, start["doc"])
        xt = torch.tensor(ctx["feat"][None], dtype=torch.float32, device=strat.device)
        lt = torch.tensor([ctx["legal"]], dtype=torch.bool, device=strat.device)
        with torch.no_grad():
            logits = strat.net(xt, lt)[0].cpu()
        picks, uniq_mask, greedy_idx = _pick_k_distinct_legal(logits, ctx["legal"], ctx["plan_names"], K, rng)
        group_meta.append({
            "feat": ctx["feat"].astype(np.float32),
            "legal": list(ctx["legal"]),
            "picks": picks,
            "uniq_mask": uniq_mask,
            "greedy_idx": greedy_idx,
            "opp": opp,
            "task": ctx["eff_task"],
            "plan_names": [ctx["plan_names"][p] for p in picks],
        })
        # TRUE CRN: identical BATTLE_ID for all K copies of start `si`!
        bid_s = 800_000 + seed * 100 + si
        for p_idx in picks:
            army, bp_dict = _deploy_for_action(strat, start, ctx, p_idx, nav_m)
            armies.append(army)
            plans_list.append(bp_dict)
            destroy_list.append(bp_dict.get("task") == "destroy")
            en_scripts.append(opp)
            battle_ids.append(bid_s)

    B = len(armies)
    st = scenario.build(armies, P, device=device, per_side=pad_per_side)
    if mname and mname != "flat":
        OP_T.terrain.set_map(st, OP_T.DU.map_id(mname))
    st.u[OP_T.S.BATTLE_ID] = torch.tensor(battle_ids, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()
    card = OP_T.UT.cards(st, device).float()
    spec = {
        "st": st,
        "card": card,
        "destroy": torch.tensor(destroy_list, dtype=torch.bool, device=device),
        "enemy_scripts": en_scripts,
        "map_name": mname,
        "nav_list": [nav_m] * B,
        "armies": armies,
        "plans": plans_list,
    }
    return spec, group_meta


def update_strategist_mpo(
    strat_net: S1B.StratBranchNet,
    ref_net: S1B.StratBranchNet,
    opt: torch.optim.Optimizer,
    group_meta: List[Dict[str, Any]],
    rewards_flat: np.ndarray,
    K: int,
    *,
    temp: float = 0.25,
    beta_kl: float = 0.015,
    steps: int = 4,
    max_kl: float = 0.25,
    max_step_kl: float = 0.08,
) -> Dict[str, Any]:
    """Online Full-Support CRN-MPO update with exact L<->R reflection augmentation (`reflect_s1_sample`),
    online `p_cur` prior inside `q_full` (so winning S3 plans can compound past `argmax`!), and trust-region KL guard."""
    S_n = len(group_meta)
    rew = rewards_flat.reshape(S_n, K).astype(np.float64)
    n_act = int(strat_net.n_actions)

    x_list, leg_list, q_list = [], [], []
    gains = []
    ref_net.eval()
    strat_net.eval()

    for si, gm in enumerate(group_meta):
        umask = gm["uniq_mask"]
        uniq_pos = [j for j, ok in enumerate(umask) if ok]
        if len(uniq_pos) < 2:
            continue
        r_u = np.array([rew[si, j] for j in uniq_pos], dtype=np.float64)
        if float(r_u.std()) <= 1e-4:
            continue
        picks_u = [gm["picks"][j] for j in uniq_pos]
        gains.append(float(r_u.max() - r_u[0]))  # #0 is always current greedy!

        xf_i = torch.tensor(gm["feat"][None], dtype=torch.float32)
        lf_i = torch.tensor([gm["legal"]], dtype=torch.bool)
        with torch.no_grad():
            # Online current policy prior so cumulative CRN improvements compound cleanly across updates!
            p_cur_i = F.softmax(strat_net(xf_i, lf_i), dim=-1)[0].numpy().astype(np.float64)

        # Full-support online MPO target: redistribute ONLY the evaluated subset's current mass using CRN advantages!
        adv_u = r_u - r_u.mean()
        prior_u = np.array([max(p_cur_i[a], 1e-6) for a in picks_u], dtype=np.float64)
        sub_mass = float(sum(p_cur_i[a] for a in picks_u))
        log_w = np.log(prior_u) + np.clip(adv_u / max(temp, 0.05), -4.0, 4.0)
        log_w = log_w - log_w.max()
        w_u = np.exp(log_w)
        w_u = w_u / max(w_u.sum(), 1e-12)

        q_full = p_cur_i.copy()
        for a, w in zip(picks_u, w_u):
            q_full[a] = sub_mass * float(w)
        leg_np = np.asarray(gm["legal"], dtype=bool)
        q_full = np.where(leg_np, q_full, 0.0)
        q_full = q_full / max(q_full.sum(), 1e-12)

        x_list.append(gm["feat"])
        leg_list.append(leg_np)
        q_list.append(q_full.astype(np.float32))

        # Exact L<->R reflection augmentation (`reflect_s1_sample`) when evaluated plans are L<->R symmetric
        # (skip reflection only if `SPLIT_WINGS` was evaluated on an odd-unit split where left!=right wing size!)
        sw_eval = any(str(gm["plan_names"][j]) == "SPLIT_WINGS" for j in uniq_pos)
        if len(gm["feat"]) == S1B.S1_FEAT_DIM and n_act in (len(BP.S2_PLANS), len(BP.S3_PLANS)) and not sw_eval:
            reflected = S1B.reflect_s1_sample(gm["feat"], leg_np, q=q_full)
            if bool(reflected["legal"].any()) and float(reflected["q"].sum()) > 1e-6:
                x_list.append(reflected["x"].astype(np.float32))
                leg_list.append(reflected["legal"].astype(bool))
                q_list.append(reflected["q"].astype(np.float32))

    if not x_list:
        return {"loss": 0.0, "kl_ref": 0.0, "active_starts": 0, "best_gain": 0.0}

    xf = torch.tensor(np.stack(x_list), dtype=torch.float32)
    lf = torch.tensor(np.stack(leg_list), dtype=torch.bool)
    qf = torch.tensor(np.stack(q_list), dtype=torch.float32)
    with torch.no_grad():
        lsm_ref = F.log_softmax(ref_net(xf, lf), dim=-1)
        lsm_old = F.log_softmax(strat_net(xf, lf), dim=-1)

    strat_net.train()
    last_loss, last_kl, last_step_kl = 0.0, 0.0, 0.0
    for _ in range(steps):
        prev_sd = {k: v.detach().clone() for k, v in strat_net.state_dict().items()}
        lg = strat_net(xf, lf)
        lsm = F.log_softmax(lg, dim=-1)
        p = lsm.exp()
        mpo_loss = -torch.where(lf, qf * lsm, torch.zeros_like(lsm)).sum(dim=-1).mean()
        kl_ref = torch.where(lf, p * (lsm - lsm_ref), torch.zeros_like(lsm)).sum(dim=-1).clamp(min=0.0).mean()
        loss = mpo_loss + beta_kl * kl_ref
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(strat_net.parameters(), 0.5)
        opt.step()
        with torch.no_grad():
            lsm_post = F.log_softmax(strat_net(xf, lf), dim=-1)
            p_post = lsm_post.exp()
            kl_post = float(torch.where(lf, p_post * (lsm_post - lsm_ref), torch.zeros_like(lsm_post)).sum(dim=-1).clamp(min=0.0).mean().item())
            step_kl_post = float(torch.where(lf, p_post * (lsm_post - lsm_old), torch.zeros_like(lsm_post)).sum(dim=-1).clamp(min=0.0).mean().item())
        if step_kl_post > max_step_kl or kl_post > max_kl:
            strat_net.load_state_dict(prev_sd)
            break
        last_loss = float(loss.item())
        last_kl = kl_post
        last_step_kl = step_kl_post

    return {
        "loss": round(last_loss, 4),
        "kl_ref": round(last_kl, 4),
        "kl_step": round(last_step_kl, 4),
        "active_starts": int(len(gains)),
        "best_gain": round(float(np.mean(gains)) if gains else 0.0, 4),
    }


@torch.no_grad()
def evaluate_strategist_pair(
    strat_cand: DEP.StrategistS1Branch,
    strat_ref: DEP.StrategistS1Branch,
    op_net,
    tac_net,
    P,
    device: str,
    *,
    n_pairs_per_map: int = 32,
    horizon_s: int = 600,
    seed: int = 99001,
    sim_step=None,
    win_bonus: float = 1.5,
    ov0_coef: float = 0.01,
    stall_s: int = 105,
    stall_pen: float = 0.85,
    op_rel_backbone: Optional[Any] = None,
    op_rel_mix: float = 0.0,
    op_widen_shooter_lord_targets: bool = True,
) -> Dict[str, Any]:
    """TRUE CRN paired evaluation: packs `32 cand + 32 ref` into ONE compiled `B=64` batch per map with IDENTICAL `BATTLE_ID`
    per pair `(i, i+32)` and compares unrounded paired `Delta R` using the exact training reward formula!
    Handles different action-pool sizes (e.g. 12-plan S3 `cand` vs 8-plan S2 `ref`) cleanly."""
    opp_pool = ("ai_train", "nearest", "human_train", "human_train")
    n_opp = len(opp_pool)
    step_fn = sim_step if sim_step is not None else sim_battle.stepper(device, compile=(torch.device(device).type == "cuda"))
    paired_deltas: List[float] = []
    cand_w, cand_l, cand_st, cand_tr, cand_ov = [], [], [], [], []
    ref_w, ref_l, ref_st, ref_tr, ref_ov = [], [], [], [], []
    cand_picks_cnt: Dict[str, int] = {}
    diff_picks = 0
    tot_starts = 0

    strat_cand.net.eval()
    strat_ref.net.eval()

    for mi, mname in enumerate(("brt_hills_01", "ksl_plains_01")):
        rng = random.Random(seed + mi * 31)
        nav_m = NAV.load_nav_map(mname)
        armies_c, plans_c, des_c, opps_c, bids_c = [], [], [], [], []
        armies_r, plans_r, des_r, opps_r, bids_r = [], [], [], [], []
        for si in range(n_pairs_per_map):
            opp = opp_pool[si % n_opp]
            attacker = 1 if ((si // n_opp) % 2 == 0) else 2
            swap_z = ((si // (2 * n_opp)) % 2 == 1)
            start = _sample_battle_start(mname, 20, attacker, rng, P, swap_zones=swap_z)
            ctx_c = _extract_start_context(strat_cand, start["doc"])
            xt_c = torch.tensor(ctx_c["feat"][None], dtype=torch.float32, device=strat_cand.device)
            lt_c = torch.tensor([ctx_c["legal"]], dtype=torch.bool, device=strat_cand.device)
            leg_c = [i for i, ok in enumerate(ctx_c["legal"]) if ok] or [0]
            lg_c = strat_cand.net(xt_c, lt_c)[0].cpu()
            pk_c = max(leg_c, key=lambda i: float(lg_c[i].item()))
            pn_c = str(ctx_c["plan_names"][pk_c])
            cand_picks_cnt[pn_c] = cand_picks_cnt.get(pn_c, 0) + 1

            # Ref may have a smaller plan pool (e.g. 8 S2 plans vs 12 S3 plans)
            ref_n = int(strat_ref.net.n_actions)
            if ref_n == int(strat_cand.net.n_actions):
                ctx_r = ctx_c
            else:
                ctx_r = dict(ctx_c)
                ctx_r["plan_names"] = tuple(strat_ref.ckpt_meta.get("plan_names") or BP.S2_PLANS)[:ref_n]
                ctx_r["legal"] = list(ctx_c["legal"][:ref_n])
            xt_r = torch.tensor(ctx_r["feat"][None], dtype=torch.float32, device=strat_ref.device)
            lt_r = torch.tensor([ctx_r["legal"]], dtype=torch.bool, device=strat_ref.device)
            leg_r = [i for i, ok in enumerate(ctx_r["legal"]) if ok] or [0]
            lg_r = strat_ref.net(xt_r, lt_r)[0].cpu()
            pk_r = max(leg_r, key=lambda i: float(lg_r[i].item()))
            pn_r = str(ctx_r["plan_names"][pk_r])

            tot_starts += 1
            if pn_c != pn_r:
                diff_picks += 1
            ac, bpc = _deploy_for_action(strat_cand, start, ctx_c, pk_c, nav_m)
            ar, bpr = _deploy_for_action(strat_ref, start, ctx_r, pk_r, nav_m)
            bid = 900_000 + seed * 10 + mi * 100 + si
            armies_c.append(ac); plans_c.append(bpc); des_c.append(bpc.get("task") == "destroy"); opps_c.append(opp); bids_c.append(bid)
            armies_r.append(ar); plans_r.append(bpr); des_r.append(bpr.get("task") == "destroy"); opps_r.append(opp); bids_r.append(bid)

        # Pack into ONE B=2*n_pairs_per_map (==64) batch so compiled B=64 kernel is reused with 0 recompilation!
        armies = armies_c + armies_r
        plans = plans_c + plans_r
        des_all = des_c + des_r
        opps_all = opps_c + opps_r
        bids_all = bids_c + bids_r
        B = len(armies)
        st = scenario.build(armies, P, device=device, per_side=20)
        if mname and mname != "flat":
            OP_T.terrain.set_map(st, OP_T.DU.map_id(mname))
        st.u[OP_T.S.BATTLE_ID] = torch.tensor(bids_all, dtype=torch.int64, device=device)[:, None].expand(B, st.N).clone()
        card = OP_T.UT.cards(st, device).float()
        spec = {
            "st": st, "card": card, "destroy": torch.tensor(des_all, dtype=torch.bool, device=device),
            "enemy_scripts": opps_all, "map_name": mname, "nav_list": [nav_m] * B, "armies": armies, "plans": plans,
        }
        seer = TR.Seer(P)
        ov0 = OP_T._shooter_overlap(seer.raw(st), card, dist_m=20.0).cpu().numpy()
        st_root = OP_T.BR._slice_state(st, list(range(B)))
        _, rs_p = TAC_T.play_tactic_batch(
            spec, op_net, tac_net, None, P, device,
            horizon_s=horizon_s, greedy_tac=True, record=False, sim_step=step_fn,
            win_bonus=win_bonus, stall_s=stall_s, stall_pen=stall_pen,
            rel_backbone=op_rel_backbone, rel_mix=op_rel_mix,
            widen_shooter_lord_targets=op_widen_shooter_lord_targets,
        )
        # Use frozen per-battle terminal snapshots (zero batch cross-contamination when a row stalls early!)
        w_np = np.asarray(rs_p["_term_win"], dtype=np.float32)
        l_np = np.asarray(rs_p["_term_loss"], dtype=np.float32)
        st_np = np.asarray(rs_p["_term_stall"], dtype=np.float32)
        tr_e = np.asarray(rs_p["_term_trade"], dtype=np.float32)
        bon_e = np.asarray(rs_p["_term_bon"], dtype=np.float32)
        tr_w = np.where(st_np > 0.5, 0.5, 1.0)
        R_all = bon_e + tr_w * tr_e - ov0_coef * np.minimum(ov0, 3.0)

        M = n_pairs_per_map
        for i in range(M):
            paired_deltas.append(float(R_all[i] - R_all[M + i]))
            cand_w.append(float(w_np[i])); cand_l.append(float(l_np[i])); cand_st.append(float(st_np[i])); cand_tr.append(float(tr_e[i])); cand_ov.append(float(ov0[i]))
            ref_w.append(float(w_np[M + i])); ref_l.append(float(l_np[M + i])); ref_st.append(float(st_np[M + i])); ref_tr.append(float(tr_e[M + i])); ref_ov.append(float(ov0[M + i]))

    d_arr = np.asarray(paired_deltas, dtype=np.float64)
    mean_d = float(d_arr.mean())
    se_d = float(d_arr.std(ddof=1) / np.sqrt(max(len(d_arr), 1))) if len(d_arr) > 1 else 0.0
    return {
        "cand": {"trade": round(float(np.mean(cand_tr)), 4), "win": round(float(np.mean(cand_w)), 3),
                 "loss": round(float(np.mean(cand_l)), 3), "stall": round(float(np.mean(cand_st)), 3),
                 "ov0": round(float(np.mean(cand_ov)), 3)},
        "ref": {"trade": round(float(np.mean(ref_tr)), 4), "win": round(float(np.mean(ref_w)), 3),
                "loss": round(float(np.mean(ref_l)), 3), "stall": round(float(np.mean(ref_st)), 3),
                "ov0": round(float(np.mean(ref_ov)), 3)},
        "delta_R": round(mean_d, 4),
        "se_R": round(se_d, 4),
        "diff_picks": f"{diff_picks}/{tot_starts}",
        "cand_picks": cand_picks_cnt,
    }


def _check_safe_out(out_dir: Path, init_p: str, ref_p: Optional[str]) -> None:
    protected_names = {"s2_positional_v2", "s2_positional_v3", "s2_positional_v4", "s2_positional_v5", "s0_3", "s0_2", "s0_1"}
    if out_dir.name.lower() in protected_names:
        raise ValueError(f"Refusing to write into protected Strategist folder: {out_dir}")
    target = (out_dir / "final.pt").resolve()
    for p_str in (init_p, ref_p):
        if p_str:
            p_res = Path(p_str).resolve()
            if str(target).lower() == str(p_res).lower() and p_res.parent.name.lower() in protected_names:
                raise ValueError(f"Refusing to overwrite protected checkpoint: {target}")


def run_preflight(strat_ckpt: str, op_ckpt: str, tac_ckpt: str, device: str = "cpu") -> None:
    t0 = time.time()
    print("=== STRATEGIST CRN-GRPO PREFLIGHT ===", flush=True)
    P = OP_T.load_params()
    strat = DEP.StrategistS1Branch(strat_ckpt, task="auto", device="cpu")
    ref_net = copy.deepcopy(strat.net).eval()
    op_bun = OC.restore_bundle(op_ckpt, device)
    op_net = op_bun["net"].eval()
    op_rel_bb, op_rel_mix, op_widen = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    tac_net = TK.restore(tac_ckpt, device)[0].eval()

    spec, gm = build_crn_batch(strat, 2, 2, 12, "brt_hills_01", P, device, seed=42, opp_pool=("ai_like", "human"), pad_per_side=12)
    bids = spec["st"].u[OP_T.S.BATTLE_ID][:, 0].tolist()
    assert bids[0] == bids[1] and bids[2] == bids[3] and bids[0] != bids[2], f"CRN BATTLE_ID mismatch: {bids}"
    seer = TR.Seer(P)
    ov0 = OP_T._shooter_overlap(seer.raw(spec["st"]), spec["card"], dist_m=20.0).cpu().numpy()
    _, rs = TAC_T.play_tactic_batch(
        spec, op_net, tac_net, None, P, device, horizon_s=45, greedy_tac=True, record=False,
        rel_backbone=op_rel_bb, rel_mix=op_rel_mix, widen_shooter_lord_targets=op_widen,
    )
    print(f"  1. True CRN batch 2x2 12v12 H=45s: bids={bids} plans={[g['plan_names'] for g in gm]} ov0={ov0.round(2).tolist()} tr={rs['trade_mean']:+.3f}", flush=True)

    fake_rew = np.array([0.4, -0.2, -0.1, 0.3], dtype=np.float32)
    opt = torch.optim.AdamW(strat.net.parameters(), lr=3e-4)
    up = update_strategist_mpo(strat.net, ref_net, opt, gm, fake_rew, K=2)
    for n, p in strat.net.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite {n}"
    print(f"  2. Full-support reflected MPO grad smoke: {up} OK", flush=True)

    tmp_p = Path("tmp/neon_fast/hybrid_v3_strat/preflight_strat.pt")
    extra = {k: v for k, v in strat.ckpt_meta.items() if k not in ("kind", "in_dim", "n_actions", "net")}
    S1B.save_s1_branch(tmp_p, strat.net, extra=extra)
    net2, _ = S1B.restore_s1_branch(tmp_p, "cpu")
    assert net2.in_dim == strat.net.in_dim and net2.n_actions == strat.net.n_actions
    print(f"  3. save_s1_branch -> restore roundtrip OK ({time.time()-t0:.1f}s)", flush=True)
    print("=== STRATEGIST CRN-GRPO PREFLIGHT PASSED ===", flush=True)


def run_grpo(args) -> None:
    P = OP_T.load_params()
    dev = args.device
    out_dir = Path(args.out)
    _check_safe_out(out_dir, args.init, args.ref)

    strat = DEP.StrategistS1Branch(args.init, task="auto", device="cpu")
    ref_strat = DEP.StrategistS1Branch(args.ref or args.init, task="auto", device="cpu")
    if args.expand_s3 and int(strat.net.n_actions) < len(BP.S3_PLANS):
        strat.net = S1B.expand_s1_branch_actions(strat.net, len(BP.S3_PLANS))
        strat.ckpt_meta["plan_names"] = list(BP.S3_PLANS)
        print(f"  [EXPAND] StratBranchNet {int(ref_strat.net.n_actions)} -> {len(BP.S3_PLANS)} S3_PLANS (zero-init)", flush=True)
    # Ref net for MPO KL anchor matches `strat.net.n_actions` (expanded with zero-init if needed),
    # while `ref_strat` stays unmodified for true paired eval against the original parent!
    ref_net = copy.deepcopy(ref_strat.net).eval()
    if int(ref_net.n_actions) < int(strat.net.n_actions):
        ref_net = S1B.expand_s1_branch_actions(ref_net, int(strat.net.n_actions)).eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    op_bun = OC.restore_bundle(args.operative, dev)
    op_net = op_bun["net"].eval()
    op_rel_bb, op_rel_mix, op_widen = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    tac_net = TK.restore(args.tactic, dev)[0].eval()
    for p in list(op_net.parameters()) + list(tac_net.parameters()):
        p.requires_grad_(False)

    opt = torch.optim.AdamW(strat.net.parameters(), lr=args.lr, weight_decay=1e-4)
    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
    K = int(args.k_plans)
    n_starts = max(1, int(args.battles) // K)
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "strat_grpo_log.jsonl"
    extra_meta = {k: v for k, v in strat.ckpt_meta.items() if k not in ("kind", "in_dim", "n_actions", "net")}

    t0 = time.time()
    print(
        f"=== STRATEGIST CRN-GRPO (S={n_starts}xK={K}={n_starts*K}, H={args.horizon_s}s, max {args.updates} upd / {args.minutes:.0f}m, "
        f"lr={args.lr}, beta_kl={args.beta_kl}, win_bonus={args.win_bonus}, opps={opp_pool}) ===",
        flush=True,
    )

    for upd in range(1, args.updates + 1):
        if args.minutes > 0 and (time.time() - t0) >= args.minutes * 60.0:
            break
        ts = time.time()
        mname = OP_T.TRAIN_MAPS[(upd - 1) % len(OP_T.TRAIN_MAPS)]
        per_side = 20 if args.always_20 else (16 if (upd % 3 != 0) else 20)
        spec, gm = build_crn_batch(
            strat, n_starts, K, per_side, mname, P, dev,
            seed=15000 + int(args.seed_offset) + upd * 37, opp_pool=opp_pool, pad_per_side=20,
        )
        seer = TR.Seer(P)
        ov0 = OP_T._shooter_overlap(seer.raw(spec["st"]), spec["card"], dist_m=20.0).cpu().numpy()
        st_root = OP_T.BR._slice_state(spec["st"], list(range(spec["st"].B)))
        _, rs = TAC_T.play_tactic_batch(
            spec, op_net, tac_net, None, P, dev,
            horizon_s=args.horizon_s, greedy_tac=True, record=False, sim_step=sim_step,
            win_bonus=args.win_bonus, stall_s=args.stall_s, stall_pen=args.stall_pen,
            rel_backbone=op_rel_bb, rel_mix=op_rel_mix, widen_shooter_lord_targets=op_widen,
        )
        w_np = np.asarray(rs.pop("_term_win"), dtype=np.float32)
        l_np = np.asarray(rs.pop("_term_loss"), dtype=np.float32)
        st_np = np.asarray(rs.pop("_term_stall"), dtype=np.float32)
        tr_end = np.asarray(rs.pop("_term_trade"), dtype=np.float32)
        bon_end = np.asarray(rs.pop("_term_bon"), dtype=np.float32)
        tr_w = np.where(st_np > 0.5, 0.5, 1.0)
        rewards = bon_end + tr_w * tr_end - args.ov0_coef * np.minimum(ov0, 3.0)

        t_roll = time.time() - ts
        up = update_strategist_mpo(
            strat.net, ref_net, opt, gm, rewards, K=K, temp=args.temp, beta_kl=args.beta_kl,
        )
        # Checkpoint after every update so no GPU work is ever lost!
        S1B.save_s1_branch(work_dir / "latest_strat.pt", strat.net, extra={**extra_meta, "upd": upd})
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()

        row = {
            "upd": upd, "min": round((time.time() - t0) / 60.0, 2), "map": mname, "per_side": per_side,
            "roll_s": round(t_roll, 1), "up": up, "roll": rs, "ov0": round(float(ov0.mean()), 3),
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"  [STRAT {upd:2d} | {row['min']:5.1f}m] {mname:13s} {per_side}v{per_side} ({t_roll:.0f}s) | "
            f"loss={up['loss']:.4f} kl={up['kl_ref']:.4f} act={up['active_starts']}/{n_starts} gain={up['best_gain']:+.3f} | "
            f"W/L={rs['win_rate']:.2f}/{rs['loss_rate']:.2f} tr={rs['trade_mean']:+.3f} ov0={row['ov0']:.2f}",
            flush=True,
        )

    # Final TRUE CRN paired eval (64 cand vs 64 ref packed into B=64 compiled batches!)
    ev = evaluate_strategist_pair(
        strat, ref_strat, op_net, tac_net, P, dev,
        n_pairs_per_map=32, horizon_s=args.eval_horizon_s, sim_step=sim_step,
        win_bonus=args.win_bonus, ov0_coef=args.ov0_coef, stall_s=args.stall_s, stall_pen=args.stall_pen,
        op_rel_backbone=op_rel_bb, op_rel_mix=op_rel_mix, op_widen_shooter_lord_targets=op_widen,
    )
    print(f"  [STRAT PAIRED CRN EVAL {args.eval_horizon_s}s] {json.dumps(ev)}", flush=True)
    S1B.save_s1_branch(work_dir / "latest_strat.pt", strat.net, extra={**extra_meta, "grpo_eval": ev})
    if ev["delta_R"] > float(args.best_delta):
        S1B.save_s1_branch(out_dir / "final.pt", strat.net, extra={**extra_meta, "grpo_eval": ev})
        print(f"  -> NEW BEST STRATEGIST saved to {out_dir / 'final.pt'} (delta_R={ev['delta_R']:+.4f} +/- {ev['se_R']:.4f})", flush=True)
    print(f"=== STRATEGIST CRN-GRPO DONE in {(time.time() - t0)/60:.1f} min ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "grpo"))
    ap.add_argument("--init", default="weights/strategist/s2_positional_v2/final.pt")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--operative", default="weights/operative/hybrid_v2/final.pt")
    ap.add_argument("--tactic", default="weights/tactic/s4_rl_p3/final.pt")
    ap.add_argument("--opponents", default="ai_train,ai_train,nearest,human_train")
    ap.add_argument("--battles", type=int, default=64)
    ap.add_argument("--k-plans", type=int, default=4)
    ap.add_argument("--horizon-s", type=int, default=540)
    ap.add_argument("--eval-horizon-s", type=int, default=600)
    ap.add_argument("--updates", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=26.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--beta-kl", type=float, default=0.015)
    ap.add_argument("--win-bonus", type=float, default=1.5)
    ap.add_argument("--stall-s", type=int, default=105)
    ap.add_argument("--stall-pen", type=float, default=0.85)
    ap.add_argument("--ov0-coef", type=float, default=0.01)
    ap.add_argument("--expand-s3", action="store_true")
    ap.add_argument("--best-delta", type=float, default=0.0)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--always-20", action="store_true")
    ap.add_argument("--out", default="weights/strategist/s2_positional_v3")
    ap.add_argument("--work", default="tmp/neon_fast/hybrid_v3_strat")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight(args.init, args.operative, args.tactic, device=args.device)
    else:
        run_grpo(args)


if __name__ == "__main__":
    main()
