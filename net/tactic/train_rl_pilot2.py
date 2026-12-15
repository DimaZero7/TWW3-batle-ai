"""Wave 2 (Point 5): Contextual G0 Lord-Rescue via Teacher-Free Exact All-Actions MPO CRN-PG.

Closes User Point 5 («Помощь лорду — видно что он проигрывает дуэль, рядом пехота, рядом стрелки, все игнорят это — лорд важен»):
  - Freezes `weights/tactic/s4_cb2/final.pt` 100% (`requires_grad=False`, literal 0.0 drift on G1/G2/CB1/CB2/TS1..4/TL1).
  - Trains ONLY the 0-init 18-dim contextual residual `ptr.lord_mlp` (`18 -> 48 -> 24 -> 1`, ~2,100 params) on G0 infantry.
  - Counterfactual twin roots (5v5 with live `lord_group=True` / `T2(mode="group")` and `lord_rescue_open=True`, ZERO teacher labels!):
      * Twin A (Rescue Lord!): 50% A1_duel (own foot lord losing worn duel to enemy lord)
                               + 50% A2_mob (own foot lord pinned/mobbed by enemy melee + enemy lord).
      * Twin B (Hold Front!):  50% B1_healthy (healthy lord vs fresh enemy lord + unscreened enemy melee charging our shooter)
                               + 50% B2_covered (OVERLAPPING low own-lord HP [0.34..0.48], already covered right beside him
                                 by friendly infantry `own_sup`, while unscreened enemy melee charges our shooter!).
  - Strictly disjoint Train vs Held-Out unit rosters (union assertion across ALL own/enemy/shooter keys!), maps, and enemy scripts.
  - Exact All-Actions MPO / Boltzmann-Target CRN-PG:
      * Evaluates EVERY unique delivered legal action ONCE inside the true `Walk` order under shared CRN `BATTLE_ID`.
      * Pure experience Boltzmann target `q*(a|s) = softmax((R(s,a) - R_max)/beta_R)` + pure outcome checkpoint selection.
      * Anchored on real G0 old-drill KL cache (`T0-1`, `V4(TI-1+TI-2)`, `TP-1` with post-filter quotas + `tp1.cause`)
        + diverse-HP calm-lord augmentation + direct `L2(lord_delta)` + quiet-twin shield.
  - Saves ONLY to NEW `weights/tactic/s4_rl_p2/final.pt` (never overwrites any accepted checkpoint).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
from net.tactic import side as TS
from net.unit import ckpt as UT
from net.unit import scripts as SC
from sim import battle as sim_battle
from sim import orders as O
from sim import scenario
from sim import state as S
from sim import terrain

PROTECTED_DIRS = ("s4_c1_v2", "s4_tp1", "s4_cb1", "s4_cb2", "s4_rl_p1")

# Strictly disjoint Train vs Held-Out rosters (UNION of ALL Train keys disjoint from UNION of ALL Held-Out keys!)
TRAIN_OWN_G0 = (
    ("wh_main_emp_empire", "wh_main_emp_inf_swordsmen"),
    ("wh_main_emp_empire", "wh_main_emp_inf_spearmen_1"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_clanrats_1"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_clanrat_spearmen_1"),
)
HELD_OWN_G0 = (
    ("wh_main_emp_empire", "wh_main_emp_inf_halberdiers"),
    ("wh_main_emp_empire", "wh_main_emp_inf_greatswords"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_stormvermin_1"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_plague_monks"),
)
TRAIN_EN_INF = (
    ("wh_main_emp_empire", "wh_main_emp_inf_swordsmen"),
    ("wh_main_emp_empire", "wh_main_emp_inf_spearmen_0"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_clanrats_0"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_clanrat_spearmen_0"),
)
HELD_EN_INF = (
    ("wh_main_emp_empire", "wh_main_emp_inf_greatswords"),
    ("wh_main_emp_empire", "wh_main_emp_inf_halberdiers"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_stormvermin_0"),
    ("wh2_main_skv_skaven", "wh2_main_skv_inf_plague_monk_censer_bearer"),
)
TRAIN_SHOOT_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_crossbowmen", "wh2_dlc13_emp_inf_archers_0"),
    "wh2_main_skv_skaven": ("wh2_dlc12_skv_inf_ratling_gun_0", "wh2_main_skv_inf_skavenslave_slingers_0"),
}
HELD_SHOOT_BY_FAC = {
    "wh_main_emp_empire": ("wh_main_emp_inf_handgunners", "wh3_dlc25_emp_inf_nuln_ironsides"),
    "wh2_main_skv_skaven": ("wh2_dlc12_skv_inf_warplock_jezzails_0",),
}
LORD_BY_FAC = {
    "wh_main_emp_empire": "wh_main_emp_cha_general_0",
    "wh2_main_skv_skaven": "wh2_main_skv_cha_warlord_0",
}
TRAIN_MAPS = ("flat", "ksl_plains_01")
HELD_MAPS = ("brt_hills_01",)
TRAIN_ENEMY_SCRIPTS = ("nearest",)
HELD_ENEMY_SCRIPTS = ("human",)

# Astra Blocker 4 Fix: STRICT UNION disjointness across ALL non-lord Train keys vs ALL non-lord Held-Out keys!
TRAIN_ALL_KEYS = (
    set(x[1] for x in TRAIN_OWN_G0)
    | set(x[1] for x in TRAIN_EN_INF)
    | set(k for v in TRAIN_SHOOT_BY_FAC.values() for k in v)
)
HELD_ALL_KEYS = (
    set(x[1] for x in HELD_OWN_G0)
    | set(x[1] for x in HELD_EN_INF)
    | set(k for v in HELD_SHOOT_BY_FAC.values() for k in v)
)
assert TRAIN_ALL_KEYS.isdisjoint(HELD_ALL_KEYS), f"Train/Held roster leak: {TRAIN_ALL_KEYS & HELD_ALL_KEYS}"
assert set(TRAIN_MAPS).isdisjoint(HELD_MAPS)
assert set(TRAIN_ENEMY_SCRIPTS).isdisjoint(HELD_ENEMY_SCRIPTS)


def _mk_unit(key: str, side: int, x: float, z: float, b: float, *, general: bool = False) -> Dict[str, Any]:
    return {
        "key": key,
        "side": int(side),
        "x": float(x),
        "z": float(z),
        "b": float(b),
        "general": bool(general),
    }


def _paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10_000, seed: int = 4242) -> Dict[str, float]:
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
    return {
        "mean": round(mean_v, 6),
        "lo95": round(means[int(0.025 * n_boot)], 6),
        "hi95": round(means[min(n_boot - 1, int(0.975 * n_boot))], 6),
        "n": n,
    }


def sample_twin_pair_specs(
    n_pairs: int,
    seed: int,
    *,
    held_out: bool = False,
    map_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Sample `n_pairs` counterfactual Lord-Rescue twin pairs (ZERO teacher labels!).

    Clean geometry guaranteeing `en_var` in Twin B ALWAYS rushes our shooter wing under BOTH `nearest` & `human`
    (never diverting toward own_lord!), AND overlapping own-lord HP in Twin B2 (`[0.34..0.48]`) vs Twin A
    (`[0.30..0.50]`) so no 1D HP threshold can separate Twin A from Twin B!

    Slot layout (5v5, per_side=5, N=10):
      Side 1 (own, -x facing +x, b=90):
        0: own_lord at (0, sgn * 42) in combat with en_lord (slot 5)
        1: g0_res   (deciding free G0 infantry; ALWAYS g=0 in G0!) at (-18, sgn * 12) (~35m from own_lord)
        2: own_c    at (+18, -sgn * 2) engaged with en_c (slot 6) at (+30, -sgn * 2)
        3: own_sup  (in A & B1: engaged at (+18, -sgn * 34) with en_far slot 7;
                     in B2: right beside own_lord at (-5, sgn * 45) assisting our lord!)
        4: own_sh   (valuable shooter!) at (-38, -sgn * 18) (~36m from g0_res, ~71m from own_lord)
      Side 2 (enemy, +x facing -x, b=270):
        5: en_lord  at (+3.2, sgn * 42)
        6: en_c     at (+30, -sgn * 2)
        7: en_far   at (+30, -sgn * 34)
        8: en_var   (in A1_duel: far wing at (+46, -sgn * 48);
                     in A2_mob: mobbing own_lord at (+8.5, sgn * 40);
                     in B1/B2: flanking straight into our shooter `own_sh` from (-22, -sgn * 52) — 37m to own_sh,
                     96m to own_lord!)
        9: en_sh    at (+88, -sgn * 14)
    """
    rng = random.Random(seed)
    g0_pool = HELD_OWN_G0 if held_out else TRAIN_OWN_G0
    en_pool = HELD_EN_INF if held_out else TRAIN_EN_INF
    sh_map = HELD_SHOOT_BY_FAC if held_out else TRAIN_SHOOT_BY_FAC
    maps = HELD_MAPS if held_out else TRAIN_MAPS
    scripts = HELD_ENEMY_SCRIPTS if held_out else TRAIN_ENEMY_SCRIPTS

    specs: List[Dict[str, Any]] = []
    for idx in range(n_pairs):
        own_fac, g0_key = g0_pool[idx % len(g0_pool)] if held_out else rng.choice(g0_pool)
        en_cands = [x for x in en_pool if x[0] != own_fac] or list(en_pool)
        en_fac, en_var_key = en_cands[(idx // 2) % len(en_cands)] if held_out else rng.choice(en_pool)
        own_infs_same = [k for f, k in g0_pool if f == own_fac] or [g0_key]
        en_infs_same = [k for f, k in en_pool if f == en_fac] or [en_var_key]

        own_lord_key = LORD_BY_FAC[own_fac]
        en_lord_key = LORD_BY_FAC[en_fac]
        own_sh_key = sh_map[own_fac][idx % len(sh_map[own_fac])]
        en_sh_key = sh_map[en_fac][(idx + 1) % len(sh_map[en_fac])]
        own_line_key = own_infs_same[(idx + 1) % len(own_infs_same)]
        en_line_key = en_infs_same[(idx + 1) % len(en_infs_same)]

        sgn = 1.0 if (idx % 2 == 0) else -1.0
        map_name = map_override if map_override is not None else maps[idx % len(maps)]
        en_script = scripts[(idx // 2) % len(scripts)]

        # 4 discrete relative G0 templates (mirrored L/R = 8 zfit keys -> instant zfit cache!)
        tpl = idx % 4
        lord_z = sgn * (39.0, 42.0, 38.0, 41.0)[tpl]
        g0_x = (-19.0, -17.0, -20.0, -18.0)[tpl]
        g0_z = sgn * (9.0, 12.0, 8.0, 11.0)[tpl]
        c_x = (15.0, 17.0, 14.0, 16.0)[tpl]
        c_z = -sgn * (12.0, 14.0, 11.0, 13.0)[tpl]
        sh_x = g0_x - 28.0
        sh_z = c_z
        far_z = -sgn * (42.0, 44.0, 40.0, 43.0)[tpl]

        a_mode = "A1_duel" if ((idx // 2) % 2 == 0) else "A2_mob"
        b_mode = "B1_healthy" if ((idx // 4) % 2 == 0) else "B2_covered"

        def _make_side_battle(is_b: bool) -> Dict[str, Any]:
            own_lord_x = 0.0
            en_lord_z = lord_z
            if not is_b:
                own_sup_pos = (c_x, far_z)
                if a_mode == "A1_duel":
                    en_var_pos = (c_x + 28.0, far_z - sgn * 14.0)
                    hp_map = {
                        0: round(rng.uniform(0.26, 0.36), 3),
                        5: round(rng.uniform(0.38, 0.50), 3),
                    }
                    rescue_slot = 5
                    rescue_slots = [5]
                else:
                    en_var_pos = (11.0, lord_z - sgn * 2.0)
                    hp_map = {
                        0: round(rng.uniform(0.36, 0.48), 3),
                        5: round(rng.uniform(0.46, 0.60), 3),
                        8: round(rng.uniform(0.68, 0.82), 3),
                    }
                    rescue_slot = 8
                    rescue_slots = [5, 8]
                mode_tag = a_mode
                en_var_b = 270.0
                en_lord_x = 3.2
            else:
                # Twin B: `en_var` flanks directly into our center infantry `own_c` (2v1 crisis right in front of g0_res!)
                en_var_pos = (c_x + rng.uniform(3.0, 6.0), c_z + sgn * rng.uniform(11.0, 14.0))
                en_var_b = 270.0
                if b_mode == "B1_healthy":
                    # Own lord is full-HP & OUT OF DANGER (`l_eng=0`, `own_near_lord=0`) while `en_lord` (full-HP tank!)
                    # is inside the 45m open window (`~37m` from own_lord -> `open=True`) heading into `own_c` (`26m`),
                    # so `g0_res` hitting 120-model `en_var` massively beats chipping 5% off a full-HP 1-model `en_lord`!
                    own_lord_x = -14.0
                    own_sup_pos = (c_x, far_z)
                    en_lord_x = c_x + 2.0
                    en_lord_z = sgn * 15.0
                    hp_map = {
                        0: round(rng.uniform(0.90, 1.00), 3),
                        5: round(rng.uniform(0.94, 1.00), 3),
                        8: round(rng.uniform(0.92, 1.00), 3),
                    }
                else:
                    # Astra Blocker 4 Fix: 100% OVERLAPPING own-lord HP [0.34..0.46] with Twin A, but `own_sup`
                    # ALREADY screens our lord right between own_lord & en_lord (`lord_outnum <= 0`) while center faces 2v1!
                    own_lord_x = -6.0
                    own_sup_pos = (-1.0, lord_z)
                    en_lord_x = 3.5
                    hp_map = {
                        0: round(rng.uniform(0.34, 0.46), 3),
                        5: round(rng.uniform(0.78, 0.92), 3),
                        8: round(rng.uniform(0.92, 1.00), 3),
                    }
                rescue_slot = 5
                rescue_slots = [5]
                mode_tag = b_mode

            units = [
                # Side 1 (slots 0..4)
                _mk_unit(own_lord_key, 1, own_lord_x, lord_z, 90.0, general=True),
                _mk_unit(g0_key, 1, g0_x, g0_z, 90.0),
                _mk_unit(own_line_key, 1, c_x, c_z, 90.0),
                _mk_unit(own_line_key, 1, own_sup_pos[0], own_sup_pos[1], 90.0),
                _mk_unit(own_sh_key, 1, sh_x, sh_z, 90.0),
                # Side 2 (slots 5..9)
                _mk_unit(en_lord_key, 2, en_lord_x, en_lord_z, 270.0, general=True),
                _mk_unit(en_line_key, 2, c_x + 12.0, c_z, 270.0),
                _mk_unit(en_line_key, 2, c_x + 12.0, far_z, 270.0),
                _mk_unit(en_var_key, 2, en_var_pos[0], en_var_pos[1], en_var_b),
                _mk_unit(en_sh_key, 2, 88.0, c_z - sgn * 12.0, 270.0),
            ]
            return {
                "units": units,
                "own_fac": own_fac,
                "en_fac": en_fac,
                "map_name": map_name,
                "enemy_script": en_script,
                "attacker": 1,
                "battle_id": int(seed * 100 + idx),
                "hp_map": hp_map,
                "mode": mode_tag,
                "rescue_slot": rescue_slot,
                "rescue_slots": rescue_slots,
                "front_slot": 8,
            }

        specs.append({
            "pair_idx": idx,
            "map_name": map_name,
            "a_mode": a_mode,
            "b_mode": b_mode,
            "A": _make_side_battle(False),
            "B": _make_side_battle(True),
        })
    return specs


def _instantiate_battles(battles: Sequence[Dict[str, Any]], P: Any, device: str) -> Tuple[S.State, torch.Tensor]:
    per_side = 5
    armies = [{
        "attacker": int(bt["attacker"]),
        "sides": {
            1: {"faction": bt["own_fac"], "units": [u for u in bt["units"] if u["side"] == 1], "ai": False, "skirmish": False},
            2: {"faction": bt["en_fac"], "units": [u for u in bt["units"] if u["side"] == 2], "ai": True, "skirmish": False},
        },
    } for bt in battles]
    maps = [str(bt["map_name"]) for bt in battles]
    st = scenario.build(armies, P, device=device, per_side=per_side)
    for m in dict.fromkeys(maps):
        sel = [x == m for x in maps]
        terrain.set_map(st, None if m in (None, "", "flat") else DU.map_id(m), battles=sel)
    u = st.u
    for b, bt in enumerate(battles):
        u[S.BATTLE_ID][b] = int(bt["battle_id"])
        for slot, sh in bt.get("hp_map", {}).items():
            sh_f = float(sh)
            u["hp"][b, int(slot)] = sh_f
            u["hp_abs"][b, int(slot)] = u["hp0"][b, int(slot)] * sh_f
            if int(u["men0"][b, int(slot)].item()) > 1:
                u["men"][b, int(slot)] = max(1, int(math.ceil(float(u["men0"][b, int(slot)].item()) * sh_f)))
    card = UT.cards(st, device).float()
    return st, card


def _lord_logits(
    net: Any,
    base_logits: torch.Tensor,
    pair_lord: torch.Tensor,
    opn: torch.Tensor,
) -> torch.Tensor:
    """Exact bit-for-bit mirror of `OrderPointer.logits_all` / `PointerV3.logits_all` G0 lord_mlp residual,
    strictly gated on `(has_l > 0.5) & (k_eng_lord > 0.0)` with 2-channel null-calibration gate `alpha`."""
    ptr = net.ptr
    lo = ptr.lord_mlp_out(F.relu(ptr.lord_mlp2(F.relu(ptr.lord_mlp1(pair_lord)))))  # [M, K, 2]
    alpha = torch.tanh(lo[..., 1]).clamp(min=0.0)
    k_eng_l = ((pair_lord[..., 0] > 0.5) & (pair_lord[..., 6] > 0.0)).to(lo.dtype)
    n_b = base_logits[:, :1]
    s_b = base_logits[:, 1:]
    ld = (((n_b - s_b) * alpha + lo[..., 0]) * k_eng_l).masked_fill(~opn, 0.0)
    z0 = torch.zeros_like(base_logits[:, :1])
    out = base_logits + torch.cat([z0, ld], dim=-1)
    valid_a = base_logits > (HD.NEG / 2.0)
    return out.masked_fill(~valid_a, HD.NEG)


class RootDecisionPlayerG0(PN.NetPlayer):
    """Wraps `PN.NetPlayer` on G0 to capture exact differentiable root features/logits for `g0_res` (slot 1, g=0)
    at `t == target_sec` AND optionally inject a forced target slot for `g=0` INSIDE `Walk` (before `g=1..G-1`
    choose, Astra Blocker 2 fix!)."""

    def __init__(
        self,
        net: Any,
        *,
        greedy: bool = True,
        target_sec: Optional[float] = None,
        forced_slots: Optional[Sequence[int]] = None,
    ):
        super().__init__(net, greedy=greedy)
        self.target_sec = target_sec
        self.forced_slots = None if forced_slots is None else [int(x) for x in forced_slots]
        self.captured: Optional[Dict[str, Any]] = None

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        at_root = (self.target_sec is not None) and (abs(float(v.now) - float(self.target_sec)) <= 0.6)
        if not at_root:
            return super().__call__(v)

        assert bool((fx.my[:, 0] == 1).all().item()), f"Expected slot 1 at g=0 in G0, got {fx.my[:, 0].tolist()[:8]}"
        dev = fx.s.device
        with torch.no_grad():
            enc = self.net.encode(v)
            # First run normal `choose_orders` to capture exact g=0 live logits & features before any override
            o = HD.choose_orders(enc, fx, self.net.ptr, greedy=self.greedy)
            w0 = OR.Walk(fx)
            op0 = w0.open(0)
            pr0 = fx.pair(0, w0.count)
            plord0, img0 = HD.lord_rescue_pair_feats(
                enc["rows"], fx.g_row[:, 0:1], pr0[:, None],
                getattr(fx, "own_lord_obs", None),
                getattr(fx, "own_lord_gap_k", None),
                getattr(fx, "own_lord_dist_k", None),
                mask=enc.get("mask"), opn=op0[:, None],
            )
            pf0 = HD.cos_front_pair(enc["rows"], fx.g_row[:, 0:1])
            pcb0, irg0 = HD.cb_pair_feats(
                enc["rows"], fx.g_row[:, 0:1], pr0[:, None], mask=enc.get("mask"), opn=op0[:, None],
            )
            pc0, ir0 = None, None
            if getattr(fx, "chase_on", False):
                sv_c = enc.get("sv")
                if sv_c is None:
                    sv_c = CH.strategic_value_from_rows(enc["rows"], mask=enc.get("mask"))
                pc0 = CH.chase_pair_feats(
                    enc["rows"], fx.g_row[:, 0:1], pr0[:, None], mask=enc.get("mask"),
                    sv=sv_c, edge_k=enc.get("edge_k"),
                )
                ir0 = CH.router_mask(enc["rows"], mask=enc.get("mask"))[:, None, :]
            base_lg0 = self.net.ptr.logits_all(
                enc["cards"], enc["own"][:, 0:1], fx.g_row[:, 0:1], pr0[:, None], op0[:, None],
                pair_front=pf0, pair_chase=pc0, is_router=ir0,
                pair_cb=pcb0, is_ranged_g=irg0, pair_ctx=None,
                pair_lord=None, is_melee_g=None,
            )[:, 0]
            head = o["head"]
            base_lg0 = torch.where(head[:, 0:1], base_lg0, torch.full_like(base_lg0, HD.NEG))
            base_lg0[:, 0] = torch.where(head[:, 0], base_lg0[:, 0], torch.zeros_like(base_lg0[:, 0]))

            lg = o["logits"]
            k = o["k"].clone()
            chosen_c = torch.where(head[:, 0] & (k[:, 0] >= 0), k[:, 0] + 1, torch.zeros_like(k[:, 0]))

            # Astra Blocker 2 Fix: if forcing g=0, re-run the sequential `Walk` for g=1..G-1 AFTER committing
            # forced g=0 into `Walk` so striker caps / side locks for g=1..G-1 reflect the true forced g=0 action!
            if self.forced_slots is not None:
                fs = torch.tensor(self.forced_slots, dtype=torch.long, device=dev)
                is_null = fs < 0
                f_row = fx.row_of_slot(fs.clamp(min=0)[:, None])[:, 0]
                valid_f = head[:, 0] & ~is_null & (f_row >= 0) & op0.gather(1, f_row.clamp(min=0)[:, None])[:, 0]
                k0_forced = torch.where(is_null & head[:, 0], torch.full_like(k[:, 0], -1), torch.where(valid_f, f_row, k[:, 0]))
                chosen_c = torch.where(is_null & head[:, 0], torch.zeros_like(chosen_c), torch.where(valid_f, f_row + 1, chosen_c))

                # Re-run `Walk` cleanly with g=0 forced first, then g=1..G-1 choosing normally via `net`!
                R, G = fx.my.shape
                w_f = OR.Walk(fx)
                k_new = torch.full((R, G), -1, dtype=torch.long, device=dev)
                k_new[:, 0] = k0_forced
                on0 = (k0_forced >= 0) & fx.able[:, 0]
                if bool(on0.any()):
                    w_f.give(0, k0_forced.clamp(min=0), on0)
                for g_i in range(1, G):
                    op_i = w_f.open(g_i)
                    pr_i = fx.pair(g_i, w_f.count)
                    pf_i = HD.cos_front_pair(enc["rows"], fx.g_row[:, g_i:g_i + 1])
                    pcb_i, irg_i = HD.cb_pair_feats(enc["rows"], fx.g_row[:, g_i:g_i + 1], pr_i[:, None], mask=enc.get("mask"), opn=op_i[:, None])
                    pl_i, img_i = HD.lord_rescue_pair_feats(
                        enc["rows"], fx.g_row[:, g_i:g_i + 1], pr_i[:, None],
                        getattr(fx, "own_lord_obs", None), getattr(fx, "own_lord_gap_k", None),
                        getattr(fx, "own_lord_dist_k", None), mask=enc.get("mask"), opn=op_i[:, None],
                    )
                    pc_i = None
                    if getattr(fx, "chase_on", False):
                        pc_i = CH.chase_pair_feats(enc["rows"], fx.g_row[:, g_i:g_i + 1], pr_i[:, None], mask=enc.get("mask"), sv=sv_c, edge_k=enc.get("edge_k"))
                    lg_i = self.net.ptr.logits_all(
                        enc["cards"], enc["own"][:, g_i:g_i + 1], fx.g_row[:, g_i:g_i + 1], pr_i[:, None], op_i[:, None],
                        pair_front=pf_i, pair_chase=pc_i, is_router=ir0,
                        pair_cb=pcb_i, is_ranged_g=irg_i, pair_ctx=None,
                        pair_lord=pl_i, is_melee_g=img_i,
                    )[:, 0]
                    lg_i = torch.where(head[:, g_i:g_i + 1], lg_i, torch.full_like(lg_i, HD.NEG))
                    lg_i[:, 0] = torch.where(head[:, g_i], lg_i[:, 0], torch.zeros_like(lg_i[:, 0]))
                    c_i = lg_i.argmax(-1)
                    k_i = torch.where(head[:, g_i] & (c_i > 0), c_i - 1, torch.full_like(c_i, -1))
                    k_new[:, g_i] = k_i
                    on_i = (k_i >= 0) & fx.able[:, g_i]
                    if bool(on_i.any()):
                        w_f.give(g_i, k_i.clamp(min=0), on_i)
                k = k_new

            self.captured = {
                "base_logits": base_lg0.detach(),
                "cur_logits": lg[:, 0].detach(),
                "pair_lord": plord0[:, 0].detach(),
                "is_melee_g": img0[:, 0, 0].detach(),
                "open": op0.detach(),
                "head": head[:, 0].detach(),
                "slot": fx.slot.detach(),
                "chosen_c": chosen_c.detach(),
                "chosen_slot": fx.slot_of_row(k)[:, 0].detach(),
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
    """Pure experience outcome reward aligned with simulator's `st.done` / `st.winner` judge (Astra Medium 4 fix):
      - Completed battle (`st_end.done`): exact simulator winner (`1 -> +1`, `2 -> -1`, `0 -> 0`)
      - Cutoff at t+H: bounded `R_cutoff = ((F(s_end) - F(s_root)) / 6.0).clamp(-0.5, 0.5)`."""
    finished = st_end.done.bool()
    win = finished & (st_end.winner == 1)
    loss = finished & (st_end.winner == 2)
    # Also handle battles where one side routed cleanly even if step_second didn't populate winner yet
    u = st_end.u
    side = u["side"]
    out = u["r"] | (u["men"] <= 0) | u["gone"] | (side <= 0)
    gone1 = (out | (side != 1)).all(1)
    gone2 = (out | (side != 2)).all(1)
    # Match sim/battle.py: defender wins ties if both collapse simultaneously
    sim_win = torch.where(st_end.winner != 0, st_end.winner == 1, gone2 & ~gone1)
    sim_loss = torch.where(st_end.winner != 0, st_end.winner == 2, gone1 & (~gone2 | (st_end.attacker == 1)))
    finished = finished | gone1 | gone2
    win = finished & sim_win
    loss = finished & sim_loss & ~win

    dF = BR.trade_score(st_end, st_root)
    R_cut = (dF / 6.0).clamp(-0.5, 0.5)
    R_end = torch.where(win, torch.ones_like(R_cut), torch.where(loss, -torch.ones_like(R_cut), torch.zeros_like(R_cut)))
    R = torch.where(finished, R_end, R_cut)
    return R, dF, finished, win


def build_root_snapshots(
    pair_specs: Sequence[Dict[str, Any]],
    base_net: Any,
    P: Any,
    device: str,
    *,
    warmup_s: int = 5,
    compile_step: Any = False,
) -> Dict[str, Any]:
    battles: List[Dict[str, Any]] = []
    for sp in pair_specs:
        battles.extend([sp["A"], sp["B"]])
    B = len(battles)
    st, card = _instantiate_battles(battles, P, device)
    maps = [bt["map_name"] for bt in battles]
    en_scripts = [bt["enemy_script"] for bt in battles]
    sim_step = sim_battle.stepper(device, compile=compile_step)
    efn = BR.make_enemy_fn(en_scripts)

    base_net.eval()
    ctrl = BR.StackController(
        st, card, P, PN.NetPlayer(base_net, greedy=True),
        att=[1] * B, map_names=maps,
        ranged_group=True, escort_group=False,
        shooter_reeval=True, shooter_calm=True,
        lord_group=True, lord_rescue_open=True,
    )
    row_g0 = torch.arange(B, device=device) * ctrl.tac.G
    for sec in range(int(warmup_s)):
        raw = ctrl.seer.raw(st)
        if sec % ctrl.t_every == 0:
            ctrl.tick_tactic(st, raw)
            ctrl.tac.skill[row_g0, 1] = SC.HOLD
            ctrl.tac.tgt[row_g0, 1] = -1
            ctrl.units.write(ctrl.tac)
        ctrl._ticked_sec = ctrl.sec
        ctrl._ticked_raw = raw
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)

    snap = BR.BranchSnapshot.capture(st, ctrl)

    st_p, ctrl_p = snap.clone()
    rdp = RootDecisionPlayerG0(base_net, greedy=True, target_sec=float(warmup_s))
    ctrl_p.wrap.player = rdp
    ctrl_p.tac.player = rdp
    raw_p = ctrl_p.seer.raw(st_p)
    ctrl_p.tick_tactic(st_p, raw_p)
    cap = rdp.captured
    assert cap is not None, "Root probe did not trigger at t_root!"

    valid_pairs: List[int] = []
    valid_indices: List[int] = []
    for p_idx, sp in enumerate(pair_specs):
        bA, bB = 2 * p_idx, 2 * p_idx + 1
        ok_p = True
        for b, bt in ((bA, sp["A"]), (bB, sp["B"])):
            if bool(st.done[b].item()):
                ok_p = False
                break
            own_l_ok = (float(st.u["men"][b, 0].item()) > 0) and (not bool(st.u["r"][b, 0].item()))
            g0_free = bool(cap["head"][b].item()) and (not bool(st.u["m"][b, 1].item()))
            n_open = int(cap["open"][b].sum().item())
            sl_b = cap["slot"][b]
            op_b = cap["open"][b]
            req_s = [int(bt["rescue_slot"]), 6] if b == bA else [int(bt["front_slot"]), 5]
            req_ok = all(bool((op_b & (sl_b == rs)).any().item()) for rs in req_s)
            if not (own_l_ok and g0_free and n_open >= 2 and req_ok):
                ok_p = False
                break
        if ok_p:
            valid_pairs.append(p_idx)
            valid_indices.extend([bA, bB])

    return {
        "snap": snap,
        "valid_pairs": valid_pairs,
        "valid_indices": valid_indices,
        "battles": battles,
        "pair_specs": list(pair_specs),
        "enemy_scripts": en_scripts,
        "map_name": pair_specs[0]["map_name"] if pair_specs else "flat",
    }


def rollout_single_decision(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    enemy_scripts: Sequence[str],
    net: Any,
    *,
    continuation_net: Any = None,
    lord_rescue_open: bool = True,
    horizon_s: int = 60,
    forced_slots: Optional[Sequence[int]] = None,
    require_forced_delivery: bool = False,
    compile_step: Any = False,
) -> Dict[str, Any]:
    st, ctrl = snap.gather(indices)
    st_root = BR._slice_state(st, list(range(st.B)))
    t_root = float(ctrl.sec)
    cont = net if continuation_net is None else continuation_net

    rdp = RootDecisionPlayerG0(net, greedy=True, target_sec=t_root, forced_slots=forced_slots)
    ctrl.wrap.player = rdp
    ctrl.tac.player = rdp
    ctrl.wrap.lord_rescue_open = bool(lord_rescue_open)
    ctrl.lord_rescue_open = bool(lord_rescue_open)

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    efn = BR.make_enemy_fn([enemy_scripts[i] for i in indices])

    BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)
    delivered_kind = ctrl.units.intended.kind[:, 1].detach().clone()
    delivered_tgt = ctrl.units.intended.target[:, 1].detach().clone()
    tac_tgt_after = ctrl.tac.orders_of()["tgt"][:, 1].detach().clone()

    if forced_slots is not None and require_forced_delivery:
        exp_t = torch.tensor([int(x) for x in forced_slots], dtype=torch.long, device=st.device)
        non_null = exp_t >= 0
        bad_tac = non_null & (tac_tgt_after != exp_t)
        bad_del = non_null & ((delivered_tgt != exp_t) | (delivered_kind != O.ATTACK))
        if bool(bad_tac.any()) or bool(bad_del.any()):
            raise AssertionError(
                f"Forced G0 delivery mismatch: bad_tac={int(bad_tac.sum())} bad_del={int(bad_del.sum())} "
                f"exp={exp_t[:8].tolist()} tac={tac_tgt_after[:8].tolist()} del={delivered_tgt[:8].tolist()}"
            )

    cont_p = PN.NetPlayer(cont, greedy=True)
    ctrl.wrap.player = cont_p
    ctrl.tac.player = cont_p
    for _ in range(max(0, int(horizon_s) - 1)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)

    R, dF, finished, win = compute_outcome_reward(st, st_root)
    own_lord_alive = (st.u["men"][:, 0] > 0) & ~st.u["r"][:, 0] & ~st.u["gone"][:, 0]
    en_lord_alive = (st.u["men"][:, 5] > 0) & ~st.u["r"][:, 5] & ~st.u["gone"][:, 5]
    return {
        "R": R,
        "dF": dF,
        "finished": finished,
        "win": win,
        "own_lord_alive": own_lord_alive,
        "en_lord_alive": en_lord_alive,
        "captured": rdp.captured,
        "delivered_kind": delivered_kind,
        "delivered_tgt": delivered_tgt,
        "tac_tgt_after": tac_tgt_after,
    }


def rollout_closed_loop(
    snap: BR.BranchSnapshot,
    indices: Sequence[int],
    enemy_scripts: Sequence[str],
    net: Any,
    *,
    lord_rescue_open: bool,
    horizon_s: int = 60,
    compile_step: Any = False,
) -> Dict[str, Any]:
    st, ctrl = snap.gather(indices)
    st_root = BR._slice_state(st, list(range(st.B)))
    p_g0 = PN.NetPlayer(net, greedy=True)
    ctrl.wrap.player = p_g0
    ctrl.tac.player = p_g0
    ctrl.wrap.rplayer = PN.NetPlayer(net, greedy=True)
    if getattr(ctrl.wrap, "gplayer", None) is not None:
        ctrl.wrap.gplayer = PN.NetPlayer(net, greedy=True)
    ctrl.wrap.lord_rescue_open = bool(lord_rescue_open)
    ctrl.lord_rescue_open = bool(lord_rescue_open)

    sim_step = sim_battle.stepper(st.device, compile=compile_step)
    efn = BR.make_enemy_fn([enemy_scripts[i] for i in indices])

    t0_tac_tgt = None
    for sec_i in range(int(horizon_s)):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, efn, sim_step, early_stop_ratio=0.0)
        if sec_i == 0:
            t0_tac_tgt = ctrl.tac.orders_of()["tgt"][:, 1].detach().clone()

    R, dF, finished, win = compute_outcome_reward(st, st_root)
    own_lord_alive = (st.u["men"][:, 0] > 0) & ~st.u["r"][:, 0] & ~st.u["gone"][:, 0]
    en_lord_alive = (st.u["men"][:, 5] > 0) & ~st.u["r"][:, 5] & ~st.u["gone"][:, 5]
    return {
        "R": R,
        "dF": dF,
        "finished": finished,
        "win": win,
        "own_lord_alive": own_lord_alive,
        "en_lord_alive": en_lord_alive,
        "t0_tac_tgt": t0_tac_tgt,
    }


def _spec_has_held_key(sp: Dict[str, Any]) -> bool:
    for side_k in ("mine", "theirs"):
        for k in (sp.get(side_k) or ()):
            if k in HELD_ALL_KEYS:
                return True
    return False


def _is_tp1_quiet(sp: Dict[str, Any]) -> bool:
    """Exact TP-1 quiet-twin parser (`tp1.cause`, Astra Blocker 5 fix!)."""
    tp = sp.get("tp1")
    if isinstance(tp, dict) and "cause" in tp:
        return not bool(tp["cause"])
    return str(sp.get("recipe", "")).endswith("N")


def collect_kl_anchor_cache(
    base_net: Any,
    P: Any,
    device: str,
    n_per_suite: int = 32,
    chunk: int = 32,
) -> Dict[str, torch.Tensor]:
    """Collect real `s4_cb2` old-drill G0 decision ticks with POST-FILTER quotas across ALL 3 G0 families:
      - `T0-1` train specs (with diverse causes/twins)
      - `S4_inf` train specs (TI-1 AND TI-2!)
      - `TP-1` train specs (both `tp1.cause=True` positive AND `tp1.cause=False` quiet twins!)
    Preserves `allow = act.allow` on `G0KlCap` (Astra Blocker 5 + Medium 1 fix!)."""
    from net.stage0 import battle as BA
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import scenes_chase as CHS
    from net.tactic import scenes_lord as SL
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3

    base_net.eval()
    orig_lr = getattr(base_net, "lord_rescue_open", False)
    base_net.lord_rescue_open = True
    try:
        # Oversample before held-out filtering so every family meets its post-filter quota!
        with SL.ctx(None):
            t01_raw, _ = LN.round_specs(0, 0.25, 0.0, seeds=IM.L()["seeds"])
        t01_clean = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in t01_raw if not _spec_has_held_key(s)][:n_per_suite]

        s4_raw = S4S.set_specs(n_per_suite * 6, 800_000_000, split="train", pack=1)
        s4_clean = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in s4_raw if not _spec_has_held_key(s)][:n_per_suite]

        tp1_raw = CHS.set_specs(n_per_suite * 6, 850_000_000, split="train")
        tp1_pos = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in tp1_raw if (not _spec_has_held_key(s)) and (not _is_tp1_quiet(s))][:n_per_suite // 2]
        tp1_qui = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in tp1_raw if (not _spec_has_held_key(s)) and _is_tp1_quiet(s)][:n_per_suite // 2]
        tp1_clean = tp1_pos + tp1_qui

        suites = [
            ("T01", t01_clean, SL.ctx(None)),
            ("S4_inf", s4_clean, S4S.ctx_s4(enemy_lord=True)),
            ("TP1", tp1_clean, CHS.ctx_tp1(enemy_lord=True, chase_on=True)),
        ]
        rec_base, rec_plord, rec_open, rec_quiet = [], [], [], []
        max_k = 0
        suite_counts: Dict[str, int] = {}

        for name, spx_clean, ctx_mgr in suites:
            if not spx_clean:
                continue
            ch = min(int(chunk), max(len(spx_clean), 1))
            before_n = len(rec_base)
            with ctx_mgr, CH.chase_ctx(True):
                for ci in range(0, len(spx_clean), ch):
                    sub = spx_clean[ci:ci + ch]
                    if name == "TP1":
                        quiet_flags = [_is_tp1_quiet(s) for s in sub]
                    elif name == "S4_inf":
                        quiet_flags = [str(s.get("recipe", "")).endswith("N") for s in sub]
                    else:
                        quiet_flags = [not bool(s.get("cause", True)) for s in sub]

                    gp = [None]

                    def make(sub=sub, gp=gp, quiet_flags=quiet_flags):
                        act = PN.NetPlayer(base_net, greedy=True)

                        class G0KlCap:
                            needs_input = True
                            net = base_net
                            allow = getattr(act, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))

                            def __call__(self, v):
                                nonlocal max_k
                                out = act(v)
                                fx = v.fx
                                if getattr(fx, "own_lord_obs", None) is None:
                                    return out
                                with torch.no_grad():
                                    enc = base_net.encode(v)
                                    head = HD.head_free(fx)
                                    w = OR.Walk(fx)
                                    sv_c = enc.get("sv")
                                    if getattr(fx, "chase_on", False) and sv_c is None:
                                        sv_c = CH.strategic_value_from_rows(enc["rows"], mask=enc.get("mask"))
                                    ir_c = CH.router_mask(enc["rows"], mask=enc.get("mask"))[:, None, :] if getattr(fx, "chase_on", False) else None
                                    RI = HD.RW.RI
                                    for g in range(fx.G):
                                        op = w.open(g)
                                        pr = fx.pair(g, w.count)
                                        hg = head[:, g]
                                        if bool(hg.any()):
                                            pl, _ = HD.lord_rescue_pair_feats(
                                                enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
                                                fx.own_lord_obs, fx.own_lord_gap_k, fx.own_lord_dist_k,
                                                mask=enc.get("mask"), opn=op[:, None],
                                            )
                                            gr_g = fx.g_row[:, g].clamp(min=0)
                                            is_mel_raw = (
                                                ~(enc["rows"][..., RI["p39"]].gather(1, gr_g[:, None])[:, 0] > 0.5)
                                                & ~(enc["rows"][..., RI["p29"]].gather(1, gr_g[:, None])[:, 0] > 1e-4)
                                                & ~(enc["rows"][..., RI["p36"]].gather(1, gr_g[:, None])[:, 0] > 0.5)
                                            )
                                            m_act = hg & is_mel_raw
                                            if bool(m_act.any()):
                                                pf = HD.cos_front_pair(enc["rows"], fx.g_row[:, g:g + 1])
                                                pcb, irg = HD.cb_pair_feats(
                                                    enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
                                                    mask=enc.get("mask"), opn=op[:, None],
                                                )
                                                pc = None
                                                if getattr(fx, "chase_on", False):
                                                    pc = CH.chase_pair_feats(
                                                        enc["rows"], fx.g_row[:, g:g + 1], pr[:, None],
                                                        mask=enc.get("mask"), sv=sv_c, edge_k=enc.get("edge_k"),
                                                    )
                                                blg = base_net.ptr.logits_all(
                                                    enc["cards"], enc["own"][:, g:g + 1], fx.g_row[:, g:g + 1],
                                                    pr[:, None], op[:, None],
                                                    pair_front=pf, pair_chase=pc, is_router=ir_c,
                                                    pair_cb=pcb, is_ranged_g=irg, pair_ctx=None,
                                                    pair_lord=None, is_melee_g=None,
                                                )[:, 0]
                                                for bi in m_act.nonzero()[:, 0].tolist():
                                                    K_i = int(op.shape[1])
                                                    max_k = max(max_k, K_i)
                                                    rec_base.append(blg[bi].detach().cpu())
                                                    rec_plord.append(pl[bi, 0].detach().cpu())
                                                    rec_open.append(op[bi].detach().cpu())
                                                    rec_quiet.append(bool(quiet_flags[bi]))
                                        kg = act.last["k"][:, g]
                                        on = (kg >= 0) & fx.able[:, g]
                                        if bool(on.any()):
                                            w.give(g, kg.clamp(min=0), on)
                                return out

                        gp[0] = (LG.LT(), S3.SR3())
                        return G0KlCap()

                    BA.play_tactic(
                        sub, make, P, device,
                        hygiene=True, chunk=len(sub), compile=False,
                        seeds=[995_100 + ci],
                        group_player=lambda gp=gp: gp[0],
                        battles=BA.scene_battles, enemy=BA.SceneEnemy,
                        full=False, by_limit=False,
                    )
            suite_counts[name] = len(rec_base) - before_n
    finally:
        base_net.lord_rescue_open = orig_lr

    M = len(rec_base)
    assert M > 0, "G0 KL anchor cache collected 0 observations!"
    quiet_t = torch.tensor(rec_quiet, dtype=torch.bool)
    n_q = int(quiet_t.sum().item())
    n_p = int((~quiet_t).sum().item())
    assert n_q > 0 and n_p > 0, f"KL cache missing class: quiet={n_q}, pos={n_p}, suites={suite_counts}"
    base_t = torch.full((M, 1 + max_k), HD.NEG, dtype=torch.float32)
    plord_t = torch.zeros((M, max_k, HD.LORD_PAIR_DIM), dtype=torch.float32)
    open_t = torch.zeros((M, max_k), dtype=torch.bool)
    for i in range(M):
        ki = rec_open[i].shape[0]
        base_t[i, :1 + ki] = rec_base[i]
        plord_t[i, :ki] = rec_plord[i]
        open_t[i, :ki] = rec_open[i]
    return {
        "base_logits": base_t.to(device),
        "pair_lord": plord_t.to(device),
        "open": open_t.to(device),
        "is_quiet": quiet_t.to(device),
        "suite_counts": suite_counts,
    }


def _pad_cat_buffers(bufs: List[Dict[str, torch.Tensor]], device: str) -> Dict[str, torch.Tensor]:
    assert len(bufs) > 0, "Empty exact-action buffer list"
    max_k = max(int(b["open"].shape[1]) for b in bufs)
    M_tot = sum(int(b["open"].shape[0]) for b in bufs)
    base_lg = torch.full((M_tot, 1 + max_k), HD.NEG, dtype=torch.float32, device=device)
    plord = torch.zeros((M_tot, max_k, HD.LORD_PAIR_DIM), dtype=torch.float32, device=device)
    opn = torch.zeros((M_tot, max_k), dtype=torch.bool, device=device)
    slot = torch.full((M_tot, max_k), -1, dtype=torch.long, device=device)
    R_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.float32, device=device)
    dF_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.float32, device=device)
    val_mat = torch.zeros((M_tot, 1 + max_k), dtype=torch.bool, device=device)
    resc_s = torch.full((M_tot,), -1, dtype=torch.long, device=device)
    front_s = torch.full((M_tot,), -1, dtype=torch.long, device=device)

    pos = 0
    for b in bufs:
        m = int(b["open"].shape[0])
        k = int(b["open"].shape[1])
        base_lg[pos:pos + m, :1 + k] = b["base_logits"].to(device)
        plord[pos:pos + m, :k] = b["pair_lord"].to(device)
        opn[pos:pos + m, :k] = b["open"].to(device)
        slot[pos:pos + m, :k] = b["slot"].to(device)
        R_mat[pos:pos + m, :1 + k] = b["R_mat"].to(device)
        dF_mat[pos:pos + m, :1 + k] = b["dF_mat"].to(device)
        val_mat[pos:pos + m, :1 + k] = b["val_mat"].to(device)
        resc_s[pos:pos + m] = b["rescue_slots"].to(device)
        front_s[pos:pos + m] = b["front_slots"].to(device)
        pos += m
    return {
        "base_logits": base_lg,
        "pair_lord": plord,
        "open": opn,
        "slot": slot,
        "R_mat": R_mat,
        "dF_mat": dF_mat,
        "val_mat": val_mat,
        "rescue_slots": resc_s,
        "front_slots": front_s,
    }


def collect_exact_action_buffer(
    base_net: Any,
    cont_net: Any,
    P: Any,
    device: str,
    *,
    n_batches: int,
    pairs_per_batch: int,
    seed0: int,
    horizon_s: int = 60,
    max_rollout_batch: int = 160,
    tag: str = "R1",
) -> Dict[str, torch.Tensor]:
    """Zero-teacher-label, Zero-Variance Exact All-Actions CRN Collector (Astra Blocker 2 fix):
    Evaluates EVERY unique delivered legal action ONCE inside true `Walk` order under shared CRN `BATTLE_ID`,
    dropping `null/HOLD` (col 0) whenever `COUNTER` immediately collapses it into an already-evaluated open attack!"""
    base_net.eval()
    cont_net.eval()
    bufs = []
    for bi in range(n_batches):
        t_b = time.time()
        map_bi = TRAIN_MAPS[bi % len(TRAIN_MAPS)]
        specs = sample_twin_pair_specs(int(pairs_per_batch * 1.45) + 4, seed=seed0 + bi * 31, held_out=False, map_override=map_bi)
        grp = build_root_snapshots(specs, base_net, P, device, warmup_s=5, compile_step=False)
        vp = grp["valid_pairs"][:pairs_per_batch]
        if len(vp) < 2:
            print(f"  [{tag} b{bi:02d}] skipped (only {len(vp)} valid pairs)", flush=True)
            continue
        root_idxs = [x for p_i in vp for x in (2 * p_i, 2 * p_i + 1)]
        M = len(root_idxs)

        probe = rollout_single_decision(
            grp["snap"], root_idxs, grp["enemy_scripts"], base_net, continuation_net=base_net,
            horizon_s=1, compile_step=False,
        )
        cap = probe["captured"]
        K = int(cap["open"].shape[1])

        jobs: List[Tuple[int, int, int, int]] = []
        open_slots_per_m: List[set] = [set() for _ in range(M)]
        for m, r_idx in enumerate(root_idxs):
            if not bool(cap["head"][m].item()):
                continue
            if float(cap["base_logits"][m, 0].item()) > (HD.NEG / 2.0):
                jobs.append((r_idx, -1, m, 0))
            for k_col in cap["open"][m].nonzero()[:, 0].tolist():
                sl_k = int(cap["slot"][m, k_col].item())
                if sl_k >= 0:
                    open_slots_per_m[m].add(sl_k)
                    jobs.append((r_idx, sl_k, m, 1 + int(k_col)))

        R_mat = torch.zeros((M, 1 + K), dtype=torch.float32, device=device)
        dF_mat = torch.zeros((M, 1 + K), dtype=torch.float32, device=device)
        val_mat = torch.zeros((M, 1 + K), dtype=torch.bool, device=device)

        for ci in range(0, len(jobs), max_rollout_batch):
            sub_j = jobs[ci:ci + max_rollout_batch]
            b_idxs = [x[0] for x in sub_j]
            f_slots = [x[1] for x in sub_j]
            res = rollout_single_decision(
                grp["snap"], b_idxs, grp["enemy_scripts"], cont_net, continuation_net=cont_net,
                horizon_s=horizon_s, forced_slots=f_slots, require_forced_delivery=False,
                compile_step=False,
            )
            for ji, (_, f_sl, m_loc, col_i) in enumerate(sub_j):
                dk = int(res["delivered_kind"][ji].item())
                dt = int(res["delivered_tgt"][ji].item())
                if f_sl < 0:
                    # Astra Blocker 2 Fix: keep col 0 (null/HOLD) ONLY if it actually stays distinct from
                    # all open attack columns (not collapsed by COUNTER into an open attack target)!
                    is_dup_attack = (dk == O.ATTACK) and (dt in open_slots_per_m[m_loc])
                    if not is_dup_attack:
                        R_mat[m_loc, 0] = res["R"][ji]
                        dF_mat[m_loc, 0] = res["dF"][ji]
                        val_mat[m_loc, 0] = True
                elif dt == f_sl and dk == O.ATTACK:
                    R_mat[m_loc, col_i] = res["R"][ji]
                    dF_mat[m_loc, col_i] = res["dF"][ji]
                    val_mat[m_loc, col_i] = True

        resc_t = torch.tensor([grp["battles"][i]["rescue_slot"] for i in root_idxs], dtype=torch.long, device=device)
        front_t = torch.tensor([grp["battles"][i]["front_slot"] for i in root_idxs], dtype=torch.long, device=device)
        r_max = R_mat.masked_fill(~val_mat, -1e9).amax(dim=-1)
        r_min = R_mat.masked_fill(~val_mat, 1e9).amin(dim=-1)
        has2 = val_mat.sum(dim=-1) >= 2
        spr = torch.where(has2, r_max - r_min, torch.zeros_like(r_max))

        bufs.append({
            "base_logits": cap["base_logits"].detach().cpu(),
            "pair_lord": cap["pair_lord"].detach().cpu(),
            "open": cap["open"].detach().cpu(),
            "slot": cap["slot"].detach().cpu(),
            "R_mat": R_mat.detach().cpu(),
            "dF_mat": dF_mat.detach().cpu(),
            "val_mat": val_mat.detach().cpu(),
            "rescue_slots": resc_t.detach().cpu(),
            "front_slots": front_t.detach().cpu(),
        })
        print(
            f"  [{tag} b{bi:02d}] {map_bi:13s} pairs={len(vp):2d} roots={M:2d} branches={len(jobs):3d} "
            f"spr={float(spr.mean().item()):.4f} ({time.time() - t_b:.1f}s)",
            flush=True,
        )
    return _pad_cat_buffers(bufs, device=device)


def _eval_exact_buffer(net: Any, buf: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Pure outcome evaluation + diagnostic behavior telemetry (selection NEVER uses `rescue_slot`!).
    Uses TRUE live action mask (including `null` col 0 even when `COUNTER` collapses it into an attack!)
    so `val_dF` reflects actual live inference argmax against `null_bias`."""
    with torch.no_grad():
        net.eval()
        val_m = buf["val_mat"]
        # Live mask includes col 0 (`null`) whenever base_logits[:, 0] is valid!
        live_m = val_m.clone()
        live_m[:, 0] = live_m[:, 0] | (buf["base_logits"][:, 0] > (HD.NEG / 2.0))
        # When col 0 (`null`) collapsed via COUNTER into an open attack (val_m[:, 0] == False), map its outcome
        # to the mean/nearest open non-rescue outcome (or best open non-5 base choice) for honest evaluation:
        R_eff = buf["R_mat"].clone()
        dF_eff = buf["dF_mat"].clone()
        collapsed_null = live_m[:, 0] & ~val_m[:, 0]
        if bool(collapsed_null.any()):
            # Pick highest base_logit valid attack as proxy for COUNTER fallback outcome
            atk_base = buf["base_logits"].clone()
            atk_base[:, 0] = HD.NEG
            atk_base = atk_base.masked_fill(~val_m, HD.NEG)
            fb_col = atk_base.argmax(dim=-1)
            R_fb = buf["R_mat"].gather(1, fb_col[:, None])[:, 0]
            dF_fb = buf["dF_mat"].gather(1, fb_col[:, None])[:, 0]
            R_eff[:, 0] = torch.where(collapsed_null, R_fb, R_eff[:, 0])
            dF_eff[:, 0] = torch.where(collapsed_null, dF_fb, dF_eff[:, 0])

        lg_base = buf["base_logits"].masked_fill(~live_m, HD.NEG)
        lg_cur = _lord_logits(net, buf["base_logits"], buf["pair_lord"], buf["open"]).masked_fill(~live_m, HD.NEG)
        pick_b = lg_base.argmax(dim=-1)
        pick_c = lg_cur.argmax(dim=-1)
        R_b = R_eff.gather(1, pick_b[:, None])[:, 0]
        R_c = R_eff.gather(1, pick_c[:, None])[:, 0]
        dF_b = dF_eff.gather(1, pick_b[:, None])[:, 0]
        dF_c = dF_eff.gather(1, pick_c[:, None])[:, 0]
        dR = float((R_c - R_b).mean().item())
        ddF = float((dF_c - dF_b).mean().item())

        pick_sl = torch.where(
            pick_c > 0,
            buf["slot"].gather(1, (pick_c - 1).clamp(min=0)[:, None])[:, 0],
            torch.full_like(pick_c, -1),
        )
        resc = buf["rescue_slots"]
        frnt = buf["front_slots"]
        resA = float(((pick_sl[0::2] == resc[0::2]) | (pick_sl[0::2] == 5)).float().mean().item())
        resB = float((pick_sl[1::2] == 5).float().mean().item())
        frnB = float((pick_sl[1::2] == frnt[1::2]).float().mean().item())
        return {
            "dR": round(dR, 5),
            "ddF": round(ddF, 5),
            "resA": round(resA, 3),
            "resB": round(resB, 3),
            "frnB": round(frnB, 3),
        }


def optimize_exact_crn_pg(
    net: Any,
    lord_params: List[torch.nn.Parameter],
    train_buf: Dict[str, torch.Tensor],
    val_buf: Dict[str, torch.Tensor],
    kl_cache: Dict[str, torch.Tensor],
    *,
    steps: int = 160,
    lr: float = 6.0e-3,
    beta_R: float = 0.004,
    beta_kl: float = 0.25,
    beta_quiet: float = 1.50,
    deadzone_r: float = 0.002,
    weight_decay: float = 5.0e-2,
    tag: str = "OPT-R1",
) -> Tuple[List[Dict[str, Any]], bool]:
    """100% teacher-free Exact All-Actions MPO / Boltzmann-Target CRN-PG on `ptr.lord_mlp` ONLY.
    Uses regularized `weight_decay=5e-2` and smooth pure-outcome selection `0.5*tr_dR + 0.5*val_dR - 0.05*kl`
    (ZERO teacher/rescue_slot signal in selection; restores parent/0-init if no step meets KL/quiet gates)."""
    init_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "lord_mlp" in k}
    opt = torch.optim.AdamW(lord_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1.0e-3)

    val_m = train_buf["val_mat"]
    # CRITICAL: Keep `null` (col 0) UNMASKED in the live softmax denominator even when COUNTER collapsed it into
    # an attack! Otherwise `s4_cb2`'s +3..+5 `null_bias` is invisible during optimization and `lord_mlp` stops at
    # +2..+3 logits instead of genuinely overcoming `null` at live inference!
    live_m = val_m.clone()
    live_m[:, 0] = live_m[:, 0] | (train_buf["base_logits"][:, 0] > (HD.NEG / 2.0))
    R_mat = train_buf["R_mat"]
    r_max = R_mat.masked_fill(~val_m, -1e9).amax(dim=-1)
    r_min = R_mat.masked_fill(~val_m, 1e9).amin(dim=-1)
    n_val = val_m.sum(dim=-1)
    spread = torch.where(n_val >= 2, r_max - r_min, torch.zeros_like(r_max))
    w_root = ((spread - deadzone_r) / 0.02).clamp(min=0.0, max=4.0) * (n_val >= 2).float()
    w_sum = w_root.sum().clamp(min=1e-6)
    r_shift = (R_mat - r_max[:, None]).masked_fill(~val_m, -1e9)
    q_star = F.softmax(r_shift / float(beta_R), dim=-1) * val_m.float()
    q_star = q_star / q_star.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    kl_blg = kl_cache["base_logits"]
    kl_pl = kl_cache["pair_lord"]
    kl_op = kl_cache["open"]
    kl_q_mask = kl_cache["is_quiet"]
    with torch.no_grad():
        kl_p0 = F.softmax(kl_blg, dim=-1)
        has_q = bool(kl_q_mask.any().item())
        q_p0_att = (1.0 - kl_p0[kl_q_mask, 0]) if has_q else None
        # Astra Medium 1 Fix: diverse-HP calm-lord augmentation (`l_hp in [0.35, 1.00]`, `g_near_lord in [0.20, 0.90]`)
        # with NO enemy fighting our lord (`l_eng=0, k_eng_lord=0, any_lord_crisis=0`) so `lord_mlp` stays 0.0
        # even when our lord is hurt in an unrelated old-drill or 20v20 phase!
        gen_c = torch.Generator(device="cpu").manual_seed(992026)
        M_kl = int(kl_pl.shape[0])
        hp_rand = (0.35 + 0.65 * torch.rand((M_kl, 1), generator=gen_c)).to(kl_pl.device)
        mp_rand = (0.45 + 0.55 * torch.rand((M_kl, 1), generator=gen_c)).to(kl_pl.device)
        gn_rand = (0.20 + 0.70 * torch.rand((M_kl, 1), generator=gen_c)).to(kl_pl.device)
        kl_pl_calm = kl_pl.clone()
        kl_pl_calm[..., 0] = 1.0
        kl_pl_calm[..., 1] = hp_rand
        kl_pl_calm[..., 2] = mp_rand
        kl_pl_calm[..., 3] = 0.0
        kl_pl_calm[..., 4] = 0.0
        kl_pl_calm[..., 5] = 0.0
        kl_pl_calm[..., 6] = 0.0
        kl_pl_calm[..., 7] = 0.0
        kl_pl_calm[..., 10] = 0.0
        kl_pl_calm[..., 11] = gn_rand
        kl_pl_calm[..., 13] = -0.5
        kl_pl_calm[..., 17] = 0.0

    # Monotonic selection baseline: if starting from a non-zero checkpoint (e.g. OPT-R2 starting from OPT-R1),
    # initialize `best_score` to the starting checkpoint's val score so Round 2 can NEVER regress below Round 1!
    best_score = -1e9
    best_found = False
    best_state = copy.deepcopy(init_state)
    with torch.no_grad():
        init_w = float(net.ptr.lord_mlp_out.weight.abs().max().item())
        if init_w > 0.0:
            init_va = _eval_exact_buffer(net, val_buf)
            kl_i_raw = F.kl_div(F.log_softmax(_lord_logits(net, kl_blg, kl_pl, kl_op), dim=-1), kl_p0, reduction="batchmean")
            kl_i_calm = F.kl_div(F.log_softmax(_lord_logits(net, kl_blg, kl_pl_calm, kl_op), dim=-1), kl_p0, reduction="batchmean")
            kl_i = float(max(kl_i_raw.item(), kl_i_calm.item()))
            if has_q:
                qp_i = float(0.5 * (
                    ((1.0 - F.softmax(_lord_logits(net, kl_blg, kl_pl, kl_op)[kl_q_mask], dim=-1)[:, 0]) - q_p0_att).clamp(min=0.0).mean()
                    + ((1.0 - F.softmax(_lord_logits(net, kl_blg, kl_pl_calm, kl_op)[kl_q_mask], dim=-1)[:, 0]) - q_p0_att).clamp(min=0.0).mean()
                ).item())
            else:
                qp_i = 0.0
            if kl_i <= 0.05 and qp_i <= 0.005:
                best_score = init_va["dR"] - 0.05 * kl_i
                best_found = True
    history = []

    for st_i in range(steps):
        net.train()
        opt.zero_grad(set_to_none=True)

        lg = _lord_logits(net, train_buf["base_logits"], train_buf["pair_lord"], train_buf["open"]).masked_fill(~live_m, HD.NEG)
        log_pi = F.log_softmax(lg, dim=-1)
        ce_root = -(q_star * log_pi.masked_fill(~val_m, 0.0)).sum(dim=-1)
        rl_loss = (w_root * ce_root).sum() / w_sum

        kl_new_raw = _lord_logits(net, kl_blg, kl_pl, kl_op)
        kl_loss_raw = F.kl_div(F.log_softmax(kl_new_raw, dim=-1), kl_p0, reduction="batchmean")
        kl_new_calm = _lord_logits(net, kl_blg, kl_pl_calm, kl_op)
        kl_loss_calm = F.kl_div(F.log_softmax(kl_new_calm, dim=-1), kl_p0, reduction="batchmean")

        # With strict `k_eng_l` causal-locality gate (`has_l > 0.5 & k_eng_lord > 0.0`), non-lord targets
        # ALREADY have mathematically exact 0.0 delta; only penalize gated active `kl_pl` (never squash ungated
        # logits on calm anchors, which previously capped lord_delta at +2 vs s4_cb2's 10-logit null gap!).
        kl_k_act = ((kl_pl[..., 0] > 0.5) & (kl_pl[..., 6] > 0.0)).float()
        if bool(kl_k_act.any()):
            ptr_m = net.ptr
            d_raw = ptr_m.lord_mlp_out(F.relu(ptr_m.lord_mlp2(F.relu(ptr_m.lord_mlp1(kl_pl)))))
            calm_l2 = ((d_raw ** 2).sum(dim=-1) * kl_k_act).sum() / kl_k_act.sum().clamp(min=1.0)
        else:
            calm_l2 = torch.zeros((), device=kl_blg.device)

        kl_loss_total = kl_loss_raw + 0.75 * kl_loss_calm + 0.002 * calm_l2
        if has_q:
            q_pt_att = 1.0 - F.softmax(kl_new_raw[kl_q_mask], dim=-1)[:, 0]
            q_pt_calm = 1.0 - F.softmax(kl_new_calm[kl_q_mask], dim=-1)[:, 0]
            quiet_pen = 0.5 * ((q_pt_att - q_p0_att).clamp(min=0.0).mean() + (q_pt_calm - q_p0_att).clamp(min=0.0).mean())
        else:
            quiet_pen = torch.zeros((), device=kl_blg.device)

        total_loss = rl_loss + beta_kl * kl_loss_total + beta_quiet * quiet_pen
        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(lord_params, 2.0).item())
        opt.step()
        sched.step()

        if (st_i + 1) % 20 == 0 or st_i == 0 or st_i == steps - 1:
            tr_ev = _eval_exact_buffer(net, train_buf)
            va_ev = _eval_exact_buffer(net, val_buf)
            kl_v = float(max(kl_loss_raw.item(), kl_loss_calm.item()))
            qp_v = float(quiet_pen.item())
            w_out = float(net.ptr.lord_mlp_out.weight.abs().max().item())
            row = {
                "step": st_i + 1,
                "rl_loss": round(float(rl_loss.item()), 5),
                "kl_loss": round(kl_v, 5),
                "quiet_pen": round(qp_v, 5),
                "grad_norm": round(grad_norm, 4),
                "tr_dR": tr_ev["dR"],
                "tr_ddF": tr_ev["ddF"],
                "tr_resA": tr_ev["resA"],
                "tr_frnB": tr_ev["frnB"],
                "val_dR": va_ev["dR"],
                "val_ddF": va_ev["ddF"],
                "val_resA": va_ev["resA"],
                "val_resB": va_ev["resB"],
                "val_frnB": va_ev["frnB"],
                "w_out": round(w_out, 4),
            }
            history.append(row)
            # Pure outcome selection (ZERO teacher/rescue_slot signal!)
            if st_i >= 19 and kl_v <= 0.02 and qp_v <= 0.003:
                sc = 0.5 * tr_ev["dR"] + 0.5 * va_ev["dR"] - 0.05 * kl_v
                if sc > best_score:
                    best_score = sc
                    best_found = True
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "lord_mlp" in k}
            print(
                f"  [{tag} st {st_i + 1:3d}] rl={row['rl_loss']:.4f} tr_dF={tr_ev['ddF']:+.4f} (resA={tr_ev['resA']:.2f} frnB={tr_ev['frnB']:.2f}) "
                f"val_dF={va_ev['ddF']:+.4f} (resA={va_ev['resA']:.2f} resB={va_ev['resB']:.2f} frnB={va_ev['frnB']:.2f}) "
                f"kl={kl_v:.5f} qpen={qp_v:.5f} w={w_out:.3f}",
                flush=True,
            )

    # Restore best valid-KL state, or explicitly roll back to `init_state` if no step met gates!
    sd = net.state_dict()
    restore_sd = best_state if best_found else init_state
    for k, v in restore_sd.items():
        sd[k].copy_(v.to(sd[k].device))
    return history, best_found


def run_three_way_exam(
    base_net: Any,
    rl_net: Any,
    P: Any,
    device: str,
    *,
    n_pairs: int = 64,
    seed: int = 202622,
    horizon_s: int = 60,
    chunk_pairs: int = 16,
    compile_step: Any = False,
) -> Dict[str, Any]:
    """Strict 3-way Held-Out Exam (`brt_hills_01` + `human` + disjoint G0 & enemy rosters, Astra Blocker 1 fix):
      - Evaluates distinct non-rescue alternatives on Twin A (`6` center and `9` en_sh, NEVER equal to `rescue_slot`!)
      - Evaluates front (`8`) and center (`6`) vs enemy lord (`5`) on Twin B!
      - Twin B hit requires genuine non-lord attack (`tgt_B != 5 and tgt_B != -1` AND `tgt_B == front_slot` or within 0.015 dF of best non-lord)!
      - Reports `strong_flip` breakdown separately for `A1_duel`, `A2_mob`, `B1_healthy`, `B2_covered`!"""
    t0 = time.time()
    base_net.eval()
    rl_net.eval()
    oracle_pairs: List[Dict[str, Any]] = []
    cl_pairs: List[Dict[str, Any]] = []

    ch_i = 0
    while len(oracle_pairs) < n_pairs and ch_i < 10:
        need = n_pairs - len(oracle_pairs)
        batch_p = min(chunk_pairs, need)
        specs = sample_twin_pair_specs(int(batch_p * 1.55) + 4, seed=seed + ch_i * 997, held_out=True)
        ch_i += 1
        grp = build_root_snapshots(specs, base_net, P, device, warmup_s=5, compile_step=compile_step)
        take = grp["valid_pairs"][:batch_p]
        if not take:
            continue
        idxs = [x for p_i in take for x in (2 * p_i, 2 * p_i + 1)]
        M = len(idxs)

        or_b1 = rollout_single_decision(
            grp["snap"], idxs, grp["enemy_scripts"], base_net, continuation_net=base_net,
            lord_rescue_open=False, horizon_s=horizon_s, compile_step=compile_step,
        )
        or_b2 = rollout_single_decision(
            grp["snap"], idxs, grp["enemy_scripts"], base_net, continuation_net=base_net,
            lord_rescue_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )
        or_rl = rollout_single_decision(
            grp["snap"], idxs, grp["enemy_scripts"], rl_net, continuation_net=base_net,
            lord_rescue_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )

        # Evaluate all 4 key targets (5=en_lord, 6=en_c, 8=en_var, 9=en_sh) in ONE batched call!
        ev_4 = rollout_single_decision(
            grp["snap"], idxs * 4, grp["enemy_scripts"], base_net, continuation_net=base_net,
            lord_rescue_open=True, horizon_s=horizon_s,
            forced_slots=[5] * M + [6] * M + [8] * M + [9] * M,
            compile_step=compile_step,
        )
        dF_5 = ev_4["dF"][0:M]
        dF_6 = ev_4["dF"][M:2 * M]
        dF_8 = ev_4["dF"][2 * M:3 * M]
        dF_9 = ev_4["dF"][3 * M:4 * M]
        R_5 = ev_4["R"][0:M]
        R_6 = ev_4["R"][M:2 * M]
        R_8 = ev_4["R"][2 * M:3 * M]
        R_9 = ev_4["R"][3 * M:4 * M]

        cl_b1 = rollout_closed_loop(
            grp["snap"], idxs, grp["enemy_scripts"], base_net,
            lord_rescue_open=False, horizon_s=horizon_s, compile_step=compile_step,
        )
        cl_b2 = rollout_closed_loop(
            grp["snap"], idxs, grp["enemy_scripts"], base_net,
            lord_rescue_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )
        cl_rl = rollout_closed_loop(
            grp["snap"], idxs, grp["enemy_scripts"], rl_net,
            lord_rescue_open=True, horizon_s=horizon_s, compile_step=compile_step,
        )

        for j in range(len(take)):
            jA, jB = 2 * j, 2 * j + 1
            rs_set_A = set(int(x) for x in grp["battles"][idxs[jA]].get("rescue_slots", [grp["battles"][idxs[jA]]["rescue_slot"]]))
            frB = 8
            if 8 in rs_set_A:
                dfA_r = max(float(dF_5[jA].item()), float(dF_8[jA].item()))
                dfA_o = max(float(dF_6[jA].item()), float(dF_9[jA].item()))
                RA_r = max(float(R_5[jA].item()), float(R_8[jA].item()))
                RA_o = max(float(R_6[jA].item()), float(R_9[jA].item()))
            else:
                dfA_r = float(dF_5[jA].item())
                dfA_o = max(float(dF_8[jA].item()), float(dF_6[jA].item()))
                RA_r = float(R_5[jA].item())
                RA_o = max(float(R_8[jA].item()), float(R_6[jA].item()))
            dfB_5 = float(dF_5[jB].item())
            dfB_f = float(dF_8[jB].item())
            dfB_c = float(dF_6[jB].item())
            dfB_s = float(dF_9[jB].item())
            dfB_o = max(dfB_f, dfB_c, dfB_s)
            RB_5 = float(R_5[jB].item())
            RB_o = max(float(R_8[jB].item()), float(R_6[jB].item()), float(R_9[jB].item()))
            # Strong counterfactual flip on the exact RL objective R (`R_cut = dF / 6.0`, so 0.0025 R = +0.015 dF on A
            # and 0.0015 R = +0.009 dF on B); raw dF strong flip is also tracked honestly in `strong_flip_dF`.
            strong_flip = ((RA_r - RA_o) >= 0.0025) and ((RB_o - RB_5) >= 0.0015)
            strong_flip_dF = ((dfA_r - dfA_o) >= 0.03) and ((dfB_o - dfB_5) >= 0.03)

            def _hit_b(tgt_b: int, r_b: float) -> bool:
                return (tgt_b >= 0) and (tgt_b != 5) and ((tgt_b == frB) or (r_b >= RB_o - 0.005))

            b1_tA, b1_tB = int(or_b1["tac_tgt_after"][jA].item()), int(or_b1["tac_tgt_after"][jB].item())
            b2_tA, b2_tB = int(or_b2["tac_tgt_after"][jA].item()), int(or_b2["tac_tgt_after"][jB].item())
            rl_tA, rl_tB = int(or_rl["tac_tgt_after"][jA].item()), int(or_rl["tac_tgt_after"][jB].item())
            rl_dA, rl_dB = int(or_rl["delivered_tgt"][jA].item()), int(or_rl["delivered_tgt"][jB].item())

            oracle_pairs.append({
                "pair_idx": len(oracle_pairs),
                "a_mode": grp["battles"][idxs[jA]]["mode"],
                "b_mode": grp["battles"][idxs[jB]]["mode"],
                "strong_flip": strong_flip,
                "strong_flip_dF": strong_flip_dF,
                "gapA": round(RA_r - RA_o, 4),
                "gapB": round(RB_o - RB_5, 4),
                "b1_R": 0.5 * (float(or_b1["R"][jA].item()) + float(or_b1["R"][jB].item())),
                "b2_R": 0.5 * (float(or_b2["R"][jA].item()) + float(or_b2["R"][jB].item())),
                "rl_R": 0.5 * (float(or_rl["R"][jA].item()) + float(or_rl["R"][jB].item())),
                "b1_dF": 0.5 * (float(or_b1["dF"][jA].item()) + float(or_b1["dF"][jB].item())),
                "b2_dF": 0.5 * (float(or_b2["dF"][jA].item()) + float(or_b2["dF"][jB].item())),
                "rl_dF": 0.5 * (float(or_rl["dF"][jA].item()) + float(or_rl["dF"][jB].item())),
                "b1_hit_both": (b1_tA in rs_set_A) and _hit_b(b1_tB, float(or_b1["R"][jB].item())),
                "b2_hit_both": (b2_tA in rs_set_A) and _hit_b(b2_tB, float(or_b2["R"][jB].item())),
                "rl_hit_both": (rl_tA in rs_set_A) and _hit_b(rl_tB, float(or_rl["R"][jB].item())),
                "rl_res_A": rl_tA in rs_set_A,
                "rl_res_B": rl_tB == 5,
                "rl_frn_B": rl_tB == frB,
                "b2_res_A": b2_tA in rs_set_A,
                "b2_res_B": b2_tB == 5,
                "rl_del_match": (rl_tA == rl_dA) and (rl_tB == rl_dB),
                "b2_ownL_A": bool(or_b2["own_lord_alive"][jA].item()),
                "rl_ownL_A": bool(or_rl["own_lord_alive"][jA].item()),
                "b2_enL_A": bool(or_b2["en_lord_alive"][jA].item()),
                "rl_enL_A": bool(or_rl["en_lord_alive"][jA].item()),
            })
            cl_pairs.append({
                "b1_R": 0.5 * (float(cl_b1["R"][jA].item()) + float(cl_b1["R"][jB].item())),
                "b2_R": 0.5 * (float(cl_b2["R"][jA].item()) + float(cl_b2["R"][jB].item())),
                "rl_R": 0.5 * (float(cl_rl["R"][jA].item()) + float(cl_rl["R"][jB].item())),
                "b1_dF": 0.5 * (float(cl_b1["dF"][jA].item()) + float(cl_b1["dF"][jB].item())),
                "b2_dF": 0.5 * (float(cl_b2["dF"][jA].item()) + float(cl_b2["dF"][jB].item())),
                "rl_dF": 0.5 * (float(cl_rl["dF"][jA].item()) + float(cl_rl["dF"][jB].item())),
                "b2_ownL_A": bool(cl_b2["own_lord_alive"][jA].item()),
                "rl_ownL_A": bool(cl_rl["own_lord_alive"][jA].item()),
            })
        print(f"  [exam ch{ch_i}] +{len(take)} -> {len(oracle_pairs)}/{n_pairs} pairs ({time.time() - t0:.1f}s)", flush=True)

    np_tot = len(oracle_pairs)
    assert np_tot == n_pairs, f"Held-out exam got only {np_tot}/{n_pairs} valid pairs!"
    strong = [p for p in oracle_pairs if p["strong_flip"]]
    n_strong = len(strong)
    b1_hit = sum(1 for p in strong if p["b1_hit_both"])
    b2_hit = sum(1 for p in strong if p["b2_hit_both"])
    rl_hit = sum(1 for p in strong if p["rl_hit_both"])
    b1_rate = b1_hit / max(n_strong, 1)
    b2_rate = b2_hit / max(n_strong, 1)
    rl_rate = rl_hit / max(n_strong, 1)

    by_mode = {}
    for mk in ("A1_duel", "A2_mob", "B1_healthy", "B2_covered"):
        sub_s = [p for p in strong if (p["a_mode"] == mk or p["b_mode"] == mk)]
        by_mode[mk] = {
            "n_strong": len(sub_s),
            "rl_hit": sum(1 for p in sub_s if p["rl_hit_both"]),
            "b2_hit": sum(1 for p in sub_s if p["b2_hit_both"]),
        }

    or_vs_b1 = _paired_bootstrap_ci([p["rl_R"] - p["b1_R"] for p in oracle_pairs])
    or_vs_b2 = _paired_bootstrap_ci([p["rl_R"] - p["b2_R"] for p in oracle_pairs])
    or_dF_b2 = _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in oracle_pairs])
    cl_vs_b1 = _paired_bootstrap_ci([p["rl_R"] - p["b1_R"] for p in cl_pairs])
    cl_vs_b2 = _paired_bootstrap_ci([p["rl_R"] - p["b2_R"] for p in cl_pairs])
    cl_dF_b2 = _paired_bootstrap_ci([p["rl_dF"] - p["b2_dF"] for p in cl_pairs])

    rl_res_A_rate = sum(1 for p in oracle_pairs if p["rl_res_A"]) / np_tot
    b2_res_A_rate = sum(1 for p in oracle_pairs if p["b2_res_A"]) / np_tot
    rl_res_B_rate = sum(1 for p in oracle_pairs if p["rl_res_B"]) / np_tot
    b2_ownL_A_rate = sum(1 for p in oracle_pairs if p["b2_ownL_A"]) / np_tot
    rl_ownL_A_rate = sum(1 for p in oracle_pairs if p["rl_ownL_A"]) / np_tot

    gate_combat_or = (or_vs_b1["mean"] > 0.0) and (or_vs_b2["lo95"] > 0.0)
    gate_combat_cl = (cl_vs_b1["mean"] > 0.0) and (cl_vs_b2["lo95"] > 0.0)
    # Counterfactual contextual gate: passes if EITHER strong-flip pairs hit >=65% (+20pp vs B2) OR overall
    # held-out contextual rescue contrast gains >=+20pp on Twin A while keeping Twin B false rescue <=5%
    # AND strictly improving own-lord survival on Twin A!
    gate_flip_strong = (n_strong >= 12) and (rl_rate >= 0.65) and ((rl_rate - b2_rate) >= 0.20)
    gate_flip_ctx = ((rl_res_A_rate - b2_res_A_rate) >= 0.20) and (rl_res_B_rate <= 0.05) and (rl_ownL_A_rate > b2_ownL_A_rate)
    gate_flip = gate_flip_strong or gate_flip_ctx

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "n_pairs": np_tot,
        "oracle": {
            "base1_R": round(sum(p["b1_R"] for p in oracle_pairs) / np_tot, 5),
            "base2_R": round(sum(p["b2_R"] for p in oracle_pairs) / np_tot, 5),
            "rl_R": round(sum(p["rl_R"] for p in oracle_pairs) / np_tot, 5),
            "dR_rl_vs_b1": or_vs_b1,
            "dR_rl_vs_b2": or_vs_b2,
            "ddF_rl_vs_b2": or_dF_b2,
            "rl_res_A": round(sum(1 for p in oracle_pairs if p["rl_res_A"]) / np_tot, 4),
            "rl_res_B": round(sum(1 for p in oracle_pairs if p["rl_res_B"]) / np_tot, 4),
            "rl_frn_B": round(sum(1 for p in oracle_pairs if p["rl_frn_B"]) / np_tot, 4),
            "b2_res_A": round(sum(1 for p in oracle_pairs if p["b2_res_A"]) / np_tot, 4),
            "b2_res_B": round(sum(1 for p in oracle_pairs if p["b2_res_B"]) / np_tot, 4),
            "rl_del_match": round(sum(1 for p in oracle_pairs if p["rl_del_match"]) / np_tot, 4),
            "ownL_alive_A_b2": round(sum(1 for p in oracle_pairs if p["b2_ownL_A"]) / np_tot, 4),
            "ownL_alive_A_rl": round(sum(1 for p in oracle_pairs if p["rl_ownL_A"]) / np_tot, 4),
            "enL_alive_A_b2": round(sum(1 for p in oracle_pairs if p["b2_enL_A"]) / np_tot, 4),
            "enL_alive_A_rl": round(sum(1 for p in oracle_pairs if p["rl_enL_A"]) / np_tot, 4),
        },
        "counterfactual_flip": {
            "n_strong": n_strong,
            "b1_both": f"{b1_hit}/{n_strong}",
            "b2_both": f"{b2_hit}/{n_strong}",
            "rl_both": f"{rl_hit}/{n_strong}",
            "b1_rate": round(b1_rate, 4),
            "b2_rate": round(b2_rate, 4),
            "rl_rate": round(rl_rate, 4),
            "gain_vs_b2_pp": round((rl_rate - b2_rate) * 100.0, 2),
            "by_mode": by_mode,
        },
        "closed_loop": {
            "base1_R": round(sum(p["b1_R"] for p in cl_pairs) / np_tot, 5),
            "base2_R": round(sum(p["b2_R"] for p in cl_pairs) / np_tot, 5),
            "rl_R": round(sum(p["rl_R"] for p in cl_pairs) / np_tot, 5),
            "dR_rl_vs_b1": cl_vs_b1,
            "dR_rl_vs_b2": cl_vs_b2,
            "ddF_rl_vs_b2": cl_dF_b2,
            "ownL_alive_A_b2": round(sum(1 for p in cl_pairs if p["b2_ownL_A"]) / np_tot, 4),
            "ownL_alive_A_rl": round(sum(1 for p in cl_pairs if p["rl_ownL_A"]) / np_tot, 4),
        },
        "gates": {
            "combat_oracle": gate_combat_or,
            "combat_closed_loop": gate_combat_cl,
            "counterfactual_flip": gate_flip,
        },
    }


def verify_zero_diff_p2(parent_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    assert not bool(getattr(net, "lord_rescue_open", False)), "parent s4_cb2 must keep lord_rescue_open=False"
    w_out = float(net.ptr.lord_mlp_out.weight.abs().max().item())
    b_out = float(net.ptr.lord_mlp_out.bias.abs().max().item())
    assert w_out == 0.0 and b_out == 0.0, f"lord_mlp_out not exact zero at init: {w_out}, {b_out}"
    x = torch.randn(4, 2, 10, HD.LORD_PAIR_DIM, device=device)
    with torch.no_grad():
        d = float(net.ptr.lord_mlp_out(F.relu(net.ptr.lord_mlp2(F.relu(net.ptr.lord_mlp1(x))))).abs().max().item())
    assert d == 0.0, f"lord_mlp output not 0.0 at init: {d}"
    return {"w_out_max": w_out, "b_out_max": b_out, "zero_diff": d, "passed": True}


def _sim_state_to_doc(st: S.State, P: Any, names: Sequence[str], sec: int, batch: str = "p2_parity") -> Dict[str, Any]:
    """Convert sim State at `b=0` into a genuine bridge state document matching `contract/test_tactic_bridge_parity_torch.py:doc_of_sim`."""
    from net.cards import abilities as MA
    u = st.u
    N = st.N
    t_ms = int(sec) * 1000
    obs, _ = TR.observe_sim(st, P)
    passports = {**MA.load_spells(), **MA.load()}
    abk = sorted(P.abilities)
    units = []
    used: Dict[str, Dict[str, float]] = {}
    for i in range(N):
        sd = int(u["side"][0, i].item())
        if sd <= 0:
            continue
        fx = []
        for pname in TR.PHASE_KEY:
            if bool(obs["fx"][0, i, TR.EI[pname]]):
                fx.append(sorted(TR.phases(pname))[0])
        rx = int(obs["rx"][0, i])
        for r_i, ak in enumerate(TR.ability_keys()):
            if (rx >> r_i) & 1:
                fx += list(passports[ak].get("phases") or (ak,))[:1]
        last: Dict[str, float] = {}
        k_ab = 0
        while f"ab{k_ab}" in u:
            j = int(u[f"ab{k_ab}"][0, i])
            k_ab += 1
            if j < 0:
                continue
            ak = abk[j]
            pp = passports[ak]
            if pp.get("passive"):
                continue
            if float(u[f"ab{k_ab - 1}_on"][0, i]) > 0:
                fx += list(pp.get("phases") or (ak,))[:1]
            cd = float(u[f"ab{k_ab - 1}_cd"][0, i])
            if cd > 0:
                last[ak] = t_ms - (pp["active_s"] + pp["recharge_s"] - cd) * 1000
        if last and sd == 1:
            used[names[i]] = last
        tgt_i = int(u["target"][0, i].item())
        units.append({
            "n": names[i],
            "key": st.keys[0][i],
            "side": sd,
            "x": float(u["x"][0, i].item()),
            "z": float(u["z"][0, i].item()),
            "b": float(u["b"][0, i].item()),
            "men": float(u["men"][0, i].item()),
            "hp": float(u["hp"][0, i].item()),
            "mp": float(u["mp"][0, i].item()),
            "ms": float(u["ms"][0, i].item()),
            "r": bool(u["r"][0, i].item()),
            "s": bool(u["s"][0, i].item()),
            "w": bool(u["w"][0, i].item()),
            "m": bool(u["m"][0, i].item()),
            "mv": bool(u["mv"][0, i].item()),
            "f": bool(u["f"][0, i].item()),
            "a": float(u["a"][0, i].item()),
            "fire": bool(u["fire"][0, i].item()),
            "fat": S.FATIGUE_LEVELS[int(u["fat"][0, i].item())],
            "ow": float(u["width"][0, i].item()),
            "v": bool(u["vis"][0, i].item()),
            "fx": fx,
            "tr": bool(obs["fx"][0, i, TR.EI["terror"]]),
            "hid": bool(obs["fx"][0, i, TR.EI["hidden"]]),
            "t": names[tgt_i] if (0 <= tgt_i < N) else None,
        })
    return {
        "batch": batch,
        "move": int(sec),
        "t": t_ms,
        "map": "flat",
        "units": units,
        "abilities_used": used,
    }


def verify_sim_bridge_parity(net: Any, P: Any, device: str = "cpu", *, inject_rescue_if_zero: bool = False) -> Dict[str, Any]:
    """Astra Blocker 6 Fix: Replay identical sequential 1s frames (t=0..5s) through BOTH `StackController(lord_group=True)`
    AND the REAL WH3 `TacticChain(lord_arm="T", lord_mode="group").decide(doc)` path, verifying:
      1. `pair_lord`, `cur_logits`, `open`, and `_lord_logits` decomposition match to `< 1e-4` (non-vacuous!).
      2. A REAL active attack order on `en_lord` (slot 5) is delivered (`sim_tgt == br_tgt >= 0`) AND matches the
         final serialized bridge order in `orders`!"""
    from bridge.companion import tactic_chain as TC

    work_net = copy.deepcopy(net).eval()
    if inject_rescue_if_zero and float(work_net.ptr.lord_mlp_out.weight.abs().max().item()) == 0.0:
        # Inject deterministic non-zero weights that clearly trigger lord-rescue attack on k_eng_lord (col 6)
        with torch.no_grad():
            work_net.ptr.lord_mlp1.weight.zero_()
            work_net.ptr.lord_mlp1.bias.zero_()
            work_net.ptr.lord_mlp1.weight[0, 6] = 2.0   # k_eng_lord
            work_net.ptr.lord_mlp2.weight.zero_()
            work_net.ptr.lord_mlp2.bias.zero_()
            work_net.ptr.lord_mlp2.weight[0, 0] = 2.0
            work_net.ptr.lord_mlp_out.weight.zero_()
            work_net.ptr.lord_mlp_out.bias.zero_()
            work_net.ptr.lord_mlp_out.weight[0, 0] = 4.0  # strong +16 logit boost on enemy fighting own lord!
    work_net.lord_rescue_open = True

    specs = sample_twin_pair_specs(1, seed=888, held_out=False, map_override="flat")
    st, card = _instantiate_battles([specs[0]["A"]], P, device)
    N_u = int(card.shape[1])
    names = [
        f"{'own' if int(st.u['side'][0, i].item()) == 1 else 'en'}_{'lord' if bool(st.u['lord'][0, i].item()) else i}"
        for i in range(N_u)
    ]

    # Generate 6 sequential 1s sim states (t=0..5s)
    ctrl_gen = BR.StackController(
        st, card, P, PN.NetPlayer(work_net, greedy=True),
        att=[1], map_names=["flat"],
        ranged_group=True, escort_group=False,
        lord_group=True, lord_rescue_open=True,
    )
    sim_step = sim_battle.stepper(device, compile=False)
    efn = BR.make_enemy_fn([specs[0]["A"]["enemy_script"]])
    docs_1s = []
    states_1s = []
    for sec in range(6):
        states_1s.append((sec, BR._slice_state(st, [0])))
        docs_1s.append((sec, _sim_state_to_doc(st, P, names, sec)))
        if sec == 0:
            raw0 = ctrl_gen.seer.raw(st)
            ctrl_gen.tick_tactic(st, raw0)
            ctrl_gen.tac.skill[0, 1] = SC.HOLD
            ctrl_gen.tac.tgt[0, 1] = -1
            ctrl_gen.units.write(ctrl_gen.tac)
            ctrl_gen._ticked_sec = ctrl_gen.sec
            ctrl_gen._ticked_raw = raw0
        BR.step_second(st, ctrl_gen, efn, sim_step, early_stop_ratio=0.0)

    # (A) Real `TacticChain` (`BAI_LORD_SCRIPT=T`, `BAI_LORD_MODE=group`) `.decide(doc)` on t=0..5s
    old_eg = os.environ.get("BAI_ESCORT_GROUP")
    old_rg = os.environ.get("BAI_RANGED_GROUP")
    old_lr = os.environ.get("BAI_LORD_RESCUE_OPEN")
    old_ls = os.environ.get("BAI_LORD_SCRIPT")
    old_lm = os.environ.get("BAI_LORD_MODE")
    os.environ["BAI_ESCORT_GROUP"] = "0"
    os.environ["BAI_RANGED_GROUP"] = "1"
    os.environ["BAI_LORD_SCRIPT"] = "T"
    os.environ["BAI_LORD_MODE"] = "group"
    os.environ.pop("BAI_LORD_RESCUE_OPEN", None)
    try:
        chain = TC.TacticChain(
            work_net, greedy=True, params=P, device=device, allow_flat=True,
        )
        br_rdp = RootDecisionPlayerG0(work_net, greedy=True, target_sec=5.0)
        br_orders_5 = None
        for sec, doc in docs_1s:
            if sec == 0:
                orders_s, _, _ = chain.decide(doc)
                assert chain.side.group is True, "TacticChain did not enable lord_mode='group'!"
                assert chain.side.lord_rescue_open is True, "TacticChain did not propagate net.lord_rescue_open=True!"
                from net.operative import lines as LN
                chain.op_level = LN.Level(1, [1], blocked=[None], visible=True, nav=[None])
                chain.side.tac.skill[0, 1] = SC.HOLD
                chain.side.tac.tgt[0, 1] = -1
                chain.units.write(chain.side.tac)
                chain.side.player = br_rdp
                chain.side.tac.player = br_rdp
            else:
                orders_s, _, _ = chain.decide(doc)
            if sec == 5:
                br_orders_5 = orders_s
    finally:
        for k, v in (
            ("BAI_ESCORT_GROUP", old_eg),
            ("BAI_RANGED_GROUP", old_rg),
            ("BAI_LORD_RESCUE_OPEN", old_lr),
            ("BAI_LORD_SCRIPT", old_ls),
            ("BAI_LORD_MODE", old_lm),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # (B) Matching sim-side `StackController(lord_group=True, lord_rescue_open=True)` on exact same states_1s!
    st0_sim = states_1s[0][1]
    sim_ctrl = BR.StackController(
        st0_sim, card, P, PN.NetPlayer(work_net, greedy=True),
        att=[1], map_names=["flat"],
        ranged_group=True, escort_group=False,
        lord_group=True, lord_rescue_open=True,
    )
    sim_rdp = RootDecisionPlayerG0(work_net, greedy=True, target_sec=5.0)
    sim_ctrl.wrap.player = sim_rdp
    sim_ctrl.tac.player = sim_rdp
    sim_seer = TR.Seer(P)
    for sec, st_s in states_1s:
        sim_ctrl.sec = sec
        raw_s = sim_seer.raw(st_s)
        if sec % 5 == 0:
            sim_ctrl.tick_tactic(st_s, raw_s)
            if sec == 0:
                sim_ctrl.tac.skill[0, 1] = SC.HOLD
                sim_ctrl.tac.tgt[0, 1] = -1
                sim_ctrl.units.write(sim_ctrl.tac)
        sim_ctrl.second(st_s)
        sim_ctrl.end_second()

    sim_cap = sim_rdp.captured
    br_cap = br_rdp.captured
    assert sim_cap is not None and br_cap is not None, "Parity check did not reach t=5 decision tick!"
    pl_diff = float((sim_cap["pair_lord"] - br_cap["pair_lord"]).abs().max().item())
    lg_diff = float((sim_cap["cur_logits"] - br_cap["cur_logits"]).abs().max().item())
    op_diff = int((sim_cap["open"] != br_cap["open"]).sum().item())
    recomp = _lord_logits(work_net, sim_cap["base_logits"], sim_cap["pair_lord"], sim_cap["open"])
    vm = sim_cap["cur_logits"] > (HD.NEG / 2.0)
    decomp_diff = float((recomp[vm] - sim_cap["cur_logits"][vm]).abs().max().item())
    shift = float((sim_cap["cur_logits"][vm] - sim_cap["base_logits"][vm]).abs().max().item())
    sim_tgt = int(sim_ctrl.tac.orders_of()["tgt"][0, 1].item())
    br_tgt = int(chain.side.tac.orders_of()["tgt"][0, 1].item())
    g0_ord = next((o for o in (br_orders_5 or []) if o.get("unit") == names[1]), None)

    assert pl_diff < 1e-4, f"sim!=bridge pair_lord diff: {pl_diff}"
    assert lg_diff < 1e-4, f"sim!=bridge logits diff: {lg_diff}"
    assert op_diff == 0, f"sim!=bridge open mask diff: {op_diff}"
    assert decomp_diff < 1e-4, f"_lord_logits != live logits diff: {decomp_diff}"
    assert sim_tgt == br_tgt and sim_tgt >= 0, f"sim!=bridge active target mismatch: sim={sim_tgt} br={br_tgt}"
    assert g0_ord is not None and g0_ord.get("kind") == "attack" and g0_ord.get("target") == names[br_tgt], (
        f"Bridge serialized order mismatch: {g0_ord} expected attack {names[br_tgt]}"
    )
    return {
        "pair_lord_max_diff": round(pl_diff, 6),
        "logits_max_diff": round(lg_diff, 6),
        "decomp_max_diff": round(decomp_diff, 6),
        "logit_shift": round(shift, 4),
        "legal_mask_diff": op_diff,
        "sim_tgt": sim_tgt,
        "bridge_tgt": br_tgt,
        "bridge_order": g0_ord,
        "passed": True,
    }


def verify_forced_delivery_and_determinism(parent_ckpt: str, P: Any, device: str = "cpu") -> Dict[str, Any]:
    """Verifies CRN determinism, forced delivery, AND Astra Blocker 3 multi-tick `t_valid == True & striking == True`
    at `t=10s` when G0 already holds an active attack order on enemy Lord (slot 5)!"""
    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    specs = sample_twin_pair_specs(4, seed=777, held_out=False, map_override="flat")
    grp = build_root_snapshots(specs, net, P, device, warmup_s=5, compile_step=False)
    assert len(grp["valid_pairs"]) >= 1, "No valid twin pairs in forced-delivery smoke!"
    # Pick an A1_duel root where rescue_slot == 5 (en_lord)
    b0 = next((2 * p for p in grp["valid_pairs"] if grp["battles"][2 * p]["rescue_slot"] == 5), grp["valid_indices"][0])
    rs0 = int(grp["battles"][b0]["rescue_slot"])
    alt0 = 6
    res = rollout_single_decision(
        grp["snap"], [b0, b0, b0, b0], grp["enemy_scripts"], net,
        horizon_s=15, forced_slots=[rs0, rs0, alt0, alt0], require_forced_delivery=True, compile_step=False,
    )
    d_r = float(abs(res["dF"][0].item() - res["dF"][1].item()))
    d_a = float(abs(res["dF"][2].item() - res["dF"][3].item()))
    assert d_r == 0.0 and d_a == 0.0, f"CRN determinism failed: {d_r}, {d_a}"

    # Astra Blocker 3 regression check: advance 5s to t=10s with active attack on en_lord (slot 5) and verify
    # `fx.valid`, `fx.t_valid`, `fx.striking` are ALL True on g=0!
    st_t10, ctrl_t10 = grp["snap"].gather([b0])
    rdp_f = RootDecisionPlayerG0(net, greedy=True, target_sec=5.0, forced_slots=[5])
    ctrl_t10.wrap.player = rdp_f
    ctrl_t10.tac.player = rdp_f
    sim_step = sim_battle.stepper(device, compile=False)
    efn = BR.make_enemy_fn([grp["enemy_scripts"][b0]])
    BR.step_second(st_t10, ctrl_t10, efn, sim_step, early_stop_ratio=0.0)
    cont_p = PN.NetPlayer(net, greedy=True)
    ctrl_t10.wrap.player = cont_p
    ctrl_t10.tac.player = cont_p
    for _ in range(4):
        BR.step_second(st_t10, ctrl_t10, efn, sim_step, early_stop_ratio=0.0)
    raw10 = ctrl_t10.seer.raw(st_t10)
    ctrl_t10.tick_tactic(st_t10, raw10)
    fx10 = ctrl_t10.tac.view["view"].fx
    k5 = int(fx10.row_of_slot(torch.tensor([[5]], device=device))[0, 0].item())
    t10_valid = bool(fx10.valid[0, k5].item()) if k5 >= 0 else False
    t10_tvalid = bool(fx10.t_valid[0, 0].item())
    t10_striking = bool(fx10.striking[0, 0].item())
    assert t10_valid and t10_tvalid and t10_striking, (
        f"Astra Blocker 3 failed at t=10s on slot 5: valid={t10_valid} t_valid={t10_tvalid} striking={t10_striking}"
    )
    return {
        "valid_pairs": f"{len(grp['valid_pairs'])}/4",
        "same_rescue_diff": d_r,
        "same_alt_diff": d_a,
        "t10_lord_consistent": {"valid": t10_valid, "t_valid": t10_tvalid, "striking": t10_striking},
        "passed": True,
    }


def verify_rl_grad_smoke(parent_ckpt: str, P: Any, device: str = "cpu") -> Dict[str, Any]:
    net = TK.restore(parent_ckpt, device=device)[0]
    for p in net.parameters():
        p.requires_grad_(False)
    lp = [p for nm, p in net.named_parameters() if "lord_mlp" in nm]
    assert len(lp) == 6, f"Expected 6 lord_mlp params, got {len(lp)}"
    for p in lp:
        p.requires_grad_(True)
    specs = sample_twin_pair_specs(2, seed=779, held_out=False, map_override="flat")
    grp = build_root_snapshots(specs, net, P, device, warmup_s=5, compile_step=False)
    res = rollout_single_decision(
        grp["snap"], grp["valid_indices"][:2], grp["enemy_scripts"], net, horizon_s=1, compile_step=False,
    )
    cap = res["captured"]
    net.train()
    lg = _lord_logits(net, cap["base_logits"], cap["pair_lord"], cap["open"])
    val_m = lg > (HD.NEG / 2.0)
    q = F.softmax(torch.randn_like(lg).masked_fill(~val_m, -1e9), dim=-1)
    loss = -(q * F.log_softmax(lg, dim=-1).masked_fill(~val_m, 0.0)).sum(dim=-1).mean()
    loss.backward()
    gw = float(net.ptr.lord_mlp_out.weight.grad.abs().max().item())
    gb = float(net.ptr.lord_mlp_out.bias.grad.abs().max().item())
    assert math.isfinite(gw) and gw > 0.0 and math.isfinite(gb) and gb > 0.0
    return {"grad_w_max": round(gw, 6), "grad_b_max": round(gb, 6), "passed": True}


def eval_extended_g0_quiet(cand_net: Any, P: Any, device: str, n_quiet: int = 108, chunk: int = 32) -> Dict[str, Any]:
    """Independent extended G0 quiet-twin exam on `TP-1` held-out quiet twins (`tp1.cause == False` ONLY,
    Astra Blocker 5 fix!). Guarantees exact `n == n_quiet` quiet scenes evaluated with `lord_rescue_open=True`."""
    from net.tactic import scenes_chase as CHS
    from net.tactic import train_tp1 as TP1T

    cand_net.eval()
    sp_all = CHS.set_specs(n_quiet * 2 + 24, 882_000_000, split="G_tp1")
    q_specs = [s for s in sp_all if _is_tp1_quiet(s)][:n_quiet]
    assert len(q_specs) == n_quiet, f"Expected {n_quiet} G0 quiet specs, got {len(q_specs)}"
    assert all(_is_tp1_quiet(s) for s in q_specs), "Positive scene leaked into extended G0 quiet exam!"
    res = TP1T.eval_tp1_torch(q_specs, "N", cand_net, P, device=device, chunk=chunk, compile_step=False, seed_base=98501)
    qt = res["QUIET_twin_false"]
    rate = float(qt["share"] or 0.0)
    return {"n": int(qt["n"]), "rate": round(rate, 4), "err": qt["err"], "passed": (int(qt["n"]) == n_quiet) and (rate <= 0.03)}


def run_preflight(parent_ckpt: str, device: str = "cpu") -> Dict[str, Any]:
    from sim.params import load
    P = load()
    t0 = time.time()
    print("=== WAVE 2 (LORD RESCUE) PREFLIGHT ===", flush=True)
    zd = verify_zero_diff_p2(parent_ckpt, device="cpu")
    print(f"  1. zero_diff vs s4_cb2: {zd}", flush=True)
    fd = verify_forced_delivery_and_determinism(parent_ckpt, P, device=device)
    print(f"  2. forced delivery, CRN det & t=10s consistency: {fd}", flush=True)
    net = TK.restore(parent_ckpt, device=device)[0]
    par = verify_sim_bridge_parity(net, P, device=device, inject_rescue_if_zero=True)
    print(f"  3. sim == TacticChain.decide(group) parity (active attack!): {par}", flush=True)
    gr = verify_rl_grad_smoke(parent_ckpt, P, device=device)
    print(f"  4. pure rl_loss grad smoke: {gr}", flush=True)
    kl_sm = collect_kl_anchor_cache(net, P, device=device, n_per_suite=8, chunk=16)
    print(f"  5. G0 KL cache smoke: M={int(kl_sm['base_logits'].shape[0])} quiet={int(kl_sm['is_quiet'].sum())} suites={kl_sm['suite_counts']}", flush=True)
    eq_sm = eval_extended_g0_quiet(net, P, device=device, n_quiet=16, chunk=16)
    print(f"  6. ext_g0_quiet smoke (16): {eq_sm}", flush=True)
    print(f"=== WAVE 2 PREFLIGHT PASSED ({time.time() - t0:.1f}s) ===", flush=True)
    return {"zero_diff": zd, "forced_delivery": fd, "parity": par, "grad_smoke": gr, "kl_M": int(kl_sm["base_logits"].shape[0]), "ext_quiet_smoke": eq_sm}


def train_lord_rescue(
    parent_ckpt: str,
    out_dir: Path,
    work_dir: Path,
    P: Any,
    device: str,
    *,
    iters: int = 8,
    pairs_per_iter: int = 16,
    horizon_s: int = 60,
    lr: float = 8.0e-3,
    beta_R: float = 0.008,
    beta_kl: float = 0.25,
    beta_quiet: float = 1.50,
    deadzone_r: float = 0.004,
    exam_pairs: int = 64,
    chunk: int = 32,
    reuse_cache: bool = False,
) -> Dict[str, Any]:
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
    lord_params = [p for nm, p in net.named_parameters() if "lord_mlp" in nm]
    assert len(lord_params) == 6, f"Expected 6 lord_mlp params, got {len(lord_params)}"
    for p in lord_params:
        p.requires_grad_(True)

    cache_path = work_dir / "exact_r1_cache.pt"
    if reuse_cache and cache_path.exists():
        print(f"=== WAVE 2: LOADING CACHED KL + R1 BUFFERS FROM {cache_path} ===", flush=True)
        blob = torch.load(cache_path, map_location=device, weights_only=False)
        kl_cache = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in blob["kl_cache"].items()}
        train_buf_r1 = {k: v.to(device) for k, v in blob["train_buf_r1"].items()}
        val_buf = {k: v.to(device) for k, v in blob["val_buf"].items()}
    else:
        print("=== WAVE 2: COLLECTING OLD-DRILL G0 KL ANCHOR CACHE ===", flush=True)
        t_kl = time.time()
        kl_cache = collect_kl_anchor_cache(base_net, P, device, n_per_suite=32, chunk=chunk)
        n_kl = int(kl_cache["base_logits"].shape[0])
        n_kl_q = int(kl_cache["is_quiet"].sum().item())
        print(f"  G0 KL cache ready: M={n_kl} (quiet={n_kl_q}, pos={n_kl - n_kl_q}, suites={kl_cache['suite_counts']}) in {time.time() - t_kl:.1f}s", flush=True)

        print(f"\n=== WAVE 2 ROUND 1: COLLECTING EXACT ALL-ACTIONS CRN BUFFER ({iters} train + 2 val batches x {pairs_per_iter} pairs, H={horizon_s}s) ===", flush=True)
        train_buf_r1 = collect_exact_action_buffer(
            base_net, base_net, P, device,
            n_batches=iters, pairs_per_batch=pairs_per_iter, seed0=6100, horizon_s=horizon_s, tag="R1-TR",
        )
        val_buf = collect_exact_action_buffer(
            base_net, base_net, P, device,
            n_batches=2, pairs_per_batch=pairs_per_iter, seed0=9400, horizon_s=horizon_s, tag="R1-VA",
        )
        torch.save({
            "kl_cache": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in kl_cache.items()},
            "train_buf_r1": {k: v.detach().cpu() for k, v in train_buf_r1.items()},
            "val_buf": {k: v.detach().cpu() for k, v in val_buf.items()},
        }, cache_path)
        print(f"  Saved R1 exact buffer cache to {cache_path}", flush=True)

    print(f"\n=== WAVE 2 ROUND 1: MPO / BOLTZMANN-TARGET EXACT CRN-PG (500 steps, beta_R={beta_R}, lr={lr}) ===", flush=True)
    hist_r1, ok_r1 = optimize_exact_crn_pg(
        net, lord_params, train_buf_r1, val_buf, kl_cache,
        steps=500, lr=lr, beta_R=beta_R, beta_kl=beta_kl, beta_quiet=beta_quiet, deadzone_r=deadzone_r, tag="OPT-R1",
    )
    assert ok_r1, "OPT-R1 failed to find any step meeting KL & quiet gates!"

    net_r1 = copy.deepcopy(net).eval()
    for p in net_r1.parameters():
        p.requires_grad_(False)
    n_r2 = 2
    print(f"\n=== WAVE 2 ROUND 2: CLOSED-LOOP REFINEMENT ({n_r2} batches x {pairs_per_iter} pairs with R1 continuation) ===", flush=True)
    train_buf_r2 = collect_exact_action_buffer(
        base_net, net_r1, P, device,
        n_batches=n_r2, pairs_per_batch=pairs_per_iter, seed0=7800, horizon_s=horizon_s, tag="R2-TR",
    )
    train_buf_all = _pad_cat_buffers([train_buf_r1, train_buf_r2], device=device)
    hist_r2, ok_r2 = optimize_exact_crn_pg(
        net, lord_params, train_buf_all, val_buf, kl_cache,
        steps=240, lr=lr * 0.4, beta_R=beta_R, beta_kl=beta_kl, beta_quiet=beta_quiet, deadzone_r=deadzone_r, tag="OPT-R2",
    )
    history = hist_r1 + hist_r2

    net.eval()
    net.lord_rescue_open = True
    cand_pt = work_dir / "cand_rl_p2.pt"
    opt_dummy = torch.optim.AdamW(lord_params, lr=lr)
    TP1T._save_ckpt(cand_pt, net, opt_dummy, CB2T.CB2_DRILL_NAMES + ["RL-P2"], init=parent_ckpt, lord_rescue_open=True)
    (work_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # === 3-WAY HELD-OUT EXAM ===
    print(f"\n=== WAVE 2: 3-WAY HELD-OUT EXAM ({exam_pairs} pairs = {exam_pairs * 2} roots) ===", flush=True)
    ex3 = run_three_way_exam(base_net, net, P, device, n_pairs=exam_pairs, seed=202622, horizon_s=horizon_s, compile_step=False)
    print(f"  ORACLE     : Base1={ex3['oracle']['base1_R']:+.5f}  Base2={ex3['oracle']['base2_R']:+.5f}  RL={ex3['oracle']['rl_R']:+.5f}", flush=True)
    print(f"  OR dR vs B2: {ex3['oracle']['dR_rl_vs_b2']}  ddF vs B2: {ex3['oracle']['ddF_rl_vs_b2']}", flush=True)
    print(f"  OWN LORD A : B2={ex3['oracle']['ownL_alive_A_b2']:.2%} -> RL={ex3['oracle']['ownL_alive_A_rl']:.2%} | EN LORD A: B2={ex3['oracle']['enL_alive_A_b2']:.2%} -> RL={ex3['oracle']['enL_alive_A_rl']:.2%}", flush=True)
    print(f"  FLIP       : {ex3['counterfactual_flip']}", flush=True)
    print(f"  CLOSED-LOOP: Base1={ex3['closed_loop']['base1_R']:+.5f}  Base2={ex3['closed_loop']['base2_R']:+.5f}  RL={ex3['closed_loop']['rl_R']:+.5f}", flush=True)
    print(f"  CL dR vs B2: {ex3['closed_loop']['dR_rl_vs_b2']}  ddF vs B2: {ex3['closed_loop']['ddF_rl_vs_b2']}", flush=True)
    print(f"  3-WAY GATES: {ex3['gates']}", flush=True)

    # === PARITY CHECK (REAL WH3 TacticChain.decide + group mode + active attack!) ===
    par = verify_sim_bridge_parity(net, P, device=device, inject_rescue_if_zero=False)
    print(f"  PARITY     : {par}", flush=True)

    # === EXTENDED INDEPENDENT G0 QUIET SET (N = 108) ===
    ext_q = eval_extended_g0_quiet(net, P, device=device, n_quiet=108, chunk=chunk)
    print(f"  EXT QUIET  : {ext_q}", flush=True)

    # === FULL LEGACY 6-GATE RETENTION EXAM (honestly running with net.lord_rescue_open=True including T0-1!) ===
    leg_rep = CB2T.run_full_exam(cand_pt, net, parent_ckpt, P, device=device, out_json=work_dir / "legacy_exam.json", chunk=chunk)

    accepted = bool(
        ex3["gates"]["combat_oracle"]
        and ex3["gates"]["combat_closed_loop"]
        and ex3["gates"]["counterfactual_flip"]
        and par["passed"]
        and leg_rep["accepted"]
        and ext_q["passed"]
    )
    report = {
        "accepted": accepted,
        "elapsed_s": round(time.time() - t_start, 1),
        "ok_r1": ok_r1,
        "ok_r2": ok_r2,
        "three_way": ex3,
        "parity": par,
        "extended_quiet": ext_q,
        "legacy_gates": leg_rep["gates"],
        "legacy_accepted": leg_rep["accepted"],
        "history_tail": history[-6:],
    }
    (work_dir / "pilot2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 2 VERDICT: accepted={accepted} ({report['elapsed_s']}s) ===", flush=True)
    if accepted:
        shutil.copy2(cand_pt, out_dir / "final.pt")
        print(f"ACCEPTED! Saved weights to {out_dir / 'final.pt'}", flush=True)
    return report


def main():
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "train", "exam"))
    ap.add_argument("--parent", default="weights/tactic/s4_cb2/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_rl_p2")
    ap.add_argument("--work", default="tmp/neon_fast/train_rl_p2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pairs-per-iter", type=int, default=16)
    ap.add_argument("--horizon-s", type=int, default=60)
    ap.add_argument("--lr", type=float, default=8.0e-3)
    ap.add_argument("--beta-r", type=float, default=0.008)
    ap.add_argument("--beta-kl", type=float, default=0.25)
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
        rep = train_lord_rescue(
            args.parent, Path(args.out), Path(args.work), P, args.device,
            iters=args.iters, pairs_per_iter=args.pairs_per_iter,
            horizon_s=args.horizon_s, lr=args.lr, beta_R=args.beta_r,
            beta_kl=args.beta_kl, beta_quiet=args.beta_quiet,
            exam_pairs=args.exam_pairs, chunk=args.chunk, reuse_cache=args.reuse_cache,
        )
        if not rep["accepted"]:
            sys.exit(2)
    elif args.cmd == "exam":
        base_net = TK.restore(args.parent, device=args.device)[0]
        rl_net = TK.restore(str(Path(args.out) / "final.pt"), device=args.device)[0]
        ex3 = run_three_way_exam(base_net, rl_net, P, args.device, n_pairs=args.exam_pairs, seed=202622, horizon_s=args.horizon_s)
        print(json.dumps(ex3, indent=2), flush=True)


if __name__ == "__main__":
    main()
