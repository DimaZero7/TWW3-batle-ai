"""Full-Battle End-to-End PPO Trainer for TacticNet3 (`s4_rl_p3` -> `s4_rl_p4`) under Frozen Hybrid Operative.

Designed specifically for the Tactic level's 5-second decision cadence (distinct from Operative's 15s PPO):
  - Plays FULL 16v16 / 20v20 battles to completion (`horizon_s=540..600s`) under frozen `Hybrid-Op-v2`
    (`OperativeNet` + `HybridTacticEngine`, 100% shared sim == WH3 bridge path).
  - Freezes `enc.inp` (`card8` unit analysis + squeeze + 30x30 map convs) and trains ALL decision layers
    (`summary`, `council`, `cols`, `subtype`, `own`, `ptr` including `cb_mlp`/`ctx_mlp`/`lord_mlp`/`pos_mlp`/
    `chase_mlp`, and `side`) with compact cached `enc.inp` outputs -> exact `max_dlp == 0.0` replay at ~10x speed.
  - Short-horizon local+terminal credit (`gamma=0.92`, `lam=0.95` on 5s ticks -> ~60-100s window) with explicit
    terminal win/loss reward (`+-1.5` + `1.0 * trade`) so Tactic learns endgame finishing without noisy 120-tick
    variance or forgetting `s4_rl_p3`'s sniper/lord target priority (`beta_kl=0.05` KL anchor to `s4_rl_p3`).
  - Saves standard `tactic_v3` checkpoints via `net.tactic.ckpt.save_v3` ONLY to a new folder (`s4_rl_p4`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.operative import cfg as ocfg
from net.operative import ckpt as OC
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import net as ONN
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import chase as CH
from net.tactic import ckpt as TK
from net.tactic import decide as DC
from net.tactic import heads as TH
from net.tactic import orders as OR
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.unit import decode as Dc
from net.unit import scripts as SC
from net.unit import view as V
BR = OP_T.BR
reissue = OP_T.reissue
from sim import battle as sim_battle
from sim import orders as O
from sim import state as S


def _slice_tensor_or_obj(val: Any, idx: torch.Tensor, R: int, to_cpu: bool = True) -> Any:
    if torch.is_tensor(val):
        t = val[idx] if (val.ndim >= 1 and val.shape[0] == R) else val
        return t.detach().cpu() if to_cpu else t.detach()
    if isinstance(val, dict):
        return {k: _slice_tensor_or_obj(v, idx, R, to_cpu=to_cpu) for k, v in val.items()}
    return val


def _move_obj(val: Any, device: str | torch.device) -> Any:
    if torch.is_tensor(val):
        return val.to(device)
    if isinstance(val, dict):
        return {k: _move_obj(v, device) for k, v in val.items()}
    return val


def _slice_fx(fx: OR.Facts, idx: torch.Tensor, to_cpu: bool = True) -> OR.Facts:
    """Slice an `orders.Facts` object along dim 0 (`idx`) without carrying 30x30 maps or stale caches."""
    R = int(fx.R)
    out = OR.Facts.__new__(OR.Facts)
    for k, v in fx.__dict__.items():
        if k in ("ctx", "_comes"):
            continue
        if k == "R":
            out.R = int(idx.numel())
        elif k == "rr":
            # Only `rows` is read from `fx.rr` during `choose_orders` / `side_feats`
            out.rr = {"rows": _slice_tensor_or_obj(v["rows"], idx, R, to_cpu=to_cpu)} if isinstance(v, dict) and "rows" in v else {}
        else:
            setattr(out, k, _slice_tensor_or_obj(v, idx, R, to_cpu=to_cpu))
    out.ctx = None
    out._comes = None
    return out


def _fx_to_device(fx: OR.Facts, device: str | torch.device) -> OR.Facts:
    out = OR.Facts.__new__(OR.Facts)
    for k, v in fx.__dict__.items():
        if k == "_comes":
            out._comes = None
        else:
            setattr(out, k, _move_obj(v, device))
    return out


def encode_cached(enc, cached: Dict[str, Any]) -> Dict[str, Any]:
    """Bit-for-bit identical replay of `EncoderV2` / `EncoderV3` using cached frozen `enc.inp` outputs."""
    cards_in = cached["o_cards"]
    mask = cached["o_mask"]
    slot = cached["o_slot"]
    map_vec = cached["o_map_vec"]
    numbers = cached["o_numbers"]
    rows = cached["rows"]
    order = cached["order"]
    cols = cached["cols"]
    own = cached["own"]
    g_row = cached["g_row"]
    g_on = cached["g_on"]
    s2 = cached.get("s2")
    is_v3 = hasattr(enc, "side_rows")

    s = enc.summary(torch.cat([map_vec, numbers, order], 1))
    sub = TH.subtype_feats(rows, mask)
    x = cards_in + enc.cols(cols) + TH._apply_subtype(enc.subtype, sub)
    if is_v3 and s2 is not None:
        x = x + enc.side_rows(s2)
    sv = None
    if CH.chase_on():
        sv = CH.strategic_value_from_rows(rows, mask=mask)
        ch_r = CH.chase_row_feats(rows, mask, edge_k=cached.get("edge_k"), sv=sv)
        x = x + enc.chase_row_lin(ch_r)
    if is_v3:
        add = (enc.own(own[..., :TH.OWN]) + enc.own_ap(own[..., TH.OWN:])) * g_on[..., None].float()
    else:
        add = enc.own(own) * g_on[..., None].float()
    x = x.scatter_add(1, g_row[..., None].expand(-1, -1, x.shape[-1]), add)
    x = torch.where(mask[..., None], x, torch.zeros((), device=x.device))
    cards, sm = enc.council(x, s, mask)
    out = {
        "cards": cards, "summary": sm, "mask": mask, "slot": slot,
        "map": None, "own": own, "rows": rows,
    }
    if sv is not None:
        out["sv"] = sv
    if "edge_k" in cached and cached["edge_k"] is not None:
        out["edge_k"] = cached["edge_k"]
    return out


def compute_tactic_lp_and_kl(
    o_cur: Dict[str, Any],
    o_ref: Optional[Dict[str, Any]],
    chosen_k: torch.Tensor,
    chosen_ap: Optional[torch.Tensor],
    chosen_pos: Optional[torch.Tensor],
    head: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-row `(lp [R], n_choices [R], kl_ref [R], ent [R])` across pointer + side + pos_mlp."""
    R, G = head.shape
    dev = head.device
    lp = torch.zeros(R, device=dev)
    n_ch = torch.zeros(R, device=dev)
    kl = torch.zeros(R, device=dev)
    ent = torch.zeros(R, device=dev)

    # 1. OrderPointer: categorical over {null (0), row 0..K-1 (1..K)} on `head`
    lg = o_cur["logits"]  # [R, G, 1+K]
    act_c = torch.where(chosen_k >= 0, chosen_k + 1, torch.zeros_like(chosen_k))  # [R, G]
    # Only units with >= 2 open options (null + >=1 open enemy) carry genuine stochastic choice
    valid_lg = lg > (TH.NEG * 0.5)
    has_choice = head & (valid_lg.sum(-1) >= 2)
    if bool(has_choice.any()):
        lsm = F.log_softmax(lg, dim=-1)
        lp_u = lsm.gather(2, act_c[..., None])[..., 0]
        p_u = lsm.exp()
        ent_u = -(p_u * lsm.clamp(min=-30.0)).sum(-1)
        m = has_choice.float()
        lp = lp + (lp_u * m).sum(1)
        n_ch = n_ch + m.sum(1)
        ent = ent + (ent_u * m).sum(1)
        if o_ref is not None:
            lsm_r = F.log_softmax(o_ref["logits"], dim=-1)
            kl_u = (p_u * (lsm - lsm_r).clamp(-20.0, 20.0)).sum(-1).clamp(min=0.0)
            kl = kl + (kl_u * m).sum(1)

    # 2. SideHead: categorical over {FRONT, LEFT, RIGHT} on chosen attacks (`chosen_k >= 0 & head`)
    if chosen_ap is not None and "side_logits" in o_cur:
        att_m = head & (chosen_k >= 0)
        if bool(att_m.any()):
            sl = o_cur["side_logits"]
            lsm_s = F.log_softmax(sl, dim=-1)
            lp_s = lsm_s.gather(2, chosen_ap.clamp(0, sl.shape[-1] - 1)[..., None])[..., 0]
            p_s = lsm_s.exp()
            ent_s = -(p_s * lsm_s.clamp(min=-30.0)).sum(-1)
            ms = att_m.float()
            lp = lp + (lp_s * ms).sum(1)
            n_ch = n_ch + ms.sum(1)
            ent = ent + (ent_s * ms).sum(1)
            if o_ref is not None and "side_logits" in o_ref:
                lsm_sr = F.log_softmax(o_ref["side_logits"], dim=-1)
                kl_s = (p_s * (lsm_s - lsm_sr).clamp(-20.0, 20.0)).sum(-1).clamp(min=0.0)
                kl = kl + (kl_s * ms).sum(1)

    # 3. MOVE_FRAME pos_mlp: categorical over 5 actions on units with >=2 legal pos actions
    if chosen_pos is not None and "pos_logits" in o_cur and "pos_legal" in o_cur:
        pl = o_cur["pos_legal"]  # [R, G, 5]
        pos_m = pl.sum(-1) >= 2
        if bool(pos_m.any()):
            plg = o_cur["pos_logits"]
            lsm_p = F.log_softmax(plg, dim=-1)
            lp_p = lsm_p.gather(2, chosen_pos.clamp(0, plg.shape[-1] - 1)[..., None])[..., 0]
            p_p = lsm_p.exp()
            ent_p = -(p_p * lsm_p.clamp(min=-30.0)).sum(-1)
            mp = pos_m.float()
            lp = lp + (lp_p * mp).sum(1)
            n_ch = n_ch + mp.sum(1)
            ent = ent + (ent_p * mp).sum(1)
            if o_ref is not None and "pos_logits" in o_ref:
                lsm_pr = F.log_softmax(o_ref["pos_logits"], dim=-1)
                kl_p = (p_p * (lsm_p - lsm_pr).clamp(-20.0, 20.0)).sum(-1).clamp(min=0.0)
                kl = kl + (kl_p * mp).sum(1)

    return lp, n_ch, kl, ent


GCTX_DIM = 12


class TacticValueHead(nn.Module):
    """CTDE (Centralized Training, Decentralized Execution) value head on top of `EncoderV3`'s `summary [R, 128]`
    + 12-dim global battle context (trade, standing fractions, gold HP, attacker/defender, lord status, melee, gap).
    Training-only: `TacticNet3` actor remains 100% decentralized and identical to live WH3."""

    def __init__(self, width: int = 128, gctx_dim: int = GCTX_DIM):
        super().__init__()
        self.g_norm = nn.LayerNorm(gctx_dim)
        self.net = nn.Sequential(
            nn.Linear(width + gctx_dim, 192),
            nn.ReLU(),
            nn.Linear(192, 96),
            nn.ReLU(),
            nn.Linear(96, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, summary: torch.Tensor, gctx: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([summary, self.g_norm(gctx)], dim=-1))[..., 0]


class RecordingNetPlayer(PN.NetPlayer):
    """Drop-in `PN.NetPlayer` that records compact active-row transitions during full battles without altering orders."""

    def __init__(self, net: TH.TacticNet3, v_head: Optional[TacticValueHead], *, greedy: bool = False, record: bool = True):
        super().__init__(net, greedy=greedy)
        self.v_head = v_head
        self.record = bool(record)
        self.value_only: bool = False
        self.tac_bi: Optional[torch.Tensor] = None
        self.cur_step: int = 0
        self.cur_gctx: Optional[torch.Tensor] = None  # [B, 5] global battle context for critic
        self.records: List[Dict[str, Any]] = []
        self.tick_vals: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(self, v):
        fx = v.fx
        fr = v.frames()
        with torch.no_grad():
            is_v3 = hasattr(self.net, "side")
            x_in = TH.net_inputs3(v) if is_v3 else TH.net_inputs(v)
            o_inp = self.net.enc.inp(v.inp)
            cached_full = {
                "o_cards": o_inp["cards"],
                "o_mask": o_inp["mask"],
                "o_slot": o_inp["slot"],
                "o_map_vec": o_inp["map_vec"],
                "o_numbers": o_inp["numbers"],
                "rows": v.inp["rows"],
                "edge_k": v.inp.get("edge_k"),
                "order": v.command,
                "cols": x_in["cols"],
                "own": x_in["own"],
                "g_row": x_in["g_row"],
                "g_on": x_in["g_on"],
                "s2": x_in.get("s2"),
            }
            enc = encode_cached(self.net.enc, cached_full)
            o = TH.choose_orders(enc, fx, self.net.ptr, greedy=self.greedy, side=getattr(self.net, "side", None))

            if self.record and self.tac_bi is not None:
                bi_dev = self.tac_bi[v.idx]
                bi_all = bi_dev.detach().cpu()
                gctx_all = (
                    self.cur_gctx[bi_dev]
                    if self.cur_gctx is not None
                    else torch.zeros((int(fx.R), GCTX_DIM), device=enc["summary"].device)
                )
                val_all = self.v_head(enc["summary"], gctx_all).detach().cpu() if self.v_head is not None else torch.zeros(int(fx.R))
                step_key = int(self.cur_step)
                if step_key in self.tick_vals:
                    pb, pv = self.tick_vals[step_key]
                    self.tick_vals[step_key] = (torch.cat([pb, bi_all], dim=0), torch.cat([pv, val_all], dim=0))
                else:
                    self.tick_vals[step_key] = (bi_all, val_all)

                if not self.value_only:
                    k_ch = o["k"]
                    ap_ch = o.get("approach")
                    # Use raw pre-dedup sampled pos action so PPO optimizes true sampled policy probability!
                    pos_ch = o.get("pos_action_raw", o.get("pos_action"))
                    lp, n_ch, _, ent = compute_tactic_lp_and_kl(o, None, k_ch, ap_ch, pos_ch, o["head"])
                    keep = n_ch > 0.5
                    if bool(keep.any()):
                        idx = torch.where(keep)[0]
                        R = int(fx.R)
                        val = val_all[idx.cpu()]
                        bi_rows = bi_all[idx.cpu()]
                        cached_s = {k: _slice_tensor_or_obj(val_t, idx, R, to_cpu=True) for k, val_t in cached_full.items()}
                        self.records.append({
                            "step": int(self.cur_step),
                            "bi": bi_rows,
                            "gctx": gctx_all[idx].detach().cpu(),
                            "cached": cached_s,
                            "fx": _slice_fx(fx, idx, to_cpu=True),
                            "k": k_ch[idx].detach().cpu(),
                            "ap": None if ap_ch is None else ap_ch[idx].detach().cpu(),
                            "pos": None if pos_ch is None else pos_ch[idx].detach().cpu(),
                            "lp_old": lp[idx].detach().cpu(),
                            "n_ch": n_ch[idx].detach().cpu(),
                            "val_old": val,
                            "ent": float(ent[idx].sum().item()),
                        })

        # Standard NetPlayer output path (100% identical to live WH3!)
        k = o["k"]
        att = k >= 0
        kc = k.clamp(min=0)
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(k), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kc[..., None])[..., 0], v.order["side"])
        skill = OR.fill_default(fx, skill, tgt, self.idle, self.back, command=v.command, side=side)
        cause = PN.pinned(fx, touch=self.touch) & (fx.mt >= 2)
        cause = torch.where(att, torch.where(cause.gather(1, kc), 1, 3), 0)
        self.last_tags = {"cause": cause, "u": torch.full_like(tgt, -1), "cell": PN.cell(fx, tgt)}
        self.last = o
        res = PN._out(v, fr, skill, tgt, side)
        if "pos_action" in o:
            res["pos_action"] = o["pos_action"]
            res["pos_logits"] = o["pos_logits"]
        if "approach" not in o:
            return res
        ap = torch.where(att, o["approach"], torch.zeros_like(o["approach"]))
        side = torch.where(ap > OR.FRONT, ap, side)
        self.last_tags["approach"] = ap
        res["side"] = side
        res["approach"] = ap
        return res


@torch.no_grad()
def play_tactic_batch(
    batch_spec: Dict[str, Any],
    op_net: ONN.OperativeNet,
    tac_net: TH.TacticNet3,
    v_head: Optional[TacticValueHead],
    P,
    device: str,
    *,
    horizon_s: int = 540,
    greedy_tac: bool = False,
    record: bool = True,
    sim_step=None,
    sp_op_net: Optional[ONN.OperativeNet] = None,
    sp_tac_net: Optional[TH.TacticNet3] = None,
    sp_mask: Optional[torch.Tensor] = None,
    win_bonus: float = 1.5,
    stall_s: int = 105,
    stall_pen: float = 0.85,
    twitch_pen: float = 0.004,
    order_pen: float = 0.0015,
    blob_pen: float = 0.0,
    early_lord_pen: float = 0.20,
    fair_timeout: bool = False,
    rel_backbone: Optional[Any] = None,
    rel_mix: float = 0.0,
    widen_shooter_lord_targets: bool = True,
    sp_rel_backbone: Optional[Any] = None,
    sp_rel_mix: float = 0.0,
    sp_widen_shooter_lord_targets: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Run B full battles to completion (`horizon_s`) recording Tactic transitions at every 5s tick."""
    st = batch_spec["st"]
    card = batch_spec["card"]
    destroy = batch_spec["destroy"].clone()
    en_scripts = list(batch_spec["enemy_scripts"])
    nav_list = batch_spec["nav_list"]
    B, N = st.B, st.N
    c = ocfg()
    G = int(c["groups"])
    K = OEN.rows_of(N)
    op_every = int(c["decide_s"])
    tac_every = int(c.get("tactic_decide_s", 5))
    steps = round(1.0 / P.dt)

    st_root = BR._slice_state(st, list(range(B)))
    side_t = torch.ones(B, dtype=torch.long, device=device)
    cmd_t = HR.command_vec(destroy, device)
    seer = TR.Seer(P)
    own_mask = st.u["side"] == 1
    en_mask = st.u["side"] == 2

    engine = HR.HybridTacticEngine(
        B, N, G, device, tac_net, greedy=greedy_tac, nav_list=nav_list, own_side=1,
        widen_shooter_lord_targets=widen_shooter_lord_targets,
    )
    rec_player = RecordingNetPlayer(tac_net, v_head, greedy=greedy_tac, record=record)
    rec_player.tac_bi = engine.tac.bi
    engine.player = rec_player
    engine.tac.player = rec_player

    setup_u = SimpleNamespace(
        st=st, P=P, device=device, own=own_mask, own_side=1,
        shooter=(st.u["range"] > 0) & own_mask, card=card,
    )
    unit_script = SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)
    units = LW.Units(setup_u, unit_script, False, targets=False, still=True, aim=True, own=1)
    units.gate = reissue.Gate(B, N, device)
    _ar0 = units.area
    _ar0["x"] = st.u["x"].clone()
    _ar0["z"] = st.u["z"].clone()
    _ar0["b"] = st.u["b"].clone()
    _ar0["front"] = torch.full((B, N), 40.0, device=device)
    _ar0["depth"] = torch.full((B, N), 40.0, device=device)
    _ar0["on"] = own_mask.clone()

    use_sp = (sp_op_net is not None) and (sp_mask is not None) and bool(sp_mask.any())
    sp_mask_b = sp_mask.bool().to(device) if use_sp else torch.zeros(B, dtype=torch.bool, device=device)
    engine_en = None
    units_en = None
    side2_t = None
    cmd2_t = None
    axes_en = None
    groups_en = None
    seer_en = TR.Seer(P, own=2) if use_sp else None
    if use_sp:
        side2_t = torch.full((B,), 2, dtype=torch.long, device=device)
        cmd2_t = HR.command_vec(~destroy, device)
        engine_en = HR.HybridTacticEngine(
            B, N, G, device, sp_tac_net or tac_net, greedy=True, nav_list=nav_list, own_side=2,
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

    en_fn = BR.make_enemy_fn([s if s != "selfplay" else "human" for s in en_scripts])
    step_fn = sim_step if sim_step is not None else sim_battle.stepper(device, compile=False)

    axes = None
    groups = GR.Groups.empty(B, N, G, device)
    prev_trade = torch.zeros(B, device=device)
    term_paid = torch.zeros(B, dtype=torch.bool, device=device)
    lord_lost_paid = torch.zeros(B, dtype=torch.bool, device=device)
    stalled = torch.zeros(B, dtype=torch.bool, device=device)
    # Frozen per-battle terminal snapshots captured ONCE at first terminal second (irreversible, zero cross-contamination!)
    term_seen = torch.zeros(B, dtype=torch.bool, device=device)
    term_win_seen = torch.zeros(B, dtype=torch.bool, device=device)
    term_loss_seen = torch.zeros(B, dtype=torch.bool, device=device)
    term_stall_seen = torch.zeros(B, dtype=torch.bool, device=device)
    term_trade_seen = torch.zeros(B, device=device)
    term_win = torch.zeros(B, dtype=torch.bool, device=device)
    term_loss = torch.zeros(B, dtype=torch.bool, device=device)
    term_stall = torch.zeros(B, dtype=torch.bool, device=device)
    term_trade = torch.zeros(B, device=device)
    term_bon = torch.zeros(B, device=device)
    last_hp = OP_T._army_hp_sum(st)
    last_dmg_sec = torch.zeros(B, device=device)
    had_contact = torch.zeros(B, dtype=torch.bool, device=device)
    op_step_idx = 0

    max_tac_steps = (horizon_s + tac_every - 1) // tac_every
    step_rew = torch.zeros((max_tac_steps, B), device=device)
    step_done = torch.zeros((max_tac_steps, B), dtype=torch.bool, device=device)
    step_valid = torch.zeros((max_tac_steps, B), dtype=torch.bool, device=device)
    tac_t = -1
    sh_ov_sum = 0.0
    sh_ov_n = 0
    blob_sum = 0.0
    orders_given = 0
    prev_gate_sent = torch.zeros((B, N), device=device)
    prev_tgt = torch.full((B, N), -1, dtype=torch.long, device=device)
    switches_tot = 0.0
    flank_att_n = 0
    total_att_n = 0
    hf_zero = torch.zeros((B, N), dtype=torch.bool, device=device)

    for sec in range(horizon_s):
        fin_now, win_now, loss_now = OP_T._battle_done_and_winner(st)
        if stall_s > 0 and sec % tac_every == 0 and sec > 0:
            cur_hp = OP_T._army_hp_sum(st)
            dmg_ok = (last_hp - cur_hp) >= 0.004
            last_hp = torch.where(dmg_ok, cur_hp, last_hp)
            last_dmg_sec = torch.where(dmg_ok, torch.full_like(last_dmg_sec, float(sec)), last_dmg_sec)
            if sec >= max(180, int(stall_s)):
                # Allow 180s for slow marching armies to close initial 360m gap; after damage begins, enforce `stall_s`!
                st_lim = torch.where(last_dmg_sec > 0.5, torch.full_like(last_dmg_sec, float(stall_s)),
                                     torch.full_like(last_dmg_sec, float(max(180, int(stall_s)))))
                stalled = stalled | ((~fin_now) & (~term_seen) & (~stalled) & ((float(sec) - last_dmg_sec) >= st_lim))
        newly_term = (fin_now | stalled) & ~term_seen
        if bool(newly_term.any()):
            tr_latch = BR.trade_score(st, st_root)
            is_st_n = stalled & ~fin_now
            term_seen = term_seen | newly_term
            term_win_seen = torch.where(newly_term, win_now & ~is_st_n, term_win_seen)
            term_loss_seen = torch.where(newly_term, loss_now & ~is_st_n, term_loss_seen)
            term_stall_seen = torch.where(newly_term, is_st_n, term_stall_seen)
            term_trade_seen = torch.where(newly_term, tr_latch, term_trade_seen)
        done_eff = term_seen
        if bool(done_eff.all()):
            break
        raw_t = seer.raw(st)
        raw2_t = seer_en.raw(st) if use_sp else raw_t
        if axes is None:
            axes = FR.Axes.of(raw_t, side_t, st.bounds)
            groups = HR.strategist_to_groups(raw_t, card, G, 1, destroy, plan_dicts=batch_spec.get("plans"))
            engine.apply_operative(groups, groups.on.clone(), torch.zeros_like(groups.on), raw_t, card=card)
            if use_sp:
                axes_en = FR.Axes.of(raw2_t, side2_t, st.bounds)
                groups_en = HR.strategist_to_groups(raw2_t, card, G, 2, ~destroy)
                engine_en.apply_operative(
                    groups_en, groups_en.on & sp_mask_b[:, None], torch.zeros_like(groups_en.on), raw2_t, card=card,
                )

        own_m = (raw_t[..., TR.I["side"]].round().long() == 1) & (raw_t[..., TR.I["alive"]] > 0) & (raw_t[..., TR.I["m"]] > 0)
        had_contact = had_contact | (own_m.any(dim=1) & ~done_eff)

        if sec % op_every == 0:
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
            o, _ = op_net(inp, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                          max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord)
            new = o["new"]
            live = ~done_eff & ctx.own.any(1)
            new.age = torch.where(new.on, new.age + op_every, new.age)
            engine.apply_operative(new, o["task"] & live[:, None], o["moved"], raw_t, card=card, prev_groups=groups, bounds=st.bounds)
            groups = new

            if use_sp:
                groups_en.drop_dead(raw2_t)
                inp2 = OIN.build(raw2_t, card, side2_t, axes_en, groups_en, cmd2_t, bounds=st.bounds, K=K)
                if sp_rel_backbone is not None:
                    inp2["rel_h"] = sp_rel_backbone(raw2_t, card, side2_t, axes=axes_en, bounds=st.bounds)["h"]
                    inp2["rel_mix"] = float(sp_rel_mix)
                ctx2 = ONN.ctx_of(inp2, raw2_t, axes_en, groups_en)
                o2, _ = sp_op_net(inp2, ctx2, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                                  max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord)
                new2 = o2["new"]
                live2 = ~done_eff & sp_mask_b & ctx2.own.any(1)
                new2.age = torch.where(new2.on, new2.age + op_every, new2.age)
                engine_en.apply_operative(new2, o2["task"] & live2[:, None], o2["moved"], raw2_t, card=card, prev_groups=groups_en, bounds=st.bounds)
                groups_en = new2

        if sec % tac_every == 0:
            if tac_t >= 0:
                cur_trade = BR.trade_score(st, st_root)
                eff_trade = torch.where(term_seen, term_trade_seen, cur_trade)
                d_tr = eff_trade - prev_trade
                prev_trade = eff_trade
                live_prev = step_valid[tac_t] & ~term_paid
                live_pen = live_prev & ~term_seen
                sh_ov = OP_T._shooter_overlap(raw_t, card, dist_m=20.0)
                m_blob = OP_T._melee_blob_score(raw_t, card, own_side=1, dist_m=18.0)
                sh_ov_sum += float((sh_ov * live_pen.float()).sum().item())
                blob_sum += float((m_blob * live_pen.float()).sum().item())
                sh_ov_n += int(live_pen.sum().item())

                # Anti-AI-god human-feel check: count target flips on STILL-STANDING previous targets + excess 5s order spam
                cur_tgt = units.prio  # [B, N]
                en_alive_st = (raw_t[..., TR.I["alive"]] > 0) & ~(raw_t[..., TR.I["r"]] > 0) & ~(raw_t[..., TR.I["s"]] > 0)
                prev_ok = prev_tgt >= 0
                prev_still_up = en_alive_st.gather(1, prev_tgt.clamp(min=0)) & prev_ok
                flipped = own_mask & prev_still_up & (cur_tgt >= 0) & (cur_tgt != prev_tgt)
                sw_5s = flipped.float().sum(1)
                switches_tot += float((sw_5s * live_pen.float()).sum().item())
                prev_tgt = torch.where(own_mask, cur_tgt, prev_tgt)

                # Anti-AI-god human-feel check: true NEW gate-sent orders (delta of `units.gate.sent`, 0 on steady ATTACK!)
                sent_now = units.gate.sent.clone()
                new_ord_5s = ((sent_now - prev_gate_sent).clamp(min=0.0) * own_mask.float()).sum(1)
                prev_gate_sent = sent_now
                ord_excess = (new_ord_5s - 4.0).clamp(min=0.0)

                # Real Total War early-Lord-loss penalty (one-time when Lord routs/dies while >= 40% non-lord stand)
                is_lord_u = (card[..., OP_T.TS.LORD_CARD] > 0.5)
                own_st_u = (raw_t[..., TR.I["alive"]] > 0) & ~(raw_t[..., TR.I["r"]] > 0) & ~(raw_t[..., TR.I["s"]] > 0) & own_mask
                has_own_lord = (own_mask & is_lord_u).any(dim=1)
                lord_up_now = (own_st_u & is_lord_u).any(dim=1)
                nl_tot = (own_mask & ~is_lord_u).float().sum(dim=1).clamp(min=1.0)
                nl_frac = (own_st_u & ~is_lord_u).float().sum(dim=1) / nl_tot
                just_lord_lost = live_pen & has_own_lord & (~lord_up_now) & (~lord_lost_paid) & (nl_frac >= 0.40)
                lord_lost_paid = lord_lost_paid | just_lord_lost

                r_s = (
                    live_prev.float() * (1.0 * d_tr)
                    - live_pen.float() * (
                        float(twitch_pen) * sw_5s
                        + float(order_pen) * ord_excess
                        + float(blob_pen) * m_blob.clamp(max=4.0)
                    )
                    - float(early_lord_pen) * just_lord_lost.float()
                )

                just_fin = done_eff & ~term_paid
                if bool(just_fin.any()):
                    is_st_j = term_stall_seen
                    is_att_b = (st.attacker == 1)
                    term_win = torch.where(just_fin, term_win_seen, term_win)
                    term_loss = torch.where(just_fin, term_loss_seen | (is_st_j & is_att_b), term_loss)
                    term_stall = torch.where(just_fin, is_st_j, term_stall)
                    term_trade = torch.where(just_fin, term_trade_seen, term_trade)
                    t_bon = OP_T._terminal_bonus(term_win_seen, term_loss_seen, is_st_j, torch.zeros_like(is_st_j), is_att_b, win_bonus, stall_pen)
                    term_bon = torch.where(just_fin, t_bon, term_bon)
                    # Trade is already paid 1.0x telescopically via sum(d_tr) — never triple-count trade over army rout!
                    r_s = r_s + just_fin.float() * t_bon
                    term_paid = term_paid | just_fin
                step_rew[tac_t] = r_s
                step_done[tac_t] = step_valid[tac_t] & done_eff

            tac_t += 1
            step_valid[tac_t] = ~done_eff
            rec_player.cur_step = tac_t
            if record:
                battle_limit_s = max(float(horizon_s), 900.0)
                stand_u = (raw_t[..., TR.I["alive"]] > 0) & ~(raw_t[..., TR.I["r"]] > 0) & ~(raw_t[..., TR.I["s"]] > 0)
                own_f = (stand_u & own_mask).float().sum(1) / own_mask.float().sum(1).clamp(min=1.0)
                en_f = (stand_u & en_mask).float().sum(1) / en_mask.float().sum(1).clamp(min=1.0)
                sh_m = OP_T.SG.is_missile_infantry(card) & own_mask
                sh_f = (stand_u & sh_m).float().sum(1) / sh_m.float().sum(1).clamp(min=1.0)
                t_f = torch.full((B,), max(0.0, 1.0 - float(sec) / battle_limit_s), device=device)
                is_att_f = (st.attacker == 1).float()
                u_st = st.u
                cost_u = u_st["cost"].float()
                al_u = (u_st["men"] > 0) & ~u_st["gone"]
                hp_u = u_st["hp"].clamp(0.0, 1.0) * al_u.float()
                g1_c = (cost_u * own_mask.float()).sum(1).clamp(min=1e-6)
                g2_c = (cost_u * en_mask.float()).sum(1).clamp(min=1e-6)
                own_hp_g = (cost_u * hp_u * own_mask.float()).sum(1) / g1_c
                en_hp_g = (cost_u * hp_u * en_mask.float()).sum(1) / g2_c
                is_lord_c = (card[..., OP_T.TS.LORD_CARD] > 0.5)
                own_l_up = (stand_u & own_mask & is_lord_c).any(dim=1).float()
                en_l_up = (stand_u & en_mask & is_lord_c).any(dim=1).float()
                mel_f = (stand_u & own_mask & (raw_t[..., TR.I["m"]] > 0)).float().sum(1) / own_mask.float().sum(1).clamp(min=1.0)
                gap_n = (OP_T._min_front_gap(raw_t).clamp(0.0, 400.0) / 400.0)
                rec_player.cur_gctx = torch.stack(
                    [prev_trade, own_f, en_f, sh_f, t_f, is_att_f, own_hp_g, en_hp_g, own_l_up, en_l_up, mel_f, gap_n],
                    dim=-1,
                )
            engine.tick_tactic(raw_t, card, st.bounds, now=float(sec), sim=st)
            if rec_player.last is not None and "approach" in rec_player.last:
                k_l = rec_player.last["k"]
                ap_l = rec_player.last["approach"]
                att_m = (k_l >= 0) & rec_player.last["head"]
                total_att_n += int(att_m.sum().item())
                flank_att_n += int((att_m & (ap_l > OR.FRONT)).sum().item())
            units.write(engine.tac)
            if use_sp:
                engine_en.tick_tactic(raw2_t, card, st.bounds, now=float(sec), sim=st)
                units_en.write(engine_en.tac)

        # 1-second unit script step (exact parity with play_hybrid_batch & WH3!)
        raw_u = raw_t[..., :TR.BASE]
        ar = {k: units.area[k] for k in ("x", "z", "b", "front", "depth")}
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

        o_step = O.merge(out_o, en_o, en_mask)
        if o_step.hold_fire is None:
            o_step = O.Orders(
                o_step.kind, o_step.x, o_step.z, o_step.target, o_step.run,
                o_step.ability, o_step.cast_target, o_step.face, o_step.width,
                hold_fire=hf_zero,
            )
        keep_mask = own_mask | (en_mask & sp_mask_b[:, None])
        for s_i in range(steps):
            step_fn(st, o_step, P)
            if s_i + 1 < steps:
                o_step = O.Orders(
                    torch.where(keep_mask, torch.full_like(o_step.kind, O.KEEP), o_step.kind),
                    o_step.x, o_step.z, o_step.target, o_step.run, o_step.ability, o_step.cast_target, o_step.face, o_step.width,
                    hold_fire=o_step.hold_fire,
                )

    # Final interval reward (IDENTICAL formula to mid-rollout intervals!) + frozen terminal snapshots
    fin_end, win_end, loss_end = OP_T._battle_done_and_winner(st)
    cur_trade = BR.trade_score(st, st_root)
    newly_end = (fin_end | stalled) & ~term_seen
    if bool(newly_end.any()):
        is_st_ne = stalled & ~fin_end
        term_seen = term_seen | newly_end
        term_win_seen = torch.where(newly_end, win_end & ~is_st_ne, term_win_seen)
        term_loss_seen = torch.where(newly_end, loss_end & ~is_st_ne, term_loss_seen)
        term_stall_seen = torch.where(newly_end, is_st_ne, term_stall_seen)
        term_trade_seen = torch.where(newly_end, cur_trade, term_trade_seen)
    done_end = term_seen
    raw_end = seer.raw(st)
    is_timeout_h = (int(horizon_s) >= 900)
    if tac_t >= 0:
        eff_trade_e = torch.where(term_seen, term_trade_seen, cur_trade)
        d_tr = eff_trade_e - prev_trade
        live_last = step_valid[tac_t] & ~term_paid
        m_blob_e = OP_T._melee_blob_score(raw_end, card, own_side=1, dist_m=18.0)
        cur_tgt_e = units.prio
        en_up_e = (raw_end[..., TR.I["alive"]] > 0) & ~(raw_end[..., TR.I["r"]] > 0) & ~(raw_end[..., TR.I["s"]] > 0)
        prev_up_e = en_up_e.gather(1, prev_tgt.clamp(min=0)) & (prev_tgt >= 0)
        sw_end = (own_mask & prev_up_e & (cur_tgt_e >= 0) & (cur_tgt_e != prev_tgt)).float().sum(1)
        new_ord_end = ((units.gate.sent - prev_gate_sent).clamp(min=0.0) * own_mask.float()).sum(1)
        ord_ex_end = (new_ord_end - 4.0).clamp(min=0.0)
        is_lord_e = (card[..., OP_T.TS.LORD_CARD] > 0.5)
        own_st_e = (raw_end[..., TR.I["alive"]] > 0) & ~(raw_end[..., TR.I["r"]] > 0) & ~(raw_end[..., TR.I["s"]] > 0) & own_mask
        has_own_l_e = (own_mask & is_lord_e).any(dim=1)
        lord_up_e = (own_st_e & is_lord_e).any(dim=1)
        nl_tot_e = (own_mask & ~is_lord_e).float().sum(dim=1).clamp(min=1.0)
        nl_frac_e = (own_st_e & ~is_lord_e).float().sum(dim=1) / nl_tot_e
        just_lord_e = live_last & has_own_l_e & (~lord_up_e) & (~lord_lost_paid) & (nl_frac_e >= 0.40)
        lord_lost_paid = lord_lost_paid | just_lord_e
        r_last = live_last.float() * (
            1.0 * d_tr
            - float(twitch_pen) * sw_end
            - float(order_pen) * ord_ex_end
            - float(blob_pen) * m_blob_e.clamp(max=4.0)
        ) - float(early_lord_pen) * just_lord_e.float()
        is_att_b = (st.attacker == 1)
        timeout_end = (torch.full((B,), is_timeout_h, dtype=torch.bool, device=device)) & (~term_paid) & (~done_end)
        just_fin = (done_end | timeout_end) & ~term_paid
        if bool(just_fin.any()):
            is_st_e = term_stall_seen
            is_to_e = timeout_end & ~done_end
            w_e = term_win_seen
            l_e = term_loss_seen
            if fair_timeout:
                # Fair VH exam rules: NO draws rewarded; timeout of ANY side pays -0.5 and does NOT count as win!
                to_win = torch.zeros_like(is_to_e)
                to_loss = torch.zeros_like(is_to_e)
                t_bon = OP_T._terminal_bonus(w_e, l_e, is_st_e, torch.zeros_like(is_to_e), is_att_b, win_bonus, stall_pen)
                t_bon = torch.where(is_to_e, torch.full_like(t_bon, -0.5), t_bon)
            else:
                to_win = is_to_e & (~is_att_b)
                to_loss = is_to_e & is_att_b
                t_bon = OP_T._terminal_bonus(w_e, l_e, is_st_e, is_to_e, is_att_b, win_bonus, stall_pen)
            term_win = torch.where(just_fin, w_e | to_win, term_win)
            term_loss = torch.where(just_fin, l_e | to_loss | (is_st_e & is_att_b), term_loss)
            term_stall = torch.where(just_fin, is_st_e, term_stall)
            term_trade = torch.where(just_fin, eff_trade_e, term_trade)
            term_bon = torch.where(just_fin, t_bon, term_bon)
            r_last = r_last + just_fin.float() * t_bon
            term_paid = term_paid | just_fin
        step_rew[tac_t] = r_last
        step_done[tac_t] = step_valid[tac_t] & (done_end | timeout_end)
        # Compute true post-transition V(s_T) for truncated (`~done`) battles so GAE bootstraps from s_T, not s_{T-1}!
        if record and v_head is not None and bool((step_valid[tac_t] & ~step_done[tac_t]).any()):
            if horizon_s % op_every == 0:
                destroy, esc_e = HR.maybe_escalate_attacker(st.attacker, raw_end, destroy, horizon_s, own_side=1)
                if esc_e:
                    cmd_t = HR.command_vec(destroy, device)
                groups.drop_dead(raw_end)
                inp_e = OIN.build(raw_end, card, side_t, axes, groups, cmd_t, bounds=st.bounds, K=K)
                if rel_backbone is not None:
                    inp_e["rel_h"] = rel_backbone(raw_end, card, side_t, axes=axes, bounds=st.bounds)["h"]
                    inp_e["rel_mix"] = float(rel_mix)
                ctx_e = ONN.ctx_of(inp_e, raw_end, axes, groups)
                g_ord_e = HR.cyclic_g_order(op_step_idx, G)
                op_step_idx += 1
                o_e, _ = op_net(inp_e, ctx_e, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN,
                                max_changes=HR.HYBRID_MAX_CHANGES, g_order=g_ord_e)
                new_e = o_e["new"]
                live_e = ~done_end & ctx_e.own.any(1)
                new_e.age = torch.where(new_e.on, new_e.age + op_every, new_e.age)
                engine.apply_operative(new_e, o_e["task"] & live_e[:, None], o_e["moved"], raw_end, card=card, prev_groups=groups, bounds=st.bounds)
                groups = new_e
            battle_limit_s = max(float(horizon_s), 900.0)
            stand_e = (raw_end[..., TR.I["alive"]] > 0) & ~(raw_end[..., TR.I["r"]] > 0) & ~(raw_end[..., TR.I["s"]] > 0)
            own_fe = (stand_e & own_mask).float().sum(1) / own_mask.float().sum(1).clamp(min=1.0)
            en_fe = (stand_e & en_mask).float().sum(1) / en_mask.float().sum(1).clamp(min=1.0)
            sh_me = OP_T.SG.is_missile_infantry(card) & own_mask
            sh_fe = (stand_e & sh_me).float().sum(1) / sh_me.float().sum(1).clamp(min=1.0)
            t_fe = torch.full((B,), max(0.0, 1.0 - float(horizon_s) / battle_limit_s), device=device)
            is_att_fe = (st.attacker == 1).float()
            u_se = st.u
            cost_ue = u_se["cost"].float()
            al_ue = (u_se["men"] > 0) & ~u_se["gone"]
            hp_ue = u_se["hp"].clamp(0.0, 1.0) * al_ue.float()
            g1_ce = (cost_ue * own_mask.float()).sum(1).clamp(min=1e-6)
            g2_ce = (cost_ue * en_mask.float()).sum(1).clamp(min=1e-6)
            own_hp_ge = (cost_ue * hp_ue * own_mask.float()).sum(1) / g1_ce
            en_hp_ge = (cost_ue * hp_ue * en_mask.float()).sum(1) / g2_ce
            is_lord_ce = (card[..., OP_T.TS.LORD_CARD] > 0.5)
            own_l_upe = (stand_e & own_mask & is_lord_ce).any(dim=1).float()
            en_l_upe = (stand_e & en_mask & is_lord_ce).any(dim=1).float()
            mel_fe = (stand_e & own_mask & (raw_end[..., TR.I["m"]] > 0)).float().sum(1) / own_mask.float().sum(1).clamp(min=1.0)
            gap_ne = (OP_T._min_front_gap(raw_end).clamp(0.0, 400.0) / 400.0)
            rec_player.cur_step = tac_t + 1
            rec_player.cur_gctx = torch.stack(
                [cur_trade, own_fe, en_fe, sh_fe, t_fe, is_att_fe, own_hp_ge, en_hp_ge, own_l_upe, en_l_upe, mel_fe, gap_ne],
                dim=-1,
            )
            rec_player.value_only = True
            engine.tick_tactic(raw_end, card, st.bounds, now=float(horizon_s), sim=st)
            rec_player.value_only = False

    # Use frozen snapshots for every battle that terminated (win/loss/stall/timeout); live state for truncated rollouts!
    final_win = torch.where(term_paid, term_win, term_win_seen)
    final_loss = torch.where(term_paid, term_loss, term_loss_seen)
    final_stall = torch.where(term_paid, term_stall, term_stall_seen)
    final_done = term_seen & ~final_stall
    final_timeout = (torch.full((B,), is_timeout_h, dtype=torch.bool, device=device)) & (~term_seen)
    final_trade = torch.where(term_paid, term_trade, torch.where(term_seen, term_trade_seen, cur_trade))
    final_bon = torch.where(term_paid, term_bon, torch.zeros_like(term_bon))

    T_eff = tac_t + 1
    by_opp: Dict[str, Dict[str, Any]] = {}
    for bi in range(B):
        onm = en_scripts[bi]
        a = by_opp.setdefault(onm, {"n": 0, "trade": 0.0, "win": 0.0, "loss": 0.0, "stall": 0.0, "done": 0.0, "contact": 0.0})
        a["n"] += 1
        a["trade"] += float(final_trade[bi].item())
        a["win"] += float(final_win[bi].item())
        a["loss"] += float(final_loss[bi].item())
        a["stall"] += float(final_stall[bi].item())
        a["done"] += float(final_done[bi].item())
        a["contact"] += float(had_contact[bi].item())
    for onm, a in by_opp.items():
        nn_c = max(a["n"], 1)
        a["trade"] = round(a["trade"] / nn_c, 4)
        a["win"] = round(a["win"] / nn_c, 3)
        a["loss"] = round(a["loss"] / nn_c, 3)
        a["stall"] = round(a["stall"] / nn_c, 3)
        a["done"] = round(a["done"] / nn_c, 3)
        a["contact"] = round(a["contact"] / nn_c, 3)

    live_min = max((sh_ov_n * float(tac_every)) / 60.0, 1e-3)
    stats = {
        "battles": B,
        "trade_mean": round(float(final_trade.mean().item()), 4),
        "win_rate": round(float(final_win.float().mean().item()), 3),
        "true_win_rate": round(float((final_win & ~final_timeout).float().mean().item()), 3),
        "loss_rate": round(float(final_loss.float().mean().item()), 3),
        "done_rate": round(float(final_done.float().mean().item()), 3),
        "timeout_rate": round(float(final_timeout.float().mean().item()), 3),
        "stall_rate": round(float(final_stall.float().mean().item()), 3),
        "contact_rate": round(float(had_contact.float().mean().item()), 3),
        "sh_overlap": round(sh_ov_sum / max(sh_ov_n, 1), 3),
        "melee_blob": round(blob_sum / max(sh_ov_n, 1), 3),
        "switches_per_min": round(switches_tot / live_min, 2),
        "orders_per_unit_min": round(float(units.gate.per_minute(own_mask).mean().item()), 2),
        "flank_rate": round(flank_att_n / max(total_att_n, 1), 3),
        "rec_ticks": len(rec_player.records),
        "rec_rows": sum(int(r["bi"].numel()) for r in rec_player.records),
        "by_opp": by_opp,
        "_term_win": final_win.float().cpu().numpy(),
        "_term_loss": final_loss.float().cpu().numpy(),
        "_term_stall": final_stall.float().cpu().numpy(),
        "_term_trade": final_trade.float().cpu().numpy(),
        "_term_bon": final_bon.float().cpu().numpy(),
    }
    if not record:
        return None, stats

    traj = {
        "records": rec_player.records,
        "tick_vals": rec_player.tick_vals,
        "step_rew": step_rew[:T_eff].cpu(),
        "step_done": step_done[:T_eff].cpu(),
        "step_valid": step_valid[:T_eff].cpu(),
        "B": B,
        "T": T_eff,
    }
    return traj, stats


def compute_battle_gae(traj: Dict[str, Any], gamma: float = 0.99, lam: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-(step, battle) GAE `(adv [T, B], ret [T, B])` using ALL live-tick values + proper bootstrap on ~done[-1]."""
    T_eff, B = int(traj["T"]), int(traj["B"])
    rew = traj["step_rew"]
    done = traj["step_done"]
    valid = traj["step_valid"]

    val_sum = torch.zeros((T_eff, B))
    val_cnt = torch.zeros((T_eff, B))
    tick_vals = traj.get("tick_vals") or {}
    for t, (bi, v_all) in tick_vals.items():
        if 0 <= int(t) < T_eff:
            val_sum[int(t)].index_add_(0, bi.long(), v_all.float())
            val_cnt[int(t)].index_add_(0, bi.long(), torch.ones_like(v_all.float()))
    val = torch.where(val_cnt > 0, val_sum / val_cnt.clamp(min=1.0), torch.zeros_like(val_sum))
    # Carry forward last observed critic estimate on live ticks where no group queried the critic (`val_cnt == 0`)
    # so missing-value zeros never inject artificial negative TD spikes into GAE!
    for t in range(1, T_eff):
        miss = valid[t] & (val_cnt[t] <= 0)
        if bool(miss.any()):
            val[t] = torch.where(miss, val[t - 1], val[t])

    # True post-transition V(s_T) recorded at step `T_eff` (fallback to `val[T_eff - 1]` only if no active groups queried)
    last_val = val[T_eff - 1].clone()
    if T_eff in tick_vals:
        bi_end, v_end = tick_vals[T_eff]
        lv_sum = torch.zeros(B)
        lv_cnt = torch.zeros(B)
        lv_sum.index_add_(0, bi_end.long(), v_end.float())
        lv_cnt.index_add_(0, bi_end.long(), torch.ones_like(v_end.float()))
        last_val = torch.where(lv_cnt > 0, lv_sum / lv_cnt.clamp(min=1.0), last_val)

    adv = torch.zeros((T_eff, B))
    gae = torch.zeros(B)
    for t in range(T_eff - 1, -1, -1):
        # For unfinished truncated battles at horizon end (`~done[T-1]`), bootstrap from true post-transition `last_val`
        # (and for finished battles `done[t] == True`, `nt == 0` cuts off bootstrap completely).
        nxt_v = last_val if t == T_eff - 1 else val[t + 1]
        nt = (~done[t]).float()
        delta = rew[t] + gamma * nxt_v * nt - val[t]
        gae = torch.where(valid[t], delta + gamma * lam * nt * gae, torch.zeros(B))
        adv[t] = gae
    ret = adv + val
    return adv, ret


def freeze_tactic_backbone(tac_net: TH.TacticNet3) -> None:
    """Freeze `enc.inp` (`card8` unit analysis + squeeze + 30x30 map convs) so cached replay is exact 0.0 diff."""
    for p in tac_net.parameters():
        p.requires_grad_(True)
    for p in tac_net.enc.inp.parameters():
        p.requires_grad_(False)


def update_tactic_ppo(
    tac_net: TH.TacticNet3,
    v_head: TacticValueHead,
    ref_net: TH.TacticNet3,
    opt_a: torch.optim.Optimizer,
    opt_v: torch.optim.Optimizer,
    traj: Dict[str, Any],
    device: str,
    *,
    critic_only: bool = False,
    epochs: int = 2,
    clip_eps: float = 0.15,
    beta_kl: float = 0.05,
    ent_coef: float = 0.0,
    target_kl: float = 0.025,
    gamma: float = 0.99,
    lam: float = 0.95,
    max_ticks_per_epoch: int = 180,
) -> Dict[str, Any]:
    """Update TacticNet3 decision layers & TacticValueHead from recorded full-battle ticks."""
    records = traj["records"]
    if not records:
        return {"pi_loss": 0.0, "v_loss": 0.0, "ev": 0.0, "kl_ref": 0.0, "kl_old": 0.0, "clip": 0.0, "rows": 0}

    adv_tb, ret_tb = compute_battle_gae(traj, gamma=gamma, lam=lam)
    valid_tb = traj["step_valid"]
    # Collect normalized advantages strictly across LIVE (step_valid) recorded rows!
    adv_parts, ret_parts, val_parts = [], [], []
    for r in records:
        vm = valid_tb[r["step"], r["bi"].long()]
        if bool(vm.any()):
            adv_parts.append(adv_tb[r["step"], r["bi"].long()][vm])
            ret_parts.append(ret_tb[r["step"], r["bi"].long()][vm])
            val_parts.append(r["val_old"].float()[vm])
    if not adv_parts:
        return {"pi_loss": 0.0, "v_loss": 0.0, "ev": 0.0, "kl_ref": 0.0, "kl_old": 0.0, "clip": 0.0, "rows": 0}
    all_adv = torch.cat(adv_parts)
    all_ret = torch.cat(ret_parts)
    all_val = torch.cat(val_parts)
    adv_mean = float(all_adv.mean().item())
    adv_std = max(float(all_adv.std(unbiased=False).item()), 1e-4)
    ev = float(1.0 - ((all_ret - all_val).var(unbiased=False) / all_ret.var(unbiased=False).clamp(min=1e-6)).item())

    pi_l, v_l, kl_r_l, kl_o_l, clp_l = [], [], [], [], []
    stopped = False
    ref_net.eval()

    ref_cache = {}
    for _ in range(epochs):
        if stopped:
            break
        order = list(range(len(records)))
        random.shuffle(order)
        if len(order) > max_ticks_per_epoch:
            order = order[:max_ticks_per_epoch]

        for ridx in order:
            rec = records[ridx]
            bi = rec["bi"].long()
            t_i = int(rec["step"])
            vm_cpu = valid_tb[t_i, bi]
            if not bool(vm_cpu.any()):
                continue
            vm = vm_cpu.to(device)
            vm_f = vm.float()
            vm_cnt = vm_f.sum().clamp(min=1.0)

            cached = _move_obj(rec["cached"], device)
            fx = _fx_to_device(rec["fx"], device)
            k_ch = rec["k"].to(device)
            ap_ch = None if rec["ap"] is None else rec["ap"].to(device)
            pos_ch = None if rec["pos"] is None else rec["pos"].to(device)
            lp_old = rec["lp_old"].to(device)
            n_ch = rec["n_ch"].to(device).clamp(min=1.0)
            adv = ((adv_tb[t_i, bi] - adv_mean) / adv_std).to(device)
            ret = ret_tb[t_i, bi].to(device)

            gctx = rec["gctx"].to(device)
            enc = encode_cached(tac_net.enc, cached)
            v_pred = v_head(enc["summary"].detach(), gctx)
            v_loss = (F.smooth_l1_loss(v_pred, ret, reduction="none") * vm_f).sum() / vm_cnt
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(v_head.parameters(), 1.0)
            opt_v.step()
            v_l.append(float(v_loss.item()))

            if critic_only:
                continue

            o_cur = TH.choose_orders(enc, fx, tac_net.ptr, given=k_ch, greedy=True,
                                     side=getattr(tac_net, "side", None), given_ap=ap_ch, given_pos=pos_ch)
            o_ref = ref_cache.get(ridx)
            if o_ref is None:
                with torch.no_grad():
                    enc_ref = encode_cached(ref_net.enc, cached)
                    o_ref = TH.choose_orders(enc_ref, fx, ref_net.ptr, given=k_ch, greedy=True,
                                             side=getattr(ref_net, "side", None), given_ap=ap_ch, given_pos=pos_ch)
                if epochs > 1:
                    ref_cache[ridx] = {
                        kk: (vv.detach().cpu() if torch.is_tensor(vv) else vv)
                        for kk, vv in o_ref.items()
                        if kk in ("logits", "side_logits", "pos_logits", "head")
                    }
            else:
                o_ref = {
                    kk: (vv.to(device) if torch.is_tensor(vv) else vv)
                    for kk, vv in o_ref.items()
                }
            lp_cur, _, kl_ref, ent = compute_tactic_lp_and_kl(o_cur, o_ref, k_ch, ap_ch, pos_ch, o_cur["head"])
            # Exact joint PPO ratio (unbiased!) + positive-definite approx KL checked BEFORE optimizer step
            log_r = (lp_cur - lp_old).clamp(-4.0, 4.0)
            kl_old_m = float((((log_r.exp() - 1.0 - log_r) / n_ch) * vm_f).sum().item() / vm_cnt.item())
            if kl_old_m > target_kl * 2.0 and len(kl_o_l) >= 2:
                stopped = True
                break

            ratio = torch.exp(log_r)
            s1 = ratio * adv
            s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
            pi_loss = -(torch.minimum(s1, s2) * vm_f).sum() / vm_cnt
            kl_ref_m = ((kl_ref / n_ch) * vm_f).sum() / vm_cnt
            ent_m = ((ent / n_ch) * vm_f).sum() / vm_cnt
            loss = pi_loss + beta_kl * kl_ref_m - ent_coef * ent_m

            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in tac_net.parameters() if p.requires_grad], 0.5)
            opt_a.step()

            pi_l.append(float(pi_loss.item()))
            kl_r_l.append(float(kl_ref_m.item()))
            kl_o_l.append(kl_old_m)
            clp_l.append(float((((ratio - 1.0).abs() > clip_eps).float() * vm_f).sum().item() / vm_cnt.item()))

    return {
        "pi_loss": round(float(np.mean(pi_l)) if pi_l else 0.0, 4),
        "v_loss": round(float(np.mean(v_l)) if v_l else 0.0, 4),
        "ev": round(ev, 3),
        "kl_ref": round(float(np.mean(kl_r_l)) if kl_r_l else 0.0, 4),
        "kl_old": round(float(np.mean(kl_o_l)) if kl_o_l else 0.0, 4),
        "clip": round(float(np.mean(clp_l)) if clp_l else 0.0, 3),
        "rows": int(all_adv.numel()),
    }


@torch.no_grad()
def eval_tactic_full(
    op_net: ONN.OperativeNet,
    tac_net: TH.TacticNet3,
    P,
    device: str,
    *,
    n_battles: int = 128,
    per_side: int = 20,
    horizon_s: int = 600,
    seed: int = 88000,
    sim_step=None,
    compiled_b: int = 64,
    strat_pool=None,
    opponents: Optional[Sequence[str]] = None,
    fair_timeout: bool = False,
    rel_backbone: Optional[Any] = None,
    rel_mix: float = 0.0,
    widen_shooter_lord_targets: bool = True,
) -> Dict[str, Any]:
    """Full-battle (`900s`) 20v20 evaluation reporting exact win_rate / loss_rate / trade per opponent."""
    op_net.eval()
    tac_net.eval()
    per_map = max(2, n_battles // 2)
    use_compiled = (sim_step is not None) and (compiled_b > 0) and (per_map == compiled_b)
    eval_step = sim_step if use_compiled else sim_battle.stepper(device, compile=False)
    eval_opps = tuple(opponents) if opponents else ("human_train", "ai_train", "nearest", "flank_hunter")
    res_all = []
    for mi, mname in enumerate(("brt_hills_01", "ksl_plains_01")):
        spec = OP_T.build_stage4_batch(
            per_map, per_side, mname, P, device, seed=seed + mi * 18,
            destroy_prob=-1.0, enemy_scripts_pool=eval_opps,
            pad_per_side=20, strat_pool=strat_pool, strict_pool=bool(strat_pool),
        )
        _, st_m = play_tactic_batch(
            spec, op_net, tac_net, None, P, device,
            horizon_s=horizon_s, greedy_tac=True, record=False, sim_step=eval_step,
            fair_timeout=fair_timeout,
            rel_backbone=rel_backbone, rel_mix=rel_mix, widen_shooter_lord_targets=widen_shooter_lord_targets,
        )
        res_all.append(st_m)

    opp_agg: Dict[str, Dict[str, float]] = {}
    for r in res_all:
        for onm, od in (r.get("by_opp") or {}).items():
            a = opp_agg.setdefault(onm, {"n": 0, "trade": 0.0, "win": 0.0, "loss": 0.0, "done": 0.0, "contact": 0.0})
            a["n"] += od["n"]
            for k in ("trade", "win", "loss", "done", "contact"):
                a[k] += od[k] * od["n"]
    for onm, a in opp_agg.items():
        nn_c = max(a["n"], 1)
        a["trade"] = round(a["trade"] / nn_c, 4)
        for k in ("win", "loss", "done", "contact"):
            a[k] = round(a[k] / nn_c, 3)

    return {
        "trade_mean": round(float(np.mean([r["trade_mean"] for r in res_all])), 4),
        "win_rate": round(float(np.mean([r["win_rate"] for r in res_all])), 3),
        "true_win_rate": round(float(np.mean([r.get("true_win_rate", r["win_rate"]) for r in res_all])), 3),
        "loss_rate": round(float(np.mean([r["loss_rate"] for r in res_all])), 3),
        "done_rate": round(float(np.mean([r["done_rate"] for r in res_all])), 3),
        "stall_rate": round(float(np.mean([r.get("stall_rate", 0.0) for r in res_all])), 3),
        "contact_rate": round(float(np.mean([r["contact_rate"] for r in res_all])), 3),
        "sh_overlap": round(float(np.mean([r["sh_overlap"] for r in res_all])), 3),
        "melee_blob": round(float(np.mean([r.get("melee_blob", 0.0) for r in res_all])), 3),
        "switches_per_min": round(float(np.mean([r.get("switches_per_min", 0.0) for r in res_all])), 2),
        "orders_per_unit_min": round(float(np.mean([r.get("orders_per_unit_min", 0.0) for r in res_all])), 2),
        "flank_rate": round(float(np.mean([r.get("flank_rate", 0.0) for r in res_all])), 3),
        "by_opp": opp_agg,
    }


def upgrade_v2_to_v3(tac_net, device: str, side_front_bias: float = 1.5) -> TH.TacticNet3:
    """Lossless zero-init upgrade from `TacticNet2` -> `TacticNet3` (`SideHead` unlocks FRONT/LEFT/RIGHT flanks).
    Sets `side.l2.bias[FRONT] = side_front_bias` (default 1.5 -> greedy argmax is 100% FRONT with 0.0 diff while
    stochastic PPO explores LEFT/RIGHT at ~15.5% each from step 1!)."""
    if hasattr(tac_net, "side"):
        return tac_net
    v3 = TH.TacticNet3(card=False).to(device)
    v3.load_v2(tac_net.state_dict())
    with torch.no_grad():
        v3.side.l2.weight.zero_()
        v3.side.l2.bias.zero_()
        v3.side.l2.bias[OR.FRONT] = float(side_front_bias)
    for attr in ("contextual_open", "lord_rescue_open", "pos_reposition_open", "shooter_screen_open"):
        if hasattr(tac_net, attr):
            setattr(v3, attr, getattr(tac_net, attr))
    return v3


def save_tactic_ckpt(path: Path, tac_net, parent_ck: Dict[str, Any], extra: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_fn = TK.save_v3 if hasattr(tac_net, "side") else TK.save_v2
    save_fn(
        path, tac_net, None,
        drills=list(parent_ck.get("drills") or []),
        unit_commit=str(parent_ck.get("unit_commit") or ""),
        sim_commit=str(parent_ck.get("sim_commit") or ""),
        contextual_open=bool(getattr(tac_net, "contextual_open", parent_ck.get("contextual_open", False))),
        lord_rescue_open=bool(getattr(tac_net, "lord_rescue_open", parent_ck.get("lord_rescue_open", True))),
        pos_reposition_open=bool(getattr(tac_net, "pos_reposition_open", parent_ck.get("pos_reposition_open", True))),
        shooter_screen_open=bool(getattr(tac_net, "shooter_screen_open", parent_ck.get("shooter_screen_open", False))),
        **extra,
    )


def run_preflight(op_ckpt: str, tac_ckpt: str, device: str = "cpu") -> None:
    t0 = time.time()
    print("=== HYBRID TACTIC PPO PREFLIGHT ===", flush=True)
    P = OP_T.load_params()
    op_bun = OC.restore_bundle(op_ckpt, device)
    op_net = op_bun["net"].eval()
    rel_bb, rel_mix, widen_sh = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    tac_net, _, parent_ck = TK.restore(tac_ckpt, device)
    freeze_tactic_backbone(tac_net)
    ref_net = copy.deepcopy(tac_net).eval()
    v_head = TacticValueHead().to(device)

    spec = OP_T.build_stage4_batch(4, 12, "brt_hills_01", P, device, seed=101, pad_per_side=12)
    tac_net.eval()
    traj, rs = play_tactic_batch(
        spec, op_net, tac_net, v_head, P, device, horizon_s=60, greedy_tac=False, record=True,
        rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
    )
    assert traj["records"], "No active tactic records captured!"
    print(f"  1. Rollout 4x 12v12 H=60s: {rs}", flush=True)

    # 2. Exact replay parity (`max_dlp == 0.0`, `self_kl == 0.0`)
    max_dlp, max_kl = 0.0, 0.0
    for rec in traj["records"][:10]:
        cached = _move_obj(rec["cached"], device)
        fx = _fx_to_device(rec["fx"], device)
        k_ch = rec["k"].to(device)
        ap_ch = None if rec["ap"] is None else rec["ap"].to(device)
        pos_ch = None if rec["pos"] is None else rec["pos"].to(device)
        with torch.no_grad():
            enc = encode_cached(tac_net.enc, cached)
            o_cur = TH.choose_orders(enc, fx, tac_net.ptr, given=k_ch, greedy=True,
                                     side=getattr(tac_net, "side", None), given_ap=ap_ch, given_pos=pos_ch)
            lp_cur, n_ch, kl_self, _ = compute_tactic_lp_and_kl(o_cur, o_cur, k_ch, ap_ch, pos_ch, o_cur["head"])
        max_dlp = max(max_dlp, float((lp_cur - rec["lp_old"].to(device)).abs().max().item()))
        max_kl = max(max_kl, float((kl_self / n_ch.clamp(min=1.0)).max().item()))
    tol_dlp = 2e-3 if "cuda" in str(device) else 1e-4
    assert max_dlp < tol_dlp, f"Replay mismatch max_dlp={max_dlp} (tol={tol_dlp})"
    assert max_kl < 1e-5, f"Self KL mismatch max_kl={max_kl}"
    print(f"  2. Cached replay exactness: max_dlp={max_dlp:.2e} self_kl={max_kl:.2e} OK", flush=True)

    # 3. Gradient smoke + frozen card8/map invariant
    inp_before = {k: v.detach().clone() for k, v in tac_net.enc.inp.state_dict().items()}
    tac_net.train(); v_head.train()
    opt_a = torch.optim.AdamW([p for p in tac_net.parameters() if p.requires_grad], lr=2e-5)
    opt_v = torch.optim.AdamW(v_head.parameters(), lr=3e-4)
    up = update_tactic_ppo(tac_net, v_head, ref_net, opt_a, opt_v, traj, device, epochs=2)
    for k, v in tac_net.enc.inp.state_dict().items():
        assert torch.equal(v, inp_before[k]), f"Frozen enc.inp param changed: {k}"
    for n, p in tac_net.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {n}"
    print(f"  3. PPO grad smoke & frozen enc.inp invariant: {up} OK", flush=True)

    # 4. Save & restore tactic_v3 parity
    tmp_p = Path("tmp/neon_fast/hybrid_v3_tactic/preflight_test.pt")
    save_tactic_ckpt(tmp_p, tac_net, parent_ck, {"phase": "preflight"})
    tac_re, _, _ = TK.restore(str(tmp_p), device)
    assert getattr(tac_re, "pos_reposition_open", False) == getattr(tac_net, "pos_reposition_open", False)
    assert getattr(tac_re, "lord_rescue_open", False) == getattr(tac_net, "lord_rescue_open", False)
    print(f"  4. save_v3 -> restore roundtrip OK ({time.time()-t0:.1f}s)", flush=True)
    print("=== TACTIC PPO PREFLIGHT PASSED ===", flush=True)


def run_ppo(args) -> None:
    P = OP_T.load_params()
    dev = args.device
    op_bun = OC.restore_bundle(args.operative, dev)
    op_net = op_bun["net"].eval()
    rel_bb, rel_mix, widen_sh = op_bun["rel_backbone"], op_bun["rel_mix"], op_bun["widen_shooter_lord_targets"]
    for p in op_net.parameters():
        p.requires_grad_(False)

    tac_net, _, parent_ck = TK.restore(args.init, dev)
    if args.upgrade_v3 and not hasattr(tac_net, "side"):
        tac_net = upgrade_v2_to_v3(tac_net, dev, side_front_bias=float(args.side_front_bias))
        print(f"  [UPGRADE] TacticNet2 -> TacticNet3 (SideHead FRONT/LEFT/RIGHT, front_bias={args.side_front_bias})", flush=True)
    if args.open_ctx:
        tac_net.contextual_open = True
    if args.open_screen:
        tac_net.shooter_screen_open = True
    freeze_tactic_backbone(tac_net)
    ref_net, _, _ = TK.restore(args.ref or args.init, dev)
    if hasattr(tac_net, "side") and not hasattr(ref_net, "side"):
        ref_net = upgrade_v2_to_v3(ref_net, dev, side_front_bias=float(args.side_front_bias))
    if args.open_ctx:
        ref_net.contextual_open = True
    if args.open_screen:
        ref_net.shooter_screen_open = True
    ref_net.eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    seed_off = int(args.seed_offset)
    random.seed(1337 + seed_off)
    np.random.seed(1337 + seed_off)
    torch.manual_seed(1337 + seed_off)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337 + seed_off)

    v_head = TacticValueHead().to(dev)
    strat_pool = OP_T._load_strat_pool(args.strat_pool)
    # Stratified disjoint train/eval split across (map, per_side, faction) so BOTH splits are 50/50 balanced!
    train_pool, eval_pool = OP_T._split_strat_pool(strat_pool)
    opp_pool = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
    sp_frac = float(args.selfplay_frac)
    sp_op = op_net if sp_frac > 0.0 else None
    sp_tac_pool = [("ref", copy.deepcopy(ref_net).eval())] if sp_frac > 0.0 else []

    # Protect accepted parent checkpoints from accidental overwrite
    out_dir = Path(args.out)
    protected = ("s4_rl_p13", "s4_rl_p12", "s4_rl_p11", "s4_rl_p10", "s4_rl_p9", "s4_rl_p8", "s4_rl_p7", "s4_rl_p6", "s4_rl_p5", "s4_rl_p4", "s4_rl_p3", "s4_rl_p2", "s4_cb2", "s4_cb1", "s4_tp1", "s4_c1_v2", "s4_cf_v1", "s4_cf_v3")
    if out_dir.resolve().name in protected:
        raise RuntimeError(f"Refusing to write into protected checkpoint folder: {out_dir}")

    # Differential LR: slower for encoder/council, standard for decision heads, optional separate LR for ptr.screen_mlp*
    enc_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and n.startswith("enc.")]
    screen_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and n.startswith("ptr.screen_mlp")]
    head_params = [p for n, p in tac_net.named_parameters() if p.requires_grad and not n.startswith("enc.") and not n.startswith("ptr.screen_mlp")]
    lr_scr = float(args.lr_screen) if float(args.lr_screen) > 0.0 else float(args.lr)
    opt_a = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.4},
        {"params": head_params, "lr": args.lr},
        {"params": screen_params, "lr": lr_scr},
    ], weight_decay=1e-4)
    opt_v = torch.optim.AdamW(v_head.parameters(), lr=1e-3, weight_decay=1e-4)

    try:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    sim_step = sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    eval_per_map = max(2, int(args.eval_battles) // 2)
    eval_sim_step = sim_step if (eval_per_map == int(args.battles)) else sim_battle.stepper(dev, compile=(torch.device(dev).type == "cuda"))
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_p = work_dir / "tactic_ppo_log.jsonl"

    t0 = time.time()
    print(
        f"=== TACTIC FULL-BATTLE PPO (B={args.battles}, H={args.horizon_s}s, warmup={args.critic_warmup}, "
        f"max {args.updates} upd / {args.minutes:.0f}m, lr={args.lr}, beta_kl={args.beta_kl}, "
        f"win_bonus={args.win_bonus}, opps={opp_pool}, sp={sp_frac:.2f}) ===",
        flush=True,
    )
    ev_opps = tuple(opp_pool) if opp_pool else ("human_train", "ai_train", "nearest", "flank_hunter")
    base_ord = 2.4
    base_sw = 8.0
    if args.skip_start_eval:
        best_score = float(args.base_score)
        print(f"  [TAC SKIP START EVAL] using base_score={best_score:+.4f}", flush=True)
    else:
        base_ev = eval_tactic_full(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
            horizon_s=args.eval_horizon_s, sim_step=eval_sim_step, compiled_b=eval_per_map,
            strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout),
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
        )
        print(f"  [TAC START BASELINE {args.eval_horizon_s}s] {json.dumps(base_ev)}", flush=True)
        base_ord = float(base_ev.get("orders_per_unit_min", 2.0))
        base_sw = float(base_ev.get("switches_per_min", 5.0))
        best_score = (
            0.80 * (base_ev["win_rate"] - base_ev["loss_rate"])
            + 0.50 * base_ev.get("true_win_rate", base_ev["win_rate"])
            + 0.45 * base_ev["trade_mean"]
            - 0.35 * base_ev.get("stall_rate", 0.0)
            - 0.03 * base_ev["sh_overlap"]
        )
        # Reset training clock AFTER baseline eval so baseline never consumes training budget!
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
        mname = OP_T.TRAIN_MAPS[(upd - 1) % len(OP_T.TRAIN_MAPS)]
        per_side = 20 if args.pool_always else (16 if (upd % 3 != 0) else 20)
        use_pool = train_pool if (train_pool and (args.pool_always or upd % 2 == 1)) else None
        spec = OP_T.build_stage4_batch(
            args.battles, per_side, mname, P, dev, seed=7000 + int(args.seed_offset) + upd * 23,
            destroy_prob=-1.0, enemy_scripts_pool=opp_pool, pad_per_side=20, strat_pool=use_pool,
            shuffle_pool=bool(args.pool_always), strict_pool=bool(args.pool_always),
        )
        sp_mask_cur = None
        sp_tac_cur = None
        if sp_frac > 0.0 and sp_op is not None:
            n_sp = min(max(2, int(round(args.battles * sp_frac))), args.battles)
            sp_mask_cur = torch.zeros(args.battles, dtype=torch.bool, device=dev)
            if args.pool_always:
                sp_rng = random.Random(7000 + int(args.seed_offset) + upd * 137)
                sp_indices = sorted(sp_rng.sample(range(args.battles), n_sp))
            else:
                sp_indices = list(range(args.battles - n_sp, args.battles))
            for idx_sp, bi in enumerate(sp_indices):
                sp_mask_cur[bi] = True
                spec["enemy_scripts"][bi] = "selfplay"
                if not use_pool:
                    des_sp = (idx_sp % 2 == 0)
                    spec["destroy"][bi] = des_sp
                    spec["st"].attacker[bi] = 1 if des_sp else 2
            _, sp_tac_cur = sp_tac_pool[(upd - 1) % len(sp_tac_pool)]

        tac_net.eval(); v_head.eval()
        # Every 4th rollout runs full 900s so fresh critic learns true late-game & timeout tail (Astra P1)
        roll_h = 900 if (upd % 4 == 0 and int(args.horizon_s) < 900) else int(args.horizon_s)
        traj, rs = play_tactic_batch(
            spec, op_net, tac_net, v_head, P, dev,
            horizon_s=roll_h, greedy_tac=False, record=True,
            sim_step=sim_step, sp_op_net=sp_op, sp_tac_net=sp_tac_cur, sp_mask=sp_mask_cur,
            win_bonus=args.win_bonus, stall_s=args.stall_s, stall_pen=args.stall_pen,
            twitch_pen=(0.0 if args.pure_outcome else args.twitch_pen),
            order_pen=(0.0 if args.pure_outcome else args.order_pen),
            blob_pen=args.blob_pen,
            early_lord_pen=(0.0 if args.pure_outcome else args.early_lord_pen),
            fair_timeout=bool(args.fair_timeout),
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
            sp_rel_backbone=(rel_bb if sp_op is not None else None),
            sp_rel_mix=rel_mix,
            sp_widen_shooter_lord_targets=widen_sh,
        )
        for _k in ("_term_win", "_term_loss", "_term_stall", "_term_trade", "_term_bon"):
            rs.pop(_k, None)
        t_roll = time.time() - ts
        tac_net.train(); v_head.train()
        up = update_tactic_ppo(
            tac_net, v_head, ref_net, opt_a, opt_v, traj, dev,
            critic_only=critic_only, epochs=2, beta_kl=args.beta_kl,
            ent_coef=args.ent_coef, target_kl=args.target_kl, gamma=args.gamma,
        )
        del traj
        if not critic_only:
            actor_updates += 1
            save_tactic_ckpt(work_dir / "latest_tactic.pt", tac_net, parent_ck, {"phase": "tactic_ppo", "upd": upd})
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()

        row = {
            "upd": upd, "mode": "critic" if critic_only else "ppo",
            "min": round((time.time() - t0) / 60.0, 2), "map": mname, "per_side": per_side,
            "roll_s": round(t_roll, 1), "upd_s": round(time.time() - ts - t_roll, 1),
            "up": up, "roll": rs,
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        opp_s = " ".join(f"{k}:{v['win']:.2f}/{v['loss']:.2f}({v['trade']:+.2f})" for k, v in (rs.get("by_opp") or {}).items())
        print(
            f"  [{row['mode']:6s} {upd:2d} | {row['min']:5.1f}m] {mname:13s} {per_side}v{per_side} ({t_roll:.0f}+{row['upd_s']:.0f}s) | "
            f"pi={up['pi_loss']:+.4f} vl={up['v_loss']:.3f} ev={up['ev']:+.2f} kl_r={up['kl_ref']:.4f} kl_o={up['kl_old']:.4f} clp={up['clip']:.2f} | "
            f"W/L={rs['win_rate']:.2f}/{rs['loss_rate']:.2f} tr={rs['trade_mean']:+.3f} ({opp_s})",
            flush=True,
        )

        if actor_updates > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            ev = eval_tactic_full(
                op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
                horizon_s=args.eval_horizon_s, sim_step=eval_sim_step, compiled_b=eval_per_map,
                strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout),
                rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
            )
            last_eval_upd = upd
            print(f"  [TAC EVAL {args.eval_horizon_s}s upd={upd}] {json.dumps(ev)}", flush=True)
            save_tactic_ckpt(work_dir / "latest_tactic.pt", tac_net, parent_ck, {"phase": "tactic_ppo", "upd": upd, "eval": ev})
            sc = (
                0.80 * (ev["win_rate"] - ev["loss_rate"])
                + 0.50 * ev.get("true_win_rate", ev["win_rate"])
                + 0.45 * ev["trade_mean"]
                - 0.35 * ev.get("stall_rate", 0.0)
                - 0.03 * ev["sh_overlap"]
            )
            micro_ok = (
                ev.get("orders_per_unit_min", 0.0) <= max(base_ord + 0.35, 2.4)
                and ev.get("switches_per_min", 0.0) <= max(base_sw + 1.0, 8.0)
            )
            if sc > best_score and ev["contact_rate"] >= 0.50 and micro_ok:
                best_score = sc
                save_tactic_ckpt(out_dir / "final.pt", tac_net, parent_ck, {"phase": "tactic_ppo", "upd": upd, "eval": ev})
                print(f"  -> NEW BEST TACTIC saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)
                if sp_frac > 0.0:
                    sp_snap = copy.deepcopy(tac_net).eval()
                    for p in sp_snap.parameters():
                        p.requires_grad_(False)
                    if len(sp_tac_pool) >= 3:
                        sp_tac_pool[1] = (f"u{upd}", sp_snap)
                    else:
                        sp_tac_pool.append((f"u{upd}", sp_snap))
            elif sc > best_score and not micro_ok:
                print(f"  [SKIP BEST: micro_guard ord={ev.get('orders_per_unit_min')} sw={ev.get('switches_per_min')}]", flush=True)

    if actor_updates > 0 and last_upd > 0 and last_eval_upd != last_upd:
        ev = eval_tactic_full(
            op_net, tac_net, P, dev, n_battles=args.eval_battles, per_side=20,
            horizon_s=args.eval_horizon_s, sim_step=eval_sim_step, compiled_b=eval_per_map,
            strat_pool=eval_pool, opponents=ev_opps, fair_timeout=bool(args.fair_timeout),
            rel_backbone=rel_bb, rel_mix=rel_mix, widen_shooter_lord_targets=widen_sh,
        )
        print(f"  [TAC ROUND-END EVAL {args.eval_horizon_s}s upd={last_upd}] {json.dumps(ev)}", flush=True)
        save_tactic_ckpt(work_dir / "latest_tactic.pt", tac_net, parent_ck, {"phase": "tactic_ppo", "upd": last_upd, "eval": ev})
        sc = (
            0.80 * (ev["win_rate"] - ev["loss_rate"])
            + 0.50 * ev.get("true_win_rate", ev["win_rate"])
            + 0.45 * ev["trade_mean"]
            - 0.35 * ev.get("stall_rate", 0.0)
            - 0.03 * ev["sh_overlap"]
        )
        micro_ok = (
            ev.get("orders_per_unit_min", 0.0) <= max(base_ord + 0.35, 2.4)
            and ev.get("switches_per_min", 0.0) <= max(base_sw + 1.0, 8.0)
        )
        if sc > best_score and ev["contact_rate"] >= 0.50 and micro_ok:
            best_score = sc
            save_tactic_ckpt(out_dir / "final.pt", tac_net, parent_ck, {"phase": "tactic_ppo", "upd": last_upd, "eval": ev})
            print(f"  -> NEW BEST TACTIC saved to {out_dir / 'final.pt'} (score={sc:+.4f})", flush=True)

    print(f"=== TACTIC FULL-BATTLE PPO DONE in {(time.time() - t0)/60:.1f} min ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "ppo"))
    ap.add_argument("--operative", default="weights/operative/hybrid_v2/final.pt")
    ap.add_argument("--init", default="weights/tactic/s4_rl_p3/final.pt")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--strat-pool", default="tmp/neon_fast/hybrid_v2/strat_pool.json")
    ap.add_argument("--opponents", default="ai_train,ai_train,nearest,human_train")
    ap.add_argument("--selfplay-frac", type=float, default=0.25)
    ap.add_argument("--battles", type=int, default=64)
    ap.add_argument("--eval-battles", type=int, default=128)
    ap.add_argument("--horizon-s", type=int, default=540)
    ap.add_argument("--eval-horizon-s", type=int, default=600)
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=28.0)
    ap.add_argument("--critic-warmup", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--win-bonus", type=float, default=1.5)
    ap.add_argument("--stall-s", type=int, default=105)
    ap.add_argument("--stall-pen", type=float, default=0.85)
    ap.add_argument("--twitch-pen", type=float, default=0.008)
    ap.add_argument("--order-pen", type=float, default=0.003)
    ap.add_argument("--blob-pen", type=float, default=0.0)
    ap.add_argument("--early-lord-pen", type=float, default=0.20)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--upgrade-v3", action="store_true")
    ap.add_argument("--side-front-bias", type=float, default=1.5)
    ap.add_argument("--open-ctx", action="store_true")
    ap.add_argument("--open-screen", action="store_true")
    ap.add_argument("--lr-screen", type=float, default=0.0)
    ap.add_argument("--pure-outcome", action="store_true")
    ap.add_argument("--fair-timeout", action="store_true")
    ap.add_argument("--pool-always", action="store_true")
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--skip-start-eval", action="store_true")
    ap.add_argument("--base-score", type=float, default=-1e9)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default="weights/tactic/s4_rl_p4")
    ap.add_argument("--work", default="tmp/neon_fast/hybrid_v3_tactic")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight(args.operative, args.init, device=args.device)
    else:
        run_ppo(args)


if __name__ == "__main__":
    main()
