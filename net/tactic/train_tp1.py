"""TP-1 («Провожать опасного бегущего» / Chase-Off Dangerous Routing Enemies) Trainer, Exam & CPU Preflight.

Starts from `weights/tactic/s4_c1_v2/final.pt` (supports both `TacticNet2` and `TacticNet3`) and saves ONLY to NEW
`weights/tactic/s4_tp1/` (explicitly refuses to overwrite `s4_c1_v2` or an existing `final.pt` unless `--overwrite`).

Mixes `TP-1` scenes (50% Cause / 50% Quiet Twins) + replay of `T0-1`, `TL-1`, `TS-1..8`, and Stage 4 Packs 1-4;
applies `2.5x` positive chase boost ONLY to actual router chase targets (`is_router_target`), preserves exact
`55/20/25` infantry/lord/shooter legacy replay balance, rejects rounds regressing `V4` legacy memory, and runs the
full acceptance gate (`S_tp1`, `H_tp1`, legacy memory `V4 + T0-1/TL-1/TS-1..6`, paired sim battles) BEFORE publishing
`final.pt`.

Usage:
  CPU preflight only (ZERO GPU, ZERO writes to weights/):
      python -m net.tactic.train_tp1 --preflight-only --init weights/tactic/s4_c1_v2/final.pt --device cpu

  Full GPU training + exam (after Astra pre-GPU diff review):
      python -m net.tactic.train_tp1 --init weights/tactic/s4_c1_v2/final.pt --out weights/tactic/s4_tp1 --device cuda
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass

from net.tactic import chase as CH
from net.tactic import scenes_chase as CHS

TP1_DRILL_NAMES = [
    "T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4",
    "TI-1", "TI-2", "TL-2", "TL-3", "TS-5", "TS-7", "TS-6", "TS-8", "TP-1",
]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rate(hits: int, n: int) -> dict:
    if n <= 0:
        return {"share": None, "err": None, "n": 0}
    p = hits / n
    q = (hits + 1.0) / (n + 2.0)
    return {"share": round(p, 4), "err": round(2.0 * math.sqrt(q * (1.0 - q) / n), 4), "n": int(n)}


def _save_ckpt(path: Path | str, net, opt, drills, **more):
    """Save checkpoint matching the restored network class (`TacticNet2` -> `save_v2`, `TacticNet3` -> `save_v3`)."""
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD

    if isinstance(net, HD.TacticNet3):
        TK.save_v3(path, net, opt, drills, **more)
    elif isinstance(net, HD.TacticNet2):
        TK.save_v2(path, net, opt, drills, **more)
    else:
        raise TypeError(f"Unsupported tactic network class for saving: {type(net)}")


def _inject_deterministic_chase_weights(net, seed: int = 12345, scale: float = 0.25, bias_val: float = -1.25):
    """Clone `net` and inject deterministic non-zero weights into ALL 3 TP-1 chase parameter groups
    (`enc.chase_row_lin.weight`, `ptr.l1_chase.weight`, `ptr.chase_bias`) for non-vacuous live==replay parity tests."""
    net_nz = copy.deepcopy(net)
    dev = next(net_nz.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        w_row = torch.randn(net_nz.enc.chase_row_lin.weight.shape, generator=gen, dtype=torch.float32) * float(scale)
        w_pair = torch.randn(net_nz.ptr.l1_chase.weight.shape, generator=gen, dtype=torch.float32) * float(scale)
        net_nz.enc.chase_row_lin.weight.copy_(w_row.to(device=dev, dtype=net_nz.enc.chase_row_lin.weight.dtype))
        net_nz.ptr.l1_chase.weight.copy_(w_pair.to(device=dev, dtype=net_nz.ptr.l1_chase.weight.dtype))
        if hasattr(net_nz.ptr, "chase_mlp_out"):
            w_out = torch.randn(net_nz.ptr.chase_mlp_out.weight.shape, generator=gen, dtype=torch.float32) * float(scale)
            net_nz.ptr.chase_mlp_out.weight.copy_(w_out.to(device=dev, dtype=net_nz.ptr.chase_mlp_out.weight.dtype))
        net_nz.ptr.chase_bias.fill_(float(bias_val))
    net_nz.eval()
    return net_nz


def verify_zero_diff_tp1(parent_ckpt: str, device: str = "cpu") -> dict:
    """Verify exact `zero_diff == 0.0` from parent checkpoint (`weights/tactic/s4_c1_v2/final.pt`) when
    `orders.chase.on = False` on `TacticNet2` (OrderPointer) AND `TacticNet3` (PointerV3),
    AND verify ~0% false chases on TP-1 scenes at init when `orders.chase.on = True` via `chase_bias = -8.0`."""
    from net.matchup import duel as DU
    from net.stage0 import battle as BA
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.tactic import scenes_stage4 as S4S
    from sim.params import load

    P = load()
    net, _, ck = TK.restore(parent_ckpt, device=device)
    assert isinstance(net, (HD.TacticNet2, HD.TacticNet3)), f"Unsupported parent net: {type(net)}"
    net.eval()
    assert float(net.enc.chase_row_lin.weight.abs().max().item()) == 0.0
    assert float(net.ptr.l1_chase.weight.abs().max().item()) == 0.0
    assert abs(float(net.ptr.chase_bias.item()) - (-8.0)) < 1e-6

    is_v2 = isinstance(net, HD.TacticNet2)
    net3 = None
    if is_v2:
        net3, _ = TK.from_v2(parent_ckpt, device=device)
        net3.eval()
        assert float(net3.enc.chase_row_lin.weight.abs().max().item()) == 0.0
        assert float(net3.ptr.l1_chase.weight.abs().max().item()) == 0.0
        assert abs(float(net3.ptr.chase_bias.item()) - (-8.0)) < 1e-6

    sp = S4S.set_specs(4, 805_000_000, split="V4", pack=1)
    st, card = DU.build(BA.NAME, BA.scene_battles(sp), device, P, BA.PER_SIDE, maps=[s["map"] for s in sp])
    raw = TR.Seer(P).raw(st)

    # 1. With chase.on = False: literal 0.0 diff vs exact bypassed parent on V2 and/or V3!
    with CH.chase_ctx(False):
        side = BA.TacticSide(PN.NetPlayer(net, greedy=True))
        side.start(st, P, device, card, None)
        with torch.no_grad():
            side.tick(st, raw)
            v = side.tac.view["view"]
            o = net.enc.inp(v.inp)
            s_vec = net.enc.summary(torch.cat([o["map_vec"], o["numbers"], v.command], 1))
            sub = HD.subtype_feats(v.inp["rows"], o["mask"])
            wi = HD.walk_inputs(v.fx, torch.full_like(v.fx.g_row, -1))
            pf = HD.cos_front_pair(v.inp["rows"], v.fx.g_row)

            if is_v2:
                x0 = HD.net_inputs(v)
                e0 = net.enc(v.inp, v.command, x0["cols"], x0["own"], x0["g_row"], x0["g_on"])
                x_ref = o["cards"] + net.enc.cols(x0["cols"]) + HD._apply_subtype(net.enc.subtype, sub)
                add = net.enc.own(x0["own"]) * x0["g_on"][..., None].float()
                x_ref = x_ref.scatter_add(1, x0["g_row"][..., None].expand(-1, -1, x_ref.shape[-1]), add)
                x_ref = torch.where(o["mask"][..., None], x_ref, torch.zeros((), device=x_ref.device))
                cards_ref, _ = net.enc.council(x_ref, s_vec, o["mask"])
                card_diff_off = float((e0["cards"] - cards_ref).abs().max().item())

                lg_v2 = net.ptr.logits_all(e0["cards"], x0["own"], x0["g_row"], wi["pair"], wi["open"], pair_front=pf)
                lg_v2_ref = net.ptr.logits_all(cards_ref, x0["own"], x0["g_row"], wi["pair"], wi["open"], pair_front=pf)
                logit_diff_v2 = float((lg_v2 - lg_v2_ref).abs().max().item())

                x3 = HD.net_inputs3(v)
                e3 = net3.enc(v.inp, v.command, x3["cols"], x3["own"], x3["g_row"], x3["g_on"], x3["s2"])
                lg_v3 = net3.ptr.logits_all(e3["cards"], x3["own"], x3["g_row"], wi["pair"], wi["open"], pair_front=pf)
                logit_diff_v3 = float((lg_v3 - lg_v2).abs().max().item())
            else:
                x3 = HD.net_inputs3(v)
                e3 = net.enc(v.inp, v.command, x3["cols"], x3["own"], x3["g_row"], x3["g_on"], x3["s2"])
                x_ref = (o["cards"] + net.enc.cols(x3["cols"]) + HD._apply_subtype(net.enc.subtype, sub)
                         + net.enc.side_rows(x3["s2"]))
                add = (net.enc.own(x3["own"][..., :HD.OWN]) + net.enc.own_ap(x3["own"][..., HD.OWN:])) * x3["g_on"][..., None].float()
                x_ref = x_ref.scatter_add(1, x3["g_row"][..., None].expand(-1, -1, x_ref.shape[-1]), add)
                x_ref = torch.where(o["mask"][..., None], x_ref, torch.zeros((), device=x_ref.device))
                cards_ref, _ = net.enc.council(x_ref, s_vec, o["mask"])
                card_diff_off = float((e3["cards"] - cards_ref).abs().max().item())

                lg_v3 = net.ptr.logits_all(e3["cards"], x3["own"], x3["g_row"], wi["pair"], wi["open"], pair_front=pf)
                lg_v3_ref = net.ptr.logits_all(cards_ref, x3["own"], x3["g_row"], wi["pair"], wi["open"], pair_front=pf)
                logit_diff_v2 = 0.0
                logit_diff_v3 = float((lg_v3 - lg_v3_ref).abs().max().item())

    # 2. With chase.on = True on TP-1 scenes: ~0% false chases at init via chase_bias = -8.0
    tp_sp = CHS.set_specs(20, 855_000_000, split="V_tp1")
    with CHS.ctx_tp1(enemy_lord=True, chase_on=True):
        st_tp, card_tp = DU.build(BA.NAME, BA.scene_battles(tp_sp), device, P, BA.PER_SIDE, maps=[s["map"] for s in tp_sp])
        side_tp = BA.TacticSide(
            PN.NetPlayer(net, greedy=True),
            worn=[s.get("worn") for s in tp_sp],
            steady_boost=[s.get("steady_boost") for s in tp_sp],
            rout=[s.get("rout") for s in tp_sp],
            shatter=[s.get("shatter") for s in tp_sp],
            lord_hp=[s.get("lord_hp") for s in tp_sp],
        )
        side_tp.start(st_tp, P, device, card_tp, None)
        raw_tp = TR.Seer(P).raw(st_tp)
        with torch.no_grad():
            side_tp.tick(st_tp, raw_tp)
            rec = side_tp.tac.view
            head_ch = HD.head_free_chase(rec["view"].fx)
            init_chases = int((rec["chase"] & (rec["skill"] == 2) & (rec["tgt"] >= 0)).sum().item())
            n_ch_elig = int(head_ch.sum().item())

    max_zero_diff = max(card_diff_off, logit_diff_v2, logit_diff_v3)
    assert max_zero_diff == 0.0, f"zero_diff != 0.0: card={card_diff_off}, v2={logit_diff_v2}, v3={logit_diff_v3}"
    return {
        "parent_kind": ck.get("kind"),
        "parent_class": type(net).__name__,
        "zero_diff": max_zero_diff,
        "card_diff_off": card_diff_off,
        "logit_diff_v2": logit_diff_v2,
        "logit_diff_v3": logit_diff_v3,
        "init_chase_on_false_chases": init_chases,
        "init_chase_on_slots": n_ch_elig,
        "init_chase_on_rate": round(init_chases / max(n_ch_elig, 1), 6),
    }


def teacher_conflict_and_denom_audit(device: str = "cpu", n_each: int = 8) -> dict:
    """Measure genuine teacher conflict (0.0%) on T0-1, TL-1, TS-1..6 AND exact `head_free_legacy`
    denominator invariance when `orders.chase.on` flips False <-> True!"""
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import lordgrp as LG
    from net.tactic import scenes as TSN
    from net.tactic import scenes_lord as SL
    from net.tactic import scenes_shoot as SH
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4
    from net.unit import scripts as SC
    from sim.params import load

    P = load()

    def _short(specs):
        return [{**s, "limit": min(int(s.get("limit", 45)), 35)} for s in specs]

    def _audit_suite(specs, ctx_mgr, grp_idx, parent_cls, new_cls, name, chase_flag=False):
        n_slots = 0
        n_att_diff = 0
        n_tgt_diff = 0
        n_denom_diff = 0
        gp = [None]

        class _Wrap:
            needs_input = False

            def __init__(self, p_old, p_new):
                self.p_old = p_old
                self.p_new = p_new
                self.allow = getattr(p_old, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))

            def __call__(self, v):
                nonlocal n_slots, n_att_diff, n_tgt_diff, n_denom_diff
                o_old = self.p_old(v)
                o_new = self.p_new(v)
                att_o = (o_old["skill"] == SC.ATTACK) & (o_old["target"] >= 0)
                att_n = (o_new["skill"] == SC.ATTACK) & (o_new["target"] >= 0)
                hf_leg = HD.head_free_legacy(v.fx)
                if not chase_flag:
                    hf_cur = HD.head_free(v.fx)
                    n_denom_diff += int((hf_leg != hf_cur).sum().item())
                n_slots += int(v.fx.able.sum().item())
                n_att_diff += int((att_o != att_n).sum().item())
                n_tgt_diff += int(((att_o | att_n) & (o_old["target"] != o_new["target"])).sum().item())
                return o_old

        def make():
            inf = _Wrap(parent_cls(), new_cls()) if grp_idx == 0 else EP.build_under("TEACH")
            ld = _Wrap(parent_cls(), new_cls()) if grp_idx == 1 else LG.LT()
            sh = _Wrap(parent_cls(), new_cls()) if grp_idx == 2 else S3.SR3()
            gp[0] = (ld, sh) if grp_idx == 2 else ld
            return inf

        with ctx_mgr, CH.chase_ctx(chase_flag):
            BA.play_tactic(
                specs, make, P, device, hygiene=True, chunk=min(16, len(specs)),
                compile=None, watch_cls=W.PinWatch, seeds=99101,
                full=False, by_limit=True, group_player=lambda: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
            )
        return {
            "name": name,
            "slots_checked": n_slots,
            "att_conflicts": n_att_diff,
            "target_conflicts": n_tgt_diff,
            "denom_diff": n_denom_diff,
            "conflict_rate": round(n_att_diff / max(n_slots, 1), 6),
        }

    sp_t01 = _short(TSN.set_specs("V")[:n_each])
    sp_tl1 = _short(SL.set_specs(n_each, 105_000_000))
    sp_ts12 = _short(SH.set_specs(n_each, 205_000_000))
    sp_ts34 = _short(S3S.set_specs(n_each, 305_000_000))
    sp_ts56 = _short(S4S.set_specs(n_each, 805_010_000, split="V4", drills=("TS5", "TS6")))

    res = {
        "T0-1_off": _audit_suite(sp_t01, SL.ctx(None), 0, S4.TEACH_S4_INF, CH.TEACH_TP1_INF, "T0-1_off", False),
        "T0-1_on": _audit_suite(sp_t01, SL.ctx(None), 0, S4.TEACH_S4_INF, CH.TEACH_TP1_INF, "T0-1_on", True),
        "TL-1_on": _audit_suite(sp_tl1, SL.ctx(None), 1, LG.LT, lambda: S4.LT4(enable_tl3=True), "TL-1_on", True),
        "TS-1_2_on": _audit_suite(sp_ts12, S3S.ctx(), 2, S3.SR3, lambda: S4.SR4(enable_pack4=True), "TS-1_2_on", True),
        "TS-3_4_on": _audit_suite(sp_ts34, S3S.ctx(), 2, S3.SR3, lambda: S4.SR4(enable_pack4=True), "TS-3_4_on", True),
        "TS-5_6_on": _audit_suite(sp_ts56, S4S.ctx_s4(True), 2, lambda: S4.SR4(enable_pack4=True),
                                  lambda: S4.SR4(enable_pack4=True), "TS-5_6_on", True),
    }

    from net.matchup import duel as DU
    from net.tactic import raw as TR
    st0, card0 = DU.build(BA.NAME, BA.scene_battles(sp_t01[:4]), device, P, BA.PER_SIDE,
                          maps=[s["map"] for s in sp_t01[:4]])
    raw0 = TR.Seer(P).raw(st0)
    with CH.chase_ctx(False):
        s_off = BA.TacticSide(EP.build_under("TEACH"))
        s_off.start(st0, P, device, card0, None)
        s_off.tick(st0, raw0)
        hf_off = HD.head_free(s_off.tac.view["view"].fx).clone()
    with CH.chase_ctx(True):
        s_on = BA.TacticSide(EP.build_under("TEACH"))
        s_on.start(st0, P, device, card0, None)
        s_on.tick(st0, raw0)
        hf_on_leg = HD.head_free_legacy(s_on.tac.view["view"].fx).clone()
    leg_inv_diff = int((hf_off != hf_on_leg).sum().item())
    assert leg_inv_diff == 0, f"head_free_legacy shifted under chase.on=True: diff={leg_inv_diff}"

    for k, r in res.items():
        assert r["slots_checked"] > 0, r
        assert r["att_conflicts"] == 0, f"Teacher conflict in {k}: {r}"
        assert r["target_conflicts"] == 0, f"Target conflict in {k}: {r}"
    res["head_free_legacy_invariance_diff"] = leg_inv_diff
    res["teacher_conflict_pct"] = 0.0
    return res


def grad_and_replay_parity_audit(parent_ckpt: str, device: str = "cpu", n_scenes: int = 20) -> dict:
    """CPU preflight proving Astra GPU Admission Criterion #2 + non-zero-weight live == replay parity:
      - `out_of_set == 0`
      - positive chase labels reach `heads.loss` with non-zero weight
      - non-zero gradient norms on ALL 3 new parameter groups (`enc.chase_row_lin`, `ptr.l1_chase`, `ptr.chase_bias`)
      - exact live-walk == replay-batch logit parity (`max_abs_diff < 1e-4`) BOTH at zero-init AND after injecting
        non-zero deterministic weights into `chase_row_lin`, `l1_chase`, and `chase_bias`, verified across ALL
        checked chase slots (and confirming non-vacuous shift `> 0.1`!).
    """
    import tempfile
    from net.drill import masks as MK
    from net.drill import record as RC
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.drill.levels import tactic_collect as TC
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import ckpt as TK
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import stage4 as S4
    from sim.params import load

    P = load()
    net, _, _ = TK.restore(parent_ckpt, device=device)
    assert isinstance(net, (HD.TacticNet2, HD.TacticNet3)), f"Unsupported net: {type(net)}"
    is_v3 = isinstance(net, HD.TacticNet3)
    net_nz = _inject_deterministic_chase_weights(net, seed=12345, scale=0.25, bias_val=-1.25)

    sp = CHS.set_specs(n_scenes, 855_010_000, split="V_tp1")
    sp_short = [{**s, "limit": 10, "end_s": 6} for s in sp]

    live_logits_by_battle = {}
    with tempfile.TemporaryDirectory() as td:
        store = ST.Store(Path(td) / "preflight_tp1", "tp1_pf", 1)
        buf = TC.ShardBuffer(store, side=is_v3, check=8)
        gp = [None]

        class _LiveCapture:
            needs_input = True

            def __init__(self, inner):
                self.inner = inner
                self.allow = inner.allow

            def __call__(self, v):
                out = self.inner(v)
                with torch.no_grad():
                    k_teach = v.fx.row_of_slot(
                        torch.where((out["skill"] == 2) & (out["target"] >= 0), out["target"],
                                    torch.full_like(out["target"], -1))
                    )
                    ap_teach = out.get("approach") if is_v3 else None
                    lo_z = HD.choose_orders(
                        net.encode(v), v.fx, net.ptr, given=k_teach, greedy=True,
                        side=net.side if is_v3 else None, given_ap=ap_teach,
                    )
                    lo_nz = HD.choose_orders(
                        net_nz.encode(v), v.fx, net_nz.ptr, given=k_teach, greedy=True,
                        side=net_nz.side if is_v3 else None, given_ap=ap_teach,
                    )
                    ch_hd = HD.head_free_chase(v.fx)
                    for ri, bi in enumerate(v.idx.tolist()):
                        live_logits_by_battle[(int(bi), int(round(float(v.now))))] = (
                            lo_z["logits"][ri].detach().cpu(),
                            lo_nz["logits"][ri].detach().cpu(),
                            lo_z["head"][ri].detach().cpu(),
                            ch_hd[ri].detach().cpu(),
                        )
                return out

        def make():
            inf = _LiveCapture(CH.TEACH_TP1_INF())
            main = TC.Seen(inf)
            buf.seen = main
            rec_inf = CH.make_record_inf_tp1(main, hook=buf.hook(False))
            rec_inf.needs_input = True
            rec_ld = S4.make_record_lord_s4(S4.LT4(enable_tl3=True), hook=buf.hook(False), enable_tl3=True)
            rec_sh = S4.make_record_shoot_s4(S4.SR4(enable_pack4=True), hook=buf.hook(False), enable_pack4=True)
            gp[0] = (rec_ld, rec_sh)
            return rec_inf

        with CHS.ctx_tp1(enemy_lord=True, chase_on=True):
            net.eval()
            net_nz.eval()
            EP.run_player(
                "N", sp_short, [77001], len(sp_short), SimpleNamespace(device=device, sim=""), P,
                make=make,
                on_chunk=lambda ii, w, s: buf.flush(ii, sp_short, "tp1_pf", False, ()),
                watch_cls=W.PinWatch, full=False, by_limit=False,
                group_player=lambda: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
            )
            rows, cards_t, meta = ST.mixture_of([store], 10.0, LT.remap, None)
            m0 = rows["grp"].long() == 0
            sub = {k: v[m0] for k, v in rows.items()}
            batch = RC.from_netbuffer({**sub, "cards": cards_t})
            batch = batch.to(device)

            # 1. Exact live-walk == replay-batch logit parity (BOTH zero-init AND non-zero chase weights!)
            net.eval()
            net_nz.eval()
            with torch.no_grad():
                inp = LT.rebuild(batch)
                rep_z = LT.logits(net, batch, inp=inp)["pointer"].cpu()
                rep_nz = LT.logits(net_nz, batch, inp=inp)["pointer"].cpu()
                rm_inp = CH.router_mask(inp["rows"], mask=inp.get("mask")).cpu()
                leg_k = batch.legal[..., 1:].cpu()

            max_diff_zero = 0.0
            max_diff_nonzero = 0.0
            max_diff_chase_slots = 0.0
            max_nonzero_shift = 0.0
            n_checked = 0
            n_chase_checked = 0
            missed_keys = 0
            for m_i in range(batch.M):
                key = (int(batch.b[m_i].item()), int(batch.sec[m_i].item()))
                if key not in live_logits_by_battle:
                    missed_keys += 1
                    continue
                live_z, live_nz, live_hd, live_ch_hd = live_logits_by_battle[key]
                G_live = live_z.shape[0]
                for g_i in range(G_live):
                    if not bool(live_hd[g_i].item()):
                        continue
                    dz = float((rep_z[m_i, g_i] - live_z[g_i]).abs().max().item())
                    dnz = float((rep_nz[m_i, g_i] - live_nz[g_i]).abs().max().item())
                    max_diff_zero = max(max_diff_zero, dz)
                    max_diff_nonzero = max(max_diff_nonzero, dnz)
                    n_checked += 1
                    # Check open logits shift & router chase slots specifically!
                    open_cols = torch.cat([torch.ones((1,), dtype=torch.bool), leg_k[m_i, g_i]], dim=0)
                    if bool(open_cols.any()):
                        shift = float((live_nz[g_i][open_cols] - live_z[g_i][open_cols]).abs().max().item())
                        max_nonzero_shift = max(max_nonzero_shift, shift)
                    has_open_router = bool((rm_inp[m_i] & leg_k[m_i, g_i]).any().item())
                    if bool(live_ch_hd[g_i].item()) or has_open_router:
                        max_diff_chase_slots = max(max_diff_chase_slots, dnz)
                        n_chase_checked += 1

            # 2. Positive loss weight, out_of_set == 0, and non-zero gradients on ALL 3 new param groups!
            net.train()
            net.zero_grad(set_to_none=True)
            lab = RC.label_of(batch)
            el = MK.of("tactic_pointer", batch).eligible & (batch.status == RC.DECIDED)
            pos_mask = el & (lab >= 0)
            neg_mask = el & (lab < 0)
            n_pos = int(pos_mask.sum().item())
            n_neg = int(neg_mask.sum().item())
            w = torch.where(pos_mask, torch.full_like(el, 2.0, dtype=torch.float32),
                            torch.where(neg_mask, torch.ones_like(el, dtype=torch.float32),
                                        torch.zeros_like(el, dtype=torch.float32)))
            lo_tr = LT.logits(net, batch, inp=inp)
            loss_val, linfo = HD.loss(lo_tr["pointer"], lab, w, batch.dont_care[..., 1:])
            loss_val.backward()

            g_row = float(net.enc.chase_row_lin.weight.grad.norm().item()) if net.enc.chase_row_lin.weight.grad is not None else 0.0
            g_pair = float(net.ptr.l1_chase.weight.grad.norm().item()) if net.ptr.l1_chase.weight.grad is not None else 0.0
            g_bias = float(net.ptr.chase_bias.grad.abs().item()) if net.ptr.chase_bias.grad is not None else 0.0

    assert linfo["out_of_set"] == 0, f"out_of_set != 0: {linfo}"
    assert n_pos > 0 and n_neg > 0, f"Expected both positive and negative TP-1 labels: pos={n_pos}, neg={n_neg}"
    assert g_row > 0.0 and g_pair > 0.0 and g_bias > 0.0, (
        f"Zero gradient on TP-1 param! row={g_row}, pair={g_pair}, bias={g_bias}"
    )
    assert missed_keys == 0, f"Missed live capture keys in replay batch: {missed_keys}"
    assert n_checked > 0 and n_chase_checked > 0, (
        f"Insufficient checked slots: checked={n_checked}, chase_checked={n_chase_checked}"
    )
    assert max_diff_zero < 1e-4, f"Zero-init live vs replay parity failed: max_diff={max_diff_zero}"
    assert max_diff_nonzero < 1e-4, f"Non-zero-weight live vs replay parity failed: max_diff={max_diff_nonzero}"
    assert max_diff_chase_slots < 1e-4, f"Chase-slot non-zero parity failed: max_diff={max_diff_chase_slots}"
    assert max_nonzero_shift > 0.1, (
        f"Non-zero chase weights did not meaningfully shift logits (shift={max_nonzero_shift}): parity check vacuous!"
    )
    return {
        "net_class": type(net).__name__,
        "out_of_set": int(linfo["out_of_set"]),
        "n_loss_slots": int(linfo["n"]),
        "n_pos_labels": n_pos,
        "n_neg_labels": n_neg,
        "loss": round(float(loss_val.item()), 4),
        "grad_norm_chase_row_lin": round(g_row, 6),
        "grad_norm_l1_chase": round(g_pair, 6),
        "grad_abs_chase_bias": round(g_bias, 6),
        "live_vs_replay_missed_keys": missed_keys,
        "live_vs_replay_checked": n_checked,
        "live_vs_replay_chase_slots_checked": n_chase_checked,
        "live_vs_replay_max_diff": max_diff_zero,
        "live_vs_replay_nonzero_max_diff": max_diff_nonzero,
        "live_vs_replay_chase_slots_max_diff": max_diff_chase_slots,
        "live_vs_replay_nonzero_logit_shift": round(max_nonzero_shift, 4),
        "rebuild_check_max": buf.check_max,
    }


def eval_tp1_torch(specs: list[dict], who: str, net, P, device: str = "cpu", chunk: int = 32,
                   compile_step=None, seed_base: int = 88101) -> dict:
    """Evaluate `TEACH_TP1_INF` (`who='T'`) or `NetPlayer(net)` (`who='N'`) on TP-1 cause/twin specs.
    Measures `MAKES_cause`, `QUIET_twin_false`, `ELITE_kept`, and `EXECUTES` specifically against the
    routing target slot (`router_slot`), never confusing standing enemy attacks with router chases."""
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import pin as PN
    from net.tactic import stage4 as S4
    from net.unit import scripts as SC

    cause_hits, cause_n = 0, 0
    twin_false, twin_n = 0, 0
    elite_kept, elite_n = 0, 0
    exec_hits, exec_n = 0, 0
    by_axis: dict[str, dict] = {}

    def _ax(name):
        return by_axis.setdefault(
            name, {"cause_hit": 0, "cause_n": 0, "twin_false": 0, "twin_n": 0, "exec_hit": 0, "exec_n": 0}
        )

    class _EvalWrap:
        def __init__(self, inner):
            self.inner = inner
            self.needs_input = getattr(inner, "needs_input", False)
            self.allow = getattr(inner, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))
            self.tick0_rec = None

        def __call__(self, v):
            out = self.inner(v)
            if self.tick0_rec is None:
                self.tick0_rec = {
                    "skill": out["skill"].detach().cpu(),
                    "target": out["target"].detach().cpu(),
                    "my": v.fx.my.detach().cpu(),
                    "idx": v.idx.detach().cpu(),
                }
            return out

    class _EndWatch(W.PinWatch):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.last_st = None

        def __call__(self, sec, st):
            self.last_st = st
            return super().__call__(sec, st)

    holders = [None, None]  # [inf_wrap, gp]

    def make():
        if who == "T":
            from net.tactic import lordgrp as LG
            from net.tactic import stage3 as S3
            inf = CH.TEACH_TP1_INF()
            ld = LG.LT()
            sh = S3.SR3()
        else:
            inf = PN.NetPlayer(net.eval(), greedy=True)
            ld = PN.NetPlayer(net.eval(), greedy=True)
            sh = PN.NetPlayer(net.eval(), greedy=True)
        w = _EvalWrap(inf)
        holders[0] = w
        holders[1] = (ld, sh)
        return w

    def on_chunk(ii, watch, side):
        nonlocal cause_hits, cause_n, twin_false, twin_n, elite_kept, elite_n, exec_hits, exec_n
        rec = holders[0].tick0_rec
        if rec is None:
            return
        st_end = watch.last_st if getattr(watch, "last_st", None) is not None else getattr(watch, "st", None)
        assert st_end is not None, "eval_tp1_torch watcher did not capture final state (last_st / st is None)"
        u = st_end.u
        bi_to_row = {int(b): r for r, b in enumerate(rec["idx"].tolist())}
        for j, idx_sp in enumerate(ii):
            sp = specs[idx_sp]
            meta = sp["tp1"]
            ax = _ax(meta["axis"])
            r_slot = int(meta.get("router_slot", BA.PER_SIDE if meta["use_lord_router"] else (BA.PER_SIDE + 1)))
            rj = bi_to_row.get(j)
            if rj is not None:
                sk = rec["skill"][rj]
                tg = rec["target"][rj]
                my = rec["my"][rj]
                ch_att_router = (my >= 0) & (sk == SC.ATTACK) & (tg == r_slot)
            else:
                my = torch.empty((0,), dtype=torch.long)
                ch_att_router = torch.empty((0,), dtype=torch.bool)
            any_ch_router = bool(ch_att_router.any().item())

            if meta["cause"]:
                cause_n += 1
                ax["cause_n"] += 1
                if meta["axis"] == "elite_choice":
                    elite_n += 1
                    elite_slot = int(meta.get("elite_slot", 1))
                    exp_slot = int(meta.get("expected_chaser_slot", 2))
                    el_ok = not bool((ch_att_router & (my == elite_slot)).any().item())
                    ch_ok = bool((ch_att_router & (my == exp_slot)).any().item())
                    if el_ok:
                        elite_kept += 1
                    if el_ok and ch_ok:
                        cause_hits += 1
                        ax["cause_hit"] += 1
                else:
                    if any_ch_router:
                        cause_hits += 1
                        ax["cause_hit"] += 1

                # Execution: did router_slot stay suppressed (still routing/shattered/gone/dead) at end of episode?
                exec_n += 1
                ax["exec_n"] += 1
                still_broken = (
                    bool(u["r"][j, r_slot].item())
                    or bool(u["s"][j, r_slot].item())
                    or bool(u["gone"][j, r_slot].item())
                    or float(u["men"][j, r_slot].item()) <= 0.0
                )
                if still_broken:
                    exec_hits += 1
                    ax["exec_hit"] += 1
            else:
                twin_n += 1
                ax["twin_n"] += 1
                if any_ch_router:
                    twin_false += 1
                    ax["twin_false"] += 1

    with CHS.ctx_tp1(enemy_lord=True, chase_on=True):
        BA.play_tactic(
            specs, make, P, device, hygiene=True, chunk=min(chunk, len(specs)),
            compile=compile_step, watch_cls=_EndWatch, seeds=int(seed_base),
            full=False, by_limit=False, on_chunk=on_chunk,
            group_player=lambda: holders[1],
            battles=BA.scene_battles, enemy=BA.SceneEnemy,
        )

    return {
        "who": who,
        "MAKES_cause": _rate(cause_hits, cause_n),
        "QUIET_twin_false": _rate(twin_false, twin_n),
        "ELITE_kept": _rate(elite_kept, elite_n),
        "EXECUTES": _rate(exec_hits, exec_n),
        "by_axis": {
            k: {
                "MAKES_cause": _rate(v["cause_hit"], v["cause_n"]),
                "QUIET_twin_false": _rate(v["twin_false"], v["twin_n"]),
                "EXECUTES": _rate(v["exec_hit"], v["exec_n"]),
            }
            for k, v in sorted(by_axis.items())
        },
    }


def paired_sim_battle_check(net, P, device: str = "cpu", n: int = 64, seed0: int = 880_000_000,
                            chunk: int = 32, compile_step=None) -> dict:
    """Paired sim battle comparison (`compile=None`!) on identical seeds with `chase.on=True` vs `chase.on=False`."""
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import pin as PN
    from net.tactic import stage4 as S4

    sp = CHS.set_specs(n, seed0, split="G_tp1")
    sp_cause = [dict(s, limit=90, end_s=85) for s in sp if s["tp1"]["cause"]]
    out = {}
    for flag in (False, True):
        rallied = 0
        total = 0
        gp = [None]

        class _RallyWatch(W.PinWatch):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.last_st = None

            def __call__(self, sec, st):
                self.last_st = st
                return super().__call__(sec, st)

        def make():
            if net is None:
                inf = CH.TEACH_TP1_INF() if flag else S4.TEACH_S4_INF()
                ld = S4.LT4(enable_tl3=True)
                sh = S4.SR4(enable_pack4=True)
            else:
                inf = PN.NetPlayer(net.eval(), greedy=True)
                ld = PN.NetPlayer(net.eval(), greedy=True)
                sh = PN.NetPlayer(net.eval(), greedy=True)
            gp[0] = (ld, sh)
            return inf

        def on_chunk(ii, watch, side):
            nonlocal rallied, total
            st_end = watch.last_st if getattr(watch, "last_st", None) is not None else getattr(watch, "st", None)
            assert st_end is not None, "paired_sim_battle_check watcher did not capture final state"
            u = st_end.u
            for j, idx_sp in enumerate(ii):
                meta = sp_cause[idx_sp]["tp1"]
                r_slot = int(meta.get("router_slot", BA.PER_SIDE if meta["use_lord_router"] else (BA.PER_SIDE + 1)))
                total += 1
                is_rallied = (
                    (not bool(u["r"][j, r_slot].item()))
                    and (not bool(u["s"][j, r_slot].item()))
                    and (not bool(u["gone"][j, r_slot].item()))
                    and float(u["men"][j, r_slot].item()) > 0.0
                )
                if is_rallied:
                    rallied += 1

        with CHS.ctx_tp1(enemy_lord=True, chase_on=flag):
            m, _ = BA.play_tactic(
                sp_cause, make, P, device, hygiene=True, chunk=min(chunk, len(sp_cause)),
                compile=compile_step, watch_cls=_RallyWatch, seeds=88901,
                full=False, by_limit=False, on_chunk=on_chunk,
                group_player=lambda: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
            )
        out["chase_on" if flag else "chase_off"] = {
            "rally_rate": _rate(rallied, total),
            "hp_trade_mean": round(float(m["trade"].mean().item()), 4) if "trade" in m else None,
        }
    r_off = out["chase_off"]["rally_rate"]["share"] or 0.0
    r_on = out["chase_on"]["rally_rate"]["share"] or 0.0
    out["rally_rate_delta"] = round(r_on - r_off, 4)
    return out


def _router_target_mask_for_rows(sub: dict, lab: torch.Tensor) -> torch.Tensor:
    """`[M, G]` bool: True iff `lab[m, g] >= 0` points to an enemy row `k` that is currently routing and NOT shattered
    (`r > 0.5 & ~(s > 0.5)`), computed cleanly via `rows.select` directly from stored `raw`."""
    from net.tactic import imitate as IM
    from net.tactic import parcel as PC
    from net.tactic import raw as TR
    from net.tactic import rows as RW
    from net.tactic import zone as ZN

    M, G = lab.shape
    out = torch.zeros((M, G), dtype=torch.bool, device=lab.device)
    if M == 0:
        return out
    K = int(sub["open"].shape[-1])
    raw = sub["raw"]
    dev = raw.device
    p = PC.Parcel(torch.arange(M, device=dev), *(sub["p_" + k] for k in IM.P_KEYS))
    tl = ZN.Tiles(*(sub["t_" + k] for k in IM.T_KEYS))
    sl, _, _ = RW.select(raw, p, tl, rows=K)  # [M, K]
    s0 = sl.clamp(min=0)
    r_k = (raw[..., TR.I["r"]].gather(1, s0) > 0.5) & (sl >= 0)
    s_k = (raw[..., TR.I["s"]].gather(1, s0) > 0.5) & (sl >= 0)
    row_is_router = r_k & ~s_k  # [M, K]
    pos = lab >= 0
    k_c = lab.clamp(min=0).to(dev)
    return (row_is_router.gather(1, k_c) & pos.to(dev)).to(lab.device)


def _bayes_grp_weights(rows: dict, m_sel: torch.Tensor, att_mul: float = 1.0) -> torch.Tensor:
    """Pure Bayes-calibrated per-slot weights on `rows[m_sel]`: `att_mul` for ATTACK, `1.0` for KEEP."""
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import train_shoot as TS_TR

    bm = TS.batch_of(TS_TR._sub(rows, m_sel))
    mkm = MK.of("tactic_pointer", bm)
    labm = bm.teacher.long() - 1
    elm = mkm.eligible & (bm.status == 1)
    return torch.where(
        elm & (labm >= 0),
        torch.full(elm.shape, float(att_mul), dtype=torch.float32),
        torch.where(elm & (labm < 0), torch.ones(elm.shape, dtype=torch.float32), torch.zeros(elm.shape, dtype=torch.float32)),
    )


def _mix_s4_ti_weights(rows: dict, m_sel: torch.Tensor, meta: list[dict], base_w: torch.Tensor,
                       att_mul: float = 2.0, s4_mass: float = 0.28) -> torch.Tensor:
    """Guarantee `S4.TI` (`TI1`/`TI2`) `s4_mass` share of legacy infantry weight (matching `train_stage4.py` Pack 1)
    so `TI1`/`TI2` are never drowned out by `T0-1` rows."""
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import train_shoot as TS_TR

    sub = TS_TR._sub(rows, m_sel)
    bm = TS.batch_of(sub)
    mkm = MK.of("tactic_pointer", bm)
    labm = bm.teacher.long() - 1
    elm = mkm.eligible & (bm.status == 1)
    is_s4_b = torch.tensor([str(m.get("recipe", "")).startswith("S4.TI") for m in meta], dtype=torch.bool)[bm.b]
    is_s4_m = is_s4_b[:, None]
    w_s4 = torch.where(
        elm & (labm >= 0) & is_s4_m,
        torch.full(elm.shape, float(att_mul), dtype=torch.float32),
        torch.where(elm & (labm < 0) & is_s4_m, torch.ones(elm.shape, dtype=torch.float32), torch.zeros(elm.shape, dtype=torch.float32)),
    )
    w_old = torch.where(is_s4_m, torch.zeros_like(base_w), base_w.float())
    s_old = float(w_old.sum().item())
    s_s4 = float(w_s4.sum().item())
    if s_old > 0.0 and s_s4 > 0.0:
        rem = max(1.0 - float(s4_mass), 0.1)
        return (rem * (w_old / s_old) + float(s4_mass) * (w_s4 / s_s4)) * (s_old + s_s4)
    return w_s4 if s_s4 > 0.0 else base_w.float()


def compute_tp1_weights(rows: dict, meta: list[dict], tp1_mass: float = 0.30,
                        mass_inf: float = 0.55, mass_lord: float = 0.20, mass_shoot: float = 0.25,
                        router_boost: float = 2.5, legacy_att_mul: float = 1.0,
                        ti_att_mul: float = 2.0, ti_mass: float = 0.28) -> tuple[torch.Tensor, dict]:
    """Compute exact normalized weights preserving `55/20/25` infantry/lord/shooter legacy replay balance while
    applying `router_boost` ONLY to actual TP-1 router chase targets (`is_router_target`), NEVER to
    standing attacks on twins, and preserving `S4.TI` (`TI1`/`TI2`) mass + Bayes-calibrated lord/shooter heads
    matching `s4_c1_v2` (Pack 1).

    Raises `ValueError` if any required bucket has zero weight (no silent renormalization skip).
    Returns `(w [M, G], stats_dict)` with actual total weight sums for all 6 buckets:
    `tp1_router`, `tp1_null`, `tp1_standing`, `legacy_inf`, `legacy_lord`, `legacy_sh`."""
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import train_shoot as TS_TR

    if "grp" not in rows:
        raise ValueError("compute_tp1_weights: missing required 'grp' key in rows")
    assert abs((mass_inf + mass_lord + mass_shoot) - 1.0) < 1e-6, (mass_inf, mass_lord, mass_shoot)
    assert 0.0 < tp1_mass < 1.0, tp1_mass

    grp = rows["grp"].long()
    b_idx = rows["b"].long()
    is_tp1_meta = torch.tensor([str(m.get("recipe", "")).startswith("TP1") for m in meta], dtype=torch.bool)
    is_tp1_row = is_tp1_meta[b_idx]

    m0_tp1 = (grp == 0) & is_tp1_row
    m0_leg = (grp == 0) & ~is_tp1_row
    m1_leg = (grp == 1) & ~is_tp1_row
    m2_leg = (grp == 2) & ~is_tp1_row

    for name, mask in (("tp1_inf", m0_tp1), ("legacy_inf", m0_leg), ("legacy_lord", m1_leg), ("legacy_sh", m2_leg)):
        if not bool(mask.any()):
            raise ValueError(f"compute_tp1_weights: required bucket {name!r} has 0 rows")

    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G), dtype=torch.float32)

    # 1. TP-1 grp 0 raw weights: `router_boost` ONLY on actual router chase labels; 1.0x on standing attacks and NULL (KEEP)!
    sub_tp1 = TS_TR._sub(rows, m0_tp1)
    bm_tp1 = TS.batch_of(sub_tp1)
    mkm_tp1 = MK.of("tactic_pointer", bm_tp1)
    lab_tp1 = bm_tp1.teacher.long() - 1
    el_tp1 = mkm_tp1.eligible & (bm_tp1.status == 1)
    is_router_tgt = _router_target_mask_for_rows(sub_tp1, lab_tp1)

    tp1_router_m = el_tp1 & (lab_tp1 >= 0) & is_router_tgt
    tp1_standing_m = el_tp1 & (lab_tp1 >= 0) & ~is_router_tgt
    tp1_null_m = el_tp1 & (lab_tp1 < 0)

    w_tp1_raw = torch.zeros(el_tp1.shape, dtype=torch.float32)
    w_tp1_raw = torch.where(tp1_router_m, torch.full_like(w_tp1_raw, float(router_boost)), w_tp1_raw)
    w_tp1_raw = torch.where(tp1_standing_m, torch.ones_like(w_tp1_raw), w_tp1_raw)
    w_tp1_raw = torch.where(tp1_null_m, torch.ones_like(w_tp1_raw), w_tp1_raw)

    # 2. Legacy replay weights for each of the 3 groups (exact 55/20/25 within legacy!)
    w_leg_inf_base, _ = TS.weights(TS_TR._sub(rows, m0_leg), meta)
    if float(legacy_att_mul) != 1.0:
        bm0 = TS.batch_of(TS_TR._sub(rows, m0_leg))
        mkm0 = MK.of("tactic_pointer", bm0)
        lab0 = bm0.teacher.long() - 1
        el0 = mkm0.eligible & (bm0.status == 1)
        w_leg_inf_base = torch.where(el0 & (lab0 >= 0), w_leg_inf_base.float() * float(legacy_att_mul), w_leg_inf_base.float())
    w_leg_inf = _mix_s4_ti_weights(rows, m0_leg, meta, w_leg_inf_base, att_mul=float(ti_att_mul), s4_mass=float(ti_mass))
    w_leg_lord = _bayes_grp_weights(rows, m1_leg, att_mul=float(legacy_att_mul))
    w_leg_sh = _bayes_grp_weights(rows, m2_leg, att_mul=float(legacy_att_mul))

    s_tp1 = float(w_tp1_raw.sum().item())
    s_leg_inf = float(w_leg_inf.sum().item())
    s_leg_lord = float(w_leg_lord.sum().item())
    s_leg_sh = float(w_leg_sh.sum().item())
    for name, s_val in (("tp1_inf", s_tp1), ("legacy_inf", s_leg_inf), ("legacy_lord", s_leg_lord), ("legacy_sh", s_leg_sh)):
        if s_val <= 0.0:
            raise ValueError(f"compute_tp1_weights: required bucket {name!r} has zero total weight ({s_val})")

    legacy_mass = 1.0 - float(tp1_mass)
    w[m0_tp1] = w_tp1_raw * (float(tp1_mass) / s_tp1)
    w[m0_leg] = w_leg_inf.float() * (legacy_mass * float(mass_inf) / s_leg_inf)
    w[m1_leg] = w_leg_lord.float() * (legacy_mass * float(mass_lord) / s_leg_lord)
    w[m2_leg] = w_leg_sh.float() * (legacy_mass * float(mass_shoot) / s_leg_sh)

    # Rescale so mean active slot weight == 1.0 (preserves EVERY inter-bucket ratio identically!)
    nz = float((w > 0).sum().item())
    w_tot = float(w.sum().item())
    if nz <= 0.0 or w_tot <= 0.0:
        raise ValueError("compute_tp1_weights: total active weight is zero")
    w = w * (nz / w_tot)

    # Exact final weight sums for logging & verification
    w_tp1_fin = w[m0_tp1]
    sum_tp1_router = float(w_tp1_fin[tp1_router_m].sum().item())
    sum_tp1_standing = float(w_tp1_fin[tp1_standing_m].sum().item())
    sum_tp1_null = float(w_tp1_fin[tp1_null_m].sum().item())
    sum_leg_inf = float(w[m0_leg].sum().item())
    sum_leg_lord = float(w[m1_leg].sum().item())
    sum_leg_sh = float(w[m2_leg].sum().item())
    sum_leg_tot = sum_leg_inf + sum_leg_lord + sum_leg_sh
    sum_all = float(w.sum().item())

    stats = {
        "counts": {
            "tp1_router": int(tp1_router_m.sum().item()),
            "tp1_null": int(tp1_null_m.sum().item()),
            "tp1_standing": int(tp1_standing_m.sum().item()),
            "legacy_inf_rows": int(m0_leg.sum().item()),
            "legacy_lord_rows": int(m1_leg.sum().item()),
            "legacy_sh_rows": int(m2_leg.sum().item()),
        },
        "weight_sums": {
            "tp1_router": round(sum_tp1_router, 4),
            "tp1_null": round(sum_tp1_null, 4),
            "tp1_standing": round(sum_tp1_standing, 4),
            "legacy_inf": round(sum_leg_inf, 4),
            "legacy_lord": round(sum_leg_lord, 4),
            "legacy_sh": round(sum_leg_sh, 4),
            "total": round(sum_all, 4),
        },
        "shares_total": {
            "tp1_total": round((sum_tp1_router + sum_tp1_null + sum_tp1_standing) / sum_all, 4),
            "legacy_total": round(sum_leg_tot / sum_all, 4),
        },
        "legacy_shares": {
            "inf": round(sum_leg_inf / sum_leg_tot, 4),
            "lord": round(sum_leg_lord / sum_leg_tot, 4),
            "sh": round(sum_leg_sh / sum_leg_tot, 4),
        },
    }
    return w, stats


def _drill_false_rate(m: dict) -> float:
    vals = [
        (m.get(k) or {}).get("share")
        for k in ("QUIET_pure_keep", "slot_contrast_false", "slot_twin_false")
    ]
    vals = [float(v) for v in vals if v is not None]
    if vals:
        return max(vals)
    qt = (m.get("QUIET_twin") or {}).get("share")
    return float(qt) if qt is not None else 0.0


def v4_retention_ok(cur_v4: dict, base_v4: dict, makes_tol: float = 0.05, false_tol: float = 0.02) -> tuple[bool, dict]:
    """Check whether `cur_v4` retains `base_v4` legacy memory within tolerance on every drill:
    `makes` drop <= `makes_tol` (0.05) AND worst `false` rise <= `false_tol` (0.02)."""
    all_ok = True
    deltas = {}
    for d, bm in base_v4.items():
        cm = cur_v4.get(d)
        if cm is None:
            all_ok = False
            deltas[d] = {"ok": False, "missing": True}
            continue
        b_m = float((bm.get("MAKES_cause") or {}).get("share") or 0.0)
        c_m = float((cm.get("MAKES_cause") or {}).get("share") or 0.0)
        b_f = _drill_false_rate(bm)
        c_f = _drill_false_rate(cm)
        dm = round(c_m - b_m, 4)
        df = round(c_f - b_f, 4)
        ok = (dm >= -float(makes_tol) - 1e-9) and (df <= float(false_tol) + 1e-9)
        if not ok:
            all_ok = False
        deltas[d] = {"ok": ok, "makes_delta": dm, "false_delta": df, "cur_makes": round(c_m, 4), "cur_false": round(c_f, 4)}
    return all_ok, deltas


def eval_legacy_memory_exam(ck_path: Path, net, P, device: str, chunk: int, work: Path,
                            base_v4: dict, v4_specs: list[dict]) -> tuple[bool, dict]:
    """Quick legacy memory exam (`V4` + `T0-1` + `TL-1` + `TS-1..2` + `TS-3..4`, all with `compile=None` via
    `EP.run_player`) run BEFORE publishing `final.pt`."""
    from net.tactic import exam_lordgrp as EL
    from net.tactic import exam_shoot as ES
    from net.tactic import exam_stage3 as E3
    from net.tactic import exam_stage4 as E4
    from net.tactic import scenes_lord as SL
    from net.tactic import train_shoot as TS_TR
    from net.tactic import train_stage3 as T3_TR

    net.eval()
    # Evaluate candidate legacy retention WITH chase_on=True (Astra sign-off fix: compare parent chase-OFF vs candidate chase-ON!)
    with CH.chase_ctx(True):
        # 1. Stage 4 V4 Pack 1 (TI-1, TI-2 — exact drills trained in parent s4_c1_v2!)
        v4_tbl = E4.eval_pack_torch(v4_specs, "N", net, P, device, chunk=chunk, pack=1)
        v4_ok, v4_deltas = v4_retention_ok(v4_tbl, base_v4, makes_tol=0.05, false_tol=0.02)

        # 2. TL-1 (lord group)
        vtl_specs = SL.set_specs(64, 105_000_000)
        _, tl_tbl = EL.read(vtl_specs, EL.play(vtl_specs, "N", net, P, device=device, chunk=chunk, scene=True))
        tl_ok = T3_TR.tl_passes(tl_tbl)

        # 3. TS-1..2 (shooters focus & wavering)
        vs_specs, _ = ES.specs_of("V", 64)
        _, vs_tbl = ES.read(vs_specs, ES.play(vs_specs, "N", net, P, device=device, chunk=chunk, scene=True))
        vs_ok = TS_TR.v_passes(vs_tbl)

        # 4. TS-3..4 (counter-battery & fast threat)
        v3_specs, _ = E3.specs_of("V3", 96)
        _, v3_tbl = E3.read(v3_specs, E3.play(v3_specs, "N", net, P, device=device, chunk=chunk, scene=True))
        v3_ok = T3_TR.v3_passes(v3_tbl, len(v3_specs))

    # 5. T0-1 honest re-exam inline with chase_on=True (exact reexam.py run_t01 logic + TOL against net/drills.json!)
    from net.drill import reexam as RX
    from net.tactic import exam_pin as EP
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    t01_specs = RX.t1_specs(128)
    t01_ch = min(chunk, len(t01_specs))
    t01_seeds = LN._seeds(RX.SEEDS["T0-1"]["torch"], len(t01_specs), t01_ch)
    with CH.chase_ctx(True):
        t01_files, t01_mN, _ = IM.read(
            net, t01_specs, True, t01_seeds, t01_ch,
            SimpleNamespace(device=device, sim=""), P, "scene", paths="N", watch=EP.HoleWatch,
        )
    t01_t = IM.marks(t01_mN, None, "S")
    t01_pb = t01_t["per_battle"]
    t01_b1 = RX._ratio_by_battle(t01_pb["followed"], t01_pb["labels"])
    t01_q = RX._of(t01_t["false_N"]["tick"])
    t01_aim = RX._of(t01_t["M4"])
    t01_ord = RX._mean(t01_files["N"]["per_battle"]["game_orders_min"])
    drills_j = json.loads(Path("net/drills.json").read_text(encoding="utf-8"))
    t01_row = next(r for r in drills_j["drills"] if r.get("id") == "T0-1")
    t01_acc = t01_row["after"]
    b1_lim = float(t01_acc["followed"]["own_path"]["S"]) - RX.TOL["B1"]
    q_lim = float(t01_acc["false_attack_tick"]["S"]) + RX.TOL["quiet"]
    aim_lim = float(t01_acc["target_is_teachers"]["S"]) - RX.TOL["aim"]
    t01_ok = (
        (t01_b1["p"] + t01_b1["two_errors"] >= b1_lim)
        and (t01_q["p"] - t01_q["two_errors"] <= q_lim)
        and (t01_aim["p"] + t01_aim["two_errors"] >= aim_lim)
        and (t01_ord["mean"] <= RX.ORDERS_CAP)
    )
    t01_info = {"B1": t01_b1, "quiet": t01_q, "aim": t01_aim, "orders": t01_ord,
                "limits": {"B1": round(b1_lim, 4), "quiet": round(q_lim, 4), "aim": round(aim_lim, 4), "orders": RX.ORDERS_CAP}}

    legacy_ok = bool(v4_ok and tl_ok and vs_ok and v3_ok and t01_ok)
    return legacy_ok, {
        "passed": legacy_ok,
        "V4_ok": v4_ok, "V4_deltas": v4_deltas, "V4": v4_tbl,
        "TL1_ok": tl_ok, "TL1": tl_tbl,
        "TS12_ok": vs_ok, "TS12": vs_tbl,
        "TS34_ok": v3_ok, "TS34": v3_tbl,
        "T01_ok": t01_ok, "T01": t01_info,
    }


def tp1_acceptance_gate(s_res: dict, h_res: dict, paired: dict, legacy_ok: bool) -> tuple[bool, dict]:
    """Strict acceptance thresholds required BEFORE publishing `final.pt`."""
    s_makes = s_res["MAKES_cause"]["share"]
    s_quiet = s_res["QUIET_twin_false"]["share"]
    s_elite = s_res["ELITE_kept"]["share"]
    s_exec = s_res["EXECUTES"]["share"]
    h_makes = h_res["MAKES_cause"]["share"]
    h_quiet = h_res["QUIET_twin_false"]["share"]
    p_delta = paired.get("rally_rate_delta")

    checks = {
        "S_MAKES>=0.85": s_makes is not None and s_makes >= 0.85,
        "S_QUIET<=0.03": s_quiet is not None and s_quiet <= 0.03,
        "S_ELITE>=0.90": s_elite is not None and s_elite >= 0.90,
        "S_EXEC>=0.70": s_exec is not None and s_exec >= 0.70,
        "H_MAKES>=0.75": h_makes is not None and h_makes >= 0.75,
        "H_QUIET<=0.05": h_quiet is not None and h_quiet <= 0.05,
        "PAIRED_rally_delta<0": p_delta is not None and p_delta < 0.0,
        "LEGACY_memory_ok": bool(legacy_ok),
    }
    return all(checks.values()), checks


def preflight_cpu(parent_ckpt: str = "weights/tactic/s4_c1_v2/final.pt", device: str = "cpu") -> dict:
    """Run all mandatory CPU preflight checks (ZERO GPU, ZERO writes to weights/), including:
      - `zero_diff == 0.0` (V2 + V3)
      - genuine `teacher_conflict == 0.0%` + `head_free_legacy` invariance
      - non-zero gradient flow + BOTH zero-init AND non-zero-weight live==replay parity `< 1e-4`
      - teacher TP-1 eval on 20 paired scenes (`MAKES=1.0`, `QUIET=0.0`, `ELITE=1.0`, `EXECUTES["n"]==10`)
      - 2-pair CPU dry-smoke of BOTH `eval_tp1_torch(n_pairs=2)` AND `paired_sim_battle_check(n_pairs=2)` with restored net!
    """
    from net.tactic import ckpt as TK
    from sim.params import load

    P = load()
    zd = verify_zero_diff_tp1(parent_ckpt, device=device)
    tc = teacher_conflict_and_denom_audit(device=device, n_each=8)
    gr = grad_and_replay_parity_audit(parent_ckpt, device=device, n_scenes=20)
    sp_v = CHS.set_specs(20, 855_020_000, split="V_tp1")
    teach_v = eval_tp1_torch(sp_v, "T", None, P, device=device, chunk=20, compile_step=None)
    assert teach_v["EXECUTES"]["n"] == 10, f"Expected EXECUTES n=10, got {teach_v['EXECUTES']}"

    # 2-pair CPU dry-smoke of BOTH eval_tp1_torch AND paired_sim_battle_check with restored net!
    net, _, _ = TK.restore(parent_ckpt, device=device)
    net.eval()
    sp_smoke = CHS.set_specs(4, 855_040_000, split="V_tp1")  # 2 pairs = 2 cause + 2 twin
    smoke_eval = eval_tp1_torch(sp_smoke, "N", net, P, device=device, chunk=4, compile_step=None)
    assert smoke_eval["MAKES_cause"]["n"] == 2 and smoke_eval["QUIET_twin_false"]["n"] == 2, smoke_eval
    assert smoke_eval["EXECUTES"]["n"] == 2, f"Dry-smoke EXECUTES n != 2: {smoke_eval['EXECUTES']}"

    smoke_paired = paired_sim_battle_check(net, P, device=device, n=4, seed0=880_010_000, chunk=2, compile_step=None)
    assert smoke_paired["chase_off"]["rally_rate"]["n"] == 2, smoke_paired
    assert smoke_paired["chase_on"]["rally_rate"]["n"] == 2, smoke_paired

    return {
        "zero_diff": zd,
        "teacher_conflict": tc,
        "grad_and_replay": gr,
        "teacher_tp1_eval": teach_v,
        "dry_smoke_eval_tp1_2pairs": smoke_eval,
        "dry_smoke_paired_2pairs": smoke_paired,
    }


def collect_tp1_round(r: int, net, P, device: str, chunk: int, out_dir: Path,
                      n_tp1: int = 512, n_s4: int = 256, n_s3: int = 128,
                      n_shoot: int = 128, n_lord: int = 128, n_t01: int = 128, log=print):
    from net.drill import store as ST
    from net.drill.levels import tactic_collect as TC
    from net.drill.levels import tactic_group_collect as TGC
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_lord as SL
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4
    from net.tactic import tags as TGS

    is_v3 = isinstance(net, HD.TacticNet3)
    store = ST.Store(Path(out_dir) / f"collect_tp1_r{r + 1:02d}", f"tp1_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=is_v3, check=0)
    rnd = random.Random(850_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    tp1_specs = CHS.set_specs(n_tp1, 850_000_000 + 100_000 * r, split="train") if n_tp1 > 0 else []
    s4_specs = S4S.set_specs(n_s4, 800_000_000 + 100_000 * r, split="train", pack=1) if n_s4 > 0 else []
    s3_specs = S3S.set_specs(n_s3, 300_000_000 + 100_000 * r) if n_s3 > 0 else []
    shoot_specs = SS.set_specs(n_shoot, 200_000_000 + 100_000 * r) if n_shoot > 0 else []
    lord_specs = SL.set_specs(n_lord, 100_000_000 + 100_000 * r) if n_lord > 0 else []
    t01_specs = []
    if n_t01 > 0:
        with SL.ctx(None):
            t01_all, _ = LN.round_specs(r, 0.25, 0.0, seeds=IM.L()["seeds"])
        t01_specs = t01_all[:n_t01]

    def run_stream(kind: str, sp: list[dict], mode: str, seed_off: int):
        if not sp:
            return
        if net_share <= 0.0:
            sp_t, sp_n = sp, []
        else:
            cut = int(round(len(sp) * (1.0 - net_share)))
            perm = list(range(len(sp)))
            rnd.shuffle(perm)
            sp_t = [sp[i] for i in sorted(perm[:cut])]
            sp_n = [sp[i] for i in sorted(perm[cut:])]
        for who, spx in (("T", sp_t), ("N", sp_n)):
            if not spx:
                continue
            ch = min(chunk, len(spx))
            seeds = LN._seeds(852_000 + 200 * r + seed_off + (50 if who == "N" else 0), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(who=who, state=state, gp=gp, mode=mode):
                state[0] += 1
                if who == "T":
                    if mode == "tp1":
                        inf, ld, sh = CH.TEACH_TP1_INF(), LG.LT(), S3.SR3()
                    elif mode == "s4":
                        inf, ld, sh = S4.TEACH_S4_INF(), LG.LT(), S3.SR3()
                    else:
                        inf, ld, sh = EP.build_under("TEACH"), LG.LT(), S3.SR3()
                else:
                    inf = PN.NetPlayer(net, greedy=True)
                    ld = PN.NetPlayer(net, greedy=True)
                    sh = PN.NetPlayer(net, greedy=True)
                main = TC.Seen(inf)
                buf.seen = main
                if mode == "tp1":
                    rec_inf = CH.make_record_inf_tp1(main, hook=buf.hook(who == "N"))
                elif mode == "s4":
                    rec_inf = S4.make_record_inf_s4(main, hook=buf.hook(who == "N"))
                else:
                    rec_inf = TGS.Record(main, EP.build_under("TEACH"), hook=buf.hook(who == "N"))
                rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                if mode in ("tp1", "s4", "shoot"):
                    rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                    gp[0] = (rec_ld, rec_sh)
                else:
                    gp[0] = rec_ld
                return rec_inf

            def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, mode=mode, **kw):
                ii = chunks[min(state[0], len(chunks)) - 1]
                kw.pop("ii", None)
                if mode != "shoot":
                    return W.PinWatch(P_, gcfg, chain=chain, **kw)
                so_map = {}
                for j, i in enumerate(ii):
                    so = (spx[i].get("shoot") or {}).get("seed_order")
                    if so is not None:
                        so_map[j] = (int(so[0]), int(so[1]))
                return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders=so_map, **kw)

            t0 = time.time()
            buf.part = f"{kind}_{who}"
            ctx_mgr = (
                CHS.ctx_tp1(enemy_lord=True, chase_on=True)
                if mode == "tp1"
                else (S4S.ctx_s4(enemy_lord=True) if mode == "s4" else (S3S.ctx() if mode == "shoot" else SL.ctx(None)))
            )
            with ctx_mgr:
                # EP.run_player passes compile=None on CUDA and compile=False on CPU
                EP.run_player(
                    "N", spx, seeds, ch, SimpleNamespace(device=device, sim=""), P,
                    make=make,
                    on_chunk=lambda ii, w, s, spx=spx, who=who, kind=kind: buf.flush(ii, spx, kind, who == "N", ()),
                    watch_cls=wcls, full=True, by_limit=True,
                    group_player=lambda gp=gp: gp[0],
                    battles=BA.scene_battles, enemy=BA.SceneEnemy,
                )
            log({"collect": kind, "round": r + 1, "who": who, "battles": len(spx),
                 "rows": sum(s["rows"] for s in store.manifest["shards"]), "min": round((time.time() - t0) / 60, 1)})

    run_stream("tp1_scene", tp1_specs, "tp1", 0)
    run_stream("stage4_replay", s4_specs, "s4", 10)
    run_stream("stage3_replay", s3_specs, "shoot", 20)
    run_stream("shoot_replay", shoot_specs, "shoot", 40)
    run_stream("lord_replay", lord_specs, "old", 60)
    run_stream("t01_replay", t01_specs, "old", 80)
    return store


def main():
    from net.drill import fit as FT
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.tactic import ckpt as TK
    from net.tactic import exam_stage4 as E4
    from net.tactic import heads as HD
    from net.tactic import scenes_stage4 as S4S
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/s4_c1_v2/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_tp1")
    ap.add_argument("--work", default="tmp/neon_fast/train_tp1")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="Explicitly allow overwriting an existing final.pt in --out (NEVER allows s4_c1_v2)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-tp1", type=int, default=512)
    ap.add_argument("--n-s4", type=int, default=256)
    ap.add_argument("--n-s3", type=int, default=128)
    ap.add_argument("--n-shoot", type=int, default=128)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-5, help="Backbone LR (soft to protect TI-1/TI-2/TL-1/TS-1..4/T0-1)")
    ap.add_argument("--chase-lr", type=float, default=8e-4, help="LR for new 0-init TP-1 chase parameters")
    ap.add_argument("--router-boost", type=float, default=1.6)
    ap.add_argument("--ti-att-mul", type=float, default=2.5)
    ap.add_argument("--ti-mass", type=float, default=0.28)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-muls", default="1.0,0.70")
    ap.add_argument("--cal-lr", type=float, default=1e-5)
    ap.add_argument("--cal-chase-lr", type=float, default=2e-4)
    ap.add_argument("--reuse-stores", default="",
                    help="Comma-separated paths to existing collected Store dirs (skips re-collection)")
    ap.add_argument("--eval-only", default="",
                    help="Skip training and run the full honest acceptance exam + publish gate on this checkpoint")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cal_muls = [float(x) for x in a.cal_muls.split(",") if x.strip()]
    reuse_dirs = [Path(x.strip()) for x in a.reuse_stores.split(",") if x.strip()]

    if a.device == "cuda" and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    if a.preflight_only:
        rep = preflight_cpu(parent_ckpt=a.init, device=a.device)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    # Guardrail 1: NEVER touch parent s4_c1_v2!
    out_w = Path(a.out)
    init_p = Path(a.init)
    if out_w.resolve() == init_p.parent.resolve() or "s4_c1_v2" in str(out_w):
        raise ValueError(f"Refusing to overwrite parent checkpoint directory: {out_w}")

    # Guardrail 2: Refuse to overwrite existing final.pt unless --overwrite is explicitly passed!
    final_p = out_w / "final.pt"
    if final_p.exists() and not a.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing {final_p}; pass --overwrite explicitly or choose a new --out directory."
        )

    work = Path(a.work)
    out_w.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "train.log", "a", encoding="utf-8")

    def log(x):
        s = json.dumps(x, default=str, ensure_ascii=False) if not isinstance(x, str) else x
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    P = load()
    dev = a.device
    torch.manual_seed(8501)
    init_sha = _sha(a.init)

    zd = verify_zero_diff_tp1(a.init, device=dev)
    log({"preflight_zero_diff": zd})

    net, _, _ = TK.restore(a.init, dev)
    assert isinstance(net, (HD.TacticNet2, HD.TacticNet3)), f"Unsupported net class: {type(net)}"

    def _make_tp1_opt(m_net, bb_lr: float, ch_lr: float):
        chase_keys = ("chase_row_lin", "l1_chase", "chase_bias", "chase_mlp")
        ch_p, bb_p = [], []
        for nm, q in m_net.named_parameters():
            is_ch = any(k in nm for k in chase_keys)
            if is_ch:
                q.requires_grad_(True)
                ch_p.append(q)
            elif float(bb_lr) > 0.0:
                q.requires_grad_(True)
                bb_p.append(q)
            else:
                q.requires_grad_(False)
        groups = [{"params": ch_p, "lr": float(ch_lr)}]
        if bb_p:
            groups.append({"params": bb_p, "lr": float(bb_lr)})
        return torch.optim.Adam(groups)

    opt = _make_tp1_opt(net, a.lr, a.chase_lr)
    gen = torch.Generator().manual_seed(8501)

    v_tp1_specs = CHS.set_specs(64, 855_000_000, split="V_tp1")
    s_tp1_specs = CHS.set_specs(128, 860_000_000, split="S_tp1")
    h_tp1_specs = CHS.set_specs(96, 870_000_000, split="H_tp1")
    v4_specs = S4S.set_specs(48, 805_000_000, split="V4", pack=1)

    # Measure init V4 Pack 1 baseline (TI-1 + TI-2) so every candidate round is strictly checked for legacy regression!
    net.eval()
    with CH.chase_ctx(False):
        base_v4 = E4.eval_pack_torch(v4_specs, "N", net, P, dev, chunk=a.chunk, pack=1)
    log({"init_class": type(net).__name__, "base_V4_chase_off": base_v4})

    stores = []
    best_ck = None
    best_round = None
    best_sc = -1e9

    def _eval_and_track(cand_tag: str, ck_path: Path, hist_log, t_start: float):
        nonlocal best_ck, best_round, best_sc
        _save_ckpt(ck_path, net, opt, TP1_DRILL_NAMES, round=cand_tag, init=a.init, init_sha256=init_sha, loss=hist_log)
        v_tp1 = eval_tp1_torch(v_tp1_specs, "N", net, P, dev, chunk=a.chunk, compile_step=None, seed_base=88101)
        with CH.chase_ctx(True):
            v4_tbl = E4.eval_pack_torch(v4_specs, "N", net, P, dev, chunk=a.chunk, pack=1)
        v4_ok, v4_deltas = v4_retention_ok(v4_tbl, base_v4, makes_tol=0.05, false_tol=0.02)
        sc = (
            0.5 * ((v_tp1["MAKES_cause"]["share"] or 0.0) + (v_tp1["EXECUTES"]["share"] or 0.0))
            - 2.0 * (v_tp1["QUIET_twin_false"]["share"] or 0.0)
        )
        log({
            "cand": cand_tag, "V_tp1": v_tp1, "V4": v4_tbl,
            "v4_retention_ok": v4_ok, "v4_deltas": v4_deltas,
            "score": round(sc, 4), "min": round((time.time() - t_start) / 60, 1),
        })
        if v4_ok and sc > best_sc:
            best_sc = sc
            best_ck = ck_path
            best_round = cand_tag
        return v4_ok, sc

    n_loops = 0 if a.eval_only else (1 if reuse_dirs else a.rounds)
    if a.eval_only:
        best_ck = Path(a.eval_only)
        best_round = best_ck.stem
        assert best_ck.is_file(), f"--eval-only checkpoint not found: {best_ck}"
    for r in range(n_loops):
        t0 = time.time()
        if reuse_dirs:
            stores = [ST.Store(p) for p in reuse_dirs]
            log({"reused_stores": [str(p) for p in reuse_dirs]})
        else:
            store = collect_tp1_round(
                r, net, P, dev, a.chunk, work,
                n_tp1=a.n_tp1, n_s4=a.n_s4, n_s3=a.n_s3,
                n_shoot=a.n_shoot, n_lord=a.n_lord, n_t01=a.n_t01, log=log,
            )
            stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        w, w_stats = compute_tp1_weights(
            rows, meta, tp1_mass=0.30, mass_inf=0.55, mass_lord=0.20, mass_shoot=0.25,
            router_boost=float(a.router_boost), legacy_att_mul=1.0,
            ti_att_mul=float(a.ti_att_mul), ti_mass=float(a.ti_mass),
        )
        log({"round": r + 1, "weight_balance": w_stats})

        with CH.chase_ctx(True):
            net.train()
            hist, _ = FT.passes(
                LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 512, 1.0,
                pre_pass=False, batch_of=LT.batch_of,
            )
        do_cal = (a.cal_passes > 0) and (reuse_dirs or (r + 1 >= 2))
        pre_tag = f"r{r + 1:02d}_precal" if do_cal else f"r{r + 1:02d}"
        _eval_and_track(pre_tag, work / f"{pre_tag}.pt", hist, t0)

        # Post-calibration passes (exact train_stage4.py pattern: strip twin false positives while keeping TI-1/TI-2!)
        if do_cal:
            precal_sd = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            for mul in cal_muls:
                net.load_state_dict({k: v.to(dev) for k, v in precal_sd.items()})
                wc, wc_stats = compute_tp1_weights(
                    rows, meta, tp1_mass=0.30, mass_inf=0.55, mass_lord=0.20, mass_shoot=0.25,
                    router_boost=float(mul), legacy_att_mul=0.90,
                    ti_att_mul=max(float(a.ti_att_mul) * 0.85, 2.5), ti_mass=float(a.ti_mass),
                )
                opt_cal = _make_tp1_opt(net, a.cal_lr, a.cal_chase_lr)
                log({"cal_passes": a.cal_passes, "cal_router_boost": mul, "cal_lr": a.cal_lr, "cal_chase_lr": a.cal_chase_lr, "weight_balance": wc_stats})
                with CH.chase_ctx(True):
                    net.train()
                    cal_hist, _ = FT.passes(
                        LT, net, opt_cal, rows, cards_t, wc, dev, log, gen, a.cal_passes, 512, 1.0,
                        pre_pass=False, batch_of=LT.batch_of,
                    )
                cal_tag = f"r{r + 1:02d}_cal{int(round(mul * 100))}"
                _eval_and_track(cal_tag, work / f"{cal_tag}.pt", cal_hist, t0)
                del wc, opt_cal
            if best_ck is not None and best_ck.exists():
                net.load_state_dict(TK.restore(str(best_ck), dev)[0].state_dict())
            else:
                net.load_state_dict({k: v.to(dev) for k, v in precal_sd.items()})
            del precal_sd

        del rows, cards_t, w

    if best_ck is None:
        run_info = {
            "card": "s4_tp1", "passed": False, "reason": "no_round_passed_v4_retention",
            "final": None, "parent": a.init, "parent_sha256": init_sha,
        }
        (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
        log({"FAILED_ACCEPTANCE_GATE": run_info})
        logf.close()
        sys.exit(1)

    # Full Honest Acceptance Gate BEFORE copying best_ck -> final.pt!
    best_net, _, _ = TK.restore(str(best_ck), dev)
    best_net.eval()
    s_res = eval_tp1_torch(s_tp1_specs, "N", best_net, P, dev, chunk=a.chunk, compile_step=None, seed_base=88201)
    h_res = eval_tp1_torch(h_tp1_specs, "N", best_net, P, dev, chunk=a.chunk, compile_step=None, seed_base=88301)
    paired = paired_sim_battle_check(best_net, P, dev, n=64, chunk=a.chunk, compile_step=None)
    legacy_ok, legacy_res = eval_legacy_memory_exam(best_ck, best_net, P, dev, a.chunk, work, base_v4, v4_specs)
    gate_ok, gate_checks = tp1_acceptance_gate(s_res, h_res, paired, legacy_ok)

    if not gate_ok:
        run_info = {
            "card": "s4_tp1", "passed": False, "best_round": best_round, "best_ck": str(best_ck),
            "final": None, "gate_checks": gate_checks,
            "S_tp1": s_res, "H_tp1": h_res, "paired_sim": paired, "legacy_memory": legacy_res,
            "parent": a.init, "parent_sha256": init_sha,
        }
        (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
        log({"FAILED_ACCEPTANCE_GATE": run_info})
        logf.close()
        sys.exit(1)

    # ONLY publish final.pt after ALL S/H/paired/legacy gates pass!
    shutil.copy2(best_ck, final_p)
    run_info = {
        "card": "s4_tp1", "passed": True, "best_round": best_round, "best_ck": str(best_ck),
        "final": str(final_p), "sha256": _sha(final_p), "gate_checks": gate_checks,
        "S_tp1": s_res, "H_tp1": h_res, "paired_sim": paired, "legacy_memory": legacy_res,
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"PUBLISHED_FINAL": run_info})
    logf.close()


if __name__ == "__main__":
    main()
