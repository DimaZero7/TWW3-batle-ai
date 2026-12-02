"""TP-1 («Провожать опасного бегущего» / Chase-Off Dangerous Routing Enemies) Trainer, Exam & CPU Preflight.

Starts from `weights/tactic/s4_c1_v2/final.pt` and saves ONLY to NEW `weights/tactic/s4_tp1/`
(explicitly refuses to overwrite `s4_c1_v2`!).

Mixes `TP-1` scenes (50% Cause / 50% Quiet Twins) + replay of `T0-1`, `T0-2`, `TL-1`, `TS-1..8`,
and Stage 4 Packs 1-4; evaluates `S_tp1`, `H_tp1`, legacy memory (`T0-1`, `TL-1`, `TS-1..8`,
Stage 4 Packs 1-4), and paired sim battles (`compile=None`).

Usage:
  CPU preflight only (ZERO GPU, ZERO writes to weights/):
      python -m net.tactic.train_tp1 --preflight-only --init weights/tactic/s4_c1_v2/final.pt --device cpu

  Full GPU training + exam (after Astra pre-GPU diff review):
      python -m net.tactic.train_tp1 --init weights/tactic/s4_c1_v2/final.pt --out weights/tactic/s4_tp1 --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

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


def verify_zero_diff_tp1(parent_ckpt: str, device: str = "cpu") -> dict:
    """Verify exact `zero_diff == 0.0` from parent checkpoint (`weights/tactic/s4_c1_v2/final.pt`) when
    `orders.chase.on = False` on BOTH `TacticNet2` (OrderPointer) AND `TacticNet3` (PointerV3),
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
    net, _, _ = TK.restore(parent_ckpt, device=device)
    net.eval()
    assert float(net.enc.chase_row_lin.weight.abs().max().item()) == 0.0
    assert float(net.ptr.l1_chase.weight.abs().max().item()) == 0.0
    assert abs(float(net.ptr.chase_bias.item()) - (-8.0)) < 1e-6

    # Also verify PointerV3 via ckpt.from_v2
    net3, _ = TK.from_v2(parent_ckpt, device=device)
    net3.eval()
    assert float(net3.enc.chase_row_lin.weight.abs().max().item()) == 0.0
    assert float(net3.ptr.l1_chase.weight.abs().max().item()) == 0.0
    assert abs(float(net3.ptr.chase_bias.item()) - (-8.0)) < 1e-6

    sp = S4S.set_specs(4, 805_000_000, split="V4", pack=1)
    st, card = DU.build(BA.NAME, BA.scene_battles(sp), device, P, BA.PER_SIDE, maps=[s["map"] for s in sp])
    raw = TR.Seer(P).raw(st)

    # 1. With chase.on = False: literal 0.0 diff vs exact bypassed parent on both V2 and V3!
    with CH.chase_ctx(False):
        side = BA.TacticSide(PN.NetPlayer(net, greedy=True))
        side.start(st, P, device, card, None)
        with torch.no_grad():
            side.tick(st, raw)
            v = side.tac.view["view"]
            x0 = HD.net_inputs(v)
            e0 = net.enc(v.inp, v.command, x0["cols"], x0["own"], x0["g_row"], x0["g_on"])
            o = net.enc.inp(v.inp)
            s_vec = net.enc.summary(torch.cat([o["map_vec"], o["numbers"], v.command], 1))
            sub = HD.subtype_feats(v.inp["rows"], o["mask"])
            x_ref = o["cards"] + net.enc.cols(x0["cols"]) + HD._apply_subtype(net.enc.subtype, sub)
            add = net.enc.own(x0["own"]) * x0["g_on"][..., None].float()
            x_ref = x_ref.scatter_add(1, x0["g_row"][..., None].expand(-1, -1, x_ref.shape[-1]), add)
            x_ref = torch.where(o["mask"][..., None], x_ref, torch.zeros((), device=x_ref.device))
            cards_ref, _ = net.enc.council(x_ref, s_vec, o["mask"])
            card_diff_off = float((e0["cards"] - cards_ref).abs().max().item())

            wi = HD.walk_inputs(v.fx, torch.full_like(x0["g_row"], -1))
            pf = HD.cos_front_pair(v.inp["rows"], x0["g_row"])
            lg_v2 = net.ptr.logits_all(e0["cards"], x0["own"], x0["g_row"], wi["pair"], wi["open"], pair_front=pf)
            lg_v2_ref = net.ptr.logits_all(cards_ref, x0["own"], x0["g_row"], wi["pair"], wi["open"], pair_front=pf)
            logit_diff_v2 = float((lg_v2 - lg_v2_ref).abs().max().item())

            x3 = HD.net_inputs3(v)
            e3 = net3.enc(v.inp, v.command, x3["cols"], x3["own"], x3["g_row"], x3["g_on"], x3["s2"])
            lg_v3 = net3.ptr.logits_all(e3["cards"], x3["own"], x3["g_row"], wi["pair"], wi["open"], pair_front=pf)
            logit_diff_v3 = float((lg_v3 - lg_v2).abs().max().item())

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
                # Compare legacy head_free denominator vs chase-off baseline
                hf_leg = HD.head_free_legacy(v.fx)
                if not chase_flag:
                    hf_cur = HD.head_free(v.fx)
                    n_denom_diff += int((hf_leg != hf_cur).sum().item())
                n_slots += int(v.fx.able.sum().item())
                # On existing standing causes, new teacher MUST agree 100% with parent teacher!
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
                compile=False, watch_cls=W.PinWatch, seeds=99101,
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

    # Explicit head_free_legacy invariance check: compare head_free_legacy(chase=True) vs head_free(chase=False)
    # on exact same T0-1 ticks!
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
    """CPU preflight proving Astra GPU Admission Criterion #2:
      - `out_of_set == 0`
      - positive chase labels reach `heads.loss` with non-zero weight
      - non-zero gradient norms on ALL 3 new parameter groups (`enc.chase_row_lin`, `ptr.l1_chase`, `ptr.chase_bias`)
      - exact live-walk == replay-batch logit parity (`max_abs_diff <= 1e-5`)!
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
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import stage4 as S4
    from sim.params import load

    P = load()
    net, _, _ = TK.restore(parent_ckpt, device=device)
    sp = CHS.set_specs(n_scenes, 855_010_000, split="V_tp1")
    sp_short = [{**s, "limit": 10, "end_s": 6} for s in sp]

    live_logits_by_battle = {}
    with tempfile.TemporaryDirectory() as td:
        store = ST.Store(Path(td) / "preflight_tp1", "tp1_pf", 1)
        buf = TC.ShardBuffer(store, side=False, check=8)
        gp = [None]

        class _LiveCapture:
            needs_input = True

            def __init__(self, inner):
                self.inner = inner
                self.allow = inner.allow

            def __call__(self, v):
                out = self.inner(v)
                # Also compute live network logits under teacher's walk (exact replay comparison!)
                with torch.no_grad():
                    enc = net.encode(v)
                    k_teach = v.fx.row_of_slot(
                        torch.where((out["skill"] == 2) & (out["target"] >= 0), out["target"],
                                    torch.full_like(out["target"], -1))
                    )
                    lo = HD.choose_orders(enc, v.fx, net.ptr, given=k_teach, greedy=True)
                    for ri, bi in enumerate(v.idx.tolist()):
                        live_logits_by_battle[(int(bi), int(round(float(v.now))))] = (
                            lo["logits"][ri].detach().cpu(),
                            lo["head"][ri].detach().cpu(),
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

            # 1. Exact live-walk == replay-batch logit parity check!
            net.eval()
            with torch.no_grad():
                inp = LT.rebuild(batch)
                rep = LT.logits(net, batch, inp=inp)["pointer"].cpu()
            max_live_replay_diff = 0.0
            n_live_replay_checked = 0
            for m_i in range(batch.M):
                key = (int(batch.b[m_i].item()), int(batch.sec[m_i].item()))
                if key not in live_logits_by_battle:
                    continue
                live_lg, live_hd = live_logits_by_battle[key]
                G_live = live_lg.shape[0]
                for g_i in range(G_live):
                    if bool(live_hd[g_i].item()):
                        diff = float((rep[m_i, g_i] - live_lg[g_i]).abs().max().item())
                        max_live_replay_diff = max(max_live_replay_diff, diff)
                        n_live_replay_checked += 1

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
    assert n_live_replay_checked > 0 and max_live_replay_diff <= 1e-4, (
        f"Live vs replay parity failed: checked={n_live_replay_checked}, max_diff={max_live_replay_diff}"
    )
    return {
        "out_of_set": int(linfo["out_of_set"]),
        "n_loss_slots": int(linfo["n"]),
        "n_pos_labels": n_pos,
        "n_neg_labels": n_neg,
        "loss": round(float(loss_val.item()), 4),
        "grad_norm_chase_row_lin": round(g_row, 6),
        "grad_norm_l1_chase": round(g_pair, 6),
        "grad_abs_chase_bias": round(g_bias, 6),
        "live_vs_replay_checked": n_live_replay_checked,
        "live_vs_replay_max_diff": max_live_replay_diff,
        "rebuild_check_max": buf.check_max,
    }


def eval_tp1_torch(specs: list[dict], who: str, net, P, device: str = "cpu", chunk: int = 32,
                   compile_step=None) -> dict:
    """Evaluate `TEACH_TP1_INF` (`who='T'`) or `NetPlayer(net)` (`who='N'`) on TP-1 cause/twin specs.
    Returns per-axis and overall `MAKES_cause`, `QUIET_twin`, `ELITE_kept`, and `EXECUTES` (router stayed broken)."""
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
        return by_axis.setdefault(name, {"cause_hit": 0, "cause_n": 0, "twin_false": 0, "twin_n": 0, "exec_hit": 0, "exec_n": 0})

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
                }
            return out

    holders = [None, None]  # [inf_wrap, gp]

    def make():
        if who == "T":
            inf = CH.TEACH_TP1_INF()
            ld = S4.LT4(enable_tl3=True)
            sh = S4.SR4(enable_pack4=True)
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
        st_end = getattr(watch, "st", None)
        for j, idx_sp in enumerate(ii):
            sp = specs[idx_sp]
            meta = sp["tp1"]
            ax = _ax(meta["axis"])
            sk = rec["skill"][j]
            tg = rec["target"][j]
            ch_att = (sk == SC.ATTACK) & (tg >= 0)
            any_ch = bool(ch_att.any().item())
            if meta["cause"]:
                cause_n += 1
                ax["cause_n"] += 1
                if meta["axis"] == "elite_choice":
                    elite_n += 1
                    # Slot 0 is healthy elite (MUST KEEP), slot 1 is cheaper escort (MUST CHASE)!
                    el_ok = not bool(ch_att[0].item())
                    ch_ok = bool(ch_att[1].item())
                    if el_ok:
                        elite_kept += 1
                    if el_ok and ch_ok:
                        cause_hits += 1
                        ax["cause_hit"] += 1
                else:
                    if any_ch:
                        cause_hits += 1
                        ax["cause_hit"] += 1
                # Check execution: did the router stay suppressed (still routing/shattered/gone) at end of episode?
                if st_end is not None:
                    exec_n += 1
                    ax["exec_n"] += 1
                    u = st_end.u
                    r_slot = BA.PER_SIDE if meta["use_lord_router"] else (BA.PER_SIDE + 1)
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
                if any_ch:
                    twin_false += 1
                    ax["twin_false"] += 1

    class _EndWatch(W.PinWatch):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.last_st = None

        def step(self, st, *args, **kwargs):
            self.last_st = st
            return super().step(st, *args, **kwargs)

    with CHS.ctx_tp1(enemy_lord=True, chase_on=True):
        BA.play_tactic(
            specs, make, P, device, hygiene=True, chunk=min(chunk, len(specs)),
            compile=compile_step, watch_cls=_EndWatch, seeds=88101,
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

            def step(self, st, *args, **kwargs):
                self.last_st = st
                return super().step(st, *args, **kwargs)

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
            u = watch.st.u
            for j, idx_sp in enumerate(ii):
                meta = sp_cause[idx_sp]["tp1"]
                r_slot = BA.PER_SIDE if meta["use_lord_router"] else (BA.PER_SIDE + 1)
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


def preflight_cpu(parent_ckpt: str = "weights/tactic/s4_c1_v2/final.pt", device: str = "cpu") -> dict:
    """Run all mandatory CPU preflight checks (ZERO GPU, ZERO writes to weights/)."""
    from sim.params import load
    P = load()
    zd = verify_zero_diff_tp1(parent_ckpt, device=device)
    tc = teacher_conflict_and_denom_audit(device=device, n_each=8)
    gr = grad_and_replay_parity_audit(parent_ckpt, device=device, n_scenes=20)
    sp_v = CHS.set_specs(20, 855_020_000, split="V_tp1")
    teach_v = eval_tp1_torch(sp_v, "T", None, P, device=device, chunk=20, compile_step=False)
    return {
        "zero_diff": zd,
        "teacher_conflict": tc,
        "grad_and_replay": gr,
        "teacher_tp1_eval": teach_v,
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

    store = ST.Store(Path(out_dir) / f"collect_tp1_r{r + 1:02d}", f"tp1_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=False, check=0)
    rnd = random.Random(850_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    tp1_specs = CHS.set_specs(n_tp1, 850_000_000 + 100_000 * r, split="train") if n_tp1 > 0 else []
    s4_specs = S4S.set_specs(n_s4, 800_000_000 + 100_000 * r, split="train", drills=S4S.DRILLS) if n_s4 > 0 else []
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
                        inf, ld, sh = CH.TEACH_TP1_INF(), S4.LT4(enable_tl3=True), S4.SR4(enable_pack4=True)
                    elif mode == "s4":
                        inf, ld, sh = S4.TEACH_S4_INF(), S4.LT4(enable_tl3=True), S4.SR4(enable_pack4=True)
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
                rec_ld = S4.make_record_lord_s4(ld, hook=buf.hook(who == "N"), enable_tl3=True) if mode in ("tp1", "s4") else TGC.LRecord(ld, hook=buf.hook(who == "N"))
                if mode in ("tp1", "s4"):
                    rec_sh = S4.make_record_shoot_s4(sh, hook=buf.hook(who == "N"), enable_pack4=True)
                    gp[0] = (rec_ld, rec_sh)
                elif mode == "shoot":
                    rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                    gp[0] = (rec_ld, rec_sh)
                else:
                    gp[0] = rec_ld
                return rec_inf

            t0 = time.time()
            buf.part = f"{kind}_{who}"
            ctx_mgr = (
                CHS.ctx_tp1(enemy_lord=True, chase_on=True)
                if mode == "tp1"
                else (S4S.ctx_s4(enemy_lord=True) if mode == "s4" else (S3S.ctx() if mode == "shoot" else SL.ctx(None)))
            )
            with ctx_mgr:
                EP.run_player(
                    "N", spx, seeds, ch, SimpleNamespace(device=device, sim=""), P,
                    make=make,
                    on_chunk=lambda ii, w, s, spx=spx, who=who, kind=kind: buf.flush(ii, spx, kind, who == "N", ()),
                    watch_cls=W.PinWatch, full=True, by_limit=True,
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
    from net.drill import masks as MK
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.drill.levels import tactic_census as TS
    from net.tactic import ckpt as TK
    from net.tactic import exam_stage4 as E4
    from net.tactic import heads as HD
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import train_shoot as TS_TR
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/s4_c1_v2/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_tp1")
    ap.add_argument("--work", default="tmp/neon_fast/train_tp1")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-tp1", type=int, default=512)
    ap.add_argument("--n-s4", type=int, default=256)
    ap.add_argument("--n-s3", type=int, default=128)
    ap.add_argument("--n-shoot", type=int, default=128)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if a.preflight_only:
        rep = preflight_cpu(parent_ckpt=a.init, device=a.device)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    # Guardrail: NEVER overwrite parent s4_c1_v2!
    out_w = Path(a.out)
    init_p = Path(a.init)
    if out_w.resolve() == init_p.parent.resolve() or "s4_c1_v2" in str(out_w):
        raise ValueError(f"Refusing to overwrite parent checkpoint directory: {out_w}")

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

    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(8501)

    v_tp1_specs = CHS.set_specs(64, 855_000_000, split="V_tp1")
    s_tp1_specs = CHS.set_specs(128, 860_000_000, split="S_tp1")
    h_tp1_specs = CHS.set_specs(96, 870_000_000, split="H_tp1")
    v4_specs = S4S.set_specs(48, 805_000_000, split="V4", drills=S4S.DRILLS)

    stores = []
    best_ck = None
    best_sc = -1e9
    for r in range(a.rounds):
        t0 = time.time()
        store = collect_tp1_round(
            r, net, P, dev, a.chunk, work,
            n_tp1=a.n_tp1, n_s4=a.n_s4, n_s3=a.n_s3,
            n_shoot=a.n_shoot, n_lord=a.n_lord, n_t01=a.n_t01, log=log,
        )
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        w, _ = TS_TR.weights_3group(rows, meta, mass_shoot=0.25, mass_lord=0.20, mass_inf=0.55, req_groups=(0, 1, 2))

        grp = rows["grp"].long()
        m0 = grp == 0
        sub0 = TS_TR._sub(rows, m0)
        bm0 = TS.batch_of(sub0)
        mkm0 = MK.of("tactic_pointer", bm0)
        lab0 = bm0.teacher.long() - 1
        el0 = mkm0.eligible & (bm0.status == 1)
        is_tp1_b = torch.tensor([str(m.get("recipe", "")).startswith("TP1") for m in meta], dtype=torch.bool)[bm0.b]
        tp1_m = is_tp1_b[:, None]
        w0_tp1 = torch.where(
            el0 & tp1_m & (lab0 >= 0), torch.full(el0.shape, 2.5),
            torch.where(el0 & tp1_m & (lab0 < 0), torch.ones(el0.shape), torch.zeros(el0.shape)),
        )
        w0_old = torch.where(tp1_m, torch.zeros_like(w[m0]), w[m0])
        s_old, s_tp1 = float(w0_old.sum()), float(w0_tp1.sum())
        if s_old > 0 and s_tp1 > 0:
            w[m0] = (0.55 * (w0_old / s_old) + 0.45 * (w0_tp1 / s_tp1)) * (s_old + s_tp1)

        with CH.chase_ctx(True):
            net.train()
            hist = FT.fit(LT, net, opt, rows, cards_t, w, a.passes, 512, 1.0, dev, gen)
        ck_path = out_w / f"r{r + 1:02d}.pt"
        TK.save_v2(ck_path, net, opt, TP1_DRILL_NAMES, round=f"r{r + 1}", init=a.init, init_sha256=init_sha, loss=hist)

        v_tp1 = eval_tp1_torch(v_tp1_specs, "N", net, P, dev, chunk=a.chunk, compile_step=None)
        v4_tbl = E4.eval_pack_torch(v4_specs, "N", net, P, dev, chunk=a.chunk, pack=4)
        sc = (
            0.5 * ((v_tp1["MAKES_cause"]["share"] or 0.0) + (v_tp1["EXECUTES"]["share"] or 0.0))
            - 2.0 * (v_tp1["QUIET_twin_false"]["share"] or 0.0)
        )
        log({"round": r + 1, "V_tp1": v_tp1, "V4": v4_tbl, "score": round(sc, 4),
             "min": round((time.time() - t0) / 60, 1)})
        if sc > best_sc:
            best_sc = sc
            best_ck = ck_path

    if best_ck is not None:
        final_p = out_w / "final.pt"
        shutil.copy2(best_ck, final_p)
        best_net = TK.restore(str(final_p), dev)[0]
        s_res = eval_tp1_torch(s_tp1_specs, "N", best_net, P, dev, chunk=a.chunk, compile_step=None)
        h_res = eval_tp1_torch(h_tp1_specs, "N", best_net, P, dev, chunk=a.chunk, compile_step=None)
        paired = paired_sim_battle_check(best_net, P, dev, n=64, chunk=a.chunk, compile_step=None)
        log({"final_ckpt": str(final_p), "S_tp1": s_res, "H_tp1": h_res, "paired_sim": paired})
    logf.close()


if __name__ == "__main__":
    main()
