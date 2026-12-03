"""Long-Range Sniper High-Value Infantry Focus (CB-2 / Point 3) + CB-1 Unified Trainer, Exam & Preflight.

Starts from `weights/tactic/s4_cb1/final.pt` (literal 0.0 zero-diff 14->28 col pad on `cb_mlp1`),
freezes the entire backbone (`bb_lr = 0.0`, preserving LITERAL 0.0 drift on G0 infantry, G1 lord,
T0-1, TL-1, TI-1, TI-2, TP-1!), and trains ONLY the ranged-gated `cb_mlp` (`28 -> 64 -> 32 -> 1`)
using the exact `TC.Store` + `ST.mixture_of` + `FT.passes` + `TK.save_v2` pipeline from `train_cb1.py`.

Saves ONLY to NEW `weights/tactic/s4_cb2/` (refuses to overwrite `s4_cb1`, `s4_tp1`, `s4_c1_v2`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass

from net.tactic import scenes_cb as CBS
from net.tactic import scenes_cb2 as CB2S
from net.tactic import train_cb1 as CB1T
from net.tactic import train_tp1 as TP1T

_rate = CB1T._rate
_req_share = CB1T._req_share
CB2_DRILL_NAMES = CB1T.CB1_DRILL_NAMES + ["CB-2"]


def assert_no_held_inf_leak(specs: list[dict], stream_name: str = "cb2_train") -> None:
    for i, sp in enumerate(specs):
        for side_k in ("mine", "theirs"):
            for k in (sp.get(side_k) or ()):
                if k in CB2S.HELD_OUT_INF_KEYS or k in CB1T.HELD_OUT_UNIT_KEYS:
                    raise AssertionError(f"Held-out unit leak in {stream_name}[{i}].{side_k}: {k}")


def verify_zero_diff_cb2(parent_ckpt: str, device: str = "cpu") -> dict:
    """Verify literal 0.0 bit-for-bit diff when loading 14-col s4_cb1 into 28-col OrderPointer."""
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD

    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    w = net.ptr.cb_mlp1.weight
    assert w.shape[1] == HD.CB_PAIR_DIM == 28, f"expected 28 cb_mlp1 cols, got {w.shape}"
    new_max = float(w[:, HD.CB_PAIR_V1_DIM:].abs().max().item())
    assert new_max == 0.0, f"cols 14:28 must be exact 0.0 on s4_cb1 load, got {new_max}"
    x28 = torch.randn(4, 3, 12, HD.CB_PAIR_DIM, device=device)
    x28_z = x28.clone()
    x28_z[..., HD.CB_PAIR_V1_DIM:] = 0.0
    with torch.no_grad():
        y1 = HD._apply_cb_mlp1(net.ptr.cb_mlp1, x28)
        y2 = HD._apply_cb_mlp1(net.ptr.cb_mlp1, x28_z)
        d = float((y1 - y2).abs().max().item())
    assert d == 0.0, f"zero_diff failed: {d}"
    return {"new_cols_max": new_max, "zero_diff": d, "passed": True}


def teacher_conflict_audit_cb2(P, device: str = "cpu", n_each: int = 8) -> dict:
    """Verify STRICT `tot > 0 and diff == 0` conflict between SR4(enable_cb_prio=True, enable_sn_inf=True)
    and legacy SR4 across V_shoot, S3A, S4_sh (TS5/6/7/8), AND SR4(enable_cb_prio=True) on S_cb."""
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4

    suites = [
        ("V_shoot", SS.set_specs(n_each, 205_000_000), SS.ctx(), False),
        ("S3A", S3S.set_specs(n_each, 305_000_000), S3S.ctx(), False),
        ("S4_sh", S4S.set_specs(n_each * 2, 805_000_000, split="V4", drills=("TS5", "TS6", "TS7", "TS8")),
         S4S.ctx_s4(enemy_lord=True), False),
        ("S_cb", CBS.set_specs(n_each * 2, 960_000_000, split="S", limit=20), CBS.ctx(), True),
    ]
    res = {}
    for name, spx, ctx_mgr, ref_cb in suites:
        spx_short = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in spx]
        tot, diff = [0], [0]
        gp = [None]

        def make(tot=tot, diff=diff, gp=gp, ref_cb=ref_cb):
            inf = EP.build_under("TEACH")
            ld = LG.LT()
            t_old = S4.SR4(enable_pack4=True, enable_cb_prio=ref_cb, enable_sn_inf=False)

            class CmpSh:
                needs_input = False

                def __call__(self, v):
                    out = t_old(v)
                    k_old, _, _, h_old = S4.pick_walk_s4(
                        v, enable_pack4=True, enable_cb_prio=ref_cb, enable_sn_inf=False
                    )
                    k_new, _, _, h_new = S4.pick_walk_s4(
                        v, enable_pack4=True, enable_cb_prio=True, enable_sn_inf=True
                    )
                    m = h_old | h_new
                    tot[0] += int(m.sum().item())
                    diff[0] += int(((k_old != k_new) & m).sum().item())
                    return out

            gp[0] = (ld, CmpSh())
            return inf

        def wcls(P_, gcfg, chain=None, **kw):
            kw.pop("ii", None)
            return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders={}, **kw)
        with ctx_mgr:
            BA.play_tactic(
                spx_short, make, P, device,
                hygiene=True, chunk=len(spx_short), compile=False,
                watch_cls=wcls, seeds=[992_000],
                group_player=lambda gp=gp: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
                full=False, by_limit=False,
            )
        rate = diff[0] / max(tot[0], 1)
        res[name] = {"tot": tot[0], "diff": diff[0], "conflict_rate": round(rate, 4)}
        assert tot[0] > 0 and diff[0] == 0, f"Teacher conflict on {name}: diff={diff[0]}/{tot[0]}!"
    return res


def eval_cb2_inf_torch(specs: list[dict], who: str, net, P, device: str = "cpu", chunk: int = 32) -> dict:
    """Evaluate CB2_INF / CB2_INFN on first active head-free G2 decision tick where enemies are marching (tick>=2)."""
    from net.stage0 import battle as BA
    from net.tactic import chase as CH
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4

    if net is not None:
        net.eval()

    eval_specs = [dict(sp, limit=min(int(sp.get("limit", 120)), 25)) for sp in specs]
    per_mode = {m: {"hits": 0, "n": 0, "kept": 0, "wrong_tgt": 0} for m in range(4)}
    per_axis = {}
    c_hits = c_n = c_kept = c_wrong = 0
    pri_hits = pri_n = 0
    t_false = t_n = 0
    t_by_tmode = {}
    cause_scenes_total = 0
    cause_scenes_with_pri = 0

    ch = min(int(chunk), max(len(eval_specs), 1))
    order = list(range(len(eval_specs)))
    chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
    seeds = [993_000 + i for i in range(len(chunks))]

    with CB2S.ctx(), CH.chase_ctx(True):
        for ci, ii in enumerate(chunks):
            spx = [eval_specs[i] for i in ii]
            done_b = [False] * len(spx)
            tick_b = [0] * len(spx)
            gp = [None]
            teach_sh = S4.SR4(enable_pack4=True, enable_cb_prio=True, enable_sn_inf=True)

            def make(spx=spx, done_b=done_b, tick_b=tick_b, gp=gp, teach_sh=teach_sh):
                inf = EP.build_under("TEACH")
                ld = LG.LT()
                act_sh = teach_sh if who == "TEACH" else PN.NetPlayer(net, greedy=True)

                class EvalRec:
                    needs_input = getattr(act_sh, "needs_input", False)

                    def __call__(self, v):
                        nonlocal c_hits, c_n, c_kept, c_wrong, pri_hits, pri_n, t_false, t_n
                        nonlocal cause_scenes_total, cause_scenes_with_pri
                        out = act_sh(v)
                        t_k, _, _, head = S4.pick_walk_s4(
                            v, enable_pack4=True, enable_cb_prio=True, enable_sn_inf=True
                        )
                        fx = v.fx
                        R, G = fx.R, fx.G
                        for b in range(R):
                            tick_b[b] += 1
                            if done_b[b]:
                                continue
                            # Wait for tick >= 2 (t >= 5s) so marching enemies have real closing velocity >= 1.0 m/s!
                            if tick_b[b] < 2:
                                continue
                            if not bool(head[b].any()):
                                continue
                            done_b[b] = True
                            sp = spx[b]
                            sh_meta = sp.get("shoot") or {}
                            is_cause = bool(sh_meta.get("cause"))
                            mode = int(sh_meta.get("mode", 0))
                            ax = sh_meta.get("held")
                            pri_sl = sh_meta.get("target_slot")
                            tm = sh_meta.get("twin_mode", "other")
                            if is_cause:
                                cause_scenes_total += 1
                            if ax is not None and ax not in per_axis:
                                per_axis[ax] = {"c_hits": 0, "c_n": 0, "pri_hits": 0, "pri_n": 0, "t_false": 0, "t_n": 0}
                            scene_has_pri = False
                            for g in range(G):
                                if not bool(head[b, g]):
                                    continue
                                tk = int(t_k[b, g].item())
                                out_sk = int(out["skill"][b, g].item())
                                out_tgt = int(out["target"][b, g].item())
                                t_slot = int(fx.slot[b, tk].item()) if tk >= 0 else -1
                                if is_cause:
                                    if tk < 0:
                                        continue
                                    c_n += 1
                                    per_mode[mode]["n"] += 1
                                    hit = (out_sk == 2) and (out_tgt == t_slot)
                                    if hit:
                                        c_hits += 1
                                        per_mode[mode]["hits"] += 1
                                    elif out_sk != 2 or out_tgt < 0:
                                        c_kept += 1
                                        per_mode[mode]["kept"] += 1
                                    else:
                                        c_wrong += 1
                                        per_mode[mode]["wrong_tgt"] += 1
                                    if pri_sl is not None and t_slot == int(pri_sl):
                                        scene_has_pri = True
                                        pri_n += 1
                                        if hit:
                                            pri_hits += 1
                                        if ax is not None:
                                            per_axis[ax]["pri_n"] += 1
                                            if hit:
                                                per_axis[ax]["pri_hits"] += 1
                                    if ax is not None:
                                        per_axis[ax]["c_n"] += 1
                                        if hit:
                                            per_axis[ax]["c_hits"] += 1
                                else:
                                    t_n += 1
                                    if tm not in t_by_tmode:
                                        t_by_tmode[tm] = {"f": 0, "n": 0}
                                    t_by_tmode[tm]["n"] += 1
                                    is_f = (out_sk == 2) and (out_tgt >= 0)
                                    if is_f:
                                        t_false += 1
                                        t_by_tmode[tm]["f"] += 1
                                    if ax is not None:
                                        per_axis[ax]["t_n"] += 1
                                        if is_f:
                                            per_axis[ax]["t_false"] += 1
                            if scene_has_pri:
                                cause_scenes_with_pri += 1
                        return out

                gp[0] = (ld, EvalRec())
                return inf

            def wcls(P_, gcfg, chain=None, **kw):
                kw.pop("ii", None)
                return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders={}, **kw)
            BA.play_tactic(
                spx, make, P, device,
                hygiene=True, chunk=len(spx), compile=False,
                watch_cls=wcls, seeds=[seeds[ci]],
                group_player=lambda gp=gp: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
                full=False, by_limit=False,
            )

    out = {
        "who": who,
        "makes": _rate(c_hits, c_n),
        "pri_makes": _rate(pri_hits, pri_n),
        "false": _rate(t_false, t_n),
        "kept": c_kept,
        "wrong_tgt": c_wrong,
        "cause_pri_scene_cov": f"{cause_scenes_with_pri}/{cause_scenes_total}",
        "by_mode": {
            str(m): {**_rate(d["hits"], d["n"]), "kept": d["kept"], "wrong_tgt": d["wrong_tgt"]}
            for m, d in per_mode.items() if d["n"] > 0
        },
        "false_by_twin": {tm: _rate(d["f"], d["n"]) for tm, d in sorted(t_by_tmode.items())},
    }
    if per_axis:
        out["by_axis"] = {
            ax: {"makes": _rate(d["c_hits"], d["c_n"]), "pri_makes": _rate(d["pri_hits"], d["pri_n"]),
                 "false": _rate(d["t_false"], d["t_n"])}
            for ax, d in sorted(per_axis.items())
        }
    return out


def collect_cb2_round(
    r: int,
    net,
    P,
    device: str,
    chunk: int,
    out_dir: Path,
    n_cb2: int = 384,
    n_cb1: int = 320,
    n_s4: int = 160,
    n_s3: int = 96,
    n_shoot: int = 96,
    cb_limit: int = 30,
    log=print,
):
    """Collect ranged training streams into `ST.Store` (exact `train_cb1.py` pattern)."""
    from net.drill import store as ST
    from net.drill.levels import tactic_collect as TC
    from net.drill.levels import tactic_group_collect as TGC
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import chase as CH
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4
    from net.tactic import tags as TGS

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_v3 = isinstance(net, HD.TacticNet3)
    store = ST.Store(out_dir / f"collect_cb2_r{r + 1:02d}", f"cb2_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=is_v3, check=0)

    s_off = r * 100_000
    sp_cb2 = CB2S.train_specs(n=n_cb2, seed_base=CB2S.CB2_TRAIN_SEED_BASE + s_off)
    assert_no_held_inf_leak(sp_cb2, "cb2_train")
    sp_cb1 = CBS.set_specs(n_cb1, 950_000_000 + s_off, split="train", limit=cb_limit)
    CB1T.assert_no_held_unit_leak(sp_cb1, "cb1_replay")
    sp_s4 = S4S.set_specs(n_s4, 800_000_000 + s_off, split="train", drills=("TS5", "TS6", "TS7", "TS8"))
    sp_s3 = S3S.set_specs(n_s3, 301_000_000 + s_off)
    sp_shoot = SS.set_specs(n_shoot, 201_000_000 + s_off)

    def run_stream(kind: str, spx_in: list[dict], mode: str, seed_tag: int, who_list=("T", "N")):
        spx = [dict(s, limit=min(int(s.get("limit", 120)), cb_limit)) for s in spx_in]
        for wi, who in enumerate(who_list):
            if who == "N" and net is None:
                continue
            ch = min(int(chunk), max(len(spx), 1))
            chunks = [list(range(i, min(i + ch, len(spx)))) for i in range(0, len(spx), ch)]
            seeds = [994_000 + r * 5000 + seed_tag * 100 + wi * 50 + ci for ci in range(len(chunks))]
            state = [0]
            gp = [None]

            def make(who=who, mode=mode, buf=buf, gp=gp, state=state):
                state[0] += 1
                inf = EP.build_under("TEACH")
                ld = LG.LT()
                en_cb = mode in ("cb2", "cb1")
                en_sn = mode == "cb2"
                if who == "N":
                    sh = PN.NetPlayer(net, greedy=True)
                else:
                    sh = S4.SR4(enable_pack4=True, enable_cb_prio=en_cb, enable_sn_inf=en_sn)
                main = TC.Seen(inf)
                buf.seen = main
                rec_inf = TGS.Record(main, EP.build_under("TEACH"), hook=buf.hook(who == "N"))
                rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                rec_sh = S4.make_record_shoot_s4(
                    sh, hook=buf.hook(who == "N"),
                    enable_pack4=True, enable_cb_prio=en_cb, enable_sn_inf=en_sn,
                )
                gp[0] = (rec_ld, rec_sh)
                return rec_inf

            def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, mode=mode, **kw):
                ii = chunks[min(state[0], len(chunks)) - 1]
                kw.pop("ii", None)
                if mode not in ("shoot", "cb1", "cb2"):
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
                CB2S.ctx() if mode == "cb2"
                else (CBS.ctx() if mode == "cb1"
                      else (S4S.ctx_s4(enemy_lord=True) if mode == "s4"
                            else (S3S.ctx() if mode == "s3" else SS.ctx())))
            )
            with ctx_mgr, CH.chase_ctx(True):
                BA.play_tactic(
                    spx, make, P, device,
                    hygiene=True, chunk=ch, compile=False,
                    watch_cls=wcls, seeds=seeds,
                    on_chunk=lambda ii, w, s, spx=spx, who=who, kind=kind: buf.flush(ii, spx, kind, who == "N", ()),
                    group_player=lambda gp=gp: gp[0],
                    battles=BA.scene_battles, enemy=BA.SceneEnemy,
                    full=True, by_limit=True,
                )
            log({"collect": kind, "round": r + 1, "who": who, "battles": len(spx),
                 "rows": sum(s["rows"] for s in store.manifest["shards"]), "s": round(time.time() - t0, 1)})

    run_stream("cb2_scene", sp_cb2, "cb2", 0, ("T", "N"))
    run_stream("cb1_scene", sp_cb1, "cb1", 10, ("T", "N"))
    run_stream("s4_sh_replay", sp_s4, "s4", 20, ("T",))
    run_stream("s3a_replay", sp_s3, "s3", 30, ("T",))
    run_stream("vshoot_replay", sp_shoot, "shoot", 40, ("T",))
    return store


def compute_cb2_weights(rows: dict, meta: list[dict],
                        cb2_mass: float = 0.36, cb1_mass: float = 0.34, leg_mass: float = 0.30,
                        att_mul: float = 1.6, quiet_mul: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Per-slot weights strictly on grp 2 (since backbone is frozen, grp 0/1 have 0 grad on cb_mlp)."""
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import train_shoot as TS_TR

    grp = rows["grp"].long()
    b_idx = rows["b"].long()
    rec_list = [str(m.get("recipe", "")) for m in meta]
    is_cb2 = torch.tensor([r.startswith("CB2") for r in rec_list], dtype=torch.bool)[b_idx]
    is_cb1 = torch.tensor([r.startswith("CB1") for r in rec_list], dtype=torch.bool)[b_idx]

    m2_cb2 = (grp == 2) & is_cb2
    m2_cb1 = (grp == 2) & is_cb1
    m2_leg = (grp == 2) & ~is_cb2 & ~is_cb1

    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G), dtype=torch.float32)
    stats = {}

    for nm, msk, mass in (("cb2", m2_cb2, cb2_mass), ("cb1", m2_cb1, cb1_mass), ("leg", m2_leg, leg_mass)):
        if not bool(msk.any()):
            raise ValueError(f"compute_cb2_weights: required bucket {nm!r} has 0 rows")
        sub = TS_TR._sub(rows, msk)
        bm = TS.batch_of(sub)
        mkm = MK.of("tactic_pointer", bm)
        lab = bm.teacher.long() - 1
        el = mkm.eligible & (bm.status == 1)
        att = el & (lab >= 0)
        nul = el & (lab < 0)
        na = int(att.sum().item())
        nn = int(nul.sum().item())
        if na == 0 or nn == 0:
            raise ValueError(f"compute_cb2_weights: bucket {nm!r} empty class att={na} null={nn}")
        # Balance positive attacks and quiet-twin KEEP within each bucket
        denom = att_mul + quiet_mul
        wa = (mass * att_mul / denom) / float(na)
        wn = (mass * quiet_mul / denom) / float(nn)
        wb = torch.where(att, torch.full_like(bm.teacher, wa, dtype=torch.float32),
                         torch.where(nul, torch.full_like(bm.teacher, wn, dtype=torch.float32),
                                     torch.zeros_like(bm.teacher, dtype=torch.float32)))
        w[msk] = wb
        stats[nm] = {"rows": int(msk.sum().item()), "att": na, "null": nn}

    # Normalize mean positive weight to 1.0 (matches FT.passes scale)
    pos = w > 0
    w = w * (float(pos.sum().item()) / float(w[pos].sum().clamp(min=1e-9).item()))
    return w, stats


def pipeline_smoke_cb2(parent_ckpt: str, P, device: str = "cpu") -> dict:
    from net.drill import fit as FT
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK

    tmp_dir = Path(tempfile.mkdtemp(prefix="cb2_smoke_"))
    try:
        net = TK.restore(parent_ckpt, device=device)[0]
        st = collect_cb2_round(
            0, net, P, device, chunk=8, out_dir=tmp_dir,
            n_cb2=8, n_cb1=8, n_s4=8, n_s3=4, n_shoot=4, cb_limit=20, log=lambda _: None,
        )
        rows, cards_t, meta = ST.mixture_of([st], 10.0, LT.remap, None)
        w, stats = compute_cb2_weights(rows, meta)
        for p in net.parameters():
            p.requires_grad_(False)
        cb_params = [p for nm, p in net.named_parameters() if "cb_mlp" in nm]
        for p in cb_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(cb_params, lr=2.0e-3, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(9951)
        w_before = net.ptr.cb_mlp1.weight[:, 14:].detach().clone()
        with CH.chase_ctx(True):
            net.train()
            FT.passes(LT, net, opt, rows, cards_t, w, device, lambda _: None, gen, 1, 64, 1.0,
                      pre_pass=False, batch_of=LT.batch_of)
        delta = float((net.ptr.cb_mlp1.weight[:, 14:].detach() - w_before).abs().max().item())
        assert delta > 0.0 and math.isfinite(delta), f"cb_mlp1[14:28] did not update: {delta}"
        return {"rows": int(rows["head"].shape[0]), "w_stats": stats, "col14_28_delta": round(delta, 6), "passed": True}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_preflight(parent_ckpt: str, device: str = "cpu") -> dict:
    from net.tactic import ckpt as TK
    from sim.params import load
    P = load()
    t0 = time.time()
    print("=== CB-2 PREFLIGHT ===", flush=True)
    zd = verify_zero_diff_cb2(parent_ckpt, device="cpu")
    print(f"  1. zero_diff vs s4_cb1: {zd}", flush=True)
    assert_no_held_inf_leak(CB2S.train_specs(n=240), "cb2_train")
    print("  2. held-out unit leak guard: PASSED (0 leaks)", flush=True)
    cf = teacher_conflict_audit_cb2(P, device=device, n_each=8)
    print(f"  3. teacher conflict (V_shoot/S3A/S4_sh/S_cb): {cf}", flush=True)
    sm = pipeline_smoke_cb2(parent_ckpt, P, device=device)
    print(f"  4. full 5-stream grad smoke: {sm}", flush=True)
    s_t = eval_cb2_inf_torch(CB2S.exam_specs(n=32), "TEACH", None, P, device=device, chunk=16)
    h_t = eval_cb2_inf_torch(CB2S.held_specs(per_axis=4), "TEACH", None, P, device=device, chunk=16)
    print(f"  5. TEACH S_inf: makes={s_t['makes']['share']:.3f} pri={s_t['pri_makes']['share']:.3f} false={s_t['false']['share']:.3f} cov={s_t['cause_pri_scene_cov']}", flush=True)
    print(f"  6. TEACH H_inf: makes={h_t['makes']['share']:.3f} pri={h_t['pri_makes']['share']:.3f} false={h_t['false']['share']:.3f} cov={h_t['cause_pri_scene_cov']}", flush=True)
    assert _req_share(s_t["makes"]) == 1.0 and _req_share(s_t["pri_makes"]) >= 0.99 and _req_share(s_t["false"]) == 0.0
    assert _req_share(h_t["makes"]) == 1.0 and _req_share(h_t["pri_makes"]) >= 0.99 and _req_share(h_t["false"]) == 0.0
    pnet = TK.restore(parent_ckpt, device=device)[0]
    s_p = eval_cb2_inf_torch(CB2S.exam_specs(n=32), "PARENT_CB1", pnet, P, device=device, chunk=16)
    print(f"  7. PARENT s4_cb1 BEFORE on S_inf: makes={s_p['makes']['share']:.3f} pri={s_p['pri_makes']['share']:.3f} false={s_p['false']['share']:.3f} modes={ {k: v['share'] for k, v in s_p['by_mode'].items()} }", flush=True)
    print(f"=== CB-2 PREFLIGHT PASSED ({time.time() - t0:.1f}s) ===", flush=True)
    return {"zero_diff": zd, "conflict": cf, "smoke": sm, "teach_s": s_t, "teach_h": h_t, "parent_s": s_p}


def run_full_exam(cand_pt: Path, cand_net, parent_ckpt: str, P, device: str, out_json: Path, chunk: int = 32) -> dict:
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK
    from net.tactic import exam_stage4 as E4
    from net.tactic import scenes_chase as CHS
    from net.tactic import scenes_stage4 as S4S

    print("\n=== CB-2 FULL 6-GATE ACCEPTANCE EXAM ===", flush=True)
    t0 = time.time()
    s_inf = eval_cb2_inf_torch(CB2S.exam_specs(n=96), "N", cand_net, P, device=device, chunk=chunk)
    h_inf = eval_cb2_inf_torch(CB2S.held_specs(per_axis=8), "N", cand_net, P, device=device, chunk=chunk)
    s_cb = CB1T.eval_cb1_torch(CBS.set_specs(128, 960_000_000, split="S", limit=20), "N", cand_net, P, device=device, chunk=chunk)
    h_cb = CB1T.eval_cb1_torch(CBS.held_specs(n_per_axis=8, seed0=970_000_000, limit=20), "N", cand_net, P, device=device, chunk=chunk)

    tp1_sp = CHS.set_specs(64, 860_000_000, split="S_tp1")
    s_tp1_raw = TP1T.eval_tp1_torch(tp1_sp, "N", cand_net, P, device=device, chunk=chunk, compile_step=False, seed_base=98201)
    s_tp1 = {"MAKES": s_tp1_raw["MAKES_cause"], "EXEC": s_tp1_raw["EXECUTES"], "FALSE": s_tp1_raw["QUIET_twin_false"]}

    pnet = TK.restore(parent_ckpt, device=device)[0]
    v4_sp = S4S.set_specs(48, 805_000_000, split="V4", pack=1)
    with CH.chase_ctx(True):
        base_v4 = E4.eval_pack_torch(v4_sp, "N", pnet, P, device=device, chunk=chunk, pack=1)
    legacy_ok, legacy = TP1T.eval_legacy_memory_exam(
        cand_pt, cand_net, P, device, chunk, out_json.parent, base_v4=base_v4, v4_specs=v4_sp
    )

    g_sinf = (
        _req_share(s_inf["makes"]) >= 0.90
        and _req_share(s_inf["pri_makes"]) >= 0.90
        and _req_share(s_inf["false"]) <= 0.03
        and all(_req_share(v) >= 0.85 for v in s_inf["by_mode"].values())
    )
    g_hinf = (
        _req_share(h_inf["makes"]) >= 0.85
        and _req_share(h_inf["pri_makes"]) >= 0.85
        and _req_share(h_inf["false"]) <= 0.03
    )
    g_scb = (
        _req_share(s_cb["makes"]) >= 0.95
        and _req_share(s_cb["pri_makes"]) >= 0.95
        and _req_share(s_cb["false"]) <= 0.03
    )
    g_hcb = (
        _req_share(h_cb["makes"]) >= 0.90
        and _req_share(h_cb["pri_makes"]) >= 0.90
        and _req_share(h_cb["false"]) <= 0.03
    )
    g_tp1 = (
        _req_share(s_tp1["MAKES"]) >= 0.95
        and _req_share(s_tp1["EXEC"]) >= 0.85
        and _req_share(s_tp1["FALSE"]) <= 0.03
    )
    g_leg = bool(legacy_ok)

    accepted = bool(g_sinf and g_hinf and g_scb and g_hcb and g_tp1 and g_leg)
    rep = {
        "accepted": accepted,
        "elapsed_s": round(time.time() - t0, 1),
        "gates": {
            "S_inf": g_sinf,
            "H_inf": g_hinf,
            "S_cb": g_scb,
            "H_cb": g_hcb,
            "TP1_mem": g_tp1,
            "legacy_I3": g_leg,
        },
        "S_inf": s_inf,
        "H_inf": h_inf,
        "S_cb": s_cb,
        "H_cb": h_cb,
        "S_tp1": s_tp1,
        "legacy": legacy,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"  GATES: {rep['gates']} -> accepted={accepted} ({rep['elapsed_s']}s)", flush=True)
    print(f"  S_inf: makes={s_inf['makes']['share']:.4f} pri={s_inf['pri_makes']['share']:.4f} false={s_inf['false']['share']:.4f} modes={ {k: v['share'] for k, v in s_inf['by_mode'].items()} }", flush=True)
    print(f"  H_inf: makes={h_inf['makes']['share']:.4f} pri={h_inf['pri_makes']['share']:.4f} false={h_inf['false']['share']:.4f}", flush=True)
    print(f"  S_cb : makes={s_cb['makes']['share']:.4f} pri={s_cb['pri_makes']['share']:.4f} snip={s_cb['pri_sniper_makes']['share']:.4f} false={s_cb['false']['share']:.4f}", flush=True)
    print(f"  H_cb : makes={h_cb['makes']['share']:.4f} pri={h_cb['pri_makes']['share']:.4f} false={h_cb['false']['share']:.4f}", flush=True)
    print(f"  S_tp1: MAKES={s_tp1['MAKES']['share']:.4f} EXEC={s_tp1['EXEC']['share']:.4f} FALSE={s_tp1['FALSE']['share']:.4f}", flush=True)
    return rep


def main():
    from net.drill import fit as FT
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "train", "exam"))
    ap.add_argument("--parent", default="weights/tactic/s4_cb1/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_cb2")
    ap.add_argument("--work", default="tmp/neon_fast/train_cb2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--passes", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--reuse-store", default="", help="Optional existing Store dir to skip collection")
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight(args.parent, device=args.device)
        return

    P = load()
    out_dir = Path(args.out)
    final_pt = out_dir / "final.pt"

    if args.cmd == "train":
        if out_dir.name in ("s4_c1_v2", "s4_tp1", "s4_cb1"):
            raise ValueError(f"Refusing to overwrite accepted weights directory: {out_dir}")
        if final_pt.exists() and not args.overwrite:
            raise FileExistsError(f"{final_pt} already exists; pass --overwrite to replace")

        work = Path(args.work)
        work.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not args.skip_preflight:
            run_preflight(args.parent, device=args.device)

        net, _, ck = TK.restore(args.parent, device=args.device)
        if args.reuse_store:
            stores = [ST.Store(Path(p.strip())) for p in args.reuse_store.split(",") if p.strip()]
            print(f"  [collect] reused stores: {args.reuse_store}", flush=True)
        else:
            st_r1 = collect_cb2_round(
                0, net, P, args.device, chunk=args.chunk, out_dir=work / "store_r01",
                n_cb2=384, n_cb1=320, n_s4=192, n_s3=96, n_shoot=96, cb_limit=30,
            )
            stores = [st_r1]
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        w, w_stats = compute_cb2_weights(rows, meta, cb2_mass=0.34, cb1_mass=0.30, leg_mass=0.36, att_mul=1.4, quiet_mul=1.0)
        print(f"  [train] rows={int(rows['head'].shape[0])} w_stats={w_stats}", flush=True)

        # Freeze entire backbone (0.000000 drift on G0/G1/T0-1/TL-1/TI-1/TI-2/TP-1) -> train ONLY cb_mlp!
        for p in net.parameters():
            p.requires_grad_(False)
        cb_params = [p for nm, p in net.named_parameters() if "cb_mlp" in nm]
        for p in cb_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(cb_params, lr=args.lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(9991)

        with CH.chase_ctx(True):
            net.train()
            net.enc.eval()
            FT.passes(
                LT, net, opt, rows, cards_t, w, args.device,
                lambda ev: print(f"  [fit] {ev}", flush=True),
                gen, args.passes, 128, 2.0, pre_pass=False, batch_of=LT.batch_of,
            )
            # Quiet-twin calibration pass (boost quiet twins 2.4x at lower LR so QUIET_FAST & H_cb false <= 2%!)
            w_cal, _ = compute_cb2_weights(rows, meta, cb2_mass=0.34, cb1_mass=0.30, leg_mass=0.36, att_mul=1.0, quiet_mul=2.4)
            for pg in opt.param_groups:
                pg["lr"] = args.lr * 0.25
            FT.passes(
                LT, net, opt, rows, cards_t, w_cal, args.device,
                lambda ev: print(f"  [cal] {ev}", flush=True),
                gen, 5, 128, 2.0, pre_pass=False, batch_of=LT.batch_of,
            )

        net.eval()
        cand_pt = work / "cand_r01.pt"
        TP1T._save_ckpt(cand_pt, net, opt, CB2_DRILL_NAMES, init=args.parent)

        rep = run_full_exam(cand_pt, net, args.parent, P, device=args.device, out_json=work / "exam_report.json", chunk=args.chunk)
        if rep["accepted"]:
            shutil.copy2(cand_pt, final_pt)
            print(f"\nACCEPTED! Saved weights to {final_pt}", flush=True)
        else:
            print("\nNOT ACCEPTED on Round 1; inspect exam_report.json!", flush=True)
            sys.exit(2)
    elif args.cmd == "exam":
        net = TK.restore(str(final_pt), device=args.device)[0]
        rep = run_full_exam(final_pt, net, args.parent, P, device=args.device, out_json=Path(args.work) / "exam_report.json", chunk=args.chunk)
        if not rep["accepted"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
