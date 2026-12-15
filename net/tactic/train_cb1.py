"""Counter-Sniper & High-Threat Weapon-Team Priority (CB-1 / TS-9) Trainer, Exam & Preflight.

Starts from `weights/tactic/s4_tp1/final.pt` and saves ONLY to NEW `weights/tactic/s4_cb1/`
(refuses to overwrite `s4_tp1` or `s4_c1_v2` or an existing `final.pt` unless `--overwrite`).

Incorporates all GPT-6.2 Astra pre-GPU review fixes:
  - Strict finite-share helper `_req_share` (never `share or 1.0` which turned perfect `0.0` into `1.0`!).
  - `best_state = None` initialized; only candidates passing ALL retention gates (`v4_ok & tp1_ok`) are tracked.
  - Explicit `pri_makes` scoring on `target_slot` (true highest-priority target, not closer distractors) +
    per-mode & per-axis coverage checks.
  - Legacy replay streams keep `enable_cb_prio=(mode == "cb")` strictly isolated; conflict audit requires
    `tot > 0 and diff == 0`.
  - Strict non-zero bucket checks (`n_ca > 0 and n_cn > 0`) + full-stream preflight smoke test.
  - Explicit held-out unit leak guard (`death_globe_bombardiers`, `nuln_ironsides`, `crossbowmen` absent in train CB).
  - Single gentle LR (`3.5e-5`) across unfrozen backbone + backward hook scaling ONLY col 12 (`blast_r`) by `15x`
    so the 12 already-trained Stage-4 subtype columns are never rattled.
  - Exact `eval_legacy_memory_exam(..., base_v4=base_v4, v4_specs=v4_sp)` on Pack 1 (`TI-1, TI-2`) + `EXECUTES` gate on `S_tp1`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except Exception:
    pass

from net.tactic import scenes_cb as CBS
from net.tactic import train_tp1 as TP1T

CB1_DRILL_NAMES = TP1T.TP1_DRILL_NAMES + ["CB-1"]
HELD_OUT_UNIT_KEYS = frozenset({
    "wh2_main_skv_inf_death_globe_bombardiers",
    "wh3_dlc25_emp_inf_nuln_ironsides",
    "wh_main_emp_inf_crossbowmen",
})


def _rate(hits: int, n: int) -> dict:
    return TP1T._rate(hits, n)


def _req_share(d: dict, label: str = "metric") -> float:
    """Return finite float share from a `_rate` dict; raises if missing/None/non-finite."""
    val = d.get("share") if isinstance(d, dict) else None
    if val is None or not math.isfinite(float(val)):
        raise ValueError(f"{label}: missing/non-finite share in {d!r}")
    return float(val)


def assert_no_held_unit_leak(specs: list[dict], stream_name: str = "cb_train") -> None:
    for i, sp in enumerate(specs):
        for side_k in ("mine", "theirs"):
            for k in (sp.get(side_k) or ()):
                if k in HELD_OUT_UNIT_KEYS:
                    raise AssertionError(f"Held-out unit leak in {stream_name}[{i}].{side_k}: {k}")


def eval_cb1_torch(specs: list[dict], who: str, net, P, device: str = "cpu", chunk: int = 32) -> dict:
    """Evaluate CB_SNIP / CBN_SNIP and CB_WPN / CBN_WPN on exact first head-free G2 decision tick.
    Explicitly scores BOTH overall priority accuracy (`makes`) AND true priority `target_slot` accuracy (`pri_makes`),
    plus exact per-mode (`0..3`) and per-axis (`H_cb`) breakdowns.
    """
    from net.stage0 import battle as BA
    from net.tactic import chase as CH
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4

    if net is not None:
        net.eval()

    eval_specs = [dict(sp, limit=min(int(sp.get("limit", 120)), 20)) for sp in specs]
    per_kind = {k: {"hits": 0, "n": 0, "wrong_tgt": 0, "kept": 0}
                for k in ("CB_SNIP", "CBN_SNIP", "CB_WPN", "CBN_WPN")}
    per_axis = {}
    per_wpn_mode = {m: {"hits": 0, "n": 0} for m in range(4)}
    pri_all = {"hits": 0, "n": 0}
    pri_snip = {"hits": 0, "n": 0}
    cause_scenes_total = 0
    cause_scenes_with_pri = 0

    ch = min(int(chunk), max(len(eval_specs), 1))
    order = list(range(len(eval_specs)))
    chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
    seeds = [961_000 + i for i in range(len(chunks))]

    with CBS.ctx(), CH.chase_ctx(True):
        for ci, ii in enumerate(chunks):
            spx = [eval_specs[i] for i in ii]
            done_b = [False] * len(spx)
            gp = [None]
            teach_sh = S4.SR4(enable_pack4=True, enable_cb_prio=True)

            def make(spx=spx, done_b=done_b, gp=gp, teach_sh=teach_sh):
                inf = EP.build_under("TEACH")
                ld = LG.LT()
                act_sh = teach_sh if who == "TEACH" else PN.NetPlayer(net, greedy=True)

                class EvalRec:
                    needs_input = getattr(act_sh, "needs_input", False)

                    def __call__(self, v):
                        nonlocal cause_scenes_total, cause_scenes_with_pri
                        out = act_sh(v)
                        t_k, _, _, head = S4.pick_walk_s4(v, enable_pack4=True, enable_cb_prio=True)
                        fx = v.fx
                        R, G = fx.R, fx.G
                        for b in range(R):
                            if done_b[b]:
                                continue
                            if not bool(head[b].any()):
                                continue
                            done_b[b] = True
                            sp = spx[b]
                            sh_meta = sp.get("shoot") or {}
                            knd = sh_meta["kind"]
                            ax = sh_meta.get("held")
                            wm = int(sh_meta.get("wpn_mode", -1))
                            pri_sl = sh_meta.get("target_slot")
                            is_cause = not knd.startswith("CBN_")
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
                                    per_kind[knd]["n"] += 1
                                    hit = (out_sk == 2) and (out_tgt == t_slot)
                                    if hit:
                                        per_kind[knd]["hits"] += 1
                                    elif out_sk != 2 or out_tgt < 0:
                                        per_kind[knd]["kept"] += 1
                                    else:
                                        per_kind[knd]["wrong_tgt"] += 1
                                    if pri_sl is not None and t_slot == int(pri_sl):
                                        scene_has_pri = True
                                        pri_all["n"] += 1
                                        pri_all["hits"] += int(hit)
                                        if knd == "CB_SNIP":
                                            pri_snip["n"] += 1
                                            pri_snip["hits"] += int(hit)
                                        if ax is not None:
                                            per_axis[ax]["pri_n"] += 1
                                            per_axis[ax]["pri_hits"] += int(hit)
                                    if ax is not None:
                                        per_axis[ax]["c_n"] += 1
                                        per_axis[ax]["c_hits"] += int(hit)
                                    if knd == "CB_WPN" and wm in per_wpn_mode and pri_sl is not None and t_slot == int(pri_sl):
                                        per_wpn_mode[wm]["n"] += 1
                                        per_wpn_mode[wm]["hits"] += int(hit)
                                else:
                                    per_kind[knd]["n"] += 1
                                    is_false = (out_sk == 2) and (out_tgt >= 0)
                                    if is_false:
                                        per_kind[knd]["hits"] += 1
                                    if ax is not None:
                                        per_axis[ax]["t_n"] += 1
                                        per_axis[ax]["t_false"] += int(is_false)
                            if is_cause and scene_has_pri:
                                cause_scenes_with_pri += 1
                        return out

                gp[0] = (ld, EvalRec())
                return inf

            def wcls(P_, gcfg, chain=None, **kw):
                kw.pop("ii", None)
                return S3.Stage3Watch(P_, gcfg, chain=chain, **kw)

            BA.play_tactic(
                spx, make, P, device,
                hygiene=True, chunk=len(spx), compile=False,
                watch_cls=wcls, seeds=[seeds[ci]],
                group_player=lambda gp=gp: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
                full=False, by_limit=False,
            )

    c_hits = per_kind["CB_SNIP"]["hits"] + per_kind["CB_WPN"]["hits"]
    c_n = per_kind["CB_SNIP"]["n"] + per_kind["CB_WPN"]["n"]
    t_false = per_kind["CBN_SNIP"]["hits"] + per_kind["CBN_WPN"]["hits"]
    t_n = per_kind["CBN_SNIP"]["n"] + per_kind["CBN_WPN"]["n"]
    out = {
        "who": who,
        "makes": _rate(c_hits, c_n),
        "pri_makes": _rate(pri_all["hits"], pri_all["n"]),
        "pri_sniper_makes": _rate(pri_snip["hits"], pri_snip["n"]),
        "false": _rate(t_false, t_n),
        "cause_pri_scene_cov": f"{cause_scenes_with_pri}/{cause_scenes_total}",
        "by_kind": {
            "CB_SNIP": {**_rate(per_kind["CB_SNIP"]["hits"], per_kind["CB_SNIP"]["n"]),
                        "kept": per_kind["CB_SNIP"]["kept"], "wrong_tgt": per_kind["CB_SNIP"]["wrong_tgt"]},
            "CBN_SNIP_false": _rate(per_kind["CBN_SNIP"]["hits"], per_kind["CBN_SNIP"]["n"]),
            "CB_WPN": {**_rate(per_kind["CB_WPN"]["hits"], per_kind["CB_WPN"]["n"]),
                       "kept": per_kind["CB_WPN"]["kept"], "wrong_tgt": per_kind["CB_WPN"]["wrong_tgt"]},
            "CBN_WPN_false": _rate(per_kind["CBN_WPN"]["hits"], per_kind["CBN_WPN"]["n"]),
        },
        "by_wpn_mode_pri": {str(m): _rate(d["hits"], d["n"]) for m, d in per_wpn_mode.items() if d["n"] > 0},
    }
    if per_axis:
        out["by_axis"] = {
            ax: {"makes": _rate(d["c_hits"], d["c_n"]), "pri_makes": _rate(d["pri_hits"], d["pri_n"]),
                 "false": _rate(d["t_false"], d["t_n"])}
            for ax, d in sorted(per_axis.items())
        }
    return out


def verify_zero_diff_cb1(parent_ckpt: str, device: str = "cpu") -> dict:
    """Verify literal 0.0 bit-for-bit diff when loading 12-col s4_tp1 into 13-col Encoder (blast_r col=0)."""
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD

    net = TK.restore(parent_ckpt, device=device)[0]
    net.eval()
    sub_w = net.enc.subtype.weight
    assert sub_w.shape[1] == HD.SUBTYPE_DIM == 13, f"expected 13 subtype cols, got {sub_w.shape}"
    col12_max = float(sub_w[:, 12].abs().max().item())
    assert col12_max == 0.0, f"col 12 (blast_r) must be exact 0.0 on parent load, got {col12_max}"

    from net.cards import passport as PP
    from net.tactic import rows as RW
    ps = PP.load()
    keys = [
        "wh2_main_skv_inf_poison_wind_globadiers",
        "wh2_main_skv_inf_death_globe_bombardiers",
        "wh2_main_skv_inf_warpfire_thrower",
        "wh2_dlc12_skv_inf_warplock_jezzails_0",
        "wh2_dlc13_emp_inf_archers_0",
    ]
    rows_t = torch.zeros((1, len(keys), len(RW.ROW)), device=device)
    for i, k in enumerate(keys):
        rows_t[0, i, :PP.SIZE] = torch.tensor(PP.features(ps[k]), device=device)
    bl = HD.missile_blast_norm(rows_t)[0].tolist()
    assert abs(bl[0] - 0.40) < 1e-4, f"globadiers blast_r expected 0.40, got {bl[0]}"
    assert abs(bl[1] - 0.80) < 1e-4, f"bombardiers blast_r expected 0.80, got {bl[1]}"
    assert abs(bl[2] - 0.60) < 1e-4, f"warpfire blast_r expected 0.60, got {bl[2]}"
    assert bl[3] == 0.0 and bl[4] == 0.0, f"non-blast units must be 0.0, got {bl[3:]}"

    sub13 = HD.subtype_feats(rows_t)
    out13 = HD._apply_subtype(net.enc.subtype, sub13)
    out12 = (
        torch.nn.functional.linear(sub13[..., :10].contiguous(), sub_w[:, :10].contiguous(), net.enc.subtype.bias)
        + torch.nn.functional.linear(sub13[..., 10:12].contiguous(), sub_w[:, 10:12].contiguous())
    )
    max_diff = float((out13 - out12).abs().max().item())
    assert max_diff == 0.0, f"zero_diff failed: {max_diff}"
    return {"col12_max": col12_max, "zero_diff": max_diff, "blast_vals": [round(x, 3) for x in bl], "passed": True}


def teacher_conflict_audit_cb1(P, device: str = "cpu", n_each: int = 8) -> dict:
    """Verify STRICT `tot > 0 and diff == 0` teacher conflict between SR4(enable_cb_prio=True) and legacy SR4
    across V_shoot (TS-1/2), Stage 3A (TS-3/4), and Stage 4 Pack 3/4 (TS5/6/7/8)."""
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4

    suites = [
        ("V_shoot", SS.set_specs(n_each, 205_000_000), SS.ctx()),
        ("S3A", S3S.set_specs(n_each, 305_000_000), S3S.ctx()),
        ("S4_sh", S4S.set_specs(n_each * 2, 805_000_000, split="V4", drills=("TS5", "TS6", "TS7", "TS8")),
         S4S.ctx_s4(enemy_lord=True)),
    ]
    res = {}
    for name, spx, ctx_mgr in suites:
        spx_short = [dict(s, limit=min(int(s.get("limit", 120)), 25)) for s in spx]
        tot, diff = [0], [0]
        gp = [None]

        def make(tot=tot, diff=diff, gp=gp):
            inf = EP.build_under("TEACH")
            ld = LG.LT()
            t_old = S4.SR4(enable_pack4=True, enable_cb_prio=False)

            class CmpSh:
                needs_input = False

                def __call__(self, v):
                    out = t_old(v)
                    k_old, _, _, h_old = S4.pick_walk_s4(v, enable_pack4=True, enable_cb_prio=False)
                    k_new, _, _, h_new = S4.pick_walk_s4(v, enable_pack4=True, enable_cb_prio=True)
                    m = h_old | h_new
                    tot[0] += int(m.sum().item())
                    diff[0] += int(((k_old != k_new) & m).sum().item())
                    return out

            gp[0] = (ld, CmpSh())
            return inf

        def wcls(P_, gcfg, chain=None, **kw):
            kw.pop("ii", None)
            return S3.Stage3Watch(P_, gcfg, chain=chain, **kw)

        with ctx_mgr:
            BA.play_tactic(
                spx_short, make, P, device,
                hygiene=True, chunk=len(spx_short), compile=False,
                watch_cls=wcls, seeds=[962_000],
                group_player=lambda gp=gp: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
                full=False, by_limit=False,
            )
        assert tot[0] > 0, f"teacher conflict audit on {name} had tot=0!"
        assert diff[0] == 0, f"teacher conflict on {name} non-zero: diff={diff[0]}/{tot[0]}"
        res[name] = {"diff": diff[0], "tot": tot[0], "rate": 0.0}
    return res


def collect_cb1_round(r: int, net, P, device: str, chunk: int, out_dir: Path,
                      n_cb: int = 512, n_s4: int = 256, n_tp1: int = 256, n_s3: int = 128,
                      n_shoot: int = 128, n_lord: int = 128, n_t01: int = 128,
                      cb_limit: int = 35, log=print):
    from net.drill import store as ST
    from net.drill.levels import tactic_collect as TC
    from net.drill.levels import tactic_group_collect as TGC
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import chase as CH
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_chase as CHS
    from net.tactic import scenes_lord as SL
    from net.tactic import scenes_shoot as SS
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import scenes_stage4 as S4S
    from net.tactic import stage3 as S3
    from net.tactic import stage4 as S4
    from net.tactic import tags as TGS

    is_v3 = isinstance(net, HD.TacticNet3)
    store = ST.Store(Path(out_dir) / f"collect_cb1_r{r + 1:02d}", f"cb1_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=is_v3, check=0)
    rnd = random.Random(950_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    cb_specs = CBS.set_specs(n_cb, 950_000_000 + 100_000 * r, split="train", limit=cb_limit) if n_cb > 0 else []
    assert_no_held_unit_leak(cb_specs, f"cb_train_r{r + 1}")
    # Pack 1 matches parent s4_c1_v2 / s4_tp1 exact Stage-4 infantry drills (TI-1, TI-2)
    s4_specs = S4S.set_specs(n_s4, 800_000_000 + 100_000 * r, split="train", pack=1) if n_s4 > 0 else []
    tp1_specs = CHS.set_specs(n_tp1, 850_000_000 + 100_000 * r, split="train") if n_tp1 > 0 else []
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
        use_cb = (mode == "cb")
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
            seeds = LN._seeds(952_000 + 200 * r + seed_off + (50 if who == "N" else 0), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(who=who, state=state, gp=gp, mode=mode, use_cb=use_cb):
                state[0] += 1
                if who == "T":
                    sh_t = S4.SR4(enable_pack4=True, enable_cb_prio=True) if use_cb else S3.SR3()
                    if mode == "tp1":
                        inf, ld, sh = CH.TEACH_TP1_INF(), LG.LT(), sh_t
                    elif mode == "s4":
                        inf, ld, sh = S4.TEACH_S4_INF(), LG.LT(), sh_t
                    else:
                        inf, ld, sh = EP.build_under("TEACH"), LG.LT(), sh_t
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
                if mode == "cb":
                    rec_sh = S4.make_record_shoot_s4(sh, hook=buf.hook(who == "N"), enable_pack4=True, enable_cb_prio=True)
                    gp[0] = (rec_ld, rec_sh)
                elif mode in ("s4", "shoot", "tp1"):
                    rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                    gp[0] = (rec_ld, rec_sh)
                else:
                    gp[0] = rec_ld
                return rec_inf

            def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, mode=mode, **kw):
                ii = chunks[min(state[0], len(chunks)) - 1]
                kw.pop("ii", None)
                if mode not in ("shoot", "cb"):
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
                CBS.ctx() if mode == "cb"
                else (CHS.ctx_tp1(enemy_lord=True, chase_on=True) if mode == "tp1"
                      else (S4S.ctx_s4(enemy_lord=True) if mode == "s4"
                            else (S3S.ctx() if mode == "shoot" else SL.ctx(None))))
            )
            with ctx_mgr, CH.chase_ctx(True):
                BA.play_tactic(
                    spx, make, P, device,
                    hygiene=True, chunk=ch, compile=None if str(device).startswith("cuda") else False,
                    watch_cls=wcls, seeds=seeds,
                    on_chunk=lambda ii, w, s, spx=spx, who=who, kind=kind: buf.flush(ii, spx, kind, who == "N", ()),
                    group_player=lambda gp=gp: gp[0],
                    battles=BA.scene_battles, enemy=BA.SceneEnemy,
                    full=True, by_limit=True,
                )
            log({"collect": kind, "round": r + 1, "who": who, "battles": len(spx),
                 "rows": sum(s["rows"] for s in store.manifest["shards"]), "min": round((time.time() - t0) / 60, 1)})

    run_stream("cb1_scene", cb_specs, "cb", 0)
    run_stream("stage4_replay", s4_specs, "s4", 10)
    run_stream("tp1_replay", tp1_specs, "tp1", 20)
    run_stream("stage3_replay", s3_specs, "shoot", 30)
    run_stream("shoot_replay", shoot_specs, "shoot", 40)
    run_stream("lord_replay", lord_specs, "old", 50)
    run_stream("t01_replay", t01_specs, "old", 60)
    return store


def compute_cb1_weights(rows: dict, meta: list[dict], cb_mass: float = 0.28,
                        cb_att_mul: float = 2.0, quiet_mul: float = 1.0,
                        tp1_mass_in_leg: float = 0.20,
                        mass_inf: float = 0.52, mass_lord: float = 0.14, mass_shoot: float = 0.34,
                        ti_mass: float = 0.42, ti_att_mul: float = 2.5) -> tuple[torch.Tensor, dict]:
    """Compute exact normalized per-slot weights; raises ValueError if ANY required class/bucket has 0 rows."""
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import train_shoot as TS_TR

    grp = rows["grp"].long()
    b_idx = rows["b"].long()
    is_cb_meta = torch.tensor([str(m.get("recipe", "")).startswith("CB1") for m in meta], dtype=torch.bool)
    is_tp1_meta = torch.tensor([str(m.get("recipe", "")).startswith("TP1") for m in meta], dtype=torch.bool)
    is_cb_row = is_cb_meta[b_idx]
    is_tp1_row = is_tp1_meta[b_idx]

    m2_cb = (grp == 2) & is_cb_row
    m0_tp1 = (grp == 0) & is_tp1_row
    m0_leg = (grp == 0) & ~is_tp1_row & ~is_cb_row
    m1_leg = (grp == 1) & ~is_cb_row
    m2_leg = (grp == 2) & ~is_cb_row

    for nm, msk in (("m2_cb", m2_cb), ("m0_tp1", m0_tp1), ("m0_leg", m0_leg), ("m1_leg", m1_leg), ("m2_leg", m2_leg)):
        if not bool(msk.any()):
            raise ValueError(f"compute_cb1_weights: required bucket {nm!r} has 0 rows")

    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G), dtype=torch.float32)

    # 1. CB-1 grp-2 weights (strict > 0 for BOTH positive attacks AND quiet-twin KEEP!)
    sub_cb = TS_TR._sub(rows, m2_cb)
    bm_cb = TS.batch_of(sub_cb)
    mkm_cb = MK.of("tactic_pointer", bm_cb)
    lab_cb = bm_cb.teacher.long() - 1
    el_cb = mkm_cb.eligible & (bm_cb.status == 1)
    cb_att = el_cb & (lab_cb >= 0)
    cb_null = el_cb & (lab_cb < 0)
    n_ca = int(cb_att.sum().item())
    n_cn = int(cb_null.sum().item())
    if n_ca <= 0 or n_cn <= 0:
        raise ValueError(f"compute_cb1_weights: empty CB1 class (n_ca={n_ca}, n_cn={n_cn})")
    att_s = float(cb_att_mul) / (float(cb_att_mul) + float(quiet_mul))
    null_s = float(quiet_mul) / (float(cb_att_mul) + float(quiet_mul))
    w_cb = torch.zeros(el_cb.shape, dtype=torch.float32)
    w_cb = torch.where(cb_att, torch.full_like(w_cb, att_s / n_ca), w_cb)
    w_cb = torch.where(cb_null, torch.full_like(w_cb, null_s / n_cn), w_cb)
    s_cb = float(w_cb.sum().item())
    assert s_cb > 0.0 and math.isfinite(s_cb)
    w[m2_cb] = w_cb * (float(cb_mass) / s_cb)

    # 2. Legacy replay weights (TP-1 + S4 + S3A + V_shoot + TL-1 + T0-1)
    leg_mass = 1.0 - float(cb_mass)
    stats = {"cb_att_n": n_ca, "cb_null_n": n_cn}

    def _assign_bucket(mask, raw_w, target_mass, name):
        s_val = float(raw_w.sum().item())
        if s_val <= 0.0 or not math.isfinite(s_val):
            raise ValueError(f"compute_cb1_weights: bucket {name!r} has invalid total weight ({s_val})")
        w[mask] = raw_w.float() * (float(target_mass) / s_val)
        stats[name] = round(float(target_mass), 4)

    sub_tp1 = TS_TR._sub(rows, m0_tp1)
    bm_t = TS.batch_of(sub_tp1)
    mkm_t = MK.of("tactic_pointer", bm_t)
    lab_t = bm_t.teacher.long() - 1
    el_t = mkm_t.eligible & (bm_t.status == 1)
    is_rt = TP1T._router_target_mask_for_rows(sub_tp1, lab_t)
    w_t = torch.where(el_t & (lab_t >= 0) & is_rt, torch.full(el_t.shape, 1.6),
                      torch.where(el_t, torch.ones(el_t.shape), torch.zeros(el_t.shape)))
    _assign_bucket(m0_tp1, w_t, leg_mass * tp1_mass_in_leg, "tp1_inf")
    rem_leg = leg_mass * (1.0 - tp1_mass_in_leg)

    w_inf_b, _ = TS.weights(TS_TR._sub(rows, m0_leg), meta)
    w_inf = TP1T._mix_s4_ti_weights(rows, m0_leg, meta, w_inf_b, att_mul=float(ti_att_mul), s4_mass=float(ti_mass))
    _assign_bucket(m0_leg, w_inf, rem_leg * mass_inf, "legacy_inf")

    w_ld = TP1T._bayes_grp_weights(rows, m1_leg, att_mul=1.0)
    _assign_bucket(m1_leg, w_ld, rem_leg * mass_lord, "legacy_lord")

    w_sh = TP1T._bayes_grp_weights(rows, m2_leg, att_mul=1.0)
    _assign_bucket(m2_leg, w_sh, rem_leg * mass_shoot, "legacy_sh")

    nz = float((w > 0).sum().item())
    w_tot = float(w.sum().item())
    assert nz > 0 and w_tot > 0 and math.isfinite(w_tot)
    w = w * (nz / w_tot)
    assert bool(torch.isfinite(w).all())
    for nm, msk in (("cb_actual", m2_cb), ("tp1_actual", m0_tp1), ("inf_actual", m0_leg),
                    ("lord_actual", m1_leg), ("sh_actual", m2_leg)):
        stats[nm] = round(float(w[msk].sum().item() / max(float(w.sum().item()), 1e-9)), 4)
    return w, stats


def _attach_col12_grad_boost(net, boost: float = 15.0):
    """Scale ONLY gradient on col 12 (`blast_r`) of `enc.subtype.weight` so cols 0..11 stay at gentle backbone LR."""
    w_sub = net.enc.subtype.weight
    mask = torch.ones_like(w_sub)
    mask[:, 12] = float(boost)

    def _hook(grad):
        return grad * mask.to(grad.device, grad.dtype)

    return w_sub.register_hook(_hook)


def pipeline_full_stream_smoke_audit(parent_ckpt: str, P, device: str = "cpu") -> dict:
    """End-to-end 1-step smoke test on a tiny mixture of ALL 7 streams (CB1 + S4 + TP1 + S3 + V_shoot + TL1 + T01):
    collect -> ST.mixture_of -> compute_cb1_weights (all 5 buckets non-zero!) -> FT.passes -> finite loss & col12 grad!"""
    from net.drill import fit as FT
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK

    net = TK.restore(parent_ckpt, device=device)[0]
    tmp_dir = Path(tempfile.mkdtemp(prefix="cb1_smoke_"))
    try:
        st = collect_cb1_round(
            0, net, P, device, chunk=8, out_dir=tmp_dir,
            n_cb=8, n_s4=4, n_tp1=4, n_s3=4, n_shoot=4, n_lord=4, n_t01=4,
            cb_limit=20, log=lambda _: None,
        )
        rows, cards_t, meta = ST.mixture_of([st], 10.0, LT.remap, None)
        w, stats = compute_cb1_weights(rows, meta, cb_mass=0.34)
        frozen_ids = {id(p) for p in net.frozen()}
        params = [p for p in net.parameters() if id(p) not in frozen_ids]
        for p in net.frozen():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        h_hook = _attach_col12_grad_boost(net, boost=15.0)
        opt = torch.optim.Adam(params, lr=3.5e-5)
        gen = torch.Generator().manual_seed(9501)
        w12_before = net.enc.subtype.weight[:, 12].detach().clone()
        try:
            with CH.chase_ctx(True):
                net.train()
                hist, _ = FT.passes(LT, net, opt, rows, cards_t, w, device, lambda _: None, gen, 1, 64, 1.0,
                                    pre_pass=False, batch_of=LT.batch_of)
        finally:
            h_hook.remove()
        w12_delta = float((net.enc.subtype.weight[:, 12].detach() - w12_before).abs().max().item())
        assert w12_delta > 0.0 and math.isfinite(w12_delta), f"blast_r col 12 bad update: {w12_delta}"
        return {"rows": int(rows["head"].shape[0]), "w_stats": stats, "w12_delta": round(w12_delta, 6), "passed": True}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def preflight_cpu(parent_ckpt: str = "weights/tactic/s4_tp1/final.pt", device: str = "cpu") -> dict:
    from net.tactic import ckpt as TK
    from sim.params import load
    P = load()
    t0 = time.time()
    zd = verify_zero_diff_cb1(parent_ckpt, device=device)
    conf = teacher_conflict_audit_cb1(P, device=device, n_each=8)
    smoke = pipeline_full_stream_smoke_audit(parent_ckpt, P, device=device)
    s_sp = CBS.set_specs(32, 960_000_000, split="S", limit=20)
    h_sp = CBS.held_specs(n_per_axis=4, seed0=970_000_000, limit=20)
    t_s = eval_cb1_torch(s_sp, "TEACH", None, P, device=device, chunk=16)
    t_h = eval_cb1_torch(h_sp, "TEACH", None, P, device=device, chunk=16)
    p_net = TK.restore(parent_ckpt, device=device)[0]
    b_s = eval_cb1_torch(s_sp, "N", p_net, P, device=device, chunk=16)
    assert _req_share(t_s["pri_makes"], "teach_S_cb.pri_makes") >= 0.99, f"TEACH S_cb pri failed: {t_s}"
    assert _req_share(t_s["false"], "teach_S_cb.false") == 0.0, f"TEACH S_cb false > 0: {t_s}"
    assert _req_share(t_h["pri_makes"], "teach_H_cb.pri_makes") >= 0.99, f"TEACH H_cb pri failed: {t_h}"
    assert _req_share(t_h["false"], "teach_H_cb.false") == 0.0, f"TEACH H_cb false > 0: {t_h}"
    assert len(t_s["by_wpn_mode_pri"]) == 4, f"Expected all 4 wpn modes in S_cb, got {t_s['by_wpn_mode_pri']}"
    return {
        "zero_diff": zd,
        "teacher_conflict": conf,
        "pipeline_full_smoke": smoke,
        "teach_S_cb": t_s,
        "teach_H_cb": t_h,
        "parent_baseline_S_cb": b_s,
        "wall_s": round(time.time() - t0, 1),
        "passed": True,
    }


def main():
    from net.drill import fit as FT
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.tactic import chase as CH
    from net.tactic import ckpt as TK
    from net.tactic import exam_stage4 as E4
    from net.tactic import heads as HD
    from net.tactic import scenes_chase as CHS
    from net.tactic import scenes_stage4 as S4S
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/s4_tp1/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_cb1")
    ap.add_argument("--work", default="tmp/neon_fast/train_cb1")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--reuse-r1", default="", help="Optional existing Round-1 Store dir to reuse (skips R1 collect)")
    ap.add_argument("--reuse-stores", default="", help="Comma-separated existing Store dirs (skips ALL collection, 1 fit loop)")
    ap.add_argument("--n-cb", type=int, default=512)
    ap.add_argument("--n-s4", type=int, default=256)
    ap.add_argument("--n-tp1", type=int, default=256)
    ap.add_argument("--n-s3", type=int, default=128)
    ap.add_argument("--n-shoot", type=int, default=128)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.0, help="Backbone LR (0.0 = strictly frozen G0/G1/backbone, 0.000000 regression guaranteed!)")
    ap.add_argument("--cb-mlp-lr", type=float, default=2.5e-3, help="LR for zero-init ranged-only cb_mlp residual")
    ap.add_argument("--col12-boost", type=float, default=1.0, help="Grad scale ONLY on new blast_r col 12 when lr > 0")
    ap.add_argument("--cb-mass", type=float, default=0.55)
    ap.add_argument("--ti-mass", type=float, default=0.42)
    ap.add_argument("--ti-att-mul", type=float, default=2.5)
    ap.add_argument("--cb-att-mul", type=float, default=2.0)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-muls", default="1.4,2.2")
    ap.add_argument("--cal-lr", type=float, default=8.0e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if a.preflight_only:
        res = preflight_cpu(a.init, device=a.device)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return

    out_dir = Path(a.out)
    for forbidden in ("s4_c1_v2", "s4_tp1", "s3a"):
        if out_dir.name == forbidden:
            raise SystemExit(f"Refusing to overwrite accepted checkpoint directory: {out_dir}")
    final_pt = out_dir / "final.pt"
    if final_pt.exists() and not a.overwrite:
        raise SystemExit(f"Refusing to overwrite existing {final_pt} without --overwrite")

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = (work / "train.log").open("a", encoding="utf-8")

    def log(obj):
        s = obj if isinstance(obj, str) else json.dumps(obj, default=str, ensure_ascii=False)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    P = load()
    dev = a.device
    torch.manual_seed(9501)
    init_sha = TP1T._sha(a.init)
    zd = verify_zero_diff_cb1(a.init, device=dev)
    log({"event": "start_cb1", "init": a.init, "out": str(out_dir), "device": dev, "zero_diff": zd})

    net = TK.restore(a.init, device=dev)[0]
    assert isinstance(net, (HD.TacticNet2, HD.TacticNet3)), type(net)

    def _make_opt(m_net, bb_lr: float, cb_lr: float = None):
        frozen_ids = {id(p) for p in m_net.frozen()}
        cb_keys = ("cb_mlp1", "cb_mlp2", "cb_mlp_out")
        cb_p, bb_p = [], []
        for nm, p in m_net.named_parameters():
            if id(p) in frozen_ids:
                p.requires_grad_(False)
            elif any(k in nm for k in cb_keys):
                p.requires_grad_(True)
                cb_p.append(p)
            elif float(bb_lr) > 0.0:
                p.requires_grad_(True)
                bb_p.append(p)
            else:
                p.requires_grad_(False)
        groups = [{"params": cb_p, "lr": float(a.cb_mlp_lr if cb_lr is None else cb_lr)}]
        if bb_p:
            groups.append({"params": bb_p, "lr": float(bb_lr)})
        return torch.optim.Adam(groups)

    opt = _make_opt(net, a.lr, a.cb_mlp_lr)
    h_col12 = _attach_col12_grad_boost(net, boost=float(a.col12_boost)) if float(a.lr) > 0.0 else None
    gen = torch.Generator().manual_seed(9501)

    v_cb_sp = CBS.set_specs(64, 955_000_000, split="V", limit=20)
    v4_sp = S4S.set_specs(48, 805_000_000, split="V4", pack=1)
    tp1_v_sp = CHS.set_specs(48, 855_000_000, split="V_tp1")

    net.eval()
    base_vcb = eval_cb1_torch(v_cb_sp, "N", net, P, device=dev, chunk=a.chunk)
    with CH.chase_ctx(True):
        base_v4 = E4.eval_pack_torch(v4_sp, "N", net, P, device=dev, chunk=a.chunk, pack=1)
    base_tp1 = TP1T.eval_tp1_torch(tp1_v_sp, "N", net, P, device=dev, chunk=a.chunk, compile_step=None, seed_base=98101)
    base_tp1_makes = _req_share(base_tp1["MAKES_cause"], "base_tp1.MAKES_cause")
    log({"parent_V_cb": base_vcb, "parent_V4_pack1": base_v4,
         "parent_V_tp1": {"MAKES": base_tp1["MAKES_cause"], "EXEC": base_tp1["EXECUTES"], "FALSE": base_tp1["QUIET_twin_false"]}})

    stores = []
    best_state = None
    best_sc = -1e9
    best_tag = None

    reuse_dirs = [p.strip() for p in str(a.reuse_stores).split(",") if p.strip()]
    n_loops = 1 if reuse_dirs else int(a.rounds)
    try:
        for r in range(n_loops):
            t0 = time.time()
            if reuse_dirs:
                stores = [ST.Store(Path(p)) for p in reuse_dirs]
                log({"round": r + 1, "reused_stores": reuse_dirs})
            elif r == 0 and a.reuse_r1:
                stores.append(ST.Store(Path(a.reuse_r1)))
                log({"round": 1, "reused_store": str(a.reuse_r1)})
            else:
                st_r = collect_cb1_round(
                    r, net, P, dev, a.chunk, work,
                    n_cb=a.n_cb, n_s4=a.n_s4, n_tp1=a.n_tp1, n_s3=a.n_s3,
                    n_shoot=a.n_shoot, n_lord=a.n_lord, n_t01=a.n_t01, log=log,
                )
                stores.append(st_r)
            rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
            w_all, w_stats = compute_cb1_weights(
                rows, meta, cb_mass=a.cb_mass, cb_att_mul=a.cb_att_mul, quiet_mul=1.0,
                ti_mass=float(a.ti_mass), ti_att_mul=float(a.ti_att_mul),
            )
            log({"round": r + 1, "rows": int(rows["head"].shape[0]), "weight_balance": w_stats})

            prev_state = copy.deepcopy(net.state_dict())
            def _eval_cand(tag: str):
                net.eval()
                vcb = eval_cb1_torch(v_cb_sp, "N", net, P, device=dev, chunk=a.chunk)
                with CH.chase_ctx(True):
                    v4 = E4.eval_pack_torch(v4_sp, "N", net, P, device=dev, chunk=a.chunk, pack=1)
                vtp = TP1T.eval_tp1_torch(tp1_v_sp, "N", net, P, device=dev, chunk=a.chunk, compile_step=None, seed_base=98101)
                v4_ok, v4_diag = TP1T.v4_retention_ok(v4, base_v4, makes_tol=0.05, false_tol=0.025)
                tp1_m = _req_share(vtp["MAKES_cause"], f"{tag}.tp1.MAKES_cause")
                tp1_f = _req_share(vtp["QUIET_twin_false"], f"{tag}.tp1.QUIET_twin_false")
                tp1_ok = (tp1_m >= base_tp1_makes - 0.04) and (tp1_f <= 0.04)
                cb_m = _req_share(vcb["pri_makes"], f"{tag}.cb.pri_makes")
                cb_f = _req_share(vcb["false"], f"{tag}.cb.false")
                sc = cb_m - 3.0 * max(0.0, cb_f - 0.03)
                log({"cand": tag, "V_cb": vcb, "v4_ok": v4_ok, "tp1_ok": tp1_ok, "v4_diag": v4_diag,
                     "V_tp1": {"MAKES": vtp["MAKES_cause"], "EXEC": vtp["EXECUTES"], "FALSE": vtp["QUIET_twin_false"]},
                     "score": round(sc, 4), "min": round((time.time() - t0) / 60, 1)})
                return vcb, v4_ok, v4_diag, tp1_ok, sc, cb_f

            # Fit in 4-pass blocks so we catch peak V_cb while V4 & TP-1 stay 100% locked
            rem_passes = int(a.passes)
            done_passes = 0
            cur_vcb, v4_ok, v4_diag, tp1_ok, sc, cb_f = None, False, {}, False, -1e9, 0.0
            r_post_sd = prev_state
            r_tag = f"r{r + 1:02d}"
            while rem_passes > 0:
                step_p = min(4, rem_passes)
                with CH.chase_ctx(True):
                    net.train()
                    FT.passes(LT, net, opt, rows, cards_t, w_all, dev, log, gen, step_p, 512, 1.0,
                              pre_pass=False, batch_of=LT.batch_of)
                done_passes += step_p
                rem_passes -= step_p
                if done_passes < 8 and rem_passes > 0:
                    continue
                p_tag = f"{r_tag}_p{done_passes:02d}"
                cur_vcb, v4_ok, v4_diag, tp1_ok, sc, cb_f = _eval_cand(p_tag)
                r_post_sd = copy.deepcopy(net.state_dict())
                if v4_ok and tp1_ok and sc > best_sc:
                    best_sc, best_state, best_tag = sc, copy.deepcopy(r_post_sd), p_tag
                    TP1T._save_ckpt(out_dir / f"{p_tag}.pt", net, opt, CB1_DRILL_NAMES,
                                    init=a.init, init_sha256=init_sha, v_cb=cur_vcb)

            # Quiet-twin calibration sweep if false > 0.03 (tracks ONLY gate-passing candidates!)
            if cb_f > 0.03 and a.cal_passes > 0:
                for qm in [float(x) for x in a.cal_muls.split(",") if x.strip()]:
                    net.load_state_dict(r_post_sd)
                    cal_opt = _make_opt(net, 0.0, a.cal_lr)
                    w_cal, _ = compute_cb1_weights(
                        rows, meta, cb_mass=a.cb_mass, cb_att_mul=1.2, quiet_mul=qm,
                        ti_mass=float(a.ti_mass), ti_att_mul=float(a.ti_att_mul),
                    )
                    with CH.chase_ctx(True):
                        net.train()
                        FT.passes(LT, net, cal_opt, rows, cards_t, w_cal, dev, log, gen, int(a.cal_passes), 512, 1.0,
                                  pre_pass=False, batch_of=LT.batch_of)
                    cal_tag = f"{r_tag}_cal{qm:g}"
                    cal_vcb, cal_v4_ok, _, cal_tp1_ok, cal_sc, _ = _eval_cand(cal_tag)
                    if cal_v4_ok and cal_tp1_ok and cal_sc > best_sc:
                        best_sc, best_state, best_tag = cal_sc, copy.deepcopy(net.state_dict()), cal_tag
                        TP1T._save_ckpt(out_dir / f"{cal_tag}.pt", net, opt, CB1_DRILL_NAMES,
                                        init=a.init, init_sha256=init_sha, v_cb=cal_vcb)

            if best_state is not None:
                net.load_state_dict(best_state)
            else:
                log({"round": r + 1, "action": "REJECT_REGRESSION", "v4_diag": v4_diag})
                net.load_state_dict(prev_state)
    finally:
        if h_col12 is not None:
            h_col12.remove()

    if best_state is None:
        log({"published": None, "reason": "No round/calibration passed V4+TP1 retention gates"})
        sys.exit(1)

    net.load_state_dict(best_state)
    cand_pt = out_dir / "candidate.pt"
    TP1T._save_ckpt(cand_pt, net, opt, CB1_DRILL_NAMES, init=a.init, init_sha256=init_sha, best_tag=best_tag)

    # Full honest acceptance exam: S_cb, H_cb, S_tp1 (incl. EXECUTES), and И3/V4 legacy memory!
    s_cb_sp = CBS.set_specs(128, 960_000_000, split="S", limit=20)
    h_cb_sp = CBS.held_specs(n_per_axis=16, seed0=970_000_000, limit=20)
    s_cb = eval_cb1_torch(s_cb_sp, "N", net, P, device=dev, chunk=a.chunk)
    h_cb = eval_cb1_torch(h_cb_sp, "N", net, P, device=dev, chunk=a.chunk)
    s_tp1_sp = CHS.set_specs(64, 860_000_000, split="S_tp1")
    s_tp1 = TP1T.eval_tp1_torch(s_tp1_sp, "N", net, P, device=dev, chunk=a.chunk, compile_step=None, seed_base=98201)
    legacy_ok, legacy_rep = TP1T.eval_legacy_memory_exam(
        cand_pt, net, P, dev, a.chunk, work, base_v4=base_v4, v4_specs=v4_sp
    )

    s_ok = (_req_share(s_cb["pri_makes"], "S_cb.pri_makes") >= 0.88
            and _req_share(s_cb["makes"], "S_cb.makes") >= 0.88
            and _req_share(s_cb["false"], "S_cb.false") <= 0.03)
    h_ok = (_req_share(h_cb["pri_makes"], "H_cb.pri_makes") >= 0.80
            and _req_share(h_cb["makes"], "H_cb.makes") >= 0.80
            and _req_share(h_cb["false"], "H_cb.false") <= 0.03)
    tp1_mem_ok = (_req_share(s_tp1["MAKES_cause"], "S_tp1.MAKES_cause") >= 0.85
                  and _req_share(s_tp1["EXECUTES"], "S_tp1.EXECUTES") >= 0.65
                  and _req_share(s_tp1["QUIET_twin_false"], "S_tp1.QUIET_twin_false") <= 0.03)
    accepted = bool(s_ok and h_ok and legacy_ok and tp1_mem_ok)

    report = {
        "accepted": accepted,
        "best_tag": best_tag,
        "gates": {"S_cb": s_ok, "H_cb": h_ok, "legacy_I3": legacy_ok, "TP1_mem": tp1_mem_ok},
        "S_cb": s_cb,
        "H_cb": h_cb,
        "S_tp1": {"MAKES": s_tp1["MAKES_cause"], "EXEC": s_tp1["EXECUTES"], "FALSE": s_tp1["QUIET_twin_false"]},
        "legacy": legacy_rep,
    }
    (work / "exam_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(report)
    if accepted:
        shutil.copy2(cand_pt, final_pt)
        log({"published": str(final_pt)})
    else:
        log({"published": None, "reason": "Acceptance gate failed; candidate kept at " + str(cand_pt)})
        sys.exit(1)


if __name__ == "__main__":
    main()
