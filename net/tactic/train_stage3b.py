"""3-group trainer for Stage 3B (T0-4: Infantry Screen Fast Flankers Approaching Allied Shooters) on top of s3a/final.pt.

Preserves ALL prior skills (T0-1 infantry, TL-1 lord, TS-1/2/3/4 shooters) while adding T0-4 infantry screening on
the shared TacticNet2 pointer across 5 balanced streams with explicit 3-group weighting (40% infantry / 40% shooters /
20% lord), optional dual-group (grp 0 + grp 2) Bayes calibration, and strict 5-way validation gate before publishing
weights/tactic/s3b/final.pt.

    python -m net.tactic.train_stage3b --init weights/tactic/s3a/final.pt --out weights/tactic/s3b --device cuda
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from net.drill import fit as FT
from net.drill import masks as MK
from net.drill import store as ST
from net.drill.levels import tactic as LT
from net.drill.levels import tactic_census as TS
from net.drill.levels import tactic_collect as TC
from net.drill.levels import tactic_group_collect as TGC
from net.tactic import exam_shoot as ES
from net.tactic import exam_stage3 as E3
from net.tactic import exam_stage3b as E3B
from net.tactic import scenes_shoot as SS
from net.tactic import scenes_stage3 as S3S
from net.tactic import scenes_stage3b as S3BS
from net.tactic import stage3 as S3
from net.tactic import stage3b as S3B
from net.tactic import train_shoot as TS_TR
from net.tactic import train_stage3 as S3_TR

V3B_THRESHOLDS = {
    "MAKES_SCREEN": 0.85,
    "QUIET_TWINS": 0.03,
    "EXECUTES": 0.80,
    "AMMO_CHARGE": 0,
}


def v3b_passes(vtbl, n_v3b=64):
    ms, ns = vtbl["MAKES_SCREEN"]["share"], vtbl["MAKES_SCREEN"]["n"]
    qt, nq = vtbl["QUIET_TWINS"]["share"], vtbl["QUIET_TWINS"]["n"]
    ex, ne = vtbl["EXECUTES"]["share"], vtbl["EXECUTES"]["n"]
    ac = vtbl.get("AMMO_CHARGE", 1)
    min_h = n_v3b // 2
    return (
        ms is not None and ns >= min_h and ms >= V3B_THRESHOLDS["MAKES_SCREEN"]
        and qt is not None and nq >= min_h and qt <= V3B_THRESHOLDS["QUIET_TWINS"]
        and ex is not None and ne >= min_h and ex >= V3B_THRESHOLDS["EXECUTES"]
        and ac == V3B_THRESHOLDS["AMMO_CHARGE"]
    )


def score_5way(v3b_tbl, v3_tbl, vs_tbl):
    ms = v3b_tbl["MAKES_SCREEN"]["share"] or 0.0
    qb = v3b_tbl["QUIET_TWINS"]["share"] if v3b_tbl["QUIET_TWINS"]["share"] is not None else 1.0
    sb = ms - qb
    sd = S3_TR.dual_score(v3_tbl, vs_tbl)
    return 0.55 * sb + 0.45 * sd


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _kind_mask(rows, meta, kinds):
    """[M] bool: rows whose battle meta['kind'] is in `kinds`."""
    lut = torch.tensor([m.get("kind") in kinds for m in meta], dtype=torch.bool)
    return lut[rows["b"].long()]


def _cal_group_weights(rows, sel, att_mul):
    """Bayes-calibrated weights on rows[sel]: eligible ATTACK gets att_mul, eligible KEEP gets 1.0."""
    b = TS.batch_of(TS_TR._sub(rows, sel))
    mk = MK.of("tactic_pointer", b)
    lab = b.teacher.long() - 1
    el = mk.eligible & (b.status == 1)
    return torch.where(
        el & (lab >= 0),
        torch.full(el.shape, float(att_mul)),
        torch.where(el & (lab < 0), torch.ones(el.shape), torch.zeros(el.shape)),
    )


def weights_3group_s3b(rows, meta, mass_inf=0.40, mass_shoot=0.40, mass_lord=0.20,
                       t04_share_of_inf=0.55, req_groups=(0, 1, 2)):
    """Explicit 3-group weighting (40% infantry / 40% shooters / 20% lord) for Stage 3B.

    Splits grp 0 (infantry) cleanly into:
      - 3-group streams (t04_scene, stage3_scene, shoot_scene): 50/50 balanced ATTACK/KEEP
        so T0-4 screening gets clean signal without polluting T0-1 family weights.
      - 2-group retention streams (t01_scene, lord_scene): exact tactic_census.weights (T0-1).
    """
    if "grp" not in rows:
        raise ValueError("weights_3group_s3b: missing required 'grp' key in rows")
    grp = rows["grp"].long()
    for g_id in req_groups:
        if not bool((grp == g_id).any()):
            raise ValueError(f"weights_3group_s3b: required group {g_id} missing (present={sorted(set(grp.tolist()))})")

    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G))
    info = {}
    m0, m1, m2 = grp == 0, grp == 1, grp == 2
    is_3g = _kind_mask(rows, meta, {"t04_scene", "stage3_scene", "shoot_scene"})
    m0_t04 = m0 & is_3g
    m0_ret = m0 & ~is_3g

    parts = {}
    if bool(m0_t04.any()) and bool(m0_ret.any()):
        w0a, i0a = TS_TR._balanced_group_weights(rows, m0_t04)
        w0b, _ = TS.weights(TS_TR._sub(rows, m0_ret), meta)
        parts["inf_t04"] = (m0_t04, w0a, mass_inf * t04_share_of_inf)
        parts["inf_ret"] = (m0_ret, w0b, mass_inf * (1.0 - t04_share_of_inf))
        info["inf_t04"] = i0a
        info["inf_ret"] = {"rows": int(m0_ret.sum()), "wsum": round(float(w0b.sum()), 1)}
    elif bool(m0_t04.any()):
        w0a, i0a = TS_TR._balanced_group_weights(rows, m0_t04)
        parts["inf_t04"] = (m0_t04, w0a, mass_inf)
        info["inf_t04"] = i0a
    elif bool(m0_ret.any()):
        w0b, _ = TS.weights(TS_TR._sub(rows, m0_ret), meta)
        parts["inf_ret"] = (m0_ret, w0b, mass_inf)
        info["inf_ret"] = {"rows": int(m0_ret.sum()), "wsum": round(float(w0b.sum()), 1)}

    if bool(m1.any()):
        w1, i1 = TS_TR._balanced_group_weights(rows, m1)
        parts["lord"] = (m1, w1, mass_lord)
        info["lord"] = i1
    if bool(m2.any()):
        w2, i2 = TS_TR._balanced_group_weights(rows, m2)
        parts["shooters"] = (m2, w2, mass_shoot)
        info["shooters"] = i2

    tot_target = sum(t for (_, wi, t) in parts.values() if float(wi.sum()) > 0)
    for _, (mask, wi, target) in parts.items():
        s = float(wi.sum())
        if s > 0 and tot_target > 0:
            w[mask] = wi * (target / tot_target) / s
    nz = float((w > 0).sum())
    if nz > 0:
        w = w * (nz / max(float(w.sum()), 1e-12))
    return w, info


def collect_round(r, net, P, device, chunk, out_dir,
                  n_t04=384, n_s3=256, n_shoot=192, n_lord=128, n_t01=192, log=print):
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_lord as SL

    store = ST.Store(Path(out_dir) / f"collect_r{r + 1:02d}", f"s3b_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=False, check=0)
    rnd = random.Random(400_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    # Stream 1: Stage 3B T0-4 scenes (IF / IFN), disjoint train range 400M..405M
    t04_seed0 = 400_000_000 + 100_000 * r
    S3BS.assert_seed_range("train", t04_seed0, n_t04)
    t04_specs = S3BS.set_specs(n_t04, t04_seed0) if n_t04 > 0 else []

    # Stream 2: Stage 3A retention (TS-3/4)
    s3_seed0 = 300_000_000 + 100_000 * r
    S3S.assert_seed_range("train", s3_seed0, n_s3)
    s3_specs = S3S.set_specs(n_s3, s3_seed0) if n_s3 > 0 else []

    # Stream 3: Stage Shooters retention (TS-1/2)
    shoot_seed0 = 200_000_000 + 100_000 * r
    SS.assert_seed_range("train", shoot_seed0, n_shoot)
    shoot_specs = SS.set_specs(n_shoot, shoot_seed0) if n_shoot > 0 else []

    # Stream 4: TL-1 lord retention (2-group mode)
    lord_specs = SL.set_specs(n_lord, 100_000_000 + 100_000 * r) if n_lord > 0 else []

    # Stream 5: T0-1 infantry retention (2-group mode, labelled by TEACH_S3B = 0% conflict with TEACH)
    t01_specs = []
    if n_t01 > 0:
        with SL.ctx(None):
            t01_all, _ = LN.round_specs(r, 0.25, 0.0, seeds=IM.L()["seeds"])
        t01_specs = t01_all[:n_t01]

    def run_stream(kind, sp, is_3g, seed_off):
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
            seeds = LN._seeds(402_000 + 300 * r + seed_off + (50 if who == "N" else 0), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(spx=spx, who=who, chunks=chunks, state=state, gp=gp, is_3g=is_3g):
                state[0] += 1
                if who == "T":
                    inf = S3B.TEACH_S3B()
                    ld = LG.LT()
                    sh = S3.SR3()
                else:
                    inf = PN.NetPlayer(net, greedy=True)
                    ld = PN.NetPlayer(net, greedy=True)
                    sh = PN.NetPlayer(net, greedy=True)
                main = TC.Seen(inf)
                buf.seen = main
                rec_inf = S3B.make_record_t04(main, hook=buf.hook(who == "N"), t01_tags=(not is_3g))
                rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                if is_3g:
                    rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                    gp[0] = (rec_ld, rec_sh)
                else:
                    gp[0] = rec_ld
                return rec_inf

            def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, is_3g=is_3g, kind=kind, **kw):
                ii = chunks[min(state[0], len(chunks)) - 1]
                kw.pop("ii", None)
                if not is_3g:
                    from net.stage0 import watch as W
                    return W.PinWatch(P_, gcfg, chain=chain, **kw)
                if kind == "t04_scene":
                    return S3B.T04Watch(P_, gcfg, chain=chain, **kw)
                so_map = {}
                for j, i in enumerate(ii):
                    so = (spx[i].get("shoot") or {}).get("seed_order")
                    if so is not None:
                        so_map[j] = (int(so[0]), int(so[1]))
                return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders=so_map, **kw)

            t0 = time.time()
            buf.part = f"{kind}_{who}"
            ctx_mgr = S3BS.ctx() if is_3g else SL.ctx(None)
            with ctx_mgr:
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

    run_stream("t04_scene", t04_specs, True, 0)
    run_stream("stage3_scene", s3_specs, True, 20)
    run_stream("shoot_scene", shoot_specs, True, 40)
    run_stream("lord_scene", lord_specs, False, 60)
    run_stream("t01_scene", t01_specs, False, 80)
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/s3a/final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="tmp/neon_fast/train_s3b")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-t04", type=int, default=384)
    ap.add_argument("--n-s3", type=int, default=256)
    ap.add_argument("--n-shoot", type=int, default=192)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=192)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-att-mul", type=float, default=1.25)
    ap.add_argument("--cal-lr", type=float, default=5e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from sim.params import load
    from net.tactic import ckpt as TK
    from net.tactic import exam_lordgrp as EL
    from net.tactic import heads as HD
    from net.tactic import scenes_lord as SL

    out_w = Path(a.out)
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
    torch.manual_seed(4444)
    init_sha = _sha(a.init)
    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(4444)
    log({"start": time.strftime("%H:%M"), "init": a.init, "init_sha": init_sha[:16], "rounds": a.rounds,
         "start_round": a.start_round, "passes": a.passes, "n_t04": a.n_t04, "n_s3": a.n_s3,
         "n_shoot": a.n_shoot, "n_lord": a.n_lord, "n_t01": a.n_t01, "lr": a.lr})

    v3b_specs, _ = E3B.specs_of("V3B", 64)
    v3_specs, _ = E3.specs_of("V3", 96)
    vs_specs, _ = ES.specs_of("V", 64)
    vtl_specs = SL.set_specs(64, 105_000_000)

    best_ck = None
    best_round = None
    best_tables = None
    best_passed = False
    best_sc = -1e9
    stores = []
    for pr in range(a.start_round):
        pdir = work / f"collect_r{pr + 1:02d}"
        if (pdir / "manifest.json").is_file():
            stores.append(ST.Store(pdir, f"s3b_r{pr + 1}", pr + 1))
    if stores:
        log({"loaded_prior_stores": len(stores), "start_round": a.start_round})

    for r in range(a.start_round, a.start_round + a.rounds):
        t0 = time.time()
        store = collect_round(
            r, net, P, dev, a.chunk, work,
            n_t04=a.n_t04, n_s3=a.n_s3, n_shoot=a.n_shoot, n_lord=a.n_lord, n_t01=a.n_t01, log=log,
        )
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        n_3g = a.n_t04 + a.n_s3 + a.n_shoot
        req_g = tuple(
            g for g, n in ((0, a.n_t01 + n_3g + a.n_lord), (1, a.n_lord + n_3g), (2, n_3g)) if n > 0
        )
        w, winfo = weights_3group_s3b(
            rows, meta, mass_inf=0.40, mass_shoot=0.40, mass_lord=0.20, req_groups=req_g,
        )
        log({"round": r + 1, "rows_total": int(rows["b"].shape[0]), "weights": winfo})
        hist, _ = FT.passes(LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 1024, 1.0,
                            pre_pass=False, batch_of=LT.batch_of)

        # Dual-group Bayes calibration on BOTH grp 0 (infantry T0-4) and grp 2 (shooters) so QUIET_TWINS <= 0.03
        if a.cal_passes > 0 and r + 1 >= 2:
            grp = rows["grp"].long()
            m0, m1, m2 = grp == 0, grp == 1, grp == 2
            is_3g = _kind_mask(rows, meta, {"t04_scene", "stage3_scene", "shoot_scene"})
            m0_t04 = m0 & is_3g
            m0_ret = m0 & ~is_3g

            wc = torch.zeros_like(w)
            cal_parts = []
            if bool(m0_t04.any()):
                w0_cal = _cal_group_weights(rows, m0_t04, a.cal_att_mul)
                cal_parts.append((m0_t04, w0_cal, 0.22 if bool(m0_ret.any()) else 0.40))
            if bool(m0_ret.any()):
                w0_ret, _ = TS.weights(TS_TR._sub(rows, m0_ret), meta)
                cal_parts.append((m0_ret, w0_ret, 0.18 if bool(m0_t04.any()) else 0.40))
            if bool(m1.any()):
                w1, _ = TS_TR._balanced_group_weights(rows, m1)
                cal_parts.append((m1, w1, 0.20))
            if bool(m2.any()):
                w2_cal = _cal_group_weights(rows, m2, a.cal_att_mul)
                cal_parts.append((m2, w2_cal, 0.40))

            tot_t = sum(t for (_, wi, t) in cal_parts if float(wi.sum()) > 0)
            if tot_t > 0:
                for mask, wi, target in cal_parts:
                    si = float(wi.sum())
                    if si > 0:
                        wc[mask] = wi * (target / tot_t) / si
                nz = float((wc > 0).sum())
                wc = wc * (nz / max(float(wc.sum()), 1e-12))
                opt_cal = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.cal_lr)
                log({"cal_passes": a.cal_passes, "cal_att_mul": a.cal_att_mul, "cal_lr": a.cal_lr,
                     "cal_groups": ["grp0_t04", "grp2_shoot"]})
                hist, _ = FT.passes(LT, net, opt_cal, rows, cards_t, wc, dev, log, gen, a.cal_passes, 1024, 1.0,
                                    pre_pass=False, batch_of=LT.batch_of)

        del rows, cards_t, w
        ck_path = work / f"round_{r + 1:02d}.pt"
        TK.save_v2(ck_path, net, opt, ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "T0-4"],
                   round=r + 1, init=a.init, init_sha256=init_sha, loss=hist)

        # Strict 5-way validation gate: V3B (64) + V3 (96) + V_shoot (64) + V_TL1 (64) + T0-1 reexam (128)
        net.eval()
        v3b_res = E3B.play(v3b_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, v3b_tbl = E3B.read(v3b_specs, v3b_res)
        v3_res = E3.play(v3_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, v3_tbl = E3.read(v3_specs, v3_res)
        vs_res = ES.play(vs_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, vs_tbl = ES.read(vs_specs, vs_res)
        tl_res = EL.play(vtl_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, tl_tbl = EL.read(vtl_specs, tl_res)

        ok_v3b = v3b_passes(v3b_tbl, len(v3b_specs))
        ok_v3 = S3_TR.v3_passes(v3_tbl, len(v3_specs))
        ok_vs = TS_TR.v_passes(vs_tbl)
        ok_tl = S3_TR.tl_passes(tl_tbl)
        ok_t01 = False
        if ok_v3b and ok_v3 and ok_vs and ok_tl:
            rc = subprocess.run(
                [sys.executable, "-m", "net.drill.reexam", "--drills", "T0-1", "--n", "128",
                 "--lord-mode", "group", "--buttons", "off", "--ckpt", str(ck_path),
                 "--device", dev, "--out", str(work / f"reexam_t01_r{r + 1:02d}")],
                check=False,
            ).returncode
            ok_t01 = (rc == 0)

        ok_all = ok_v3b and ok_v3 and ok_vs and ok_tl and ok_t01
        sc = score_5way(v3b_tbl, v3_tbl, vs_tbl)
        log({
            "V_round": r + 1, "passed_all": ok_all, "passed_V3B": ok_v3b, "passed_V3": ok_v3,
            "passed_V_shoot": ok_vs, "passed_TL1": ok_tl, "passed_T01": ok_t01,
            "score": round(sc, 4), "min": round((time.time() - t0) / 60, 1),
            "V3B": v3b_tbl, "V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl,
        })
        if (ok_all and not best_passed) or (ok_all == best_passed and sc > best_sc):
            best_ck, best_round, best_tables, best_passed, best_sc = (
                ck_path, r + 1,
                {"V3B": v3b_tbl, "V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl, "T01_pass": ok_t01},
                ok_all, sc,
            )
        if r + 1 >= 2 and ok_all:
            log({"STOP": "5way_V_passed", "round": r + 1})
            break

    if not best_passed or best_ck is None:
        run_info = {
            "card": "s3b_t04", "passed": False, "final": None, "sha256": None,
            "best_round": best_round, "best_tables": best_tables,
            "thresholds": {"V3B": V3B_THRESHOLDS, "V3": S3_TR.V3_THRESHOLDS, "V_shoot": S3_TR.VS_THRESHOLDS},
            "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
        log({"FAILED_V_GATE": run_info})
        logf.close()
        sys.exit(1)

    final_p = out_w / "final.pt"
    shutil.copyfile(best_ck, final_p)
    fsha = _sha(final_p)
    run_info = {
        "card": "s3b_t04", "passed": True, "final": str(final_p), "sha256": fsha,
        "best_round": best_round, "best_tables": best_tables,
        "thresholds": {"V3B": V3B_THRESHOLDS, "V3": S3_TR.V3_THRESHOLDS, "V_shoot": S3_TR.VS_THRESHOLDS},
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"DONE": run_info})
    logf.close()


if __name__ == "__main__":
    main()
