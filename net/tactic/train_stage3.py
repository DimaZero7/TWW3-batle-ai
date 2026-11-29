"""3-group trainer for Stage 3A (TS-3 Counter-Battery + TS-4 Approaching Fast Threat) on top of ts_1/final.pt.

Preserves ALL prior skills (T0-1 infantry, TL-1 lord, TS-1 focus, TS-2 wavering) while adding TS-3 and TS-4 on the
shared TacticNet2 pointer with explicit 3-group mass (55% shooters / 22.5% lord / 22.5% infantry) and strict dual
V3 + V_shoot gate before publishing final.pt.

    python -m net.tactic.train_stage3 --init weights/tactic/ts_1/final.pt --out weights/tactic/s3a --device cuda
"""
import argparse
import hashlib
import json
import random
import shutil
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
from net.tactic import scenes_shoot as SS
from net.tactic import scenes_stage3 as S3S
from net.tactic import stage3 as S3
from net.tactic import train_shoot as TS_TR

V3_THRESHOLDS = {
    "MAKES_CB_ART": 0.85,
    "MAKES_CB_RNG": 0.85,
    "MAKES_FAST": 0.85,
    "QUIET_TWINS": 0.03,
    "EXECUTES": 0.80,
    "AMMO_CHARGE": 0,
}

VS_THRESHOLDS = {
    "MAKES_FOCUS": 0.85,
    "MAKES_WAVER": 0.85,
    "QUIET_TWINS": 0.03,
    "EXECUTES": 0.80,
    "AMMO_CHARGE": 0,
}


def v3_passes(vtbl, n_v3=96):
    ma, na = vtbl["MAKES_CB_ART"]["share"], vtbl["MAKES_CB_ART"]["n"]
    mr, nr = vtbl["MAKES_CB_RNG"]["share"], vtbl["MAKES_CB_RNG"]["n"]
    mf, nf = vtbl["MAKES_FAST"]["share"], vtbl["MAKES_FAST"]["n"]
    qt, nq = vtbl["QUIET_TWINS"]["share"], vtbl["QUIET_TWINS"]["n"]
    ex, ne = vtbl["EXECUTES"]["share"], vtbl["EXECUTES"]["n"]
    ac = vtbl.get("AMMO_CHARGE", 1)
    min_k = n_v3 // 6
    min_h = n_v3 // 2
    return (
        ma is not None and na >= min_k and ma >= V3_THRESHOLDS["MAKES_CB_ART"]
        and mr is not None and nr >= min_k and mr >= V3_THRESHOLDS["MAKES_CB_RNG"]
        and mf is not None and nf >= min_k and mf >= V3_THRESHOLDS["MAKES_FAST"]
        and qt is not None and nq >= min_h and qt <= V3_THRESHOLDS["QUIET_TWINS"]
        and ex is not None and ne >= min_h and ex >= V3_THRESHOLDS["EXECUTES"]
        and ac == V3_THRESHOLDS["AMMO_CHARGE"]
    )


def tl_passes(tl_tbl):
    m = tl_tbl.get("MAKES", {}).get("share")
    q = tl_tbl.get("QUIET false", {}).get("share")
    return m is not None and m >= 0.85 and q is not None and q <= 0.08


def dual_passes(v3_tbl, vs_tbl):
    return v3_passes(v3_tbl) and TS_TR.v_passes(vs_tbl)


def dual_score(v3_tbl, vs_tbl):
    ma = v3_tbl["MAKES_CB_ART"]["share"] or 0.0
    mr = v3_tbl["MAKES_CB_RNG"]["share"] or 0.0
    mf = v3_tbl["MAKES_FAST"]["share"] or 0.0
    q3 = v3_tbl["QUIET_TWINS"]["share"] if v3_tbl["QUIET_TWINS"]["share"] is not None else 1.0
    s3 = (ma + mr + mf) / 3.0 - q3
    ss = TS_TR.v_score(vs_tbl)
    return 0.60 * s3 + 0.40 * ss


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def collect_round(r, net, P, device, chunk, out_dir, n_s3=384, n_shoot=256, n_lord=128, n_t01=128, log=print):
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_lord as SL
    from net.tactic import tags as TGS

    store = ST.Store(Path(out_dir) / f"collect_r{r + 1:02d}", f"s3a_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=False, check=0)
    rnd = random.Random(300_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    # Stream 1: Stage 3A scenes (SC_ART/SCN_ART + SC_RNG/SCN_RNG + ST/STN), disjoint train range 300M..305M
    s3_seed0 = 300_000_000 + 100_000 * r
    S3S.assert_seed_range("train", s3_seed0, n_s3)
    s3_specs = S3S.set_specs(n_s3, s3_seed0) if n_s3 > 0 else []

    # Stream 2: Stage Shooters retention (SF/SFN + SW/SWN), labelled by SR3 (0% conflict with SR)
    shoot_seed0 = 200_000_000 + 100_000 * r
    SS.assert_seed_range("train", shoot_seed0, n_shoot)
    shoot_specs = SS.set_specs(n_shoot, shoot_seed0) if n_shoot > 0 else []

    # Stream 3: TL-1 lord retention (2-group mode)
    lord_specs = SL.set_specs(n_lord, 100_000_000 + 100_000 * r) if n_lord > 0 else []

    # Stream 4: T0-1 infantry retention (2-group mode)
    t01_specs = []
    if n_t01 > 0:
        with SL.ctx(None):
            t01_all, _ = LN.round_specs(r, 0.25, 0.0, seeds=IM.L()["seeds"])
        t01_specs = t01_all[:n_t01]

    def run_stream(kind, sp, is_shoot, seed_off):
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
            seeds = LN._seeds(302_000 + 200 * r + seed_off + (50 if who == "N" else 0), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(spx=spx, who=who, chunks=chunks, state=state, gp=gp, is_shoot=is_shoot):
                state[0] += 1
                if who == "T":
                    inf = EP.build_under("TEACH")
                    ld = LG.LT()
                    sh = S3.SR3()
                else:
                    inf = PN.NetPlayer(net, greedy=True)
                    ld = PN.NetPlayer(net, greedy=True)
                    sh = PN.NetPlayer(net, greedy=True)
                main = TC.Seen(inf)
                buf.seen = main
                rec_inf = TGS.Record(main, EP.build_under("TEACH"), hook=buf.hook(who == "N"))
                rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                if is_shoot:
                    rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                    gp[0] = (rec_ld, rec_sh)
                else:
                    gp[0] = rec_ld
                return rec_inf

            def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, is_shoot=is_shoot, **kw):
                ii = chunks[min(state[0], len(chunks)) - 1]
                kw.pop("ii", None)
                if not is_shoot:
                    from net.stage0 import watch as W
                    return W.PinWatch(P_, gcfg, chain=chain, **kw)
                so_map = {}
                for j, i in enumerate(ii):
                    so = (spx[i].get("shoot") or {}).get("seed_order")
                    if so is not None:
                        so_map[j] = (int(so[0]), int(so[1]))
                return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders=so_map, **kw)

            t0 = time.time()
            buf.part = f"{kind}_{who}"
            ctx_mgr = S3S.ctx() if is_shoot else SL.ctx(None)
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

    run_stream("stage3_scene", s3_specs, True, 0)
    run_stream("shoot_scene", shoot_specs, True, 20)
    run_stream("lord_scene", lord_specs, False, 40)
    run_stream("t01_scene", t01_specs, False, 60)
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/ts_1/final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="tmp/neon_fast/train_s3a")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-s3", type=int, default=384)
    ap.add_argument("--n-shoot", type=int, default=256)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-att-mul", type=float, default=1.25)
    ap.add_argument("--cal-lr", type=float, default=5e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from sim.params import load
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD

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
    torch.manual_seed(4343)
    init_sha = _sha(a.init)
    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(4343)
    log({"start": time.strftime("%H:%M"), "init": a.init, "init_sha": init_sha[:16], "rounds": a.rounds,
         "start_round": a.start_round, "passes": a.passes, "n_s3": a.n_s3, "n_shoot": a.n_shoot,
         "n_lord": a.n_lord, "n_t01": a.n_t01, "lr": a.lr})

    v3_specs, _ = E3.specs_of("V3", 96)
    vs_specs, _ = ES.specs_of("V", 64)
    best_ck = None
    best_round = None
    best_tables = None
    best_passed = False
    best_sc = -1e9
    stores = []
    for pr in range(a.start_round):
        pdir = work / f"collect_r{pr + 1:02d}"
        if (pdir / "manifest.json").is_file():
            stores.append(ST.Store(pdir, f"s3a_r{pr + 1}", pr + 1))
    if stores:
        log({"loaded_prior_stores": len(stores), "start_round": a.start_round})

    for r in range(a.start_round, a.start_round + a.rounds):
        t0 = time.time()
        store = collect_round(r, net, P, dev, a.chunk, work, a.n_s3, a.n_shoot, a.n_lord, a.n_t01, log=log)
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        n_sh_tot = a.n_s3 + a.n_shoot
        req_g = tuple(
            g for g, n in ((0, a.n_t01 + n_sh_tot + a.n_lord), (1, a.n_lord + n_sh_tot), (2, n_sh_tot)) if n > 0
        )
        w, winfo = TS_TR.weights_3group(rows, meta, mass_shoot=0.55, mass_lord=0.225, mass_inf=0.225, req_groups=req_g)
        log({"round": r + 1, "rows_total": int(rows["b"].shape[0]), "weights": winfo})
        hist, _ = FT.passes(LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 1024, 1.0,
                            pre_pass=False, batch_of=LT.batch_of)
        if a.cal_passes > 0 and r + 1 >= 2:
            # Bayes-calibration passes removing the ~7.7x ATTACK/KEEP class-weight logit shift on shooters
            grp = rows["grp"].long()
            m0, m1, m2 = grp == 0, grp == 1, grp == 2
            b2 = TS.batch_of(TS_TR._sub(rows, m2))
            mk2 = MK.of("tactic_pointer", b2)
            lab2 = b2.teacher.long() - 1
            el2 = mk2.eligible & (b2.status == 1)
            w2c = torch.where(el2 & (lab2 >= 0), torch.full(el2.shape, float(a.cal_att_mul)),
                              torch.where(el2 & (lab2 < 0), torch.ones(el2.shape), torch.zeros(el2.shape)))
            wc = w.clone()
            s2 = float(w2c.sum())
            if s2 > 0:
                w0, _ = TS.weights(TS_TR._sub(rows, m0), meta)
                w1, _ = TS_TR._balanced_group_weights(rows, m1)
                wc.zero_()
                for mask, wi, target in ((m0, w0, 0.225), (m1, w1, 0.225), (m2, w2c, 0.55)):
                    si = float(wi.sum())
                    if si > 0:
                        wc[mask] = wi * target / si
                nz = float((wc > 0).sum())
                wc = wc * (nz / max(float(wc.sum()), 1e-12))
                opt_cal = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.cal_lr)
                log({"cal_passes": a.cal_passes, "cal_att_mul": a.cal_att_mul, "cal_lr": a.cal_lr})
                hist, _ = FT.passes(LT, net, opt_cal, rows, cards_t, wc, dev, log, gen, a.cal_passes, 1024, 1.0,
                                    pre_pass=False, batch_of=LT.batch_of)
        del rows, cards_t, w
        ck_path = work / f"round_{r + 1:02d}.pt"
        TK.save_v2(ck_path, net, opt, ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4"],
                   round=r + 1, init=a.init, init_sha256=init_sha, loss=hist)

        # Quad validation: V3 (96 Stage 3A) + V_shoot (64 TS-1/2) + V_TL1 (64 TL-1) + T0-1 reexam gate
        net.eval()
        v3_res = E3.play(v3_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, v3_tbl = E3.read(v3_specs, v3_res)
        vs_res = ES.play(vs_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, vs_tbl = ES.read(vs_specs, vs_res)
        from net.tactic import exam_lordgrp as EL
        from net.tactic import scenes_lord as SL
        vtl_specs = SL.set_specs(64, 105_000_000)
        tl_res = EL.play(vtl_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, tl_tbl = EL.read(vtl_specs, tl_res)
        ok_v3 = v3_passes(v3_tbl, len(v3_specs))
        ok_vs = TS_TR.v_passes(vs_tbl)
        ok_tl = tl_passes(tl_tbl)
        ok_t01 = False
        if ok_v3 and ok_vs and ok_tl:
            import subprocess
            rc = subprocess.run(
                [sys.executable, "-m", "net.drill.reexam", "--drills", "T0-1", "--n", "128",
                 "--lord-mode", "group", "--buttons", "off", "--ckpt", str(ck_path),
                 "--device", dev, "--out", str(work / f"reexam_t01_r{r + 1:02d}")],
                check=False,
            ).returncode
            ok_t01 = (rc == 0)
        ok_both = ok_v3 and ok_vs and ok_tl and ok_t01
        sc = dual_score(v3_tbl, vs_tbl)
        log({"V_round": r + 1, "passed_all": ok_both, "passed_V3": ok_v3, "passed_V_shoot": ok_vs,
             "passed_TL1": ok_tl, "passed_T01": ok_t01,
             "score": round(sc, 4), "min": round((time.time() - t0) / 60, 1),
             "V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl})
        if (ok_both and not best_passed) or (ok_both == best_passed and sc > best_sc):
            best_ck, best_round, best_tables, best_passed, best_sc = (
                ck_path, r + 1, {"V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl, "T01_pass": ok_t01}, ok_both, sc
            )
        if r + 1 >= 2 and ok_both:
            log({"STOP": "quad_V_passed", "round": r + 1})
            break

    if not best_passed or best_ck is None:
        run_info = {
            "card": "s3a_ts3_ts4", "passed": False, "final": None, "sha256": None,
            "best_round": best_round, "best_tables": best_tables,
            "thresholds": {"V3": V3_THRESHOLDS, "V_shoot": VS_THRESHOLDS},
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
        "card": "s3a_ts3_ts4", "passed": True, "final": str(final_p), "sha256": fsha,
        "best_round": best_round, "best_tables": best_tables,
        "thresholds": {"V3": V3_THRESHOLDS, "V_shoot": VS_THRESHOLDS},
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"DONE": run_info})
    logf.close()


if __name__ == "__main__":
    main()
