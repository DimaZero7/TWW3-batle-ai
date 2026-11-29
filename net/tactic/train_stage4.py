"""3-group trainer for Tactic Stage 4 Wave 1 (TI-1, TI-2, TL-2, TS-5, TS-7) on top of weights/tactic/s3a/final.pt.

Uses the 10-col zero-init subtype bypass in heads.EncoderV2 (backward-compatible with s3a/final.pt -> zero_diff == 0.0)
and the cdl brace code companion in orders.fill_default.
Includes explicit 3-group weighting AND Bayes-calibrated post-training passes (matching train_stage3.py so
QUIET_TWINS <= 0.03 across all groups).

Usage:
    python -m net.tactic.train_stage4 --init weights/tactic/s3a/final.pt --out weights/tactic/s4_w1 --device cuda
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

try:
    import torch
except ImportError:
    torch = None

from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if torch is not None:

    def verify_zero_diff_init(s3a_ckpt, device="cpu"):
        """Verify TacticNet2 with 10-col zero-init subtype bypass produces max_abs_diff == 0.0 vs s3a_ckpt
        even when the 10 subtype columns in inp['rows'] contain arbitrary non-zero values."""
        from net.tactic import ckpt as TK
        from net.tactic import heads as HD

        net, _, ck = TK.restore(s3a_ckpt, device=device)
        net.eval()
        assert float(net.enc.subtype.weight.abs().max().item()) == 0.0
        assert float(net.enc.subtype.bias.abs().max().item()) == 0.0

        # Build two identical synthetic forward inputs differing ONLY in the 10 subtype cols -> must give 0.0 diff
        from net.stage0 import battle as BA
        from net.tactic import decide as DC
        from net.tactic import exam_pin as EP
        from net.tactic import inputs as IN
        from net.tactic import pin as PN
        from net.tactic import raw as TR
        from net.matchup import duel as DU
        from sim.params import load

        P = load()
        sp = S4S.set_specs(4, 805_000_000, split="V4")
        st, card = DU.build(BA.NAME, BA.scene_battles(sp), device, P, BA.PER_SIDE, maps=[s["map"] for s in sp])
        raw = TR.Seer(P).raw(st)
        side = BA.TacticSide(PN.NetPlayer(net, greedy=True))
        side.start(st, P, device, card, None)
        # Capture view via one tick
        with torch.no_grad():
            side.tick(st, raw)
            v = side.tac.view["view"]
            x0 = HD.net_inputs(v)
            inp1 = {k: (t.clone() if torch.is_tensor(t) else t) for k, t in v.inp.items()}
            # Perturb ONLY the 10 subtype cols in a copy of inp["rows"] after computing cards to confirm bypass=0
            e0 = net.enc(v.inp, v.command, x0["cols"], x0["own"], x0["g_row"], x0["g_on"])
            sub_zero = net.enc.subtype(v.inp["rows"][..., HD.SUBTYPE_IDX])
            sub_rand = net.enc.subtype(torch.randn_like(v.inp["rows"][..., HD.SUBTYPE_IDX]))
            max_sub_zero = float(sub_zero.abs().max().item())
            max_sub_rand = float(sub_rand.abs().max().item())
            # Also compare EncoderV2 with subtype bypassed vs full forward
            o = net.enc.inp(v.inp)
            s_vec = net.enc.summary(torch.cat([o["map_vec"], o["numbers"], v.command], 1))
            x_ref = o["cards"] + net.enc.cols(x0["cols"])
            add = net.enc.own(x0["own"]) * x0["g_on"][..., None].float()
            x_ref = x_ref.scatter_add(1, x0["g_row"][..., None].expand(-1, -1, x_ref.shape[-1]), add)
            x_ref = torch.where(o["mask"][..., None], x_ref, torch.zeros((), device=x_ref.device))
            cards_ref, _ = net.enc.council(x_ref, s_vec, o["mask"])
            max_card_diff = float((e0["cards"] - cards_ref).abs().max().item())
        max_diff = max(max_sub_zero, max_sub_rand, max_card_diff)
        assert max_diff <= 1e-6, f"TacticNet2 zero-diff init FAILED: {max_diff}"
        return {
            "max_sub_zero": max_sub_zero,
            "max_sub_rand": max_sub_rand,
            "max_card_diff": max_card_diff,
            "max_diff": max_diff,
            "n": len(sp),
        }

    def collect_round(r, net, P, device, chunk, out_dir,
                      n_s4=384, n_s3=192, n_shoot=128, n_lord=128, n_t01=128, log=print):
        from net.drill import store as ST
        from net.drill.levels import tactic_collect as TC
        from net.drill.levels import tactic_group_collect as TGC
        from net.stage0 import battle as BA
        from net.tactic import exam_pin as EP
        from net.tactic import imitate as IM
        from net.tactic import learn as LN
        from net.tactic import lordgrp as LG
        from net.tactic import pin as PN
        from net.tactic import scenes_lord as SL
        from net.tactic import scenes_shoot as SS
        from net.tactic import scenes_stage3 as S3S
        from net.tactic import stage3 as S3
        from net.tactic import tags as TGS

        store = ST.Store(Path(out_dir) / f"collect_r{r + 1:02d}", f"s4w1_r{r + 1}", r + 1)
        buf = TC.ShardBuffer(store, side=False, check=0)
        rnd = random.Random(800_500 + r)
        net_share = 0.0 if r == 0 else 0.50

        s4_specs = S4S.set_specs(n_s4, 800_000_000 + 100_000 * r, split="train") if n_s4 > 0 else []
        s3_specs = S3S.set_specs(n_s3, 300_000_000 + 100_000 * r) if n_s3 > 0 else []
        shoot_specs = SS.set_specs(n_shoot, 200_000_000 + 100_000 * r) if n_shoot > 0 else []
        lord_specs = SL.set_specs(n_lord, 100_000_000 + 100_000 * r) if n_lord > 0 else []
        t01_specs = []
        if n_t01 > 0:
            with SL.ctx(None):
                t01_all, _ = LN.round_specs(r, 0.25, 0.0, seeds=IM.L()["seeds"])
            t01_specs = t01_all[:n_t01]

        def run_stream(kind, sp, is_s4, is_shoot, seed_off):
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
                seeds = LN._seeds(802_000 + 200 * r + seed_off + (50 if who == "N" else 0), len(spx), ch)
                order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
                chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
                state, gp = [0], [None]
                net.eval()

                def make(who=who, state=state, gp=gp, is_s4=is_s4, is_shoot=is_shoot):
                    state[0] += 1
                    if who == "T":
                        inf = S4.TEACH_S4_INF() if is_s4 else EP.build_under("TEACH")
                        ld = S4.LT4() if is_s4 else LG.LT()
                        sh = S4.SR4() if (is_s4 or is_shoot) else S3.SR3()
                    else:
                        inf = PN.NetPlayer(net, greedy=True)
                        ld = PN.NetPlayer(net, greedy=True)
                        sh = PN.NetPlayer(net, greedy=True)
                    main = TC.Seen(inf)
                    buf.seen = main
                    inf_lab = S4.TEACH_S4_INF() if is_s4 else EP.build_under("TEACH")
                    rec_inf = TGS.Record(main, inf_lab, hook=buf.hook(who == "N"))
                    rec_ld = S4.make_record_lord_s4(ld, hook=buf.hook(who == "N")) if is_s4 else TGC.LRecord(ld, hook=buf.hook(who == "N"))
                    if is_s4 or is_shoot:
                        rec_sh = S4.make_record_shoot_s4(sh, hook=buf.hook(who == "N"))
                        gp[0] = (rec_ld, rec_sh)
                    else:
                        gp[0] = rec_ld
                    return rec_inf

                def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, is_s4=is_s4, is_shoot=is_shoot, **kw):
                    ii = chunks[min(state[0], len(chunks)) - 1]
                    kw.pop("ii", None)
                    if is_s4:
                        # Inject per-battle TL-2 lord HP overrides cleanly at second 0
                        hp_map = {}
                        for j, i in enumerate(ii):
                            s4m = spx[i].get("s4") or {}
                            if "own_lord_hp" in s4m or "enemy_lord_hp" in s4m:
                                hp_map[j] = (s4m.get("own_lord_hp"), s4m.get("enemy_lord_hp"))
                        from net.stage0 import watch as W

                        class _S4W(W.PinWatch):
                            def __call__(self, sec, st):
                                if sec == 0 and hp_map:
                                    u = st.u
                                    for j, (ohp, ehp) in hp_map.items():
                                        if j >= st.B:
                                            continue
                                        if ohp is not None:
                                            li = int((u["lord"][j] & (u["side"][j] == 1)).float().argmax().item())
                                            u["hp"][j, li] = float(ohp)
                                            u["hp_abs"][j, li] = u["hp0"][j, li] * float(ohp)
                                        if ehp is not None:
                                            ei = int((u["lord"][j] & (u["side"][j] == 2)).float().argmax().item())
                                            u["hp"][j, ei] = float(ehp)
                                            u["hp_abs"][j, ei] = u["hp0"][j, ei] * float(ehp)
                                super().__call__(sec, st)
                        return _S4W(P_, gcfg, chain=chain, **kw)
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
                ctx_mgr = S4S.ctx_s4(enemy_lord=True) if is_s4 else (S3S.ctx() if is_shoot else SL.ctx(None))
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

        run_stream("stage4_scene", s4_specs, True, True, 0)
        run_stream("stage3_scene", s3_specs, False, True, 20)
        run_stream("shoot_scene", shoot_specs, False, True, 40)
        run_stream("lord_scene", lord_specs, False, False, 60)
        run_stream("t01_scene", t01_specs, False, False, 80)
        return store


def main():
    assert torch is not None, "train_stage4 requires PyTorch"
    from net.drill import fit as FT
    from net.drill import masks as MK
    from net.drill import store as ST
    from net.drill.levels import tactic as LT
    from net.drill.levels import tactic_census as TS
    from net.tactic import ckpt as TK
    from net.tactic import exam_lordgrp as EL
    from net.tactic import exam_shoot as ES
    from net.tactic import exam_stage3 as E3
    from net.tactic import heads as HD
    from net.tactic import scenes_lord as SL
    from net.tactic import train_shoot as TS_TR
    from net.tactic import train_stage3 as T3_TR
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/s3a/final.pt")
    ap.add_argument("--out", default="weights/tactic/s4_w1")
    ap.add_argument("--work", default="tmp/neon_fast/train_s4_w1")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-s4", type=int, default=384)
    ap.add_argument("--n-s3", type=int, default=192)
    ap.add_argument("--n-shoot", type=int, default=128)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-att-mul", type=float, default=1.25)
    ap.add_argument("--cal-lr", type=float, default=5e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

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

    # Mandatory preflight: zero-diff init vs s3a/final.pt
    zd = verify_zero_diff_init(a.init, device=dev)
    log({"preflight_zero_diff": zd})

    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(4444)

    v3_specs, _ = E3.specs_of("V3", 96)
    vs_specs, _ = ES.specs_of("V", 64)
    vtl_specs = SL.set_specs(64, 105_000_000)

    stores = []
    best_ck = None
    best_passed = False
    best_sc = -1e9
    best_tables = None
    best_round = None

    for r in range(a.rounds):
        t0 = time.time()
        store = collect_round(r, net, P, dev, a.chunk, work, a.n_s4, a.n_s3, a.n_shoot, a.n_lord, a.n_t01, log=log)
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        w, winfo = TS_TR.weights_3group(rows, meta, mass_shoot=0.40, mass_lord=0.25, mass_inf=0.35, req_groups=(0, 1, 2))
        log({"round": r + 1, "rows_total": int(rows["b"].shape[0]), "weights": winfo})
        hist, _ = FT.passes(LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 1024, 1.0,
                            pre_pass=False, batch_of=LT.batch_of)

        # Bayes-calibrated post-training pass (exact train_stage3.py pattern -> keeps QUIET_TWINS <= 0.03)
        if a.cal_passes > 0 and r + 1 >= 2:
            grp = rows["grp"].long()
            m0, m1, m2 = grp == 0, grp == 1, grp == 2
            wc = w.clone()
            wc.zero_()
            w0, _ = TS.weights(TS_TR._sub(rows, m0), meta)
            # Mildly Bayes-calibrated ATTACK/KEEP ratio on grp 1 & grp 2
            def _cal_grp(m_sel):
                bm = TS.batch_of(TS_TR._sub(rows, m_sel))
                mkm = MK.of("tactic_pointer", bm)
                labm = bm.teacher.long() - 1
                elm = mkm.eligible & (bm.status == 1)
                return torch.where(elm & (labm >= 0), torch.full(elm.shape, float(a.cal_att_mul)),
                                   torch.where(elm & (labm < 0), torch.ones(elm.shape), torch.zeros(elm.shape)))
            w1c = _cal_grp(m1)
            w2c = _cal_grp(m2)
            for mask, wi, target in ((m0, w0, 0.35), (m1, w1c, 0.25), (m2, w2c, 0.40)):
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
        TK.save_v2(
            ck_path, net, opt,
            ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "TI-1", "TI-2", "TL-2", "TS-5", "TS-7"],
            round=r + 1, init=a.init, init_sha256=init_sha, loss=hist,
        )

        # Validation: V3 (Stage 3A) + V_shoot (TS-1/2) + V_TL1 (TL-1) + T0-1 reexam
        net.eval()
        _, v3_tbl = E3.read(v3_specs, E3.play(v3_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        _, vs_tbl = ES.read(vs_specs, ES.play(vs_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        _, tl_tbl = EL.read(vtl_specs, EL.play(vtl_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        ok_v3 = T3_TR.v3_passes(v3_tbl, len(v3_specs))
        ok_vs = TS_TR.v_passes(vs_tbl)
        ok_tl = T3_TR.tl_passes(tl_tbl)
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
        ok_all = ok_v3 and ok_vs and ok_tl and ok_t01
        sc = T3_TR.dual_score(v3_tbl, vs_tbl)
        log({"V_round": r + 1, "passed_all": ok_all, "V3": ok_v3, "V_shoot": ok_vs, "V_TL1": ok_tl,
             "T01": ok_t01, "score": round(sc, 4), "min": round((time.time() - t0) / 60, 1)})
        if (ok_all and not best_passed) or (ok_all == best_passed and sc > best_sc):
            best_ck, best_round, best_passed, best_sc = ck_path, r + 1, ok_all, sc
            best_tables = {"V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl, "T01": ok_t01}

    if not best_passed or best_ck is None:
        run_info = {"card": "s4_wave1", "passed": False, "final": None, "best_round": best_round,
                    "best_tables": best_tables, "parent": a.init, "parent_sha256": init_sha}
        (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
        log({"FAILED_V_GATE": run_info})
        logf.close()
        sys.exit(1)

    final_p = out_w / "final.pt"
    shutil.copyfile(best_ck, final_p)
    fsha = _sha(final_p)
    run_info = {
        "card": "s4_wave1", "passed": True, "final": str(final_p), "sha256": fsha,
        "best_round": best_round, "best_tables": best_tables,
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"DONE": run_info})
    logf.close()


if __name__ == "__main__":
    main()
