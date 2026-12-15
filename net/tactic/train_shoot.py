"""Fast 3-group trainer for Stage 'Shooters' (TS-1 Focus + TS-2 Wavering) on top of accepted TL-1 weights.
Reuses TacticNet2, ShardBuffer, levels/tactic (rebuild/logits/losses), fit.passes, and exam_shoot without bloating
registry.json or breaking T0-1 / TL-1.

    python -m net.tactic.train_shoot --init weights/tactic/tl_1/final.pt --out weights/tactic/ts_1 --device cuda
"""
import argparse
import copy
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
from net.tactic import scenes_shoot as SS
from net.tactic import shootgrp as SG

V_THRESHOLDS = {
    "MAKES_FOCUS": 0.85,
    "MAKES_WAVER": 0.85,
    "QUIET_TWINS": 0.03,
    "EXECUTES": 0.80,
    "AMMO_CHARGE": 0,
}


def v_passes(vtbl):
    """Strict V gate: ALL thresholds must pass before publishing final.pt."""
    mf = vtbl["MAKES_FOCUS"]["share"]
    mw = vtbl["MAKES_WAVER"]["share"]
    qt = vtbl["QUIET_TWINS"]["share"]
    ex = vtbl["EXECUTES"]["share"]
    ac = vtbl.get("AMMO_CHARGE", 1)
    return (
        mf is not None and mf >= V_THRESHOLDS["MAKES_FOCUS"]
        and mw is not None and mw >= V_THRESHOLDS["MAKES_WAVER"]
        and qt is not None and qt <= V_THRESHOLDS["QUIET_TWINS"]
        and ex is not None and ex >= V_THRESHOLDS["EXECUTES"]
        and ac == V_THRESHOLDS["AMMO_CHARGE"]
    )


def v_score(vtbl):
    mf = vtbl["MAKES_FOCUS"]["share"] or 0.0
    mw = vtbl["MAKES_WAVER"]["share"] or 0.0
    qt = vtbl["QUIET_TWINS"]["share"] if vtbl["QUIET_TWINS"]["share"] is not None else 1.0
    return 0.5 * (mf + mw) - qt


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sub(rows, sel):
    return {k: (v[sel] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == sel.shape[0] else v)
            for k, v in rows.items()}


def _balanced_group_weights(rows, sel, cap=8.0):
    """50/50 ATTACK / KEEP balanced weights on rows[sel], capped at `cap`."""
    b = TS.batch_of(_sub(rows, sel))
    m = MK.of("tactic_pointer", b)
    lab = b.teacher.long() - 1
    el = m.eligible & (b.status == 1)
    att, keep = el & (lab >= 0), el & (lab < 0)
    na, nk = int(att.sum()), int(keep.sum())
    n = na + nk
    fa = min(0.5 * n / max(na, 1), cap) if na else 0.0
    fk = min(0.5 * n / max(nk, 1), cap) if nk else 0.0
    w = torch.where(att, torch.full(att.shape, fa), torch.where(keep, torch.full(att.shape, fk), torch.zeros(att.shape)))
    return w, {"rows": int(sel.sum()), "attack": na, "keep": nk, "fa": round(fa, 3), "fk": round(fk, 3)}


def weights_3group(rows, meta, mass_shoot=0.50, mass_lord=0.25, mass_inf=0.25, req_groups=(0, 1, 2)):
    """Explicit 3-group weighting (Astra finding 7 + audit fix 5): grp 2 shooters, grp 1 lord, grp 0 infantry.
    Requires explicit 'grp' key and strictly positive weight on every group in req_groups."""
    if "grp" not in rows:
        raise ValueError("weights_3group: missing required 'grp' key in rows")
    grp = rows["grp"].long()
    for g_id in req_groups:
        if not bool((grp == g_id).any()):
            raise ValueError(f"weights_3group: required group {g_id} missing from rows (present={sorted(set(grp.tolist()))})")
    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G))
    info = {}
    m0, m1, m2 = grp == 0, grp == 1, grp == 2
    parts = {}
    if bool(m0.any()):
        w0, i0 = TS.weights(_sub(rows, m0), meta)
        parts[0] = (m0, w0, mass_inf)
        info["infantry"] = {"rows": int(m0.sum()), "wsum": round(float(w0.sum()), 1)}
    if bool(m1.any()):
        w1, i1 = _balanced_group_weights(rows, m1)
        parts[1] = (m1, w1, mass_lord)
        info["lord"] = i1
    if bool(m2.any()):
        w2, i2 = _balanced_group_weights(rows, m2)
        parts[2] = (m2, w2, mass_shoot)
        info["shooters"] = i2
    for g_id in req_groups:
        if g_id not in parts or float(parts[g_id][1].sum()) <= 0.0:
            raise ValueError(f"weights_3group: required group {g_id} has zero weight (present={list(parts.keys())})")
    tot_target = sum(t for (_, wi, t) in parts.values() if float(wi.sum()) > 0)
    for g_id, (mask, wi, target) in parts.items():
        s = float(wi.sum())
        if s > 0 and tot_target > 0:
            w[mask] = wi * (target / tot_target) / s
    nz = float((w > 0).sum())
    if nz > 0:
        w = w * (nz / max(float(w.sum()), 1e-12))
    return w, info


def collect_round(r, net, P, device, chunk, out_dir, n_shoot=256, n_lord=128, n_t01=128, log=print):
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_lord as SL
    from net.tactic import tags as TGS

    store = ST.Store(Path(out_dir) / f"collect_r{r + 1:02d}", f"ts1_r{r + 1}", r + 1)
    buf = TC.ShardBuffer(store, side=False, check=0)
    rnd = random.Random(200_500 + r)
    net_share = 0.0 if r == 0 else 0.50

    # 1. Shooter scenes (SF/SFN + SW/SWN, 3-group mode) — assert disjoint from V/S/H/G
    shoot_seed0 = 200_000_000 + 100_000 * r
    SS.assert_seed_range("train", shoot_seed0, n_shoot)
    shoot_specs = SS.set_specs(n_shoot, shoot_seed0)
    # 2. Retention: TL-1 lord scenes (2-group mode, exact TL-1 train range)
    lord_specs = SL.set_specs(n_lord, 100_000_000 + 100_000 * r) if n_lord > 0 else []
    # 3. Retention: T0-1 infantry scenes (2-group mode)
    t01_specs = []
    if n_t01 > 0:
        with SL.ctx(None):
            t01_all, _ = LN.round_specs(r, 0.25, 0.0, seeds=IM.L()["seeds"])
        t01_specs = t01_all[:n_t01]

    def run_stream(kind, sp, is_shoot):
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
            seeds = LN._seeds(202_000 + 100 * r + (50 if who == "N" else 0) + (0 if is_shoot else 20), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(spx=spx, who=who, chunks=chunks, state=state, gp=gp, is_shoot=is_shoot):
                state[0] += 1
                if who == "T":
                    inf = EP.build_under("TEACH")
                    ld = LG.LT()
                    sh = SG.SR()
                else:
                    inf = PN.NetPlayer(net, greedy=True)
                    ld = PN.NetPlayer(net, greedy=True)
                    sh = PN.NetPlayer(net, greedy=True)
                main = TC.Seen(inf)
                buf.seen = main
                rec_inf = TGS.Record(main, EP.build_under("TEACH"), hook=buf.hook(who == "N"))
                rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                if is_shoot:
                    rec_sh = SG.make_record(sh, hook=buf.hook(who == "N"))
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
                return SG.ShootWatch(P_, gcfg, chain=chain, seed_orders=so_map, **kw)

            t0 = time.time()
            buf.part = f"{kind}_{who}"
            ctx_mgr = SS.ctx() if is_shoot else SL.ctx(None)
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

    run_stream("shoot_scene", shoot_specs, True)
    run_stream("lord_scene", lord_specs, False)
    run_stream("t01_scene", t01_specs, False)
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/tactic/tl_1/final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="tmp/neon_fast/train_ts1")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-shoot", type=int, default=256)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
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
    torch.manual_seed(4242)
    init_sha = _sha(a.init)
    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(4242)
    log({"start": time.strftime("%H:%M"), "init": a.init, "init_sha": init_sha[:16], "rounds": a.rounds,
         "passes": a.passes, "n_shoot": a.n_shoot, "n_lord": a.n_lord, "n_t01": a.n_t01, "lr": a.lr})

    v_specs, _ = ES.specs_of("V", 64)
    best_ck = None
    best_round = None
    best_table = None
    best_passed = False
    best_sc = -1e9
    stores = []
    for pr in range(a.start_round):
        pdir = work / f"collect_r{pr + 1:02d}"
        if (pdir / "manifest.json").is_file():
            stores.append(ST.Store(pdir, f"ts1_r{pr + 1}", pr + 1))
    if stores:
        log({"loaded_prior_stores": len(stores), "start_round": a.start_round})
    for r in range(a.start_round, a.start_round + a.rounds):
        t0 = time.time()
        store = collect_round(r, net, P, dev, a.chunk, work, a.n_shoot, a.n_lord, a.n_t01, log=log)
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        req_g = tuple(g for g, n in ((0, a.n_t01 + a.n_shoot + a.n_lord), (1, a.n_lord + a.n_shoot), (2, a.n_shoot)) if n > 0)
        w, winfo = weights_3group(rows, meta, req_groups=req_g)
        log({"round": r + 1, "rows_total": int(rows["b"].shape[0]), "weights": winfo})
        hist, terms = FT.passes(LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 1024, 1.0,
                                pre_pass=False, batch_of=LT.batch_of)
        del rows, cards_t, w
        ck_path = work / f"round_{r + 1:02d}.pt"
        TK.save_v2(ck_path, net, opt, ["T0-1", "TL-1", "TS-1", "TS-2"],
                   round=r + 1, init=a.init, init_sha256=init_sha, loss=hist)
        # Validate on V (64 shooter scenes)
        net.eval()
        vres = ES.play(v_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True)
        _, vtbl = ES.read(v_specs, vres)
        ok_v = v_passes(vtbl)
        sc_v = v_score(vtbl)
        log({"V_round": r + 1, "passed": ok_v, "score": round(sc_v, 4),
             "min": round((time.time() - t0) / 60, 1), "table": vtbl})
        if (ok_v and not best_passed) or (ok_v == best_passed and sc_v > best_sc):
            best_ck, best_round, best_table, best_passed, best_sc = ck_path, r + 1, vtbl, ok_v, sc_v
        if r + 1 >= 2 and ok_v:
            log({"STOP": "V_passed", "round": r + 1})
            break

    if not best_passed or best_ck is None:
        run_info = {
            "card": "ts_1_2", "passed": False, "final": None, "sha256": None,
            "best_round": best_round, "best_table": best_table, "thresholds": V_THRESHOLDS,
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
        "card": "ts_1_2", "passed": True, "final": str(final_p), "sha256": fsha,
        "best_round": best_round, "best_table": best_table, "thresholds": V_THRESHOLDS,
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"DONE": run_info})
    logf.close()


if __name__ == "__main__":
    main()
