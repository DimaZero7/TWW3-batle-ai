"""3-group trainer for Tactic Stage 4 Complete (Packs 1-4) on top of weights/tactic/s3a/final.pt (or prior pack).

Supports `--pack 1|2|3|4`:
  - Pack 1: TI-1 (Anti-Large) + TI-2 (AP-to-Armor, incl. Greatswords bvl==0 hi-AP priority) -> default n_s4=640 (>=1000 slots/drill!)
  - Pack 2: TL-2 (Vulnerable Enemy Lord + Non-Expendable Wavering) + TL-3 (Lord Crisis Anchor)
  - Pack 3: TS-5 (Shooter AP + Huntsmen m_bvl Anti-Large) + TS-7 (Sniper Lord-Hunt Out-of-Melee & <= 235m)
  - Pack 4: TS-6 (Avoid Frontal Shields) + TS-8 (Ignore Expendable Chaff)

Uses:
  - 12-col zero-init subtype bypass in heads.EncoderV2 + zero-init pairwise cos_front_pair in OrderPointer
  - Shared spec['lord_hp'] in TacticSide.start (identical in train & exam!)
  - Full replay of earlier Stage 4 packs + Stage 3A + TS-1/2 + TL-1 + T0-1
  - Checkpoint selection gated on BOTH old retention (V3 + V_shoot + V_TL1 + T0-1) AND new pack
    validation (MAKES_cause, QUIET_twin, EXECUTES)!

Usage:
    python -m net.tactic.train_stage4 --pack 1 --init weights/tactic/s3a/final.pt --out weights/tactic/s4_p1 --device cuda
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

try:
    import torch
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except ImportError:
    torch = None

from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4

PACK_DRILL_NAMES = {
    1: ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "TI-1", "TI-2"],
    2: ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "TI-1", "TI-2", "TL-2", "TL-3"],
    3: ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "TI-1", "TI-2", "TL-2", "TL-3", "TS-5", "TS-7"],
    4: ["T0-1", "TL-1", "TS-1", "TS-2", "TS-3", "TS-4", "TI-1", "TI-2", "TL-2", "TL-3", "TS-5", "TS-7", "TS-6", "TS-8"],
}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if torch is not None:

    def verify_zero_diff_init(parent_ckpt, device="cpu"):
        """Verify TacticNet2 initialized from parent_ckpt (0-col s3a, 10-col, or 12-col) produces
        max_abs_diff == 0.0 on EncoderV2 cards AND OrderPointer logits vs exact bypassed parent."""
        from net.matchup import duel as DU
        from net.stage0 import battle as BA
        from net.tactic import ckpt as TK
        from net.tactic import heads as HD
        from net.tactic import pin as PN
        from net.tactic import raw as TR
        from sim.params import load

        ck_raw = torch.load(parent_ckpt, map_location="cpu", weights_only=False)
        sd_raw = ck_raw.get("net") or ck_raw
        parent_sub_cols = int(sd_raw["enc.subtype.weight"].shape[1]) if "enc.subtype.weight" in sd_raw else 0
        has_front = "ptr.l1_front.weight" in sd_raw

        net, _, _ = TK.restore(parent_ckpt, device=device)
        net.eval()
        if parent_sub_cols == 0:
            assert float(net.enc.subtype.weight.abs().max().item()) == 0.0
            assert float(net.enc.subtype.bias.abs().max().item()) == 0.0
        elif parent_sub_cols < HD.SUBTYPE_DIM:
            assert float(net.enc.subtype.weight[:, parent_sub_cols:].abs().max().item()) == 0.0
        if not has_front:
            assert float(net.ptr.l1_front.weight.abs().max().item()) == 0.0

        P = load()
        sp = S4S.set_specs(4, 805_000_000, split="V4", pack=1)
        st, card = DU.build(BA.NAME, BA.scene_battles(sp), device, P, BA.PER_SIDE, maps=[s["map"] for s in sp])
        raw = TR.Seer(P).raw(st)
        side = BA.TacticSide(PN.NetPlayer(net, greedy=True))
        side.start(st, P, device, card, None)
        with torch.no_grad():
            side.tick(st, raw)
            v = side.tac.view["view"]
            x0 = HD.net_inputs(v)
            e0 = net.enc(v.inp, v.command, x0["cols"], x0["own"], x0["g_row"], x0["g_on"])
            sf = HD.subtype_feats(v.inp["rows"])
            assert sf.shape[-1] == HD.SUBTYPE_DIM, sf.shape

            # Reference cards with new columns zeroed
            o = net.enc.inp(v.inp)
            s_vec = net.enc.summary(torch.cat([o["map_vec"], o["numbers"], v.command], 1))
            x_ref = o["cards"] + net.enc.cols(x0["cols"])
            if parent_sub_cols > 0:
                x_ref = x_ref + torch.nn.functional.linear(
                    sf[..., :parent_sub_cols].contiguous(),
                    net.enc.subtype.weight[:, :parent_sub_cols].contiguous(),
                    net.enc.subtype.bias,
                )
            add = net.enc.own(x0["own"]) * x0["g_on"][..., None].float()
            x_ref = x_ref.scatter_add(1, x0["g_row"][..., None].expand(-1, -1, x_ref.shape[-1]), add)
            x_ref = torch.where(o["mask"][..., None], x_ref, torch.zeros((), device=x_ref.device))
            cards_ref, _ = net.enc.council(x_ref, s_vec, o["mask"])
            max_card_diff = float((e0["cards"] - cards_ref).abs().max().item())

            # Check OrderPointer l1_front zero-init contribution
            cf = HD.cos_front_pair(v.inp["rows"], x0["g_row"])
            front_contrib = float(net.ptr.l1_front(cf).abs().max().item()) if not has_front else 0.0

        max_diff = max(max_card_diff, front_contrib)
        assert max_diff <= 1e-6, f"TacticNet2 zero-diff init FAILED: card={max_card_diff}, front={front_contrib}"
        return {
            "parent_sub_cols": parent_sub_cols,
            "parent_has_front": has_front,
            "max_card_diff": max_card_diff,
            "front_contrib": front_contrib,
            "max_diff": max_diff,
            "n": len(sp),
        }

    def collect_round(r, net, P, device, chunk, out_dir, pack=1,
                      n_s4=None, n_prev_packs=128, n_s3=192, n_shoot=128, n_lord=128, n_t01=128, log=print):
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

        pack = int(pack)
        if n_s4 is None:
            n_s4 = 640 if pack == 1 else 384

        store = ST.Store(Path(out_dir) / f"collect_p{pack}_r{r + 1:02d}", f"s4p{pack}_r{r + 1}", r + 1)
        buf = TC.ShardBuffer(store, side=False, check=0)
        rnd = random.Random(800_500 + 100 * pack + r)
        net_share = 0.0 if r == 0 else 0.50

        s4_specs = S4S.set_specs(n_s4, 800_000_000 + 100_000 * r + 10_000 * pack, split="train", pack=pack) if n_s4 > 0 else []
        prev_specs = []
        if pack > 1 and n_prev_packs > 0:
            prev_drills = tuple(d for p in range(1, pack) for d in S4S.PACK_DRILLS[p])
            prev_specs = S4S.set_specs(n_prev_packs, 800_500_000 + 100_000 * r + 10_000 * pack, split="train", drills=prev_drills)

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
                    t_inf, t_ld, t_sh = S4.teachers_for_pack(pack)
                    if who == "T":
                        inf = t_inf if is_s4 else EP.build_under("TEACH")
                        ld = t_ld if is_s4 else LG.LT()
                        # Old shooter streams (stage3_scene, shoot_scene) ALWAYS use SR3, NEVER SR4!
                        sh = t_sh if is_s4 else S3.SR3()
                    else:
                        inf = PN.NetPlayer(net, greedy=True)
                        ld = PN.NetPlayer(net, greedy=True)
                        sh = PN.NetPlayer(net, greedy=True)
                    main = TC.Seen(inf)
                    buf.seen = main
                    rec_inf = (
                        S4.make_record_inf_s4(main, hook=buf.hook(who == "N"))
                        if is_s4
                        else TGS.Record(main, EP.build_under("TEACH"), hook=buf.hook(who == "N"))
                    )
                    if is_s4 and pack >= 2:
                        rec_ld = S4.make_record_lord_s4(ld, hook=buf.hook(who == "N"), enable_tl3=True)
                    else:
                        rec_ld = TGC.LRecord(ld, hook=buf.hook(who == "N"))
                    if is_s4 or is_shoot:
                        # Old shooter streams ALWAYS use S3.make_record_s3; S4.make_record_shoot_s4 ONLY when is_s4!
                        if is_s4 and pack >= 3:
                            rec_sh = S4.make_record_shoot_s4(sh, hook=buf.hook(who == "N"), enable_pack4=(pack >= 4))
                        else:
                            rec_sh = S3.make_record_s3(sh, hook=buf.hook(who == "N"))
                        gp[0] = (rec_ld, rec_sh)
                    else:
                        gp[0] = rec_ld
                    return rec_inf

                def wcls(P_, gcfg, chain=None, chunks=chunks, state=state, spx=spx, is_s4=is_s4, is_shoot=is_shoot, **kw):
                    ii = chunks[min(state[0], len(chunks)) - 1]
                    kw.pop("ii", None)
                    if is_s4 or not is_shoot:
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
                log({"collect": kind, "pack": pack, "round": r + 1, "who": who, "battles": len(spx),
                     "rows": sum(s["rows"] for s in store.manifest["shards"]), "min": round((time.time() - t0) / 60, 1)})

        run_stream(f"stage4_p{pack}", s4_specs, True, True, 0)
        if prev_specs:
            run_stream("stage4_prev", prev_specs, True, True, 10)
        run_stream("stage3_scene", s3_specs, False, True, 20)
        run_stream("shoot_scene", shoot_specs, False, True, 40)
        run_stream("lord_scene", lord_specs, False, False, 60)
        run_stream("t01_scene", t01_specs, False, False, 80)
        return store


def _pack_score(v4_tbl):
    """Scalar selection score across all Stage 4 drills:
    mean(MAKES_cause + EXECUTES)/2 - 2 * max(QUIET_pure_keep, slot_contrast_false, slot_twin_false)."""
    if not v4_tbl:
        return 0.0
    ms, es, qs = [], [], []
    for m in v4_tbl.values():
        ms.append(m["MAKES_cause"]["share"] or 0.0)
        es.append(m["EXECUTES"]["share"] or 0.0)
        qpk = (m.get("QUIET_pure_keep") or {}).get("share")
        scf = (m.get("slot_contrast_false") or {}).get("share")
        stf = (m.get("slot_twin_false") or {}).get("share")
        qt = (m.get("QUIET_twin") or {}).get("share")
        vals = [v for v in (qpk, scf, stf) if v is not None]
        qs.append(max(vals) if vals else (qt or 0.0))
    return 0.5 * (sum(ms) / len(ms) + sum(es) / len(es)) - 2.0 * max(qs)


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
    from net.tactic import exam_stage4 as E4
    from net.tactic import heads as HD
    from net.tactic import scenes_lord as SL
    from net.tactic import train_shoot as TS_TR
    from net.tactic import train_stage3 as T3_TR
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=int, required=True, choices=(1, 2, 3, 4))
    ap.add_argument("--init", default="weights/tactic/s3a/final.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--n-s4", type=int, default=0)          # 0 -> 640 for Pack 1, 384 for Packs 2-4
    ap.add_argument("--n-prev-packs", type=int, default=256)
    ap.add_argument("--n-s3", type=int, default=192)
    ap.add_argument("--n-shoot", type=int, default=128)
    ap.add_argument("--n-lord", type=int, default=128)
    ap.add_argument("--n-t01", type=int, default=128)
    ap.add_argument("--n-v4", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cal-passes", type=int, default=6)
    ap.add_argument("--cal-att-mul", type=float, default=0.0)    # legacy single mul override if > 0
    ap.add_argument("--cal-muls", default="0.80,0.70")           # candidate post-cal multipliers tried from cloned pre-cal!
    ap.add_argument("--cal-lr", type=float, default=5e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cal_muls = [a.cal_att_mul] if a.cal_att_mul > 0.0 else [float(x) for x in a.cal_muls.split(",") if x.strip()]

    out_w = Path(a.out or f"weights/tactic/s4_p{a.pack}")
    work = Path(a.work or f"tmp/neon_fast/train_s4_p{a.pack}")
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
    torch.manual_seed(4440 + a.pack)
    init_sha = _sha(a.init)

    zd = verify_zero_diff_init(a.init, device=dev)
    log({"pack": a.pack, "preflight_zero_diff": zd})

    net = TK.restore(a.init, dev)[0]
    assert type(net) is HD.TacticNet2, type(net)
    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator().manual_seed(4440 + a.pack)

    v3_specs, _ = E3.specs_of("V3", 96)
    vs_specs, _ = ES.specs_of("V", 64)
    vtl_specs = SL.set_specs(64, 105_000_000)
    # Fixed per-pack V4 validation sets for ALL packs 1..a.pack (guarantees no forgetting of Pack 1/2/3!)
    v4_by_pack = {
        p: S4S.set_specs(a.n_v4, 805_000_000 + 10_000 * p, split="V4", pack=p)
        for p in range(1, a.pack + 1)
    }

    # Group mass schedule tailored to active pack while preserving all 3 groups
    mass_cfg = {
        1: (0.45, 0.20, 0.35),   # (inf, lord, shoot)
        2: (0.30, 0.35, 0.35),
        3: (0.25, 0.25, 0.50),
        4: (0.25, 0.25, 0.50),
    }[a.pack]

    stores = []
    best_ck = None
    best_passed = False
    best_sc = -1e9
    best_tables = None
    best_round = None

    n_s4 = a.n_s4 if a.n_s4 > 0 else (640 if a.pack == 1 else 384)

    def _bayes_grp(rows, m_sel, att_mul=1.0):
        """Pure Bayes-calibrated per-slot weights on rows[m_sel]: att_mul for ATTACK, 1.0 for KEEP."""
        bm = TS.batch_of(TS_TR._sub(rows, m_sel))
        mkm = MK.of("tactic_pointer", bm)
        labm = bm.teacher.long() - 1
        elm = mkm.eligible & (bm.status == 1)
        return torch.where(
            elm & (labm >= 0),
            torch.full(elm.shape, float(att_mul)),
            torch.where(elm & (labm < 0), torch.ones(elm.shape), torch.zeros(elm.shape)),
        )

    def _s4_capped_weights(rows, m_sel, meta, recipe_prefix, base_w, att_mul=2.5, keep_mul=1.0, s4_mass=0.25):
        """Mix old-drill `base_w` (mass 1 - s4_mass) with Stage 4 `recipe_prefix` rows (mass s4_mass)
        using a BOUNDED per-slot ATTACK/KEEP ratio (`att_mul / keep_mul`, NEVER 12x+ inverse-count blowup!).
        On non-S4 rows preserves exact `base_w`; on S4 rows uses explicit bounded per-slot weights."""
        sub = TS_TR._sub(rows, m_sel)
        bm = TS.batch_of(sub)
        mkm = MK.of("tactic_pointer", bm)
        labm = bm.teacher.long() - 1
        elm = mkm.eligible & (bm.status == 1)
        is_s4_b = torch.tensor([str(m.get("recipe", "")).startswith(recipe_prefix) for m in meta], dtype=torch.bool)[bm.b]
        is_s4_m = is_s4_b[:, None]
        s4_att = elm & (labm >= 0) & is_s4_m
        s4_keep = elm & (labm < 0) & is_s4_m
        w_s4 = torch.where(
            s4_att,
            torch.full(elm.shape, float(att_mul)),
            torch.where(s4_keep, torch.full(elm.shape, float(keep_mul)), torch.zeros(elm.shape)),
        )
        w_old = torch.where(is_s4_m, torch.zeros_like(base_w), base_w)
        s_old = float(w_old.sum())
        s_s4 = float(w_s4.sum())
        if s_old > 0 and s_s4 > 0:
            rem = max(1.0 - float(s4_mass), 0.1)
            w_out = (rem * (w_old / s_old) + float(s4_mass) * (w_s4 / s_s4)) * (s_old + s_s4)
        elif s_s4 > 0:
            w_out = w_s4
        else:
            w_out = base_w
        return w_out, int(s4_att.sum()), int(s4_keep.sum())

    def _scale_att_weights(rows, m_sel, base_w, mul):
        """Gently scale attack slot weights by `mul` while preserving `base_w`'s exact drill/keep structure."""
        bm = TS.batch_of(TS_TR._sub(rows, m_sel))
        mkm = MK.of("tactic_pointer", bm)
        labm = bm.teacher.long() - 1
        elm = mkm.eligible & (bm.status == 1)
        return torch.where(elm & (labm >= 0), base_w * float(mul), base_w)

    def _validate_candidate(cand_tag, ck_path, hist, t_start):
        nonlocal best_ck, best_round, best_passed, best_sc, best_tables
        TK.save_v2(
            ck_path, net, opt, PACK_DRILL_NAMES[a.pack],
            round=cand_tag, pack=a.pack, init=a.init, init_sha256=init_sha, loss=hist,
        )
        net.eval()
        # Validate ALL packs 1..a.pack so Pack 2/3/4 CANNOT forget earlier packs!
        v4_per_pack = {}
        ok_v4_per_pack = {}
        v4_all_tbl = {}
        for p in range(1, a.pack + 1):
            tbl_p = E4.eval_pack_torch(v4_by_pack[p], "N", net, P, dev, chunk=a.chunk, pack=a.pack)
            v4_per_pack[f"p{p}"] = tbl_p
            ok_v4_per_pack[f"p{p}"] = E4.pack_gate_passes(tbl_p, makes_min=0.80, quiet_max=0.03, exec_min=0.65)
            v4_all_tbl.update(tbl_p)
        ok_v4_all = all(ok_v4_per_pack.values())

        _, v3_tbl = E3.read(v3_specs, E3.play(v3_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        _, vs_tbl = ES.read(vs_specs, ES.play(vs_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        _, tl_tbl = EL.read(vtl_specs, EL.play(vtl_specs, "N", net, P, device=dev, chunk=a.chunk, scene=True))
        ok_v3 = T3_TR.v3_passes(v3_tbl, len(v3_specs))
        ok_vs = TS_TR.v_passes(vs_tbl)
        ok_tl = T3_TR.tl_passes(tl_tbl)
        ok_t01 = False
        if ok_v4_all and ok_v3 and ok_vs and ok_tl:
            import subprocess
            rc = subprocess.run(
                [sys.executable, "-m", "net.drill.reexam", "--drills", "T0-1", "--n", "128",
                 "--lord-mode", "group", "--buttons", "off", "--ckpt", str(ck_path),
                 "--device", dev, "--out", str(work / f"reexam_t01_{cand_tag}")],
                check=False,
            ).returncode
            ok_t01 = (rc == 0)
        ok_all = ok_v4_all and ok_v3 and ok_vs and ok_tl and ok_t01
        sc = 0.5 * T3_TR.dual_score(v3_tbl, vs_tbl) + 0.5 * _pack_score(v4_all_tbl)
        log({"pack": a.pack, "V_cand": cand_tag, "passed_all": ok_all, "V4_all_packs": ok_v4_all,
             "V4_by_pack_ok": ok_v4_per_pack, "V3": ok_v3, "V_shoot": ok_vs, "V_TL1": ok_tl, "T01": ok_t01,
             "score": round(sc, 4), "V4_tbl": v4_per_pack, "min": round((time.time() - t_start) / 60, 1)})
        if (ok_all and not best_passed) or (ok_all == best_passed and sc > best_sc):
            best_ck, best_round, best_passed, best_sc = ck_path, cand_tag, ok_all, sc
            best_tables = {"V4_by_pack": v4_per_pack, "V3": v3_tbl, "V_shoot": vs_tbl, "V_TL1": tl_tbl, "T01": ok_t01}
        return ok_all

    for r in range(a.rounds):
        t0 = time.time()
        store = collect_round(
            r, net, P, dev, a.chunk, work, pack=a.pack,
            n_s4=n_s4, n_prev_packs=a.n_prev_packs, n_s3=a.n_s3,
            n_shoot=a.n_shoot, n_lord=a.n_lord, n_t01=a.n_t01, log=log,
        )
        stores.append(store)
        rows, cards_t, meta = ST.mixture_of(stores, 10.0, LT.remap, None)
        m_inf, m_ld, m_sh = mass_cfg
        w, winfo = TS_TR.weights_3group(rows, meta, mass_shoot=m_sh, mass_lord=m_ld, mass_inf=m_inf, req_groups=(0, 1, 2))
        grp = rows["grp"].long()
        m0, m1, m2 = grp == 0, grp == 1, grp == 2
        w0_base, _ = TS.weights(TS_TR._sub(rows, m0), meta)
        # Main-pass bounded per-slot weights: NEVER apply 7-12x attack blowup to already-calibrated groups!
        ti_att_mul = 3.0 if a.pack == 1 else 1.5
        w0_s4, n_ti_att, n_ti_keep = _s4_capped_weights(
            rows, m0, meta, "S4.TI", w0_base, att_mul=ti_att_mul, keep_mul=1.0, s4_mass=0.30 if a.pack == 1 else 0.22
        )
        if float(w0_s4.sum()) > 0 and float(w[m0].sum()) > 0:
            w[m0] = w0_s4 * (float(w[m0].sum()) / float(w0_s4.sum()))

        w1_base = _bayes_grp(rows, m1, att_mul=1.0) if a.pack == 1 else TS_TR._balanced_group_weights(rows, m1)[0]
        w1_s4, n_tl_att, n_tl_keep = _s4_capped_weights(
            rows, m1, meta, "S4.TL", w1_base, att_mul=2.0 if a.pack == 2 else 1.5, keep_mul=1.0, s4_mass=0.35
        )
        if float(w1_s4.sum()) > 0 and float(w[m1].sum()) > 0:
            w[m1] = w1_s4 * (float(w[m1].sum()) / float(w1_s4.sum()))

        # Packs 1-2 train zero new shooter drills -> keep s3a's shooter head 100% Bayes-calibrated (1.0/1.0)!
        w2_base = _bayes_grp(rows, m2, att_mul=1.0 if a.pack < 3 else 1.5)
        w2_s4, n_ts_att, n_ts_keep = _s4_capped_weights(
            rows, m2, meta, "S4.TS", w2_base, att_mul=2.5, keep_mul=1.0, s4_mass=0.35
        )
        if float(w2_s4.sum()) > 0 and float(w[m2].sum()) > 0:
            w[m2] = w2_s4 * (float(w[m2].sum()) / float(w2_s4.sum()))

        log({"pack": a.pack, "round": r + 1, "rows_total": int(rows["b"].shape[0]),
             "ti_slots": [n_ti_att, n_ti_keep], "tl_slots": [n_tl_att, n_tl_keep],
             "ts_slots": [n_ts_att, n_ts_keep], "weights": winfo})
        hist, _ = FT.passes(LT, net, opt, rows, cards_t, w, dev, log, gen, a.passes, 1024, 1.0,
                            pre_pass=False, batch_of=LT.batch_of)

        # Always save & validate pre-calibration checkpoint (round_01 or round_02_precal) so it is NEVER lost!
        pre_tag = f"round_{r + 1:02d}_precal" if (a.cal_passes > 0 and r + 1 >= 2) else f"round_{r + 1:02d}"
        pre_ck = work / f"{pre_tag}.pt"
        _validate_candidate(pre_tag, pre_ck, hist, t0)

        if a.cal_passes > 0 and r + 1 >= 2:
            precal_sd = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})

            for mul in cal_muls:
                net.load_state_dict({k: v.to(dev) for k, v in precal_sd.items()})
                wc = w.clone()
                wc.zero_()
                # Pure Bayes calibration (NO inverse-count attack boost on S4.* -> strips cavalry/shield/chaff false bias!)
                w0c_old = _scale_att_weights(rows, m0, w0_base, mul)
                w0c, _, _ = _s4_capped_weights(
                    rows, m0, meta, "S4.TI", w0c_old, att_mul=float(mul), keep_mul=1.0, s4_mass=0.25
                )
                w1c = _bayes_grp(rows, m1, att_mul=min(float(mul), 0.90))
                w2c = _bayes_grp(rows, m2, att_mul=float(mul))
                for mask, wi, target in ((m0, w0c, m_inf), (m1, w1c, m_ld), (m2, w2c, m_sh)):
                    si = float(wi.sum())
                    if si > 0:
                        wc[mask] = wi * target / si
                nz = float((wc > 0).sum())
                wc = wc * (nz / max(float(wc.sum()), 1e-12))
                opt_cal = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=a.cal_lr)
                log({"cal_passes": a.cal_passes, "cal_att_mul": mul, "cal_lr": a.cal_lr})
                cal_hist, _ = FT.passes(LT, net, opt_cal, rows, cards_t, wc, dev, log, gen, a.cal_passes, 1024, 1.0,
                                        pre_pass=False, batch_of=LT.batch_of)
                cal_tag = f"round_{r + 1:02d}_cal{int(round(mul * 100))}"
                cal_ck = work / f"{cal_tag}.pt"
                _validate_candidate(cal_tag, cal_ck, cal_hist, t0)
                del wc, opt_cal

            # Restore best checkpoint so far (or precal) before any subsequent round
            if best_ck is not None and best_ck.exists():
                net.load_state_dict(TK.restore(best_ck, dev)[0].state_dict())
            else:
                net.load_state_dict({k: v.to(dev) for k, v in precal_sd.items()})
            del precal_sd

        del rows, cards_t, w

    if not best_passed or best_ck is None:
        run_info = {"card": f"s4_p{a.pack}", "pack": a.pack, "passed": False, "final": None, "best_round": best_round,
                    "best_tables": best_tables, "parent": a.init, "parent_sha256": init_sha}
        (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
        log({"FAILED_V_GATE": run_info})
        logf.close()
        sys.exit(1)

    final_p = out_w / "final.pt"
    shutil.copyfile(best_ck, final_p)
    fsha = _sha(final_p)
    run_info = {
        "card": f"s4_p{a.pack}", "pack": a.pack, "passed": True, "final": str(final_p), "sha256": fsha,
        "best_round": best_round, "best_tables": best_tables,
        "parent": a.init, "parent_sha256": init_sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_w / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    log({"DONE": run_info})
    logf.close()


if __name__ == "__main__":
    main()
