"""Fast tick-0 trainer for Strategist S0-3 ('Forest Cover & Ambush for Small Melee vs Ranged/Large').

Initializes StratNet3 bit-for-bit identically from weights/strategist/s0_2/final.pt (exact zero weights on the 2 new
cand cols + zero-init S0-3 cover residual readout), verifies zero-diff init (<= 1e-6) and teach_s3 conflict on
BOTH S0-1 and S0-2 (<= 2%, ideally 0.0%), then trains on a balanced mixture of S0-3 + S0-2 + S0-1 scenes with CE loss.

Saves weights/strategist/s0_3/final.pt + run.json ONLY when ALL THREE validation gates pass:
  - V_s3 (n=128, seeds 610M): MAKES >= 0.90, all 4 quiet twins <= 0.03
  - V_s2 (n=128, seeds 510M): MAKES >= 0.90, all 3 quiet twins <= 0.03
  - V_s1 (n=128, seeds 93M):  S0-1 B1 >= 0.85, S0-1 QUIET <= 0.03

Usage:
    python -m net.strategist.train_s3 --init weights/strategist/s0_2/final.pt --out weights/strategist/s0_3 --device cuda
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from net.strategist import s1_scenes as S1
from net.strategist import s3_cover as S3C
from net.strategist import s3_scenes as S3S

TRIPLE_GATE = {
    "s3_makes": 0.90,
    "s3_quiet": 0.03,
    "s2_makes": 0.90,
    "s2_quiet": 0.03,
    "s1_b1": 0.85,
    "s1_quiet": 0.03,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stat_rate(hits, n):
    if n == 0:
        return {"share": None, "err": None, "n": 0}
    p = hits / n
    q = (hits + 1.0) / (n + 2.0)
    err = 2.0 * math.sqrt(q * (1.0 - q) / n)
    return {"share": round(p, 4), "err": round(err, 4), "n": int(n)}


def verify_teacher_conflict_s1(n=128, seed0=96_000_000, split="taught", P=None):
    """Check teach_s3 vs crest.teach conflict rate on S0-1 scenes (must be <= 2%, target 0.0%)."""
    specs = S1.scenes_at(seed0, n // 2, split)
    conflicts = 0
    for sp in specs:
        k1 = S1.label(sp)
        k3 = S3C.label_s3(sp, P=P)
        if k1 != k3:
            conflicts += 1
    rate = conflicts / max(len(specs), 1)
    assert rate <= 0.02, f"S0-1 teacher conflict FAILED: {conflicts}/{len(specs)} ({rate:.4f} > 0.02)"
    return {"conflicts": conflicts, "n": len(specs), "conflict_rate": round(rate, 6)}


def verify_teacher_conflict_s2(n=128, seed0=520_000_000, split="S", P=None):
    """Check teach_s3 vs teach_s2 conflict rate on S0-2 scenes (must be <= 2%, target 0.0%).
    Torch-free: uses s2_scenes + s3_cover's exact S0-2 finder/teacher parity."""
    from net.strategist import crest as CR
    from net.strategist import s2_scenes as S2S
    # Note: s2_scenes imports s2_forest which imports torch; handle torch-free fallback cleanly
    specs = S2S.set_specs(n, seed0, split)
    conflicts = 0
    for sp in specs:
        fd2, _ = S3C._find_s2_core(S3C.ground_of_name(sp["map"]), sp["mine_zone"], len(sp["mine"]),
                                   geom=None if (sp.get("s2") or {}).get("geom") is None else tuple(map(tuple, sp["s2"]["geom"])))
        G = S3C.ground_of_name(sp["map"])
        rfs_keep, rfs_cands, has_nir = S3C.candidate_rfs(G, fd2, sp["mine"], P)
        # S0-2 teacher exact
        k_cr = CR.teach(fd2, attack=bool(sp.get("att", 0)))
        if k_cr > 0 and rfs_cands[k_cr - 1] <= S3C.CREST_MAX_RFS:
            k2 = int(k_cr)
        elif has_nir > 0.5 and rfs_keep >= S3C.KEEP_MIN_RFS:
            oc = [j for j, t in enumerate(fd2["cands"]) if bool(t["valid"]) and rfs_cands[j] <= S3C.OPEN_MAX_RFS]
            if oc:
                best_j = min(oc, key=lambda j: (
                    round(rfs_cands[j], 6), -round(float(fd2["cands"][j]["band"]), 4),
                    -round(float(fd2["cands"][j]["h0"]), 2),
                    math.hypot(float(fd2["cands"][j]["s"]), float(fd2["cands"][j]["f"])),
                    abs(float(fd2["cands"][j]["turn"])), float(fd2["cands"][j]["s"]),
                ))
                k2 = int(best_j + 1)
            else:
                k2 = 0
        else:
            k2 = 0
        k3 = S3C.label_s3(sp, P=P)
        if k2 != k3:
            conflicts += 1
    rate = conflicts / max(len(specs), 1)
    assert rate <= 0.02, f"S0-2 teacher conflict FAILED: {conflicts}/{len(specs)} ({rate:.4f} > 0.02)"
    return {"conflicts": conflicts, "n": len(specs), "conflict_rate": round(rate, 6)}


def verify_zero_diff_init(s2_ckpt, device="cpu", n=32, P=None):
    """Assert StratNet3 initialized from s2_ckpt produces identical logits (max diff <= 1e-6, ideally 0.0)
    to StratNet2 on S0-1 and S0-2 inputs, even with random stress values in the 2 new candidate columns."""
    assert torch is not None, "verify_zero_diff_init requires torch"
    from net.strategist import s1_net as SN
    from net.strategist import s2_forest as S2F
    from net.strategist import s2_scenes as S2S

    s2_net, _ = S2F.restore_s2(s2_ckpt, device=device)
    s3_net, _ = S3C.StratNet3.from_s2_ckpt(s2_ckpt, device=device)
    s2_net.eval()
    s3_net.eval()

    specs = S1.scenes_at(92_000_000, n // 4, "dev") + S2S.set_specs(n // 2, 510_000_000, "V")
    obs2 = S2F.observe_s2(specs, device=device, P=P, chunk=64)
    x2 = {k: v.to(device) for k, v in SN.stack(obs2).items()}

    g = torch.Generator(device=device).manual_seed(20263)
    extra_zero = torch.zeros((*x2["cand"].shape[:2], 2), dtype=x2["cand"].dtype, device=device)
    extra_rand = torch.rand((*x2["cand"].shape[:2], 2), generator=g, dtype=x2["cand"].dtype, device=device)
    with torch.no_grad():
        l2 = s2_net(x2)
        l3_zero = s3_net({**x2, "cand": torch.cat([x2["cand"], extra_zero], -1)})
        l3_rand = s3_net({**x2, "cand": torch.cat([x2["cand"], extra_rand], -1)})
        valid = x2["legal"]
        diff_zero = float((l2[valid] - l3_zero[valid]).abs().max().item())
        diff_rand = float((l2[valid] - l3_rand[valid]).abs().max().item())
    max_diff = max(diff_zero, diff_rand)
    assert max_diff <= 1e-6, f"Zero-diff init FAILED: diff_zero={diff_zero}, diff_rand={diff_rand}"
    return {"max_diff_zero_extra": diff_zero, "max_diff_rand_extra": diff_rand, "max_diff": max_diff, "n": len(specs)}


def eval_s3_obs(net, specs, obs, device="cpu", P=None):
    from net.strategist import s1_net as SN
    preds = SN.choose(net, obs, device=device)
    cause_n = cause_exact = cause_cov = 0
    q = {k: [0, 0] for k in S3S.TWIN_KINDS}
    forest_idx = S3C.CAND_COLS_S3.index("forest")
    for sp, ob, pr in zip(specs, obs, preds):
        kind = sp["s3"]["kind"]
        te = S3C.label_s3(sp, P=P)
        if kind == "SFM_COVER":
            cause_n += 1
            if pr == te:
                cause_exact += 1
            if pr > 0 and bool(ob["legal"][pr].item()) and float(ob["cand"][pr, forest_idx].item()) >= S3C.COVER_MIN_FOREST:
                cause_cov += 1
        elif kind in q:
            q[kind][1] += 1
            if pr > 0:
                q[kind][0] += 1
    out = {
        "MAKES": _stat_rate(cause_exact, cause_n),
        "TAKES_COVER": _stat_rate(cause_cov, cause_n),
        "n_total": len(specs),
    }
    for k in S3S.TWIN_KINDS:
        out[f"QUIET_{k[4:]}"] = _stat_rate(q[k][0], q[k][1])
    return out


def eval_s2_obs_s3(net, specs, obs, device="cpu", P=None):
    """Evaluate StratNet3 on S0-2 scenes using S0-3 observations (33 cand cols)."""
    from net.strategist import s1_net as SN
    from net.strategist import s2_forest as S2F
    from net.strategist import s2_scenes as S2S
    preds = SN.choose(net, obs, device=device)
    cause_n = cause_exact = cause_open = 0
    q = {k: [0, 0] for k in S2S.TWIN_KINDS}
    rfs_idx = S3C.CAND_COLS_S3.index("ranged_forest_share")
    for sp, ob, pr in zip(specs, obs, preds):
        kind = sp["s2"]["kind"]
        te = S2F.label_s2(sp, P=P)
        if kind == "SF_FOR":
            cause_n += 1
            if pr == te:
                cause_exact += 1
            if pr > 0 and bool(ob["legal"][pr].item()) and float(ob["cand"][pr, rfs_idx].item()) <= S3C.OPEN_MAX_RFS:
                cause_open += 1
        elif kind in q:
            q[kind][1] += 1
            if pr > 0:
                q[kind][0] += 1
    return {
        "MAKES": _stat_rate(cause_exact, cause_n),
        "AVOIDS_FOREST": _stat_rate(cause_open, cause_n),
        "QUIET_IGN": _stat_rate(q["SFN_IGN"][0], q["SFN_IGN"][1]),
        "QUIET_MELEE": _stat_rate(q["SFN_MELEE"][0], q["SFN_MELEE"][1]),
        "QUIET_CLEAR": _stat_rate(q["SFN_CLEAR"][0], q["SFN_CLEAR"][1]),
        "n_total": len(specs),
    }


def triple_gate_passes(v3, v2, v1):
    s3_ok = (
        v3["MAKES"]["share"] is not None and v3["MAKES"]["share"] >= TRIPLE_GATE["s3_makes"]
        and all(
            v3[f"QUIET_{k[4:]}"]["share"] is not None and v3[f"QUIET_{k[4:]}"]["share"] <= TRIPLE_GATE["s3_quiet"]
            for k in S3S.TWIN_KINDS
        )
    )
    s2_ok = (
        v2["MAKES"]["share"] is not None and v2["MAKES"]["share"] >= TRIPLE_GATE["s2_makes"]
        and v2["QUIET_IGN"]["share"] is not None and v2["QUIET_IGN"]["share"] <= TRIPLE_GATE["s2_quiet"]
        and v2["QUIET_MELEE"]["share"] is not None and v2["QUIET_MELEE"]["share"] <= TRIPLE_GATE["s2_quiet"]
        and v2["QUIET_CLEAR"]["share"] is not None and v2["QUIET_CLEAR"]["share"] <= TRIPLE_GATE["s2_quiet"]
    )
    s1_ok = (
        v1["B1"]["share"] is not None and v1["B1"]["share"] >= TRIPLE_GATE["s1_b1"]
        and v1["QUIET"]["share"] is not None and v1["QUIET"]["share"] <= TRIPLE_GATE["s1_quiet"]
    )
    return s3_ok and s2_ok and s1_ok


def _train_weights(specs, labels, obs):
    buckets = {}
    for i, (sp, y, ob) in enumerate(zip(specs, labels, obs)):
        if not bool(ob["legal"][1:].any().item()):
            continue
        kd = sp.get("kind")
        if kd == "s3":
            k = sp["s3"]["kind"]
            bk = ("s3_cause", "SFM_COVER") if k == "SFM_COVER" else ("s3_quiet", k)
        elif kd == "s2":
            k = sp["s2"]["kind"]
            bk = ("s2_cause", "SF_FOR") if k == "SF_FOR" else ("s2_quiet", k)
        else:
            bk = ("s1_cause", "CREST") if y > 0 else ("s1_quiet", str(sp.get("twin") or "keep"))
        buckets.setdefault(bk, []).append(i)

    w = torch.zeros(len(specs), dtype=torch.float32)
    group_mass = {
        "s3_cause": 0.25, "s3_quiet": 0.25,
        "s2_cause": 0.125, "s2_quiet": 0.125,
        "s1_cause": 0.125, "s1_quiet": 0.125,
    }
    for grp, mass in group_mass.items():
        sub = [bk for bk in buckets if bk[0] == grp]
        if not sub:
            continue
        per_sub = mass / len(sub)
        for bk in sub:
            idxs = buckets[bk]
            val = per_sub / len(idxs)
            for idx in idxs:
                w[idx] = val
    nz = (w > 0).float().sum().clamp(min=1.0)
    w = w * nz / w.sum().clamp(min=1e-9)
    return w, {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(buckets.items())}


def build_train_mix(n_s3=1024, n_s2=512, n_s1=512):
    from net.strategist import s2_scenes as S2S
    from net.strategist import train_s2 as TR2
    s3_sp = S3S.set_specs(n_s3, 600_000_000, "train")
    s2_sp = S2S.set_specs(n_s2, 500_000_000, "train")
    s1_sp = TR2._load_s1_cached("train_91000000", n_s1, lambda: S1.scenes_at(91_000_000, n_s1 // 2, "train"),
                                include_general=128)
    return s3_sp + s2_sp + s1_sp


def main():
    assert torch is not None, "train_s3 requires PyTorch"
    from net.strategist import s1_net as SN
    from net.strategist import s2_scenes as S2S
    from net.strategist import train_s2 as TR2
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/strategist/s0_2/final.pt")
    ap.add_argument("--out", default="weights/strategist/s0_3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-s3", type=int, default=1024)
    ap.add_argument("--n-s2", type=int, default=512)
    ap.add_argument("--n-s1", type=int, default=512)
    ap.add_argument("--n-v", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-backbone", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=43)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    P = load()

    zd = verify_zero_diff_init(a.init, device=a.device, n=32, P=P)
    cf1 = verify_teacher_conflict_s1(n=128, P=P)
    cf2 = verify_teacher_conflict_s2(n=128, P=P)
    print(json.dumps({"preflight": {"zero_diff": zd, "conflict_s1": cf1, "conflict_s2": cf2}}), flush=True)

    tr_specs = build_train_mix(n_s3=a.n_s3, n_s2=a.n_s2, n_s1=a.n_s1)
    v_s3_specs = S3S.set_specs(a.n_v, 610_000_000, "V")
    v_s2_specs = S2S.set_specs(a.n_v, 510_000_000, "V")
    v_s1_specs = TR2._load_s1_cached("V_93000000", a.n_v, lambda: S1.scenes_at(93_000_000, a.n_v // 2, "V"))

    tr_labels = [S3C.label_s3(sp, P=P) for sp in tr_specs]
    tr_obs = S3C.observe_s3(tr_specs, device=a.device, P=P, chunk=128)
    v_s3_obs = S3C.observe_s3(v_s3_specs, device=a.device, P=P, chunk=128)
    v_s2_obs = S3C.observe_s3(v_s2_specs, device=a.device, P=P, chunk=128)
    v_s1_obs = S3C.observe_s3(v_s1_specs, device=a.device, P=P, chunk=128)

    tr_w, bucket_counts = _train_weights(tr_specs, tr_labels, tr_obs)
    tr_x = SN.stack(tr_obs)
    tr_y = torch.tensor(tr_labels, dtype=torch.long)
    print(json.dumps({"data_s": round(time.time() - t0, 1), "buckets": bucket_counts}), flush=True)

    net, _ = S3C.StratNet3.from_s2_ckpt(a.init, device=a.device)
    # Only the gated 0-init S0-3 residual (c1, c1b, c2) trains when lr_backbone == 0.0:
    # locks s1/s2/pick/f_res bit-for-bit to accepted s0_2 so S0-1/S0-2 & H QUIET_NO_THREAT NEVER drift!
    c_mods = (net.c1, net.c1b, net.c2)
    c_ids = {id(p) for m in c_mods for p in m.parameters()}
    if float(a.lr_backbone) <= 0.0:
        for p in net.parameters():
            if id(p) not in c_ids:
                p.requires_grad_(False)
        head_params = [p for p in net.parameters() if p.requires_grad]
        params = head_params
        opt = torch.optim.AdamW([{"params": head_params, "lr": a.lr}], weight_decay=1e-4)
    else:
        head_mods = (net.s1, net.s2, net.pick, net.f1, net.f1b, net.f2, net.c1, net.c1b, net.c2)
        head_ids = {id(p) for m in head_mods for p in m.parameters()} | {id(net.keep_bias)}
        head_params = [p for p in net.parameters() if p.requires_grad and id(p) in head_ids]
        back_params = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
        params = head_params + back_params
        opt = torch.optim.AdamW([
            {"params": head_params, "lr": a.lr},
            {"params": back_params, "lr": a.lr_backbone},
        ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.03)

    best = None
    M = len(tr_specs)
    gen = torch.Generator().manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(M, generator=gen)
        loss_sum, n_mb = 0.0, 0
        for i in range(0, M, a.batch):
            idx = perm[i:i + a.batch]
            xb = {k: v[idx].to(a.device) for k, v in tr_x.items()}
            yb = tr_y[idx].to(a.device)
            wb = tr_w[idx].to(a.device)
            if float(wb.sum().item()) <= 0.0:
                continue
            ce = F.cross_entropy(net(xb), yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp(min=1e-9)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            loss_sum += float(loss.item())
            n_mb += 1
        sched.step()

        v3 = eval_s3_obs(net, v_s3_specs, v_s3_obs, device=a.device, P=P)
        v2 = eval_s2_obs_s3(net, v_s2_specs, v_s2_obs, device=a.device, P=P)
        v1 = TR2.eval_s1_obs(net, v_s1_specs, v_s1_obs, device=a.device)
        ok = triple_gate_passes(v3, v2, v1)
        q_max = max(
            *(v3[f"QUIET_{k[4:]}"]["share"] if v3[f"QUIET_{k[4:]}"]["share"] is not None else 1.0 for k in S3S.TWIN_KINDS),
            v2["QUIET_IGN"]["share"] if v2["QUIET_IGN"]["share"] is not None else 1.0,
            v2["QUIET_MELEE"]["share"] if v2["QUIET_MELEE"]["share"] is not None else 1.0,
            v2["QUIET_CLEAR"]["share"] if v2["QUIET_CLEAR"]["share"] is not None else 1.0,
            v1["QUIET"]["share"] if v1["QUIET"]["share"] is not None else 1.0,
        )
        score = ((v3["MAKES"]["share"] or 0.0) + (v2["MAKES"]["share"] or 0.0) + (v1["B1"]["share"] or 0.0)) / 3.0 - 2.0 * q_max
        row = {
            "epoch": ep, "loss": round(loss_sum / max(n_mb, 1), 5), "gate": ok, "score": round(score, 4),
            "V_s3_makes": v3["MAKES"]["share"],
            "V_s3_q": [v3[f"QUIET_{k[4:]}"]["share"] for k in S3S.TWIN_KINDS],
            "V_s2_makes": v2["MAKES"]["share"], "V_s1_b1": v1["B1"]["share"],
        }
        if ep <= 5 or ep % 10 == 0 or (ok and (best is None or score > best["score"])):
            print(json.dumps(row), flush=True)
        if ok and (best is None or score > best["score"]):
            best = {
                "epoch": ep, "score": score,
                "state": copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}),
                "V_s3": v3, "V_s2": v2, "V_s1": v1,
            }

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if best is None:
        raise SystemExit("TRIPLE GATE FAILED: no epoch passed V_s3 + V_s2 + V_s1 gates; final.pt NOT written.")

    net.load_state_dict({k: v.to(a.device) for k, v in best["state"].items()})
    final_pt = out_dir / "final.pt"
    S3C.save_s3(final_pt, net, extra={
        "card": "s0_3", "parent": str(a.init), "parent_sha256": sha256_file(a.init),
        "epoch": best["epoch"], "V_s3": best["V_s3"], "V_s2": best["V_s2"], "V_s1": best["V_s1"],
    })
    fsha = sha256_file(final_pt)
    run_meta = {
        "card": "s0_3", "passed": True, "final": str(final_pt).replace("\\", "/"), "sha256": fsha,
        "parent": str(a.init).replace("\\", "/"), "parent_sha256": sha256_file(a.init),
        "best_epoch": best["epoch"],
        "preflight": {"zero_diff": zd, "conflict_s1": cf1, "conflict_s2": cf2},
        "V_s3": best["V_s3"], "V_s2": best["V_s2"], "V_s1": best["V_s1"],
        "buckets": bucket_counts, "wall_s": round(time.time() - t0, 1),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=1), encoding="utf-8")
    print(json.dumps({"SAVED": str(final_pt), "sha256": fsha, "best_epoch": best["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
