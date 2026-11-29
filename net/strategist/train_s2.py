"""Fast tick-0 trainer for Strategist S0-2 ('Shooters Avoid Forest unless ignore_trees').

Initializes StratNet2 bit-for-bit identically from weights/strategist/s0_1/final.pt (exact zero weights on the 2 new
cand cols), verifies zero-diff init (<= 1e-6) and teach_s2 vs crest.teach conflict (<= 2%), then trains on a balanced
mixture of S0-2 forest/twin scenes + S0-1 crest scenes with CE loss.

Saves weights/strategist/s0_2/final.pt + run.json ONLY when BOTH validation gates pass:
  - V_s2 (n=128, seeds 510M): MAKES >= 0.90, QUIET_IGN <= 0.03, QUIET_MELEE <= 0.03, QUIET_CLEAR <= 0.03
  - V_s1 (n=128, seeds 93M):  S0-1 B1 >= 0.85, S0-1 QUIET <= 0.03

Usage:
    python -m net.strategist.train_s2 --init weights/strategist/s0_1/final.pt --out weights/strategist/s0_2 --device cuda
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from net.strategist import crest as CR
from net.strategist import s1_net as SN
from net.strategist import s1_scenes as S1
from net.strategist import s2_forest as S2F
from net.strategist import s2_scenes as S2S

DUAL_GATE = {
    "s2_makes": 0.90,
    "s2_quiet_ign": 0.03,
    "s2_quiet_melee": 0.03,
    "s2_quiet_clear": 0.03,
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


def verify_zero_diff_init(s1_ckpt, device="cpu", n=32, P=None):
    """Assert StratNet2 initialized from s1_ckpt produces identical logits (max diff <= 1e-6) to StratNet1
    on S0-1 inputs, even with arbitrary non-zero values in the 2 new candidate columns."""
    s1_net, _ = SN.restore(s1_ckpt, device=device)
    s2_net, _ = S2F.StratNet2.from_s1_ckpt(s1_ckpt, device=device)
    s1_net.eval()
    s2_net.eval()
    specs = S1.scenes_at(92_000_000, n // 2, "dev")
    obs1 = SN.observe(specs, device=device, P=P, chunk=64)
    x1 = {k: v.to(device) for k, v in SN.stack(obs1).items()}
    # Pad cand [B, 4, 29] -> [B, 4, 31] with both real S0-2 zeros AND non-zero random stress values
    g = torch.Generator(device=device).manual_seed(12345)
    extra_zero = torch.zeros((*x1["cand"].shape[:2], 2), dtype=x1["cand"].dtype, device=device)
    extra_rand = torch.rand((*x1["cand"].shape[:2], 2), generator=g, dtype=x1["cand"].dtype, device=device)
    with torch.no_grad():
        l1 = s1_net(x1)
        x2_zero = {**x1, "cand": torch.cat([x1["cand"], extra_zero], -1)}
        x2_rand = {**x1, "cand": torch.cat([x1["cand"], extra_rand], -1)}
        l2_zero = s2_net(x2_zero)
        l2_rand = s2_net(x2_rand)
        valid = x1["legal"]
        diff_zero = float((l1[valid] - l2_zero[valid]).abs().max().item())
        diff_rand = float((l1[valid] - l2_rand[valid]).abs().max().item())
    max_diff = max(diff_zero, diff_rand)
    assert max_diff <= 1e-6, f"Zero-diff init FAILED: diff_zero={diff_zero}, diff_rand={diff_rand}"
    return {"max_diff_zero_extra": diff_zero, "max_diff_rand_extra": diff_rand, "max_diff": max_diff, "n": len(specs)}


def verify_teacher_conflict(n=128, seed0=96_000_000, split="taught", P=None):
    """Check teach_s2 vs crest.teach conflict rate on S0-1 scenes (must be <= 2%)."""
    specs = S1.scenes_at(seed0, n // 2, split)
    conflicts = 0
    for sp in specs:
        k1 = S1.label(sp)
        k2 = S2F.label_s2(sp, P=P)
        if k1 != k2:
            conflicts += 1
    rate = conflicts / max(len(specs), 1)
    assert rate <= 0.02, f"Teacher conflict FAILED: {conflicts}/{len(specs)} ({rate:.4f} > 0.02)"
    return {"conflicts": conflicts, "n": len(specs), "conflict_rate": round(rate, 6)}


def eval_s2_obs(net, specs, obs, device="cpu", P=None):
    """Evaluate StratNet2 on S0-2 scenes with precomputed obs."""
    preds = SN.choose(net, obs, device=device)
    cause_n = cause_exact = cause_open = 0
    q = {k: [0, 0] for k in S2S.TWIN_KINDS}
    for sp, ob, pr in zip(specs, obs, preds):
        kind = sp["s2"]["kind"]
        te = S2F.label_s2(sp, P=P)
        if kind == "SF_FOR":
            cause_n += 1
            if pr == te:
                cause_exact += 1
            # Also check if net picked ANY legal forest-free site (rfs <= 0.05)
            if pr > 0 and bool(ob["legal"][pr].item()) and float(ob["cand"][pr, -2].item()) <= S2F.OPEN_MAX_RFS:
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


def eval_s1_obs(net, specs, obs, device="cpu"):
    """Evaluate StratNet2 (or StratNet1) on S0-1 scenes with precomputed obs."""
    preds = SN.choose(net, obs, device=device)
    b1_hit = b1_n = 0
    q_hit = q_n = q_all_hit = q_all_n = 0
    for sp, ob, pr in zip(specs, obs, preds):
        te = S1.label(sp)
        uf = bool(ob["legal"][1:].any().item())
        if te > 0:
            b1_n += 1
            if pr == te:
                b1_hit += 1
        else:
            q_all_n += 1
            if pr > 0:
                q_all_hit += 1
            if uf:
                q_n += 1
                if pr > 0:
                    q_hit += 1
    return {
        "B1": _stat_rate(b1_hit, b1_n),
        "QUIET": _stat_rate(q_hit, q_n),
        "QUIET_ALL": _stat_rate(q_all_hit, q_all_n),
        "n_total": len(specs),
    }


def dual_gate_passes(v_s2, v_s1):
    m = v_s2["MAKES"]["share"]
    qi = v_s2["QUIET_IGN"]["share"]
    qm = v_s2["QUIET_MELEE"]["share"]
    qc = v_s2["QUIET_CLEAR"]["share"]
    b1 = v_s1["B1"]["share"]
    q1 = v_s1["QUIET"]["share"]
    return (
        m is not None and m >= DUAL_GATE["s2_makes"]
        and qi is not None and qi <= DUAL_GATE["s2_quiet_ign"]
        and qm is not None and qm <= DUAL_GATE["s2_quiet_melee"]
        and qc is not None and qc <= DUAL_GATE["s2_quiet_clear"]
        and b1 is not None and b1 >= DUAL_GATE["s1_b1"]
        and q1 is not None and q1 <= DUAL_GATE["s1_quiet"]
    )


def _train_weights(specs, labels, obs):
    """Balanced sample weights: 50% S0-2 (25% SF_FOR, 25% twins split across IGN/MELEE/CLEAR) +
    50% S0-1 (25% crest causes, 25% KEEP twins)."""
    buckets = {}
    for i, (sp, y, ob) in enumerate(zip(specs, labels, obs)):
        if not bool(ob["legal"][1:].any().item()):
            continue
        if sp.get("kind") == "s2":
            k = sp["s2"]["kind"]
            if k == "SF_FOR":
                bk = ("s2_cause", "SF_FOR")
            else:
                bk = ("s2_quiet", k)
        else:
            if y > 0:
                bk = ("s1_cause", "CREST")
            else:
                bk = ("s1_quiet", str(sp.get("twin") or "keep"))
        buckets.setdefault(bk, []).append(i)

    w = torch.zeros(len(specs), dtype=torch.float32)
    group_mass = {"s2_cause": 0.25, "s2_quiet": 0.25, "s1_cause": 0.25, "s1_quiet": 0.25}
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
    # Scale so mean weight over active rows is 1.0
    nz = (w > 0).float().sum().clamp(min=1.0)
    w = w * nz / w.sum().clamp(min=1e-9)
    return w, {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(buckets.items())}


def _load_s1_cached(prefix, n_total, fallback_fn, include_general=0):
    """Load prebuilt S0-1 specs from build/s1_specs/<prefix>_*.pkl if present, else call fallback_fn()."""
    import pickle
    from net import ROOT
    d = ROOT / "build" / "s1_specs"
    if d.exists():
        cands = sorted(d.glob(f"{prefix}_*.pkl"))
        for f in cands:
            try:
                obj = pickle.loads(f.read_bytes())
                sps = obj["specs"] if isinstance(obj, dict) and "specs" in obj else obj
                causes = [s for s in sps if not s["s1"].get("general") and s.get("twin") is None]
                twins = [s for s in sps if not s["s1"].get("general") and s.get("twin") is not None]
                gens = [s for s in sps if s["s1"].get("general")]
                half = n_total // 2
                if len(causes) >= half and len(twins) >= half:
                    out = causes[:half] + twins[:half]
                    if include_general > 0 and gens:
                        out += gens[:include_general]
                    return out
            except Exception:
                continue
    return fallback_fn()


def build_train_mix(n_s2=1024, n_s1=512, seed_s2=500_000_000, seed_s1=91_000_000):
    """Build balanced mixture of S0-2 forest/twin scenes + S0-1 crest & general scenes."""
    s2_sp = S2S.set_specs(n_s2, seed_s2, "train")
    # Make ~20% of SFN_CLEAR twins unpinned (raw find_s2 on flat) so net handles both pinned & unpinned clear fields
    clear_seen = 0
    for sp in s2_sp:
        if sp["s2"]["kind"] == "SFN_CLEAR":
            clear_seen += 1
            if clear_seen % 5 == 0:
                sp["s2"].pop("geom", None)
    s1_sp = _load_s1_cached(f"train_{seed_s1}", n_s1, lambda: S1.scenes_at(seed_s1, n_s1 // 2, "train"),
                            include_general=256)
    return s2_sp + s1_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/strategist/s0_1/final.pt")
    ap.add_argument("--out", default="weights/strategist/s0_2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-s2", type=int, default=1024)
    ap.add_argument("--n-s1", type=int, default=512)
    ap.add_argument("--n-v", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    from sim.params import load
    P = load()

    # 1. Mandatory preflight: zero-diff init + teacher conflict
    zd = verify_zero_diff_init(a.init, device=a.device, n=32, P=P)
    cf = verify_teacher_conflict(n=128, P=P)
    print(json.dumps({"preflight": {"zero_diff": zd, "teacher_conflict": cf}}), flush=True)

    # 2. Build datasets & observe once at tick 0
    tr_specs = build_train_mix(n_s2=a.n_s2, n_s1=a.n_s1)
    v_s2_specs = S2S.set_specs(a.n_v, 510_000_000, "V")
    v_s1_specs = _load_s1_cached("V_93000000", a.n_v, lambda: S1.scenes_at(93_000_000, a.n_v // 2, "V"))
    print(json.dumps({"specs_built_s": round(time.time() - t0, 1), "tr": len(tr_specs),
                      "v_s2": len(v_s2_specs), "v_s1": len(v_s1_specs)}), flush=True)

    tr_labels = [S2F.label_s2(sp, P=P) for sp in tr_specs]
    tr_obs = S2F.observe_s2(tr_specs, device=a.device, P=P, chunk=128)
    v_s2_obs = S2F.observe_s2(v_s2_specs, device=a.device, P=P, chunk=128)
    v_s1_obs = S2F.observe_s2(v_s1_specs, device=a.device, P=P, chunk=128)

    tr_w, bucket_counts = _train_weights(tr_specs, tr_labels, tr_obs)
    tr_x = SN.stack(tr_obs)
    tr_y = torch.tensor(tr_labels, dtype=torch.long)
    print(json.dumps({"data_s": round(time.time() - t0, 1), "buckets": bucket_counts}), flush=True)

    # 3. Initialize StratNet2 from S0-1 final.pt
    net, _ = S2F.StratNet2.from_s1_ckpt(a.init, device=a.device)
    head_mods = (net.s1, net.s2, net.pick, net.f1, net.f1b, net.f2)
    head_ids = {id(p) for m in head_mods for p in m.parameters()} | {id(net.keep_bias)}
    head_params = [p for p in net.parameters() if p.requires_grad and id(p) in head_ids]
    back_params = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
    params = head_params + back_params
    opt = torch.optim.AdamW([
        {"params": head_params, "lr": a.lr},
        {"params": back_params, "lr": a.lr_backbone},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.03)

    # Evaluate epoch 0 (init)
    v2_0 = eval_s2_obs(net, v_s2_specs, v_s2_obs, device=a.device, P=P)
    v1_0 = eval_s1_obs(net, v_s1_specs, v_s1_obs, device=a.device)
    print(json.dumps({"epoch": 0, "V_s2": v2_0, "V_s1": v1_0}), flush=True)

    best = None
    M = len(tr_specs)
    gen = torch.Generator().manual_seed(a.seed)
    history = []

    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(M, generator=gen)
        loss_sum = 0.0
        n_mb = 0
        for i in range(0, M, a.batch):
            idx = perm[i:i + a.batch]
            xb = {k: v[idx].to(a.device) for k, v in tr_x.items()}
            yb = tr_y[idx].to(a.device)
            wb = tr_w[idx].to(a.device)
            if float(wb.sum().item()) <= 0.0:
                continue
            logits = net(xb)
            ce = F.cross_entropy(logits, yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp(min=1e-9)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            loss_sum += float(loss.item())
            n_mb += 1
        sched.step()

        v2 = eval_s2_obs(net, v_s2_specs, v_s2_obs, device=a.device, P=P)
        v1 = eval_s1_obs(net, v_s1_specs, v_s1_obs, device=a.device)
        ok = dual_gate_passes(v2, v1)
        q_max = max(
            v2["QUIET_IGN"]["share"] if v2["QUIET_IGN"]["share"] is not None else 1.0,
            v2["QUIET_MELEE"]["share"] if v2["QUIET_MELEE"]["share"] is not None else 1.0,
            v2["QUIET_CLEAR"]["share"] if v2["QUIET_CLEAR"]["share"] is not None else 1.0,
            v1["QUIET"]["share"] if v1["QUIET"]["share"] is not None else 1.0,
        )
        score = 0.5 * ((v2["MAKES"]["share"] or 0.0) + (v1["B1"]["share"] or 0.0)) - 2.0 * q_max
        row = {
            "epoch": ep,
            "loss": round(loss_sum / max(n_mb, 1), 5),
            "gate": ok,
            "score": round(score, 4),
            "V_s2_makes": v2["MAKES"]["share"],
            "V_s2_avoids": v2["AVOIDS_FOREST"]["share"],
            "V_s2_q": [v2["QUIET_IGN"]["share"], v2["QUIET_MELEE"]["share"], v2["QUIET_CLEAR"]["share"]],
            "V_s1_b1": v1["B1"]["share"],
            "V_s1_q": v1["QUIET"]["share"],
        }
        history.append(row)
        if ep <= 5 or ep % 10 == 0 or (ok and (best is None or score > best["score"])):
            print(json.dumps(row), flush=True)
        if ok and (best is None or score > best["score"]):
            best = {
                "epoch": ep,
                "score": score,
                "state": copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()}),
                "V_s2": v2,
                "V_s1": v1,
            }

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if best is None:
        raise SystemExit("DUAL GATE FAILED: no epoch passed V_s2 + V_s1 gates; final.pt NOT written.")

    net.load_state_dict({k: v.to(a.device) for k, v in best["state"].items()})
    final_pt = out_dir / "final.pt"
    S2F.save_s2(final_pt, net, extra={
        "card": "s0_2",
        "parent": str(a.init),
        "parent_sha256": sha256_file(a.init),
        "epoch": best["epoch"],
        "V_s2": best["V_s2"],
        "V_s1": best["V_s1"],
    })
    fsha = sha256_file(final_pt)
    run_meta = {
        "card": "s0_2",
        "passed": True,
        "final": str(final_pt).replace("\\", "/"),
        "sha256": fsha,
        "parent": str(a.init).replace("\\", "/"),
        "parent_sha256": sha256_file(a.init),
        "best_epoch": best["epoch"],
        "preflight": {"zero_diff": zd, "teacher_conflict": cf},
        "V_s2": best["V_s2"],
        "V_s1": best["V_s1"],
        "buckets": bucket_counts,
        "wall_s": round(time.time() - t0, 1),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=1), encoding="utf-8")
    print(json.dumps({"SAVED": str(final_pt), "sha256": fsha, "best_epoch": best["epoch"],
                      "wall_s": run_meta["wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
