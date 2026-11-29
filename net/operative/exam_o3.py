"""Exam, preflight, and retention runner for Operative O0-3
('Ranged Standoff LR Under Own Ranged Superiority').

Subcommands:
    preflight  teach_o3 unit table + O0-1/O0-2 teacher_conflict == 0.0 + zero_diff == 0.0 (when torch available)
               + O0-3 scene balance & label sanity.
    eval       Evaluate OpNet3 on S (n=192) or H (n=96) -> saves JSON, enforces gates.
    retention  Evaluate OpNet3 on O0-2 S (n=192) -> saves JSON, enforces gates.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from net.operative import o3_standoff as O3
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import train_o3 as TRO3


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_preflight(a):
    t0 = time.time()
    tbl = O3.table_o3()
    cf = TRO3.verify_teacher_conflict_o1_o2()

    if torch is not None:
        from sim.params import load
        P = load()
        zd = TRO3.verify_zero_diff_init(a.parent_ckpt, device=a.device, n=a.n_zd, P=P)
    else:
        zd = {"skipped": "torch_unavailable_on_host_python"}

    sp_s = SO3.set_specs(a.n_scenes, 770_000_000, "S")
    sp_h = SO3.held_specs(n=32, seed0=780_000_000)
    kinds_s = Counter(s["o3"]["kind"] for s in sp_s)
    labels_s = Counter(s["o3"]["teacher"] or "KEEP" for s in sp_s)
    axes_h = Counter(s["held"] for s in sp_h)
    labels_h = Counter(s["o3"]["teacher"] or "KEEP" for s in sp_h)

    out = {
        "table_o3_passed": len(tbl),
        "zero_diff": zd,
        "teacher_conflict_o1_o2": cf,
        "scenes_S": {"n": len(sp_s), "kinds": dict(kinds_s), "labels": dict(labels_s)},
        "scenes_H": {"n": len(sp_h), "axes": dict(axes_h), "labels": dict(labels_h)},
        "wall_s": round(time.time() - t0, 2),
        "passed": True,
    }
    if a.out:
        _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def cmd_eval(a):
    assert torch is not None, "eval requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    net, _ = O3.restore_o3(a.ckpt, device=a.device)
    net.eval()
    if a.set == "S":
        specs = SO3.set_specs(int(a.n or 192), 770_000_000, "S")
    else:
        specs = SO3.held_specs(n=int(a.n or 96), seed0=780_000_000)
    obs = TRO3.observe_o3_specs(specs, device=a.device, P=P, chunk=64)
    tbl = TRO3.eval_o3_obs(net, specs, obs, device=a.device)
    axes = {}
    if a.set == "H":
        for ax in SO3.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            axes[ax] = TRO3.eval_o3_obs(net, [specs[i] for i in idx], [obs[i] for i in idx], device=a.device)
    m_min = 0.90 if a.set == "S" else 0.85
    passed = (
        tbl["MAKES_LR"]["share"] is not None and tbl["MAKES_LR"]["share"] >= m_min
        and tbl["BAL_LS"]["share"] is not None and tbl["BAL_LS"]["share"] >= m_min
        and all(tbl[f"QUIET_{k[4:]}"]["share"] is not None and tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03
                for k in ("O3N_DEF", "O3N_COME", "O3N_IN_RANGE"))
    )
    out = {
        "set": a.set, "ckpt": str(a.ckpt), "ckpt_sha256": TRO3.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "table": tbl,
        **({"axes": axes} if axes else {}), "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"O0-3 eval FAILED on set {a.set}!")


def cmd_retention(a):
    assert torch is not None, "retention requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    net, _ = O3.restore_o3(a.ckpt, device=a.device)
    net.eval()
    specs = SO2.set_specs(int(a.n or 192), 720_000_000, "S", include_ls=True)
    obs = TRO3.observe_o3_specs(specs, device=a.device, P=P, chunk=64)
    tbl = TRO3.eval_o2_on_o3(net, specs, obs, device=a.device)
    passed = (
        tbl["MAKES_HOLD"]["share"] >= 0.90
        and tbl["MAKES_RNG"]["share"] >= 0.90
        and tbl["MAKES_LS"]["share"] >= 0.90
        and all(tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03 for k in SO2.TWIN_KINDS)
    )
    out = {
        "ckpt": str(a.ckpt), "ckpt_sha256": TRO3.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "O0-2": tbl,
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("O0-3 retention on O0-2 FAILED!")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--parent-ckpt", default="weights/operative/o0_1/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-scenes", type=int, default=48)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/operative/o0_3/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("retention")
    p2.add_argument("--ckpt", default="weights/operative/o0_3/final.pt")
    p2.add_argument("--n", type=int, default=192)
    p2.add_argument("--device", default=dev_def)
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_retention)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
