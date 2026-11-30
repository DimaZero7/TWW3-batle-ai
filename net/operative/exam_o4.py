"""Exam, preflight, retention, and live paired battle runner for Operative O0-4
('Outranged Counter-Advance Under Unanswered Long-Range Fire').

Subcommands:
    preflight  table_o4 unit table + O0-1/O0-2/O0-3 teacher_conflict == 0.0 + exact zero_diff == 0.0
               + disjoint train/held long-range pool verification + 0 geometry-vs-label mismatches on train/V/S/H.
    eval       Evaluate OpNet4 on S (n=240) or H (n=96) -> saves JSON, enforces gates.
    retention  Evaluate OpNet4 on O0-3 S (n=192) AND O0-2 S (n=192) -> saves JSON, enforces gates.
    battle     Paired real battles: defending Empire mixed army vs camping Skaven WLC + Jezzails,
               comparing O0-4 (O4Side) vs O0-3 v3 (O3Side).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

try:
    import torch
    try:
        torch._inductor.config.max_fusion_size = 16
    except Exception:
        pass
except ImportError:
    torch = None

from net.operative import exam_o3 as EX3
from net.operative import o3_standoff as O3
from net.operative import o4_outranged as O4
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import scenes_o4 as SO4
from net.operative import train_o4 as TRO4


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_preflight(a):
    t0 = time.time()
    tbl = O4.table_o4()
    cf = TRO4.verify_teacher_conflict_o1_o2_o3()

    if torch is None and not getattr(a, "no_torch_ok", False):
        fail_out = {
            "table_o4_passed": len(tbl),
            "teacher_conflict_o1_o2_o3": cf,
            "error": "torch_unavailable_on_host_python",
            "passed": False,
        }
        if a.out:
            _save_json(a.out, fail_out)
        print(json.dumps(fail_out, ensure_ascii=False), flush=True)
        raise SystemExit("O0-4 preflight FAILED: torch is required (pass --no-torch-ok to skip torch checks)")

    if torch is not None:
        from sim.params import load
        P = load()
        zd = TRO4.verify_zero_diff_init(a.parent_ckpt, device=a.device, n=a.n_zd, P=P)
    else:
        zd = {"skipped": "no_torch_ok"}

    sp_tr = SO4.set_specs(int(a.n_train), 860_000_000, "train")
    sp_v = SO4.set_specs(int(a.n_v), 870_000_000, "V")
    sp_s = SO4.set_specs(int(a.n_s), 880_000_000, "S")
    sp_h = SO4.held_specs(n=112, seed0=890_000_000)

    # Assert strict disjointness of long-range enemy keys between train and held (unit / range_m)
    tr_lr_keys = {k for fac in SO4.LONG_RNG_TRAIN.values() for k in fac}
    h_lr_keys = {k for fac in SO4.LONG_RNG_HELD.values() for k in fac}
    assert tr_lr_keys.isdisjoint(h_lr_keys), f"Long-range pool overlap: {tr_lr_keys & h_lr_keys}"
    tr_lr_ranges = {O3.unit_range_m(k) for k in tr_lr_keys}
    h_lr_ranges = {O3.unit_range_m(k) for k in h_lr_keys}
    assert tr_lr_ranges.isdisjoint(h_lr_ranges), f"Long-range meter overlap: {tr_lr_ranges & h_lr_ranges}"

    # Assert 0 geometry-vs-label mismatches across train, V, S, H when torch is available!
    if torch is not None:
        TRO4.observe_o4_specs(sp_tr, device=a.device, P=P, chunk=64, verify_labels=True)
        TRO4.observe_o4_specs(sp_v, device=a.device, P=P, chunk=64, verify_labels=True)
        TRO4.observe_o4_specs(sp_s, device=a.device, P=P, chunk=64, verify_labels=True)
        TRO4.observe_o4_specs(sp_h, device=a.device, P=P, chunk=64, verify_labels=True)
        geom_verify = {
            "train_n": len(sp_tr), "V_n": len(sp_v), "S_n": len(sp_s), "H_n": len(sp_h),
            "mismatches": 0, "passed": True,
        }
    else:
        geom_verify = {"skipped": "no_torch_ok"}

    kinds_s = Counter(s["o4"]["kind"] for s in sp_s)
    labels_s = Counter(s["o4"]["teacher"] or "KEEP" for s in sp_s)
    axes_h = Counter(s["held"] for s in sp_h)
    labels_h = Counter(s["o4"]["teacher"] or "KEEP" for s in sp_h)

    out = {
        "table_o4_passed": len(tbl),
        "zero_diff": zd,
        "teacher_conflict_o1_o2_o3": cf,
        "geom_label_verify": geom_verify,
        "long_range_disjoint": {
            "train_ranges_m": sorted(tr_lr_ranges),
            "held_ranges_m": sorted(h_lr_ranges),
            "passed": True,
        },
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
    net, _ = O4.restore_o4(a.ckpt, device=a.device)
    net.eval()
    if a.set == "S":
        specs = SO4.set_specs(int(a.n or 280), 880_000_000, "S")
    else:
        specs = SO4.held_specs(n=int(a.n or 112), seed0=890_000_000)
    obs, metas = TRO4.observe_o4_specs(specs, device=a.device, P=P, chunk=64, verify_labels=True, return_meta=True)
    tbl, errors = TRO4.eval_o4_obs(net, specs, obs, device=a.device, metas=metas, collect_errors=True)
    axes = {}
    if a.set == "H":
        for ax in SO4.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            axes[ax] = TRO4.eval_o4_obs(net, [specs[i] for i in idx], [obs[i] for i in idx], device=a.device)
    m_min = 0.90 if a.set == "S" else 0.85
    passed = (
        all(tbl[k]["share"] is not None and tbl[k]["share"] >= m_min for k in SO4.CAUSE_KINDS)
        and all(tbl[f"QUIET_{k[4:]}"]["share"] is not None and tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03
                for k in SO4.TWIN_KINDS)
    )
    out = {
        "set": a.set, "ckpt": str(a.ckpt), "ckpt_sha256": TRO4.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "table": tbl,
        **({"axes": axes} if axes else {}),
        "n_errors": len(errors), "errors": errors,
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"O0-4 eval FAILED on set {a.set}!")


def cmd_retention(a):
    assert torch is not None, "retention requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    net, _ = O4.restore_o4(a.ckpt, device=a.device)
    net.eval()

    sp3 = SO3.set_specs(int(a.n or 192), 770_000_000, "S")
    obs3 = TRO4.observe_o4_specs(sp3, device=a.device, P=P, chunk=64, verify_labels=True)
    tbl3 = TRO4.eval_o3_on_o4(net, sp3, obs3, device=a.device)

    sp2 = SO2.set_specs(int(a.n or 192), 720_000_000, "S", include_ls=True)
    obs2 = TRO4.observe_o4_specs(sp2, device=a.device, P=P, chunk=64, verify_labels=False)
    tbl2 = TRO4.eval_o2_on_o4(net, sp2, obs2, device=a.device)

    ok3 = (
        tbl3["MAKES_LR"]["share"] >= 0.90
        and tbl3["BAL_LS"]["share"] >= 0.90
        and (tbl3["AMMO_EXIT"]["n"] == 0 or tbl3["AMMO_EXIT"]["share"] >= 0.90)
        and all(tbl3[f"QUIET_{k[4:]}"]["share"] <= 0.03 for k in SO3.QUIET_TWIN_KINDS)
    )
    ok2 = (
        tbl2["MAKES_HOLD"]["share"] >= 0.90
        and tbl2["MAKES_RNG"]["share"] >= 0.90
        and tbl2["MAKES_LS"]["share"] >= 0.90
        and all(tbl2[f"QUIET_{k[4:]}"]["share"] <= 0.03 for k in SO2.TWIN_KINDS)
    )
    passed = ok3 and ok2
    out = {
        "ckpt": str(a.ckpt), "ckpt_sha256": TRO4.sha256_file(a.ckpt),
        "n_o3": len(sp3), "n_o2": len(sp2),
        "passed": bool(passed), "passed_o3": bool(ok3), "passed_o2": bool(ok2),
        "O0-3": tbl3, "O0-2": tbl2,
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("O0-4 retention on O0-3 / O0-2 FAILED!")


def cmd_battle(a):
    assert torch is not None, "battle requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    specs = SO4.battle_eval_specs(n=int(a.n), seed0=885_000_000)

    if a.ckpt == "TEACH":
        o4_player = O4.TeachO4Player()
    else:
        if not a.ckpt or not Path(a.ckpt).is_file():
            raise FileNotFoundError(f"O0-4 checkpoint not found: {a.ckpt!r}")
        o4_net, _ = O4.restore_o4(a.ckpt, device=a.device)
        o4_player = O4.NetPlayerO4(o4_net)

    if a.o3_ckpt == "TEACH":
        o3_player = O3.TeachO3Player()
    else:
        if not a.o3_ckpt or not Path(a.o3_ckpt).is_file():
            raise FileNotFoundError(f"O0-3 checkpoint not found: {a.o3_ckpt!r}")
        o3_net, _ = O3.restore_o3(a.o3_ckpt, device=a.device)
        o3_player = O3.NetPlayerO3(o3_net)

    tac_ckpt = None if (not a.tactic_ckpt or a.tactic_ckpt == "KEEP") else a.tactic_ckpt
    if tac_ckpt is not None and not Path(tac_ckpt).is_file():
        raise FileNotFoundError(f"Tactic checkpoint not found: {tac_ckpt!r}")

    r_o4 = EX3._run_o3_battles(
        specs,
        lambda tp, part: O4.O4Side(tp, o4_player, part, seed=a.seed, lord_script="group", ranged_group=True),
        tac_ckpt, a.device, P, chunk=a.chunk,
    )
    r_o3 = EX3._run_o3_battles(
        specs,
        lambda tp, part: O3.O3Side(tp, o3_player, part, seed=a.seed, lord_script="group", ranged_group=True),
        tac_ckpt, a.device, P, chunk=a.chunk,
    )

    def _agg(rows):
        n = max(len(rows), 1)
        fvs = [r["first_volley_s"] for r in rows if r["first_volley_s"] is not None]
        return {
            "n": len(rows),
            "hp_trade": round(sum(r["hp_trade"] for r in rows) / n, 4),
            "shooters_with_target": round(sum(r["shooters_with_target"] for r in rows) / n, 4),
            "volley_share": round(len(fvs) / n, 4),
            "first_volley_s": round(sum(fvs) / len(fvs), 1) if fvs else None,
            "contact_share": round(sum(1 for r in rows if r["contact"]) / n, 4),
            "timeout_share": round(sum(1 for r in rows if r["timeout"]) / n, 4),
            "lr_share": round(sum(1 for r in rows if r["n_lr"] > 0) / n, 4),
            "ls_share": round(sum(1 for r in rows if r["n_ls"] > 0) / n, 4),
            "lm_share": round(sum(1 for r in rows if r["n_lm"] > 0) / n, 4),
            "adv_share": round(sum(1 for r in rows if (r["n_lr"] + r["n_ls"] + r["n_lm"]) > 0) / n, 4),
        }

    o4_agg = _agg(r_o4)
    o3_agg = _agg(r_o3)
    diffs = [a_r["hp_trade"] - b_r["hp_trade"] for a_r, b_r in zip(r_o4, r_o3)]
    min_adv = float(getattr(a, "min_adv_share", 0.85))
    passed = bool(o4_agg["adv_share"] >= min_adv)
    out = {
        "n": len(specs),
        "passed": passed,
        "min_adv_share": min_adv,
        "o4_player": getattr(o4_player, "name", "O4"),
        "o3_player": getattr(o3_player, "name", "O3"),
        "o4": o4_agg,
        "o3": o3_agg,
        "paired_diff_vs_o3": round(sum(diffs) / max(len(diffs), 1), 4),
        "per_seed": [{"seed": a_r["seed"], "o4": a_r, "o3": b_r, "diff": round(d, 4)}
                     for a_r, b_r, d in zip(r_o4, r_o3, diffs)],
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(
            f"O0-4 battle FAILED: o4 adv_share={o4_agg['adv_share']} < {min_adv} (lr_share={o4_agg['lr_share']})"
        )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--parent-ckpt", default="weights/operative/o0_3_v3/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-train", type=int, default=280)
    p0.add_argument("--n-v", type=int, default=280)
    p0.add_argument("--n-s", type=int, default=280)
    p0.add_argument("--no-torch-ok", action="store_true")
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/operative/o0_4/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("retention")
    p2.add_argument("--ckpt", default="weights/operative/o0_4/final.pt")
    p2.add_argument("--n", type=int, default=192)
    p2.add_argument("--device", default=dev_def)
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_retention)

    p3 = sub.add_parser("battle")
    p3.add_argument("--ckpt", default="weights/operative/o0_4/final.pt")
    p3.add_argument("--o3-ckpt", default="weights/operative/o0_3_v3/final.pt")
    p3.add_argument("--tactic-ckpt", default="weights/tactic/s3a/final.pt")
    p3.add_argument("--n", type=int, default=16)
    p3.add_argument("--min-adv-share", type=float, default=0.85)
    p3.add_argument("--chunk", type=int, default=32)
    p3.add_argument("--seed", type=int, default=8804)
    p3.add_argument("--device", default=dev_def)
    p3.add_argument("--out", required=True)
    p3.set_defaults(fn=cmd_battle)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
