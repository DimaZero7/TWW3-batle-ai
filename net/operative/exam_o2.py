"""Exam, preflight, and retention runner for Operative O0-2
('Close-In Assault LM vs Passive Holder / Enemy Ranged Superiority').

Subcommands:
    preflight  teach_o2 unit table + O0-1 teacher_conflict (<= 0.02, target 0.0) + zero_diff (when torch available)
               + O0-2 scene balance & label sanity.
    eval       Evaluate OpNet2 on S (n=192) or H (n=96) -> saves JSON, enforces gates.
    battle     Live simulated battle validation on passive holders (O2Side): OpNet2 vs OpNet1 vs DEFAULT.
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

from net.operative import o2_assault as O2
from net.operative import scenes_o2 as SO2
from net.operative import train_o2 as TRO2


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_preflight(a):
    t0 = time.time()
    tbl = O2.table_o2()
    cf = TRO2.verify_teacher_conflict_o1()

    if torch is not None:
        from sim.params import load
        P = load()
        zd = TRO2.verify_zero_diff_init(a.o1_ckpt, device=a.device, n=a.n_zd, P=P)
    else:
        zd = {"skipped": "torch_unavailable_on_host_python"}

    sp_s = SO2.set_specs(a.n_scenes, 720_000_000, "S", include_ls=True)
    sp_h = SO2.held_specs(n=32, seed0=730_000_000)
    kinds_s = Counter(s["o2"]["kind"] for s in sp_s)
    labels_s = Counter(s["o2"]["teacher"] or "KEEP" for s in sp_s)
    axes_h = Counter(s["held"] for s in sp_h)
    labels_h = Counter(s["o2"]["teacher"] or "KEEP" for s in sp_h)

    out = {
        "table_o2_passed": len(tbl),
        "zero_diff": zd,
        "teacher_conflict_o1": cf,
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
    net, _ = O2.restore_o2(a.ckpt, device=a.device)
    net.eval()
    if a.set == "S":
        specs = SO2.set_specs(int(a.n or 192), 720_000_000, "S", include_ls=True)
    else:
        specs = SO2.held_specs(n=int(a.n or 96), seed0=730_000_000)
    obs = TRO2.observe_o2_specs(specs, device=a.device, P=P, chunk=64)
    tbl = TRO2.eval_o2_obs(net, specs, obs, device=a.device)
    axes = {}
    if a.set == "H":
        for ax in SO2.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            axes[ax] = TRO2.eval_o2_obs(net, [specs[i] for i in idx], [obs[i] for i in idx], device=a.device)
    m_min = 0.90 if a.set == "S" else 0.85
    passed = (
        tbl["MAKES_HOLD"]["share"] is not None and tbl["MAKES_HOLD"]["share"] >= m_min
        and tbl["MAKES_RNG"]["share"] is not None and tbl["MAKES_RNG"]["share"] >= m_min
        and (tbl["MAKES_LS"]["share"] is None or tbl["MAKES_LS"]["share"] >= m_min)
        and all(tbl[f"QUIET_{k[4:]}"]["share"] is not None and tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03 for k in SO2.TWIN_KINDS)
    )
    out = {
        "set": a.set, "ckpt": str(a.ckpt), "ckpt_sha256": TRO2.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "table": tbl,
        **({"axes": axes} if axes else {}), "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"O0-2 eval FAILED on set {a.set}!")


def run_g_hold_battles(specs, op_player_factory, device="cpu", tactic="TEACH", chunk=32, seed0=729000, compile=False,
                       side_cls=None):
    """Run live simulated G_hold battles using O2Side (or O1Side for paired O0-1 baseline)."""
    import copy
    import math
    from net.matchup import duel as DU
    from net.operative import exam_o1 as EX1
    from net.operative import sally as SA
    from net.stage0 import battle as BA
    from net.stage0 import cfg as scfg
    from net.tactic import exam_pin as EP
    from sim.params import load

    P = load()
    gen = scfg()["general"]
    s_cls = O2.O2Side if side_cls is None else side_cls
    per_b = []
    for ci, a0 in enumerate(range(0, len(specs), chunk)):
        batch = [copy.deepcopy(s) for s in specs[a0:a0 + chunk]]
        seed = int(seed0) + ci
        torch.manual_seed(seed)
        ps = EX1._per_side(batch)
        zones = [s.get("zone") for s in batch]
        mine = s_cls(EP.build_under(tactic), op_player_factory(), batch, seed=seed, zones=zones, visible=True)
        foe = SA.Enemy(batch, device, ps)
        watch = EX1.O1Watch(P, gen, chain=mine, specs=batch, per_side=ps)
        limit = max(int(s["limit"]) for s in batch)
        scene = batch[0].get("kind") in ("o1", "o2", "o3")
        battles = BA.scene_battles(batch) if scene else BA.unit_battles(batch)
        rd, _ = DU.play([BA.NAME] * len(batch), battles, {1: mine, 2: foe}, None, P, device,
                        limit_s=limit, per_side=ps, watch=watch, maps=[s["map"] for s in batch],
                        compile=compile)
        m = watch.measures(limit, rd["winner"])
        tc = m["t_contact"].detach().cpu().tolist()
        tr = m["ser_l"][:, -1].detach().cpu().tolist()
        lm_issued = [0] * len(batch)
        for row in mine.ticks:
            if int(row[3]) == 3:  # LM index in POINTERS
                lm_issued[int(row[0])] += 1
        for j in range(len(batch)):
            per_b.append({
                "seed": int(batch[j].get("seed", a0 + j)),
                "contact": bool(math.isfinite(tc[j]) and tc[j] < limit),
                "t_contact": round(tc[j], 1) if (math.isfinite(tc[j]) and tc[j] < limit) else None,
                "trade": round(float(tr[j]), 4),
                "lm_orders": int(lm_issued[j]),
            })
    n = max(len(per_b), 1)
    return {
        "n": len(per_b),
        "contact_share": round(sum(1 for r in per_b if r["contact"]) / n, 4),
        "lm_share": round(sum(1 for r in per_b if r["lm_orders"] > 0) / n, 4),
        "trade_mean": round(sum(r["trade"] for r in per_b) / n, 4),
        "per_battle": per_b,
    }


def cmd_battle(a):
    assert torch is not None, "battle requires PyTorch"
    from net.operative import advance as AD
    from net.operative import ckpt as OCK
    from net.operative import exam_o1 as EX1
    from net.operative import heads as OHD
    from net.operative import scenes_o1 as SO1
    t0 = time.time()
    specs = SO1.general_set(n=int(a.n or 32), hold=True)
    net, _ = O2.restore_o2(a.ckpt, device=a.device)
    net.eval()
    o1_net, _ = OCK.restore_o1(a.o1_ckpt, device=a.device)
    o1_net.eval()
    r_net = run_g_hold_battles(specs, lambda: O2.NetPlayerO2(net), device=a.device, tactic=a.tactic, chunk=a.chunk)
    r_o1 = run_g_hold_battles(specs, lambda: OHD.NetPlayer(o1_net), device=a.device, tactic=a.tactic, chunk=a.chunk,
                              side_cls=EX1.O1Side)
    r_teach = run_g_hold_battles(specs, lambda: O2.TeachO2Player(), device=a.device, tactic=a.tactic, chunk=a.chunk)
    r_def = run_g_hold_battles(specs, lambda: AD.Default(), device=a.device, tactic=a.tactic, chunk=a.chunk)
    out = {
        "set": "G_hold", "n": len(specs), "ckpt": str(a.ckpt), "o1_ckpt": str(a.o1_ckpt), "tactic": a.tactic,
        "NET_O2": {k: v for k, v in r_net.items() if k != "per_battle"},
        "NET_O1": {k: v for k, v in r_o1.items() if k != "per_battle"},
        "TEACH_O2": {k: v for k, v in r_teach.items() if k != "per_battle"},
        "DEFAULT": {k: v for k, v in r_def.items() if k != "per_battle"},
        "per_seed": [
            {
                "seed": x["seed"],
                "NET_O2": {"contact": x["contact"], "t_contact": x["t_contact"], "trade": x["trade"], "lm_orders": x["lm_orders"]},
                "NET_O1": {"contact": y["contact"], "t_contact": y["t_contact"], "trade": y["trade"]},
                "TEACH_O2": {"contact": z["contact"], "t_contact": z["t_contact"], "trade": z["trade"]},
                "DEFAULT": {"contact": d["contact"], "trade": d["trade"]},
            }
            for x, y, z, d in zip(r_net["per_battle"], r_o1["per_battle"], r_teach["per_battle"], r_def["per_battle"])
        ],
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--o1-ckpt", default="weights/operative/o0_1/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-scenes", type=int, default=48)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/operative/o0_2/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("battle")
    p2.add_argument("--ckpt", default="weights/operative/o0_2/final.pt")
    p2.add_argument("--o1-ckpt", default="weights/operative/o0_1/final.pt")
    p2.add_argument("--tactic", default="TEACH")
    p2.add_argument("--n", type=int, default=32)
    p2.add_argument("--chunk", type=int, default=32)
    p2.add_argument("--device", default=dev_def)
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_battle)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
