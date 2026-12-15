"""Exam, preflight, retention, and real-battle validation runner for Strategist S0-2
('Shooters Avoid Forest unless ignore_trees').

Subcommands:
    preflight  Zero-diff init test (<= 1e-6) + teach_s2 vs crest.teach conflict check on S0-1 (<= 2%).
    eval       Evaluate StratNet2 on S (n=128) or H (n=96) -> saves JSON, enforces gates.
    retention  Evaluate StratNet2 vs StratNet1 on S0-1 taught set (n=128) -> saves JSON, enforces S0-1 gates.
    battle     Real simulated battle validation (n=64 paired forest-zone battles using weights/tactic/s3a/final.pt
               in 3-group mode): StratNet2 vs KEEP -> paired HP trade diff & shooter kills/shots -> saves JSON.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from net.strategist import crest as CR
from net.strategist import exam_s1 as EX1
from net.strategist import s1_net as SN
from net.strategist import s1_scenes as S1
from net.strategist import s2_forest as S2F
from net.strategist import s2_scenes as S2S
from net.strategist import train_s2 as TR2


def _paired_stat(xs):
    n = len(xs)
    if n == 0:
        return {"mean": None, "err": None, "lo": None, "hi": None, "n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1)) if n > 1 else 0.0
    err = 2.0 * sd / math.sqrt(n)
    return {
        "mean": round(m, 4),
        "err": round(err, 4),
        "lo": round(m - err, 4),
        "hi": round(m + err, 4),
        "n": int(n),
    }


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ 1. preflight

def cmd_preflight(a):
    from sim.params import load
    P = load()
    zd = TR2.verify_zero_diff_init(a.s1_ckpt, device=a.device, n=a.n_zd, P=P)
    cf = TR2.verify_teacher_conflict(n=a.n_conflict, P=P)
    out = {"zero_diff": zd, "teacher_conflict": cf, "passed": True}
    if a.out:
        _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


# ------------------------------------------------------------------ 2. eval S & H

def cmd_eval(a):
    from sim.params import load
    P = load()
    t0 = time.time()
    net, ck = S2F.restore_s2(a.ckpt, device=a.device)
    net.eval()

    if a.set == "S":
        n = int(a.n or 128)
        specs = S2S.set_specs(n, 520_000_000, "S")
    elif a.set == "H":
        n = int(a.n or 96)
        specs = S2S.held_specs(n=n, seed0=530_000_000)
    else:
        raise KeyError(a.set)

    obs = S2F.observe_s2(specs, device=a.device, P=P, chunk=128)
    tbl = TR2.eval_s2_obs(net, specs, obs, device=a.device, P=P)

    axes = {}
    if a.set == "H":
        for ax in S2S.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            sub_sp = [specs[i] for i in idx]
            sub_ob = [obs[i] for i in idx]
            axes[ax] = TR2.eval_s2_obs(net, sub_sp, sub_ob, device=a.device, P=P)
            if ax == "captured":
                axes[ax]["maps"] = {
                    mp: sum(1 for sp in sub_sp if sp["map"] == mp)
                    for mp in S2S.CAPTURED_MAPS
                }

    makes_min = 0.90 if a.set == "S" else 0.85
    passed = (
        tbl["MAKES"]["share"] is not None and tbl["MAKES"]["share"] >= makes_min
        and tbl["QUIET_IGN"]["share"] is not None and tbl["QUIET_IGN"]["share"] <= 0.03
        and tbl["QUIET_MELEE"]["share"] is not None and tbl["QUIET_MELEE"]["share"] <= 0.03
        and tbl["QUIET_CLEAR"]["share"] is not None and tbl["QUIET_CLEAR"]["share"] <= 0.03
    )

    out = {
        "set": a.set,
        "ckpt": str(a.ckpt),
        "ckpt_sha256": TR2.sha256_file(a.ckpt),
        "n": len(specs),
        "gates": {"MAKES_min": makes_min, "QUIET_max": 0.03},
        "passed": bool(passed),
        "table": tbl,
        **({"axes": axes} if axes else {}),
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"S0-2 eval FAILED on set {a.set}!")


# ------------------------------------------------------------------ 3. retention of S0-1

def cmd_retention(a):
    from sim.params import load
    P = load()
    t0 = time.time()
    n = int(a.n or 128)
    specs = S1.scenes_at(EX1.SEEDS["taught"], n // 2, "taught")

    s1_net, _ = SN.restore(a.s1_ckpt, device=a.device)
    s2_net, _ = S2F.restore_s2(a.s2_ckpt, device=a.device)
    s1_net.eval()
    s2_net.eval()

    obs1 = SN.observe(specs, device=a.device, P=P, chunk=128)
    obs2 = S2F.observe_s2(specs, device=a.device, P=P, chunk=128)

    m1 = TR2.eval_s1_obs(s1_net, specs, obs1, device=a.device)
    m2 = TR2.eval_s1_obs(s2_net, specs, obs2, device=a.device)

    p1 = SN.choose(s1_net, obs1, device=a.device)
    p2 = SN.choose(s2_net, obs2, device=a.device)
    agree_all = sum(int(x == y) for x, y in zip(p1, p2)) / max(len(specs), 1)
    cause_idx = [i for i, sp in enumerate(specs) if S1.label(sp) > 0]
    twin_idx = [i for i, sp in enumerate(specs) if S1.label(sp) == 0]
    agree_cause = sum(int(p1[i] == p2[i]) for i in cause_idx) / max(len(cause_idx), 1)
    agree_twin = sum(int(p1[i] == p2[i]) for i in twin_idx) / max(len(twin_idx), 1)

    passed = (
        m2["B1"]["share"] is not None and m2["B1"]["share"] >= 0.85
        and m2["QUIET"]["share"] is not None and m2["QUIET"]["share"] <= 0.03
    )

    out = {
        "set": "S0-1_taught",
        "n": len(specs),
        "s1_ckpt": str(a.s1_ckpt),
        "s2_ckpt": str(a.s2_ckpt),
        "s2_sha256": TR2.sha256_file(a.s2_ckpt),
        "StratNet1": m1,
        "StratNet2": m2,
        "agreement": {
            "all": round(agree_all, 4),
            "cause": round(agree_cause, 4),
            "twin": round(agree_twin, 4),
        },
        "gates": {"B1_min": 0.85, "QUIET_max": 0.03},
        "passed": bool(passed),
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("S0-1 retention FAILED!")


# ------------------------------------------------------------------ 4. real simulated battle validation (n=64)

def _arm_battle_specs(specs, k_choices, limit_s=360):
    """Build battle-ready specs for BA.scene_battles + 3-group TacticSide (weights/tactic/s3a/final.pt)."""
    from net.tactic import zfit
    out = []
    for sp, k in zip(specs, k_choices):
        s = copy.deepcopy(sp)
        fd = S2F.found_s2(s)
        ln = fd["cands"][k - 1] if (k > 0 and k - 1 < len(fd["cands"])) else fd["centre"]
        pts_m = CR.places(ln, len(s["mine"]))
        s["places_mine"] = pts_m
        s["limit"] = int(limit_s)
        # Fit infantry group 0 zone on melee units (fallback to all units if none)
        mel_pts = [p[:2] for p, uk in zip(pts_m, s["mine"]) if not S2F.is_missile_inf(uk)]
        z_pts = mel_pts if mel_pts else [p[:2] for p in pts_m]
        zn = zfit.zone_for(z_pts, float(ln["b"]))
        s["zone"] = None if zn is None else {kk: (float(v) if isinstance(v, float) else v) for kk, v in zn.items()}
        # Lords: side 1 in lord-group post (20 m behind line), side 2 parked 150 m behind
        s["lords"] = {
            1: CR.lord_place(pts_m, float(ln["b"]), s["mine_zone"], back=20.0),
            2: CR.lord_place(s["places_theirs"], float(s["enemy_zone"]["b"]), s["enemy_zone"], back=150.0),
        }
        s["worn"] = {"mine": [None] * len(s["mine"]), "theirs": [None] * len(s["theirs"])}
        out.append(s)
    return out


def _play_forest_arm(specs, k_choices, tactic_net, P, device="cuda", chunk=64, seed0=529000, limit_s=360):
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN
    from net.tactic import pin as PN
    from net.tactic import scenes_shoot as SHS
    from net.tactic import shootgrp as SHG

    b_specs = _arm_battle_specs(specs, k_choices, limit_s=limit_s)
    S2F.register_maps([s["map"] for s in b_specs])
    seeds = LN._seeds(int(seed0), len(b_specs), chunk)
    res = {}

    def keep(ii, watch, side):
        u = watch.st.u
        lord = watch.lord
        hp_tr = W.hp_trade(u, lord).detach().cpu()
        own_rng = (u["side"] == 1) & ~lord & (u["range"] > 0) & ~u["ign_trees"]
        kills = u["k"].detach().cpu()
        shots = (u["ammo0"] - u["a"]).clamp(min=0.0).detach().cpu()
        hp_end = u["hp"].detach().cpu()
        own_rng_cpu = own_rng.detach().cpu()
        own_all_cpu = ((u["side"] == 1) & ~lord).detach().cpu()
        foe_all_cpu = ((u["side"] == 2) & ~lord).detach().cpu()
        for j, i in enumerate(ii):
            rm = own_rng_cpu[j]
            om = own_all_cpu[j]
            fm = foe_all_cpu[j]
            res[i] = {
                "hp_trade": float(hp_tr[j].item()),
                "shooter_kills": float(kills[j][rm].sum().item()),
                "shooter_shots": float(shots[j][rm].sum().item()),
                "shooter_hp_end": float(hp_end[j][rm].mean().item()) if bool(rm.any()) else 0.0,
                "own_kills": float(kills[j][om].sum().item()),
                "enemy_kills": float(kills[j][fm].sum().item()),
                "k_choice": int(k_choices[i]),
            }

    pl = [None]

    def make():
        inf = PN.NetPlayer(tactic_net, greedy=True)
        lord_p = PN.NetPlayer(tactic_net, greedy=True)
        rng_p = PN.NetPlayer(tactic_net, greedy=True)
        pl[0] = (inf, lord_p, rng_p)
        return inf

    with SHS.ctx():
        EP.run_player(
            "N", b_specs, seeds, chunk, SimpleNamespace(device=device, sim=""), P,
            make=make, on_chunk=keep, watch_cls=W.PinWatch, full=True, by_limit=False,
            group_player=lambda: (pl[0][1], pl[0][2]),
            battles=BA.scene_battles,
        )
    return [res[i] for i in range(len(b_specs))]


def cmd_battle(a):
    from net.tactic import ckpt as TK
    from sim.params import load
    P = load()
    t0 = time.time()
    n = int(a.n or 64)
    specs = S2S.battle_eval_specs(n=n, seed0=525_000_000)

    s2_net, _ = S2F.restore_s2(a.s2_ckpt, device=a.device)
    s2_net.eval()
    obs = S2F.observe_s2(specs, device=a.device, P=P, chunk=64)
    k_net = SN.choose(s2_net, obs, device=a.device)
    k_keep = [0] * len(specs)

    tactic_net = TK.restore(a.tactic, a.device)[0]
    tactic_net.eval()

    res_net = _play_forest_arm(specs, k_net, tactic_net, P, device=a.device, chunk=a.chunk, limit_s=a.limit)
    res_keep = _play_forest_arm(specs, k_keep, tactic_net, P, device=a.device, chunk=a.chunk, limit_s=a.limit)

    d_trade = [rn["hp_trade"] - rk["hp_trade"] for rn, rk in zip(res_net, res_keep)]
    d_kills = [rn["shooter_kills"] - rk["shooter_kills"] for rn, rk in zip(res_net, res_keep)]
    d_shots = [rn["shooter_shots"] - rk["shooter_shots"] for rn, rk in zip(res_net, res_keep)]
    moved = sum(1 for k in k_net if k > 0)

    out = {
        "n": len(specs),
        "s2_ckpt": str(a.s2_ckpt),
        "s2_sha256": TR2.sha256_file(a.s2_ckpt),
        "tactic_ckpt": str(a.tactic),
        "tactic_mode": "3-group (infantry + lord + ranged)",
        "limit_s": int(a.limit),
        "moved_out_of_forest": {"count": moved, "share": round(moved / max(len(specs), 1), 4)},
        "hp_trade": {
            "NET": _paired_stat([r["hp_trade"] for r in res_net]),
            "KEEP": _paired_stat([r["hp_trade"] for r in res_keep]),
            "paired_diff": _paired_stat(d_trade),
        },
        "shooter_kills": {
            "NET": _paired_stat([r["shooter_kills"] for r in res_net]),
            "KEEP": _paired_stat([r["shooter_kills"] for r in res_keep]),
            "paired_diff": _paired_stat(d_kills),
        },
        "shooter_shots": {
            "NET": _paired_stat([r["shooter_shots"] for r in res_net]),
            "KEEP": _paired_stat([r["shooter_shots"] for r in res_keep]),
            "paired_diff": _paired_stat(d_shots),
        },
        "own_kills": {
            "NET": _paired_stat([r["own_kills"] for r in res_net]),
            "KEEP": _paired_stat([r["own_kills"] for r in res_keep]),
        },
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("preflight")
    p0.add_argument("--s1-ckpt", default="weights/strategist/s0_1/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-conflict", type=int, default=128)
    p0.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/strategist/s0_2/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("retention")
    p2.add_argument("--s1-ckpt", default="weights/strategist/s0_1/final.pt")
    p2.add_argument("--s2-ckpt", default="weights/strategist/s0_2/final.pt")
    p2.add_argument("--n", type=int, default=128)
    p2.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_retention)

    p3 = sub.add_parser("battle")
    p3.add_argument("--s2-ckpt", default="weights/strategist/s0_2/final.pt")
    p3.add_argument("--tactic", default="weights/tactic/s3a/final.pt")
    p3.add_argument("--n", type=int, default=64)
    p3.add_argument("--chunk", type=int, default=64)
    p3.add_argument("--limit", type=int, default=360)
    p3.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p3.add_argument("--out", required=True)
    p3.set_defaults(fn=cmd_battle)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
