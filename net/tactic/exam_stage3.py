"""Unified exam & baseline runner for Stage 3A (TS-3 Counter-Battery + TS-4 Approaching Fast Threat).

    python -m net.tactic.exam_stage3 --set S3 --arm SR3 --n 128 --chunk 64 --device cuda --out tmp/neon_fast/s3a_S3_SR3.json
    python -m net.tactic.exam_stage3 --set S3 --arm N --ckpt weights/tactic/ts_1/final.pt --n 128 --chunk 64 --device cuda --out tmp/neon_fast/s3a_S3_parent.json
    python -m net.tactic.exam_stage3 --set H3 --arm N --ckpt ... --chunk 64 --device cuda --out ...
    python -m net.tactic.exam_stage3 --set G3 --arm N --ckpt ... --n 64 --chunk 64 --device cuda --out ...
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from net.tactic import scenes_stage3 as S3S
from net.tactic import stage3 as S3


def arm(name, net):
    """Returns (infantry_player, lord_player, ranged_player)."""
    from net.tactic import pin as PN
    inf = PN.NetPlayer(net, greedy=True) if net is not None else PN.Keep()
    lord = PN.NetPlayer(net, greedy=True) if net is not None else PN.Keep()
    ranged = {
        "N": lambda: PN.NetPlayer(net, greedy=True),
        "SR3": S3.SR3,
        "K": PN.Keep,
    }[name]()
    return inf, lord, ranged


def play(specs, arm_name, net, P, device="cpu", chunk=64, seed0=8000, scene=True):
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN
    res = {}
    order = sorted(range(len(specs)), key=lambda i: int(specs[i]["limit"]))
    chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
    seeds = LN._seeds(int(seed0), len(specs), chunk)

    def keep(ii, watch, side):
        st = torch.cat(watch.sticks, 0) if watch.sticks else torch.zeros((0, len(S3.TICK_COLS)))
        ser = torch.stack(watch.series, 1).cpu()
        ac_sim = watch.ammo_charge_sim if watch.ammo_charge_sim is not None else torch.zeros(len(ii), dtype=torch.long)
        for j, i in enumerate(ii):
            ss_b = [(t, am[j], fi[j], ml[j], tg[j], aim[j]) for (t, am, fi, ml, tg, aim) in watch.shot_sec]
            res[i] = {
                "ticks": st[st[:, 0] == j],
                "shot_sec": ss_b,
                "hp_series": ser[j],
                "t_contact": float(watch.t_contact[j]),
                "actual_seed": watch.actual_seeds.get(j),
                "sim_ammo_charge": int(ac_sim[j].item()) if j < ac_sim.numel() else 0,
            }

    state = [0]
    pl = [None]

    def wcls(P_, gcfg, chain=None, **kw):
        ii = chunks[min(state[0], len(chunks)) - 1]
        seed_orders = {}
        for j, i in enumerate(ii):
            so = (specs[i].get("shoot") or {}).get("seed_order")
            if so is not None:
                seed_orders[j] = (int(so[0]), int(so[1]))
        kw.pop("ii", None)
        return S3.Stage3Watch(P_, gcfg, chain=chain, seed_orders=seed_orders, **kw)

    def make():
        state[0] += 1
        pl[0] = arm(arm_name, net)
        return pl[0][0]

    with S3S.ctx():
        EP.run_player(
            "N", specs, seeds, chunk, SimpleNamespace(device=device, sim=""), P,
            make=make, on_chunk=keep, watch_cls=wcls, full=True, by_limit=True,
            group_player=lambda: (pl[0][1], pl[0][2]),
            **({"battles": BA.scene_battles, "enemy": BA.SceneEnemy} if scene else {"battles": BA.scene_battles}),
        )
    return [res[i] for i in range(len(specs))]


def read(specs, res):
    eps = [
        S3.episode(r["ticks"], r["shot_sec"], s,
                   actual_seed=r.get("actual_seed"), sim_ammo_charge=r.get("sim_ammo_charge", 0))
        for r, s in zip(res, specs)
    ]
    return eps, S3.table(eps)


def specs_of(name, n=None):
    if name == "S3":
        cnt = int(n or 128)
        S3S.assert_seed_range("S", 310_000_000, cnt)
        return S3S.set_specs(cnt, 310_000_000), True
    if name == "V3":
        cnt = int(n or 96)
        S3S.assert_seed_range("V", 305_000_000, cnt)
        return S3S.set_specs(cnt, 305_000_000), True
    if name == "H3":
        per = int(n or 36)
        out = []
        for j, ax in enumerate(S3S.HELD_AXES):
            s0 = 320_000_000 + 100_000 * j
            S3S.assert_seed_range("H", s0, per)
            out += S3S.set_specs(per, s0, held=ax)
        return out, True
    if name == "G3":
        cnt = int(n or 64)
        S3S.assert_seed_range("G3", 330_000_000, cnt)
        return S3S.general_s3_specs(cnt, 330_000_000, held=False), False
    raise KeyError(name)


def by_axis(eps):
    axes = sorted({e["held"] for e in eps if e.get("held")})
    out = {}
    for ax in axes:
        sub = [e for e in eps if e.get("held") == ax]
        out[ax] = S3.table(sub)
    return out


def trade_summary(res):
    vals = [float(r["hp_series"][-1]) for r in res]
    n = len(vals)
    m = sum(vals) / n if n else 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / max(n - 1, 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "err": round(2 * sd / math.sqrt(max(n, 1)), 4), "n": n, "per_battle": vals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=("S3", "V3", "H3", "G3"))
    ap.add_argument("--arm", required=True, choices=("SR3", "N", "K"))
    ap.add_argument("--ckpt", default="weights/tactic/ts_1/final.pt")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sim.params import load
    from net.tactic import ckpt as TK
    P = load()
    net = TK.restore(a.ckpt, a.device)[0] if a.ckpt else None
    if net is not None:
        net.eval()
    specs, scene = specs_of(a.set, a.n or None)
    t0 = time.time()
    res = play(specs, a.arm, net, P, device=a.device, chunk=a.chunk, scene=scene)
    eps, tbl = read(specs, res)
    dt = round(time.time() - t0, 1)
    out = {
        "set": a.set, "arm": a.arm, "ckpt": a.ckpt, "n": len(specs), "wall_s": dt,
        "table": tbl,
    }
    if a.set == "H3":
        out["axes"] = by_axis(eps)
    if a.set == "G3":
        out["trade"] = trade_summary(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {
        "set": a.set, "arm": a.arm, "wall_s": dt,
        "MAKES_CB_ART": tbl["MAKES_CB_ART"],
        "MAKES_CB_RNG": tbl["MAKES_CB_RNG"],
        "MAKES_FAST": tbl["MAKES_FAST"],
        "EXECUTES": tbl["EXECUTES"],
        "QUIET_TWINS": tbl["QUIET_TWINS"],
        "QUIET_CB": tbl["QUIET_CB"],
        "QUIET_FAST": tbl["QUIET_FAST"],
        "AMMO_CHARGE": tbl["AMMO_CHARGE"],
    }
    if a.set == "G3":
        summary["trade"] = {k: out["trade"][k] for k in ("mean", "err", "n")}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
