"""Unified exam & baseline runner for Stage 3B (T0-4: Infantry Screen Fast Flankers Approaching Allied Shooters).

    python -m net.tactic.exam_stage3b --set S3B --arm T04 --n 128 --chunk 64 --device cuda --out tmp/neon_fast/s3b_S3B_T04.json
    python -m net.tactic.exam_stage3b --set S3B --arm N --ckpt weights/tactic/s3a/final.pt --n 128 --chunk 64 --device cuda --out tmp/neon_fast/s3b_S3B_parent.json
    python -m net.tactic.exam_stage3b --set H3B --arm N --ckpt ... --chunk 64 --device cuda --out ...
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from net.tactic import scenes_stage3b as S3BS
from net.tactic import stage3b as S3B


def arm(name, net):
    """Returns (infantry_player, lord_player, ranged_player)."""
    from net.tactic import pin as PN
    inf = {
        "T04": S3B.TEACH_S3B,
        "N": lambda: PN.NetPlayer(net, greedy=True),
        "K": PN.Keep,
    }[name]()
    lord = PN.NetPlayer(net, greedy=True) if net is not None else PN.Keep()
    ranged = PN.NetPlayer(net, greedy=True) if net is not None else PN.Keep()
    return inf, lord, ranged


def play(specs, arm_name, net, P, device="cpu", chunk=64, seed0=9000, scene=True):
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN

    res = {}
    order = sorted(range(len(specs)), key=lambda i: int(specs[i]["limit"]))
    chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
    seeds = LN._seeds(int(seed0), len(specs), chunk)

    def keep(ii, watch, side):
        st = torch.cat(watch.iticks, 0) if watch.iticks else torch.zeros((0, len(S3B.TICK_COLS)))
        ser = torch.stack(watch.series, 1).cpu()
        ac_sim = watch.ammo_charge_sim if watch.ammo_charge_sim is not None else torch.zeros(len(ii), dtype=torch.long)
        for j, i in enumerate(ii):
            sl_b = [
                (t, m[j], r[j], g[j], mn[j], sp[j], hs[j], xs[j], zs[j])
                for (t, m, r, g, mn, sp, hs, xs, zs) in watch.sec_log
            ]
            res[i] = {
                "ticks": st[st[:, 0] == j],
                "sec_log": sl_b,
                "hp_series": ser[j],
                "t_contact": float(watch.t_contact[j]),
                "sim_ammo_charge": int(ac_sim[j].item()) if j < ac_sim.numel() else 0,
            }

    pl = [None]

    def wcls(P_, gcfg, chain=None, **kw):
        kw.pop("ii", None)
        return S3B.T04Watch(P_, gcfg, chain=chain, **kw)

    def make():
        pl[0] = arm(arm_name, net)
        return pl[0][0]

    with S3BS.ctx():
        EP.run_player(
            "N", specs, seeds, chunk, SimpleNamespace(device=device, sim=""), P,
            make=make, on_chunk=keep, watch_cls=wcls, full=True, by_limit=True,
            group_player=lambda: (pl[0][1], pl[0][2]),
            **({"battles": BA.scene_battles, "enemy": BA.SceneEnemy} if scene else {"battles": BA.scene_battles}),
        )
    return [res[i] for i in range(len(specs))]


def read(specs, res):
    eps = [
        S3B.episode(r["ticks"], r["sec_log"], s, sim_ammo_charge=r.get("sim_ammo_charge", 0))
        for r, s in zip(res, specs)
    ]
    return eps, S3B.table(eps)


def specs_of(name, n=None):
    if name == "S3B":
        cnt = int(n or 128)
        S3BS.assert_seed_range("S3B", 410_000_000, cnt)
        return S3BS.set_specs(cnt, 410_000_000), True
    if name == "V3B":
        cnt = int(n or 64)
        S3BS.assert_seed_range("V3B", 405_000_000, cnt)
        return S3BS.set_specs(cnt, 405_000_000), True
    if name == "H3B":
        per = int(n or 32)
        out = []
        for j, ax in enumerate(S3BS.HELD_AXES):
            s0 = 420_000_000 + 100_000 * j
            S3BS.assert_seed_range("H3B", s0, per)
            out += S3BS.set_specs(per, s0, held=ax)
        return out, True
    raise KeyError(name)


def by_axis(eps):
    axes = sorted({e["held"] for e in eps if e.get("held")})
    return {ax: S3B.table([e for e in eps if e.get("held") == ax]) for ax in axes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=("S3B", "V3B", "H3B"))
    ap.add_argument("--arm", required=True, choices=("T04", "N", "K"))
    ap.add_argument("--ckpt", default="weights/tactic/s3a/final.pt")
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
    if a.set == "H3B":
        out["axes"] = by_axis(eps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {
        "set": a.set, "arm": a.arm, "wall_s": dt,
        "MAKES_SCREEN": tbl["MAKES_SCREEN"],
        "EXECUTES": tbl["EXECUTES"],
        "QUIET_TWINS": tbl["QUIET_TWINS"],
        "QUIET_ALL": tbl["QUIET_ALL"],
        "DOUBLE_PILE": tbl["DOUBLE_PILE"],
        "AMMO_CHARGE": tbl["AMMO_CHARGE"],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
