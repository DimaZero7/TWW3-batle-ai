"""Drill TL-1's exam play (the card net/drill/cards/tl_1.py; reads net/tactic/lordgrp.py): scenes of
net/tactic/scenes_lord.py (and the stage's general battles) in group mode, my lord a group of one under the level's own
pointer, the enemy lord by ai_game's rule (scenes_lord.ctx).

    arm(name, net) -> (infantry, lord)   the players of an arm, the lord's group's one through tactic/side.Side
                       group_player (its own state and random stream): 'LT' - the network's infantry, the teacher on his
                       row; 'N' - the network on both (the pointer on his row: the network under test); 'K' - the
                       network's infantry, KEEP on his row (the control); the exam's own check arms on his row:
                       'NEAR' (nearest open legal enemy once something is bound - must fail trap 1 and MAKES' target),
                       'EAGER' (nearest open legal enemy at the first free tick - must fail QUIET kind a), 'K' (must
                       fail MAKES and trap 1)
    play(specs, arm, net, ...) -> [per battle {ticks, sec, t_contact, hp_series, hp_series_lords}]
    read(specs, res)   lordgrp.episode per battle + lordgrp.table
    python -m net.tactic.exam_lordgrp --set S --arm LT [--n 128] [--ckpt W] [--part i --parts n] --out F.json
        sets: S (cause scenes, scenes_lord.set_specs at sets.S), H (held axes), traps, V, probe_train, probe_held, G
"""
import argparse
import json
import time
from types import SimpleNamespace

import torch

from net.tactic import lordgrp as LG


def is_lord_row(v):
    """The view is his group's (side.Side group mode: View.grp 1)."""
    g = getattr(v, "grp", None)
    return g is not None and g.numel() > 0 and bool((g == 1).all())


def arm(name, net):
    from net.tactic import pin as PN
    lord = {"N": lambda: PN.NetPlayer(net, greedy=True), "LT": LG.LT, "K": PN.Keep, "NEAR": LG.Near,
            "EAGER": LG.Eager}[name]()
    return PN.NetPlayer(net, greedy=True), lord


def play(specs, arm_name, net, P, device="cpu", chunk=64, seed0=0, scene=True, held=None, lord_hp=None):
    """(module doc) lord_hp {spec index: share} (the low-health trap)."""
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN
    from net.tactic import scenes_lord as SL
    res = {}
    order = sorted(range(len(specs)), key=lambda i: int(specs[i]["limit"]))
    chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
    seeds = LN._seeds(int(seed0), len(specs), chunk)

    def keep(ii, watch, side):
        lt = torch.cat(watch.lticks, 0) if watch.lticks else torch.zeros((0, len(LG.TICK_COLS)))
        ls = torch.stack(watch.lsec, 0) if watch.lsec else None
        ser = torch.stack(watch.series, 1).cpu()
        si = torch.stack(watch.series_in, 1).cpu()
        for j, i in enumerate(ii):
            res[i] = {"ticks": lt[lt[:, 0] == j], "sec": None if ls is None else ls[:, j], "hp_series": ser[j],
                      "hp_series_lords": si[j], "t_contact": float(watch.t_contact[j])}
    state = [0]

    def wcls(*a, **k):
        ii = chunks[min(state[0], len(chunks)) - 1]
        hp = {j: lord_hp[i] for j, i in enumerate(ii) if lord_hp and i in lord_hp}
        k.pop("ii", None)
        return LG.Watch(hp)(*a, **k)

    pl = [None]

    def make():
        state[0] += 1
        pl[0] = arm(arm_name, net)
        return pl[0][0]
    with SL.ctx(held):
        EP.run_player("N", specs, seeds, chunk, SimpleNamespace(device=device, sim=""), P, make=make, on_chunk=keep,
                      watch_cls=wcls, full=True, by_limit=True, group_player=lambda: pl[0][1],
                      **({"battles": BA.scene_battles, "enemy": BA.SceneEnemy} if scene else {}))
    return [res[i] for i in range(len(specs))]


def read(specs, res):
    eps = [LG.episode(r["ticks"], r["sec"], s) for r, s in zip(res, specs)]
    return eps, LG.table(eps)


def trade(r, after=300.0):
    """(lords out, lords in) at contact + after and at the end (None when the series does not reach it)."""
    import math
    from net.stage0 import watch as W
    S = W.PinWatch.SERIES_S
    o, i = r["hp_series"], r["hp_series_lords"]
    tc = r["t_contact"]
    end = (float(o[-1]), float(i[-1]))
    if tc is None or math.isnan(tc):
        return None, None, *end
    k = int((tc + after) // S)
    if k >= o.shape[0]:
        return None, None, *end
    return float(o[k]), float(i[k]), *end


def specs_of(name, n=None, smoke=0):
    """(specs, scene, held per spec, lord_hp) of a set (module doc)."""
    from net.tactic import scenes_lord as SL
    st = LG.c()["sets"]
    if name in ("S", "V", "probe_train", "probe_held"):
        x = st[name]
        sp = SL.set_specs(int(n or x["scenes"]), int(x["seed"]), None)
        if name == "V" and not n:
            sp += SL.general(int(x["general"]), int(x["general_seed"]))
        return sp, True, None
    if name == "H":
        x = st["H"]
        out = []
        for j, ax in enumerate(x["axes"]):
            out += SL.set_specs(int(n or x["scenes"]), int(x["seed"]) + 1_000_00 * j, ax)
        return out, True, None
    if name == "G":
        # (HARM: the stage's general battles, the trained sizes + the held ones; a battle's spec carries its index)
        x = st["G"]
        sp = SL.general(int(n or x["n"]), int(x["seed"])) + SL.general(int(x["n_held"]) if not n else max(1, n // 4),
                                                                       int(x["held_seed"]), held=True)
        for i, s in enumerate(sp):
            s["recipe"], s["seed"] = "G", i
        return sp, False, None
    if name == "traps":
        x = st["traps"]
        out, hp = [], {}
        m = int(n or x["n"])
        for j, tr in enumerate((1, 19, 11, 8, "hp")):
            for i in range(m):
                s = int(x["seed"]) + 10000 * j + i
                if tr == "hp":
                    sp = SL.pair("LB", s)[0]
                    sp["lord"]["trap"] = "hp"
                    sp["recipe"] = "TL.Thp"
                    hp[len(out)] = 0.30
                else:
                    sp, _ = SL.trap(tr, s)
                out.append(sp)
        return out, True, hp
    raise KeyError(name)


def harm(cand, parent):
    """HARM (the card): paired by battle (the same spec index of the same set and seeds) candidate - parent trade at
    contact + 300 s and at the end, lords out and in -> {window: {mean, two_errors, n}, verdict} (<= -0.02 fail)."""
    import math

    def eps(fs, who):
        out, meta = {}, set()
        if not fs:
            raise SystemExit(f"HARM: no {who} file")
        for f in fs:
            J = json.load(open(f, encoding="utf-8"))
            if J.get("set") != "G" or J.get("arm") != "N":
                raise SystemExit(f"HARM: {f} is set {J.get('set')} arm {J.get('arm')} - set G, arm N required")
            meta.add((J.get("n_set"), J.get("parts"), J.get("chunk"), J.get("tseed"), J.get("limit")))
            for i, e in zip(J["ids"], J["episodes"]):
                if i in out:
                    raise SystemExit(f"HARM: battle {i} twice in the {who} files")
                out[i] = e["trade"]
        if len(meta) != 1:
            raise SystemExit(f"HARM: the {who} files differ in (set size, parts, chunk, torch seed, limit): {meta}")
        m = meta.pop()
        if m[0] is not None and sorted(out) != list(range(int(m[0]))):
            raise SystemExit(f"HARM: the {who} files cover {len(out)} of {m[0]} battles")
        return out, m
    (a, ma), (b, mb) = eps(cand, "candidate"), eps(parent, "parent")
    if ma != mb or sorted(a) != sorted(b):
        raise SystemExit(f"HARM: candidate and parent not paired: {ma} vs {mb}, {len(a)} vs {len(b)} battles")
    res = {"pairs": len(a), "set": {"n": ma[0], "parts": ma[1], "chunk": ma[2], "tseed": ma[3]}}
    for j, nm in enumerate(("+300 lords out", "+300 lords in", "end lords out", "end lords in")):
        d = [a[i][j] - b[i][j] for i in a if i in b and a[i][j] is not None and b[i][j] is not None]
        n = len(d)
        m = sum(d) / n if n else None
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1)) if n else None
        res[nm] = {"mean": None if m is None else round(m, 4),
                   "two_errors": None if sd is None else round(2 * sd / math.sqrt(max(n, 1)), 4), "n": n}
    worst = min(res[k]["mean"] for k in ("+300 lords in", "end lords in") if res[k]["mean"] is not None)
    res["verdict"] = "fail" if worst <= -0.02 else ("known harm" if worst < 0 else "pass")
    res["caveat"] = "the simulator's lord strike is not settled (2.42 bodies a swing in lanes vs 1.29 in whole battles)"
    return res


def holds(cand, parent):
    """HOLDS (the card): two net.drill.reexam reads of T0-1 (reexam.json), the candidate's and the parent's, on the same
    seeds, n, chunks, lord mode group and buttons off -> {B1, quiet: {cand, parent, drop}, verdict}: B1 drop >= 0.10
    fail, 0.05-0.10 'replay more', < 0.05 pass; quiet's rise judged the same way at 0.02 / 0.01 (the reexam's own
    tolerance 0.02 for false moves)."""
    A, B = (json.load(open(f, encoding="utf-8")) for f in (cand, parent))
    same = ("seeds", "n", "chunk", "lords", "sim_key")
    bad = [k for k in same if A.get(k) != B.get(k)]
    if bad or A["lords"].get("mode") != "group" or A["lords"].get("buttons") != "off":
        raise SystemExit(f"HOLDS: not paired - differ in {bad}, lords {A.get('lords')} / {B.get('lords')}")
    if A.get("ckpt") in (None, "") or A.get("ckpt") == B.get("ckpt"):
        raise SystemExit(f"HOLDS: the candidate's read has ckpt {A.get('ckpt')} (parent {B.get('ckpt')})")
    la, lb = A["drills"]["T0-1"]["lines"], B["drills"]["T0-1"]["lines"]
    d_b1 = lb["B1"]["p"] - la["B1"]["p"]
    d_q = la["quiet"]["p"] - lb["quiet"]["p"]
    v1 = "fail" if d_b1 >= 0.10 else ("replay more" if d_b1 >= 0.05 else "pass")
    vq = "fail" if d_q >= 0.02 else ("replay more" if d_q >= 0.01 else "pass")
    order = ("pass", "replay more", "fail")
    return {"B1": {"cand": la["B1"]["p"], "parent": lb["B1"]["p"], "drop": round(d_b1, 4), "verdict": v1},
            "quiet": {"cand": la["quiet"]["p"], "parent": lb["quiet"]["p"], "rise": round(d_q, 5), "verdict": vq},
            "verdict": max(v1, vq, key=order.index)}


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("harm", "holds"):
        hp = argparse.ArgumentParser()
        hp.add_argument("--cand", nargs="+", required=True)
        hp.add_argument("--parent", nargs="+", required=True)
        h = hp.parse_args(argv[1:])
        if argv[0] == "holds" and (len(h.cand) != 1 or len(h.parent) != 1):
            raise SystemExit("holds: one reexam.json each")
        r = harm(h.cand, h.parent) if argv[0] == "harm" else holds(h.cand[0], h.parent[0])
        print(json.dumps(r, indent=1))
        return r
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--arm", required=True, choices=("N", "LT", "K", "NEAR", "EAGER"))
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--ckpt", default="weights/tactic/attack1/final.pt")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    from sim.params import load
    from net.tactic import ckpt as TK
    P = load()
    net = TK.restore(a.ckpt, a.device)[0].eval()
    specs, scene, hp = specs_of(a.set, a.n or None)
    ids = list(range(len(specs)))[a.part::a.parts]
    sp = [specs[i] for i in ids]
    if a.limit:
        for s in sp:
            s["limit"] = min(int(s["limit"]), a.limit)
    hp2 = {j: hp[i] for j, i in enumerate(ids) if hp and i in hp}
    t0 = time.time()
    st = LG.c()["sets"].get(a.set, {})
    if a.set == "H":
        # (one play per held value of the behaviour axis enemy_lord: its scenes are drawn and played with him holding)
        res = [None] * len(sp)
        for hv in (None, "enemy_lord"):
            jj = [j for j, s in enumerate(sp) if (s.get("held") == "enemy_lord") == (hv is not None)]
            if jj:
                r = play([sp[j] for j in jj], a.arm, net, P, a.device, a.chunk, int(st.get("tseed", 0)) + a.part, held=hv)
                for j, x in zip(jj, r):
                    res[j] = x
    elif a.set == "V":
        # (V as the training adapter plays it: its scenes through the scene builder, its generals as general battles)
        res = [None] * len(sp)
        for is_sc, off in ((True, 0), (False, 50)):
            jj = [j for j, s in enumerate(sp) if str(s.get("recipe", "")).startswith("TL.") == is_sc]
            if jj:
                r = play([sp[j] for j in jj], a.arm, net, P, a.device, a.chunk, int(st.get("tseed", 0)) + off + a.part,
                         scene=is_sc)
                for j, x in zip(jj, r):
                    res[j] = x
    else:
        res = play(sp, a.arm, net, P, a.device, a.chunk, int(st.get("tseed", 0)) + a.part, scene=scene, lord_hp=hp2)
    eps, tab = read(sp, res)
    for e, r in zip(eps, res):
        e["trade"] = trade(r)
    out = {"set": a.set, "arm": a.arm, "ckpt": a.ckpt, "n": len(sp), "ids": ids, "wall_s": round(time.time() - t0, 1),
           "n_set": len(specs), "parts": a.parts, "chunk": a.chunk, "tseed": int(st.get("tseed", 0)),
           "limit": a.limit, "table": tab, "episodes": eps}
    open(a.out, "w", encoding="utf-8").write(json.dumps(out, default=str))
    print(json.dumps({"set": a.set, "arm": a.arm, "n": len(sp), "wall_s": out["wall_s"],
                      **{k: tab[k] for k in ("MAKES", "QUIET false", "REACHES", "ORDERS a minute", "picks")}}),
          flush=True)


if __name__ == "__main__":
    main()
