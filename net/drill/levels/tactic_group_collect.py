"""Drill TL-1's collection in group mode (levels/tactic_group.py): tactic_collect.tactic_round's draw and recorder, both
groups' rows in ONE shard buffer (tactic_collect.ShardBuffer: a row's group in 'grp', 0 the infantry, 1 his; thinning
counted per group; his picks from his own driver's output, View.driver_out).

    LRecord(driver, hook)   tags.Record of his group (tactic/side.Side group_player): the driver's output to the level,
                LT asked on the same view (stateless) and his tick's T by lordgrp.labels (ties dropped; T0-1's bands,
                kinds and trivial thinning are the infantry's rules - none on his row), the buffer's hook; .labels his
                attack labels (b, sec, slot, target)
    collect_round(card, r, net, ctx, store_dir) -> (Store, stats)   (levels/tactic_group module doc); the rebuild check
                on both groups' rows (teacher- and network-driven); the realised starts checked once a chunk
"""
import copy
import random
import time
from types import SimpleNamespace

from net.drill.levels import tactic_collect as TC
from net.drill.store import Store
from net.tactic import tags as TGS


class LRecord(TGS.Record):
    def __init__(self, driver, hook=None):
        from net.tactic import lordgrp as LG
        super().__init__(driver, LG.LT(), hook=hook)

    def __call__(self, v):
        from net.tactic import lordgrp as LG
        out = self.main(v)
        lab = out if self.main is self.lab else self.lab(v)
        T = LG.labels(v, lab)
        if self.hook is not None:
            v.driver_out = out
            self.hook(v, lab, T)
        now = int(round(float(v.now)))
        for r, g in T["attack"].nonzero().tolist():
            self.labels.append({"b": int(v.idx[r]), "sec": now, "slot": int(v.fx.my[r, g]),
                                "target": int(lab["target"][r, g]), "dropped": bool(T["dropped"][r, g])})
        return out

    @property
    def last(self):
        return getattr(self.main, "last", None)


def collect_round(card, r, net, ctx, store_dir):
    from net.drill.levels import tactic_group as TG
    from net.stage0 import battle as BA
    from net.tactic import exam_pin as EP
    from net.tactic import imitate as IM
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.tactic import scenes_lord as SL
    c = IM.L()
    lt_st = TG.c()["sets"]["train"]
    lord, t01, gen = TG.specs_round(r, ctx.smoke)
    if ctx.no_general:
        gen = []
    store = store_dir if isinstance(store_dir, Store) else Store(store_dir, ctx.run_key, r + 1)
    buf = TC.ShardBuffer(store, side=False, check=0)
    # (the rebuild check per group and driver: the infantry's rows take the buffer's own budget, his rows a budget of
    # their own - review 8: the shared eight could pass on infantry alone; his slot map is where the parked drill broke)
    rchk = {}

    def hook_of(grp, who):
        h = buf.hook(who == "N")
        key = (grp, who)

        def f(v, lab, T):
            if grp == 0:
                c0 = buf.checked
                h(v, lab, T)
                rchk[key] = rchk.get(key, 0) + buf.checked - c0
                return
            saved, c0 = buf.check, buf.checked
            buf.check = 1 if (rchk.get(key, 0) < 4 and v.inp is not None) else 0
            try:
                h(v, lab, T)
            finally:
                rchk[key] = rchk.get(key, 0) + buf.checked - c0
                buf.check = saved
        return f
    rnd = random.Random(int(lt_st["tseed"]) * 1000 + r)
    dc = c["disturb"]
    stats = {"battles_teacher": 0, "battles_net": 0, "disturbed": 0, "rebuild_checked": 0}
    n_chk = [0]
    if ctx.check_starts is not None and gen:
        n_chk[0] += ctx.check_starts([("random.general", None, int(c["seeds"]["general"]) + r)])
    parts = [("lord_scene", lord, True, 0), ("scene", t01, True, 30), ("general", gen, False, 60)]
    for kind, sp, scene, off in parts:
        if not sp:
            continue
        if r == 0 and not ctx.smoke:
            sp_t, sp_n = sp, []
        else:
            cut = int(round(len(sp) * (1.0 - float(c["net_share"]))))
            perm = list(range(len(sp)))
            rnd.shuffle(perm)
            sp_t, sp_n = [sp[i] for i in sorted(perm[:cut])], [sp[i] for i in sorted(perm[cut:])]
        dis = set(rnd.sample(range(len(sp_t)), int(round(float(dc["share"]) * len(sp_t))))) if sp_t else set()
        plans = {i: {"kind": rnd.choice(("send", "hold")), "left": rnd.randint(*dc["events"])} for i in dis}
        dseed = rnd.randrange(1 << 30)
        for who, spx in (("T", sp_t), ("N", sp_n)):
            if not spx:
                continue
            ch = min(int(ctx.chunk), len(spx))
            seeds = LN._seeds(int(lt_st["tseed"]) + 100 * r + off + (25 if who == "N" else 0), len(spx), ch)
            order = sorted(range(len(spx)), key=lambda i: int(spx[i]["limit"]))
            chunks = [order[i:i + ch] for i in range(0, len(order), ch)]
            state, gp = [0], [None]
            net.eval()

            def make(spx=spx, who=who, seeds=seeds, chunks=chunks, state=state, gp=gp):
                ii = chunks[state[0]]
                if ctx.check_starts is not None:
                    n_chk[0] += ctx.check_starts([("torch.chunk", None, int(seeds[state[0]]))]
                                                 + [s for i in ii for s in TG.starts_of(spx[i])])
                state[0] += 1
                if who == "T":
                    inf = IM.Disturb(EP.build_under("TEACH"),
                                     {j: copy.deepcopy(plans[i]) for j, i in enumerate(ii) if i in plans and spx is sp_t},
                                     dseed + ii[0])
                    ld = LG.LT()
                else:
                    inf, ld = PN.NetPlayer(net, greedy=True), PN.NetPlayer(net, greedy=True)
                main = TC.Seen(inf)
                buf.seen = main
                rec = TGS.Record(main, EP.build_under("TEACH"), hook=hook_of(0, who))
                gp[0] = LRecord(ld, hook=hook_of(1, who))
                if state[0] == 1:                     # (the first chunk: the input built - the rebuild check)
                    rec.needs_input = gp[0].needs_input = True
                    buf.check = 8
                return rec
            t0 = time.time()
            buf.part = f"{kind}_{'teacher' if who == 'T' else 'net'}"
            with SL.ctx(None):
                EP.run_player("N", spx, seeds, ch, SimpleNamespace(device=ctx.device, sim=getattr(ctx, "sim", "")),
                              ctx.params, make=make, on_chunk=lambda ii, w, s, spx=spx, who=who:
                              buf.flush(ii, spx, kind, who == "N", dis if who == "T" else ()),
                              full=True, by_limit=True, group_player=lambda gp=gp: gp[0],
                              **({"battles": BA.scene_battles, "enemy": BA.SceneEnemy} if scene else {}))
            stats["battles_teacher" if who == "T" else "battles_net"] += len(spx)
            ctx.log({"collect": kind, "round": r + 1, "who": who, "battles": len(spx),
                     "group_ticks_total": sum(s["rows"] for s in store.manifest["shards"]),
                     "min": round((time.time() - t0) / 60, 1)})
        stats["disturbed"] += len(dis)
    stats.update(starts_checked=n_chk[0], rebuild_checked=buf.checked, rebuild_max_diff=buf.check_max,
                 rebuild_by_group={f"grp{g}_{w}": n for (g, w), n in sorted(rchk.items())},
                 done_rows={k: list(v) for k, v in buf.done_stats.items()}, NK=list(buf.NK) if buf.NK else None)
    if buf.checked == 0:
        raise RuntimeError("the rebuild check made 0 comparisons")
    drivers = {w for (_, w) in rchk}
    short = [f"grp{g}_{w}" for g in (0, 1) for w in drivers if rchk.get((g, w), 0) < 1]
    if short:
        raise RuntimeError(f"the rebuild check made no comparison for {short} (each group and driver needs its own)")
    if buf.check_max > 1e-3:
        raise RuntimeError(f"the rebuilt input differs from the level's: {buf.check_max}")
    return store, stats
