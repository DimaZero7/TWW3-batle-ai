"""The tactic level in GROUP mode (drill TL-1, net/drill/cards/tl_1.py; tmp/unified_stages/STAGES.md sections 3, 6):
the same TacticNet2 pointer on every row - the infantry group's rows as T0-1's, our lord's group row (tactic/side.Side
group mode) one more row of the same forward. The stored rows are imitate.NetBuffer's for both groups; a row's group is
'grp' (0 the infantry's row, 1 his; record.LORD_KEYS carries it into the batch's aux). Everything the T0-1 adapter (levels/tactic.py) does on stored rows
- rebuild, losses, logits, save, load, the map registry - is reused as it is: one loss, one head.

    specs_round(r, smoke)   (lord scenes, T0-1 scenes, general battles) of training round r: scenes_lord.set_specs at
                the card's train seeds (drills.lord.sets.train + round_step x r), T0-1's own training round
                (learn.round_specs at drills.lord.mix t01_scale / general_scale - the parent's registered ranges)
    collect_round(...)      the round: every battle in group mode (scenes_lord.ctx), the infantry rows recorded with
                TEACH labelling (imitate.NetBuffer through tactic_collect.ShardBuffer), his row with LT labelling
                (lordgrp.labels); round 1 the teachers drive (TEACH disturbed as T0-1's, LT on his row), from round 2
                half the battles the network drives every row (train.learn.net_share)
    weights(card, rows, meta)   the infantry's rows: T0-1's weights (tactic_census.weights) on them alone; his rows:
                eligible labels (masks.of) 50 / 50 ATTACK / KEEP, a class's factor capped at loss.cap; his rows carry
                drills.lord.mix.lord_mass of the round's weight; mean 1 over the weighted unit-ticks
    census_classes(card, batch, w, meta)   {pointer: T0-1's classes on the infantry rows, lord: {attack, keep}} - the
                lord's 'weighted' counts only GRADIENT-bearing labels (w > 0, eligible, >= 2 open candidates), so its
                kept share is grad / (labels - don't-care) (the old review's finding)
    v_read(card, net, ctx, cache)   V: exam_lordgrp on drills.lord.sets.V, the network at the wheel (arm N)
"""
import torch

from net.drill.levels import tactic as LT

NAME = "tactic_group"
tick_s = LT.tick_s
IMPL_FILES = LT.IMPL_FILES + ("net/drill/levels/tactic.py", "net/drill/levels/tactic_c*.py")
pad = None
remap = LT.remap
rebuild = LT.rebuild
logits = LT.logits
losses = LT.losses
batch_of = LT.batch_of
load = LT.load
sim_key = LT.sim_key
census_batch = LT.census_batch


def c():
    from net.stage0 import cfg as scfg
    return scfg()["drills"]["lord"]


def conf(card):
    import os
    x = LT.conf(card)
    if os.environ.get("TL1_CHUNK"):          # (a check's uneven chunks on CPU only - never on the card's run)
        x["chunk"] = int(os.environ["TL1_CHUNK"])
    x["pre_pass"] = False
    x["rounds_registered"] = 4
    x["key"]["lord"] = c()
    return x


def net_new(card, device):
    raise SystemExit("TL-1 fine-tunes T0-1's accepted weights: no network from zero")


def net_parent(card, path, device):
    """T0-1's accepted TacticNet2 (ckpt.restore of a tactic_v2 checkpoint only - a tactic_v3 / tactic_v4 / LordHead file
    refused: the common pointer, no new head)."""
    from net.tactic import ckpt as TK
    from net.tactic import heads as HD
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != TK.KIND2:
        raise SystemExit(f"{path}: kind {ck.get('kind')} - TL-1 trains the common pointer ({TK.KIND2}) only; "
                         "a side head's network (tactic_v4) is refused")
    net = TK.restore(path, device)[0]
    assert type(net) is HD.TacticNet2, type(net)
    return net


net_reference = net_parent


def save(path, net, opt, card, state):
    from net.tactic import ckpt as TK
    TK.save_v2(path, net, opt, list(card.level_args.get("tags", ())), **state)


def specs_round(r, smoke=0):
    from net.tactic import learn as LN
    from net.tactic import scenes_lord as SL
    from net.tactic import imitate as IM
    st, mx = c()["sets"]["train"], c()["mix"]
    n = int(mx["lord_scenes"]) if not smoke else max(8, int(smoke))
    lord = SL.set_specs(n, int(st["seed"]) + int(st["round_step"]) * int(r))
    with SL.ctx(None):
        t01, gen = LN.round_specs(r, float(mx["t01_scale"]), float(mx["general_scale"]), seeds=IM.L()["seeds"])
    # (T0-1's training generals may carry T0-1's held factions / unit - the axes TL-1 holds out too: dropped here, so
    # his row never trains on a held value; T0-1's scenes are its training draw, held values absent by construction)
    gen = [s for s in gen if not SL.has_held(s)]
    if smoke:
        t01, gen = IM._limit(t01[:smoke], 200), IM._limit(gen[:max(1, smoke // 4)], 200)
        lord = IM._limit(lord, 200)
    return lord, t01, gen


def starts_of(sp):
    from net.drill.levels import tactic_collect as TC
    if str(sp.get("recipe", "")).startswith("TL."):
        lo = sp["lord"]
        return [("tactic.lord", None, int(sp["seed"])), ("tactic.make", lo["base_recipe"], int(lo["base_seed"]))]
    return TC.starts_of(sp)


def collect_round(card, r, net, ctx, store_dir):
    from net.drill.levels import tactic_group_collect as GC
    return GC.collect_round(card, r, net, ctx, store_dir)


# ------------------------------------------------------------------ weights and census
def _lord_rows(rows):
    """[M] bool: his group's rows (the buffer's 'grp' 1)."""
    if "grp" not in rows:
        return torch.zeros(rows["b"].shape[0], dtype=torch.bool)
    return rows["grp"].long() == 1


def _sub(rows, sel):
    return {k: (v[sel] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == sel.shape[0] else v)
            for k, v in rows.items()}


def weights(card, rows, meta):
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    from net.tactic import learn as LN
    lr = _lord_rows(rows)
    M, G = rows["head"].shape[:2]
    w = torch.zeros((M, G))
    info = {}
    if bool((~lr).any()):
        wi, info_i = TS.weights(_sub(rows, ~lr), meta)
        w[~lr] = wi
        info["infantry"] = info_i
    if bool(lr.any()):
        b = TS.batch_of(_sub(rows, lr))
        m = MK.of("tactic_pointer", b)
        lab = b.teacher.long() - 1
        el = m.eligible & (b.status == 1)
        att, keep = el & (lab >= 0), el & (lab < 0)
        na, nk = int(att.sum()), int(keep.sum())
        n = na + nk
        cap = float(LN._c()["loss"]["cap"])
        fa = min(0.5 * n / max(na, 1), cap) if na else 0.0
        fk = min(0.5 * n / max(nk, 1), cap) if nk else 0.0
        wl = torch.where(att, torch.full(att.shape, fa), torch.where(keep, torch.full(att.shape, fk),
                                                                     torch.zeros(att.shape)))
        share = float(c()["mix"]["lord_mass"])
        si, sl = float(w.sum()), float(wl.sum())
        if si > 0 and sl > 0:
            wl = wl * (share / (1 - share)) * si / sl
        w[lr] = wl
        info["lord"] = {"rows": int(lr.sum()), "attack": na, "keep": nk, "factor_attack": round(fa, 4),
                        "factor_keep": round(fk, 4), "mass": share}
    n = float((w > 0).sum())
    w = w * (n / max(float(w.sum()), 1e-12))
    return w, info


def census_classes(card, batch, w, meta):
    from net.drill import census as CN
    from net.drill import masks as MK
    from net.drill.levels import tactic_census as TS
    lr = (batch.aux["grp"].long() == 1) if "grp" in batch.aux else torch.zeros(batch.M, dtype=torch.bool)
    out = {"pointer": {}, "lord": {}}
    inf = TS.classes(batch, w, False)["pointer"]
    for nm, cl in inf.items():
        s = (~lr)[:, None]
        out["pointer"][nm] = CN.Cls(*(x & s for x in cl[:4]), {k: v & s for k, v in cl.removed.items()})
    m = MK.of("tactic_pointer", batch)
    lab = batch.teacher.long() - 1
    dec = batch.status == 1
    s = lr[:, None]
    two = (batch.legal & ~batch.dont_care).sum(-1) >= 2
    for nm, x in (("attack", dec & (lab >= 0) & s), ("keep", dec & (lab < 0) & s)):
        dc = x & ~m.item
        grad = x & (w > 0) & m.eligible & two
        out["lord"][nm] = CN.Cls(x, dc, grad, grad, {"dropped_tie": dc, "zero_weight": x & ~dc & (w <= 0),
                                                       "one_candidate": x & (w > 0) & m.eligible & ~two,
                                                       "out_of_set": x & ~dc & ~m.eligible})
    return out


def census_extra(card, batch, rows, meta, w):
    return {}


def parent_masks(card):
    return LT.parent_masks(card)


# ------------------------------------------------------------------ V
def v_specs(smoke=0):
    from net.tactic import scenes_lord as SL
    st = c()["sets"]["V"]
    n, ng = (int(st["scenes"]), int(st["general"])) if not smoke else (8, 1)
    return SL.set_specs(n, int(st["seed"])), SL.general(ng, int(st["general_seed"]))


def v_key(card, a, chunk):
    import hashlib
    import json
    return hashlib.sha256(json.dumps({"V": c()["sets"]["V"], "smoke": a.smoke, "chunk": chunk},
                                     sort_keys=True).encode()).hexdigest()[:16]


def v_read(card, net, ctx, cache=None):
    from net.tactic import exam_lordgrp as EX
    st = c()["sets"]["V"]
    sc, gen = v_specs(ctx.smoke)
    chk = getattr(ctx, "check_starts_v", None)
    if chk is not None:
        chk([s for x in sc for s in starts_of(x)] + [("random.general", None, int(st["general_seed"]))])
    net.eval()
    eps = []
    for sp, scene, off in ((sc, True, 0), (gen, False, 50)):
        if not sp:
            continue
        ch = min(int(ctx.chunk), len(sp))
        res = EX.play(sp, "N", net, ctx.params, ctx.device, ch, int(st["tseed"]) + off, scene=scene)
        eps += EX.read(sp, res)[0]
    from net.tactic import lordgrp as LG
    return {"table": LG.table(eps), "n_battles": len(eps)}


def brief(v):
    t = (v or {}).get("table") or {}
    return {k: (t.get(k) or {}).get("share") for k in ("MAKES", "QUIET false", "REACHES")}
