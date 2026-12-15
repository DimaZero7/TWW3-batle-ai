"""Fast O0-4b trainer ('Robust Battery Outranged + Endgame Ranged-Only Breakout + LM Kite-Reissue').

Initializes from weights/operative/o0_4/final.pt (NEVER overwrites accepted checkpoints!), saves to a new
folder weights/operative/o0_4b/final.pt, and trains on:
  - Full O0-4 (2048) + O0-3 (1536) + O0-2 (1536) retention scenes (strictly enforcing all QUAD_GATE retention!)
  - New O0-4b mid-battle & endgame scenes (1600 train / 240 val) covering:
      * O4B_CAMP_LR       : mid-battle sec=90..360s, front enemy at gap=-30..+120m while rear battery (260..480m)
                            outranges our shooters (d_battery=175..340m) -> LR
      * O4B_EG_LM         : post-contact endgame sec=180..650s, stray own unit causing gap=-210..+80m,
                            enemy_ranged_share_all >= 0.65 (Jezzails/WLC/Slingers/Crossbows) -> LM
      * O4B_EG_KITE_LM    : endgame sec=210..680s, stale LM (age>=30s), enemy ranged kited >60m away -> LM
      * O4B_LATE_LR_ART   : sec=120..480s, ptr='LR', age>=20s, gap<=140m, enemy artillery >=280m -> LM
      * O4BN_LATE_QUIET   : strict late-game quiet twins (sec=120..650s: enemy closing, empty ammo,
                            fresh LM, melee active, or short-range pre-contact) -> KEEP

Usage:
    python -m net.operative.train_o4b --init weights/operative/o0_4/final.pt --out weights/operative/o0_4b --device cuda
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import o4_outranged as O4
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import scenes_o4 as SO4
from net.operative import train_o4 as TRO4

O4B_CAUSE_KINDS = ("O4B_CAMP_LR", "O4B_EG_LM", "O4B_EG_KITE_LM", "O4B_LATE_LR_ART")
O4B_TWIN_KINDS = ("O4BN_LATE_COME", "O4BN_LATE_EMPTY_AMMO", "O4BN_LATE_FRESH_LM", "O4BN_LATE_MELEE")


def make_o4b_specs(n, seed0, split):
    """Build n balanced O0-4b mid-battle & endgame specs (50% causes, 50% late-game quiet twins)."""
    from net.stage0 import cfg as scfg

    assert n % 2 == 0
    sc = scfg()
    out = []
    half = n // 2
    for i in range(half):
        for is_cause, kinds in ((True, O4B_CAUSE_KINDS), (False, O4B_TWIN_KINDS)):
            kd = kinds[i % len(kinds)]
            sd = int(seed0) + i * 2 + (0 if is_cause else 1)
            rnd = random.Random(sd * 37 + 19)
            f1 = rnd.choice(("emp", "skv"))
            f2 = "skv" if f1 == "emp" else "emp"
            mp = "flat"
            h = rnd.uniform(0.0, 360.0)
            hb = (h + 180.0) % 360.0
            fwd = (math.sin(math.radians(h)), math.cos(math.radians(h)))
            rgt = (math.cos(math.radians(h)), -math.sin(math.radians(h)))

            n_inf = rnd.randint(4, 6)
            n_sh = rnd.randint(3, 5)
            own_inf = [rnd.choice(SO2.MELEE_TRAIN[f1]) for _ in range(n_inf)]
            own_sh = [rnd.choice(SO4.SHORT_RNG_TRAIN[f1]) for _ in range(n_sh)]
            mine = own_inf + own_sh

            had_contact = False
            melee = False
            empty_en_ammo = False
            empty_own_ammo = False
            e_close = 0.0
            ptr = "deploy"
            born = 0.0
            kite_shift = 0.0
            stray_fwd = 0.0

            if kd == "O4B_CAMP_LR":
                sec = float(rnd.choice((90, 120, 150, 180, 210, 240, 300, 360)))
                n_em = rnd.randint(3, 5)
                n_eb = rnd.randint(2, 3)
                en_m = [rnd.choice(SO2.MELEE_TRAIN[f2]) for _ in range(n_em)]
                en_b = [rnd.choice(SO4.LONG_RNG_TRAIN[f2]) for _ in range(n_eb)]
                theirs = en_m + en_b
                gap_front = rnd.uniform(35.0, 115.0)
                bat_back = rnd.uniform(110.0, 190.0)
                if rnd.random() < 0.35:
                    stray_fwd = rnd.uniform(90.0, 180.0)
            elif kd in ("O4B_EG_LM", "O4B_EG_KITE_LM"):
                had_contact = True
                sec = float(rnd.choice((180, 240, 300, 360, 420, 480, 540, 620)))
                n_em = rnd.choice((0, 1))
                n_er = rnd.randint(2, 4)
                en_m = [rnd.choice(SO2.MELEE_TRAIN[f2]) for _ in range(n_em)]
                en_r = [
                    rnd.choice(SO4.LONG_RNG_TRAIN[f2] if rnd.random() < 0.75 else SO4.SHORT_RNG_TRAIN[f2])
                    for _ in range(n_er)
                ]
                theirs = en_m + en_r
                gap_front = rnd.uniform(135.0, 240.0)
                bat_back = rnd.uniform(10.0, 55.0)
                if rnd.random() < 0.65:
                    stray_fwd = rnd.uniform(140.0, 260.0)
                if rnd.random() < 0.35:
                    empty_own_ammo = True
                if kd == "O4B_EG_KITE_LM":
                    ptr = "LM"
                    born = max(30.0, sec - float(rnd.choice((45, 60, 90, 120))))
                    kite_shift = rnd.uniform(75.0, 145.0)
            elif kd == "O4B_LATE_LR_ART":
                sec = float(rnd.choice((120, 165, 210, 270, 330, 420)))
                ptr = "LR"
                born = max(30.0, sec - float(rnd.choice((25, 35, 45, 60))))
                n_em = rnd.randint(3, 5)
                n_eb = rnd.randint(1, 2)
                en_m = [rnd.choice(SO2.MELEE_TRAIN[f2]) for _ in range(n_em)]
                en_b = [rnd.choice(SO4.LONG_RNG_ART_TRAIN[f2]) for _ in range(n_eb)]
                theirs = en_m + en_b
                gap_front = rnd.uniform(55.0, 115.0)
                bat_back = rnd.uniform(90.0, 160.0)
            elif kd == "O4BN_LATE_COME":
                had_contact = rnd.random() < 0.5
                sec = float(rnd.choice((120, 180, 240, 360, 480, 600)))
                n_em = rnd.randint(2, 4)
                n_eb = rnd.randint(2, 3)
                theirs = [rnd.choice(SO2.MELEE_TRAIN[f2]) for _ in range(n_em)] + [
                    rnd.choice(SO4.LONG_RNG_TRAIN[f2]) for _ in range(n_eb)
                ]
                gap_front = rnd.uniform(70.0, 180.0)
                bat_back = rnd.uniform(60.0, 140.0)
                e_close = round(rnd.uniform(1.5, 3.2), 2)
            elif kd == "O4BN_LATE_EMPTY_AMMO":
                had_contact = True
                empty_en_ammo = True
                sec = float(rnd.choice((180, 300, 420, 540)))
                n_er = rnd.randint(2, 4)
                theirs = [rnd.choice(SO4.LONG_RNG_TRAIN[f2]) for _ in range(n_er)]
                gap_front = rnd.uniform(140.0, 240.0)
                bat_back = 20.0
                if rnd.random() < 0.5:
                    stray_fwd = rnd.uniform(120.0, 220.0)
            elif kd == "O4BN_LATE_FRESH_LM":
                had_contact = True
                sec = float(rnd.choice((180, 270, 360, 480, 600)))
                ptr = "LM"
                born = sec - float(rnd.choice((5, 10, 15, 20)))
                n_er = rnd.randint(2, 4)
                theirs = [rnd.choice(SO4.LONG_RNG_TRAIN[f2]) for _ in range(n_er)]
                gap_front = rnd.uniform(65.0, 90.0)
                bat_back = 15.0
                kite_shift = 0.0
            else:  # O4BN_LATE_MELEE
                had_contact = True
                melee = True
                sec = float(rnd.choice((150, 240, 360, 480, 600)))
                n_em = rnd.randint(2, 3)
                n_eb = rnd.randint(2, 3)
                theirs = [rnd.choice(SO2.MELEE_TRAIN[f2]) for _ in range(n_em)] + [
                    rnd.choice(SO4.LONG_RNG_TRAIN[f2]) for _ in range(n_eb)
                ]
                gap_front = rnd.uniform(30.0, 80.0)
                bat_back = rnd.uniform(80.0, 150.0)

            mid_x = rnd.uniform(-90.0, 90.0)
            mid_z = rnd.uniform(-90.0, 90.0)
            inf_c = (mid_x - 0.5 * gap_front * fwd[0], mid_z - 0.5 * gap_front * fwd[1])
            sh_back = rnd.uniform(50.0, 75.0)
            sh_c = (inf_c[0] - sh_back * fwd[0], inf_c[1] - sh_back * fwd[1])
            en_c = (mid_x + 0.5 * gap_front * fwd[0], mid_z + 0.5 * gap_front * fwd[1])

            places_mine = []
            for j in range(n_inf):
                s_off = (j - 0.5 * (n_inf - 1)) * 34.0
                f_extra = stray_fwd if (j == 0 and stray_fwd > 0.0) else 0.0
                places_mine.append((
                    inf_c[0] + s_off * rgt[0] + f_extra * fwd[0],
                    inf_c[1] + s_off * rgt[1] + f_extra * fwd[1],
                    h,
                ))
            for j in range(n_sh):
                s_off = (j - 0.5 * (n_sh - 1)) * 34.0
                places_mine.append((
                    sh_c[0] + s_off * rgt[0],
                    sh_c[1] + s_off * rgt[1],
                    h,
                ))

            places_theirs = []
            n_em_cnt = sum(1 for k in theirs if not O2.is_ranged_key(k))
            m_i, r_i = 0, 0
            n_er_cnt = len(theirs) - n_em_cnt
            for k in theirs:
                if not O2.is_ranged_key(k):
                    s_off = (m_i - 0.5 * max(n_em_cnt - 1, 0)) * 34.0
                    m_i += 1
                    places_theirs.append((en_c[0] + s_off * rgt[0], en_c[1] + s_off * rgt[1], hb))
                else:
                    s_off = (r_i - 0.5 * max(n_er_cnt - 1, 0)) * 38.0
                    r_i += 1
                    places_theirs.append((
                        en_c[0] + s_off * rgt[0] + bat_back * fwd[0],
                        en_c[1] + s_off * rgt[1] + bat_back * fwd[1],
                        hb,
                    ))

            lords = {
                1: (sh_c[0] - 35.0 * fwd[0], sh_c[1] - 35.0 * fwd[1], h),
                2: (en_c[0] + (bat_back + 45.0) * fwd[0], en_c[1] + (bat_back + 45.0) * fwd[1], hb),
            }

            out.append({
                "kind": "o4b",
                "seed": sd,
                "split": split,
                "map": mp,
                "fac": {1: f1, 2: f2},
                "factions": {1: sc["factions"][f1], 2: sc["factions"][f2]},
                "mine": mine,
                "theirs": theirs,
                "places_mine": places_mine,
                "places_theirs": places_theirs,
                "lords": lords,
                "worn": {"mine": [None] * len(mine), "theirs": [None] * len(theirs)},
                "reserve": [],
                "o4b": {
                    "kind": kd,
                    "cause": is_cause,
                    "sec": sec,
                    "had_contact": had_contact,
                    "melee": melee,
                    "e_close_max": e_close,
                    "empty_enemy_ammo": empty_en_ammo,
                    "empty_own_ammo": empty_own_ammo,
                    "ptr": ptr,
                    "born": born,
                    "kite_shift": kite_shift,
                    "fwd": fwd,
                },
            })
    return out


@torch.no_grad()
def observe_o4b_specs(specs, device="cpu", P=None, chunk=64):
    """Build exact live-parity OpNet4 observations (with ranged_group=True, battery_facts, _fc_for_target,
    lm_locked_o4) and ground-truth labels from `O4.teach_o4` for O0-4b mid-battle & endgame specs."""
    from net.matchup import duel as DU
    from net.operative import cfg as op_cfg
    from net.operative import heads as HD
    from net.operative import lines as LN
    from net.stage0 import battle as BA
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG
    from net.tactic import side as TS
    from sim.params import load

    P = P or load()
    o1_c = op_cfg()["o1"]
    out_obs, out_y, out_meta = [], [], []
    I = TR.I

    for a in range(0, len(specs), chunk):
        part = specs[a:a + chunk]
        ps = max(BA.PER_SIDE, max(max(len(s["mine"]), len(s["theirs"])) for s in part) + 1)
        st, card = DU.build(BA.NAME, BA.scene_battles(part), device, P, ps, maps=[s["map"] for s in part])
        raw = TR.Seer(P).raw(st)
        u = st.u
        side_t = u["side"]
        raw[..., I["vis"]] = torch.where(side_t == 2, torch.ones_like(raw[..., I["vis"]]), raw[..., I["vis"]])

        x0, z0, b0, mine0, hide0 = TS.of_raw(raw, card, own=1)
        ranged0 = mine0 & SG.is_missile_infantry(card)
        wrap = TS.Side(PN.Keep(), device=device, ranged_group=True).start(x0, z0, b0, mine0, hide0, ranged=ranged0)
        wrap.tick(raw, card, bounds=P.map_half, now=0.0)
        lvl = LN.Level(len(part), [0] * len(part), blocked=[None] * len(part), visible=True)

        for b, sp in enumerate(part):
            d = sp["o4b"]
            mem = wrap.mine[b] & (raw[b, :, I["alive"]] > 0)
            E = (side_t[b] == 2) & ~u["lord"][b] & (u["men"][b] > 0)
            ux, uz = d["fwd"]
            if d["e_close_max"] >= 1.0:
                raw[b, E, I["vx"]] = -float(d["e_close_max"]) * ux
                raw[b, E, I["vz"]] = -float(d["e_close_max"]) * uz
                raw[b, E, I["mv"]] = 1.0
            if d["melee"]:
                raw[b, mem, I["m"]] = 1.0
                raw[b, E, I["m"]] = 1.0
            if d["empty_own_ammo"]:
                raw[b, side_t[b] == 1, I["ammo"]] = 0.0
            if d["empty_enemy_ammo"]:
                raw[b, side_t[b] == 2, I["ammo"]] = 0.0

            lvl.had_contact = [False] * len(part)
            lvl.had_contact[b] = bool(d["had_contact"])
            f = lvl.facts(wrap, raw, card, b, d["sec"])
            if f is None:
                continue
            f4_tmp = O4.enrich_facts_o4(lvl, wrap, raw, card, b, f)
            if d["ptr"] == "LM":
                zlm = f4_tmp["lm"]
                ks = float(d["kite_shift"])
                z_old = (zlm[0] - ks * ux, zlm[1] - ks * uz, zlm[2])
                lvl.order[b] = {"skill": 1, "ptr": "LM", "zone": z_old, "goal": (z_old[0], z_old[1]), "born": float(d["born"])}
            elif d["ptr"] == "LR":
                zlr = f4_tmp["lr"]
                lvl.order[b] = {"skill": 0, "ptr": "LR", "zone": zlr, "goal": (zlr[0], zlr[1]), "born": float(d["born"])}
            f4 = O4.enrich_facts_o4(lvl, wrap, raw, card, b, f)
            ord_cur = lvl.order[b]
            ptr, why = O4.teach_o4(f4, ord_cur, o1_c)
            y = O4.label_idx_o4(ptr)
            axes = HD.axes_of(raw[b:b + 1], P.map_half)
            ob = O4.observe_o4(raw[b:b + 1], card[b:b + 1], f4, ord_cur, d["sec"], axes)
            out_obs.append({k: v.detach().cpu() for k, v in ob.items()})
            out_y.append(y)
            out_meta.append({"kind": d["kind"], "cause": d["cause"], "y": y, "why": why, "sec": d["sec"]})
    return out_obs, out_y, out_meta


@torch.no_grad()
def eval_o4b(net, obs, ys, metas, device="cpu"):
    from net.operative import heads as HD
    net.eval()
    x = {k: v.to(device) for k, v in HD.stack(obs).items()}
    preds = net(x).argmax(-1).detach().cpu().tolist()
    c_hits, c_tot = 0, 0
    q_fp, q_tot = 0, 0
    by_k = {}
    for pr, y, m in zip(preds, ys, metas):
        kd = m["kind"]
        by_k.setdefault(kd, [0, 0])
        by_k[kd][1] += 1
        if m["cause"]:
            c_tot += 1
            hit = int(pr == y)
            c_hits += hit
            by_k[kd][0] += hit
        else:
            q_tot += 1
            fp = int(pr > 0)
            q_fp += fp
            by_k[kd][0] += (1 - fp)
    return {
        "cause": round(c_hits / max(c_tot, 1), 4),
        "quiet_fp": round(q_fp / max(q_tot, 1), 4),
        "by_kind": {k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(by_k.items())},
        "n_cause": c_tot,
        "n_quiet": q_tot,
    }


def main():
    from net.operative import heads as HD
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/operative/o0_4/final.pt")
    ap.add_argument("--out", default="weights/operative/o0_4b")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-o4b", type=int, default=1600)
    ap.add_argument("--n-o4", type=int, default=2048)
    ap.add_argument("--n-o3", type=int, default=1536)
    ap.add_argument("--n-o2", type=int, default=1536)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=94)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    P = load()

    tr_o4 = SO4.set_specs(a.n_o4, 860_000_000, "train")
    tr_o3 = SO3.set_specs(a.n_o3, 750_000_000, "train")
    tr_o2, _ = TRO4.filter_non_outranged_o2(SO2.set_specs(a.n_o2, 700_000_000, "train", include_ls=True))
    tr_ret = tr_o4 + tr_o3 + tr_o2
    tr_o4b_specs = make_o4b_specs(a.n_o4b, 910_000_000, "train")

    v4_specs = SO4.set_specs(280, 870_000_000, "V")
    v3_specs = SO3.set_specs(192, 760_000_000, "V")
    v2_specs, _ = TRO4.filter_non_outranged_o2(SO2.set_specs(192, 710_000_000, "V", include_ls=True))
    v4b_specs = make_o4b_specs(240, 920_000_000, "V")

    tr_ret_obs = TRO4.observe_o4_specs(tr_ret, device=a.device, P=P, chunk=64, verify_labels=False)
    tr_ret_y = [TRO4._enrich_snap_o4(sp)[4] for sp in tr_ret]
    tr_o4b_obs, tr_o4b_y, tr_o4b_meta = observe_o4b_specs(tr_o4b_specs, device=a.device, P=P, chunk=64)

    v4_obs = TRO4.observe_o4_specs(v4_specs, device=a.device, P=P, chunk=64, verify_labels=True)
    v3_obs = TRO4.observe_o4_specs(v3_specs, device=a.device, P=P, chunk=64, verify_labels=True)
    v2_obs = TRO4.observe_o4_specs(v2_specs, device=a.device, P=P, chunk=64, verify_labels=False)
    v4b_obs, v4b_y, v4b_meta = observe_o4b_specs(v4b_specs, device=a.device, P=P, chunk=64)

    # Balanced weights: 65% retention (O4+O3+O2) + 35% O0-4b mid-battle/endgame
    w_ret, _ = TRO4._train_weights(tr_ret)
    w_ret = w_ret * (0.65 / w_ret.sum().clamp(min=1e-9))
    w_4b = torch.zeros(len(tr_o4b_obs), dtype=torch.float32)
    b4b = {}
    for i, m in enumerate(tr_o4b_meta):
        b4b.setdefault((m["cause"], m["kind"]), []).append(i)
    for is_c, mass in ((True, 0.18), (False, 0.17)):
        sub = [k for k in b4b if k[0] == is_c]
        for k in sub:
            val = (mass / len(sub)) / len(b4b[k])
            for idx in b4b[k]:
                w_4b[idx] = val
    tr_w = torch.cat([w_ret, w_4b], 0)
    tr_w = tr_w * float(len(tr_w)) / tr_w.sum().clamp(min=1e-9)

    tr_x = HD.stack(tr_ret_obs + tr_o4b_obs)
    tr_y = torch.tensor(tr_ret_y + tr_o4b_y, dtype=torch.long)
    print(json.dumps({"data_s": round(time.time() - t0, 1), "n_ret": len(tr_ret_obs), "n_o4b": len(tr_o4b_obs)}), flush=True)

    net, _ = O4.OpNet4.from_parent_ckpt(a.init, device=a.device)
    head_mods = (net.order, net.mission, net.s1, net.s2, net.pick, net.lm1, net.lm2, net.lr1, net.lr2, net.o4_1, net.o4_2)
    head_ids = {id(p) for m in head_mods for p in m.parameters()} | {id(net.keep_bias)}
    head_params = [p for p in net.parameters() if p.requires_grad and id(p) in head_ids]
    back_params = [p for p in net.parameters() if p.requires_grad and id(p) not in head_ids]
    params = head_params + back_params
    opt = torch.optim.AdamW([
        {"params": head_params, "lr": a.lr},
        {"params": back_params, "lr": a.lr_backbone},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.03)

    best = None
    M = int(tr_y.shape[0])
    gen = torch.Generator().manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(M, generator=gen)
        loss_sum, n_mb = 0.0, 0
        for i in range(0, M, a.batch):
            idx = perm[i:i + a.batch]
            xb = {k: v[idx].to(a.device) for k, v in tr_x.items()}
            yb = tr_y[idx].to(a.device)
            wb = tr_w[idx].to(a.device)
            ce = F.cross_entropy(net(xb), yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp(min=1e-9)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            loss_sum += float(loss.item())
            n_mb += 1
        sched.step()

        v4 = TRO4.eval_o4_obs(net, v4_specs, v4_obs, device=a.device)
        v3 = TRO4.eval_o3_on_o4(net, v3_specs, v3_obs, device=a.device)
        v2 = TRO4.eval_o2_on_o4(net, v2_specs, v2_obs, device=a.device)
        v4b = eval_o4b(net, v4b_obs, v4b_y, v4b_meta, device=a.device)
        ok = TRO4.gate_passes(v4, v3, v2) and (v4b["cause"] >= 0.92) and (v4b["quiet_fp"] <= 0.03)
        score = 0.5 * v4b["cause"] - 2.0 * v4b["quiet_fp"] + 0.5 * (
            sum(v4[k]["share"] or 0.0 for k in SO4.CAUSE_KINDS) / len(SO4.CAUSE_KINDS)
        )
        ep_loss = loss_sum / max(n_mb, 1)
        better = best is None or score > best["score"] + 1e-6 or (abs(score - best["score"]) <= 1e-6 and ep_loss < best["loss"])
        if ep <= 5 or ep % 10 == 0 or (ok and better):
            print(json.dumps({"epoch": ep, "loss": round(ep_loss, 5), "gate": ok, "score": round(score, 4), "V_o4b": v4b}), flush=True)
        if ok and better:
            best = {"epoch": ep, "score": score, "loss": ep_loss, "V_o4": v4, "V_o3": v3, "V_o2": v2, "V_o4b": v4b,
                    "state": copy.deepcopy({k: v_.cpu() for k, v_ in net.state_dict().items()})}

    if best is None:
        raise SystemExit("O0-4b GATE FAILED: no epoch passed all retention + O0-4b gates!")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    net.load_state_dict({k: v_.to(a.device) for k, v_ in best["state"].items()})
    final_pt = out_dir / "final.pt"
    O4.save_o4(final_pt, net, extra={
        "card": "o0_4b", "parent": str(a.init), "parent_sha256": TRO4.sha256_file(a.init),
        "epoch": best["epoch"], "V_o4b": best["V_o4b"], "V_o4": best["V_o4"], "V_o3": best["V_o3"], "V_o2": best["V_o2"],
    })
    fsha = TRO4.sha256_file(final_pt)
    (out_dir / "run.json").write_text(json.dumps({
        "card": "o0_4b", "passed": True, "final": str(final_pt).replace("\\", "/"), "sha256": fsha,
        "parent": str(a.init).replace("\\", "/"), "best_epoch": best["epoch"],
        "V_o4b": best["V_o4b"], "V_o4": best["V_o4"], "V_o3": best["V_o3"], "V_o2": best["V_o2"],
        "wall_s": round(time.time() - t0, 1),
    }, indent=1), encoding="utf-8")
    print(json.dumps({"SAVED": str(final_pt), "sha256": fsha, "best_epoch": best["epoch"], "V_o4b": best["V_o4b"]}), flush=True)


if __name__ == "__main__":
    main()
