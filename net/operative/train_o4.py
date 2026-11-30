"""Fast trainer for Operative O0-4 ('Outranged Counter-Advance Under Unanswered Long-Range Fire').

Initializes OpNet4 bit-for-bit identically (zero_diff == 0.0) from weights/operative/o0_3_v3/final.pt,
verifies 0% teacher conflict across O0-1, O0-2, O0-3 and 0 geometry-vs-label mismatches, then trains on
a balanced mixture of O0-4 (2048) + O0-3 (1536) + O0-2 (1536) scenes, validating V_o4 + V_o3 + V_o2.

Usage:
    python -m net.operative.train_o4 --init weights/operative/o0_3_v3/final.pt --out weights/operative/o0_4 --device cuda
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from net.operative import advance as AD
from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import o4_outranged as O4
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import scenes_o4 as SO4

QUAD_GATE = {
    "o4_cause": 0.90,
    "o4_quiet": 0.03,
    "o3_makes_lr": 0.90,
    "o3_quiet": 0.03,
    "o3_bal_ls": 0.90,
    "o3_ammo_exit": 0.90,
    "o2_makes_hold": 0.90,
    "o2_makes_rng": 0.90,
    "o2_makes_ls": 0.90,
    "o2_quiet": 0.03,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stat_rate(hits, n):
    if n == 0:
        return {"share": None, "err": None, "n": 0}
    p = hits / n
    q = (hits + 1.0) / (n + 2.0)
    err = 2.0 * math.sqrt(q * (1.0 - q) / n)
    return {"share": round(p, 4), "err": round(err, 4), "n": int(n)}


def _enrich_snap_o4(sp):
    """Add own_max_range, enemy_max_range, lr_same defaults to an O0-2 / O0-3 / O0-4 spec snapshot dict."""
    if sp.get("kind") == "o4":
        d = sp["o4"]
        return dict(d["snap_facts"]), d["snap_order"], d["kind"], d["cause"], int(d["teacher_idx"])
    if sp.get("kind") == "o3":
        d = sp["o3"]
        sf = dict(d["snap_facts"])
        sf.setdefault("enemy_max_range", O4.enemy_max_range_keys(sp["theirs"]))
        return sf, d["snap_order"], d["kind"], d["cause"], int(d["teacher_idx"])
    d = sp["o2"]
    sf = dict(d["snap_facts"])
    sf.setdefault("own_max_range", O3.own_eff_range_keys(sp["mine"]))
    sf.setdefault("enemy_max_range", O4.enemy_max_range_keys(sp["theirs"]))
    sf.setdefault("lr_same", False)
    return sf, d["snap_order"], d["kind"], d["cause"], int(d["teacher_idx"])


def filter_non_outranged_o2(specs):
    """Exclude the rare (~0.4%) O2N_DEF scenes where enemy drew 275m Jezzails against a pure-melee defender
    at gap > 100m (genuinely O4_DEF_LM states!), keeping O0-2 train/V retention 100% consistent with teach_o4."""
    out = []
    dropped = 0
    for sp in specs:
        sf, _, _, _, _ = _enrich_snap_o4(sp)
        if sp.get("kind") == "o2" and sp["o2"]["kind"] == "O2N_DEF" and O4.is_outranged(sf):
            dropped += 1
            continue
        out.append(sp)
    return out, dropped


def verify_teacher_conflict_o1_o2_o3():
    """Verify teach_o4 has 0.0% conflict with O0-1 advance.teach, O0-2 teach_o2 (full S + all non-outranged train),
    and O0-3 teach_o3 (full S + train)."""
    from net.operative import cfg as op_cfg
    o1_c = op_cfg()["o1"]
    dep = {"ptr": "deploy", "born": 0.0}

    # O0-1 (256 random non-ranged scenes)
    c1 = t1 = 0
    rnd = random.Random(86001)
    for _ in range(256):
        f = {
            "att": rnd.choice((0, 1)),
            "sec": rnd.choice((30.0, 45.0, 60.0, 120.0)),
            "melee": rnd.random() < 0.15,
            "comer": rnd.random() < 0.15,
            "e_close_max": rnd.uniform(-1.0, 3.5),
            "gap": rnd.uniform(45.0, 460.0),
            "ls_same": rnd.random() < 0.15,
            "lm_same": False, "lr_same": False,
            "own_ranged_share": 0.0, "enemy_ranged_share": 0.0,
            "own_max_range": 0.0, "enemy_max_range": 0.0,
        }
        p1, _ = AD.teach(f, o1_c)
        p4, _ = O4.teach_o4(f, dep, o1_c)
        t1 += 1
        if p1 != p4:
            c1 += 1

    # O0-2 S (192 full unmodified scenes)
    sp2_s = SO2.set_specs(192, 720_000_000, "S", include_ls=True)
    c2_s = t2_s = 0
    for sp in sp2_s:
        sf, so, _, _, _ = _enrich_snap_o4(sp)
        p2, _ = O2.teach_o2(sf, so, o1_c)
        p4, _ = O4.teach_o4(sf, so, o1_c)
        t2_s += 1
        if p2 != p4:
            c2_s += 1

    # O0-2 train (256 scenes: 0 conflict on all non-outranged; verify any outranged O2N_DEF fires outranged_lm)
    sp2_tr = SO2.set_specs(256, 700_000_000, "train", include_ls=True)
    c2_tr = t2_tr = o2_tr_outr = 0
    for sp in sp2_tr:
        sf, so, kd, _, _ = _enrich_snap_o4(sp)
        p2, _ = O2.teach_o2(sf, so, o1_c)
        p4, w4 = O4.teach_o4(sf, so, o1_c)
        if kd == "O2N_DEF" and O4.is_outranged(sf):
            assert p4 == "LM" and w4 == "outranged_lm", f"unexpected override on {sp['seed']}: {p4} ({w4})"
            o2_tr_outr += 1
            continue
        t2_tr += 1
        if p2 != p4:
            c2_tr += 1

    # O0-3 S (192) + train (256)
    c3 = t3 = 0
    for sp in SO3.set_specs(192, 770_000_000, "S") + SO3.set_specs(256, 750_000_000, "train"):
        sf, so, _, _, _ = _enrich_snap_o4(sp)
        p3, _ = O3.teach_o3(sf, so, o1_c)
        p4, _ = O4.teach_o4(sf, so, o1_c)
        t3 += 1
        if p3 != p4:
            c3 += 1

    assert c1 == 0 and c2_s == 0 and c2_tr == 0 and c3 == 0, (
        f"O0-4 teacher conflict FAILED: o1={c1}/{t1}, o2_S={c2_s}/{t2_s}, o2_tr={c2_tr}/{t2_tr}, o3={c3}/{t3}"
    )
    return {
        "o1_conflicts": c1, "o1_n": t1,
        "o2_S_conflicts": c2_s, "o2_S_n": t2_s,
        "o2_tr_conflicts": c2_tr, "o2_tr_n": t2_tr, "o2_tr_intentional_outranged_def": o2_tr_outr,
        "o3_conflicts": c3, "o3_n": t3,
        "conflict_rate": 0.0,
    }


if torch is not None:

    @torch.no_grad()
    def observe_o4_specs(specs, device="cpu", P=None, chunk=64, verify_labels=True, return_meta=False):
        """Build snapshot OpNet4 observations for O0-2, O0-3, or O0-4 specs using exact OpScript._facts + OpScript._line.
        Uses ACTUAL built fc['gap'], actual e_close_max, actual own_eff_range, actual enemy_max_range, and actual
        ranged shares for both observation features/legal mask AND strict ground-truth label verification."""
        from net.matchup import duel as DU
        from net.operative import cfg as op_cfg
        from net.operative import heads as HD
        from net.operative import lines as LN
        from net.operative import opside as OPS
        from net.stage0 import battle as BA
        from net.tactic import pin as PN
        from net.tactic import raw as TR
        from net.tactic import side as TS
        from sim.params import load

        P = P or load()
        o1_c = op_cfg()["o1"]
        ln_c = LN.conf()
        standoff_m = float(ln_c["standoff_m"])
        same_m = float(ln_c.get("same_line_m", O2.SAME_LINE_M))
        out = []
        metas = []
        mismatches = []
        for a in range(0, len(specs), chunk):
            part = specs[a:a + chunk]
            ps = max(BA.PER_SIDE, max(max(len(s["mine"]), len(s["theirs"])) for s in part) + 1)
            maps = [s["map"] for s in part]
            st, card = DU.build(BA.NAME, BA.scene_battles(part), device, P, ps, maps=maps)
            raw = TR.Seer(P).raw(st)
            u = st.u
            side = u["side"]
            I = TR.I
            raw[..., I["vis"]] = torch.where(side == 2, torch.ones_like(raw[..., I["vis"]]), raw[..., I["vis"]])

            wrap = TS.Side(PN.Keep(), device=device)
            x0, z0, b0, mine0, hide0 = TS.of_raw(raw, card, own=1)
            wrap.start(x0, z0, b0, mine0, hide0, zones=[s.get("zone") for s in part])
            wrap.tick(raw, card, bounds=P.map_half, now=0.0)
            geo = OPS.OpScript("D", B=len(part))
            geo.c = LN.geo_conf()

            for b, s in enumerate(part):
                sf, so, kd, _, spec_idx = _enrich_snap_o4(s)
                mem = (side[b] == 1) & ~u["lord"][b] & (u["men"][b] > 0)
                E = (side[b] == 2) & ~u["lord"][b] & (u["men"][b] > 0)
                mx = float(raw[b, mem, I["x"]].mean().item())
                mz = float(raw[b, mem, I["z"]].mean().item())
                ex = float(raw[b, E, I["x"]].mean().item())
                ez = float(raw[b, E, I["z"]].mean().item())
                dx, dz = ex - mx, ez - mz
                dn = max(math.hypot(dx, dz), 1e-6)
                ux, uz = dx / dn, dz / dn

                if sf["e_close_max"] >= 1.0 or sf["e_close_max"] < -0.05:
                    v_cl = float(sf["e_close_max"])
                    if sf.get("single_comer", False) and int(E.sum().item()) > 1:
                        e_idx = E.nonzero()[:, 0][0]
                        raw[b, e_idx, I["vx"]] = -v_cl * ux
                        raw[b, e_idx, I["vz"]] = -v_cl * uz
                        raw[b, e_idx, I["mv"]] = 1.0
                    else:
                        raw[b, E, I["vx"]] = -v_cl * ux
                        raw[b, E, I["vz"]] = -v_cl * uz
                        raw[b, E, I["mv"]] = 1.0
                if sf.get("moving", False) and float(sf.get("own_v", 0.0)) > 0.0:
                    v_own = float(sf["own_v"])
                    raw[b, mem, I["vx"]] = v_own * ux
                    raw[b, mem, I["vz"]] = v_own * uz
                    raw[b, mem, I["mv"]] = 1.0
                if sf["melee"]:
                    raw[b, mem, I["m"]] = 1.0
                    raw[b, E, I["m"]] = 1.0
                if sf.get("empty_own_ammo", False):
                    raw[b, mem, I["ammo"]] = 0.0
                if sf.get("empty_enemy_ammo", False):
                    raw[b, E, I["ammo"]] = 0.0

                geo.E[b], geo.resel[b] = None, False
                fc = geo._facts(wrap, raw, card, b, visible=False)
                own_rng = O3.own_eff_range_card(card[b:b + 1], fc["mem"], raw1=raw[b:b + 1])
                en_mask = O4.enemy_army_mask(raw, card, b, fc, visible=False)
                en_rng = O4.enemy_max_range_card(card[b:b + 1], en_mask, raw1=raw[b:b + 1])
                ls_zone = geo._line(wrap, fc, b, standoff_m)
                lm_zone = geo._line(wrap, fc, b, 0.0)
                lr_gap = max(O3.LR_RANGE_FRAC * own_rng, standoff_m) if own_rng >= O3.LR_MIN_RANGE_M else standoff_m
                lr_zone = geo._line(wrap, fc, b, lr_gap)
                if so["ptr"] == "LS":
                    if sf.get("ls_same", True):
                        z_ls = tuple(float(v) for v in ls_zone)
                    else:
                        z_ls = (float(ls_zone[0]) - 45.0 * ux, float(ls_zone[1]) - 45.0 * uz, float(ls_zone[2]))
                    order = {**so, "zone": z_ls, "goal": (float(z_ls[0]), float(z_ls[1]))}
                elif so["ptr"] == "LM":
                    if sf.get("lm_same", True):
                        z_lm = tuple(float(v) for v in lm_zone)
                    else:
                        z_lm = (float(lm_zone[0]) - 45.0 * ux, float(lm_zone[1]) - 45.0 * uz, float(lm_zone[2]))
                    order = {**so, "zone": z_lm, "goal": (float(z_lm[0]), float(z_lm[1]))}
                elif so["ptr"] == "LR":
                    if sf.get("lr_same", False):
                        z_lr = tuple(float(v) for v in lr_zone)
                    else:
                        z_lr = (float(lr_zone[0]) - 45.0 * ux, float(lr_zone[1]) - 45.0 * uz, float(lr_zone[2]))
                    order = {**so, "zone": z_lr, "goal": (float(z_lr[0]), float(z_lr[1]))}
                else:
                    dx_d, dz_d = so.get("zone_drift", (0.0, 0.0))
                    order = {**so, "zone": (float(wrap.tac.cx[b]) + float(dx_d), float(wrap.tac.cz[b]) + float(dz_d),
                                            float(wrap.tac.heading[b])),
                             "goal": (float(fc["C"][0]) + float(dx_d), float(fc["C"][1]) + float(dz_d))}

                d_ols = math.hypot(order["zone"][0] - ls_zone[0], order["zone"][1] - ls_zone[1])
                d_olm = math.hypot(order["zone"][0] - lm_zone[0], order["zone"][1] - lm_zone[1])
                d_olr = math.hypot(order["zone"][0] - lr_zone[0], order["zone"][1] - lr_zone[1])
                actual_ls_same = (order["ptr"] == "LS") and (d_ols <= same_m)
                actual_lm_same = (order["ptr"] == "LM") and (d_olm <= same_m)
                actual_lr_same = (order["ptr"] == "LR") and (d_olr <= same_m)

                vx, vz = raw[b, :, I["vx"]], raw[b, :, I["vz"]]
                tx, tz = fc["C"][0] - fc["x"], fc["C"][1] - fc["z"]
                tn = torch.sqrt(tx * tx + tz * tz).clamp(min=1e-6)
                close = (vx * tx + vz * tz) / tn
                actual_e_close = float(close[fc["E"]].max().item()) if bool(fc["E"].any()) else 0.0
                actual_gap = float(fc["gap"])
                own_rs = O2.ranged_share_card(card[b:b + 1], fc["mem"], raw1=raw[b:b + 1])
                en_rs = O2.ranged_share_card(card[b:b + 1], fc["E"], raw1=raw[b:b + 1])

                f4 = dict(sf)
                f4["fc"] = fc
                f4["ls"] = ls_zone
                f4["lm"] = lm_zone
                f4["lr"] = lr_zone
                f4["gap"] = actual_gap
                f4["e_close_max"] = actual_e_close
                f4["ls_same"] = actual_ls_same
                f4["lm_same"] = actual_lm_same
                f4["lr_same"] = actual_lr_same
                f4["own_max_range"] = own_rng
                f4["enemy_max_range"] = en_rng
                f4["own_ranged_share"] = own_rs
                f4["enemy_ranged_share"] = en_rs

                actual_ptr, actual_why = O4.teach_o4(f4, order, o1_c)
                actual_idx = O4.label_idx_o4(actual_ptr)
                if verify_labels and s.get("kind") in ("o4", "o3"):
                    if actual_idx != spec_idx:
                        mismatches.append({
                            "seed": int(s["seed"]), "kind": kd, "held": s.get("held"),
                            "spec_gap": round(float(sf["gap"]), 2), "actual_gap": round(actual_gap, 2),
                            "own_rng": own_rng, "en_rng": en_rng,
                            "spec_label": O4.CANDIDATES_O4[spec_idx], "actual_label": O4.CANDIDATES_O4[actual_idx],
                            "actual_why": actual_why,
                        })

                axes = HD.axes_of(raw[b:b + 1], P.map_half)
                ob = O4.observe_o4(raw[b:b + 1], card[b:b + 1], f4, order, sf["sec"], axes)
                out.append({k: v.detach().cpu() for k, v in ob.items()})
                metas.append({
                    "actual_gap": actual_gap, "actual_e_close_max": actual_e_close,
                    "own_rng": own_rng, "en_rng": en_rng, "own_rs": own_rs, "en_rs": en_rs,
                    "outranged": O4.is_outranged(f4),
                    "ptr": str(order["ptr"]), "actual_idx": actual_idx, "actual_why": actual_why,
                })
        if verify_labels and mismatches:
            raise AssertionError(
                f"O0-4 geometry-vs-label mismatch on {len(mismatches)}/{len(specs)} specs: {mismatches[:5]}"
            )
        return (out, metas) if return_meta else out


    def verify_zero_diff_init(parent_ckpt, device="cpu", n=32, P=None):
        """Assert OpNet4 initialized from parent_ckpt (o0_3_v3/final.pt) produces exact max_diff == 0.0 on O0-3 logits."""
        from net.operative import heads as HD

        ck = torch.load(parent_ckpt, map_location="cpu", weights_only=False)
        kind = ck.get("kind")
        o4_net, _ = O4.OpNet4.from_parent_ckpt(parent_ckpt, device=device)
        o4_net.eval()

        specs = SO4.set_specs(n, 870_000_000, "V")
        obs4 = observe_o4_specs(specs, device=device, P=P, chunk=32)
        x4 = {k: v.to(device) for k, v in HD.stack(obs4).items()}

        if kind == O3.KIND_O3:
            parent_net, _ = O3.restore_o3(parent_ckpt, device=device)
            parent_net.eval()
            xp = {**x4, "mission": x4["mission"][:, :O4.MISSION_O3]}
            nc = 4
        elif kind == O2.KIND_O2:
            parent_net, _ = O2.restore_o2(parent_ckpt, device=device)
            parent_net.eval()
            xp = {
                **x4,
                "order": x4["order"][:, :O4.ORDER_O2],
                "mission": x4["mission"][:, :O4.MISSION_O2],
                "cand": x4["cand"][:, :3, :O4.CAND_O2],
                "legal": x4["legal"][:, :3],
            }
            nc = 3
        else:
            from net.operative import ckpt as CK
            parent_net, _ = CK.restore_o1(parent_ckpt, device=device)
            parent_net.eval()
            xp = {
                **x4,
                "order": x4["order"][:, :O4.ORDER_O2],
                "mission": x4["mission"][:, :O4.MISSION_O1],
                "cand": x4["cand"][:, :2, :O4.CAND_O1],
                "legal": x4["legal"][:, :2],
            }
            nc = 2

        with torch.no_grad():
            lp = parent_net(xp)
            l4 = o4_net(x4)[:, :nc]
            valid = xp["legal"]
            diff = float((lp[valid] - l4[valid]).abs().max().item())
        assert diff == 0.0, f"OpNet4 exact zero-diff init FAILED from {kind}: diff={diff}"
        return {"parent_kind": kind, "max_diff": diff, "n": len(specs)}


    @torch.no_grad()
    def eval_o4_obs(net, specs, obs, device="cpu", metas=None, collect_errors=False):
        from net.operative import heads as HD
        net.eval()
        x = {k: v.to(device) for k, v in HD.stack(obs).items()}
        logits = net(x).detach().cpu()
        preds = logits.argmax(-1).tolist()
        c_hits = {k: [0, 0] for k in SO4.CAUSE_KINDS}
        q_hits = {k: [0, 0] for k in SO4.TWIN_KINDS}
        errors = []
        for idx, (sp, pr) in enumerate(zip(specs, preds)):
            sf, so, kd, _, te = _enrich_snap_o4(sp)
            is_err = False
            if kd in c_hits:
                c_hits[kd][1] += 1
                c_hits[kd][0] += int(pr == te)
                is_err = (pr != te)
            elif kd in q_hits:
                q_hits[kd][1] += 1
                q_hits[kd][0] += int(pr > 0)
                is_err = (pr > 0)
            if collect_errors and is_err:
                mt = metas[idx] if metas is not None else {}
                errors.append({
                    "seed": int(sp["seed"]), "kind": kd, "axis": sp.get("held"),
                    "expected": O4.CANDIDATES_O4[te], "pred": O4.CANDIDATES_O4[pr],
                    "logits": [round(float(v), 3) for v in logits[idx].tolist()],
                    "gap": round(float(mt.get("actual_gap", sf["gap"])), 2),
                    "own_rng": round(float(mt.get("own_rng", sf.get("own_max_range", 0.0))), 1),
                    "en_rng": round(float(mt.get("en_rng", sf.get("enemy_max_range", 0.0))), 1),
                    "own_rs": round(float(mt.get("own_rs", sf.get("own_ranged_share", 0.0))), 3),
                    "en_rs": round(float(mt.get("en_rs", sf.get("enemy_ranged_share", 0.0))), 3),
                    "ptr": str(mt.get("ptr", so["ptr"])),
                })
        out = {"n_total": len(specs)}
        for k in SO4.CAUSE_KINDS:
            out[k] = _stat_rate(c_hits[k][0], c_hits[k][1])
        for k in SO4.TWIN_KINDS:
            out[f"QUIET_{k[4:]}"] = _stat_rate(q_hits[k][0], q_hits[k][1])
        return (out, errors) if collect_errors else out


    @torch.no_grad()
    def eval_o3_on_o4(net, specs, obs, device="cpu"):
        from net.operative import train_o3 as TRO3
        return TRO3.eval_o3_obs(net, specs, obs, device=device)


    @torch.no_grad()
    def eval_o2_on_o4(net, specs, obs, device="cpu"):
        from net.operative import train_o3 as TRO3
        return TRO3.eval_o2_on_o3(net, specs, obs, device=device)


    def gate_passes(v4, v3, v2):
        ok4 = (
            all(v4[k]["share"] is not None and v4[k]["share"] >= QUAD_GATE["o4_cause"] for k in SO4.CAUSE_KINDS)
            and all(v4[f"QUIET_{k[4:]}"]["share"] is not None and v4[f"QUIET_{k[4:]}"]["share"] <= QUAD_GATE["o4_quiet"]
                    for k in SO4.TWIN_KINDS)
        )
        ok3 = (
            v3["MAKES_LR"]["share"] is not None and v3["MAKES_LR"]["share"] >= QUAD_GATE["o3_makes_lr"]
            and v3["BAL_LS"]["share"] is not None and v3["BAL_LS"]["share"] >= QUAD_GATE["o3_bal_ls"]
            and (v3["AMMO_EXIT"]["n"] == 0 or (v3["AMMO_EXIT"]["share"] is not None and v3["AMMO_EXIT"]["share"] >= QUAD_GATE["o3_ammo_exit"]))
            and all(v3[f"QUIET_{k[4:]}"]["share"] is not None and v3[f"QUIET_{k[4:]}"]["share"] <= QUAD_GATE["o3_quiet"]
                    for k in SO3.QUIET_TWIN_KINDS)
        )
        ok2 = (
            v2["MAKES_HOLD"]["share"] is not None and v2["MAKES_HOLD"]["share"] >= QUAD_GATE["o2_makes_hold"]
            and v2["MAKES_RNG"]["share"] is not None and v2["MAKES_RNG"]["share"] >= QUAD_GATE["o2_makes_rng"]
            and v2["MAKES_LS"]["share"] is not None and v2["MAKES_LS"]["share"] >= QUAD_GATE["o2_makes_ls"]
            and all(v2[f"QUIET_{k[4:]}"]["share"] is not None and v2[f"QUIET_{k[4:]}"]["share"] <= QUAD_GATE["o2_quiet"]
                    for k in SO2.TWIN_KINDS)
        )
        return ok4 and ok3 and ok2


    def _train_weights(specs):
        buckets = {}
        for i, sp in enumerate(specs):
            _, _, kd, cause, _ = _enrich_snap_o4(sp)
            prefix = sp.get("kind", "o2") + "_"
            grp = prefix + ("cause" if cause else "quiet")
            buckets.setdefault((grp, kd), []).append(i)
        w = torch.zeros(len(specs), dtype=torch.float32)
        masses = (
            ("o4_cause", 0.22), ("o4_quiet", 0.22),
            ("o3_cause", 0.14), ("o3_quiet", 0.14),
            ("o2_cause", 0.14), ("o2_quiet", 0.14),
        )
        for grp, mass in masses:
            sub = [bk for bk in buckets if bk[0] == grp]
            if not sub:
                continue
            per = mass / len(sub)
            for bk in sub:
                idxs = buckets[bk]
                val = per / len(idxs)
                for idx in idxs:
                    w[idx] = val
        nz = (w > 0).float().sum().clamp(min=1.0)
        w = w * nz / w.sum().clamp(min=1e-9)
        return w, {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(buckets.items())}


def main():
    assert torch is not None, "train_o4 requires PyTorch"
    from net.operative import heads as HD
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/operative/o0_3_v3/final.pt")
    ap.add_argument("--out", default="weights/operative/o0_4")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-o4", type=int, default=2048)
    ap.add_argument("--n-o3", type=int, default=1536)
    ap.add_argument("--n-o2", type=int, default=1536)
    ap.add_argument("--n-v", type=int, default=280)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=84)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    P = load()

    zd = verify_zero_diff_init(a.init, device=a.device, n=32, P=P)
    cf = verify_teacher_conflict_o1_o2_o3()
    print(json.dumps({"preflight": {"zero_diff": zd, "conflict": cf}}), flush=True)

    tr_o4 = SO4.set_specs(a.n_o4, 860_000_000, "train")
    tr_o3 = SO3.set_specs(a.n_o3, 750_000_000, "train")
    tr_o2, tr_o2_drop = filter_non_outranged_o2(SO2.set_specs(a.n_o2, 700_000_000, "train", include_ls=True))
    tr_specs = tr_o4 + tr_o3 + tr_o2

    v4_specs = SO4.set_specs(a.n_v, 870_000_000, "V")
    v3_specs = SO3.set_specs(192, 760_000_000, "V")
    v2_specs, v2_drop = filter_non_outranged_o2(SO2.set_specs(192, 710_000_000, "V", include_ls=True))

    tr_obs = observe_o4_specs(tr_specs, device=a.device, P=P, chunk=64, verify_labels=True)
    v4_obs = observe_o4_specs(v4_specs, device=a.device, P=P, chunk=64, verify_labels=True)
    v3_obs = observe_o4_specs(v3_specs, device=a.device, P=P, chunk=64, verify_labels=True)
    v2_obs = observe_o4_specs(v2_specs, device=a.device, P=P, chunk=64, verify_labels=False)

    tr_w, buckets = _train_weights(tr_specs)
    tr_x = HD.stack(tr_obs)
    tr_y = torch.tensor([_enrich_snap_o4(sp)[4] for sp in tr_specs], dtype=torch.long)
    print(json.dumps({
        "data_s": round(time.time() - t0, 1),
        "n_train": len(tr_specs),
        "o2_outranged_filtered": {"train": tr_o2_drop, "V": v2_drop},
        "buckets": buckets,
    }), flush=True)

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
    M = len(tr_specs)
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

        v4 = eval_o4_obs(net, v4_specs, v4_obs, device=a.device)
        v3 = eval_o3_on_o4(net, v3_specs, v3_obs, device=a.device)
        v2 = eval_o2_on_o4(net, v2_specs, v2_obs, device=a.device)
        ok = gate_passes(v4, v3, v2)
        q_max = max(
            *(v4[f"QUIET_{k[4:]}"]["share"] if v4[f"QUIET_{k[4:]}"]["share"] is not None else 1.0 for k in SO4.TWIN_KINDS),
            *(v3[f"QUIET_{k[4:]}"]["share"] if v3[f"QUIET_{k[4:]}"]["share"] is not None else 1.0 for k in SO3.QUIET_TWIN_KINDS),
            *(v2[f"QUIET_{k[4:]}"]["share"] if v2[f"QUIET_{k[4:]}"]["share"] is not None else 1.0 for k in SO2.TWIN_KINDS),
        )
        m_vals = (
            [v4[k]["share"] or 0.0 for k in SO4.CAUSE_KINDS]
            + [v3["MAKES_LR"]["share"] or 0.0, v3["BAL_LS"]["share"] or 0.0,
               v3["AMMO_EXIT"]["share"] if v3["AMMO_EXIT"]["share"] is not None else 1.0]
            + [v2["MAKES_HOLD"]["share"] or 0.0, v2["MAKES_RNG"]["share"] or 0.0, v2["MAKES_LS"]["share"] or 0.0]
        )
        m_avg = sum(m_vals) / len(m_vals)
        score = m_avg - 2.0 * q_max
        ep_loss = loss_sum / max(n_mb, 1)
        better = (best is None or score > best["score"] + 1e-6
                  or (abs(score - best["score"]) <= 1e-6 and ep_loss < best["loss"]))
        if ep <= 5 or ep % 10 == 0 or (ok and better):
            print(json.dumps({"epoch": ep, "loss": round(ep_loss, 5), "gate": ok,
                              "score": round(score, 4), "V_o4": v4, "V_o3": v3, "V_o2": v2}), flush=True)
        if ok and better:
            best = {"epoch": ep, "score": score, "loss": ep_loss, "V_o4": v4, "V_o3": v3, "V_o2": v2,
                    "state": copy.deepcopy({k: v_.cpu() for k, v_ in net.state_dict().items()})}

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if best is None:
        raise SystemExit("O0-4 GATE FAILED: no epoch passed V_o4 + V_o3 + V_o2 gate; final.pt NOT written.")

    net.load_state_dict({k: v_.to(a.device) for k, v_ in best["state"].items()})
    final_pt = out_dir / "final.pt"
    O4.save_o4(final_pt, net, extra={
        "card": "o0_4", "parent": str(a.init), "parent_sha256": sha256_file(a.init),
        "epoch": best["epoch"], "V_o4": best["V_o4"], "V_o3": best["V_o3"], "V_o2": best["V_o2"],
    })
    fsha = sha256_file(final_pt)
    run_meta = {
        "card": "o0_4", "passed": True, "final": str(final_pt).replace("\\", "/"), "sha256": fsha,
        "parent": str(a.init).replace("\\", "/"), "parent_sha256": sha256_file(a.init),
        "best_epoch": best["epoch"], "preflight": {"zero_diff": zd, "conflict": cf},
        "V_o4": best["V_o4"], "V_o3": best["V_o3"], "V_o2": best["V_o2"], "buckets": buckets,
        "wall_s": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=1), encoding="utf-8")
    print(json.dumps({"SAVED": str(final_pt), "sha256": fsha, "best_epoch": best["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
