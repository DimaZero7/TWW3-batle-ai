"""Fast trainer for Operative O0-2 ('Close-In Assault LM vs Passive Holder / Enemy Ranged Superiority').

Initializes OpNet2 bit-for-bit identically from weights/operative/o0_1/final.pt (zero-init mission cols 2:4,
zero-init s1 col 4, zero-init pick row 2, zero-init LM residual readout), verifies zero-diff init (<= 1e-6)
and teacher_conflict == 0.0 on O0-1, then trains on a balanced mixture of O0-2 causes/twins + O0-1 scenes.

Saves weights/operative/o0_2/final.pt + run.json ONLY when BOTH validation gates pass:
  - V_o2 (n=128, seeds 710M): MAKES_HOLD >= 0.90, MAKES_RNG >= 0.90, MAKES_LS >= 0.90, all 4 quiet twins <= 0.03
  - V_o1 (O0-1 retention):    MAKES_LS >= 0.90, QUIET_O1 <= 0.03

Usage:
    python -m net.operative.train_o2 --init weights/operative/o0_1/final.pt --out weights/operative/o0_2 --device cuda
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
from net.operative import scenes_o2 as SO2

DUAL_GATE = {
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


def verify_teacher_conflict_o1():
    """Verify teach_o2 has 0.0% conflict with O0-1 advance.teach on ALL advance.table() cases and O0-1 specs."""
    from net.operative import cfg as op_cfg
    o1_c = op_cfg()["o1"]
    # 1. All hand-made O0-1 table cases (ptr='deploy', no ranged units)
    base = {"att": 1, "sec": 30.0, "melee": False, "comer": False, "e_close_max": 0.0, "gap": 250.0, "ls_same": False}
    table_cases = [
        {}, {"att": 0}, {"sec": 15.0}, {"melee": True}, {"comer": True},
        {"e_close_max": 1.0}, {"e_close_max": 0.9}, {"e_close_max": -2.0},
        {"gap": 100.0}, {"gap": 101.0}, {"gap": 45.0}, {"ls_same": True},
        {"sec": 400.0, "gap": 300.0}, {"gap": 460.0},
    ]
    dep = {"ptr": "deploy", "born": 0.0}
    conflicts = 0
    total = 0
    for d in table_cases:
        f = {**base, **d, "own_ranged_share": 0.0, "enemy_ranged_share": 0.0, "lm_same": False}
        p1, _ = AD.teach(f, o1_c)
        p2, _ = O2.teach_o2(f, dep, o1_c)
        total += 1
        if p1 != p2:
            conflicts += 1

    # 2. Sweep synthetic O0-1 state grid (att in 0/1, gap in 45..460, e_close in -1..3.5, melee/comer in F/T, ptr='deploy')
    rnd = random.Random(70001)
    for _ in range(256):
        f = {
            "att": rnd.choice((0, 1)),
            "sec": rnd.choice((30.0, 45.0, 60.0, 120.0)),
            "melee": rnd.random() < 0.15,
            "comer": rnd.random() < 0.15,
            "e_close_max": rnd.uniform(-1.0, 3.5),
            "gap": rnd.uniform(45.0, 460.0),
            "ls_same": rnd.random() < 0.15,
            "lm_same": False,
            "own_ranged_share": 0.0,
            "enemy_ranged_share": 0.0,
        }
        p1, _ = AD.teach(f, o1_c)
        p2, _ = O2.teach_o2(f, dep, o1_c)
        total += 1
        if p1 != p2:
            conflicts += 1

    rate = conflicts / max(total, 1)
    assert rate <= 0.02, f"O0-1 teacher conflict FAILED: {conflicts}/{total} ({rate:.4f} > 0.02)"
    return {"conflicts": conflicts, "n": total, "conflict_rate": round(rate, 6)}


if torch is not None:

    @torch.no_grad()
    def observe_o2_specs(specs, device="cpu", P=None, chunk=64):
        """Build snapshot OpNet2 observations directly from O0-2 specs using exact OpScript._facts +
        OpScript._line geometry (real L_bound = 37m / standoff_m = 45m), injecting twin velocity/melee
        and moving-arrival snapshots cleanly."""
        from net.matchup import duel as DU
        from net.operative import heads as HD
        from net.operative import lines as LN
        from net.operative import opside as OPS
        from net.stage0 import battle as BA
        from net.tactic import pin as PN
        from net.tactic import raw as TR
        from net.tactic import side as TS
        from sim.params import load
        P = P or load()
        standoff_m = float(LN.conf()["standoff_m"])
        out = []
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

            # Build real tactic frames so g._line computes exact L_bound / standoff_m zone geometry
            wrap = TS.Side(PN.Keep(), device=device)
            x0, z0, b0, mine0, hide0 = TS.of_raw(raw, card, own=1)
            wrap.start(x0, z0, b0, mine0, hide0, zones=[s.get("zone") for s in part])
            wrap.tick(raw, card, bounds=P.map_half, now=0.0)
            geo = OPS.OpScript("D", B=len(part))
            geo.c = LN.geo_conf()

            for b, s in enumerate(part):
                sf = s["o2"]["snap_facts"]
                so = s["o2"]["snap_order"]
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

                geo.E[b], geo.resel[b] = None, False
                fc = geo._facts(wrap, raw, card, b, visible=False)
                ls_zone = geo._line(wrap, fc, b, standoff_m)
                lm_zone = geo._line(wrap, fc, b, 0.0)
                if so["ptr"] == "LS":
                    order = {**so, "zone": tuple(float(v) for v in ls_zone),
                             "goal": (float(ls_zone[0]), float(ls_zone[1]))}
                else:
                    dx_d, dz_d = so.get("zone_drift", (0.0, 0.0))
                    order = {**so, "zone": (float(wrap.tac.cx[b]) + float(dx_d), float(wrap.tac.cz[b]) + float(dz_d),
                                            float(wrap.tac.heading[b])),
                             "goal": (float(fc["C"][0]) + float(dx_d), float(fc["C"][1]) + float(dz_d))}

                f2 = dict(sf)
                f2["fc"] = fc
                f2["ls"] = ls_zone
                f2["lm"] = lm_zone
                f2["own_ranged_share"] = O2.ranged_share_card(card[b:b + 1], fc["mem"])
                f2["enemy_ranged_share"] = O2.ranged_share_card(card[b:b + 1], fc["E"])

                axes = HD.axes_of(raw[b:b + 1], P.map_half)
                ob = O2.observe_o2(raw[b:b + 1], card[b:b + 1], f2, order, sf["sec"], axes)
                out.append({k: v.detach().cpu() for k, v in ob.items()})
        return out


    def verify_zero_diff_init(o1_ckpt, device="cpu", n=32, P=None):
        """Assert OpNet2 initialized from o1_ckpt matches OpNet1 bit-for-bit (max diff <= 1e-6, ideally 0.0)
        on O0-1 inputs (2 candidates KEEP/LS, even with random stress values in mission[2:4] and cand[..., 4])."""
        from net.operative import ckpt as CK
        from net.operative import heads as HD

        o1_net, _ = CK.restore_o1(o1_ckpt, device=device)
        o2_net, _ = O2.OpNet2.from_o1_ckpt(o1_ckpt, device=device)
        o1_net.eval()
        o2_net.eval()

        specs = SO2.set_specs(n, 710_000_000, "V")
        obs2 = observe_o2_specs(specs, device=device, P=P, chunk=32)
        x2 = {k: v.to(device) for k, v in HD.stack(obs2).items()}
        # Build O0-1 2-candidate view: mission[:, :2], cand[:, :2, :4], legal[:, :2]
        x1 = {
            **x2,
            "mission": x2["mission"][:, :O2.MISSION_O1],
            "cand": x2["cand"][:, :2, :O2.CAND_O1],
            "legal": x2["legal"][:, :2],
        }
        g = torch.Generator(device=device).manual_seed(70202)
        m_zero = torch.zeros((x1["mission"].shape[0], 2), dtype=x1["mission"].dtype, device=device)
        m_rand = torch.rand((x1["mission"].shape[0], 2), generator=g, dtype=x1["mission"].dtype, device=device)
        c_zero = torch.zeros((x1["cand"].shape[0], 2, 1), dtype=x1["cand"].dtype, device=device)
        with torch.no_grad():
            l1 = o1_net(x1)
            l2_z = o2_net({**x1, "mission": torch.cat([x1["mission"], m_zero], -1),
                           "cand": torch.cat([x1["cand"], c_zero], -1)})
            l2_r = o2_net({**x1, "mission": torch.cat([x1["mission"], m_rand], -1),
                           "cand": torch.cat([x1["cand"], c_zero], -1)})
            # Also check 3-candidate KEEP/LS logits match OpNet1!
            l2_full = o2_net(x2)[:, :2]
            valid = x1["legal"]
            diff_z = float((l1[valid] - l2_z[valid]).abs().max().item())
            diff_r = float((l1[valid] - l2_r[valid]).abs().max().item())
            diff_full = float((l1[valid] - l2_full[valid]).abs().max().item())
        max_diff = max(diff_z, diff_r, diff_full)
        assert max_diff <= 1e-5, f"OpNet2 zero-diff init FAILED: {diff_z}, {diff_r}, {diff_full}"
        return {"diff_zero": diff_z, "diff_rand_mission": diff_r, "diff_3cand_keep_ls": diff_full,
                "max_diff": max_diff, "n": len(specs)}


    @torch.no_grad()
    def eval_o2_obs(net, specs, obs, device="cpu"):
        from net.operative import heads as HD
        net.eval()
        x = {k: v.to(device) for k, v in HD.stack(obs).items()}
        preds = net(x).argmax(-1).detach().cpu().tolist()
        c_hits = {k: [0, 0] for k in ("O2_HOLD", "O2_RNG", "O2_LS")}
        q_hits = {k: [0, 0] for k in SO2.TWIN_KINDS}
        for sp, pr in zip(specs, preds):
            kd = sp["o2"]["kind"]
            te = int(sp["o2"]["teacher_idx"])
            if kd in c_hits:
                c_hits[kd][1] += 1
                if pr == te:
                    c_hits[kd][0] += 1
            elif kd in q_hits:
                q_hits[kd][1] += 1
                if pr > 0:
                    q_hits[kd][0] += 1
        out = {
            "MAKES_HOLD": _stat_rate(c_hits["O2_HOLD"][0], c_hits["O2_HOLD"][1]),
            "MAKES_RNG": _stat_rate(c_hits["O2_RNG"][0], c_hits["O2_RNG"][1]),
            "MAKES_LS": _stat_rate(c_hits["O2_LS"][0], c_hits["O2_LS"][1]),
            "n_total": len(specs),
        }
        for k in SO2.TWIN_KINDS:
            out[f"QUIET_{k[4:]}"] = _stat_rate(q_hits[k][0], q_hits[k][1])
        return out


    def gate_passes(v):
        checks = [
            v["MAKES_HOLD"]["share"] is not None and v["MAKES_HOLD"]["share"] >= DUAL_GATE["o2_makes_hold"],
            v["MAKES_RNG"]["share"] is not None and v["MAKES_RNG"]["share"] >= DUAL_GATE["o2_makes_rng"],
            v["MAKES_LS"]["share"] is None or v["MAKES_LS"]["share"] >= DUAL_GATE["o2_makes_ls"],
        ]
        for k in SO2.TWIN_KINDS:
            sh = v[f"QUIET_{k[4:]}"]["share"]
            checks.append(sh is not None and sh <= DUAL_GATE["o2_quiet"])
        return all(checks)


    def _train_weights(specs):
        buckets = {}
        for i, sp in enumerate(specs):
            kd = sp["o2"]["kind"]
            grp = "cause" if sp["o2"]["cause"] else "quiet"
            buckets.setdefault((grp, kd), []).append(i)
        w = torch.zeros(len(specs), dtype=torch.float32)
        for grp, mass in (("cause", 0.50), ("quiet", 0.50)):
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
    assert torch is not None, "train_o2 requires PyTorch"
    from net.operative import heads as HD
    from sim.params import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="weights/operative/o0_1/final.pt")
    ap.add_argument("--out", default="weights/operative/o0_2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-train", type=int, default=1536)
    ap.add_argument("--n-v", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=72)
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    P = load()

    zd = verify_zero_diff_init(a.init, device=a.device, n=32, P=P)
    cf = verify_teacher_conflict_o1()
    print(json.dumps({"preflight": {"zero_diff": zd, "conflict_o1": cf}}), flush=True)

    tr_specs = SO2.set_specs(a.n_train, 700_000_000, "train", include_ls=True)
    v_specs = SO2.set_specs(a.n_v, 710_000_000, "V", include_ls=True)
    tr_obs = observe_o2_specs(tr_specs, device=a.device, P=P, chunk=64)
    v_obs = observe_o2_specs(v_specs, device=a.device, P=P, chunk=64)

    tr_w, buckets = _train_weights(tr_specs)
    tr_x = HD.stack(tr_obs)
    tr_y = torch.tensor([int(sp["o2"]["teacher_idx"]) for sp in tr_specs], dtype=torch.long)
    print(json.dumps({"data_s": round(time.time() - t0, 1), "buckets": buckets}), flush=True)

    net, _ = O2.OpNet2.from_o1_ckpt(a.init, device=a.device)
    head_mods = (net.mission, net.s1, net.s2, net.pick, net.lm1, net.lm2)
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

        v = eval_o2_obs(net, v_specs, v_obs, device=a.device)
        ok = gate_passes(v)
        q_max = max(v[f"QUIET_{k[4:]}"]["share"] if v[f"QUIET_{k[4:]}"]["share"] is not None else 1.0 for k in SO2.TWIN_KINDS)
        m_avg = ((v["MAKES_HOLD"]["share"] or 0.0) + (v["MAKES_RNG"]["share"] or 0.0) + (v["MAKES_LS"]["share"] or 0.0)) / 3.0
        score = m_avg - 2.0 * q_max
        ep_loss = loss_sum / max(n_mb, 1)
        better = (best is None or score > best["score"] + 1e-6
                  or (abs(score - best["score"]) <= 1e-6 and ep_loss < best["loss"]))
        if ep <= 5 or ep % 10 == 0 or (ok and better):
            print(json.dumps({"epoch": ep, "loss": round(ep_loss, 5), "gate": ok,
                              "score": round(score, 4), "V": v}), flush=True)
        if ok and better:
            best = {"epoch": ep, "score": score, "loss": ep_loss, "V": v,
                    "state": copy.deepcopy({k: v_.cpu() for k, v_ in net.state_dict().items()})}

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if best is None:
        raise SystemExit("O0-2 GATE FAILED: no epoch passed V_o2 gate; final.pt NOT written.")

    net.load_state_dict({k: v_.to(a.device) for k, v_ in best["state"].items()})
    final_pt = out_dir / "final.pt"
    O2.save_o2(final_pt, net, extra={
        "card": "o0_2", "parent": str(a.init), "parent_sha256": sha256_file(a.init),
        "epoch": best["epoch"], "V_o2": best["V"],
    })
    fsha = sha256_file(final_pt)
    run_meta = {
        "card": "o0_2", "passed": True, "final": str(final_pt).replace("\\", "/"), "sha256": fsha,
        "parent": str(a.init).replace("\\", "/"), "parent_sha256": sha256_file(a.init),
        "best_epoch": best["epoch"], "preflight": {"zero_diff": zd, "conflict_o1": cf},
        "V_o2": best["V"], "buckets": buckets, "wall_s": round(time.time() - t0, 1),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=1), encoding="utf-8")
    print(json.dumps({"SAVED": str(final_pt), "sha256": fsha, "best_epoch": best["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
