"""Exam, preflight, retention, and live combined-arms battle runner for Operative O0-3
('Ranged Standoff LR Under Own Ranged Superiority').

Subcommands:
    preflight  teach_o3 unit table + O0-1/O0-2 teacher_conflict == 0.0 + zero_diff == 0.0 (when torch available)
               + disjoint train/held range verification + non-deploy ptr mix + O0-3 scene balance.
    eval       Evaluate OpNet3 on S (n=192) or H (n=96) -> saves JSON, enforces gates.
    retention  Evaluate OpNet3 on O0-2 S (n=192) -> saves JSON, enforces gates.
    battle     Paired live combined-arms (infantry + shooters + lord) battles O0-3 vs O0-2,
               logging shooters_with_target, first_volley_s, hp_trade, timeout, contact, and ammo-loss exit.
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from net.operative import o2_assault as O2
from net.operative import o3_standoff as O3
from net.operative import scenes_o2 as SO2
from net.operative import scenes_o3 as SO3
from net.operative import train_o3 as TRO3


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_preflight(a):
    t0 = time.time()
    tbl = O3.table_o3()
    cf = TRO3.verify_teacher_conflict_o1_o2()

    if torch is not None:
        from sim.params import load
        P = load()
        zd = TRO3.verify_zero_diff_init(a.parent_ckpt, device=a.device, n=a.n_zd, P=P)
    else:
        zd = {"skipped": "torch_unavailable_on_host_python"}

    sp_tr = SO3.set_specs(40, 750_000_000, "train")
    sp_s = SO3.set_specs(int(a.n_scenes), 770_000_000, "S")
    sp_h = SO3.held_specs(n=96, seed0=780_000_000)

    # Assert strict range disjointness: train <= 145 m, held==range_m >= 160 m
    tr_max_r = max(O3.own_eff_range_keys(s["mine"]) for s in sp_tr)
    h_rng_min = min(O3.own_eff_range_keys(s["mine"]) for s in sp_h if s["held"] == "range_m")
    assert tr_max_r <= 145.0, f"Range leak into train: max={tr_max_r}m > 145m"
    assert h_rng_min >= 160.0, f"Held range_m too short: min={h_rng_min}m < 160m"

    # Assert 0 geometry-vs-label mismatches across full S (192) + H (96) when torch is available!
    if torch is not None:
        sp_s_full = SO3.set_specs(192, 770_000_000, "S")
        TRO3.observe_o3_specs(sp_s_full, device=a.device, P=P, chunk=64, verify_labels=True)
        TRO3.observe_o3_specs(sp_h, device=a.device, P=P, chunk=64, verify_labels=True)
        geom_verify = {"S_n": len(sp_s_full), "H_n": len(sp_h), "mismatches": 0, "passed": True}
    else:
        geom_verify = {"skipped": "torch_unavailable_on_host_python"}

    ptrs_s = Counter(s["o3"]["snap_order"]["ptr"] for s in sp_s)
    assert ptrs_s["deploy"] < len(sp_s), f"O0-3 S set is 100% deploy: {dict(ptrs_s)}"

    kinds_s = Counter(s["o3"]["kind"] for s in sp_s)
    labels_s = Counter(s["o3"]["teacher"] or "KEEP" for s in sp_s)
    axes_h = Counter(s["held"] for s in sp_h)
    labels_h = Counter(s["o3"]["teacher"] or "KEEP" for s in sp_h)

    out = {
        "table_o3_passed": len(tbl),
        "zero_diff": zd,
        "teacher_conflict_o1_o2": cf,
        "geom_label_verify": geom_verify,
        "range_disjoint": {"train_max_m": tr_max_r, "held_range_min_m": h_rng_min, "passed": True},
        "scenes_S": {"n": len(sp_s), "kinds": dict(kinds_s), "labels": dict(labels_s), "ptrs": dict(ptrs_s)},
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
    net, _ = O3.restore_o3(a.ckpt, device=a.device)
    net.eval()
    if a.set == "S":
        specs = SO3.set_specs(int(a.n or 192), 770_000_000, "S")
    else:
        specs = SO3.held_specs(n=int(a.n or 96), seed0=780_000_000)
    obs, metas = TRO3.observe_o3_specs(specs, device=a.device, P=P, chunk=64, verify_labels=True, return_meta=True)
    tbl, errors = TRO3.eval_o3_obs(net, specs, obs, device=a.device, metas=metas, collect_errors=True)
    axes = {}
    if a.set == "H":
        for ax in SO3.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            axes[ax] = TRO3.eval_o3_obs(net, [specs[i] for i in idx], [obs[i] for i in idx], device=a.device)
    m_min = 0.90 if a.set == "S" else 0.85
    ae_ok = (tbl["AMMO_EXIT"]["n"] == 0) or (tbl["AMMO_EXIT"]["share"] is not None and tbl["AMMO_EXIT"]["share"] >= m_min)
    passed = (
        tbl["MAKES_LR"]["share"] is not None and tbl["MAKES_LR"]["share"] >= m_min
        and tbl["BAL_LS"]["share"] is not None and tbl["BAL_LS"]["share"] >= m_min
        and ae_ok
        and all(tbl[f"QUIET_{k[4:]}"]["share"] is not None and tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03
                for k in SO3.QUIET_TWIN_KINDS)
    )
    out = {
        "set": a.set, "ckpt": str(a.ckpt), "ckpt_sha256": TRO3.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "table": tbl,
        **({"axes": axes} if axes else {}),
        "n_errors": len(errors),
        "errors": errors,
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"O0-3 eval FAILED on set {a.set}!")


def cmd_retention(a):
    assert torch is not None, "retention requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    net, _ = O3.restore_o3(a.ckpt, device=a.device)
    net.eval()
    specs = SO2.set_specs(int(a.n or 192), 720_000_000, "S", include_ls=True)
    obs = TRO3.observe_o3_specs(specs, device=a.device, P=P, chunk=64)
    tbl = TRO3.eval_o2_on_o3(net, specs, obs, device=a.device)
    passed = (
        tbl["MAKES_HOLD"]["share"] >= 0.90
        and tbl["MAKES_RNG"]["share"] >= 0.90
        and tbl["MAKES_LS"]["share"] >= 0.90
        and all(tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03 for k in SO2.TWIN_KINDS)
    )
    out = {
        "ckpt": str(a.ckpt), "ckpt_sha256": TRO3.sha256_file(a.ckpt),
        "n": len(specs), "passed": bool(passed), "O0-2": tbl,
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("O0-3 retention on O0-2 FAILED!")


def _run_o3_battles(specs, side_fn, tac_ckpt, device, P, chunk=32):
    """Run paired combined-arms battles (infantry + shooters + lord, ranged_group=True, lord_script='group')
    collecting shooters_with_target, first_volley_s, hp_trade, contact, timeout, and LR/LS/LM counts."""
    from sim import battle as SB
    from sim import orders as O
    from net.matchup import duel as DU
    from net.operative import sally as SA
    from net.stage0 import battle as BA
    from net.stage0 import cfg as scfg
    from net.stage0 import watch as W
    from net.tactic import ckpt as TCK
    from net.tactic import pin as PN
    from net.tactic import raw as TR
    from net.tactic import shootgrp as SG

    tac_net = TCK.restore(tac_ckpt, device=device)[0].eval() if tac_ckpt else None
    sim_step = SB.stepper(device, compile=None)
    steps = round(1.0 / P.dt)
    gen = scfg()["general"]
    rows = []
    for a in range(0, len(specs), chunk):
        part = specs[a:a + chunk]
        ps = max(BA.PER_SIDE, max(max(len(s["mine"]), len(s["theirs"])) for s in part) + 1)
        B = len(part)
        tac_p = PN.NetPlayer(tac_net, greedy=True) if tac_net is not None else PN.Keep()
        s1 = side_fn(tac_p, part)
        s2 = SA.Enemy(part, device, ps)
        w = W.Watch(P, gen, chain=s1)
        maps = [s["map"] for s in part]
        st, card = DU.build(BA.NAME, BA.scene_battles(part), device, P, ps, maps=maps)
        u0 = st.u
        hp1_0 = (u0["hp_abs"] * (u0["side"] == 1)).sum(1).clamp(min=1.0).clone()
        hp2_0 = (u0["hp_abs"] * (u0["side"] == 2)).sum(1).clamp(min=1.0).clone()
        am0 = u0["a"].clone()
        rng_m1 = (u0["side"] == 1) & ~u0["lord"] & SG.is_missile_infantry(card)

        # Apply empty_ammo if spec requests ammo-exit check
        for b, sp in enumerate(part):
            ea = sp.get("empty_ammo")
            if ea:
                for j, on in enumerate(ea.get("mine") or []):
                    if on:
                        u0["a"][b, 1 + j] = 0.0
                        am0[b, 1 + j] = 0.0

        s1.start(st, P, device, card, None)
        s2.start(st, P, device, card, None)
        seer = TR.Seer(P)
        first_volley = [None] * B
        swt_sum = [0.0] * B
        swt_n = [0] * B
        entered_lr = [False] * B
        depleted_sec = [None] * B
        exited_lr_to = [None] * B
        exited_lr_sec = [None] * B
        limit = max(int(s.get("limit", 360)) for s in part)

        for sec in range(limit):
            if bool(st.done.all()):
                break
            raw = seer.raw(st)
            s1.tick(st, raw)
            s1.second(st)
            # Authentic live ammo-exit test: wait until operative enters LR with live ammo,
            # THEN deplete own shooters' ammo and record the first true LR -> LS/LM transition!
            for b, sp in enumerate(part):
                if not sp.get("deplete_after_lr", False) or bool(st.done[b]):
                    continue
                ord_b = s1.level.order[b] if hasattr(s1, "level") else None
                ptr_b = ord_b["ptr"] if ord_b is not None else None
                if not entered_lr[b] and ptr_b == "LR":
                    entered_lr[b] = True
                    depleted_sec[b] = sec
                    st.u["a"][b, rng_m1[b]] = 0.0
                elif entered_lr[b] and depleted_sec[b] is not None and sec > depleted_sec[b] and exited_lr_to[b] is None:
                    if ptr_b in ("LS", "LM"):
                        exited_lr_to[b] = ptr_b
                        exited_lr_sec[b] = sec
            if sec >= 30 and sec % 5 == 0:
                u = st.u
                for b in range(B):
                    if bool(st.done[b]):
                        continue
                    sh = rng_m1[b] & (u["men"][b] > 0) & ~u["r"][b] & (u["a"][b] > 0)
                    if bool(sh.any()):
                        en = (u["side"][b] == 2) & (u["men"][b] > 0) & ~u["r"][b]
                        if bool(en.any()):
                            dmat = torch.cdist(
                                torch.stack([u["x"][b], u["z"][b]], -1),
                                torch.stack([u["x"][b], u["z"][b]], -1),
                            )
                            in_r = (dmat[sh][:, en] <= u["range"][b, sh, None]).any(1)
                            swt_sum[b] += float(in_r.float().mean().item())
                            swt_n[b] += 1
                    if first_volley[b] is None and bool((rng_m1[b] & (u["a"][b] < am0[b] - 1e-3)).any()):
                        first_volley[b] = sec
            for j in range(steps):
                o1 = s1.orders(st, j)
                o2 = s2.orders(st, j)
                sim_step(st, O.merge(o1, o2, st.u["side"] == 2), P)
            s1.end_second()
            w(sec, st)

        u = st.u
        hp1 = (u["hp_abs"] * (u["side"] == 1)).sum(1) / hp1_0
        hp2 = (u["hp_abs"] * (u["side"] == 2)).sum(1) / hp2_0
        trades = (hp1 - hp2).detach().cpu().tolist()
        tc = w.t_contact.detach().cpu().tolist()
        for b, sp in enumerate(part):
            b_ticks = [t for t in s1.ticks if t[0] == b]
            ptrs = [O3.POINTERS_O3[t[3]] for t in b_ticks if t[3] >= 0 and t[3] < len(O3.POINTERS_O3)]
            rows.append({
                "seed": int(sp["seed"]),
                "hp_trade": round(float(trades[b]), 4),
                "contact": bool(math.isfinite(tc[b])),
                "t_contact": None if not math.isfinite(tc[b]) else round(float(tc[b]), 1),
                "timeout": not bool(st.done[b].item()),
                "first_volley_s": first_volley[b],
                "shooters_with_target": round(swt_sum[b] / max(swt_n[b], 1), 4),
                "n_lr": sum(1 for p in ptrs if p == "LR"),
                "n_ls": sum(1 for p in ptrs if p == "LS"),
                "n_lm": sum(1 for p in ptrs if p == "LM"),
                "entered_lr": bool(entered_lr[b]),
                "depleted_sec": depleted_sec[b],
                "exited_lr_to": exited_lr_to[b],
                "exited_lr_sec": exited_lr_sec[b],
            })
    return rows


def cmd_battle(a):
    assert torch is not None, "battle requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    specs = SO3.battle_eval_specs(n=int(a.n), seed0=775_000_000, empty_ammo=False)
    ammo_specs = SO3.battle_eval_specs(n=max(4, int(a.n) // 4), seed0=776_000_000, empty_ammo=True)

    # Fail loudly if checkpoints do not exist (never silently fall back to teacher!)
    if a.ckpt == "TEACH":
        o3_player = O3.TeachO3Player()
    else:
        if not a.ckpt or not Path(a.ckpt).is_file():
            raise FileNotFoundError(f"O0-3 checkpoint not found: {a.ckpt!r}")
        o3_net, _ = O3.restore_o3(a.ckpt, device=a.device)
        o3_player = O3.NetPlayerO3(o3_net)

    if a.o2_ckpt == "TEACH":
        o2_player = O2.TeachO2Player()
    else:
        if not a.o2_ckpt or not Path(a.o2_ckpt).is_file():
            raise FileNotFoundError(f"O0-2 checkpoint not found: {a.o2_ckpt!r}")
        ck_p = torch.load(a.o2_ckpt, map_location="cpu", weights_only=False)
        if ck_p.get("kind") == O2.KIND_O2:
            o2_net, _ = O2.restore_o2(a.o2_ckpt, device=a.device)
        else:
            o2_net, _ = O2.OpNet2.from_o1_ckpt(a.o2_ckpt, device=a.device)
        o2_player = O2.NetPlayerO2(o2_net)

    tac_ckpt = None if (not a.tactic_ckpt or a.tactic_ckpt == "KEEP") else a.tactic_ckpt
    if tac_ckpt is not None and not Path(tac_ckpt).is_file():
        raise FileNotFoundError(f"Tactic checkpoint not found: {tac_ckpt!r}")

    r_o3 = _run_o3_battles(
        specs,
        lambda tp, part: O3.O3Side(tp, o3_player, part, seed=a.seed, lord_script="group", ranged_group=True),
        tac_ckpt, a.device, P, chunk=a.chunk,
    )
    r_o2 = _run_o3_battles(
        specs,
        lambda tp, part: O2.O2Side(tp, o2_player, part, seed=a.seed, lord_script="group", ranged_group=True),
        tac_ckpt, a.device, P, chunk=a.chunk,
    )
    r_ammo = _run_o3_battles(
        ammo_specs,
        lambda tp, part: O3.O3Side(tp, o3_player, part, seed=a.seed, lord_script="group", ranged_group=True),
        tac_ckpt, a.device, P, chunk=a.chunk,
    )

    def _agg(rows):
        n = max(len(rows), 1)
        fvs = [r["first_volley_s"] for r in rows if r["first_volley_s"] is not None]
        n_ent = sum(1 for r in rows if r.get("entered_lr"))
        n_ext = sum(1 for r in rows if r.get("exited_lr_to") in ("LS", "LM"))
        return {
            "n": len(rows),
            "hp_trade": round(sum(r["hp_trade"] for r in rows) / n, 4),
            "shooters_with_target": round(sum(r["shooters_with_target"] for r in rows) / n, 4),
            "volley_share": round(len(fvs) / n, 4),
            "first_volley_s": round(sum(fvs) / len(fvs), 1) if fvs else None,
            "contact_share": round(sum(1 for r in rows if r["contact"]) / n, 4),
            "timeout_share": round(sum(1 for r in rows if r["timeout"]) / n, 4),
            "lr_share": round(sum(1 for r in rows if r["n_lr"] > 0) / n, 4),
            "lm_share": round(sum(1 for r in rows if r["n_lm"] > 0) / n, 4),
            "entered_lr_share": round(n_ent / n, 4),
            "lr_exit_after_deplete_share": round(n_ext / max(n_ent, 1), 4) if n_ent > 0 else 0.0,
        }

    diffs = [a_r["hp_trade"] - b_r["hp_trade"] for a_r, b_r in zip(r_o3, r_o2)]
    out = {
        "n": len(specs),
        "o3_player": getattr(o3_player, "name", "O3"),
        "o2_player": getattr(o2_player, "name", "O2"),
        "o3": _agg(r_o3),
        "o2": _agg(r_o2),
        "paired_diff_vs_o2": round(sum(diffs) / max(len(diffs), 1), 4),
        "ammo_exit": _agg(r_ammo),
        "per_seed": [{"seed": a_r["seed"], "o3": a_r, "o2": b_r, "diff": round(d, 4)}
                     for a_r, b_r, d in zip(r_o3, r_o2, diffs)],
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--parent-ckpt", default="weights/operative/o0_1/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-scenes", type=int, default=48)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/operative/o0_3/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("retention")
    p2.add_argument("--ckpt", default="weights/operative/o0_3/final.pt")
    p2.add_argument("--n", type=int, default=192)
    p2.add_argument("--device", default=dev_def)
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_retention)

    p3 = sub.add_parser("battle")
    p3.add_argument("--ckpt", default="weights/operative/o0_3/final.pt")
    p3.add_argument("--o2-ckpt", default="weights/operative/o0_2/final.pt")
    p3.add_argument("--tactic-ckpt", default="weights/tactic/s3a/final.pt")
    p3.add_argument("--n", type=int, default=16)
    p3.add_argument("--chunk", type=int, default=32)
    p3.add_argument("--seed", type=int, default=7703)
    p3.add_argument("--device", default=dev_def)
    p3.add_argument("--out", required=True)
    p3.set_defaults(fn=cmd_battle)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
