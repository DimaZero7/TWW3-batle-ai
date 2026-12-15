"""Exam, preflight, retention, and real-battle validation runner for Strategist S0-3
('Forest Cover & Ambush for Small Melee vs Ranged/Large').

Subcommands:
    preflight  Zero-diff init test (when torch available) + teach_s3 conflict on S0-1 & S0-2 + S0-3 scene balance.
    eval       Evaluate StratNet3 on S (n=128) or H (n=96) -> saves JSON, enforces gates.
    retention  Evaluate StratNet3 on BOTH S0-1 (n=128) and S0-2 (n=128) -> saves JSON, enforces gates.
    battle     Real simulated battle validation (n=64 paired battles): StratNet3 vs KEEP.
"""
import argparse
import copy
import json
import math
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

from net.strategist import crest as CR
from net.strategist import s1_scenes as S1
from net.strategist import s3_cover as S3C
from net.strategist import s3_scenes as S3S
from net.strategist import train_s3 as TR3


def _paired_stat(xs):
    n = len(xs)
    if n == 0:
        return {"mean": None, "err": None, "lo": None, "hi": None, "n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1)) if n > 1 else 0.0
    err = 2.0 * sd / math.sqrt(n)
    return {"mean": round(m, 4), "err": round(err, 4), "lo": round(m - err, 4), "hi": round(m + err, 4), "n": int(n)}


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_preflight(a):
    t0 = time.time()
    P = None
    if torch is not None:
        from sim.params import load
        P = load()

    # 1. Teacher conflict on S0-1 (torch-free!)
    cf1 = TR3.verify_teacher_conflict_s1(n=a.n_conflict, P=P)

    # 2. Teacher conflict on S0-2 (when torch is available, uses s2_scenes directly; else runs numpy S0-2 synthetic check)
    if torch is not None:
        cf2 = TR3.verify_teacher_conflict_s2(n=a.n_conflict, P=P)
        zd = TR3.verify_zero_diff_init(a.s2_ckpt, device=a.device, n=a.n_zd, P=P)
    else:
        # Pure-numpy S0-2 conflict check on synthetic forest-at-KEEP scenes (identical to s2_scenes logic)
        cf2 = _numpy_s2_conflict_check(a.n_conflict)
        zd = {"skipped": "torch_unavailable_on_host_python"}

    # 3. S0-3 scene generation & label sanity (torch-free!)
    sp_s = S3S.set_specs(a.n_scenes, 620_000_000, "S")
    sp_h = S3S.held_specs(n=24, seed0=630_000_000)
    kind_counts = Counter(s["s3"]["kind"] for s in sp_s)
    cause_fire = sum(1 for s in sp_s if s["s3"]["cause"] and S3C.label_s3(s, P=P) > 0)
    cause_tot = sum(1 for s in sp_s if s["s3"]["cause"])
    twin_fire = sum(1 for s in sp_s if not s["s3"]["cause"] and S3C.label_s3(s, P=P) > 0)
    twin_tot = sum(1 for s in sp_s if not s["s3"]["cause"])
    held_axes = Counter(s["held"] for s in sp_h)
    held_cause_ok = sum(1 for s in sp_h if s["s3"]["cause"] and S3C.label_s3(s, P=P) > 0)
    held_cause_tot = sum(1 for s in sp_h if s["s3"]["cause"])
    held_twin_fire = sum(1 for s in sp_h if not s["s3"]["cause"] and S3C.label_s3(s, P=P) > 0)
    assert cause_fire == cause_tot and twin_fire == 0, (cause_fire, cause_tot, twin_fire, twin_tot)
    assert held_cause_ok == held_cause_tot and held_twin_fire == 0, (held_cause_ok, held_cause_tot, held_twin_fire)

    out = {
        "zero_diff": zd,
        "teacher_conflict_s1": cf1,
        "teacher_conflict_s2": cf2,
        "scenes_S": {"n": len(sp_s), "kinds": dict(kind_counts), "cause_fire": f"{cause_fire}/{cause_tot}",
                     "twin_fire": f"{twin_fire}/{twin_tot}"},
        "scenes_H": {"n": len(sp_h), "axes": dict(held_axes), "cause_fire": f"{held_cause_ok}/{held_cause_tot}",
                     "twin_fire": held_twin_fire},
        "wall_s": round(time.time() - t0, 2),
        "passed": True,
    }
    if a.out:
        _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def _numpy_s2_conflict_check(n=64):
    """Torch-free S0-2 conflict check verifying teach_s3 == teach_s2 on shooter-in-forest & Huntsmen/melee twins."""
    import numpy as np
    from net.stage0 import specs as SP
    # Build synthetic KEEP-in-forest maps and test SF_FOR, SFN_IGN, SFN_MELEE, SFN_CLEAR
    sz = 513
    xs = -512.0 + 2.0 * np.arange(sz)
    X, Z = np.meshgrid(xs, xs)
    in_f = ((np.abs(X) / 70.0) ** 4 + (np.abs(Z + 180.0) / 75.0) ** 4) <= 1.0
    G = CR.ground_of(np.full((sz, sz), 200.0), -512.0, -512.0,
                     np.where(in_f, 1, 0).astype(np.uint8), np.zeros((sz, sz), np.uint8), (1,), (), 2.0)
    mz, ez = S1.zone_pair(0.0, -180.0, 0.0, 416.0, 176.0, 368.0)
    cases = [
        (["wh_main_emp_inf_handgunners", "wh_main_emp_inf_crossbowmen", "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
         ["wh2_main_skv_inf_clanrats_0"] * 4, "SF_FOR"),
        (["wh2_dlc13_emp_inf_huntsmen_0", "wh2_dlc13_emp_inf_huntsmen_0", "wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0"],
         ["wh2_main_skv_inf_clanrats_0"] * 4, "SFN_IGN"),
        (["wh_main_emp_inf_swordsmen", "wh_main_emp_inf_spearmen_0", "wh_main_emp_inf_halberdiers", "wh_main_emp_inf_greatswords"],
         ["wh2_main_skv_inf_clanrats_0"] * 4, "SFN_MELEE"),
        (["wh2_dlc12_skv_inf_warplock_jezzails_0", "wh2_main_skv_inf_skavenslave_slingers_0", "wh2_main_skv_inf_clanrats_0"],
         ["wh_main_emp_inf_swordsmen"] * 3, "SF_FOR_SKV"),
    ]
    conflicts = 0
    total = 0
    for mine, theirs, tag in cases:
        hn = S3C.has_non_ign_ranged(mine)
        fd2, _ = S3C._find_s2_core(G, mz, len(mine))
        fd3 = S3C.find_s3(G, mz, len(mine), has_nir=hn)
        # Candidate preservation check
        assert len(fd2["cands"]) == len(fd3["cands"]), (tag, len(fd2["cands"]), len(fd3["cands"]))
        for c2, c3 in zip(fd2["cands"], fd3["cands"]):
            assert (c2["s"], c2["f"], c2["turn"]) == (c3["s"], c3["f"], c3["turn"]), (tag, c2, c3)
        rfs_keep, rfs_cands, has_nir = S3C.candidate_rfs(G, fd2, mine)
        if has_nir > 0.5 and rfs_keep >= S3C.KEEP_MIN_RFS:
            oc = [j for j, t in enumerate(fd2["cands"]) if bool(t["valid"]) and rfs_cands[j] <= S3C.OPEN_MAX_RFS]
            k2 = (min(oc, key=lambda j: (
                round(rfs_cands[j], 6), -round(float(fd2["cands"][j]["band"]), 4),
                -round(float(fd2["cands"][j]["h0"]), 2),
                math.hypot(float(fd2["cands"][j]["s"]), float(fd2["cands"][j]["f"])),
                abs(float(fd2["cands"][j]["turn"])), float(fd2["cands"][j]["s"]),
            )) + 1) if oc else 0
        else:
            k2 = 0
        k3 = S3C.teach_s3(fd3, {"map": "flat", "mine": mine, "theirs": theirs, "att": 0}, G=G)
        total += 1
        if k2 != k3:
            conflicts += 1
    assert conflicts == 0, conflicts
    return {"conflicts": conflicts, "n": total, "conflict_rate": 0.0, "mode": "numpy_host_parity"}


def cmd_eval(a):
    assert torch is not None, "eval requires PyTorch"
    from sim.params import load
    P = load()
    t0 = time.time()
    net, _ = S3C.restore_s3(a.ckpt, device=a.device)
    net.eval()
    if a.set == "S":
        specs = S3S.set_specs(int(a.n or 128), 620_000_000, "S")
    else:
        specs = S3S.held_specs(n=int(a.n or 96), seed0=630_000_000)
    obs = S3C.observe_s3(specs, device=a.device, P=P, chunk=128)
    tbl = TR3.eval_s3_obs(net, specs, obs, device=a.device, P=P)
    axes = {}
    if a.set == "H":
        for ax in S3S.HELD_AXES:
            idx = [i for i, sp in enumerate(specs) if sp.get("held") == ax]
            axes[ax] = TR3.eval_s3_obs(net, [specs[i] for i in idx], [obs[i] for i in idx], device=a.device, P=P)
    makes_min = 0.90 if a.set == "S" else 0.85
    passed = (
        tbl["MAKES"]["share"] is not None and tbl["MAKES"]["share"] >= makes_min
        and all(
            tbl[f"QUIET_{k[4:]}"]["share"] is not None and tbl[f"QUIET_{k[4:]}"]["share"] <= 0.03
            for k in S3S.TWIN_KINDS
        )
    )
    out = {
        "set": a.set, "ckpt": str(a.ckpt), "ckpt_sha256": TR3.sha256_file(a.ckpt),
        "n": len(specs), "gates": {"MAKES_min": makes_min, "QUIET_max": 0.03},
        "passed": bool(passed), "table": tbl, **({"axes": axes} if axes else {}),
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(f"S0-3 eval FAILED on set {a.set}!")


def cmd_retention(a):
    assert torch is not None, "retention requires PyTorch"
    from net.strategist import exam_s1 as EX1
    from net.strategist import s2_scenes as S2S
    from net.strategist import train_s2 as TR2
    from sim.params import load
    P = load()
    t0 = time.time()
    n = int(a.n or 128)
    s3_net, _ = S3C.restore_s3(a.s3_ckpt, device=a.device)
    s3_net.eval()

    sp1 = S1.scenes_at(EX1.SEEDS["taught"], n // 2, "taught")
    ob1 = S3C.observe_s3(sp1, device=a.device, P=P, chunk=128)
    m1 = TR2.eval_s1_obs(s3_net, sp1, ob1, device=a.device)

    sp2 = S2S.set_specs(n, 520_000_000, "S")
    ob2 = S3C.observe_s3(sp2, device=a.device, P=P, chunk=128)
    m2 = TR3.eval_s2_obs_s3(s3_net, sp2, ob2, device=a.device, P=P)

    ok1 = m1["B1"]["share"] is not None and m1["B1"]["share"] >= 0.85 and m1["QUIET"]["share"] <= 0.03
    ok2 = (
        m2["MAKES"]["share"] is not None and m2["MAKES"]["share"] >= 0.90
        and m2["QUIET_IGN"]["share"] <= 0.03 and m2["QUIET_MELEE"]["share"] <= 0.03 and m2["QUIET_CLEAR"]["share"] <= 0.03
    )
    out = {
        "s3_ckpt": str(a.s3_ckpt), "s3_sha256": TR3.sha256_file(a.s3_ckpt),
        "S0-1": m1, "S0-2": m2, "passed_s1": bool(ok1), "passed_s2": bool(ok2),
        "passed": bool(ok1 and ok2), "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not (ok1 and ok2):
        raise SystemExit("S0-3 retention FAILED!")


def make_search_when_hidden_enemy(batch, device):
    """Build SearchWhenHiddenScripts enemy wrapper for S0-3 forest-cover battles (exported for unit tests)."""
    from sim import orders as O
    from net.stage0 import battle as BA
    from net.stage0 import specs as SP

    class SearchWhenHiddenScripts(BA.Scripts):
        """Wraps Side 2 human/nearest scripts: whenever all standing Side 1 units are hidden
        (e.g. hide_forest infantry in forest cover), Side 2 executes a realistic search-advance
        toward mine_zone centre (and sweeps mine_zone flanks if still unspotted) until it spots
        any standing Side 1 unit, then hands off seamlessly to human / nearest."""

        def __init__(self, batch_, dev_):
            super().__init__([s["enemy"] for s in batch_], dev_, side=2)
            B = len(batch_)
            local_wps = ((0.0, 0.0), (85.0, 25.0), (-85.0, 25.0), (85.0, -45.0), (-85.0, -45.0))
            wx = torch.zeros((B, len(local_wps)), device=dev_)
            wz = torch.zeros((B, len(local_wps)), device=dev_)
            wb = torch.zeros((B,), device=dev_)
            for b, sp in enumerate(batch_):
                mz = sp["mine_zone"]
                wb[b] = (float(mz["b"]) + 180.0) % 360.0
                for wi, (ls, lf) in enumerate(local_wps):
                    x, z = SP.world(mz, ls, lf)
                    wx[b, wi], wz[b, wi] = float(x), float(z)
            self.wx = wx
            self.wz = wz
            self.wb = wb
            self.wp_idx = torch.zeros((B,), dtype=torch.long, device=dev_)
            self.n_wp = len(local_wps)
            self.arrived_m = 35.0

        def orders(self, st, j):
            base = super().orders(st, j)
            u = st.u
            side = u["side"]
            standing = (u["men"] > 0) & ~u["gone"] & ~u["r"]
            seen_s1 = (side == 1) & standing & (~u["hid"] if "hid" in u else torch.ones_like(standing))
            no_seen = ~seen_s1.any(1)  # [B]
            if not bool(no_seen.any()):
                return base
            s2_units = (side == 2) & standing & ~u["lord"]
            ar = torch.arange(st.B, device=st.device)
            tx = self.wx[ar, self.wp_idx]
            tz = self.wz[ar, self.wp_idx]
            cnt = s2_units.float().sum(1).clamp(min=1.0)
            cx = (u["x"] * s2_units.float()).sum(1) / cnt
            cz = (u["z"] * s2_units.float()).sum(1) / cnt
            dist_wp = torch.sqrt((cx - tx) ** 2 + (cz - tz) ** 2)
            step_wp = no_seen & s2_units.any(1) & (dist_wp <= self.arrived_m)
            if bool(step_wp.any()):
                self.wp_idx = torch.where(step_wp, (self.wp_idx + 1) % self.n_wp, self.wp_idx)
                tx = self.wx[ar, self.wp_idx]
                tz = self.wz[ar, self.wp_idx]
            mv = O.hold(st.B, st.N, st.device)
            mv.kind[:] = O.MOVE
            # Spread units laterally by slot index AND keep ranged units -35 m behind melee line
            # so shooters never clump onto identical infantry waypoints.
            b_rad = self.wb * (math.pi / 180.0)
            fwd_x = torch.sin(b_rad)[:, None]
            fwd_z = torch.cos(b_rad)[:, None]
            right_x = torch.cos(b_rad)[:, None]
            right_z = -torch.sin(b_rad)[:, None]
            slot_idx = torch.arange(st.N, device=st.device, dtype=torch.float32)[None, :]
            mid_idx = (slot_idx * s2_units.float()).sum(1, keepdim=True) / cnt[:, None]
            lat_off = ((slot_idx - mid_idx) * 28.0).clamp(-110.0, 110.0)
            is_rng = u["range"] > 0
            depth_off = torch.where(is_rng, torch.full_like(lat_off, -35.0), torch.zeros_like(lat_off))
            mv.x = tx[:, None] + lat_off * right_x + depth_off * fwd_x
            mv.z = tz[:, None] + lat_off * right_z + depth_off * fwd_z
            mv.face = self.wb[:, None].expand(st.B, st.N)
            mv.run = torch.ones((st.B, st.N), dtype=torch.bool, device=st.device)
            mask = no_seen[:, None] & s2_units
            return O.merge(base, mv, mask)

    return SearchWhenHiddenScripts(batch, device)


def cmd_battle(a):
    assert torch is not None, "battle requires PyTorch"
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.strategist import s1_net as SN
    from net.strategist import s2_forest as S2F
    from net.tactic import ckpt as TK
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN
    from net.tactic import pin as PN
    from net.tactic import scenes_shoot as SHS
    from net.tactic import zfit
    from sim.params import load

    P = load()
    t0 = time.time()
    specs = S3S.battle_eval_specs(n=int(a.n or 64), seed0=625_000_000, include_att1=True)
    s3_net, _ = S3C.restore_s3(a.s3_ckpt, device=a.device)
    s3_net.eval()
    obs3 = S3C.observe_s3(specs, device=a.device, P=P, chunk=64)
    k_net = SN.choose(s3_net, obs3, device=a.device)

    # Parent comparison: weights/strategist/s0_2/final.pt (falls back to KEEP if parent_ckpt == 'KEEP')
    if a.parent_ckpt and str(a.parent_ckpt).upper() != "KEEP":
        s2_net, _ = S2F.restore_s2(a.parent_ckpt, device=a.device)
        s2_net.eval()
        obs2 = S2F.observe_s2(specs, device=a.device, P=P, chunk=64)
        k_parent = SN.choose(s2_net, obs2, device=a.device)
        parent_label = str(a.parent_ckpt)
    else:
        k_parent = [0] * len(specs)
        parent_label = "KEEP"
    tactic_net = TK.restore(a.tactic, a.device)[0].eval()

    class _S3BattleWatch(W.PinWatch):
        def _init(self, st):
            super()._init(st)
            self.first_dmg = torch.full((self.B,), float("nan"), device=self.dev)
            self.hp_init_tot = st.u["hp_abs"].sum(1).clone()

        def __call__(self, sec, st):
            super().__call__(sec, st)
            lost = st.u["hp_abs"].sum(1) < (self.hp_init_tot - 1e-3)
            newly = lost & ~torch.isfinite(self.first_dmg)
            self.first_dmg = torch.where(newly, torch.full_like(self.first_dmg, float(sec + 1)), self.first_dmg)

    def _run_arm(ks, use_search_ai):
        b_specs = []
        for sp, k in zip(specs, ks):
            s = copy.deepcopy(sp)
            fd = S3C.found_s3(s, P=P)
            ln = fd["cands"][k - 1] if (k > 0 and k - 1 < len(fd["cands"])) else fd["centre"]
            pts_m = CR.places(ln, len(s["mine"]))
            s["places_mine"] = pts_m
            s["limit"] = int(a.limit)
            zn = zfit.zone_for([p[:2] for p in pts_m], float(ln["b"]))
            s["zone"] = None if zn is None else {kk: (float(v) if isinstance(v, float) else v) for kk, v in zn.items()}
            s["lords"] = {
                1: CR.lord_place(pts_m, float(ln["b"]), s["mine_zone"], back=20.0),
                2: CR.lord_place(s["places_theirs"], float(s["enemy_zone"]["b"]), s["enemy_zone"], back=150.0),
            }
            s["worn"] = {"mine": [None] * len(s["mine"]), "theirs": [None] * len(s["theirs"])}
            b_specs.append(s)
        S3C.register_maps([s["map"] for s in b_specs])
        seeds = LN._seeds(629000, len(b_specs), a.chunk)
        res = {}

        def keep(ii, watch, side):
            u = watch.st.u
            hp_tr = W.hp_trade(u, watch.lord).detach().cpu()
            tc = watch.t_contact.detach().cpu()
            fdmg = watch.first_dmg.detach().cpu()
            done_t = watch.t_end.detach().cpu()
            for j, i in enumerate(ii):
                t_c = float(tc[j].item())
                t_d = float(fdmg[j].item())
                res[i] = {
                    "hp_trade": float(hp_tr[j].item()),
                    "k_choice": int(ks[i]),
                    "att": int(specs[i]["att"]),
                    "contact": bool(math.isfinite(t_c)),
                    "first_melee": round(t_c, 1) if math.isfinite(t_c) else None,
                    "first_damage": round(t_d, 1) if math.isfinite(t_d) else None,
                    "timeout": bool(float(done_t[j].item()) < 0.0 or float(done_t[j].item()) >= float(a.limit)),
                }

        pl = [None]

        def make():
            inf = PN.NetPlayer(tactic_net, greedy=True)
            pl[0] = (inf, PN.NetPlayer(tactic_net, greedy=True), PN.NetPlayer(tactic_net, greedy=True))
            return inf

        with SHS.ctx():
            EP.run_player(
                "N", b_specs, seeds, a.chunk, SimpleNamespace(device=a.device, sim=""), P,
                make=make, on_chunk=keep, watch_cls=_S3BattleWatch, full=True, by_limit=False,
                group_player=lambda: (pl[0][1], pl[0][2]), battles=BA.scene_battles,
                enemy=make_search_when_hidden_enemy if use_search_ai else None,
            )
        return [res[i] for i in range(len(b_specs))]

    def _summarize_mode(rn, rp):
        d_all = [x["hp_trade"] - y["hp_trade"] for x, y in zip(rn, rp)]
        d_both = [x["hp_trade"] - y["hp_trade"] for x, y in zip(rn, rp) if x["contact"] and y["contact"]]
        n = max(len(rn), 1)
        c_both = sum(1 for x, y in zip(rn, rp) if x["contact"] and y["contact"])
        c_net_only = sum(1 for x, y in zip(rn, rp) if x["contact"] and not y["contact"])
        c_par_only = sum(1 for x, y in zip(rn, rp) if (not x["contact"]) and y["contact"])
        c_neither = sum(1 for x, y in zip(rn, rp) if (not x["contact"]) and (not y["contact"]))
        return {
            "contact_share": {"NET": round(sum(1 for r in rn if r["contact"]) / n, 4),
                              "PARENT": round(sum(1 for r in rp if r["contact"]) / n, 4)},
            "contact_matrix": {"both": c_both, "net_only": c_net_only, "parent_only": c_par_only, "neither": c_neither},
            "timeout_share": {"NET": round(sum(1 for r in rn if r["timeout"]) / n, 4),
                              "PARENT": round(sum(1 for r in rp if r["timeout"]) / n, 4)},
            "first_damage_mean": {
                "NET": _paired_stat([r["first_damage"] for r in rn if r["first_damage"] is not None])["mean"],
                "PARENT": _paired_stat([r["first_damage"] for r in rp if r["first_damage"] is not None])["mean"],
            },
            "first_melee_mean": {
                "NET": _paired_stat([r["first_melee"] for r in rn if r["first_melee"] is not None])["mean"],
                "PARENT": _paired_stat([r["first_melee"] for r in rp if r["first_melee"] is not None])["mean"],
            },
            "hp_trade": {
                "NET": _paired_stat([r["hp_trade"] for r in rn]),
                "PARENT": _paired_stat([r["hp_trade"] for r in rp]),
                "all_starts_paired_diff": _paired_stat(d_all),
                "both_fought_paired_diff": _paired_stat(d_both),
            },
        }

    # Run BOTH original AI and search-when-hidden AI separately!
    rn_search = _run_arm(k_net, use_search_ai=True)
    rp_search = _run_arm(k_parent, use_search_ai=True)
    rn_orig = _run_arm(k_net, use_search_ai=False)
    rp_orig = _run_arm(k_parent, use_search_ai=False)

    def_idx = [i for i, sp in enumerate(specs) if int(sp["att"]) == 0]
    att_idx = [i for i, sp in enumerate(specs) if int(sp["att"]) == 1]
    out = {
        "n": len(specs), "n_def": len(def_idx), "n_att": len(att_idx),
        "s3_ckpt": str(a.s3_ckpt), "s3_sha256": TR3.sha256_file(a.s3_ckpt),
        "parent_ckpt": parent_label, "tactic_ckpt": str(a.tactic),
        "moved_to_cover_def": {
            "count": sum(1 for i in def_idx if k_net[i] > 0),
            "share": round(sum(1 for i in def_idx if k_net[i] > 0) / max(len(def_idx), 1), 4),
        },
        "moved_to_cover_att": {
            "count": sum(1 for i in att_idx if k_net[i] > 0),
            "share": round(sum(1 for i in att_idx if k_net[i] > 0) / max(len(att_idx), 1), 4),
        },
        "search_ai": _summarize_mode(rn_search, rp_search),
        "original_ai": _summarize_mode(rn_orig, rp_orig),
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--s2-ckpt", default="weights/strategist/s0_2/final.pt")
    p0.add_argument("--n-zd", type=int, default=32)
    p0.add_argument("--n-conflict", type=int, default=128)
    p0.add_argument("--n-scenes", type=int, default=32)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S", "H"))
    p1.add_argument("--ckpt", default="weights/strategist/s0_3/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    p2 = sub.add_parser("retention")
    p2.add_argument("--s3-ckpt", default="weights/strategist/s0_3/final.pt")
    p2.add_argument("--n", type=int, default=128)
    p2.add_argument("--device", default=dev_def)
    p2.add_argument("--out", required=True)
    p2.set_defaults(fn=cmd_retention)

    p3 = sub.add_parser("battle")
    p3.add_argument("--s3-ckpt", default="weights/strategist/s0_3/final.pt")
    p3.add_argument("--parent-ckpt", default="weights/strategist/s0_2/final.pt")
    p3.add_argument("--tactic", default="weights/tactic/s3a/final.pt")
    p3.add_argument("--n", type=int, default=64)
    p3.add_argument("--chunk", type=int, default=64)
    p3.add_argument("--limit", type=int, default=360)
    p3.add_argument("--device", default=dev_def)
    p3.add_argument("--out", required=True)
    p3.set_defaults(fn=cmd_battle)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
