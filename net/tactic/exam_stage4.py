"""Exam & preflight runner for Tactic Stage 4 Complete (Packs 1-4: TI-1, TI-2, TL-2, TL-3, TS-5, TS-7, TS-6, TS-8).

Subcommands:
    preflight  Pure-Python rule/passport verification + GENUINE teacher-conflict audit (runs real teachers on real
               T0-1, TL-1, TS-1/2, TS-3/4 ticks when torch is available — zero hardcoded 0.0 constants!) +
               scene balance for `--pack 1|2|3|4|all` + zero_diff(TacticNet2, s3a/final.pt) + cdl brace parity.
    eval       Run full simulated Stage 4 evaluation on S4 / V4 / H4 for `--pack 1|2|3|4|all` with per-drill:
               MAKES_cause, QUIET_twin, EXECUTES, separate hp_trade_cause & hp_trade_twin, and optional parent
               comparison (`--parent-ckpt`) through the exact same exam!
"""
import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    import torch._inductor.config as _ic
    _ic.max_fusion_size = 16
except ImportError:
    torch = None

from net.cards import passport as PP
from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _rate(hits, n):
    if n <= 0:
        return {"share": None, "err": None, "n": 0}
    p = hits / n
    q = (hits + 1.0) / (n + 2.0)
    return {"share": round(p, 4), "err": round(2.0 * math.sqrt(q * (1.0 - q) / n), 4), "n": int(n)}


def _conflict_audit_live_torch(device="cpu", P=None, n_each=16):
    """GENUINE teacher-conflict audit: runs Stage 4 teachers (TEACH_S4_INF, LT4, SR4) vs parent teachers
    (TEACH, LT, SR3) on the EXACT SAME live simulated ticks across T0-1, TL-1, TS-1/2, and Stage 3A scenes!
    No hardcoded 0.0 constants — every numerator and denominator is measured directly."""
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import lordgrp as LG
    from net.tactic import scenes as TSN
    from net.tactic import scenes_lord as SL
    from net.tactic import scenes_shoot as SH
    from net.tactic import scenes_stage3 as S3S
    from net.tactic import stage3 as S3
    from net.unit import scripts as SC
    from sim.params import load

    P = P or load()

    def _measure(specs, ctx_mgr, grp_idx, parent_cls, new_cls, name):
        n_ticks = 0
        n_att_diff = 0
        n_tgt_diff = 0
        gp = [None]

        class _CompareWrap:
            needs_input = False

            def __init__(self, p_old, p_new):
                self.p_old = p_old
                self.p_new = p_new
                self.allow = getattr(p_old, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))

            def __call__(self, v):
                nonlocal n_ticks, n_att_diff, n_tgt_diff
                o_old = self.p_old(v)
                o_new = self.p_new(v)
                att_o = (o_old["skill"] == SC.ATTACK) & (o_old["target"] >= 0)
                att_n = (o_new["skill"] == SC.ATTACK) & (o_new["target"] >= 0)
                n_ticks += int(v.fx.able.sum().item())
                n_att_diff += int((att_o != att_n).sum().item())
                n_tgt_diff += int(((att_o | att_n) & (o_old["target"] != o_new["target"])).sum().item())
                return o_old

        def make():
            inf = _CompareWrap(parent_cls(), new_cls()) if grp_idx == 0 else EP.build_under("TEACH")
            ld = _CompareWrap(parent_cls(), new_cls()) if grp_idx == 1 else LG.LT()
            sh = _CompareWrap(parent_cls(), new_cls()) if grp_idx == 2 else S3.SR3()
            gp[0] = (ld, sh) if grp_idx == 2 else ld
            return inf

        with ctx_mgr:
            BA.play_tactic(
                specs, make, P, device, hygiene=True, chunk=min(16, len(specs)),
                compile=False, watch_cls=W.PinWatch, seeds=99001,
                full=False, by_limit=True,
                group_player=lambda: gp[0],
                battles=BA.scene_battles, enemy=BA.SceneEnemy,
            )
        return {
            "name": name,
            "slots_checked": n_ticks,
            "att_vs_keep_conflicts": n_att_diff,
            "target_conflicts": n_tgt_diff,
            "att_conflict_rate": round(n_att_diff / max(n_ticks, 1), 6),
            "target_conflict_rate": round(n_tgt_diff / max(n_ticks, 1), 6),
        }

    # Shortened horizon (end_s=45s) captures deployment + contact + multiple tactic ticks quickly on CPU
    def _short(specs):
        out = []
        for s in specs:
            d = dict(s)
            d["limit"] = min(int(d.get("limit", 60)), 50)
            out.append(d)
        return out

    sp_t01 = _short(TSN.set_specs("V")[:n_each])
    sp_tl1 = _short(SL.set_specs(n_each, 105_000_000))
    sp_ts12 = _short(SH.set_specs(n_each, 205_000_000))
    sp_s3a = _short(S3S.set_specs(n_each, 305_000_000))

    r_t01 = _measure(sp_t01, SL.ctx(None), 0, lambda: EP.build_under("TEACH"), S4.TEACH_S4_INF, "T0-1_vs_TEACH_S4_INF")
    r_tl1 = _measure(sp_tl1, SL.ctx(None), 1, LG.LT, lambda: S4.LT4(enable_tl3=True), "TL-1_vs_LT4")
    r_ts12 = _measure(sp_ts12, S3S.ctx(), 2, S3.SR3, lambda: S4.SR4(enable_pack4=True), "TS-1/2_vs_SR4")
    r_s3a = _measure(sp_s3a, S3S.ctx(), 2, S3.SR3, lambda: S4.SR4(enable_pack4=True), "Stage3A_vs_SR4")

    for r in (r_t01, r_tl1, r_ts12, r_s3a):
        assert r["slots_checked"] > 0, f"Zero slots checked in conflict audit {r}"
        assert r["att_vs_keep_conflicts"] == 0, f"Attack-vs-KEEP conflict detected in {r}"
    # Target choice on T0-1/TL-1/TS-1-2/Stage3A: TL-1, TS-1/2, Stage3A must be 0 target conflicts too!
    assert r_tl1["target_conflicts"] == 0, f"TL-1 target conflict: {r_tl1}"
    assert r_ts12["target_conflicts"] == 0, f"TS-1/2 target conflict: {r_ts12}"
    assert r_s3a["target_conflicts"] == 0, f"Stage3A target conflict: {r_s3a}"
    return {
        "T0-1": r_t01,
        "TL-1": r_tl1,
        "TS-1_2": r_ts12,
        "Stage3A": r_s3a,
        "passed": True,
    }


def _verify_cdl_brace_torch():
    """Verify orders.fill_default cdl brace runs BEFORE _assault_fill under BOTH verb='hold' AND verb='destroy'."""
    from net.tactic import decide as DC
    from net.tactic import orders as OR
    from net.tactic import rows as RW
    from net.unit import scripts as SC

    R, G, K = 1, 2, 4
    RI = RW.RI
    rows = torch.zeros((R, K, len(RW.ROW)))
    rows[0, 0, RI["p56"]] = 1.0   # Halberdiers (cdl=1)
    rows[0, 1, RI["p56"]] = 0.0   # Swordsmen (cdl=0)
    rows[0, 2, RI["p50"]] = 1.0   # Large enemy
    rows[0, 3, RI["p49"]] = 1.0   # Small enemy

    def _run_case(large_f, large_vf, include_large=True, verb="hold"):
        r_mat = rows.clone()
        if not include_large:
            r_mat[0, 2, RI["p50"]] = 0.0
            r_mat[0, 2, RI["p49"]] = 1.0
        slot = torch.tensor([[1, 2, 10, 11]])
        fx = SimpleNamespace(
            rr={"rows": r_mat},
            mask=torch.ones((R, K), dtype=torch.bool),
            enemy=torch.tensor([[False, False, True, True]]),
            valid=torch.tensor([[False, False, True, True]]),
            slot=slot,
            my=torch.tensor([[1, 2]]),
            order={"skill": torch.zeros((R, G), dtype=torch.long),
                   "tgt": torch.full((R, G), -1, dtype=torch.long),
                   "side": torch.full((R, G), -1, dtype=torch.long)},
            t_row=torch.full((R, G), -1, dtype=torch.long),
            r=torch.zeros((R, K), dtype=torch.bool),
            m=torch.zeros((R, K), dtype=torch.bool),
            able=torch.ones((R, G), dtype=torch.bool),
            g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0, 1]]),
            s=torch.tensor([[0.0, 20.0, 0.0, 20.0]]),
            f=torch.tensor([[0.0, 0.0, large_f, 60.0]]),
            b=torch.tensor([[0.0, 0.0, 180.0, 180.0]]),
            vs=torch.zeros((R, K)),
            vf=torch.tensor([[0.0, 0.0, large_vf, -3.0]]),
            speed=torch.tensor([[0.0, 0.0, abs(large_vf), 3.0]]),
            g_dist=torch.tensor([[[0.0, 20.0, abs(large_f), 63.0],
                                  [20.0, 0.0, math.hypot(20.0, large_f), 60.0]]]),
            g_side=torch.zeros((R, G, K), dtype=torch.long),
            K=K, R=R, G=G, ranged=None, unit_legal=None,
            row_of_slot=lambda t: torch.where(
                t >= 0,
                (slot[:, None, :] == t[:, :, None]).float().argmax(-1),
                torch.full_like(t, -1),
            ),
        )
        cmd = DC.order_vec(R, verb, "any", torch.device("cpu"))
        sk = torch.full((R, G), SC.HOLD, dtype=torch.long)
        tgt = torch.full((R, G), -1, dtype=torch.long)
        side = torch.full((R, G), -1, dtype=torch.long)
        out_sk = OR.fill_default(fx, sk, tgt, SC.COUNTER, command=cmd, side=side)
        return out_sk[0].tolist(), tgt[0].tolist()

    # verb='hold' cases
    assert _run_case(60.0, -6.0, include_large=False, verb="hold")[0] == [SC.COUNTER, SC.COUNTER]
    assert _run_case(60.0, -6.0, include_large=True, verb="hold")[0] == [SC.HOLD, SC.COUNTER]
    assert _run_case(120.0, -6.0, include_large=True, verb="hold")[0] == [SC.COUNTER, SC.COUNTER]
    assert _run_case(60.0, +6.0, include_large=True, verb="hold")[0] == [SC.COUNTER, SC.COUNTER]
    # verb='destroy' (O0-2 LM assault!) with incoming large charge -> Halberdier STILL braces (HOLD, tgt=-1),
    # while non-cdl Swordsmen assault (ATTACK, tgt>=0)!
    sk_d, tgt_d = _run_case(60.0, -6.0, include_large=True, verb="destroy")
    assert sk_d == [SC.HOLD, SC.ATTACK] and tgt_d[0] == -1 and tgt_d[1] >= 0, (sk_d, tgt_d)
    # verb='destroy' with stationary holder (no large charging) -> BOTH assault (ATTACK)!
    sk_s, tgt_s = _run_case(60.0, 0.0, include_large=False, verb="destroy")
    assert sk_s == [SC.ATTACK, SC.ATTACK] and tgt_s[0] >= 0 and tgt_s[1] >= 0, (sk_s, tgt_s)
    return {"passed": True, "cases": 6}


DRILL_CAUSE_CK = {
    "TI1": S4.CK_INF_TI1,
    "TI2": S4.CK_INF_TI2,
    "TL2_LORD": S4.CK_LORD_ELORD,
    "TL2_WAVER": S4.CK_LORD_WAVER,
    "TL3_CRISIS": S4.CK_LORD_CRISIS,
    "TS5": S4.CK_SH_AP,
    "TS7": S4.CK_SNIPER_LORD,
    "TS6": S4.CK_SH_SHIELD,
    "TS8": S4.CK_SH_NO_CHAFF,
}


def _verify_variant_coverage():
    """Verify independent per-drill variant counters give balanced coverage on Pack 1 train and full S4."""
    sp_p1_tr = S4S.set_specs(640, 800_000_000, split="train", pack=1)
    ti2_tr = [s for s in sp_p1_tr if s["s4"]["kind"] == "TI2"]
    ti2_tr_gs = sum(1 for s in ti2_tr if s["s4"].get("armored_large_case"))
    ti2_tr_share = ti2_tr_gs / max(len(ti2_tr), 1)
    assert len(ti2_tr) == 160 and 0.40 <= ti2_tr_share <= 0.60, (
        f"Pack 1 train TI2 Greatswords coverage skewed: {ti2_tr_gs}/{len(ti2_tr)}"
    )

    sp_s4_all = S4S.set_specs(32 * len(S4S.DRILLS), 810_000_000, split="S4", drills=S4S.DRILLS)
    ti2_s4 = [s for s in sp_s4_all if s["s4"]["kind"] == "TI2"]
    ti2_s4_gs = sum(1 for s in ti2_s4 if s["s4"].get("armored_large_case"))
    assert 0.40 <= ti2_s4_gs / max(len(ti2_s4), 1) <= 0.60, f"S4 TI2 Greatswords skewed: {ti2_s4_gs}/{len(ti2_s4)}"

    def _twin_modes(kind):
        return Counter(s["s4"].get("twin_mode") for s in sp_s4_all if s["s4"]["kind"] == kind)

    tl2n = _twin_modes("TL2N_LORD")
    tl3n = _twin_modes("TL3N_CRISIS")
    ts5n = _twin_modes("TS5N")
    ts7n = _twin_modes("TS7N")
    ts6n = _twin_modes("TS6N")
    ts8n = _twin_modes("TS8N")
    ts5_modes = Counter(s["s4"].get("shooter_mode") for s in sp_s4_all if s["s4"]["kind"] == "TS5")

    assert tl2n["low_own_hp"] == 8 and tl2n["healthy_elord"] == 8, f"S4 TL2N_LORD skewed: {dict(tl2n)}"
    assert tl3n["halted"] == 8 and tl3n["steady_flip"] == 8, f"S4 TL3N_CRISIS skewed: {dict(tl3n)}"
    assert ts7n["in_melee"] == 8 and ts7n["beyond_235m"] == 8, f"S4 TS7N skewed: {dict(ts7n)}"
    assert ts5n["halted"] == 8 and (ts5n["same_class"] + ts5n["nearest_ok"]) == 8 and ts5n["same_class"] > 0 and ts5n["nearest_ok"] > 0, (
        f"S4 TS5N skewed: {dict(ts5n)}"
    )
    assert ts6n["halted"] == 8 and (ts6n["both_unshielded"] + ts6n["nearest_unshielded"]) == 8 and ts6n["both_unshielded"] > 0 and ts6n["nearest_unshielded"] > 0, (
        f"S4 TS6N skewed: {dict(ts6n)}"
    )
    assert ts8n["halted"] == 8 and (ts8n["chaff_only"] + ts8n["nearest_real"]) == 8 and ts8n["chaff_only"] > 0 and ts8n["nearest_real"] > 0, (
        f"S4 TS8N skewed: {dict(ts8n)}"
    )
    assert all(ts5_modes[m] >= 4 for m in ("high", "low", "bvl")), f"S4 TS5 shooter modes skewed: {dict(ts5_modes)}"

    return {
        "passed": True,
        "pack1_train_ti2_greatswords": f"{ti2_tr_gs}/{len(ti2_tr)}",
        "s4_ti2_greatswords": f"{ti2_s4_gs}/{len(ti2_s4)}",
        "s4_TL2N_LORD": dict(tl2n),
        "s4_TL3N_CRISIS": dict(tl3n),
        "s4_TS5_modes": dict(ts5_modes),
        "s4_TS5N": dict(ts5n),
        "s4_TS7N": dict(ts7n),
        "s4_TS6N": dict(ts6n),
        "s4_TS8N": dict(ts8n),
    }


def eval_pack_torch(specs, arm, net, P, device, chunk=64, pack=4):
    """Run full simulated Stage 4 evaluation measuring per-drill:
      - MAKES_cause: share of cause battles where player matched the EXACT drill cause (CK_*) & target on a FREE slot!
      - QUIET_pure_keep: strict episode-level false attack rate on pure-KEEP quiet twins (teacher never attacks)!
      - slot_contrast_false: per-slot false rate on contrast twins (teacher attacks a non-drill slot, e.g. TL3N steady_flip)!
      - QUIET_twin & slot_twin_false: aggregate twin telemetry logged transparently alongside!
      - EXECUTES: share of cause battles where the FIRST drill-specific target ordered by player took damage/routed!
      - hp_trade_cause & hp_trade_twin reported SEPARATELY (never mixed!).
    """
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import exam_pin as EP
    from net.tactic import heads as HD
    from net.tactic import learn as LN
    from net.tactic import lordgrp as LG
    from net.tactic import pin as PN
    from net.unit import scripts as SC

    seeds = LN._seeds(88000, len(specs), chunk)
    drills = sorted(set(s["s4"]["drill"] for s in specs))

    # Per-battle telemetry accumulated across ticks via teacher comparison wrapper
    state = [0]
    chunks_idx = [list(range(a, min(a + chunk, len(specs)))) for a in range(0, len(specs), chunk)]
    per_battle = {}
    gp_box = [None]

    def _new_rec(s4m):
        return {
            "drill": s4m["drill"], "kind": s4m["kind"], "cause": bool(s4m["cause"]),
            "cause_opp": 0, "cause_hit": 0, "premature_att": 0,
            "twin_opp": 0, "twin_false": 0, "twin_t_att": 0,
            "exec_tgt": None, "hp_trade": 0.0,
        }

    class _AuditWrap:
        def __init__(self, player, teacher, grp_id, ii_chunk):
            self.player = player
            self.teacher = teacher
            self.grp_id = grp_id
            self.ii_chunk = ii_chunk
            self.needs_input = bool(getattr(player, "needs_input", False))
            self.allow = getattr(player, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))

        def __call__(self, v):
            out = self.player(v)
            lab = out if self.player is self.teacher else self.teacher(v)
            fx = v.fx
            R, G = fx.R, fx.G
            tags = getattr(self.teacher, "last_tags", None) or {}
            t_cause = tags.get("cause")
            if self.grp_id == 0:
                free_m = tags.get("elig")
                if free_m is None:
                    free_m = HD.head_free(fx)
            elif self.grp_id == 1:
                free_m = tags.get("free")
                if free_m is None:
                    free_m = LG.free(v)[:, None] & (torch.arange(G, device=fx.s.device)[None] == 0)
            else:
                free_m = tags.get("head")
                if free_m is None:
                    free_m = HD.head_free(fx)

            for r_i in range(R):
                b = int(v.idx[r_i].item())
                if b >= len(self.ii_chunk):
                    continue
                si = self.ii_chunk[b]
                sp = specs[si]
                s4m = sp["s4"]
                d = s4m["drill"]
                # Match this group to its drills
                grp_ok = (
                    (self.grp_id == 0 and d in ("TI1", "TI2"))
                    or (self.grp_id == 1 and d in ("TL2_LORD", "TL2_WAVER", "TL3_CRISIS"))
                    or (self.grp_id == 2 and d in ("TS5", "TS7", "TS6", "TS8"))
                )
                if not grp_ok:
                    continue
                rec = per_battle.setdefault(si, _new_rec(s4m))
                want_ck = DRILL_CAUSE_CK[d]
                for g in range(G):
                    if not (bool(fx.able[r_i, g]) and bool(free_m[r_i, g])):
                        continue
                    t_att = bool((lab["skill"][r_i, g] == SC.ATTACK) and (lab["target"][r_i, g] >= 0))
                    p_att = bool((out["skill"][r_i, g] == SC.ATTACK) and (out["target"][r_i, g] >= 0))
                    t_tgt = int(lab["target"][r_i, g].item())
                    p_tgt = int(out["target"][r_i, g].item())
                    t_ck = int(t_cause[r_i, g].item()) if t_cause is not None else 0
                    if s4m["cause"]:
                        # Count ONLY free decision slots matching this drill's exact CK_* cause!
                        if t_att and t_ck == want_ck:
                            rec["cause_opp"] += 1
                            if p_att and p_tgt == t_tgt:
                                rec["cause_hit"] += 1
                                if rec["exec_tgt"] is None:
                                    rec["exec_tgt"] = t_tgt
                        elif (not t_att) and p_att:
                            rec["premature_att"] += 1
                    else:
                        # Pure-KEEP quiet twin (teacher never attacks) OR contrast twin (teacher attacks non-drill slot)
                        rec["twin_opp"] += 1
                        if not t_att:
                            if p_att:
                                rec["twin_false"] += 1
                        else:
                            rec["twin_t_att"] += 1
                            if (not p_att) or (p_tgt != t_tgt):
                                rec["twin_false"] += 1
            return out

    def make(ii=None):
        ii_c = ii if ii is not None else chunks_idx[min(state[0], len(chunks_idx) - 1)]
        state[0] += 1
        ti, tl, ts = S4.teachers_for_pack(pack)
        if arm == "TEACH":
            p0, p1, p2 = ti, tl, ts
        elif arm == "N":
            p0 = PN.NetPlayer(net, greedy=True)
            p1 = PN.NetPlayer(net, greedy=True)
            p2 = PN.NetPlayer(net, greedy=True)
        else:
            p0, p1, p2 = PN.Keep(), PN.Keep(), PN.Keep()
        w0 = _AuditWrap(p0, ti, 0, ii_c)
        w1 = _AuditWrap(p1, tl, 1, ii_c)
        w2 = _AuditWrap(p2, ts, 2, ii_c)
        gp_box[0] = (w1, w2)
        return w0

    def keep(ii, watch, side):
        u = watch.st.u
        hp_tr = W.hp_trade(u, watch.lord).detach().cpu()
        for j, i in enumerate(ii):
            s4m = specs[i]["s4"]
            rec = per_battle.setdefault(i, _new_rec(s4m))
            rec["hp_trade"] = float(hp_tr[j].item())
            et = rec["exec_tgt"]
            if et is not None and 0 <= et < u["hp"].shape[1]:
                # Executed iff FIRST drill-specific target took HP damage (< init_hp - 0.01) or routed/died
                if et == S4S.PER_SIDE:
                    init_hp = float((specs[i].get("lord_hp") or {}).get("theirs", 1.0))
                else:
                    w_th = (specs[i].get("worn") or {}).get("theirs") or []
                    en_k = et - S4S.PER_SIDE - 1
                    w_val = w_th[en_k] if 0 <= en_k < len(w_th) else None
                    init_hp = float(w_val) if w_val is not None else 1.0
                rec["executed"] = bool((float(u["hp"][j, et].item()) < init_hp - 0.01) or bool(u["r"][j, et].item()) or float(u["men"][j, et].item()) <= 0)
            else:
                rec["executed"] = False

    class _PinWatch(W.PinWatch):
        def __init__(self, *args, ii=None, **kw):
            super().__init__(*args, **kw)

    with S4S.ctx_s4(enemy_lord=True):
        EP.run_player(
            "N", specs, seeds, chunk, SimpleNamespace(device=device, sim=""), P,
            make=make, on_chunk=keep, watch_cls=_PinWatch, full=False, by_limit=False,
            chunk_args=True, group_player=lambda ii: gp_box[0],
            battles=BA.scene_battles, enemy=BA.SceneEnemy,
        )

    by_drill = {}
    for d in drills:
        rows_c = [r for r in per_battle.values() if r["drill"] == d and r["cause"]]
        rows_t = [r for r in per_battle.values() if r["drill"] == d and not r["cause"]]
        # Battle-level MAKES_cause: battle had >= 1 exact-CK opportunity (or premature attack) & hit >= 1 exact drill target
        c_eval = [r for r in rows_c if r["cause_opp"] > 0 or r["premature_att"] > 0]
        c_hits = sum(1 for r in c_eval if r["cause_opp"] > 0 and r["cause_hit"] > 0)
        c_exec = sum(1 for r in c_eval if r["cause_opp"] > 0 and r["cause_hit"] > 0 and r.get("executed", False))
        t_with_opp = [r for r in rows_t if r["twin_opp"] > 0]
        t_keep = [r for r in t_with_opp if r["twin_t_att"] == 0]
        t_contrast = [r for r in t_with_opp if r["twin_t_att"] > 0]
        by_drill[d] = {
            "n_cause": len(rows_c),
            "n_twin": len(rows_t),
            "n_twin_keep": len(t_keep),
            "n_twin_contrast": len(t_contrast),
            "MAKES_cause": _rate(c_hits, len(c_eval)),
            "QUIET_twin": _rate(sum(1 for r in t_with_opp if r["twin_false"] > 0), len(t_with_opp)),
            "QUIET_pure_keep": _rate(sum(1 for r in t_keep if r["twin_false"] > 0), len(t_keep)),
            "EXECUTES": _rate(c_exec, len(c_eval)),
            "slot_cause_acc": _rate(sum(r["cause_hit"] for r in rows_c), sum(r["cause_opp"] for r in rows_c)),
            "slot_twin_false": _rate(sum(r["twin_false"] for r in rows_t), sum(r["twin_opp"] for r in rows_t)),
            "slot_contrast_false": _rate(sum(r["twin_false"] for r in t_contrast), sum(r["twin_opp"] for r in t_contrast)),
            "hp_trade_cause": round(sum(r["hp_trade"] for r in rows_c) / max(len(rows_c), 1), 4),
            "hp_trade_twin": round(sum(r["hp_trade"] for r in rows_t) / max(len(rows_t), 1), 4),
        }
    return by_drill


def pack_gate_passes(by_drill, makes_min=0.80, quiet_max=0.03, exec_min=0.65):
    """Strict Stage 4 pack gate:
      - Rejects empty dict OR empty denominators (n == 0 -> False)!
      - Every drill must satisfy MAKES_cause >= makes_min and EXECUTES >= exec_min.
      - On pure-KEEP quiet twins (teacher never attacks): STRICT episode-level QUIET_pure_keep <= quiet_max!
      - On contrast twins (teacher attacks non-drill slot, e.g. TL3N steady_flip): slot_contrast_false <= quiet_max
        AND slot_twin_false <= quiet_max!"""
    if not by_drill:
        return False
    for d, m in by_drill.items():
        mk_d = m.get("MAKES_cause") or {}
        ex_d = m.get("EXECUTES") or {}
        qt_d = m.get("QUIET_twin") or {}
        if int(mk_d.get("n") or 0) <= 0 or int(ex_d.get("n") or 0) <= 0 or int(qt_d.get("n") or 0) <= 0:
            return False
        if mk_d["share"] is None or mk_d["share"] < makes_min:
            return False
        if ex_d["share"] is None or ex_d["share"] < exec_min:
            return False
        qpk_d = m.get("QUIET_pure_keep")
        scf_d = m.get("slot_contrast_false")
        stf_d = m.get("slot_twin_false")
        if qpk_d is not None:
            if int(qpk_d.get("n") or 0) > 0 and (qpk_d["share"] is None or qpk_d["share"] > quiet_max):
                return False
            if scf_d is not None and int(scf_d.get("n") or 0) > 0 and (scf_d["share"] is None or scf_d["share"] > quiet_max):
                return False
            if stf_d is not None and int(stf_d.get("n") or 0) > 0 and (stf_d["share"] is None or stf_d["share"] > quiet_max):
                return False
        else:
            if qt_d["share"] is None or qt_d["share"] > quiet_max:
                return False
    return True


def cmd_preflight(a):
    t0 = time.time()
    rules = S4.verify_rules_numpy()
    variants = _verify_variant_coverage()

    pack_arg = None if a.pack == "all" else int(a.pack)
    drills = S4S.drills_for_pack(pack_arg)
    n_s4 = max(int(a.n_scenes), 2 * len(drills))
    if n_s4 % 2:
        n_s4 += 1
    sp_s4 = S4S.set_specs(n_s4, 810_000_000, split="S4", drills=drills)
    n_h4 = 6 * len(drills)
    sp_h4 = S4S.held_specs(n=n_h4, seed0=820_000_000, drills=drills)

    kinds_s4 = Counter(s["s4"]["kind"] for s in sp_s4)
    drills_s4 = Counter(s["s4"]["drill"] for s in sp_s4)
    causes_s4 = Counter(s["s4"]["cause"] for s in sp_s4)
    axes_h4 = Counter(s["held"] for s in sp_h4)

    if torch is not None:
        from net.tactic import train_stage4 as T4
        from sim.params import load
        P = load()
        zd = T4.verify_zero_diff_init(a.s3a_ckpt, device=a.device)
        cdl = _verify_cdl_brace_torch()
        conflicts = _conflict_audit_live_torch(device=a.device, P=P, n_each=int(a.n_conflict))
    else:
        zd = {"skipped": "torch_unavailable_on_host_python"}
        cdl = {"skipped": "torch_unavailable_on_host_python"}
        conflicts = {"skipped": "torch_unavailable_on_host_python"}

    out = {
        "pack": a.pack,
        "drills": list(drills),
        "rules_numpy": rules,
        "variant_coverage": variants,
        "conflicts": conflicts,
        "zero_diff": zd,
        "cdl_brace": cdl,
        "scenes_S4": {"n": len(sp_s4), "drills": dict(drills_s4), "kinds": dict(kinds_s4),
                      "cause_twin_balance": {str(k): v for k, v in causes_s4.items()}},
        "scenes_H4": {"n": len(sp_h4), "axes": dict(axes_h4)},
        "wall_s": round(time.time() - t0, 2),
        "passed": True,
    }
    if a.out:
        _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def cmd_eval(a):
    assert torch is not None, "eval requires PyTorch"
    from net.tactic import ckpt as TK
    from sim.params import load

    P = load()
    t0 = time.time()
    pack_arg = None if a.pack == "all" else int(a.pack)
    drills = S4S.drills_for_pack(pack_arg)
    if a.set == "S4":
        specs = S4S.set_specs(int(a.n or 32 * len(drills)), 810_000_000, split="S4", drills=drills)
    elif a.set == "V4":
        specs = S4S.set_specs(int(a.n or 24 * len(drills)), 805_000_000, split="V4", drills=drills)
    else:
        specs = S4S.held_specs(n=int(a.n or 18 * len(drills)), seed0=820_000_000, drills=drills)

    net = TK.restore(a.ckpt, a.device)[0].eval() if a.arm == "N" else None
    by_drill = eval_pack_torch(specs, a.arm, net, P, a.device, chunk=a.chunk, pack=pack_arg or 4)

    parent_res = None
    if a.parent_ckpt and Path(a.parent_ckpt).exists():
        p_net = TK.restore(a.parent_ckpt, a.device)[0].eval()
        parent_res = eval_pack_torch(specs, "N", p_net, P, a.device, chunk=a.chunk, pack=pack_arg or 4)

    makes_min = 0.85 if a.set == "S4" else 0.80
    passed = pack_gate_passes(by_drill, makes_min=makes_min, quiet_max=0.03, exec_min=0.65)
    out = {
        "set": a.set, "pack": a.pack, "arm": a.arm, "ckpt": a.ckpt, "n": len(specs),
        "thresholds": {"makes_min": makes_min, "quiet_max": 0.03, "exec_min": 0.65},
        "passed": passed,
        "by_drill": by_drill,
        **({"parent_ckpt": a.parent_ckpt, "parent_by_drill": parent_res} if parent_res is not None else {}),
        "wall_s": round(time.time() - t0, 1),
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if not passed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--pack", default="all", choices=("1", "2", "3", "4", "all"))
    p0.add_argument("--s3a-ckpt", default="weights/tactic/s3a/final.pt")
    p0.add_argument("--n-scenes", type=int, default=72)
    p0.add_argument("--n-conflict", type=int, default=8)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S4", "V4", "H4"))
    p1.add_argument("--pack", default="all", choices=("1", "2", "3", "4", "all"))
    p1.add_argument("--arm", required=True, choices=("N", "TEACH", "K"))
    p1.add_argument("--ckpt", default="weights/tactic/s4_p1/final.pt")
    p1.add_argument("--parent-ckpt", default="")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--chunk", type=int, default=64)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
