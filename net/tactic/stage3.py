"""Stage 3A (Shooters Counter-Battery TS-3 + Approaching Fast Threat TS-4) on grp 2 (ranged infantry).

Extends shootgrp.SR without altering net/tactic/shootgrp.py so Stage Shooters (TS-1/2) remains 100% reproducible.
Unified stateless teacher SR3 priority over Walk.open(g) in slot order, updating w.give(g, k) after every ATTACK:
    1. TS-1 Focus (cause_kind=1): open legal target with w.count > 0 -> max count, tie-break min g_dist.
    2. TS-2 Wavering (cause_kind=2): nearest open legal wavering target (w > 0.5, r == 0, s == 0).
    3. TS-4 Approaching Fast Threat (cause_kind=3): nearest open legal fast enemy (p45 war_beast OR p40 melee_cavalry
       OR p41 missile_cavalry), ~m, ~r, ~s, dist <= 140 m, radial closing speed >= 2.0 m/s toward shooter g AND
       ~bad_fast (cos(angle to shooter) >= cos(45 deg)).
    4. TS-3a Counter-Battery Artillery (cause_kind=4): nearest open legal active enemy artillery (p47 > 0.5,
       ammo > 0, ~m, ~r, ~s).
    5. TS-3b Counter-Battery Missile Infantry (cause_kind=5): nearest open legal active enemy missile infantry
       (p39 > 0.5, ammo > 0, ~m, ~r, ~s).
    6. KEEP (cause_kind=0).

All signals are read strictly from v.rr["rows"] / v.fx (network-observable inputs only — zero hidden state).
"""
import math

import torch

from net.tactic import orders as OR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from net.unit import scripts as SC

STEP_S = SG.STEP_S
TIE_M = SG.TIE_M

FAST_DIST_M = 140.0
FAST_CLOSE_MS = 2.0
FAST_SIDE_DEG = 45.0
FAST_COS_MIN = math.cos(math.radians(FAST_SIDE_DEG))
AMMO_EPS = 1e-6

# Cause kind codes logged in Stage3Watch ticks
CK_NONE = 0
CK_FOCUS = 1
CK_WAVER = 2
CK_FAST = 3
CK_CB_ART = 4
CK_CB_RNG = 5

TICK_COLS = SG.TICK_COLS


def _pick_min(mask, score, inf):
    """(has [R], best_k [R], tie [R]) for minimizing `score` over `mask` with TIE_M tie detection."""
    has = mask.any(1)
    sc = torch.where(mask, score, inf)
    k = sc.argmin(1)
    sc2 = sc.clone()
    sc2.scatter_(1, k[:, None], float("inf"))
    best_v = sc.gather(1, k[:, None])[:, 0]
    tie = has & ((sc2.amin(1) - best_v) < TIE_M)
    return has, k, tie


def pick_walk_s3(v):
    """Unified stateless Stage 3A shooter teacher over v (grp 2) in slot order:
    returns (k_out [R, G] chosen row or -1, cause_kind [R, G] 0..5, tie [R, G] bool, head [R, G] bool)."""
    from net.tactic import heads as HD
    fx = v.fx
    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device
    head = HD.head_free(fx)

    x = v.rr["rows"]
    RI = RW.RI
    w_flag = x[..., RI["w"]] > 0.5
    s_flag = x[..., RI["s"]] > 0.5
    ammo_ok = x[..., RI["ammo"]] > AMMO_EPS

    wav = fx.valid & w_flag & ~fx.r & ~s_flag
    free_stand = fx.valid & ~fx.m & ~fx.r & ~s_flag
    is_fast = free_stand & (
        (x[..., RI["p45"]] > 0.5)
        | (x[..., RI["p40"]] > 0.5)
        | (x[..., RI["p41"]] > 0.5)
    )
    is_art = free_stand & (x[..., RI["p47"]] > 0.5) & ammo_ok
    is_rng = free_stand & (x[..., RI["p39"]] > 0.5) & ammo_ok

    w = OR.Walk(fx)
    k_out = torch.full((R, G), -1, dtype=torch.long, device=dev)
    ckind = torch.zeros((R, G), dtype=torch.long, device=dev)
    tie_out = torch.zeros((R, G), dtype=torch.bool, device=dev)
    inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
    slot_eps = fx.slot.double() * 1e-6

    for g in range(G):
        op = w.open(g)                                                   # [R, K]
        dist = fx.g_dist[:, g].double()
        cnt = w.count.double()                                           # [R, K]

        # 1. TS-1 Focus: open targets with count > 0 -> maximize count, tie-break min dist
        foc = op & (cnt > 0.5)
        has_f, kf, f_tie = _pick_min(foc, -cnt * 1e6 + dist + slot_eps, inf)

        # 2. TS-2 Wavering: nearest open wavering target
        wv = op & wav & ~has_f[:, None]
        has_w, kw, w_tie = _pick_min(wv, dist + slot_eps, inf)

        # 3. TS-4 Approaching Fast Threat: closing >= 2.0 m/s toward shooter g and ~bad_fast (cosv >= cos(45 deg))
        gs = fx.s.gather(1, fx.g_row[:, g:g + 1])                        # [R, 1]
        gf = fx.f.gather(1, fx.g_row[:, g:g + 1])                        # [R, 1]
        ws = gs - fx.s                                                   # [R, K] enemy -> shooter
        wf = gf - fx.f                                                   # [R, K]
        d_gk = torch.sqrt(ws * ws + wf * wf).clamp(min=1e-6)             # [R, K]
        closing = (fx.vs * ws + fx.vf * wf) / d_gk                       # [R, K] m/s
        cosv = closing / fx.speed.clamp(min=1e-6)                        # [R, K]
        fast_m = (
            op & is_fast
            & (d_gk <= FAST_DIST_M)
            & (closing >= FAST_CLOSE_MS)
            & (cosv >= FAST_COS_MIN)
            & ~has_f[:, None] & ~has_w[:, None]
        )
        has_fa, kfa, fa_tie = _pick_min(fast_m, dist + slot_eps, inf)

        # 4. TS-3a Counter-Battery Artillery (active p47)
        art_m = op & is_art & ~has_f[:, None] & ~has_w[:, None] & ~has_fa[:, None]
        has_a, ka, a_tie = _pick_min(art_m, dist + slot_eps, inf)

        # 5. TS-3b Counter-Battery Missile Infantry (active p39)
        rng_m = op & is_rng & ~has_f[:, None] & ~has_w[:, None] & ~has_fa[:, None] & ~has_a[:, None]
        has_r, kr, r_tie = _pick_min(rng_m, dist + slot_eps, inf)

        # Combine by strict priority
        none_k = torch.full_like(kf, -1)
        none_c = torch.zeros_like(kf)
        none_t = torch.zeros_like(f_tie)

        kg = torch.where(has_r, kr, none_k)
        ck = torch.where(has_r, torch.full_like(kf, CK_CB_RNG), none_c)
        tg = torch.where(has_r, r_tie, none_t)

        kg = torch.where(has_a, ka, kg)
        ck = torch.where(has_a, torch.full_like(kf, CK_CB_ART), ck)
        tg = torch.where(has_a, a_tie, tg)

        kg = torch.where(has_fa, kfa, kg)
        ck = torch.where(has_fa, torch.full_like(kf, CK_FAST), ck)
        tg = torch.where(has_fa, fa_tie, tg)

        kg = torch.where(has_w, kw, kg)
        ck = torch.where(has_w, torch.full_like(kf, CK_WAVER), ck)
        tg = torch.where(has_w, w_tie, tg)

        kg = torch.where(has_f, kf, kg)
        ck = torch.where(has_f, torch.full_like(kf, CK_FOCUS), ck)
        tg = torch.where(has_f, f_tie, tg)

        active = head[:, g]
        kg = torch.where(active, kg, none_k)
        ck = torch.where(active, ck, none_c)
        tg = active & tg
        k_out[:, g] = kg
        ckind[:, g] = ck
        tie_out[:, g] = tg
        on = active & (kg >= 0)
        if bool(on.any()):
            w.give(g, kg.clamp(min=0), on)
    return k_out, ckind, tie_out, head


class SR3(SG.SR):
    """Unified stateless Stage 3A shooter teacher (Focus -> Wavering -> Fast Threat -> CB Art -> CB Rng -> KEEP)."""
    name = "SR3"
    needs_input = False

    def __call__(self, v):
        from net.tactic import pin as PN
        fx = v.fx
        fr = v.frames()
        kk, ckind, tie, head = pick_walk_s3(v)
        att = kk >= 0
        skill = torch.where(att, torch.full_like(v.order["skill"], SC.ATTACK), v.order["skill"])
        tgt = torch.where(att, fx.slot_of_row(kk), v.order["tgt"])
        side = torch.where(att, fx.g_side.gather(2, kk.clamp(min=0)[..., None])[..., 0], v.order["side"])
        # idle stays HOLD (never COUNTER for shooters)
        skill = torch.where(fx.able & (tgt < 0) & (skill != SC.HOLD), torch.full_like(skill, SC.HOLD), skill)
        self.last_tags = {"cause": ckind, "tie": tie, "head": head, "k": kk}
        return PN._out(v, fr, skill, tgt, side)


def labels_s3(v, lab):
    """Training tags T for ShardBuffer on a Stage 3A shooter group tick (matches imitate.NetBuffer schema)."""
    from net.tactic import tags as TG
    fx = v.fx
    kk, ckind, tie, head = pick_walk_s3(v)
    att = head & (kk >= 0)
    k = torch.where(att, kk, torch.full_like(kk, -1))
    z = torch.zeros_like(head)
    return {
        "head_free": head,
        "attack": att,
        "k": k,
        "trivial": z,
        "dropped": head & tie,
        "dc_label": z,
        "dc_thr": z,
        "dc_band": z,
        "kinds": {n: z for n in TG.KINDS},
        "tags": {"near2": z},
        "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
    }


def make_record_s3(player, hook=None):
    """tags.Record wrapper for grp 2 labelled by SR3."""
    from net.tactic import tags as TGS

    class S3Record(TGS.Record):
        def __init__(self):
            super().__init__(player, SR3(), hook=hook)

        def __call__(self, v):
            out = self.main(v)
            lab = out if self.main is self.lab else self.lab(v)
            T = labels_s3(v, lab)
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

    return S3Record()


class Stage3Watch(SG.ShootWatch):
    """Reuses ShootWatch (prev_empty & empty AMMO_CHARGE, shot_sec, seed_orders) with SR3 tick telemetry."""

    def _log_tick(self, vr, done=None):
        v = vr["view"]
        fx = v.fx
        kk, ckind, _, head = pick_walk_s3(v)
        t_slot = fx.slot_of_row(kk)
        p_tgt = vr["tgt"]
        p_new = vr["new_attack"]
        bi = vr["bi"]
        w = OR.Walk(fx)
        n_open = torch.stack([w.open(g).sum(1) for g in range(fx.G)], 1)
        ammo_r = v.rr["rows"][..., RW.RI["ammo"]]
        rows = []
        for r in range(fx.R):
            b = int(bi[r])
            if done is not None and bool(done[b]):
                continue
            for g in range(fx.G):
                sl = int(fx.my[r, g])
                if sl < 0:
                    continue
                if not bool(head[r, g]) and not bool(p_new[r, g]):
                    continue
                gr = int(fx.g_row[r, g])
                am = float(ammo_r[r, gr]) if gr >= 0 else 0.0
                rows.append([
                    b, float(v.now), g, sl, int(head[r, g]), int(ckind[r, g]),
                    int(t_slot[r, g]), int(p_tgt[r, g]), int(p_new[r, g]),
                    int(n_open[r, g]), am, int(fx.g_m[r, g]),
                ])
        if rows:
            self.sticks.append(torch.tensor(rows, dtype=torch.float32))


_QUIET_KINDS = ("SCN", "SCN_ART", "SCN_RNG", "STN", "SFN", "SWN")
_CAUSE_MAP = {
    "SC_ART": CK_CB_ART,
    "SC_RNG": CK_CB_RNG,
    "ST": CK_FAST,
    "SW": CK_WAVER,
}


def episode(ticks, shot_sec, spec, actual_seed=None, sim_ammo_charge=0):
    """Score one battle's shooter ticks -> dict of behavioural episode outcomes with strict per-kind attribution:
      - SC_ART:  counter-battery artillery cause (cause_kind==4 anchored tick on target_slot).
      - SC_RNG:  counter-battery enemy shooter cause (cause_kind==5 anchored tick on target_slot).
      - ST:      approaching fast threat cause (cause_kind==3 anchored tick on target_slot).
      - SCN / SCN_ART / SCN_RNG / STN: quiet twins ONLY (never enter MAKES_* / EXECUTES).
      - EXECUTES: strict target-matched firing/ammo drop against the ordered target_slot within 20 s.
      - AMMO_CHARGE: tactic empty-ammo orders + all-tick sim empty-ammo melee attacks out of melee.
    """
    sh = spec.get("shoot") or {}
    kind = sh.get("kind", "G3")
    out = {
        "kind": kind, "held": sh.get("held"),
        "ammo_charge": int(sim_ammo_charge), "n_ticks": 0 if ticks is None else int(ticks.shape[0]),
        "cause": 0, "makes": None, "quiet_false": None, "executes": None,
    }
    if ticks is None or ticks.numel() == 0:
        return out
    tick_ac = int(((ticks[:, 10] <= 1e-6) & (ticks[:, 8] > 0.5)).sum().item())
    out["ammo_charge"] = tick_ac + int(sim_ammo_charge)
    if kind in _QUIET_KINDS:
        nc_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] < 0.5)]
    else:
        nc_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] < 0.5) & (ticks[:, 9] >= 2)]
    if nc_rows.shape[0] > 0:
        out["quiet_false"] = 1.0 if bool((nc_rows[:, 8] > 0.5).any().item()) else 0.0
    if kind in _QUIET_KINDS:
        return out

    if kind == "SF":
        seed_sh = int(actual_seed[0]) if actual_seed is not None else (int(sh["seed_order"][0]) if sh.get("seed_order") else -1)
        tgt_slot = int(actual_seed[1]) if actual_seed is not None else sh.get("target_slot")
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == CK_FOCUS) & (ticks[:, 3] != seed_sh)]
        if tgt_slot is not None:
            c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        out["cause"] = CK_FOCUS
    elif kind in _CAUSE_MAP:
        ck_want = _CAUSE_MAP[kind]
        tgt_slot = sh.get("target_slot")
        # Shooter #0 gets ck_want; subsequent shooters in the same tick get CK_FOCUS via w.give on the same target_slot
        w_anc = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == ck_want)]
        if tgt_slot is not None:
            w_anc = w_anc[w_anc[:, 6] == int(tgt_slot)]
        if w_anc.shape[0] > 0:
            t_anc = float(w_anc[0, 1].item())
            c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 1] == t_anc) & (ticks[:, 5] > 0.5)]
            if tgt_slot is not None:
                c_rows = c_rows[c_rows[:, 6] == int(tgt_slot)]
        else:
            c_rows = ticks[:0]
        out["cause"] = ck_want
    else:
        c_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] > 0.5)]
        out["cause"] = int(c_rows[0, 5].item()) if c_rows.shape[0] > 0 else 0

    if c_rows.shape[0] > 0:
        slots = sorted(set(int(x) for x in c_rows[:, 3].tolist()))
        hits = exec_hits = total = 0
        for sl in slots:
            st_sl = ticks[ticks[:, 3] == sl]
            cs = c_rows[c_rows[:, 3] == sl]
            if cs.shape[0] == 0:
                continue
            t0 = float(cs[0, 1].item())
            t_tgt0 = int(cs[0, 6].item())
            prem = st_sl[(st_sl[:, 1] < t0 - 0.1) & (st_sl[:, 8] > 0.5) & (st_sl[:, 5] < 0.5)]
            win = st_sl[(st_sl[:, 1] >= t0 - 0.1) & (st_sl[:, 1] <= t0 + STEP_S + 0.1) & (st_sl[:, 8] > 0.5)]
            ok = (prem.shape[0] == 0) and (win.shape[0] > 0) and (int(win[0, 7].item()) == t_tgt0)
            total += 1
            if ok:
                hits += 1
                t_ord = float(win[0, 1].item())
                fired = False
                if shot_sec:
                    prev_a = None
                    prev_on = False
                    for rec in shot_sec:
                        ts, am, fi, ml = rec[0], rec[1], rec[2], rec[3]
                        tg = rec[4] if len(rec) > 4 else None
                        aim = rec[5] if len(rec) > 5 else tg
                        if ts < t_ord - 0.5:
                            continue
                        if ts > t_ord + 20.0:
                            break
                        cur_a = float(am[sl])
                        dropped = (prev_a is not None) and (cur_a < prev_a - 1e-4)
                        if tg is not None:
                            t_cur, a_cur = int(tg[sl]), int(aim[sl])
                            if a_cur >= 0:
                                cur_on = (a_cur == t_tgt0)
                                cur_other = (a_cur != t_tgt0)
                            else:
                                cur_on = (t_cur == t_tgt0)
                                cur_other = (t_cur >= 0 and t_cur != t_tgt0)
                            if (cur_on and (bool(fi[sl]) or dropped)) or (prev_on and dropped and not cur_other):
                                fired = True
                                break
                            prev_on = cur_on
                        else:
                            if bool(fi[sl]) or dropped:
                                fired = True
                                break
                        prev_a = cur_a
                if fired:
                    exec_hits += 1
        if total > 0:
            out["makes"] = hits / total
            out["executes"] = exec_hits / total
    return out


def _stat(xs):
    n = len(xs)
    if n == 0:
        return {"share": None, "err": None, "n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1)) if n > 1 else 0.0
    return {"share": round(m, 4), "err": round(2.0 * sd / math.sqrt(n), 4), "n": n}


def table(eps):
    """Aggregate Stage 3A episode dicts into a compact metric summary with strict per-kind attribution."""
    art = [e["makes"] for e in eps if e["kind"] == "SC_ART" and e["makes"] is not None]
    rng = [e["makes"] for e in eps if e["kind"] == "SC_RNG" and e["makes"] is not None]
    fst = [e["makes"] for e in eps if e["kind"] == "ST" and e["makes"] is not None]
    all_m = [e["makes"] for e in eps if e["kind"] in ("SC_ART", "SC_RNG", "ST") and e["makes"] is not None]
    exe = [e["executes"] for e in eps if e["kind"] in ("SC_ART", "SC_RNG", "ST") and e["executes"] is not None]
    exe_art = [e["executes"] for e in eps if e["kind"] == "SC_ART" and e["executes"] is not None]
    exe_rng = [e["executes"] for e in eps if e["kind"] == "SC_RNG" and e["executes"] is not None]
    exe_fst = [e["executes"] for e in eps if e["kind"] == "ST" and e["executes"] is not None]
    qui = [e["quiet_false"] for e in eps if e["quiet_false"] is not None and e["kind"] in ("SCN_ART", "SCN_RNG", "SCN", "STN")]
    qui_cb = [e["quiet_false"] for e in eps if e["quiet_false"] is not None and e["kind"] in ("SCN_ART", "SCN_RNG", "SCN")]
    qui_st = [e["quiet_false"] for e in eps if e["quiet_false"] is not None and e["kind"] == "STN"]
    qui_all = [e["quiet_false"] for e in eps if e["quiet_false"] is not None]
    ac = sum(e.get("ammo_charge", 0) for e in eps)
    return {
        "MAKES": _stat(all_m),
        "MAKES_CB_ART": _stat(art),
        "MAKES_CB_RNG": _stat(rng),
        "MAKES_FAST": _stat(fst),
        "EXECUTES": _stat(exe),
        "EXECUTES_CB_ART": _stat(exe_art),
        "EXECUTES_CB_RNG": _stat(exe_rng),
        "EXECUTES_FAST": _stat(exe_fst),
        "QUIET_TWINS": _stat(qui),
        "QUIET_CB": _stat(qui_cb),
        "QUIET_FAST": _stat(qui_st),
        "QUIET_ALL": _stat(qui_all),
        "AMMO_CHARGE": ac,
        "n_battles": len(eps),
    }
