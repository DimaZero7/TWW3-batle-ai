"""Stage 3B (T0-4: Infantry Screen Fast Flankers Approaching Allied Shooters) on grp 0 (melee infantry).

Standalone module extending standard T0-1 TEACH without modifying pin.py, shootgrp.py, or stage3.py so all prior
milestones remain 100% reproducible.

Unified stateless teacher TEACH_S3B for grp 0 (infantry):
    Step 1: Run exact standard TEACH (T0-1, exam_pin.build_under("TEACH") / pin.Teacher) on v
            (same Walk, masks, reservations, mandatory orders).
    Step 2: ONLY on residual KEEP (head_free infantry units in grp 0 that received KEEP from TEACH,
            are free, have no other non-k enemy coming at them within come_reach_m, and had NO open
            pinned candidate):
        - Find open legal (w.open(g) after TEACH's w.give's, with w.count == 0 so at most one infantry
          screens a given flanker) enemy fast flankers:
            (p45 > 0.5 war_beast OR p40 > 0.5 melee_cavalry OR p41 > 0.5 missile_cavalry),
            ~m, ~r, ~s, speed >= 2.0 m/s.
        - Find allied OWN_OTHER shooters (who == OWN_OTHER, p39 > 0.5, live, ~r, ~s, in v.rr["rows"] —
          100% network-observable inputs, zero hidden state).
        - A fast enemy k is a confirmed shooter threat iff there exists an allied p39 shooter s with:
            dist(k, s) <= 130.0 m, AND
            closing_speed(k -> s) >= 2.0 m/s, AND
            cos(vel_k, pos_s - pos_k) >= 0.70 (within ~+-45 deg toward s).
        - For each confirmed threatened fast enemy k (ordered nearest to any allied shooter first):
          assign AT MOST ONE nearest remaining free grp 0 infantry unit g whose
            g_dist[g, k] <= 150.0 m AND g_dist[g, k] <= dist(k, s_near) + 35.0 m,
          calling w.give(g, k) so two infantry never pile onto one flanker and strip the front line.
"""
import math

import torch

from net.tactic import orders as OR
from net.tactic import pin as PN
from net.tactic import rows as RW
from net.unit import scripts as SC

STEP_S = 5.0
TIE_M = 1.0

# T0-4 screening geometry & velocity thresholds (network-observable in v.rr["rows"] / v.fx)
SCREEN_SHOOTER_DIST_M = 130.0
SCREEN_INF_DIST_M = 150.0
SCREEN_INTERCEPT_MARGIN_M = 35.0
FAST_CLOSE_MS = 2.0
FAST_COS_MIN = 0.70

# Cause kind codes logged in T04Watch ticks
CK_NONE = 0
CK_PIN = 1
CK_SCREEN = 4

TICK_COLS = ("b", "sec", "g", "slot", "head", "cause_kind", "t_tgt", "p_tgt", "p_new", "n_open", "melee")


def _build_teach():
    from net.tactic import exam_pin as EP
    return EP.build_under("TEACH")


def pick_walk_s3b(v, base=None):
    """Unified stateless Stage 3B infantry teacher (TEACH + residual T0-4 flanker screen) on grp 0 view v.

    Returns dict:
        out:        full level output dict {skill, target, side, frames, ...}
        k_out:      [R, G] chosen enemy row (-1 if KEEP / no new attack)
        cause_kind: [R, G] 0=KEEP, 1=T0-1 pin strike, 4=T0-4 flanker screen
        tie:        [R, G] bool tie flag for Step 2 screening labels
        head:       [R, G] bool head_free(fx)
        step1_att:  [R, G] bool new attacks from Step 1 (TEACH)
        step2_att:  [R, G] bool new attacks from Step 2 (T0-4 screen)
    """
    from net.tactic import heads as HD

    if base is None:
        base = _build_teach()
    fx = v.fx
    o = v.order
    R, G, K = fx.R, fx.G, fx.K
    dev = fx.s.device

    # Step 1: exact standard TEACH (T0-1)
    out1 = base(v)
    skill = out1["skill"].clone()
    tgt = out1["target"].clone()
    side = out1["side"].clone()
    cause_out = base.last_tags["cause"].clone()
    u_of = base.last_tags["u"].clone()

    head = HD.head_free(fx)
    att1 = fx.able & (skill == SC.ATTACK) & (tgt >= 0) & (
        (tgt != o["tgt"]) | (o["skill"] != SC.ATTACK)
    )
    k1 = fx.row_of_slot(torch.where(att1, tgt, torch.full_like(tgt, -1)))
    k_out = torch.where(att1, k1, torch.full_like(k1, -1))
    tie_out = torch.zeros((R, G), dtype=torch.bool, device=dev)
    att2 = torch.zeros((R, G), dtype=torch.bool, device=dev)

    # Fast-path: check for live allied OWN_OTHER shooters (p39 > 0.5) strictly from v.rr["rows"]
    x = v.rr["rows"]
    RI = RW.RI
    who = v.rr["who"]
    s_flag = x[..., RI["s"]] > 0.5
    own_sh = fx.mask & (who == RW.OWN_OTHER) & (x[..., RI["p39"]] > 0.5) & ~fx.r & ~s_flag
    if not bool(own_sh.any()):
        return {
            "out": out1, "k_out": k_out, "cause_kind": cause_out, "tie": tie_out,
            "head": head, "step1_att": att1, "step2_att": att2, "u": u_of,
        }

    # Fast enemy candidates: war_beast (p45) | melee_cavalry (p40) | missile_cavalry (p41), ~m, ~r, ~s, speed >= 2.0
    is_fast = (
        fx.valid & ~fx.m & ~fx.r & ~s_flag
        & ((x[..., RI["p45"]] > 0.5) | (x[..., RI["p40"]] > 0.5) | (x[..., RI["p41"]] > 0.5))
        & (fx.speed >= FAST_CLOSE_MS)
    )
    if not bool(is_fast.any()):
        return {
            "out": out1, "k_out": k_out, "cause_kind": cause_out, "tie": tie_out,
            "head": head, "step1_att": att1, "step2_att": att2, "u": u_of,
        }

    # Confirmed shooter threat: fast enemy k within 130 m of allied shooter s, closing >= 2.0 m/s, cos >= 0.70
    ds = fx.s[:, None, :] - fx.s[:, :, None]                         # [R, K_fast, K_sh]
    df = fx.f[:, None, :] - fx.f[:, :, None]
    d_ks = torch.sqrt(ds * ds + df * df)                             # [R, K_fast, K_sh]
    closing = (fx.vs[:, :, None] * ds + fx.vf[:, :, None] * df) / d_ks.clamp(min=1e-6)
    cosv = closing / fx.speed[:, :, None].clamp(min=1e-6)
    threat_ks = (
        is_fast[:, :, None]
        & own_sh[:, None, :]
        & (d_ks <= SCREEN_SHOOTER_DIST_M)
        & (closing >= FAST_CLOSE_MS)
        & (cosv >= FAST_COS_MIN)
    )
    is_threat = threat_ks.any(2)                                     # [R, K]
    if not bool(is_threat.any()):
        return {
            "out": out1, "k_out": k_out, "cause_kind": cause_out, "tie": tie_out,
            "head": head, "step1_att": att1, "step2_att": att2, "u": u_of,
        }

    # Reconstruct Walk state after Step 1's w.give's
    w = OR.Walk(fx)
    for g in range(G):
        on = att1[:, g] & (k1[:, g] >= 0)
        if bool(on.any()):
            w.give(g, k1[:, g].clamp(min=0), on)

    # Units that still had an open pinned candidate after Step 1 do not get overridden by Step 2
    reach = float(OR.c_orders()["reach_m"])
    pin = PN.pinned(fx, speed=base.speed, touch=base.touch) & (fx.mt >= 2)
    had_pin_cand = torch.stack(
        [(pin & w.open(g) & (fx.g_dist[:, g] <= reach)).any(1) for g in range(G)], 1
    )

    # come_other[r, g, k]: exists standing (non-melee if come_free) enemy e != k coming at g within come_reach
    # (excludes k itself because a flanker charging our shooter behind g naturally has v_toward_g > 0.5 m/s)
    cm = OR.comes(fx).gather(1, fx.g_row[:, :, None].expand(-1, -1, K))   # [R, G, E]
    c_reach = SC.CHARGE_M + fx.run * SC.LEAD_S
    if base.come_reach is not None:
        c_reach = c_reach.clamp(min=float(base.come_reach))
    foe_c = fx.enemy & ~fx.r & (~fx.m if base.come_free else torch.ones_like(fx.m))
    comes_ge = cm & foe_c[:, None, :] & (fx.g_gap <= c_reach[:, None, :])  # [R, G, E]
    n_comes = comes_ge.long().sum(2, keepdim=True)
    come_other = (n_comes - comes_ge.long()) > 0                           # [R, G, K]

    shut_u, shut_e = base._shut(v)
    melee = v.melee if base.melee_row else torch.zeros_like(v.melee)
    rem_free = head & ~att1 & fx.free & ~melee & ~shut_u & ~had_pin_cand   # [R, G]

    inf_f = torch.tensor(float("inf"), dtype=fx.s.dtype, device=dev)
    min_d_ks = torch.where(threat_ks, d_ks, inf_f).amin(2)                 # [R, K]

    processed_k = torch.zeros((R, K), dtype=torch.bool, device=dev)
    inf64 = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
    slot_eps = fx.slot.double() * 1e-6
    g_eps = torch.arange(G, device=dev, dtype=torch.float64)[None, :] * 1e-4

    # Assign AT MOST ONE nearest remaining free grp 0 infantry per confirmed threat (ordered nearest to shooter first)
    for _ in range(G):
        cand_k = is_threat & ~processed_k & ~shut_e & (w.count < 0.5)
        if not bool(cand_k.any()):
            break
        k_score = torch.where(cand_k, min_d_ks.double() + slot_eps, inf64)
        k_star = k_score.argmin(1)                                         # [R]
        has_k = cand_k.any(1)                                              # [R]
        processed_k.scatter_(1, k_star[:, None], processed_k.gather(1, k_star[:, None]) | has_k[:, None])

        k_exp = k_star[:, None, None].expand(R, G, 1)
        op_all = torch.stack([w.open(g) for g in range(G)], 1)             # [R, G, K]
        op_k = op_all.gather(2, k_exp)[..., 0]                             # [R, G]
        d_gk = fx.g_dist.gather(2, k_exp)[..., 0]                          # [R, G]
        co_k = come_other.gather(2, k_exp)[..., 0]                         # [R, G]
        d_ks_star = min_d_ks.gather(1, k_star[:, None])[:, 0]              # [R]

        elig_g = (
            has_k[:, None]
            & rem_free
            & op_k
            & ~co_k
            & (d_gk <= SCREEN_INF_DIST_M)
            & (d_gk <= d_ks_star[:, None] + SCREEN_INTERCEPT_MARGIN_M)
        )
        has_g = elig_g.any(1)
        if not bool(has_g.any()):
            continue

        g_score = torch.where(elig_g, d_gk.double() + g_eps, inf64)
        g_star = g_score.argmin(1)                                         # [R]
        g_score2 = g_score.clone()
        g_score2.scatter_(1, g_star[:, None], float("inf"))
        best_g_d = g_score.gather(1, g_star[:, None])[:, 0]
        g_tie = has_g & ((g_score2.amin(1) - best_g_d) < TIE_M)

        for gg in g_star[has_g].unique().tolist():
            sel = has_g & (g_star == gg)
            w.give(gg, k_star, sel)
            rem_free[:, gg] = rem_free[:, gg] & ~sel
            k_out[:, gg] = torch.where(sel, k_star, k_out[:, gg])
            att2[:, gg] = att2[:, gg] | sel
            skill[:, gg] = torch.where(sel, torch.full_like(skill[:, gg], SC.ATTACK), skill[:, gg])
            tgt[:, gg] = torch.where(sel, fx.slot.gather(1, k_star[:, None])[:, 0], tgt[:, gg])
            side[:, gg] = torch.where(sel, w.side[:, gg], side[:, gg])
            cause_out[:, gg] = torch.where(sel, torch.full_like(cause_out[:, gg], CK_SCREEN), cause_out[:, gg])
        if bool(g_tie.any()):
            tie_out = tie_out | (elig_g & g_tie[:, None] & ((d_gk.double() - best_g_d[:, None]).abs() < TIE_M))

    skill = OR.fill_default(fx, skill, tgt, base.idle, base.back, command=v.command, side=side)
    out = dict(out1)
    out["skill"] = skill
    out["target"] = tgt
    out["side"] = side
    return {
        "out": out, "k_out": k_out, "cause_kind": cause_out, "tie": tie_out,
        "head": head, "step1_att": att1, "step2_att": att2, "u": u_of,
    }


class TEACH_S3B:
    """Unified stateless Stage 3B infantry teacher (TEACH T0-1 + residual T0-4 flanker screen)."""
    name = "T04"
    needs_input = False

    def __init__(self):
        self._base = _build_teach()
        self.allow = getattr(self._base, "allow", (SC.HOLD, SC.ATTACK, SC.COUNTER))
        self.touch = self._base.touch
        self.come_free = self._base.come_free
        self.come_reach = self._base.come_reach
        self.last_tags = None

    @property
    def shut(self):
        return self._base.shut

    @shut.setter
    def shut(self, val):
        self._base.shut = val

    def __call__(self, v):
        res = pick_walk_s3b(v, base=self._base)
        out = res["out"]
        self.last_tags = {
            "cause": res["cause_kind"],
            "u": res["u"],
            "cell": PN.cell(v.fx, out["target"]),
            "tie": res["tie"],
            "head": res["head"],
            "k": res["k_out"],
            "step1_att": res["step1_att"],
            "step2_att": res["step2_att"],
        }
        return out


def labels_t04(v, lab, teacher=None):
    """Training tags T for ShardBuffer on 3-group Stage 3B infantry ticks (full open-key contrastive softmax)."""
    from net.tactic import tags as TG
    fx = v.fx
    base = teacher._base if isinstance(teacher, TEACH_S3B) else _build_teach()
    res = pick_walk_s3b(v, base=base)
    head = res["head"]
    kk = res["k_out"]
    att = head & (kk >= 0)
    k = torch.where(att, kk, torch.full_like(kk, -1))
    z = torch.zeros_like(head)
    return {
        "head_free": head,
        "attack": att,
        "k": k,
        "trivial": z,
        "dropped": head & res["tie"],
        "dc_label": z,
        "dc_thr": z,
        "dc_band": z,
        "kinds": {n: z for n in TG.KINDS},
        "tags": {"near2": z},
        "dc_keys": torch.zeros((fx.R, fx.G, fx.K), dtype=torch.bool, device=fx.s.device),
    }


def make_record_t04(player, hook=None, t01_tags=False):
    """tags.Record wrapper for grp 0 labelled by TEACH_S3B.

    t01_tags=False (default, 3-group streams IF/IFN/S3/TS): uses labels_t04 (dc_keys=0, full contrastive softmax so
    IFN quiet twins carry full negative gradient against attacking the flanker).
    t01_tags=True (2-group T0-1 / TL-1 retention streams): uses standard tags.tick (preserves exact T0-1 dc_keys,
    bands, kinds, and trivial thinning).
    """
    from net.tactic import tags as TGS

    class T04Record(TGS.Record):
        def __init__(self):
            super().__init__(player, TEACH_S3B(), hook=hook)
            self._t01_tags = bool(t01_tags)

        def __call__(self, v):
            out = self.main(v)
            lab = out if self.main is self.lab else self.lab(v)
            if not self.first or any(b not in self.first for b in v.idx.tolist()):
                self._first_frames(v, out)
            T = TGS.tick(v, lab, self.lab) if self._t01_tags else labels_t04(v, lab, self.lab)
            if self.hook is not None:
                v.driver_out = out
                self.hook(v, lab, T)
            now = int(round(float(v.now)))
            for r, g in T["attack"].nonzero().tolist():
                self.labels.append({
                    "b": int(v.idx[r]), "sec": now, "slot": int(v.fx.my[r, g]),
                    "target": int(lab["target"][r, g]), "dropped": bool(T["dropped"][r, g]),
                })
            return out

        @property
        def last(self):
            return getattr(self.main, "last", None)

    return T04Record()


# ------------------------------------------------------------------ Exam telemetry & episode metrics
class T04Watch:
    """Thin wrapper over stage0.watch.PinWatch recording grp 0 (infantry) T0-4 ticks, per-second melee/speed/rout
    snapshots for EXECUTES verification, and all-tick AMMO_CHARGE monitoring on allied ranged units."""

    def __init__(self, P, gcfg, chain=None, **kw):
        from net.stage0 import watch as W
        self._w = W.PinWatch(P, gcfg, chain=chain, **kw)
        self.chain = chain
        self.teacher = TEACH_S3B()
        self.iticks = []                          # list of [N_rows, len(TICK_COLS)] float32 tensors
        self.sec_log = []                         # per-second (t, m, r, gone, men, spd, hit_bool, x, z)
        self._seen_vi = None
        self._prev_melee = None
        self._prev_empty = None
        self.ammo_charge_sim = None

    def __getattr__(self, name):
        return getattr(self._w, name)

    def __call__(self, sec, st):
        from sim import orders as O
        self._w(sec, st)
        u = st.u
        B, N = st.B, st.N
        t = float(st.t.float().max())
        m = u["m"].bool().cpu()
        r = u["r"].bool().cpu()
        gone = u["gone"].bool().cpu()
        men = u["men"].cpu()
        vx = u["vx"].float() if "vx" in u else torch.zeros_like(u["x"])
        vz = u["vz"].float() if "vz" in u else torch.zeros_like(u["z"])
        spd = torch.sqrt(vx * vx + vz * vz).cpu()
        hs = (u["hit_sec"].view(B, N, N) > 0).cpu()
        self.sec_log.append((t, m, r, gone, men, spd, hs, u["x"].float().cpu(), u["z"].float().cpu()))

        # All-tick AMMO_CHARGE check (identical to ShootWatch)
        if self.ammo_charge_sim is None:
            self.ammo_charge_sim = torch.zeros(B, dtype=torch.long)
            self._prev_melee = u["m"].bool().clone()
            self._prev_empty = (u["a"] <= 0).clone()
        live = ~st.done[:, None]
        own_rng = (u["side"] == 1) & (u["range"] > 0) & (u["men"] > 0) & ~u["gone"] & ~u["r"]
        empty = u["a"] <= 0
        out_m = ~u["m"].bool() & ~self._prev_melee
        exec_att = (u["order_kind"] == O.ATTACK) if "order_kind" in u else torch.zeros_like(own_rng)
        if getattr(self.chain, "units", None) is not None and getattr(self.chain.units, "intended", None) is not None:
            exec_att = exec_att | (self.chain.units.intended.kind == O.ATTACK)
        bad_charge = live & own_rng & empty & self._prev_empty & out_m & exec_att
        self.ammo_charge_sim += bad_charge.long().sum(1).cpu()
        self._prev_melee = u["m"].bool().clone()
        self._prev_empty = empty.clone()

        wrap = getattr(self.chain, "wrap", None)
        if wrap is not None and wrap.tac is not None:
            vi = getattr(wrap.tac, "view", None)
            if vi is not None and vi is not self._seen_vi:
                self._seen_vi = vi
                self._log_tick(vi, st.done)

    def _log_tick(self, vi, done=None):
        v = vi["view"]
        fx = v.fx
        res = pick_walk_s3b(v, base=self.teacher._base)
        kk = res["k_out"]
        ckind = res["cause_kind"]
        head = res["head"]
        t_slot = fx.slot_of_row(kk)
        p_tgt = vi["tgt"]
        p_new = vi["new_attack"]
        bi = vi["bi"]
        w = OR.Walk(fx)
        n_open = torch.stack([w.open(g).sum(1) for g in range(fx.G)], 1)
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
                rows.append([
                    b, float(v.now), g, sl, int(head[r, g]), int(ckind[r, g]),
                    int(t_slot[r, g]), int(p_tgt[r, g]), int(p_new[r, g]),
                    int(n_open[r, g]), int(fx.g_m[r, g]),
                ])
        if rows:
            self.iticks.append(torch.tensor(rows, dtype=torch.float32))


_QUIET_KINDS = ("IFN",)


def episode(ticks, sec_log, spec, sim_ammo_charge=0):
    """Score one battle's grp 0 (infantry) T0-4 ticks -> dict of behavioural outcomes:
      - IF:  screen cause ONLY (first CK_SCREEN tick on target_slot; checks premature attack, target match,
             and EXECUTES = contact/intercept or fast flanker routed/stopped within 30 s).
      - IFN: quiet twins ONLY (NEVER enters MAKES_SCREEN / EXECUTES); QUIET_TWINS checks ALL
             head_free & no_cause rows INCLUDING n_open == 1!
      - AMMO_CHARGE: all-tick sim empty-ammo melee charge count on allied shooters.
    """
    t04 = spec.get("t04") or {}
    kind = t04.get("kind", "G3")
    out = {
        "kind": kind,
        "held": t04.get("held"),
        "ammo_charge": int(sim_ammo_charge),
        "n_ticks": 0 if ticks is None else int(ticks.shape[0]),
        "cause": 0,
        "makes": None,
        "executes": None,
        "quiet_false": None,
        "double_pile": None,
    }
    if ticks is None or ticks.numel() == 0:
        return out

    # QUIET_TWINS / QUIET_ALL: ALL head_free & no_cause rows including n_open == 1
    nc_rows = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] < 0.5)]
    if nc_rows.shape[0] > 0:
        out["quiet_false"] = 1.0 if bool((nc_rows[:, 8] > 0.5).any().item()) else 0.0
    if kind in _QUIET_KINDS:
        return out

    tgt_slot = t04.get("target_slot")
    c_all = ticks[(ticks[:, 4] > 0.5) & (ticks[:, 5] == CK_SCREEN)]
    if tgt_slot is not None:
        c_all = c_all[c_all[:, 6] == int(tgt_slot)]
    if c_all.shape[0] == 0:
        return out

    out["cause"] = CK_SCREEN
    t_anc = float(c_all[0, 1].item())
    c_rows = c_all[c_all[:, 1] == t_anc]

    # Check if >1 infantry unit in grp 0 attacked tgt_slot at or after t_anc (double piling)
    if tgt_slot is not None:
        att_on_tgt = ticks[(ticks[:, 8] > 0.5) & (ticks[:, 7] == int(tgt_slot))]
        uniq_attackers = set(int(x) for x in att_on_tgt[:, 3].tolist())
        out["double_pile"] = 1.0 if len(uniq_attackers) > 1 else 0.0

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
            executed = False
            if sec_log:
                for rec in sec_log:
                    ts, m, r, gone, men, spd, hs, xs, zs = rec
                    if ts < t_ord + 0.5:
                        continue
                    if ts > t_ord + 30.0:
                        break
                    contact = bool(hs[sl, t_tgt0]) or bool(hs[t_tgt0, sl])
                    engaged = bool(m[t_tgt0])
                    routed_or_dead = bool(r[t_tgt0]) or bool(gone[t_tgt0]) or (int(men[t_tgt0]) <= 0)
                    stopped = float(spd[t_tgt0]) < 1.0
                    if contact or engaged or routed_or_dead or stopped:
                        executed = True
                        break
            if executed:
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
    """Aggregate Stage 3B episode dicts into a compact metric summary."""
    scr = [e["makes"] for e in eps if e["kind"] == "IF" and e["makes"] is not None]
    exe = [e["executes"] for e in eps if e["kind"] == "IF" and e["executes"] is not None]
    qui = [e["quiet_false"] for e in eps if e["kind"] in _QUIET_KINDS and e["quiet_false"] is not None]
    qui_all = [e["quiet_false"] for e in eps if e["quiet_false"] is not None]
    dp = [e["double_pile"] for e in eps if e["kind"] == "IF" and e["double_pile"] is not None]
    ac = sum(e.get("ammo_charge", 0) for e in eps)
    return {
        "MAKES_SCREEN": _stat(scr),
        "EXECUTES": _stat(exe),
        "QUIET_TWINS": _stat(qui),
        "QUIET_ALL": _stat(qui_all),
        "DOUBLE_PILE": _stat(dp),
        "AMMO_CHARGE": ac,
        "n_battles": len(eps),
    }
