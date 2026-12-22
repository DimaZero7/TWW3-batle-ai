"""CPU parity tests for Speed Wave D1-A (Rollout & Batch Architecture)."""
from __future__ import annotations

import argparse
import copy
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.common import branch_rollout as BR
from net.common import hybrid_snapshot as HS
from net.common import parallel_rollout as PR
from net.common import train_spr_v2 as spr
from net.operative import hybrid_runner as HR
from net.operative import train_operative_s3 as s3
from net.operative import train_operative_v2 as v2
from net.strategist import train_generic_strat as shared
from net.tactic import decide as DC
from net.tactic import train_tactic_v4 as TV4_TR
from sim import abilities
from sim import battle
from sim import params as sim_params
from sim import state as S
from sim import terrain
from sim.orders import Orders


class _DummyOpNet(torch.nn.Module):
    kind = "operative_v2"

    def __init__(self, g: int | None = None):
        super().__init__()
        self.g = int(HS.ocfg()["groups"]) if g is None else int(g)

    def forward(self, inputs, ctx, **kwargs):
        b = ctx.own.shape[0]
        dev = ctx.own.device
        new = v2.GR.Groups.empty(b, ctx.own.shape[1], self.g, dev)
        task = torch.zeros((b, self.g), dtype=torch.bool, device=dev)
        moved = torch.zeros((b, self.g), dtype=torch.bool, device=dev)
        return {"new": new, "task": task, "moved": moved}, {}


class _DummyTacNet(torch.nn.Module):
    kind = "tactic_v4"
    disable_assault_fill = True


def _make_entries(map_names, n_per_map, seed=12345):
    gen = spr.SGEN.ScenarioGenerator(train_maps=tuple(map_names), load_terrain=True)
    entries = []
    cur = seed
    for m in map_names:
        for i in range(n_per_map):
            cur += 1
            att = 1 + (i % 2)
            ent = gen.sample_scenario(
                cur, mode="equal_1x", split="val", attacker=att, map_name=m,
                enemy_formation=spr.SGEN.ENEMY_FORMATIONS[(i // 2) % len(spr.SGEN.ENEMY_FORMATIONS)],
                ood=False,
            )
            ent["plan"] = {"task": "destroy" if att == 1 else "hold"}
            entries.append(ent)
    return entries


def _fake_roll(b=4, n=4, dev="cpu"):
    u = {
        "side": torch.tensor([[1, 1, 2, 2]] * b, dtype=torch.long, device=dev),
        "cost": torch.tensor([[100.0, 200.0, 150.0, 150.0]] * b, dtype=torch.float32, device=dev),
        "men": torch.tensor([[100, 100, 100, 100]] * b, dtype=torch.float32, device=dev),
        "men0": torch.tensor([[100, 100, 100, 100]] * b, dtype=torch.float32, device=dev),
        "hp": torch.ones((b, n), dtype=torch.float32, device=dev),
        "gone": torch.zeros((b, n), dtype=torch.bool, device=dev),
        "r": torch.zeros((b, n), dtype=torch.bool, device=dev),
    }
    st = S.State(
        u,
        torch.zeros(b, dtype=torch.float32, device=dev),
        torch.ones(b, dtype=torch.long, device=dev),
        torch.zeros(b, dtype=torch.bool, device=dev),
        torch.zeros(b, dtype=torch.long, device=dev),
        torch.full((b,), -1.0, dtype=torch.float32, device=dev),
        500.0,
        [[] for _ in range(b)],
        {},
    )
    st_root = BR._slice_state(st, list(range(b)))
    roll = SimpleNamespace(
        B=b, N=n, device=dev, st=st, st_root=st_root, P=SimpleNamespace(sim={}),
        greedy_op=True, greedy_tac=True, en_scripts=["ai_train"] * b,
        sec=30, poll_every=1, disable_stall_termination=False,
        parcel_errors=0, contract_errors=0,
        stalled=torch.zeros(b, dtype=torch.bool, device=dev),
        term_paid=torch.zeros(b, dtype=torch.bool, device=dev),
        term_win=torch.zeros(b, dtype=torch.bool, device=dev),
        term_loss=torch.zeros(b, dtype=torch.bool, device=dev),
        term_stall=torch.zeros(b, dtype=torch.bool, device=dev),
        term_trade=torch.zeros(b, dtype=torch.float32, device=dev),
        _root_trade_cache=BR.trade_score(st_root),
    )

    def _trade_score(cur=None):
        return BR.trade_score(roll.st if cur is None else cur, root_score=roll._root_trade_cache)

    def _gather(idx_list):
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=dev)
        dst = SimpleNamespace(**vars(roll))
        dst.B = len(idx_list)
        dst.st = BR._slice_state(roll.st, idx_list)
        dst.st_root = BR._slice_state(roll.st_root, idx_list)
        dst.en_scripts = [roll.en_scripts[i] for i in idx_list]
        for k in ("stalled", "term_paid", "term_win", "term_loss", "term_stall", "term_trade", "_root_trade_cache"):
            setattr(dst, k, getattr(roll, k)[idx].clone())

        def _dt(cur=None):
            return BR.trade_score(dst.st if cur is None else cur, root_score=dst._root_trade_cache)

        dst.trade_score = _dt
        dst.finalize_outcome = lambda **kw: _finalize(dst, **kw)
        dst.gather = lambda ii: _gather_from(dst, ii)
        dst.step_second = lambda step_fn: _step_second(dst, step_fn)
        return dst

    def _gather_from(src, idx_list):
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=dev)
        dst = SimpleNamespace(**vars(src))
        dst.B = len(idx_list)
        dst.st = BR._slice_state(src.st, idx_list)
        dst.st_root = BR._slice_state(src.st_root, idx_list)
        dst.en_scripts = [src.en_scripts[i] for i in idx_list]
        for k in ("stalled", "term_paid", "term_win", "term_loss", "term_stall", "term_trade", "_root_trade_cache"):
            setattr(dst, k, getattr(src, k)[idx].clone())
        dst.trade_score = lambda cur=None: BR.trade_score(dst.st if cur is None else cur, root_score=dst._root_trade_cache)
        dst.finalize_outcome = lambda **kw: _finalize(dst, **kw)
        dst.gather = lambda ii: _gather_from(dst, ii)
        dst.step_second = lambda step_fn: _step_second(dst, step_fn)
        return dst

    def _finalize(r, *, timeout_on_horizon=True, **_):
        fin_end, win_end, loss_end = v2.OP_T._battle_done_and_winner(r.st)
        cur_trade = r.trade_score()
        done_end = fin_end | r.stalled
        at_limit = r.st.done | timeout_on_horizon
        is_st_e = r.stalled & ~fin_end
        is_to_e = at_limit & ~r.term_paid & ~done_end
        return {
            "trade": torch.where(r.term_paid, r.term_trade, cur_trade),
            "stall": torch.where(r.term_paid, r.term_stall, is_st_e),
            "timeout": is_to_e,
        }

    def _step_second(r, step_fn):
        fin_now, win_now, loss_now = v2.OP_T._battle_done_and_winner(r.st)
        done_eff = r.term_paid | fin_now | r.stalled
        just_fin = done_eff & ~r.term_paid
        cur_trade = r.trade_score()
        is_st_j = r.stalled & ~fin_now
        r.term_win = torch.where(just_fin, win_now, r.term_win)
        r.term_loss = torch.where(just_fin, loss_now, r.term_loss)
        r.term_stall = torch.where(just_fin, is_st_j, r.term_stall)
        r.term_trade = torch.where(just_fin, cur_trade, r.term_trade)
        r.term_paid = r.term_paid | just_fin
        step_fn(r)
        r.sec += 1

    roll.trade_score = _trade_score
    roll.gather = _gather
    roll.finalize_outcome = lambda **kw: _finalize(roll, **kw)
    roll.step_second = lambda step_fn: _step_second(roll, step_fn)
    return roll


def test_compact_live_after_fork_plus_180_exact_trend_parity():
    def run_case(*, allow_compact: bool):
        roll = _fake_roll(b=4)
        trk = HS.CampaignTracker(roll, disable_stall_termination=False)
        trends = s3.Trends(roll)
        # Deterministic per-battle damage & terminal schedule using BATTLE_ID-free row tags encoded in cost/hp.
        def step_fn(r):
            s = r.sec + 1
            for i in range(r.B):
                if r.term_paid[i] or r.st.done[i]:
                    continue
                tag = int(round(float(r.st.u["cost"][i, 0])))  # 101, 102, 103, 104
                r.st.u["hp"][i, 0] = max(0.05, float(r.st.u["hp"][i, 0]) - 0.002 * (tag - 100))
                r.st.u["hp"][i, 2] = max(0.05, float(r.st.u["hp"][i, 2]) - 0.003)
                if tag == 101 and s == 80:
                    # Rout win before +180
                    r.st.u["gone"][i, 2:] = True
                    r.st.done[i] = True
                elif tag == 102 and s == 205:
                    # Stall before compaction window finishes
                    r.stalled[i] = True
                elif tag == 103 and s == 255:
                    # Rout loss after compaction 4->2
                    r.st.u["gone"][i, :2] = True
                    r.st.done[i] = True
                # tag 104 runs to horizon -> timeout

        for i in range(4):
            roll.st.u["cost"][i, 0] = 101.0 + i
            roll.st_root.u["cost"][i, 0] = 101.0 + i
        roll._root_trade_cache = BR.trade_score(roll.st_root)
        trk = HS.CampaignTracker(roll, disable_stall_termination=False)
        trends = s3.Trends(roll)

        rt = object.__new__(shared.Runtime)
        rt.step = step_fn
        # Ensure bucket list supports 4 -> 2 compaction.
        step_fn.buckets = (2, 4)
        step_fn.select_bucket = lambda b: 2 if b <= 2 else 4

        end = 280
        trend_end = min(end, roll.sec + 180)
        if allow_compact:
            rt.advance(roll, trk, trend_end, terminal=False, observe=trends)
            u = rt.advance(roll, trk, end, terminal=True, observe=None)
        else:
            u = rt.advance(roll, trk, end, terminal=True, observe=trends)
        return u, trends.targets(roll, trk), trk.stall, trk.timeout, trk.trade, trk.frozen

    u_ref, tr_ref, st_ref, to_ref, td_ref, fr_ref = run_case(allow_compact=False)
    u_cmp, tr_cmp, st_cmp, to_cmp, td_cmp, fr_cmp = run_case(allow_compact=True)
    assert bool(fr_ref.all()) and bool(fr_cmp.all())
    # Row 0: win, Row 1: stall, Row 2: loss, Row 3: timeout
    assert bool(st_cmp[1]) and not bool(st_cmp[[0, 2, 3]].any())
    assert bool(to_cmp[3]) and not bool(to_cmp[[0, 1, 2]].any())
    assert torch.equal(u_cmp, u_ref), f"u diff: {(u_cmp - u_ref).abs().max()}"
    assert torch.equal(tr_cmp, tr_ref), f"trend diff: {(tr_cmp - tr_ref).abs().max()}"
    assert torch.equal(st_cmp, st_ref)
    assert torch.equal(to_cmp, to_ref)
    assert torch.equal(td_cmp, td_ref)


def test_collect_uses_two_phase_advance_for_compaction(monkeypatch):
    calls = []
    roll = _fake_roll(b=4)
    roll.sec = 30
    roll.G = 8
    roll.op_step_idx = 0
    roll.op_every = 15
    roll.tac_every = 5
    roll.destroy = torch.tensor([True, True, False, False])
    roll.groups = v2.GR.Groups.empty(4, 4, 8, "cpu")
    roll.groups.drop_dead = lambda raw: None
    roll.axes = None
    roll.seer = SimpleNamespace(peek=lambda st: None)
    roll.push_history_once = lambda raw: None
    roll.escalate_attacker = lambda raw, sec, **kw: None
    roll._build_op_input = lambda raw, sec: {}
    roll.apply_op = lambda *a, **kw: None
    roll.engine = SimpleNamespace(intents=[{}, {}, {}, {}])
    trk = HS.CampaignTracker(roll, disable_stall_termination=True)

    def fake_advance(r, t, end, *, terminal=True, observe=None, on_compact=None):
        calls.append((r.sec, end, terminal, observe is not None))
        r.sec = end
        if terminal:
            t.frozen.fill_(True)
            t.u_term = torch.linspace(0.1, 0.8, r.B)
            t.trade = torch.linspace(0.0, 0.7, r.B)
            t.stall.zero_()
            t.timeout = torch.arange(r.B) % 3 == 2
        return t.u_term

    rt = SimpleNamespace(
        args=argparse.Namespace(max_sec=600, smoke=False, branch_max_sec=None, K=2,
                                fail_on_dead_early_forks=False, train_t4_adapter=False,
                                min_u_spread=0.05),
        train=iter([[]]),
        start=lambda entries: (roll,),
        advance=fake_advance,
    )
    fake_out = {
        "new": roll.groups, "task": torch.zeros((4, 8), dtype=torch.bool),
        "moved": torch.zeros((4, 8), dtype=torch.bool),
        "act": {}, "stage3": {"atomic": torch.zeros(4, dtype=torch.long)},
        "lp": torch.zeros(4), "kl_steps": [("atomic", torch.zeros((4, 4)), torch.ones(4, dtype=torch.bool))],
    }
    monkeypatch.setattr(shared, "campaign_tracker", lambda r: trk)
    monkeypatch.setattr(v2.ONN, "ctx_of", lambda *a, **kw: None)
    monkeypatch.setattr(v2.HR, "cyclic_g_order", lambda *a, **kw: None)
    monkeypatch.setattr(s3, "proposals", lambda *a, **kw: fake_out)
    monkeypatch.setattr(shared, "informative", lambda u, d, args, sec: torch.ones(len(u), dtype=torch.bool))
    monkeypatch.setattr(s3, "atomic_winners", lambda k, u: (torch.zeros(len(u), dtype=torch.long), torch.ones(len(u), dtype=torch.bool)))
    monkeypatch.setattr(s3, "winning_records", lambda *a: iter(()))

    bank = s3.collect(rt, 30, iteration=1)
    assert bank is not None
    # Root advance to 30, phase (a) 30->210 with observe=trends, phase (b) 210->600 with terminal=True, observe=None
    assert calls == [(30, 30, False, False), (30, 210, False, True), (210, 600, True, False)]
    assert bank["trend"].shape == (4, 6)
    assert torch.equal(bank["trend"][:, 5], torch.tensor([0.0, 1.0, 0.0, 0.0]))


def test_coord_counts_tensor_matches_reference_python():
    b, g = 4, 5
    torch.manual_seed(7)
    intents = [
        {0: SimpleNamespace(sync_to=2, t_effect=15.0, pace="WALK"), 2: SimpleNamespace(sync_to=0, t_effect=0.0, pace="RUN")},
        {1: SimpleNamespace(sync_to=3, t_effect=30.0, pace="RUN")},
        {},
        {4: SimpleNamespace(sync_to=1, t_effect=45.0, pace="WALK")},
    ]
    new_on = torch.rand(b, g) > 0.3
    task = torch.rand(b, g) > 0.25
    own_live = torch.tensor([True, True, False, True])
    last_done = torch.tensor([False, True, False, False])
    stage3 = {
        "effect": torch.randint(0, 5, (b, g)),
        "sync": torch.randint(0, g + 2, (b, g)),
        "lead": torch.randint(0, 6, (b, g)),
        "speed": torch.randint(0, 3, (b, g)),
    }
    act = {"verb": torch.randint(0, 4, (b, g)), "pace": torch.randint(0, 3, (b, g))}
    new = SimpleNamespace(on=new_on, verb=torch.randint(0, 4, (b, g)), pace=torch.randint(0, 3, (b, g)))
    out = {"task": task, "act": act, "new": new, "stage3": stage3}
    roll = SimpleNamespace(
        destroy=torch.tensor([False, True, False, True]),
        last_done_eff=last_done,
        engine=SimpleNamespace(intents=intents),
    )

    got = s3.coord_counts_tensor(roll, out, own_live).tolist()
    # Original reference loop
    use = out["task"] & (~roll.last_done_eff & own_live)[:, None]
    rows = torch.stack([use, new.on, *(stage3[k] for k in s3.COORD_FIELDS), act["verb"], new.verb, act["pace"], new.pace], -1).tolist()
    ref = [[0] * 10 for _ in range(2)]
    for t_flag, old, batch in zip(roll.destroy.tolist(), intents, rows, strict=True):
        bucket = ref[int(t_flag)]
        for gid, (used, _, effect, sync, lead, speed, vb, verb, pc, pace) in enumerate(batch):
            if not used:
                continue
            parent = old.get(gid)
            partner = parent.sync_to if parent else -1
            if partner >= 0 and not batch[partner][1]:
                partner = -1
            time = parent.t_effect if parent else 0.0
            paces = {"any": parent.pace if parent else "WALK", "slow": "WALK", "fast": "RUN"}
            changed = (vb != verb, sync != 0 and sync - 2 != partner,
                       lead != 0 and (lead - 1) * 15 != time, paces[DC.PACES[pc]] != paces[DC.PACES[pace]])
            bucket[0] += 1
            bucket[9] += int(pc != pace)
            for i, value in enumerate((effect, sync, lead, speed)):
                bucket[1 + i] += int(value == 0)
                bucket[5 + i] += int(changed[i])
    assert got == ref


def test_val_mixed_maps_32_vs_two_single_map_16_exact_parity():
    maps = ("ksl_plains_01", "brt_hills_01")
    pool = _make_entries(maps, n_per_map=16, seed=4242)
    P = copy.deepcopy(sim_params.load())
    battle.freeze_params_cache(P, device="cpu")
    jobs_mixed = v2._crn_val_jobs(argparse.Namespace(seed=101, batch_size=32), pool, mixed_maps=True)
    jobs_single = v2._crn_val_jobs(argparse.Namespace(seed=101, batch_size=16), pool, mixed_maps=False)
    assert len(jobs_mixed) == 1 and len(jobs_mixed[0][0]) == 32
    assert len(jobs_single) == 2 and all(len(j[0]) == 16 for j in jobs_single)

    # Exact RNG script assignment & battle ID parity
    spec_mix = TV4_TR._build_batch_spec_from_entries(jobs_mixed[0][0], P, "cpu", rng=random.Random(0), bid_base=jobs_mixed[0][1])
    specs_sng = [
        TV4_TR._build_batch_spec_from_entries(e, P, "cpu", rng=random.Random(0), bid_base=bid)
        for e, bid, _ in jobs_single
    ]
    assert spec_mix["map_name"] == "mixed"
    assert spec_mix["enemy_scripts"] == specs_sng[0]["enemy_scripts"] + specs_sng[1]["enemy_scripts"]
    assert torch.equal(spec_mix["st"].u[S.BATTLE_ID], torch.cat([s["st"].u[S.BATTLE_ID] for s in specs_sng], 0))
    assert torch.equal(spec_mix["st"].u["terr"], torch.cat([s["st"].u["terr"] for s in specs_sng], 0))
    assert len({id(nv) for nv in spec_mix["nav_list"]}) == 2
    assert all(a is b for a, b in zip(spec_mix["nav_list"], specs_sng[0]["nav_list"] + specs_sng[1]["nav_list"]))

    # Run real HybridRollout with grouped snap_passable_orders & real physics for 15s
    op_net, tac_net = _DummyOpNet(), _DummyTacNet()
    sim_step = battle.stepper("cpu", compile=False)
    r_mix = HS.HybridRollout(spec_mix, op_net, tac_net, P, "cpu", check_parcels=True)
    r_sng = [HS.HybridRollout(s, op_net, tac_net, P, "cpu", check_parcels=True) for s in specs_sng]
    for _ in range(15):
        r_mix.step_second(sim_step)
        for rs in r_sng:
            rs.step_second(sim_step)

    out_mix = r_mix.finalize_outcome(timeout_on_horizon=True)
    out_sng = [rs.finalize_outcome(timeout_on_horizon=True) for rs in r_sng]
    trade_sng = torch.cat([o["trade"] for o in out_sng], 0)
    assert torch.equal(out_mix["trade"], trade_sng), f"trade diff: {(out_mix['trade'] - trade_sng).abs().max()}"
    for k in ("x", "z", "hp", "men", "morale"):
        ref_k = torch.cat([rs.st.u[k] for rs in r_sng], 0)
        assert torch.equal(r_mix.st.u[k], ref_k), f"st.u[{k}] diff"

    # Also verify exact val_macro parity via CampaignTracker
    t_mix = HS.CampaignTracker(r_mix)
    t_mix.update(r_mix, timeout_on_horizon=True)
    ts = [HS.CampaignTracker(rs) for rs in r_sng]
    for rs, t in zip(r_sng, ts):
        t.update(rs, timeout_on_horizon=True)
    u_sng = torch.cat([t.u_term for t in ts], 0)
    d_mix = r_mix.destroy
    assert torch.equal(t_mix.u_term, u_sng)
    macro_mix = v2._val_macro(float(t_mix.u_term.mean()), float(t_mix.u_term[~d_mix].mean()), float(t_mix.u_term[d_mix].mean()))
    macro_sng = v2._val_macro(float(u_sng.mean()), float(u_sng[~d_mix].mean()), float(u_sng[d_mix].mean()))
    assert macro_mix == macro_sng


def test_cached_root_trade_score_parity_and_no_recompute():
    roll = _fake_roll(b=4)
    roll.st.u["hp"][0, 0] = 0.4
    roll.st.u["hp"][1, 2] = 0.2
    roll.st.u["r"][2, 1] = True
    roll.st.u["gone"][3, 3] = True
    ref = BR.trade_score(roll.st, roll.st_root)
    cached = BR.trade_score(roll.st, root_score=roll._root_trade_cache)
    assert torch.equal(cached, ref)
    assert torch.equal(roll.trade_score(), ref)

    # Gather (permuted + duplicated CRN rows) preserves exact cache
    g_roll = roll.gather([3, 1, 1, 0])
    assert torch.equal(g_roll.trade_score(), BR.trade_score(g_roll.st, g_roll.st_root))

    # Ensure step_second / finalize_outcome do not call BR.trade_score(st, st_root)
    real_ts = BR.trade_score
    seen_st0 = []

    def spy_ts(st, st0=None, *, root_score=None):
        if st0 is not None:
            seen_st0.append(st0)
        return real_ts(st, st0, root_score=root_score)

    with patch.object(BR, "trade_score", spy_ts):
        g_roll.step_second(lambda r: None)
        g_roll.finalize_outcome(timeout_on_horizon=True)
    assert not seen_st0


def test_freeze_params_cache_and_cg_stats_export():
    # 1. cg_stats export on fixed_stepper
    def dummy_step(st, orders, params):
        return st

    dummy_step.cg_stats = {"captures": 2, "replays": 10, "fallbacks": 1, "errors": 0}
    wrapped = PR.fixed_stepper(dummy_step, 4, buckets=(2, 4))
    assert wrapped.cg_stats is dummy_step.cg_stats
    dummy_step.cg_stats["replays"] += 5
    assert wrapped.cg_stats["replays"] == 15

    def plain_step(st, orders, params):
        return st

    assert PR.fixed_stepper(plain_step, 4, buckets=(2, 4)).cg_stats is None

    # 2. Unfrozen params still detects mutations strictly
    p_unfrozen = sim_params.load()
    sig0 = battle._params_graph_sig(p_unfrozen)
    tbl0 = abilities.table(p_unfrozen, "cpu")
    p_mut = copy.deepcopy(p_unfrozen)
    p_mut.sim["morale"]["rout_m"] = float(p_mut.sim["morale"].get("rout_m", 0.0)) + 1.0
    assert battle._params_graph_sig(p_mut) != sig0

    # 3. Frozen params fast-path matches exact sig/table and skips strict guard deepcopy
    p_frozen = copy.deepcopy(sim_params.load())
    battle.freeze_params_cache(p_frozen, device="cpu")
    assert battle._params_graph_sig(p_frozen) == sig0
    assert torch.equal(abilities.table(p_frozen, "cpu"), tbl0)
    with patch.object(battle.copy, "deepcopy", side_effect=AssertionError("deepcopy called on frozen params")):
        assert battle._params_graph_sig(p_frozen) == sig0
        assert abilities.table(p_frozen, "cpu") is abilities.table(p_frozen, torch.device("cpu"))


def test_snap_passable_orders_multi_nav_grouped_parity():
    class _FakeNav:
        has_terrain = True

        def __init__(self, threshold):
            self.threshold = threshold
            self.calls = 0

        def is_blocked_pt_torch(self, x, z, r_m=0.0, margin=0.0):
            self.calls += 1
            return x > self.threshold

    nv_a, nv_b = _FakeNav(5.0), _FakeNav(10.0)
    b, n = 6, 4
    xs = torch.arange(b * n, dtype=torch.float32).view(b, n)
    zs = torch.zeros(b, n)
    kind = torch.full((b, n), 1, dtype=torch.long)  # O.MOVE = 1
    intended = Orders(
        kind, xs, zs, torch.full((b, n), -1, dtype=torch.long),
        torch.zeros((b, n), dtype=torch.bool), torch.full((b, n), -1, dtype=torch.long),
        torch.full((b, n), -1, dtype=torch.long), zs, zs,
    )
    nav_list = [nv_a, nv_b, nv_a, nv_b, nv_a, nv_b]
    # Keep blocked mask False by using negative x offsets with mv_mask=False so we isolate the grouped check count.
    live_u = torch.zeros((b, n), dtype=torch.bool)
    out = HR.snap_passable_orders(intended, torch.zeros((b, n, 20)), live_u, {}, nav_list)
    assert out is intended
    # 2 unique navs x 2 calls (xs and xs_q) = 4 total calls, instead of 6 x 2 = 12
    assert nv_a.calls == 2 and nv_b.calls == 2


def test_frozen_abilities_cuda_graph_key_and_ext_refs_after_table_dev_clear():
    import gc
    import weakref

    abilities._TABLE_DEV.clear()
    abilities._TABLE_PARAMS_CACHE.clear()
    p1 = copy.deepcopy(sim_params.load())
    battle.freeze_params_cache(p1, device="cpu")
    t1 = abilities.table(p1, "cpu")
    t1_ref = weakref.ref(t1)

    p2 = copy.deepcopy(sim_params.load())
    # Mutate an ability numeric field so p2 builds a distinct table tensor t2.
    first_ab = next(iter(p2.abilities))
    p2.abilities[first_ab]["active_s"] = float(p2.abilities[first_ab].get("active_s", 0.0)) + 1.5
    battle.freeze_params_cache(p2, device="cpu")
    t2 = abilities.table(p2, "cpu")
    assert t2 is not t1 and not torch.equal(t2, t1)

    st = S.State(
        {"side": torch.ones((1, 2), dtype=torch.long)},
        torch.zeros(1), torch.ones(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.long),
        torch.full((1,), -1.0), 500.0, [[]], {},
    )
    z = torch.zeros((1, 2))
    ord_ = Orders(z.long(), z, z, z.long() - 1, z.bool(), z.long() - 1, z.long() - 1, z, z)

    key1 = battle._cuda_graph_key(st, ord_, p1, 0.5)
    frozen_ab1 = battle._frozen_abilities_table(p1, st.device)
    assert frozen_ab1 is t1
    ext_refs = (dict(battle.detour._STACK), dict(getattr(battle.detour, "_DEV", {})),
                dict(battle.terrain._DEV), dict(battle.ground._DEV),
                dict(getattr(abilities, "_TABLE_DEV", {})), frozen_ab1)
    assert ext_refs[-1] is t1
    assert any(isinstance(part, tuple) and id(t1) in part for part in key1)

    # Clear global table cache and drop local refs to p1 and t1; ext_refs must keep t1 alive.
    abilities._TABLE_DEV.clear()
    abilities._TABLE_PARAMS_CACHE.clear()
    del p1, t1, frozen_ab1
    gc.collect()
    assert t1_ref() is not None
    assert ext_refs[-1] is t1_ref()

    # p2 must get a distinct graph key (different id(t2) and params sig).
    key2 = battle._cuda_graph_key(st, ord_, p2, 0.5)
    assert key2 != key1
    assert any(isinstance(part, tuple) and id(t2) in part for part in key2)
    assert any(isinstance(part, tuple) and id(t1_ref()) in part for part in key1)
    assert id(t2) != id(t1_ref())


def test_waved25_runtime_start_strat_fp32_even_with_bf16_nets(monkeypatch):
    """Wave D2.5: Runtime.start() must execute self.strat in FP32 even when --bf16-nets is enabled,
    so strategist logits/means and t=0 deployments are bit-exact across bf16_nets and batching."""
    import contextlib
    from net.strategist import generic_net as GN

    maps = ("ksl_plains_01", "brt_hills_01")
    pool = _make_entries(maps, n_per_map=8, seed=777)
    P = copy.deepcopy(sim_params.load())
    battle.freeze_params_cache(P, device="cpu")
    torch.manual_seed(123)
    strat = GN.GenericStrategistNet().eval()
    op_net, tac_net = _DummyOpNet(), _DummyTacNet()

    bf16_calls = []

    @contextlib.contextmanager
    def _spy_bf16(enabled, device, *modules):
        bf16_calls.append((bool(enabled), tuple(modules)))
        yield

    monkeypatch.setattr(v2.HS, "bf16_modules", _spy_bf16)

    def _make_rt(bf16_nets: bool):
        rt = object.__new__(shared.Runtime)
        rt.args = argparse.Namespace(device="cpu", max_sec=600, bf16_nets=bf16_nets, check_parcels_train=False)
        rt.P = P
        rt.rng = random.Random(0)
        rt.bid = 1000
        rt.strat = strat
        rt.op = op_net
        rt.tac = tac_net
        rt.bb = None
        rt.flags = dict(disable_assault_fill=True, wave1_retreat_safe=False)
        return rt

    # Run mixed batch of 16 vs two single-map batches of 8 with bf16_nets=True and bf16_nets=False
    jobs_mix = v2._crn_val_jobs(argparse.Namespace(seed=101, batch_size=16), pool, mixed_maps=True)
    jobs_sng = v2._crn_val_jobs(argparse.Namespace(seed=101, batch_size=8), pool, mixed_maps=False)

    out_mix_fp32 = _make_rt(False).start(jobs_mix[0][0], k=1, val_bid=jobs_mix[0][1])
    out_mix_bf16 = _make_rt(True).start(jobs_mix[0][0], k=1, val_bid=jobs_mix[0][1])
    assert all(strat not in mods for _en, mods in bf16_calls), "self.strat must NOT be wrapped in bf16_modules"

    # Bit-exact deployment coordinates at t=0 between bf16_nets=False and bf16_nets=True
    for k in ("x", "z", "b"):
        assert torch.equal(out_mix_fp32[0].st.u[k], out_mix_bf16[0].st.u[k]), f"t=0 u[{k}] differs with bf16_nets"

    # Bit-exact deployment coordinates at t=0 between mixed B=16 and 2x single-map B=8
    rt_sng = _make_rt(True)
    rolls_sng = [rt_sng.start(e, k=1, val_bid=bid)[0] for e, bid, _ in jobs_sng]
    for k in ("x", "z", "b"):
        ref_k = torch.cat([r.st.u[k] for r in rolls_sng], 0)
        assert torch.equal(out_mix_bf16[0].st.u[k], ref_k), f"t=0 mixed vs single-map u[{k}] differs"

    # Also verify HybridRollout still keeps bf16_nets flag
    assert out_mix_bf16[0].bf16_nets is True
    assert out_mix_fp32[0].bf16_nets is False

    # Also verify replay_strat_banks() keeps rt.strat and anchor in FP32 (never wrapped in bf16_modules)
    bf16_calls.clear()
    rt_rep = _make_rt(True)
    rt_rep.args.kl_cap = 0.5
    rt_rep.args.anchor_kl_coef = 0.1
    rt_rep.args.replay_epochs = 1
    anchor = copy.deepcopy(strat).eval().requires_grad_(False)
    for p in rt_rep.strat.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(rt_rep.strat.parameters(), lr=1e-4)
    _, inputs, modes, samples = out_mix_bf16
    banks = [{
        "inputs": inputs,
        "parent": torch.arange(2, dtype=torch.long),
        "modes": modes[:2],
        "samples": {k: v[:2] for k, v in samples.items()},
        "u": torch.tensor([[0.2, 0.8]]),
        "destroy": torch.tensor([True]),
    }]
    shared.replay_strat_banks(rt_rep, opt, anchor, banks)
    assert bf16_calls == [], f"replay_strat_banks must not call bf16_modules, got {bf16_calls}"
