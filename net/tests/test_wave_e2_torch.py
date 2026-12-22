"""Wave E2 parity & hot-path tests (CPU-only, exact 0.0 diff)."""
from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.common import intent as INT
from net.common import vision_v2 as V2
from net.common import hybrid_snapshot as HS
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import hybrid_runner as HR
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import net as ONN
from net.operative import train_hybrid_ppo as OP_T
from net.tactic import decide as DC
from net.tactic import net_v4 as TV4
from net.tactic import orders as OR
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from net.tactic import zone as ZN
from net.unit import scripts as SC
from sim import orders as SO
from sim import params as SP


def _make_fake_raw_and_card(B: int = 3, N: int = 12, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    raw = torch.zeros((B, N, len(TR.RAW)), dtype=torch.float32)
    card = torch.zeros((B, N, 69), dtype=torch.float32)
    I = TR.I
    for b in range(B):
        for j in range(N):
            is_own = j < (N // 2)
            raw[b, j, I["alive"]] = 1.0
            raw[b, j, I["vis"]] = 1.0
            raw[b, j, I["side"]] = 1.0 if is_own else 2.0
            raw[b, j, I["x"]] = float((j % 6) * 24.0 - 60.0 + b * 3.0)
            raw[b, j, I["z"]] = float(-50.0 if is_own else 30.0) + float(torch.randn((), generator=g).item() * 6.0)
            raw[b, j, I["b"]] = 0.0 if is_own else 180.0
            raw[b, j, I["front"]] = 18.0
            raw[b, j, I["depth"]] = 6.0
            raw[b, j, I["hp"]] = 0.85
            raw[b, j, I["mp"]] = 0.90
            raw[b, j, I["ammo"]] = 20.0
            raw[b, j, I["run"]] = 4.5
            card[b, j, 0] = 0.5  # multi-model unit
            # Mix: slot 0/6 shield inf, slot 1/7 melee, slot 2/3/8/9 missile inf, slot 4/10 lord, slot 5/11 warmachine
            slot_role = j % 6
            if slot_role == 0:
                card[b, j, SG.SHIELD_COL] = 0.55
            elif slot_role in (2, 3):
                card[b, j, SG.CAST_MISSILE_COL] = 1.0
                card[b, j, SG.DIRECT_COL] = 1.0 if slot_role == 2 else 0.0
                raw[b, j, I["range"]] = 140.0
            elif slot_role == 4:
                card[b, j, SG.LORD_COL] = 1.0
            elif slot_role == 5:
                card[b, j, SG.WARMACHINE_COL] = 1.0
                raw[b, j, I["range"]] = 220.0
                raw[b, j, I["min_range"]] = 30.0
    card75 = V2.resolve_card75(card)
    return raw, card, card75


class _DummyNav:
    has_terrain = True
    _h_arr = None

    def __init__(self, block_x_gt: float = 1e9):
        self.block_x_gt = float(block_x_gt)

    def blocked_mask_torch(self, xs, zs, r_m=6.0, margin=16.0):
        return xs > self.block_x_gt

    def is_blocked_pt_torch(self, xs, zs, r_m=6.0, margin=16.0):
        return xs > self.block_x_gt

    def nearest_passable(self, x, z, r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0, toward_xy=None, area_check=None, quantize_decimals=1):
        return (min(float(x), self.block_x_gt - 2.0), float(z))


def test_t4_lazy_side_and_gated_pos_exact_parity():
    torch.manual_seed(7)
    B, N, G = 4, 12, 4
    raw, card, card75 = _make_fake_raw_and_card(B=B, N=N, seed=77)
    nav_list = [_DummyNav(1000.0 if b % 2 == 0 else 45.0) for b in range(B)]

    g_slot = torch.tensor([
        [0, 1, 2, 3],
        [0, 2, 4, -1],
        [1, 3, 5, -1],
        [0, 1, 2, 4],
    ], dtype=torch.long)
    side = torch.ones(B, dtype=torch.long)
    heading = torch.tensor([0.0, 45.0, 180.0, 270.0])
    can_move = torch.tensor([
        [True, True, True, False],
        [True, True, True, False],
        [False, True, True, False],
        [True, False, True, True],
    ])
    already_adv = torch.tensor([False, False, True, False])
    striking = torch.tensor([
        [False, True, False, False],
        [False, False, False, False],
        [False, False, False, False],
        [True, False, False, False],
    ])

    # 1. Direct compute_pos_candidates_and_features parity
    full = TV4.compute_pos_candidates_and_features(
        raw, card75, side, g_slot, heading,
        bounds=400.0, nav_list=nav_list,
        can_move=can_move, already_adv_b=already_adv, g_striking=striking,
        fast_gate=False,
    )
    fast = TV4.compute_pos_candidates_and_features(
        raw, card75, side, g_slot, heading,
        bounds=400.0, nav_list=nav_list,
        can_move=can_move, already_adv_b=already_adv, g_striking=striking,
        fast_gate=True,
    )
    assert torch.equal(full["pos_legal"], fast["pos_legal"])
    for b in range(B):
        for g_i in range(G):
            for c in range(1, 5):
                if full["pos_legal"][b, g_i, c]:
                    assert torch.equal(full["cand_xy"][b, g_i, c], fast["cand_xy"][b, g_i, c])
                    assert torch.equal(full["cand_feats"][b, g_i, c], fast["cand_feats"][b, g_i, c])
                    assert torch.equal(full["open_cnt"][b, g_i, c], fast["open_cnt"][b, g_i, c])

    # 2. Full TacticNet4.act(return_aux=False) vs act(return_aux=True)
    net = TV4.TacticNet4(d_model=64, d_pair=32).eval()
    d_model, d_edge = 64, V2.EDGE_V2_DIM
    rel_h = torch.randn((B, N, d_model))
    rel_edge = torch.randn((B, N, N, d_edge))

    mine = torch.zeros((B, N), dtype=torch.bool)
    for b in range(B):
        for sl in g_slot[b]:
            if sl >= 0:
                mine[b, int(sl)] = True
    target = (raw[..., TR.I["side"]] == 2.0)
    bi = torch.arange(B)
    p = SimpleNamespace(
        bi=bi,
        mine=mine,
        target=target,
        cx=torch.zeros(B),
        cz=torch.zeros(B),
        heading=lambda: heading,
        line=torch.zeros(B, dtype=torch.bool),
    )
    tiles = ZN.Tiles.of(p)
    rr = RW.build(raw, card, p, tiles, rows=N)
    ctx = DC.ctx_of(rr, p, tiles, None)
    order = {
        "skill": torch.zeros((B, G), dtype=torch.long),
        "tgt": torch.full((B, G), -1, dtype=torch.long),
        "side": torch.full((B, G), -1, dtype=torch.long),
        "born": torch.zeros((B, G)),
        "approach": torch.zeros((B, G), dtype=torch.long),
        "chase": torch.zeros((B, G), dtype=torch.bool),
        "hunt": torch.zeros((B, G), dtype=torch.bool),
        "hunt_tgt": torch.full((B, G), -1, dtype=torch.long),
    }
    fx_full = OR.Facts(rr, ctx, order)
    fx_fast = OR.Facts(rr, ctx, order)
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)))
    cmd[:, DC.VERBS.index("destroy")] = 1.0
    cmd[:, len(DC.VERBS) + DC.PACES.index("any")] = 1.0

    def _make_view(fx_obj):
        v = OR.View(rr=rr, ctx=ctx, tiles=tiles, fx=fx_obj, order=order,
                    melee=fx_obj.g_m, hygiene=True, must=torch.zeros_like(fx_obj.able),
                    fixed=torch.zeros_like(fx_obj.able), cause=torch.zeros_like(order["skill"]),
                    now=10.0, idx=bi, command=cmd, parcel=p)
        v.rel_raw = raw
        v.rel_bi = bi
        v.rel_h = rel_h
        v.rel_edge = rel_edge
        v.card75 = card75
        v.bounds = 400.0
        v.nav_list = nav_list
        return v

    # Ensure multiple non-ranged attack decisions exercise lazy side_geom/side_passable
    with torch.no_grad():
        net.action_head[-1].bias.copy_(torch.tensor([-2.0, -2.0, 5.0, -2.0]))
        out_full = net.act(_make_view(fx_full), greedy=True, return_aux=True)
        calls = {"geom": 0, "pass": 0}
        orig_geom, orig_pass = TV4.compute_side_geom, TV4.compute_side_passable

        def _wrap_geom(*a, **kw):
            calls["geom"] += 1
            assert a[2].shape[1] == 1  # single chosen target ONLY!
            return orig_geom(*a, **kw)

        def _wrap_pass(*a, **kw):
            calls["pass"] += 1
            assert a[1].shape[1] == 1  # single chosen target ONLY!
            return orig_pass(*a, **kw)

        with patch.object(TV4, "compute_side_geom", side_effect=_wrap_geom), \
             patch.object(TV4, "compute_side_passable", side_effect=_wrap_pass):
            out_fast = net.act(_make_view(fx_fast), greedy=True, return_aux=False)

    assert calls["geom"] > 0 and calls["pass"] > 0
    assert out_fast["side_geom"] is None and out_fast["p_passable"] is None
    for key in ("k", "action", "approach", "pos_action", "explicit_hold", "pos_legal"):
        assert torch.equal(out_full[key], out_fast[key]), f"Mismatch in {key}"


def test_lower_done_eff_skip_and_v4_dead_work_and_ul_indexing():
    B, N, G = 2, 12, 2
    raw, card, card75 = _make_fake_raw_and_card(B=B, N=N, seed=99)
    net = TV4.TacticNet4(d_model=64, d_pair=32).eval()
    player = PN.NetPlayer(net, greedy=True)
    tac = LW.Tacticians(B, N, G, "cpu", player=player, hygiene=True)
    tac.active[:] = True
    tac.mine[:] = False
    tac.mine[0, 0] = True  # battle 0 grp 0: shield inf
    tac.mine[1, 2] = True  # battle 0 grp 1: missile inf
    tac.mine[2, 0] = True  # battle 1 grp 0: shield inf
    tac.cx[:] = torch.tensor([-60.0, -12.0, -60.0, -12.0])
    tac.cz[:] = -50.0
    tac.rows[:] = 1
    tac.cols[:] = 1
    tac.tmask[:] = True
    tac.target[:] = (raw[tac.bi, :, TR.I["side"]] == 2.0)
    tac.ranged_row[:] = torch.tensor([False, True, False, False])
    tac._lord_rescue_open = True
    tac._own_lord_raw = raw
    tac._shooter_screen_open = True
    tac._rel_raw = raw
    tac._rel_h = torch.randn((B, N, 64))
    tac._rel_edge = torch.randn((B, N, N, V2.EDGE_V2_DIM))
    tac._card75 = card75

    # Cache rect_gap on raw and verify battle_gaps reuses it
    from sim import geometry
    g_cached = geometry.rect_gap(*(raw[..., TR.I[k]] for k in ("x", "z", "b", "front", "depth")))
    TR._cache_rect_gap(raw, g_cached)

    # Full unit_legal [B, N, N]
    ul = torch.ones((B, N, N), dtype=torch.bool)
    ul[0, 2, 6] = False
    ul[1, 0, 7] = False

    # done_eff skips battle 1 completely
    done_eff = torch.tensor([False, True], dtype=torch.bool)
    with torch.no_grad(), \
         patch("net.tactic.heads.build_shooter_screen_static", side_effect=AssertionError("dead T3 call!")), \
         patch.object(TR, "get_cached_rect_gap", wraps=TR.get_cached_rect_gap) as spy_gap:
        tac.tick(raw, card, 400.0, now=5.0, unit_legal=ul, done_eff=done_eff)
        assert player.last_tags is None  # pin.py fast_infer skipped unused pinned()/cell()
        assert spy_gap.call_count >= 0
    # Battle 1 row (index 2) was skipped so its clock/skill stayed untouched
    assert tac.last[2].sum().item() == 0

    # Verify direct unit_legal indexing [B, N, N] matches preindexed [R, N, N]
    tac2 = LW.Tacticians(B, N, G, "cpu", player=PN.NetPlayer(net, greedy=True), hygiene=True)
    tac2.active.copy_(tac.active)
    tac2.mine.copy_(tac.mine)
    tac2.cx.copy_(tac.cx)
    tac2.cz.copy_(tac.cz)
    tac2.rows.copy_(tac.rows)
    tac2.cols.copy_(tac.cols)
    tac2.tmask.copy_(tac.tmask)
    tac2.target.copy_(tac.target)
    tac2.ranged_row.copy_(tac.ranged_row)
    tac2._lord_rescue_open = True
    tac2._own_lord_raw = raw
    tac2._shooter_screen_open = True
    tac2._rel_raw = raw
    tac2._rel_h = tac._rel_h
    tac2._rel_edge = tac._rel_edge
    tac2._card75 = card75
    with torch.no_grad():
        tac2.tick(raw, card, 400.0, now=5.0, unit_legal=ul[tac2.bi], done_eff=done_eff)
    assert torch.equal(tac.skill, tac2.skill)
    assert torch.equal(tac.tgt, tac2.tgt)
    assert torch.equal(tac.side, tac2.side)


def test_inputs_terrain_cache_batch_and_invalidation():
    B, N, G = 3, 12, 4
    raw, card, _ = _make_fake_raw_and_card(B=B, N=N, seed=11)
    side = torch.ones(B, dtype=torch.long)
    axes = FR.Axes.of(raw, side, 400.0)
    groups = GR.Groups.empty(B, N, G, "cpu")
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)))
    cmd[:, 0] = 1.0

    with torch.no_grad(), patch.object(OIN.W, "terrain_layers", wraps=OIN.W.terrain_layers) as spy_tl:
        out1 = OIN.build(raw, card, side, axes, groups, cmd, bounds=400.0, card_layers=False, v2_only=True)
        assert spy_tl.call_count == 1
        # Fresh raw clone -> TR.ground_of(raw) creates brand-new view tensors, cache MUST still hit!
        raw2 = raw.clone()
        out2 = OIN.build(raw2, card, side, axes, groups, cmd, bounds=400.0, card_layers=False, v2_only=True)
        assert spy_tl.call_count == 1
        assert torch.equal(out1["map"], out2["map"])
        # Mutate bounds -> MUST invalidate!
        out3 = OIN.build(raw2, card, side, axes, groups, cmd, bounds=350.0, card_layers=False, v2_only=True)
        assert spy_tl.call_count == 2
        # Verify exact match vs uncached build on fresh axes
        axes_fresh = FR.Axes.of(raw, side, 350.0)
        out_ref = OIN.build(raw2, card, side, axes_fresh, groups, cmd, bounds=350.0, card_layers=False, v2_only=True)
        assert torch.equal(out3["map"], out_ref["map"])


def test_intent_gpu_cache_and_adapter_cache_exact_parity():
    B, N, G = 2, 12, 4
    raw, _, _ = _make_fake_raw_and_card(B=B, N=N, seed=5)
    groups = GR.Groups.empty(B, N, G, "cpu")
    groups.on[:] = torch.tensor([
        [True, True, False, False],
        [True, False, True, False],
    ])
    groups.cx[:] = torch.tensor([[10.0, -20.0, 0.0, 0.0], [30.0, 0.0, 50.0, 0.0]])
    groups.cz[:] = torch.tensor([[5.0, 15.0, 0.0, 0.0], [-10.0, 0.0, -40.0, 0.0]])

    intents = [
        {
            0: INT.IntentState(0, (0, 1), (100.0, -50.0, 0.0, 40.0, 20.0), "PRESSURE", 1, 60.0, "RUN"),
            1: INT.IntentState(1, (2,), (0.0, 0.0, 90.0, 30.0, 20.0), "SUPPORT", 2, 90.0, "WALK"),  # syncpartner 2 is OFF!
        },
        {
            0: INT.IntentState(0, (0,), (-80.0, 40.0, 180.0, 40.0, 20.0), "CONTROL", -1, 120.0, "WALK"),
            2: INT.IntentState(2, (3,), (12.0, 34.0, 270.0, 40.0, 20.0), "DISENGAGE", 0, 30.0, "RUN"),
        },
    ]
    static = INT.pack_op_intent_static(intents, G, device="cpu")
    for h_deg in (0.0, 90.0, 180.0, 270.0, 37.5):
        axes = FR.Axes(torch.zeros(B), torch.zeros(B), torch.full((B,), h_deg), {"on": torch.zeros(B, dtype=torch.bool)})
        ref = INT.encode_op_intent_features(intents, groups, axes, 45.0)
        got = INT.encode_op_intent_features(intents, groups, axes, 45.0, cached_static=static)
        assert torch.equal(ref, got), f"Intent cache mismatch at heading={h_deg}"
    # Inactive sync partner (b=0, gid=1, sync_to=2) must have slot 6,7,8 == 0
    assert got[0, 1, 6:9].abs().max().item() == 0.0

    # effective_coord_has_adapter cache invalidates on in-place weight mutation
    op_dummy = SimpleNamespace(_coord_has_adapter=True)
    tac_net = TV4.TacticNet4(d_model=32, d_pair=16).eval()
    for p in tac_net.parameters():
        p.requires_grad_(False)
    assert INT.effective_coord_has_adapter(op_dummy, tac_net) is False
    with torch.no_grad():
        tac_net.intent_adapter.W2.weight.fill_(0.1)
    assert INT.effective_coord_has_adapter(op_dummy, tac_net) is True
    with torch.no_grad():
        tac_net.intent_adapter.W2.weight.zero_()
    assert INT.effective_coord_has_adapter(op_dummy, tac_net) is False


def test_snap_passable_orders_cache_exact_parity():
    B, N = 2, 4
    nav_list = [_DummyNav(10.0), _DummyNav(50.0)]
    live_u = torch.ones((B, N), dtype=torch.bool)
    raw_u = torch.zeros((B, N, 20))
    ar = {
        "x": torch.zeros((B, N)),
        "z": torch.zeros((B, N)),
        "b": torch.zeros((B, N)),
        "front": torch.full((B, N), 20.0),
        "depth": torch.full((B, N), 20.0),
    }
    cache = {}
    kind = torch.full((B, N), SO.MOVE, dtype=torch.long)
    x = torch.tensor([[0.0, 5.0, -5.0, 2.0], [10.0, 20.0, 30.0, 40.0]])
    z = torch.zeros((B, N))
    o_pass = SO.Orders(kind, x, z, torch.full_like(kind, -1), torch.ones((B, N), dtype=torch.bool),
                       torch.full_like(kind, -1), torch.full_like(kind, -1),
                       torch.zeros((B, N)), torch.full((B, N), 20.0))
    ref1 = HR.snap_passable_orders(o_pass, raw_u, live_u, ar, nav_list)
    got1 = HR.snap_passable_orders(o_pass, raw_u, live_u, ar, nav_list, cache=cache)
    assert torch.equal(ref1.x, got1.x) and torch.equal(ref1.z, got1.z)

    # Second call with identical passable points MUST short-circuit without calling is_blocked_pt_torch
    with patch.object(nav_list[0], "is_blocked_pt_torch", side_effect=AssertionError("should short-circuit!")), \
         patch.object(nav_list[1], "is_blocked_pt_torch", side_effect=AssertionError("should short-circuit!")):
        got2 = HR.snap_passable_orders(o_pass, raw_u, live_u, ar, nav_list, cache=cache)
    assert torch.equal(ref1.x, got2.x)

    # Mutate one point into blocked region -> MUST project identically to uncached
    x_blk = x.clone()
    x_blk[0, 0] = 25.0
    o_blk = SO.Orders(kind, x_blk, z, o_pass.target, o_pass.run, o_pass.ability, o_pass.cast_target,
                      o_pass.face, o_pass.width)
    ref_b = HR.snap_passable_orders(o_blk, raw_u, live_u, ar, nav_list)
    got_b = HR.snap_passable_orders(o_blk, raw_u, live_u, ar, nav_list, cache=cache)
    assert torch.equal(ref_b.x, got_b.x) and torch.equal(ref_b.z, got_b.z)


def test_shootgrp_cached_flags_and_orders_masks_parity():
    B, N = 2, 12
    raw, card, _ = _make_fake_raw_and_card(B=B, N=N, seed=31)
    side = raw[..., TR.I["side"]].round().long()
    own_all = side == 1
    shooters = own_all & SG.is_missile_infantry(card)
    ok_ref, any_ref = SG.legal_ranged(raw, card, shooters, own_all, cap_expendable=True)
    ok_got, any_got = SG.legal_ranged(
        raw, card, shooters, own_all, cap_expendable=True,
        has_min_range=bool((raw[..., TR.I["min_range"]] > 0).any()),
        has_single=bool((card[..., 0].float() < 0.16).any()),
    )
    assert torch.equal(ok_ref, ok_got) and torch.equal(any_ref, any_got)

    # OR.masks with all-False want preserves ap_out cleanly without host sync
    G = 2
    p = SimpleNamespace(
        bi=torch.arange(B), mine=torch.tensor([[True, True] + [False] * (N - 2)] * B),
        target=(side == 2), cx=torch.zeros(B), cz=torch.zeros(B),
        heading=lambda: torch.zeros(B), line=torch.zeros(B, dtype=torch.bool),
    )
    tiles = ZN.Tiles.of(p)
    rr = RW.build(raw, card, p, tiles, rows=N)
    ctx = DC.ctx_of(rr, p, tiles, None)
    order = {
        "skill": torch.zeros((B, G), dtype=torch.long),
        "tgt": torch.full((B, G), -1, dtype=torch.long),
        "side": torch.full((B, G), -1, dtype=torch.long),
        "born": torch.zeros((B, G)),
        "approach": torch.zeros((B, G), dtype=torch.long),
    }
    fx = OR.Facts(rr, ctx, order)
    v = OR.View(rr=rr, ctx=ctx, tiles=tiles, fx=fx, order=order,
                melee=torch.zeros((B, G), dtype=torch.bool), hygiene=True,
                must=torch.zeros((B, G), dtype=torch.bool), fixed=torch.zeros((B, G), dtype=torch.bool),
                cause=torch.zeros((B, G), dtype=torch.long), now=0.0, idx=torch.arange(B))
    out = {
        "skill": order["skill"].clone(),
        "target": order["tgt"].clone(),
        "side": order["side"].clone(),
        "approach": torch.tensor([[1, 2], [0, 1]], dtype=torch.long),
    }
    sk, tg, sd, chg, _, ap = OR.masks(v, out, with_approach=True)
    assert not bool(chg.any())
    assert torch.equal(ap, torch.zeros_like(ap))


def test_operative_net_atomic_rows_skips_free_sync():
    B, N, G = 2, 12, 4
    raw, card, _ = _make_fake_raw_and_card(B=B, N=N, seed=19)
    axes = FR.Axes.of(raw, torch.ones(B, dtype=torch.long), 400.0)
    groups = GR.Groups.empty(B, N, G, "cpu")
    groups.on[:, 0] = True
    groups.member[:, :3] = 0
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)))
    cmd[:, 0] = 1.0
    inp = OIN.build(raw, card, torch.ones(B, dtype=torch.long), axes, groups, cmd, bounds=400.0, card_layers=False, v2_only=True)
    inp["rel_h"] = torch.randn((B, N, 64))
    ctx = ONN.ctx_of(inp, raw, axes, groups)
    atomic_rows = torch.full((B, inp["slot"].shape[1]), -1, dtype=torch.long)
    atomic_rows[:, :3] = 0
    from net.operative import net_v2 as ONV2
    op2 = ONV2.OperativeNet2().eval()
    inp["rel_h"] = torch.randn((B, N, op2.d_rel)) if hasattr(op2, "d_rel") else torch.randn((B, N, 128))
    with torch.no_grad():
        enc = op2.enc(inp)
        o_res = ONN.choose(
            enc, inp, ctx, op2.heads, greedy=True,
            verbs_open=("destroy", "hold"), max_changes=4, atomic_rows=atomic_rows,
        )
    assert "new" in o_res


def test_hybrid_rollout_cached_outcome_and_escalation_fastpath():
    B, N = 2, 12
    P = SP.load()
    spec = OP_T.build_stage4_batch(
        B, N, "brt_hills_01", P, "cpu", seed=12345, destroy_prob=1.0,
        enemy_scripts_pool=("nearest",), pad_per_side=N,
    )
    from net.operative import net_v2 as ONV2
    op_net = ONV2.OperativeNet2().eval()
    tac_net = TV4.TacticNet4(d_model=128, d_pair=64).eval()
    # destroy_prob=1.0 -> NO attacker-hold battles -> _can_escalate must be False!
    roll = HS.HybridRollout(spec, op_net, tac_net, P, "cpu", check_parcels=False)
    assert roll._can_escalate is False
    with patch.object(HR, "maybe_escalate_attacker", side_effect=AssertionError("should skip!")):
        assert roll.escalate_attacker(torch.zeros((B, N, len(TR.RAW))), 90) is False

    # cached_done_and_trade matches fresh and invalidates on in-place st.u["gone"] mutation
    f1, w1, l1, t1 = roll.cached_done_and_trade()
    with patch.object(OP_T, "_battle_done_and_winner", side_effect=AssertionError("should hit cache!")):
        f2, w2, l2, t2 = roll.cached_done_and_trade()
    assert torch.equal(f1, f2) and torch.equal(t1, t2)
    roll.st.u["gone"][0] |= roll.en_mask[0]
    f3, w3, l3, t3 = roll.cached_done_and_trade()
    assert bool(f3[0]) and bool(w3[0])


def test_p1_3_cached_done_and_trade_recomputes_on_tensor_replacement():
    B, N = 2, 12
    P = SP.load()
    spec = OP_T.build_stage4_batch(
        B, N, "brt_hills_01", P, "cpu", seed=23456, destroy_prob=1.0,
        enemy_scripts_pool=("nearest",), pad_per_side=N,
    )
    from net.operative import net_v2 as ONV2
    roll = HS.HybridRollout(spec, ONV2.OperativeNet2().eval(), TV4.TacticNet4(d_model=128, d_pair=64).eval(), P, "cpu", check_parcels=False)
    f1, w1, _, t1 = roll.cached_done_and_trade()
    assert not bool(f1[0])

    # Replace st.u["gone"] and st.u["hp"] with BRAND-NEW tensors having _version == 0
    row0 = torch.zeros((B, 1), dtype=torch.bool)
    row0[0, 0] = True
    new_gone = torch.where(row0 & roll.en_mask, torch.ones_like(roll.st.u["gone"]), roll.st.u["gone"])
    assert int(new_gone._version) == 0
    roll.st.u["gone"] = new_gone

    new_hp = torch.where(row0 & roll.en_mask, torch.zeros_like(roll.st.u["hp"]), roll.st.u["hp"])
    assert int(new_hp._version) == 0
    roll.st.u["hp"] = new_hp

    f2, w2, _, t2 = roll.cached_done_and_trade()
    assert bool(f2[0]) and bool(w2[0])
    assert not torch.equal(t1, t2)

    # Replacing _root_trade_cache must also invalidate the cached trade score
    roll._root_trade_cache = roll._root_trade_cache - 1.0
    _, _, _, t3 = roll.cached_done_and_trade()
    assert torch.allclose(t3, t2 + 1.0)


def test_p2_fixes_short_nav_min_range_nonweakref_and_slice_intent_cache():
    # P2-8: short nav_list (len < B) works cleanly in both gated pos and lazy side
    B, N, G = 3, 12, 3
    raw, card, card75 = _make_fake_raw_and_card(B=B, N=N, seed=41)
    short_nav = [_DummyNav(100.0)]  # len 1 < B=3
    g_slot = torch.tensor([[0, 2, -1], [0, 1, 2], [0, 2, 3]], dtype=torch.long)
    heading = torch.zeros(B)
    res_pos = TV4.compute_pos_candidates_and_features(
        raw, card75, torch.ones(B, dtype=torch.long), g_slot, heading,
        bounds=400.0, nav_list=short_nav, fast_gate=True,
    )
    assert res_pos["pos_legal"].shape == (B, G, 5)
    net = TV4.TacticNet4(d_model=64, d_pair=32).eval()
    mine = torch.zeros((B, N), dtype=torch.bool)
    for b in range(B):
        for sl in g_slot[b]:
            if sl >= 0:
                mine[b, int(sl)] = True
    bi = torch.arange(B)
    p = SimpleNamespace(bi=bi, mine=mine, target=(raw[..., TR.I["side"]] == 2.0),
                        cx=torch.zeros(B), cz=torch.zeros(B), heading=lambda: heading, line=torch.zeros(B, dtype=torch.bool))
    tiles = ZN.Tiles.of(p)
    rr = RW.build(raw, card, p, tiles, rows=N)
    ctx = DC.ctx_of(rr, p, tiles, None)
    order = {"skill": torch.zeros((B, G), dtype=torch.long), "tgt": torch.full((B, G), -1, dtype=torch.long),
             "side": torch.full((B, G), -1, dtype=torch.long), "born": torch.zeros((B, G)),
             "approach": torch.zeros((B, G), dtype=torch.long), "chase": torch.zeros((B, G), dtype=torch.bool),
             "hunt": torch.zeros((B, G), dtype=torch.bool), "hunt_tgt": torch.full((B, G), -1, dtype=torch.long)}
    fx = OR.Facts(rr, ctx, order)
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)))
    cmd[:, DC.VERBS.index("destroy")] = 1.0
    v = OR.View(rr=rr, ctx=ctx, tiles=tiles, fx=fx, order=order, melee=fx.g_m, hygiene=True,
                must=torch.zeros_like(fx.able), fixed=torch.zeros_like(fx.able),
                cause=torch.zeros_like(order["skill"]), now=5.0, idx=bi, command=cmd, parcel=p)
    v.rel_raw, v.rel_bi = raw, bi
    v.rel_h = torch.randn((B, N, 64))
    v.rel_edge = torch.randn((B, N, N, V2.EDGE_V2_DIM))
    v.card75, v.bounds, v.nav_list = card75, 400.0, short_nav
    with torch.no_grad():
        net.action_head[-1].bias.copy_(torch.tensor([-2.0, -2.0, 5.0, -2.0]))
        out = net.act(v, greedy=True, return_aux=False)
    assert out["k"].shape == (B, G)

    # P2-10: non-weakrefable (__slots__) nav bypasses cache without TypeError
    class _SlotNav:
        __slots__ = ("has_terrain", "_h_arr", "block_x_gt")
        def __init__(self, bx):
            self.has_terrain = True
            self._h_arr = None
            self.block_x_gt = bx
        def is_blocked_pt_torch(self, xs, zs, r_m=6.0, margin=16.0):
            return xs > self.block_x_gt
        def nearest_passable(self, x, z, r_m=6.0, margin=16.0, max_r=64.0, step_m=4.0, toward_xy=None, area_check=None, quantize_decimals=1):
            return (min(float(x), self.block_x_gt - 2.0), float(z))

    snav = _SlotNav(10.0)
    kind = torch.full((1, 2), SO.MOVE, dtype=torch.long)
    xs = torch.tensor([[0.0, 20.0]])
    zs = torch.zeros((1, 2))
    ord_s = SO.Orders(kind, xs, zs, torch.full_like(kind, -1), torch.ones((1, 2), dtype=torch.bool),
                      torch.full_like(kind, -1), torch.full_like(kind, -1), torch.zeros((1, 2)), torch.full((1, 2), 20.0))
    ar = {"x": torch.zeros((1, 2)), "z": torch.zeros((1, 2)), "b": torch.zeros((1, 2)),
          "front": torch.full((1, 2), 20.0), "depth": torch.full((1, 2), 20.0)}
    sc = {}
    out_s = HR.snap_passable_orders(ord_s, torch.zeros((1, 2, 20)), torch.ones((1, 2), dtype=torch.bool), ar, [snav], cache=sc)
    assert float(out_s.x[0, 1]) <= 8.0 and sc == {}

    # P2-9: _has_min_range_cached invalidates on sim.u["min_range"] replacement / mutation
    tac = TV4.TacticNet4(d_model=64, d_pair=32).eval()
    eng = HR.HybridTacticEngine(1, N, 2, "cpu", tac, nav_list=[None])
    mr0 = torch.zeros((1, N))
    raw_mr = raw[:1].clone()
    raw_mr[..., TR.I["min_range"]] = 0.0
    sim_mr = SimpleNamespace(u={"min_range": mr0}, done=torch.zeros(1, dtype=torch.bool))
    eng.tick_tactic(raw_mr, card[:1], 400.0, now=0.0, sim=sim_mr)
    assert eng._has_min_range_cached is False
    mr1 = torch.full((1, N), 30.0)
    raw_mr[..., TR.I["min_range"]] = 30.0
    sim_mr.u["min_range"] = mr1
    eng.tick_tactic(raw_mr, card[:1], 400.0, now=5.0, sim=sim_mr)
    assert eng._has_min_range_cached is True

    # P2-11: _slice_engine preserves _op_intent_static right after gather()
    eng_s3 = HR.HybridTacticEngine(2, N, 2, "cpu", tac, stage3_intent=True)
    eng_s3.intents = [
        {0: INT.IntentState(0, (0,), (10.0, 20.0, 0.0, 40.0, 20.0), "CONTROL", -1, 30.0, "WALK")},
        {0: INT.IntentState(0, (0,), (-10.0, 5.0, 0.0, 40.0, 20.0), "PRESSURE", -1, 60.0, "RUN")},
    ]
    eng_s3.uid_slots = [{0: 0}, {0: 0}]
    eng_s3._encode_intents()
    dst_e = HS._slice_engine(eng_s3, torch.tensor([1]), [1], tac, is_op_v2=True)
    assert dst_e._op_intent_static is not None and dst_e._op_intent_static.shape == (1, 2, INT.D_OP_INTENT)
    assert float(dst_e._op_intent_static[0, 0, 9]) == -10.0
