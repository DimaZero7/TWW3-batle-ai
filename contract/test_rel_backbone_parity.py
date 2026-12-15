"""Bit-exact parity (`sim == bridge`), hidden-enemy zero-leak, and 0-init migration tests for RelEntityBackbone."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from bridge.companion import operative_input as OPI  # noqa: E402
from contract import test_tactic_bridge_parity_torch as TP  # noqa: E402
from net.common import rel_backbone as RB  # noqa: E402
from net.operative import ckpt as OC  # noqa: E402
from net.operative import env as OEN  # noqa: E402
from net.operative import frame as FR  # noqa: E402
from net.operative import groups as GR  # noqa: E402
from net.operative import hybrid_runner as HR  # noqa: E402
from net.operative import inputs as OIN  # noqa: E402
from net.operative import lower as LW  # noqa: E402
from net.operative import net as ONN  # noqa: E402
from net.tactic import ckpt as TK  # noqa: E402
from net.tactic import decide as DC  # noqa: E402
from net.tactic import inputs as TIN  # noqa: E402
from net.tactic import heads as TH  # noqa: E402
from net.tactic import raw as TR  # noqa: E402
from net.unit import ckpt as UT  # noqa: E402
from sim import scenario, terrain  # noqa: E402

P = TP.P
ROOT = Path(__file__).resolve().parents[1]


def test_rel_backbone_sim_bridge_parity_flat():
    """On a flat field, sim and bridge raw tensors produce bit-exact (`max_diff == 0.0`) node, E_ij, and backbone outputs."""
    torch.manual_seed(7)
    st = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    seers = {k: OPI.OperativeSeer(allow_flat=True, params=P, own=k) for k in (1, 2)}
    sim_raws, game_raws = TP.run_both(st, 25, seers)
    card = UT.cards(st, "cpu")[:1].float()

    bb = RB.RelEntityBackbone().eval()
    max_node_diff = 0.0
    max_edge_diff = 0.0
    max_h_diff = 0.0

    with torch.no_grad():
        for side in (1, 2):
            sd = torch.full((1,), side, dtype=torch.long)
            for d in (2, 12, 24):
                rs = sim_raws[d]
                rg = game_raws[side][d]
                ax_s = FR.Axes.of(rs, sd, st.bounds)
                ax_g = FR.Axes.of(rg, sd, st.bounds)
                out_s = bb(rs, card, sd, axes=ax_s, bounds=st.bounds)
                out_g = bb(rg, card, sd, axes=ax_g, bounds=st.bounds)
                assert torch.equal(out_s["mask"], out_g["mask"])
                max_node_diff = max(max_node_diff, float((out_s["node"] - out_g["node"]).abs().max()))
                max_edge_diff = max(max_edge_diff, float((out_s["edge"] - out_g["edge"]).abs().max()))
                max_h_diff = max(max_h_diff, float((out_s["h"] - out_g["h"]).abs().max()))

    assert max_node_diff == 0.0, f"flat sim==bridge node max_diff={max_node_diff}"
    assert max_edge_diff == 0.0, f"flat sim==bridge edge max_diff={max_edge_diff}"
    assert max_h_diff == 0.0, f"flat sim==bridge backbone h max_diff={max_h_diff}"


def test_rel_backbone_sim_bridge_parity_rotated_map(tmp_path):
    """On a rotated & translated terrain map with elevation, E_ij and RelEntityBackbone stay invariant sim == bridge."""
    folder = TP.write_map(tmp_path / "testmap")
    mid = terrain.load_npz(folder / "heights.npz")
    torch.manual_seed(11)
    st = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
    place = (150.0, 380.0, 35.0)
    terrain.set_map(st, mid, place=tuple(torch.tensor([v]) for v in place))
    seers = {k: OPI.OperativeSeer(map_root=tmp_path, params=P, own=k) for k in (1, 2)}
    sim_raws, game_raws = TP.run_both(st, 20, seers, place=place, terrain_path="testmap", by_side=True)
    card = UT.cards(st, "cpu")[:1].float()

    bb = RB.RelEntityBackbone().eval()
    with torch.no_grad():
        for side in (1, 2):
            sd = torch.full((1,), side, dtype=torch.long)
            for d in (2, 10, 19):
                rs = sim_raws[side][d]
                rg = game_raws[side][d]
                ax_s = FR.Axes.of(rs, sd)
                ax_g = FR.Axes.of(rg, sd)
                out_s = bb(rs, card, sd, axes=ax_s)
                out_g = bb(rg, card, sd, axes=ax_g)
                assert torch.equal(out_s["mask"], out_g["mask"])
                assert float((out_s["node"] - out_g["node"]).abs().max()) < 2e-3
                assert float((out_s["edge"] - out_g["edge"]).abs().max()) < 2e-3
                assert float((out_s["h"] - out_g["h"]).abs().max()) < 5e-3


def test_rel_backbone_hidden_enemy_zero_leak():
    """Moving or modifying a hidden enemy (`vis == 0`) BEFORE `seer.raw(st)` changes ZERO bits in node, E_ij, and backbone outputs."""
    torch.manual_seed(13)
    st_a = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    st_b = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    en_mask = (st_a.u["side"][0] == 2) & (st_a.u["men"][0] > 0) & ~st_a.u["lord"][0]
    en_idx = int(en_mask.nonzero()[0, 0])
    for st_i in (st_a, st_b):
        st_i.u["hid"][0, en_idx] = True
        st_i.u["vis"][0, en_idx] = False
    # Mutate hidden enemy state BEFORE seer.raw() so any Seer/raw leak is exposed too.
    # (Hidden enemy lord aura `lord_near` is tracked separately under A-risk Q11.1c_i.)
    st_b.u["x"][0, en_idx] += 450.0
    st_b.u["z"][0, en_idx] -= 300.0
    st_b.u["hp"][0, en_idx] = 0.1

    raw_a = TR.Seer(P).raw(st_a)[:1]
    raw_b = TR.Seer(P).raw(st_b)[:1]
    card = UT.cards(st_a, "cpu")[:1].float()
    sd = torch.ones(1, dtype=torch.long)

    bb = RB.RelEntityBackbone().eval()
    with torch.no_grad():
        oa = bb(raw_a, card, sd, bounds=st_a.bounds)
        ob = bb(raw_b, card, sd, bounds=st_b.bounds)
    assert torch.equal(oa["mask"], ob["mask"])
    assert not bool(oa["mask"][0, en_idx])
    assert float((oa["node"] - ob["node"]).abs().max()) == 0.0
    assert float((oa["edge"] - ob["edge"]).abs().max()) == 0.0
    assert float((oa["h"] - ob["h"]).abs().max()) == 0.0


def test_zero_init_migration_operative_and_tactic():
    """Attaching RelEntityBackbone via 0-init projection yields exact `max_diff == 0.0` vs v14_ppo & s4_rl_p13."""
    op_p = ROOT / "weights/operative/hybrid_v14_ppo/final.pt"
    tac_p = ROOT / "weights/tactic/s4_rl_p13/final.pt"
    if not (op_p.exists() and tac_p.exists()):
        pytest.skip("Pretrained weights not present")

    torch.manual_seed(19)
    st = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    seer = TR.Seer(P)
    raw = seer.raw(st)[:1]
    card = UT.cards(st, "cpu")[:1].float()
    sd = torch.ones(1, dtype=torch.long)
    axes = FR.Axes.of(raw, sd, st.bounds)
    cmd = HR.command_vec(torch.tensor([True]), "cpu")
    G = 40
    K = OEN.rows_of(raw.shape[1])

    op_net, _, _ = OC.restore(str(op_p), device="cpu")
    op_net.eval()
    tac_net, _, _ = TK.restore(str(tac_p), device="cpu")
    tac_net.eval()
    bb = RB.RelEntityBackbone().eval()

    with torch.no_grad():
        rel_out = bb(raw, card, sd, axes=axes, bounds=st.bounds)
        groups = HR.strategist_to_groups(raw, card, G, 1, torch.tensor([True]))

        # 1) OperativeNet zero-diff check
        inp_base = OIN.build(raw, card, sd, axes, groups, cmd, bounds=st.bounds, K=K)
        inp_rel = dict(inp_base, rel_h=rel_out["h"])
        ctx = ONN.ctx_of(inp_base, raw, axes, groups)
        g_ord = HR.cyclic_g_order(0, G)

        o_base, enc_base = op_net(inp_base, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord)
        o_rel, enc_rel = op_net(inp_rel, ctx, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord)

        assert float((enc_base["units"] - enc_rel["units"]).abs().max()) == 0.0
        assert float((enc_base["tokens"] - enc_rel["tokens"]).abs().max()) == 0.0
        assert float((o_base["lp"] - o_rel["lp"]).abs().max()) == 0.0
        for hk in o_base["act"]:
            assert torch.equal(o_base["act"][hk], o_rel["act"][hk]), f"Operative act mismatch on {hk}"

        # 2) TacticNet3 zero-diff check (reusing the SAME `rel_out["h"]` computed once on [B, N]!)
        tac = LW.Tacticians(1, raw.shape[1], G, "cpu", hygiene=True)
        parcels, idx = tac.apply(groups, groups.on.clone(), torch.zeros_like(groups.on), raw)
        tiles = tac.tiles(idx)
        inp_t_base = TIN.build(raw, card, parcels, tiles, bounds=st.bounds)
        inp_t_rel = dict(inp_t_base, rel_h=rel_out["h"], rel_bi=tac.bi[idx])
        order_t = tac.order[idx]
        ctx_t = DC.ctx_of(inp_t_base, parcels, tiles)
        my = ctx_t.my
        s0 = my.clamp(min=0)
        on_my = my >= 0
        k_ar = torch.arange(idx.numel())[:, None]
        ord_in = {
            "skill": tac.skill[idx][k_ar, s0],
            "tgt": torch.where(on_my, tac.tgt[idx][k_ar, s0], -1),
            "side": torch.where(on_my, tac.side[idx][k_ar, s0], -1),
            "born": tac.born[idx][k_ar, s0],
            "approach": torch.where(on_my, tac.approach[idx][k_ar, s0], 0),
        }
        fx_base = TH.OR.Facts(inp_t_base, ctx_t, ord_in)
        fx_rel = TH.OR.Facts(inp_t_rel, ctx_t, ord_in)
        v_base = type("V", (), {"inp": inp_t_base, "command": order_t, "fx": fx_base, "ctx": ctx_t, "order": ord_in, "now": 0.0})()
        v_rel = type("V", (), {"inp": inp_t_rel, "command": order_t, "fx": fx_rel, "ctx": ctx_t, "order": ord_in, "now": 0.0})()
        t_out_base = tac_net.act(v_base, greedy=True)
        t_out_rel = tac_net.act(v_rel, greedy=True)
        assert float((t_out_base["logits"] - t_out_rel["logits"]).abs().max()) == 0.0
        assert torch.equal(t_out_base["k"], t_out_rel["k"])


def test_rel_backbone_hidden_enemy_lord_zero_leak():
    """Q11.1c_i: hidden enemy lord (`vis == 0`) near visible enemy leaks ZERO into `e_lord_near` and `RelEntityBackbone`."""
    torch.manual_seed(23)
    st_far = scenario.build([TP.skirmish(gap=160.0, generals=True)], P)
    st_near = scenario.build([TP.skirmish(gap=160.0, generals=True)], P)
    en_lord = ((st_far.u["side"][0] == 2) & (st_far.u["men"][0] > 0) & st_far.u["lord"][0]).nonzero()[0, 0].item()
    en_vis = ((st_far.u["side"][0] == 2) & (st_far.u["men"][0] > 0) & ~st_far.u["lord"][0]).nonzero()[0, 0].item()
    for st_i, dist in ((st_far, 350.0), (st_near, 15.0)):
        st_i.u["x"][0, en_lord] = st_i.u["x"][0, en_vis] + dist
        st_i.u["z"][0, en_lord] = st_i.u["z"][0, en_vis]
        st_i.u["hid"][0, en_lord] = True
        st_i.u["vis"][0, en_lord] = False

    raw_far = TR.Seer(P).raw(st_far)[:1]
    raw_near = TR.Seer(P).raw(st_near)[:1]
    assert float(raw_far[0, en_vis, TR.I["e_lord_near"]].item()) == 0.0
    assert float(raw_near[0, en_vis, TR.I["e_lord_near"]].item()) == 0.0

    card = UT.cards(st_far, "cpu")[:1].float()
    sd = torch.ones(1, dtype=torch.long)
    bb = RB.RelEntityBackbone().eval()
    with torch.no_grad():
        ax_f = FR.Axes.of(raw_far, sd, st_far.bounds)
        ax_n = FR.Axes.of(raw_near, sd, st_near.bounds)
        of = bb(raw_far, card, sd, axes=ax_f, bounds=st_far.bounds)
        on = bb(raw_near, card, sd, axes=ax_n, bounds=st_near.bounds)
    assert float((of["node"] - on["node"]).abs().max()) == 0.0
    assert float((of["h"] - on["h"]).abs().max()) == 0.0

    # Positive controls (P1-1):
    # (a) Own hidden lord (`side == 1, vis == 0`) STILL provides `e_lord_near` to own units!
    own_lord = ((st_near.u["side"][0] == 1) & (st_near.u["men"][0] > 0) & st_near.u["lord"][0]).nonzero()[0, 0].item()
    own_inf = ((st_near.u["side"][0] == 1) & (st_near.u["men"][0] > 0) & ~st_near.u["lord"][0]).nonzero()[0, 0].item()
    st_own = scenario.build([TP.skirmish(gap=160.0, generals=True)], P)
    st_own.u["x"][0, own_lord] = st_own.u["x"][0, own_inf] + 15.0
    st_own.u["z"][0, own_lord] = st_own.u["z"][0, own_inf]
    st_own.u["hid"][0, own_lord] = True
    st_own.u["vis"][0, own_lord] = False
    raw_own = TR.Seer(P, own=1).raw(st_own)[:1]
    assert float(raw_own[0, own_inf, TR.I["e_lord_near"]].item()) > 0.0

    # (b) Own moving hidden unit (`side == 1, vis == 0, stalk`) preserves observable vx/vz/spd/f (`sim == bridge`)!
    st_st = scenario.build([TP.skirmish(gap=160.0, generals=False)], P)
    st_st.u["hid"][0, 0] = True
    st_st.u["vis"][0, 0] = False
    st_st.u["mv"][0, 0] = True
    sr_s1 = TR.Seer(P, own=1)
    ts_s1 = OPI.TI.TacticSeer(allow_flat=True, params=P, own=1)
    sr_s1.raw(st_st, dt=1.0)
    ts_s1.raw(TP.doc_of_sim(st_st, 0, 0, own=1))
    st_st.t.fill_(1.0)
    st_st.u["x"][0, 0] += 4.5
    rs1 = sr_s1.raw(st_st, dt=1.0)
    rg1 = ts_s1.raw(TP.doc_of_sim(st_st, 0, 1000, own=1))
    assert abs(float(rs1[0, 0, TR.I["vx"]].item()) - 4.5) < 1e-4
    assert abs(float(rs1[0, 0, TR.I["spd"]].item()) - 4.5) < 1e-4
    assert float(rs1[0, 0, TR.I["f"]].item()) > 0.5
    assert float((rs1[0, 0, TR.I["vx"]] - rg1[0, 0, TR.I["vx"]]).abs().item()) < 1e-4
    assert float((rs1[0, 0, TR.I["spd"]] - rg1[0, 0, TR.I["spd"]]).abs().item()) < 1e-4
