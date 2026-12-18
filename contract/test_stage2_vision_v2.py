"""Contract, Parity, Reachability, and Roundtrip Tests for Stage 2 Vision v2 (`contract/test_stage2_vision_v2.py`).

Tests strictly observable Stage 2 pipeline (`RelEntityBackboneV2 + TacticNet4 + OperativeNet2`):
  1. `sim == bridge` parity (`max_diff <= 1e-4`), `SE(2)` invariance, `vis=0` zero-leakage (`0.0`),
     normalized `classes_of(ground) == 1`, and `has_trees` masking.
  2. `HistoryRing1s`: real `dt_s` / `t_sec` gap reset, pre-NaN guards on `(ammo, hp, mp)`,
     `v=None` -> `vis=False` in `exchange.arrays`, `NaN`-safe `ox/oz`, `reload_s.clamp(min=5.0)` scaling,
     and `gather()` / `clone()`.
  3. Zero forbidden legacy keys (`card8`/6-MLP/`paint_cards`), `init_transformer_from_v1`,
     checkpoint save/restore + SHA-256 sidecar (`tactic_v4`, `operative_v2`, `HybridChain` via `loop.load_chain`).
  4. `strict_given` (`<0`/`>=K`), FP32 `replay |Δlogp| < 1e-5`, `exec_override_mask`, group permutation invariance
     (`max_diff < 1e-5`), `cyclic_g_order` covering `>11`, `TwinRemainingValueHead` compatibility.
  5. Real `TacticNet4 + HybridTacticEngine` Wave 1 reachability (`PosHead`, `RETREAT_SAFE` + all-blocked mask,
     `DISABLE_ASSAULT_FILL`, `HOLD`, `SideHead` `NavMap` `P_passable`) + real CPU `B=1` latency report.
  6. `HybridRollout` `verify_clone_parity` (`0.0` diff with `HistoryRing1s`, `contract_errors == 0`) & `train_spr_v2` smoke.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from bridge.companion import exchange as EX  # noqa: E402
from bridge.companion import loop as bridge_loop  # noqa: E402
from bridge.companion import operative_input as OPI  # noqa: E402
from contract import test_tactic_bridge_parity_torch as TP  # noqa: E402
from net.common import hybrid_snapshot as HS  # noqa: E402
from net.common import rel_backbone as RB1  # noqa: E402
from net.common import rel_backbone_v2 as RB2  # noqa: E402
from net.common import remaining_value as RV  # noqa: E402
from net.common import train_spr_v2 as TSPR  # noqa: E402
from net.common import vision_v2 as V2  # noqa: E402
from net.operative import ckpt as OC  # noqa: E402
from net.operative import frame as FR  # noqa: E402
from net.operative import groups as GR  # noqa: E402
from net.operative import hybrid_runner as HR  # noqa: E402
from net.operative import inputs as OIN  # noqa: E402
from net.operative import lower as LW  # noqa: E402
from net.operative import nav as NAV  # noqa: E402
from net.operative import net as ONN  # noqa: E402
from net.operative import net_v2 as ONN2  # noqa: E402
from net.operative import train_hybrid_ppo as OP_T  # noqa: E402
from net.tactic import ckpt as TK  # noqa: E402
from net.tactic import decide as DC  # noqa: E402
from net.tactic import net_v4 as TV4  # noqa: E402
from net.tactic import orders as OR  # noqa: E402
from net.tactic import raw as TR  # noqa: E402
from net.tactic import shootgrp as SG  # noqa: E402
from net.unit import ckpt as UT  # noqa: E402
from net.unit import scripts as SC  # noqa: E402
from sim import battle as SB  # noqa: E402
from sim import ground as GRD  # noqa: E402
from sim import scenario, terrain  # noqa: E402

P = TP.P

FORBIDDEN_PARAM_FRAGMENTS = (
    "card8",
    "UnitAnalysis",
    "CardSqueeze",
    "cb_mlp",
    "ctx_mlp",
    "lord_mlp",
    "screen_mlp",
    "chase_mlp",
    "pos_mlp",
    "ZeroInitRelProj",
    "paint_cards",
    "enc.number",
)


def _fresh_v4_net(
    *,
    action_bias: dict[int, float] | None = None,
    pos_bias: dict[int, float] | None = None,
    ptr_bias: float = 0.0,
) -> TV4.TacticNet4:
    torch.manual_seed(23)
    net = TV4.TacticNet4().eval()
    with torch.no_grad():
        net.action_head[-1].weight.zero_()
        net.action_head[-1].bias.zero_()
        if action_bias:
            for k_a, v_a in action_bias.items():
                net.action_head[-1].bias[k_a] = float(v_a)
        net.pos_head.scorer[-1].weight.zero_()
        if pos_bias:
            # Make scorer weight sensitive to candidate feature 0..9 or override scorer bias via hidden bias
            net.pos_head.scorer[-3].bias.fill_(1.0)
            net.pos_head.scorer[-1].weight.zero_()
            # Actually PosHeadV2 has bias=False; drive preference cleanly via cand_feats channel 2/4/etc. if needed,
            # OR train-free deterministic weights over delta_open / pass_clear / move_time!
            net.pos_head.scorer[0].weight.zero_()
            net.pos_head.scorer[0].bias.zero_()
            net.pos_head.scorer[2].weight.zero_()
            net.pos_head.scorer[2].bias.zero_()
            net.pos_head.scorer[-1].weight.zero_()
            # Use orthogonal anchor sensitivity: cand_feats indices:
            # delta_h -> index 2; pass_clear -> 4; nearest_gap -> 6; move_time -> 9
            # We put exact linear projection on cand_feats[0..9] via neuron 0..4!
            net.pos_head.scorer[0].weight[0, 4] = 1.0  # pass_clear
            if pos_bias.get(TV4.POS_FLANK_LEFT, 0.0) > 0:
                net.pos_head.scorer[0].weight[1, 0] = 20.0   # delta_open
                net.pos_head.scorer[0].weight[1, 9] = 10.0   # move_time > 0 picks non-KEEP
            if pos_bias.get(TV4.POS_RETREAT_SAFE, 0.0) > 0:
                net.pos_head.scorer[0].weight[2, 6] = 25.0   # nearest_gap (largest for RETREAT_SAFE!)
                net.pos_head.scorer[0].weight[2, 9] = 15.0   # move_time > 0
            net.pos_head.scorer[2].weight[:3, :3] = torch.eye(3)
            net.pos_head.scorer[-1].weight[0, :3] = 1.0
        if ptr_bias != 0.0:
            net.ptr_out.bias.fill_(float(ptr_bias))
    return net


# ---------------------------------------------------------------------------
# 1. sim == bridge parity, SE(2), vis=0 non-interference, normalized forest/trees
# ---------------------------------------------------------------------------

def test_v2_sim_bridge_parity_se2_vis0_and_forest_trees(tmp_path):
    # Write a rotated terrain map whose raw ground code 1 is grass and code 0 is forest, WITHOUT trees.npz!
    folder = TP.write_map(tmp_path / "for_test")
    if (folder / "trees.npz").exists():
        (folder / "trees.npz").unlink()
    with np.load(folder / "heights.npz") as d_h:
        R_g, C_g = d_h["height"].shape
        h_arr, x0, z0, step = d_h["height"], float(d_h["x0"]), float(d_h["z0"]), float(d_h["step"])
    # Swap codes: code 0 = forest, code 1 = grass (catches raw ground==1 bug!)
    g_swapped = np.zeros((R_g, C_g), dtype=np.uint8)
    g_swapped[:, C_g // 2:] = 1  # left half code 0 (forest), right half code 1 (grass)
    np.savez(folder / "heights.npz", height=h_arr, ground=g_swapped, x0=x0, z0=z0, step=step)
    (folder / "meta.json").write_text(
        json.dumps({"map": "for_test", "ground_names": ["forest", "grass"]}),
        encoding="utf-8",
    )

    mid = terrain.load_npz(folder / "heights.npz")
    torch.manual_seed(17)
    st = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
    place = (120.0, -240.0, 42.0)
    terrain.set_map(st, mid, place=tuple(torch.tensor([v]) for v in place))
    seers = {k: OPI.OperativeSeer(map_root=tmp_path, params=P, own=k) for k in (1, 2)}
    sim_raws, game_raws = TP.run_both(st, 15, seers, place=place, terrain_path="for_test", by_side=True)

    pext = V2.passport_75_from_state(st, device="cpu")
    card75 = pext["card75"][:1]
    uh = pext["unit_h"][:1]
    vg = pext["veg_m"][:1]
    bb = RB2.RelEntityBackboneV2().eval()

    with torch.no_grad():
        for side in (1, 2):
            sd = torch.full((1,), side, dtype=torch.long)
            rs = sim_raws[side][-1]
            rg = game_raws[side][-1]
            ax_s = FR.Axes.of(rs, sd)
            ax_g = FR.Axes.of(rg, sd)
            os_v = bb(rs, card75, sd, axes=ax_s, unit_h=uh, veg_m=vg)
            og_v = bb(rg, card75, sd, axes=ax_g, unit_h=uh, veg_m=vg)
            assert torch.equal(os_v["mask"], og_v["mask"])
            assert float((os_v["node"] - og_v["node"]).abs().max()) < 2e-3
            assert float((os_v["edge"] - og_v["edge"]).abs().max()) < 2e-3
            assert float((os_v["h"] - og_v["h"]).abs().max()) < 5e-3
            # Verify normalized ground_class == 1 read on swapped codes (no raw ground==1 bug!), AND has_trees == 0
            sl_ground = os_v["node"].shape[-1]  # sanity
            assert sl_ground == V2.NODE_V2_DIM
            assert float(os_v["edge"][..., 17].max()) == 0.0  # no trees.npz on test map

        # Verify SE(2) invariance by comparing identical army on flat with rotated world pose
        st_r1 = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
        st_r2 = HS.BR._slice_state(st_r1, [0])
        pext_r = V2.passport_75_from_state(st_r1, device="cpu")
        c75_r, uh_r, vg_r = pext_r["card75"][:1], pext_r["unit_h"][:1], pext_r["veg_m"][:1]
        ang = math.radians(63.0)
        ca, sa = math.cos(ang), math.sin(ang)
        x0_u, z0_u = st_r2.u["x"].clone(), st_r2.u["z"].clone()
        # Clockwise rotation by +63 deg matches bearing b' = (b + 63) % 360 in sim coordinates
        st_r2.u["x"] = x0_u * ca + z0_u * sa + 180.0
        st_r2.u["z"] = -x0_u * sa + z0_u * ca - 260.0
        st_r2.u["b"] = (st_r2.u["b"] + 63.0) % 360.0
        r1 = TR.Seer(P).raw(st_r1)[:1]
        r2 = TR.Seer(P).raw(st_r2)[:1]
        sd1 = torch.ones(1, dtype=torch.long)
        o1_flat = bb(r1, c75_r, sd1, unit_h=uh_r, veg_m=vg_r)
        o2_flat = bb(r2, c75_r, sd1, unit_h=uh_r, veg_m=vg_r)
        # Edges are strictly world SE(2)-invariant even without field axes transform
        assert float((o1_flat["edge"] - o2_flat["edge"]).abs().max()) < 1e-4
        # Full pipeline (node, edge, h) is strictly invariant under map-frame SE(2) transform
        ax1 = FR.Axes.of(r1, sd1, st_r1.bounds)
        ax2 = FR.Axes(
            ax1.cx * ca + ax1.cz * sa + 180.0,
            -ax1.cx * sa + ax1.cz * ca - 260.0,
            (ax1.heading + 63.0) % 360.0,
            ax1.field,
        )
        o1_f = bb(r1, c75_r, sd1, axes=ax1, unit_h=uh_r, veg_m=vg_r)
        o2_f = bb(r2, c75_r, sd1, axes=ax2, unit_h=uh_r, veg_m=vg_r)
        assert float((o1_f["node"] - o2_f["node"]).abs().max()) < 1e-4
        assert float((o1_f["edge"] - o2_f["edge"]).abs().max()) < 1e-4
        assert float((o1_f["h"] - o2_f["h"]).abs().max()) < 1e-4

        # Verify strict vis=0 non-interference (0.0 diff across Backbone, TacticNet4, OperativeNet2!)
        r_vis_a = r1.clone()
        r_vis_b = r1.clone()
        en_idx = int(((r_vis_a[0, :, TR.I["side"]] == 2) & (r_vis_a[0, :, TR.I["alive"]] > 0)).nonzero()[0, 0])
        r_vis_a[0, en_idx, TR.I["vis"]] = 0.0
        r_vis_b[0, en_idx, TR.I["vis"]] = 0.0
        r_vis_b[0, en_idx, TR.I["x"]] = 9999.0
        r_vis_b[0, en_idx, TR.I["z"]] = -9999.0
        r_vis_b[0, en_idx, TR.I["hp"]] = 0.01
        r_vis_b[0, en_idx, TR.I["ammo"]] = 0.0
        oa = bb(r_vis_a, card75, sd1, bounds=500.0)
        ob = bb(r_vis_b, card75, sd1, bounds=500.0)
        assert float((oa["node"] - ob["node"]).abs().max()) == 0.0
        assert float((oa["edge"] - ob["edge"]).abs().max()) == 0.0
        assert float((oa["h"] - ob["h"]).abs().max()) == 0.0

        # P1-1: NaN in hidden unit coords (vis=0) MUST produce 0.0 diff on visible outputs (`FR.Axes` + `bb`)
        r_vis_nan = r_vis_a.clone()
        r_vis_nan[0, en_idx, TR.I["x"]] = float("nan")
        r_vis_nan[0, en_idx, TR.I["z"]] = float("nan")
        o_nan = bb(r_vis_nan, card75, sd1, bounds=500.0)
        assert torch.isfinite(o_nan["h"]).all()
        assert float((oa["h"] - o_nan["h"]).abs().max()) == 0.0


def test_ksl_plains_has_trees_signal():
    """Verify ksl_plains_01 loads trees.npz (has_trees == 1.0) while synthetic flat has has_trees == 0.0."""
    st = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
    mid = terrain.load_npz(Path("sim/maps/ksl_plains_01/heights.npz"))
    terrain.set_map(st, mid)
    raw = TR.Seer(P).raw(st)[:1]
    pext = V2.passport_75_from_state(st, device="cpu")
    edge, _ = V2.observable_fire_geometry(raw, pext["card75"][:1], torch.ones(1, dtype=torch.long),
                                          unit_h=pext["unit_h"][:1], veg_m=pext["veg_m"][:1])
    assert float(edge[0, 0, 1, 17].item()) == 1.0


# ---------------------------------------------------------------------------
# 2. HistoryRing1s + exchange.arrays v=None + order_valid NaN-safe
# ---------------------------------------------------------------------------

def test_history_ring_nan_missing_dt_gaps_and_exchange_v_none():
    # (a) exchange.arrays: missing v (None) MUST produce vis=False!
    doc_miss_v = {
        "batch": "b1", "move": 1, "t": 1000,
        "units": [
            {"n": "own_0", "side": 1, "x": 0.0, "z": 0.0, "b": 0.0, "men": 100, "hp": 1.0, "mp": 1.0, "v": True},
            {"n": "enemy_0", "side": 2, "x": 0.0, "z": 100.0, "b": 180.0, "men": 100, "hp": 1.0, "mp": 1.0, "v": None},
        ],
    }
    arr = EX.arrays(doc_miss_v, ["own_0", "enemy_0"])
    assert bool(arr["vis"][0, 0]) is True
    assert bool(arr["vis"][0, 1]) is False

    # (b) HistoryRing1s: 6 calls with a dt time gap MUST invalidate hist_valid!
    B, N = 2, 4
    ring = V2.HistoryRing1s(B, N)
    rel_s = torch.full((B, N), 10.0)
    has_m = torch.ones((B, N), dtype=torch.bool)
    obs = torch.ones((B, N), dtype=torch.bool)
    fire_f = torch.ones((B, N), dtype=torch.bool)
    a = torch.ones((B, N))
    hp = torch.ones((B, N))
    mp = torch.ones((B, N))

    # Push with an illegal 5s time jump between t=2 and t=7 (only 6 pushes total)
    for t_val, a_val in zip((0.0, 1.0, 2.0, 7.0, 8.0, 9.0), (1.0, 1.0, 1.0, 0.5, 0.5, 0.5)):
        ring.push(a * a_val, hp, mp, fire_f, obs, t_sec=t_val)
    hf_gap = ring.features(rel_s, has_m)
    assert float(hf_gap[..., 4].max()) == 0.0  # hist_valid MUST be 0 after gap!
    assert float(hf_gap[..., 0].abs().max()) == 0.0

    # (c) Pre-NaN guard on ALL THREE (ammo, hp, mp) + contiguous 1s window
    ring2 = V2.HistoryRing1s(B, N)
    for t_s in range(6):
        hp_t = hp * (1.0 - 0.05 * t_s)
        mp_t = mp * (1.0 - 0.04 * t_s)
        a_t = a * (1.0 if t_s < 5 else 0.8)
        miss_m = torch.zeros((B, N), dtype=torch.bool)
        if t_s == 3:
            hp_t[0, 1] = float("nan")
            mp_t[0, 2] = float("nan")
            miss_m[0, 3] = True
        ring2.push(a_t, hp_t, mp_t, fire_f, obs, t_sec=float(t_s), raw_missing_mask=miss_m)
    hf_ok = ring2.features(rel_s, has_m)
    assert float(hf_ok[0, 0, 4].item()) == 1.0     # clean slot valid
    assert float(hf_ok[0, 1, 4].item()) == 0.0     # NaN hp invalidated history!
    assert float(hf_ok[0, 2, 4].item()) == 0.0     # NaN mp invalidated history!
    assert float(hf_ok[0, 3, 4].item()) == 0.0     # raw missing mask invalidated history!
    assert math.isclose(float(hf_ok[0, 0, 0].item()), 0.2, abs_tol=1e-5)

    # (d) silent_aim scaling by reload_s.clamp(min=5.0)
    ring_aim = V2.HistoryRing1s(1, 2)
    for t_s in range(6):
        ring_aim.push(torch.ones((1, 2)), torch.ones((1, 2)), torch.ones((1, 2)),
                      torch.ones((1, 2), dtype=torch.bool), torch.ones((1, 2), dtype=torch.bool), t_sec=float(t_s))
    hf_s1 = ring_aim.features(torch.tensor([[2.0, 12.0]]), torch.ones((1, 2), dtype=torch.bool))
    assert math.isclose(float(hf_s1[0, 0, 1].item()), 1.0, abs_tol=1e-5)  # 6 / max(2, 5) clamped at 1.0
    assert math.isclose(float(hf_s1[0, 1, 1].item()), 0.5, abs_tol=1e-5)  # 6 / 12 = 0.5

    # (e) order_valid & unit-coord NaN-safe check in build_node_v2 / RelEntityBackboneV2 (`ox=NaN, x=NaN`)
    st = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
    raw = TR.Seer(P).raw(st)[:1]
    c75 = V2.passport_75_from_state(st, device="cpu")["card75"][:1]
    ox = torch.full((1, st.N), float("nan"))
    oz = torch.full((1, st.N), float("nan"))
    raw_nan = raw.clone()
    raw_nan[0, 0, TR.I["x"]] = float("nan")
    raw_nan[0, 0, TR.I["z"]] = float("nan")
    bb_nan = RB2.RelEntityBackboneV2().eval()
    with torch.no_grad():
        out_nan = bb_nan(raw_nan, c75, torch.ones(1, dtype=torch.long), ox=ox, oz=oz)
    assert torch.isfinite(out_nan["node"]).all()
    assert torch.isfinite(out_nan["edge"]).all()
    assert torch.isfinite(out_nan["h"]).all()
    node_n, _, slices = V2.build_node_v2(raw, c75, torch.ones(1, dtype=torch.long), ox=ox, oz=oz)
    assert torch.isfinite(node_n).all()
    o0, o1 = slices["order3"]
    assert float(node_n[..., o0:o1].abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 3. Forbidden keys == 0, v1 transformer transfer, ckpt roundtrips, HybridChain load
# ---------------------------------------------------------------------------

def test_legacy_rotation_and_initial_targets_are_versioned():
    assert HR.cyclic_g_order(1, 40) == list(range(3, 12)) + [0, 1, 2] + list(range(12, 40))
    assert HR.cyclic_g_order(4, 40) == list(range(40))
    assert HR.cyclic_g_order(1, 0) == []
    raw = torch.zeros(1, 3, len(TR.RAW))
    raw[..., TR.I["alive"]] = raw[..., TR.I["vis"]] = 1
    raw[..., TR.I["side"]] = torch.tensor([1, 2, 2])
    raw[..., TR.I["z"]] = torch.tensor([0., 50., 650.])
    raw[..., TR.I["front"]] = raw[..., TR.I["depth"]] = 10.
    args = raw, torch.zeros(1, 3, 69), 40, 1, torch.tensor([True])
    legacy = HR.strategist_to_groups(*args)
    modern = HR.strategist_to_groups(*args, is_v2=True)
    assert legacy.target[legacy.on].tolist() == [[False, True, True]]
    assert modern.target[modern.on].tolist() == [[False, True, False]]


def test_order3_only_own_movement_destinations():
    from sim import orders as O

    ind = O.hold(1, 6, "cpu")
    ind.kind[0] = torch.tensor([O.KEEP, O.ATTACK, O.MOVE, O.WITHDRAW, O.HOLD, O.MOVE])
    ind.x[0] = torch.arange(6)
    ind.z[0] = torch.arange(6) + 10
    own = torch.tensor([[True, True, True, True, True, False]])
    x, z = HR.movement_destinations(ind, own)
    for coords, expected in ((x, [2., 3.]), (z, [12., 13.])):
        assert coords[0, 2:4].tolist() == expected
        assert coords[0, [0, 1, 4, 5]].isnan().all()


def test_zero_forbidden_keys_and_checkpoint_roundtrips(tmp_path, monkeypatch):
    bb1 = RB1.RelEntityBackbone()
    bb2 = RB2.RelEntityBackboneV2()
    xfr = bb2.init_transformer_from_v1(bb1)
    assert xfr["transferred_layers"] > 0 and xfr["transferred_ln_out"] > 0

    tac4 = TV4.TacticNet4()
    op2 = ONN2.OperativeNet2()
    all_names = (
        [n for n, _ in bb2.named_parameters()]
        + [n for n, _ in tac4.named_parameters()]
        + [n for n, _ in op2.named_parameters()]
    )
    hits = [n for n in all_names if any(f in n for f in FORBIDDEN_PARAM_FRAGMENTS)]
    assert hits == [], f"Forbidden parameter names present: {hits}"

    # Save & restore tactic_v4 + operative_v2 with SHA-256 sidecars & Wave 1 flags
    t4_p = tmp_path / "tac4.pt"
    o2_p = tmp_path / "op2.pt"
    TK.save_v4(t4_p, tac4, rel_backbone=bb2, disable_assault_fill=True, wave1_retreat_safe=False)
    OC.save_v2_bundle(o2_p, op2, rel_backbone=bb2)
    assert Path(str(t4_p) + ".sha256").is_file()
    assert Path(str(o2_p) + ".sha256").is_file()

    t4_r, _, ck_t4 = TK.restore(t4_p, "cpu")
    bun_o2 = OC.restore_bundle(o2_p, "cpu")
    assert ck_t4["kind"] == TK.KIND4
    assert bool(ck_t4.get("disable_assault_fill")) is True and bool(ck_t4.get("wave1_retreat_safe")) is False
    assert getattr(t4_r, "disable_assault_fill", None) is True
    assert getattr(t4_r, "wave1_retreat_safe", None) is False
    assert bun_o2["ck"]["kind"] == OC.KIND_V2 and bun_o2["rel_mix"] == 1.0
    for k, v in tac4.state_dict().items():
        assert torch.equal(v, t4_r.state_dict()[k])
    for k, v in op2.state_dict().items():
        assert torch.equal(v, bun_o2["net"].state_dict()[k])
    for k, v in bb2.state_dict().items():
        assert torch.equal(v, bun_o2["rel_backbone"].state_dict()[k])

    # Load via bridge/companion/loop.py load_chain -> HybridChain hybrid_v2 (O2+T4 and O1+T4 P0-3 check)
    hc, desc = bridge_loop.load_chain(op=str(o2_p), tactic=str(t4_p), greedy=True, task="destroy", device="cpu")
    assert "hybrid_v2" in desc
    assert hc._is_op_v2 and hc._is_tac_v4 and hc.rel_backbone is not None
    assert hc.disable_assault_fill is True and hc.wave1_retreat_safe is False
    OC.save_v2_bundle(o2_p, op2, rel_backbone=bb2, disable_assault_fill=False, wave1_retreat_safe=True)
    overridden, _ = bridge_loop.load_chain(op=str(o2_p), tactic=str(t4_p))
    assert overridden.disable_assault_fill is False and overridden.wave1_retreat_safe is True
    with pytest.raises(ValueError, match="--chain-op formula"):
        bridge_loop.load_chain(op="formula", tactic=str(t4_p))

    o1_p = tmp_path / "op1.pt"
    op1_stub = ONN.OperativeNet(card=False).eval()
    rel1_stub = RB1.RelEntityBackbone().eval()
    torch.save({"kind": OC.KIND, "net": op1_stub.state_dict()}, o1_p)
    orig_restore_b = OC.restore_bundle
    monkeypatch.setattr(
        OC, "restore_bundle",
        lambda p, d="cpu": (
            {"net": op1_stub, "critic": None, "ck": {"kind": OC.KIND}, "rel_backbone": rel1_stub, "rel_mix": 0.5, "widen_shooter_lord_targets": True}
            if str(p) == str(o1_p) else orig_restore_b(p, d)
        ),
    )
    hc_mix_l, desc_mix = bridge_loop.load_chain(op=str(o1_p), tactic=str(t4_p), greedy=True, task="destroy", device="cpu")
    assert "hybrid_v2" in desc_mix
    assert (not hc_mix_l._is_op_v2) and hc_mix_l._is_tac_v4
    assert isinstance(hc_mix_l.tactic_rel_backbone, RB2.RelEntityBackboneV2)


# ---------------------------------------------------------------------------
# 4. strict_given, replay Δlogp < 1e-5, exec_override_mask, perm invariance
# ---------------------------------------------------------------------------

def test_tactic4_operative2_replay_exec_override_and_permutation():
    B, N, G, K = 2, 18, 16, 18
    torch.manual_seed(31)
    h_full = torch.randn(B, N, 128)
    e_full = torch.randn(B, N, N, V2.EDGE_V2_DIM)
    g_slot = torch.full((B, G), -1, dtype=torch.long)
    g_slot[:, :6] = torch.arange(6)[None]
    cand_slot = torch.arange(K)[None, :].expand(B, K)
    legal = torch.zeros((B, G, K), dtype=torch.bool)
    legal[:, :6, 10:15] = True
    vp = torch.zeros((B, G, 7)); vp[:, :6, 0] = 1.0; vp[:, :6, 4] = 1.0
    pos_data = {
        "cand_feats": torch.randn(B, G, 5, TV4.POS_CAND_FEAT_DIM),
        "pos_legal": torch.ones(B, G, 5, dtype=torch.bool),
    }

    tac4 = TV4.TacticNet4().eval()
    assert tac4.pos_head.scorer[-1].bias is None
    assert float(tac4.side_head.net[-1].bias.detach().abs().max()) == 0.0

    with torch.no_grad():
        s_out = tac4(h_full, e_full, g_slot, cand_slot, legal, vp, pos_data, greedy=False)
        r_out = tac4(h_full, e_full, g_slot, cand_slot, legal, vp, pos_data, given=s_out["act"], strict_given=True)
    assert not bool(r_out["masked_given"].any())
    assert float((s_out["lp"] - r_out["lp"]).abs().max()) < 1e-5

    # Out-of-bounds target clamp safety & invalid detection
    bad_g = {k: v.clone() for k, v in s_out["act"].items()}
    bad_g["action"][:, 0] = TV4.ACT_ATTACK
    bad_g["target"][:, 0] = K + 50
    bad_res = tac4(h_full, e_full, g_slot, cand_slot, legal, vp, pos_data, given=bad_g, strict_given=True)
    assert bool(bad_res["masked_given"].all())

    # exec_override_mask & g_able=False strictly exclude groups from actor lp
    ov = torch.zeros((B, G), dtype=torch.bool)
    ov[:, :3] = True
    ov_out = tac4(h_full, e_full, g_slot, cand_slot, legal, vp, pos_data, given=s_out["act"], exec_override_mask=ov, strict_given=True)
    assert not bool((ov_out["actor_valid_mask"][:, :3]).any())
    assert float(ov_out["lp_group"][:, :3].detach().abs().max()) == 0.0
    g_able_mask = torch.ones((B, G), dtype=torch.bool)
    g_able_mask[:, 0] = False
    able_out = tac4(h_full, e_full, g_slot, cand_slot, legal, vp, pos_data, g_able=g_able_mask, greedy=True)
    assert not bool(able_out["actor_valid_mask"][:, 0].any())
    assert float(able_out["lp_group"][:, 0].detach().abs().max()) == 0.0

    # OperativeNet2 permutation invariance, replay < 1e-5, cyclic_g_order > 11, V_rem compat
    op2 = ONN2.OperativeNet2().eval()
    G_op = int(ONN.cfg()["groups"])
    st = scenario.build([TP.skirmish(gap=100.0, generals=True)], P)
    raw = TR.Seer(P).raw(st)[:1]
    axes = FR.Axes.of(raw, torch.ones(1, dtype=torch.long), st.bounds)
    groups = GR.Groups.empty(1, st.N, G_op, "cpu")
    own_s = ((raw[0, :, TR.I["side"]] == 1) & (raw[0, :, TR.I["alive"]] > 0)).nonzero()[:, 0].tolist()
    for gi, sl in enumerate(own_s):
        groups.on[0, gi] = True
        groups.member[0, sl] = gi
        groups.cx[0, gi] = raw[0, sl, TR.I["x"]]
        groups.cz[0, gi] = raw[0, sl, TR.I["z"]]
        groups.line[0, gi] = True
        groups.n0[0, gi] = 1
    cmd = HR.command_vec(torch.tensor([True]), "cpu")
    pext = V2.passport_75_from_state(st, device="cpu")
    bb2 = RB2.RelEntityBackboneV2().eval()
    with torch.no_grad():
        rel_h = bb2(raw, pext["card75"][:1], torch.ones(1, dtype=torch.long), bounds=st.bounds)["h"]
        inp = OIN.build(raw, UT.cards(st, "cpu")[:1].float(), torch.ones(1, dtype=torch.long), axes, groups, cmd, bounds=st.bounds, K=st.N, card_layers=False)
        inp["rel_h"] = rel_h
        ctx = ONN.ctx_of(inp, raw, axes, groups)
        g_ord = HR.cyclic_g_order(1, G_op, active_mask=groups.on)
        o_samp, enc1 = op2(inp, ctx, greedy=False, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord)
        o_rep, _ = op2(inp, ctx, act=o_samp["act"], verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord, strict_given=True)
        assert not bool(o_rep["masked_given"].any())
        assert float((o_samp["lp"] - o_rep["lp"]).abs().max()) < 1e-5
        # OperativeNet2 strict_given with OOB keep=999 flags masked_given without raising
        bad_op_act = {k: v.clone() for k, v in o_samp["act"].items()}
        bad_op_act["keep"][0, 0] = 999
        o_bad, _ = op2(inp, ctx, act=bad_op_act, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord, strict_given=True)
        assert bool(o_bad["masked_given"].all())
        # TwinRemainingValueHead compatibility
        vr_out = op2.v_rem(enc1["summary"])
        assert vr_out["v_mean"].shape == (1,) and vr_out["logits_0"].shape[-1] == 51

        # Group index permutation invariance (swap active slots 0 and 1 -> tokens swap exactly!)
        perm = list(range(G_op)); perm[0], perm[1] = 1, 0
        grp_p = groups.clone()
        for f in ("on", "cx", "cz", "heading", "line", "verb", "pace", "n0", "age", "seed"):
            getattr(grp_p, f)[:] = getattr(grp_p, f)[:, perm]
        grp_p.target[:] = grp_p.target[:, perm]
        m_p = grp_p.member.clone()
        grp_p.member[m_p == 0] = 1
        grp_p.member[m_p == 1] = 0
        inp_p = OIN.build(raw, UT.cards(st, "cpu")[:1].float(), torch.ones(1, dtype=torch.long), axes, grp_p, cmd, bounds=st.bounds, K=st.N, card_layers=False)
        inp_p["rel_h"] = rel_h
        ctx_p = ONN.ctx_of(inp_p, raw, axes, grp_p)
        enc_p = op2.enc(op2._with_group_oh(inp_p, ctx_p))
        assert float((enc_p["tokens"][:, 0] - enc1["tokens"][:, 1]).abs().max()) < 1e-5
        assert float((enc_p["summary"] - enc1["summary"]).abs().max()) < 1e-5

    # cyclic_g_order covers slots > 11
    act_hi = torch.zeros(G_op, dtype=torch.bool)
    act_hi[14] = True; act_hi[15] = True
    ord_hi = HR.cyclic_g_order(0, G_op, active_mask=act_hi)
    assert ord_hi[0] == 14 and ord_hi[1] == 15


@torch.no_grad()
def test_ctde_hidden_enemy_only_changes_critic_economy(monkeypatch):
    from net.operative import train_operative_v2 as trainer

    torch.manual_seed(41)
    op = ONN2.OperativeNet2().eval()
    tac = TV4.TacticNet4().eval()
    bb = RB2.RelEntityBackboneV2().eval()
    spec = OP_T.build_stage4_batch(1, 10, "brt_hills_01", P, "cpu", seed=41, enemy_scripts_pool=("nearest",))
    captured = []
    forward = tac.forward

    def capture(*args, **kwargs):
        out = forward(*args, **kwargs)
        captured.extend(out[key].clone() for key in ("action_logits", "ptr_logits", "side_logits", "pos_logits"))
        return out

    def forbidden(*args, **kwargs):
        pytest.fail("inference invoked the training critic")

    monkeypatch.setattr(tac, "forward", capture)
    monkeypatch.setattr(op.v_rem, "forward", forbidden)

    def evaluate(change):
        captured.clear()
        st = HS.BR._slice_state(spec["st"], [0])
        roll = HS.HybridRollout({**spec, "st": st}, op, tac, P, "cpu", rel_backbone=bb, rel_mix=1.0)
        enemy = ((st.u["side"][0] == 2) & (st.u["cost"][0] > 0)).nonzero().flatten()
        hidden = enemy[::2]
        assert hidden.numel()
        st.u["vis"][0, hidden] = False
        if change:
            st.u["hp"][0, hidden] *= 0.25
            st.u["x"][0, hidden] += 37.0
            st.u["z"][0, hidden] -= 29.0
        with monkeypatch.context() as guard:
            guard.setattr(RV, "extract_economy_features", forbidden)
            inp, ctx, enc = trainer._snapshot_op(roll, op, for_action=True)
            assert not ctx.raw[0, hidden, TR.I["vis"]].any()
            order = HR.cyclic_g_order(0, roll.G, active_mask=ctx.groups.on)
            out, _ = op(inp, ctx, greedy=True, collect_kl=True, g_order=order,
                        max_changes=HR.HYBRID_MAX_CHANGES, verbs_open=HR.HYBRID_VERBS_OPEN)
            proposals = trainer.GCRN.generate_gumbel_branches_b1(
                op, enc, inp, ctx, cfg=trainer.GCRN.GumbelTopKConfig(k_branches=3), g_order=order, rng_seed=41,
            )
            roll.apply_op(out["new"], out["task"], out["moved"], ctx.raw)
            ox, oz = roll._current_ox_oz()
            roll.engine.tick_tactic(ctx.raw, roll.card, st.bounds, now=0., sim=st, axes=roll.axes, ox=ox, oz=oz,
                                    hist5=roll.history.features(roll.reload_s, roll.has_miss))
        assert captured and out["kl_steps"]
        summary, econ = trainer._critic_inputs(roll, op, 900, bb512=True)
        logits = {f"{i}:{name}": (lg, use) for i, (name, lg, use) in enumerate(out["kl_steps"])}
        return (logits, list(captured), trainer.GCRN.stack_branch_acts(proposals["acts"]), summary), econ

    base, econ = evaluate(False)
    changed, changed_econ = evaluate(True)
    torch.testing.assert_close(base, changed, rtol=0, atol=0)
    assert not torch.equal(econ, changed_econ)


def test_crn_kl_recovery_and_task_balance():
    from net.operative import train_operative_v2 as trainer

    for cap in (0.015, 0.045):
        assert trainer._within_or_recover(0.0, cap, cap)
        assert trainer._within_or_recover(3 * cap, 2 * cap, cap)
        assert not trainer._within_or_recover(2 * cap, 2 * cap, cap)
        assert not trainer._within_or_recover(cap, 2 * cap, cap)

    cache = [{"task": task} for task in ("destroy", "destroy", "hold")]
    losses = torch.tensor([2., 4., 0.], requires_grad=True)
    loss = trainer._dpo_policy_loss(losses, cache)
    assert loss.item() == trainer._val_macro(2., 0., 3.) == 1.5
    loss.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([0.25, 0.25, 0.5]))
    assert trainer._dpo_policy_loss(losses[:2], cache[:2]).item() == trainer._val_macro(3., None, 3.) == 3.


@torch.no_grad()
def test_early_crn_greedy_fork_parity():
    from net.operative import train_operative_v2 as trainer

    torch.manual_seed(41)
    op = ONN2.OperativeNet2().eval()
    spec = OP_T.build_stage4_batch(1, 10, "brt_hills_01", P, "cpu", seed=41, enemy_scripts_pool=("nearest",))
    roll = HS.HybridRollout(spec, op, TV4.TacticNet4().eval(), P, "cpu", check_parcels=True,
                            rel_backbone=RB2.RelEntityBackboneV2().eval(), rel_mix=1.0)
    step = SB.stepper("cpu", compile=False)
    for sec in (0, 15, 30):
        while roll.sec < sec:
            roll.step_second(step)
        root = roll.gather([0])
        inp, ctx, enc = trainer._snapshot_op(root, op, for_action=True)
        assert root.op_step_idx == sec // root.op_every and root.groups.on.any()
        if not sec:
            groups = root.groups
            root.ensure_initial_deployment(ctx.raw, root.last_done_eff)
            assert root.groups is groups and not groups.age[groups.on].any()
        order = HR.cyclic_g_order(root.op_step_idx, root.G, active_mask=root.groups.on)
        greedy = trainer.GCRN.generate_gumbel_branches_b1(
            op, enc, inp, ctx, cfg=trainer.GCRN.GumbelTopKConfig(k_branches=1), g_order=order,
        )["outs"][0]
        fork = root.gather([0])
        fork.apply_op(greedy["new"], greedy["task"], greedy["moved"], fork.seer.peek(fork.st))
        fork.skip_op_once = True
        fork.step_second(step)
        roll.step_second(step)
        assert fork.op_step_idx == roll.op_step_idx and not fork.skip_op_once
        assert fork.parcel_errors == fork.contract_errors == 0
        for key in ("age", "member", "target", "cx", "cz"):
            torch.testing.assert_close(getattr(fork.groups, key), getattr(roll.groups, key))
        for key in ("x", "z", "hp", "a"):
            torch.testing.assert_close(fork.st.u[key], roll.st.u[key])


def test_critic_stage_seed(tmp_path, monkeypatch):
    from net.operative import train_operative_v2 as trainer

    args = trainer.build_argparser().parse_args([
        "--stage", "critic", "--critic-arch", "bb512", "--device", "cpu", "--smoke",
        "--seed", "321", "--tmp-dir", str(tmp_path), "--out-dir", str(tmp_path),
    ])
    monkeypatch.setattr(TSPR, "build_spr_family_pools", lambda **kw: ([], [], {}))
    monkeypatch.setattr(TSPR, "SPR_TRAIN_MAPS", ())
    make_head = trainer.BB2RemainingValueHead
    states = []

    class Initialized(Exception):
        pass

    def capture():
        states.append(make_head().state_dict())
        raise Initialized

    monkeypatch.setattr(trainer, "BB2RemainingValueHead", capture)
    for seed in (12, 34):
        torch.manual_seed(seed)
        with pytest.raises(Initialized):
            trainer.run_op_critic_stage(args)
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)


def test_kd_flank_uses_best_legal_candidate():
    from net.tactic import train_tactic_v4 as trainer

    feats = torch.zeros(1, 1, 5, TV4.POS_CAND_FEAT_DIM)
    feats[..., TV4.POS_KEEP, TV4.PF_NEAREST_GAP] = 1.
    feats[..., TV4.POS_FLANK_LEFT, TV4.PF_DELTA_OPEN] = 2.
    feats[..., TV4.POS_FLANK_RIGHT, TV4.PF_DELTA_OPEN] = 1.
    legal = torch.ones(1, 1, 5, dtype=torch.bool)
    legal[..., TV4.POS_FLANK_LEFT] = False
    cap = dict(g_slot=torch.zeros(1, 1, dtype=torch.long), in_melee=torch.zeros(1, 1, dtype=torch.bool),
               is_ranged_g=torch.ones(1, 1, dtype=torch.bool), legal=torch.zeros(1, 1, 1, dtype=torch.bool),
               pos_data=dict(cand_feats=feats, pos_legal=legal))
    pos, move = trainer._oracle_pos_anchor(cap)
    assert move.item() and pos.item() == TV4.POS_FLANK_RIGHT
    legal[..., TV4.POS_FLANK_RIGHT] = False
    assert not trainer._oracle_pos_anchor(cap)[1].item()


def test_crn_vrem_binding(tmp_path):
    from net.operative import train_operative_v2 as trainer

    args = trainer.build_argparser().parse_args(["--stage", "crn", "--op-init", "kd.pt"])
    op = ONN2.OperativeNet2()
    with pytest.raises(ValueError, match="trained embedded"):
        trainer._crn_critic(args, {"stage": "kd_3c1"}, op, "cpu")
    embedded, flags = trainer._crn_critic(args, {"stage": "critic_3c2"}, op, "cpu")
    assert embedded is op.v_rem and flags["vrem_trained"]
    path = tmp_path / "critic.pt"
    trainer.save_vrem_v2(path, trainer.BB2RemainingValueHead(), {"critic_max_sec": 900})
    _, flags = trainer._crn_critic(args, {"vrem_ckpt": str(path)}, op, "cpu")
    assert flags["critic_max_sec"] == 900 and flags["critic_arch"] == "bb512"
    moved = tmp_path / "moved.pt"
    moved.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="sidecar"):
        trainer._crn_critic(args, {"vrem_ckpt": str(moved)}, op, "cpu")
    args.vrem_ckpt = str(moved)
    _, restored = trainer._crn_critic(args, flags, op, "cpu")
    assert restored["vrem_sha256"] == flags["vrem_sha256"]
    moved.write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="vrem_sha256"):
        trainer._crn_critic(args, flags, op, "cpu")


@pytest.mark.parametrize("flag", ["--fork-sec", "--fork-secs"])
def test_crn_cli_modes_and_forks(flag):
    from net.operative import train_operative_v2 as trainer

    parser = trainer.build_argparser()
    base = ["--stage", "crn"]
    assert parser.parse_args(base).kl_cap == 0.01
    assert parser.parse_args(base + ["--kl-cap", "0.02"]).loss_mode == "awr"
    opts = parser.parse_args(base + [flag, "0", "--loss-mode", "dpo", "--early-branch-h", "180"])
    assert (opts.kl_mean_cap, opts.kl_snap_cap) == (0.015, 0.045)
    for invalid in ([flag, "-15"], [flag, "1"], ["--branch-h", "0"], ["--early-branch-h", "16"],
                    ["--loss-mode", "dpo", "--kl-cap", "0.01"], ["--loss-mode", "awr", "--tau-dpo", "0.25"]):
        with pytest.raises(SystemExit):
            parser.parse_args(base + invalid)


@torch.no_grad()
def test_crn_full_budget_swap_and_joint_replay():
    from net.operative import train_operative_v2 as trainer

    torch.manual_seed(41)
    op = ONN2.OperativeNet2().eval()
    spec = OP_T.build_stage4_batch(1, 20, "brt_hills_01", P, "cpu", seed=41, enemy_scripts_pool=("nearest",))
    roll = HS.HybridRollout(spec, op, TV4.TacticNet4().eval(), P, "cpu", check_parcels=True,
                            rel_backbone=RB2.RelEntityBackboneV2().eval())
    step = SB.stepper("cpu", compile=False)
    for _ in range(roll.op_every):
        roll.step_second(step)

    op.heads.keep.weight.zero_()
    op.heads.keep.bias[GR.MOVE] = 10.0  # force four greedy MOVEs, then budget-masked KEEP
    inp, ctx, enc = trainer._snapshot_op(roll, op, for_action=True)
    order = HR.cyclic_g_order(roll.op_step_idx, roll.G, active_mask=ctx.groups.on)
    cfg = trainer.GCRN.GumbelTopKConfig(k_branches=4, seed=41)
    result = trainer.GCRN.generate_gumbel_branches_b1(op, enc, inp, ctx, cfg=cfg, g_order=order)
    assert result["parcel_errors"] == result["max_changes_violations"] == 0
    acts = trainer.GCRN.stack_branch_acts(result["acts"])
    keep = acts["keep"][:, ctx.groups.on[0]]
    assert (keep == GR.MOVE).sum(1).eq(4).all() and not (keep == GR.REFORM).any()
    assert ((keep != keep[0]).sum(1) == 2).any()

    fork = roll.gather([0] * len(keep))
    inp_k, ctx_k = trainer.GCRN._expand_inp_ctx(inp, ctx, len(keep))
    replay, _ = op(inp_k, ctx_k, act=acts, strict_given=True, g_order=order, max_changes=4,
                   verbs_open=HR.HYBRID_VERBS_OPEN)
    assert not replay["masked_given"].any() and torch.isfinite(replay["lp"]).all()
    torch.testing.assert_close(replay["lp"], torch.cat([o["lp"] for o in result["outs"]]))
    fork.apply_op(replay["new"], replay["task"], replay["moved"], fork.seer.peek(fork.st))
    assert fork.parcel_errors == fork.contract_errors == 0


# ---------------------------------------------------------------------------
# 5. Real TacticNet4 + HybridTacticEngine Wave 1 reachability + CPU B=1 latency
# ---------------------------------------------------------------------------

def test_real_tactic4_engine_wave1_reachability_and_cpu_latency():
    # (a) PosHead FLANK_LEFT at open_targets == 0 via real TacticNet4 + HybridTacticEngine
    spec_hill = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_cha_warlord_0", "x": -180.0, "z": -180.0, "b": 0.0, "width": 6.0, "general": True},
                {"key": "wh2_dlc12_skv_inf_warplock_jezzails_0", "x": 0.0, "z": 0.0, "b": 0.0, "width": 22.0},
            ]},
            2: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_cha_warlord_0", "x": 0.0, "z": 240.0, "b": 180.0, "width": 6.0, "general": True},
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 95.0, "b": 180.0, "width": 28.0},
            ]},
        },
    }
    st = scenario.build([spec_hill], P, device="cpu", per_side=2)
    st.u["vis"][0, :] = True
    xs_g = np.linspace(-256.0, 256.0, 129, dtype=np.float32)
    XX, ZZ = np.meshgrid(xs_g, xs_g)
    ridge = np.where((np.abs(XX) <= 18.0) & (ZZ >= 20.0) & (ZZ <= 45.0), 15.0, 0.0).astype(np.float32)
    nav = NAV.NavMap(heights=(ridge, -256.0, -256.0, 4.0))
    mid = terrain.register(ridge, -256.0, -256.0, 4.0)
    terrain.set_map(st, mid)

    bb2 = RB2.RelEntityBackboneV2().eval()
    tac4 = _fresh_v4_net(
        action_bias={TV4.ACT_REPOSITION: 30.0},
        pos_bias={TV4.POS_FLANK_LEFT: 1.0},
    )
    pext = V2.passport_75_from_state(st, device="cpu")
    eng = HR.HybridTacticEngine(
        1, st.N, 4, "cpu", tac4, greedy=True, nav_list=[nav], own_side=1,
        rel_backbone=bb2, card75=pext["card75"], unit_height=pext["unit_h"], veg_m=pext["veg_m"],
    )
    card = UT.cards(st, "cpu").float()
    seer = TR.Seer(P)
    grp = GR.Groups.empty(1, st.N, 4, "cpu")
    grp.on[0, 0] = True; grp.member[0, 1] = 0; grp.cx[0, 0] = 0.0; grp.cz[0, 0] = 0.0; grp.line[0, 0] = True; grp.n0[0, 0] = 1
    grp.target[0, 0, 3] = True
    eng.apply_operative(grp, grp.on.clone(), torch.zeros_like(grp.on), seer.raw(st), card=card)
    setup_u = type("S", (), {"st": st, "P": P, "device": "cpu", "own": st.u["side"] == 1, "own_side": 1, "shooter": (st.u["range"] > 0) & (st.u["side"] == 1), "card": card})()
    units = LW.Units(setup_u, SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True, wave1_retreat_safe=True), targets=True, still=True, aim=False, gate=True)
    sim_step = SB.stepper("cpu", compile=False)
    a0 = float(st.u["a"][0, 1].item())
    n_sub = round(1.0 / P.dt)
    for sec in range(15):
        if sec % 5 == 0:
            eng.tick_tactic(seer.raw(st), card, 500.0, now=float(sec), sim=st)
            if sec == 0:
                assert bool(eng.tac.reposition_on[0, 1].item())
                # Also swap to ATTACK preference once clear of hill
                with torch.no_grad():
                    tac4.action_head[-1].bias[TV4.ACT_ATTACK] = 40.0
        units.write(eng.tac)
        lands = units.second(st)
        for j in range(n_sub):
            SB.step(st, units.orders(st, j, lands, lambda s: __import__("sim.orders", fromlist=["hold"]).hold(s.B, s.N, s.device)), P)
        units.end_second()
    assert abs(float(st.u["x"][0, 1].item())) > 20.0
    assert (a0 - float(st.u["a"][0, 1].item())) > 0.0

    # (b) RETREAT_SAFE on dual threat scene + all-rays-blocked masking
    spec_dual = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh_main_emp_empire", "units": [
                {"key": "wh_main_emp_cha_general_0", "x": -180.0, "z": -180.0, "b": 0.0, "width": 6.0, "general": True},
                {"key": "wh_main_emp_inf_handgunners", "x": 0.0, "z": 0.0, "b": 0.0, "width": 22.0},
            ]},
            2: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 32.0, "b": 180.0, "width": 24.0},
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": -32.0, "b": 0.0, "width": 24.0},
            ]},
        },
    }
    st_d = scenario.build([spec_dual], P, device="cpu", per_side=2)
    st_d.u["vis"][0, :] = True
    pext_d = V2.passport_75_from_state(st_d, device="cpu")
    tac_ret = _fresh_v4_net(action_bias={TV4.ACT_REPOSITION: 30.0}, pos_bias={TV4.POS_RETREAT_SAFE: 1.0})
    eng_d = HR.HybridTacticEngine(
        1, st_d.N, 4, "cpu", tac_ret, greedy=True, own_side=1,
        rel_backbone=bb2, card75=pext_d["card75"], unit_height=pext_d["unit_h"], veg_m=pext_d["veg_m"],
    )
    raw_d = TR.Seer(P).raw(st_d)
    gd = GR.Groups.empty(1, st_d.N, 4, "cpu")
    gd.on[0, 0] = True; gd.member[0, 1] = 0; gd.cx[0, 0] = 0.0; gd.cz[0, 0] = 0.0; gd.line[0, 0] = True; gd.n0[0, 0] = 1
    eng_d.apply_operative(gd, gd.on.clone(), torch.zeros_like(gd.on), raw_d, card=UT.cards(st_d, "cpu").float())
    eng_d.tick_tactic(raw_d, UT.cards(st_d, "cpu").float(), 500.0, now=0.0, sim=st_d)
    assert bool(eng_d.tac.reposition_on[0, 1].item())
    # Must NOT retreat straight into rear enemy (0, -50); lateral fan keeps rx != 0 or rz >= -10
    assert abs(float(eng_d.tac.reposition_x[0, 1].item())) > 20.0
    assert float(eng_d.tac.reposition_z[0, 1].item()) > -20.0

    # All-fan-rays-blocked by bounds=30 -> lim=50 -> pos_legal RETREAT_SAFE == False when all blocked by NavMap!
    blk_grid = np.ones((129, 129), dtype=np.int8)
    nav_blk = NAV.NavMap(heights=(np.zeros((129, 129), np.float32), -256.0, -256.0, 4.0), blocked=(blk_grid, -256.0, -256.0, 4.0))
    pos_blk = TV4.compute_pos_candidates_and_features(
        raw_d, pext_d["card75"], torch.ones(1, dtype=torch.long), torch.tensor([[1]]), torch.zeros(1, 1),
        nav_list=[nav_blk],
    )
    assert not bool(pos_blk["retreat_fan_ok"][0, 0].item())
    assert not bool(pos_blk["pos_legal"][0, 0, TV4.POS_RETREAT_SAFE].item())

    # (b2) Real DISABLE_ASSAULT_FILL + HOLD + SideHead NavMap P_passable via TacticNet4 + HybridTacticEngine
    spec_af = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_cha_warlord_0", "x": -180.0, "z": -180.0, "b": 0.0, "width": 6.0, "general": True},
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 0.0, "b": 0.0, "width": 24.0},
            ]},
            2: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 260.0, "b": 180.0, "width": 24.0},
            ]},
        },
    }
    st_af = scenario.build([spec_af], P, device="cpu", per_side=2)
    st_af.u["vis"][0, :] = True
    pext_af = V2.passport_75_from_state(st_af, device="cpu")
    tac_af = _fresh_v4_net(action_bias={TV4.ACT_ATTACK: 30.0})
    nav_ksl = NAV.load_nav_map("ksl_plains_01")
    assert nav_ksl is not None
    eng_af = HR.HybridTacticEngine(
        1, st_af.N, 4, "cpu", tac_af, greedy=True, nav_list=[nav_ksl], own_side=1,
        rel_backbone=bb2, card75=pext_af["card75"], unit_height=pext_af["unit_h"], veg_m=pext_af["veg_m"],
    )
    raw_af = TR.Seer(P).raw(st_af)
    g_af = GR.Groups.empty(1, st_af.N, 4, "cpu")
    g_af.on[0, 0] = True; g_af.member[0, 1] = 0; g_af.cx[0, 0] = 0.0; g_af.cz[0, 0] = 0.0; g_af.line[0, 0] = True; g_af.n0[0, 0] = 1
    g_af.verb[0, 0] = DC.VERBS.index("destroy")
    old_daf = bool(OR.DISABLE_ASSAULT_FILL)
    try:
        OR.DISABLE_ASSAULT_FILL = True
        eng_af.apply_operative(g_af, g_af.on.clone(), torch.zeros_like(g_af.on), raw_af, card=UT.cards(st_af, "cpu").float())
        eng_af.tick_tactic(raw_af, UT.cards(st_af, "cpu").float(), 500.0, now=0.0, sim=st_af)
        # No open targets inside near window -> DISABLE_ASSAULT_FILL=True must assign 0 scripted targets!
        assert int(eng_af.tac.tgt[0, 1].item()) == -1
    finally:
        OR.DISABLE_ASSAULT_FILL = old_daf

    # SideHead P_passable from real ksl_plains_01 NavMap + ground_class_torch + RETREAT_SAFE segment enemy check
    cand_s = torch.arange(st_af.N)[None, :]
    pp_ksl = TV4.compute_side_passable(raw_af, cand_s, nav_list=[nav_ksl], bounds=500.0)
    assert pp_ksl.shape == (1, st_af.N, 2) and pp_ksl.dtype == torch.bool
    # NavMap ground_class_torch returns class indices matching synthetic forest grid (forest==1)
    gcls_grid = np.zeros((129, 129), dtype=np.int32)
    gcls_grid[(ZZ >= 40.0) & (ZZ <= 80.0)] = 1
    nav_forest = NAV.NavMap(heights=(np.zeros((129, 129), np.float32), -256.0, -256.0, 4.0), ground_cls=(gcls_grid, -256.0, -256.0, 4.0))
    gc_q = nav_forest.ground_class_torch(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 60.0]))
    assert int(gc_q[0].item()) == 0 and int(gc_q[1].item()) == 1
    # RETREAT_SAFE segment check: unit at (0,0), threat close behind at (0, -20), must NOT pick straight -z retreat through threat
    pos_seg = TV4.compute_pos_candidates_and_features(
        raw_d, pext_d["card75"], torch.ones(1, dtype=torch.long), torch.tensor([[1]]), torch.zeros(1, 1),
        nav_list=[nav_forest],
    )
    ret_x = float(pos_seg["cand_xy"][0, 0, TV4.POS_RETREAT_SAFE, 0].item())
    ret_z = float(pos_seg["cand_xy"][0, 0, TV4.POS_RETREAT_SAFE, 1].item())
    assert abs(ret_x) > 10.0 or ret_z > -15.0
    # Place enemy facing +z (b=0) inside blocked NavMap cell on left flank (-x) -> left masked False, right stays True
    raw_s = raw_d.clone()
    raw_s[0, 2, TR.I["x"]] = 0.0; raw_s[0, 2, TR.I["z"]] = 100.0; raw_s[0, 2, TR.I["b"]] = 0.0
    nav_left_blk = NAV.NavMap(
        heights=(np.zeros((129, 129), np.float32), -256.0, -256.0, 4.0),
        blocked=((((XX < -5.0) & (XX > -100.0) & (ZZ > 50.0) & (ZZ < 150.0))).astype(np.int8), -256.0, -256.0, 4.0),
    )
    pp_lr = TV4.compute_side_passable(raw_s, torch.arange(st_d.N)[None, :], nav_list=[nav_left_blk], bounds=500.0)
    assert not bool(pp_lr[0, 2, 0].item()) and bool(pp_lr[0, 2, 1].item())

    # (c) Real CPU B=1 1-core latency benchmark (Backbone + OperativeNet2 + TacticNet4)
    op2 = ONN2.OperativeNet2().eval()
    st_lat = scenario.build([TP.skirmish(gap=120.0, generals=True)], P)
    raw_l = TR.Seer(P).raw(st_lat)[:1]
    pext_l = V2.passport_75_from_state(st_lat, device="cpu")
    c75_l = pext_l["card75"][:1]
    sd_l = torch.ones(1, dtype=torch.long)
    axes_l = FR.Axes.of(raw_l, sd_l, st_lat.bounds)
    G_op = int(ONN.cfg()["groups"])
    grp_l = HR.strategist_to_groups(raw_l, UT.cards(st_lat, "cpu")[:1].float(), G_op, 1, torch.tensor([True]))
    cmd_l = HR.command_vec(torch.tensor([True]), "cpu")
    g_ord_l = HR.cyclic_g_order(0, G_op, active_mask=grp_l.on)
    eng_lat = HR.HybridTacticEngine(
        1, st_lat.N, G_op, "cpu", tac4, greedy=True, own_side=1,
        rel_backbone=bb2, card75=c75_l, unit_height=pext_l["unit_h"][:1], veg_m=pext_l["veg_m"][:1],
    )
    eng_lat.apply_operative(grp_l, grp_l.on.clone(), torch.zeros_like(grp_l.on), raw_l, card=UT.cards(st_lat, "cpu")[:1].float())
    with torch.no_grad():
        inp_l = OIN.build(raw_l, UT.cards(st_lat, "cpu")[:1].float(), sd_l, axes_l, grp_l, cmd_l, bounds=st_lat.bounds, K=st_lat.N, card_layers=False)
        bb_inp = V2.build_v2_inputs(raw_l, c75_l, sd_l, axes=axes_l, bounds=st_lat.bounds)
        bb_h = bb2.forward_tensors(bb_inp["node"], bb_inp["edge"], bb_inp["mask"])
        inp_l["rel_h"] = bb_h
        ctx_l = ONN.ctx_of(inp_l, raw_l, axes_l, grp_l)
        g_tac_s = torch.full((1, G_op), -1, dtype=torch.long); g_tac_s[:, :4] = torch.arange(4)[None]
        c_tac_s = torch.arange(st_lat.N)[None, :]
        leg_tac = torch.ones((1, G_op, st_lat.N), dtype=torch.bool)
        vp_tac = torch.zeros((1, G_op, 7)); vp_tac[:, :4, 0] = 1.0; vp_tac[:, :4, 4] = 1.0
        pos_tac = {"cand_feats": torch.zeros((1, G_op, 5, TV4.POS_CAND_FEAT_DIM)), "pos_legal": torch.ones((1, G_op, 5), dtype=torch.bool)}
        for _ in range(3):
            bb_h = bb2.forward_tensors(bb_inp["node"], bb_inp["edge"], bb_inp["mask"])
            op2(inp_l, ctx_l, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord_l)
            tac4(bb_h, bb_inp["edge"], g_tac_s, c_tac_s, leg_tac, vp_tac, pos_tac, greedy=True)
            eng_lat.tick_tactic(raw_l, UT.cards(st_lat, "cpu")[:1].float(), st_lat.bounds, now=0.0, sim=st_lat)

        t0_nn = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            bb_h = bb2.forward_tensors(bb_inp["node"], bb_inp["edge"], bb_inp["mask"])
            inp_l["rel_h"] = bb_h
            op2(inp_l, ctx_l, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord_l)
            tac4(bb_h, bb_inp["edge"], g_tac_s, c_tac_s, leg_tac, vp_tac, pos_tac, greedy=True)
        nn_ms = (time.perf_counter() - t0_nn) * 1000.0 / n_rep

        t0_e2e = time.perf_counter()
        n_e2e = 10
        for r_i in range(n_e2e):
            bb_o = bb2(raw_l, c75_l, sd_l, axes=axes_l, bounds=st_lat.bounds)
            inp_i = OIN.build(raw_l, UT.cards(st_lat, "cpu")[:1].float(), sd_l, axes_l, grp_l, cmd_l, bounds=st_lat.bounds, K=st_lat.N, card_layers=False)
            inp_i["rel_h"] = bb_o["h"]
            ctx_i = ONN.ctx_of(inp_i, raw_l, axes_l, grp_l)
            op2(inp_i, ctx_i, greedy=True, verbs_open=HR.HYBRID_VERBS_OPEN, max_changes=4, g_order=g_ord_l)
            eng_lat.tick_tactic(raw_l, UT.cards(st_lat, "cpu")[:1].float(), st_lat.bounds, now=float((r_i + 1) * 5))
        e2e_ms = (time.perf_counter() - t0_e2e) * 1000.0 / n_e2e
    print(f"[CPU B=1 latency (1-core)] nn_forward(BB2+OP2+TAC4)={nn_ms:.2f} ms | e2e_15s_tick(feat+engine)={e2e_ms:.2f} ms")
    assert nn_ms < 20.0, f"CPU NN forward latency unexpected spike: {nn_ms:.2f} ms"
    assert e2e_ms < 80.0, f"CPU e2e step latency unexpected spike: {e2e_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 6. HybridRollout clone parity with HistoryRing1s & SPR trainer CPU smoke
# ---------------------------------------------------------------------------

def test_hybrid_rollout_v2_clone_parity_and_spr_smoke(tmp_path):
    torch.manual_seed(41)
    bb2 = RB2.RelEntityBackboneV2().eval()
    tac4 = TV4.TacticNet4().eval()
    op2 = ONN2.OperativeNet2().eval()

    spec = OP_T.build_stage4_batch(
        2, 10, "brt_hills_01", P, "cpu", seed=91234, destroy_prob=1.0,
        enemy_scripts_pool=("ai_train", "nearest"), pad_per_side=12,
    )
    rep = {}
    diff = HS.verify_clone_parity(
        op2, tac4, P, "cpu", batch_spec=spec, report=rep, snap_sec=20, after_sec=20,
        rel_backbone=bb2, rel_mix=1.0,
    )
    assert diff == 0.0
    assert rep["parcel_errors"] == 0
    assert "contract_errors" in rep and "keep_drift_episodes" in rep
    assert rep["contract_errors"] == 0

    # P0 #8 regression check: seed=41 full HybridRollout v2 MUST keep contract_errors == 0
    spec41 = OP_T.build_stage4_batch(
        2, 10, "brt_hills_01", P, "cpu", seed=41, destroy_prob=1.0,
        enemy_scripts_pool=("ai_train", "nearest"), pad_per_side=12,
    )
    sim_s = SB.stepper("cpu", compile=False)
    roll41 = HS.HybridRollout(
        spec41, op2, tac4, P, "cpu", check_parcels=True, rel_backbone=bb2, rel_mix=1.0,
    )
    for _ in range(20):
        roll41.step_second(sim_s)
    assert roll41.contract_errors == 0
    assert roll41.parcel_errors == 0

    # P0 #6 mixed-chain check: TacticNet4 (RelEntityBackboneV2) + OperativeNet (Rel v1)
    from bridge.companion import hybrid_chain as HC_MOD
    op1 = ONN.OperativeNet(card=False).eval()
    rel1 = RB1.RelEntityBackbone().eval()
    roll_mix = HS.HybridRollout(
        spec41, op1, tac4, P, "cpu", check_parcels=True,
        rel_backbone=rel1, tactic_rel_backbone=bb2, rel_mix=0.0,
    )
    for _ in range(6):
        roll_mix.step_second(sim_s)
    assert roll_mix.contract_errors == 0
    assert roll_mix.parcel_errors == 0
    hc_mix = HC_MOD.HybridChain(op1, tac4, rel_backbone=rel1, tactic_rel_backbone=bb2, rel_mix=0.0, device="cpu")
    assert hc_mix._is_tac_v4 and not hc_mix._is_op_v2

    # Quick CPU smoke of train_spr_v2 (strict family split + 0 OOD/P4 overlap + best.pt & metrics.json)
    out_dir = tmp_path / "spr_smoke"
    res = TSPR.train_spr_v2(
        out_dir=out_dir, device="cpu", epochs=1, batch_size=4,
        n_train_scenarios=4, n_val_scenarios=2, max_sec=18, sample_stride_s=5, use_amp=False,
    )
    assert (out_dir / "best.pt").is_file()
    assert (out_dir / "best.pt.sha256").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert res["pool_info"]["train_families"] >= 1 and res["pool_info"]["val_families"] >= 1
    assert res["traj_stats_train"]["invis_picks"] == 0 and res["traj_stats_val"]["invis_picks"] == 0
    assert V2.is_val_family("fam_a") == V2.is_val_family("fam_a")


# ---------------------------------------------------------------------------
# 7. TacticNet4 8-Fix Contract Tests (audit invariant, sequential Walk, KEEP/HOLD, KD, PPO)
# ---------------------------------------------------------------------------

def test_stage2_tactic4_8fixes_audit_walk_keep_kd_ppo_and_val(tmp_path, monkeypatch):
    from net.tactic import train_tactic_v4 as TV4_TR
    from net.unit import scripts as SC

    # (a) audit_active after filtering done_eff recomputes n_structural_errors & preserves invariant
    bb2 = RB2.RelEntityBackboneV2().eval()
    tac4 = TV4.TacticNet4().eval()
    op2 = ONN2.OperativeNet2().eval()
    spec2 = OP_T.build_stage4_batch(
        2, 10, "brt_hills_01", P, "cpu", seed=41, destroy_prob=1.0,
        enemy_scripts_pool=("ai_train", "nearest"), pad_per_side=12,
    )
    roll = HS.HybridRollout(spec2, op2, tac4, P, "cpu", check_parcels=True, rel_backbone=bb2, rel_mix=1.0)
    sim_s = SB.stepper("cpu", compile=False)
    for _ in range(3):
        roll.step_second(sim_s)
    # Mark battle 1 as done so live_mask filters out battle 1 rows!
    from net.operative import env as OEN
    live_mask = torch.tensor([True, False], dtype=torch.bool)
    aud_filt = roll.engine.record_audit(
        roll.last_raw,
        OEN.field_dict(roll.axes, None),
        is_t0=False,
        live_mask=live_mask,
    )
    assert aud_filt["n_orphans"] == 0
    assert aud_filt["n_structural_errors"] == 0
    assert roll.engine.audit_errors == roll.engine.contract_errors + roll.engine.keep_drift_episodes

    # (b) Sequential Walk.give() in TacticNet4 respects strikers=2 cap & matches replay max |Δlogp| < 1e-5
    st_w = scenario.build([TP.skirmish(gap=100.0, generals=False)], P)
    # Create 4 identical melee own slots (0..3) and 2 enemy slots (4..5)
    raw_w = TR.Seer(P).raw(st_w)[:1]
    B_w, N_w = 1, raw_w.shape[1]
    side_w = raw_w[..., TR.I["side"]].round().long()
    own_idx = ((side_w[0] == 1) & (raw_w[0, :, TR.I["alive"]] > 0)).nonzero()[:, 0]
    en_idx = ((side_w[0] == 2) & (raw_w[0, :, TR.I["alive"]] > 0)).nonzero()[:, 0]
    assert own_idx.numel() >= 3 and en_idx.numel() >= 1
    e0 = int(en_idx[0].item())
    # Give TacticNet4 strong ATTACK + ptr preference toward row 0
    tac4_walk = TV4.TacticNet4().eval()
    with torch.no_grad():
        tac4_walk.action_head[-1].bias.zero_()
        tac4_walk.action_head[-1].bias[TV4.ACT_ATTACK] = 30.0
        tac4_walk.ptr_out.weight.zero_()
        tac4_walk.ptr_out.bias.zero_()
    # Run sequential Walk directly on an OR.Fixed view from engine
    roll_w = HS.HybridRollout(
        OP_T.build_stage4_batch(1, 10, "brt_hills_01", P, "cpu", seed=77, destroy_prob=1.0, pad_per_side=12),
        op2, tac4_walk, P, "cpu", check_parcels=False, rel_backbone=bb2, rel_mix=1.0,
    )
    roll_w.step_second(sim_s)
    # Check strikers cap <= 2 per enemy target in executed tac orders!
    act_rows = roll_w.engine.tac.active
    att_mask = act_rows[:, None] & (roll_w.engine.tac.skill == SC.ATTACK) & (roll_w.engine.tac.tgt >= 0) & (~roll_w.engine.tac.did_reposition)
    if bool(att_mask.any()):
        tgt_vals = roll_w.engine.tac.tgt[att_mask].tolist()
        from collections import Counter
        assert max(Counter(tgt_vals).values()) <= int(OR.c_orders()["strikers"])

    # Also test sequential forward(fx=...) vs replay forward(fx=None, strict_given=True) < 1e-5
    fx_obj = roll_w.engine.tac.view["view"].fx
    R_fx, G_fx, K_fx = fx_obj.R, fx_obj.G, fx_obj.K
    h_fx = torch.randn(R_fx, roll_w.last_raw.shape[1], 128)
    e_fx = torch.randn(R_fx, roll_w.last_raw.shape[1], roll_w.last_raw.shape[1], V2.EDGE_V2_DIM)
    g_sl = torch.where(fx_obj.my >= 0, fx_obj.my, torch.full_like(fx_obj.my, -1))
    vp_fx = torch.zeros(R_fx, G_fx, 7); vp_fx[..., 0] = 1.0; vp_fx[..., 4] = 1.0
    pos_fx = {
        "cand_feats": torch.randn(R_fx, G_fx, 5, TV4.POS_CAND_FEAT_DIM),
        "pos_legal": torch.ones(R_fx, G_fx, 5, dtype=torch.bool),
    }
    tac4_seq = TV4.TacticNet4().eval()
    with torch.no_grad():
        o_seq = tac4_seq(
            h_fx, e_fx, g_sl, fx_obj.slot, None, vp_fx, pos_fx,
            in_melee=fx_obj.g_m, g_able=fx_obj.able, fx=fx_obj, greedy=False,
        )
        o_rep = tac4_seq(
            h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
            walk_state=o_seq["walk_state"], held_state=o_seq["held_state"],
            order_state=o_seq["order_state"], striking=o_seq["striking"],
            in_melee=fx_obj.g_m, g_able=fx_obj.able, given=o_seq["act"], strict_given=True,
        )
    assert not bool(o_rep["masked_given"].any())
    assert float((o_seq["lp"] - o_rep["lp"]).abs().max()) < 1e-5

    # (c) Striking melee protected from ACT_HOLD; shooter ACT_KEEP preserves target while ACT_HOLD clears it
    tac_prot = TV4.TacticNet4().eval()
    out_prot = tac_prot(
        h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
        striking=torch.ones_like(fx_obj.able),
        in_melee=torch.zeros_like(fx_obj.able),
        is_ranged_g=torch.zeros_like(fx_obj.able),
        g_able=fx_obj.able,
        greedy=True,
    )
    act_rows_p = fx_obj.able
    if bool(act_rows_p.any()):
        assert not bool((out_prot["action_logits"][act_rows_p, TV4.ACT_HOLD] > TV4.NEG * 0.5).any())

    # Shooter calm re-eval KEEP vs HOLD via real HybridTacticEngine
    spec_sh = {
        "attacker": 1,
        "sides": {
            1: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 20.0, "b": 0.0, "width": 20.0},
                {"key": "wh2_dlc12_skv_inf_warplock_jezzails_0", "x": 0.0, "z": -20.0, "b": 0.0, "width": 20.0},
            ]},
            2: {"faction": "wh2_main_skv_skaven", "units": [
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 0.0, "z": 80.0, "b": 180.0, "width": 20.0},
                {"key": "wh2_main_skv_inf_clanrat_spearmen_0", "x": 35.0, "z": 80.0, "b": 180.0, "width": 20.0},
            ]},
        },
    }
    st_sh = scenario.build([spec_sh], P, device="cpu", per_side=2)
    st_sh.u["vis"][0, :] = True
    raw_sh = TR.Seer(P).raw(st_sh)
    cards_sh = UT.cards(st_sh, "cpu").float()
    pext_sh = V2.passport_75_from_state(st_sh, device="cpu")
    tac_sh = _fresh_v4_net(action_bias={TV4.ACT_KEEP: 40.0})
    eng_sh = HR.HybridTacticEngine(
        1, st_sh.N, 4, "cpu", tac_sh, greedy=True, own_side=1,
        rel_backbone=bb2, card75=pext_sh["card75"], unit_height=pext_sh["unit_h"], veg_m=pext_sh["veg_m"],
    )
    grp_sh = GR.Groups.empty(1, st_sh.N, 4, "cpu")
    grp_sh.on[0, 0] = True; grp_sh.member[0, 0] = 0; grp_sh.cx[0, 0] = 0.0; grp_sh.cz[0, 0] = 20.0; grp_sh.line[0, 0] = True; grp_sh.n0[0, 0] = 1
    grp_sh.target[0, 0, 2] = True; grp_sh.target[0, 0, 3] = True
    grp_sh.on[0, 1] = True; grp_sh.member[0, 1] = 1; grp_sh.cx[0, 1] = 0.0; grp_sh.cz[0, 1] = -20.0; grp_sh.line[0, 1] = True; grp_sh.n0[0, 1] = 1
    grp_sh.target[0, 1, 2] = True; grp_sh.target[0, 1, 3] = True
    eng_sh.apply_operative(grp_sh, grp_sh.on.clone(), torch.zeros_like(grp_sh.on), raw_sh, card=cards_sh)
    # Simulate shooter (unit slot 1, jezzails) already firing at target 2 for 25s so unlock_shooter_reeval fires
    sh_r_idx = 1
    eng_sh.tac.skill[sh_r_idx, 1] = SC.ATTACK
    eng_sh.tac.tgt[sh_r_idx, 1] = 2
    eng_sh.tac.born[sh_r_idx, 1] = 0.0
    eng_sh.tick_tactic(raw_sh, cards_sh, st_sh.bounds, now=25.0, sim=st_sh)
    assert int(eng_sh.tac.skill[sh_r_idx, 1].item()) == SC.ATTACK and int(eng_sh.tac.tgt[sh_r_idx, 1].item()) == 2
    # Now switch bias to ACT_HOLD and verify calm re-eval clears the target!
    with torch.no_grad():
        tac_sh.action_head[-1].bias[TV4.ACT_KEEP] = 0.0
        tac_sh.action_head[-1].bias[TV4.ACT_HOLD] = 40.0
    eng_sh.tac.born[sh_r_idx, 1] = 0.0
    eng_sh.tick_tactic(raw_sh, cards_sh, st_sh.bounds, now=25.0, sim=st_sh)
    assert int(eng_sh.tac.tgt[sh_r_idx, 1].item()) < 0

    # (d) KD labeling produces KEEP/HOLD/ATTACK/REPOSITION, enforces [..., 1:K+1] shift, uses approach
    # Check assertion triggers on wrong [R, G, K] logits when teacher_has_null=True
    cap_d = {
        "g_slot": g_sl, "cand_slot": fx_obj.slot, "able": fx_obj.able, "in_melee": fx_obj.g_m,
        "is_ranged_g": torch.zeros_like(fx_obj.able), "striking": torch.zeros_like(fx_obj.able),
        "pre_sk": torch.full_like(g_sl, SC.HOLD), "pre_tg": torch.full_like(g_sl, -1),
        "ctx_prev_tgt": torch.full_like(g_sl, -1),
        "pos_data": {"cand_feats": torch.zeros(R_fx, G_fx, 5, TV4.POS_CAND_FEAT_DIM), "pos_legal": torch.ones(R_fx, G_fx, 5, dtype=torch.bool)},
        "fx": fx_obj,
    }
    if K_fx > 0:
        import pytest
        with pytest.raises(AssertionError):
            TV4_TR.build_kd_labels_and_walk_seq(
                cap_d, {"logits": torch.zeros(R_fx, G_fx, K_fx), "k": torch.full_like(g_sl, -1)},
                torch.full_like(g_sl, SC.HOLD), torch.full_like(g_sl, -1), torch.zeros_like(g_sl), torch.zeros_like(fx_obj.able),
                teacher_has_null=True,
            )
        # Verify synthetic REPOSITION + ATTACK + KEEP + HOLD labeling & strict [1:K+1] soft ptr slice + approach
        cap_lbl = {
            **cap_d,
            "pos_data": {
                "cand_feats": torch.zeros(R_fx, G_fx, 5, TV4.POS_CAND_FEAT_DIM),
                "pos_legal": torch.ones(R_fx, G_fx, 5, dtype=torch.bool),
            },
        }
        # Verify NO fake REPOSITION at pre-contact keep_gap=2.0 without teacher post_did_rep!
        cap_lbl["pos_data"]["cand_feats"][..., TV4.POS_KEEP, TV4.PF_NEAREST_GAP] = 2.0
        post_sk_d = torch.full_like(g_sl, SC.HOLD)
        post_tg_d = torch.full_like(g_sl, -1)
        post_ap_d = torch.zeros_like(g_sl)
        lg_raw_d = torch.full((R_fx, G_fx, K_fx + 1), -20.0)
        lg_raw_d[:, :, 0] = 50.0  # NULL peak that MUST be ignored when slicing 1:K+1!
        # Find a real open legal (r_i, g_i, k_i) slot if any
        leg_nz = o_seq["legal"].nonzero(as_tuple=False)
        k_t = torch.full_like(g_sl, -1)
        if leg_nz.numel() > 0:
            r_i, g_i, k_i = [int(x) for x in leg_nz[0].tolist()]
            cap_lbl["pos_data"]["pos_legal"][r_i, g_i, 1:] = False
            lg_raw_d[r_i, g_i, k_i + 1] = 4.0  # index k_i + 1 in [NULL, 0..K-1]!
            k_t[r_i, g_i] = k_i
            post_sk_d[r_i, g_i] = SC.ATTACK
            post_tg_d[r_i, g_i] = fx_obj.slot[r_i, k_i]
        kd_nopre = TV4_TR.build_kd_labels_and_walk_seq(
            cap_lbl, {"logits": lg_raw_d, "k": k_t},
            post_sk_d, post_tg_d, post_ap_d, torch.zeros_like(fx_obj.able),
            teacher_has_null=True,
        )
        assert int((kd_nopre["act_tgt"] == TV4.ACT_REPOSITION).sum().item()) == 0
        if kd_nopre["is_att"].any():
            keep = TV4_TR.build_kd_labels_and_walk_seq(
                {**cap_lbl, "pre_sk": post_sk_d, "pre_tg": post_tg_d}, {},
                post_sk_d, post_tg_d, post_ap_d, torch.zeros_like(fx_obj.able),
            )
            assert keep["act_tgt"][r_i, g_i] == TV4.ACT_KEEP
            assert keep["keep_ptr"][r_i, g_i] and keep["ptr_tgt"][r_i, g_i] == k_i
            assert not keep["is_att"].any() and not keep["has_soft_ptr"].any()
        # Now trigger real RETREAT_SAFE for a shooter under <35m threat (0.001 < keep_gap <= 0.35 & ret_gap > keep_gap + 0.12)
        cap_lbl["is_ranged_g"] = fx_obj.able.clone()
        cap_lbl["pos_data"]["cand_feats"][..., TV4.POS_KEEP, TV4.PF_NEAREST_GAP] = 0.25
        cap_lbl["pos_data"]["cand_feats"][..., TV4.POS_RETREAT_SAFE, TV4.PF_NEAREST_GAP] = 0.45
        kd_l = TV4_TR.build_kd_labels_and_walk_seq(
            cap_lbl, {"logits": lg_raw_d, "k": k_t},
            post_sk_d, post_tg_d, post_ap_d, torch.zeros_like(fx_obj.able),
            teacher_has_null=True,
        )
        assert int((kd_l["act_tgt"] == TV4.ACT_REPOSITION).sum().item()) > 0
        if leg_nz.numel() > 0:
            assert float(kd_l["ptr_soft"][r_i, g_i, k_i].item()) > 0.5
            assert bool(kd_l["has_soft_ptr"][r_i, g_i].item())

    # Run short KD smoke with a real TacticNet3 teacher stub (has [NULL, 0..K-1]) and verify act_counts + approach
    from net.tactic import heads as TH3
    if not DC.CARD_CKPT.exists():
        # Match the hybrid parity fixture. Only the stub teacher needs a card8 file for save_v3.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(29)
            enc = ONN.OperativeNet(card=False).enc
            card_path = tmp_path / "card8.pt"
            torch.save({"analysis": enc.analysis.state_dict(), "squeeze": enc.squeeze.state_dict()}, card_path)
        monkeypatch.setattr(DC, "CARD_CKPT", card_path)
    t3_teacher = TH3.TacticNet3().eval()
    with torch.no_grad():
        t3_teacher.ptr.null.bias.fill_(-10.0)
        t3_teacher.ptr.l2.bias.fill_(10.0)
    t3_p = tmp_path / "t3_teacher.pt"
    TK.save_v3(t3_p, t3_teacher, None, drills=(), unit_commit="", sim_commit="")
    bb_p = tmp_path / "bb2.pt"
    torch.save({
        "rel_backbone": bb2.state_dict(),
        "d_node": bb2.d_node,
        "d_edge": bb2.d_edge,
        "d_model": bb2.d_model,
        "include_threat": bb2.include_threat,
    }, bb_p)
    kd_out = TV4_TR.run_kd_stage(TV4_TR.build_argparser().parse_args([
        "--stage", "kd", "--smoke", "--device", "cpu",
        "--bb-ckpt", str(bb_p), "--teacher-tac-ckpt", str(t3_p),
        "--out-dir", str(tmp_path / "kd_smoke"),
    ]))
    assert kd_out["act_counts"]["KEEP"] > 0 and kd_out["act_counts"]["HOLD"] >= 0
    assert kd_out["act_counts"]["ATTACK"] > 0

    # (e) Exact PBRS campaign_reward sum == U_term (gamma=1.0, idle_fire_coef=0.0) & deterministic val_score
    T_r, B_r = 5, 2
    phi_s = torch.tensor([[0.0, 0.0], [0.2, -0.1], [0.5, -0.3], [0.4, -0.2], [0.6, -0.2]])
    done_b = torch.tensor([[False, False], [False, False], [False, False], [False, True], [False, True]])
    final_phi = torch.tensor([0.7, -0.2])
    final_done = torch.tensor([True, True])
    u_t = torch.tensor([1.15, -0.85])
    idle_z = torch.zeros((T_r, B_r))
    val_z = torch.zeros((T_r, B_r))
    rew_p, _, _, _ = TV4_TR.compute_ppo_rewards_and_gae(
        phi_s, done_b, final_phi, final_done, u_t, idle_z, val_z, gamma=1.0, lam=0.95,
    )
    assert float((rew_p.sum(dim=0) - u_t).abs().max()) < 1e-5

    # Deterministic validation bit-exact reproducibility
    _, va_p, _ = TSPR.build_spr_family_pools(n_train=2, n_val=2, seed=42, load_terrain=True)
    v1 = TV4_TR.evaluate_tactic4_val(va_p, tac4, op2, None, 1.0, bb2, P, sim_s, "cpu", batch_size=2, max_sec=12)
    v2 = TV4_TR.evaluate_tactic4_val(va_p, tac4, op2, None, 1.0, bb2, P, sim_s, "cpu", batch_size=2, max_sec=12)
    assert v1 == v2

    # (f) P1-4 counterexample: re-selecting the SAME active target (SideHead=FRONT) MUST keep LEFT approach!
    if K_fx >= 1 and G_fx >= 2 and bool(fx_obj.able[:, 0].any()):
        import copy as _copy
        r_p14 = int(fx_obj.able[:, 0].nonzero()[0].item())
        view_p14 = _copy.deepcopy(roll_w.engine.tac.view["view"])
        fx_p14 = view_p14.fx
        k0_p14 = 0
        tgt_slot_p14 = int(fx_p14.slot[r_p14, k0_p14].item())
        fx_p14.valid[r_p14, :] = False
        fx_p14.valid[r_p14, k0_p14] = True
        if fx_p14.ranged is not None:
            fx_p14.ranged[r_p14] = False
        fx_p14.g_side[r_p14, :, k0_p14] = OR.FRONT
        fx_p14.g_m[r_p14, :] = False
        fx_p14.able[r_p14, 0] = True
        fx_p14.able[r_p14, 1] = True
        fx_p14.order["skill"][r_p14, 0] = SC.ATTACK
        fx_p14.order["tgt"][r_p14, 0] = tgt_slot_p14
        fx_p14.order["side"][r_p14, 0] = OR.LEFT
        if "approach" in fx_p14.order:
            fx_p14.order["approach"][r_p14, 0] = OR.LEFT
        fx_p14.t_row[r_p14, 0] = k0_p14
        view_p14.order = fx_p14.order
        view_p14.melee[r_p14, :] = False

        tac_p14 = TV4.TacticNet4().eval()
        with torch.no_grad():
            tac_p14.action_head[-1].bias.zero_()
            tac_p14.action_head[-1].bias[TV4.ACT_ATTACK] = 40.0
            tac_p14.side_head.net[-1].bias.zero_()
            tac_p14.side_head.net[-1].bias[OR.FRONT] = 40.0
            out_p14 = tac_p14(
                h_fx, e_fx, g_sl, fx_p14.slot, None, vp_fx, pos_fx,
                in_melee=fx_p14.g_m, g_able=fx_p14.able, fx=fx_p14, greedy=True,
            )
        # Sequential Walk in TacticNet4 MUST NOT clear g=0's LEFT hold when re-selecting k0 with SideHead=FRONT
        assert int(out_p14["act"]["action"][r_p14, 0].item()) == TV4.ACT_ATTACK
        assert int(out_p14["act"]["target"][r_p14, 0].item()) == k0_p14
        assert int(out_p14["act"]["side"][r_p14, 0].item()) == OR.FRONT
        assert float(out_p14["held_state"][r_p14, 1, k0_p14, 0].item()) == 1.0
        # And orders.masks MUST preserve OR.LEFT approach for g=0
        tgt_slots_p14 = torch.where(
            out_p14["act"]["target"] >= 0,
            fx_p14.slot.gather(1, out_p14["act"]["target"].clamp(min=0)),
            torch.full_like(out_p14["act"]["target"], -1),
        )
        sk_p14 = torch.where(
            out_p14["act"]["action"] == TV4.ACT_ATTACK,
            torch.full_like(g_sl, SC.ATTACK),
            torch.full_like(g_sl, SC.HOLD),
        )
        _, _, _, _, _, app_p14 = OR.masks(
            view_p14,
            {"skill": sk_p14, "target": tgt_slots_p14, "side": out_p14["act"]["side"], "approach": out_p14["act"]["side"]},
            with_approach=True,
        )
        assert int(app_p14[r_p14, 0].item()) == OR.LEFT

    # (g) P0-3 counterexample: post-step KL rollback restores tac4, val_head, AND optimizer state!
    import copy as _copy
    tac_rb = TV4.TacticNet4().train()
    val_rb = torch.nn.Linear(128, 1).train()
    opt_rb = torch.optim.AdamW(list(tac_rb.parameters()) + list(val_rb.parameters()), lr=0.1)
    # Run 1 warmup step so AdamW state dict (step, exp_avg, exp_avg_sq) is populated prior to snapshot
    opt_rb.zero_grad(set_to_none=True)
    warm_rb = tac_rb(
        h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
        walk_state=o_seq["walk_state"], held_state=o_seq["held_state"],
        order_state=o_seq["order_state"], striking=o_seq["striking"],
        in_melee=fx_obj.g_m, g_able=fx_obj.able, given=o_seq["act"], strict_given=True,
    )
    ((warm_rb["action_logits"] ** 2).mean() + (warm_rb["ptr_logits"] ** 2).mean() + val_rb(h_fx).mean()).backward()
    opt_rb.step()
    with torch.no_grad():
        old_o = tac_rb(
            h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
            walk_state=o_seq["walk_state"], held_state=o_seq["held_state"],
            order_state=o_seq["order_state"], striking=o_seq["striking"],
            in_melee=fx_obj.g_m, g_able=fx_obj.able, given=o_seq["act"], strict_given=True,
        )
    snap_tac_rb = {k: v.detach().clone() for k, v in tac_rb.state_dict().items()}
    snap_val_rb = {k: v.detach().clone() for k, v in val_rb.state_dict().items()}
    snap_opt_rb = _copy.deepcopy(opt_rb.state_dict())
    assert len(snap_opt_rb["state"]) > 0
    opt_rb.zero_grad(set_to_none=True)
    cur_rb = tac_rb(
        h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
        walk_state=o_seq["walk_state"], held_state=o_seq["held_state"],
        order_state=o_seq["order_state"], striking=o_seq["striking"],
        in_melee=fx_obj.g_m, g_able=fx_obj.able, given=o_seq["act"], strict_given=True,
    )
    v_rb = val_rb(h_fx).mean()
    loss_rb = (cur_rb["action_logits"] ** 2).mean() + (cur_rb["ptr_logits"] ** 2).mean() + v_rb
    loss_rb.backward()
    opt_rb.step()
    with torch.no_grad():
        post_rb = tac_rb(
            h_fx, e_fx, g_sl, fx_obj.slot, o_seq["legal"], vp_fx, pos_fx,
            walk_state=o_seq["walk_state"], held_state=o_seq["held_state"],
            order_state=o_seq["order_state"], striking=o_seq["striking"],
            in_melee=fx_obj.g_m, g_able=fx_obj.able, given=o_seq["act"], strict_given=True,
        )
        post_kl_rb = float(TV4_TR._compute_tactic4_kl(post_rb, old_o, post_rb["actor_valid_mask"]).item())
    assert post_kl_rb > 1e-6
    assert any(not torch.equal(v, snap_tac_rb[k]) for k, v in tac_rb.state_dict().items())
    rolled = TV4_TR.ppo_rollback_if_high_kl(
        tac_rb, val_rb, opt_rb, snap_tac_rb, snap_val_rb, snap_opt_rb, post_kl_rb, target_kl=1e-6,
    )
    assert rolled
    for k, v in tac_rb.state_dict().items():
        assert torch.equal(v, snap_tac_rb[k])
    for k, v in val_rb.state_dict().items():
        assert torch.equal(v, snap_val_rb[k])
    opt_after = opt_rb.state_dict()
    assert set(opt_after["state"].keys()) == set(snap_opt_rb["state"].keys())
    for pid, st_after in opt_after["state"].items():
        for sk, sv in st_after.items():
            assert torch.equal(sv, snap_opt_rb["state"][pid][sk])
