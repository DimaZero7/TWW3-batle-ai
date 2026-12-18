"""P3 regressions for the deployment geometry and TacticNet4 candidate features."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from bridge.companion import deploy as DEP
from net.common import formation as FM
from net.operative.nav import NavMap
from net.tactic import net_v4 as T, raw as TR
from sim import geometry, params


def test_hidden_slot_zero_cannot_create_a_melee_screen():
    raw = torch.zeros(3, 3, len(TR.RAW))
    I = TR.I
    raw[..., I["side"]] = torch.tensor([2, 1, 1])
    raw[..., I["alive"]] = 1
    raw[..., I["vis"]] = 1
    raw[:2, 0, I["vis"]] = 0
    raw[:, 0, I["z"]] = torch.tensor([100., -100., 100.])
    raw[:, 1, I["z"]] = 20.
    out = T.compute_pos_candidates_and_features(
        raw, torch.zeros(3, 3, 75), torch.ones(3), torch.full((3, 1), 2), torch.zeros(3)
    )
    feats = out["cand_feats"]
    assert torch.equal(feats[0], feats[1])
    assert not feats[:2, ..., T.PF_ALLY_BETWEEN].any()
    assert feats[2, 0, T.POS_KEEP, T.PF_ALLY_BETWEEN] == 1


def test_nav_queries_with_rotated_translated_place():
    # The same map position and bearing in two distinct battle frames.
    raw = torch.zeros(2, 1, len(TR.RAW))
    I = TR.I
    raw[..., I["side"]] = raw[..., I["alive"]] = raw[..., I["ammo"]] = 1
    raw[..., I["terr"]] = -1
    raw[1, 0, I["x"]], raw[1, 0, I["z"]], raw[1, 0, I["b"]] = 200., 300., -90.
    raw[1, 0, I["tpx"]], raw[1, 0, I["tpz"]], raw[1, 0, I["tpr"]] = -300., 200., 90.
    card = torch.zeros(2, 1, 75)
    card[..., T.SG.CAST_MISSILE_COL] = 1
    slots = torch.zeros(2, 1, dtype=torch.long)

    def blocked(x, z, **kwargs):
        torch.testing.assert_close(x[0], x[1], atol=5e-5, rtol=0.)
        torch.testing.assert_close(z[0], z[1], atol=5e-5, rtol=0.)
        return (x < -1.) | ((z + 25.).abs() < 1.)

    nav = SimpleNamespace(has_terrain=True, blocked_mask_torch=blocked, _h_arr=True,
                          height_at_torch=lambda x, z: (x - z) / 10.,
                          ground_class_torch=lambda x, z: (z > 5.).long())
    out = T.compute_pos_candidates_and_features(
        raw, card, torch.ones(2), slots, raw[..., I["b"]], bounds=120., nav_list=[nav, nav]
    )
    for key in ("pos_legal", "cand_feats"):
        torch.testing.assert_close(out[key][0], out[key][1], atol=1e-5, rtol=0.)
    assert out["pos_legal"][:, 0, T.POS_FLANK_RIGHT].all()
    assert not out["pos_legal"][:, 0, T.POS_FLANK_LEFT].any()
    assert T.compute_side_passable(raw, slots, [nav, nav], bounds=120.).tolist() == [[[False, True]]] * 2


def test_single_unit_can_nudge_off_blocked_ground():
    strat = DEP.StrategistS3.__new__(DEP.StrategistS3)
    strat.P, strat.device = params.load(), "cpu"
    strat.seer = SimpleNamespace(tactic=SimpleNamespace(card=None))
    zone = dict(x=0., z=0., front=240., depth=200., b=0.)
    unit = dict(n="own_u_01", key="wh_main_emp_inf_swordsmen", side=1, ow=30., x=0., z=0., b=0.)
    laid = dict(units=[unit])
    x, z, *_ = strat._layout_points(zone, zone, laid)[unit["n"]]
    # Whole-formation shifts are multiples of 20m. Only the individual 10m nudge fits.
    nav = SimpleNamespace(has_terrain=True, height_at=lambda *_: 0.,
                          is_blocked_pt=lambda *args, **kw: False,
                          obstacle_candidates=lambda *args, **kw: np.empty((0, 2)),
                          formation_blocked=lambda px, pz, *dims: math.hypot(px - x - 10., pz - z) > 0.1)
    places = strat._layout_points(zone, zone, laid, nav_map=nav)
    assert places[unit["n"]][:2] == pytest.approx((x + 10., z))


def test_formation_grid_edges_rotation_and_deployment_clearance():
    mask = np.zeros((101, 101), dtype=np.uint8)
    nav = NavMap((mask, -100., -100., 2.))
    mask[53, 50] = 1  # [0,2] x [6,8], at the forward teleport edge
    assert not nav.is_blocked_pt(0., 0., r_m=0., margin=0.)
    assert nav.formation_blocked(0., 0., 0., 4., 12.)
    assert not nav.formation_blocked(0., 0., 90., 4., 12.)
    mask.fill(0)
    mask[53, 53] = 1
    assert nav.formation_blocked(0., 0., 45., 2., 18.)
    assert not nav.formation_blocked(0., 0., -45., 2., 18.)

    strat = DEP.StrategistS3.__new__(DEP.StrategistS3)
    strat.P, strat.device = params.load(), "cpu"
    zone = dict(x=0., z=0., front=180., depth=160., b=0.)
    units = [dict(n=f"own_u_{i}", key="wh_main_emp_inf_swordsmen", side=1, ow=30.,
                  x=0., z=0., b=0.) for i in range(2)]
    places = {u["n"]: (31. * i, 0., 0., 30.) for i, u in enumerate(units)}
    mask.fill(0)
    mask[50, 44] = 1  # obstruct the left formation away from its centre
    sent, errors = strat._checked_teleports(dict(units=units), places, zone, nav)
    assert not errors
    assert places["own_u_0"][:2] != (0., 0.)
    for name, (x, z, b, w) in places.items():
        assert (b, w) == (0., 30.)
        depth = 2 * math.dist((x, z), sent[name])
        assert not nav.formation_blocked(x, z, b, w, depth)
    a, b = places.values()
    assert abs(a[0] - b[0]) >= 30 + FM.BOX_GAP_M or abs(a[1] - b[1]) >= depth + FM.BOX_GAP_M
    # An over-wide formation cannot be repaired by translation alone.
    compact = places.copy()
    strat._layout_points = lambda *args, **kwargs: compact.copy()
    places["own_u_0"] = (*places["own_u_0"][:3], 300.)
    sent, trigger = strat._validated_deploy(dict(units=units), places, zone, nav)
    assert trigger > 0 and places == compact and sent.keys() == compact.keys()

    mask.fill(1)
    assert strat._checked_teleports(dict(units=units), places, zone, nav)[1] > 0
    with pytest.raises(RuntimeError, match="Deployment rejected"):
        strat._validated_deploy(dict(units=units), places, zone, nav)


def test_candidate_occupancy_excludes_self_dead_and_enemies():
    # Source slot 2, another ally in slot 0, visible and hidden enemies in slots 1 and 3.
    raw = torch.zeros(4, 4, len(TR.RAW))
    I = TR.I
    raw[..., I["side"]] = torch.tensor([1, 2, 1, 2])
    raw[..., I["alive"]] = 1
    raw[..., I["vis"]] = torch.tensor([1, 1, 1, 0])
    raw[:, 0, I["x"]] = torch.tensor([1.3, 18., 18.1, -45.])
    raw[0, 0, I["alive"]] = 0
    card = torch.zeros(4, 4, 75)
    slots = torch.tensor([[2, -1]]).expand(4, -1)

    def occupancy(angle):
        out = T.compute_pos_candidates_and_features(
            raw, card, torch.ones(4, dtype=torch.long), slots, torch.full((4,), angle)
        )
        assert out["cand_feats"].shape == (4, 2, 5, 10)
        return out["cand_feats"][..., T.PF_TAKEN_CONFLICT]

    before = occupancy(0.)
    assert before[:, 0, T.POS_KEEP].tolist() == [0, 1, 0, 0]
    assert before[:, 0, T.POS_FLANK_LEFT].tolist() == [0, 0, 0, 1]
    assert not before[:, 1].any()
    raw[:, 3, I["x"]] = -45.
    assert torch.equal(occupancy(0.), before)
    raw[..., I["z"]] = 100. - raw[..., I["x"]]
    raw[..., I["x"]] = -27.
    assert torch.equal(occupancy(90.), before)
    raw[0, 0, I["alive"]] = 1
    assert occupancy(90.)[0, 0, T.POS_KEEP] == 1


def test_deep_shooter_rows_and_residual_pair_repair():
    p = params.load()
    strat = DEP.StrategistS3.__new__(DEP.StrategistS3)
    strat.P, strat.device = p, "cpu"
    strat.seer = SimpleNamespace(tactic=SimpleNamespace(card=None))
    zone = dict(x=90., z=200., front=230., depth=190., b=31.)
    units = [dict(n=f"own_u_{i:02}", key="wh_main_emp_inf_crossbowmen", side=1, ow=8.,
                  x=90., z=200., b=31.) for i in range(10)]
    units.insert(1, dict(units[0], side=2, n="enemy_u_01"))
    laid = dict(units=units)
    places = strat._layout_points(zone, zone, laid)
    st, _, _ = DEP.state_with(laid, places, p)
    _, depth = geometry.dims(st.u, p.sim["formation"]["spacing_m"])
    assert depth[0, 0] > 25.2
    step = math.dist(places["own_u_00"][:2], places["own_u_05"][:2])
    assert step >= float(depth[0, 0]) + FM.BOX_GAP_M - 1e-5
    orig = places.copy()
    assert strat._checked_teleports(laid, places, zone, None)[1] == 0
    assert orig == places

    # A late terrain shift puts two units on the same centre at different bearings.
    a, b = list(places)[:2]
    places[b] = (*places[a][:2], places[b][2] + 15., places[b][3])
    bad = places.copy()
    sent, errors = strat._checked_teleports(laid, places, zone, None)
    assert not errors
    assert {n for n in places if places[n] != bad[n]} == {b}
    assert math.isclose(math.dist(sent[b], places[b][:2]), float(depth[0, 1]) / 2, abs_tol=1e-4)

    from net.strategist.train_hybrid_strat_grpo import _deploy_for_action
    strat._layout_points = lambda *args, **kwargs: bad.copy()
    own = [u for u in units if u["side"] == 1]
    start = dict(u1=own, u2=[], attacker=1, own_fac="emp", en_fac="skv")
    ctx = dict(plan_names=["ASSAULT"], eff_task="destroy", fd=dict(centre=zone),
               own_all_units=own, enemy_all_units=[], mz=zone, laid=laid, anc=None, G=None)
    army, _ = _deploy_for_action(strat, start, ctx, 0, None)
    sim_b = next(u for u in army["sides"][1]["units"] if u["n"] == b)
    assert (sim_b["x"], sim_b["z"]) == tuple(round(v, 2) for v in places[b][:2])


def test_clearance_projects_both_rotated_formations():
    items = [dict(w=28., front=27., depth=26., s=0., f=0., db=20.),
             dict(w=26., front=24., depth=25., s=0., f=-22., db=-13.)]
    FM._resolve_overlaps_local(items, max_half_s=20.)
    a, b = math.radians(20), math.radians(13)
    expected = (27 * math.sin(a) + 26 * math.cos(a) + 24 * math.sin(b) + 25 * math.cos(b)) / 2
    assert math.isclose(-items[1]["f"], expected + FM.BOX_GAP_M)
