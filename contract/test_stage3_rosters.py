"""Generic deploy sees the same enemy composition in sim, JSON evaluation and bridge."""
import json

from net.strategist.features import DeployUnit, scenario_rosters, visible_enemies


def test_observable_deployment_rosters():
    # Match bridge/lua/apps/bridge/services.lua:507: pre-battle roster composition is visible
    # by default (omitted vis/v -> included with x=0, z=0); explicit False/0 excludes it.
    enemies = [{"key": "omitted", "x": 4, "z": 9}, {"vis": 0, "v": True}, {"v": False},
               {"key": "hidden_vis", "vis": False, "v": True},
               {"key": "a", "v": 1, "z": 7}, {"key": "b", "vis": True, "v": False, "width": 4}]
    sides = {1: {"units": [dict(key="line", x=1, z=2, width=3), dict(key="lord", general=True, x=4, z=5)]},
             2: {"units": enemies}}
    own, visible = scenario_rosters(sides)
    assert own == [DeployUnit(0, "lord", (4, 5)), DeployUnit(1, "line", (1, 2), 3)]
    assert visible == [
        DeployUnit(0, "omitted", (0., 0.)),
        DeployUnit(4, "a", (0., 0.)),
        DeployUnit(5, "b", (0., 0.)),
    ]
    assert scenario_rosters(json.loads(json.dumps(sides))) == (own, visible)
    assert visible_enemies(iter(enemies)) == visible
