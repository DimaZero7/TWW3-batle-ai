"""The arena's battle file for recording training data (sim/config/arena.json -> scenarios/nn_arena.xml).

Side 1 (alliance 0, ours) stands west of the map's centre facing east, side 2
(alliance 1, the game's AI) east facing west; their fronts (forward 0) are gap_m
apart. Which side defends is set by the alliance that wins on timeout (the game's
AI then defends; game, 28.09.2026).

The default arena (sim/config/arena.json) puts the same army on both sides. A named
arena from config/nn/arenas.json takes the map from it and gives each side its own
army: "sides": {"own": {"faction", "units"}, "enemy": {...}} (measurements, 30.09.2026).

A unit with "special_abilities": [keys] gets exactly these abilities in the battle (the battle file's
<unit_capabilities>, as the game's own benchmarks give their mages a set of spells): the list replaces
the unit's default abilities, so its innate ones (its passport's "abilities": the database's
land_units_to_unit_abilites_junctions) are written into it too. A unit without the field keeps the
game's defaults (no <unit_capabilities>). Only the probes set it for now (the magic probe's mages).

A battle whose deployment the strategist does (tools.build nn-arena --deploy strategist) sets arena["deploy_zone"] =
{front, depth, gap}: each side's deployment area is then a front x depth rectangle (the battle file's <width> across the
side's facing, <height> along it) whose front edge is gap / 2 from the map's centre - the strategist's cases' zones
(config/nn/strategist.json cases.zone_m, gap_m). Without it the areas are as before (deployment_m square). zones(arena)
gives both areas in the strategist's format (net/strategist/zones.py: x, z, b, front, depth), from the same numbers
the battle file is written with.

    python -m sim.arena            # write scenarios/nn_arena.xml
    python -m sim.arena pair_spear_v_slave
"""
import json
import math
from xml.sax.saxutils import escape

from sim import CONFIG, DATA, ROOT

ARENA = CONFIG / "arena.json"
ARENAS = CONFIG / "arenas.json"
SCENARIO = ROOT / "bridge" / "scenarios" / "nn_arena.xml"   # the bridge's battle file
SIDES = ("own", "enemy")
DEFAULT = "arena"
# What a named arena may not set: the map and its zones stay those of sim/config/arena.json.
BASE_ONLY = ("map", "catchment", "environment", "deployment_m")
# Unit passports with the innate abilities (the training pool's file wins over the probes' one).
PASSPORTS = (CONFIG / "units.json", DATA / "probe-units.json")


def load_arena(name=None, path=None, arenas_path=None):
    """The arena by name: 'arena' (default) is sim/config/arena.json, any other a named arena
    from config/nn/arenas.json over it (its own gap, defend radius and armies)."""
    base = json.loads((path or ARENA).read_text(encoding="utf-8"))
    name = name or DEFAULT
    if name == DEFAULT:
        return dict(base, name=DEFAULT)
    named = json.loads((arenas_path or ARENAS).read_text(encoding="utf-8"))["arenas"]
    if name not in named:
        raise KeyError(f"no arena {name!r} in {(arenas_path or ARENAS).name}: {', '.join(sorted(named))}")
    own = named[name]
    assert not set(own) & set(BASE_ONLY), f"{name}: the map is set in arena.json"
    assert "sides" in own, f"{name}: a named arena sets its sides"
    merged = {k: v for k, v in base.items() if k not in ("faction", "units", "description")}
    merged.update(own, name=name)
    return merged


def armies(arena):
    """{side: {"faction", "units"}}: the arena's own sides, or the same army on both."""
    if "sides" in arena:
        out = {side: arena["sides"][side] for side in SIDES}
    else:
        out = {side: {"faction": arena["faction"], "units": arena["units"]} for side in SIDES}
    for side, army in out.items():
        slots = [u["slot"] for u in army["units"]]
        assert army["units"] and len(slots) == len(set(slots)), f"{side}: slots must be unique and present"
        assert sum(bool(u.get("general")) for u in army["units"]) <= 1, f"{side}: one general at most"
    return out


def frame(side, gap_m, flip=False):
    """(anchor x, anchor z, forward unit vector, right unit vector, orientation radians) of a side."""
    on_west = (side == "own") ^ bool(flip)
    if on_west:
        return -gap_m / 2, 0.0, (1.0, 0.0), (0.0, -1.0), math.pi / 2
    return gap_m / 2, 0.0, (-1.0, 0.0), (0.0, 1.0), 3 * math.pi / 2


def innate_abilities(key, paths=PASSPORTS):
    """The unit's own abilities (its passport's "abilities"), or None when no passport has it."""
    for path in paths:
        if path.exists():
            units = json.loads(path.read_text(encoding="utf-8"))["units"]
            if key in units:
                return list(units[key].get("abilities") or [])
    return None


def capabilities(unit, paths=PASSPORTS):
    """The abilities a unit is given in the battle file: None (the game's defaults) without
    "special_abilities", else its innate abilities and the listed ones (once each, in that order).
    A unit with the field and no passport is refused: its innate abilities would be lost."""
    listed = unit.get("special_abilities")
    if listed is None:
        return None
    innate = innate_abilities(unit["key"], paths)
    if innate is None:
        raise KeyError(f"{unit['key']}: special_abilities without a passport (innate abilities unknown)")
    out = []
    for k in innate + list(listed):
        assert k and not any(c.isspace() for c in k), f"bad ability key {k!r}"
        if k not in out:
            out.append(k)
    return out


def capabilities_xml(keys):
    """The <unit_capabilities> block of a unit ('' for None: the defaults)."""
    if keys is None:
        return ""
    rows = "".join(f"          <special_ability>{escape(k)}</special_ability>\n" for k in keys)
    return f"        <unit_capabilities>\n{rows}        </unit_capabilities>\n"


def placements(arena):
    """{side: [{script_name, slot, key, men, general, x, z, bearing_deg, width, abilities}]}
    (abilities: capabilities(), None for the game's defaults)."""
    out = {}
    sides = armies(arena)
    flip = bool(arena.get("flip_sides"))
    for side in SIDES:
        ax, az, fwd, right, orient = frame(side, arena["gap_m"], flip=flip)
        rows = []
        for u in sides[side]["units"]:
            x = ax + fwd[0] * u["forward"] + right[0] * u["lateral"]
            z = az + fwd[1] * u["forward"] + right[1] * u["lateral"]
            rows.append({"script_name": f"{side}_{u['slot']}", "slot": u["slot"], "key": u["key"], "men": u["men"],
                         "general": bool(u.get("general")), "x": round(x, 1), "z": round(z, 1),
                         "bearing_deg": round(math.degrees(orient)) % 360, "width": u["width"],
                         "abilities": capabilities(u)})
        out[side] = rows
    return out


UNIT = """      <unit num_soldiers="{men}" script_name="{script_name}">
        <unit_type type="{key}"/>
        <position x="{x}" y="{z}"/><orientation radians="{orient:.4f}"/><width metres="{width}"/>
{caps}        <unit_experience level="0"/>
{general}      </unit>
"""

ALLIANCE = """  <alliance id="{index}">
    <army>
      <faction>{faction}</faction>
      <deployment_area>
        <centre x="{cx}" y="{cz}"/><width metres="{front}"/><height metres="{depth}"/><orientation radians="{orient:.4f}"/>
      </deployment_area>
      <camera_start_position x="{cam_x}" y="700" z="-420"/>
      <camera_target_position x="0" y="577" z="0"/>
{units}    </army>
    <victory_condition><kill_or_rout_enemy_ignore_reinforcements/></victory_condition>
    <rout_position x="{rout_x}" y="0"/>
  </alliance>
"""

TAIL = """  <battle_description>
    <time_of_day>day</time_of_day>
    <season>Spring</season>
    <precipitation_type>dry</precipitation_type>
    <battle_script prepare_for_fade_in="false">script/battle/tww3_bai/scenario.lua</battle_script>
    <type>classic</type>
    <timeout_winning_alliance_index>{defender}</timeout_winning_alliance_index>
    <duration>{duration}</duration>
    <los_visibility_enabled>true</los_visibility_enabled>
  </battle_description>
  <weather>
    <prevailing_wind x="1" y="0"/>
    <environment_key>{environment}</environment_key>
  </weather>
  <sea_surface_name>wind_level_0</sea_surface_name>
  <battle_map_definition>
    <name>{map}</name>
    <catchment_area>{catchment}</catchment_area>
  </battle_map_definition>
</battle>
"""


def zones(arena):
    """{side: {x, z, b, front, depth}} each side's deployment area as the battle file declares it (b: the bearing its
    forward looks at, degrees; front: across, depth: along). The square deployment_m by default; arena["deploy_zone"]
    {front, depth, gap}: the strategist's rectangle, its front edge gap / 2 from the map's centre."""
    out = {}
    dz = arena.get("deploy_zone")
    flip = bool(arena.get("flip_sides"))
    for side in SIDES:
        ax, az, fwd, _, orient = frame(side, arena["gap_m"], flip=flip)
        if dz:
            back = -(float(dz["gap"]) / 2 + float(dz["depth"]) / 2)        # the centre, from the map's centre
            cx, cz = fwd[0] * back, fwd[1] * back
            front, depth = float(dz["front"]), float(dz["depth"])
        else:
            back = arena["deployment_m"] / 2 - 40  # the zone reaches 40 m in front of the spearmen
            cx, cz = ax - fwd[0] * back, az - fwd[1] * back
            front = depth = arena["deployment_m"]
        out[side] = {"x": round(cx, 1) + 0.0, "z": round(cz, 1) + 0.0, "b": round(math.degrees(orient)) % 360,
                     "front": front, "depth": depth}
    return out


def scenario_xml(arena, defender, duration_s=3600, labels=None):
    """defender: 'own' or 'enemy' — the side that wins on timeout, so the game sees it defending.
    labels: {side: text} — the general's name the game shows over each army (who commands the side,
    tools/build.py side_labels); the side's key ('own'/'enemy') by default. Nothing reads it back."""
    assert defender in SIDES
    labels = labels or {}
    places = placements(arena)
    sides = armies(arena)
    parts = ['<?xml version="1.0" encoding="utf-8"?>\n',
             "<!-- Generated by sim/arena.py from sim/config/arena.json. Edit that file, not this one. -->\n",
             "<battle>\n"]
    areas = zones(arena)
    flip = bool(arena.get("flip_sides"))
    for index, side in enumerate(SIDES):
        ax, az, fwd, _, orient = frame(side, arena["gap_m"], flip=flip)
        area = areas[side]
        units = "".join(UNIT.format(men=u["men"], script_name=u["script_name"], key=escape(u["key"]), x=u["x"], z=u["z"],
                                    orient=orient, width=u["width"], caps=capabilities_xml(u["abilities"]),
                                    general=(f"        <general><name>{escape(labels.get(side) or side)}</name><star_rating level=\"1\"/></general>\n"
                                             if u["general"] else ""))
                        for u in places[side])
        size = lambda v: int(v) if float(v).is_integer() else v                    # noqa: E731
        parts.append(ALLIANCE.format(index=index, faction=escape(sides[side]["faction"]), front=size(area["front"]),
                                     depth=size(area["depth"]), cx=area["x"], cz=area["z"], orient=orient,
                                     cam_x=round(ax * 1.2), units=units, rout_x=round(-fwd[0] * 900)))
    parts.append(TAIL.format(defender=SIDES.index(defender), duration=duration_s, environment=arena["environment"],
                             map=arena["map"], catchment=arena["catchment"]))
    return "".join(parts)


def run_config(arena):
    """The entry's view of the arena: slots and script names of both sides."""
    places = placements(arena)
    return {"arena": arena.get("name", DEFAULT), "gap_m": arena["gap_m"], "defend_radius_m": arena["defend_radius_m"],
            "map": arena["map"],
            "factions": {side: army["faction"] for side, army in armies(arena).items()},
            "units": {side: [{"script_name": u["script_name"], "slot": u["slot"], "key": u["key"],
                              "x": u["x"], "z": u["z"], "bearing_deg": u["bearing_deg"], "width": u["width"]}
                             for u in places[side]] for side in SIDES}}


def write_scenario(defender, arena=None, path=None, duration_s=3600, labels=None):
    """Writes the battle file (scenarios/nn_arena.xml unless path is given); returns the arena."""
    arena = arena or load_arena()
    (path or SCENARIO).write_text(scenario_xml(arena, defender, duration_s, labels), encoding="utf-8", newline="\n")
    return arena


if __name__ == "__main__":
    import sys
    write_scenario("enemy", load_arena(sys.argv[1] if len(sys.argv) > 1 else None))
    print(SCENARIO)
