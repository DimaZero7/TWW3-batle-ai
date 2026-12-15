"""The bridge's smoke test (no game):
1. every entry of bridge/lua bundles and compiles (Lua 5.1, lupa); the chain's battle pack builds from this tree
   (bridge.build nn-arena --army-seed .. --armies v3 --map ksl_plains_01 --deploy strategist --own-ai net, into a temp
   folder) and reads back - the script, the battle file, the required mod;
2. the companion's chain (the operative's and the tacticians' formulas, the unit network - its weights when present,
   else a fresh one) answers a real state document (data/state_m1.json: the base M1 chain battle in the game,
   tmp/clean_bridge_fixture.py) with a complete orders file - every own unit that takes orders a line, 'mode chain',
   'end' - that parses back in Python and in the bridge's own Lua parser (services.parse_orders).
(1) runs on the host (lupa: requirements of the project); (2) needs torch and net (the container)."""
import json
from pathlib import Path

import pytest

from bridge import build, config
from bridge.pack import bundle, pfh5

DATA = Path(__file__).resolve().parent / "data"
ENTRIES = ("nn_arena", "charge_probe", "missile_probe", "morale_probe", "map_capture", "move_probe")
CHAIN_BUILD = ["nn-arena", "--army-seed", "1000702112", "--armies", "v3", "--map", "ksl_plains_01", "--deploy",
               "strategist", "--own-ai", "net", "--speed", "10", "--timeout", "1200"]


def lua_runtime():
    pytest.importorskip("lupa")
    from lupa.lua51 import LuaRuntime
    return LuaRuntime(unpack_returned_tuples=True)


def lua_module(lua, name):
    """A module of bridge/lua with its requires, loaded as the bundle loads it (package.preload)."""
    load = lua.eval("function(src, name) return assert(loadstring(src, '@' .. name)) end")
    preload = lua.globals().package.preload
    for mod, src in bundle.collect(config.LUA, name):
        preload[mod] = load(src, mod)
    return lua.globals().require(name)


def test_every_entry_bundles_and_compiles():
    lua_runtime()
    for entry in ENTRIES:
        script, modules = bundle.bundle(config.LUA, f"entries.{entry}", {"build": "smoke"})
        assert build.check_syntax(script), entry
        assert modules[-1] == f"entries.{entry}"


def test_the_chain_battle_pack_builds(tmp_path, capsys):
    assert build.main(CHAIN_BUILD + ["--out", str(tmp_path)]) == 0
    capsys.readouterr()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    files, deps = pfh5.read_pack((tmp_path / manifest["pack"]).read_bytes())
    assert list(deps) == [m["pack"] for m in config.required_mods()]           # True Sight, always
    script = files["script\\battle\\mod\\tww3_bai_nn_arena.lua"].decode("utf-8")
    assert f"build {manifest['build']}" in script.splitlines()[0]
    xml = files["script\\battle\\tww3_bai\\nn_arena.xml"].decode("utf-8")
    c = manifest["config"]
    assert c["own_ai"] == "net" and c["deploy"] == "strategist" and c["map_name"] == "ksl_plains_01"
    assert c["decide_ms"] == 1000 and set(c["deploy_zones"]) == {"own", "enemy"}
    assert c["skirmish"] == "off"                                   # as the simulator's network units (parity)
    assert c["lockstep"]["strict"] is True                          # lock-step on by default under the network
    names = [u["script_name"] for side in ("own", "enemy") for u in c["units"][side]]
    assert names and all(n in xml for n in names)
    assert manifest["syntax_checked"] in (True, False)
    assert "entries.nn_arena" in manifest["modules"] and "apps.bridge.deploy_adapter" in manifest["modules"]
    off = tmp_path / "off"
    assert build.main(CHAIN_BUILD + ["--no-lockstep", "--out", str(off)]) == 0
    capsys.readouterr()
    assert json.loads((off / "manifest.json").read_text(encoding="utf-8"))["config"]["lockstep"] is False


def the_chain():
    """The chain as the companion plays it (loop.load_chain: formulas above the unit network); the unit network's
    weights when present (net/config/tactic.json train.unit_ckpt), else a fresh network (the answer's format is the
    same)."""
    torch = pytest.importorskip("torch")
    from bridge.companion import chain as CH
    from bridge.companion import loop
    from net.tactic import cfg as tcfg
    if config.resolve(tcfg()["train"]["unit_ckpt"]).exists():
        chain, _ = loop.load_chain(op="formula", tactic="formula", greedy=True, task="hold")
        return chain
    from net.unit import net as Nt
    torch.manual_seed(0)
    return CH.Chain(Nt.UnitNet().eval(), task="hold", unit_greedy=True)


def test_the_chain_answers_a_recorded_state(tmp_path):
    from bridge.companion import exchange, loop
    chain = the_chain()
    doc = exchange.read_state(DATA / "state_m1.json")
    assert doc is not None
    seat = loop.Seat(tmp_path / exchange.STATE, tmp_path / exchange.ORDERS, chain)
    lines = []
    orders, think_ms, attempts = loop.answer(seat, doc, lines.append)
    text = (tmp_path / exchange.ORDERS).read_text(encoding="utf-8")
    assert text.splitlines()[0] == exchange.FORMAT and text.rstrip().endswith("end")
    assert "mode chain" in text.splitlines()
    parsed = exchange.parse_orders(text)
    assert parsed["move"] == doc["move"] and parsed["batch"] == doc["batch"]
    up = {u["n"] for u in doc["units"]
          if int(u["side"]) == 1 and (u.get("men") or 0) > 0 and not u.get("r") and not u.get("s")}
    assert up and set(parsed["orders"]) == up                       # every own unit that takes orders, no other
    assert {o["kind"] for o in parsed["orders"].values()} <= {"hold", "move", "attack", "withdraw", "keep"}
    assert all(o["target"].startswith("enemy_") for o in parsed["orders"].values() if o["kind"] == "attack")
    assert lines and lines[0].startswith(f"move {doc['move']:4d}")
    # the bridge reads the same text
    try:
        lua = lua_runtime()
    except pytest.skip.Exception:
        return
    services = lua_module(lua, "apps.bridge.services")
    got, reason = services.parse_orders(text)
    assert got is not None, reason
    assert got.mode == "chain" and int(got.move) == doc["move"] and got.batch == doc["batch"]
    assert int(got.count) == len(parsed["orders"])
    for name, o in parsed["orders"].items():
        assert got.orders[name].kind == o["kind"], name


def test_hold_face_no_spin_guard():
    """Fix A: HOLD(face=...) without width must NOT call move_formation on a moving unit or within +-25 deg,
    must defer >25 deg turns until stationary on the next tick, and must keep order.width untouched."""
    lua = lua_runtime()
    script = r"""
    function()
        local calls = {}
        local fake_orders_text = nil
        package.loaded['apps.orders.adapter'] = {
            take_control = function(_, u) return {u = u} end,
            set_fire_at_will = function() end,
            set_guard = function() end,
            halt = function(uc) calls[#calls + 1] = {op = 'halt', u = uc.u.name} end,
            move_formation = function(uc, pos, face, width, run)
                calls[#calls + 1] = {op = 'move_formation', u = uc.u.name, face = face, width = width}
            end,
            move = function(uc) calls[#calls + 1] = {op = 'move', u = uc.u.name} end,
            attack_melee = function(uc) calls[#calls + 1] = {op = 'attack_melee', u = uc.u.name} end,
            attack_ranged = function(uc) calls[#calls + 1] = {op = 'attack_ranged', u = uc.u.name} end,
            stop_firing = function(uc) calls[#calls + 1] = {op = 'stop_firing', u = uc.u.name} end,
            skirmish_active = function() return nil end,
            set_skirmish = function() end,
        }
        package.loaded['apps.bridge.exchange_adapter'] = {
            remove = function() end,
            write = function() return 'ok' end,
            read = function() return fake_orders_text end,
        }
        package.loaded['apps.battle.winds'] = { read = function() return nil end }

        local adapter = require('apps.bridge.adapter')
        local ustate = {bearing = 93.0, moving = true}
        local fake_u = {
            name = 'own_gsword_1',
            number_of_men_alive = function() return 100 end,
            is_routing = function() return false end,
            is_shattered = function() return false end,
            ammo_left = function() return 0 end,
            missile_range = function() return 0 end,
            is_in_melee = function() return false end,
            bearing = function() return ustate.bearing end,
            is_moving = function() return ustate.moving end,
            position = function() return {get_x = function() return 0 end, get_z = function() return 0 end} end,
            ordered_width = function() return 24 end,
            owned_non_passive_special_abilities = function() return {} end,
        }
        local h = adapter.start({
            army = {},
            own = {{name = 'own_gsword_1', unit = fake_u}},
            enemies = {},
            vector = function(x, z) return {x = x, z = z} end,
            rows = function() return {{n = 'own_gsword_1', mv = ustate.moving, b = ustate.bearing}} end,
            meta = {batch = 'b1'},
            emit = function() end,
            now_ms = function() return 1000 end,
            model_ms = function() return 1000 end,
        })
        local function tick(move_n, line)
            calls = {}
            h.decide()
            fake_orders_text = "tww3_bai_nn_orders 1\nmove " .. move_n .. "\nbatch b1\nmode chain\n" .. line .. "\nend\n"
            h.poll()
            return calls
        end

        -- 1. Moving unit b=93 receiving hold face 93.93 -> halt ONLY (NO move_formation spin!)
        ustate.bearing, ustate.moving = 93.0, true
        local c1 = tick(1, "unit own_gsword_1 hold face 93.93")
        assert(#c1 == 1 and c1[1].op == 'halt', "Case 1 expected halt, got " .. (#c1 > 0 and c1[1].op or "none"))

        -- 2. Stationary unit b=93 receiving hold face 110 (diff=17 <= 25) -> halt ONLY (NO move_formation!)
        ustate.bearing, ustate.moving = 93.0, false
        local c2 = tick(2, "unit own_gsword_1 hold face 110.00")
        assert(#c2 == 1 and c2[1].op == 'halt', "Case 2 expected halt, got " .. (#c2 > 0 and c2[1].op or "none"))

        -- 3. Moving unit b=93 receiving hold face 180 (diff=87 > 25) -> tick 3 halts cleanly,
        --    then tick 4 once stationary turns smoothly in place via move_formation!
        ustate.bearing, ustate.moving = 93.0, true
        local c3 = tick(3, "unit own_gsword_1 hold face 180.00")
        assert(#c3 == 1 and c3[1].op == 'halt', "Case 3 expected halt while moving, got " .. (#c3 > 0 and c3[1].op or "none"))
        ustate.bearing, ustate.moving = 93.0, false
        local c4 = tick(4, "unit own_gsword_1 hold face 180.00")
        assert(#c4 == 1 and c4[1].op == 'move_formation' and math.abs(c4[1].face - 180.0) < 0.01,
            "Case 4 expected move_formation once stationary, got " .. (#c4 > 0 and c4[1].op or "none"))

        -- 4. Explicit order.width on hold stays untouched (calls move_formation)
        ustate.bearing, ustate.moving = 180.0, false
        local c5 = tick(5, "unit own_gsword_1 hold face 180.00 width 40.0")
        assert(#c5 == 1 and c5[1].op == 'move_formation' and math.abs(c5[1].width - 40.0) < 0.01,
            "Case 5 expected move_formation for width change, got " .. (#c5 > 0 and c5[1].op or "none"))

        -- 5. R4: hold with face/width AND stop_fire=1 must call stop_firing BEFORE formation()
        ustate.bearing, ustate.moving = 90.0, false
        local c6 = tick(6, "unit own_gsword_1 hold face 180.00 width 40.0 stop_fire 1")
        assert(#c6 == 1 and c6[1].op == 'stop_firing',
            "Case 6 expected stop_firing before formation, got " .. (#c6 > 0 and c6[1].op or "none"))

        -- 6. v6 Fix 1 Lua guard: shooter in mode chain attacking a target that just routed while still firing
        --    MUST execute orders.halt(uc) (cancelling explicit attack_unit while keeping fire_at_will ON)!
        local sh_state = {fire = true, tgt = 'en_1', en_r = false}
        local fake_sh = {
            name = 'own_xbow_1',
            number_of_men_alive = function() return 90 end,
            is_routing = function() return false end,
            is_shattered = function() return false end,
            ammo_left = function() return 20 end,
            missile_range = function() return 160 end,
            is_in_melee = function() return false end,
            bearing = function() return 0 end,
            is_moving = function() return false end,
            position = function() return {get_x = function() return 0 end, get_z = function() return 0 end} end,
            ordered_width = function() return 24 end,
            owned_non_passive_special_abilities = function() return {} end,
        }
        local fake_en = {
            name = 'en_1',
            number_of_men_alive = function() return 60 end,
            is_routing = function() return sh_state.en_r end,
            is_shattered = function() return false end,
        }
        local faw_last = nil
        package.loaded['apps.orders.adapter'].set_fire_at_will = function(uc, en) faw_last = en end
        package.loaded['apps.orders.adapter'].attack_ranged = function(uc, enemy, run, free_fire)
            calls[#calls + 1] = {op = 'attack_ranged', u = uc.u.name, tg = enemy.name}
        end
        local h2 = adapter.start({
            army = {},
            own = {{name = 'own_xbow_1', unit = fake_sh}},
            enemies = {{name = 'en_1', unit = fake_en}},
            vector = function(x, z) return {x = x, z = z} end,
            rows = function()
                return {
                    {n = 'own_xbow_1', side = 1, men = 90, mv = false, m = false, fire = sh_state.fire, a = 20, t = sh_state.tgt},
                    {n = 'en_1', side = 2, men = 60, r = sh_state.en_r, s = false},
                }
            end,
            meta = {batch = 'b2'},
            emit = function() end,
            now_ms = function() return 2000 end,
            model_ms = function() return 2000 end,
        })
        local function tick2(move_n, line)
            calls = {}
            h2.decide()
            fake_orders_text = "tww3_bai_nn_orders 1\nmove " .. move_n .. "\nbatch b2\nmode chain\n" .. line .. "\nend\n"
            h2.poll()
            return calls
        end
        -- Attack standing enemy en_1
        sh_state.en_r = false; sh_state.fire = true; sh_state.tgt = 'en_1'
        tick2(1, "unit own_xbow_1 attack en_1 0")
        -- Now en_1 routs while own_xbow_1 is still firing (fire=true, recent=true) -> hold MUST call halt AND keep FAW=true!
        sh_state.en_r = true; sh_state.fire = true; sh_state.tgt = 'en_1'
        local c7 = tick2(2, "unit own_xbow_1 hold")
        assert(#c7 == 1 and c7[1].op == 'halt' and faw_last == true,
            "Case 7 expected halt + FAW=true on routing target, got " .. (#c7 > 0 and c7[1].op or "none"))
        return true
    end
    """
    # Preload real bridge modules so adapter can require services/json/value
    load = lua.eval("function(src, name) return assert(loadstring(src, '@' .. name)) end")
    preload = lua.globals().package.preload
    for mod, src in bundle.collect(config.LUA, "apps.bridge.adapter"):
        if mod not in ("apps.orders.adapter", "apps.bridge.exchange_adapter", "apps.battle.winds"):
            preload[mod] = load(src, mod)
    fn = lua.eval(script)
    assert fn() is True

