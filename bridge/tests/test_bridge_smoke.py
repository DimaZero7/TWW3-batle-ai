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
        local faw_last = true
        package.loaded['apps.orders.adapter'] = {
            take_control = function(_, u) return {u = u} end,
            set_fire_at_will = function(_, en) faw_last = (en == true) end,
            set_guard = function() end,
            halt = function(uc) calls[#calls + 1] = {op = 'halt', u = uc.u.name} end,
            move_formation = function(uc, pos, face, width, run)
                calls[#calls + 1] = {op = 'move_formation', u = uc.u.name, face = face, width = width}
            end,
            move = function(uc) calls[#calls + 1] = {op = 'move', u = uc.u.name} end,
            attack_melee = function(uc) calls[#calls + 1] = {op = 'attack_melee', u = uc.u.name} end,
            attack_ranged = function(uc) calls[#calls + 1] = {op = 'attack_ranged', u = uc.u.name} end,
            stop_firing = function(uc) faw_last = false; calls[#calls + 1] = {op = 'stop_firing', u = uc.u.name} end,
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

        -- 5. Q05.2: hold with face/width AND stop_fire=1 keeps move_formation (face/width preserved) WITH FAW=false,
        --    while plain hold with stop_fire=1 calls stop_firing and keeps FAW=false.
        ustate.bearing, ustate.moving = 90.0, false
        local c6 = tick(6, "unit own_gsword_1 hold face 180.00 width 40.0 stop_fire 1")
        assert(#c6 == 1 and c6[1].op == 'move_formation' and math.abs(c6[1].face - 180.0) < 0.01
            and math.abs(c6[1].width - 40.0) < 0.01 and faw_last == false,
            "Case 6 expected move_formation + FAW=false, got " .. (#c6 > 0 and c6[1].op or "none") .. " faw=" .. tostring(faw_last))
        local c6b = tick(7, "unit own_gsword_1 hold stop_fire 1")
        assert(#c6b == 1 and c6b[1].op == 'stop_firing' and faw_last == false,
            "Case 6b expected stop_firing + FAW=false, got " .. (#c6b > 0 and c6b[1].op or "none"))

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


def _make_adapter_harness(lua):
    """Instrumented apps.bridge.adapter + real apps.orders.adapter harness for lupa tests."""
    load = lua.eval("function(src, name) return assert(loadstring(src, '@' .. name)) end")
    preload = lua.globals().package.preload
    for mod, src in bundle.collect(config.LUA, "apps.bridge.adapter"):
        if mod not in ("apps.bridge.exchange_adapter", "apps.battle.winds", "apps.orders.adapter"):
            preload[mod] = load(src, mod)
    for mod, src in bundle.collect(config.LUA, "apps.orders.adapter"):
        preload[mod] = load(src, mod)
    return lua.eval(r"""
    function()
        local M = {}
        function M.make_unit(cfg)
            local u = {name = cfg.name}
            function u:number_of_men_alive() return cfg.men end
            function u:is_routing() return cfg.routing end
            function u:is_shattered() return cfg.shattered end
            function u:ammo_left() return cfg.ammo end
            function u:missile_range() return cfg.range end
            function u:is_in_melee() return cfg.melee end
            function u:bearing() return cfg.bearing end
            function u:is_moving() return cfg.moving end
            function u:position() return {get_x = function() return cfg.x end, get_z = function() return cfg.z end} end
            function u:ordered_width() return cfg.width end
            function u:can_use_behaviour(k) return k == 'defend' and (cfg.ammo > 0) end
            function u:owned_non_passive_special_abilities() return {} end
            return u
        end
        function M.new_env(opts_in)
            local calls, events, uc_log = {}, {}, {}
            local fake_orders_text = nil
            local state = {
                own_units = opts_in.own_units,
                enemy_units = opts_in.enemy_units or {},
                rows_fn = opts_in.rows_fn,
                batch = opts_in.batch or 'b1',
                faw = {},
                now = 1000,
            }
            package.loaded['apps.orders.adapter'] = nil
            local real_orders = require('apps.orders.adapter')
            local spy = {}
            local function rec(op, u, extra)
                local e = {op = op, u = u}
                if extra then for k, v in pairs(extra) do e[k] = v end end
                calls[#calls + 1] = e
            end
            spy.take_control = function(_, unit)
                local uc = {
                    u = unit, _faw = true,
                    fire_at_will = function(self, b)
                        self._faw = (b == true)
                        state.faw[unit.name] = self._faw
                        uc_log[#uc_log + 1] = {op = 'uc:fire_at_will', u = unit.name, enabled = self._faw}
                    end,
                    melee = function() end,
                    halt = function() uc_log[#uc_log + 1] = {op = 'uc:halt', u = unit.name} end,
                    goto_location = function(_, pos, run)
                        uc_log[#uc_log + 1] = {op = 'uc:goto_location', u = unit.name, run = run == true}
                    end,
                    goto_location_angle_width = function(_, pos, face, width, run)
                        uc_log[#uc_log + 1] = {op = 'uc:goto_location_angle_width', u = unit.name, face = face, width = width}
                    end,
                    attack_unit = function(_, enemy)
                        uc_log[#uc_log + 1] = {op = 'uc:attack_unit', u = unit.name, tg = enemy.name}
                    end,
                    change_behaviour_active = function() end,
                    perform_special_ability = function() end,
                }
                state.faw[unit.name] = true
                return uc
            end
            spy.set_fire_at_will = function(uc, b) rec('set_fire_at_will', uc.u.name, {enabled = b == true}); return real_orders.set_fire_at_will(uc, b) end
            spy.stop_firing = function(uc) rec('stop_firing', uc.u.name); return real_orders.stop_firing(uc) end
            spy.halt = function(uc) rec('halt', uc.u.name); return real_orders.halt(uc) end
            spy.move = function(uc, pos, run) rec('move', uc.u.name, {run = run == true}); return real_orders.move(uc, pos, run) end
            spy.move_formation = function(uc, pos, face, width, run)
                rec('move_formation', uc.u.name, {face = face, width = width, run = run == true})
                return real_orders.move_formation(uc, pos, face, width, run)
            end
            spy.attack_melee = function(uc, enemy, walk) rec('attack_melee', uc.u.name, {tg = enemy.name}); return real_orders.attack_melee(uc, enemy, walk) end
            spy.attack_ranged = function(uc, enemy, run, ff) rec('attack_ranged', uc.u.name, {tg = enemy.name, run = run == true, ff = ff == true}); return real_orders.attack_ranged(uc, enemy, run, ff) end
            spy.set_guard = function(uc, unit, en) return real_orders.set_guard(uc, unit, en) end
            spy.skirmish_active = function(unit) return real_orders.skirmish_active(unit) end
            spy.set_skirmish = function(uc, unit, en) return real_orders.set_skirmish(uc, unit, en) end

            package.loaded['apps.orders.adapter'] = spy
            package.loaded['apps.bridge.exchange_adapter'] = {
                remove = function() end, write = function() return 'ok' end, read = function() return fake_orders_text end,
            }
            package.loaded['apps.battle.winds'] = {read = function() return nil end}
            package.loaded['apps.bridge.adapter'] = nil
            local adapter = require('apps.bridge.adapter')
            local h = adapter.start({
                army = {},
                own = state.own_units,
                enemies = state.enemy_units,
                vector = function(x, z) return {x = x, z = z} end,
                rows = function() return state.rows_fn() end,
                meta = {batch = state.batch},
                emit = function(ev, f)
                    local cp = {event = ev}
                    if type(f) == 'table' then for k, v in pairs(f) do cp[k] = v end end
                    events[#events + 1] = cp
                end,
                now_ms = function() return state.now end,
                model_ms = function() return state.now end,
            })
            local env = {}
            function env.tick(orders_text)
                calls, uc_log, events = {}, {}, {}
                state.now = state.now + 1000
                h.decide()
                fake_orders_text = orders_text
                h.poll()
                return {calls = calls, uc_log = uc_log, events = events, faw = state.faw}
            end
            function env.poll_only(orders_text)
                calls, uc_log, events = {}, {}, {}
                fake_orders_text = orders_text
                h.poll()
                return {calls = calls, uc_log = uc_log, events = events, faw = state.faw}
            end
            function env.stats() return h.stats() end
            return env
        end
        return M
    end
    """)()


def test_lua_q05_stop_fire_formation_and_keep_parity():
    """Q05.2 + Q05.3: formation() respects stop_fire, hold+face/width+stop_fire preserves formation with FAW=false,
    and KEEP syncs FAW back to true when stop_fire is cleared (1-step hold_fire parity with sim)."""
    lua = lua_runtime()
    H = _make_adapter_harness(lua)
    fn = lua.eval(r"""
    function(H)
        local function doc(batch, mv, line)
            return "tww3_bai_nn_orders 1\nmove " .. mv .. "\nbatch " .. batch .. "\nmode chain\n" .. line .. "\nend\n"
        end
        local function run_one(line)
            local cfg = {name='wf', men=32, routing=false, shattered=false, ammo=72, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
            local u = H.make_unit(cfg)
            local env = H.new_env({
                own_units = {{name='wf', unit=u}},
                rows_fn = function() return {{n='wf', side=1, men=32, mv=false, b=0, x=0, z=0, a=72}} end,
                batch = 'q052',
            })
            local out = env.tick(doc('q052', 1, line))
            local mf, sf = 0, 0
            for _, c in ipairs(out.calls) do
                if c.op == 'move_formation' then mf = mf + 1 end
                if c.op == 'stop_firing' then sf = sf + 1 end
            end
            return out.faw['wf'], mf, sf
        end

        -- Q05.2: all 4 move/withdraw formation branches + hold face/width branch keep FAW=false and issue move_formation
        for _, line in ipairs({
            "unit wf move 10.0 20.0 1 face 180.00 stop_fire 1",
            "unit wf move 10.0 20.0 1 width 40.0 stop_fire 1",
            "unit wf withdraw 10.0 -20.0 1 face 180.00 stop_fire 1",
            "unit wf withdraw 10.0 -20.0 1 width 40.0 stop_fire 1",
            "unit wf hold face 180.00 width 40.0 stop_fire 1",
        }) do
            local faw, mf = run_one(line)
            assert(faw == false and mf == 1, "Q05.2 failed for: " .. line .. " faw=" .. tostring(faw) .. " mf=" .. tostring(mf))
        end
        -- Plain hold + stop_fire -> stop_firing, FAW=false, no move_formation
        local faw_h, mf_h, sf_h = run_one("unit wf hold stop_fire 1")
        assert(faw_h == false and mf_h == 0 and sf_h == 1, "Q05.2 plain hold+sf failed")
        -- Negative control: without stop_fire, formation enables FAW=true
        local faw_ok, mf_ok = run_one("unit wf move 10.0 20.0 1 face 180.00")
        assert(faw_ok == true and mf_ok == 1, "Q05.2 neg ctrl failed")

        -- Q05.3: hold+stop_fire -> keep restores FAW=true immediately; subsequent keep emits 0 calls
        local cfg3 = {name='wf', men=32, routing=false, shattered=false, ammo=72, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local env3 = H.new_env({
            own_units = {{name='wf', unit=H.make_unit(cfg3)}},
            rows_fn = function() return {{n='wf', side=1, men=32, mv=false, m=false, b=0, x=0, z=0, a=72, fire=false, t=''}} end,
            batch = 'q053',
        })
        local t1 = env3.tick(doc('q053', 1, "unit wf hold stop_fire 1"))
        assert(t1.faw['wf'] == false, "Q05.3 t1 expected FAW=false")
        local t2 = env3.tick(doc('q053', 2, "unit wf keep"))
        assert(t2.faw['wf'] == true, "Q05.3 t2 keep expected FAW=true")
        local t3 = env3.tick(doc('q053', 3, "unit wf keep"))
        assert(t3.faw['wf'] == true and #t3.calls == 0, "Q05.3 t3 keep expected 0 calls")
        -- Control: explicit keep stop_fire 1 re-disables FAW
        local t4 = env3.tick(doc('q053', 4, "unit wf keep stop_fire 1"))
        assert(t4.faw['wf'] == false, "Q05.3 t4 keep+sf expected FAW=false")
        return true
    end
    """)
    assert fn(H) is True


def test_lua_q05_reaim_guard_and_rally_validity():
    """Q05.7 (reaim on HOLD sets hold_guard), Q05.8a (reaim_target checks limit before keep),
    and Q05.8e (rally drops ATTACK on hidden/shattered/dead target to HOLD)."""
    lua = lua_runtime()
    H = _make_adapter_harness(lua)
    services = lua.globals().require("apps.bridge.services")
    fn = lua.eval(r"""
    function(H, services)
        local function doc(batch, mv, lines)
            return "tww3_bai_nn_orders 1\nmove " .. mv .. "\nbatch " .. batch .. "\nmode chain\n" .. lines .. "\nend\n"
        end

        -- Q05.7: chain-mode HOLD -> nn_reaim -> enemy leaves range & shooter walks -> hold_guard halts on 2nd tick
        local sh_cfg = {name='sh', men=90, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local en_cfg = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=100, width=24}
        local st_sh = {n='sh', side=1, men=90, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local st_en = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=100}
        local env7 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh_cfg)}},
            enemy_units = {{name='en', unit=H.make_unit(en_cfg)}},
            rows_fn = function() return {st_sh, st_en} end,
            batch = 'q057',
        })
        env7.tick(doc('q057', 1, "unit sh hold"))
        local reaim_mv = nil
        for mv = 2, 15 do
            local r = env7.tick(doc('q057', mv, "unit sh keep"))
            for _, c in ipairs(r.calls) do
                if c.op == 'attack_ranged' then reaim_mv = mv end
            end
            if reaim_mv then break end
        end
        assert(reaim_mv == 11, "Q05.7 expected nn_reaim at move 11, got " .. tostring(reaim_mv))
        -- Negative control: while shooter stays stationary firing, hold_guard does NOT halt
        local r_still = env7.tick(doc('q057', reaim_mv + 1, "unit sh keep"))
        for _, c in ipairs(r_still.calls) do assert(c.op ~= 'halt', "Q05.7 neg ctrl halted stationary shooter") end
        -- Now target goes OOR and shooter walks -> hold_guard MUST halt within 2 ticks
        st_en.z = 220; st_sh.t = 'en'; st_sh.mv = true; sh_cfg.moving = true
        local halts = 0
        for mv = reaim_mv + 2, reaim_mv + 5 do
            local r = env7.tick(doc('q057', mv, "unit sh keep"))
            for _, c in ipairs(r.calls) do if c.op == 'halt' then halts = halts + 1 end end
        end
        assert(halts == 1 and env7.stats().nn_hold_halts == 1,
            "Q05.7 expected 1 hold_guard halt, got halts=" .. tostring(halts) .. " stat=" .. tostring(env7.stats().nn_hold_halts))

        -- Q05.8a: reaim_target checks limit.only / limit.arc BEFORE keep
        local watch_only = {}
        local me_a = {n='sh', side=1, men=90, r=false, s=false, m=false, mv=false, fire=false, a=20, x=0, z=0, b=0, t='en_B'}
        local rows_a = {
            me_a,
            {n='en_A', side=2, men=60, r=false, s=false, v=true, x=0, z=100},
            {n='en_B', side=2, men=60, r=false, s=false, v=true, x=20, z=80},
        }
        local pick_only = nil
        for i = 1, 10 do
            pick_only = services.reaim_target(watch_only, me_a, rows_a, 160, 'en_A', false, 10, {only = true})
        end
        assert(pick_only == 'en_A', "Q05.8a limit.only expected 'en_A', got " .. tostring(pick_only))
        -- Control: me.t == preferred -> kept (nil)
        local watch_ok = {}
        me_a.t = 'en_A'
        for i = 1, 12 do
            assert(services.reaim_target(watch_ok, me_a, rows_a, 160, 'en_A', false, 10, {only = true}) == nil, "Q05.8a ctrl failed")
        end
        -- limit.arc: me.t behind arc (180 deg) must not block picking front enemy in arc
        local watch_arc = {}
        local me_arc = {n='sh', side=1, men=90, r=false, s=false, m=false, mv=false, fire=false, a=20, x=0, z=0, b=0, t='en_back'}
        local rows_arc = {
            me_arc,
            {n='en_front', side=2, men=60, r=false, s=false, v=true, x=0, z=100},
            {n='en_back', side=2, men=60, r=false, s=false, v=true, x=0, z=-80},
        }
        local pick_arc = nil
        for i = 1, 10 do
            pick_arc = services.reaim_target(watch_arc, me_arc, rows_arc, 160, nil, false, 10, {arc = 45})
        end
        assert(pick_arc == 'en_front', "Q05.8a limit.arc expected 'en_front', got " .. tostring(pick_arc))

        -- Q05.8e: rally checks enemy visibility & shattered/dead before restoring ATTACK
        local function check_rally(en_men, en_vis, en_shat)
            local sw_c = {name='sw', men=100, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
            local e_c = {name='en', men=100, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=100, width=24}
            local r_sw = {n='sw', side=1, men=100, r=false, s=false, mv=false, m=false, x=0, z=0}
            local r_en = {n='en', side=2, men=100, r=false, s=false, v=true, x=0, z=100}
            local env = H.new_env({
                own_units = {{name='sw', unit=H.make_unit(sw_c)}},
                enemy_units = {{name='en', unit=H.make_unit(e_c)}},
                rows_fn = function() return {r_sw, r_en} end,
                batch = 'q058e',
            })
            env.tick(doc('q058e', 1, "unit sw attack en 1"))
            sw_c.routing = true; r_sw.r = true
            r_en.v = en_vis; e_c.men = en_men; r_en.men = en_men; e_c.shattered = en_shat; r_en.s = en_shat
            env.tick(doc('q058e', 2, ""))
            sw_c.routing = false; r_sw.r = false
            local r3 = env.poll_only(nil)
            local rk = nil
            for _, ev in ipairs(r3.events) do if ev.event == 'nn_rally' then rk = ev.k end end
            return rk, r3.calls[1] and r3.calls[1].op or nil
        end
        local k_hid, op_hid = check_rally(100, false, false)
        assert(k_hid == 'hold' and op_hid == 'halt', "Q05.8e hidden target expected hold/halt, got " .. tostring(k_hid) .. "/" .. tostring(op_hid))
        local k_shat, op_shat = check_rally(100, true, true)
        assert(k_shat == 'hold' and op_shat == 'halt', "Q05.8e shattered target expected hold/halt, got " .. tostring(k_shat) .. "/" .. tostring(op_shat))
        local k_vis, op_vis = check_rally(100, true, false)
        assert(k_vis == 'attack' and op_vis == 'attack_melee', "Q05.8e visible target neg ctrl expected attack/attack_melee")
        return true
    end
    """)
    assert fn(H, services) is True


def test_lua_basket_c_regression_shield():
    """Q12.2 Basket C Lua invariants C-f (order_stalled) and C-g (hold_guard) with negative controls."""
    lua = lua_runtime()
    srv = lua_module(lua, "apps.bridge.services")

    # C-f: order_stalled -> regive on 3rd stalled tick; silent when moving or target near
    stall = lua.table()
    order = lua.table(kind="attack")
    me_still = lua.table(men=80, hp=1.0, x=0.0, z=0.0, mv=False, m=False, fire=False)
    tgt_far = lua.table(men=80, hp=1.0, x=50.0, z=0.0)
    assert [srv.order_stalled(stall, me_still, order, tgt_far) for _ in range(3)] == [None, None, "regive"]

    stall_mv = lua.table()
    me_mv = lua.table(men=80, hp=1.0, x=0.0, z=0.0, mv=True, m=False, fire=False)
    assert all(srv.order_stalled(stall_mv, me_mv, order, tgt_far) is None for _ in range(5))

    stall_near = lua.table()
    tgt_near = lua.table(men=80, hp=1.0, x=15.0, z=0.0)
    assert all(srv.order_stalled(stall_near, me_still, order, tgt_near) is None for _ in range(5))

    # C-g: hold_guard -> halt on 2nd walking tick, then wait; silent when stationary
    guard = lua.table()
    me_walk = lua.table(mv=True, m=False)
    assert [srv.hold_guard(guard, me_walk, True) for _ in range(4)] == [None, "halt", "wait", "wait"]

    guard_still = lua.table()
    me_idle = lua.table(mv=False, m=False)
    assert all(srv.hold_guard(guard_still, me_idle, True) is None for _ in range(5))


def test_lua_p01_p11_p12_p13_stop_fire_transitions_and_routing_reaim():
    """P0.1 (Python->Lua ATTACK/KEEP + stop_fire), P1.1 (FAW restore on HOLD+sf->ATTACK->ATTACK & ATTACK+sf->ATTACK),
    P1.2 (KEEP+sf clears guard/duty & stand_free never enables FAW under stop_fire),
    and P1.3 (reaim_only keeps sole living routing target)."""
    import numpy as np
    from bridge.companion import exchange

    # P0.1: Python exchange.orders_list -> orders_text -> Lua services.parse_orders -> adapter.lua
    names = ["sh", "en_oor", "en_near"]
    side = np.array([1, 2, 2])
    kind_att = np.array([2, 0, 0])   # O.ATTACK
    kind_keep = np.array([4, 0, 0])  # O.KEEP
    zeros = np.zeros(3, dtype=np.float32)
    tgt_oor = np.array([1, -1, -1])
    run_f = np.array([False, False, False])
    hf_on = np.array([True, False, False])
    hf_off = np.array([False, False, False])

    ol_att_sf = exchange.orders_list(names, side, kind_att, zeros, zeros, tgt_oor, run_f, own=1, hold_fire=hf_on)
    txt_att_sf = exchange.orders_text("p01", 1, ol_att_sf, mode="chain")
    assert "unit sh attack en_oor 0 stop_fire 1" in txt_att_sf

    ol_keep_sf = exchange.orders_list(names, side, kind_keep, zeros, zeros, tgt_oor, run_f, own=1, hold_fire=hf_on)
    txt_keep_sf = exchange.orders_text("p01", 2, ol_keep_sf, mode="chain")
    assert "unit sh keep stop_fire 1" in txt_keep_sf

    ol_att_ok = exchange.orders_list(names, side, kind_att, zeros, zeros, tgt_oor, run_f, own=1, hold_fire=hf_off)
    txt_att_ok = exchange.orders_text("p01", 3, ol_att_ok, mode="chain")
    assert "stop_fire" not in txt_att_ok

    lua = lua_runtime()
    H = _make_adapter_harness(lua)
    fn = lua.eval(r"""
    function(H, txt_att_sf, txt_keep_sf, txt_att_ok)
        local function doc(batch, mv, lines)
            return "tww3_bai_nn_orders 1\nmove " .. mv .. "\nbatch " .. batch .. "\nmode chain\n" .. lines .. "\nend\n"
        end

        -- P0.1: ATTACK + stop_fire (OOR target) -> attack_ranged with ff=false, FAW=false; KEEP + stop_fire -> FAW=false;
        -- clearing stop_fire on ATTACK triggers services.changed & restores FAW=true
        local sh1 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local eo = {name='en_oor', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=120, width=24}
        local en = {name='en_near', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=20, z=40, width=24}
        local r_sh1 = {n='sh', side=1, men=60, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_eo = {n='en_oor', side=2, men=60, r=false, s=false, v=true, x=0, z=120}
        local r_en = {n='en_near', side=2, men=60, r=false, s=false, v=true, x=20, z=40}
        local env1 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh1)}},
            enemy_units = {{name='en_oor', unit=H.make_unit(eo)}, {name='en_near', unit=H.make_unit(en)}},
            rows_fn = function() return {r_sh1, r_eo, r_en} end,
            batch = 'p01',
        })
        local t1 = env1.tick(txt_att_sf)
        assert(t1.faw['sh'] == false, "P0.1 ATTACK+sf must leave FAW=false")
        local ar_n = 0
        for _, c in ipairs(t1.calls) do
            if c.op == 'attack_ranged' then
                ar_n = ar_n + 1
                assert(c.ff == false, "P0.1 ATTACK+sf must not call attack_ranged with ff=true")
            end
        end
        assert(ar_n == 1, "P0.1 OOR ATTACK+sf must issue attack_ranged toward safe target")
        local t2 = env1.tick(txt_keep_sf)
        assert(t2.faw['sh'] == false, "P0.1 KEEP+sf must keep FAW=false")
        local t3 = env1.tick(txt_att_ok)
        assert(t3.faw['sh'] == true, "P0.1 ATTACK without sf after ATTACK+sf must restore FAW=true")

        -- P1.1: HOLD + stop_fire -> ATTACK -> ATTACK when on_target() accepts old target
        local sh2 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e2 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=80, width=24}
        local r_sh2 = {n='sh', side=1, men=60, mv=false, m=false, fire=true, a=20, t='en', x=0, z=0, b=0}
        local r_e2 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=80}
        local env2 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh2)}},
            enemy_units = {{name='en', unit=H.make_unit(e2)}},
            rows_fn = function() return {r_sh2, r_e2} end,
            batch = 'p11',
        })
        env2.tick(doc('p11', 1, "unit sh attack en 0"))
        local s2 = env2.tick(doc('p11', 2, "unit sh hold stop_fire 1"))
        assert(s2.faw['sh'] == false, "P1.1 hold+sf expected FAW=false")
        r_sh2.fire = false  -- fired recently at tick 1, engine still reports t='en'
        local s3 = env2.tick(doc('p11', 3, "unit sh attack en 0"))
        assert(s3.faw['sh'] == true, "P1.1 ATTACK after HOLD+sf must restore FAW=true even when on_target() matches")
        local s4 = env2.tick(doc('p11', 4, "unit sh attack en 0"))
        assert(s4.faw['sh'] == true, "P1.1 repeated ATTACK must keep FAW=true")

        -- P1.2: KEEP + stop_fire clears active guard/duty; repeated KEEP+sf while walking must NOT enable FAW=true
        local sh3 = {name='sh', men=90, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e3 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=100, width=24}
        local r_sh3 = {n='sh', side=1, men=90, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_e3 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=100}
        local env3 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh3)}},
            enemy_units = {{name='en', unit=H.make_unit(e3)}},
            rows_fn = function() return {r_sh3, r_e3} end,
            batch = 'p12',
        })
        env3.tick(doc('p12', 1, "unit sh hold"))
        local mv_reaim = nil
        for mv = 2, 11 do
            local r = env3.tick(doc('p12', mv, "unit sh keep"))
            for _, c in ipairs(r.calls) do if c.op == 'attack_ranged' then mv_reaim = mv end end
        end
        assert(mv_reaim == 11, "P1.2 setup expected reaim at move 11")
        r_sh3.mv = true; sh3.moving = true
        local k12 = env3.tick(doc('p12', 12, "unit sh keep stop_fire 1"))
        assert(k12.faw['sh'] == false, "P1.2 tick 12 KEEP+sf expected FAW=false")
        local k13 = env3.tick(doc('p12', 13, "unit sh keep stop_fire 1"))
        assert(k13.faw['sh'] == false, "P1.2 tick 13 repeated KEEP+sf while walking must keep FAW=false")
        for _, c in ipairs(k13.calls) do
            assert(not (c.op == 'set_fire_at_will' and c.enabled == true), "P1.2 tick 13 must not call set_fire_at_will(true)")
        end

        -- P1.3: reaim_only keeps attacking sole living, non-shattered routing enemy
        local sh4 = {name='sh', men=90, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e4 = {name='en', men=60, routing=true, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=100, width=24}
        local r_sh4 = {n='sh', side=1, men=90, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_e4 = {n='en', side=2, men=60, r=true, s=false, v=true, x=0, z=100}
        local env4 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh4)}},
            enemy_units = {{name='en', unit=H.make_unit(e4)}},
            rows_fn = function() return {r_sh4, r_e4} end,
            batch = 'p13',
        })
        env4.tick(doc('p13', 1, "unit sh hold"))
        local ar_mv4 = nil
        for mv = 2, 11 do
            local r = env4.tick(doc('p13', mv, "unit sh keep"))
            for _, c in ipairs(r.calls) do if c.op == 'attack_ranged' then ar_mv4 = mv end end
        end
        assert(ar_mv4 == 11, "P1.3 expected reaim onto sole routing enemy at move 11")
        local r12 = env4.tick(doc('p13', 12, "unit sh keep"))
        for _, c in ipairs(r12.calls) do
            assert(c.op ~= 'halt', "P1.3 sole living routing enemy must not be halted on tick 12")
        end
        -- Control: when that routing enemy shatters, reaim_only DOES halt
        r_e4.s = true; e4.shattered = true
        local r13 = env4.tick(doc('p13', 13, "unit sh keep"))
        local halted = false
        for _, c in ipairs(r13.calls) do if c.op == 'halt' then halted = true end end
        assert(halted, "P1.3 shattered enemy control must halt")

        -- P0.1 Astra 4-tick sequence (range=80m):
        -- tick 1: ATTACK 78m -> attack_ranged(ff=true), FAW=true
        -- tick 2: ATTACK+sf 86m -> attack_ranged(ff=false), FAW=false
        -- tick 3: ATTACK+sf 82m, fire=true -> MUST halt + FAW=false
        -- tick 4: KEEP+sf, fire=true -> MUST halt + FAW=false
        local sh5 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e5 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=78, width=24}
        local r_sh5 = {n='sh', side=1, men=60, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_e5 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=78}
        local env5 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh5)}},
            enemy_units = {{name='en', unit=H.make_unit(e5)}},
            rows_fn = function() return {r_sh5, r_e5} end,
            batch = 'p01a',
        })
        local a1 = env5.tick(doc('p01a', 1, "unit sh attack en 0"))
        assert(a1.faw['sh'] == true, "P0.1a t1 expected FAW=true")
        r_e5.z = 86; e5.z = 86
        local a2 = env5.tick(doc('p01a', 2, "unit sh attack en 0 stop_fire 1"))
        assert(a2.faw['sh'] == false, "P0.1a t2 expected FAW=false")
        r_e5.z = 82; e5.z = 82; r_sh5.fire = true; r_sh5.t = 'en'
        local a3 = env5.tick(doc('p01a', 3, "unit sh attack en 0 stop_fire 1"))
        local h3, sf3 = false, false
        for _, c in ipairs(a3.uc_log) do if c.op == 'uc:halt' then h3 = true end end
        for _, c in ipairs(a3.calls) do if c.op == 'stop_firing' or c.op == 'halt' then sf3 = true end end
        assert(a3.faw['sh'] == false and h3 and sf3, "P0.1a t3 repeated ATTACK+sf while firing MUST halt")
        local a4 = env5.tick(doc('p01a', 4, "unit sh keep stop_fire 1"))
        local h4, sf4 = false, false
        for _, c in ipairs(a4.uc_log) do if c.op == 'uc:halt' then h4 = true end end
        for _, c in ipairs(a4.calls) do if c.op == 'stop_firing' or c.op == 'halt' then sf4 = true end end
        assert(a4.faw['sh'] == false and h4 and sf4, "P0.1a t4 KEEP+sf while firing MUST halt")

        -- NEW P1.14: non-chain HOLD+stop_fire -> HOLD -> HOLD restores FAW=true even in 'kept' branch
        local function doc_nonchain(batch, mv, lines)
            return "tww3_bai_nn_orders 1\nmove " .. mv .. "\nbatch " .. batch .. "\n" .. lines .. "\nend\n"
        end
        local sh6 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e6 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=80, width=24}
        local r_sh6 = {n='sh', side=1, men=60, mv=false, m=false, fire=true, a=20, t='en', x=0, z=0, b=0}
        local r_e6 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=80}
        local env6 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh6)}},
            enemy_units = {{name='en', unit=H.make_unit(e6)}},
            rows_fn = function() return {r_sh6, r_e6} end,
            batch = 'p114',
        })
        env6.tick(doc_nonchain('p114', 1, "unit sh attack en 0"))
        local n2 = env6.tick(doc_nonchain('p114', 2, "unit sh hold stop_fire 1"))
        assert(n2.faw['sh'] == false, "P1.14 t2 expected FAW=false")
        r_sh6.fire = false  -- fired recently at tick 1, me.t still 'en'
        local n3 = env6.tick(doc_nonchain('p114', 3, "unit sh hold"))
        assert(n3.faw['sh'] == true, "P1.14 t3 HOLD without stop_fire must restore FAW=true even in 'kept' branch")
        local n4 = env6.tick(doc_nonchain('p114', 4, "unit sh hold"))
        assert(n4.faw['sh'] == true, "P1.14 t4 repeated HOLD must keep FAW=true")

        -- NEW P1.15: halted ATTACK+sf (due to firing) must clear duty & resume approach (attack_ranged ff=false)
        -- once enemy moves out of range and unit stops firing (no 30-tick stall!).
        local sh7 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e7 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=78, width=24}
        local r_sh7 = {n='sh', side=1, men=60, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_e7 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=78}
        local env7 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh7)}},
            enemy_units = {{name='en', unit=H.make_unit(e7)}},
            rows_fn = function() return {r_sh7, r_e7} end,
            batch = 'p115',
        })
        local q1 = env7.tick(doc('p115', 1, "unit sh attack en 0"))
        assert(q1.faw['sh'] == true, "P1.15 t1 expected FAW=true")
        r_e7.z = 86; e7.z = 86; r_sh7.fire = true; r_sh7.t = 'en'
        local q2 = env7.tick(doc('p115', 2, "unit sh attack en 0 stop_fire 1"))
        local h2 = false
        for _, c in ipairs(q2.uc_log) do if c.op == 'uc:halt' then h2 = true end end
        assert(q2.faw['sh'] == false and h2, "P1.15 t2 ATTACK+sf while firing must halt with FAW=false")
        r_sh7.fire = false; r_sh7.t = ''; r_sh7.mv = false
        local q3 = env7.tick(doc('p115', 3, "unit sh attack en 0 stop_fire 1"))
        local ar3 = 0
        for _, c in ipairs(q3.calls) do
            if c.op == 'attack_ranged' then
                ar3 = ar3 + 1
                assert(c.ff == false and c.tg == 'en', "P1.15 t3 attack_ranged must have ff=false and tg='en'")
            end
        end
        assert(q3.faw['sh'] == false and ar3 == 1, "P1.15 t3 must resume approach via attack_ranged(ff=false)")

        -- Q06.2 / P1.1: reload-safe aim-stall threshold (>= 20s infantry, >= 33s artillery):
        -- 15s of silence (fire=true, a=20, da==0) MUST NOT stall or reaim; 24s triggers firing=false & reaim;
        -- control with da=-1 stays firing=true and reaim=nil; artillery stays firing=true past 25s.
        local services = require('apps.bridge.services')
        local aim_st = {}
        local reaim_w = {}
        local sh_q6 = {n='sh', side=1, men=60, mv=false, m=false, fire=true, a=20, t='en', x=0, z=0, b=0}
        local rows_q6 = {sh_q6, {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=100}}
        local pick_24 = nil
        for tk = 1, 24 do
            local st_f = services.fire_stalled(aim_st, sh_q6, 160)
            local is_f = services.firing(sh_q6, false, aim_st)
            local p = services.reaim_target(reaim_w, sh_q6, rows_q6, 160, 'en', false, services.REAIM_AFTER, nil, st_f)
            if tk <= 16 then
                assert(st_f == false and is_f == true and p == nil,
                    "P1.1 expected NO stall/reaim during 15s reload window at tk=" .. tk)
            end
            if p then
                assert(tk > 16, "P1.1 reaim triggered too early at tk=" .. tk)
                if not pick_24 then pick_24 = p end
            end
        end
        assert(pick_24 == 'en', "Q06.2 expected reaim pick='en' by 24s, got " .. tostring(pick_24))

        -- Artillery range (> 280m) needs >= 33s; 25s silence stays firing=true
        local aim_art = {}
        for tk = 1, 26 do
            local st_a = services.fire_stalled(aim_art, sh_q6, 420)
            assert(st_a == false and services.firing(sh_q6, false, aim_art) == true,
                "P1.1 artillery must NOT stall at tk=" .. tk)
        end

        -- Control: da=-1 each tick -> firing=true and reaim=nil across 24 ticks
        local aim_ctrl = {}
        local reaim_ctrl = {}
        for tk = 1, 24 do
            local r_ok = {n='sh', side=1, men=60, mv=false, m=false, fire=true, a=30 - tk, t='en', x=0, z=0, b=0}
            local st_ok = services.fire_stalled(aim_ctrl, r_ok, 160)
            assert(services.firing(r_ok, false, aim_ctrl) == true, "Q06.2 control da=-1 expected firing=true")
            assert(services.reaim_target(reaim_ctrl, r_ok, rows_q6, 160, 'en', false, services.REAIM_AFTER, nil, st_ok) == nil,
                "Q06.2 control da=-1 expected reaim=nil")
        end

        -- Full adapter Q06.2 / P1.1 test: 15s under hold does NOT spuriously reaim; 24s triggers attack_ranged
        local sh_a6 = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=160, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e_a6 = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=100, width=24}
        local r_sha6 = {n='sh', side=1, men=60, mv=false, m=false, fire=true, a=20, t='en', x=0, z=0, b=0}
        local r_ea6 = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=100}
        local env62 = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh_a6)}},
            enemy_units = {{name='en', unit=H.make_unit(e_a6)}},
            rows_fn = function() return {r_sha6, r_ea6} end,
            batch = 'q062',
        })
        env62.tick(doc('q062', 1, "unit sh hold"))
        local ar_q6 = nil
        for mv = 2, 24 do
            local r = env62.tick(doc('q062', mv, "unit sh keep"))
            for _, c in ipairs(r.calls) do
                if c.op == 'attack_ranged' then
                    assert(mv > 16, "P1.1 adapter spuriously triggered attack_ranged during 15s reload at mv=" .. mv)
                    if not ar_q6 then ar_q6 = mv end
                end
            end
        end
        assert(ar_q6 ~= nil and ar_q6 == 24, "Q06.2 adapter expected reaim at mv=24, got mv=" .. tostring(ar_q6))

        -- Q05.8b: shooter attack walk -> run NOT swallowed by services.changed or adapter
        assert(services.changed({kind='attack', target='en', run=false}, {kind='attack', target='en', run=true}, true) == true,
            "Q05.8b shooter walk->run must return changed=true")
        assert(services.changed({kind='attack', target='en', run=true}, {kind='attack', target='en', run=true}, true) == false,
            "Q05.8b same attack+run must return changed=false")
        local sh_b = {name='sh', men=60, routing=false, shattered=false, ammo=20, range=80, melee=false, bearing=0, moving=false, x=0, z=0, width=24}
        local e_b = {name='en', men=60, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=180, moving=false, x=0, z=200, width=24}
        local r_shb = {n='sh', side=1, men=60, mv=false, m=false, fire=false, a=20, t='', x=0, z=0, b=0}
        local r_eb = {n='en', side=2, men=60, r=false, s=false, v=true, x=0, z=200}
        local env58b = H.new_env({
            own_units = {{name='sh', unit=H.make_unit(sh_b)}},
            enemy_units = {{name='en', unit=H.make_unit(e_b)}},
            rows_fn = function() return {r_shb, r_eb} end,
            batch = 'q058b',
        })
        env58b.tick(doc('q058b', 1, "unit sh attack en 0"))
        local r_run = env58b.tick(doc('q058b', 2, "unit sh attack en 1"))
        local ran_b = false
        for _, c in ipairs(r_run.calls) do if c.op == 'attack_ranged' and c.run == true then ran_b = true end end
        assert(ran_b == true, "Q05.8b adapter expected attack_ranged(run=true) on walk->run")

        -- Q05.8c / P2.5: exact 22.5 deg (>= 22.5) executes move_formation while 22.4 deg (< 22.5) halts
        local inf_c = {name='inf', men=100, routing=false, shattered=false, ammo=0, range=0, melee=false, bearing=93.0, moving=false, x=0, z=0, width=24}
        local r_infc = {n='inf', side=1, men=100, mv=false, m=false, fire=false, a=0, x=0, z=0, b=93.0}
        local env58c = H.new_env({
            own_units = {{name='inf', unit=H.make_unit(inf_c)}},
            enemy_units = {},
            rows_fn = function() return {r_infc} end,
            batch = 'q058c',
        })
        local rc_sub = env58c.tick(doc('q058c', 1, "unit inf hold face 115.40"))
        local halted_sub, formed_sub = false, false
        for _, c in ipairs(rc_sub.calls) do
            if c.op == 'halt' then halted_sub = true end
            if c.op == 'move_formation' then formed_sub = true end
        end
        assert(halted_sub and not formed_sub, "P2.5 22.4 deg hold face change (< 22.5) must halt without move_formation")
        local env58c_eq = H.new_env({
            own_units = {{name='inf', unit=H.make_unit(inf_c)}},
            enemy_units = {},
            rows_fn = function() return {r_infc} end,
            batch = 'q058ceq',
        })
        local rc = env58c_eq.tick(doc('q058ceq', 1, "unit inf hold face 115.50"))
        local formed_c = false
        for _, c in ipairs(rc.calls) do
            if c.op == 'move_formation' and math.abs(c.face - 115.5) < 0.01 then formed_c = true end
        end
        assert(formed_c == true, "P2.5 exact 22.5 deg hold face change (>= 22.5) must call move_formation")

        return true
    end
    """)
    assert fn(H, txt_att_sf, txt_keep_sf, txt_att_ok) is True
