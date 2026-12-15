"""The tactician's input one to one between the simulator and the game (CLAUDE.md "Вход сети один в один";
contract/parity.md, section "тактик"): a simulator battle and the bridge's state documents of the same
battle (what the bridge writes: bridge/lua/entries/nn_arena.lua net_rows + apps/bridge fx, abilities_used) give the same raw
state (net/tactic/raw.py through bridge/companion/tactic_input.py) in every column but the known ones (vx, vz, f:
the unit level's view.raw reads them from the simulator; the enemy's button seconds, which its row never shows), and
the same input - rows, the three windows, the numbers - for the same parcels: on a flat field and on a captured map
(the game in the map's coordinates, the simulator in the battle's turned frame; forest, shallow water, trunks, 'cannot
stand', the field's edge). The level's side wrapper (tactic/side.py) with TEACH on both inputs of one battle through
melee and a rout: the same orders in force, mt, the network's extra columns, pair numbers, masks, outputs and unit
script orders (design_attack_v23 section 6 item 8). Needs torch (the container)."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bridge.companion import tactic_input as TI  # noqa: E402
from net.cards import abilities as MA  # noqa: E402
from sim import battle, scenario, terrain  # noqa: E402
from sim.params import load  # noqa: E402
from sim.state import FATIGUE_LEVELS  # noqa: E402
from net.tactic import inputs as IN  # noqa: E402
from net.tactic import parcel as PC  # noqa: E402
from net.tactic import raw as TR  # noqa: E402
from net.tactic import rows as RW  # noqa: E402
from net.tactic import windows as W  # noqa: E402
from net.tactic import zone as ZN  # noqa: E402
from sim import scripts as opponents  # noqa: E402
from net.unit import ckpt as T  # noqa: E402

P = load()
EMP = ["wh_main_emp_cha_general_0", "wh_main_emp_inf_spearmen_0", "wh_dlc04_emp_inf_flagellants_0",
       "wh3_dlc25_emp_inf_nuln_ironsides", "wh_main_emp_cav_demigryph_knights_0"]
SKV = ["wh2_main_skv_cha_warlord_0", "wh2_main_skv_inf_clanrat_spearmen_0", "wh2_dlc12_skv_inf_ratling_gun_0",
       "wh2_main_skv_inf_plague_monk_censer_bearer", "wh2_main_skv_art_warp_lightning_cannon"]
NOT_YET = ()                               # (vx, vz, f: view.shift_velocity, as the bridge)
ROW_NOT_YET = ()


def skirmish(gap=120.0, generals=False, jitter=0.0):
    # jitter: each unit 0.5 or 1.5 x jitter m off the line (a straight line stands exactly between the two rows of
    # its zone - a tie of the nearest cell that float noise of the turned map breaks either way)
    def line(keys, z, b):
        return [{"key": k, "x": -60.0 + 30.0 * i, "z": z + jitter * (0.5 + i % 2), "b": b,
                 **({"general": True} if generals and i == 0 else {})} for i, k in enumerate(keys)]
    return {"attacker": 1, "sides": {1: {"faction": "wh_main_emp_empire", "units": line(EMP, -gap / 2, 0.0)},
                                     2: {"faction": "wh2_main_skv_skaven", "units": line(SKV, gap / 2, 180.0)}}}


def to_game(x, z, place):
    if place is None:
        return x, z
    px, pz, deg = place
    a = math.radians(deg)
    return x * math.cos(a) + z * math.sin(a) + px, -x * math.sin(a) + z * math.cos(a) + pz


def doc_of_sim(st, b, t_ms, own=1, place=None, terrain_path="flat"):
    """The bridge's state document of battle b of a simulator state (what the bridge writes): every present unit's row
    in the game's coordinates (place: the battle laid on the map, terrain.set_map)."""
    u = st.u
    names = [f"u{i}" for i in range(st.N)]
    obs, _ = TR.observe_sim(st, P)
    passports = {**MA.load_spells(), **MA.load()}
    abk = sorted(P.abilities)
    rows, used = [], {}
    for i in range(st.N):
        if int(u["side"][b, i]) == 0:
            continue
        x, z = to_game(float(u["x"][b, i]), float(u["z"][b, i]), place)
        bear = (float(u["b"][b, i]) + (place[2] if place else 0.0)) % 360
        fx = []
        for name in TR.PHASE_KEY:
            if bool(obs["fx"][b, i, TR.EI[name]]):
                fx.append(sorted(TR.phases(name))[0])
        rx = int(obs["rx"][b, i])
        for r, k in enumerate(TR.ability_keys()):
            if rx >> r & 1:
                fx += list(passports[k].get("phases") or (k,))[:1]
        last = {}
        k = 0
        while f"ab{k}" in u:
            j = int(u[f"ab{k}"][b, i])
            k += 1
            if j < 0:
                continue
            ak = abk[j]
            p = passports[ak]
            if p.get("passive"):
                continue
            if float(u[f"ab{k - 1}_on"][b, i]) > 0:
                fx += list(p.get("phases") or (ak,))[:1]
            cd = float(u[f"ab{k - 1}_cd"][b, i])
            if cd > 0:
                last[ak] = t_ms - (p["active_s"] + p["recharge_s"] - cd) * 1000
        if last and int(u["side"][b, i]) == own:
            used[names[i]] = last
        rows.append({"n": names[i], "side": int(u["side"][b, i]), "key": st.keys[b][i], "x": x, "z": z, "b": bear,
                     "men": float(u["men"][b, i]), "hp": float(u["hp"][b, i]), "mp": float(u["mp"][b, i]),
                     "ms": float(u["ms"][b, i]), "r": bool(u["r"][b, i]), "s": bool(u["s"][b, i]),
                     "w": bool(u["w"][b, i]), "m": bool(u["m"][b, i]), "mv": bool(u["mv"][b, i]),
                     "f": bool(u["f"][b, i]), "fire": bool(u["fire"][b, i]), "a": float(u["a"][b, i]),
                     "fat": FATIGUE_LEVELS[int(u["fat"][b, i])], "v": bool(u["vis"][b, i]),
                     "ow": float(u["width"][b, i]), "fx": fx, "tr": bool(obs["fx"][b, i, TR.EI["terror"]]),
                     "hid": bool(obs["fx"][b, i, TR.EI["hidden"]])})
    return {"batch": "parity", "move": int(t_ms // 1000), "t": t_ms, "units": rows, "abilities_used": used,
            "map": terrain_path}


def run_both(st, seconds, seers, place=None, terrain_path="flat", by_side=False):
    """([D, 1, N, RAW] or {side: [D, 1, N, RAW]} the simulator's, {side: [D, 1, N, RAW]} the game's by each side's
    bridge: seers {side: TacticSeer(own=side)})."""
    sim_seers = {s: TR.Seer(P, own=s) for s in seers}
    sim, game = {s: [] for s in seers}, {s: [] for s in seers}
    for s in range(seconds):
        for _ in range(round(1.0 / P.dt)):
            battle.step(st, opponents.nearest(st), P)
        for side, sr in sim_seers.items():
            sim[side].append(sr.raw(st)[:1])
        for side, seer in seers.items():
            game[side].append(seer.raw(doc_of_sim(st, 0, 1000 * (s + 1), own=side, place=place,
                                                  terrain_path=terrain_path)))
    sim_t = {k: torch.stack(v) for k, v in sim.items()}
    game_t = {k: torch.stack(v) for k, v in game.items()}
    if by_side:
        return sim_t, game_t
    return sim_t[1 if 1 in sim_t else next(iter(sim_t))], game_t


FRAME = ("x", "z", "b", "vx", "vz", "terr", "tpx", "tpz", "tpr")    # the battle's frame / the map's: compared through the input


def raw_parity(sim, game, st, frame=True):
    """The raw states agree in every column but NOT_YET (and FRAME when the two are in different frames: frame False);
    the buttons' seconds on the bridge's own units only (an enemy's: the game shows whether it is active, its row
    nothing more)."""
    side = st.u["side"][0]
    for own, g_all in game.items():
        s_all = sim[own] if isinstance(sim, dict) else sim
        for k in TR.RAW:
            if k in NOT_YET or (not frame and k in FRAME):
                continue
            i = TR.I[k]
            a, g = s_all[..., i], g_all[..., i]
            if k.startswith(("a_on", "a_cd")):
                a, g = a[..., side == own], g[..., side == own]
            assert torch.allclose(a, g, atol=2e-3), (own, k, float((a - g).abs().max()))


def parcels(raw, n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = [PC.random(raw, g, group=k) for k in range(n)]
    return [p for p in out if p is not None]


def to_game_parcel(p, place):
    if place is None:
        return p
    x, z = to_game(float(p.cx), float(p.cz), place)
    return PC.Parcel.make(int(p.bi), p.mine[0], p.target[0], x, z, float(p.heading()[0]) + place[2],
                          bool(p.line[0]), int(p.group[0]))


def input_parity(sim, game, st, place=None, bounds=None):
    card = T.cards(st, "cpu")[:1]
    side = st.u["side"][0]
    sim0 = sim[1] if isinstance(sim, dict) else sim
    for d in (5, len(sim0) // 2, len(sim0) - 1):
        for p in parcels(sim0[d], seed=d):
            own_s = int(side[p.mine[0]].max())
            rs = sim[own_s][d] if isinstance(sim, dict) else sim[d]
            rg = game[own_s][d]            # the group's side's own bridge
            q = to_game_parcel(p, place)
            a = IN.build(rs, card, p, ZN.Tiles.of(p), bounds=bounds)
            b = IN.build(rg, card, q, ZN.Tiles.of(q), bounds=bounds)
            assert torch.equal(a["slot"], b["slot"]) and torch.equal(a["who"], b["who"])
            keep = [i for i, n in enumerate(RW.ROW) if n not in ROW_NOT_YET]
            assert torch.allclose(a["rows"][..., keep], b["rows"][..., keep], atol=2e-3), \
                RW.ROW[keep[int((a["rows"][..., keep] - b["rows"][..., keep]).abs().amax((0, 1)).argmax())]]
            for win in ("near", "far", "target"):
                names = W.LAYERS[win]()
                dd = (a[win] - b[win]).abs().amax((0, 2, 3))
                assert float(dd.max()) < 2e-3, (win, names[int(dd.argmax())], float(dd.max()))
                for k in a["cover"]:
                    assert torch.allclose(a["cover"][k], b["cover"][k], atol=2e-3), k
            assert torch.allclose(a["numbers"], b["numbers"], atol=2e-3)
            yield a


def test_the_bridge_gives_the_simulators_input_on_a_flat_field():
    torch.manual_seed(3)
    st = scenario.build([skirmish()], P)
    seers = {k: TI.TacticSeer(allow_flat=True, params=P, own=k) for k in (1, 2)}
    sim, game = run_both(st, 40, seers)
    raw_parity(sim, game, st)
    seen = list(input_parity(sim, game, st, bounds=st.bounds))
    assert len(seen) >= 6
    # the battle went somewhere: melee, effects, the buttons are in the rows
    rows = torch.cat([a["rows"] for a in seen], 1)
    ix = RW.RI
    assert float(rows[..., ix["m"]].max()) == 1.0
    assert float(sim[..., TR.I["e_hold_the_line"]].max()) > 0 and float(sim[..., TR.I["e_lord_near"]].max()) > 0
    assert float(sim[..., TR.I["e_braced"]].max()) > 0 and float(sim[..., TR.I["a_has"]].max()) > 0


def write_map(folder):
    """A 1 m map over -512..512 (h = 0.05 x + 200), forest where z > 380, shallow water where x < 100 and z < 330,
    'cannot stand' 200..230 x 350..380, trunks every 4 m over 120..200 x 400..460, its field -400..400 x -300..500 -
    the companion finds it by its terrain path ('testmap')."""
    g = np.arange(-512.0, 513.0, 1.0)
    Zg, Xg = np.meshgrid(g, g, indexing="ij")
    H = (0.05 * Xg + 200).astype(np.float32)
    G = np.where(Zg > 380, 0, np.where((Xg < 100) & (Zg < 330), 2, 1)).astype(np.uint8)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "heights.npz", height=H, clear=np.ones(H.shape, np.uint8), ground=G,
                        x0=np.float64(-512), z0=np.float64(-512), step=np.float64(1.0))
    blk = ((Xg >= 200) & (Xg <= 230) & (Zg >= 350) & (Zg <= 380)).astype(np.uint8)
    np.savez_compressed(folder / "passable.npz", blocked=blk, x0=np.float64(-512), z0=np.float64(-512),
                        step=np.float64(1.0))
    tx, tz = np.meshgrid(np.arange(120.0, 200.0, 4.0), np.arange(400.0, 460.0, 4.0))
    tx, tz = tx.ravel(), tz.ravel()
    np.savez_compressed(folder / "trees.npz", x=tx, z=tz, y=(0.05 * tx + 200), r=np.full(tx.shape, 0.3),
                        h=np.full(tx.shape, 8.0))
    (folder / "meta.json").write_text(json.dumps({"map": "testmap", "ground_names": ["forest", "grass", "shallow_water"],
                                                  "frame": {"min_x": -400, "max_x": 400, "min_z": -300,
                                                            "max_z": 500}}), encoding="utf-8")
    return folder


def test_the_bridge_gives_the_simulators_input_on_a_map_in_the_games_coordinates(tmp_path):
    folder = write_map(tmp_path / "testmap")
    mid = terrain.load_npz(folder / "heights.npz")
    torch.manual_seed(4)
    st = scenario.build([skirmish(gap=100.0)], P)
    place = (150.0, 380.0, 35.0)            # near the field's top edge (z 500), half in the forest (z > 380)
    terrain.set_map(st, mid, place=tuple(torch.tensor([v]) for v in place))
    seers = {k: TI.TacticSeer(map_root=tmp_path, params=P, own=k) for k in (1, 2)}
    sim, game = run_both(st, 25, seers, place=place, terrain_path="testmap", by_side=True)
    raw_parity(sim, game, st, frame=False)
    seen = list(input_parity(sim, game, st, place=place))
    assert seen
    names = W.near_layers()
    near = torch.cat([a["near"] for a in seen])
    for n in ("forest", "height", "field"):
        assert float(near[:, names.index(n)].abs().max()) > 0, n
    assert float(near[:, names.index("field")].min()) < 0.5       # the field's edge in sight
    assert float(near[:, names.index("forest")].min()) == 0.0
    far = torch.cat([a["far"] for a in seen])
    fl = W.far_layers()
    lit = {n: float(torch.cat([near[:, names.index(n)].flatten(), far[:, fl.index(n)].flatten()]).max())
           for n in ("trunks", "blocked", "shallow")}
    assert all(v > 0 for v in lit.values()), lit


# ------------------------------------------------------------------ the level's side wrapper with TEACH on both sides
def _from_game(x, z, place):
    """The game's map coordinates -> the battle's frame (to_game's inverse)."""
    if place is None:
        return x, z
    px, pz, deg = place
    a = math.radians(deg)
    dx, dz = x - px, z - pz
    return dx * math.cos(a) - dz * math.sin(a), dx * math.sin(a) + dz * math.cos(a)


class _Seat:
    """One side's tactic level and unit script on its own raw state: tactic/side.Side with TEACH every 5 s, the unit
    script (net/unit/scripts.Unit) every second on the frames and orders in force (as lower.Units: a 48 m box where each
    unit stands before its first frame; pace any; its own last order)."""

    def __init__(self, raw, card, bounds):
        from net.tactic import pin as PN
        from net.tactic import side as TS
        from net.unit import scripts as SC
        from sim import orders as O
        self.card, self.bounds = card, bounds
        x, z, b, mine, hide = TS.of_raw(raw, card)
        self.mine = mine
        self.side = TS.Side(PN.player("TEACH")).start(x, z, b, mine, hide)
        self.unit = SC.Unit()
        B, N = mine.shape
        self.area = {"x": x.clone(), "z": z.clone(), "b": b.clone(), "front": torch.full((B, N), 48.0),
                     "depth": torch.full((B, N), 48.0)}
        self.last = O.hold(B, N)
        self.last.kind[:] = O.KEEP
        self.pace = torch.zeros((B, N), dtype=torch.long)

    def tick(self, raw, now):
        from net.tactic import heads as HD
        from net.tactic import orders as OR
        tac = self.side.tick(raw, self.card, self.bounds, now)
        w = tac.areas()
        on = w["on"]
        for k in self.area:
            self.area[k] = torch.where(on, w[k], self.area[k])
        v = tac.view
        fx, view = v["view"].fx, v["view"]
        given = torch.where(v["new_attack"], fx.row_of_slot(v["tgt"]), torch.full_like(v["tgt"], -1))
        from net.tactic import cols as CL
        x = HD.net_inputs(view)
        wi = HD.walk_inputs(fx, given)
        s2 = [CL.COLS.index(n) for n in CL.SIDE_ROW]
        return {"own": OR.own(view.order, view.ctx.prev, fx, view.now, approach=True), "mt": fx.mt, "cols": x["cols"],
                "pair": wi["pair"], "s2_cols": CL.row_cols(fx)[..., s2], "s2_pair": CL.side_pairs(fx),
                "slot": fx.slot, "head": HD.head_free(fx), "open": wi["open"],
                "skill": v["skill"], "tgt": v["tgt"], "side": v["side"], "my": v["my"]}

    def second(self, raw):
        from net.unit import view as V
        o = self.side.tac.orders_of()
        raw_u = raw[..., :TR.BASE].clone()
        raw_u[..., V.I["leash"]] = 0.0
        mine = self.mine & (raw[..., TR.I["alive"]] > 0)
        order = {"skill": torch.where(o["on"], o["skill"], torch.zeros_like(o["skill"])), "area": self.area,
                 "target": torch.where(o["on"], o["tgt"], torch.full_like(o["tgt"], -1)), "pace": self.pace,
                 "last": self.last}
        self.last = self.unit.intend(raw_u, order, mine)
        return self.last, mine


def _same_ticks(a, b, names):
    """{name: (equal unit-ticks, all)} of two ticks' masks and outputs (my-slot order; outputs: the target by name;
    drill T0-2's approach where both records have it)."""
    out = {}
    for k in ("head", "skill", "side") + (("approach",) if "approach" in a and "approach" in b else ()):
        out[k] = (int((a[k] == b[k]).sum()), a[k].numel())
    out["open"] = (int((a["open"] == b["open"]).all(2).sum()), a["head"].numel())
    nm = lambda t: [[names[i] if i >= 0 else "" for i in r] for r in t.tolist()]       # noqa: E731
    ta, tb = nm(a["tgt"]), nm(b["tgt"])
    out["target"] = (sum(x == y for ra, rb in zip(ta, tb) for x, y in zip(ra, rb)), a["tgt"].numel())
    return out


def run_seats(st, seconds, seer, place=None, terrain_path="flat", bounds=None):
    """The battle played by the simulator's seat's unit-script orders (my side; the lord and the enemy under
    'nearest'), the game's seat on the bridge's documents of the same seconds; returns the per-tick and per-second
    comparisons and what the battle went through."""
    from sim import orders as O
    sim_seer = TR.Seer(P)
    card = T.cards(st, "cpu")[:1]
    seats, ticks, secs, seen = None, [], [], {"m": False, "r": False, "attacks": 0}
    names = [f"u{i}" for i in range(st.N)]
    mine_o, mine_m = None, None
    for s in range(seconds):
        for _ in range(round(1.0 / P.dt)):
            o = opponents.nearest(st)
            if mine_o is not None:
                o = O.merge(o, mine_o, mine_m)
            battle.step(st, o, P)
        rs = sim_seer.raw(st)[:1]
        rg = seer.raw(doc_of_sim(st, 0, 1000 * (s + 1), own=1, place=place, terrain_path=terrain_path))
        if seats is None:
            seats = (_Seat(rs, card, bounds), _Seat(rg, seer.card, bounds))
        if s % 5 == 0:
            a, b = seats[0].tick(rs, float(s)), seats[1].tick(rg, float(s))
            for k in ("slot", "my"):
                assert torch.equal(a[k], b[k]), (s, k)
            ticks.append((s, a, b, _same_ticks(a, b, names)))
            seen["attacks"] += int(((a["skill"] == 2) & (a["tgt"] >= 0)).sum())
        (oa, ma), (ob, mb) = seats[0].second(rs), seats[1].second(rg)
        assert torch.equal(ma, mb), s
        secs.append((s, oa, ob, ma))
        mine_o, mine_m = oa, ma
        seen["m"] |= bool((rs[..., TR.I["m"]] > 0).any())
        seen["r"] |= bool((rs[..., TR.I["r"]] > 0).any())
    return ticks, secs, seen


def _orders_same(oa, ob, m, place):
    """[n] my units' unit-script orders equal: kind, target, run exactly; a move's point within 0.05 m and a facing
    within 0.05 deg in the battle's frame."""
    xg, zg = _from_game(ob.x, ob.z, place)
    turn = place[2] if place else 0.0
    face_b = torch.where(ob.face >= 0, torch.remainder(ob.face - turn, 360.0), ob.face)
    dface = (torch.remainder(oa.face - face_b + 180.0, 360.0) - 180.0).abs()
    moves = (oa.kind == 1) | (oa.kind == 3)
    pt = ~moves | (((oa.x - xg).abs() <= 0.05) & ((oa.z - zg).abs() <= 0.05))
    ok = (oa.kind == ob.kind) & (oa.target == ob.target) & (oa.run == ob.run) & pt
    ok = ok & (((oa.face < 0) & (ob.face < 0)) | (dface <= 0.05))
    return ok[m]


def _read(ticks, secs, place):
    eq = {}
    for _, a, b, same in ticks:
        for k, (n, t) in same.items():
            x = eq.setdefault(k, [0, 0])
            x[0] += n
            x[1] += t
    u = [_orders_same(oa, ob, m, place) for _, oa, ob, m in secs]
    eq["unit_orders"] = [int(sum(int(x.sum()) for x in u)), int(sum(x.numel() for x in u))]
    return eq


def _gaps(ticks):
    """{own, cols, pair, s2_cols, s2_pair (drill T0-2's ingredients, tactic/cols.py S2; where a tick has them): the
    largest |sim - game|}; mt equal at every tick."""
    out = {"own": 0.0, "cols": 0.0, "pair": 0.0, "s2_cols": 0.0, "s2_pair": 0.0, "own3": 0.0, "s2": 0.0, "sx": 0.0}
    for s, a, b, _ in ticks:
        for k in out:
            if k in a and a[k].numel():
                out[k] = max(out[k], float((a[k] - b[k]).abs().max()))
        assert torch.equal(a["mt"], b["mt"]), (s, "mt")
    return out


def test_the_side_wrapper_with_teach_gives_the_same_orders_from_the_bridge(tmp_path):
    """tmp/tactic_slice/design_attack_v23.md section 6 item 8: the side wrapper (tactic/side.py) with TEACH ticked on
    the simulator's raw state and on the bridge's documents of the same battle (through melee and a rout) - equal
    own() (with drill T0-2's approach), mt, D2's columns, T0-2's S2 row and pair columns (tactic/cols.py), head-free and
    open masks, outputs (the target by the unit's name) and the unit script's orders: exactly on the flat field; on the
    turned map in >= 0.99 of unit-ticks."""
    torch.manual_seed(5)
    st = scenario.build([skirmish()], P)
    seer = TI.TacticSeer(allow_flat=True, params=P, own=1)
    ticks, secs, seen = run_seats(st, 150, seer, bounds=st.bounds)
    gaps, eq = _gaps(ticks), _read(ticks, secs, None)
    print("flat", seen, gaps, eq)
    assert seen["m"] and seen["r"], seen
    assert all(v <= 2e-3 for v in gaps.values()), gaps
    assert all(n == t for n, t in eq.values()), eq
    # the turned map: the game in the map's coordinates
    folder = write_map(tmp_path / "testmap")
    mid = terrain.load_npz(folder / "heights.npz")
    torch.manual_seed(6)
    st = scenario.build([skirmish(gap=100.0)], P)
    place = (150.0, 380.0, 35.0)
    terrain.set_map(st, mid, place=tuple(torch.tensor([v]) for v in place))
    seer = TI.TacticSeer(map_root=tmp_path, params=P, own=1)
    ticks, secs, seen = run_seats(st, 120, seer, place=place, terrain_path="testmap")
    gaps, eq = _gaps(ticks), _read(ticks, secs, place)
    print("map", seen, gaps, eq)
    assert seen["m"], seen
    assert all(n >= 0.99 * t for n, t in eq.values()), eq
    assert all(v <= 1e-5 for v in gaps.values()), gaps


# ------------------------------------------------------------------ the companion's own path with the trained network
def _weights_path():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / "weights" / "tactic" / "attack1" / "final.pt"


def _weights():
    p = _weights_path()
    if not p.exists():
        pytest.skip(f"no trained tactic weights {p}")
    from net.tactic import ckpt as TC
    net, critic, ck = TC.restore(str(p), "cpu")
    assert critic is None and ck["kind"] == TC.KIND2
    return net.eval()


def run_companion(st, seconds, net, comp, place=None, terrain_path="flat", bounds="map_half"):
    """The simulator's own side (stage0/battle.TacticSide with pin.NetPlayer(net)) plays side 1, 'nearest' side 2, on
    duel.play's clock (each second: raw, the tick every 5 s, the unit script, then the steps); the companion's own path
    (bridge/companion/tactic_chain.TacticChain.decide, what loop.py calls in the game) answers the bridge's document of
    every second. Returns the per-tick and per-second comparisons."""
    from bridge.companion import tactic_chain as TCH
    from net.stage0 import battle as SB
    from net.tactic import pin as PN
    from net.unit import scripts as SC
    from sim import orders as O
    sim_seer = TR.Seer(P)
    card = T.cards(st, "cpu")[:1]
    # Align simulator side config with TacticChain (bridge/companion/tactic_chain.py:213,221) so parity tests equal configs.
    me = SB.TacticSide(
        PN.NetPlayer(net, greedy=True),
        unit_level=SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True),
    )
    me.start(st, P, "cpu", card, None)
    me.wrap.shooter_reeval = True
    me.wrap.shooter_calm = True
    if bounds is None:
        me.bounds = None
    names = [f"u{i}" for i in range(st.N)]
    ticks, secs, seen = [], [], {"m": False, "r": False, "attacks": 0, "orders": 0, "flank": 0}
    for s in range(seconds):
        if bool(st.done.all()):
            break                     # (the battle is over: the simulator's clock stops, the bridge's would go on)
        rs = sim_seer.raw(st)
        a = None
        if s % 5 == 0:
            me.tick(st, rs)
            a = TCH.tick_record(me.tac)
        me.second(st)
        out, _, _ = comp.decide(doc_of_sim(st, 0, 1000 * s, own=1, place=place, terrain_path=terrain_path))
        if s == 0:
            assert torch.equal(comp.side.mine, me.mine) and torch.equal(comp.hide, me.hide)
        b = comp.extra.get("tactic")
        if a is not None:
            assert b is not None, s
            rb = TCH.tick_record(comp.side.tac)
            for k in ("slot", "my"):
                assert torch.equal(a[k], rb[k]), (s, k)
            ticks.append((s, a, rb, _same_ticks(a, rb, names)))
            seen["attacks"] += int(a["new"].sum())
            seen["flank"] += int((a["new"] & (a["approach"] > 0)).sum())
            # the log's attacks by name are the record's
            want = [[names[i], names[t]] for i, t, n in zip(a["my"][0].tolist(), a["tgt"][0].tolist(),
                                                             a["new"][0].tolist()) if n and i >= 0]
            if place is None:
                assert b["attacks"] == want, (s, b["attacks"], want)
        mask = me.mine & (rs[..., TR.I["alive"]] > 0) & ~(rs[..., TR.I["r"]] > 0)
        secs.append((s, me.units.intended, comp.units.intended, mask))
        seen["orders"] += sum(1 for o in out if o["kind"] == "attack")
        for j in range(round(1.0 / P.dt)):
            o = O.merge(me.orders(st, j), opponents.nearest(st), st.u["side"] == 2)
            battle.step(st, o, P)
        seen["m"] |= bool((rs[..., TR.I["m"]] > 0).any())
        seen["r"] |= bool((rs[..., TR.I["r"]] > 0).any())
    return ticks, secs, seen


def _gaps_rows(ticks):
    out = _gaps(ticks)
    out["rows"] = max((float((a["rows"] - b["rows"]).abs().max()) for _, a, b, _ in ticks if "rows" in a), default=0.0)
    for _, a, b, _ in ticks:
        assert torch.equal(a["mask"], b["mask"]) and torch.equal(a["new"], b["new"])
    return out


def test_the_companions_own_path_with_the_trained_network_gives_the_simulators_orders(tmp_path):
    """The chain 'tactic_v2 only' (bridge/companion/tactic_chain.py, loop.load_chain of weights/tactic/attack1/final.pt)
    on the bridge's documents against the simulator's stage0/battle.TacticSide with the same network: equal own(), mt,
    D2's columns, pair numbers and rows (within 1e-5), head-free and open masks, outputs (the target by name), new
    attacks and the unit script's gated orders - exactly on the flat field; on the turned map >= 0.99 of unit-ticks.
    Drill T0-2: the same with a tactic_v3 network sending flank attacks (approach, age into the unit's order), flat."""
    from bridge.companion import loop
    from bridge.companion import tactic_chain as TCH
    net = _weights()
    chain, what = loop.load_chain("formula", str(_weights_path()), None)
    assert isinstance(chain, TCH.TacticChain), what
    torch.manual_seed(5)
    st = scenario.build([skirmish(generals=True)], P)
    comp = TCH.TacticChain(net, params=P, allow_flat=True)
    ticks, secs, seen = run_companion(st, 150, net, comp)
    gaps, eq = _gaps_rows(ticks), _read(ticks, secs, None)
    print("flat", seen, gaps, eq)
    assert seen["m"] and seen["attacks"] > 0, seen
    assert all(v <= 1e-5 for v in gaps.values()), gaps
    assert all(n == t for n, t in eq.values()), eq
    # the turned map: the game in the map's coordinates (no flat bounds on a map: both sides None)
    folder = write_map(tmp_path / "testmap")
    mid = terrain.load_npz(folder / "heights.npz")
    torch.manual_seed(6)
    st = scenario.build([skirmish(gap=100.0, generals=True, jitter=1.0)], P)
    place = (150.0, 380.0, 35.0)
    terrain.set_map(st, mid, place=tuple(torch.tensor([v]) for v in place))
    comp = TCH.TacticChain(net, params=P, map_root=tmp_path, bounds=None)
    ticks, secs, seen = run_companion(st, 120, net, comp, place=place, terrain_path="testmap", bounds=None)
    gaps, eq = _gaps_rows(ticks), _read(ticks, secs, place)
    print("map", seen, gaps, eq)
    assert seen["m"], seen
    assert all(n >= 0.99 * t for n, t in eq.values()), eq
    assert all(v <= 1e-5 for v in gaps.values()), gaps
    # drill T0-2: a tactic_v3 network (the trained pointer, ckpt.from_v2) whose side head always says the target's
    # right - the approach goes through the masks into the unit's order (approach, age, walk guard) and the unit script
    # walks round on both paths: equal own() of 19, S2 columns, the side head's columns, approaches and unit orders
    from net.tactic import ckpt as TC
    from net.tactic import orders as OR
    net3, _ = TC.from_v2(str(_weights_path()), "cpu")
    with torch.no_grad():
        net3.side.l2.bias.zero_()
        net3.side.l2.bias[OR.RIGHT] = 4.0
    net3.eval()
    torch.manual_seed(5)
    st = scenario.build([skirmish(generals=True)], P)
    comp = TCH.TacticChain(net3, params=P, allow_flat=True)
    ticks, secs, seen = run_companion(st, 150, net3, comp)
    gaps, eq = _gaps_rows(ticks), _read(ticks, secs, None)
    print("flat v3", seen, gaps, eq)
    assert seen["flank"] > 0 and "approach" in eq, (seen, eq)
    assert all(v <= 1e-5 for v in gaps.values()), gaps
    assert all(n == t for n, t in eq.values()), eq
