"""The operative's whole input of B battles (plan.md "Вход"; the network's side: net.py):

    rows [B, K, 185], mask, slot, who [B, K]   every own alive unit (routing too) by slot, then every seen enemy by slot,
                                 K = 40 (20 + 20); the tactician's row formula (tactic/rows.row, not changed) with the
                                 origin at the unit itself (right / forward 0, the height 0) in the field's axes: the
                                 frozen 'Анализ отряда' never saw +-10. Own units are 'own in my group' (the operative
                                 commands them all), enemies 'enemy other'
    J [B, K, RAW]                the rows' raw state (for the map, the walk)
    place [B, K, 3]              frame.place: right, forward / 1024 m, the height / 20 m
    prev [B, K, 14]              groups.prev: my unit's group, an enemy's target-of
    map [B, 33, 32, 32]          the whole field in the field's axes, a cell of 64 m (layers: LAYERS; the cards' layers
                                 zeros until net paints them), cover [B, K, 32, 32] the cells' shares of the rows
    tokens [B, G, 10]            groups.numbers; members, targets [B, G, K] bool: the rows of each group's members / target
    numbers [B, 1]               the groups busy / G
    command [B, 7]               the order from above (verb 4 + pace 3: tactic/decide.order_vec), the case's for now

One function on the simulator's raw state and on the bridge's (bridge/companion/operative_input.py).
"""
import torch

from net.operative import cfg
from net.operative import frame as FR
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import windows as W
from net.unit import zmap as Z


def layers(card=8):
    return (("mine", "mine_cos", "mine_sin", "enemy", "enemy_cos", "enemy_sin")
            + tuple(f"card_mine{i}" for i in range(card)) + tuple(f"card_enemy{i}" for i in range(card))
            + ("zones",) + W.TERRAIN + W.FIRE)


LAYERS = layers()
LI = {n: i for i, n in enumerate(LAYERS)}


def select(raw, side, K=None):
    """(slot [B, K] long -1 empty, who [B, K] long RW.NONE empty)."""
    K = int(K or cfg()["rows"])
    mine, enemy = FR.sides(raw, side)
    B, N = mine.shape
    dev = raw.device
    sl = torch.arange(N, device=dev, dtype=torch.float64)[None].expand(B, N)
    key = torch.full((B, N), float("inf"), dtype=torch.float64, device=dev)
    key = torch.where(enemy, 1e4 + sl, key)
    key = torch.where(mine, sl, key)
    m = min(K, N)
    best = key.topk(m, dim=1, largest=False)
    order = best.values.argsort(1)
    pick = best.indices.gather(1, order)
    ok = best.values.gather(1, order) < float("inf")
    slot = torch.where(ok, pick, torch.full_like(pick, -1))
    if m < K:
        slot = torch.cat([slot, torch.full((B, K - m), -1, dtype=torch.long, device=dev)], 1)
    s0 = slot.clamp(min=0)
    who = torch.where(mine.gather(1, s0), RW.OWN_GROUP, RW.ENEMY_OTHER)
    return slot, torch.where(slot >= 0, who, torch.full_like(who, RW.NONE))


def _map_units(J, mine, enemy, cx, cz, heading, cell, cells):
    """One bounded polygon clip for both unit coverage and all six density channels."""
    col = lambda k: J[..., TR.I[k]]
    rs, rf = Z.local(col("x"), col("z"), cx[:, None], cz[:, None], heading[:, None])
    a = (col("b") - heading[:, None]) * TR.DEG
    out = J.new_zeros((J.shape[0], J.shape[1] + 7, cells, cells))
    bi, k = (mine | enemy).nonzero(as_tuple=True)
    if k.numel():
        fill = col("fill")[bi, k]
        ang = a[bi, k]
        val = torch.stack((fill, fill * torch.cos(ang), fill * torch.sin(ang), torch.ones_like(fill)), 1)
        base = mine[bi, k].long() * 3
        layers = torch.stack((base, base+1, base+2, k+7), 1)
        Z._paint(out.view(-1), out.shape[1], bi, rs[bi, k], rf[bi, k], ang,
                 col("front")[bi, k], col("depth")[bi, k], val, layers, cell[bi], cells)
    return Z._finished(J.device)(out[:, :7]), out[:, 7:]


def build_map(J, mask, who, axes, ground, zones, bounds=None, card_layers=True, *, v2_only=False):
    """(map [B, L, C, C], cover [B, K, C, C]). ground {terr, ...} [B, 1]; zones: groups.zones()."""
    c = cfg()
    C = int(c["cells"])
    B = J.shape[0]
    dev = J.device
    cell = torch.full((B,), float(c["cell_m"]), device=dev)
    cx, cz, hd = axes.cx, axes.cz, axes.heading
    mine = mask & (who == RW.OWN_GROUP)
    enemy = mask & (who == RW.ENEMY_OTHER)
    layer_names = LAYERS if card_layers else layers(card=0)
    li = LI if card_layers else {n: i for i, n in enumerate(layer_names)}
    m = torch.zeros((B, len(layer_names), C, C), device=dev)
    fast = B == 1 and dev.type == "cpu" and not torch.is_grad_enabled()
    if v2_only and (fast or dev.type == "cuda"):
        dn, cover = _map_units(J, mine, enemy, cx, cz, hd, cell, C)
    else:
        roles = torch.where(mine, Z.OWN, torch.where(enemy, Z.ENEMY, Z.NONE))
        dn = W.densities(J, roles, cx, cz, hd, cell, C)
        cover = W.covers(J, mine | enemy, cx, cz, hd, cell, C)
    m[:, li["mine"]:li["mine"] + 3] = dn[:, 3:6]
    m[:, li["enemy"]:li["enemy"] + 3] = dn[:, 0:3]
    m[:, li["zones"]] = W.area_layer(zones, cx, cz, hd, cell, C)
    fld = axes.field if dev.type == "cuda" or bool(axes.field["on"].any()) else None
    can_cache = not torch.is_grad_enabled()
    cached = None
    if can_cache:
        import sim.ground as _GRD
        import sim.terrain as _TER
        # Axes live for one battle. Key static terrain layers across CPU/CUDA and any batch size B
        # using version-free tensor value compares so fresh TR.ground_of(raw) views still hit cache.
        bounds_t = bounds if torch.is_tensor(bounds) else None
        bounds_sc = None if (bounds is None or bounds_t is not None) else float(bounds)
        cur_tensors = (cx, cz, hd, *ground.values(), *(fld or {}).values(), *((bounds_t.to(dev),) if bounds_t is not None else ()))
        maps_sig = tuple(id(mv) for mv in _TER._MAPS)
        key = (
            B, C, dev, float(c["cell_m"]),
            tuple(ground), tuple(fld or ()),
            int(getattr(_GRD, "_LAYERS_VERSION", 0)),
            maps_sig,
            bounds_sc,
        )
        entry = getattr(axes, "_terrain_cache", None)
        if entry is not None and entry[0] == key:
            snaps = entry[1]
            if len(snaps) == len(cur_tensors) and all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(cur_tensors, snaps)):
                if fast:
                    if all(torch.equal(a, b) for a, b in zip(cur_tensors, snaps)):
                        cached = entry
                else:
                    eqs = [torch.eq(a, b).all() for a, b in zip(cur_tensors, snaps)]
                    if not eqs or bool(torch.stack(eqs).all()):
                        cached = entry
    if cached is None:
        h0 = FR.ground_at_g(ground, cx, cz)
        terrain = W.terrain_layers(cx, cz, hd, cell, C, ground, h0, fld, bounds)
        if can_cache:
            axes._terrain_cache = (key, tuple(t.detach().clone() for t in cur_tensors), terrain)
    else:
        terrain = cached[2]
    t0 = li[W.TERRAIN[0]]
    m[:, t0:t0 + 6] = terrain
    f0 = li[W.FIRE[0]]
    if fast:
        I = TR.I
        active = ((mine | enemy) & (J[..., I["range"]] > 0) & (J[..., I["alive"]] > 0)
                  & ~(J[..., I["r"]] > 0) & (J[..., I["ammo"]] > 0))[0]
        J, enemy, mine = J[:, active], enemy[:, active], mine[:, active]
    if J.shape[1]:
        m[:, f0:f0 + 4] = W.fire_layers(J, enemy, mine, cx, cz, hd, cell, C)
    return m, cover


def build(raw, card, side, axes, groups, command, bounds=None, K=None, card_layers=True, *, v2_only=False):
    """raw [B, N, RAW] (tactic.raw), card [B, N, 69], side [B] long, axes (frame.Axes), groups (groups.Groups),
    command [B, 7]. Returns the dict of the module doc."""
    slot, who = select(raw, side, K)
    B, Kk = slot.shape
    s0 = slot.clamp(min=0)
    mask = slot >= 0
    J = raw.gather(1, s0[..., None].expand(B, Kk, raw.shape[-1]))
    zero = torch.zeros((), device=raw.device)
    legacy = {}
    if not v2_only:
        cd = card.gather(1, s0[..., None].expand(B, Kk, card.shape[-1]))
        I = TR.I
        out = RW.row(J, cd, who, J[..., I["x"]], J[..., I["z"]], axes.heading[:, None], J[..., I["gh"]])
        legacy["rows"] = torch.where(mask[..., None], out, zero)
    J = torch.where(mask[..., None], J, zero)
    own_rows = mask & (who == RW.OWN_GROUP)
    enemy_rows = mask & (who == RW.ENEMY_OTHER)
    place = FR.place(raw, axes).gather(1, s0[..., None].expand(B, Kk, 3)) * mask[..., None]
    if not v2_only:
        legacy["prev"] = groups.prev(slot, own_rows, enemy_rows)
    ground = TR.ground_of(raw)
    mp, cover = build_map(J, mask, who, axes, ground, groups.zones(), bounds,
                          card_layers=card_layers, v2_only=v2_only)
    mem = groups.members().gather(2, s0[:, None, :].expand(B, groups.G, Kk)) & own_rows[:, None, :]
    tgt = groups.target.gather(2, s0[:, None, :].expand(B, groups.G, Kk)) & enemy_rows[:, None, :] & \
        groups.on[..., None]
    G = groups.G
    numbers = (groups.on.float().sum(1, keepdim=True) / G)
    return {**legacy, "mask": mask, "slot": slot, "who": who, "J": J, "place": place, "map": mp,
            "cover": cover, "own": own_rows, "enemy": enemy_rows, "tokens": groups.numbers(axes, raw),
            "group_combat": groups.combat_numbers(axes, raw, side),
            "members": mem, "targets": tgt, "numbers": numbers, "command": command}
