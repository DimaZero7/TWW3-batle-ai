"""The operative's parcel to a tactician (design/tactic "Посылка от оперативника", the user's decisions 30-31.10): one
a group, renewed by every new step of the operative.

    my slots     [R, N] bool, 1-10 of my side's slots (the working size of the drills 2-4)
    target       [R, N] bool, the enemy's slots; may be all zeros ("hold the point" without a target)
    centre       x, z of the zone's middle
    turn         sin, cos: where "up" is - the group's map stands the same way
    form         "line" / "square" (2 positions 0 / 1; the tiles: zone.grid)
    group        the group's number, constant while the operative keeps the group (for memory)
vector(): S + S + 7 numbers. There is no width or depth: the code works them out from n and the form.

The parcel is checked on the way in (check): a bad parcel is the operative's (or the generator's) error, the tactician
does not mend it - my slots alive and my side's, each unit in one group only, the zone inside the field, the target
connected by the squares' rule and its frame inside the near window's 30 x 30 cells; the new zone not farther than half
the near window's side from the group's centre. random() - a simple generator of correct parcels for the tests (the
school's generator comes later).

The squares' rule (target_boxes, connected): round each target unit a square SQUARE x SQUARE m (80) in the zone's
axes from its centre (a formation wider than SQUARE: its extent + PAD m each side); two units are one group when their
squares touch or overlap, and in a chain. The frame: the boxes' bounding rectangle.
"""
from dataclasses import dataclass

import torch

from net.tactic import cfg
from net.unit import zmap as Z


class ParcelError(ValueError):
    """A parcel that breaks the format: the error of the level above (the operative / the generator)."""


@dataclass
class Parcel:
    bi: torch.Tensor        # [R] long: the battle of each group
    mine: torch.Tensor      # [R, N] bool
    target: torch.Tensor    # [R, N] bool
    cx: torch.Tensor        # [R]
    cz: torch.Tensor
    sin: torch.Tensor
    cos: torch.Tensor
    line: torch.Tensor      # [R] bool: the form "line" (else "square")
    group: torch.Tensor     # [R] long

    def heading(self):
        """[R] the zone's turn as a bearing (degrees clockwise from +z, as the simulator's)."""
        return torch.remainder(torch.rad2deg(torch.atan2(self.sin, self.cos)), 360.0)

    def vector(self):
        """[R, S + S + 7] the parcel as numbers: my slots, the target, centre x, z, sin, cos, line, square, group."""
        f = self.mine.float()
        return torch.cat([f, self.target.float(), torch.stack([self.cx, self.cz, self.sin, self.cos,
                                                               self.line.float(), (~self.line).float(),
                                                               self.group.float()], 1)], 1)

    def take(self, k):
        """The parcel of groups k (an index / slice / mask)."""
        return Parcel(*(getattr(self, n)[k] for n in self.__dataclass_fields__))

    @staticmethod
    def make(bi, mine, target, cx, cz, heading_deg, line=False, group=0, n=None, device="cpu"):
        """One group's parcel from plain numbers: mine / target slot lists (n: the battle's slots) or [N] bool masks;
        heading in degrees."""
        def mask(v):
            if torch.is_tensor(v) and v.dtype == torch.bool:
                return v.view(1, -1).to(device)
            m = torch.zeros((1, n), dtype=torch.bool, device=device)
            if len(v):
                m[0, torch.as_tensor(list(v), device=device)] = True
            return m
        if n is None:
            n = next(v.numel() for v in (mine, target) if torch.is_tensor(v) and v.dtype == torch.bool)
        h = torch.tensor([float(heading_deg)], device=device) * (torch.pi / 180)
        t = lambda v, dt=torch.float32: torch.tensor([v], dtype=dt, device=device)      # noqa: E731
        return Parcel(t(int(bi), torch.long), mask(mine), mask(target), t(float(cx)), t(float(cz)),
                      torch.sin(h), torch.cos(h), t(bool(line), torch.bool), t(int(group), torch.long))

    @staticmethod
    def cat(parcels):
        return Parcel(*(torch.cat([getattr(p, n) for p in parcels]) for n in Parcel.__dataclass_fields__))


def frame_axes(x, z, b, front, depth, cx, cz, heading):
    """(s, f, hs, hf) [R, ...]: centres in the zone's frame and the half extents of the formations (turned rectangles)
    along its axes."""
    s, f = Z.local(x, z, cx[:, None], cz[:, None], heading[:, None])
    a = (b - heading[:, None]) * (torch.pi / 180)
    ca, sa = torch.cos(a).abs(), torch.sin(a).abs()
    hs = front / 2 * ca + depth / 2 * sa
    hf = front / 2 * sa + depth / 2 * ca
    return s, f, hs, hf


def target_boxes(raw, parcel, sel=None):
    """(s, f, hs, hf, on) [R, N]: each target unit's box of the squares' rule in the zone's axes (module doc); on: the
    target units counted (sel [R, N]; None: the parcel's target, alive and seen by my side)."""
    from net.tactic import raw as TR
    c = cfg()
    S = raw[parcel.bi]
    on = parcel.target & (S[..., TR.I["alive"]] > 0) & (S[..., TR.I["vis"]] > 0) if sel is None else sel
    s, f, hs, hf = frame_axes(S[..., TR.I["x"]], S[..., TR.I["z"]], S[..., TR.I["b"]], S[..., TR.I["front"]],
                              S[..., TR.I["depth"]], parcel.cx, parcel.cz, parcel.heading())
    half, pad = float(c["square_m"]) / 2, float(c["square_pad_m"])
    hs = torch.where(2 * hs > 2 * half, hs + pad, torch.full_like(hs, half))
    hf = torch.where(2 * hf > 2 * half, hf + pad, torch.full_like(hf, half))
    return s, f, hs, hf, on


def connected(s, f, hs, hf, on, tol=1e-6):
    """[R] bool: the boxes on (at least one; none: True) form one group - touching or overlapping, in a chain."""
    if on.device.type == "cpu":
        cols = on.any(0).nonzero(as_tuple=True)[0]
        if cols.numel() <= 1:
            return on.new_ones(on.shape[0])
        if cols.numel() < on.shape[1]:
            s, f, hs, hf, on = (x.index_select(1, cols) for x in (s, f, hs, hf, on))
    R, N = on.shape
    touch = ((s[:, :, None] - s[:, None, :]).abs() <= hs[:, :, None] + hs[:, None, :] + tol) & \
            ((f[:, :, None] - f[:, None, :]).abs() <= hf[:, :, None] + hf[:, None, :] + tol)
    touch = touch & on[:, :, None] & on[:, None, :]
    first = on.float().argmax(1)
    reach = torch.zeros_like(on)
    reach[torch.arange(R, device=on.device), first] = True
    reach = reach & on
    for _ in range(N):
        nxt = reach | (touch & reach[:, :, None]).any(1)
        if torch.equal(nxt, reach):
            break
        reach = nxt
    return (reach == on).all(1) | ~on.any(1)


def frame_size(s, f, hs, hf, on):
    """([R], [R]) the width and depth of the target's frame (the boxes' bounding rectangle in the zone's axes; 0 none)."""
    big = 1e9
    lo_s = torch.where(on, s - hs, torch.full_like(s, big)).amin(1)
    hi_s = torch.where(on, s + hs, torch.full_like(s, -big)).amax(1)
    lo_f = torch.where(on, f - hf, torch.full_like(f, big)).amin(1)
    hi_f = torch.where(on, f + hf, torch.full_like(f, -big)).amax(1)
    any_ = on.any(1)
    return torch.where(any_, hi_s - lo_s, torch.zeros_like(lo_s)), torch.where(any_, hi_f - lo_f, torch.zeros_like(lo_f))


def find_orphans(raw, parcel, own_side=None):
    """Find live own-side units not assigned to any row in `parcel.mine`: returns `{battle_idx: [slot, ...]}`.

    `own_side`: int, `[B]` tensor of side ids, or None (inferred per battle from `parcel.mine` when non-empty).
    """
    from net.tactic import raw as TR
    B, N = int(raw.shape[0]), int(raw.shape[1])
    alive = raw[..., TR.I["alive"]] > 0
    side = raw[..., TR.I["side"]].round().long()
    cnt = torch.zeros((B, N), dtype=torch.long, device=raw.device)
    if parcel is not None and parcel.bi.shape[0] > 0:
        cnt.index_add_(0, parcel.bi, parcel.mine.long())

    if own_side is not None:
        if torch.is_tensor(own_side):
            own_s = own_side.to(device=raw.device, dtype=torch.long).view(B)
        else:
            own_s = torch.full((B,), int(own_side), dtype=torch.long, device=raw.device)
    else:
        own_s = torch.zeros((B,), dtype=torch.long, device=raw.device)
        if parcel is not None and parcel.bi.shape[0] > 0:
            row_s = torch.where(parcel.mine, side[parcel.bi], torch.zeros_like(side[parcel.bi])).amax(1)
            own_s.scatter_reduce_(0, parcel.bi, row_s, reduce="amax", include_self=True)

    is_orphan = alive & (own_s[:, None] > 0) & (side == own_s[:, None]) & (cnt == 0)
    orphans = {}
    for b, s_idx in is_orphan.nonzero(as_tuple=False).tolist():
        orphans.setdefault(b, []).append(s_idx)
    return orphans


def audit(
    raw,
    parcel,
    field=None,
    groups_of_battle=True,
    near_rule=True,
    *,
    own_side=None,
    pre_widen_parcel=None,
    is_t0=False,
):
    """Comprehensive diagnostic audit of active parcels covering all 4 Q07.6 blind spots:
      1. `is_t0=True`: initial t=0 strategist/start parcels;
      2. `pre_widen_parcel`: post-apply `widen=True` target mutations breaking connectivity/compactness;
      3. `orphans`: live own units with `member == -1` (absent from every active `mine` row);
      4. `dead_in_mine`: dead slots remaining True in active `mine` rows (e.g. `task=False` KEEP rows).
    Read-only: never mutates `raw` or `parcel`."""
    from net.tactic import raw as TR
    R = int(parcel.bi.shape[0]) if parcel is not None else 0
    errs = check(raw, parcel, field=field, groups_of_battle=groups_of_battle, near_rule=near_rule) if R > 0 else []

    dead_in_mine = {}
    if R > 0:
        S = raw[parcel.bi]
        alive = S[..., TR.I["alive"]] > 0
        dead_m = parcel.mine & ~alive
        for r, s_idx in dead_m.nonzero(as_tuple=False).tolist():
            dead_in_mine.setdefault(r, []).append(s_idx)

    orphans = find_orphans(raw, parcel, own_side=own_side)

    widen_errors = []
    if pre_widen_parcel is not None and R > 0 and pre_widen_parcel.bi.shape[0] > 0:
        pre_errs = check(raw, pre_widen_parcel, field=field, groups_of_battle=False, near_rule=near_rule)
        pre_bi_g = torch.stack((pre_widen_parcel.bi, pre_widen_parcel.group), dim=1).tolist()
        pre_tgt_cpu = pre_widen_parcel.target.cpu()
        pre_map = {
            (pbi, pg): (pre_tgt_cpu[rp], set(pre_errs[rp]))
            for rp, (pbi, pg) in enumerate(pre_bi_g)
        }
        cur_bi_g = torch.stack((parcel.bi, parcel.group), dim=1).tolist()
        cur_tgt_cpu = parcel.target.cpu()
        for r, (cbi, cg) in enumerate(cur_bi_g):
            key = (cbi, cg)
            if key not in pre_map:
                continue
            pre_tgt, pre_e = pre_map[key]
            if not torch.equal(cur_tgt_cpu[r], pre_tgt):
                new_e = [msg for msg in errs[r] if msg not in pre_e]
                if new_e:
                    widen_errors.append({
                        "row": r,
                        "bi": key[0],
                        "group": key[1],
                        "errors": new_e,
                    })

    t0_errors = [list(e) for e in errs] if is_t0 else []
    n_err_rows = sum(1 for e in errs if e)
    n_orphans = sum(len(v) for v in orphans.values())
    n_dead_in_mine = sum(len(v) for v in dead_in_mine.values())
    total_defects = n_err_rows + n_orphans
    _drift_prefixes = (
        "target not connected",
        "target not compact:",
        "the zone farther than half the window from the group",
    )
    n_structural_rows = 0
    n_keep_drift_rows = 0
    keep_drift_rows = []
    for r, e in enumerate(errs):
        if not e:
            continue
        if (not is_t0) and (r not in dead_in_mine) and all(msg.startswith(_drift_prefixes) for msg in e):
            n_keep_drift_rows += 1
            keep_drift_rows.append(int(r))
        else:
            n_structural_rows += 1
    n_structural_errors = n_structural_rows + n_orphans + n_dead_in_mine + len(widen_errors)
    return {
        "ok": total_defects == 0 and n_dead_in_mine == 0 and len(widen_errors) == 0,
        "total_defects": total_defects,
        "n_structural_errors": n_structural_errors,
        "n_structural_rows": n_structural_rows,
        "n_keep_drift_rows": n_keep_drift_rows,
        "keep_drift_rows": keep_drift_rows,
        "n_parcels": R,
        "parcel_errors": errs,
        "n_parcel_error_rows": n_err_rows,
        "is_t0": bool(is_t0),
        "t0_errors": t0_errors,
        "n_t0_error_rows": sum(1 for e in t0_errors if e),
        "widen_errors": widen_errors,
        "n_widen_errors": len(widen_errors),
        "orphans": orphans,
        "n_orphans": n_orphans,
        "dead_in_mine": dead_in_mine,
        "n_dead_in_mine": n_dead_in_mine,
        "keep_dead_rows": sorted(dead_in_mine.keys()),
    }


def check(raw, parcel, field=None, groups_of_battle=True, near_rule=True, *,
          strict_audit=False, own_side=None, pre_widen_parcel=None, is_t0=False):
    """The parcel's errors: a list per group of the rules it breaks (empty: correct). raw [B, N, len(tactic.raw.RAW)];
    field: {cx, cz, b, front, depth} [B] the playable field of each battle as a turned rectangle (None: not checked);
    groups_of_battle: also 'a unit in one group only' across the parcel's groups of a battle; near_rule: the new zone not
    farther than half the near window's side from the group's actual centre. Every rule is read for all the groups at
    once and brought to the host once (a group's own reading a GPU round trip each made the general battles crawl);
    the texts are written only for the groups that break one.
    With `strict_audit=True`, returns the structured `audit(...)` dict covering t=0, widen, orphans, and dead-in-mine."""
    if strict_audit:
        return audit(
            raw, parcel, field=field, groups_of_battle=groups_of_battle, near_rule=near_rule,
            own_side=own_side, pre_widen_parcel=pre_widen_parcel, is_t0=is_t0,
        )
    from net.tactic import raw as TR
    from net.tactic import zone as ZN
    c = cfg()
    R = parcel.bi.shape[0]
    if R == 0:
        return []
    S = raw[parcel.bi]
    alive = S[..., TR.I["alive"]] > 0
    side = S[..., TR.I["side"]]
    n = parcel.mine.sum(1)
    my_side = torch.where(parcel.mine, side, torch.zeros_like(side)).amax(1)
    max_group = int(c["max_group"])
    bad_mine = parcel.mine & (~alive | (side != my_side[:, None]))
    bad_target = parcel.target & ((side == my_side[:, None]) | (side <= 0))
    tiles = ZN.Tiles.of(parcel)
    s, f, hs, hf, on = target_boxes(raw, parcel)
    ok_conn = connected(s, f, hs, hf, on)
    w, d = frame_size(s, f, hs, hf, on)
    size = tiles.near_size()
    loose = (w > size + 1e-3) | (d > size + 1e-3)
    twice = torch.zeros_like(parcel.mine)
    if groups_of_battle:
        B = int(raw.shape[0])
        cnt = torch.zeros((B, parcel.mine.shape[1]), device=parcel.mine.device).index_add_(0, parcel.bi,
                                                                                          parcel.mine.float())
        twice = cnt[parcel.bi] > 1
    outside = torch.zeros_like(ok_conn)
    if field is not None:
        fx, fz, fb = field["cx"][parcel.bi], field["cz"][parcel.bi], field["b"][parcel.bi]
        ff, fd = field["front"][parcel.bi], field["depth"][parcel.bi]
        hw0, hw1 = tiles.front / 2, tiles.depth / 2
        head = parcel.heading()
        sx, sf = hw0.new_tensor([[-1, -1, 1, 1], [-1, 1, -1, 1]])
        x, z = Z.world(sx[:, None]*hw0, sf[:, None]*hw1, parcel.cx, parcel.cz, head)
        ls, lf = Z.local(x, z, fx, fz, fb)
        outside = ((ls.abs() > ff / 2 + 1e-3) | (lf.abs() > fd / 2 + 1e-3)).any(0)
    far_g = torch.zeros_like(ok_conn)
    if near_rule:
        x, z = S[..., TR.I["x"]], S[..., TR.I["z"]]
        m = (parcel.mine & alive).float()
        k = m.sum(1).clamp(min=1)
        gx, gz = (x * m).sum(1) / k, (z * m).sum(1) / k
        if field is not None:
            # Routing units keep running past the playable field border toward map exit (sim/movement.py),
            # where no legal zone can sit; measure near_rule from the group's centroid clamped into the field.
            ls_g, lf_g = Z.local(gx, gz, fx, fz, fb)
            ls_g = torch.maximum(torch.minimum(ls_g, ff / 2), -ff / 2)
            lf_g = torch.maximum(torch.minimum(lf_g, fd / 2), -fd / 2)
            gx, gz = Z.world(ls_g, lf_g, fx, fz, fb)
        far_g = (torch.sqrt((gx - parcel.cx) ** 2 + (gz - parcel.cz) ** 2) > size / 2 + 1e-3) & (m > 0).any(1)
    n_l = n.tolist()
    flags = torch.stack([(n < 1) | (n > max_group), bad_mine.any(1), bad_target.any(1), ~ok_conn, loose,
                         twice.any(1), outside, far_g], 1)
    errs = [[] for _ in range(R)]
    bad_rows = flags.any(1).nonzero()[:, 0].tolist()
    if not bad_rows:
        return errs
    fl = flags.tolist()
    for r in bad_rows:
        e = errs[r]
        if fl[r][0]:
            e.append(f"my slots: {int(n_l[r])} (1-{c['max_group']})")
        if fl[r][1]:
            e.append(f"my slots not alive or not one side: {bad_mine[r].nonzero()[:, 0].tolist()}")
        if fl[r][2]:
            e.append(f"target slots not the enemy's: {bad_target[r].nonzero()[:, 0].tolist()}")
        if fl[r][3]:
            e.append("target not connected (squares' rule)")
        if fl[r][4]:
            e.append(f"target not compact: frame {float(w[r]):.0f} x {float(d[r]):.0f} m > window "
                     f"{float(size[r]):.0f} m")
        if fl[r][5]:
            e.append(f"a unit in two groups: {twice[r].nonzero()[:, 0].tolist()}")
        if fl[r][6]:
            e.append("zone outside the field")
        if fl[r][7]:
            e.append("the zone farther than half the window from the group")
    return errs


def ensure(raw, parcel, field=None, **kw):
    """check(); raise ParcelError on the first group with errors."""
    for r, e in enumerate(check(raw, parcel, field, **kw)):
        if e:
            raise ParcelError(f"group {r} (battle {int(parcel.bi[r])}): " + "; ".join(e))


def random(raw, gen, b=None, side=None, sizes=(1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 10), no_target=0.15, tries=50,
           group=0):
    """A correct random parcel (one group) of a battle's raw state [B, N, RAW] (torch.Generator gen): a side's seed unit
    and its nearest alive units (n from sizes), the zone centred on them, turned to the target (or to the nearest enemy,
    or anyhow), a form at random; the target a visible enemy and the enemies touching it by the squares' rule, as long
    as the frame fits; None when no correct one is found."""
    from net.tactic import raw as TR
    from net.tactic import zone as ZN
    B, N = raw.shape[:2]
    dev = raw.device
    for _ in range(tries):
        bb = int(torch.randint(B, (1,), generator=gen)) if b is None else int(b)
        R = raw[bb]
        alive = R[:, TR.I["alive"]] > 0
        sd = R[:, TR.I["side"]]
        sides = [s for s in (1, 2) if bool((alive & (sd == s)).any())] if side is None else [side]
        if not sides:
            continue
        s = sides[int(torch.randint(len(sides), (1,), generator=gen))]
        own = (alive & (sd == s) & ~(R[:, TR.I["r"]] > 0)).nonzero()[:, 0]
        if own.numel() == 0:
            continue
        seed = own[int(torch.randint(own.numel(), (1,), generator=gen))]
        n = min(int(sizes[int(torch.randint(len(sizes), (1,), generator=gen))]), own.numel())
        x, z = R[:, TR.I["x"]], R[:, TR.I["z"]]
        d = (x[own] - x[seed]) ** 2 + (z[own] - z[seed]) ** 2
        mine_i = own[d.argsort()[:n]]
        gx, gz = float(x[mine_i].mean()), float(z[mine_i].mean())
        foes = (alive & (sd != s) & (sd > 0) & (R[:, TR.I["vis"]] > 0)).nonzero()[:, 0]
        target_i = []
        heading = float(torch.rand(1, generator=gen)) * 360.0
        line = bool(torch.rand(1, generator=gen) < 0.5)
        if foes.numel():
            fd = (x[foes] - gx) ** 2 + (z[foes] - gz) ** 2
            near = foes[fd.argmin()]
            heading = float(torch.rad2deg(torch.atan2(x[near] - gx, z[near] - gz))) % 360.0
            if float(torch.rand(1, generator=gen)) >= no_target:
                t0 = foes[int(torch.randint(foes.numel(), (1,), generator=gen))]
                target_i = [int(t0)]
        p = Parcel.make(bb, mine_i.tolist(), [], gx, gz, heading, line, group, n=N, device=dev)
        if target_i:
            # grow the target by the squares' rule from its seed, while the frame fits
            p.target[0, target_i[0]] = True
            cand = torch.zeros((1, N), dtype=torch.bool, device=dev)
            cand[0, foes] = True
            sz = float(ZN.Tiles.of(p).near_size()[0])
            for _k in range(N):
                s_, f_, hs, hf, on = target_boxes(raw, p, sel=cand)
                t = p.target[0]
                touch = ((s_[0, :, None] - s_[0, None, :]).abs() <= hs[0, :, None] + hs[0, None, :]) & \
                        ((f_[0, :, None] - f_[0, None, :]).abs() <= hf[0, :, None] + hf[0, None, :])
                grow = cand[0] & ~t & (touch & t[None, :]).any(1)
                if not bool(grow.any()):
                    break
                j = int(grow.nonzero()[0, 0])
                t2 = t.clone()
                t2[j] = True
                w, dd = frame_size(s_, f_, hs, hf, t2[None])
                if float(w[0]) > sz or float(dd[0]) > sz:
                    cand[0, j] = False
                    continue
                p.target[0] = t2
        if not any(check(raw, p, groups_of_battle=False)[0]):
            return p
    return None
