"""Unified 3-level Hybrid Runner shared 1:1 by Simulator (`train_hybrid_ppo.py`) and WH3 Bridge (`HybridChain`).

Architecture (05.12.2026 Hybrid School + Free PPO course):
  - Level 2 (every 15 s): True multi-group `OperativeNet` (`operative_v1`, up to G=40 groups, dynamically builds &
    re-forms groups, assigns form, seed target, turn, 32x32 cell, and verb in {destroy, hold}) with per-battle
    Human Attention Cap (`max_changes=3` on t > 0, cyclic `g_order` to eliminate early-slot bias).
  - Level 3 (every 5 s): Modern `s4_rl_p3` TacticNet (`PN.NetPlayer`) running simultaneously across ALL active groups
    via `LW.Tacticians` (10s HP/MP history, `lord_rescue_open=True`, `pos_reposition_open=True`, per-group shooter
    `legal_ranged` + LOS hysteresis + calm re-evaluation + `apply_blast_stop`, safe for both pure & mixed groups!).
  - Level 4 (every 1 s): `SC.Unit(idle_face_infantry=True, no_shooter_stack=True, shooter_calm=True)` + `reissue.Gate`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from net.operative import army as AM
from net.operative import cfg as ocfg
from net.operative import env as OEN
from net.operative import frame as FR
from net.operative import groups as GR
from net.operative import inputs as OIN
from net.operative import lower as LW
from net.operative import net as ONN
from net.tactic import cfg as tcfg
from net.tactic import decide as DC
from net.tactic import parcel as PC
from net.tactic import pin as PN
from net.tactic import raw as TR
from net.tactic import shootgrp as SG
from net.tactic import side as TS
from net.unit import scripts as SC

HYBRID_VERBS_OPEN = ("destroy", "hold")
HYBRID_MAX_CHANGES = 4


def cyclic_g_order(step_idx: int, G: int) -> List[int]:
    """Deterministic cyclic rotation over active slots [0..11] first so early melee slots never starve shooters/lord."""
    span = min(int(G), 12)
    off = (int(step_idx) * 3) % max(span, 1)
    return [(off + i) % span for i in range(span)] + list(range(span, int(G)))


def command_vec(destroy: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """[B, 7] operative command vector (verb one-hot + pace 'any')."""
    B = int(destroy.shape[0])
    cmd = torch.zeros((B, len(DC.VERBS) + len(DC.PACES)), device=device)
    i_des = DC.VERBS.index("destroy")
    i_hld = DC.VERBS.index("hold")
    i_any = len(DC.VERBS) + DC.PACES.index("any")
    d_b = destroy.bool().to(device)
    cmd[:, i_des] = d_b.float()
    cmd[:, i_hld] = (~d_b).float()
    cmd[:, i_any] = 1.0
    return cmd


def maybe_escalate_attacker(
    attacker: torch.Tensor,
    raw: torch.Tensor,
    destroy: torch.Tensor,
    sec: int,
    *,
    own_side: int = 1,
) -> Tuple[torch.Tensor, bool]:
    """1:1 batched parity with WH3 `HybridChain.decide:184`: if WE are the battle attacker (`attacker == own_side`)
    and started in `hold` (e.g. ranged poke), escalate to `destroy` if enemy refuses to advance and stays undamaged
    past 45s (`min_gap > 170m` and `en_hp > 0.96`). NEVER escalates a battle DEFENDER (`attacker != own_side`)!"""
    if int(sec) < 45:
        return destroy, False
    cand = (attacker == int(own_side)) & (~destroy)
    if not bool(cand.any()):
        return destroy, False
    I = TR.I
    s_n = raw[..., I["side"]].round().long()
    st_n = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0)
    own_st = st_n & (s_n == int(own_side))
    en_st = st_n & (s_n != int(own_side)) & (s_n > 0) & (raw[..., I["vis"]] > 0)
    in_melee = (own_st & (raw[..., I["m"]] > 0)).any(dim=1)
    can_b = cand & (~in_melee) & own_st.any(dim=1) & en_st.any(dim=1)
    if not bool(can_b.any()):
        return destroy, False
    hp_en = raw[..., I["hp"]].clamp(0.0, 1.0)
    en_cnt = en_st.float().sum(dim=1).clamp(min=1.0)
    en_hp_mean = (hp_en * en_st.float()).sum(dim=1) / en_cnt
    x = raw[..., I["x"]].float()
    z = raw[..., I["z"]].float()
    d = torch.sqrt((x[:, :, None] - x[:, None, :]) ** 2 + (z[:, :, None] - z[:, None, :]) ** 2)
    pair = own_st[:, :, None] & en_st[:, None, :]
    min_gap = torch.where(pair, d, torch.full_like(d, 1e6)).amin(dim=(1, 2))
    esc = can_b & (min_gap > 170.0) & (en_hp_mean > 0.96)
    if not bool(esc.any()):
        return destroy, False
    return destroy | esc, True


def strategist_to_groups(
    raw: torch.Tensor,
    card: torch.Tensor,
    G: int,
    own_side: int,
    destroy: torch.Tensor,
    plan_dicts: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    *,
    force_initial_destroy: bool = True,
) -> GR.Groups:
    """True Strategist -> Operative handoff (shared 1:1 by sim & WH3 HybridChain, zero crutches!).

    Translates Strategist's deployed unit positions & BattlePlan into live initial `Groups`
    (left-to-right 2-3 unit infantry wings, reserve/anti pairs, separated shooter batteries, snipers, lord)
    at their exact deployed `(cx, cz, heading)` with plan-consistent verbs (`OBLIQUE` strike wing vs refused wing,
    `HOLD_CREST`/`REVERSE_SLOPE` hold, `ASSAULT` advance), so `OperativeNet` immediately sees Strategist's full
    deployment in `inp['groups']` and continues it natively via `KEEP / MOVE / REFORM`."""
    B, N, _ = raw.shape
    dev = raw.device
    I = TR.I
    groups = GR.Groups.empty(B, N, G, dev)
    v_des = DC.VERBS.index("destroy")
    v_hld = DC.VERBS.index("hold")
    p_any = DC.PACES.index("any")

    alive = (raw[..., I["alive"]] > 0).cpu().numpy()
    side_np = raw[..., I["side"]].round().long().cpu().numpy()
    rout = (raw[..., I["r"]] > 0).cpu().numpy()
    vis = (raw[..., I["vis"]] > 0).cpu().numpy()
    xs = raw[..., I["x"]].float().cpu().numpy()
    zs = raw[..., I["z"]].float().cpu().numpy()
    bs = raw[..., I["b"]].float().cpu().numpy()
    cards_np = card.float().cpu().numpy()
    des_np = destroy.bool().cpu().numpy()

    pref_sz = {"line": 3, "anti": 3, "shooter": 3, "sniper": 2, "art": 3, "fast": 2, "lord": 1}
    max_sz = {"line": 4, "anti": 4, "shooter": 4, "sniper": 3, "art": 4, "fast": 2, "lord": 1}

    for b in range(B):
        own_sl = [i for i in range(N) if alive[b, i] and side_np[b, i] == own_side]
        if not own_sl:
            continue
        en_sl = [i for i in range(N) if alive[b, i] and side_np[b, i] > 0 and side_np[b, i] != own_side and (not rout[b, i]) and vis[b, i]]
        roles = AM.roles(cards_np[b])

        ox = sum(float(xs[b, i]) for i in own_sl) / len(own_sl)
        oz = sum(float(zs[b, i]) for i in own_sl) / len(own_sl)
        if en_sl:
            ex = sum(float(xs[b, i]) for i in en_sl) / len(en_sl)
            ez = sum(float(zs[b, i]) for i in en_sl) / len(en_sl)
            fx, fz = ex - ox, ez - oz
            fn = max(math.hypot(fx, fz), 1e-6)
            fx, fz = fx / fn, fz / fn
        else:
            # No visible enemies (vis == 0): derive forward axis from own deployed bearings (sin(b), cos(b)),
            # falling back to direction toward map center before default E-W so N-S deployments keep intact wings.
            bx = sum(math.sin(math.radians(float(bs[b, i]))) for i in own_sl)
            bz = sum(math.cos(math.radians(float(bs[b, i]))) for i in own_sl)
            bn = math.hypot(bx, bz)
            if bn > 1e-3:
                fx, fz = bx / bn, bz / bn
            elif math.hypot(ox, oz) > 10.0:
                on = math.hypot(ox, oz)
                fx, fz = -ox / on, -oz / on
            else:
                fx, fz = (1.0, 0.0) if own_side == 1 else (-1.0, 0.0)
        rx, rz = fz, -fx  # right lateral axis

        def _lat(i: int) -> float:
            return (float(xs[b, i]) - ox) * rx + (float(zs[b, i]) - oz) * rz

        by_role: Dict[str, List[int]] = {}
        for i in own_sl:
            by_role.setdefault(roles[i], []).append(i)

        plan_b = plan_dicts[b] if (plan_dicts is not None and b < len(plan_dicts)) else None
        oblique_side = int(plan_b.get("oblique_side", 0)) if isinstance(plan_b, dict) else 0
        doctrine = str(plan_b.get("doctrine", "")) if isinstance(plan_b, dict) else ""
        archetype = str(plan_b.get("archetype", "")) if isinstance(plan_b, dict) else ""

        def _fwd(i: int) -> float:
            return (float(xs[b, i]) - ox) * fx + (float(zs[b, i]) - oz) * fz

        # Build clean, spatially contiguous left-to-right groups preserving Strategist's exact layout:
        # - Merge shoulder-to-shoulder `line` + `anti` melee infantry into cohesive spatial wings so flank anti-large
        #   units on opposite ends of the battlefield are NEVER grouped 200m+ apart into a split-brain group!
        # - Split front/rear depth echelons for DEEP_RESERVE and direct-vs-arching shooters so t=0 never scrambles.
        # - Enforce strict spatial contiguity (gap <= 85m, span <= 105m < spread_m=120m) on EVERY role cluster.
        built: List[Tuple[str, List[int]]] = []
        melee_u = sorted(by_role.get("line", []) + by_role.get("anti", []), key=_lat)
        role_stream: List[Tuple[str, List[int]]] = [("melee", melee_u)]
        for r_nm in ("shooter", "sniper", "art", "fast", "lord"):
            role_stream.append((r_nm, sorted(by_role.get(r_nm, []), key=_lat)))

        def _split_spatial(units_lat: List[int], max_gap_m: float = 85.0, max_diam_m: float = 105.0) -> List[List[int]]:
            """Split sorted units into true 2D spatially cohesive clusters (adjacent gap <= max_gap_m AND full 2D
            cluster diameter <= max_diam_m < spread_m=120m across both width and depth!)."""
            if len(units_lat) <= 1:
                return [units_lat] if units_lat else []
            clusters: List[List[int]] = [[units_lat[0]]]
            for u in units_lat[1:]:
                cur = clusters[-1]
                prev_u = cur[-1]
                ux, uz = float(xs[b, u]), float(zs[b, u])
                d_prev = math.hypot(ux - float(xs[b, prev_u]), uz - float(zs[b, prev_u]))
                d_max = max(math.hypot(ux - float(xs[b, m]), uz - float(zs[b, m])) for m in cur)
                if d_prev > max_gap_m or d_max > max_diam_m:
                    clusters.append([u])
                else:
                    cur.append(u)
            return clusters

        for r_nm, us in role_stream:
            if not us:
                continue
            k = pref_sz.get(r_nm, 3)
            mx_sz = max_sz.get(r_nm, 4)
            if archetype == "DEEP_RESERVE" and r_nm == "melee" and len(us) >= 4:
                f_vals = [_fwd(u) for u in us]
                f_mid = 0.5 * (min(f_vals) + max(f_vals))
                if (max(f_vals) - min(f_vals)) >= 35.0:
                    echelons = [
                        sorted([u for u in us if _fwd(u) >= f_mid], key=_lat),
                        sorted([u for u in us if _fwd(u) < f_mid], key=_lat),
                    ]
                else:
                    echelons = [us]
            elif r_nm == "shooter" and len(us) >= 2:
                # Separate direct-fire (corridor front) from arching shooters (rear) so neither group's centroid
                # pulls units 50m off their deployed firing lanes on t=0!
                dir_u = sorted([u for u in us if float(cards_np[b, u, SG.DIRECT_COL]) > 0.5], key=_lat)
                arc_u = sorted([u for u in us if float(cards_np[b, u, SG.DIRECT_COL]) <= 0.5], key=_lat)
                echelons = [s_l for s_l in (dir_u, arc_u) if s_l]
            else:
                echelons = [us]

            sub_lists: List[List[int]] = []
            for ech in echelons:
                sub_lists.extend(_split_spatial(ech, max_gap_m=85.0, max_diam_m=105.0))

            for sub_u in sub_lists:
                i = 0
                while i < len(sub_u):
                    rem = len(sub_u) - i
                    if rem <= mx_sz:
                        built.append((r_nm, sub_u[i:]))
                        break
                    if rem == k + 1 and mx_sz >= k + 1:
                        built.append((r_nm, sub_u[i:i + k + 1]))
                        break
                    built.append((r_nm, sub_u[i:i + k]))
                    i += k

        # Identify outer melee wings for OBLIQUE doctrine continuity
        line_gids = [gi for gi, (rn, _) in enumerate(built) if rn == "melee"]
        en_lords = [e for e in en_sl if roles[e] == "lord"]
        en_no_lord = [e for e in en_sl if roles[e] != "lord"] or en_sl

        for gi, (r_nm, sls) in enumerate(built[:G]):
            mx = sum(float(xs[b, s]) for s in sls) / len(sls)
            mz = sum(float(zs[b, s]) for s in sls) / len(sls)
            s_sin = sum(math.sin(math.radians(float(bs[b, s]))) for s in sls) / len(sls)
            s_cos = sum(math.cos(math.radians(float(bs[b, s]))) for s in sls) / len(sls)
            mb = (math.degrees(math.atan2(s_sin, s_cos)) + 360.0) % 360.0

            # Initial verb directly follows Strategist's battle task & OBLIQUE doctrine
            if (not force_initial_destroy) or (not bool(des_np[b])):
                vb = v_hld
            elif r_nm in ("shooter", "sniper", "art", "lord"):
                vb = v_hld
            elif oblique_side != 0 and len(line_gids) >= 2 and r_nm == "melee":
                # Match `formation.py:546,919` exact sign convention (+lat = right):
                #   OBLIQUE_LEFT (-1): refused on -lat (left), STRIKE on +lat (right -> higher pos_idx)
                #   OBLIQUE_RIGHT (+1): mirrored -> refused on +lat (right), STRIKE on -lat (left -> lower pos_idx)!
                pos_idx = line_gids.index(gi)
                is_strike = (pos_idx < (len(line_gids) + 1) // 2) if oblique_side > 0 else (pos_idx >= len(line_gids) // 2)
                vb = v_des if is_strike else v_hld
            else:
                vb = v_des

            # Nearest visible enemy seed (or enemy lord for our lord)
            seed_e = -1
            if r_nm == "lord" and en_lords:
                seed_e = en_lords[0]
            elif en_no_lord:
                seed_e = min(en_no_lord, key=lambda e: math.hypot(float(xs[b, e]) - mx, float(zs[b, e]) - mz))

            groups.on[b, gi] = True
            for s in sls:
                groups.member[b, s] = gi
            groups.cx[b, gi] = mx
            groups.cz[b, gi] = mz
            groups.heading[b, gi] = mb
            # Preserve pure `anti` square-reserve formation (`line=False`); mixed/line melee & shooters use `line=True`.
            pure_anti = (r_nm == "melee") and all(roles[s] == "anti" for s in sls)
            groups.line[b, gi] = (r_nm in ("shooter", "sniper")) or (r_nm == "melee" and not pure_anti)
            groups.verb[b, gi] = vb
            groups.pace[b, gi] = p_any
            groups.n0[b, gi] = len(sls)
            groups.age[b, gi] = 0.0
            groups.seed[b, gi] = seed_e
            if en_sl:
                groups.target[b, gi, en_sl] = True

    return groups


class HybridTacticEngine:
    """Drives `LW.Tacticians` with modern `s4_rl_p3` across ALL G dynamic groups (shared 1:1 by sim and WH3 bridge)."""

    def __init__(
        self,
        B: int,
        N: int,
        G: int,
        device: str | torch.device,
        tac_net,
        *,
        greedy: bool = True,
        nav_list: Optional[Sequence[Any]] = None,
        own_side: int = 1,
        unit_height: Optional[torch.Tensor] = None,
        widen_shooter_lord_targets: bool = True,
    ):
        self.B, self.N, self.G = int(B), int(N), int(G)
        self.device = device
        self.own_side_val = int(own_side)
        self.unit_height = unit_height
        self.widen_shooter_lord_targets = bool(widen_shooter_lord_targets)
        self.tac_net = tac_net
        self.player = PN.NetPlayer(tac_net, greedy=greedy)
        self.tac = LW.Tacticians(self.B, self.N, self.G, device, player=self.player, hygiene=True)
        self.tac._pos_nav = list(nav_list) if nav_list is not None else None
        self.lr_open = bool(getattr(tac_net, "lord_rescue_open", True))
        self.pos_open = bool(getattr(tac_net, "pos_reposition_open", True))
        self.ctx_open = bool(getattr(tac_net, "contextual_open", False))
        self.screen_open = bool(getattr(tac_net, "shooter_screen_open", False))
        self._sh_los_blk: Any = SG.LosBlkState(self.B, self.N, device)
        self._card_ref: Optional[torch.Tensor] = None
        self._card_ver: int = -1
        self._has_sh_card: bool = False
        self._has_blast_card: bool = False
        self._has_direct_sh_card: bool = False
        self._blast_r_card: Optional[torch.Tensor] = None
        self.audit_errors: int = 0
        self.audit_issues: List[Dict[str, Any]] = []

    def _ensure_card_cache(self, card: torch.Tensor):
        """Cache static passport flags from `card` via strong identity ref + version (inference-mode safe)."""
        is_inf = bool(torch.is_inference(card))
        ver = -2 if is_inf else int(card._version)
        if (not is_inf) and (getattr(self, "_card_ref", None) is card) and (getattr(self, "_card_ver", -1) == ver):
            return
        sh_card = SG.is_missile_infantry(card)
        blast_r = SG.blast_allies_radius(card)
        has_sh = bool(sh_card.any().item())
        self._has_sh_card = has_sh
        self._has_blast_card = bool((blast_r > 0.0).any().item())
        self._has_direct_sh_card = bool((sh_card & SG.is_direct_fire(card)).any().item()) if has_sh else False
        self._blast_r_card = blast_r
        self._card_ref = None if is_inf else card
        self._card_ver = ver

    def apply_operative(
        self,
        groups: GR.Groups,
        task: torch.Tensor,
        moved: torch.Tensor,
        raw: torch.Tensor,
        *,
        card: Optional[torch.Tensor] = None,
        prev_groups: Optional[GR.Groups] = None,
        bounds=None,
        is_first: bool = False,
    ):
        """Hand operative's group parcels to `Tacticians` (1:1 shared by sim & WH3, zero runtime crutches!).
        Maintains the clean inter-level contract: Operative assigns group zones & maneuvers, while `s4_rl_p3`
        on pure-shooter & lord rows always sees all standing visible enemies to apply its trained target priority
        (enemy weapon teams / snipers and enemy lord)."""
        parcels, idx = self.tac.apply(groups, task, moved, raw)
        self._last_pre_widen_parcels = parcels
        if card is not None:
            I = TR.I
            alive = raw[..., I["alive"]] > 0
            side_n = raw[..., I["side"]].round().long()
            own_all = (side_n == self.own_side_val) & alive
            en_vis = (side_n != self.own_side_val) & (side_n > 0) & alive & ~(raw[..., I["r"]] > 0) & (raw[..., I["vis"]] > 0)
            is_sh = own_all & SG.is_missile_infantry(card)
            is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)
            mine_r = self.tac.mine & self.tac.active[:, None]
            has_sh = (mine_r & is_sh[self.tac.bi]).any(dim=1)
            has_non_sh = (mine_r & ~is_sh[self.tac.bi]).any(dim=1)
            pure_sh_r = has_sh & ~has_non_sh
            lord_r = (mine_r & is_lord[self.tac.bi]).any(dim=1)
            widen = pure_sh_r | lord_r
            en_vis_r = en_vis[self.tac.bi]
            if self.widen_shooter_lord_targets:
                self.tac.target[:] = torch.where(widen[:, None], en_vis_r, self.tac.target)
            else:
                empty_or_dead = ~(self.tac.target & en_vis_r).any(dim=1)
                fallback_r = widen & empty_or_dead & en_vis_r.any(dim=1)
                self.tac.target[:] = torch.where(fallback_r[:, None], en_vis_r, self.tac.target)
        return parcels, idx

    def audit_parcels(self, raw: torch.Tensor, field=None, *, is_t0: bool = False, pre_widen_parcels=None, near_rule: bool = True):
        """Read-only strict diagnostic audit of ALL active tactician parcels (covers t=0, post-widen targets,
        member==-1 orphans, and dead slots in KEEP tac.mine without mutating combat state)."""
        pre = getattr(self, "_last_pre_widen_parcels", None) if pre_widen_parcels is None else pre_widen_parcels
        return self.tac.audit_active(
            raw,
            field=field,
            own_side=self.own_side_val,
            pre_widen_parcel=pre,
            is_t0=is_t0,
            near_rule=near_rule,
        )

    def record_audit(self, raw: torch.Tensor, field=None, *, is_t0: bool = False, pre_widen_parcels=None, near_rule: bool = True):
        """Run read-only `audit_parcels()` and accumulate diagnostic counters (`audit_errors`, `audit_issues`)
        without mutating combat state or `parcel_errors`."""
        if not hasattr(self, "audit_errors"):
            self.audit_errors = 0
        if not hasattr(self, "audit_issues"):
            self.audit_issues = []
        aud = self.audit_parcels(
            raw, field=field, is_t0=is_t0, pre_widen_parcels=pre_widen_parcels, near_rule=near_rule,
        )
        if not aud["ok"]:
            n_iss = int(aud["total_defects"]) + int(aud["n_dead_in_mine"]) + int(aud["n_widen_errors"])
            self.audit_errors += max(1, n_iss)
            if len(self.audit_issues) < 16:
                self.audit_issues.append({
                    k: aud[k]
                    for k in ("is_t0", "n_parcel_error_rows", "n_orphans", "n_dead_in_mine", "n_widen_errors")
                    if aud.get(k)
                })
        return aud

    def tick_tactic(self, raw: torch.Tensor, card: torch.Tensor, bounds, now: float, sim=None):
        """Run one 5-second tactic tick across ALL active dynamic groups with full `s4_rl_p3` role semantics."""
        B, G, N = self.B, self.G, self.N
        dev = self.device
        I = TR.I

        # Lazily upgrade dict LOS state (e.g. from hybrid_snapshot._slice_engine) to GPU LosBlkState
        if isinstance(self._sh_los_blk, dict):
            self._sh_los_blk = SG.LosBlkState.from_dict(self._sh_los_blk, B, N, dev)
        elif self._sh_los_blk is None:
            self._sh_los_blk = SG.LosBlkState(B, N, dev)
        self._ensure_card_cache(card)

        # 1. Update 10s observable (hp, mp) history ONCE per 5s tick
        self.tac.step_hist(raw, now)

        # 2. Identify own army & own missile infantry across all active groups
        alive = raw[..., I["alive"]] > 0
        side_l = raw[..., I["side"]].round().long()
        own_side = side_l == self.own_side_val
        own_all = own_side & alive
        is_sh = own_all & SG.is_missile_infantry(card)
        is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)

        # 3. Assign per-row role semantics (`ranged_row` ONLY for pure shooter rows; `lord_ok` for lord rows)
        self.tac.dead_pending |= (self.tac.mine & self.tac.active[:, None] & (~alive[self.tac.bi]) & (~self.tac.out))
        self.tac.mine[:] = self.tac.mine & self.tac.active[:, None] & alive[self.tac.bi]
        mine_r = self.tac.mine                                                         # [B*G, N]
        sh_r = is_sh[self.tac.bi]                                                      # [B*G, N]
        lord_r = is_lord[self.tac.bi]                                                  # [B*G, N]
        has_sh = (mine_r & sh_r).any(dim=1)
        has_non_sh = (mine_r & ~sh_r).any(dim=1)
        pure_ranged = has_sh & ~has_non_sh
        mixed_ranged = has_sh & has_non_sh
        self.tac.ranged_row[:] = pure_ranged
        self.tac.lord_ok[:] = (mine_r & lord_r).any(dim=1)

        # 3b. If an active non-shooter group with explicit verb='destroy' HAD an assigned target set (`target.any()`),
        #     and ALL assigned targets have since died/routed/vanished, refresh ONLY to the nearest visible enemy cluster
        #     (within 140m of nearest visible enemy to preserve parcel cohesion; never overrides explicit `target=none`
        #     nor touches `verb='hold'` groups!).
        en_vis = (
            (side_l != self.own_side_val)
            & (side_l > 0)
            & alive
            & ~(raw[..., I["r"]] > 0)
            & (raw[..., I["vis"]] > 0)
        )
        v_des = DC.VERBS.index("destroy")
        en_vis_r = en_vis[self.tac.bi]                                                 # [R, N]
        des_rows = self.tac.active & (~pure_ranged) & (self.tac.order[:, v_des] > 0.5) & self.tac.target.any(dim=1)
        no_live_tgt = des_rows & ~(self.tac.target & en_vis_r).any(dim=1) & en_vis_r.any(dim=1)
        x_all = raw[..., I["x"]].float()                                               # [B, N]
        z_all = raw[..., I["z"]].float()                                               # [B, N]
        xr = x_all[self.tac.bi]                                                        # [R, N]
        zr = z_all[self.tac.bi]                                                        # [R, N]
        if N > 0:
            d_to_c = torch.sqrt((xr - self.tac.cx[:, None]) ** 2 + (zr - self.tac.cz[:, None]) ** 2)
            d_masked = torch.where(en_vis_r, d_to_c, torch.full_like(d_to_c, float("inf")))
            seed_e = d_masked.argmin(dim=1)                                            # [R]
            sx_e = xr.gather(1, seed_e[:, None])                                       # [R, 1]
            sz_e = zr.gather(1, seed_e[:, None])                                       # [R, 1]
            d_from_s = torch.sqrt((xr - sx_e) ** 2 + (zr - sz_e) ** 2)                 # [R, N]
            refreshed = en_vis_r & (d_from_s <= 140.0)
            self.tac.target[:] = torch.where(no_live_tgt[:, None], refreshed, self.tac.target)

        # 4. Compute full-army physical shooter legality (`legal_ranged` + cached calm LOS hysteresis + calm unlock)
        u_leg = None
        saved_sh: Optional[Dict[str, torch.Tensor]] = None
        if self._has_sh_card:
            uh = self.unit_height
            if uh is None and sim is not None and hasattr(sim, "u") and "height" in sim.u:
                uh = sim.u["height"]
            u_leg, _, leg_cache = SG.legal_ranged(
                raw, card, is_sh, own_all,
                cap_expendable=True, contextual_open=self.ctx_open, screen_open=self.screen_open,
                return_cache=True,
                has_blast=self._has_blast_card,
                blast_r=self._blast_r_card,
                has_direct=self._has_direct_sh_card,
                nav_list=self.tac._pos_nav,
                unit_height=uh,
            )
            u_leg = SG.apply_los_hysteresis(
                u_leg, raw, card, self.tac, is_sh, own_all, now, self._sh_los_blk,
                cap_expendable=True, contextual_open=self.ctx_open, screen_open=self.screen_open,
                cache=leg_cache,
            )
            saved_sh = {}
            SG.unlock_shooter_reeval(
                self.tac, raw, card, is_sh, u_leg, now,
                calm=True, saved_out=saved_sh,
                contextual_open=self.ctx_open,
                ctx_reeval_s=20.0,
                cache=leg_cache,
                return_count=False,
            )

        # 4b. Calm long-march free-melee/lord re-evaluation (ONLY when `screen_open=True`):
        #     A free non-melee infantry/lord unit still on a LONG march (>55m from its target, >=20s old —
        #     never disrupting active <55m charges!) gets a neutral KEEP/SWITCH turn so reserves do not zombie-walk past flanks.
        cand_rm: Optional[torch.Tensor] = None
        mel_sk_saved: Optional[torch.Tensor] = None
        mel_tgt_saved: Optional[torch.Tensor] = None
        mel_side_saved: Optional[torch.Tensor] = None
        mel_born_saved: Optional[torch.Tensor] = None
        if self.screen_open and N > 0:
            melee_u = raw[..., I["m"]] > 0
            free_mel_u = own_all & (~is_sh) & (~melee_u) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
            act_m = self.tac.active & (~pure_ranged)
            bi_m = self.tac.bi
            tg_c = self.tac.tgt.clamp(min=0)
            tg_vis = en_vis_r.gather(1, tg_c)
            dx_ut = xr.gather(1, tg_c) - xr
            dz_ut = zr.gather(1, tg_c) - zr
            d2_ut = dx_ut * dx_ut + dz_ut * dz_ut
            cand_rm = (
                act_m[:, None]
                & self.tac.mine
                & free_mel_u[bi_m]
                & (self.tac.skill == SC.ATTACK)
                & (self.tac.tgt >= 0)
                & tg_vis
                & ((float(now) - self.tac.born) >= 20.0)
                & (d2_ut > (55.0 * 55.0))
            )
            mel_sk_saved = self.tac.skill.clone()
            mel_tgt_saved = self.tac.tgt.clone()
            mel_side_saved = self.tac.side.clone()
            mel_born_saved = self.tac.born.clone()
            self.tac.tgt[:] = torch.where(cand_rm, torch.full_like(self.tac.tgt, -1), self.tac.tgt)
            self.tac.skill[:] = torch.where(cand_rm, torch.full_like(self.tac.skill, SC.HOLD), self.tac.skill)

        # 5. Track active reposition count BEFORE tick so we can arbitrate <= 1 shield advance per battle
        rep_before = (self.tac.reposition_on & self.tac.mine & (~pure_ranged)[:, None]).clone()

        # 6. Tick ALL active groups via `Tacticians._tick_player` (pure melee, pure ranged, lord, and mixed!)
        if (self.ctx_open and saved_sh) or (cand_rm is not None):
            ptgt = torch.full_like(self.tac.tgt, -1)
            page = torch.zeros_like(self.tac.born)
            if self.ctx_open and saved_sh:
                u3 = saved_sh["unlock_3d"]                                             # [B, G, N]
                ptgt_v = ptgt.view(B, G, N)
                page_v = page.view(B, G, N)
                ptgt_v[:] = torch.where(u3, saved_sh["tgt"][:, None, :].to(ptgt.dtype), ptgt_v)
                sh_age = (float(now) - saved_sh["born"].float()).clamp(min=0.0)
                page_v[:] = torch.where(u3, sh_age[:, None, :].to(page.dtype), page_v)
            if cand_rm is not None:
                ptgt = torch.where(cand_rm, mel_tgt_saved, ptgt)
                mel_age = (float(now) - mel_born_saved.float()).clamp(min=0.0).to(page.dtype)
                page = torch.where(cand_rm, mel_age, page)
            self.tac._ctx_prev_tgt = ptgt
            self.tac._ctx_prev_age = page
        else:
            self.tac._ctx_prev_tgt = None
            self.tac._ctx_prev_age = None
        self.tac._lord_rescue_open = self.lr_open
        self.tac._own_lord_raw = raw if self.lr_open else None
        self.tac._pos_reposition_open = self.pos_open
        self.tac._pos_full_raw = raw if self.pos_open else None
        uh_pos = self.unit_height
        if uh_pos is None and sim is not None and hasattr(sim, "u") and "height" in sim.u:
            uh_pos = sim.u["height"]
        self.tac._pos_unit_height = uh_pos if self.pos_open else None
        self.tac._ctx_open = self.ctx_open
        self.tac._shooter_screen_open = self.screen_open
        self.tac._hybrid_destroy_leash_m = 160.0
        self.tac._hybrid_hold_leash_m = (130.0 if self.screen_open else None)
        try:
            self.tac.tick(raw, card, bounds, now=now, sim=sim, unit_legal=u_leg)
        finally:
            self.tac._lord_rescue_open = False
            self.tac._own_lord_raw = None
            self.tac._pos_reposition_open = False
            self.tac._pos_full_raw = None
            self.tac._pos_unit_height = None
            self.tac._ctx_open = False
            self.tac._shooter_screen_open = False
            self.tac._hybrid_destroy_leash_m = None
            self.tac._hybrid_hold_leash_m = None
            self.tac._ctx_prev_tgt = None
            self.tac._ctx_prev_age = None

        # 7. Cross-group arbitration: cap newly triggered non-ranged MOVE_FRAME (W3C shield advance) at <= 1 per battle!
        if self.pos_open:
            rep_after = self.tac.reposition_on & self.tac.mine & (~pure_ranged)[:, None]
            new_shd_flat = (rep_after & ~rep_before).view(B, G * N)
            drop_shd = (new_shd_flat & (new_shd_flat.long().cumsum(dim=1) > 1)).view(B * G, N)
            if bool(drop_shd.any()):
                self.tac.rollback_pos(drop_shd)
            self.tac._pos_rollback = None

        # 8. Mixed-group shooter physical safety guard (if OperativeNet ever mixes melee + shooters in one group!)
        if u_leg is not None and N > 0:
            mixed_sh = mixed_ranged[:, None] & self.tac.mine & sh_r                    # [R, N]
            tg_cur = self.tac.tgt                                                      # [R, N]
            tg_c_bng = tg_cur.clamp(0, N - 1).view(B, G, N).transpose(1, 2)            # [B, N, G]
            leg_mixed = u_leg.gather(2, tg_c_bng).transpose(1, 2).reshape(B * G, N)    # [R, N]
            bad_mixed = mixed_sh & (tg_cur >= 0) & (tg_cur < N) & ~leg_mixed
            self.tac.skill[:] = torch.where(bad_mixed, torch.full_like(self.tac.skill, SC.HOLD), self.tac.skill)
            self.tac.tgt[:] = torch.where(bad_mixed, torch.full_like(self.tac.tgt, -1), self.tac.tgt)

        # 9. Restore previous legal target if calm re-evaluation returned HOLD (100% vectorized, zero syncs!)
        if u_leg is not None and saved_sh and N > 0:
            u3 = saved_sh["unlock_3d"]                                                 # [B, G, N]
            sh_tgt = saved_sh["tgt"]                                                   # [B, N]
            sh_sk = saved_sh["sk"]                                                     # [B, N]
            sh_sd = saved_sh["side"]                                                   # [B, N]
            u_leg_sv = u_leg.gather(2, sh_tgt.clamp(0, N - 1)[..., None])[..., 0]      # [B, N]
            rest_sh_3d = (
                u3
                & (sh_tgt[:, None, :] >= 0)
                & (sh_tgt[:, None, :] < N)
                & (self.tac.reposition_until.view(B, G, N) <= float(now))
                & (self.tac.tgt.view(B, G, N) < 0)
                & u_leg_sv[:, None, :]
            )
            sk_v = self.tac.skill.view(B, G, N)
            tg_v = self.tac.tgt.view(B, G, N)
            sd_v = self.tac.side.view(B, G, N)
            bn_v = self.tac.born.view(B, G, N)
            sk_v[:] = torch.where(rest_sh_3d, sh_sk[:, None, :].to(sk_v.dtype), sk_v)
            tg_v[:] = torch.where(rest_sh_3d, sh_tgt[:, None, :].to(tg_v.dtype), tg_v)
            sd_v[:] = torch.where(rest_sh_3d, sh_sd[:, None, :].to(sd_v.dtype), sd_v)
            bn_v[:] = torch.where(rest_sh_3d, torch.full_like(bn_v, float(now)), bn_v)

        # 9b. Restore previous live target for free melee/lord units if neutral re-evaluation chose HOLD (`tgt < 0`)
        if cand_rm is not None:
            tg_still_vis = en_vis_r.gather(1, mel_tgt_saved.clamp(min=0))
            rest_mel = cand_rm & (self.tac.tgt < 0) & tg_still_vis
            same_mel = cand_rm & (~rest_mel) & (self.tac.tgt == mel_tgt_saved)
            self.tac.skill[:] = torch.where(rest_mel, mel_sk_saved, self.tac.skill)
            self.tac.tgt[:] = torch.where(rest_mel, mel_tgt_saved, self.tac.tgt)
            self.tac.side[:] = torch.where(rest_mel, mel_side_saved, self.tac.side)
            self.tac.born[:] = torch.where(rest_mel | same_mel, torch.full_like(self.tac.born, float(now)), self.tac.born)

    def apply_blast_safety(self, out_orders, raw: torch.Tensor, card: torch.Tensor):
        """1s blast friendly-fire safety across ALL groups owning shooters (0 syncs when no blast units in batch)."""
        self._ensure_card_cache(card)
        if not self._has_blast_card:
            return out_orders
        own_all = (raw[..., TR.I["side"]].round().long() == self.own_side_val) & (raw[..., TR.I["alive"]] > 0)
        is_sh = own_all & SG.is_missile_infantry(card)
        return SG.apply_blast_stop(
            out_orders, raw, card, is_sh, own_all,
            tac=self.tac, has_blast=True, blast_r=self._blast_r_card,
        )


def snap_passable_orders(
    intended,
    raw_u: torch.Tensor,
    live_u: torch.Tensor,
    ar: Dict[str, torch.Tensor],
    nav_list: Optional[Sequence[Any]],
    *,
    r_m: float = 6.0,
    margin: float = 16.0,
    max_r: float = 64.0,
    step_m: float = 4.0,
):
    """Shared 1:1 sim == WH3 map-physics projection of blocked MOVE/WITHDRAW destinations onto the nearest
    quantized (0.1m) passable point BEFORE `note_sent` and `reissue.Gate`.

    Fast-path: runs GPU `blocked_mask_torch` first; 0 CPU work when all MOVE/WITHDRAW points are passable.
    """
    if nav_list is None:
        return intended
    from sim import orders as _O
    from net.unit import view as _V

    B, N = intended.kind.shape
    uniq_nv = {id(nv): nv for nv in nav_list[:B] if nv is not None and getattr(nv, "has_terrain", False)}
    if not uniq_nv:
        return intended

    mv_mask = live_u & ((intended.kind == _O.MOVE) | (intended.kind == _O.WITHDRAW))
    xs = intended.x
    zs = intended.z
    xs_q = torch.round(xs.to(torch.float64) * 10.0) / 10.0
    zs_q = torch.round(zs.to(torch.float64) * 10.0) / 10.0

    if len(uniq_nv) == 1 and all(b < len(nav_list) and nav_list[b] is not None and getattr(nav_list[b], "has_terrain", False) for b in range(B)):
        nv0 = next(iter(uniq_nv.values()))
        blk = mv_mask & (
            nv0.is_blocked_pt_torch(xs, zs, r_m=r_m, margin=margin)
            | nv0.is_blocked_pt_torch(xs_q, zs_q, r_m=r_m, margin=margin)
        )
    else:
        blk = torch.zeros_like(mv_mask)
        for b in range(min(B, len(nav_list))):
            nv = nav_list[b]
            if nv is None or not getattr(nv, "has_terrain", False):
                continue
            blk[b] = mv_mask[b] & (
                nv.is_blocked_pt_torch(xs[b], zs[b], r_m=r_m, margin=margin)
                | nv.is_blocked_pt_torch(xs_q[b], zs_q[b], r_m=r_m, margin=margin)
            )

    if not bool(blk.any()):
        return intended

    pairs = blk.nonzero(as_tuple=False).tolist()
    xs_out = xs.clone()
    zs_out = zs.clone()
    xs_cpu = xs.detach().cpu().numpy()
    zs_cpu = zs.detach().cpu().numpy()
    ux_cpu = raw_u[..., _V.I["x"]].detach().cpu().numpy()
    uz_cpu = raw_u[..., _V.I["z"]].detach().cpu().numpy()
    ax_cpu = ar["x"].detach().cpu().numpy()
    az_cpu = ar["z"].detach().cpu().numpy()
    ab_cpu = ar["b"].detach().cpu().numpy()
    af_cpu = ar["front"].detach().cpu().numpy()
    ad_cpu = ar["depth"].detach().cpu().numpy()
    changed = False

    for b, i in pairs:
        nv = nav_list[b] if b < len(nav_list) else None
        if nv is None or not getattr(nv, "has_terrain", False):
            continue
        tx, tz = float(xs_cpu[b, i]), float(zs_cpu[b, i])
        ux, uz = float(ux_cpu[b, i]), float(uz_cpu[b, i])
        ax, az = float(ax_cpu[b, i]), float(az_cpu[b, i])
        area_fn = None
        if math.hypot(tx - ax, tz - az) <= 2.0:
            ab = math.radians(float(ab_cpu[b, i]))
            hf = 0.5 * float(af_cpu[b, i])
            hd = 0.5 * float(ad_cpu[b, i])
            ca, sa = math.cos(ab), math.sin(ab)

            def _in_ar(px: float, pz: float, _ax=ax, _az=az, _ca=ca, _sa=sa, _hf=hf, _hd=hd) -> bool:
                dx, dz = px - _ax, pz - _az
                s_l = dx * _ca - dz * _sa
                f_l = dx * _sa + dz * _ca
                return (abs(s_l) <= _hf) and (abs(f_l) <= _hd)

            area_fn = _in_ar
        pt = nv.nearest_passable(
            tx, tz, r_m=r_m, max_r=max_r, step_m=step_m, margin=margin,
            toward_xy=(ux, uz), area_check=area_fn, quantize_decimals=1,
        )
        if pt is not None:
            xs_out[b, i] = float(pt[0])
            zs_out[b, i] = float(pt[1])
            changed = True

    if not changed:
        return intended
    return _O.Orders(
        intended.kind, xs_out, zs_out, intended.target, intended.run,
        intended.ability, intended.cast_target, intended.face, intended.width,
        hold_fire=intended.hold_fire,
    )
