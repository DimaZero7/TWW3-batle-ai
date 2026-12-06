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
    ):
        self.B, self.N, self.G = int(B), int(N), int(G)
        self.device = device
        self.own_side_val = int(own_side)
        self.tac_net = tac_net
        self.player = PN.NetPlayer(tac_net, greedy=greedy)
        self.tac = LW.Tacticians(self.B, self.N, self.G, device, player=self.player, hygiene=True)
        self.tac._pos_nav = list(nav_list) if nav_list is not None else None
        self.lr_open = bool(getattr(tac_net, "lord_rescue_open", True))
        self.pos_open = bool(getattr(tac_net, "pos_reposition_open", True))
        self.ctx_open = bool(getattr(tac_net, "contextual_open", False))
        self._sh_los_blk: Dict[Tuple[int, int], Tuple[int, float]] = {}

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
        """Sanitize & hand operative's group parcels to `Tacticians` (1:1 shared by sim & WH3):
          1. Strategist continuity on t=0 (`is_first`): pin `hold` groups (all groups on hold, shooters/lord on destroy)
             to their exact deployed centroid & facing so Operative NEVER scrambles Strategist's deployment!
          2. Calm shooters (t > 0): suppress pointless sideways cell shuffles when a shooter group is already in range
             of a standing enemy and no enemy melee threatens it within 72 m.
          3. Zero shooter stacking: de-overlap active shooter groups laterally (>= 44 m per unit) when two groups pick
             the same coarse 64 m Operative grid cell.
          4. Full target vision for pure-shooter & lord rows so `s4_rl_p3` ALWAYS sees Ratlings/Jezzails & Enemy Lord."""
        task_eff = task.clone()
        moved_eff = moved.clone()
        I = TR.I
        if card is not None:
            B, G, N = self.B, self.G, self.N
            alive = raw[..., I["alive"]] > 0
            side_n = raw[..., I["side"]].round().long()
            own_all = (side_n == self.own_side_val) & alive
            en_stand = (side_n != self.own_side_val) & (side_n > 0) & alive & ~(raw[..., I["r"]] > 0) & (raw[..., I["vis"]] > 0)
            is_sh = own_all & SG.is_missile_infantry(card)
            is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)
            en_mel = en_stand & ~SG.is_missile_infantry(card) & ~(card[..., TS.LORD_CARD] > 0.5)
            xs = raw[..., I["x"]].float()
            zs = raw[..., I["z"]].float()
            bs = raw[..., I["b"]].float()
            rngs = raw[..., I["range"]].float()

            for b in range(B):
                own_b = own_all[b]
                if not bool(own_b.any()):
                    continue
                ox = float(xs[b, own_b].mean().item())
                oz = float(zs[b, own_b].mean().item())
                en_b = en_stand[b]
                if bool(en_b.any()):
                    ex = float(xs[b, en_b].mean().item())
                    ez = float(zs[b, en_b].mean().item())
                    fx, fz = ex - ox, ez - oz
                    fn = max(math.hypot(fx, fz), 1e-6)
                    fx, fz = fx / fn, fz / fn
                else:
                    fx, fz = (1.0, 0.0) if self.own_side_val == 1 else (-1.0, 0.0)
                rx, rz = fz, -fx  # right lateral axis

                sh_groups = []
                for g in range(G):
                    if not bool(groups.on[b, g]):
                        continue
                    mem = (groups.member[b] == g) & own_b
                    n_mem = int(mem.sum().item())
                    if n_mem == 0:
                        continue
                    pure_sh_g = bool(is_sh[b, mem].all().item())
                    mx = float(xs[b, mem].mean().item())
                    mz = float(zs[b, mem].mean().item())

                    # 1. t=0 Strategist continuity: pin every `hold` group (verb==1) to exact deployed centroid & facing!
                    if is_first and int(groups.verb[b, g].item()) == 1:
                        rad = bs[b, mem] * (math.pi / 180.0)
                        mb = (math.degrees(math.atan2(float(rad.sin().mean().item()), float(rad.cos().mean().item()))) + 360.0) % 360.0
                        groups.cx[b, g] = mx
                        groups.cz[b, g] = mz
                        groups.heading[b, g] = mb

                    # 2. Calm shooters (t > 0): suppress aimless sideways shuffles while safely in firing range
                    if (not is_first) and pure_sh_g and prev_groups is not None and bool(task_eff[b, g]) and bool(moved_eff[b, g]) and bool(prev_groups.on[b, g]):
                        min_reach = float(rngs[b, mem].min().item())
                        in_rng = False
                        if bool(en_b.any()) and min_reach > 10.0:
                            dx_e = xs[b, mem, None] - xs[b, None, en_b]
                            dz_e = zs[b, mem, None] - zs[b, None, en_b]
                            d_en_min = float(torch.sqrt(dx_e * dx_e + dz_e * dz_e).min().item())
                            in_rng = d_en_min <= (min_reach - 10.0)
                        mel_safe = True
                        if bool(en_mel[b].any()):
                            dx_m = xs[b, mem, None] - xs[b, None, en_mel[b]]
                            dz_m = zs[b, mem, None] - zs[b, None, en_mel[b]]
                            mel_safe = float(torch.sqrt(dx_m * dx_m + dz_m * dz_m).min().item()) > 72.0
                        old_cx = float(prev_groups.cx[b, g].item())
                        old_cz = float(prev_groups.cz[b, g].item())
                        new_cx = float(groups.cx[b, g].item())
                        new_cz = float(groups.cz[b, g].item())
                        dfwd = (new_cx - old_cx) * fx + (new_cz - old_cz) * fz
                        if in_rng and mel_safe and dfwd >= -25.0:
                            groups.cx[b, g] = old_cx
                            groups.cz[b, g] = old_cz
                            groups.heading[b, g] = prev_groups.heading[b, g]
                            task_eff[b, g] = False
                            moved_eff[b, g] = False

                    if pure_sh_g:
                        mem_lat = (mx - ox) * rx + (mz - oz) * rz
                        cx_g = float(groups.cx[b, g].item())
                        cz_g = float(groups.cz[b, g].item())
                        fwd_g = (cx_g - ox) * fx + (cz_g - oz) * fz
                        lat_g = (cx_g - ox) * rx + (cz_g - oz) * rz
                        half_span = 0.5 * n_mem * 44.0
                        sh_groups.append([mem_lat, g, fwd_g, lat_g, half_span, cx_g, cz_g])

                # 3. Zero shooter stacking: de-overlap active shooter groups along the firing line!
                if len(sh_groups) >= 2:
                    sh_groups.sort(key=lambda it: it[0])  # preserve left-to-right member order (no crossing!)
                    if bounds is None:
                        lim = 460.0
                    elif torch.is_tensor(bounds):
                        lim = max(80.0, float(bounds[b].item() if bounds.ndim > 0 else bounds.item()) - 42.0)
                    else:
                        lim = max(80.0, float(bounds) - 42.0)
                    # Two-pass symmetric lateral spread for groups at similar depth (< 36 m)
                    for _ in range(3):
                        changed = False
                        for i in range(len(sh_groups) - 1):
                            a, c_it = sh_groups[i], sh_groups[i + 1]
                            if abs(a[2] - c_it[2]) < 36.0:
                                min_gap = a[4] + c_it[4]
                                gap = c_it[3] - a[3]
                                if gap < min_gap:
                                    push = 0.5 * (min_gap - gap) + 1.0
                                    a[3] -= push
                                    c_it[3] += push
                                    changed = True
                        if not changed:
                            break
                    for _, g, fwd_g, lat_g, _, old_x, old_z in sh_groups:
                        nx = max(-lim, min(lim, ox + fwd_g * fx + lat_g * rx))
                        nz = max(-lim, min(lim, oz + fwd_g * fz + lat_g * rz))
                        if math.hypot(nx - old_x, nz - old_z) > 4.0:
                            groups.cx[b, g] = nx
                            groups.cz[b, g] = nz
                            task_eff[b, g] = True

        parcels, idx = self.tac.apply(groups, task_eff, moved_eff, raw)

        # 4. Full battlefield target vision for pure-shooter & lord rows (never blind s4_rl_p3 to Ratlings or Enemy Lord!)
        if card is not None:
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
            if bool(widen.any()):
                self.tac.target[widen] = en_vis[self.tac.bi[widen]]

        return parcels, idx

    def tick_tactic(self, raw: torch.Tensor, card: torch.Tensor, bounds, now: float, sim=None):
        """Run one 5-second tactic tick across ALL active dynamic groups with full `s4_rl_p3` role semantics."""
        B, G, N = self.B, self.G, self.N
        dev = self.device
        I = TR.I

        # 1. Update 10s observable (hp, mp) history ONCE per 5s tick
        self.tac.step_hist(raw, now)

        # 2. Identify own army & own missile infantry across all active groups
        alive = raw[..., I["alive"]] > 0
        own_side = raw[..., I["side"]].round().long() == self.own_side_val
        own_all = own_side & alive
        is_sh = own_all & SG.is_missile_infantry(card)
        is_lord = own_all & (card[..., TS.LORD_CARD] > 0.5)

        # 3. Assign per-row role semantics (`ranged_row` ONLY for pure shooter rows; `lord_ok` for lord rows)
        mine_r = self.tac.mine & self.tac.active[:, None]                              # [B*G, N]
        sh_r = is_sh[self.tac.bi]                                                      # [B*G, N]
        lord_r = is_lord[self.tac.bi]                                                  # [B*G, N]
        has_sh = (mine_r & sh_r).any(dim=1)
        has_non_sh = (mine_r & ~sh_r).any(dim=1)
        pure_ranged = has_sh & ~has_non_sh
        mixed_ranged = has_sh & has_non_sh
        self.tac.ranged_row[:] = pure_ranged
        self.tac.lord_ok[:] = (mine_r & lord_r).any(dim=1)

        # 4. Compute full-army physical shooter legality (`legal_ranged` + calm LOS hysteresis)
        u_leg = None
        saved_prev: Dict[Tuple[int, int], Tuple[int, int, int, float]] = {}
        if bool(is_sh.any()):
            u_leg, _ = SG.legal_ranged(
                raw, card, is_sh, own_all,
                cap_expendable=True, contextual_open=self.ctx_open,
            )
            u_leg = SG.apply_los_hysteresis(
                u_leg, raw, card, self.tac, is_sh, own_all, now, self._sh_los_blk,
                cap_expendable=True, contextual_open=self.ctx_open,
            )
            SG.unlock_shooter_reeval(
                self.tac, raw, card, is_sh, u_leg, now,
                calm=True, out_saved=saved_prev,
                contextual_open=self.ctx_open, ctx_reeval_s=10.0,
            )

        # 5. Track active reposition count BEFORE tick so we can arbitrate <= 1 shield advance per battle
        rep_before = (self.tac.reposition_on & self.tac.mine & (~pure_ranged)[:, None]).clone()

        # 6. Tick ALL active groups via `Tacticians._tick_player` (pure melee, pure ranged, lord, and mixed!)
        self.tac._lord_rescue_open = self.lr_open
        self.tac._own_lord_raw = raw if self.lr_open else None
        self.tac._pos_reposition_open = self.pos_open
        self.tac._pos_full_raw = raw if self.pos_open else None
        self.tac._ctx_open = self.ctx_open
        try:
            self.tac.tick(raw, card, bounds, now=now, sim=sim, unit_legal=u_leg)
        finally:
            self.tac._lord_rescue_open = False
            self.tac._own_lord_raw = None
            self.tac._pos_reposition_open = False
            self.tac._pos_full_raw = None
            self.tac._ctx_open = False

        # 7. Cross-group arbitration: cap newly triggered non-ranged MOVE_FRAME (W3C shield advance) at <= 1 per battle!
        if self.pos_open:
            rep_after = self.tac.reposition_on & self.tac.mine & (~pure_ranged)[:, None]
            new_shd = (rep_after & ~rep_before).view(B, G, N)
            if bool((new_shd.sum(dim=(1, 2)) > 1).any()):
                for b in range(B):
                    pairs = new_shd[b].nonzero(as_tuple=False).tolist()
                    if len(pairs) > 1:
                        # Keep only the first newly triggered shield advance in battle b
                        for g_i, s_i in pairs[1:]:
                            r_i = b * G + g_i
                            self.tac.reposition_on[r_i, s_i] = False
                            self.tac.reposition_until[r_i, s_i] = -1e9
                            self.tac.reposition_cd_until[r_i, s_i] = -1e9

        # 8. Mixed-group shooter physical safety guard (if OperativeNet ever mixes melee + shooters in one group!)
        if u_leg is not None and bool(mixed_ranged.any()):
            for r_i in mixed_ranged.nonzero()[:, 0].tolist():
                b = r_i // G
                sh_in_r = (self.tac.mine[r_i] & is_sh[b]).nonzero()[:, 0].tolist()
                for si in sh_in_r:
                    tg = int(self.tac.tgt[r_i, si].item())
                    if tg >= 0 and not bool(u_leg[b, si, tg].item()):
                        self.tac.skill[r_i, si] = SC.HOLD
                        self.tac.tgt[r_i, si] = -1

        # 9. Restore previous legal target if calm re-evaluation returned HOLD (vectorized, zero per-shooter syncs!)
        if u_leg is not None and saved_prev:
            r_list, b_list, s_list, sk_list, tg_list, sd_list = [], [], [], [], [], []
            for (bi, si), (sk, tg, sd, _bn) in saved_prev.items():
                if tg < 0:
                    continue
                r_sh = SG._shooter_tac_row(self.tac, bi, si)
                if r_sh < 0:
                    continue
                r_list.append(r_sh); b_list.append(bi); s_list.append(si)
                sk_list.append(sk); tg_list.append(tg); sd_list.append(sd)
            if r_list:
                rt = torch.tensor(r_list, dtype=torch.long, device=dev)
                bt = torch.tensor(b_list, dtype=torch.long, device=dev)
                st_i = torch.tensor(s_list, dtype=torch.long, device=dev)
                tgt_t = torch.tensor(tg_list, dtype=torch.long, device=dev)
                ok = (self.tac.reposition_until[rt, st_i] <= now) & (self.tac.tgt[rt, st_i] < 0) & u_leg[bt, st_i, tgt_t]
                if bool(ok.any()):
                    rt_ok = rt[ok]; st_ok = st_i[ok]
                    self.tac.skill[rt_ok, st_ok] = torch.tensor(sk_list, dtype=self.tac.skill.dtype, device=dev)[ok]
                    self.tac.tgt[rt_ok, st_ok] = tgt_t[ok].to(self.tac.tgt.dtype)
                    self.tac.side[rt_ok, st_ok] = torch.tensor(sd_list, dtype=self.tac.side.dtype, device=dev)[ok]
                    self.tac.born[rt_ok, st_ok] = float(now)

    def apply_blast_safety(self, out_orders, raw: torch.Tensor, card: torch.Tensor):
        """1s blast friendly-fire safety across ALL groups owning shooters."""
        own_all = (raw[..., TR.I["side"]].round().long() == self.own_side_val) & (raw[..., TR.I["alive"]] > 0)
        is_sh = own_all & SG.is_missile_infantry(card)
        if bool(is_sh.any()):
            return SG.apply_blast_stop(out_orders, raw, card, is_sh, own_all, tac=self.tac)
        return out_orders
