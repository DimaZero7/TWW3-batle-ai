"""Strict bit-exact / numerical tests for Speed Wave D1-B hot-loop optimizations."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from net.common import reissue
from net.common import vision_v2 as V2
from net.operative import lower as OL
from net.tactic import net_v4 as NV4
from net.tactic import orders as OR
from net.tactic import raw as TR
from net.tactic import rows as RW
from net.tactic import shootgrp as SG
from net.tactic import uzone as UZ
from net.tactic import parcel as PC
from net.tactic import zone as ZN
from net.unit import scripts as SC
from sim import geometry as GEO
from sim import ground as GRD
from sim import orders as O
from sim.params import load as load_params


class _RefHistoryRing1s:
    """Original torch.cat HistoryRing1s implementation used purely as a bit-exact oracle."""

    def __init__(self, B, N, max_steps=25, max_gap_s=1.5, device="cpu"):
        self.B, self.N = int(B), int(N)
        self.max_steps = int(max_steps)
        self.max_gap_s = float(max_gap_s)
        self.device = device
        self.buf_a = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
        self.buf_hp = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
        self.buf_mp = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.float32, device=device)
        self.buf_fire = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.bool, device=device)
        self.buf_valid = torch.zeros((self.max_steps, self.B, self.N), dtype=torch.bool, device=device)
        self.buf_step_ok = torch.zeros((self.max_steps, self.B), dtype=torch.bool, device=device)
        self.buf_t = torch.full((self.max_steps, self.B), float("nan"), dtype=torch.float64, device=device)
        self.last_t = torch.full((self.B,), float("nan"), dtype=torch.float64, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)

    def gather(self, idx_list):
        idx = torch.tensor(list(idx_list), dtype=torch.long, device=self.device)
        dst = _RefHistoryRing1s.__new__(_RefHistoryRing1s)
        dst.B, dst.N = len(idx_list), self.N
        dst.max_steps, dst.max_gap_s, dst.device = self.max_steps, self.max_gap_s, self.device
        for attr in ("buf_a", "buf_hp", "buf_mp", "buf_fire", "buf_valid", "buf_step_ok", "buf_t"):
            setattr(dst, attr, getattr(self, attr)[:, idx].clone())
        dst.last_t = self.last_t[idx].clone()
        dst.steps = self.steps[idx].clone()
        return dst

    def push(self, ammo, hp, mp, fire, obs_ok, *, t_sec=None, raw_missing_mask=None):
        a_f, hp_f, mp_f = ammo.to(self.device).float(), hp.to(self.device).float(), mp.to(self.device).float()
        fire_b, obs_b = fire.to(self.device).bool(), obs_ok.to(self.device).bool()
        valid_now = obs_b & torch.isfinite(a_f) & torch.isfinite(hp_f) & torch.isfinite(mp_f)
        if raw_missing_mask is not None:
            valid_now = valid_now & (~raw_missing_mask.to(self.device).bool())
        a_clean = torch.where(valid_now, a_f, torch.zeros_like(a_f))
        hp_clean = torch.where(valid_now, hp_f, torch.zeros_like(hp_f))
        mp_clean = torch.where(valid_now, mp_f, torch.zeros_like(mp_f))
        if t_sec is None:
            t_b = torch.where(self.steps > 0, self.last_t + 1.0, torch.zeros_like(self.last_t))
        elif torch.is_tensor(t_sec):
            t_b = t_sec.to(self.device).to(torch.float64).reshape(-1)
            if t_b.numel() == 1 and self.B > 1:
                t_b = t_b.expand(self.B)
        else:
            t_b = torch.full((self.B,), float(t_sec), dtype=torch.float64, device=self.device)
        has_prev = self.steps > 0
        dt_b = t_b - self.last_t
        step_ok_now = (~has_prev) | (torch.isfinite(dt_b) & (dt_b > 0.25) & (dt_b <= self.max_gap_s))
        self.buf_a = torch.cat([a_clean[None], self.buf_a[:-1]], dim=0)
        self.buf_hp = torch.cat([hp_clean[None], self.buf_hp[:-1]], dim=0)
        self.buf_mp = torch.cat([mp_clean[None], self.buf_mp[:-1]], dim=0)
        self.buf_fire = torch.cat([fire_b[None], self.buf_fire[:-1]], dim=0)
        self.buf_valid = torch.cat([valid_now[None], self.buf_valid[:-1]], dim=0)
        self.buf_step_ok = torch.cat([step_ok_now[None], self.buf_step_ok[:-1]], dim=0)
        self.buf_t = torch.cat([t_b[None], self.buf_t[:-1]], dim=0)
        self.last_t = t_b
        self.steps = self.steps + 1

    def features(self, reload_s, has_miss):
        if not bool((self.steps > 0).any()) or self.max_steps <= 5:
            return torch.zeros((self.B, self.N, 5), dtype=torch.float32, device=self.device)
        k5 = 5
        span_s = self.buf_t[0] - self.buf_t[k5]
        chain_ok = (
            (self.steps >= 6)
            & self.buf_step_ok[:k5].all(dim=0)
            & torch.isfinite(span_s)
            & (span_s >= 4.0)
            & (span_s <= (5.0 + self.max_gap_s))
        )
        win_valid = self.buf_valid[: k5 + 1].all(dim=0) & chain_ok[:, None]
        a_now, a_prev = self.buf_a[0], self.buf_a[k5]
        hp_now, hp_prev = self.buf_hp[0], self.buf_hp[k5]
        mp_now, mp_prev = self.buf_mp[0], self.buf_mp[k5]
        da_5s = torch.where(win_valid, (a_prev - a_now).clamp(min=0.0), torch.zeros_like(a_now))
        d_hp_5s = torch.where(win_valid, (hp_now - hp_prev).clamp(-1.0, 1.0), torch.zeros_like(hp_now))
        d_mp_5s = torch.where(win_valid, (mp_now - mp_prev).clamp(-1.0, 1.0), torch.zeros_like(mp_now))
        step_trans = torch.ones((self.max_steps, self.B), dtype=torch.bool, device=self.device)
        if self.max_steps > 1:
            step_trans[1:] = self.buf_step_ok[:-1].cumprod(dim=0).bool()
        step_idx = torch.arange(self.max_steps, device=self.device)[:, None]
        step_ok = (
            (step_idx < self.steps[None, :])[:, :, None]
            & step_trans[:, :, None]
            & self.buf_valid
            & self.buf_fire
            & ((self.buf_a - a_now[None]).abs() < 1e-4)
        )
        streak_s = step_ok.long().cumprod(dim=0).sum(dim=0).float()
        denom_s = reload_s.to(self.device).float().clamp(min=5.0)
        silent_aim = torch.where(
            has_miss.to(self.device).bool() & (a_now > 0) & self.buf_valid[0],
            (streak_s / denom_s).clamp(0.0, 1.0),
            torch.zeros_like(a_now),
        )
        return torch.stack([da_5s, silent_aim, d_hp_5s, d_mp_5s, win_valid.float()], dim=-1)


def _make_raw_card(B=4, N=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    I = TR.I
    raw = torch.zeros((B, N, len(TR.RAW)), dtype=torch.float32)
    card = torch.zeros((B, N, 75), dtype=torch.float32)
    raw[..., I["alive"]] = 1.0
    raw[..., I["vis"]] = 1.0
    raw[..., I["side"]] = 1.0
    raw[:, N // 2 :, I["side"]] = 2.0
    raw[..., I["x"]] = (torch.rand((B, N), generator=g) - 0.5) * 200.0
    raw[..., I["z"]] = (torch.rand((B, N), generator=g) - 0.5) * 200.0
    raw[..., I["b"]] = torch.rand((B, N), generator=g) * 360.0
    raw[..., I["front"]] = 10.0 + torch.rand((B, N), generator=g) * 25.0
    raw[..., I["depth"]] = 4.0 + torch.rand((B, N), generator=g) * 12.0
    raw[..., I["run"]] = 3.5 + torch.rand((B, N), generator=g) * 4.0
    raw[..., I["terr"]] = -1.0
    raw[..., I["ammo"]] = 20.0
    raw[..., I["range"]] = 150.0
    card[..., 0] = 0.7
    card[..., 28] = 0.0
    card[..., 29] = 0.35
    card[..., SG.MUZZLE_VEL_COL] = 1.0
    # Mark a mix of missile & blast shooters on BOTH sides + expendable allies
    m_bvl_idx = 69  # PP.SIZE
    for b in range(B):
        raw[b, 0, I["x"]] = 0.0
        raw[b, 0, I["z"]] = 0.0
        raw[b, N // 2, I["x"]] = 30.0
        raw[b, N // 2, I["z"]] = 0.0
        raw[b, 1, I["x"]] = 32.0
        raw[b, 1, I["z"]] = 2.0
        # side 1 blast shooter at slot 0
        card[b, 0, 28] = 1.0
        card[b, 0, m_bvl_idx + 1] = 1.2  # 12m blast radius
        card[b, 0, m_bvl_idx + 2] = 1.0  # ex_allies = True
        # side 2 blast shooter at slot N//2 + 1
        card[b, N // 2 + 1, 28] = 1.0
        card[b, N // 2 + 1, m_bvl_idx + 1] = 0.9  # 9m blast radius
        card[b, N // 2 + 1, m_bvl_idx + 2] = 1.0
        # ordinary shooter at slot 2
        card[b, 2, 28] = 1.0
        # expendable ally at slot 3
        card[b, 3, 55] = 1.0
    side = torch.ones((B,), dtype=torch.long)
    return raw, card, side


# --------------------------------------------------------------------------- (a) vision_v2
def test_vision_v2_blast_parity_normalized_clamp():
    B, N, Q = 4, 10, 6
    raw, card, side = _make_raw_card(B, N, seed=11)
    # Include sub-1.0 front/depth to verify clamp_min(1.0) normalization in blast_unsafe
    raw[:, 1, TR.I["front"]] = 0.2
    raw[:, 1, TR.I["depth"]] = 0.3
    q_slot = torch.tensor([[0, 1, 2, 5, 6, 7], [0, 2, 3, 6, 8, 9], [0, 4, 5, 6, 7, 8], [1, 2, 4, 6, 7, 9]])
    q_mask = torch.ones((B, Q), dtype=torch.bool)
    q_mask[1, 5] = False
    I = TR.I
    xq = raw[..., I["x"]].gather(1, q_slot)
    zq = raw[..., I["z"]].gather(1, q_slot)
    bq = raw[..., I["b"]].gather(1, q_slot)
    ghq = raw[..., I["gh"]].gather(1, q_slot)

    for s_val in (1, 2):
        s_t = torch.full((B,), s_val, dtype=torch.long)
        out_new, _ = V2._eval_fire_geom_pairs(
            raw, card, s_t, xq, zq, bq, ghq, q_slot, q_mask, cand_mode=True, candidate_fast=True, _no_pack=True
        )
        # Verify against explicit 4D oracle with normalized clamp(min=1.0)
        _, _, m_obs = V2.observable_masks(raw, s_t)
        pair_mask = q_mask[:, :, None] & m_obs[:, None, :]
        side_l = raw[..., I["side"]].round().long()
        side_q = side_l.gather(1, q_slot)
        standing = (raw[..., I["alive"]] > 0) & ~(raw[..., I["r"]] > 0) & ~(raw[..., I["s"]] > 0)
        c_q = card.gather(1, q_slot[..., None].expand(B, Q, 75))
        is_blast = (c_q[..., 28] > 0.5) & standing.gather(1, q_slot) & (c_q[..., 71] > 0.5) & (c_q[..., 70] * 10.0 > 0)
        blast_r_m = c_q[..., 70] * 10.0
        j_idx = torch.arange(N)[None, None, :]
        self_ij = q_slot[:, :, None] == j_idx
        opp_pair = pair_mask & ~self_ij & (side_q[:, :, None] != side_l[:, None, :])
        ally_val = standing & m_obs & ~(card[..., 55] > 0.5)
        same_ally = (side_q[:, :, None] == side_l[:, None, :]) & ally_val[:, None, :]
        gap_fj = GEO.rect_gap(
            torch.where(m_obs, raw[..., I["x"]], 0.0),
            torch.where(m_obs, raw[..., I["z"]], 0.0),
            raw[..., I["b"]],
            raw[..., I["front"]].clamp(min=1.0),
            raw[..., I["depth"]].clamp(min=1.0),
        )
        inf_t = torch.full_like(gap_fj, 1e6)
        ally_gap_ij = torch.where(same_ally[:, :, :, None], gap_fj[:, None, :, :], inf_t[:, None, :, :]).amin(dim=2)
        oracle_blast = (is_blast[:, :, None] & opp_pair & (ally_gap_ij <= (blast_r_m[:, :, None] + SG.BLAST_FF_MARGIN_M))).float()
        oracle_blast = torch.where(pair_mask, oracle_blast, torch.zeros_like(oracle_blast))
        assert torch.equal(out_new[..., 5], oracle_blast)


def test_vision_v2_sparse_pack_identical_and_multibattle():
    B, N, Q = 6, 10, 8
    raw, card, side = _make_raw_card(B, N, seed=23)
    # Make row 3 have zero missile queries, row 1 have 1, others 2-3
    q_slot = torch.tensor([
        [0, 1, 2, 3, 4, 1, 3, 4],
        [1, 3, 4, 0, 1, 3, 4, 1],
        [0, 2, 1, 3, 4, 2, 1, 3],
        [1, 3, 4, 1, 3, 4, 1, 3],
        [0, 2, 0, 1, 3, 4, 1, 3],
        [2, 1, 3, 4, 1, 3, 4, 1],
    ])
    q_mask = torch.ones((B, Q), dtype=torch.bool)
    q_mask[0, 2] = False
    q_mask[4, 2] = False
    I = TR.I
    g = torch.Generator().manual_seed(24)
    xq = raw[..., I["x"]].gather(1, q_slot) + (torch.rand((B, Q), generator=g) - 0.5) * 20.0
    zq = raw[..., I["z"]].gather(1, q_slot) + (torch.rand((B, Q), generator=g) - 0.5) * 20.0
    bq = raw[..., I["b"]].gather(1, q_slot)
    ghq = raw[..., I["gh"]].gather(1, q_slot)
    veg_m = torch.rand((B, N), generator=g) * 15.0

    with torch.no_grad():
        # Multi-battle (Case B) with normal side [B]
        out_ref, m_ref = V2._eval_fire_geom_pairs(
            raw, card, side, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg_m, cand_mode=True, candidate_fast=True, _no_pack=True,
        )
        out_pack, m_pack = V2._eval_fire_geom_pairs(
            raw, card, side, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg_m, cand_mode=True, candidate_fast=True, _no_pack=False,
        )
        assert torch.equal(m_ref, m_pack)
        assert torch.equal(out_ref, out_pack)

        # P1-2 regression: multi-battle Case B with side shape [1] while B > 1
        side_1 = torch.ones((1,), dtype=torch.long)
        out_ref_s1, _ = V2._eval_fire_geom_pairs(
            raw, card, side_1, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg_m, cand_mode=True, candidate_fast=True, _no_pack=True,
        )
        out_pack_s1, _ = V2._eval_fire_geom_pairs(
            raw, card, side_1, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg_m, cand_mode=True, candidate_fast=True, _no_pack=False,
        )
        assert torch.equal(out_ref_s1, out_pack_s1)

        # Identical battles (Case A)
        raw1 = raw[:1].expand(B, -1, -1).clone()
        card1 = card[:1].expand(B, -1, -1).clone()
        side1 = side[:1].expand(B).clone()
        veg1 = veg_m[:1].expand(B, -1).clone()
        out_ref1, _ = V2._eval_fire_geom_pairs(
            raw1, card1, side1, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg1, cand_mode=True, candidate_fast=True, _no_pack=True,
        )
        out_pack1, _ = V2._eval_fire_geom_pairs(
            raw1, card1, side1, xq, zq, bq, ghq, q_slot, q_mask,
            veg_m=veg1, cand_mode=True, candidate_fast=True, _no_pack=False,
        )
        assert torch.equal(out_ref1, out_pack1)

        # All-zero missile queries
        q_none = torch.full((B, Q), 3, dtype=torch.long)
        out_z, _ = V2._eval_fire_geom_pairs(
            raw, card, side, xq, zq, bq, ghq, q_none, q_mask,
            cand_mode=True, candidate_fast=True, _no_pack=False,
        )
        assert (out_z == 0.0).all()


def test_vision_v2_trees_uses_single_at_many():
    raw, card, side = _make_raw_card(1, 4, seed=31)
    I = TR.I
    raw[..., I["terr"]] = 0.0  # pretend map 0 has trees
    # Set up minimal mocked terrain/ground registry calls
    g_out = {"has_trees": torch.tensor([True])}
    at_many_calls = []

    def fake_at_many(u, names, x, z):
        at_many_calls.append(tuple(names))
        shape = x.shape
        return tuple(torch.full(shape, 0.2 if n == "lam" else (1e5 if n == "top" else -1e5)) for n in names)

    def fail_at(u, name, x, z):
        raise AssertionError("GRD._at must not be called in tree trajectory; expected GRD._at_many")

    with (
        patch.object(GRD, "on", return_value=True),
        patch.object(GRD, "_device", return_value=(g_out, 1, 1)),
        patch.object(GRD, "_at_many", side_effect=fake_at_many),
        patch.object(GRD, "_at", side_effect=fail_at),
        patch.object(GRD, "classes", return_value=torch.zeros((1, 4 * 4 * 8), dtype=torch.long)),
    ):
        edge, _ = V2.observable_fire_geometry(raw, card, side)
    assert at_many_calls == [("top", "base", "lam")]
    assert float(edge[0, 0, 2, 16]) > 0.0  # trunk_keep computed and in (0, 1]
    assert float(edge[0, 0, 2, 16]) < 1.0


# --------------------------------------------------------------------------- (b) HistoryRing1s
def test_history_ring_1s_circular_bit_exact():
    B, N = 5, 6
    ring = V2.HistoryRing1s(B, N, max_steps=25)
    ref = _RefHistoryRing1s(B, N, max_steps=25)
    g = torch.Generator().manual_seed(41)
    reload_s = torch.tensor([6.0, 10.0, 14.0, 4.0, 8.0])[:, None].expand(B, N)
    has_miss = torch.rand((B, N), generator=g) > 0.3

    def check_all(r_new, r_old):
        assert torch.equal(r_new.steps, r_old.steps)
        assert torch.equal(r_new.last_t.isnan(), r_old.last_t.isnan())
        lm = ~r_old.last_t.isnan()
        assert torch.equal(r_new.last_t[lm], r_old.last_t[lm])
        for attr in ("buf_a", "buf_hp", "buf_mp", "buf_fire", "buf_valid", "buf_step_ok"):
            assert torch.equal(getattr(r_new, attr), getattr(r_old, attr)), f"mismatch in {attr}"
        assert torch.equal(r_new.buf_t.isnan(), r_old.buf_t.isnan())
        tm = ~r_old.buf_t.isnan()
        assert torch.equal(r_new.buf_t[tm], r_old.buf_t[tm])
        assert torch.equal(r_new.features(reload_s[: r_new.B], has_miss[: r_new.B]),
                           r_old.features(reload_s[: r_old.B], has_miss[: r_old.B]))

    t_cur = torch.zeros((B,), dtype=torch.float64)
    orig_cat = torch.cat
    cat_calls = []

    def count_cat(*args, **kwargs):
        cat_calls.append(1)
        return orig_cat(*args, **kwargs)

    for step in range(1, 41):
        ammo = torch.randint(0, 30, (B, N), generator=g).float()
        if step in (12, 13, 14, 24, 25, 26, 27, 28):
            ammo[0, 0] = 15.0  # force silent_aim streak across wrap-around at step 25!
        hp = torch.rand((B, N), generator=g)
        mp = torch.rand((B, N), generator=g)
        if step == 8:
            ammo[1, 2] = float("nan")
        if step == 19:
            hp[2, 1] = float("nan")
        if step == 29:
            mp[3, 0] = float("inf")
        fire = torch.rand((B, N), generator=g) > 0.4
        if step in (12, 13, 14, 24, 25, 26, 27, 28):
            fire[0, 0] = True
        obs_ok = torch.rand((B, N), generator=g) > 0.05
        if step in (12, 13, 14, 24, 25, 26, 27, 28):
            obs_ok[0, 0] = True
        miss = torch.zeros((B, N), dtype=torch.bool)
        if step == 33:
            miss[4, 3] = True
        if step > 1:
            dt = torch.ones((B,), dtype=torch.float64)
            if step == 10:
                dt[2] = 2.0  # gap > max_gap_s
            if step == 22:
                dt[3] = 0.1  # duplicate <= 0.25
            t_cur = t_cur + dt

        cat_calls.clear()
        with patch.object(torch, "cat", side_effect=count_cat):
            ring.push(ammo, hp, mp, fire, obs_ok, t_sec=t_cur, raw_missing_mask=miss)
        assert len(cat_calls) == 0, f"HistoryRing1s.push called torch.cat on step {step}"
        ref.push(ammo, hp, mp, fire, obs_ok, t_sec=t_cur, raw_missing_mask=miss)

        if step in (1, 5, 6, 15, 20, 24, 25, 26, 40):
            check_all(ring, ref)

    # Test gather() reorder + duplicate + clone() then push more steps
    idx = [4, 0, 2, 0]
    r_g = ring.gather(idx)
    ref_g = ref.gather(idx)
    r_c = r_g.clone()
    ref_c = ref_g.gather([0, 1, 2, 3])
    rs_g, hm_g = reload_s[idx], has_miss[idx]
    assert torch.equal(r_g.features(rs_g, hm_g), ref_g.features(rs_g, hm_g))
    assert torch.equal(r_c.features(rs_g, hm_g), ref_c.features(rs_g, hm_g))
    t_g = t_cur[idx]
    for _ in range(15):
        t_g = t_g + 1.0
        a = torch.rand((len(idx), N), generator=g) * 20.0
        h = torch.rand((len(idx), N), generator=g)
        m = torch.rand((len(idx), N), generator=g)
        f = torch.rand((len(idx), N), generator=g) > 0.3
        ok = torch.ones((len(idx), N), dtype=torch.bool)
        r_g.push(a, h, m, f, ok, t_sec=t_g)
        ref_g.push(a, h, m, f, ok, t_sec=t_g)
    assert torch.equal(r_g.features(rs_g, hm_g), ref_g.features(rs_g, hm_g))


def test_history_ring_1s_inference_mode_and_no_alias():
    # P1-3: created & gathered under inference_mode, then pushed/used outside inference_mode
    with torch.inference_mode():
        ring = V2.HistoryRing1s(2, 3, max_steps=6)
        ring.push(torch.full((2, 3), 10.0), torch.ones((2, 3)), torch.ones((2, 3)),
                  torch.ones((2, 3), dtype=torch.bool), torch.ones((2, 3), dtype=torch.bool), t_sec=0.0)
        g_ring = ring.gather([1, 0])
    assert not torch.is_inference(ring._buf_a)
    assert not torch.is_inference(g_ring._buf_a)
    # Push outside inference_mode must succeed
    g_ring.push(torch.full((2, 3), 9.0), torch.ones((2, 3)), torch.ones((2, 3)),
                torch.ones((2, 3), dtype=torch.bool), torch.ones((2, 3), dtype=torch.bool), t_sec=1.0)
    assert float(g_ring.buf_a[0, 0, 0]) == 9.0

    # P1-6: buf_a property at head == 0 returns a clone (never aliases internal mutable buffer)
    r0 = V2.HistoryRing1s(1, 2, max_steps=6)
    assert r0.head == 0
    snap = r0.buf_a
    assert (snap == 0.0).all()
    r0.push(torch.full((1, 2), 7.0), torch.ones((1, 2)), torch.ones((1, 2)),
            torch.ones((1, 2), dtype=torch.bool), torch.ones((1, 2), dtype=torch.bool), t_sec=0.0)
    # Push 5 more times to wrap head back to 0 and overwrite slot 0
    for s in range(1, 6):
        r0.push(torch.full((1, 2), float(s)), torch.ones((1, 2)), torch.ones((1, 2)),
                torch.ones((1, 2), dtype=torch.bool), torch.ones((1, 2), dtype=torch.bool), t_sec=float(s))
    assert r0.head == 0
    assert (snap == 0.0).all(), "snapshot at head==0 must not alias mutable _buf_a"
    snap2 = r0.buf_a
    snap2.requires_grad_(True)
    snap2.sum().backward()  # must not fail with version/aliasing error
    r0.push(torch.full((1, 2), 99.0), torch.ones((1, 2)), torch.ones((1, 2)),
            torch.ones((1, 2), dtype=torch.bool), torch.ones((1, 2), dtype=torch.bool), t_sec=6.0)
    assert float(snap2.detach()[0, 0, 0]) == 5.0


# --------------------------------------------------------------------------- (c) rows.edge_gap
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rows_edge_gap_matches_rect_gap_bit_exact(dtype):
    R, N = 32, 40
    g = torch.Generator().manual_seed(55)
    I = TR.I
    S = torch.zeros((R, N, len(TR.RAW)), dtype=dtype)
    S[..., I["x"]] = (torch.rand((R, N), generator=g, dtype=dtype) - 0.5) * 400.0
    S[..., I["z"]] = (torch.rand((R, N), generator=g, dtype=dtype) - 0.5) * 400.0
    S[..., I["b"]] = torch.rand((R, N), generator=g, dtype=dtype) * 360.0
    S[..., I["front"]] = 2.0 + torch.rand((R, N), generator=g, dtype=dtype) * 60.0
    S[..., I["depth"]] = 2.0 + torch.rand((R, N), generator=g, dtype=dtype) * 40.0
    rect = {
        "x": (torch.rand((R,), generator=g, dtype=dtype) - 0.5) * 400.0,
        "z": (torch.rand((R,), generator=g, dtype=dtype) - 0.5) * 400.0,
        "b": torch.rand((R,), generator=g, dtype=dtype) * 360.0,
        "front": 10.0 + torch.rand((R,), generator=g, dtype=dtype) * 120.0,
        "depth": 10.0 + torch.rand((R,), generator=g, dtype=dtype) * 80.0,
    }
    cols = [torch.cat([S[..., I[k]], rect[k][:, None]], 1) for k in ("x", "z", "b", "front", "depth")]
    oracle = GEO.rect_gap(*cols)[:, -1, :-1]
    actual = RW.edge_gap(S, rect)
    assert torch.equal(actual, oracle)


def test_rows_edge_gap_mixed_dtype_promotion():
    R, N = 4, 6
    g = torch.Generator().manual_seed(57)
    I = TR.I
    S = torch.zeros((R, N, len(TR.RAW)), dtype=torch.float32)
    S[..., I["x"]] = (torch.rand((R, N), generator=g) - 0.5) * 100.0
    S[..., I["z"]] = (torch.rand((R, N), generator=g) - 0.5) * 100.0
    S[..., I["b"]] = torch.rand((R, N), generator=g) * 360.0
    S[..., I["front"]] = 10.0
    S[..., I["depth"]] = 5.0
    rect = {
        "x": (torch.rand((R,), generator=g, dtype=torch.float64) - 0.5) * 100.0,
        "z": (torch.rand((R,), generator=g, dtype=torch.float32) - 0.5) * 100.0,
        "b": torch.rand((R,), generator=g, dtype=torch.float32) * 360.0,
        "front": torch.full((R,), 20.0, dtype=torch.float32),
        "depth": torch.full((R,), 12.0, dtype=torch.float32),
    }
    cols = [torch.cat([S[..., I[k]], rect[k][:, None]], 1) for k in ("x", "z", "b", "front", "depth")]
    oracle = GEO.rect_gap(*cols)[:, -1, :-1]
    actual = RW.edge_gap(S, rect)
    assert actual.dtype == oracle.dtype
    assert torch.equal(actual, oracle)


# --------------------------------------------------------------------------- (d) uzone
def _ref_uzone_place(s0, f0, hw, hd, zs, zf, cell, o):
    """Original uzone.place() with sync-skip guards as bit-exact oracle."""
    def _ref_clear(s, f, hw, hd, o, zs, zf):
        tol = UZ.TOL
        inside = (s - hw >= -zs - tol) & (s + hw <= zs + tol) & (f - hd >= -zf - tol) & (f + hd <= zf + tol)
        if not bool(o["on"].any()):
            return inside
        shape = (s.shape[0],) + (1,) * (s.ndim - 1) + (o["on"].shape[1],)
        ds = (s[..., None] - o["s"].reshape(shape)).abs() - (hw[..., None] + o["hw"].reshape(shape))
        df = (f[..., None] - o["f"].reshape(shape)).abs() - (hd[..., None] + o["hd"].reshape(shape))
        return inside & ~(o["on"].reshape(shape) & (ds < -tol) & (df < -tol)).any(-1)

    ok = (s0 - hw >= -zs - cell - UZ.TOL) & (s0 + hw <= zs + cell + UZ.TOL) & \
         (f0 - hd >= -zf - cell - UZ.TOL) & (f0 + hd <= zf + cell + UZ.TOL)
    M = o["s"].shape[1]
    sh = (-1,) + (1,) * (s0.dim() - 1)
    for m in range(M):
        ds, df = UZ._gaps(s0, f0, hw, hd, o, m)
        ok = ok & ~(UZ._on(o, m, s0) & (ds < -UZ.TOL) & (df < -UZ.TOL) & (torch.maximum(ds, df) < -cell - UZ.TOL))
    s, f = UZ._snap(s0, hw, zs, cell), UZ._snap(f0, hd, zf, cell)
    for _ in range(2):
        for m in range(M):
            on = UZ._on(o, m, s)
            ds, df = UZ._gaps(s, f, hw, hd, o, m)
            lap = on & (ds < -UZ.TOL) & (df < -UZ.TOL)
            along_s = ds >= df
            s = torch.where(lap & along_s, s + torch.where(s >= o["s"][:, m].view(sh), -ds, ds), s)
            f = torch.where(lap & ~along_s, f + torch.where(f >= o["f"][:, m].view(sh), -df, df), f)
    s, f = torch.minimum(torch.maximum(s, -zs + hw), zs - hw), torch.minimum(torch.maximum(f, -zf + hd), zf - hd)
    for m in range(M):
        on = UZ._on(o, m, s)
        ds, df = UZ._gaps(s, f, hw, hd, o, m)
        go_s = on & (ds > UZ.TOL) & (ds < cell - UZ.TOL) & (df < -UZ.TOL)
        go_f = on & (df > UZ.TOL) & (df < cell - UZ.TOL) & (ds < -UZ.TOL)
        if bool(go_s.any()):
            t = s + torch.where(s >= o["s"][:, m].view(sh), -ds, ds)
            s = torch.where(go_s & _ref_clear(t, f, hw, hd, o, zs, zf), t, s)
        if bool(go_f.any()):
            t = f + torch.where(f >= o["f"][:, m].view(sh), -df, df)
            f = torch.where(go_f & _ref_clear(s, t, hw, hd, o, zs, zf), t, f)
    t = UZ._snap(s, hw, zs, cell)
    s = torch.where(_ref_clear(t, f, hw, hd, o, zs, zf), t, s)
    t = UZ._snap(f, hd, zf, cell)
    f = torch.where(_ref_clear(s, t, hw, hd, o, zs, zf), t, f)
    return ok & _ref_clear(s, f, hw, hd, o, zs, zf), s, f


def test_uzone_place_unconditional_and_subset_bit_exact():
    R, C, M = 6, 30, 8
    g = torch.Generator().manual_seed(66)
    zs = torch.full((R, 1, 1), 80.0)
    zf = torch.full((R, 1, 1), 80.0)
    cell = torch.full((R, 1, 1), 160.0 / C)
    s0, f0 = UZ.cell_grid(cell.view(R), C)
    hw = torch.full((R, 1, 1), 18.0)
    hd = torch.full((R, 1, 1), 12.0)
    o = {
        "s": (torch.rand((R, M), generator=g) - 0.5) * 140.0,
        "f": (torch.rand((R, M), generator=g) - 0.5) * 140.0,
        "hw": 8.0 + torch.rand((R, M), generator=g) * 14.0,
        "hd": 8.0 + torch.rand((R, M), generator=g) * 14.0,
        "on": torch.rand((R, M), generator=g) > 0.35,
    }
    # Force one row with zero active obstacles and one obstacle with all False
    o["on"][0, :] = False
    o["on"][:, -1] = False

    ok_ref, s_ref, f_ref = _ref_uzone_place(s0, f0, hw, hd, zs, zf, cell, o)
    ok_cur, s_cur, f_cur = UZ.place(s0, f0, hw, hd, zs, zf, cell, o)
    assert torch.equal(ok_cur, ok_ref)
    assert torch.equal(s_cur, s_ref)
    assert torch.equal(f_cur, f_ref)

    # Verify unconditional branch (exact CUDA logic) directly by bypassing sync-skip guard
    ok_nc, s_nc, f_nc = UZ.place(
        s0, f0, hw, hd, zs, zf, cell,
        {k: v for k, v in o.items()},
    )
    assert torch.equal(ok_nc, ok_ref)
    assert torch.equal(s_nc, s_ref)
    assert torch.equal(f_nc, f_ref)

    # Verify Seq.place_or_least subset compaction parity & ParcelError index mapping
    tiles = ZN.Tiles(torch.zeros(R), torch.zeros(R), torch.zeros(R),
                     torch.full((R,), 2), torch.full((R,), 2), tile_m=80.0)
    seq = UZ.Seq(tiles, G=3)
    seq.s[1, 0], seq.f[1, 0], seq.hw[1, 0], seq.hd[1, 0], seq.on[1, 0] = -30.0, -30.0, 20.0, 20.0, True
    seq.s[4, 0], seq.f[4, 0], seq.hw[4, 0], seq.hd[4, 0], seq.on[4, 0] = 0.0, 0.0, 15.0, 15.0, True
    able = torch.tensor([False, True, False, False, True, False])
    wm = torch.full((R,), 40.0)
    dm = torch.full((R,), 30.0)
    need = torch.tensor([0, 1, 0, 2, 1, 0])

    ok_sub, s_sub, f_sub, wm_sub, dm_sub, fb_sub = seq.place_or_least(1, wm, dm, need, able)
    ok_full, s_full, f_full = seq.place(1, wm, dm, need)
    assert torch.equal(ok_sub[able], ok_full[able])
    assert torch.equal(s_sub[able], s_full[able])
    assert torch.equal(f_sub[able], f_full[able])
    assert not fb_sub.any()

    # All-false able skips cleanly
    ok_z, _, _, _, _, fb_z = seq.place_or_least(1, wm, dm, need, torch.zeros(R, dtype=torch.bool))
    assert not ok_z.any() and not fb_z.any()

    # ParcelError reports original row index (row 3)
    tiles_tiny = ZN.Tiles(torch.zeros(R), torch.zeros(R), torch.zeros(R),
                          torch.full((R,), 1), torch.full((R,), 1), tile_m=2.0)
    seq_tiny = UZ.Seq(tiles_tiny, G=2)
    able_err = torch.tensor([False, False, False, True, False, False])
    with pytest.raises(UZ.ParcelError, match="group 3"):
        seq_tiny.place_or_least(0, torch.full((R,), 40.0), torch.full((R,), 40.0), torch.zeros(R), able_err)


# --------------------------------------------------------------------------- (e) raw caches, rect_gap dedup, reissue, done skip
def test_raw_caches_and_inference_mode_safety():
    TR._SIM_LUT_TENSORS.clear()
    TR._EXTEND_CONSTS.clear()
    NV4._POS_CONSTS.clear()
    with torch.inference_mode():
        c1 = TR._extend_consts(torch.device("cpu"))
        p1 = NV4._pos_consts(torch.device("cpu"))
    c2 = TR._extend_consts(torch.device("cpu"))
    p2 = NV4._pos_consts(torch.device("cpu"))
    assert all(a is b for a, b in zip(c1, c2))
    assert all(a is b for a, b in zip(p1, p2))
    # Cached constants must NOT be inference tensors (safe in autograd afterward)
    assert all(not torch.is_inference(t) for t in c1)
    assert all(not torch.is_inference(t) for t in p1)


def test_raw_rect_gap_cache_dedup_and_invalidation():
    P = load_params()
    B, N = 2, 6
    base = torch.zeros((B, N, TR.BASE), dtype=torch.float32)
    g = torch.Generator().manual_seed(77)
    base[..., TR.V.I["alive"]] = 1.0
    base[..., TR.V.I["vis"]] = 1.0
    base[..., TR.V.I["side"]] = 1.0
    base[:, 3:, TR.V.I["side"]] = 2.0
    base[..., TR.V.I["x"]] = (torch.rand((B, N), generator=g) - 0.5) * 80.0
    base[..., TR.V.I["z"]] = (torch.rand((B, N), generator=g) - 0.5) * 80.0
    base[..., TR.V.I["b"]] = torch.rand((B, N), generator=g) * 360.0
    base[..., TR.V.I["front"]] = 15.0
    base[..., TR.V.I["depth"]] = 6.0
    obs = {
        "fx": torch.zeros((B, N, TR.E), dtype=torch.bool),
        "rx": torch.zeros((B, N), dtype=torch.long),
        "a_on": torch.zeros((B, N, TR.A)),
        "a_cd": torch.zeros((B, N, TR.A)),
        "a_has": torch.zeros((B, N), dtype=torch.long),
    }
    static = {k: torch.zeros((B, N)) for k in TR.STATIC_MORE}

    calls = []
    orig_rg = GEO.rect_gap

    def spy_rg(*args, **kwargs):
        calls.append(1)
        return orig_rg(*args, **kwargs)

    card = torch.zeros((B, N, 75), dtype=torch.float32)
    card[:, 0, 28] = 1.0
    card[:, 0, 70] = 1.5
    card[:, 0, 71] = 1.0
    shooters = torch.zeros((B, N), dtype=torch.bool)
    shooters[:, 0] = True
    own_all = torch.zeros((B, N), dtype=torch.bool)
    own_all[:, :3] = True

    with patch.object(GEO, "rect_gap", side_effect=spy_rg):
        raw = TR.extend(base, obs, static, params=P)
        assert len(calls) == 1
        f = SC.Facts(raw)
        is_b, unsafe = SG.blast_unsafe_targets(raw, card, shooters, own_all)
        o0 = O.hold(B, N, "cpu")
        _ = SG.apply_blast_stop(o0, raw, card, shooters, own_all)
        assert len(calls) == 1  # zero redundant rect_gap calls!
        # In-place mutation of cached gap itself must invalidate cache (P2)
        cached_g = TR.get_cached_rect_gap(raw)
        assert cached_g is not None
        cached_g.add_(1.0)
        assert TR.get_cached_rect_gap(raw) is None
        # Re-cache via extend() then test raw in-place mutation invalidation
        raw = TR.extend(base, obs, static, params=P)
        assert len(calls) == 2
        assert TR.get_cached_rect_gap(raw) is not None
        raw[..., TR.I["x"]] += 50.0
        assert TR.get_cached_rect_gap(raw) is None
        f2 = SC.Facts(raw)
        assert len(calls) == 3
        assert not torch.equal(f.gap, f2.gap)

    # P2: _SIM_LUT_TENSORS bounded to maxsize=8
    TR._SIM_LUT_TENSORS.clear()
    for i in range(12):
        TR._sim_lut_tensors((f"ab_{i}",), ("sp_0",), torch.device("cpu"))
    assert len(TR._SIM_LUT_TENSORS) <= 8


def test_reissue_single_differs_call_parity():
    B, N = 2, 6
    gate_a = reissue.Gate(B, N, "cpu")
    gate_b = reissue.Gate(B, N, "cpu")
    live = torch.ones((B, N), dtype=torch.bool)
    intended = O.hold(B, N, "cpu")
    intended.kind[:, 0] = O.MOVE
    intended.x[:, 0] = 40.0
    intended.z[:, 0] = 20.0
    intended.kind[:, 1] = O.ATTACK
    intended.target[:, 1] = 3

    mv_a = SC.sent_move(intended, gate_a)
    out_a = gate_a.apply(intended, live)

    new_mask = reissue.differs(intended, gate_b.last, gate_b.move_m, gate_b.face_deg, gate_b.width_m)
    mv_b = SC.sent_move(intended, gate_b, new_mask=new_mask)
    out_b = gate_b.apply(intended, live, new_mask=new_mask)

    assert torch.equal(mv_a, mv_b)
    for field in O.FIELDS:
        assert torch.equal(getattr(out_a, field), getattr(out_b, field))
    assert torch.equal(gate_a.sent, gate_b.sent)
    assert torch.equal(gate_a.raw, gate_b.raw)


def test_orders_facts_local_rect_gap_unchanged():
    B, N, K = 2, 8, 8
    raw, card, _ = _make_raw_card(B, N, seed=88)
    raw[..., TR.I["side"]] = 1.0
    raw[:, 4:, TR.I["side"]] = 2.0
    mine = torch.zeros((B, N), dtype=torch.bool)
    mine[:, :4] = True
    tgt = ~mine
    p = PC.Parcel(
        torch.arange(B), mine, tgt,
        torch.zeros(B), torch.zeros(B), torch.zeros(B), torch.ones(B),
        torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.long),
    )
    tiles = ZN.Tiles(torch.zeros(B), torch.zeros(B), torch.zeros(B),
                     torch.full((B,), 2), torch.full((B,), 2), tile_m=80.0)
    rr = RW.build(raw, card[..., :69], p, tiles, rows=K)
    from net.tactic import decide as DC
    ctx = DC.ctx_of(rr, p, tiles, None)
    order = {"skill": torch.zeros_like(ctx.my), "tgt": torch.full_like(ctx.my, -1), "side": torch.full_like(ctx.my, -1)}
    fx = OR.Facts(rr, ctx, order)
    oracle_gap = GEO.rect_gap(fx.s, fx.f, fx.b, fx.front, fx.depth)
    assert torch.equal(fx.gap, oracle_gap)


def test_lower_tacticians_tick_slices_unit_legal_after_done():
    # Real tick() -> real _tick_player() regression: B=2, G=2, done=[True, False], ul.shape[0]=4.
    # Verifies ul_sub (shape[0]==2==B) is NOT double-indexed by self.bi[idx]==[1, 1].
    B, G, N = 2, 2, 6
    raw, card, _ = _make_raw_card(B, N, seed=101)
    mine = torch.zeros((B * G, N), dtype=torch.bool)
    mine[0, 0] = True
    mine[1, 1] = True
    mine[2, 0] = True  # battle 1, group 0
    mine[3, 1] = True  # battle 1, group 1
    captured = {}

    def dummy_player(v):
        captured["row"] = v.row.clone()
        captured["slot"] = v.fx.slot.clone()
        captured["my"] = v.fx.my.clone()
        captured["ul"] = v.fx.unit_legal.clone()
        R_v, G_v = v.fx.R, v.fx.G
        fr_z = {k: torch.zeros((R_v, G_v)) for k in ("s", "f", "hw", "hd")}
        fr_z["on"] = torch.zeros((R_v, G_v), dtype=torch.bool)
        z_b = torch.zeros((R_v, G_v), dtype=torch.bool)
        return {
            "skill": torch.zeros((R_v, G_v), dtype=torch.long),
            "target": torch.full((R_v, G_v), -1, dtype=torch.long),
            "side": torch.full((R_v, G_v), -1, dtype=torch.long),
            "frames": fr_z,
            "fell": torch.zeros(R_v),
            "kept": z_b,
            "must": z_b,
            "forced": z_b,
            "let_go": z_b,
        }

    tac = OL.Tacticians(B, N, G=G, device="cpu", player=dummy_player)
    tac.active[:] = True
    tac.mine[:] = mine
    tac.target[:] = False
    tac.target[:, 3:] = True
    tac.ranged_row[:] = True
    tac.rows[:] = 2
    tac.cols[:] = 2
    tac.tmask[:, :4] = True
    # Distinct per-row legality: row 2 allows enemy slot 3 (True), row 3 forbids it (False)
    ul = torch.zeros((B * G, N, N), dtype=torch.bool)
    ul[2, 0, 3] = True   # MUST be seen by row 2 (active row index 0)
    ul[3, 1, 3] = False  # MUST be seen by row 3 (active row index 1)
    ul[3, 0, 3] = False  # would falsely leak into row 2 if re-indexed by self.bi[idx]=[1,1]!
    sim = SimpleNamespace(done=torch.tensor([True, False]))
    tac.tick(raw, card[..., :69], now=0.0, sim=sim, unit_legal=ul)

    assert torch.equal(captured["row"], torch.tensor([2, 3]))
    # Verify exact row-level legality values for slot 3
    for ai, orig_r in enumerate((2, 3)):
        sl = captured["slot"][ai]
        my_s = int(captured["my"][ai, 0])
        k3 = int((sl == 3).nonzero(as_tuple=True)[0][0])
        assert bool(captured["ul"][ai, 0, k3]) == bool(ul[orig_r, my_s, 3])
    assert bool(captured["ul"][0, 0, int((captured["slot"][0] == 3).nonzero(as_tuple=True)[0][0])]) is True
    assert bool(captured["ul"][1, 0, int((captured["slot"][1] == 3).nonzero(as_tuple=True)[0][0])]) is False


def test_lower_tacticians_tick_skips_done_battles():
    B, N = 2, 6
    raw, card, _ = _make_raw_card(B, N, seed=99)
    mine = torch.zeros((B, N), dtype=torch.bool)
    mine[:, :3] = True
    tac = OL.Tacticians(B, N, G=1, device="cpu", net=None)
    tac.active[:] = True
    tac.mine[:] = mine
    tac.target[:] = ~mine
    tac.rows[:] = 2
    tac.cols[:] = 2
    tac.tmask[:, :4] = True
    sim = SimpleNamespace(done=torch.tensor([False, True]))
    tac.tick(raw, card[..., :69], now=0.0, sim=sim)
    assert int(tac.ticks) == 1
    assert bool(tac.fr_on[0].any())
    assert not bool(tac.fr_on[1].any())
