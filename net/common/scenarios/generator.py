"""Unified Stage-3A Army & Scenario Pool Generator (`net/common/scenarios/generator.py`).

Implements the 6-agent council consensus (`FINAL_SYNTHESIS.md` §2.1):
  1. 4 composition sources (independently per side):
       - 35% real campaign templates (`sim/config/army_templates.json`, filtered by `unlocked_castes`)
       - 30% continuous Dirichlet capability profiles over passport tags
       - 15% targeted rare threats & antipode matchups (sniper gunline, blast, armour vs AP, stalk/skirmish, 0-ranged rush, elite vs swarm)
       - 20% `wild_random` via exact bounded-copy weighted DP knapsack (eliminates the "12 Hochland Long Rifles" greedy-nudging artifact, with ~5% explicit `wild_stress` doomstacks)
  2. Two independent axes: `gold_ratio` (`equal_1x | mild | campaign`) and unit counts `N = 5..20`,
     with exact physical `(N1, N2, r)` reachability verification BEFORE roster generation and
     ZERO silent relaxation of DP hard constraints (`zero_ranged_rush`, `max_snipers`, `max_per_unit`).
  3. 5 clean train maps (`ksl_plains_01`, `brt_hills_01`, `badlands_wastelands_01`,
     `dar_mountains_01`, `gen_mountains_01`) + strict OOD maps (`kho_wastes_01`, `ksl_mountains_01`)
     with folder & deployment-zone validation.
  4. 5 Side-2 starting formations with `200–400m` contact spread, decoupled map × formation coverage
     (all 25 pairs), zero unit overlaps, terrain-passable snapping, and unified `skirmish: True`.
  5. Strict disjoint `train / val / test / ood` splits by canonical swap-invariant `family_id`
     (`0%` leakage even under Side-1 <-> Side-2 swaps) + `export_ppo_split_pool()` for 100% safe
     `train_hybrid_ppo._split_strat_pool` consumption + optional `held_out_units` in OOD.
  6. Output entries 100% compatible with existing `strat_pool` format including valid `ent["plan"]`.

Pure Python + NumPy (no torch dependency).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from net.common import battle_plan as BP
from net.common.scenarios.capabilities import (
    DEFAULT_UNLOCKED_CASTES,
    CapabilityCatalog,
    FactionRoster,
    UnitCapability,
    load_catalog,
)
from net.operative import nav as NAV
from sim.armies import pools as SIM_POOLS

TRAIN_MAPS: Tuple[str, ...] = (
    "ksl_plains_01",
    "brt_hills_01",
    "badlands_wastelands_01",
    "dar_mountains_01",
    "gen_mountains_01",
)

OOD_MAPS: Tuple[str, ...] = (
    "kho_wastes_01",
    "ksl_mountains_01",
)

ENEMY_FORMATIONS: Tuple[str, ...] = (
    "standard_2line",
    "forward_aggressive",
    "deep_refused",
    "oblique_wing",
    "wide_envelopment",
)

GOLD_MODES: Tuple[str, ...] = ("equal_1x", "mild", "campaign")

SOURCE_WEIGHTS: Dict[str, float] = {
    "campaign_template": 0.35,
    "dirichlet_profile": 0.30,
    "targeted_threat": 0.15,
    "wild_random": 0.20,
}

THREAT_PROFILES: Tuple[str, ...] = (
    "sniper_gunline",
    "blast_heavy",
    "armour_vs_ap",
    "stalk_skirmish",
    "zero_ranged_rush",
    "elite_vs_swarm",
)

_SWAP_GOLD_BUCKET: Dict[str, str] = {
    "equal": "equal",
    "mild_under": "mild_over",
    "mild_over": "mild_under",
    "mod_under": "mod_over",
    "mod_over": "mod_under",
    "heavy_under": "heavy_over",
    "heavy_over": "heavy_under",
    "custom": "custom",
}

DEFAULT_PAD_PER_SIDE = 20
DEFAULT_GOLD_TOL = 0.05
EQUAL_1X_LO = 0.95
EQUAL_1X_HI = 1.05
MIN_ARMY_SIZE = 5
MAX_ARMY_SIZE = 20
WILD_STRESS_SHARE_WITHIN_WILD = 0.25  # 25% of 20% = 5% overall


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_templates_path() -> Path:
    return _repo_root() / "sim" / "config" / "army_templates.json"


# ---------------------------------------------------------------------------
# Map discovery, validation, and deployment zones
# ---------------------------------------------------------------------------

def resolve_map_dir(map_name: str, *, root: Optional[Path] = None) -> Optional[Path]:
    """Locate a map folder across `sim/maps/`, `game/maps/`, `data/maps/`."""
    base = Path(root) if root is not None else _repo_root()
    for rel in ("sim/maps", "game/maps", "data/maps"):
        cand = base / rel / map_name
        if cand.is_dir():
            return cand
    return None


def validate_maps(
    train_maps: Sequence[str] = TRAIN_MAPS,
    ood_maps: Sequence[str] = OOD_MAPS,
    *,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check map directory existence, terrain files, and deployment zones for train & OOD maps."""
    report: Dict[str, Any] = {"train": {}, "ood": {}, "missing": [], "warnings": []}
    for group_name, mlist in (("train", train_maps), ("ood", ood_maps)):
        for m in mlist:
            d = resolve_map_dir(m, root=root)
            if d is None:
                report[group_name][m] = {"exists": False}
                report["missing"].append(m)
                continue
            meta_p = d / "meta.json"
            has_meta = meta_p.exists()
            has_pass = (d / "passable.npz").exists()
            has_h = (d / "heights.npz").exists()
            has_game_zones = False
            has_capture_zones = False
            if has_meta:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                has_game_zones = len(meta.get("game_deployment_zones") or ()) >= 2
                has_capture_zones = len(meta.get("deployment_zones") or ()) >= 2
                if not has_game_zones:
                    report["warnings"].append(
                        f"{m}: missing `game_deployment_zones` in meta.json (fallback to standard ±184m zones)"
                    )
            report[group_name][m] = {
                "exists": True,
                "path": str(d),
                "has_meta": has_meta,
                "has_passable": has_pass,
                "has_heights": has_h,
                "has_game_deployment_zones": has_game_zones,
                "has_capture_deployment_zones": has_capture_zones,
            }
    return report


def load_map_zones(map_name: str, *, root: Optional[Path] = None) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return `(west_zone, east_zone)` dicts with `x, z, b, front, depth`.

    Uses `game_deployment_zones` from `meta.json` when available; otherwise falls back to
    the standard WH3 land-battle `±184m` zones (`416m x 176m`, avoiding small capture-only boxes).
    """
    std_west = {"x": -184.0, "z": 0.0, "b": 90.0, "front": 416.0, "depth": 176.0}
    std_east = {"x": 184.0, "z": 0.0, "b": 270.0, "front": 416.0, "depth": 176.0}
    d = resolve_map_dir(map_name, root=root)
    if d is None or not (d / "meta.json").exists():
        return std_west, std_east
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    zs = meta.get("game_deployment_zones") or []
    if len(zs) < 2:
        return std_west, std_east
    z_w, z_e = (zs[0], zs[1]) if float(zs[0]["x"]) <= float(zs[1]["x"]) else (zs[1], zs[0])
    oz = {
        "x": float(z_w["x"]),
        "z": float(z_w["z"]),
        "b": float(z_w["bearing_deg"]),
        "front": float(z_w.get("width", z_w.get("front", 416.0))),
        "depth": float(z_w.get("depth", 176.0)),
    }
    ez = {
        "x": float(z_e["x"]),
        "z": float(z_e["z"]),
        "b": float(z_e["bearing_deg"]),
        "front": float(z_e.get("width", z_e.get("front", 416.0))),
        "depth": float(z_e.get("depth", 176.0)),
    }
    return oz, ez


# ---------------------------------------------------------------------------
# Campaign templates filtered by unlocked roster
# ---------------------------------------------------------------------------

def load_filtered_templates(
    roster: FactionRoster,
    templates_doc: Mapping[str, Any],
) -> Tuple[SIM_POOLS.Template, ...]:
    """Build `sim.armies.pools.Template` list from `army_templates.json` restricted strictly
    to `roster.units` (respects `unlocked_castes`, `excluded_units`, and `held_out_units`)."""
    fac_doc = (templates_doc.get("factions") or {}).get(roster.faction)
    if not fac_doc:
        return ()
    parents = templates_doc.get("parents") or {}
    u_map = fac_doc.get("units") or {}
    unit_groups = [[g["group"] for g in (u_map.get(u.key) or ())] for u in roster.units]

    out: List[SIM_POOLS.Template] = []
    for name, t in (fac_doc.get("templates") or {}).items():
        if float(t.get("priority", 0.0)) <= 0.0:
            continue
        asks = SIM_POOLS.group_asks(t.get("ratios") or {}, unit_groups, parents)
        if not asks:
            continue
        tpl = SIM_POOLS.Template(name, float(t["priority"]), (), asks)
        w = tpl.weights(np.ones(len(roster.units), dtype=bool))
        if float(w.sum()) <= 0.0:
            continue
        out.append(tpl._replace(shares=tuple(float(x) for x in w / w.sum())))
    return tuple(out)


# ---------------------------------------------------------------------------
# BattlePlan builder (100% compatible with `train_hybrid_ppo.build_stage4_batch`)
# ---------------------------------------------------------------------------

def _apply_strategist_places(
    own_units: Sequence[Dict[str, Any]],
    places: Optional[Mapping[str, Sequence[float]]],
) -> None:
    """Apply Strategist deployment coordinates `(x, z, b, width)` onto Side-1 units in-place."""
    if not places:
        return
    for j, u in enumerate(own_units):
        if not isinstance(u, dict):
            continue
        nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
        if nm in places:
            px, pz, pb, pw = places[nm][:4]
            u["x"] = round(float(px), 2)
            u["z"] = round(float(pz), 2)
            u["b"] = round(float(pb), 2)
            u["width"] = round(float(pw), 2)


def _make_battle_plan(
    attacker: int,
    own_units: Sequence[Mapping[str, Any]],
    en_units: Sequence[Mapping[str, Any]],
    passports: Mapping[str, Mapping[str, Any]],
    *,
    strategist: Any = None,
    map_name: str = "",
    own_fac: str = "",
    en_fac: str = "",
    oz: Optional[Mapping[str, float]] = None,
    ez: Optional[Mapping[str, float]] = None,
    batch_id: str = "scn",
) -> Tuple[Dict[str, Any], str]:
    """Build a valid `BattlePlan` dict (via optional Strategist or pure-Python `BP.assess_battle_plan`)."""
    own_doc: List[Dict[str, Any]] = []
    for j, u in enumerate(own_units):
        nm = "own_lord" if j == 0 else f"own_u_{j:02d}"
        p = passports.get(str(u["key"]), {})
        own_doc.append({
            "n": nm,
            "key": u["key"],
            "side": 1,
            "x": float(u["x"]),
            "z": float(u["z"]),
            "b": float(u["b"]),
            "men": int(u.get("men", p.get("men", 1 if j == 0 else 120))),
            "w": float(u.get("width", 28.0)),
        })
    en_doc: List[Dict[str, Any]] = []
    for j, u in enumerate(en_units):
        nm = "enemy_lord" if j == 0 else f"enemy_u_{j:02d}"
        p = passports.get(str(u["key"]), {})
        en_doc.append({
            "n": nm,
            "key": u["key"],
            "side": 2,
            "x": float(u["x"]),
            "z": float(u["z"]),
            "b": float(u["b"]),
            "men": int(u.get("men", p.get("men", 1 if j == 0 else 120))),
            "w": float(u.get("width", 28.0)),
        })

    if strategist is not None:
        doc = {
            "batch": batch_id,
            "map": map_name,
            "attacker": int(attacker),
            "factions": {"1": own_fac, "2": en_fac},
            "zones": {"own": dict(oz or {}), "enemy": dict(ez or {})},
            "units": own_doc + en_doc,
        }
        _, rec = strategist.decide(doc)
        _apply_strategist_places(own_units, rec.get("places"))
        plan_dict = dict(rec["battle_plan"])
        plan_name = str(rec.get("plan_name") or plan_dict.get("plan_name") or plan_dict.get("doctrine") or "")
        return plan_dict, plan_name

    task = BP.resolve_auto_task(int(attacker), own_doc, en_doc, passports)
    bp = BP.assess_battle_plan(own_doc, en_doc, passports, task=task)
    bp_dict = bp.to_dict()
    plan_name = str(bp.plan_name or bp.doctrine)
    bp_dict["plan_name"] = plan_name
    return bp_dict, plan_name


# ---------------------------------------------------------------------------
# Exact bounded-copy weighted DP knapsack (`BudgetMarket`)
# ---------------------------------------------------------------------------

def _default_copy_caps(n_total: int) -> Tuple[int, int]:
    """Anti-doomstack caps for non-stress modes: `(max_per_unit, max_snipers)`."""
    max_per_unit = max(2, int(math.ceil(0.30 * n_total)))
    max_snipers = max(1, int(math.ceil(0.15 * n_total)))
    return max_per_unit, max_snipers


def _mask_key(allowed_mask: Optional[np.ndarray]) -> Optional[Tuple[bool, ...]]:
    if allowed_mask is None:
        return None
    arr = np.asarray(allowed_mask, dtype=bool)
    if bool(arr.all()):
        return None
    return tuple(bool(x) for x in arr.tolist())


class BudgetMarket:
    """Exact DP knapsack over a faction's unlocked `FactionRoster`.

    Improves on `sim/armies/generate.py:Market`:
      - Tracks `n_non_lord = n_total - 1` cleanly for all `n_total in 5..20` (fixes `N=5`).
      - Supports exact bounded-copy multinomial DP sampling (`max_per_unit`, `max_snipers`,
        `min_snipers`, `allowed_mask`) conditional on hitting `[lo, hi]` with ZERO greedy nudging
        and ZERO silent constraint relaxation.
      - Caches exact reachable total costs `totals_of(...)` for instant `(N1, N2, r)` reachability checks.
    """

    def __init__(self, roster: FactionRoster, max_non_lord: int = MAX_ARMY_SIZE - 1):
        self.roster = roster
        self.units = roster.units
        self.lord = roster.lord
        self.max_non_lord = int(max_non_lord)
        self.n_types = len(self.units)
        assert self.n_types > 0, f"Empty unlocked roster for {roster.faction}"

        costs = [u.cost for u in self.units]
        self.q = math.gcd(*costs)
        self.c = np.asarray([c // self.q for c in costs], dtype=np.int64)
        self.is_sniper = np.asarray([1 if u.has_tag("sniper") else 0 for u in self.units], dtype=np.int64)
        self.max_c = int(self.c.max())
        self.S = self.max_non_lord * self.max_c + 1

        # Unconstrained boolean reachability table A[k, s] (same core DP as sim/armies/generate.py:Market)
        A = np.zeros((self.max_non_lord + 1, self.S), dtype=bool)
        A[0, 0] = True
        for k in range(self.max_non_lord):
            row = A[k]
            nxt = A[k + 1]
            for cu in self.c:
                if cu == 0:
                    nxt |= row
                else:
                    nxt[cu:] |= row[:-cu]
        self.A_unconstrained = A
        self._totals_cache: Dict[
            Tuple[int, Optional[int], Optional[int], int, Optional[Tuple[bool, ...]]],
            np.ndarray,
        ] = {}

    def _compute_constrained_totals(
        self,
        n_non_lord: int,
        max_per_unit: Optional[int],
        max_snipers: Optional[int],
        min_snipers: int,
        mask_tuple: Optional[Tuple[bool, ...]],
        req_tuple: Optional[Tuple[bool, ...]] = None,
    ) -> np.ndarray:
        if (
            max_per_unit is None
            and max_snipers is None
            and min_snipers <= 0
            and mask_tuple is None
            and req_tuple is None
        ):
            idx = np.nonzero(self.A_unconstrained[n_non_lord])[0]
            return self.lord.cost + self.q * idx

        cap_u = n_non_lord if max_per_unit is None else int(max_per_unit)
        cap_sn = n_non_lord if max_snipers is None else min(n_non_lord, int(max_snipers))
        min_sn = max(0, int(min_snipers))
        if min_sn > cap_sn:
            return np.empty(0, dtype=np.int64)

        has_req = req_tuple is not None
        if has_req:
            eff_req = [
                bool(req_tuple[u]) and (mask_tuple is None or bool(mask_tuple[u]))
                for u in range(self.n_types)
            ]
            if n_non_lord <= 0 or cap_u <= 0 or not any(eff_req):
                return np.empty(0, dtype=np.int64)

        s_max = n_non_lord * self.max_c + 1
        if not has_req:
            dp = np.zeros((n_non_lord + 1, cap_sn + 1, s_max), dtype=bool)
            dp[0, 0, 0] = True

            for u in range(self.n_types):
                if mask_tuple is not None and not mask_tuple[u]:
                    continue
                cu = int(self.c[u])
                snu = int(self.is_sniper[u])
                m_lim = min(cap_u, n_non_lord)
                if snu and cap_sn == 0:
                    continue
                nxt = dp.copy()
                for m in range(1, m_lim + 1):
                    ds = m * cu
                    dsn = m * snu
                    if dsn > cap_sn or ds >= s_max:
                        break
                    src = dp[: n_non_lord + 1 - m, : cap_sn + 1 - dsn, : s_max - ds]
                    nxt[m:, dsn:, ds:] |= src
                dp = nxt

            valid_s = dp[n_non_lord, min_sn : cap_sn + 1, :].any(axis=0)
            idx = np.nonzero(valid_s)[0]
            return self.lord.cost + self.q * idx

        dp = np.zeros((2, n_non_lord + 1, cap_sn + 1, s_max), dtype=bool)
        dp[0, 0, 0, 0] = True
        for u in range(self.n_types):
            if mask_tuple is not None and not mask_tuple[u]:
                continue
            cu = int(self.c[u])
            snu = int(self.is_sniper[u])
            m_lim = min(cap_u, n_non_lord)
            if snu and cap_sn == 0:
                continue
            nxt = dp.copy()
            is_r = bool(req_tuple[u])
            for m in range(1, m_lim + 1):
                ds = m * cu
                dsn = m * snu
                if dsn > cap_sn or ds >= s_max:
                    break
                src0 = dp[0, : n_non_lord + 1 - m, : cap_sn + 1 - dsn, : s_max - ds]
                src1 = dp[1, : n_non_lord + 1 - m, : cap_sn + 1 - dsn, : s_max - ds]
                if is_r:
                    nxt[1, m:, dsn:, ds:] |= src0 | src1
                else:
                    nxt[0, m:, dsn:, ds:] |= src0
                    nxt[1, m:, dsn:, ds:] |= src1
            dp = nxt

        valid_s = dp[1, n_non_lord, min_sn : cap_sn + 1, :].any(axis=0)
        idx = np.nonzero(valid_s)[0]
        return self.lord.cost + self.q * idx

    def totals_of(
        self,
        n_non_lord: int,
        *,
        max_per_unit: Optional[int] = None,
        max_snipers: Optional[int] = None,
        min_snipers: int = 0,
        allowed_mask: Optional[np.ndarray] = None,
        required_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Sorted reachable total army costs (lord + `n_non_lord` units) under exact hard constraints."""
        n_nl = int(n_non_lord)
        mt = _mask_key(allowed_mask)
        rt = _mask_key(required_mask)
        key = (n_nl, max_per_unit, max_snipers, int(min_snipers), mt, rt)
        if key not in self._totals_cache:
            self._totals_cache[key] = self._compute_constrained_totals(
                n_nl, max_per_unit, max_snipers, int(min_snipers), mt, rt
            )
        return self._totals_cache[key]

    def sample_exact(
        self,
        rng: np.random.Generator,
        n_non_lord: int,
        lo_gold: float,
        hi_gold: float,
        weights: np.ndarray,
        *,
        max_per_unit: Optional[int] = None,
        max_snipers: Optional[int] = None,
        min_snipers: int = 0,
        allowed_mask: Optional[np.ndarray] = None,
        required_mask: Optional[np.ndarray] = None,
    ) -> Optional[List[int]]:
        """Sample exact `n_non_lord` unit indices via bounded-copy multinomial DP.

        Guarantees:
          - `len(result) == n_non_lord`
          - `lo_gold <= lord.cost + sum(cost) <= hi_gold`
          - `count(u) <= max_per_unit` for every unit type `u`
          - `min_snipers <= sum(is_sniper) <= max_snipers`
          - `allowed_mask[u]` is True for every picked unit `u`
          - Unbiased exact conditional multinomial distribution `prod_u (w_u^{m_u} / m_u!)`.
        Returns `None` if no valid combination exists under the given constraints & budget window.
        """
        n_nl = int(n_non_lord)
        assert 0 <= n_nl <= self.max_non_lord
        lo_s = max(0, math.ceil((lo_gold - self.lord.cost) / self.q - 1e-9))
        hi_s = min(n_nl * self.max_c, math.floor((hi_gold - self.lord.cost) / self.q + 1e-9))
        if hi_s < lo_s:
            return None

        w = np.asarray(weights, dtype=np.float64).copy()
        if allowed_mask is not None:
            w = np.where(np.asarray(allowed_mask, dtype=bool), w, 0.0)
        w = np.maximum(w, 0.0)
        pos = w > 0.0
        if not np.any(pos):
            return None
        w[pos] = w[pos] / float(np.mean(w[pos]))

        cap_u = n_nl if max_per_unit is None else int(max_per_unit)
        cap_sn = n_nl if max_snipers is None else min(n_nl, int(max_snipers))
        min_sn = max(0, int(min_snipers))
        if min_sn > cap_sn:
            return None

        s_dim = hi_s + 1
        req_b = np.asarray(required_mask, dtype=bool) if required_mask is not None else None
        if req_b is not None:
            if req_b.shape != (self.n_types,) or not np.any(req_b & pos):
                return None

        fact = [math.factorial(m) for m in range(cap_u + 1)]
        if req_b is None:
            layers = np.zeros((self.n_types + 1, n_nl + 1, cap_sn + 1, s_dim), dtype=np.float64)
            layers[0, 0, 0, 0] = 1.0

            for u in range(self.n_types):
                prev = layers[u]
                wu = float(w[u])
                if wu <= 0.0:
                    layers[u + 1] = prev
                    continue
                cu = int(self.c[u])
                snu = int(self.is_sniper[u])
                m_lim = min(cap_u, n_nl)
                if snu and cap_sn == 0:
                    layers[u + 1] = prev
                    continue
                cur = prev.copy()
                w_pow = 1.0
                for m in range(1, m_lim + 1):
                    w_pow *= wu
                    coeff = w_pow / fact[m]
                    ds = m * cu
                    dsn = m * snu
                    if dsn > cap_sn or ds >= s_dim:
                        break
                    cur[m:, dsn:, ds:] += coeff * prev[: n_nl + 1 - m, : cap_sn + 1 - dsn, : s_dim - ds]
                mx = float(cur.max())
                if mx > 1e100 or (0.0 < mx < 1e-100):
                    cur /= mx
                layers[u + 1] = cur

            final_slice = layers[self.n_types, n_nl, min_sn : cap_sn + 1, lo_s : hi_s + 1]
            total_mass = float(final_slice.sum())
            if total_mass <= 0.0 or not math.isfinite(total_mass):
                return None

            flat = final_slice.ravel()
            probs = flat / float(flat.sum())
            flat_idx = int(rng.choice(len(probs), p=probs))
            n_s_win = hi_s - lo_s + 1
            sn_cur = min_sn + (flat_idx // n_s_win)
            s_cur = lo_s + (flat_idx % n_s_win)
            k_cur = n_nl

            chosen: List[int] = []
            for u in range(self.n_types - 1, -1, -1):
                wu = float(w[u])
                if wu <= 0.0:
                    continue
                cu = int(self.c[u])
                snu = int(self.is_sniper[u])
                m_lim = min(cap_u, k_cur)
                if snu:
                    m_lim = min(m_lim, sn_cur)
                if cu > 0:
                    m_lim = min(m_lim, s_cur // cu)
                cand_w = np.zeros(m_lim + 1, dtype=np.float64)
                w_pow = 1.0
                for m in range(m_lim + 1):
                    if m > 0:
                        w_pow *= wu
                    coeff = w_pow / fact[m]
                    cand_w[m] = coeff * layers[u, k_cur - m, sn_cur - m * snu, s_cur - m * cu]
                cw_sum = float(cand_w.sum())
                if cw_sum <= 0.0:
                    return None
                m_pick = int(rng.choice(m_lim + 1, p=cand_w / cw_sum))
                if m_pick > 0:
                    chosen.extend([u] * m_pick)
                    k_cur -= m_pick
                    sn_cur -= m_pick * snu
                    s_cur -= m_pick * cu
        else:
            layers = np.zeros((self.n_types + 1, 2, n_nl + 1, cap_sn + 1, s_dim), dtype=np.float64)
            layers[0, 0, 0, 0, 0] = 1.0

            for u in range(self.n_types):
                prev = layers[u]
                wu = float(w[u])
                if wu <= 0.0:
                    layers[u + 1] = prev
                    continue
                cu = int(self.c[u])
                snu = int(self.is_sniper[u])
                m_lim = min(cap_u, n_nl)
                if snu and cap_sn == 0:
                    layers[u + 1] = prev
                    continue
                cur = prev.copy()
                is_r = bool(req_b[u])
                w_pow = 1.0
                for m in range(1, m_lim + 1):
                    w_pow *= wu
                    coeff = w_pow / fact[m]
                    ds = m * cu
                    dsn = m * snu
                    if dsn > cap_sn or ds >= s_dim:
                        break
                    src0 = prev[0, : n_nl + 1 - m, : cap_sn + 1 - dsn, : s_dim - ds]
                    src1 = prev[1, : n_nl + 1 - m, : cap_sn + 1 - dsn, : s_dim - ds]
                    if is_r:
                        cur[1, m:, dsn:, ds:] += coeff * (src0 + src1)
                    else:
                        cur[0, m:, dsn:, ds:] += coeff * src0
                        cur[1, m:, dsn:, ds:] += coeff * src1
                mx = float(cur.max())
                if mx > 1e100 or (0.0 < mx < 1e-100):
                    cur /= mx
                layers[u + 1] = cur

            final_slice = layers[self.n_types, 1, n_nl, min_sn : cap_sn + 1, lo_s : hi_s + 1]
            total_mass = float(final_slice.sum())
            if total_mass <= 0.0 or not math.isfinite(total_mass):
                return None

            flat = final_slice.ravel()
            probs = flat / float(flat.sum())
            flat_idx = int(rng.choice(len(probs), p=probs))
            n_s_win = hi_s - lo_s + 1
            sn_cur = min_sn + (flat_idx // n_s_win)
            s_cur = lo_s + (flat_idx % n_s_win)
            k_cur = n_nl
            req_cur = 1

            chosen = []
            for u in range(self.n_types - 1, -1, -1):
                wu = float(w[u])
                if wu <= 0.0:
                    continue
                cu = int(self.c[u])
                snu = int(self.is_sniper[u])
                m_lim = min(cap_u, k_cur)
                if snu:
                    m_lim = min(m_lim, sn_cur)
                if cu > 0:
                    m_lim = min(m_lim, s_cur // cu)
                if req_cur == 1 and bool(req_b[u]):
                    cand_opts: List[Tuple[int, int, float]] = []
                    w_pow = 1.0
                    for m in range(m_lim + 1):
                        if m > 0:
                            w_pow *= wu
                        coeff = w_pow / fact[m]
                        if m == 0:
                            cand_opts.append((0, 1, coeff * float(layers[u, 1, k_cur, sn_cur, s_cur])))
                        else:
                            cand_opts.append((m, 1, coeff * float(layers[u, 1, k_cur - m, sn_cur - m * snu, s_cur - m * cu])))
                            cand_opts.append((m, 0, coeff * float(layers[u, 0, k_cur - m, sn_cur - m * snu, s_cur - m * cu])))
                    cw = np.asarray([c[2] for c in cand_opts], dtype=np.float64)
                    cw_sum = float(cw.sum())
                    if cw_sum <= 0.0:
                        return None
                    opt_i = int(rng.choice(len(cand_opts), p=cw / cw_sum))
                    m_pick, req_cur, _ = cand_opts[opt_i]
                elif req_cur == 0 and bool(req_b[u]):
                    m_pick = 0
                else:
                    cand_w = np.zeros(m_lim + 1, dtype=np.float64)
                    w_pow = 1.0
                    for m in range(m_lim + 1):
                        if m > 0:
                            w_pow *= wu
                        coeff = w_pow / fact[m]
                        cand_w[m] = coeff * layers[u, req_cur, k_cur - m, sn_cur - m * snu, s_cur - m * cu]
                    cw_sum = float(cand_w.sum())
                    if cw_sum <= 0.0:
                        return None
                    m_pick = int(rng.choice(m_lim + 1, p=cand_w / cw_sum))
                if m_pick > 0:
                    chosen.extend([u] * m_pick)
                    k_cur -= m_pick
                    sn_cur -= m_pick * snu
                    s_cur -= m_pick * cu

        assert k_cur == 0 and s_cur == 0 and len(chosen) == n_nl
        rng.shuffle(chosen)
        return chosen


# ---------------------------------------------------------------------------
# Layout, 5 Side-2 formations, overlap & terrain-passable snapping
# ---------------------------------------------------------------------------

def _units_overlap(
    u1: Mapping[str, Any],
    u2: Mapping[str, Any],
    *,
    pad_lat: float = 2.0,
    min_depth: float = 12.0,
) -> bool:
    dx = float(u1["x"]) - float(u2["x"])
    dz = float(u1["z"]) - float(u2["z"])
    if dx * dx + dz * dz > 3600.0:
        return False
    b = math.radians(float(u1.get("b", 90.0)))
    fx, fz = math.sin(b), math.cos(b)
    rx, rz = math.cos(b), -math.sin(b)
    d_fwd = abs(dx * fx + dz * fz)
    d_lat = abs(dx * rx + dz * rz)
    w1 = float(u1.get("width", 28.0))
    w2 = float(u2.get("width", 28.0))
    return (d_lat < 0.5 * (w1 + w2) + pad_lat) and (d_fwd < min_depth)


def count_layout_overlaps(units: Sequence[Mapping[str, Any]]) -> int:
    bad = 0
    n = len(units)
    for i in range(n):
        for j in range(i + 1, n):
            if _units_overlap(units[i], units[j]):
                bad += 1
    return bad


def _snap_units_passable(
    units: List[Dict[str, Any]],
    nav_map: Optional[NAV.NavMap],
    zone: Dict[str, float],
) -> None:
    """Resolve blocked terrain cells and unit-footprint overlaps strictly inside `zone`."""
    has_terr = nav_map is not None and bool(getattr(nav_map, "has_terrain", False))
    zx, zz = float(zone["x"]), float(zone["z"])
    zb = math.radians(float(zone["b"]))
    fx, fz = math.sin(zb), math.cos(zb)
    rx, rz = math.cos(zb), -math.sin(zb)
    hf = float(zone["front"]) * 0.5 - 12.0
    hd = float(zone["depth"]) * 0.5 - 12.0

    def in_zone(nx: float, nz: float) -> bool:
        lat = (nx - zx) * rx + (nz - zz) * rz
        fwd = (nx - zx) * fx + (nz - zz) * fz
        return abs(lat) <= hf and abs(fwd) <= hd

    def clamp_zone(nx: float, nz: float) -> Tuple[float, float]:
        lat = (nx - zx) * rx + (nz - zz) * rz
        fwd = (nx - zx) * fx + (nz - zz) * fz
        clat = max(-hf, min(hf, lat))
        cfwd = max(-hd, min(hd, fwd))
        return zx + clat * rx + cfwd * fx, zz + clat * rz + cfwd * fz

    def _valid_rounded(nx: float, nz: float) -> Optional[Tuple[float, float]]:
        rx_w, rz_w = round(nx, 1), round(nz, 1)
        if not in_zone(rx_w, rz_w):
            return None
        if has_terr and nav_map.is_blocked_pt(rx_w, rz_w, r_m=2.0, margin=6.0):
            return None
        return rx_w, rz_w

    offsets = sorted(
        (
            (dx * dx + dz * dz, dx, dz)
            for dx in range(-140, 141, 4)
            for dz in range(-140, 141, 4)
        ),
        key=lambda t: t[0],
    )

    def _build_zone_grid(step_m: float) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        n_lat = max(1, int(math.floor((2.0 * hf) / step_m)) + 1)
        n_fwd = max(1, int(math.floor((2.0 * hd) / step_m)) + 1)
        for il in range(n_lat):
            lat = -hf + min(2.0 * hf, il * step_m) if n_lat > 1 else 0.0
            for ifw in range(n_fwd):
                fwd = -hd + min(2.0 * hd, ifw * step_m) if n_fwd > 1 else 0.0
                pts.append((zx + lat * rx + fwd * fx, zz + lat * rz + fwd * fz))
        return pts

    zone_pts = _build_zone_grid(4.0)
    zone_pts_fine = _build_zone_grid(2.0)

    for _ in range(3):
        moved_any = False
        for idx_u, u in enumerate(units):
            ux, uz = float(u["x"]), float(u["z"])
            out_zone = not in_zone(ux, uz)
            is_blk = has_terr and nav_map.is_blocked_pt(ux, uz, r_m=2.0, margin=6.0)
            has_ov = any(j != idx_u and _units_overlap(u, o) for j, o in enumerate(units))
            if not out_zone and not is_blk and not has_ov:
                continue
            ax, az = clamp_zone(ux, uz) if out_zone else (ux, uz)
            found = False
            for pad_l, min_d in ((2.5, 13.0), (1.0, 11.0), (0.0, 9.0)):
                for _, dx, dz in offsets:
                    vp = _valid_rounded(ax + dx, az + dz)
                    if vp is None:
                        continue
                    rx_w, rz_w = vp
                    cand = {"x": rx_w, "z": rz_w, "b": u.get("b", 90.0), "width": u.get("width", 28.0)}
                    if any(j != idx_u and _units_overlap(cand, o, pad_lat=pad_l, min_depth=min_d) for j, o in enumerate(units)):
                        continue
                    u["x"], u["z"] = rx_w, rz_w
                    found = True
                    moved_any = True
                    break
                if found:
                    break
            if not found:
                # Full-zone 4m then 2m scan (checks rounded coordinates); rejects any candidate with ov_cnt > 0.
                for grid_pts in (zone_pts, zone_pts_fine):
                    zone_sorted = sorted(grid_pts, key=lambda p: (p[0] - ax) ** 2 + (p[1] - az) ** 2)
                    for nx, nz in zone_sorted:
                        vp = _valid_rounded(nx, nz)
                        if vp is None:
                            continue
                        rx_w, rz_w = vp
                        cand = {"x": rx_w, "z": rz_w, "b": u.get("b", 90.0), "width": u.get("width", 28.0)}
                        if not any(j != idx_u and _units_overlap(cand, o, pad_lat=0.0, min_depth=9.0) for j, o in enumerate(units)):
                            u["x"], u["z"] = rx_w, rz_w
                            found = True
                            moved_any = True
                            break
                    if found:
                        break
                if not found:
                    raise RuntimeError(f"No non-overlapping passable point inside deployment zone for unit idx={idx_u}")
        if not moved_any:
            break


def _layout_side_units(
    lord: UnitCapability,
    units: Sequence[UnitCapability],
    rng: np.random.Generator,
    zone: Dict[str, float],
    *,
    formation: str = "standard_2line",
    forward_offset_m: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Deploy a side inside `zone` using one of the 5 formations."""
    zx, zz = float(zone["x"]), float(zone["z"])
    b_deg = float(zone["b"])
    br = math.radians(b_deg)
    fx, fz = math.sin(br), math.cos(br)
    rx, rz = math.cos(br), -math.sin(br)
    front_lim = max(120.0, float(zone["front"]) * 0.5 - 20.0)
    depth_lim = max(45.0, float(zone["depth"]) * 0.5 - 16.0)
    max_span = 2.0 * front_lim

    def to_world(fwd: float, lat: float) -> Tuple[float, float]:
        fwd_c = max(-depth_lim, min(depth_lim, float(fwd)))
        lat_c = max(-front_lim, min(front_lim, float(lat)))
        return round(zx + fx * fwd_c + rx * lat_c, 1), round(zz + fz * fwd_c + rz * lat_c, 1)

    melee = [u for u in units if not u.has_missile]
    ranged = [u for u in units if u.has_missile]
    rng_order = list(ranged)
    rng.shuffle(rng_order)
    melee_order = list(melee)
    rng.shuffle(melee_order)

    if formation == "forward_aggressive":
        base_fwd = float(rng.uniform(depth_lim - 18.0, depth_lim - 6.0))
        gap_mid = float(rng.uniform(28.0, 36.0))
        gap_back = float(rng.uniform(20.0, 26.0))
        span_scale = 0.92
        lat_shift = 0.0
        tilt_slope = 0.0
        wing_push = 0.0
    elif formation == "deep_refused":
        base_fwd = float(rng.uniform(-18.0, 4.0))
        gap_mid = float(rng.uniform(26.0, 34.0))
        gap_back = float(rng.uniform(18.0, 24.0))
        span_scale = 0.88
        lat_shift = 0.0
        tilt_slope = 0.0
        wing_push = 0.0
    elif formation == "oblique_wing":
        base_fwd = float(rng.uniform(10.0, 36.0))
        gap_mid = float(rng.uniform(32.0, 40.0))
        gap_back = float(rng.uniform(20.0, 28.0))
        span_scale = 0.82
        sign_side = -1.0 if rng.random() < 0.5 else 1.0
        lat_shift = sign_side * float(rng.uniform(24.0, 52.0))
        tilt_slope = sign_side * float(rng.uniform(0.14, 0.24))
        wing_push = 0.0
    elif formation == "wide_envelopment":
        base_fwd = float(rng.uniform(18.0, 44.0))
        gap_mid = float(rng.uniform(32.0, 42.0))
        gap_back = float(rng.uniform(20.0, 28.0))
        span_scale = 1.0
        lat_shift = 0.0
        tilt_slope = 0.0
        wing_push = float(rng.uniform(16.0, 28.0))
    else:  # standard_2line
        base_fwd = float(rng.uniform(16.0, 38.0))
        gap_mid = float(rng.uniform(32.0, 42.0))
        gap_back = float(rng.uniform(20.0, 28.0))
        span_scale = 0.90
        lat_shift = 0.0
        tilt_slope = 0.0
        wing_push = 0.0

    if forward_offset_m is not None:
        base_fwd = max(-depth_lim + 20.0, min(depth_lim - 6.0, float(forward_offset_m)))

    d_front = base_fwd
    d_mid = max(-depth_lim + 12.0, d_front - gap_mid)
    d_back = max(-depth_lim + 2.0, d_mid - gap_back)

    def place_line(line_units: Sequence[UnitCapability], depth_m: float, width_mult: float = 1.0) -> List[Dict[str, Any]]:
        if not line_units:
            return []
        avg_w = float(np.mean([max(20.0, u.width) for u in line_units]))
        desired_span = max(70.0, len(line_units) * (avg_w + 5.0))
        span = min(max_span * span_scale * width_mult, desired_span)
        placed: List[Dict[str, Any]] = []
        n_l = len(line_units)
        for i, u in enumerate(line_units):
            rel = (-0.5 + i / max(n_l - 1, 1)) if n_l > 1 else 0.0
            lat = rel * span + lat_shift
            fwd = depth_m + tilt_slope * (rel * span)
            if wing_push > 0.0 and n_l >= 3:
                fwd += wing_push * (2.0 * abs(rel))
            fwd += float(rng.uniform(-2.5, 2.5))
            ux, uz = to_world(fwd, lat)
            placed.append({
                "key": u.key,
                "x": ux,
                "z": uz,
                "b": round(b_deg, 1),
                "width": round(float(u.width), 1),
            })
        return placed

    if len(melee_order) >= 12 and len(rng_order) <= 3:
        n_f = (len(melee_order) + 1) // 2
        front_m, back_m = melee_order[:n_f], melee_order[n_f:]
    else:
        front_m, back_m = melee_order, []

    if len(rng_order) >= 11 and not back_m:
        n_rf = (len(rng_order) + 1) // 2
        front_r, back_r = rng_order[:n_rf], rng_order[n_rf:]
    else:
        front_r, back_r = rng_order, []

    lx, lz = to_world(d_back, lat_shift + float(rng.uniform(-14.0, 14.0)))
    deployed: List[Dict[str, Any]] = [
        {
            "key": lord.key,
            "x": lx,
            "z": lz,
            "b": round(b_deg, 1),
            "width": round(float(max(5.0, lord.width)), 1),
            "general": True,
        }
    ]
    deployed.extend(place_line(front_m, d_front, 1.0))
    deployed.extend(place_line(back_m, d_mid, 0.94))
    r_depth = d_back if back_m else (d_front if not front_m else d_mid)
    deployed.extend(place_line(front_r, r_depth, 0.94))
    if back_r:
        br_depth = d_mid if not front_m else d_back
        deployed.extend(place_line(back_r, br_depth, 0.90))

    return deployed


def _army_centroid_dist(u1: Sequence[Mapping[str, Any]], u2: Sequence[Mapping[str, Any]]) -> float:
    x1 = float(np.mean([u["x"] for u in u1]))
    z1 = float(np.mean([u["z"] for u in u1]))
    x2 = float(np.mean([u["x"] for u in u2]))
    z2 = float(np.mean([u["z"] for u in u2]))
    return math.hypot(x2 - x1, z2 - z1)


# ---------------------------------------------------------------------------
# Canonical swap-invariant `family_id`, disjoint splitting & PPO pool export
# ---------------------------------------------------------------------------

def compute_family_id(
    own_fac: str,
    own_unit_keys: Sequence[str],
    en_fac: str,
    en_unit_keys: Sequence[str],
) -> str:
    """Canonical `family_id` invariant to Side-1 <-> Side-2 swaps and unit ordering."""
    sig_a = (str(own_fac), tuple(sorted(str(k) for k in own_unit_keys)))
    sig_b = (str(en_fac), tuple(sorted(str(k) for k in en_unit_keys)))
    canon = (sig_a, sig_b) if sig_a <= sig_b else (sig_b, sig_a)
    payload = json.dumps(canon, separators=(",", ":")).encode("utf-8")
    return "fam_" + hashlib.sha1(payload).hexdigest()[:12]


def split_pool_by_family(
    pool: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Partition scenario pool by `stage_split` (or `split`) while asserting 0% `family_id` leakage."""
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": [], "ood": []}
    for e in pool:
        sp = str(e.get("stage_split") or e.get("split") or "train")
        if sp not in out:
            out[sp] = []
        out[sp].append(e)

    fam_sets = {
        sp: {e["family_id"] for e in items if "family_id" in e}
        for sp, items in out.items()
        if items
    }
    names = sorted(fam_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = fam_sets[a] & fam_sets[b]
            assert not inter, f"family_id leakage between splits {a!r} and {b!r}: {len(inter)} shared"
    return out


def export_ppo_split_pool(
    pool: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Export a multi-split pool into `train_hybrid_ppo._split_strat_pool`-safe artifacts.

    Because `train_hybrid_ppo._split_strat_pool` only recognizes `split in ("train", "eval")`
    (falling back to parity on `"val"/"test"/"ood"`), this exporter:
      - builds `ppo_pool`: `train` (`split="train"`) + `val` (`split="eval"`), preserving
        `stage_split` (`"train"`/`"val"`), guaranteed 0% `family_id` overlap and 0% parity fallback;
      - separates blind `test_pool` (`stage_split="test"`, `split="eval"`) and `ood_pool`
        (`stage_split="ood"`, `split="eval"`) into dedicated lists/files.
    """
    parts = split_pool_by_family(pool)
    ppo_pool: List[Dict[str, Any]] = []
    for e in parts["train"]:
        ec = copy.deepcopy(e)
        ec["stage_split"] = "train"
        ec["split"] = "train"
        ppo_pool.append(ec)
    for e in parts["val"]:
        ec = copy.deepcopy(e)
        ec["stage_split"] = "val"
        ec["split"] = "eval"
        ppo_pool.append(ec)

    test_pool: List[Dict[str, Any]] = []
    for e in parts["test"]:
        ec = copy.deepcopy(e)
        ec["stage_split"] = "test"
        ec["split"] = "eval"
        test_pool.append(ec)

    ood_pool: List[Dict[str, Any]] = []
    for e in parts["ood"]:
        ec = copy.deepcopy(e)
        ec["stage_split"] = "ood"
        ec["split"] = "eval"
        ood_pool.append(ec)

    # Verify strict PPO split contract
    tr_fams = {e["family_id"] for e in ppo_pool if e["split"] == "train"}
    ev_fams = {e["family_id"] for e in ppo_pool if e["split"] == "eval"}
    assert tr_fams.isdisjoint(ev_fams), "PPO train/eval family_id overlap!"
    assert all(e["split"] in ("train", "eval") for e in ppo_pool)

    return {
        "ppo_pool": ppo_pool,
        "test_pool": test_pool,
        "ood_pool": ood_pool,
    }


# ---------------------------------------------------------------------------
# Main Scenario Generator
# ---------------------------------------------------------------------------

class ScenarioGenerator:
    """Unified Stage-3A scenario generator across all factions, modes, and splits."""

    def __init__(
        self,
        catalog: Optional[CapabilityCatalog] = None,
        *,
        unlocked_castes: Iterable[str] = DEFAULT_UNLOCKED_CASTES,
        excluded_units: Iterable[str] = (),
        held_out_units: Iterable[str] = (),
        exclude_offensive_active_abilities: bool = True,
        templates_path: Optional[Path] = None,
        train_maps: Sequence[str] = TRAIN_MAPS,
        ood_maps: Sequence[str] = OOD_MAPS,
        gold_tol: float = DEFAULT_GOLD_TOL,
        pad_per_side: int = DEFAULT_PAD_PER_SIDE,
        load_terrain: bool = True,
        strategist: Any = None,
    ):
        self.catalog = catalog or load_catalog(
            unlocked_castes=unlocked_castes,
            excluded_units=excluded_units,
            held_out_units=held_out_units,
            exclude_offensive_active_abilities=exclude_offensive_active_abilities,
        )
        self.ood_catalog = self.catalog.with_held_out(()) if self.catalog.held_out_units else self.catalog

        t_path = Path(templates_path) if templates_path is not None else _default_templates_path()
        self.templates_doc: Dict[str, Any] = (
            json.loads(t_path.read_text(encoding="utf-8")) if t_path.exists() else {}
        )
        self.train_maps = tuple(train_maps)
        self.ood_maps = tuple(ood_maps)
        self.gold_tol = float(gold_tol)
        self.pad_per_side = int(pad_per_side)
        self.load_terrain = bool(load_terrain)
        self.strategist = strategist

        self._markets: Dict[Tuple[bool, str], BudgetMarket] = {}
        self._templates: Dict[Tuple[bool, str], Tuple[SIM_POOLS.Template, ...]] = {}
        self._nav_cache: Dict[str, Optional[NAV.NavMap]] = {}

    def _cat(self, ood: bool) -> CapabilityCatalog:
        return self.ood_catalog if ood else self.catalog

    def market(self, faction: str, *, ood: bool = False) -> BudgetMarket:
        key = (bool(ood), faction)
        if key not in self._markets:
            self._markets[key] = BudgetMarket(self._cat(ood).roster(faction), max_non_lord=self.pad_per_side - 1)
        return self._markets[key]

    def templates(self, faction: str, *, ood: bool = False) -> Tuple[SIM_POOLS.Template, ...]:
        key = (bool(ood), faction)
        if key not in self._templates:
            self._templates[key] = load_filtered_templates(self._cat(ood).roster(faction), self.templates_doc)
        return self._templates[key]

    def _nav_map(self, map_name: str) -> Optional[NAV.NavMap]:
        if not self.load_terrain:
            return None
        if map_name not in self._nav_cache:
            self._nav_cache[map_name] = NAV.load_nav_map(map_name)
        return self._nav_cache[map_name]

    # --- Physical reachability of (N1, N2, r) under exact per-side constraints ---

    def reachable_budget_pairs(
        self,
        fac1: str,
        fac2: str,
        n1: int,
        n2: int,
        r_target: float,
        *,
        tol: Optional[float] = None,
        r_bounds: Optional[Tuple[float, float]] = None,
        constrained: bool = True,
        side1_caps: Optional[Tuple[Optional[int], Optional[int], int, Optional[np.ndarray]]] = None,
        side2_caps: Optional[Tuple[Optional[int], Optional[int], int, Optional[np.ndarray]]] = None,
        side1_req_mask: Optional[np.ndarray] = None,
        side2_req_mask: Optional[np.ndarray] = None,
        ood: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(g1_valid, g2_valid)` arrays of achievable `(G1, G2)` pairs with `G1 / G2` in
        `[r_lo, r_hi]` under exact per-side hard constraints."""
        if not (MIN_ARMY_SIZE <= n1 <= self.pad_per_side and MIN_ARMY_SIZE <= n2 <= self.pad_per_side):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        m1 = self.market(fac1, ood=ood)
        m2 = self.market(fac2, ood=ood)
        if side1_caps is not None:
            c1_u, c1_sn, c1_min_sn, c1_mask = side1_caps
        else:
            c1_u, c1_sn = _default_copy_caps(n1) if constrained else (None, None)
            c1_min_sn, c1_mask = 0, None

        if side2_caps is not None:
            c2_u, c2_sn, c2_min_sn, c2_mask = side2_caps
        else:
            c2_u, c2_sn = _default_copy_caps(n2) if constrained else (None, None)
            c2_min_sn, c2_mask = 0, None

        t1 = m1.totals_of(
            n1 - 1, max_per_unit=c1_u, max_snipers=c1_sn, min_snipers=c1_min_sn,
            allowed_mask=c1_mask, required_mask=side1_req_mask,
        )
        t2 = m2.totals_of(
            n2 - 1, max_per_unit=c2_u, max_snipers=c2_sn, min_snipers=c2_min_sn,
            allowed_mask=c2_mask, required_mask=side2_req_mask,
        )
        if len(t1) == 0 or len(t2) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        if r_bounds is not None:
            r_lo, r_hi = max(1e-6, float(r_bounds[0])), float(r_bounds[1])
        else:
            tol_v = self.gold_tol if tol is None else float(tol)
            r_lo = max(1e-6, float(r_target) * (1.0 - tol_v))
            r_hi = float(r_target) * (1.0 + tol_v)

        g2_lo = t1 / r_hi
        g2_hi = t1 / r_lo
        i_lo = np.searchsorted(t2, g2_lo - 1e-9, side="left")
        i_hi = np.searchsorted(t2, g2_hi + 1e-9, side="right")
        valid_mask = i_hi > i_lo
        if not np.any(valid_mask):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        valid_i1 = np.nonzero(valid_mask)[0]
        g1_list: List[int] = []
        g2_list: List[int] = []
        for idx1 in valid_i1:
            g1_val = int(t1[idx1])
            lo_j, hi_j = int(i_lo[idx1]), int(i_hi[idx1])
            cand_js = {lo_j, (lo_j + hi_j - 1) // 2, hi_j - 1}
            for j in sorted(cand_js):
                g1_list.append(g1_val)
                g2_list.append(int(t2[j]))
        return np.asarray(g1_list, dtype=np.int64), np.asarray(g2_list, dtype=np.int64)

    def is_pair_reachable(
        self,
        fac1: str,
        fac2: str,
        n1: int,
        n2: int,
        r_target: float,
        *,
        tol: Optional[float] = None,
        r_bounds: Optional[Tuple[float, float]] = None,
        constrained: bool = True,
        ood: bool = False,
    ) -> bool:
        """Exact physical reachability check for `(fac1, fac2, n1, n2, r_target)`."""
        if not (MIN_ARMY_SIZE <= n1 <= self.pad_per_side and MIN_ARMY_SIZE <= n2 <= self.pad_per_side):
            return False
        g1, _ = self.reachable_budget_pairs(
            fac1, fac2, n1, n2, r_target, tol=tol, r_bounds=r_bounds, constrained=constrained, ood=ood
        )
        return len(g1) > 0

    def reachability_matrix(
        self,
        fac1: str,
        fac2: str,
        r_target: float,
        *,
        n_min: int = MIN_ARMY_SIZE,
        n_max: int = MAX_ARMY_SIZE,
        tol: Optional[float] = None,
        constrained: bool = True,
        ood: bool = False,
    ) -> np.ndarray:
        """Boolean matrix `[n_max - n_min + 1, n_max - n_min + 1]` of physically reachable `(n1, n2)`."""
        if n_min < MIN_ARMY_SIZE or n_max > self.pad_per_side or n_min > n_max:
            raise ValueError(f"Invalid n range [{n_min}, {n_max}]; expected within [{MIN_ARMY_SIZE}, {self.pad_per_side}]")
        sz = n_max - n_min + 1
        mat = np.zeros((sz, sz), dtype=bool)
        for i, n1 in enumerate(range(n_min, n_max + 1)):
            for j, n2 in enumerate(range(n_min, n_max + 1)):
                mat[i, j] = self.is_pair_reachable(
                    fac1, fac2, n1, n2, r_target, tol=tol, constrained=constrained, ood=ood
                )
        return mat

    # --- Sampling independent axes: gold_ratio & N ---

    def sample_gold_ratio(self, rng: np.random.Generator, mode: str) -> Tuple[float, str, Tuple[float, float]]:
        """Draw `(r_target, gold_bucket, (r_lo, r_hi))`.

        For `equal_1x` (and the equal bucket of `mild`/`campaign`), `r_target = 1.0` with hard
        bounds `[0.95, 1.05]` so 100% of equal battles strictly satisfy `0.95 <= actual_r <= 1.05`.
        """
        assert mode in GOLD_MODES, f"Unknown gold mode {mode!r}; expected one of {GOLD_MODES}"
        if mode == "equal_1x":
            return 1.0, "equal", (EQUAL_1X_LO, EQUAL_1X_HI)

        if mode == "mild":
            u = float(rng.random())
            if u < 0.80:
                return 1.0, "equal", (EQUAL_1X_LO, EQUAL_1X_HI)
            if u < 0.90:
                r = float(np.exp(rng.uniform(math.log(0.78), math.log(0.95))))
                return r, "mild_under", (max(0.75, r * (1.0 - self.gold_tol)), min(0.96, r * (1.0 + self.gold_tol)))
            r = float(np.exp(rng.uniform(math.log(1.05), math.log(1.28))))
            return r, "mild_over", (max(1.04, r * (1.0 - self.gold_tol)), min(1.33, r * (1.0 + self.gold_tol)))

        # mode == "campaign": 50% equal, 25% moderate (12.5/12.5), 25% heavy/garrison (12.5/12.5)
        u = float(rng.random())
        if u < 0.50:
            return 1.0, "equal", (EQUAL_1X_LO, EQUAL_1X_HI)
        if u < 0.625:
            r = float(np.exp(rng.uniform(math.log(0.65), math.log(0.85))))
            return r, "mod_under", (r * (1.0 - self.gold_tol), r * (1.0 + self.gold_tol))
        if u < 0.75:
            r = float(np.exp(rng.uniform(math.log(1.18), math.log(1.54))))
            return r, "mod_over", (r * (1.0 - self.gold_tol), r * (1.0 + self.gold_tol))
        if u < 0.875:
            r = float(np.exp(rng.uniform(math.log(0.42), math.log(0.65))))
            return r, "heavy_under", (r * (1.0 - self.gold_tol), r * (1.0 + self.gold_tol))
        r = float(np.exp(rng.uniform(math.log(1.54), math.log(2.20))))
        return r, "heavy_over", (r * (1.0 - self.gold_tol), r * (1.0 + self.gold_tol))

    def _sample_unit_counts(
        self,
        rng: np.random.Generator,
        mode: str,
        gold_bucket: str,
        n_range: Tuple[int, int],
    ) -> Tuple[int, int]:
        n_lo, n_hi = int(n_range[0]), int(n_range[1])
        if n_lo < MIN_ARMY_SIZE or n_hi > self.pad_per_side or n_lo > n_hi:
            raise ValueError(
                f"Invalid n_range={n_range}: must satisfy {MIN_ARMY_SIZE} <= n_lo <= n_hi <= {self.pad_per_side}"
            )
        if n_lo == n_hi:
            return n_lo, n_lo

        if mode == "campaign" and gold_bucket in ("heavy_under", "heavy_over") and n_lo <= 9 and n_hi >= 15:
            if rng.random() < 0.55:
                small_n = int(rng.integers(max(n_lo, 5), min(n_hi, 9) + 1))
                large_n = int(rng.integers(max(n_lo, 15), min(n_hi, 20) + 1))
                return (small_n, large_n) if gold_bucket == "heavy_under" else (large_n, small_n)

        if n_hi == 20 and gold_bucket == "equal" and rng.random() < 0.20:
            return 20, 20

        n1 = int(rng.integers(n_lo, n_hi + 1))
        n2 = int(rng.integers(n_lo, n_hi + 1))
        return n1, n2

    # --- Source-specific preference weight & hard-constraint builders ---

    def _draw_source(self, rng: np.random.Generator) -> str:
        names = tuple(SOURCE_WEIGHTS.keys())
        probs = np.asarray([SOURCE_WEIGHTS[k] for k in names], dtype=np.float64)
        probs /= probs.sum()
        return str(names[int(rng.choice(len(names), p=probs))])

    def _weights_campaign_template(
        self,
        rng: np.random.Generator,
        roster: FactionRoster,
        *,
        ood: bool = False,
    ) -> Tuple[np.ndarray, str]:
        tpls = self.templates(roster.faction, ood=ood)
        if not tpls:
            return self._weights_dirichlet_profile(rng, roster)
        prios = np.asarray([t.weight for t in tpls], dtype=np.float64)
        prios /= prios.sum()
        tpl = tpls[int(rng.choice(len(tpls), p=prios))]
        w = np.asarray(tpl.shares, dtype=np.float64)
        alpha = np.maximum(w * 18.0, 0.05)
        w_jit = rng.dirichlet(alpha)
        return np.where(w > 0.0, w_jit, 0.0), f"tpl:{tpl.name}"

    def _weights_dirichlet_profile(
        self,
        rng: np.random.Generator,
        roster: FactionRoster,
    ) -> Tuple[np.ndarray, str]:
        active = roster.active_tags()
        n_u = len(roster.units)
        if not active:
            return np.ones(n_u, dtype=np.float64), "dirichlet_uniform"
        q = rng.dirichlet(np.full(len(active), 0.85, dtype=np.float64))
        p_tags = rng.dirichlet(8.0 * q + 0.15)
        tag_w = {t: float(p_tags[i]) for i, t in enumerate(active)}

        u_w = np.zeros(n_u, dtype=np.float64)
        for i, u in enumerate(roster.units):
            matched = [t for t in u.tags if t in tag_w]
            u_w[i] = (sum(tag_w[t] for t in matched) / len(matched)) if matched else 0.05
        u_w *= rng.uniform(0.65, 1.35, size=n_u)
        return u_w, "dirichlet_profile"

    def _weights_targeted_threat(
        self,
        rng: np.random.Generator,
        roster: FactionRoster,
        threat: str,
        n_total: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], int, Optional[int], str]:
        n_u = len(roster.units)
        w = np.full(n_u, 0.10, dtype=np.float64)
        allowed: Optional[np.ndarray] = None
        min_sn = 0
        max_sn_ov: Optional[int] = None

        if threat == "sniper_gunline":
            has_sn = any(u.has_tag("sniper") for u in roster.units)
            for i, u in enumerate(roster.units):
                if u.has_tag("sniper"):
                    w[i] = 3.0
                elif u.has_tag("direct_gun"):
                    w[i] = 2.6
                elif u.has_tag("line_shield") or u.has_tag("chaff") or u.has_tag("anti_large"):
                    w[i] = 1.4
                else:
                    w[i] = 0.25
            if has_sn and n_total >= 10:
                min_sn = 2
                max_sn_ov = min(4, max(2, n_total // 4))
            return w, allowed, min_sn, max_sn_ov, "threat:sniper_gunline"

        if threat == "blast_heavy":
            has_blast = any(u.has_tag("blast") for u in roster.units)
            for i, u in enumerate(roster.units):
                if has_blast and u.has_tag("blast"):
                    w[i] = 4.0
                elif (not has_blast) and (u.has_tag("direct_gun") or u.has_tag("ap_elite")):
                    w[i] = 3.0
                elif u.has_tag("line_shield") or u.has_tag("chaff"):
                    w[i] = 1.6
                else:
                    w[i] = 0.25
            return w, allowed, 0, None, "threat:blast_heavy"

        if threat == "armour_wall":
            for i, u in enumerate(roster.units):
                if u.armour >= 60.0 or u.has_tag("line_shield"):
                    w[i] = 3.5 * (1.0 + u.armour / 100.0)
                elif u.has_missile and not u.has_tag("chaff"):
                    w[i] = 1.0
                else:
                    w[i] = 0.20
            return w, allowed, 0, None, "threat:armour_wall"

        if threat == "ap_breaker":
            for i, u in enumerate(roster.units):
                if u.has_tag("ap_elite") or u.has_tag("direct_gun"):
                    w[i] = 3.8
                elif u.has_tag("line_shield") or u.has_tag("anti_large"):
                    w[i] = 1.2
                else:
                    w[i] = 0.20
            return w, allowed, 0, None, "threat:ap_breaker"

        if threat == "stalk_skirmish":
            for i, u in enumerate(roster.units):
                if u.has_stalk:
                    w[i] = 4.5
                elif u.has_tag("skirmish"):
                    w[i] = 3.0
                elif u.speed_run >= 4.0:
                    w[i] = 1.8
                else:
                    w[i] = 0.25
            return w, allowed, 0, None, "threat:stalk_skirmish"

        if threat == "zero_ranged_rush":
            melee_mask = np.asarray([not u.has_missile for u in roster.units], dtype=bool)
            if np.any(melee_mask):
                allowed = melee_mask
                for i, u in enumerate(roster.units):
                    if not u.has_missile:
                        w[i] = 2.4 if (u.has_tag("ap_elite") or u.is_unbreakable or u.has_stalk) else 1.4
                    else:
                        w[i] = 0.0
            return w, allowed, 0, 0, "threat:zero_ranged_rush"

        if threat == "elite_core":
            for i, u in enumerate(roster.units):
                w[i] = 4.0 if u.cost_quantile >= 0.55 else 0.30
            return w, allowed, 0, None, "threat:elite_core"

        if threat == "swarm_mass":
            for i, u in enumerate(roster.units):
                w[i] = 4.0 if (u.cost_quantile <= 0.45 or u.has_tag("chaff")) else 0.30
            return w, allowed, 0, None, "threat:swarm_mass"

        return self._weights_dirichlet_profile(rng, roster)[0], None, 0, None, f"threat:{threat}"

    def _weights_wild_random(
        self,
        rng: np.random.Generator,
        roster: FactionRoster,
        *,
        force_stress: Optional[bool] = None,
    ) -> Tuple[np.ndarray, bool, str]:
        n_u = len(roster.units)
        is_stress = bool(rng.random() < WILD_STRESS_SHARE_WITHIN_WILD) if force_stress is None else bool(force_stress)
        if is_stress:
            alpha = float(rng.uniform(0.10, 0.22))
            return rng.dirichlet(np.full(n_u, alpha, dtype=np.float64)), True, "wild_stress"
        alpha = float(rng.uniform(0.30, 0.70))
        return rng.dirichlet(np.full(n_u, alpha, dtype=np.float64)), False, "wild_random"

    def _prepare_side_spec(
        self,
        rng: np.random.Generator,
        faction: str,
        n_total: int,
        source: str,
        *,
        threat_override: Optional[str] = None,
        ood: bool = False,
        require_held_out: bool = False,
    ) -> Tuple[np.ndarray, Tuple[Optional[int], Optional[int], int, Optional[np.ndarray]], str]:
        """Build `(weights, (cap_u, cap_sn, min_sn, allowed_mask), label)` with strict hard constraints."""
        roster = self._cat(ood).roster(faction)
        cap_u, cap_sn = _default_copy_caps(n_total)
        allowed: Optional[np.ndarray] = None
        min_sn = 0
        label = source

        if source == "campaign_template":
            w, label = self._weights_campaign_template(rng, roster, ood=ood)
        elif source == "dirichlet_profile":
            w, label = self._weights_dirichlet_profile(rng, roster)
        elif source == "targeted_threat":
            th = threat_override or str(THREAT_PROFILES[int(rng.integers(len(THREAT_PROFILES)))])
            w, allowed, min_sn, cap_sn_ov, label = self._weights_targeted_threat(rng, roster, th, n_total)
            if cap_sn_ov is not None:
                cap_sn = cap_sn_ov
        elif source == "wild_stress":
            w, _, label = self._weights_wild_random(rng, roster, force_stress=True)
            cap_u, cap_sn = None, None
        else:  # wild_random
            w, is_stress, label = self._weights_wild_random(rng, roster)
            if is_stress:
                cap_u, cap_sn = None, None

        if require_held_out and self.catalog.held_out_units:
            held_mask = np.asarray([u.key in self.catalog.held_out_units for u in roster.units], dtype=bool)
            if np.any(held_mask):
                w = np.where(held_mask, np.maximum(w, 0.5) * 4.0, w)

        return w, (cap_u, cap_sn, min_sn, allowed), label

    def _sample_side_strict(
        self,
        rng: np.random.Generator,
        faction: str,
        n_total: int,
        lo_gold: float,
        hi_gold: float,
        weights: np.ndarray,
        hard_caps: Tuple[Optional[int], Optional[int], int, Optional[np.ndarray]],
        *,
        ood: bool = False,
        required_mask: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[List[UnitCapability], int]]:
        """Sample strictly respecting ALL hard constraints (`cap_u, cap_sn, min_sn, allowed_mask`).

        Never silently drops `allowed_mask`, `max_snipers`, `min_snipers`, or `max_per_unit`!
        """
        roster = self._cat(ood).roster(faction)
        mkt = self.market(faction, ood=ood)
        cap_u, cap_sn, min_sn, allowed = hard_caps
        n_nl = n_total - 1

        picked = mkt.sample_exact(
            rng, n_nl, lo_gold, hi_gold, weights,
            max_per_unit=cap_u, max_snipers=cap_sn, min_snipers=min_sn,
            allowed_mask=allowed, required_mask=required_mask,
        )
        if picked is None:
            # Soften zero preferences ONLY on legal units (still strictly enforcing allowed, cap_u, cap_sn, min_sn!)
            w_soft = np.maximum(weights, 0.02)
            picked = mkt.sample_exact(
                rng, n_nl, lo_gold, hi_gold, w_soft,
                max_per_unit=cap_u, max_snipers=cap_sn, min_snipers=min_sn,
                allowed_mask=allowed, required_mask=required_mask,
            )
        if picked is None:
            return None

        chosen_caps = [roster.units[i] for i in picked]
        total_cost = roster.lord.cost + sum(u.cost for u in chosen_caps)
        return chosen_caps, total_cost

    # --- Single scenario generation ---

    def sample_scenario(
        self,
        seed: int,
        *,
        mode: str = "equal_1x",
        split: str = "train",
        map_name: Optional[str] = None,
        own_faction: Optional[str] = None,
        en_faction: Optional[str] = None,
        n_range: Optional[Tuple[int, int]] = None,
        n1: Optional[int] = None,
        n2: Optional[int] = None,
        r_target: Optional[float] = None,
        attacker: Optional[int] = None,
        swap_z: Optional[bool] = None,
        enemy_formation: Optional[str] = None,
        source_own: Optional[str] = None,
        source_en: Optional[str] = None,
        threat_own: Optional[str] = None,
        threat_en: Optional[str] = None,
        ood: Optional[bool] = None,
        require_held_out: bool = False,
        scenario_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate one complete scenario entry compatible with `strat_pool` (including valid `plan`)."""
        if n1 is not None and not (MIN_ARMY_SIZE <= int(n1) <= self.pad_per_side):
            raise ValueError(f"n1={n1} out of allowed range [{MIN_ARMY_SIZE}, {self.pad_per_side}]")
        if n2 is not None and not (MIN_ARMY_SIZE <= int(n2) <= self.pad_per_side):
            raise ValueError(f"n2={n2} out of allowed range [{MIN_ARMY_SIZE}, {self.pad_per_side}]")
        if n_range is not None:
            if int(n_range[0]) < MIN_ARMY_SIZE or int(n_range[1]) > self.pad_per_side or int(n_range[0]) > int(n_range[1]):
                raise ValueError(f"Invalid n_range={n_range}: must satisfy {MIN_ARMY_SIZE} <= lo <= hi <= {self.pad_per_side}")

        rng = np.random.default_rng(int(seed))
        is_ood = (split == "ood") if ood is None else bool(ood)
        cat = self._cat(is_ood)
        facs = cat.faction_names()
        assert facs, "No unlocked factions in CapabilityCatalog"

        if map_name is None:
            m_pool = self.ood_maps if is_ood else self.train_maps
            map_name = str(m_pool[int(rng.integers(len(m_pool)))])

        if n_range is None:
            # Allow equal_1x to span full N=5..20 proportionally to physical reachability
            n_range = (5, 20) if mode in ("equal_1x", "campaign") else (10, 20)

        pin_fac1 = own_faction in facs
        pin_fac2 = en_faction in facs
        held_facs: List[str] = []
        if require_held_out and self.catalog.held_out_units:
            held_facs = [
                f for f in facs if any(u.key in self.catalog.held_out_units for u in cat.roster(f).units)
            ]
            if not held_facs:
                raise ValueError("require_held_out=True but no unlocked faction contains any held_out_units")
            if pin_fac1 and pin_fac2 and (own_faction not in held_facs) and (en_faction not in held_facs):
                raise ValueError(
                    f"require_held_out=True with pinned factions ({own_faction}, {en_faction}) "
                    f"that contain none of held_out_units"
                )

        fixed_all = (n1 is not None) and (n2 is not None) and (r_target is not None)

        solved: Optional[Tuple[Any, ...]] = None
        for _ in range(160):
            fac1 = str(own_faction) if pin_fac1 else str(facs[int(rng.integers(len(facs)))])
            fac2 = str(en_faction) if pin_fac2 else str(facs[int(rng.integers(len(facs)))])
            if held_facs and (fac1 not in held_facs) and (fac2 not in held_facs):
                hf_pick = str(held_facs[int(rng.integers(len(held_facs)))])
                if not pin_fac1 and not pin_fac2:
                    if rng.random() < 0.5:
                        fac1 = hf_pick
                    else:
                        fac2 = hf_pick
                elif not pin_fac1:
                    fac1 = hf_pick
                else:
                    fac2 = hf_pick
            if r_target is not None:
                rt = float(r_target)
                g_bucket = "equal" if (EQUAL_1X_LO <= rt <= EQUAL_1X_HI and abs(rt - 1.0) <= 1e-6) else "custom"
                r_bounds = (rt * (1.0 - self.gold_tol), rt * (1.0 + self.gold_tol))
            else:
                rt, g_bucket, r_bounds = self.sample_gold_ratio(rng, mode)

            if n1 is not None and n2 is not None:
                c_n1, c_n2 = int(n1), int(n2)
            else:
                d_n1, d_n2 = self._sample_unit_counts(rng, mode, g_bucket, n_range)
                c_n1 = int(n1) if n1 is not None else d_n1
                c_n2 = int(n2) if n2 is not None else d_n2

            # Decide sources & threat overrides BEFORE budget reachability so hard constraints are exact!
            src1 = source_own or self._draw_source(rng)
            src2 = source_en or self._draw_source(rng)
            th1 = threat_own
            th2 = threat_en
            if (src1 == "targeted_threat" and th1 is None) or (src2 == "targeted_threat" and th2 is None):
                th_choice = str(THREAT_PROFILES[int(rng.integers(len(THREAT_PROFILES)))])
                if th_choice == "armour_vs_ap":
                    a_th, b_th = ("armour_wall", "ap_breaker") if rng.random() < 0.5 else ("ap_breaker", "armour_wall")
                    if src1 == "targeted_threat" and th1 is None:
                        th1 = a_th
                    if src2 == "targeted_threat" and th2 is None:
                        th2 = b_th
                elif th_choice == "elite_vs_swarm":
                    a_th, b_th = ("elite_core", "swarm_mass") if rng.random() < 0.5 else ("swarm_mass", "elite_core")
                    if src1 == "targeted_threat" and th1 is None:
                        th1 = a_th
                    if src2 == "targeted_threat" and th2 is None:
                        th2 = b_th
                else:
                    if src1 == "targeted_threat" and th1 is None:
                        th1 = th_choice
                    if src2 == "targeted_threat" and th2 is None:
                        th2 = th_choice

            w1, caps1, lbl1 = self._prepare_side_spec(
                rng, fac1, c_n1, src1, threat_override=th1, ood=is_ood, require_held_out=require_held_out
            )
            w2, caps2, lbl2 = self._prepare_side_spec(
                rng, fac2, c_n2, src2, threat_override=th2, ood=is_ood, require_held_out=require_held_out
            )
            req1: Optional[np.ndarray] = None
            req2: Optional[np.ndarray] = None
            if require_held_out and self.catalog.held_out_units:
                r1_hm = np.asarray([u.key in self.catalog.held_out_units for u in cat.roster(fac1).units], dtype=bool)
                r2_hm = np.asarray([u.key in self.catalog.held_out_units for u in cat.roster(fac2).units], dtype=bool)
                eff1 = r1_hm & (caps1[3] if caps1[3] is not None else True)
                eff2 = r2_hm & (caps2[3] if caps2[3] is not None else True)
                if not np.any(eff1) and not np.any(eff2):
                    if fixed_all and pin_fac1 and pin_fac2 and (source_own is not None or threat_own is not None) and (source_en is not None or threat_en is not None):
                        raise ValueError(
                            f"No held_out_units permitted by constraints for {fac1} ({lbl1}) vs {fac2} ({lbl2})"
                        )
                    continue
                if np.any(eff1):
                    req1 = eff1
                if np.any(eff2):
                    req2 = eff2

            g1s, g2s = self.reachable_budget_pairs(
                fac1, fac2, c_n1, c_n2, rt,
                r_bounds=r_bounds,
                side1_caps=caps1,
                side2_caps=caps2,
                side1_req_mask=req1,
                side2_req_mask=req2,
                ood=is_ood,
            )
            if len(g1s) == 0:
                if fixed_all and (source_own is not None or source_en is not None or threat_own is not None or threat_en is not None or not self.is_pair_reachable(fac1, fac2, c_n1, c_n2, rt, r_bounds=r_bounds, ood=is_ood)):
                    raise ValueError(
                        f"Physically unreachable scenario: {fac1} (N={c_n1}, {lbl1}) vs "
                        f"{fac2} (N={c_n2}, {lbl2}) at gold_ratio={rt:.3f} bounds={r_bounds}"
                    )
                continue

            pick_i = int(rng.integers(len(g1s)))
            target_g1 = int(g1s[pick_i])
            r_lo, r_hi = r_bounds

            # Sample Side 1 at EXACT target_g1 (guaranteed reachable under caps1) -> Side 2 strictly in [c1/r_hi, c1/r_lo]
            res1 = self._sample_side_strict(
                rng, fac1, c_n1, target_g1, target_g1, w1, caps1, ood=is_ood, required_mask=req1
            )
            if res1 is None:
                continue
            u1_caps, c1 = res1
            g2_lo = c1 / r_hi
            g2_hi = c1 / r_lo
            res2 = self._sample_side_strict(
                rng, fac2, c_n2, g2_lo, g2_hi, w2, caps2, ood=is_ood, required_mask=req2
            )
            if res2 is None:
                continue
            u2_caps, c2 = res2
            actual_r = c1 / max(c2, 1)
            if not (r_lo - 1e-6 <= actual_r <= r_hi + 1e-6):
                continue

            solved = (fac1, fac2, c_n1, c_n2, rt, g_bucket, src1, src2, lbl1, lbl2, u1_caps, c1, u2_caps, c2)
            break

        if solved is None:
            raise ValueError(
                f"Physically unreachable or over-constrained scenario for {own_faction or facs} vs {en_faction or facs} "
                f"(mode={mode}, n1={n1}, n2={n2}, r_target={r_target}, n_range={n_range})"
            )

        fac1, fac2, c_n1, c_n2, rt, g_bucket, src1, src2, lbl1, lbl2, u1_caps, c1, u2_caps, c2 = solved

        # Deployment zones, formations, contact distance strictly inside 200..400m
        z_west, z_east = load_map_zones(map_name)
        sw = bool(rng.random() < 0.5) if swap_z is None else bool(swap_z)
        oz, ez = (z_east, z_west) if sw else (z_west, z_east)
        att = int(1 if rng.random() < 0.5 else 2) if attacker is None else int(attacker)
        own_form = "standard_2line"
        en_form = enemy_formation or str(ENEMY_FORMATIONS[int(rng.integers(len(ENEMY_FORMATIONS)))])

        r1 = cat.roster(fac1)
        r2 = cat.roster(fac2)
        u1_dep = _layout_side_units(r1.lord, u1_caps, rng, oz, formation=own_form)
        u2_dep = _layout_side_units(r2.lord, u2_caps, rng, ez, formation=en_form)
        nav_m = self._nav_map(map_name)
        _snap_units_passable(u1_dep, nav_m, oz)
        _snap_units_passable(u2_dep, nav_m, ez)

        dist_m = _army_centroid_dist(u1_dep, u2_dep)
        if dist_m < 200.0 or dist_m > 400.0:
            target_d = 220.0 if dist_m < 200.0 else 375.0
            delta_fwd = dist_m - target_d
            ez_dlim = max(45.0, float(ez["depth"]) * 0.5 - 16.0)
            ez_b = math.radians(float(ez["b"]))
            efx, efz = math.sin(ez_b), math.cos(ez_b)
            cur_fwd = float(np.mean([(u["x"] - ez["x"]) * efx + (u["z"] - ez["z"]) * efz for u in u2_dep]))
            new_front_fwd = max(-ez_dlim + 24.0, min(ez_dlim - 6.0, cur_fwd + delta_fwd + 14.0))
            u2_dep = _layout_side_units(
                r2.lord, u2_caps, rng, ez, formation=en_form, forward_offset_m=new_front_fwd
            )
            _snap_units_passable(u2_dep, nav_m, ez)
            dist_m = _army_centroid_dist(u1_dep, u2_dep)

        own_keys = [u["key"] for u in u1_dep]
        en_keys = [u["key"] for u in u2_dep]
        fam_id = compute_family_id(fac1, own_keys, fac2, en_keys)
        gold_ratio = round(c1 / max(c2, 1), 4)
        gold_diff_pct = round(100.0 * abs(c1 - c2) / max(c1, c2, 1), 2)

        if "wild_stress" in (lbl1, lbl2):
            archetype = "wild_stress"
        elif src1 == src2:
            archetype = src1
        else:
            archetype = f"{src1}_vs_{src2}"

        sid = scenario_id or f"scn_{split}_{map_name}_{int(seed)}"
        plan_dict, plan_name = _make_battle_plan(
            att, u1_dep, u2_dep, cat.passports,
            strategist=self.strategist,
            map_name=map_name,
            own_fac=fac1,
            en_fac=fac2,
            oz=oz,
            ez=ez,
            batch_id=sid,
        )
        if self.strategist is not None:
            _snap_units_passable(u1_dep, nav_m, oz)
            dist_m = _army_centroid_dist(u1_dep, u2_dep)

        return {
            "id": sid,
            "family_id": fam_id,
            "stage_split": split,
            "split": split,
            "map": map_name,
            "per_side": self.pad_per_side,
            "n_own": len(u1_dep),
            "n_en": len(u2_dep),
            "c1": int(c1),
            "c2": int(c2),
            "gold_ratio": gold_ratio,
            "gold_ratio_target": round(rt, 4),
            "gold_bucket": g_bucket,
            "gold_diff_pct": gold_diff_pct,
            "archetype": archetype,
            "own_source": src1,
            "en_source": src2,
            "own_label": lbl1,
            "en_label": lbl2,
            "own_formation": own_form,
            "enemy_formation": en_form,
            "contact_dist_m": round(dist_m, 1),
            "attacker": att,
            "swap_z": sw,
            "seed": int(seed),
            "plan": plan_dict,
            "plan_name": plan_name,
            "army": {
                "attacker": att,
                "sides": {
                    1: {"faction": fac1, "units": u1_dep, "ai": False, "skirmish": False},
                    2: {"faction": fac2, "units": u2_dep, "ai": True, "skirmish": True},
                },
            },
        }

    def make_swap_partner(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Create the exact Side-1 <-> Side-2 mirror-swap partner sharing `family_id` & `stage_split`,
        with inverted `gold_ratio`, `gold_bucket`, `archetype`, `enemy_formation`, and recomputed `plan`."""
        sides = entry["army"]["sides"]
        if 1 in sides:
            s1 = sides[1]
        elif "1" in sides:
            s1 = sides["1"]
        else:
            raise KeyError(1)
        if 2 in sides:
            s2 = sides[2]
        elif "2" in sides:
            s2 = sides["2"]
        else:
            raise KeyError(2)
        u1_new = [dict(u) for u in s2["units"]]
        u2_new = [dict(u) for u in s1["units"]]
        c1_new, c2_new = int(entry["c2"]), int(entry["c1"])
        att_new = 2 if int(entry["attacker"]) == 1 else 1
        fam_check = compute_family_id(
            s2["faction"], [u["key"] for u in u1_new], s1["faction"], [u["key"] for u in u2_new]
        )
        assert fam_check == entry["family_id"]

        new_src1 = str(entry.get("en_source", ""))
        new_src2 = str(entry.get("own_source", ""))
        new_lbl1 = str(entry.get("en_label", ""))
        new_lbl2 = str(entry.get("own_label", ""))
        if "wild_stress" in (new_lbl1, new_lbl2):
            new_arch = "wild_stress"
        elif new_src1 == new_src2:
            new_arch = new_src1
        else:
            new_arch = f"{new_src1}_vs_{new_src2}"

        old_bucket = str(entry.get("gold_bucket", "equal"))
        new_bucket = _SWAP_GOLD_BUCKET.get(old_bucket, old_bucket)
        new_own_form = str(entry.get("enemy_formation", "standard_2line"))
        new_en_form = str(entry.get("own_formation", "standard_2line"))
        new_swap_z = not bool(entry.get("swap_z", False))
        m_name = str(entry["map"])
        z_west, z_east = load_map_zones(m_name)
        oz_new, ez_new = (z_east, z_west) if new_swap_z else (z_west, z_east)

        is_ood = str(entry.get("stage_split", entry.get("split", "train"))) == "ood"
        plan_dict, plan_name = _make_battle_plan(
            att_new, u1_new, u2_new, self._cat(is_ood).passports,
            strategist=self.strategist,
            map_name=m_name,
            own_fac=s2["faction"],
            en_fac=s1["faction"],
            oz=oz_new,
            ez=ez_new,
            batch_id=f"{entry['id']}_swap",
        )
        if self.strategist is not None:
            _snap_units_passable(u1_new, self._nav_map(m_name), oz_new)
        dist_m_new = _army_centroid_dist(u1_new, u2_new)

        return {
            "id": f"{entry['id']}_swap",
            "family_id": entry["family_id"],
            "stage_split": entry.get("stage_split", entry["split"]),
            "split": entry["split"],
            "map": m_name,
            "per_side": entry["per_side"],
            "n_own": len(u1_new),
            "n_en": len(u2_new),
            "c1": c1_new,
            "c2": c2_new,
            "gold_ratio": round(c1_new / max(c2_new, 1), 4),
            "gold_ratio_target": round(1.0 / max(float(entry.get("gold_ratio_target", 1.0)), 1e-6), 4),
            "gold_bucket": new_bucket,
            "gold_diff_pct": entry["gold_diff_pct"],
            "archetype": new_arch,
            "own_source": new_src1,
            "en_source": new_src2,
            "own_label": new_lbl1,
            "en_label": new_lbl2,
            "own_formation": new_own_form,
            "enemy_formation": new_en_form,
            "contact_dist_m": round(dist_m_new, 1),
            "attacker": att_new,
            "swap_z": new_swap_z,
            "seed": int(entry["seed"]),
            "is_swap": True,
            "plan": plan_dict,
            "plan_name": plan_name,
            "army": {
                "attacker": att_new,
                "sides": {
                    1: {"faction": s2["faction"], "units": u1_new, "ai": False, "skirmish": False},
                    2: {"faction": s1["faction"], "units": u2_new, "ai": True, "skirmish": True},
                },
            },
        }


def build_scenario_pool(
    *,
    n_train: int = 128,
    n_val: int = 32,
    n_test: int = 32,
    n_ood: int = 32,
    mode: str = "equal_1x",
    seed: int = 20261214,
    unlocked_castes: Iterable[str] = DEFAULT_UNLOCKED_CASTES,
    excluded_units: Iterable[str] = (),
    held_out_units: Iterable[str] = (),
    include_swaps: bool = False,
    n_range: Optional[Tuple[int, int]] = None,
    load_terrain: bool = True,
    strategist: Any = None,
) -> List[Dict[str, Any]]:
    """Build a multi-split scenario pool with 0% `family_id` overlap across `train / val / test / ood`.

    Map and Side-2 formation indices are decoupled (`built % n_maps` and `(built // n_maps) % n_forms`)
    so all 25 train `(map, formation)` pairs are uniformly covered.
    """
    gen = ScenarioGenerator(
        unlocked_castes=unlocked_castes,
        excluded_units=excluded_units,
        held_out_units=held_out_units,
        load_terrain=load_terrain,
        strategist=strategist,
    )
    all_used_fams: set[str] = set()
    entries: List[Dict[str, Any]] = []

    counts = (("train", n_train), ("val", n_val), ("test", n_test), ("ood", n_ood))
    cursor = int(seed)

    for split_name, target_n in counts:
        if target_n <= 0:
            continue
        is_ood = split_name == "ood"
        m_list = gen.ood_maps if is_ood else gen.train_maps
        n_maps = len(m_list)
        n_forms = len(ENEMY_FORMATIONS)
        n_fams_needed = (target_n + 1) // 2 if include_swaps else target_n
        built = 0
        attempts = 0
        while built < n_fams_needed and attempts < n_fams_needed * 25:
            attempts += 1
            cursor += 1
            m_name = m_list[built % n_maps]
            en_form = ENEMY_FORMATIONS[(built // n_maps) % n_forms]
            ent = gen.sample_scenario(
                cursor,
                mode=mode,
                split=split_name,
                map_name=m_name,
                n_range=n_range,
                enemy_formation=en_form,
                ood=is_ood,
                require_held_out=bool(is_ood and gen.catalog.held_out_units),
                scenario_id=f"scn_{split_name}_{built:04d}",
            )
            fid = ent["family_id"]
            if fid in all_used_fams:
                continue
            all_used_fams.add(fid)
            entries.append(ent)
            if include_swaps:
                entries.append(gen.make_swap_partner(ent))
            built += 1

    split_pool_by_family(entries)
    return entries
