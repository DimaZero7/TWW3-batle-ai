"""100% passport-driven unit capability classifier (`sim/config/units.json`).

Zero hardcoded unit keys or race/faction names:
  - All 13 capability tags (`lord`, `sniper`, `direct_gun`, `blast`, `skirmish`, `arc`,
    `line_shield`, `ap_elite`, `anti_large`, `chaff`, `artillery`, `cavalry`, `monster`)
    are inferred strictly from numeric/boolean passport fields in `sim/config/units.json`.
  - Within-faction price quantiles (`cost_quantile in [0, 1]`) are computed dynamically
    over each faction's unlocked non-lord roster.
  - New races (e.g. Dwarfs) and new castes (artillery, cavalry, monsters, heroes) connect
    solely through `sim/config/units.json` + `sim/config/pools.json` and `unlocked_castes`.

Pure Python + NumPy (no torch dependency).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

CAPABILITY_TAGS: Tuple[str, ...] = (
    "lord",
    "sniper",
    "direct_gun",
    "blast",
    "skirmish",
    "arc",
    "line_shield",
    "ap_elite",
    "anti_large",
    "chaff",
    "artillery",
    "cavalry",
    "monster",
)

TAG_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(CAPABILITY_TAGS)}

DEFAULT_UNLOCKED_CASTES: FrozenSet[str] = frozenset(
    {"lord", "melee_infantry", "missile_infantry"}
)

RANGED_TAGS: FrozenSet[str] = frozenset({"sniper", "direct_gun", "blast", "skirmish", "arc"})
MELEE_TAGS: FrozenSet[str] = frozenset({"line_shield", "ap_elite", "anti_large", "chaff"})

SPACING_DEFAULT_M = 1.5


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_config_paths() -> Tuple[Path, Path, Path]:
    root = _repo_root()
    return (
        root / "sim" / "config" / "units.json",
        root / "sim" / "config" / "pools.json",
        root / "sim" / "config" / "abilities.json",
    )


def _shield_block_chance(passport: Mapping[str, Any]) -> float:
    sh = passport.get("shield")
    if isinstance(sh, Mapping):
        return float(sh.get("missile_block_chance", 0.0) or 0.0)
    try:
        return float(sh or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _default_width_m(passport: Mapping[str, Any], spec_width: Optional[float] = None) -> float:
    if spec_width is not None and float(spec_width) > 0:
        return float(spec_width)
    men = max(1, int(passport.get("men", 1)))
    if men <= 1:
        return 8.0
    rank_depth = max(1, int(passport.get("rank_depth", 1) or 1))
    spacing = passport.get("spacing") or {}
    sp_h = float(spacing.get("h", SPACING_DEFAULT_M) or SPACING_DEFAULT_M)
    files = max(1, int(math.ceil(men / rank_depth)))
    return round(files * sp_h, 1)


def _has_offensive_active_ability(
    passport: Mapping[str, Any],
    abilities_db: Optional[Mapping[str, Mapping[str, Any]]],
) -> bool:
    """True when a non-lord unit carries an active (non-passive) offensive ability targeting enemies."""
    if str(passport.get("caste", "")) == "lord":
        return False
    if not abilities_db:
        return False
    for ab_key in passport.get("abilities") or ():
        ab = abilities_db.get(ab_key)
        if not isinstance(ab, Mapping):
            continue
        if bool(ab.get("passive", True)):
            continue
        enemy_u = ab.get("enemy_units", 0)
        targets_own = bool(ab.get("targets_own", False))
        if (enemy_u is not None and int(enemy_u) != 0) and not targets_own:
            return True
    return False


@dataclass(frozen=True)
class UnitCapability:
    """Passport-derived tactical capability profile of one unit type."""

    key: str
    faction: str
    caste: str
    category: str
    cost: int
    men: int
    width: float
    armour: float
    leadership: float
    speed_run: float
    range_m: float
    shield_block: float
    has_missile: bool
    is_lord: bool
    has_stalk: bool
    is_unbreakable: bool
    has_offensive_active_ability: bool
    cost_quantile: float
    tags: FrozenSet[str]

    def tag_vector(self) -> np.ndarray:
        v = np.zeros(len(CAPABILITY_TAGS), dtype=np.float32)
        for t in self.tags:
            idx = TAG_TO_IDX.get(t)
            if idx is not None:
                v[idx] = 1.0
        return v

    def has_tag(self, tag: str) -> bool:
        return tag in self.tags


def classify_unit_passport(
    key: str,
    passport: Mapping[str, Any],
    *,
    faction: str = "",
    cost_quantile: float = 0.5,
    spec_width: Optional[float] = None,
    abilities_db: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> UnitCapability:
    """Infer all capability tags purely from a single unit passport dict.

    Zero reliance on unit key strings or race names.
    """
    caste = str(passport.get("caste") or "")
    category = str(passport.get("category") or "")
    cost = int(passport.get("multiplayer_cost", 0) or 0)
    men = max(1, int(passport.get("men", 1) or 1))
    armour = float(passport.get("armour", 0.0) or 0.0)
    leadership = float(passport.get("leadership", 50.0) or 50.0)
    size = str(passport.get("size") or "small")
    shield_block = _shield_block_chance(passport)

    speed_cfg = passport.get("speed") or {}
    speed_run = float(speed_cfg.get("run", 3.0) or 3.0)

    attrs = frozenset(str(a) for a in (passport.get("attributes") or ()))
    has_stalk = "stalk" in attrs
    is_unbreakable = "unbreakable" in attrs
    is_expendable = "expendable" in attrs

    melee = passport.get("melee") or {}
    melee_dmg = float(melee.get("damage", 0.0) or 0.0)
    melee_ap = float(melee.get("ap_damage", 0.0) or 0.0)
    melee_tot = melee_dmg + melee_ap
    melee_ap_ratio = melee_ap / melee_tot if melee_tot > 1e-6 else 0.0
    melee_def = float(melee.get("defence", 0.0) or 0.0)
    melee_bvl = float(melee.get("bonus_v_large", 0.0) or 0.0)
    melee_bvi = float(melee.get("bonus_v_infantry", 0.0) or 0.0)
    charge_bonus = float(melee.get("charge_bonus", 0.0) or 0.0)

    missile = passport.get("missile")
    has_missile = isinstance(missile, Mapping) and float(missile.get("range_m", 0.0) or 0.0) > 0.0
    range_m = float(missile.get("range_m", 0.0) or 0.0) if has_missile else 0.0
    m_direct = bool(missile.get("direct", False)) if has_missile else False
    m_blast = bool(missile.get("blast") or missile.get("explosion")) if has_missile else False
    m_dmg = float(missile.get("damage", 0.0) or 0.0) if has_missile else 0.0
    m_ap = float(missile.get("ap_damage", 0.0) or 0.0) if has_missile else 0.0
    m_tot = m_dmg + m_ap
    m_ap_ratio = m_ap / m_tot if m_tot > 1e-6 else 0.0
    m_bvl = float(missile.get("bonus_v_large", 0.0) or 0.0) if has_missile else 0.0
    m_fire_arc = float(missile.get("fire_arc_deg", 0.0) or 0.0) if has_missile else 0.0

    tags: set[str] = set()

    # 1. Structural caste / body-class tags
    is_lord = caste == "lord"
    is_artillery = (
        caste == "warmachine"
        or category == "artillery"
        or bool(passport.get("engines"))
        or bool(passport.get("engine"))
    )
    is_cavalry = (not is_lord) and (
        category == "cavalry"
        or "cavalry" in caste
        or caste == "chariot"
    )
    is_monster = (not is_lord) and (not is_artillery) and (
        caste in ("monster", "monstrous_infantry", "monstrous_cavalry", "war_beast")
        or (not is_cavalry and size in ("large", "very_large") and men <= 32)
    )

    if is_lord:
        tags.add("lord")
    if is_artillery:
        tags.add("artillery")
    if is_cavalry:
        tags.add("cavalry")
    if is_monster:
        tags.add("monster")

    # 2. Ranged capability tags (multi-label, separated from artillery for sniper/direct_gun/skirmish/arc)
    if has_missile and not is_lord:
        if m_blast:
            tags.add("blast")
        if not is_artillery:
            is_sniper = (range_m >= 200.0) or ("snipe" in attrs and range_m >= 175.0)
            if is_sniper:
                tags.add("sniper")
            if m_direct and range_m >= 120.0 and not m_blast:
                tags.add("direct_gun")
            is_skirmish = (
                "mounted_fire_move" in attrs
                or has_stalk
                or "guerrilla_deploy" in attrs
                or m_fire_arc >= 90.0
                or (speed_run >= 4.2 and range_m <= 165.0 and not is_sniper and not m_blast)
            )
            if is_skirmish:
                tags.add("skirmish")
            if (not m_direct) and (not m_blast):
                tags.add("arc")
            # Guarantee every non-artillery ranged unit carries at least one ranged tag
            if not (tags & RANGED_TAGS):
                tags.add("direct_gun" if m_direct else "arc")

    # 3. Anti-large (applies across melee, ranged, cavalry, monsters)
    if (not is_lord) and (
        melee_bvl >= 6.0
        or m_bvl >= 6.0
        or "charge_defense_vs_large" in attrs
    ):
        tags.add("anti_large")

    # 4. Chaff (expendable or bottom-quartile low-armour / low-leadership fodder)
    if (not is_lord) and (not is_artillery) and (
        is_expendable
        or (cost_quantile <= 0.25 and armour <= 30.0 and leadership <= 55.0 and not is_cavalry and not is_monster)
    ):
        tags.add("chaff")

    # 5. Melee frontline & AP/elite tags
    if (not is_lord) and (not is_artillery):
        if (not has_missile) and (not is_cavalry) and (not is_monster):
            if (
                shield_block >= 25.0
                or (armour >= 60.0 and men >= 60)
                or (melee_def >= 32.0 and leadership >= 55.0 and men >= 60)
            ):
                tags.add("line_shield")

        is_melee_ap_elite = (not has_missile) and (
            melee_ap_ratio >= 0.55
            or (melee_ap >= 18.0 and cost_quantile >= 0.50)
            or (armour >= 80.0 and cost_quantile >= 0.65)
            or (
                cost_quantile >= 0.45
                and (
                    (charge_bonus >= 20.0 and melee_tot >= 30.0)
                    or (melee_bvi >= 6.0 and melee_tot >= 28.0)
                    or is_unbreakable
                )
            )
        )
        is_ranged_ap_elite = has_missile and (
            m_ap_ratio >= 0.60 and cost_quantile >= 0.55
        )
        if is_melee_ap_elite or is_ranged_ap_elite:
            tags.add("ap_elite")

        # Fallback for any non-lord melee infantry that didn't hit a specific melee tag
        if (not has_missile) and (not is_cavalry) and (not is_monster) and not (tags & MELEE_TAGS):
            if cost_quantile >= 0.50:
                tags.add("ap_elite")
            elif leadership >= 50.0:
                tags.add("line_shield")
            else:
                tags.add("chaff")

    return UnitCapability(
        key=key,
        faction=faction,
        caste=caste,
        category=category,
        cost=cost,
        men=men,
        width=_default_width_m(passport, spec_width),
        armour=armour,
        leadership=leadership,
        speed_run=speed_run,
        range_m=range_m,
        shield_block=shield_block,
        has_missile=has_missile,
        is_lord=is_lord,
        has_stalk=has_stalk,
        is_unbreakable=is_unbreakable,
        has_offensive_active_ability=_has_offensive_active_ability(passport, abilities_db),
        cost_quantile=float(cost_quantile),
        tags=frozenset(tags),
    )


def _compute_cost_quantiles(costs: Sequence[int]) -> List[float]:
    """Mid-rank within-faction price quantiles in [0.0, 1.0]."""
    n = len(costs)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    sorted_c = sorted(costs)
    out: List[float] = []
    for c in costs:
        lo = sorted_c.index(c)
        hi = n - 1 - sorted_c[::-1].index(c)
        mid = 0.5 * (lo + hi)
        out.append(round(mid / (n - 1), 4))
    return out


@dataclass(frozen=True)
class FactionRoster:
    """Unlocked capability-annotated roster for one faction."""

    faction: str
    lord: UnitCapability
    units: Tuple[UnitCapability, ...]
    by_key: Mapping[str, UnitCapability]
    by_tag: Mapping[str, Tuple[UnitCapability, ...]]
    all_units_including_held_out: Tuple[UnitCapability, ...]
    held_out_keys: FrozenSet[str]

    def units_with_tag(self, tag: str) -> Tuple[UnitCapability, ...]:
        return self.by_tag.get(tag, ())

    def active_tags(self) -> Tuple[str, ...]:
        return tuple(t for t in CAPABILITY_TAGS if t != "lord" and self.by_tag.get(t))

    def tag_matrix(self) -> np.ndarray:
        """[U, len(CAPABILITY_TAGS)] float32 matrix for unlocked non-lord units."""
        if not self.units:
            return np.zeros((0, len(CAPABILITY_TAGS)), dtype=np.float32)
        return np.stack([u.tag_vector() for u in self.units], axis=0)


class CapabilityCatalog:
    """Passport-derived capability catalog across all factions in `pools.json` + `units.json`."""

    def __init__(
        self,
        passports: Mapping[str, Mapping[str, Any]],
        pools_doc: Mapping[str, Any],
        *,
        abilities_db: Optional[Mapping[str, Mapping[str, Any]]] = None,
        unlocked_castes: Iterable[str] = DEFAULT_UNLOCKED_CASTES,
        excluded_units: Iterable[str] = (),
        held_out_units: Iterable[str] = (),
        exclude_offensive_active_abilities: bool = True,
    ):
        self.passports = dict(passports)
        self.pools_doc = dict(pools_doc)
        self.abilities_db = dict(abilities_db) if abilities_db else {}
        self.unlocked_castes: FrozenSet[str] = frozenset(unlocked_castes)
        self.excluded_units: FrozenSet[str] = frozenset(excluded_units)
        self.held_out_units: FrozenSet[str] = frozenset(held_out_units)
        self.exclude_offensive_active_abilities = bool(exclude_offensive_active_abilities)

        self.factions: Dict[str, FactionRoster] = {}
        self.unit_caps: Dict[str, UnitCapability] = {}
        self._build()

    def _build(self) -> None:
        fac_specs = self.pools_doc.get("factions") or {}
        for fac, spec in fac_specs.items():
            lord_spec = spec.get("lord") or {}
            lord_key = str(lord_spec["key"])
            if lord_key not in self.passports:
                continue
            if lord_key in self.held_out_units or lord_key in self.excluded_units:
                raise ValueError(
                    f"Faction {fac!r} lord {lord_key!r} cannot be in held_out_units or excluded_units"
                )
            lord_p = self.passports[lord_key]
            lord_cap = classify_unit_passport(
                lord_key,
                lord_p,
                faction=fac,
                cost_quantile=1.0,
                spec_width=lord_spec.get("width"),
                abilities_db=self.abilities_db,
            )

            # Gather all non-lord specs across `units` + any `units_*` lists dynamically (no v2/v3 hardcoding)
            unit_list_keys = ["units"] + sorted(
                k for k in spec.keys() if k.startswith("units_") and isinstance(spec.get(k), list)
            )
            raw_specs: List[Mapping[str, Any]] = []
            seen: set[str] = set()
            for field in unit_list_keys:
                for u_spec in spec.get(field) or ():
                    uk = str(u_spec["key"])
                    if uk not in seen and uk in self.passports:
                        seen.add(uk)
                        raw_specs.append(u_spec)

            # Filter by unlocked_castes, explicit exclusions, and optional offensive active ability filter
            eligible_specs: List[Mapping[str, Any]] = []
            for u_spec in raw_specs:
                uk = str(u_spec["key"])
                p = self.passports[uk]
                caste = str(p.get("caste") or "")
                if caste not in self.unlocked_castes:
                    continue
                if uk in self.excluded_units:
                    continue
                if self.exclude_offensive_active_abilities and _has_offensive_active_ability(p, self.abilities_db):
                    continue
                eligible_specs.append(u_spec)

            if not eligible_specs:
                continue

            # Compute within-faction price quantiles across all eligible non-lord units of this faction
            costs = [int(self.passports[str(s["key"])].get("multiplayer_cost", 0) or 0) for s in eligible_specs]
            quantiles = _compute_cost_quantiles(costs)

            all_caps: List[UnitCapability] = []
            for u_spec, q in zip(eligible_specs, quantiles):
                uk = str(u_spec["key"])
                cap = classify_unit_passport(
                    uk,
                    self.passports[uk],
                    faction=fac,
                    cost_quantile=q,
                    spec_width=u_spec.get("width"),
                    abilities_db=self.abilities_db,
                )
                all_caps.append(cap)
                self.unit_caps[uk] = cap

            self.unit_caps[lord_key] = lord_cap

            active_caps = tuple(c for c in all_caps if c.key not in self.held_out_units)
            if not active_caps:
                raise ValueError(
                    f"Faction {fac!r} has 0 remaining unlocked units after applying held_out_units={sorted(self.held_out_units)}"
                )
            held_in_fac = frozenset(c.key for c in all_caps if c.key in self.held_out_units)

            by_key: Dict[str, UnitCapability] = {lord_cap.key: lord_cap}
            for c in all_caps:
                by_key[c.key] = c

            by_tag: Dict[str, Tuple[UnitCapability, ...]] = {}
            for t in CAPABILITY_TAGS:
                if t == "lord":
                    by_tag[t] = (lord_cap,)
                else:
                    by_tag[t] = tuple(c for c in active_caps if t in c.tags)

            self.factions[fac] = FactionRoster(
                faction=fac,
                lord=lord_cap,
                units=active_caps,
                by_key=by_key,
                by_tag=by_tag,
                all_units_including_held_out=tuple(all_caps),
                held_out_keys=held_in_fac,
            )

    def faction_names(self) -> Tuple[str, ...]:
        return tuple(sorted(self.factions.keys()))

    def roster(self, faction: str) -> FactionRoster:
        return self.factions[faction]

    def get(self, unit_key: str) -> UnitCapability:
        return self.unit_caps[unit_key]

    def with_held_out(self, held_out_units: Iterable[str]) -> "CapabilityCatalog":
        """Return a fresh catalog view with a different `held_out_units` set (e.g. empty for OOD)."""
        return CapabilityCatalog(
            self.passports,
            self.pools_doc,
            abilities_db=self.abilities_db,
            unlocked_castes=self.unlocked_castes,
            excluded_units=self.excluded_units,
            held_out_units=held_out_units,
            exclude_offensive_active_abilities=self.exclude_offensive_active_abilities,
        )


def load_catalog(
    *,
    units_path: Optional[Path] = None,
    pools_path: Optional[Path] = None,
    abilities_path: Optional[Path] = None,
    unlocked_castes: Iterable[str] = DEFAULT_UNLOCKED_CASTES,
    excluded_units: Iterable[str] = (),
    held_out_units: Iterable[str] = (),
    exclude_offensive_active_abilities: bool = True,
) -> CapabilityCatalog:
    """Load `CapabilityCatalog` directly from `sim/config/units.json` and `sim/config/pools.json`."""
    def_u, def_p, def_a = _default_config_paths()
    u_p = Path(units_path) if units_path is not None else def_u
    p_p = Path(pools_path) if pools_path is not None else def_p
    a_p = Path(abilities_path) if abilities_path is not None else def_a

    passports: Dict[str, Any] = {}
    if u_p.is_dir():
        passport_files = sorted(u_p.glob("units*.json"))
    else:
        # Load primary units.json plus any sibling units_*.json passport files dynamically
        passport_files = [u_p] + [
            fp for fp in sorted(u_p.parent.glob("units_*.json")) if fp != u_p
        ]
    for fp in passport_files:
        if not fp.exists():
            continue
        doc = json.loads(fp.read_text(encoding="utf-8"))
        u_dict = doc.get("units") if isinstance(doc, Mapping) else None
        if isinstance(u_dict, Mapping):
            passports.update(u_dict)
    pools_doc = json.loads(p_p.read_text(encoding="utf-8"))
    abilities_db: Dict[str, Any] = {}
    if a_p.exists():
        ab_doc = json.loads(a_p.read_text(encoding="utf-8"))
        abilities_db = ab_doc.get("abilities", ab_doc)

    return CapabilityCatalog(
        passports,
        pools_doc,
        abilities_db=abilities_db,
        unlocked_castes=unlocked_castes,
        excluded_units=excluded_units,
        held_out_units=held_out_units,
        exclude_offensive_active_abilities=exclude_offensive_active_abilities,
    )
