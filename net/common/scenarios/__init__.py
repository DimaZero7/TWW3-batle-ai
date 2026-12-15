"""Unified Stage-3A Scenario & Army Generation Package (`net/common/scenarios`).

Modules:
  - `capabilities.py`: 100% passport-driven unit capability classifier from `sim/config/units.json`
    (zero hardcoded unit keys or faction names; future castes unlock via `unlocked_castes`).
  - `generator.py`: Unified army & scenario pool generator with 4 composition sources,
    exact bounded-copy weighted DP knapsack, physical `(N1, N2, r)` reachability verification,
    5 clean train maps + strict OOD maps, 5 Side-2 formations, and `family_id`-isolated splits.
"""
from net.common.scenarios.capabilities import (
    CAPABILITY_TAGS,
    DEFAULT_UNLOCKED_CASTES,
    CapabilityCatalog,
    FactionRoster,
    UnitCapability,
    classify_unit_passport,
    load_catalog,
)
from net.common.scenarios.generator import (
    ENEMY_FORMATIONS,
    GOLD_MODES,
    OOD_MAPS,
    SOURCE_WEIGHTS,
    TRAIN_MAPS,
    BudgetMarket,
    ScenarioGenerator,
    build_scenario_pool,
    compute_family_id,
    export_ppo_split_pool,
    split_pool_by_family,
    validate_maps,
)

__all__ = [
    "CAPABILITY_TAGS",
    "DEFAULT_UNLOCKED_CASTES",
    "UnitCapability",
    "FactionRoster",
    "CapabilityCatalog",
    "classify_unit_passport",
    "load_catalog",
    "TRAIN_MAPS",
    "OOD_MAPS",
    "ENEMY_FORMATIONS",
    "GOLD_MODES",
    "SOURCE_WEIGHTS",
    "BudgetMarket",
    "ScenarioGenerator",
    "compute_family_id",
    "export_ppo_split_pool",
    "split_pool_by_family",
    "validate_maps",
    "build_scenario_pool",
]
