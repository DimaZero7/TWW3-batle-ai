"""Unified pre-battle BattlePlan contract shared by Strategist -> Operative -> TacticChain.

100% general and passport-driven (zero hardcoded unit or map names), pure Python (no torch required),
using ONLY player-visible pre-battle rosters and battle task.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

DOCTRINES = ("HOLD_CREST", "CLOSE_TO_MIDRANGE", "ASSAULT")
INITIAL_OP_PTRS = ("KEEP", "LR", "LS", "LM")

LONG_RANGE_MIN_M = 200.0
OUTRANGE_DIFF_M = 40.0
FAST_RUN_MS = 6.5
MIN_MIDRANGE_SHOOTERS = 2


@dataclass
class BattlePlan:
    """Strategic doctrine and opening contract passed from Strategist into TacticChain."""

    doctrine: str
    initial_op_ptr: str
    deploy_front_edge: bool
    escort: List[str] = field(default_factory=list)
    groups: Dict[str, List[str]] = field(
        default_factory=lambda: {"infantry": [], "ranged": [], "escort": [], "lord": []}
    )
    task: str = "hold"
    own_eff_rng: float = 0.0
    enemy_long_rng: float = 0.0
    own_ranged_count: int = 0
    enemy_fast_present: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BattlePlan":
        groups_raw = data.get("groups") or {}
        groups = {
            k: list(groups_raw.get(k) or [])
            for k in ("infantry", "ranged", "escort", "lord")
        }
        return cls(
            doctrine=str(data.get("doctrine", "HOLD_CREST")),
            initial_op_ptr=str(data.get("initial_op_ptr", "KEEP")),
            deploy_front_edge=bool(data.get("deploy_front_edge", False)),
            escort=list(data.get("escort") or []),
            groups=groups,
            task=str(data.get("task", "hold")),
            own_eff_rng=float(data.get("own_eff_rng", 0.0)),
            enemy_long_rng=float(data.get("enemy_long_rng", 0.0)),
            own_ranged_count=int(data.get("own_ranged_count", 0)),
            enemy_fast_present=bool(data.get("enemy_fast_present", False)),
            reason=str(data.get("reason", "")),
        )


def _unit_name(u: Mapping[str, Any]) -> str:
    return str(u.get("n") or u.get("script_name") or u.get("slot") or "")


def _unit_passport(u: Mapping[str, Any], passports: Mapping[str, Any]) -> Mapping[str, Any]:
    return passports.get(str(u.get("key") or "")) or {}


def _is_lord(u: Mapping[str, Any], p: Mapping[str, Any]) -> bool:
    return _unit_name(u).endswith("_lord") or str(p.get("caste") or "") == "lord"


def _range_m(p: Mapping[str, Any]) -> float:
    return float((p.get("missile") or {}).get("range_m") or 0.0)


def _run_ms(p: Mapping[str, Any]) -> float:
    return float((p.get("speed") or {}).get("run") or 0.0)


def assess_battle_plan(
    own_units: Sequence[Mapping[str, Any]],
    enemy_units: Sequence[Mapping[str, Any]],
    passports: Mapping[str, Any],
    task: str = "hold",
    escort_names: Optional[Iterable[str]] = None,
) -> BattlePlan:
    """Assess pre-battle rosters from player-visible passports and return a unified BattlePlan.

    Doctrine rules (100% general, passport-only):
      - CLOSE_TO_MIDRANGE: enemy has long-range (>=200m) firepower exceeding own_eff_rng + 40m
        AND we have >= 2 ranged units -> deploy at front edge & execute LR at t=0.
      - ASSAULT: task == 'destroy' OR enemy outranges us (>=max(200m, own_eff_rng + 40m)) with < 2
        own ranged units -> deploy at front edge & execute LS at t=0.
      - HOLD_CREST: otherwise (we match or win long-range in defense) -> hold defensible ground (KEEP).
    """
    escort_list = list(escort_names or [])
    escort_set = set(escort_list)

    lords: List[str] = []
    ranged: List[str] = []
    infantry: List[str] = []
    own_rngs: List[float] = []

    for u in own_units:
        nm = _unit_name(u)
        p = _unit_passport(u, passports)
        if _is_lord(u, p):
            lords.append(nm)
            continue
        rm = _range_m(p)
        if str(p.get("caste") or "") == "missile_infantry" or rm > 0.0:
            ranged.append(nm)
            if rm > 0.0:
                own_rngs.append(rm)
        elif nm not in escort_set:
            infantry.append(nm)

    own_eff_rng = min(own_rngs) if own_rngs else 0.0
    own_ranged_count = len(own_rngs)

    enemy_long_rng = 0.0
    enemy_fast_present = False
    for u in enemy_units:
        p = _unit_passport(u, passports)
        if _run_ms(p) >= FAST_RUN_MS - 1e-6:
            enemy_fast_present = True
        if _is_lord(u, p):
            continue
        rm = _range_m(p)
        if rm >= LONG_RANGE_MIN_M and rm > enemy_long_rng:
            enemy_long_rng = rm

    outranged_pre = enemy_long_rng >= max(LONG_RANGE_MIN_M, own_eff_rng + OUTRANGE_DIFF_M)

    if outranged_pre and own_ranged_count >= MIN_MIDRANGE_SHOOTERS:
        doctrine = "CLOSE_TO_MIDRANGE"
        initial_op_ptr = "LR"
        reason = "enemy_outranges_we_win_midrange"
    elif task == "destroy":
        doctrine = "ASSAULT"
        initial_op_ptr = "LS"
        reason = "task_destroy"
    elif outranged_pre:
        doctrine = "ASSAULT"
        initial_op_ptr = "LS"
        reason = "enemy_outranges_melee_army"
    else:
        doctrine = "HOLD_CREST"
        initial_op_ptr = "KEEP"
        reason = "hold_defensible_ground"

    return BattlePlan(
        doctrine=doctrine,
        initial_op_ptr=initial_op_ptr,
        deploy_front_edge=doctrine in ("CLOSE_TO_MIDRANGE", "ASSAULT"),
        escort=escort_list,
        groups={
            "infantry": infantry,
            "ranged": ranged,
            "escort": escort_list,
            "lord": lords,
        },
        task=str(task),
        own_eff_rng=round(own_eff_rng, 1),
        enemy_long_rng=round(enemy_long_rng, 1),
        own_ranged_count=own_ranged_count,
        enemy_fast_present=enemy_fast_present,
        reason=reason,
    )
