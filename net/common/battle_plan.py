"""Unified pre-battle BattlePlan contract shared by Strategist -> Operative -> TacticChain.

100% general and passport-driven (zero hardcoded unit or map names), pure Python (no torch required),
using ONLY player-visible pre-battle rosters and battle task.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import math

DOCTRINES = ("HOLD_CREST", "REVERSE_SLOPE", "CLOSE_TO_MIDRANGE", "ASSAULT")
INITIAL_OP_PTRS = ("KEEP", "LR", "LS", "LM")
S1_PLANS = (
    "HOLD_CREST_1",
    "HOLD_CREST_2",
    "HOLD_CREST_3",
    "REVERSE_SLOPE_1",
    "REVERSE_SLOPE_2",
    "REVERSE_SLOPE_3",
    "CLOSE_TO_MIDRANGE",
    "ASSAULT",
)
S2_PLANS = (
    "HOLD_CREST_1",
    "HOLD_CREST_2",
    "REVERSE_SLOPE_1",
    "REVERSE_SLOPE_2",
    "CLOSE_TO_MIDRANGE",
    "ASSAULT",
    "OBLIQUE_LEFT",
    "OBLIQUE_RIGHT",
)
S3_EXTRA_PLANS = (
    "WIDE_SKIRMISH_LINE",
    "DOUBLE_ENVELOPMENT",
    "DEEP_RESERVE",
    "SPLIT_WINGS",
)
S3_PLANS = S2_PLANS + S3_EXTRA_PLANS
REVERSE_SLOPE_BACK_M = 22.0  # 20-25 m behind selected ridge crest facing enemy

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
    ridge_idx: int = -1
    reverse_slope_back_m: float = 0.0
    plan_name: str = ""
    crest_xy: Optional[List[float]] = None
    oblique_side: int = 0
    oblique_ratio: float = 0.0
    archetype: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BattlePlan":
        groups_raw = data.get("groups") or {}
        groups: Dict[str, List[str]] = {
            k: list(groups_raw.get(k) or [])
            for k in ("infantry", "ranged", "escort", "lord")
        }
        for k, v in groups_raw.items():
            ks = str(k)
            if ks not in groups:
                groups[ks] = list(v or [])
        cxy_raw = data.get("crest_xy")
        cxy = [float(cxy_raw[0]), float(cxy_raw[1])] if (isinstance(cxy_raw, (list, tuple)) and len(cxy_raw) >= 2) else None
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
            ridge_idx=int(data.get("ridge_idx", -1)),
            reverse_slope_back_m=float(data.get("reverse_slope_back_m", 0.0)),
            plan_name=str(data.get("plan_name", "")),
            crest_xy=cxy,
            oblique_side=int(data.get("oblique_side", 0)),
            oblique_ratio=float(data.get("oblique_ratio", 0.0)),
            archetype=str(data.get("archetype", "")),
        )


def reverse_slope_token(crest_tok: Mapping[str, Any], back_m: float = REVERSE_SLOPE_BACK_M) -> Dict[str, Any]:
    """Shift a ridge crest line token `back_m` (default 30 m, within 25-35 m) behind the crest
    along `-facing`, keeping the same facing toward the enemy for reverse-slope deployment."""
    b_deg = float(crest_tok["b"])
    rad = math.radians(b_deg)
    dx = -float(back_m) * math.sin(rad)
    dz = -float(back_m) * math.cos(rad)
    out = dict(crest_tok)
    out["x"] = float(crest_tok["x"]) + dx
    out["z"] = float(crest_tok["z"]) + dz
    if "f" in out:
        out["f"] = float(out["f"]) - float(back_m)
    out["reverse_slope"] = True
    out["reverse_slope_back_m"] = float(back_m)
    return out


def plan_from_s1_action(
    action_name: str,
    own_units: Sequence[Mapping[str, Any]],
    enemy_units: Sequence[Mapping[str, Any]],
    passports: Mapping[str, Any],
    task: str = "hold",
    escort_names: Optional[Iterable[str]] = None,
    back_m: float = REVERSE_SLOPE_BACK_M,
) -> BattlePlan:
    """Convert any S1_PLANS or S2_PLANS action into a concrete BattlePlan contract."""
    valid_all = set(S1_PLANS) | set(S2_PLANS) | set(S3_PLANS)
    if action_name not in valid_all:
        raise ValueError(f"Unknown S1/S2/S3 action {action_name!r}, expected one of {S3_PLANS} or {S1_PLANS}")
    base = assess_battle_plan(own_units, enemy_units, passports, task=task, escort_names=escort_names)
    base.oblique_side = 0
    if action_name.startswith("HOLD_CREST_"):
        k = int(action_name.rsplit("_", 1)[1]) - 1
        base.doctrine = "HOLD_CREST"
        base.initial_op_ptr = "KEEP"
        base.deploy_front_edge = False
        base.ridge_idx = k
        base.reverse_slope_back_m = 0.0
    elif action_name.startswith("REVERSE_SLOPE_"):
        k = int(action_name.rsplit("_", 1)[1]) - 1
        base.doctrine = "REVERSE_SLOPE"
        base.initial_op_ptr = "LS"
        base.deploy_front_edge = False
        base.ridge_idx = k
        base.reverse_slope_back_m = float(back_m)
    elif action_name == "CLOSE_TO_MIDRANGE":
        base.doctrine = "CLOSE_TO_MIDRANGE"
        base.initial_op_ptr = "LR"
        base.deploy_front_edge = True
        base.ridge_idx = -1
        base.reverse_slope_back_m = 0.0
    elif action_name == "ASSAULT":
        base.doctrine = "ASSAULT"
        base.initial_op_ptr = "LM"
        base.deploy_front_edge = True
        base.ridge_idx = -1
        base.reverse_slope_back_m = 0.0
    elif action_name in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT"):
        base.doctrine = "HOLD_CREST"
        base.initial_op_ptr = "KEEP"
        base.deploy_front_edge = False
        base.ridge_idx = -1
        base.reverse_slope_back_m = 0.0
        base.oblique_side = -1 if action_name == "OBLIQUE_LEFT" else 1
    elif action_name in S3_EXTRA_PLANS:
        base.doctrine = "HOLD_CREST"
        base.initial_op_ptr = "KEEP"
        base.deploy_front_edge = False
        base.ridge_idx = -1
        base.reverse_slope_back_m = 0.0
        base.archetype = str(action_name)
    base.plan_name = action_name
    base.reason = (
        f"s3_plan:{action_name}" if action_name in S3_EXTRA_PLANS
        else (f"s2_plan:{action_name}" if action_name in ("OBLIQUE_LEFT", "OBLIQUE_RIGHT") else f"s1_plan:{action_name}")
    )
    return base


plan_from_s2_action = plan_from_s1_action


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


def _unit_cost(p: Mapping[str, Any]) -> float:
    return float(p.get("cost") or p.get("multiplayer_cost") or 600.0)


def resolve_auto_task(
    attacker: int,
    own_units: Sequence[Mapping[str, Any]],
    enemy_units: Sequence[Mapping[str, Any]],
    passports: Mapping[str, Any],
) -> str:
    """Autonomously choose 'hold' vs 'destroy' from battle role (`attacker`: 1=we attack, 2=we defend)
    and player-visible ranged firepower potential (100% general, passport-only)."""
    def _ranged_stats(units):
        cnt, power, tot_cost, max_r, rngs = 0, 0.0, 0.0, 0.0, []
        for u in units:
            p = _unit_passport(u, passports)
            tot_cost += _unit_cost(p)
            if _is_lord(u, p):
                continue
            rm = _range_m(p)
            if str(p.get("caste") or "") == "missile_infantry" or rm > 0.0:
                cnt += 1
                power += _unit_cost(p)
                if rm > max_r:
                    max_r = rm
                if rm > 0.0:
                    rngs.append(rm)
        eff_r = sorted(rngs)[len(rngs) // 2] if rngs else 0.0
        share = power / max(tot_cost, 1.0)
        return cnt, share, max_r, eff_r

    o_cnt, o_sh, o_max, o_eff = _ranged_stats(own_units)
    e_cnt, e_sh, e_max, _ = _ranged_stats(enemy_units)
    we_attack = int(attacker) == 1

    if not we_attack:
        # We are DEFENDING: hold our position unless the enemy decisively outranges & outguns us in ranged share!
        outranged = e_max >= max(LONG_RANGE_MIN_M, o_max + OUTRANGE_DIFF_M)
        if outranged and (o_cnt < 2 or e_sh > 1.5 * max(o_sh, 1e-4)):
            return "destroy"
        return "hold"

    # We are ATTACKING: press the attack unless we have decisive long-range superiority (then poke/hold first)
    if o_cnt >= 3 and o_max >= e_max + OUTRANGE_DIFF_M and o_sh >= 1.25 * max(e_sh, 1e-4):
        return "hold"
    return "destroy"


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
        initial_op_ptr = "LM"
        reason = "task_destroy"
    elif outranged_pre:
        doctrine = "ASSAULT"
        initial_op_ptr = "LM"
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
