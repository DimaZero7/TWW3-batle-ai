"""Step 2A GPU Calibration, Determinism Verification & B1 Live-Log Smoke Test (<= 3 min GPU).

Runs strictly ONE short calibration pass (NO full training):
  1. GPU Determinism Proof (Astra #1): 20x20 contact battle forked at t=90s -> 60s KEEP vs uncloned
     continuation AND 5-branch permuted batch [3, 0, 4, 1, 2], verifying max|ΔHP| == 0.0.
  2. Real Full-Stack GPU Speed Calibration (Astra #2): measures `r12` (B=32, B=128) and `r20`
     (B=32, B=160 INCLUDING snapshot/clone + full tactic/escort/shooter/unit/operative Python loops).
     If `r20` at B=160 < 20 battle-sec/wall-sec, automatically profiles 10 battle-secs via cProfile
     and prints exact Python hotspot file:line numbers!
  3. Computes auto-scaled S1 (<= 30 min) and O1 (<= 60 min) budgets from measured `r12` and `r20`.
  4. Runs B1 dead-column mask & sim_live_gate smoke test on real live `companion.jsonl` logs.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

try:
    torch._inductor.config.max_fusion_size = 16
except Exception:
    pass

from net.common import branch_rollout as BR
from net.common import sim_live_mask as B1
from net.operative import o1_branch as O1B
from net.strategist import s1_branch as S1B
from net.tactic import ckpt as TC
from net.tactic import pin as PN
from net.tests.test_step2_branch_determinism_torch import run_determinism_proof
from sim import battle as sim_battle
from sim.params import load as load_params


def _load_tac_player(device: str):
    p = Path("weights/tactic/s4_c1_v2/final.pt")
    if p.is_file():
        net, _, _ = TC.restore(str(p), device)
        return PN.NetPlayer(net.eval(), greedy=True)
    return PN.PLAYERS["TEACH"]()


@torch.no_grad()
def benchmark_full_stack(
    per_side: int,
    batch_size: int,
    *,
    horizon_s: int = 60,
    max_wall_s: float = 25.0,
    min_secs: int = 10,
    include_clone: bool = False,
    device: str = "cuda",
    compile_step: Any = None,
    P: Any = None,
    tac_player: Any = None,
    collect_o1_rows: bool = False,
) -> Dict[str, Any]:
    """Measure real full-stack battle-sec/wall-sec INCLUDING snapshot+gather cloning and controller loops.
    Runs up to `horizon_s` battle-secs (capped at `max_wall_s` wall-secs after >= `min_secs` battle-secs so
    calibration always stays strictly <= 2-3 min even if a Python bottleneck makes r20 < 20)."""
    P = P or load_params()
    tac_player = tac_player or _load_tac_player(device)
    enemy_fn = BR.make_enemy_fn(["ai_like"])

    base_B = 32 if (include_clone and batch_size == 160) else batch_size
    st_base, card_base, maps_base = BR.build_showcase_batch(
        base_B, per_side=per_side, map_name="ksl_plains_01", P=P, device=device, attacker=1
    )
    ctrl_base = BR.StackController(st_base, card_base, P, tac_player, att=[1] * base_B, map_names=maps_base, visible=True)

    sim_step = sim_battle.stepper(device, compile=compile_step)
    t_warm0 = time.perf_counter()
    if include_clone and batch_size == 160:
        for _ in range(2):
            BR.step_second(st_base, ctrl_base, enemy_fn, sim_step)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        snap = BR.BranchSnapshot.capture(st_base, ctrl_base)
        idx_160 = [b for b in range(base_B) for _ in range(5)]
        st, ctrl = snap.gather(idx_160)
        clone_s = time.perf_counter() - t_start
        BR.step_second(st, ctrl, enemy_fn, sim_step)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_warm0 - clone_s
        t_run0 = time.perf_counter()
    else:
        st, ctrl = st_base, ctrl_base
        for _ in range(2):
            BR.step_second(st, ctrl, enemy_fn, sim_step)
        clone_s = 0.0
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_warm0
        t_run0 = time.perf_counter()

    o1_rows: List[np.ndarray] = []

    def _op_cb(st_cur, c_cur, raw_cur, sec_cur):
        if sec_cur % 5 == 0 and collect_o1_rows:
            for b in range(min(st_cur.B, 8)):
                if not bool(st_cur.done[b]):
                    vec, _ = O1B.extract_o1_from_sim(st_cur, c_cur, b, had_contact=(sec_cur >= 20))
                    o1_rows.append(vec)

    ran = 0
    for _ in range(horizon_s):
        if bool(st.done.all()):
            break
        BR.step_second(st, ctrl, enemy_fn, sim_step, op_cb=_op_cb if collect_o1_rows else None)
        ran += 1
        if ran >= min_secs and (time.perf_counter() - t_run0) >= max_wall_s:
            break

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    run_s = time.perf_counter() - t_run0
    total_wall_s = run_s + clone_s
    battle_secs = float(batch_size * ran)
    rate = battle_secs / max(total_wall_s, 1e-6)

    out: Dict[str, Any] = {
        "per_side": per_side,
        "batch_size": batch_size,
        "horizon_s": ran,
        "warmup_compile_s": round(warmup_s, 2),
        "clone_s": round(clone_s, 3),
        "run_s": round(run_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "battle_secs": int(battle_secs),
        "rate_bsec_per_wsec": round(rate, 2),
    }
    if collect_o1_rows and o1_rows:
        out["_o1_rows"] = np.stack(o1_rows, axis=0)
    return out


def profile_r20_hotspots(device: str, compile_step: Any, P: Any, tac_player: Any) -> List[str]:
    """Run short cProfile over 10 battle-secs at 20x20 B=160 and return top 15 Python hotspots with file:line."""
    enemy_fn = BR.make_enemy_fn(["ai_like"])
    st, card, maps = BR.build_showcase_batch(160, per_side=20, map_name="ksl_plains_01", P=P, device=device, attacker=1)
    ctrl = BR.StackController(st, card, P, tac_player, att=[1] * 160, map_names=maps, visible=True)
    sim_step = sim_battle.stepper(device, compile=compile_step)
    BR.step_second(st, ctrl, enemy_fn, sim_step)  # warmup
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(10):
        BR.step_second(st, ctrl, enemy_fn, sim_step)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    pr.disable()

    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(20)
    return [line for line in buf.getvalue().splitlines() if line.strip()]


def smoke_test_b1_live(sim_o1_rows: np.ndarray, runs_dirs: List[str], P: Any) -> Dict[str, Any]:
    """Smoke-test B1 compute_mask & sim_live_gate on real live `companion.jsonl` game logs."""
    live_by_battle = O1B.extract_live_o1_by_battle(runs_dirs, P.units, max_runs=24)
    if not live_by_battle:
        return {"ok": False, "reason": "no_live_logs_found", "searched": runs_dirs}

    info = B1.compute_mask(sim_o1_rows, live_by_battle, binary_cols=O1B.O1_BINARY_COLS)
    live_all = np.concatenate(list(live_by_battle.values()), axis=0)
    # Smoke-test sim_live_gate on a fresh initialized OpBranchNet with frozen B1 mask
    net = O1B.OpBranchNet().eval()
    net.b1.set_mask(info["mask"], info["mu"])
    gate = B1.sim_live_gate(net, sim_o1_rows, live_all, info["mask"], info["mu"])

    reason_counts: Dict[str, int] = {}
    for r in info["reasons"]:
        reason_counts[r] = reason_counts.get(r, 0) + 1

    return {
        "ok": True,
        "n_battles": info["n_battles"],
        "battle_names_sample": sorted(live_by_battle.keys())[-6:],
        "n_sim_rows": info["n_sim"],
        "n_live_rows": info["n_live"],
        "dim": int(sim_o1_rows.shape[1]),
        "n_alive": info["n_alive"],
        "n_muted": info["n_muted"],
        "reason_counts": reason_counts,
        "flagged_single_battle_count": len(info["flagged_single_battle"]),
        "gate_smoke": {
            "passed": gate["passed"],
            "failures": gate["failures"],
            "logit_ratio": gate["logit_ratio"],
            "wall_s": gate["wall_s"],
        },
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Step 2A GPU determinism + speed calibration + B1 live smoke test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--compile", default="none", choices=("none", "false"))
    ap.add_argument("--live-dirs", nargs="*", default=["build/nn-arena/runs"])
    ap.add_argument("--out", default="tmp/step2/calibration.json")
    ap.add_argument("--b1-only", action="store_true", help="Run realistic multi-phase 180s sim vs live B1 smoke test only")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    compile_step = None if args.compile == "none" else False
    P = load_params()
    tac_player = _load_tac_player(args.device)

    if args.b1_only:
        sim_step = sim_battle.stepper(args.device, compile=False)
        sim_rows = []
        for en_name in ("nearest", "ai_like"):
            st, card, maps = BR.build_showcase_batch(2, per_side=20, map_name="ksl_plains_01", P=P, device=args.device, attacker=1)
            ctrl = BR.StackController(st, card, P, tac_player, att=[1, 0], map_names=maps, visible=True)
            en = BR.make_enemy_fn([en_name, en_name])
            had_c = [False, False]
            for sec in range(180):
                if sec % 5 == 0:
                    for b in range(2):
                        if not bool(st.done[b]):
                            v, fc = O1B.extract_o1_from_sim(
                                st, ctrl, b,
                                doctrine=("CLOSE_TO_MIDRANGE" if b == 0 else "HOLD_CREST"),
                                maneuver_age=float(sec % 30),
                                had_contact=had_c[b],
                            )
                            had_c[b] = had_c[b] or bool(fc["melee"])
                            sim_rows.append(v)
                BR.step_second(st, ctrl, en, sim_step)
        sim_arr = np.stack(sim_rows, axis=0)
        b1_smoke = smoke_test_b1_live(sim_arr, list(args.live_dirs), P)
        print("[B1 Live Smoke]", json.dumps(b1_smoke, indent=2), flush=True)
        return

    print(f"[Step2A Calibrate] device={args.device} compile={compile_step} horizon={args.horizon}s", flush=True)

    # 1. GPU Determinism proof (Astra #1) — eager CUDA for B=1/B=5 (zero wasted Inductor compiles on tiny shapes)
    t0 = time.perf_counter()
    det = run_determinism_proof(device=args.device, fork_s=90, horizon_s=20, compile_step=False)
    det["wall_s"] = round(time.perf_counter() - t0, 2)
    print("[1/4 Determinism]", json.dumps(det), flush=True)
    assert det["max_dhp_keep"] == 0.0 and det["max_dhp_perm"] == 0.0 and det["max_dhp_keep_in_batch"] == 0.0, det
    assert det["orders_match_keep"] and det["orders_match_perm"], det

    # 2. Real full-stack speed calibration (Astra #2)
    r12_32 = benchmark_full_stack(12, 32, horizon_s=args.horizon, device=args.device, compile_step=compile_step, P=P, tac_player=tac_player)
    print("[2/4 r12 B=32]", json.dumps(r12_32), flush=True)
    r12_128 = benchmark_full_stack(12, 128, horizon_s=args.horizon, device=args.device, compile_step=compile_step, P=P, tac_player=tac_player)
    print("[2/4 r12 B=128]", json.dumps(r12_128), flush=True)
    r20_32 = benchmark_full_stack(20, 32, horizon_s=args.horizon, device=args.device, compile_step=compile_step, P=P, tac_player=tac_player, collect_o1_rows=True)
    sim_o1_rows = r20_32.pop("_o1_rows", None)
    print("[2/4 r20 B=32]", json.dumps(r20_32), flush=True)
    r20_160 = benchmark_full_stack(20, 160, horizon_s=args.horizon, include_clone=True, device=args.device, compile_step=compile_step, P=P, tac_player=tac_player)
    print("[2/4 r20 B=160+clone]", json.dumps(r20_160), flush=True)

    r12_eff = r12_128["rate_bsec_per_wsec"]
    r20_eff = r20_160["rate_bsec_per_wsec"]

    hotspots: List[str] = []
    if r20_eff < 20.0:
        print("[STOP RULE] r20 < 20 battle-sec/wall-sec -> running cProfile hotspots...", flush=True)
        hotspots = profile_r20_hotspots(args.device, compile_step, P, tac_player)
        for line in hotspots[:15]:
            print("  ", line, flush=True)

    # 3. Auto-scaled S1 (<=30m) & O1 (<=60m) budgets
    s1_budget = S1B.compute_s1_budget(r12_eff, r20_eff, max_minutes=30.0)
    o1_budget_60 = O1B.compute_o1_budget(r20_eff, H=60, max_minutes=60.0)
    o1_budget_120 = O1B.compute_o1_budget(r20_eff, H=120, max_minutes=60.0)
    print("[3/4 S1 Budget <=30m]", json.dumps(s1_budget), flush=True)
    print("[3/4 O1 Budget H=60 <=60m]", json.dumps(o1_budget_60), flush=True)
    print("[3/4 O1 Budget H=120 <=60m]", json.dumps(o1_budget_120), flush=True)

    # 4. B1 smoke test on real live companion logs
    if sim_o1_rows is None:
        sim_o1_rows = np.zeros((16, O1B.O1_DIM), dtype=np.float32)
    b1_smoke = smoke_test_b1_live(sim_o1_rows, list(args.live_dirs), P)
    print("[4/4 B1 Live Smoke]", json.dumps(b1_smoke), flush=True)

    report = {
        "device": args.device,
        "compile": args.compile,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "determinism": det,
        "speed": {
            "r12_b32": r12_32,
            "r12_b128": r12_128,
            "r20_b32": r20_32,
            "r20_b160_clone": r20_160,
            "r20_below_20_stop": r20_eff < 20.0,
        },
        "hotspots": hotspots,
        "s1_budget": s1_budget,
        "o1_budget_H60": o1_budget_60,
        "o1_budget_H120": o1_budget_120,
        "b1_live_smoke": b1_smoke,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] wrote {out_p} in {report['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
